"""FastAPI routes for the silver-oauth identity sign-in flow.

Five endpoints, all under `/api/auth`:
  * `GET /api/auth/login?return_url=…` — kick off sign-in. Sets a
    short-lived `__Host-gms_oauth_state` cookie storing a browser-bound
    nonce, records `(expiry, safe_return)` server-side, and 302s to the
    identity broker initiation endpoint with `app=gmail-search`, our
    exact `/api/auth/callback` as `return_url` (no query string), and
    `nonce`. Public.
  * `GET /api/auth/callback?silver_oauth=…` — broker redirects here
    with a 60-second handoff JWT. We verify the JWT strictly (claims,
    `nonce` matching the state cookie, atomic single-use `jti`), check
    the email allowlist, bind `google_sub` on the `users` row, set our
    `__Host-gms_session` cookie, and 302 to the saved return target.
  * `GET /api/auth/me` — return the current user (or 401 if not
    signed in / `null` user when the multi-tenant flag is off).
  * `POST /api/auth/logout` — clear the session cookie.
  * `GET /api/auth/whoami` — public diagnostic. Reports the multi-tenant
    flag posture without ever reading the cookie.

When `GMAIL_MULTI_TENANT != "1"`:
  * login/callback/logout still register but are dead code.
  * me returns `{multi_tenant: false, user: null}` — the legacy
    "single-pool, no auth" probe answer the frontend expects.
"""

from __future__ import annotations

import hmac
import logging
import os
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Optional

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse, RedirectResponse

from gmail_search.auth.session import (
    User,
    clear_session_cookie,
    identity_start_url,
    is_email_allowed,
    is_multi_tenant_enabled,
    normalize_email,
    require_user,
    safe_relative_return_url,
    set_session_cookie,
    verify_handoff_jwt,
)

from gmail_search.auth import public as public_auth

logger = logging.getLogger(__name__)


def _catalog_deep_models(full_runtime):
    """Describe approved model choices without changing caller permissions."""
    if not full_runtime:
        return None
    from gmail_search.manifest import manifest_config_from_env
    config=manifest_config_from_env()
    if config is None:
        return None
    from gmail_search.manifest_catalog import load_catalog_from_env
    try:
        catalog=load_catalog_from_env()
        if not catalog:
            return None
        ids=[model.id for model in catalog if model.id in config.allowed_models]
    except Exception:
        raise HTTPException(503,'Model choices are unavailable') from None
    return {'pi':['auto',*ids], 'claude_code':['sonnet','opus','haiku']}

HANDOFF_QUERY_PARAM = "silver_oauth"
STATE_COOKIE = "__Host-gms_oauth_state"
STATE_TTL_SECONDS = 600
_MAX_PENDING_NONCES = 4096
_pending_lock = threading.Lock()
_pending_nonces: dict[str, tuple[float, str]] = {}

# Defense-in-depth host allowlist. The broker callback URL we hand to
# silver-oauth is built from the request's `Host` (or `X-Forwarded-Host`
# from a trusted proxy). If a forged Host slipped through some upstream,
# the broker would 302 the victim to an attacker domain. The state-cookie
# binding limits the actual blast radius (the attacker can't replay the
# resulting handoff JWT against us without our cookie), but we'd rather
# fail the request than rely on the cookie defense alone.
#
# Defaults cover local dev. Production hosts must be added via the
# `GMS_ALLOWED_HOSTS` env var (comma-separated, lowercase, host:port
# matching exactly what the browser sees in the URL bar — e.g.
# `gms.i.oursilverfamily.com`).
_DEFAULT_ALLOWED_HOSTS: frozenset[str] = frozenset(
    {
        "localhost:3000",
        "localhost:8090",
        "127.0.0.1:3000",
        "127.0.0.1:8090",
    }
)


def _allowed_hosts() -> set[str]:
    raw = os.environ.get("GMS_ALLOWED_HOSTS", "")
    explicit = {h.strip().lower() for h in raw.split(",") if h.strip()}
    return set(_DEFAULT_ALLOWED_HOSTS) | explicit


def _new_user_id() -> str:
    """Opaque per-user id. Not the email — emails change (rename, alias)
    and exposing them as FK targets leaks PII into log lines."""
    return f"u_{secrets.token_urlsafe(12)}"


def _store_pending_nonce(nonce: str, safe_return: str) -> None:
    now = time.time()
    with _pending_lock:
        for key in [k for k, (expiry, _) in _pending_nonces.items() if expiry <= now]:
            del _pending_nonces[key]
        if len(_pending_nonces) >= _MAX_PENDING_NONCES:
            raise HTTPException(503, "login capacity reached")
        _pending_nonces[nonce] = (now + STATE_TTL_SECONDS, safe_return)


def _consume_pending_nonce(nonce: str) -> Optional[str]:
    now = time.time()
    with _pending_lock:
        for key in [k for k, (expiry, _) in _pending_nonces.items() if expiry <= now]:
            del _pending_nonces[key]
        entry = _pending_nonces.pop(nonce, None)
    if entry is None or entry[0] <= now:
        return None
    return entry[1]


_UPSERT_USER_SQL = (
    "INSERT INTO users (id, email, google_sub, name, avatar_url, last_login_at) "
    "VALUES (%s, %s, %s, %s, %s, NOW()) "
    "ON CONFLICT (email) DO UPDATE SET "
    "  google_sub = COALESCE(users.google_sub, EXCLUDED.google_sub), "
    "  name = CASE "
    "    WHEN EXCLUDED.google_sub IS NOT NULL AND users.google_sub IS NOT NULL AND users.google_sub <> EXCLUDED.google_sub "
    "    THEN users.name "
    "    ELSE COALESCE(EXCLUDED.name, users.name) "
    "  END, "
    "  avatar_url = CASE "
    "    WHEN EXCLUDED.google_sub IS NOT NULL AND users.google_sub IS NOT NULL AND users.google_sub <> EXCLUDED.google_sub "
    "    THEN users.avatar_url "
    "    ELSE COALESCE(EXCLUDED.avatar_url, users.avatar_url) "
    "  END, "
    "  last_login_at = CASE "
    "    WHEN EXCLUDED.google_sub IS NOT NULL AND users.google_sub IS NOT NULL AND users.google_sub <> EXCLUDED.google_sub "
    "    THEN users.last_login_at "
    "    ELSE NOW() "
    "  END "
    "RETURNING id, email, name, google_sub, (xmax = 0) AS was_inserted"
)


def _bind_public_google_sub(conn, row: dict[str, Any], google_sub: str) -> None:
    from psycopg import IntegrityError

    existing_sub = row["google_sub"]
    if existing_sub is None:
        try:
            conn.execute(
                "UPDATE users SET google_sub = %s, last_login_at = NOW() "
                "WHERE id = %s AND google_sub IS NULL",
                (google_sub, row["id"]),
            )
            conn.commit()
        except IntegrityError:
            conn.rollback()
            raise HTTPException(403, "Account identity mismatch") from None
    elif not hmac.compare_digest(existing_sub, google_sub):
        raise HTTPException(403, "Account identity mismatch")
    else:
        conn.execute("UPDATE users SET last_login_at = NOW() WHERE id = %s", (row["id"],))
        conn.commit()


def _existing_public_user(db_path: Path, email: str, google_sub: str) -> dict[str, Any]:
    if not google_sub:
        raise HTTPException(403, "Account identity mismatch")
    from gmail_search.store.db import get_connection

    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT id, email, name, google_sub FROM users WHERE email = %s FOR UPDATE",
            (normalize_email(email),),
        ).fetchone()
        if row is None:
            raise HTTPException(403, "This account has no connected mailbox")
        _bind_public_google_sub(conn, row, google_sub)
        return {"id": row["id"], "email": row["email"], "name": row["name"]}
    finally:
        conn.close()


def _upsert_user(
    db_path: Path,
    *,
    email: str,
    name: Optional[str],
    picture: Optional[str],
    google_sub: Optional[str] = None,
) -> dict[str, Any]:
    """Race-safe find-or-create on `users` keyed on canonicalized email.

    Binds `google_sub` on first verified sign-in (when NULL) and refuses
    conflicting Google subject identities with HTTP 403.
    """
    from gmail_search.store.db import get_connection
    from psycopg import IntegrityError

    normalized = normalize_email(email)
    conn = get_connection(db_path)
    try:
        try:
            row = conn.execute(
                _UPSERT_USER_SQL,
                (_new_user_id(), normalized, google_sub, name, picture),
            ).fetchone()
        except IntegrityError:
            conn.rollback()
            raise HTTPException(403, "Account identity mismatch") from None
        if google_sub is not None and row["google_sub"] != google_sub:
            conn.rollback()
            raise HTTPException(403, "Account identity mismatch")
        conn.commit()
        if row["was_inserted"]:
            logger.info("provisioned new user: %s (%s)", normalized, row["id"])
        return {"id": row["id"], "email": row["email"], "name": row["name"]}
    finally:
        conn.close()


def _set_state_cookie(response: RedirectResponse, value: str) -> None:
    """Bind the login flow to this browser via `__Host-gms_oauth_state`."""
    response.set_cookie(
        STATE_COOKIE,
        value,
        max_age=STATE_TTL_SECONDS,
        httponly=True,
        secure=True,
        samesite="lax",
        path="/",
    )


def _clear_state_cookie(response) -> None:
    response.delete_cookie(
        STATE_COOKIE,
        path="/",
        secure=True,
        httponly=True,
        samesite="lax",
    )


def _verify_callback_handoff(request: Request, token: str) -> tuple[dict[str, Any], str]:
    if public_auth.public_enabled():
        return public_auth.consume_handoff(
            token, request.cookies.get(public_auth.NONCE_COOKIE, "")
        )
    cookie_nonce = request.cookies.get(STATE_COOKIE) or ""
    if not cookie_nonce:
        raise HTTPException(status_code=400, detail="login state missing — restart sign-in")
    return_target = _consume_pending_nonce(cookie_nonce)
    if return_target is None:
        raise HTTPException(status_code=400, detail="login state mismatch — restart sign-in")
    payload = verify_handoff_jwt(token, expected_nonce=cookie_nonce)
    if not payload:
        raise HTTPException(status_code=401, detail="handoff token invalid or expired")
    return payload, return_target


def _admit_callback_user(db_path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    email = normalize_email(str(payload.get("email") or ""))
    if not email:
        raise HTTPException(status_code=401, detail="handoff token missing email")
    if not is_email_allowed(db_path, email):
        logger.info("rejected sign-in for non-allowlisted account")
        raise HTTPException(status_code=403, detail="This account is not allowed to use this app")
    google_sub = str(payload.get("sub") or "").strip()
    if public_auth.public_enabled():
        return _existing_public_user(db_path, email, google_sub)
    return _upsert_user(
        db_path,
        email=email,
        name=payload.get("name"),
        picture=payload.get("picture"),
        google_sub=google_sub,
    )


def register_auth_routes(app: FastAPI, db_path: Path) -> None:

    @app.get("/api/auth/login")
    async def login(
        request: Request,
        return_url: str = "/",
        prompt: str = "",
    ):
        """Bounce the user to the identity broker. Issues a browser-bound
        nonce cookie and records the pending `(expiry, safe_return)` target
        server-side so `/api/auth/callback` can verify completion belongs
        to the same browser."""
        if not is_multi_tenant_enabled():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="multi-tenant auth is disabled (GMAIL_MULTI_TENANT != 1)",
            )
        if public_auth.public_enabled():
            return public_auth.start_login(return_url)
        safe_return = safe_relative_return_url(return_url)
        host = (request.headers.get("x-forwarded-host") or request.headers.get("host", "")).lower()
        if host not in _allowed_hosts():
            logger.warning("rejected /api/auth/login from non-allowlisted host: %r", host)
            raise HTTPException(
                status_code=400,
                detail=f"host {host!r} is not in GMS_ALLOWED_HOSTS",
            )
        nonce = secrets.token_urlsafe(32)
        _store_pending_nonce(nonce, safe_return)
        our_callback = f"https://{host}/api/auth/callback"
        response = RedirectResponse(url=identity_start_url(return_url=our_callback, nonce=nonce))
        _set_state_cookie(response, nonce)
        response.headers["Cache-Control"] = "private, no-store"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.get("/api/auth/callback")
    async def callback(request: Request):
        """Verify the broker's handoff JWT + browser-bound nonce cookie,
        check allowlist, bind `google_sub` on the `users` row, set session
        cookie, and redirect to the saved return target."""
        if not is_multi_tenant_enabled():
            raise HTTPException(status_code=404, detail="multi-tenant auth is disabled")
        token = request.query_params.get(HANDOFF_QUERY_PARAM, "")
        if not token:
            raise HTTPException(status_code=400, detail="missing silver_oauth handoff token")
        payload, return_target = _verify_callback_handoff(request, token)
        user = _admit_callback_user(db_path, payload)
        response = RedirectResponse(url=return_target)
        if public_auth.public_enabled():
            response.delete_cookie(
                public_auth.NONCE_COOKIE,
                path="/",
                secure=True,
                httponly=True,
                samesite="lax",
            )
        else:
            _clear_state_cookie(response)
        response.headers["Cache-Control"] = "private, no-store"
        response.headers["Referrer-Policy"] = "no-referrer"
        set_session_cookie(
            response,
            request,
            user_id=user["id"],
            email=user["email"],
            name=user.get("name"),
            picture=payload.get("picture"),
        )
        return response

    @app.get("/api/auth/me")
    async def me(user: Optional[User] = Depends(require_user)) -> dict[str, Any]:
        """Auth-gated identity probe. With multi-tenant ON, returns 401
        unless the cookie verifies. With it OFF, returns the legacy
        `null` shape so the frontend can detect 'no auth required
        here, single-pool mode'.

        `is_admin` lets the UI show/hide the /admin link without a
        second round-trip. Computed from `GMS_ADMIN_EMAILS` on each
        call so a rotated env doesn't require a re-login.
        """
        from gmail_search.auth.session import is_admin_email

        if user is None:
            return {"multi_tenant": False, "user": None}
        full_runtime=not public_auth.public_enabled() or public_auth.has_full_runtime(user.email)
        catalog_models=_catalog_deep_models(full_runtime)
        return {
            "multi_tenant": True,
            "public_mode": public_auth.public_enabled(),
            "user": {
                "id": user.id,
                "email": user.email,
                "name": user.name,
                "picture": user.picture,
                "is_admin": not public_auth.public_enabled() and is_admin_email(user.email),
            },
            # Feature presentation follows capability, not deployment. The
            # frontend used to infer this from a build-time origin flag, which
            # meant one build per deployment and no way to vary it per user.
            "capabilities": {
                "full_runtime": full_runtime,
                **({'deep_models':catalog_models} if catalog_models is not None else {}),
            },
        }

    @app.post("/api/auth/logout")
    async def logout(request: Request) -> JSONResponse:
        if public_auth.public_enabled():
            public_auth.revoke_session(request.cookies.get(public_auth.SESSION_COOKIE, ""))
        response = JSONResponse({"ok": True})
        clear_session_cookie(response)
        return response

    @app.get("/api/auth/whoami")
    async def whoami() -> dict[str, Any]:
        """Public diagnostic. Reports auth posture without ever reading
        the cookie. Lets ops confirm the env flag is active."""
        return {"multi_tenant_enabled": is_multi_tenant_enabled()}

    @app.get("/api/auth/connect-gmail")
    async def connect_gmail(
        request: Request,
        return_url: str = "/",
        user: Optional[User] = Depends(require_user),
    ):
        """Legacy Gmail linking path fails closed now that the legacy broker
        consent initiation endpoint is retired; callers must use the v1
        bound Gmail consent router."""
        if not is_multi_tenant_enabled():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="multi-tenant auth is disabled (GMAIL_MULTI_TENANT != 1)",
            )
        raise HTTPException(
            status_code=503,
            detail="Gmail linking requires a separately registered broker flow",
        )

    @app.get("/api/auth/gmail-status")
    async def gmail_status(
        user: Optional[User] = Depends(require_user),
    ) -> dict[str, Any]:
        """Probe whether the v1 broker has Gmail tokens for the signed-in
        user. UI uses this to show "Connect Gmail" vs. "Connected ✓"
        in Settings."""
        if not is_multi_tenant_enabled():
            return {"multi_tenant": False, "connected": True}
        if user is None:
            raise HTTPException(status_code=401, detail="not signed in")
        from gmail_search.gmail.auth import _broker_credentials_for

        try:
            creds = _broker_credentials_for(user.email)
        except PermissionError:
            return {"multi_tenant": True, "connected": False, "scope_problem": True}
        return {"multi_tenant": True, "connected": creds is not None}
