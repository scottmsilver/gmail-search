"""Session-cookie auth via the silver-oauth identity broker.

Sign-in flow:
  1. Frontend hits /api/auth/login?return_url=/whatever
  2. We 302 to the identity broker's `/identity/start` endpoint with our
     `/api/auth/callback` as `return_url`, `app=gmail-search`, and a
     browser-bound `nonce` (also stored in `__Host-gms_oauth_state`).
  3. Broker runs Google OAuth (`openid email`), then 302s to our callback
     with `?silver_oauth=<jwt>` (HMAC-signed handoff, 60-second TTL).
  4. We verify the JWT with `GMS_IDENTITY_HANDOFF_SECRET` (fallback
     `BROKER_HANDOFF_SECRET`), enforce strict claims + nonce + `jti`
     replay protection, check the email allowlist, upsert/bind `users`
     including `google_sub`, set `__Host-gms_session`, and 302 to the
     saved `return_url`.
  5. Subsequent requests carry the cookie; `require_user` validates it.

The whole surface is gated on `GMAIL_MULTI_TENANT == "1"`. Off (the
Phase 0 default), `require_user` is a no-op and every endpoint behaves
like the legacy single-pool path.

Env (when the flag is on):
  GMS_IDENTITY_BROKER_URL     base URL of the identity broker (fallback SILVER_OAUTH_BROKER_URL)
  GMS_IDENTITY_HANDOFF_SECRET HMAC key shared with the broker (>=32 bytes,
                              fallback BROKER_HANDOFF_SECRET)
  GMS_SESSION_SECRET          HMAC key for our session cookie (>=32 bytes)
  GMS_ALLOWED_EMAILS          comma-separated email allowlist (union'd
                              with the `invited_emails` DB table)
  GMS_SESSION_TTL_DAYS        cookie lifetime in days (default 30)
"""

from __future__ import annotations

import hmac
import logging
import os
import re
import secrets
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.parse import urlencode

import jwt
from fastapi import HTTPException, Request, Response, status

from gmail_search.auth import public as public_auth

logger = logging.getLogger(__name__)

SESSION_COOKIE = "__Host-gms_session"
IDENTITY_APP = "gmail-search"

# Service-token header constants used by `require_user_id` to recognise
# trusted internal callers (the MCP server passing X-User-Id +
# Authorization: Bearer <admin token>). Starlette's Headers map is
# case-insensitive on lookup but normalises lookups via lowercase
# internally, so we keep the constants lowercase to match `.lower()`
# comparisons below.
_AUTH_HEADER = "authorization"
_BEARER_PREFIX = "bearer "
HANDOFF_QUERY_PARAM = "silver_oauth"

# Algorithm pinning — accepting a list is how libraries get tricked into
# alg=none / RS256-as-HS256 confusion attacks.
_ALGORITHM = "HS256"
_MIN_SECRET_BYTES = 32
_HANDOFF_REQUIRED_CLAIMS = (
    "iss",
    "aud",
    "sub",
    "email",
    "email_verified",
    "iat",
    "exp",
    "nonce",
    "jti",
)
_MAX_REPLAY_ENTRIES = 4096
_handoff_lock = threading.Lock()
_handoff_replays: dict[str, float] = {}


class AuthError(HTTPException):
    """401 with a stable shape so the frontend can distinguish from 500s."""

    def __init__(self, detail: str, *, status_code: int = status.HTTP_401_UNAUTHORIZED):
        super().__init__(status_code=status_code, detail=detail)


@dataclass(frozen=True)
class User:
    """Resolved-from-cookie identity. `id` is our internal user_id (the
    FK target Phases 2/3 will scope rows by). `email` is what the
    allowlist matches on. `name`/`picture` are best-effort UI hints."""

    id: str
    email: str
    name: Optional[str] = None
    picture: Optional[str] = None


# ─── env / config ────────────────────────────────────────────────────────


def is_multi_tenant_enabled() -> bool:
    if public_auth.public_enabled():
        public_auth.validate_public_auth_config()
        return True
    return os.environ.get("GMAIL_MULTI_TENANT") == "1"


def _require_secret(name: str) -> str:
    """Fetch a >=32-byte HMAC secret. Below that, HS256 forgery is
    practical, so we fail closed rather than silently sign with a
    guessable key."""
    raw = os.environ.get(name)
    if not raw:
        raise AuthError(f"{name} is not configured on the server", status_code=500)
    if len(raw.encode("utf-8")) < _MIN_SECRET_BYTES:
        raise AuthError(
            f"{name} must be at least {_MIN_SECRET_BYTES} bytes (generate with `openssl rand -base64 32`)",
            status_code=500,
        )
    return raw


def _session_secret() -> str:
    return _require_secret("GMS_SESSION_SECRET")


def _handoff_secret() -> str:
    if os.environ.get("GMS_IDENTITY_HANDOFF_SECRET"):
        return _require_secret("GMS_IDENTITY_HANDOFF_SECRET")
    if os.environ.get("BROKER_HANDOFF_SECRET"):
        return _require_secret("BROKER_HANDOFF_SECRET")
    raise AuthError("GMS_IDENTITY_HANDOFF_SECRET is not configured on the server", status_code=500)


def identity_broker_url() -> str:
    raw = os.environ.get("GMS_IDENTITY_BROKER_URL") or os.environ.get("SILVER_OAUTH_BROKER_URL")
    if not raw:
        raise AuthError("GMS_IDENTITY_BROKER_URL is not configured", status_code=500)
    return raw.rstrip("/")


def broker_url() -> str:
    raw = os.environ.get("SILVER_OAUTH_BROKER_URL") or os.environ.get("GMS_IDENTITY_BROKER_URL")
    if not raw:
        raise AuthError("SILVER_OAUTH_BROKER_URL is not configured", status_code=500)
    return raw.rstrip("/")


def identity_start_url(*, return_url: str, nonce: str, app: str = IDENTITY_APP) -> str:
    """Build the identity broker initiation URL for sign-in."""
    params = urlencode({"app": app, "return_url": return_url, "nonce": nonce})
    return f"{identity_broker_url()}/identity/start?{params}"


def _session_ttl_seconds() -> int:
    # Both deployments read the same setting now; the public path used to pin a
    # fixed hour here and ignore it.
    return public_auth.session_ttl_seconds()


def normalize_email(email: str) -> str:
    """Single source of truth for canonicalizing emails. Used by every
    write site (CLI invite, callback upsert, allowlist check) so a
    leading-whitespace email can't pass the allowlist and then store
    a different value in `users`."""
    return email.strip().lower()


def env_allowed_emails() -> set[str]:
    """Static env-var allowlist. Union'd with the `invited_emails` DB
    table — either source is sufficient for sign-in."""
    raw = os.environ.get("GMS_ALLOWED_EMAILS", "")
    return {normalize_email(e) for e in raw.split(",") if e.strip()}


def is_email_allowed(db_path: Path, email: str) -> bool:
    """Check both the env allowlist and the `invited_emails` table.
    Env-var membership is checked first (cheaper, no DB hit)."""
    normalized = normalize_email(email)
    if public_auth.public_enabled():
        return normalized in public_auth.validate_public_auth_config().emails
    if normalized in env_allowed_emails():
        return True
    from gmail_search.store.db import get_connection

    conn = get_connection(db_path)
    try:
        row = conn.execute("SELECT 1 FROM invited_emails WHERE email = %s", (normalized,)).fetchone()
        return row is not None
    finally:
        conn.close()


def safe_relative_return_url(url: str) -> str:
    """Restrict `return_url` to local paths so a forged
    `/api/auth/login?return_url=https://evil.example` can't redirect
    a victim off-site after sign-in.

    Rejects:
      - empty or non-`/`-prefixed URLs (absolute / scheme-relative)
      - protocol-relative `//evil.com`
      - back-slash smuggling `/\\evil.com`
      - `/api/auth/*` paths so sign-in can't chain into immediate
        sign-out, infinite-loop a re-auth, or re-trigger a callback
        with stale params.
    Anything rejected falls back to `/`."""
    if not url or not url.startswith("/"):
        return "/"
    if url.startswith("//") or url.startswith("/\\"):
        return "/"
    # Strip query/fragment before path-prefix checks so an attacker
    # can't smuggle `/api/auth/login?evil` past the auth-loop guard.
    path = url.split("?", 1)[0].split("#", 1)[0]
    if path.startswith("/api/auth/"):
        return "/"
    return url


# ─── JWT helpers ─────────────────────────────────────────────────────────


def make_session_cookie(
    *,
    user_id: str,
    email: str,
    name: Optional[str] = None,
    picture: Optional[str] = None,
) -> str:
    """Sign our own session cookie. Independent of the broker handoff —
    the handoff JWT lives only long enough to be exchanged for this."""
    if public_auth.public_enabled():
        return public_auth.issue_session(dict(uid=user_id, email=email, name=name, picture=picture))
    now = int(time.time())
    payload: dict[str, object] = {
        "uid": user_id,
        "email": email,
        "iat": now,
        "exp": now + _session_ttl_seconds(),
    }
    if name:
        payload["name"] = name
    if picture:
        payload["picture"] = picture
    return jwt.encode(payload, _session_secret(), algorithm=_ALGORITHM)


def _verify_session_cookie(token: str) -> Optional[dict]:
    if public_auth.public_enabled():
        return public_auth.read_session(token)
    try:
        return jwt.decode(token, _session_secret(), algorithms=[_ALGORITHM])
    except jwt.PyJWTError as exc:
        logger.debug("session cookie verification failed: %s", exc)
        return None


def _validate_handoff_claims(
    payload: dict,
    *,
    expected_iss: str,
    expected_nonce: Optional[str],
) -> Optional[float]:
    if any(
        type(payload[k]) is not str or not payload[k] or len(payload[k]) > 2048
        for k in ("iss", "aud", "sub", "email", "nonce", "jti")
    ):
        return None
    if type(payload["iat"]) is not int or type(payload["exp"]) is not int:
        return None
    if payload["iss"] != expected_iss or payload["email_verified"] is not True:
        return None
    now = time.time()
    if not (payload["iat"] <= now + 10 and now < payload["exp"] and 0 < payload["exp"] - payload["iat"] <= 60):
        return None
    if expected_nonce is not None:
        if not isinstance(expected_nonce, str) or not expected_nonce:
            return None
        if not hmac.compare_digest(payload["nonce"], expected_nonce):
            return None
    return now


def _claim_handoff_jti(
    jti: str,
    exp: int,
    now: float,
    *,
    replays: dict[str, float],
    lock: threading.Lock,
) -> bool:
    with lock:
        for key in [k for k, expiry in replays.items() if expiry <= now]:
            del replays[key]
        if jti in replays or len(replays) >= _MAX_REPLAY_ENTRIES:
            return False
        replays[jti] = float(exp)
        return True


def verify_strict_handoff_jwt(
    token: str,
    *,
    secret: str,
    expected_iss: str,
    expected_aud: str,
    required_claims: tuple[str, ...] = _HANDOFF_REQUIRED_CLAIMS,
    expected_nonce: Optional[str] = None,
    replays: dict[str, float],
    lock: threading.Lock,
) -> Optional[dict]:
    """Decode and strictly verify an identity-broker handoff JWT."""
    try:
        payload = jwt.decode(
            token,
            secret,
            algorithms=[_ALGORITHM],
            issuer=expected_iss,
            audience=expected_aud,
            options={
                "require": list(required_claims),
                "strict_aud": True,
                "verify_iat": False,
            },
        )
    except jwt.PyJWTError as exc:
        logger.warning("handoff JWT verification failed: %s", exc)
        return None
    now = _validate_handoff_claims(payload, expected_iss=expected_iss, expected_nonce=expected_nonce)
    if now is None or not _claim_handoff_jti(
        payload["jti"], payload["exp"], now, replays=replays, lock=lock
    ):
        return None
    return payload


def verify_handoff_jwt(token: str, *, expected_nonce: Optional[str] = None) -> Optional[dict]:
    """Verify the broker's handoff JWT strictly: pinned HS256, full claim set,
    issuer/audience pinning, bounded 10s forward skew, optional constant-time
    nonce binding, and atomic single-use `jti` replay rejection."""
    if public_auth.public_enabled():
        return None  # Public handoffs must consume a browser-bound nonce.
    return verify_strict_handoff_jwt(
        token,
        secret=_handoff_secret(),
        expected_iss=identity_broker_url(),
        expected_aud=IDENTITY_APP,
        expected_nonce=expected_nonce,
        replays=_handoff_replays,
        lock=_handoff_lock,
    )


# ─── cookie I/O on Response objects ──────────────────────────────────────


def set_session_cookie(
    response: Response,
    request: Request,
    *,
    user_id: str,
    email: str,
    name: Optional[str] = None,
    picture: Optional[str] = None,
) -> None:
    """Issue the `__Host-gms_session` cookie (always Secure, HttpOnly, Path=/).
    Revokes any prior public-mode session on re-login."""
    if public_auth.public_enabled():
        prior = request.cookies.get(SESSION_COOKIE)
        if prior:
            public_auth.revoke_session(prior)
    response.set_cookie(
        SESSION_COOKIE,
        make_session_cookie(user_id=user_id, email=email, name=name, picture=picture),
        max_age=_session_ttl_seconds(),
        httponly=True,
        secure=True,
        samesite="lax",
        path="/",
    )


def clear_session_cookie(response: Response) -> None:
    response.delete_cookie(
        SESSION_COOKIE,
        path="/",
        secure=True,
        httponly=True,
        samesite="lax",
    )


# ─── user lookup / dependency ────────────────────────────────────────────


def _resolve_db_path(request: Request) -> Path:
    data_dir = getattr(request.app.state, "data_dir", None)
    if data_dir is None:
        data_dir = Path("data")
    return Path(data_dir) / "gmail_search.db"


def _lookup_user_by_id(db_path: Path, user_id: str) -> Optional[dict]:
    from gmail_search.store.db import get_connection

    conn = get_connection(db_path)
    try:
        return conn.execute("SELECT id, email, name FROM users WHERE id = %s", (user_id,)).fetchone()
    finally:
        conn.close()


def require_user(request: Request) -> Optional[User]:
    """FastAPI dependency: returns the verified `User` for this request
    or raises 401.

    When `GMAIL_MULTI_TENANT != "1"`: returns None unconditionally.
    Existing handlers should treat None as "system / sole user".
    """
    if not is_multi_tenant_enabled():
        return None

    cookie = request.cookies.get(SESSION_COOKIE)
    if not cookie:
        raise AuthError("not signed in")
    payload = _verify_session_cookie(cookie)
    if not payload:
        raise AuthError("session invalid or expired")

    email = str(payload.get("email") or "")
    user_id = str(payload.get("uid") or "")
    if not email or not user_id:
        raise AuthError("session missing required claims")

    # Re-check the allowlist on every request — uninvite (CLI delete or
    # env var change) takes effect immediately, no need to wait for
    # cookie expiry.
    db_path = _resolve_db_path(request)
    if not is_email_allowed(db_path, email):
        raise AuthError("email no longer allowed", status_code=403)

    row = _lookup_user_by_id(db_path, user_id)
    if not row:
        # The cookie verifies but the underlying users row was deleted
        # (e.g., `gmail-search delete-user`). Force a fresh sign-in.
        raise AuthError("session refers to a deleted user")
    return User(
        id=row["id"],
        email=row["email"],
        name=row["name"],
        picture=payload.get("picture"),
    )


# Generated ids are `u_` + `secrets.token_urlsafe(12)`, so base64url plus the
# prefix; the set below also admits an email, which other paths use.
_USER_ID_RE = re.compile(r"[A-Za-z0-9._@-]{1,128}")


def _checked_user_id(user_id: str) -> str:
    """Constrain a forwarded owner id to the shape ids actually have.

    The service-token path returns `X-User-Id` to its caller verbatim, and the
    value reaches places that build text rather than parameters — notably the
    LLM schema preamble in `server.py`, which splices the owner into SQL
    examples the model is told to copy. A quote there produces examples that
    break the very `WHERE user_id = '...'` scoping the preamble exists to
    enforce. Holding the service token is already high trust, so this is depth
    rather than the boundary, but the cost is one regex.
    """
    if not _USER_ID_RE.fullmatch(user_id or ""):
        raise AuthError("X-User-Id is not a well-formed owner id")
    return user_id


def require_user_id(request: Request) -> str:
    """FastAPI dependency: returns the user_id every per-user query
    should scope on. Three resolution paths:

    1. **Service-token + X-User-Id**: a trusted internal caller (the
       MCP server, identified by `Authorization: Bearer <admin token>`)
       passes `X-User-Id` to scope its tool calls to a particular
       user's data. Bypasses the cookie path because MCP doesn't have
       one. The service-token check is constant-time.
    2. **Multi-tenant signed-in user**: cookie-based, via require_user.
    3. **Single-pool fallback**: bootstrap user (legacy / multi-tenant off).
    """
    # 1. Service token? MCP server uses GMAIL_MCP_ADMIN_TOKEN to call
    #    /api/* endpoints on behalf of a session's user_id, sent via
    #    X-User-Id. This is the same trust model as the prior plan's
    #    INTERNAL_SERVICE_TOKEN — we reuse the MCP admin token to
    #    avoid a fourth secret.
    forwarded_uid = request.headers.get("x-user-id")
    if forwarded_uid:
        import hmac
        import os as _os

        expected = _os.environ.get("GMAIL_MCP_ADMIN_TOKEN") or ""
        raw_auth = request.headers.get(_AUTH_HEADER) or ""
        if expected and raw_auth.lower().startswith(_BEARER_PREFIX):
            presented = raw_auth[len(_BEARER_PREFIX) :].strip()
            if hmac.compare_digest(presented, expected):
                return _checked_user_id(forwarded_uid)
        # X-User-Id without a valid service token is a phishing attempt
        # — fail loud rather than silently downgrade to the cookie path.
        raise AuthError("X-User-Id requires a valid service token")

    # 2. Cookie path (multi-tenant on).
    user = require_user(request)
    if user is not None:
        return user.id

    # 3. Single-pool fallback.
    from gmail_search.store.db import get_connection

    db_path = _resolve_db_path(request)
    conn = get_connection(db_path)
    try:
        from gmail_search.auth.write_user import get_bootstrap_user_id

        return get_bootstrap_user_id(conn)
    finally:
        conn.close()


_DEFAULT_ADMIN_EMAILS = "scottmsilver@gmail.com"


def _admin_emails() -> set[str]:
    """Comma-separated list of emails who can hit /api/admin/* endpoints.
    Default = the single bootstrap user. Anything in this set can manage
    other users' sync daemons. Reads env on every call (cheap; lets you
    rotate without a restart)."""
    raw = os.environ.get("GMS_ADMIN_EMAILS", _DEFAULT_ADMIN_EMAILS)
    return {e.strip().lower() for e in raw.split(",") if e.strip()}


def is_admin_email(email: str | None) -> bool:
    if not email:
        return False
    return email.strip().lower() in _admin_emails()


def require_admin(request: Request) -> "User":
    """FastAPI dependency for /api/admin/* endpoints. Returns the
    authenticated User iff their email is in `GMS_ADMIN_EMAILS`. 401 if
    not signed in, 403 if signed in but not an admin. Service-token
    callers (MCP) are NOT considered admin — admin access is for the
    cookie/session path only, since admin actions are audit-relevant
    and we want to know which human did them.
    """
    user = require_user(request)
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="not signed in")
    if not is_admin_email(user.email):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="admin only")
    return user


def issue_handoff_jwt_for_test(
    *,
    email: str,
    name: Optional[str] = None,
    ttl_seconds: int = 60,
    sub: Optional[str] = None,
    nonce: Optional[str] = None,
    jti: Optional[str] = None,
    iss: Optional[str] = None,
    aud: str = IDENTITY_APP,
    email_verified: object = True,
    iat: Optional[int] = None,
) -> str:
    """Issue a handoff JWT compatible with `verify_handoff_jwt`. Tests
    use this to drive the /api/auth/callback flow without spinning up
    the actual broker."""
    now = int(time.time())
    issued_at = now if iat is None else iat
    payload: dict[str, object] = {
        "iss": iss if iss is not None else identity_broker_url(),
        "aud": aud,
        "sub": sub if sub is not None else f"sub:{normalize_email(email)}",
        "email": email,
        "email_verified": email_verified,
        "iat": issued_at,
        "exp": issued_at + ttl_seconds,
        "nonce": nonce if nonce is not None else secrets.token_urlsafe(32),
        "jti": jti if jti is not None else secrets.token_urlsafe(24),
    }
    if name:
        payload["name"] = name
    return jwt.encode(payload, _handoff_secret(), algorithm=_ALGORITHM)
