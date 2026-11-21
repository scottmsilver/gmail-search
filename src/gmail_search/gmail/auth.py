"""Gmail credentials — v1 broker (`POST /v1/gmail/token`).

Pivoted from `InstalledAppFlow.run_local_server` (which opens a browser
on the host — useless for a multi-user web app) to the silver-oauth
broker. Each user's Google OAuth refresh token lives broker-side; we
fetch a fresh access token via `POST /v1/gmail/token` on each call.
No tokens stored locally, no per-app OAuth client, no encryption-at-rest
concern.

The legacy `data/token.json` / `InstalledAppFlow` path has been
removed: the broker is the sole credential store.
"""

from __future__ import annotations

import logging
import os
import sqlite3
from pathlib import Path
from typing import Optional

import requests
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build

logger = logging.getLogger(__name__)

# Gmail is the core read scope. `drive.readonly` is required for the
# Drive enrichment path (fetching linked Google Docs/Sheets/Slides by
# body-scanning for drive.google.com URLs).
SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/drive.readonly",
]

# Broker scope used for the "is this user connected" probe and for
# fetching access tokens at sync time. We ask for just `gmail.readonly`
# — the core requirement. `drive.readonly` (used by the URL-crawler /
# Drive-doc enrichment path) is requested during Gmail consent
# so most users grant it, but if Google's consent flow only
# returns gmail.readonly we don't want the whole connection to be
# considered "broken." The drive path is optional; gmail is not.
_BROKER_SCOPE = "gmail.readonly"


def _broker_url() -> Optional[str]:
    return os.environ.get("SILVER_OAUTH_BROKER_URL")


def _broker_bearer() -> Optional[str]:
    return os.environ.get("SILVER_OAUTH_BEARER")


def _positive_generation(raw: str, default: int = 1) -> Optional[int]:
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if value >= 1 else None


def _read_invited_sqlite_binding(db_file: Path, email: str) -> Optional[dict[str, object]]:
    conn = None
    try:
        conn = sqlite3.connect(db_file)
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT i.owner_id, i.google_subject, "
            "c.invitation_generation, c.credential_generation "
            "FROM identities i "
            "JOIN gmail_connections c ON c.owner_id = i.owner_id "
            "WHERE lower(i.email) = lower(?) AND c.connected = 1",
            (email.strip(),),
        ).fetchone()
    except sqlite3.Error as exc:
        logger.warning("failed to read invited identities sqlite for %s: %s", email, exc)
        return None
    finally:
        if conn is not None:
            conn.close()
    if row is None or not row["owner_id"] or not row["google_subject"]:
        return None
    inv_gen, cred_gen = int(row["invitation_generation"]), int(row["credential_generation"])
    if inv_gen < 1 or cred_gen < 1:
        return None
    return {
        "owner_id": str(row["owner_id"]),
        "subject": str(row["google_subject"]),
        "invitation_generation": inv_gen,
        "credential_generation": cred_gen,
    }


def _load_invited_runtime_config(config_path: str, *, source_label: str):
    from gmail_search.invited_config import ConfigError, load_runtime_config

    try:
        return load_runtime_config(config_path)
    except (ConfigError, OSError) as exc:
        logger.warning("failed to load %s: %s", source_label, exc)
        return None


def _binding_from_invited_config(
    config_path: str,
    email: str,
    *,
    expected_origin: Optional[str] = None,
    source_label: str = "GMS_INVITED_CONFIG",
) -> Optional[tuple[str, str, dict[str, object]]]:
    config = _load_invited_runtime_config(config_path, source_label=source_label)
    if config is None:
        return None
    if expected_origin and config.broker.origin.rstrip("/") != expected_origin.rstrip("/"):
        return None
    db_file = config.state_dir / "identities.sqlite"
    if not db_file.exists():
        return None
    binding = _read_invited_sqlite_binding(db_file, email)
    if binding is None:
        return None
    return config.broker.origin, config.broker.bearer, binding


def _default_invited_binding(
    email: str, base: Optional[str]
) -> Optional[tuple[str, str, dict[str, object]]]:
    try:
        default_cfg = Path.home() / ".config/gmail-search/invited-runtime.json"
        if not default_cfg.is_file():
            return None
    except (OSError, RuntimeError):
        return None
    return _binding_from_invited_config(
        str(default_cfg),
        email,
        expected_origin=base,
        source_label="default invited-runtime.json",
    )


def _binding_from_users_db(email: str, *, data_dir: Optional[Path] = None) -> Optional[tuple[str, str]]:
    from gmail_search.store.db import get_connection

    db_path = (data_dir or Path("data")) / "gmail_search.db"
    conn = None
    try:
        conn = get_connection(db_path)
        row = conn.execute(
            "SELECT id, google_sub FROM users WHERE lower(email) = lower(%s)",
            (email.strip(),),
        ).fetchone()
    except Exception as exc:
        logger.debug("users lookup unavailable for %s: %s", email, exc)
        return None
    finally:
        if conn is not None:
            conn.close()
    if row is None or not row["id"] or not row["google_sub"]:
        return None
    return str(row["id"]), str(row["google_sub"])


def _resolve_env_or_users_v1_target(
    email: str,
    base: Optional[str],
    owner_id: str,
    subject: str,
    *,
    data_dir: Optional[Path] = None,
) -> Optional[tuple[str, str, dict[str, object]]]:
    bearer = _broker_bearer()
    if not base or not bearer:
        return None
    if not owner_id or not subject:
        pair = _binding_from_users_db(email, data_dir=data_dir)
        if pair is None:
            return None
        owner_id = owner_id or pair[0]
        subject = subject or pair[1]
    inv_gen = _positive_generation((os.environ.get("GMS_V1_INVITATION_GENERATION") or "").strip())
    cred_gen = _positive_generation((os.environ.get("GMS_V1_CREDENTIAL_GENERATION") or "").strip())
    if inv_gen is None or cred_gen is None:
        return None
    return (
        base,
        bearer,
        {
            "owner_id": owner_id,
            "subject": subject,
            "invitation_generation": inv_gen,
            "credential_generation": cred_gen,
        },
    )


def _resolve_v1_target(
    email: str, *, data_dir: Optional[Path] = None
) -> Optional[tuple[str, str, dict[str, object]]]:
    config_path = (os.environ.get("GMS_INVITED_CONFIG") or "").strip()
    if config_path:
        return _binding_from_invited_config(config_path, email)
    base = _broker_url()
    owner_id = (os.environ.get("GMS_V1_OWNER_ID") or "").strip()
    subject = (os.environ.get("GMS_V1_GOOGLE_SUBJECT") or "").strip()
    if not owner_id and not subject:
        discovered = _default_invited_binding(email, base)
        if discovered is not None:
            return discovered
    return _resolve_env_or_users_v1_target(email, base, owner_id, subject, data_dir=data_dir)


def _post_v1_token(
    base: str, bearer: str, binding: dict[str, object], email: str, scope: str
) -> Optional[dict]:
    endpoint = base.rstrip("/") + "/v1/gmail/token"
    try:
        r = requests.post(
            endpoint,
            json=binding,
            headers={
                "Authorization": f"Bearer {bearer.strip()}",
                "Accept-Encoding": "identity",
            },
            timeout=15,
        )
    except requests.RequestException as exc:
        logger.warning("broker POST /v1/gmail/token request failed for %s: %s", email, exc)
        return None
    if r.status_code == 404:
        return None
    if r.status_code == 403:
        raise PermissionError(f"broker says scope {scope!r} not granted for {email}")
    if r.status_code != 200:
        logger.error("broker POST /v1/gmail/token returned %d for %s", r.status_code, email)
        return None
    try:
        payload = r.json()
    except (ValueError, TypeError):
        return None
    return payload if isinstance(payload, dict) else None


def _credentials_from_token_payload(payload: dict, email: str, scope: str) -> Optional[Credentials]:
    token = payload.get("access_token")
    if not isinstance(token, str) or not token or any(ord(c) < 33 or ord(c) > 126 for c in token):
        return None
    granted = payload.get("scope")
    granted_scopes = granted.split() if isinstance(granted, str) else []
    expected_scope = "https://www.googleapis.com/auth/" + scope
    if expected_scope not in granted_scopes:
        raise PermissionError(f"broker token missing scope {scope!r} for {email}")
    return Credentials(token=token, scopes=[expected_scope])


def _broker_credentials_for(
    email: str,
    *,
    scope: str = _BROKER_SCOPE,
    data_dir: Optional[Path] = None,
) -> Optional[Credentials]:
    """Fetch a fresh Gmail access token via the v1 broker's
    `POST /v1/gmail/token` endpoint. Returns None when the broker or
    account binding isn't configured or doesn't have tokens yet."""
    if scope not in ("gmail.readonly", "drive.readonly"):
        raise ValueError("Unsupported Google read scope")
    resolved = _resolve_v1_target(email, data_dir=data_dir)
    if resolved is None:
        return None
    base, bearer, binding = resolved
    payload = _post_v1_token(base, bearer, binding, email, scope)
    if payload is None:
        return None
    return _credentials_from_token_payload(payload, email, scope)


def get_credentials(data_dir: Path, *, email: Optional[str] = None, scope: str = _BROKER_SCOPE) -> Credentials:
    """Resolve Google API credentials for `email` via the silver-oauth
    broker — the sole credential store. Fetches a fresh short-lived
    access token per call; the refresh token never leaves the broker.

    `email` defaults to the `GMS_BOOTSTRAP_EMAIL` env var so daemon
    callers (`gmail-search update --loop` etc.) can switch which user's
    mail they sync without code changes — set the env var, run the
    daemon, done. Same env var the write path uses, so DB writes land
    under that user's user_id.

    `data_dir` is retained for call-site compatibility (and fallback DB
    lookup context).

    Raises `RuntimeError` when no email can be resolved or the broker
    has no credentials for it (broker unconfigured, or the user hasn't
    connected Gmail). May raise `PermissionError` when the broker
    reports a missing scope. Callers' retry loops treat these the same
    way they did the previous `FileNotFoundError`.
    """
    if email is None:
        email = os.environ.get("GMS_BOOTSTRAP_EMAIL")
    if not email:
        raise RuntimeError(
            "No email to resolve Gmail credentials for — pass --email or set "
            "GMS_BOOTSTRAP_EMAIL. Credentials come from the silver-oauth broker."
        )
    creds = _broker_credentials_for(email, scope=scope, data_dir=data_dir)
    if creds is None:
        raise RuntimeError(
            f"No Gmail credentials for {email} from the broker. Either the broker "
            "is not configured (GMS_INVITED_CONFIG or SILVER_OAUTH_BROKER_URL / SILVER_OAUTH_BEARER), "
            "or the user hasn't connected Gmail."
        )
    return creds


def build_gmail_service(data_dir: Path, *, email: Optional[str] = None):
    creds = get_credentials(data_dir, email=email)
    return build("gmail", "v1", credentials=creds)


def classify_credential_error(exc: BaseException) -> Optional[str]:
    """Map a sync exception to a credential-health reason, or None when it's not
    a credential/scope failure. Lets the watch loop surface a loud 'reconnect
    Gmail' state instead of silently reporting 'no new messages' (the failure
    mode that hid a 3-day ingestion outage behind an expired/scope-stripped token)."""
    s = str(exc).lower()
    if isinstance(exc, PermissionError):
        return "gmail_scope_missing"
    if "insufficientpermissions" in s or "insufficient authentication scopes" in s or "insufficient permission" in s:
        return "gmail_scope_missing"
    if "invalid_grant" in s or "expired or revoked" in s:
        return "credentials_revoked"
    if "no gmail credentials" in s or "connect-gmail" in s or "hasn't connected gmail" in s:
        return "not_connected"
    return None


# Human-readable, action-oriented hints per reason (shown in logs + admin console).
CREDENTIAL_HINTS = {
    "gmail_scope_missing": "reconnect Gmail — token is missing the gmail.readonly scope",
    "credentials_revoked": "reconnect Gmail — token expired or was revoked",
    "not_connected": "connect Gmail via /api/auth/connect-gmail",
}


def record_credential_health(conn, user_id: str, status: str, reason: Optional[str] = None) -> None:
    """Persist Gmail credential health (status: 'healthy' | 'unhealthy') under
    sync_state so a silent 403/invalid_grant becomes visible. Preserves the
    original `since` timestamp across consecutive failures."""
    import json
    from datetime import datetime, timezone

    from gmail_search.store.queries import get_sync_state, set_sync_state

    key = f"gmail_health:{user_id}"
    now = datetime.now(timezone.utc).isoformat()
    since = now
    prev = get_sync_state(conn, key)
    if prev:
        try:
            p = json.loads(prev)
            if p.get("status") == "unhealthy" and status == "unhealthy":
                since = p.get("since", now)
        except (ValueError, TypeError):
            pass
    set_sync_state(conn, key, json.dumps({"status": status, "reason": reason, "since": since, "updated": now}))
    conn.commit()


def get_credential_health(conn, user_id: str) -> Optional[dict]:
    """Read the persisted Gmail credential health for a user, or None."""
    import json

    from gmail_search.store.queries import get_sync_state

    raw = get_sync_state(conn, f"gmail_health:{user_id}")
    if not raw:
        return None
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return None
