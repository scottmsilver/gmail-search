"""Gmail credentials — broker-only.

Pivoted from `InstalledAppFlow.run_local_server` (which opens a browser
on the host — useless for a multi-user web app) to the silver-oauth
broker. Each user's Google OAuth refresh token lives broker-side; we
fetch a fresh access token via `broker /token?email=&scope=...` on
each call. No tokens stored locally, no per-app OAuth client, no
encryption-at-rest concern.

The legacy `data/token.json` / `InstalledAppFlow` path has been
removed: the broker is the sole credential store. Connect a Gmail
account via `/api/auth/connect-gmail`.
"""

from __future__ import annotations

import logging
import os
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
# Drive-doc enrichment path) is requested at /api/auth/connect-gmail
# time so most users grant it, but if Google's consent flow only
# returns gmail.readonly we don't want the whole connection to be
# considered "broken." The drive path is optional; gmail is not.
_BROKER_SCOPE = "gmail.readonly"


def _broker_url() -> Optional[str]:
    return os.environ.get("SILVER_OAUTH_BROKER_URL")


def _broker_bearer() -> Optional[str]:
    return os.environ.get("SILVER_OAUTH_BEARER")


def _broker_credentials_for(email: str, *, scope: str = _BROKER_SCOPE) -> Optional[Credentials]:
    """Fetch a fresh Gmail access token via the broker's `/token`
    endpoint. Returns None when the broker isn't configured or doesn't
    have tokens for this email yet."""
    if scope not in ("gmail.readonly", "drive.readonly"):
        raise ValueError("Unsupported Google read scope")
    base = _broker_url()
    bearer = _broker_bearer()
    if not base or not bearer:
        return None
    try:
        r = requests.get(
            f"{base.rstrip('/')}/token",
            params={"email": email, "scope": scope},
            headers={"Authorization": f"Bearer {bearer.strip()}"},
            timeout=15,
        )
    except requests.RequestException as exc:
        logger.warning("broker /token request failed for %s: %s", email, exc)
        return None
    if r.status_code == 404:
        # User hasn't connected Gmail (yet). Caller decides whether to
        # fall back to legacy token.json.
        return None
    if r.status_code == 403:
        raise PermissionError(f"broker says scope {scope!r} not granted for {email}")
    if r.status_code != 200:
        logger.error("broker /token returned %d for %s", r.status_code, email)
        return None
    payload = r.json()
    token = payload.get("access_token")
    if not token:
        return None
    # Broker returns short-lived access tokens; we don't ask for the
    # refresh token (broker keeps it). Each call fetches fresh.
    # The broker validates the named scope before returning 200. Annotate only
    # that verified grant, rather than every scope the app requested at login.
    return Credentials(token=token, scopes=["https://www.googleapis.com/auth/" + scope])


def get_credentials(data_dir: Path, *, email: Optional[str] = None, scope: str = _BROKER_SCOPE) -> Credentials:
    """Resolve Google API credentials for `email` via the silver-oauth
    broker — the sole credential store. Fetches a fresh short-lived
    access token per call; the refresh token never leaves the broker.

    `email` defaults to the `GMS_BOOTSTRAP_EMAIL` env var so daemon
    callers (`gmail-search update --loop` etc.) can switch which user's
    mail they sync without code changes — set the env var, run the
    daemon, done. Same env var the write path uses, so DB writes land
    under that user's user_id.

    `data_dir` is retained for call-site compatibility (the removed
    local-token path used it) but is no longer read.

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
    creds = _broker_credentials_for(email, scope=scope)
    if creds is None:
        raise RuntimeError(
            f"No Gmail credentials for {email} from the broker. Either the broker "
            "is not configured (SILVER_OAUTH_BROKER_URL / SILVER_OAUTH_BEARER), or "
            "the user hasn't connected Gmail via /api/auth/connect-gmail."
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
