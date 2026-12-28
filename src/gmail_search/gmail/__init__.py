"""Gmail package helpers."""

from __future__ import annotations

GMAIL_THREAD_URL_PREFIX = "https://mail.google.com/mail/u/0/#all/"


def gmail_thread_url(thread_id: str | None) -> str:
    """Return a direct Gmail web URL for opening `thread_id`, or '' if empty."""
    tid = (thread_id or "").strip()
    return f"{GMAIL_THREAD_URL_PREFIX}{tid}" if tid else ""
