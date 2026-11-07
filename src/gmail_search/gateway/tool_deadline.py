"""Execution bounds for JSON mail requests, inside the guest's 10s timer.

Queueing is guest-owned under a separate 30s batch budget. Raw byte transfers
retain their independent 30s bound and are never automatically replayed.
"""
import asyncio

TOOL_DEADLINE_SECONDS = 9.0
# Publication runs after the service settles, so it gets a little longer.
PUBLICATION_MARGIN_SECONDS = 0.5


def tool_deadline():
    return asyncio.get_running_loop().time() + TOOL_DEADLINE_SECONDS


def publication_deadline():
    return tool_deadline() + PUBLICATION_MARGIN_SECONDS
