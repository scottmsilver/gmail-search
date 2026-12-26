"""Shared daemon-liveness and ETA views."""
import os
from datetime import datetime, timedelta, timezone

import pytest

from gmail_search.job_status import daemon_status, enrich_with_eta


def _row(age=0, **overrides):
    now = datetime.now(timezone.utc)
    return {"job_id": "watch:u1", "stage": "sync", "status": "running", "total": 100, "completed": 60,
            "start_completed": 10, "detail": "d", "pid": None,
            "started_at": (now - timedelta(seconds=100)).isoformat(),
            "updated_at": (now - timedelta(seconds=age)).isoformat(), **overrides}


@pytest.mark.parametrize("row,expected", [
    (None, False),
    (_row(), True),
    (_row(age=600), False),
    (_row(status="stopped"), False),
    (_row(updated_at="garbage"), False),
])
def test_liveness_follows_the_heartbeat(row, expected):
    assert daemon_status(row, "watch:u1")["running"] is expected


def test_stale_heartbeat_with_live_matching_process_still_counts():
    row = _row(age=600, pid=os.getpid())
    assert daemon_status(row, "python:u1")["running"] is True
    assert daemon_status(row, "no-such-program:u1")["running"] is False


def test_eta_uses_progress_since_the_baseline():
    job = enrich_with_eta(_row())
    assert job["rate_per_sec"] == pytest.approx(0.5, abs=0.02)
    assert job["eta_seconds"] == pytest.approx(80, abs=2)


@pytest.mark.parametrize("overrides", [{"status": "done"}, {"total": 0}, {"completed": 10}, {"started_at": "bad"}])
def test_eta_is_omitted_without_enough_signal(overrides):
    assert "eta_seconds" not in enrich_with_eta(_row(**overrides))
