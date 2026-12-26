"""Views over `job_progress` rows, shared by the owner API and the public backend.

Pure functions over a row dict, except `pid_cmdline_matches`, which reads /proc.
"""
from __future__ import annotations

from datetime import datetime, timezone

# A daemon whose heartbeat is older than this is not running on that evidence alone.
DAEMON_STALE_SECONDS = 90

# UI key -> `job_progress.job_id` prefix; a row's key is "<prefix>:<user_id>".
DAEMON_JOB_IDS = {
    "frontfill": "watch",
    "backfill": "update",
    "summarize": "summarize",
    "reindex": "reindex",
}


def user_job_id(job_key: str, user_id: str) -> str:
    return f"{DAEMON_JOB_IDS[job_key]}:{user_id}"


def pid_cmdline_matches(pid: int | None, *needles: str) -> bool:
    """True iff /proc/<pid> exists, isn't a zombie, and its cmdline
    contains every needle. Guards os.kill against PID reuse / stale
    job_progress rows that point at a PID since recycled by an
    unrelated process running as this same user."""
    if not pid:
        return False
    try:
        with open(f"/proc/{int(pid)}/cmdline", "rb") as f:
            cmdline = f.read().replace(b"\x00", b" ").decode("utf-8", "replace")
    except (FileNotFoundError, ProcessLookupError, ValueError, PermissionError):
        return False
    return bool(cmdline) and all(n in cmdline for n in needles)


def _age_seconds(timestamp: str | None) -> float | None:
    try:
        when = datetime.fromisoformat(timestamp)
    except (ValueError, TypeError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - when).total_seconds()


def daemon_status(row: dict | None, job_id: str) -> dict:
    """Liveness view of one daemon's row: {running, pid, age_seconds, stage, detail}.

    A fresh heartbeat alone under-reports liveness: the backfill's URL-crawl
    phase can wait up to 300s per blocked link, so its heartbeat goes stale
    while the process is very much alive. It counts as running if the heartbeat
    is fresh OR the recorded PID is still the live daemon (matched by cmdline).
    """
    if not row:
        return {"running": False, "pid": None, "age_seconds": None, "stage": "", "detail": ""}
    age = _age_seconds(row.get("updated_at"))
    pid = row.get("pid")
    fresh = age is not None and age < DAEMON_STALE_SECONDS
    # The "supervisor" row's argv says "supervise".
    needle = "supervise" if job_id == "supervisor" else job_id.split(":", 1)[0]
    running = row.get("status") == "running" and (fresh or pid_cmdline_matches(pid, needle))
    return {
        "running": bool(running),
        "pid": int(pid) if pid else None,
        "age_seconds": round(age, 1) if age is not None else None,
        "stage": row.get("stage") or "",
        "detail": row.get("detail") or "",
    }


def enrich_with_eta(job: dict) -> dict:
    """Add `rate_per_sec` + `eta_seconds` to a running job when enough signal
    exists. Works off the `start_completed` baseline recorded at job start, so
    the rate is meaningful from the very first poll."""
    if job["status"] != "running" or job["total"] <= 0:
        return job
    delta = job["completed"] - (job.get("start_completed") or 0)
    elapsed = _age_seconds(job["started_at"])
    if delta <= 0 or elapsed is None or elapsed < 5:  # too little signal early on
        return job
    rate = delta / elapsed
    remaining = max(0, job["total"] - job["completed"])
    return {**job, "rate_per_sec": round(rate, 3), "eta_seconds": round(remaining / rate)}
