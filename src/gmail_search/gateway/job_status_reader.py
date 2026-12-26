"""Read-only view of one owner's daemon rows, for the public settings page.

`job_progress` has no user_id column and holds every tenant's rows, so the
per-owner analytical readers must not see it. This uses its own login, which can
read that one table and nothing else, and asks only for the owner's exact keys.
"""
from __future__ import annotations

import asyncio
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import psycopg
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import dict_row

from gmail_search.job_status import DAEMON_JOB_IDS, daemon_status, enrich_with_eta, user_job_id

JOB_STATUS_ROLE = 'gms_job_status_reader'
JOB_STATUS_COLUMNS = ('job_id', 'stage', 'status', 'total', 'completed', 'start_completed',
                      'detail', 'started_at', 'updated_at', 'pid')
_UI_DAEMONS = ('frontfill', 'backfill', 'summarize')
_DEADLINE_SECONDS = 5
_CONCURRENCY = 2


@dataclass(frozen=True)
class JobStatusCredential:
    dsn: str = field(repr=False)

    def __post_init__(self):
        try:
            parsed = conninfo_to_dict(self.dsn)
        except Exception:
            raise ValueError('Invalid job status connection configuration') from None
        if parsed.get('user') != JOB_STATUS_ROLE:
            raise ValueError('Job status login is not the dedicated reader')
        if parsed.get('service') or parsed.get('options'):
            raise ValueError('Job status connections cannot override server settings')


def _without_pid(view):
    """Process ids are only needed server-side, to tell a live daemon from a stale row."""
    return {**view, 'pid': None}


def _disk(path):
    usage = shutil.disk_usage(path)
    return {'total_bytes': usage.total, 'used_bytes': usage.used, 'free_bytes': usage.free}


class JobStatusReader:
    def __init__(self, credential: JobStatusCredential, *, disk_path: Path):
        self._credential, self._disk_path = credential, disk_path
        self._slots = asyncio.Semaphore(_CONCURRENCY)

    async def _rows(self, owner):
        keys = [user_job_id(key, owner) for key in DAEMON_JOB_IDS]
        async with await psycopg.AsyncConnection.connect(self._credential.dsn, autocommit=True,
                connect_timeout=3, application_name='gms-job-status', row_factory=dict_row) as conn:
            cursor = await conn.execute(
                f"SELECT {', '.join(JOB_STATUS_COLUMNS)} FROM public.job_progress "
                'WHERE job_id = ANY(%s) ORDER BY updated_at DESC', (keys,))
            return await cursor.fetchall()

    async def status(self, owner: str) -> dict:
        """The owner API's /api/jobs/running shape, plus `read_only`."""
        try:
            async with asyncio.timeout(_DEADLINE_SECONDS), self._slots:
                rows = await self._rows(owner)
        except (psycopg.Error, TimeoutError):
            # A driver error can carry the connection string; do not chain it.
            raise RuntimeError('Job status is unavailable') from None
        by_id = {row['job_id']: row for row in rows}
        jobs = [_without_pid(enrich_with_eta(row)) for row in rows]
        return {
            'read_only': True,
            'running': [job for job in jobs if job['status'] == 'running'],
            'recent': jobs,
            'disk': _disk(self._disk_path),
            **{key: _without_pid(daemon_status(by_id.get(user_job_id(key, owner)), user_job_id(key, owner)))
               for key in _UI_DAEMONS},
        }
