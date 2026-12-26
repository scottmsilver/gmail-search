"""Administrator-only: create or rotate the public backend's job-status login.

    DB_DSN=<administrator dsn> python -m gmail_search.gateway.provision_job_status --env-file <path>

Writes GMS_JOB_STATUS_DSN to the (0600) env file the public backend loads.
"""
from __future__ import annotations

import argparse
import os
import secrets
import stat
import tempfile
from pathlib import Path

import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo

from .job_status_reader import JOB_STATUS_COLUMNS, JOB_STATUS_ROLE, JobStatusCredential
from .provision import existing_login, harden_login, verify_reader_access

JOB_STATUS_ENV = 'GMS_JOB_STATUS_DSN'
_BINDING = 'gmail-search job status reader v1'


def provision_job_status_reader(conn, password: str) -> None:
    role = sql.Identifier(JOB_STATUS_ROLE)
    with conn.transaction():
        conn.execute('SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))', (JOB_STATUS_ROLE,))
        if not existing_login(conn, JOB_STATUS_ROLE, _BINDING):
            conn.execute(sql.SQL('CREATE ROLE {} NOLOGIN').format(role))
            conn.execute(sql.SQL('COMMENT ON ROLE {} IS {}').format(role, sql.Literal(_BINDING)))
        harden_login(conn, role)
        conn.execute(sql.SQL('GRANT SELECT ({}) ON public.job_progress TO {}').format(
            sql.SQL(', ').join(map(sql.Identifier, JOB_STATUS_COLUMNS)), role))
        verify_reader_access(conn, JOB_STATUS_ROLE, {'job_progress': JOB_STATUS_COLUMNS})
        conn.execute(sql.SQL('ALTER ROLE {} PASSWORD {}').format(role, sql.Literal(password)))


def reader_dsn(conn, password: str) -> str:
    """The reader's DSN for exactly the server and database `conn` is on."""
    dsn = make_conninfo(host=conn.info.host, port=conn.info.port, dbname=conn.info.dbname,
                        user=JOB_STATUS_ROLE, password=password)
    JobStatusCredential(dsn)
    return dsn


def write_env_value(path: Path, name: str, value: str) -> None:
    """Replace or append NAME="value" atomically in a private file of one-line assignments."""
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or info.st_uid != os.getuid():
        raise ValueError('The env file must be a private regular file owned by the current user')
    if any(character in value for character in '"\\\n'):
        raise ValueError('The value cannot be written to an env file unescaped')
    kept = [line for line in path.read_text().splitlines() if not line.startswith(name + '=')]
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name + '.')
    try:
        with os.fdopen(handle, 'w') as f:
            f.write('\n'.join([*kept, f'{name}="{value}"']) + '\n')
            os.fchmod(f.fileno(), stat.S_IMODE(info.st_mode))
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    except BaseException:
        os.unlink(temporary)
        raise


def main():
    parser = argparse.ArgumentParser(description='Provision the public job-status database login.')
    parser.add_argument('--env-file', type=Path, required=True)
    path = parser.parse_args().env_file
    admin_dsn, password = os.environ['DB_DSN'], secrets.token_urlsafe(48)
    # The file is written before the commit, under the role's lock: if it cannot
    # be, the old password stays valid and the running service keeps working.
    with psycopg.connect(admin_dsn, autocommit=True) as conn, conn.transaction():
        provision_job_status_reader(conn, password)
        write_env_value(path, JOB_STATUS_ENV, reader_dsn(conn, password))
    print(f'Provisioned {JOB_STATUS_ROLE}; wrote {JOB_STATUS_ENV} to {path}')


if __name__ == '__main__':
    main()
