"""The public settings page's job status: session-bound, owner-scoped, one-table login."""
import asyncio
import os
import secrets
from types import SimpleNamespace

import psycopg
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo
from test_invited_run_routes import app_state, headers  # noqa: F401

from gmail_search.gateway import provision_job_status as provision
from gmail_search.gateway.job_status_reader import JOB_STATUS_ROLE, JobStatusCredential, JobStatusReader


def _client(state, status):
    from gmail_search.auth.job_routes import create_job_router

    app = FastAPI()
    app.include_router(create_job_router(state.identities, SimpleNamespace(status=status)))
    return TestClient(app)


def test_route_requires_a_session_and_uses_its_owner(app_state):  # noqa: F811
    async def status(owner):
        return {"owner": owner}

    with _client(app_state, status) as client:
        assert client.get("/api/jobs/running").status_code == 401
        assert client.get("/api/jobs/running?owner_id=bob", headers=headers(app_state)).status_code == 400
        for name in ("alice", "bob"):
            answer = client.get("/api/jobs/running", headers=headers(app_state, name))
            assert answer.json() == {"owner": app_state.accounts[name].owner_id}
        for path in ("/api/jobs/backfill", "/api/jobs/backfill/stop"):
            assert client.post(path, headers=headers(app_state)).status_code == 404


def test_route_discards_the_answer_when_the_session_is_revoked_mid_read(app_state):  # noqa: F811
    async def status(owner):
        app_state.identities.revoke_session(app_state.tokens["alice"])
        return {"detail": "PRIVATE"}

    with _client(app_state, status) as client:
        answer = client.get("/api/jobs/running", headers=headers(app_state))
    assert answer.status_code == 401 and "PRIVATE" not in answer.text


def test_route_reports_an_unavailable_database_as_503(app_state):  # noqa: F811
    async def status(owner):
        raise RuntimeError("dsn password")

    with _client(app_state, status) as client:
        answer = client.get("/api/jobs/running", headers=headers(app_state))
    assert answer.status_code == 503 and "password" not in answer.text


@pytest.mark.parametrize("dsn", ["", "user=postgres", f"user={JOB_STATUS_ROLE} options='-c x=y'", "not a dsn"])
def test_credential_accepts_only_the_dedicated_login(dsn):
    with pytest.raises(ValueError):
        JobStatusCredential(dsn)


def test_runtime_survives_a_missing_or_bad_login(monkeypatch, tmp_path):
    from gmail_search.invited_runtime import job_status_from_env

    monkeypatch.delenv("GMS_JOB_STATUS_DSN", raising=False)
    assert job_status_from_env(tmp_path) is None
    monkeypatch.setenv("GMS_JOB_STATUS_DSN", "user=postgres")
    assert job_status_from_env(tmp_path) is None


def test_env_value_is_replaced_in_a_private_file(tmp_path):
    path = tmp_path / "service.env"
    path.write_text("KEEP=1\nNAME=old\n")
    path.chmod(0o600)
    provision.write_env_value(path, "NAME", "new value")
    assert path.read_text() == 'KEEP=1\nNAME="new value"\n'
    assert path.stat().st_mode & 0o777 == 0o600
    with pytest.raises(ValueError):
        provision.write_env_value(path, "NAME", 'quo"te')
    path.chmod(0o644)
    with pytest.raises(ValueError):
        provision.write_env_value(path, "NAME", "x")


@pytest.fixture
def job_database():
    dsn = os.environ.get("GMS_GATEWAY_TEST_DSN")
    if not dsn:
        pytest.skip("Set GMS_GATEWAY_TEST_DSN for isolated synthetic PostgreSQL tests")
    name = "gms_jobs_test_" + secrets.token_hex(8)
    identifier, role = sql.Identifier(name), sql.Identifier(JOB_STATUS_ROLE)
    target = make_conninfo(**{**conninfo_to_dict(dsn), "dbname": name})
    with psycopg.connect(dsn, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {} TEMPLATE template0").format(identifier))
        admin.execute(sql.SQL("REVOKE TEMP ON DATABASE {} FROM PUBLIC").format(identifier))
    try:
        with psycopg.connect(target, autocommit=True) as conn:
            conn.execute("CREATE TABLE public.messages (id text, body_text text)")
            conn.execute("""CREATE TABLE public.job_progress (job_id text PRIMARY KEY, stage text, status text,
                total bigint, completed bigint, start_completed bigint, detail text, started_at text,
                updated_at text, pid bigint)""")
            for job_id in ("watch:alice", "update:alice", "watch:bob", "crawl_urls", "watch:alice2"):
                conn.execute("""INSERT INTO public.job_progress VALUES (%s,'sync','running',10,5,0,%s,
                    (now()-interval '60 s')::text, now()::text, 4242)""", (job_id, "detail of " + job_id))
            yield target, conn
    finally:
        with psycopg.connect(dsn, autocommit=True) as admin:
            admin.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(identifier))
            admin.execute(sql.SQL("DROP ROLE IF EXISTS {}").format(role))


def _provisioned(target, conn):
    password = secrets.token_urlsafe(40)
    provision.provision_job_status_reader(conn, password)
    return provision.reader_dsn(conn, password)


def _run_command(monkeypatch, target, path):
    monkeypatch.setenv("DB_DSN", target)
    monkeypatch.setattr("sys.argv", ["provision_job_status", "--env-file", str(path)])
    provision.main()
    return path.read_text().split('"')[1]


def test_a_failed_env_write_keeps_the_previous_password_valid(job_database, tmp_path, monkeypatch):
    target, _ = job_database
    path = tmp_path / "service.env"
    path.touch(mode=0o600)
    dsn = _run_command(monkeypatch, target, path)
    path.chmod(0o644)
    with pytest.raises(ValueError):
        _run_command(monkeypatch, target, path)
    with psycopg.connect(dsn) as reader:
        assert reader.execute("SELECT count(job_id) FROM public.job_progress").fetchone() == (5,)


def test_reader_returns_only_the_owners_rows_without_pids(job_database, tmp_path):
    target, conn = job_database
    _provisioned(target, conn)
    dsn = _provisioned(target, conn)  # rotation keeps working
    result = asyncio.run(JobStatusReader(JobStatusCredential(dsn), disk_path=tmp_path).status("alice"))
    assert {job["job_id"] for job in result["recent"]} == {"watch:alice", "update:alice"}
    assert result["read_only"] is True and result["disk"]["total_bytes"] > 0
    assert result["frontfill"]["running"] is True and result["summarize"]["running"] is False
    assert "4242" not in str(result) and "bob" not in str(result)


def test_login_can_read_job_progress_and_nothing_else(job_database):
    target, conn = job_database
    with psycopg.connect(_provisioned(target, conn), autocommit=True) as reader:
        assert reader.execute("SELECT count(job_id) FROM public.job_progress").fetchone() == (5,)
        for statement in ("SELECT 1 FROM public.messages", "UPDATE public.job_progress SET status='stopped'",
                          "DELETE FROM public.job_progress"):
            with pytest.raises((psycopg.errors.InsufficientPrivilege, psycopg.errors.ReadOnlySqlTransaction)):
                reader.execute(statement)
        reader.execute("SET default_transaction_read_only=off")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            reader.execute("UPDATE public.job_progress SET status='stopped'")


def test_provisioning_rolls_back_when_the_login_would_see_mail(job_database):
    _, conn = job_database
    conn.execute("GRANT SELECT ON public.messages TO PUBLIC")
    with pytest.raises(ValueError, match="messages"):
        provision.provision_job_status_reader(conn, "x" * 43)
    assert conn.execute("SELECT 1 FROM pg_roles WHERE rolname=%s", (JOB_STATUS_ROLE,)).fetchone() is None
