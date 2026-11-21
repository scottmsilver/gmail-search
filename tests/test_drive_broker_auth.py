"""Broker v1 token requests (`POST /v1/gmail/token`) and scope verification."""
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from gmail_search.auth.invited_broker import BoundGmailBroker, BrokerUnavailable
from gmail_search.gateway.database import reader_role
from gmail_search.gateway.partition_profiles import TEXT_OWNER_PARTITIONS_V1
from gmail_search.gateway.search_reader import search_role
from gmail_search.gateway.writer import application_writer_role
from gmail_search.gmail import auth, drive


def _v1_env(monkeypatch):
    monkeypatch.delenv('GMS_INVITED_CONFIG', raising=False)
    monkeypatch.setenv('SILVER_OAUTH_BROKER_URL', 'https://broker.example')
    monkeypatch.setenv('SILVER_OAUTH_BEARER', 'host-only')
    monkeypatch.setenv('GMS_V1_OWNER_ID', 'owner-1')
    monkeypatch.setenv('GMS_V1_GOOGLE_SUBJECT', 'sub-1')
    monkeypatch.setenv('GMS_V1_INVITATION_GENERATION', '2')
    monkeypatch.setenv('GMS_V1_CREDENTIAL_GENERATION', '3')


def _invited_runtime_config(
    tmp_path: Path, *, cfg_path: Path | None = None
) -> tuple[Path, Path]:
    state = tmp_path / 'state'
    state.mkdir(mode=0o700, exist_ok=True)
    state.chmod(0o700)
    owner = 'owner-a'
    dsn = lambda role, pw: f'dbname=mail user={role} password={pw} host=127.0.0.1'
    payload = {
        'version': 1,
        'state_dir': str(state),
        'attachment_root': str(tmp_path / 'attachments'),
        'release': {'store_id': 'mail-store', 'release_epoch': 7},
        'worker': {
            'host': 'worker.internal',
            'port': 22092,
            'private_key': str(tmp_path / 'id_ed25519'),
            'known_hosts': str(tmp_path / 'known_hosts'),
        },
        'broker': {
            'origin': 'https://broker.internal',
            'bearer': 'broker-bearer-secret-0123456789abcdef',
            'signing_secret': 'broker-signing-secret-fedcba9876543210',
        },
        'provider': {
            'anthropic_key': 'anthropic-key-secret',
            'gemini_key': 'gemini-key-secret',
            'input_units_per_token': 2,
            'output_units_per_token': 10,
            'embedding_units_per_token': 1,
            'rerank_input_units_per_token': 3,
            'rerank_output_units_per_token': 12,
            'fact_model_tag': 'gemini-2.5-flash-facts-v1',
        },
        'owners': [{
            'id': owner,
            'email': 'owner@example.test',
            'google_subject': 'google-subject-secret',
            'reader_dsn': dsn(reader_role(owner), 'reader-password-secret'),
            'search_dsn': dsn(search_role(owner, profile=TEXT_OWNER_PARTITIONS_V1), 'search-password-secret'),
            'writer_dsn': dsn(application_writer_role(owner), 'writer-password-secret'),
            'budget_id': '0123456789abcdef0123456789abcdef',
            'index': {
                'path': str(tmp_path / 'indexes' / owner),
                'generation': 'generation-4',
                'source_id': 'qualified-index-v4',
            },
        }],
    }
    cfg = cfg_path or (tmp_path / 'invited-runtime.json')
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(json.dumps(payload))
    cfg.chmod(0o600)
    return cfg, state


def _seed_identities_db(state_dir: Path, *, connected: int = 1) -> Path:
    db_path = state_dir / 'identities.sqlite'
    with sqlite3.connect(db_path) as db:
        db.execute(
            'CREATE TABLE identities (owner_id TEXT PRIMARY KEY, email TEXT UNIQUE NOT NULL, google_subject TEXT UNIQUE)'
        )
        db.execute(
            'CREATE TABLE gmail_connections (owner_id TEXT PRIMARY KEY, credential_generation INTEGER NOT NULL, '
            'invitation_generation INTEGER NOT NULL, connected INTEGER NOT NULL DEFAULT 0)'
        )
        db.execute(
            'INSERT INTO identities (owner_id, email, google_subject) VALUES (?, ?, ?)',
            ('owner-a', 'owner@example.test', 'google-subject-secret'),
        )
        db.execute(
            'INSERT INTO gmail_connections (owner_id, credential_generation, invitation_generation, connected) '
            'VALUES (?, ?, ?, ?)',
            ('owner-a', 5, 2, connected),
        )
        db.commit()
    return db_path


def test_default_gmail_scope_posts_v1_token(monkeypatch):
    _v1_env(monkeypatch)
    post = Mock(
        return_value=SimpleNamespace(
            status_code=200,
            json=lambda: {
                'access_token': 'synthetic',
                'expires_in': 3600,
                'scope': 'https://www.googleapis.com/auth/gmail.readonly',
            },
        )
    )
    monkeypatch.setattr(auth.requests, 'post', post)
    credentials = auth.get_credentials(Path('/unused'), email='owner@example.test')
    assert post.call_args.args[0] == 'https://broker.example/v1/gmail/token'
    assert post.call_args.kwargs['json'] == {
        'owner_id': 'owner-1',
        'subject': 'sub-1',
        'invitation_generation': 2,
        'credential_generation': 3,
    }
    assert post.call_args.kwargs['headers'] == {
        'Authorization': 'Bearer host-only',
        'Accept-Encoding': 'identity',
    }
    assert credentials.has_scopes(['https://www.googleapis.com/auth/gmail.readonly'])
    assert not credentials.has_scopes(['https://www.googleapis.com/auth/drive.readonly'])


def test_drive_requests_its_own_verified_broker_scope(monkeypatch):
    _v1_env(monkeypatch)
    monkeypatch.setenv('GMS_BOOTSTRAP_EMAIL', 'owner@example.test')
    post = Mock(
        return_value=SimpleNamespace(
            status_code=200,
            json=lambda: {
                'access_token': 'synthetic',
                'expires_in': 3600,
                'scope': 'https://www.googleapis.com/auth/gmail.readonly https://www.googleapis.com/auth/drive.readonly',
            },
        )
    )
    monkeypatch.setattr(auth.requests, 'post', post)
    build = Mock(return_value='drive-service')
    monkeypatch.setattr(drive, 'build', build)
    assert drive.build_drive_service(Path('/unused')) == 'drive-service'
    assert post.call_args.args[0] == 'https://broker.example/v1/gmail/token'
    assert build.call_args.kwargs['credentials'].has_scopes(['https://www.googleapis.com/auth/drive.readonly'])


def test_missing_scope_in_200_payload_raises_permission_error(monkeypatch):
    _v1_env(monkeypatch)
    monkeypatch.setenv('GMS_BOOTSTRAP_EMAIL', 'owner@example.test')
    post = Mock(
        return_value=SimpleNamespace(
            status_code=200,
            json=lambda: {
                'access_token': 'synthetic',
                'expires_in': 3600,
                'scope': 'https://www.googleapis.com/auth/gmail.readonly',
            },
        )
    )
    monkeypatch.setattr(auth.requests, 'post', post)
    build = Mock()
    monkeypatch.setattr(drive, 'build', build)
    with pytest.raises(PermissionError):
        drive.build_drive_service(Path('/unused'))
    build.assert_not_called()


def test_missing_drive_grant_does_not_build_google_client(monkeypatch):
    _v1_env(monkeypatch)
    monkeypatch.setenv('GMS_BOOTSTRAP_EMAIL', 'owner@example.test')
    monkeypatch.setattr(auth.requests, 'post', Mock(return_value=SimpleNamespace(status_code=403)))
    build = Mock()
    monkeypatch.setattr(drive, 'build', build)
    with pytest.raises(PermissionError):
        drive.build_drive_service(Path('/unused'))
    build.assert_not_called()


@pytest.mark.parametrize('status', [404, 502])
def test_non_200_broker_statuses_return_none(monkeypatch, status):
    _v1_env(monkeypatch)
    monkeypatch.setattr(auth.requests, 'post', Mock(return_value=SimpleNamespace(status_code=status)))
    assert auth._broker_credentials_for('owner@example.test') is None


def test_invited_config_sqlite_lookup_posts_v1_token(tmp_path, monkeypatch):
    cfg_path, state_dir = _invited_runtime_config(tmp_path)
    _seed_identities_db(state_dir, connected=1)
    monkeypatch.delenv('SILVER_OAUTH_BROKER_URL', raising=False)
    monkeypatch.delenv('SILVER_OAUTH_BEARER', raising=False)
    monkeypatch.setenv('GMS_INVITED_CONFIG', str(cfg_path))
    post = Mock(
        return_value=SimpleNamespace(
            status_code=200,
            json=lambda: {
                'access_token': 'tok-from-invited',
                'expires_in': 3600,
                'scope': 'https://www.googleapis.com/auth/gmail.readonly',
            },
        )
    )
    monkeypatch.setattr(auth.requests, 'post', post)
    creds = auth.get_credentials(Path('/unused'), email='Owner@Example.test')
    assert creds.token == 'tok-from-invited'
    assert post.call_args.args[0] == 'https://broker.internal/v1/gmail/token'
    assert post.call_args.kwargs['json'] == {
        'owner_id': 'owner-a',
        'subject': 'google-subject-secret',
        'invitation_generation': 2,
        'credential_generation': 5,
    }
    assert post.call_args.kwargs['headers'] == {
        'Authorization': 'Bearer broker-bearer-secret-0123456789abcdef',
        'Accept-Encoding': 'identity',
    }


def test_invited_config_disconnected_user_skips_broker_call(tmp_path, monkeypatch):
    cfg_path, state_dir = _invited_runtime_config(tmp_path)
    _seed_identities_db(state_dir, connected=0)
    monkeypatch.setenv('GMS_INVITED_CONFIG', str(cfg_path))
    post = Mock()
    monkeypatch.setattr(auth.requests, 'post', post)
    with pytest.raises(RuntimeError, match='No Gmail credentials'):
        auth.get_credentials(Path('/unused'), email='owner@example.test')
    post.assert_not_called()


def test_users_db_fallback_resolves_v1_binding(monkeypatch):
    monkeypatch.delenv('GMS_INVITED_CONFIG', raising=False)
    monkeypatch.delenv('GMS_V1_OWNER_ID', raising=False)
    monkeypatch.delenv('GMS_V1_GOOGLE_SUBJECT', raising=False)
    monkeypatch.delenv('GMS_V1_INVITATION_GENERATION', raising=False)
    monkeypatch.delenv('GMS_V1_CREDENTIAL_GENERATION', raising=False)
    monkeypatch.setenv('SILVER_OAUTH_BROKER_URL', 'https://broker.example')
    monkeypatch.setenv('SILVER_OAUTH_BEARER', 'host-only')

    class _Conn:
        def execute(self, sql, params):
            assert params == ('owner@example.test',)
            return SimpleNamespace(fetchone=lambda: {'id': 'u_db_1', 'google_sub': 'sub-db-1'})

        def close(self):
            pass

    monkeypatch.setattr('gmail_search.store.db.get_connection', lambda _p: _Conn())
    post = Mock(
        return_value=SimpleNamespace(
            status_code=200,
            json=lambda: {
                'access_token': 'tok-db',
                'expires_in': 3600,
                'scope': 'https://www.googleapis.com/auth/gmail.readonly',
            },
        )
    )
    monkeypatch.setattr(auth.requests, 'post', post)
    creds = auth.get_credentials(Path('/unused'), email='owner@example.test')
    assert creds.token == 'tok-db'
    assert post.call_args.kwargs['json'] == {
        'owner_id': 'u_db_1',
        'subject': 'sub-db-1',
        'invitation_generation': 1,
        'credential_generation': 1,
    }


def test_bound_broker_fetch_token_validates_payload():
    payloads = [
        {'access_token': 'ya29.valid', 'expires_in': 3600, 'scope': 'https://www.googleapis.com/auth/gmail.readonly'},
        {'access_token': 'bad token', 'expires_in': 3600, 'scope': 'x'},
        {'access_token': 'ya29.valid', 'expires_in': True, 'scope': 'x'},
        {'access_token': 'ya29.valid', 'expires_in': 0, 'scope': 'x'},
        {'access_token': 'ya29.valid', 'expires_in': 3600, 'scope': 123},
    ]
    idx = [0]

    def transport(_request):
        body = json.dumps(payloads[idx[0]]).encode()
        idx[0] += 1
        return httpx.Response(200, stream=httpx.ByteStream(body))

    with httpx.Client(trust_env=False, transport=httpx.MockTransport(transport)) as client:
        broker = BoundGmailBroker(
            'https://gmail-broker.example.test',
            bearer='b' * 32,
            signing_secret='s' * 32,
            client=client,
        )
        ok = broker.fetch_token(
            owner_id='owner-1',
            subject='sub-1',
            invitation_generation=1,
            credential_generation=1,
        )
        assert ok['access_token'] == 'ya29.valid'
        for _ in range(4):
            with pytest.raises(BrokerUnavailable):
                broker.fetch_token(
                    owner_id='owner-1',
                    subject='sub-1',
                    invitation_generation=1,
                    credential_generation=1,
                )


def _mock_token_post(monkeypatch, token: str = 'tok-ok') -> Mock:
    post = Mock(
        return_value=SimpleNamespace(
            status_code=200,
            json=lambda: {
                'access_token': token,
                'expires_in': 3600,
                'scope': 'https://www.googleapis.com/auth/gmail.readonly',
            },
        )
    )
    monkeypatch.setattr(auth.requests, 'post', post)
    return post


def _clear_v1_env(monkeypatch) -> None:
    for var in (
        'GMS_INVITED_CONFIG',
        'GMS_V1_OWNER_ID',
        'GMS_V1_GOOGLE_SUBJECT',
        'GMS_V1_INVITATION_GENERATION',
        'GMS_V1_CREDENTIAL_GENERATION',
        'SILVER_OAUTH_BROKER_URL',
        'SILVER_OAUTH_BEARER',
    ):
        monkeypatch.delenv(var, raising=False)


def test_default_invited_config_autodiscovery_and_isolation(tmp_path, monkeypatch):
    cfg_path = tmp_path / '.config' / 'gmail-search' / 'invited-runtime.json'
    _, state_dir = _invited_runtime_config(tmp_path, cfg_path=cfg_path)
    _seed_identities_db(state_dir, connected=1)
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    _clear_v1_env(monkeypatch)

    post = _mock_token_post(monkeypatch, 'tok-auto')
    assert auth.get_credentials(Path('/unused'), email='owner@example.test').token == 'tok-auto'
    assert post.call_args.args[0] == 'https://broker.internal/v1/gmail/token'
    assert post.call_args.kwargs['headers']['Authorization'] == 'Bearer broker-bearer-secret-0123456789abcdef'
    assert post.call_args.kwargs['json']['owner_id'] == 'owner-a'

    monkeypatch.setenv('SILVER_OAUTH_BROKER_URL', 'https://broker.internal/')
    monkeypatch.setenv('SILVER_OAUTH_BEARER', 'ignored-bearer')
    post_match = _mock_token_post(monkeypatch, 'tok-match')
    assert auth.get_credentials(Path('/unused'), email='owner@example.test').token == 'tok-match'
    assert post_match.call_args.args[0] == 'https://broker.internal/v1/gmail/token'
    assert post_match.call_args.kwargs['headers']['Authorization'] == 'Bearer broker-bearer-secret-0123456789abcdef'

    monkeypatch.setenv('SILVER_OAUTH_BROKER_URL', 'https://broker.example')
    monkeypatch.setenv('SILVER_OAUTH_BEARER', 'host-only')
    monkeypatch.setattr(auth, '_binding_from_users_db', lambda _email, **_kw: ('u_db', 'sub-db'))
    post_other = _mock_token_post(monkeypatch, 'tok-isolated')
    assert auth.get_credentials(Path('/unused'), email='owner@example.test').token == 'tok-isolated'
    assert post_other.call_args.args[0] == 'https://broker.example/v1/gmail/token'
    assert post_other.call_args.kwargs['headers']['Authorization'] == 'Bearer host-only'
    assert post_other.call_args.kwargs['json']['owner_id'] == 'u_db'


def test_default_invited_config_invalid_permissions_falls_through(tmp_path, monkeypatch):
    cfg_path = tmp_path / '.config' / 'gmail-search' / 'invited-runtime.json'
    _, state_dir = _invited_runtime_config(tmp_path, cfg_path=cfg_path)
    _seed_identities_db(state_dir, connected=1)
    cfg_path.chmod(0o644)
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    _clear_v1_env(monkeypatch)
    assert auth._broker_credentials_for('owner@example.test') is None
