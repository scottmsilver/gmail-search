"""Drive scope requests do not infer permission from unpopulated Credentials metadata."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gmail_search.gmail import auth, drive


def test_default_gmail_scope_is_preserved(monkeypatch):
    monkeypatch.setenv('SILVER_OAUTH_BROKER_URL', 'https://broker.example')
    monkeypatch.setenv('SILVER_OAUTH_BEARER', 'host-only')
    get = Mock(return_value=SimpleNamespace(status_code=200, json=lambda: {'access_token': 'synthetic'}))
    monkeypatch.setattr(auth.requests, 'get', get)
    credentials = auth.get_credentials(Path('/unused'), email='owner@example.test')
    assert get.call_args.kwargs['params']['scope'] == 'gmail.readonly'
    assert credentials.has_scopes(['https://www.googleapis.com/auth/gmail.readonly'])
    assert not credentials.has_scopes(['https://www.googleapis.com/auth/drive.readonly'])


def test_drive_requests_its_own_verified_broker_scope(monkeypatch):
    monkeypatch.setenv('SILVER_OAUTH_BROKER_URL', 'https://broker.example')
    monkeypatch.setenv('SILVER_OAUTH_BEARER', 'host-only')
    monkeypatch.setenv('GMS_BOOTSTRAP_EMAIL', 'owner@example.test')
    get = Mock(return_value=SimpleNamespace(status_code=200, json=lambda: {'access_token': 'synthetic'}))
    monkeypatch.setattr(auth.requests, 'get', get)
    build = Mock(return_value='drive-service')
    monkeypatch.setattr(drive, 'build', build)
    assert drive.build_drive_service(Path('/unused')) == 'drive-service'
    assert get.call_args.kwargs['params']['scope'] == 'drive.readonly'
    assert build.call_args.kwargs['credentials'].has_scopes(['https://www.googleapis.com/auth/drive.readonly'])


def test_missing_drive_grant_does_not_build_google_client(monkeypatch):
    monkeypatch.setenv('SILVER_OAUTH_BROKER_URL', 'https://broker.example')
    monkeypatch.setenv('SILVER_OAUTH_BEARER', 'host-only')
    monkeypatch.setenv('GMS_BOOTSTRAP_EMAIL', 'owner@example.test')
    monkeypatch.setattr(auth.requests, 'get', Mock(return_value=SimpleNamespace(status_code=403)))
    build = Mock()
    monkeypatch.setattr(drive, 'build', build)
    with pytest.raises(PermissionError):
        drive.build_drive_service(Path('/unused'))
    build.assert_not_called()
