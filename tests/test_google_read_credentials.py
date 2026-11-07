"""Only verified short-lived read-only Google access reaches the native CLI."""
import importlib
import io
import json
import logging
import time
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit

import pytest

from gmail_search.gateway.registry import AccessDenied

READ = 'https://www.googleapis.com/auth/drive.readonly'


def module():
    return importlib.import_module('gmail_search.gateway.google_read_credentials')


class Reply(io.BytesIO):
    status = 200
    headers = {'Content-Encoding': 'identity'}


class Opener:
    def __init__(self, *, scope=None, principal='owner@example.test', expiry=None, payload=None):
        self.calls = []
        self.scope = scope if scope is not None else READ + ' https://www.googleapis.com/auth/gmail.readonly openid email profile'
        self.principal = principal
        self.expiry = expiry if expiry is not None else (time.time()+300)*1000
        self.payload = payload
        self.responses = []

    def open(self, request, timeout):
        self.calls.append(request)
        assert 0 < timeout <= 2
        host, path = urlsplit(request.full_url).hostname, urlsplit(request.full_url).path
        if host == 'broker.example':
            query = parse_qs(urlsplit(request.full_url).query)
            assert query == {'email':['owner@example.test'], 'scope':['drive.readonly']}
            assert request.headers['Authorization'] == 'Bearer broker-secret'
            body = {'access_token':'google-secret', 'expires_at':self.expiry, 'refresh_token':'must-never-return'}
        elif path == '/tokeninfo':
            assert parse_qs(urlsplit(request.full_url).query) == {'access_token':['google-secret']}
            body = {'scope':self.scope, 'expires_in':'250'}
        else:
            assert request.full_url.startswith('https://www.googleapis.com/drive/v3/about?')
            assert request.headers['Authorization'] == 'Bearer google-secret'
            body = {'user':{'emailAddress':self.principal}}
        response = Reply(self.payload if self.payload is not None else json.dumps(body).encode())
        self.responses.append(response)
        return response


def issue(opener, **kwargs):
    provider = module().GoogleReadCredentials('https://broker.example', bearer='broker-secret', opener=opener)
    return provider.issue('owner@example.test',deadline=time.monotonic()+5,check_active=kwargs.get('check_active', lambda: True))


def test_actual_readonly_token_identity_and_expiry_are_verified():
    opener = Opener()
    token = issue(opener)
    assert token.access_token == token.token == 'google-secret'
    assert time.time()+240 < token.expires_at <= time.time()+250
    assert token.scopes == tuple(sorted(opener.scope.split()))
    assert 'secret' not in repr(token) and not hasattr(token, 'refresh_token')
    assert all(reply.closed for reply in opener.responses)
    assert len(opener.calls) == 3
    with pytest.raises((AttributeError, TypeError)):
        token.access_token = 'changed'


@pytest.mark.parametrize('scope', ['', 'https://www.googleapis.com/auth/drive',
    READ + ' https://www.googleapis.com/auth/gmail.modify',
    READ + ' https://www.googleapis.com/auth/cloud-platform',
    'https://www.googleapis.com/auth/gmail.readonly'])
def test_actual_missing_or_write_scope_never_reaches_principal(scope):
    mod, opener = module(), Opener(scope=scope)
    with pytest.raises(mod.GoogleReadUnavailable) as caught:
        issue(opener)
    assert caught.value.reason == 'scope_missing' and len(opener.calls) == 2


def test_principal_mismatch_is_fixed_and_does_not_return_token():
    mod = module()
    with pytest.raises(mod.GoogleReadUnavailable) as caught:
        issue(Opener(principal='other-private@example.test'))
    assert caught.value.reason == 'account_mismatch'
    assert str(caught.value) == 'Google read credentials are unavailable.'


@pytest.mark.parametrize('expiry', [0, -1, 1000, 'not-a-time', True, float('inf')])
def test_expired_or_invalid_broker_expiry_is_rejected_before_google(expiry):
    mod, opener = module(), Opener(expiry=expiry)
    with pytest.raises(mod.GoogleReadUnavailable):
        issue(opener)
    assert len(opener.calls) == 1


def test_expiry_uses_earlier_actual_broker_deadline():
    expiry = time.time()+30
    assert issue(Opener(expiry=expiry*1000)).expires_at == expiry


def test_bounded_json_closes_response_and_sanitizes_provider_details():
    mod, opener = module(), Opener(payload=b'X'*17000)
    with pytest.raises(mod.GoogleReadUnavailable) as caught:
        issue(opener)
    assert caught.value.reason == 'response_too_large'
    assert opener.responses[0].closed
    opener = Opener(payload=b'private-provider-error: google-secret')
    with pytest.raises(mod.GoogleReadUnavailable) as caught:
        issue(opener)
    assert 'secret' not in str(caught.value) and 'private' not in str(caught.value)


def test_network_errors_and_info_logs_never_expose_secrets(caplog):
    mod = module()
    class Broken:
        def open(self, request, timeout):
            raise URLError('private bearer google-secret')
    with pytest.raises(mod.GoogleReadUnavailable) as caught:
        issue(Broken())
    assert 'private' not in str(caught.value) and 'secret' not in str(caught.value)
    with caplog.at_level(logging.DEBUG):
        issue(Opener())
    assert 'google-secret' not in caplog.text and 'broker-secret' not in caplog.text


def test_revocation_is_checked_before_requests_and_before_return():
    opener = Opener()
    def check():
        if len(opener.calls) == 3:
            raise AccessDenied()
        return True
    with pytest.raises(PermissionError):
        issue(opener, check_active=check)
    assert all(reply.closed for reply in opener.responses)
    calls = []
    def immediately_denied():
        calls.append(1)
        raise AccessDenied()
    opener = Opener()
    with pytest.raises(PermissionError):issue(opener,check_active=immediately_denied)
    assert not opener.calls


def test_expired_absolute_deadline_never_contacts_network():
    mod, opener = module(), Opener()
    provider = mod.GoogleReadCredentials('https://broker.example',bearer='broker-secret',opener=opener)
    with pytest.raises(TimeoutError):
        provider.issue('owner@example.test',deadline=time.monotonic()-1,check_active=lambda: True)
    assert not opener.calls


def test_default_opener_disables_proxies_and_redirects():
    mod = module()
    provider = mod.GoogleReadCredentials('https://broker.example',bearer='broker-secret')
    # A supplied empty proxy mapping removes HTTP(S) proxy handlers completely.
    assert not any(type(handler).__name__ == 'ProxyHandler' and handler.proxies for handler in provider.opener.handlers)
    redirects = [handler for handler in provider.opener.handlers if hasattr(handler,'redirect_request')]
    assert len(redirects) == 1
    with pytest.raises(mod.GoogleReadUnavailable):
        redirects[0].redirect_request(None,None,302,'private',{},'https://attacker.example')


def test_incremental_reads_do_not_wait_for_full_buffer():
    class IncrementalReply(Reply):
        def read(self, size=-1):
            raise AssertionError('buffered read can wait across many socket receives')
        def read1(self, size=-1):
            return super().read(size)
    class Incremental(Opener):
        def open(self, request, timeout):
            response = super().open(request, timeout)
            replacement = IncrementalReply(response.getvalue())
            response.close()
            self.responses.append(replacement)
            return replacement
    assert issue(Incremental()).access_token == 'google-secret'


@pytest.mark.parametrize('error', [PermissionError('private google-secret'), TimeoutError('private google-secret')])
def test_network_exception_messages_are_always_sanitized(error):
    class Broken:
        def open(self, request, timeout):
            raise error
    try:
        issue(Broken())
    except Exception as caught:
        assert 'private' not in str(caught) and 'secret' not in str(caught)
    else:
        pytest.fail('failed transport must not issue credentials')


def test_access_token_matches_guest_minimum_length_before_verification():
    class ShortToken(Opener):
        def open(self, request, timeout):
            response = super().open(request, timeout)
            if len(self.calls) == 1:
                response.close()
                return Reply(json.dumps({'access_token':'short','expires_at':self.expiry}).encode())
            return response
    opener = ShortToken()
    with pytest.raises(module().GoogleReadUnavailable):issue(opener)
    assert len(opener.calls) == 1
