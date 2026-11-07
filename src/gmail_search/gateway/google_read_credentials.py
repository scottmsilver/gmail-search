"""Supply verified short-lived read-only Google credentials to a native guest CLI.

OAuth access tokens retain their actual Google lifetime; ending the run does not
revoke them. Refresh credentials never leave the existing OAuth broker.
"""
from dataclasses import dataclass, field
import json
import math
import time
from urllib.error import HTTPError
from urllib.parse import unquote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from .registry import AccessDenied

MAX_JSON_BYTES = 16384
_SCOPE_ROOT = 'https://www.googleapis.com/auth/'
_DRIVE_READ = _SCOPE_ROOT + 'drive.readonly'
_READ_SCOPES = frozenset(_SCOPE_ROOT + name for name in ('drive.readonly', 'drive.metadata.readonly',
    'gmail.readonly', 'documents.readonly', 'spreadsheets.readonly', 'presentations.readonly',
    'userinfo.email', 'userinfo.profile')) | {'openid', 'email', 'profile'}


class GoogleReadUnavailable(RuntimeError):
    def __init__(self, reason='provider_error'):
        self.reason = reason if reason in {'not_connected', 'scope_missing', 'account_mismatch',
            'token_expired', 'response_too_large', 'provider_error'} else 'provider_error'
        super().__init__('Google read credentials are unavailable.')


@dataclass(frozen=True)
class GoogleReadToken:
    access_token: str = field(repr=False)
    expires_at: float
    scopes: tuple[str, ...]

    @property
    def token(self):
        return self.access_token


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise GoogleReadUnavailable()


def _check(deadline, check_active):
    if not math.isfinite(deadline) or time.monotonic() >= deadline:
        raise TimeoutError()
    if check_active() is not True:
        raise AccessDenied()
    if time.monotonic() >= deadline:
        raise TimeoutError()


def _expiry(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise GoogleReadUnavailable('token_expired')
    expiry = value / 1000 if value > 100_000_000_000 else value
    if expiry <= time.time():
        raise GoogleReadUnavailable('token_expired')
    return float(expiry)


def _scopes(value):
    if not isinstance(value, str):
        raise GoogleReadUnavailable('scope_missing')
    scopes = frozenset(value.split())
    if _DRIVE_READ not in scopes or not scopes <= _READ_SCOPES:
        raise GoogleReadUnavailable('scope_missing')
    return tuple(sorted(scopes))


def _configuration(origin, bearer):
    try:
        parsed = urlsplit(origin)
        path = unquote(unquote(parsed.path))
        valid = (isinstance(origin, str) and parsed.scheme == 'https' and parsed.hostname
            and not parsed.username and not parsed.password and not parsed.query and not parsed.fragment
            and parsed.port in (None, 443) and not any(c.isspace() or ord(c) < 32 for c in origin)
            and '\\' not in origin and not any(part in ('.', '..') for part in path.split('/')))
    except (TypeError, ValueError):
        valid = False
    if (not valid or not isinstance(bearer, str) or not 1 <= len(bearer) <= 8192
            or any(ord(c) < 33 or ord(c) > 126 for c in bearer)):
        raise ValueError('Invalid Google credential configuration')


def _json(raw):
    def invalid(_):
        raise GoogleReadUnavailable()
    result = json.loads(raw, parse_constant=invalid)
    if not isinstance(result, dict):
        raise GoogleReadUnavailable()
    return result


def _read_json(response, *, deadline, check_active):
    raw = bytearray()
    while True:
        _check(deadline, check_active)
        chunk = response.read1(4096)
        if not chunk:
            break
        if len(raw) + len(chunk) > MAX_JSON_BYTES:
            raise GoogleReadUnavailable('response_too_large')
        raw.extend(chunk)
    _check(deadline, check_active)
    return _json(raw)


class GoogleReadCredentials:
    def __init__(self, broker_origin, *, bearer, opener=None):
        _configuration(broker_origin, bearer)
        self.broker_origin, self._bearer = broker_origin.rstrip('/'), bearer
        # urllib emits no request URL logs and empty proxies ignore ambient HTTP(S)_PROXY.
        self.opener = opener if opener is not None else build_opener(ProxyHandler({}), _NoRedirect())

    def _request(self, url, *, params, token=None, deadline, check_active, broker=False):
        _check(deadline, check_active)
        headers = {'Accept-Encoding': 'identity'}
        if token is not None:
            headers['Authorization'] = 'Bearer ' + token
        request = Request(url + '?' + urlencode(params), headers=headers, method='GET')
        response = None
        try:
            response = self.opener.open(request, timeout=min(2, deadline - time.monotonic()))
            if response.status != 200 or response.headers.get('Content-Encoding', 'identity').lower() != 'identity':
                raise GoogleReadUnavailable()
            return _read_json(response, deadline=deadline, check_active=check_active)
        except HTTPError as error:
            reason = ('scope_missing' if error.code == 403 else 'not_connected' if error.code == 404 else 'provider_error') if broker else 'provider_error'
            error.close()
            raise GoogleReadUnavailable(reason) from None
        finally:
            if response is not None:
                response.close()

    def _verified_token(self, email, *, deadline, check_active):
        bounds = {'deadline': deadline, 'check_active': check_active}
        grant = self._request(self.broker_origin+'/token', params={'email': email, 'scope': 'drive.readonly'},
            token=self._bearer, broker=True, **bounds)
        token = grant.get('access_token')
        if not isinstance(token, str) or not 8 <= len(token) <= 8192 or any(ord(c) < 33 or ord(c) > 126 for c in token):
            raise GoogleReadUnavailable()
        expiry = _expiry(grant.get('expires_at'))
        observed = time.time()
        info = self._request('https://oauth2.googleapis.com/tokeninfo', params={'access_token': token}, **bounds)
        scopes = _scopes(info.get('scope'))
        lifetime = info.get('expires_in')
        if isinstance(lifetime, bool) or not isinstance(lifetime, (str, int, float)):
            raise GoogleReadUnavailable('token_expired')
        try:
            lifetime = float(lifetime)
        except ValueError:
            raise GoogleReadUnavailable('token_expired') from None
        if not math.isfinite(lifetime) or lifetime <= 0:
            raise GoogleReadUnavailable('token_expired')
        expiry = _expiry(min(expiry, observed + lifetime))
        principal = self._request('https://www.googleapis.com/drive/v3/about',
            params={'fields': 'user(emailAddress)'}, token=token, **bounds)
        if str(principal.get('user', {}).get('emailAddress', '')).casefold() != email.casefold():
            raise GoogleReadUnavailable('account_mismatch')
        return GoogleReadToken(token, _expiry(expiry), scopes)

    def issue(self, email, *, deadline, check_active):
        if not isinstance(email, str) or not 1 <= len(email) <= 320 or any(ord(c) < 33 or ord(c) == 127 for c in email):
            raise ValueError('Invalid Google credential owner')
        try:
            result = self._verified_token(email, deadline=deadline, check_active=check_active)
            _check(deadline, check_active)
            _expiry(result.expires_at)
            return result
        except (GoogleReadUnavailable, AccessDenied):
            raise
        except TimeoutError:
            raise TimeoutError('Google credential deadline exceeded.') from None
        except Exception:
            raise GoogleReadUnavailable() from None
