"""Run-bound Manifest native Messages HTTP/SSE adapter.

The native compiler owns guest request validation. This transport owns the fixed
router destination, run routing context, authoritative served identity, and the
router's translated cache accounting. Validation copies may be normalized;
forwarded event payloads, tool arguments, and thinking signatures are untouched.
"""
from contextlib import asynccontextmanager
import json
import re

import httpx

from gmail_search.manifest import ManifestConfig

from .inference import MAX_REQUEST_BYTES
from .provider import ProviderPaymentRequired
from .provider_http import (
    ProviderProtocolError, _ENDPOINT, _Events, _SSE, _integer, _object, _unique_object, _usage,
)

_IDENTITY = re.compile(r'[A-Za-z0-9_.-]{1,64}/[A-Za-z0-9_./:-]{1,256}\Z')
_PREFIX = '[🦚 Manifest M'
_CACHE_TTLS = ('ephemeral_5m_input_tokens', 'ephemeral_1h_input_tokens')


def _identity(provider, model):
    """Canonicalize qualified/unqualified names without losing their provider."""
    if type(provider) is not str or type(model) is not str:
        raise ProviderProtocolError()
    provider = 'gemini' if provider == 'google' else provider
    if '/' in model:
        qualified_provider, model = model.split('/', 1)
        qualified_provider = 'gemini' if qualified_provider == 'google' else qualified_provider
        if qualified_provider != provider:
            raise ProviderProtocolError()
    identity = provider + '/' + model
    if not _IDENTITY.fullmatch(identity):
        raise ProviderProtocolError()
    return identity


def _created_tokens(usage, previous, previous_details):
    """Validate standard cache-write snapshots, with optional TTL breakdown."""
    total = (_integer(usage['cache_creation_input_tokens'])
        if 'cache_creation_input_tokens' in usage else previous)
    details = usage.get('cache_creation')
    if details is not None:
        _object(details, '', ' '.join(_CACHE_TTLS))
        snapshot = {key: _integer(details.get(key, 0)) for key in _CACHE_TTLS}
        if any(count < previous_details.get(key, 0) for key, count in snapshot.items()):
            raise ProviderProtocolError()
        detailed_total = sum(snapshot.values())
        if 'cache_creation_input_tokens' in usage and detailed_total != total:
            raise ProviderProtocolError()
        total = detailed_total
        return total, snapshot
    return total, previous_details


class _ManifestEvents(_Events):
    """Apply router-specific identity/usage checks around the native grammar."""

    def __init__(self, body, identity, input_limit):
        self.identity = identity
        self.provider, model = identity.split('/', 1)
        super().__init__({**body, 'model': model})
        self.input_limit = input_limit
        self.uncached = self.cached = self.created = 0
        self.created_details = {}
        self.prefix = ''
        self.prefix_decided = False
        self.pending = []
        self.ready = []

    def _account(self, usage, *, start):
        if type(usage) is not dict:
            raise ProviderProtocolError()
        created, created_details = _created_tokens(usage, self.created, self.created_details)
        # Only standard router cache accounting differs from the direct native
        # grammar. Unknown billing dimensions still reach its strict validator.
        normalized = dict(usage)
        for key in ('cache_read_input_tokens', 'cache_creation_input_tokens'):
            if key in normalized:
                normalized[key] = 0
        if usage.get('cache_creation') is not None:
            normalized['cache_creation'] = {key: 0 for key in usage['cache_creation']}
        _usage(normalized, start=start)
        uncached = _integer(usage['input_tokens']) if 'input_tokens' in usage else self.uncached
        cached = (_integer(usage['cache_read_input_tokens'])
            if 'cache_read_input_tokens' in usage else self.cached)
        if (uncached < self.uncached or cached < self.cached or created < self.created
                or uncached + cached + created > self.input_limit):
            raise ProviderProtocolError()
        self.uncached, self.cached, self.created = uncached, cached, created
        self.created_details = created_details
        # Cache writes cost up to twice ordinary input (1h TTL). Physical
        # context above is distinct from this conservative charge; guests see
        # the original usage and signed event bytes, never this private copy.
        normalized['input_tokens'] = uncached + cached + 2 * created
        return normalized

    def accept(self, lines):
        data = []
        for line in lines:
            key, separator, value = line.partition(b':')
            if separator and key == b'data':
                data.append(value[1:] if value.startswith(b' ') else value)
        if not data:
            # Native validation still owns malformed comment/event frames.
            return super().accept(lines)
        value = json.loads(b'\n'.join(data).decode('utf-8'), object_pairs_hook=_unique_object)
        kind = value.get('type') if type(value) is dict else None
        visible = None
        if kind == 'message_start':
            message = value.get('message')
            if type(message) is not dict or _identity(self.provider, message.get('model')) != self.identity:
                raise ProviderProtocolError()
            message['model'] = self.model
            message['usage'] = self._account(message.get('usage'), start=True)
        elif kind == 'message_delta':
            value['usage'] = self._account(value.get('usage'), start=False)
        elif kind == 'content_block_start':
            block = value.get('content_block')
            if type(block) is dict and block.get('type') == 'text':
                visible = block.get('text')
        elif kind == 'content_block_delta':
            delta = value.get('delta')
            if type(delta) is dict and delta.get('type') == 'text_delta':
                visible = delta.get('text')

        # Preserve all native event-line validation, including event/type
        # equality, duplicate metadata, and unknown fields. Only data changes
        # in this private validation copy; the original frame is forwarded.
        normalized_lines = []
        replaced = False
        for line in lines:
            if line.partition(b':')[0] == b'data':
                if not replaced:
                    normalized_lines.append(b'data: ' + json.dumps(value, ensure_ascii=False,
                        allow_nan=False, separators=(',', ':')).encode())
                    replaced = True
            else:
                normalized_lines.append(line)
        super().accept(normalized_lines)
        original = b'\n'.join(lines) + b'\n\n'

        if not self.prefix_decided and visible:
            self.prefix += visible
            candidate = self.prefix.lstrip()
            if re.match(r'^\[🦚 Manifest M[0-9]+\]', candidate):
                raise ProviderProtocolError()
            prospective = _PREFIX.startswith(candidate) or (
                candidate.startswith(_PREFIX) and
                re.fullmatch(r'[0-9]*', candidate[len(_PREFIX):]) is not None)
            if not prospective:
                self.prefix_decided = True
            elif len(self.prefix) > 128:
                # Bound speculative buffering even for endless whitespace or
                # a malicious, never-completed synthetic error code.
                raise ProviderProtocolError()
        if kind in ('message_delta', 'message_stop'):
            self.prefix_decided = True
        if self.pending or (self.prefix and not self.prefix_decided):
            self.pending.append(original)
            if not self.prefix_decided:
                return None
            self.ready, self.pending = self.pending[:-1], []
        return original


class _ManifestSSE(_SSE):
    async def __aiter__(self):
        async for frame in super().__aiter__():
            # One original SSE frame per chunk, including when a prospective
            # synthetic-error prefix is resolved by a later text delta.
            ready, self.events.ready = self.events.ready, []
            for pending in ready:
                yield pending
            yield frame


class ManifestHTTPTransport:
    def __init__(self, config: ManifestConfig, *, client=None,
                 max_frame_bytes=262144, max_body_bytes=16 * 1024 * 1024):
        if type(config) is not ManifestConfig:
            raise ValueError('Invalid Manifest configuration.')
        if (any(type(n) is not int for n in (max_frame_bytes, max_body_bytes))
                or not 128 <= max_frame_bytes <= 1024 * 1024
                or not max_frame_bytes <= max_body_bytes <= 64 * 1024 * 1024):
            raise ValueError('Invalid provider response limits.')
        if client is not None and (not isinstance(client, httpx.AsyncClient) or client.trust_env
                or any(transport is not None for transport in client._mounts.values())):
            raise ValueError('Injected HTTP client must disable environment configuration and proxies.')
        self._config = config
        self._owned = client is None
        self._client = client or httpx.AsyncClient(trust_env=False, follow_redirects=False,
            transport=httpx.AsyncHTTPTransport(retries=0, trust_env=False))
        self._max_frame, self._max_body = max_frame_bytes, max_body_bytes

    async def aclose(self):
        if self._owned:
            await self._client.aclose()

    def for_profile(self, *, session_key: str, tier: str | None,
                    allowed_models: tuple[str, ...], input_limit: int, route_model: str | None = None):
        if (type(session_key) is not str or not re.fullmatch(r'[a-f0-9]{32}', session_key)
                or (tier is not None and (type(tier) is not str or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', tier)))
                or type(allowed_models) is not tuple or not allowed_models
                or any(type(model) is not str or not _IDENTITY.fullmatch(model) for model in allowed_models)
                or type(input_limit) is not int or not 1 <= input_limit <= 10**9):
            raise ValueError('Invalid Manifest routing context.')
        identities = tuple(_identity(*model.split('/', 1)) for model in allowed_models)
        if route_model is not None:
            if (type(route_model) is not str or not _IDENTITY.fullmatch(route_model)
                    or tier is not None or len(identities)!=1
                    or _identity(*route_model.split('/',1))!=identities[0]):
                raise ValueError('Invalid Manifest routing context.')
            route_model=identities[0]
        return _BoundManifestTransport(self, session_key, tier, identities, input_limit, route_model)


class _BoundManifestTransport:
    def __init__(self, transport, session_key, tier, allowed_models, input_limit, route_model=None):
        self.transport, self.session_key, self.tier = transport, session_key, tier
        self.allowed_models, self.input_limit = allowed_models, input_limit
        self.route_model=route_model

    @asynccontextmanager
    async def stream(self, *, url, body, follow_redirects):
        if (url != _ENDPOINT or follow_redirects is not False or type(body) is not dict
                or body.get('stream') is not True or type(body.get('max_tokens')) is not int
                or not 1 <= body['max_tokens'] <= 10**9):
            raise ValueError('Unsupported provider transport request.')
        try:
            encoded = json.dumps({**body, 'model': self.route_model or 'auto'}, ensure_ascii=False,
                allow_nan=False, separators=(',', ':')).encode()
        except (ValueError, TypeError, UnicodeError, RecursionError):
            raise ValueError('Unsupported provider transport request.') from None
        if len(encoded) > MAX_REQUEST_BYTES:
            raise ValueError('Provider request exceeds configured limits.')
        owner = self.transport
        headers = {'authorization': 'Bearer ' + owner._config.api_key,
            'anthropic-version': '2023-06-01', 'content-type': 'application/json',
            'accept': 'text/event-stream', 'accept-encoding': 'identity', 'x-session-key': self.session_key}
        if self.tier is not None:
            headers['x-manifest-tier'] = self.tier
        request = httpx.Request('POST', owner._config.messages_url, content=encoded, headers=headers,
            extensions={'timeout': httpx.Timeout(connect=5, read=30, write=10, pool=5).as_dict()})
        response = None
        try:
            response = await owner._client.send(request, stream=True, follow_redirects=False, auth=None)
            if response.status_code == 402:
                raise ProviderPaymentRequired()
            if (response.status_code != 200
                    or response.headers.get('content-type', '').split(';')[0].strip().lower() != 'text/event-stream'
                    or response.headers.get('content-encoding', 'identity').lower() != 'identity'):
                raise ProviderProtocolError()
            identity = _identity(response.headers.get('x-manifest-provider'), response.headers.get('x-manifest-model'))
            if identity not in self.allowed_models:
                raise ProviderProtocolError()
            stream = _ManifestSSE(response, body, owner._max_frame, owner._max_body)
            stream.events = _ManifestEvents(body, identity, self.input_limit)
            yield stream
        except httpx.HTTPError:
            raise ProviderProtocolError() from None
        finally:
            if response is not None:
                await response.aclose()
