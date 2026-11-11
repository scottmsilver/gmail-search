"""Synthetic Manifest native Messages transport qualification; no live credentials."""
import asyncio
import copy
import json

import httpx
import pytest

from gmail_search.gateway.manifest_http import ManifestHTTPTransport
from gmail_search.gateway.provider import ProviderPaymentRequired, ProviderUsage
from gmail_search.gateway.provider_http import ProviderProtocolError
from gmail_search.manifest import ManifestConfig

ENDPOINT = 'https://api.anthropic.com/v1/messages'
SESSION = 'a' * 32
MODEL = 'anthropic/claude-sonnet-5'
HEADERS = {'content-type': 'text/event-stream', 'x-manifest-provider': 'anthropic',
           'x-manifest-model': 'claude-sonnet-5'}
BODY = {'model': 'closed-compiler-model', 'max_tokens': 10, 'stream': True,
        'messages': [{'role': 'user', 'content': 'hello'}]}


def event(kind, **data):
    return ('event: ' + kind + '\ndata: ' + json.dumps(dict(type=kind, **data)) + '\n\n').encode()


def frames(*, model='claude-sonnet-5', text='Hello', usage=None, final_usage=None):
    return [event('message_start', message={'id': 'msg_test', 'type': 'message', 'role': 'assistant',
            'model': model, 'content': [], 'usage': usage or {'input_tokens': 7, 'output_tokens': 1}}),
        event('content_block_start', index=0, content_block={'type': 'text', 'text': ''}),
        event('content_block_delta', index=0, delta={'type': 'text_delta', 'text': text}),
        event('content_block_stop', index=0),
        event('message_delta', delta={'stop_reason': 'end_turn'}, usage=final_usage or {'output_tokens': 3}),
        event('message_stop')]


class Wire(httpx.AsyncByteStream):
    def __init__(self, chunks, *, wait=False):
        self.chunks, self.wait = chunks, wait
        self.read = self.closed = False

    async def __aiter__(self):
        self.read = True
        for chunk in self.chunks:
            yield chunk
        if self.wait:
            await asyncio.Event().wait()

    async def aclose(self):
        self.closed = True


def client_for(wire, *, headers=HEADERS, status=200, requests=None):
    async def handle(request):
        if requests is not None:
            requests.append(request)
        return httpx.Response(status, headers=headers, stream=wire)
    return httpx.AsyncClient(transport=httpx.MockTransport(handle), trust_env=False,
        headers={'x-api-key': 'do-not-forward', 'anthropic-beta': 'do-not-forward'},
        cookies={'private': 'do-not-forward'}, auth=('do-not', 'forward'),
        params={'extra': 'do-not-forward'}, follow_redirects=True)


def bound(client, *, models=(MODEL,), tier='fast', input_limit=100, **limits):
    transport = ManifestHTTPTransport(ManifestConfig('https://router.invalid/v1', 'mnfst_synthetic'),
                                      client=client, **limits)
    return transport.for_profile(session_key=SESSION, tier=tier, allowed_models=models, input_limit=input_limit)


async def collect(adapter, *, body=BODY, published=None):
    async with adapter.stream(url=ENDPOINT, body=body, follow_redirects=False) as response:
        result = [] if published is None else published
        async for chunk in response:
            result.append(chunk)
        return result, response.usage


@pytest.mark.asyncio
async def test_fixed_manifest_destination_auto_model_and_only_owned_headers():
    requests = []
    source = frames()
    wire = Wire(source)
    async with client_for(wire, requests=requests) as client:
        result, usage = await collect(bound(client))
    assert result == source and usage == ProviderUsage(7, 3)
    assert len(requests) == 1 and wire.closed
    request = requests[0]
    assert str(request.url) == 'https://router.invalid/v1/messages'
    assert json.loads(request.content) == {**BODY, 'model': 'auto'}
    assert request.headers['authorization'] == 'Bearer mnfst_synthetic'
    assert request.headers['x-session-key'] == SESSION
    assert request.headers['x-manifest-tier'] == 'fast'
    assert request.headers['accept-encoding'] == 'identity'
    assert not {'cookie', 'x-api-key', 'anthropic-beta'} & request.headers.keys()
    assert BODY['model'] == 'closed-compiler-model'


@pytest.mark.asyncio
@pytest.mark.parametrize(('headers', 'model', 'allowed'), [
    (HEADERS, 'anthropic/claude-sonnet-5', MODEL),
    ({**HEADERS, 'x-manifest-model': MODEL}, 'claude-sonnet-5', MODEL),
    ({**HEADERS, 'x-manifest-provider': 'google', 'x-manifest-model': 'gemini/gemini-3.1-pro'},
     'google/gemini-3.1-pro', 'gemini/gemini-3.1-pro'),
])
async def test_header_and_sse_identity_canonicalize_qualified_models(headers, model, allowed):
    source = frames(model=model)
    async with client_for(Wire(source), headers=headers) as client:
        result, _ = await collect(bound(client, models=(allowed,)))
    assert result == source


@pytest.mark.asyncio
@pytest.mark.parametrize('headers', [
    {'content-type': 'text/event-stream'},
    {**HEADERS, 'x-manifest-provider': 'gemini'},
    {**HEADERS, 'x-manifest-model': 'gemini/claude-sonnet-5'},
    {**HEADERS, 'x-manifest-model': 'claude-opus-5'},
    {**HEADERS, 'content-type': 'application/json'},
    {**HEADERS, 'content-encoding': 'gzip'},
])
async def test_unapproved_identity_or_non_native_content_rejected_before_body(headers):
    wire = Wire(frames())
    async with client_for(wire, headers=headers) as client:
        with pytest.raises(ProviderProtocolError):
            await collect(bound(client))
    assert not wire.read and wire.closed


@pytest.mark.asyncio
async def test_sse_model_must_agree_with_authoritative_headers():
    async with client_for(Wire(frames(model='claude-opus-5'))) as client:
        with pytest.raises(ProviderProtocolError):
            await collect(bound(client, models=(MODEL, 'anthropic/claude-opus-5')))


@pytest.mark.asyncio
@pytest.mark.parametrize(('final', 'expected'), [
    ({'output_tokens': 3}, 12),
    ({'input_tokens': 9, 'output_tokens': 3}, 14),
    ({'input_tokens': 9, 'cache_read_input_tokens': 5, 'output_tokens': 3}, 14),
    ({'cache_read_input_tokens': 8, 'output_tokens': 3}, 15),
])
async def test_cache_reads_count_once_with_cumulative_updates_and_preserve_original_wire(final, expected):
    source = frames(usage={'input_tokens': 7, 'cache_read_input_tokens': 5, 'output_tokens': 1},
                    final_usage=final)
    async with client_for(Wire(source)) as client:
        result, usage = await collect(bound(client))
    assert result == source and usage == ProviderUsage(expected, 3)


@pytest.mark.asyncio
@pytest.mark.parametrize('creation', [
    {'cache_creation_input_tokens': 9},
    {'cache_creation_input_tokens': 9, 'cache_creation': None},
    {'cache_creation_input_tokens': 9, 'cache_creation': {'ephemeral_5m_input_tokens': 9}},
    {'cache_creation_input_tokens': 9, 'cache_creation': {'ephemeral_1h_input_tokens': 9}},
    {'cache_creation_input_tokens': 9, 'cache_creation': {
        'ephemeral_5m_input_tokens': 4, 'ephemeral_1h_input_tokens': 5}},
    {'cache_creation': {'ephemeral_5m_input_tokens': 4, 'ephemeral_1h_input_tokens': 5}},
])
async def test_standard_cache_creation_is_weighted_and_original_wire_preserved(creation):
    source = frames(usage={'input_tokens': 7, 'cache_read_input_tokens': 5,
                           'output_tokens': 1, **creation})
    async with client_for(Wire(source)) as client:
        result, usage = await collect(bound(client, input_limit=21))
    assert result == source and usage == ProviderUsage(30, 3)


@pytest.mark.asyncio
@pytest.mark.parametrize(('final', 'expected'), [
    ({'output_tokens': 3}, 30),
    ({'output_tokens': 3, 'cache_creation_input_tokens': 9}, 30),
    ({'output_tokens': 3, 'cache_creation_input_tokens': 12}, 36),
    ({'output_tokens': 3, 'cache_creation': {'ephemeral_1h_input_tokens': 9}}, 30),
    ({'output_tokens': 3, 'cache_creation_input_tokens': 12,
      'cache_creation': {'ephemeral_5m_input_tokens': 4, 'ephemeral_1h_input_tokens': 8}}, 36),
])
async def test_cache_creation_cumulative_delta_counts_once(final, expected):
    source = frames(usage={'input_tokens': 7, 'cache_read_input_tokens': 5,
                           'cache_creation_input_tokens': 9, 'output_tokens': 1}, final_usage=final)
    # Repeated cumulative delta values are snapshots, never additional charges.
    source.insert(-1, source[-2])
    async with client_for(Wire(source)) as client:
        result, usage = await collect(bound(client))
    assert result == source and usage == ProviderUsage(expected, 3)


@pytest.mark.asyncio
async def test_cache_creation_weighted_usage_can_reach_twice_physical_context():
    source = frames(usage={'input_tokens': 0, 'cache_creation_input_tokens': 100,
                           'output_tokens': 1})
    async with client_for(Wire(source)) as client:
        _, usage = await collect(bound(client, input_limit=100))
    assert usage == ProviderUsage(200, 3)


@pytest.mark.asyncio
@pytest.mark.parametrize('stage', ['start', 'delta'])
@pytest.mark.parametrize('creation', [
    {'cache_creation_input_tokens': -1},
    {'cache_creation_input_tokens': True},
    {'cache_creation_input_tokens': None},
    {'cache_creation_input_tokens': 1.5},
    {'cache_creation': {'ephemeral_5m_input_tokens': -1}},
    {'cache_creation': {'ephemeral_1h_input_tokens': True}},
    {'cache_creation': {'ephemeral_1h_input_tokens': None}},
    {'cache_creation': {'ephemeral_2h_input_tokens': 9}},
    {'cache_creation': {'ephemeral_5m_input_tokens': 9, 'unknown': 0}},
    {'cache_creation_input_tokens': 9, 'cache_creation': {'ephemeral_5m_input_tokens': 8}},
    {'cache_creation_input_tokens': 0, 'cache_creation': {'ephemeral_1h_input_tokens': 1}},
    {'cache_creation_input_tokens': 9, 'cache_creation': {}},
    {'cache_creation': []},
])
async def test_invalid_cache_creation_counts_and_breakdowns_fail_closed(stage, creation):
    source = frames(usage={'input_tokens': 7, 'output_tokens': 1,
                           **(creation if stage == 'start' else {})},
                    final_usage={'output_tokens': 3, **(creation if stage == 'delta' else {})})
    async with client_for(Wire(source)) as client:
        with pytest.raises(ProviderProtocolError):
            await collect(bound(client))


@pytest.mark.asyncio
@pytest.mark.parametrize('final', [
    {'cache_creation_input_tokens': 8},
    {'cache_creation': {'ephemeral_5m_input_tokens': 8}},
])
async def test_cache_creation_cannot_decrease(final):
    source = frames(usage={'input_tokens': 7, 'cache_creation_input_tokens': 9,
                           'output_tokens': 1}, final_usage={'output_tokens': 3, **final})
    async with client_for(Wire(source)) as client:
        with pytest.raises(ProviderProtocolError):
            await collect(bound(client))


@pytest.mark.asyncio
@pytest.mark.parametrize('stage', ['start', 'delta'])
async def test_physical_context_limit_includes_uncached_read_and_creation(stage):
    source = frames(usage={'input_tokens': 7, 'cache_read_input_tokens': 5,
                           'cache_creation_input_tokens': 10 if stage == 'start' else 9,
                           'output_tokens': 1},
                    final_usage={'output_tokens': 3, 'cache_creation_input_tokens': 10})
    async with client_for(Wire(source)) as client:
        with pytest.raises(ProviderProtocolError):
            await collect(bound(client, input_limit=21))


@pytest.mark.asyncio
@pytest.mark.parametrize('mutation', [
    {'server_tool_use': {'web_search_requests': 1}}, {'service_tier': 'priority'}, {'speed': 'fast'},
    {'unknown_billable': 1}, {'output_tokens_details': {'thinking_tokens': 4}},
    {'cache_read_input_tokens': True}, {'cache_read_input_tokens': -1},
])
async def test_unqualified_billing_dimensions_fail_closed(mutation):
    source = frames(final_usage={'output_tokens': 3, **mutation})
    async with client_for(Wire(source)) as client:
        with pytest.raises(ProviderProtocolError):
            await collect(bound(client))


@pytest.mark.asyncio
@pytest.mark.parametrize('stage', ['start', 'delta'])
async def test_total_input_limit_includes_cache_reads(stage):
    source = frames(usage={'input_tokens': 7, 'output_tokens': 1,
                           'cache_read_input_tokens': 10 if stage == 'start' else 2},
                    final_usage={'output_tokens': 3, 'cache_read_input_tokens': 10})
    async with client_for(Wire(source)) as client:
        with pytest.raises(ProviderProtocolError):
            await collect(bound(client, input_limit=12))


@pytest.mark.asyncio
@pytest.mark.parametrize('parts', [
    ['[🦚 Manifest M123] private diagnostic'], ['[', '🦚 Man', 'ifest M', '123', '] private diagnostic'],
    [' ', '[🦚 Manifest M', '123] private diagnostic'],
])
async def test_split_synthetic_error_prefix_is_never_published(parts):
    source = frames()
    source[2:3] = [event('content_block_delta', index=0, delta={'type': 'text_delta', 'text': part})
                   for part in parts]
    published = []
    async with client_for(Wire(source)) as client:
        with pytest.raises(ProviderProtocolError) as error:
            await collect(bound(client), published=published)
    assert 'private' not in str(error.value)
    assert all(b'text_delta' not in chunk for chunk in published)
    assert all(b'message_stop' not in chunk for chunk in published)


@pytest.mark.asyncio
@pytest.mark.parametrize('text', ['[bracket]', '[🦚 Manifest M123 ordinary text', '[', 'hello'])
async def test_legitimate_prefixes_preserve_frames(text):
    source = frames(text=text)
    async with client_for(Wire(source)) as client:
        result, _ = await collect(bound(client))
    assert b''.join(result) == b''.join(source)


@pytest.mark.asyncio
async def test_thinking_signatures_tools_and_continuation_request_are_unchanged():
    source = [frames()[0],
        event('content_block_start', index=0, content_block={'type': 'thinking', 'thinking': '', 'signature': ''}),
        event('content_block_delta', index=0, delta={'type': 'thinking_delta', 'thinking': 'private reasoning'}),
        event('content_block_delta', index=0, delta={'type': 'signature_delta', 'signature': 'signed-history'}),
        event('content_block_stop', index=0),
        event('content_block_start', index=1, content_block={'type': 'tool_use', 'name': 'search', 'id': 'tool_1', 'input': {}}),
        event('content_block_delta', index=1, delta={'type': 'input_json_delta', 'partial_json': '{"query":"[🦚 Manifest M123]"}'}),
        event('content_block_stop', index=1),
        event('message_delta', delta={'stop_reason': 'tool_use'}, usage={'output_tokens': 3}), event('message_stop')]
    body = copy.deepcopy(BODY)
    body['tools'] = [{'name': 'search', 'input_schema': {'type': 'object'}}]
    body['messages'] += [{'role': 'assistant', 'content': [
        {'type': 'thinking', 'thinking': 'prior reasoning', 'signature': 'prior signature'},
        {'type': 'tool_use', 'id': 'prior_tool', 'name': 'search', 'input': {'q': 'prior'}}]},
        {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'prior_tool', 'content': 'result'}]}]
    requests = []
    async with client_for(Wire(source), requests=requests) as client:
        result, _ = await collect(bound(client), body=body)
    assert result == source
    assert json.loads(requests[0].content) == {**body, 'model': 'auto'}


@pytest.mark.asyncio
@pytest.mark.parametrize('mutation', ['truncated', 'after_stop', 'output_cap', 'error', 'decreasing_input', 'decreasing_cache'])
async def test_no_terminal_success_or_usage_for_malformed_or_unqualified_stream(mutation):
    source = frames(usage={'input_tokens': 7, 'output_tokens': 1, 'cache_read_input_tokens': 5})
    if mutation == 'truncated': source.pop()
    elif mutation == 'after_stop': source.append(event('ping'))
    elif mutation == 'output_cap': source[-2] = event('message_delta', delta={'stop_reason': 'end_turn'}, usage={'output_tokens': 11})
    elif mutation == 'error': source[2] = event('error', error={'message': 'do not reveal'})
    elif mutation == 'decreasing_input': source[-2] = event('message_delta', delta={'stop_reason': 'end_turn'}, usage={'input_tokens': 6, 'output_tokens': 3})
    elif mutation == 'decreasing_cache': source[-2] = event('message_delta', delta={'stop_reason': 'end_turn'}, usage={'cache_read_input_tokens': 4, 'output_tokens': 3})
    published = []
    async with client_for(Wire(source)) as client:
        async with bound(client).stream(url=ENDPOINT, body=BODY, follow_redirects=False) as response:
            with pytest.raises(ProviderProtocolError):
                async for chunk in response: published.append(chunk)
            assert response.usage is None
    assert all(b'message_stop' not in chunk for chunk in published)


@pytest.mark.asyncio
@pytest.mark.parametrize(('status', 'error'), [(402, ProviderPaymentRequired), (401, ProviderProtocolError),
                                                   (302, ProviderProtocolError), (503, ProviderProtocolError)])
async def test_http_failures_are_sanitized_and_never_follow_redirects(status, error):
    requests = []
    wire = Wire([b'private diagnostic'])
    async with client_for(wire, status=status, headers={**HEADERS, 'location': 'https://evil.invalid'}, requests=requests) as client:
        with pytest.raises(error):
            await collect(bound(client))
    assert len(requests) == 1 and not wire.read and wire.closed


@pytest.mark.asyncio
async def test_arbitrary_logical_url_and_redirect_flag_are_rejected_before_send():
    requests = []
    async with client_for(Wire(frames()), requests=requests) as client:
        adapter = bound(client)
        for url, redirects in [('https://evil.invalid', False), (ENDPOINT, True)]:
            with pytest.raises(ValueError):
                async with adapter.stream(url=url, body=BODY, follow_redirects=redirects):
                    pass
    assert not requests


@pytest.mark.asyncio
async def test_injected_client_must_disable_environment_and_explicit_proxy_mounts():
    for options in [{}, {'trust_env': False, 'proxy': 'http://proxy.invalid'}]:
        async with httpx.AsyncClient(**options) as client:
            with pytest.raises(ValueError):
                bound(client)


@pytest.mark.asyncio
@pytest.mark.parametrize('changes', [
    {'session_key': 'bad'}, {'session_key': 'a' * 31 + '\n'}, {'tier': 'bad\n'}, {'tier': ''},
    {'allowed_models': ()}, {'allowed_models': ['anthropic/model']}, {'allowed_models': ('model',)},
    {'input_limit': 0}, {'input_limit': True},
])
async def test_profile_binding_rejects_unvalidated_values(changes):
    async with client_for(Wire(frames())) as client:
        transport = ManifestHTTPTransport(ManifestConfig('https://router.invalid', 'mnfst_synthetic'), client=client)
        values = {'session_key': SESSION, 'tier': None, 'allowed_models': (MODEL,), 'input_limit': 100}
        with pytest.raises(ValueError):
            transport.for_profile(**{**values, **changes})


@pytest.mark.asyncio
async def test_response_limits_and_cancel_do_not_publish_success():
    for wire, limits in [(Wire([b'x' * 129]), {'max_frame_bytes': 128}),
                         (Wire([b': heartbeat\n\n'] * 100), {'max_frame_bytes': 128, 'max_body_bytes': 256})]:
        async with client_for(wire) as client:
            with pytest.raises(ProviderProtocolError):
                await collect(bound(client, **limits))
        assert wire.closed
    wire = Wire(frames()[:1], wait=True)
    async with client_for(wire) as client:
        async with bound(client).stream(url=ENDPOINT, body=BODY, follow_redirects=False) as response:
            stream = aiter(response)
            await asyncio.wait_for(anext(stream), 1)
            await stream.aclose()
            assert response.usage is None
    assert wire.closed


@pytest.mark.asyncio
@pytest.mark.parametrize('usage', [{'output_tokens': 1}, {'cache_read_input_tokens': 4, 'output_tokens': 1}])
async def test_start_usage_must_report_uncached_input_even_when_cache_reads_are_known(usage):
    async with client_for(Wire(frames(usage=usage))) as client:
        with pytest.raises(ProviderProtocolError):
            await collect(bound(client))


@pytest.mark.asyncio
async def test_legitimate_split_prefix_flushes_original_frames_before_upstream_eof():
    source = frames()
    source[2:3] = [event('content_block_delta', index=0, delta={'type': 'text_delta', 'text': '['}),
                   event('ping'),
                   event('content_block_delta', index=0, delta={'type': 'text_delta', 'text': 'legitimate]'})]
    wire = Wire(source[:5], wait=True)
    async with client_for(wire) as client:
        async with bound(client).stream(url=ENDPOINT, body=BODY, follow_redirects=False) as response:
            stream = aiter(response)
            published = [await asyncio.wait_for(anext(stream), 1) for _ in range(5)]
            assert published == source[:5]
            assert response.usage is None
            await stream.aclose()


@pytest.mark.asyncio
async def test_nonempty_text_block_start_cannot_expose_synthetic_error():
    source = frames()
    source[1] = event('content_block_start', index=0,
                      content_block={'type': 'text', 'text': '[🦚 Manifest M123] private diagnostic'})
    published = []
    async with client_for(Wire(source)) as client:
        with pytest.raises(ProviderProtocolError):
            await collect(bound(client), published=published)
    assert published == source[:1]


@pytest.mark.asyncio
async def test_successful_prefix_flush_preserves_each_wire_frame():
    source = frames()
    source[2:3] = [event('content_block_delta', index=0, delta={'type': 'text_delta', 'text': '['}),
                   event('ping'),
                   event('content_block_delta', index=0, delta={'type': 'text_delta', 'text': 'legitimate]'})]
    async with client_for(Wire(source)) as client:
        result, _ = await collect(bound(client))
    assert result == source


@pytest.mark.asyncio
@pytest.mark.parametrize('final', [
    {'ephemeral_5m_input_tokens': 3, 'ephemeral_1h_input_tokens': 9},
    {'ephemeral_5m_input_tokens': 8, 'ephemeral_1h_input_tokens': 4},
    {'ephemeral_1h_input_tokens': 12},
    {'ephemeral_5m_input_tokens': 12},
])
@pytest.mark.parametrize('intermediate', [None, {'output_tokens': 2},
    {'output_tokens': 2, 'cache_creation': None, 'cache_creation_input_tokens': 10}])
async def test_cache_creation_ttl_counters_cannot_decrease_when_total_grows(final, intermediate):
    source = frames(usage={'input_tokens': 7, 'output_tokens': 1,
        'cache_creation_input_tokens': 9,
        'cache_creation': {'ephemeral_5m_input_tokens': 4, 'ephemeral_1h_input_tokens': 5}},
        final_usage={'output_tokens': 3, 'cache_creation_input_tokens': 12,
                     'cache_creation': final})
    if intermediate is not None:
        source.insert(-2, event('message_delta', delta={'stop_reason': 'end_turn'}, usage=intermediate))
    async with client_for(Wire(source)) as client:
        with pytest.raises(ProviderProtocolError):
            await collect(bound(client))


@pytest.mark.asyncio
@pytest.mark.parametrize('final', [
    {'output_tokens': 3},
    {'output_tokens': 3, 'cache_creation': None},
    {'output_tokens': 3, 'cache_creation_input_tokens': 12},
    {'output_tokens': 3, 'cache_creation_input_tokens': 12, 'cache_creation': {
        'ephemeral_5m_input_tokens': 4, 'ephemeral_1h_input_tokens': 8}},
])
async def test_cache_creation_ttl_snapshot_retains_optional_breakdown_behavior(final):
    source = frames(usage={'input_tokens': 7, 'output_tokens': 1,
        'cache_creation_input_tokens': 9,
        'cache_creation': {'ephemeral_5m_input_tokens': 4, 'ephemeral_1h_input_tokens': 5}},
        final_usage=final)
    expected = 31 if final.get('cache_creation_input_tokens') == 12 else 25
    async with client_for(Wire(source)) as client:
        result, usage = await collect(bound(client))
    assert result == source and usage == ProviderUsage(expected, 3)


@pytest.mark.asyncio
async def test_explicit_catalog_selection_sends_exact_model_without_tier():
    requests=[]
    source=frames(model='gpt-selected')
    wire=Wire(source)
    headers={**HEADERS,'x-manifest-provider':'openai','x-manifest-model':'gpt-selected'}
    async with client_for(wire,headers=headers,requests=requests) as client:
        transport=ManifestHTTPTransport(ManifestConfig('https://router.invalid','mnfst_synthetic'),client=client)
        adapter=transport.for_profile(session_key=SESSION,tier=None,
            allowed_models=('openai/gpt-selected',),input_limit=100,route_model='openai/gpt-selected')
        result,usage=await collect(adapter)
    assert result==source and usage==ProviderUsage(7,3)
    assert json.loads(requests[0].content)['model']=='openai/gpt-selected'
    assert 'x-manifest-tier' not in requests[0].headers
    assert requests[0].headers['x-session-key']==SESSION


@pytest.mark.asyncio
@pytest.mark.parametrize('changes',[
    {'route_model':'openai/other'}, {'tier':'fast'},
    {'allowed_models':('openai/gpt-selected','openai/other')},
    {'route_model':'openai/gpt-selected\r\nx-api-key: leak'},
])
async def test_transport_refuses_unapproved_explicit_route_before_network(changes):
    requests=[]
    async with client_for(Wire(frames()),requests=requests) as client:
        transport=ManifestHTTPTransport(ManifestConfig('https://router.invalid','mnfst_synthetic'),client=client)
        values=dict(session_key=SESSION,tier=None,allowed_models=('openai/gpt-selected',),
            input_limit=100,route_model='openai/gpt-selected')
        values.update(changes)
        with pytest.raises(ValueError):transport.for_profile(**values)
    assert not requests
