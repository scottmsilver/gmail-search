"""Queue waits and execution timers are distinct; no wall-clock sleeps in fixtures."""
import asyncio

import pytest

from test_guest_mail_tools import TOKENS, V2_CONFIG, V3_CONFIG, gateway as gateway, load_module


@pytest.mark.asyncio
async def test_execution_timer_starts_only_after_shared_slot_admission(tmp_path, monkeypatch):
    module = load_module()
    core = module.GuestMailTools(tmp_path, TOKENS)
    original = asyncio.timeout
    timers = []
    started = [asyncio.Event() for _ in range(3)]
    releases = [asyncio.Event() for _ in range(3)]

    def timeout(delay):
        timer = original(delay)
        timers.append(timer)
        return timer

    async def item(name, index, options, budget):
        started[index].set()
        await releases[index].wait()
        return {'value': index}

    monkeypatch.setattr(module.asyncio, 'timeout', timeout)
    monkeypatch.setattr(core, '_item', item)
    work = asyncio.create_task(core.dispatch('sql_query_batch', {'queries': [0, 1, 2]}))
    try:
        await asyncio.wait_for(asyncio.gather(started[0].wait(), started[1].wait()), 1)
        assert len(timers) == 2
        assert not started[2].is_set()
        releases[0].set()
        await asyncio.wait_for(started[2].wait(), 1)
        assert len(timers) == 3
        assert timers[2].when() > timers[0].when()
        assert timers[2].when() - asyncio.get_running_loop().time() > 9
    finally:
        for event in releases:
            event.set()
        await work


@pytest.mark.asyncio
async def test_request_timeout_releases_slots_for_queued_request(tmp_path, monkeypatch):
    module = load_module()
    core = module.GuestMailTools(tmp_path, V2_CONFIG, timeout_seconds=.02, batch_timeout_seconds=1)
    calls = []

    async def item(name, value, options, budget):
        calls.append(value)
        if value['query'] != 'third':
            await asyncio.Event().wait()
        return {'matches': ['retained']}

    monkeypatch.setattr(core, '_item', item)
    result = await core.dispatch('search_emails_batch', {'searches': [{'query': value} for value in ('first', 'second', 'third')]})
    entries = [entry['result'] for entry in result['results']]
    assert [entry['coverage']['reason'] for entry in entries[:2]] == ['request_timeout'] * 2
    assert all(entry['coverage']['request_started'] and entry['coverage']['retryable'] for entry in entries[:2])
    assert entries[2] == {'matches': ['retained']}
    assert len(calls) == 3 and core._slots._value == 2


@pytest.mark.asyncio
async def test_batch_timeout_retains_success_and_identifies_unstarted_requests(tmp_path, monkeypatch):
    module = load_module()
    core = module.GuestMailTools(tmp_path, TOKENS, timeout_seconds=1, batch_timeout_seconds=.02)
    calls = []
    closed = []

    async def item(name, value, options, budget):
        calls.append(value)
        if value == 'ready':
            return {'rows': [['retained']]}
        try:
            await asyncio.Event().wait()
        finally:
            closed.append(value)

    monkeypatch.setattr(core, '_item', item)
    result = await core.dispatch('sql_query_batch', {'queries': ['ready', 'blocked-a', 'blocked-b', 'queued']})
    entries = [entry['result'] for entry in result['results']]
    assert entries[0] == {'rows': [['retained']]}
    assert [entry['coverage']['reason'] for entry in entries[1:]] == ['batch_timeout', 'batch_timeout', 'not_started']
    assert entries[3]['coverage']['request_started'] is False
    assert all(entry['coverage']['complete'] is False for entry in entries[1:])
    assert calls == ['ready', 'blocked-a', 'blocked-b']
    assert sorted(closed) == ['blocked-a', 'blocked-b']
    assert core._slots._value == 2


@pytest.mark.asyncio
@pytest.mark.parametrize('name,args,config', [
    ('publish_artifact_batch', {'items': [{'path': 'file'}]}, TOKENS),
    ('judge', {'state': 'Evidence', 'questions': [{'id': 'ok', 'type': 'noul', 'instructions': 'Enough?'}]}, V3_CONFIG),
])
async def test_timed_out_writes_and_judgments_never_advertise_retry(tmp_path, monkeypatch, name, args, config):
    module = load_module()
    core = module.GuestMailTools(tmp_path, config, timeout_seconds=.01, batch_timeout_seconds=1)
    calls = []

    async def item(*args):
        calls.append(True)
        await asyncio.Event().wait()

    monkeypatch.setattr(core, '_item', item)
    result = await core.dispatch(name, args)
    value = result if name == 'judge' else result['results'][0]['result']
    assert value['coverage']['reason'] == 'request_timeout'
    assert value['coverage']['retryable'] is False
    assert calls == [True]


@pytest.mark.asyncio
async def test_invalid_per_item_requests_do_not_advertise_retry(tmp_path):
    module = load_module()
    result = await module.GuestMailTools(tmp_path, TOKENS).dispatch('sql_query_batch', {'queries': [None]})
    coverage = result['results'][0]['result']['coverage']
    assert coverage['reason'] == 'invalid_request'
    assert coverage['retryable'] is False


@pytest.mark.asyncio
async def test_malformed_gateway_json_is_not_a_retryable_transport_failure(tmp_path, gateway):
    module = load_module()
    gateway.raw = b'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{"incomplete"'
    result = await module.GuestMailTools(tmp_path, TOKENS).dispatch('sql_query_batch', {'queries': ['SELECT 1']})
    coverage = result['results'][0]['result']['coverage']
    assert coverage['reason'] == 'invalid_request'
    assert coverage['retryable'] is False


@pytest.mark.asyncio
@pytest.mark.parametrize('status,retryable', [(403, False), (429, True), (503, True), (504, True)])
async def test_only_transient_read_gateway_rejections_advertise_retry(tmp_path, gateway, status, retryable):
    module = load_module()
    gateway.status = status
    result = await module.GuestMailTools(tmp_path, TOKENS).dispatch('sql_query_batch', {'queries': ['SELECT 1']})
    coverage = result['results'][0]['result']['coverage']
    assert coverage['reason'] == ('request_timeout' if status == 504 else 'request_failed')
    assert coverage['retryable'] is retryable
    assert len(gateway.calls) == 1


def test_gateway_budget_leaves_time_for_guest_publication_and_batch_queueing(tmp_path):
    from gmail_search.gateway import tool_deadline

    module = load_module()
    assert module.TOOL_TIMEOUT_SECONDS == 10
    assert module.BATCH_TIMEOUT_SECONDS == 30
    assert tool_deadline.TOOL_DEADLINE_SECONDS == 9
    assert tool_deadline.TOOL_DEADLINE_SECONDS + tool_deadline.PUBLICATION_MARGIN_SECONDS < module.TOOL_TIMEOUT_SECONDS


@pytest.mark.parametrize('options', [{'batch_timeout_seconds': 0}, {'batch_timeout_seconds': 31}, {'batch_timeout_seconds': float('nan')}])
def test_batch_budget_is_trusted_and_bounded(tmp_path, options):
    with pytest.raises(ValueError):
        load_module().GuestMailTools(tmp_path, TOKENS, **options)
