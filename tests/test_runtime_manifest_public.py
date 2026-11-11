"""Manifest public runtime keeps the bounded retrieval/session boundary."""
import asyncio
import copy
import json

import pytest

from gmail_search.agents import runtime_public as rp
from test_runtime_public import harness as public_harness

harness = public_harness


def reply(text=None, calls=None):
    return {'model': 'anthropic/served', 'usage': {'prompt_tokens': 100, 'completion_tokens': 20},
            'choices': [{'finish_reason': 'tool_calls' if calls else 'stop',
                         'message': {'role': 'assistant', 'content': text, **({'tool_calls': calls} if calls else {})}}]}


def call(name='search_emails', args=None, id='c1'):
    return {'id': id, 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(args or {'query': 'q'})}}


@pytest.fixture
def manifest(monkeypatch, harness):
    script, events, final, _ = harness
    monkeypatch.setenv('MANIFEST_AGENT_URL', 'https://manifest.example/v1')
    monkeypatch.setenv('MANIFEST_AGENT_KEY', 'mnfst_test_only')
    monkeypatch.setattr(rp, '_new_client', lambda: pytest.fail('Direct Gemini fallback'))
    requests = []
    async def chat(messages, **kwargs):
        requests.append((copy.deepcopy(messages), kwargs))
        item = script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item
    monkeypatch.setattr(rp, 'manifest_achat', chat, raising=False)
    return script, events, final, requests


def test_manifest_tool_loop_keeps_identity_and_per_round_actual_model_cost(manifest, monkeypatch):
    script, events, final, requests = manifest
    script.extend([reply(calls=[call()]), reply('Found [ref:abc].')])
    seen, costs, usages = [], [], []
    monkeypatch.setattr(rp, 'append_event', lambda *a, **kw: usages.append(kw) if kw['kind'] == 'usage' else None)
    async def dispatch(name, args, user_id):
        seen.append(user_id)
        return {'results': [{'thread_id': 'abc'}]}
    monkeypatch.setattr(rp, '_dispatch', dispatch)
    asyncio.run(rp.public_run('db', 'session', 'q', 'owner', cost_sink=lambda **kw: costs.append(kw)))
    assert final == [{'status': 'done', 'final_answer': 'Found [ref:abc].'}]
    assert seen == ['owner']
    assert costs == []  # Manifest ledger owns dollars; no default Gemini estimate.
    assert [u['payload']['model'] for u in usages] == ['anthropic/served'] * 2
    assert [u['payload']['input_tokens'] for u in usages] == [100, 100]
    assert all(u['payload']['cost_known'] is False for u in usages)
    assert requests[0][1]['allow_tool_calls'] is True
    assert requests[0][1]['model'] is None
    assert requests[0][1]['session_key'] == 'session'
    assert requests[1][0][-1]['tool_call_id'] == 'c1'
    assert requests[1][0][-1]['role'] == 'tool'
    assert {t['function']['name'] for t in requests[0][1]['tools']} == set(rp.TOOLS)


@pytest.mark.parametrize('calls', [[call(), call(args={'query':'q','user_id':'victim'}, id='c2')],
                                    [call(), call(id='c1')],
                                    [call(name='run_code')]])
def test_manifest_whole_batch_validated_before_dispatch(manifest, monkeypatch, calls):
    script, events, final, requests = manifest
    script.append(reply(calls=calls))
    async def dispatch(*args):
        pytest.fail('Invalid batch must never dispatch')
    monkeypatch.setattr(rp, '_dispatch', dispatch)
    asyncio.run(rp.public_run('db', 'session', 'q', 'owner'))
    assert final == [{'status': 'error'}]


@pytest.mark.parametrize('failure', ['output', 'context', 'rounds', 'calls', 'cancel', 'secret'])
def test_manifest_limits_and_cancel(manifest, monkeypatch, failure):
    script, events, final, requests = manifest
    if failure == 'output':
        script.append(reply('x' * (rp.MAX_OUTPUT_CHARS + 1)))
    elif failure == 'context':
        monkeypatch.setattr(rp, 'MAX_CONTEXT_CHARS', 1)
    elif failure == 'rounds':
        monkeypatch.setattr(rp, 'MAX_ROUNDS', 0)
    elif failure == 'calls':
        monkeypatch.setattr(rp, 'MAX_TOOL_CALLS', 0)
        script.append(reply(calls=[call()]))
    elif failure == 'cancel':
        script.append(asyncio.CancelledError())
    else:
        script.append(RuntimeError('mnfst_secret_no_leak'))
    if failure == 'cancel':
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(rp.public_run('db', 'session', 'q', 'owner'))
    else:
        asyncio.run(rp.public_run('db', 'session', 'q', 'owner'))
    assert final == [{'status': 'error'}]
    assert all('mnfst_secret' not in str(e) for e in events)


def test_manifest_uses_stable_conversation_session_key(manifest):
    script, events, final, requests = manifest
    script.append(reply('Answer'))
    asyncio.run(rp.public_run('db', 'session', 'q', 'owner', conversation_id='conversation'))
    assert requests[0][1]['session_key'] == 'conversation'
