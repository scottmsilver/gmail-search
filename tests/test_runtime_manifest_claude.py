"""A configured Harness never reaches the shared legacy claudebox."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from gmail_search.agents import runtime_claude as rc
from gmail_search.agents import runtime_claude_native as native


@pytest.fixture
def manifest(monkeypatch):
    monkeypatch.setenv('MANIFEST_AGENT_URL', 'https://manifest.example/v1')
    monkeypatch.setenv('MANIFEST_AGENT_KEY', 'mnfst_test')
    monkeypatch.delenv('GMAIL_MANIFEST_CLAUDEBOX_URL', raising=False)
    monkeypatch.delenv('GMAIL_MANIFEST_CLAUDEBOX_TOKEN', raising=False)
    monkeypatch.delenv('GMAIL_MANIFEST_CLAUDEBOX_PROJECTS_ROOT', raising=False)
    monkeypatch.setenv('GMAIL_CLAUDEBOX_URL', 'http://shared.example')
    monkeypatch.setenv('GMAIL_CLAUDEBOX_TOKEN', 'shared-secret')


def test_manifest_claudebox_cannot_fall_back_to_shared_service(manifest):
    with pytest.raises(rc.ClaudeboxError, match='Manifest'):
        rc._claudebox_url()


def test_manifest_claudebox_uses_dedicated_service_and_api_token(manifest, monkeypatch):
    monkeypatch.setenv('GMAIL_MANIFEST_CLAUDEBOX_URL', 'http://127.0.0.1:18765/')
    monkeypatch.setenv('GMAIL_MANIFEST_CLAUDEBOX_TOKEN', 'dedicated-secret')
    assert rc._claudebox_url() == 'http://127.0.0.1:18765'
    assert rc._build_auth_headers() == {'Authorization': 'Bearer dedicated-secret'}


def test_manifest_streaming_root_never_reads_shared_transcripts(manifest, monkeypatch):
    with pytest.raises(rc.ClaudeboxError):
        rc._host_jsonl_dir_for('work')
    monkeypatch.setenv('GMAIL_MANIFEST_CLAUDEBOX_PROJECTS_ROOT', '/private/dedicated/projects')
    assert rc._host_jsonl_dir_for('work').parent == Path('/private/dedicated/projects')


def test_manifest_default_auto_and_concrete_choice_preserved(manifest, monkeypatch):
    agent = SimpleNamespace(model=None)
    assert rc._resolve_model(agent) == 'auto'
    assert native._build_native_agent(None).model == 'auto'
    for selected, expected in [('google/gemini-test','gemini/gemini-test'), ('claude-test','anthropic/claude-test'), ('gemini-test','gemini/gemini-test')]:
        agent.model = selected
        assert rc._resolve_model(agent) == expected
    agent.model = 'sonnet'
    with pytest.raises(rc.ClaudeboxError):
        rc._resolve_model(agent)
    monkeypatch.setenv('GMAIL_MANIFEST_CLAUDEBOX_SONNET_MODEL', 'anthropic/claude-configured')
    assert rc._resolve_model(agent) == 'anthropic/claude-configured'


def test_manifest_usage_is_explicitly_unknown_cost(manifest):
    calls = []
    rc._report_cost(SimpleNamespace(name='writer', model='auto'), {'usage':{'inputTokens':12,'outputTokens':3}}, lambda **kw:calls.append(kw))
    assert calls == [{'agent_name':'writer','model':'auto','input_tokens':12,'output_tokens':3,'cost_known':False}]


@pytest.mark.parametrize('value', ['http://[bad', 'http://remote.example', 'https://user:pass@example.com', 'https://example.com?token=secret'])
def test_malformed_dedicated_urls_fail_safely(manifest, monkeypatch, value):
    monkeypatch.setenv('GMAIL_MANIFEST_CLAUDEBOX_URL', value)
    with pytest.raises(rc.ClaudeboxError):
        rc._claudebox_url()


def test_native_manifest_default_respects_configured_model(manifest, monkeypatch):
    monkeypatch.setenv('MANIFEST_MODEL', 'anthropic/configured')
    assert native._build_native_agent(None).model == 'anthropic/configured'


@pytest.mark.parametrize('response', [{'result':'[🦚 Manifest M123] unavailable'},
                                     {'result':'partial','subtype':'error_max_turns'},
                                     {'result':'partial','isError':True}])
def test_manifest_claudebox_synthetic_or_partial_completion_fails(manifest, response):
    with pytest.raises(rc.ClaudeboxError):
        rc._extract_result_text(response)


def test_claudebox_usage_preserves_reported_concrete_model(manifest):
    calls = []
    rc._report_cost(SimpleNamespace(name='writer', model='auto'),
                    {'model':'google/served','usage':{'inputTokens':12,'outputTokens':3}},
                    lambda **kw:calls.append(kw))
    assert calls[0]['model'] == 'google/served'
