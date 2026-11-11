"""Owner Pi routes through Manifest without persisting Harness credentials."""
import asyncio
import json

import pytest

from gmail_search.agents import runtime_pi as rp
from gmail_search.agents import pi_protocol as pp
from gmail_search.agents import pi_workflow as wf


@pytest.fixture
def manifest(monkeypatch, tmp_path):
    monkeypatch.setenv('MANIFEST_AGENT_URL', 'https://manifest.example/v1')
    monkeypatch.setenv('MANIFEST_AGENT_KEY', 'mnfst_owner_test_only')
    monkeypatch.setenv('GMAIL_PI_WORKSPACES_ROOT', str(tmp_path))
    monkeypatch.delenv('GMAIL_PI_MODEL', raising=False)
    monkeypatch.delenv('MANIFEST_MODEL', raising=False)
    async def no_effort(*args, **kwargs):
        return None, None
    monkeypatch.setattr(rp, '_route_effort', no_effort)
    return tmp_path


def test_manifest_default_and_explicit_models(manifest, monkeypatch):
    assert rp.pi_model() == 'auto'
    monkeypatch.setenv('MANIFEST_MODEL', 'anthropic/claude-test')
    assert rp.pi_model() == 'anthropic/claude-test'
    monkeypatch.setenv('GMAIL_PI_MODEL', 'google/gemini-test')
    assert rp.pi_model() == 'google/gemini-test'


@pytest.mark.parametrize('selected', ['auto', 'anthropic/claude-test', 'google/gemini-test',
                                     'openrouter/anthropic/claude-sonnet-5.5'])
def test_manifest_argv_uses_private_nonsecret_provider_config(manifest, selected):
    argv = rp._build_argv('s1', 'work', None, selected)
    from gmail_search.manifest import canonical_manifest_model
    assert argv[argv.index('--model') + 1] == f'manifest/{canonical_manifest_model(selected)}'
    assert 'MANIFEST_AGENT_KEY' in argv
    assert not any('mnfst_owner_test_only' in arg for arg in argv)
    assert '/opt/pi-workflow/manifest-provider.mjs' in argv
    config = manifest / 'work/.manifest/s1/agent'
    assert json.loads((config / 'models.json').read_text()) == {'providers': {}}
    assert 'PI_CODING_AGENT_DIR=/workspaces/work/.manifest/s1/agent' in argv
    for path in config.rglob('*'):
        if path.is_file():
            assert 'mnfst_owner_test_only' not in path.read_text()
            assert path.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize('selected', ['gemini-test', 'https://attacker/model', 'anthropic/model?key=secret', '../model'])
def test_manifest_invalid_selection_cannot_fall_back_to_direct_provider(manifest, selected):
    with pytest.raises(ValueError):
        rp._build_argv('s1', 'work', None, selected)


def test_manifest_model_allowlist_applies_to_explicit_choice(manifest, monkeypatch):
    monkeypatch.setenv('MANIFEST_ALLOWED_MODELS', 'anthropic/allowed')
    with pytest.raises(ValueError):
        rp._build_argv('s1', 'work', None, 'google/not-allowed')


def test_manifest_workflow_keeps_provider_for_children(manifest):
    files = wf.prepare_workflow(manifest, 'work', 's1')
    argv = rp._build_argv('s1', 'work', None, 'anthropic/claude-test', workflow_files=files)
    settings = json.loads((files.directory / 'agent/settings.json').read_text())
    assert '/opt/pi-workflow/manifest-provider.mjs' in settings['subagents']['defaultExtensions']
    assert settings['subagents']['modelScope']['allow'] == ['inherit']
    assert 'GMS_MANIFEST_MODEL=anthropic/claude-test' in argv
    assert json.loads((files.directory / 'agent/models.json').read_text()) == {'providers': {}}


def test_manifest_keys_are_redacted_as_standalone_output():
    assert pp.redact_secrets('credential mnfst_abcdefghijklmnop') == 'credential [REDACTED]'


def test_native_manifest_provider_bearer_and_streaming_offline(tmp_path):
    """Exercise the pinned provider SDK with synthetic fetch; never contacts a server."""
    import os
    from pathlib import Path
    import shutil
    import subprocess
    dependencies = Path(os.environ.get('PI_TEST_NODE_MODULES', '/tmp/gms-pi-upgrade-150/node_modules'))
    if not dependencies.is_dir() or not shutil.which('node'):
        pytest.skip('Pinned Pi node dependencies unavailable')
    source = Path('deploy/pi/workflow/manifest-provider.mjs')
    assert source.exists(), 'Native Manifest Pi provider missing'
    shutil.copy(source, tmp_path / source.name)
    shutil.copy('deploy/pi/workflow/manifest-provider.test.mjs', tmp_path / 'test.mjs')
    shutil.copy('deploy/pi/workflow/telemetry.ts', tmp_path / 'telemetry.ts')
    (tmp_path / 'node_modules').symlink_to(dependencies, target_is_directory=True)
    result = subprocess.run(['node', '--test', str(tmp_path / 'test.mjs')], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_workflow_agent_explicit_extensions_include_manifest():
    from pathlib import Path
    for name in ('mail-researcher', 'mail-verifier'):
        text = Path(f'deploy/pi/workflow/agents/{name}.md').read_text()
        extensions = next(line for line in text.splitlines() if line.startswith('extensions:'))
        assert '/opt/pi-workflow/manifest-provider.mjs' in extensions


def test_manifest_turn_still_streams_tools_and_finishes(manifest, monkeypatch):
    from test_runtime_pi import _FakeClient, _happy_records, _install, _run
    client = _FakeClient(_happy_records())
    conn, calls = _install(monkeypatch, client)
    _run(model=None)
    argv = rp._spawn_client.argv
    assert argv[argv.index('--model') + 1] == 'manifest/auto'
    assert any(event['kind'] == 'tool_call' for event in conn.events)
    assert conn.finalized[-1]['status'] == 'done'
    assert calls['unregister'] == ['s1']


@pytest.mark.parametrize('failure', ['cancel', 'timeout'])
def test_manifest_turn_still_aborts_and_cleans_up(manifest, monkeypatch, failure):
    from test_runtime_pi import _FakeClient, _install, _run
    client = _FakeClient([], hang_after=0)
    conn, calls = _install(monkeypatch, client)
    if failure == 'cancel':
        async def cancel(timeout):
            raise asyncio.CancelledError()
        client.read_record = cancel
        with pytest.raises(asyncio.CancelledError):
            _run(model=None)
    else:
        monkeypatch.setenv('GMAIL_PI_IDLE_TIMEOUT', '0.01')
        _run(model=None)
        assert conn.finalized[-1]['status'] == 'error'
    assert client.aborted
    assert calls['unregister'] == ['s1']


@pytest.mark.parametrize('reason,text', [('length', 'Incomplete'), ('stop', '[🦚 Manifest M123] error')])
def test_manifest_incomplete_or_synthetic_success_is_an_error(manifest, monkeypatch, reason, text):
    from test_runtime_pi import _FakeClient, _install, _run
    records = [{'type':'message_end','message':{'role':'assistant','stopReason':reason,'content':[{'type':'text','text':text}]}}, {'type':'agent_end'}]
    conn, calls = _install(monkeypatch, _FakeClient(records))
    _run(model=None)
    assert conn.finalized[-1]['status'] == 'error'


def test_manifest_records_tokens_without_fabricating_price(manifest, monkeypatch):
    from test_runtime_pi import _FakeClient, _happy_records, _install, _run
    client = _FakeClient(_happy_records(), stats={'tokens': {'input':100,'output':20,'cacheRead':5},'cost':0})
    conn, calls = _install(monkeypatch, client)
    costs = []
    _run(model=None, cost_sink=lambda **kw: costs.append(kw))
    assert costs == []
    usage = [e['payload'] for e in conn.events if e['kind'] == 'usage']
    assert usage == [{'model':'auto','input_tokens':100,'output_tokens':20,
                      'cache_read_tokens':5,'cache_write_tokens':0,'cost_known':False}]


def test_manifest_native_usage_keeps_actual_models_and_counts_each_round(manifest, monkeypatch):
    from test_runtime_pi import _FakeClient, _install, _run
    def message(model, input, output, text):
        return {'type':'message_end','message':{'role':'assistant','provider':'manifest',
                'model':'auto','gmsServedModel':model,'stopReason':'stop','content':[{'type':'text','text':text}],
                'usage':{'input':input,'output':output,'cacheRead':2,'cacheWrite':0}}}
    records = [message('anthropic/served',10,2,'Reading'),message('google/fallback',20,3,'Answer'),{'type':'agent_end'}]
    conn, calls = _install(monkeypatch, _FakeClient(records, stats={'tokens':{'input':999,'output':999},'cost':0}))
    _run(model=None)
    usages = [e['payload'] for e in conn.events if e['kind']=='usage']
    assert [(u['model'],u['input_tokens'],u['output_tokens']) for u in usages] == [('anthropic/served',10,2),('google/fallback',20,3)]


def test_manifest_failure_never_persists_or_logs_harness_key(manifest, monkeypatch, caplog):
    from test_runtime_pi import _install_common, _run
    conn, calls = _install_common(monkeypatch)
    async def fail(*args, **kwargs):
        raise RuntimeError('mnfst_do_not_log_me')
    monkeypatch.setattr(rp, '_run_turn', fail)
    _run(model=None)
    assert 'mnfst_do_not_log_me' not in str(conn.events) + caplog.text
    assert conn.finalized[-1]['status'] == 'error'


def test_partial_manifest_config_finalizes_pi_session_as_error(manifest, monkeypatch):
    from test_runtime_pi import _install_common, _run
    conn, calls = _install_common(monkeypatch)
    monkeypatch.delenv('MANIFEST_AGENT_KEY')
    _run(model=None)
    assert conn.finalized[-1]['status'] == 'error'


def test_manifest_owner_conversation_session_key_is_stable(manifest):
    argv = rp._build_argv('s1', 'work', 'conversation', 'auto')
    assert 'GMS_MANIFEST_SESSION_KEY=conversation' in argv
