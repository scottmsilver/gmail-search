"""Catalog selections retain a fixed guest and bounded, nonsecret metadata."""
import io
import json
import time

import pytest

from gmail_search.gateway.full_agent_remote import validate_bootstrap
from gmail_search.gateway.registry import AccessDenied
from test_guest_agent_pi import envelope,module,wire

RUNTIME='pi_manifest_model_'+'a'*24
PROFILE='mail-agent-pi-manifest-v1'
LIMITS={'context_window':8192,'max_output_tokens':4096,'reasoning':False,
    'adaptive_thinking':False,'input_modalities':['text']}


def config(*,workspace=False):
    value=envelope(PROFILE)|{'version':3,'inference_limits':dict(LIMITS,input_modalities=['text'])}
    if workspace:
        value['workspace_credential']={'access_token':'ya29.native-google-token',
            'expires_at':time.time()+300,'scopes':['https://www.googleapis.com/auth/drive.readonly']}
    return value


def test_catalog_runtime_resolves_without_mutating_static_profiles():
    from gmail_search.gateway.full_agent_remote import GUEST_PROFILES,guest_profile_for
    before=dict(GUEST_PROFILES)
    assert guest_profile_for(RUNTIME)==PROFILE
    assert guest_profile_for('pi')=='mail-agent-pi-v1'
    assert GUEST_PROFILES==before and RUNTIME not in GUEST_PROFILES
    for runtime in [RUNTIME+'x','pi_manifest_model_'+'A'*24,'pi_manifest_model_'+'a'*23,'other',None,True]:
        with pytest.raises(AccessDenied):guest_profile_for(runtime)


@pytest.mark.parametrize('workspace',[False,True])
def test_v3_roundtrip_and_host_match(workspace):
    value=config(workspace=workspace)
    boot=module('guest_agent_bootstrap')
    assert boot.read_config(io.BytesIO(wire(value)).read)==value
    validate_bootstrap(wire(value),value['prompt'],RUNTIME)
    assert set(value)=={'version','profile','prompt','tool_config','inference_capability',
        'events_capability','inference_limits'}|({'workspace_credential'} if workspace else set())


@pytest.mark.parametrize('mutate',[
    lambda v:v.update(profile='mail-agent-pi-v1'),
    lambda v:v.update(profile='mail-agent-claude-v1'),
    lambda v:v.pop('inference_limits'),lambda v:v.update(version=2),
    lambda v:v.update(version=4),lambda v:v.update(provider='openai'),
    lambda v:v['inference_limits'].update(context_window=True),
    lambda v:v['inference_limits'].update(context_window=0),
    lambda v:v['inference_limits'].update(context_window=16777217),
    lambda v:v['inference_limits'].update(max_output_tokens=8193),
    lambda v:v['inference_limits'].update(max_output_tokens=0),
    lambda v:v['inference_limits'].update(max_output_tokens=16385),
    lambda v:v['inference_limits'].update(max_output_tokens=1.0),
    lambda v:v['inference_limits'].update(reasoning=1),
    lambda v:v['inference_limits'].pop('adaptive_thinking'),
    lambda v:v['inference_limits'].update(adaptive_thinking=1),
    lambda v:v['inference_limits'].update(adaptive_thinking='false'),
    lambda v:v['inference_limits'].update(model='openai/attacker'),
    lambda v:v['inference_limits'].update(input_modalities=[]),
    lambda v:v['inference_limits'].update(input_modalities=['image']),
    lambda v:v['inference_limits'].update(input_modalities=['text','text']),
    lambda v:v['inference_limits'].update(input_modalities=['text','audio']),
    lambda v:v['inference_limits'].update(input_modalities='text'),
    lambda v:v.update(workspace_credential={'refresh_token':'forbidden'}),
])
def test_v3_host_and_guest_reject_invalid_limits_or_authority(mutate):
    value=config();mutate(value)
    with pytest.raises(ValueError):module('guest_agent_bootstrap').validate_config(value)
    with pytest.raises(AccessDenied):validate_bootstrap(wire(value),value['prompt'],RUNTIME)


@pytest.mark.parametrize('reasoning,adaptive,modalities',[
    (False,False,['text']),(True,False,['text','image']),(True,True,['text','image'])])
def test_v3_prepares_model_metadata_without_changing_global_profile(tmp_path,monkeypatch,reasoning,adaptive,modalities):
    runner=module('guest_agent_pi');monkeypatch.setattr(runner,'RUN',tmp_path/'run')
    monkeypatch.setattr(runner.os,'chown',lambda *args:None)
    before=json.dumps(runner.PI_MODELS,sort_keys=True)
    value=config();value['inference_limits'].update(reasoning=reasoning,adaptive_thinking=adaptive,input_modalities=modalities)
    _,env=runner.prepare(value)
    model=json.loads((tmp_path/'run/home/pi/models.json').read_text())['providers']['gateway']['models'][0]
    assert model['id']=='auto' and model['input']==modalities
    assert model['contextWindow']==8192 and model['maxTokens']==4096 and model['reasoning']==reasoning
    assert model['compat']['forceAdaptiveThinking'] is adaptive
    assert model['compat']['supportsEagerToolInputStreaming'] is False
    assert model['compat']['supportsCacheControlOnTools'] is False
    args=runner.pi_argv(PROFILE,inference_limits=value['inference_limits'])
    assert args[args.index('--thinking')+1]==('medium' if reasoning else 'off')
    if 'image' not in modalities:
        assert 'This selected model accepts text only.' in args[-1]
        assert 'This runtime supports image input.' not in args[-1]
    assert before==json.dumps(runner.PI_MODELS,sort_keys=True)
    assert env['ANTHROPIC_API_KEY']==value['inference_capability']
    assert 'MANIFEST_AGENT_KEY' not in env


def test_v3_manual_thinking_compatibility_is_isolated_from_other_runs_and_legacy():
    runner=module('guest_agent_pi')
    entry=runner.inference_entry(PROFILE,dict(LIMITS,reasoning=True))
    assert entry['reasoning'] is True and entry['thinking']=='medium'
    assert entry['compat']['forceAdaptiveThinking'] is False
    entry['compat']['supportsEagerToolInputStreaming']=True
    other=runner.inference_entry(PROFILE,dict(LIMITS,reasoning=True,adaptive_thinking=True))
    assert other['compat']['forceAdaptiveThinking'] is True
    assert other['compat']['supportsEagerToolInputStreaming'] is False
    assert runner.inference_entry(PROFILE)['compat']['forceAdaptiveThinking'] is True
    assert runner.PI_MODELS[PROFILE]['compat']['supportsEagerToolInputStreaming'] is False


def test_v3_workspace_credentials_still_use_native_gws(tmp_path,monkeypatch):
    runner=module('guest_agent_pi');monkeypatch.setattr(runner,'RUN',tmp_path/'run')
    root=tmp_path/'runtime';root.mkdir();gws=root/'gws';gws.write_bytes(b'fake');gws.chmod(0o755)
    monkeypatch.setattr(runner,'ROOT',root);monkeypatch.setattr(runner.os,'chown',lambda *args:None)
    value=config(workspace=True);_,env=runner.prepare(value)
    assert env['GOOGLE_WORKSPACE_CLI_TOKEN']==value['workspace_credential']['access_token']
    assert (runner.RUN/'bin/gws').is_symlink()
    assert json.loads((runner.RUN/'workspace.json').read_text())==value['workspace_credential']
    assert 'native gws' in runner.pi_argv(PROFILE,workspace=True,inference_limits=value['inference_limits'])[-1]
    runner.cleanup_capabilities()
    assert not (runner.RUN/'workspace.json').exists()


