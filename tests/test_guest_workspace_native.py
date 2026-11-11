"""Native GWS receives only an expiring, read-only Google access credential."""
import io
import json
import time

import pytest

from test_guest_agent_pi import envelope, module, wire
from gmail_search.gateway.full_agent_remote import validate_bootstrap
from gmail_search.gateway.registry import AccessDenied

READ='https://www.googleapis.com/auth/drive.readonly'


def native():
    return envelope()|{'version':2,'workspace_credential':{'access_token':'ya29.native-google-token',
        'expires_at':time.time()+300,'scopes':[READ,'https://www.googleapis.com/auth/gmail.readonly','openid','email']}}


def host_validate(value):
    validate_bootstrap(wire(value),value['prompt'])


def test_v2_native_roundtrip_and_v1_unchanged():
    boot=module('guest_agent_bootstrap');value=native()
    assert boot.read_config(io.BytesIO(wire(value)).read)==value
    host_validate(value)
    assert boot.validate_config(envelope())==envelope()
    host_validate(envelope())


@pytest.mark.parametrize('mutate',[
    lambda v:v.update(version=1),lambda v:v.pop('workspace_credential'),
    lambda v:v.update(profile='mail-agent-claude-v1'),lambda v:v.update(workspace_capability='7'*64),
    lambda v:v['workspace_credential'].update(refresh_token='forbidden'),
    lambda v:v['workspace_credential'].update(access_token='short'),
    lambda v:v['workspace_credential'].update(access_token='x'*8193),
    lambda v:v['workspace_credential'].update(access_token='has spaces'),
    lambda v:v['workspace_credential'].update(access_token='é'*10),
    lambda v:v['workspace_credential'].update(expires_at=time.time()-1),
    lambda v:v['workspace_credential'].update(expires_at=True),
    lambda v:v['workspace_credential'].update(expires_at=float('inf')),
    lambda v:v['workspace_credential'].update(scopes=[]),
    lambda v:v['workspace_credential'].update(scopes=['https://www.googleapis.com/auth/gmail.readonly']),
    lambda v:v['workspace_credential'].update(scopes=[READ,'https://www.googleapis.com/auth/drive']),
    lambda v:v['workspace_credential'].update(scopes=[READ,READ]),
])
def test_host_and_guest_refuse_invalid_native_authority(mutate):
    value=native();mutate(value)
    with pytest.raises(ValueError):module('guest_agent_bootstrap').validate_config(value)
    with pytest.raises(AccessDenied):host_validate(value)


@pytest.fixture
def runner(tmp_path,monkeypatch):
    runner=module('guest_agent_pi')
    monkeypatch.setattr(runner,'RUN',tmp_path/'run')
    runtime=tmp_path/'runtime';runtime.mkdir();binary=runtime/'gws';binary.write_bytes(b'fake binary');binary.chmod(0o755)
    monkeypatch.setattr(runner,'ROOT',runtime)
    monkeypatch.setattr(runner.os,'chown',lambda *args:None)
    monkeypatch.setattr(runner,'JITI_CACHE_IMAGE',tmp_path/'no-cache')
    return runner


def test_native_prepare_private_descriptor_env_and_symlink(runner):
    value=native();cwd,env=runner.prepare(value)
    descriptor=runner.RUN/'workspace.json';launcher=runner.RUN/'bin/gws'
    assert json.loads(descriptor.read_text())==value['workspace_credential']
    assert descriptor.stat().st_mode&0o777==0o600
    assert runner.RUN.stat().st_mode&0o777==0o700
    assert launcher.is_symlink() and launcher.resolve()==runner.ROOT/'gws'
    assert env['PATH'].split(':')[0]==str(runner.RUN/'bin')
    assert env['GOOGLE_WORKSPACE_CLI_TOKEN']==value['workspace_credential']['access_token']
    assert env['GOOGLE_WORKSPACE_CLI_CONFIG_DIR']==str(runner.RUN/'home/gws')
    assert env['GOOGLE_APPLICATION_CREDENTIALS']==str(runner.RUN/'absent-adc.json')
    assert not (runner.RUN/'absent-adc.json').exists()
    assert env['CLOUDSDK_CONFIG']==str(runner.RUN/'home/cloud')
    assert env['HTTPS_PROXY']=='http://127.0.0.1:18080'
    assert env['NO_PROXY']=='127.0.0.1,localhost'
    assert value['workspace_credential']['access_token'] not in (runner.RUN/'home/pi/models.json').read_text()
    assert json.loads((runner.RUN/'capabilities.json').read_text())==value['tool_config']
    prompt=runner.pi_argv(workspace=True)[-1]
    assert 'gws schema' in prompt and 'native' in prompt and 'read-only' in prompt
    runner.cleanup_capabilities()
    assert not descriptor.exists() and not launcher.is_symlink() and runner.RUN.exists()


def test_v1_never_gets_workspace_credentials_proxy_or_launcher(runner):
    _,env=runner.prepare(envelope())
    assert not any(key.startswith('GOOGLE_') or key.endswith('_PROXY') for key in env)
    assert not (runner.RUN/'workspace.json').exists() and not (runner.RUN/'bin').exists()


def test_native_binary_is_required_before_native_credentials_are_written(runner):
    (runner.ROOT/'gws').unlink()
    with pytest.raises(runner.RunnerError):runner.prepare(native())
    assert not (runner.RUN/'workspace.json').exists()


@pytest.mark.asyncio
async def test_native_partial_prepare_failure_removes_all_private_files(runner,monkeypatch):
    def fail(*args,**kwargs):raise RuntimeError('settings unavailable')
    monkeypatch.setattr(runner,'write_pi_dir',fail)
    with pytest.raises(RuntimeError):await runner.run(native())
    assert not (runner.RUN/'workspace.json').exists()
    assert not (runner.RUN/'bin/gws').is_symlink()
    assert not (runner.RUN/'capabilities.json').exists()


@pytest.mark.asyncio
async def test_native_run_redacts_actual_token_and_cleans_after_close(runner,monkeypatch):
    value=native();token=value['workspace_credential']['access_token'];events=[]
    class Sink:
        def __init__(self,*args):pass
        async def __call__(self,event):events.append(event)
    async def start(*args,**kwargs):return object()
    async def stop(*args):pass
    async def drive(proc,prompt,sink,**kwargs):
        assert token in kwargs['secrets']
        await sink(runner.bound_event({'type':'text','text':token},kwargs['secrets']))
    monkeypatch.setattr(runner,'EventSink',Sink);monkeypatch.setattr(runner,'start_process',start)
    monkeypatch.setattr(runner,'stop_process',stop);monkeypatch.setattr(runner,'drive',drive)
    await runner.run(value)
    assert {'type':'text','text':'[REDACTED]'} in events and token not in json.dumps(events)
    assert not (runner.RUN/'workspace.json').exists() and not (runner.RUN/'bin/gws').is_symlink()


def test_cleanup_never_follows_guest_replaced_bin(runner,tmp_path):
    runner.RUN.mkdir();target=tmp_path/'target';target.mkdir();(target/'gws').write_text('keep')
    (runner.RUN/'bin').symlink_to(target,target_is_directory=True)
    runner.cleanup_capabilities()
    assert (target/'gws').read_text()=='keep'


def test_verified_scope_contract_is_identical_in_host_and_guest():
    from gmail_search.gateway.google_read_credentials import _READ_SCOPES
    from gmail_search.gateway.full_agent_remote import _WORKSPACE_SCOPES
    assert _WORKSPACE_SCOPES==_READ_SCOPES==module('guest_agent_bootstrap')._WORKSPACE_SCOPES
    value=native();value['workspace_credential']['scopes']=sorted(_READ_SCOPES)
    host_validate(value)
    assert module('guest_agent_bootstrap').validate_config(value)==value


def test_native_printable_token_is_redacted_after_json_escaping():
    runner=module('guest_agent_pi');token='ya29.native"token\\suffix'
    value=native();value['workspace_credential']['access_token']=token
    module('guest_agent_bootstrap').validate_config(value)
    event=runner.bound_event({'type':'text','text':'credential '+token},[token])
    assert event['text']=='credential [REDACTED]'


@pytest.mark.asyncio
@pytest.mark.parametrize('token',['ya29.'+'x'*500,'7'*64,'ya29.native"token\\suffix'])
async def test_streaming_redacts_tokens_across_every_flush_boundary(monkeypatch,token):
    runner=module('guest_agent_pi');events=[]
    monkeypatch.setattr(runner,'DELTA_FLUSH_CHARS',1)
    async def emit(event):events.append(event)
    buffer=runner.DeltaBuffer(emit,[token])
    for text in ('before ',*token,' after'):
        record={'type':'message_update','assistantMessageEvent':{'type':'text_delta','delta':text}}
        await buffer.add(runner.normalize(record,[token])['text'])
    await buffer.flush()
    assert ''.join(event['text'] for event in events)=='before [REDACTED] after'


@pytest.mark.asyncio
async def test_streaming_final_flush_hides_partial_token_and_keeps_plain_text_prompt(monkeypatch):
    runner=module('guest_agent_pi');events=[];token='ya29.private-token'
    monkeypatch.setattr(runner,'DELTA_FLUSH_CHARS',1)
    async def emit(event):events.append(event)
    buffer=runner.DeltaBuffer(emit,[token])
    await buffer.add('ordinary text ')
    assert events==[{'type':'text_delta','text':'ordinary text '}]
    await buffer.add(token[:8])
    assert len(events)==1
    await buffer.flush()
    assert events[-1]=={'type':'text_delta','text':'[REDACTED]'}
    await buffer.add('next answer')
    await buffer.flush()
    assert events[-1]=={'type':'text_delta','text':'next answer'}


def test_stderr_tail_redacts_before_truncating_at_google_token_boundary(tmp_path):
    runner=module('guest_agent_pi');token='ya29.synthetic-google-access-token'
    stderr=tmp_path/'stderr'
    stderr.write_text(token+'x'*(runner.STDERR_TAIL_BYTES-len(token)+1))
    result=runner.stderr_tail(stderr,[token])
    assert token not in result and token[1:] not in result
    assert '[REDACTED]' in result
    assert len(result.encode())<=runner.STDERR_TAIL_BYTES


def test_stderr_tail_masks_file_ending_in_partial_google_token(tmp_path):
    runner=module('guest_agent_pi');token='ya29.synthetic-google-access-token'
    stderr=tmp_path/'stderr';stderr.write_text('startup '+token[:-3])
    assert runner.stderr_tail(stderr,[token])=='startup [REDACTED]'


def test_stderr_tail_long_token_and_multiple_redactions_stay_private(tmp_path):
    runner=module('guest_agent_pi');token='ya29.'+'x'*4000
    stderr=tmp_path/'stderr';stderr.write_text('startup '+token)
    assert runner.stderr_tail(stderr,[token])=='startup [REDACTED]'
    stderr.write_text(token*4+' complete')
    result=runner.stderr_tail(stderr,[token])
    assert 'x'*20 not in result and result.endswith('[REDACTED] complete')


def test_stderr_tail_without_credentials_retains_bounded_last_output(tmp_path):
    runner=module('guest_agent_pi');stderr=tmp_path/'stderr'
    stderr.write_text('x'*3000+' final diagnostic')
    result=runner.stderr_tail(stderr,[])
    assert result.endswith(' final diagnostic') and len(result)==runner.STDERR_TAIL_BYTES


@pytest.mark.asyncio
@pytest.mark.parametrize('text,token',[('happy','ya29.google-read-token'),('42','2'+'f'*63)])
async def test_stream_final_flush_preserves_short_incidental_secret_prefix(monkeypatch,text,token):
    runner=module('guest_agent_pi');events=[]
    monkeypatch.setattr(runner,'DELTA_FLUSH_CHARS',1)
    async def emit(event):events.append(event)
    buffer=runner.DeltaBuffer(emit,[token])
    await buffer.add(text)
    await buffer.flush()
    assert ''.join(event['text'] for event in events)==text


@pytest.mark.parametrize('text,token',[('happy','ya29.google-read-token'),('42','2'+'f'*63)])
def test_stderr_tail_preserves_short_incidental_secret_prefix(tmp_path,text,token):
    runner=module('guest_agent_pi');stderr=tmp_path/'stderr';stderr.write_text(text)
    assert runner.stderr_tail(stderr,[token])==text
