"""Fixed runner contract; synthetic subprocesses never call a provider."""
import asyncio
import importlib
import io
import json
from pathlib import Path
import struct
import sys

import pytest

WORKER=Path(__file__).parents[1]/'deploy/public/worker'
sys.path.insert(0,str(WORKER))


def envelope(profile='mail-agent-pi-v1'):
    return {'version':1,'profile':profile,'prompt':'Find invoices; $(touch /tmp/no)\nΔ',
            'tool_config':{'version':3,'tool_profile':'mail-raw-mcp-v3','capabilities':{
                'sql':'1'*64,'retrieval':'2'*64,'artifact':'3'*64,'attachment':'4'*64}},
            'inference_capability':'5'*64,'events_capability':'6'*64}


def module(name):
    assert (WORKER/(name+'.py')).exists(), 'Fixed guest runner is not implemented'
    return importlib.import_module(name)


@pytest.fixture(autouse=True)
def private_jiti_cache(tmp_path,monkeypatch):
    """Keep prepare() off the host's /tmp/jiti and /tmp/runtime."""
    runner=module('guest_agent_pi')
    monkeypatch.setattr(runner,'JITI_CACHE_IMAGE',tmp_path/'no-image-cache')
    monkeypatch.setattr(runner,'JITI_CACHE',tmp_path/'jiti')


def wire(value):
    raw=json.dumps(value).encode()
    return struct.pack('!I',len(raw))+raw


def test_prompt_roundtrip_and_historical_bootstrap_unchanged():
    boot=module('guest_agent_bootstrap')
    value=envelope()
    assert boot.read_config(io.BytesIO(wire(value)).read)==value
    old=importlib.import_module('guest_run_bootstrap')
    with pytest.raises(ValueError):old.read_config(io.BytesIO(wire(value)).read)


@pytest.mark.parametrize('mutate',[
    lambda v:v.update(owner_id='bob'),lambda v:v.update(profile='legacy-mail-v1'),
    lambda v:v.update(version=True),lambda v:v.update(prompt=''),
    lambda v:v.update(prompt='é'*8193),lambda v:v.update(prompt='a\x00b'),
    lambda v:v.update(inference_capability='provider-secret'),
    lambda v:v['tool_config'].update(version=2,tool_profile='mail-read-v2'),
    lambda v:v['tool_config']['capabilities'].update(events='7'*64),
])
def test_closed_envelope(mutate):
    boot=module('guest_agent_bootstrap'); value=envelope(); mutate(value)
    with pytest.raises(ValueError):boot.read_config(io.BytesIO(wire(value)).read)


def test_frame_bounds_duplicates_and_eof():
    boot=module('guest_agent_bootstrap')
    for payload in (struct.pack('!I',32769),wire(envelope())+b'x',b'\0\0\0\x07{"a":1}',
                    struct.pack('!I',13)+b'{"a":1,"a":2}'):
        with pytest.raises(ValueError):boot.read_config(io.BytesIO(payload).read)


@pytest.mark.asyncio
async def test_real_subprocess_receives_prompt_and_streams_before_completion(tmp_path):
    runner=module('guest_agent_pi'); marker=tmp_path/'ack'
    code='''import sys,json,time,pathlib
p=json.loads(sys.stdin.readline())
print(json.dumps({'type':'tool_execution_start','toolName':'bash','args':{'command':p['message']}}),flush=True)
while not pathlib.Path(sys.argv[1]).exists():time.sleep(.01)
print(json.dumps({'type':'message_end','message':{'role':'assistant','content':[{'type':'text','text':'answer'}],'stopReason':'stop'}}),flush=True)
print(json.dumps({'type':'agent_end'}),flush=True)
for line in sys.stdin: pass
'''
    events=[]
    async def emit(event):
        events.append(event)
        if event['type']=='tool_start':
            assert event['args']['command']==envelope()['prompt']
            marker.touch()
    proc=await asyncio.create_subprocess_exec(sys.executable,'-u','-c',code,str(marker),
        stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,start_new_session=True,limit=65536)
    await runner.drive(proc,envelope()['prompt'],emit,deadline=asyncio.get_running_loop().time()+3)
    assert proc.returncode is not None
    assert [e['type'] for e in events]==['tool_start','text']
    assert events[-1]['text']=='answer'


@pytest.mark.asyncio
async def test_cancellation_reaps_child_before_return():
    runner=module('guest_agent_pi')
    proc=await asyncio.create_subprocess_exec(sys.executable,'-c','import time;time.sleep(30)',
        stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,start_new_session=True)
    task=asyncio.create_task(runner.drive(proc,'hello',lambda e:None,deadline=asyncio.get_running_loop().time()+10))
    await asyncio.sleep(.03); task.cancel(); task.cancel()
    with pytest.raises(asyncio.CancelledError):await task
    assert proc.returncode is not None


def test_fixed_argv_and_capability_redaction():
    runner=module('guest_agent_pi')
    argv=runner.pi_argv()
    assert '--mode' in argv and argv[argv.index('--mode')+1]=='rpc'
    assert envelope()['prompt'] not in argv
    names=set(argv[argv.index('--tools')+1].split(','))
    assert len(names)==16 and 'mail_judge' in names and 'subagent' not in names
    assert {'bash','read','edit','write','grep','find','ls'}<=names
    event=runner.normalize({'type':'tool_execution_start','toolName':'bash','args':{'x':'5'*64}},['5'*64])
    assert '5'*64 not in json.dumps(event)


@pytest.mark.asyncio
@pytest.mark.parametrize('record',[
    '',json.dumps({'type':'agent_end'}),'{bad json}\n',
    json.dumps({'type':'message_end','message':{'role':'assistant','stopReason':'error'}}),
    json.dumps({'type':'response','success':False}),
    'x'*65537,
])
async def test_invalid_or_answerless_stream_reaps(record):
    runner=module('guest_agent_pi')
    code='import sys;sys.stdin.readline();sys.stdout.write(sys.argv[1]+"\\n");sys.stdout.flush()'
    proc=await asyncio.create_subprocess_exec(sys.executable,'-c',code,record,
        stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,start_new_session=True,limit=65536)
    async def emit(event):pass
    with pytest.raises((ValueError,asyncio.IncompleteReadError)):
        await runner.drive(proc,'hello',emit,deadline=asyncio.get_running_loop().time()+2)
    assert proc.returncode is not None


@pytest.mark.asyncio
async def test_repeated_cancel_waits_for_owned_cleanup(monkeypatch):
    runner=module('guest_agent_pi'); entered=asyncio.Event(); gate=asyncio.Event()
    original=runner.stop_process
    async def slow_stop(proc):
        entered.set();await gate.wait();await original(proc)
    monkeypatch.setattr(runner,'stop_process',slow_stop)
    proc=await asyncio.create_subprocess_exec(sys.executable,'-c','import time;time.sleep(30)',
        stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,start_new_session=True)
    task=asyncio.create_task(runner.drive(proc,'hello',lambda e:None,deadline=asyncio.get_running_loop().time()+5))
    await asyncio.sleep(.02);task.cancel();await entered.wait();task.cancel()
    await asyncio.sleep(.02);assert not task.done()
    gate.set()
    with pytest.raises(asyncio.CancelledError):await task
    assert proc.returncode is not None


@pytest.mark.asyncio
async def test_cancel_during_spawn_still_reaps_acquired_process(monkeypatch):
    runner=module('guest_agent_pi'); entered=asyncio.Event();gate=asyncio.Event();processes=[]
    original=asyncio.create_subprocess_exec
    async def gated(*args,**kwargs):
        proc=await original(*args,**kwargs);processes.append(proc);entered.set();await gate.wait();return proc
    monkeypatch.setattr(runner.asyncio,'create_subprocess_exec',gated)
    assert hasattr(runner,'start_process'), 'Spawn cancellation must retain process ownership'
    task=asyncio.create_task(runner.start_process(sys.executable,'-c','import time;time.sleep(30)',start_new_session=True))
    await entered.wait();task.cancel();await asyncio.sleep(.02);assert not task.done()
    gate.set()
    with pytest.raises(asyncio.CancelledError):await task
    assert processes[0].returncode is not None


def test_prepare_pins_configuration_and_keeps_caps_out_of_model_file(tmp_path,monkeypatch):
    runner=module('guest_agent_pi');monkeypatch.setattr(runner,'RUN',tmp_path/'run')
    monkeypatch.setattr(runner.os,'chown',lambda *args:None)
    cwd,env=runner.prepare(envelope())
    assert cwd.stat().st_mode & 0o777 == 0o700
    persisted=json.loads((tmp_path/'run/capabilities.json').read_text())
    assert persisted==envelope()['tool_config']
    models=(tmp_path/'run/home/pi/models.json').read_text()
    assert json.loads(models)['providers']['gateway']['models'][0]['input'] == ['text', 'image']
    assert envelope()['inference_capability'] not in models
    assert env['ANTHROPIC_API_KEY']==envelope()['inference_capability']
    assert envelope()['events_capability'] not in json.dumps(env)
    assert len(env['MCP_DIRECT_TOOLS'].split(','))==9 and 'mail/read_linked_document_batch' not in env['MCP_DIRECT_TOOLS']
    with pytest.raises(FileExistsError):runner.prepare(envelope())



def test_the_image_extension_cache_seeds_pis_cache(tmp_path,monkeypatch):
    runner=module('guest_agent_pi')
    monkeypatch.setattr(runner.os,'chown',lambda *args:None)
    image=tmp_path/'image-cache';image.mkdir();(image/'index.abc.mjs').write_text('compiled')
    monkeypatch.setattr(runner,'JITI_CACHE_IMAGE',image)
    assert runner.seed_jiti_cache() is None
    assert (tmp_path/'jiti/index.abc.mjs').read_text()=='compiled'


def test_a_failed_seed_is_reported_and_leaves_no_partial_cache(tmp_path,monkeypatch):
    runner=module('guest_agent_pi')
    image=tmp_path/'image-cache';image.mkdir();(image/'index.abc.mjs').write_text('compiled')
    monkeypatch.setattr(runner,'JITI_CACHE_IMAGE',image)
    def refuse(*args):raise PermissionError(1,'denied')
    monkeypatch.setattr(runner.os,'chown',refuse)
    assert runner.seed_jiti_cache()=='PermissionError errno=1'
    assert not (tmp_path/'jiti').exists()
    monkeypatch.setattr(runner,'JITI_CACHE_IMAGE',tmp_path/'missing')
    assert runner.seed_jiti_cache()=='no image cache'

class FakeWriter:
    def __init__(self):self.body=b'';self.closed=False;self.aborted=False;self.transport=self
    def write(self,data):self.body+=data
    async def drain(self):pass
    def close(self):self.closed=True
    def abort(self):self.aborted=True
    async def wait_closed(self):pass


@pytest.mark.asyncio
@pytest.mark.parametrize('response',[
    b'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 8\r\n\r\n{"seq":1}',
    b'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 8\r\nContent-Length: 8\r\n\r\n{"seq":1}',
    b'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{"seq":true}',
    b'HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n',
])
async def test_event_sink_rejects_bad_ack_and_closes(response,monkeypatch):
    runner=module('guest_agent_pi');reader=asyncio.StreamReader();reader.feed_data(response);reader.feed_eof();writer=FakeWriter()
    async def opened(host,port,**kwargs):
        assert (host,port)==('127.0.0.1',18080)
        return reader,writer
    monkeypatch.setattr(runner.asyncio,'open_connection',opened)
    with pytest.raises(ValueError):await runner.EventSink('6'*64)({'type':'text','text':'answer'})
    assert writer.closed and writer.aborted
    assert writer.body.startswith(b'POST /v1/events HTTP/1.1\r\n')
    assert b'Authorization: Bearer '+b'6'*64 in writer.body


@pytest.mark.asyncio
async def test_event_sink_accepts_exact_ack(monkeypatch):
    runner=module('guest_agent_pi');reader=asyncio.StreamReader()
    reader.feed_data(b'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 10\r\n\r\n{"seq": 1}');reader.feed_eof()
    writer=FakeWriter()
    async def opened(*args,**kwargs):return reader,writer
    monkeypatch.setattr(runner.asyncio,'open_connection',opened)
    await runner.EventSink('6'*64)({'type':'text','text':'answer'})
    assert writer.closed and writer.aborted


@pytest.mark.asyncio
async def test_full_run_uses_separate_caps_and_drains_bridge(tmp_path,monkeypatch):
    runner=module('guest_agent_pi');monkeypatch.setattr(runner,'RUN',tmp_path/'run')
    monkeypatch.setattr(runner.os,'chown',lambda *args:None)
    original=asyncio.create_subprocess_exec;processes=[];events=[]
    async def start(*args,**kwargs):
        if args[0]=='/usr/bin/python3':
            argv=[sys.executable,'-c','import time;time.sleep(30)']
            kwargs={}
        else:
            assert kwargs['env']['ANTHROPIC_API_KEY']=='5'*64
            assert '6'*64 not in json.dumps(kwargs['env'])
            argv=[sys.executable,'-u','-c',
                'import sys,json; p=json.loads(sys.stdin.readline()); '
                'print(json.dumps({"type":"message_end","message":{"role":"assistant","content":[{"type":"text","text":p["message"]}]}}),flush=True); '
                'print(json.dumps({"type":"agent_end"}),flush=True); sys.stdin.read()']
        proc=await original(*argv,stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,start_new_session=True)
        processes.append(proc);return proc
    class Sink:
        def __init__(self,cap):assert cap=='6'*64
        async def __call__(self,event):events.append(event)
    monkeypatch.setattr(runner,'start_process',start);monkeypatch.setattr(runner,'EventSink',Sink)
    await runner.run(envelope())
    events=[{k:v for k,v in e.items() if k not in ('model_ms','elapsed_ms')} for e in events]
    assert events==[{'type':'status','state':'running'}, {'type':'text','text':envelope()['prompt']},
                    {'type':'status','state':'runner_completed'}]
    assert len(processes)==2 and all(p.returncode is not None for p in processes)
    assert not (tmp_path/'run/capabilities.json').exists()


def test_model_key_uses_pi_environment_template_and_fixed_mail_guidance(tmp_path,monkeypatch):
    runner=module('guest_agent_pi');monkeypatch.setattr(runner,'RUN',tmp_path/'run')
    monkeypatch.setattr(runner.os,'chown',lambda *args:None)
    runner.prepare(envelope())
    provider=json.loads((tmp_path/'run/home/pi/models.json').read_text())['providers']['gateway']
    assert provider['apiKey']=='${ANTHROPIC_API_KEY}'
    argv=runner.pi_argv()
    assert '--append-system-prompt' in argv
    assert '[art:' in argv[argv.index('--append-system-prompt')+1]


def test_large_tool_display_is_explicitly_shortened_and_redacted_without_mutating_result():
    runner=module('guest_agent_pi')
    secret='5'*64
    result={'content':[{'type':'text','text':secret+'é'*100000}]}
    event=runner.normalize({'type':'tool_execution_end','toolName':'mail_get_thread_batch','result':result},[secret])
    assert event['result']['display_truncated'] is True
    assert event['result']['original_bytes'] > 65536
    assert secret not in json.dumps(event)
    assert len(json.dumps(event,ensure_ascii=False,separators=(',',':')).encode())<=65536
    assert result['content'][0]['text']==secret+'é'*100000


@pytest.mark.asyncio
async def test_large_rpc_tool_and_repeated_agent_end_transcript_do_not_abort_answer():
    runner=module('guest_agent_pi')
    code='''import sys,json
sys.stdin.readline()
result={'content':[{'type':'text','text':'x'*(5*1024*1024)}]}
print(json.dumps({'type':'tool_execution_end','toolName':'mail_get_thread_batch','result':result}),flush=True)
print(json.dumps({'type':'message_end','message':{'role':'assistant','content':[{'type':'text','text':'Complete answer'}]}}),flush=True)
print(json.dumps({'type':'agent_end','messages':[result,result]}),flush=True)
'''
    proc=await asyncio.create_subprocess_exec(sys.executable,'-u','-c',code,
        stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,start_new_session=True,limit=32*1024**2)
    events=[]
    async def emit(event):events.append(event)
    await runner.drive(proc,'hello',emit,deadline=asyncio.get_running_loop().time()+5)
    assert [event['type'] for event in events]==['tool_result','text']
    assert events[0]['result']['display_truncated'] is True
    assert events[-1]['text']=='Complete answer'
    assert proc.returncode is not None


def test_the_gemini_profile_points_pi_at_the_gateways_google_route(tmp_path,monkeypatch):
    """Pi's Google client appends /models/<id>:streamGenerateContent to baseUrl;
    the worker relay admits exactly /v1beta/models/gemini-3.8-flash:streamGenerateContent?alt=sse."""
    runner=module('guest_agent_pi');monkeypatch.setattr(runner,'RUN',tmp_path/'run')
    monkeypatch.setattr(runner.os,'chown',lambda *args:None)
    gemini=envelope('mail-agent-pi-gemini-v1')
    cwd,env=runner.prepare(gemini)
    provider=json.loads((tmp_path/'run/home/pi/models.json').read_text())['providers']['gateway']
    assert provider['api']=='google-generative-ai'
    assert provider['baseUrl']=='http://127.0.0.1:18080/v1beta'
    assert provider['apiKey']=='${GEMINI_API_KEY}'
    assert [m['id'] for m in provider['models']]==['gemini-3.8-flash']
    assert env['GEMINI_API_KEY']==gemini['inference_capability']
    assert 'ANTHROPIC_API_KEY' not in env and 'ANTHROPIC_BASE_URL' not in env
    argv=runner.pi_argv('mail-agent-pi-gemini-v1')
    assert argv[argv.index('--model')+1]=='gemini-3.8-flash'
    assert argv[argv.index('--thinking')+1]=='medium'


def test_a_non_pi_profile_is_refused_by_the_pi_runner(tmp_path,monkeypatch):
    runner=module('guest_agent_pi');monkeypatch.setattr(runner,'RUN',tmp_path/'run')
    with pytest.raises(runner.RunnerError):runner.prepare(envelope('mail-agent-claude-v1'))


@pytest.mark.parametrize('profile,model',[
    ('mail-agent-pi-opus-v1','claude-opus-5'),
    ('mail-agent-pi-sonnet-5-5-v1','claude-sonnet-5-5'),
    ('mail-agent-pi-sonnet-4-6-v1','claude-sonnet-4-6')])
def test_claude_profiles_use_native_adaptive_messages(tmp_path,monkeypatch,profile,model):
    runner=module('guest_agent_pi');monkeypatch.setattr(runner,'RUN',tmp_path/'run')
    monkeypatch.setattr(runner.os,'chown',lambda *args:None)
    opus=envelope(profile)
    cwd,env=runner.prepare(opus)
    provider=json.loads((tmp_path/'run/home/pi/models.json').read_text())['providers']['gateway']
    assert (provider['api'],provider['baseUrl'])==('anthropic-messages','http://127.0.0.1:18080')
    assert provider['models'][0]['id']==model
    assert provider['models'][0]['compat']['forceAdaptiveThinking'] is True
    assert [m['id'] for m in provider['models']]==[model]
    assert env['ANTHROPIC_API_KEY']==opus['inference_capability'] and 'OPENROUTER_API_KEY' not in env


def test_text_deltas_are_normalized_and_redacted():
    runner=module('guest_agent_pi')
    update=lambda delta:{'type':'message_update','assistantMessageEvent':{'type':'text_delta','delta':delta}}
    assert runner.normalize(update('Three heaters'))=={'type':'text_delta','text':'Three heaters'}
    assert runner.normalize(update('key '+'5'*64),['5'*64])=={'type':'text_delta','text':'key [REDACTED]'}
    assert runner.normalize({'type':'message_update','assistantMessageEvent':{'type':'thinking_delta','delta':'x'}}) is None


@pytest.mark.asyncio
async def test_delta_buffer_coalesces_by_size_and_time():
    runner=module('guest_agent_pi')
    sent,now=[],[0.0]
    async def emit(event):sent.append(event['text'])
    buffer=runner.DeltaBuffer(emit,(),clock=lambda:now[0])
    for word in ('a','b','c'):await buffer.add(word)
    assert sent==[]                      # small and quick: still buffered
    now[0]=runner.DELTA_FLUSH_SECONDS
    await buffer.add('d')
    assert sent==['abcd']                # time bound reached
    await buffer.add('x'*runner.DELTA_FLUSH_CHARS)
    assert sent[-1]=='x'*runner.DELTA_FLUSH_CHARS  # size bound reached
    await buffer.add('tail');await buffer.flush()
    assert sent[-1]=='tail'


def test_step_clock_times_model_turns_and_tools():
    runner=module('guest_agent_pi')
    now=[0.0]
    steps=runner.StepClock(clock=lambda:now[0])
    now[0]=2.0
    start=steps.stamp({'toolCallId':'c1'},{'type':'tool_start','name':'mail_search_emails_batch'})
    now[0]=3.5
    result=steps.stamp({'toolCallId':'c1'},{'type':'tool_result','name':'mail_search_emails_batch'})
    now[0]=4.0
    answer=steps.stamp({},{'type':'text','text':'done'})
    assert start['model_ms']==2000 and result['elapsed_ms']==1500 and answer['model_ms']==500


def test_subagents_load_only_for_prompts_with_the_routers_planning_hint():
    runner=module('guest_agent_pi')
    assert not runner.wants_workflow('what heaters did I buy')
    assert runner.wants_workflow('compare vendors\n\n'+runner.WORKFLOW_MARKER+' Give each part ...')
    argv=runner.pi_argv(workflow=True)
    assert 'subagent' in argv[argv.index('--tools')+1].split(',')
    assert str(runner.ROOT/'guest-agent-workflow.ts') in argv
    assert str(runner.ROOT/'guest-agent-workflow.ts') not in runner.pi_argv()


@pytest.mark.asyncio
async def test_startup_report_fires_once_when_pi_is_silent_and_the_run_continues():
    runner=module('guest_agent_pi')
    reader=asyncio.StreamReader()
    proc=type('P',(),{'stdout':reader})()
    reports=[]
    async def report():reports.append(1)
    loop=asyncio.get_running_loop()
    async def feed():
        await asyncio.sleep(0.05);reader.feed_data(b'line\n')
    asyncio.ensure_future(feed())
    raw,report_at=await runner._next_record(proc,loop.time()+0.01,report)
    assert raw==b'line\n' and reports==[1] and report_at is None


@pytest.mark.asyncio
async def test_low_mail_judge_without_thread_read_triggers_one_followup_turn():
    runner=module('guest_agent_pi')
    code='''import sys,json
first=json.loads(sys.stdin.readline())
print(json.dumps({'type':'tool_execution_end','toolName':'mail_search_emails_batch','result':{'content':[{'type':'text','text':'{}'}]}}),flush=True)
print(json.dumps({'type':'tool_execution_end','toolName':'mail_judge','result':{'content':[{'type':'text','text':'{"answers":{"answered":{"type":"noul","noul":0.06}}}'}]}}),flush=True)
print(json.dumps({'type':'message_end','message':{'role':'assistant','content':[{'type':'text','text':'Should I read the thread?'}]}}),flush=True)
print(json.dumps({'type':'agent_end'}),flush=True)
second=json.loads(sys.stdin.readline())
assert 'stopped before fulfilling' in second['message']
print(json.dumps({'type':'tool_execution_end','toolName':'mail_get_thread_batch','result':{'content':[{'type':'text','text':'{}'}]}}),flush=True)
print(json.dumps({'type':'tool_execution_end','toolName':'mail_judge','result':{'content':[{'type':'text','text':'{"answers":{"answered":{"type":"noul","noul":0.85}}}'}]}}),flush=True)
print(json.dumps({'type':'message_end','message':{'role':'assistant','content':[{'type':'text','text':'Read the thread: final answer [ref:t1]'}]}}),flush=True)
print(json.dumps({'type':'agent_end'}),flush=True)
'''
    proc=await asyncio.create_subprocess_exec(sys.executable,'-u','-c',code,
        stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,start_new_session=True,limit=65536)
    events=[]
    async def emit(event):events.append(event)
    await runner.drive(proc,'Summarize Nubank',emit,deadline=asyncio.get_running_loop().time()+5)
    texts=[e['text'] for e in events if e['type']=='text']
    assert texts==['Should I read the thread?','Read the thread: final answer [ref:t1]']
    boundaries=[index for index,event in enumerate(events) if event=={'type':'status','state':'runner_followup'}]
    assert len(boundaries)==1
    boundary=boundaries[0]
    assert events[boundary-1]['type']=='text'
    assert events[boundary+1]['type']=='tool_result'


@pytest.mark.asyncio
async def test_end_of_turn_judge_rejection_triggers_at_most_one_followup(monkeypatch):
    runner=module('guest_agent_pi')
    code='''import sys,json
sys.stdin.readline()
print(json.dumps({'type':'message_end','message':{'role':'assistant','content':[{'type':'text','text':'Want me to search?'}]}}),flush=True)
print(json.dumps({'type':'agent_end'}),flush=True)
second=json.loads(sys.stdin.readline())
assert second['type']=='prompt'
print(json.dumps({'type':'message_end','message':{'role':'assistant','content':[{'type':'text','text':'Completed after nudge'}]}}),flush=True)
print(json.dumps({'type':'agent_end'}),flush=True)
'''
    proc=await asyncio.create_subprocess_exec(sys.executable,'-u','-c',code,
        stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,start_new_session=True,limit=65536)
    calls=[]
    async def judge(prompt,tools,draft):
        calls.append((tools,draft))
        return False
    events=[]
    prompts=[]
    original_write=proc.stdin.write
    def write(data):
        prompts.append(json.loads(data))
        original_write(data)
    monkeypatch.setattr(proc.stdin,'write',write)
    async def emit(event):
        if event=={'type':'status','state':'runner_followup'}:
            assert len(prompts)==1, 'the boundary must precede sending the next prompt'
        events.append(event)
    await runner.drive(proc,'Run a few searches',emit,deadline=asyncio.get_running_loop().time()+5,judge=judge)
    assert len(calls)==1
    assert [e['text'] for e in events if e['type']=='text']==['Want me to search?','Completed after nudge']
    assert [event for event in events if event['type']=='status']==[{'type':'status','state':'runner_followup'}]



async def retry_transcript_process(records):
    code='import sys,json;sys.stdin.readline();[print(json.dumps(r),flush=True) for r in json.loads(sys.argv[1])];sys.stdin.read()'
    return await asyncio.create_subprocess_exec(sys.executable,'-u','-c',code,json.dumps(records),
        stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,start_new_session=True,limit=65536)


@pytest.mark.asyncio
async def test_native_pi_retry_runs_after_intermediate_error_and_agent_end():
    runner=module('guest_agent_pi');events=[]
    records=[
        {'type':'message_end','message':{'role':'assistant','stopReason':'error','errorMessage':'503 private provider detail'}},
        {'type':'agent_end','willRetry':True},
        {'type':'auto_retry_start','attempt':1,'maxAttempts':3,'delayMs':2000,'errorMessage':'503 private provider detail'},
        {'type':'message_end','message':{'role':'assistant','stopReason':'stop','content':[{'type':'text','text':'Recovered answer'}]}},
        {'type':'auto_retry_end','success':True,'attempt':1},
        {'type':'agent_end','willRetry':False},
    ]
    proc=await retry_transcript_process(records)
    async def emit(event):events.append(event)
    await runner.drive(proc,'Finish the research',emit,deadline=asyncio.get_running_loop().time()+3)
    assert [e['text'] for e in events if e['type']=='text']==['Recovered answer']
    assert any(e.get('state')=='model_retrying' for e in events)
    assert 'private provider detail' not in json.dumps(events)
    assert not any(e.get('state')=='runner_followup' for e in events)
    assert proc.returncode is not None


def test_judge_score_reads_pi_formatted_structured_content_blocks():
    runner=module('guest_agent_pi')
    result={'content':[{'type':'text','text':'{"answers":{"answered":{"type":"noul","noul":0.09}}}'},
        {'type':'text','text':'structuredContent:\n{"answers":{"answered":{"type":"noul","noul":0.09}}}'}]}
    assert runner._judge_answered({'result':result})==0.09


@pytest.mark.asyncio
async def test_exhausted_model_error_cannot_complete_an_earlier_draft():
    runner=module('guest_agent_pi')
    records=[{'type':'message_end','message':{'role':'assistant','stopReason':'stop',
        'content':[{'type':'text','text':'Earlier draft'}]}},
        {'type':'message_end','message':{'role':'assistant','stopReason':'error'}},
        {'type':'agent_end','willRetry':False}]
    proc=await retry_transcript_process(records)
    async def emit(event):pass
    with pytest.raises(runner.RunnerError):
        await runner.drive(proc,'Finish',emit,deadline=asyncio.get_running_loop().time()+3)
    assert proc.returncode is not None


@pytest.mark.asyncio
async def test_cancelling_native_retry_wait_reaps_process():
    runner=module('guest_agent_pi');retrying=asyncio.Event()
    records=[{'type':'message_end','message':{'role':'assistant','stopReason':'error'}},
        {'type':'agent_end','willRetry':True},
        {'type':'auto_retry_start','attempt':1,'maxAttempts':3}]
    proc=await retry_transcript_process(records)
    async def emit(event):
        if event.get('state')=='model_retrying':retrying.set()
    task=asyncio.create_task(runner.drive(proc,'Finish',emit,deadline=asyncio.get_running_loop().time()+5))
    await asyncio.wait_for(retrying.wait(),2);task.cancel()
    with pytest.raises(asyncio.CancelledError):await task
    assert proc.returncode is not None
