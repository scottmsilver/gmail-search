from types import SimpleNamespace
import asyncio
import json

import httpx
import pytest

from gmail_search.gateway.capabilities import Capabilities
from gmail_search.gateway.escalation import RunEscalation
from gmail_search.gateway.registry import Registry


def routes():
    from gmail_search.gateway.manifest import parse_manifest_routes
    return parse_manifest_routes({'default':['anthropic/claude-sonnet-5-5','anthropic/claude-opus-5'],
        'sonnet-5-5':['anthropic/claude-sonnet-5-5'],
        'sonnet-4-6':['anthropic/claude-sonnet-4-6'], 'opus':['anthropic/claude-opus-5'],
        'claude-code':['anthropic/claude-sonnet-4-6'],
        **{tier:['gemini/'+model] for tier,model in (
            ('gemini-lite','gemini-3.5-flash-lite'),('gemini-low','gemini-3.8-flash'),
            ('gemini-medium','gemini-3.8-flash'),('gemini-high','gemini-3.8-flash'),
            ('gemini-argon','gemini-4-argon'))}})


@pytest.mark.parametrize('value',[{}, {'default':[]},{'default':['bare-model']},
    {'default':['anthropic/model\n']},{'bad tier':['anthropic/model']},
    {'default':['anthropic/model']*7}])
def test_manifest_routes_reject_unbounded_or_ambiguous_policy(value):
    from gmail_search.gateway.manifest import parse_manifest_routes
    with pytest.raises(ValueError):parse_manifest_routes(value)


def test_manifest_profile_session_and_tier_are_host_owned(tmp_path):
    from gmail_search.gateway.manifest import ManifestProfile,ManifestRunService
    registry=Registry(tmp_path/'registry.sqlite',is_active=lambda _:True)
    budget=registry.create_budget('alice',10**9)
    lease=registry.start_run('alice','chat',request_key='request',budget_id=budget)
    service=ManifestRunService(Capabilities(registry),object(),routes=routes())
    profile=ManifestProfile(model='auto',input_token_limit=1048576,output_token_limit=16384,
        input_units_per_token=5,output_units_per_token=25,client_profile='pi-1.5.0',
        allowed_models=routes()['default'])
    service.bind_profile(lease.run_id,profile)
    bound=service.profile(lease.run_id)
    assert bound.session_key==lease.run_id and bound.allowed_models==profile.allowed_models
    assert profile.session_key is None
    assert service._compile({'model':'auto','messages':[{'role':'user','content':'hello'}],
        'max_tokens':10,'stream':True},bound)['model']=='auto'
    with pytest.raises(ValueError):service._compile({'model':'claude-opus-5',
        'messages':[{'role':'user','content':'hello'}],'max_tokens':10,'stream':True},bound)


def test_manifest_gemini_escalation_uses_declared_tiers_and_changes_model_envelope():
    from gmail_search.gateway.manifest import ManifestProfile,ManifestRunService
    service=object.__new__(ManifestRunService)
    service.manifest_routes=routes();service.escalation=RunEscalation()
    profile=ManifestProfile(model='auto',input_token_limit=1048576,output_token_limit=16384,
        input_units_per_token=5,output_units_per_token=25,client_profile='pi-1.5.0',
        tier='gemini-medium',allowed_models=routes()['gemini-medium'],escalation_step=2)
    lease=SimpleNamespace(run_id='a'*32)
    for _ in range(3):service._effective_profile(lease,profile)
    service.escalation.note_judgments(lease.run_id,{'answered':{'noul':0.1}})
    service.escalation.note_judgments(lease.run_id,{'answered':{'noul':0.1}})
    assert service._effective_profile(lease,profile).tier=='gemini-high'
    for _ in range(3):service._effective_profile(lease,profile)
    for _ in range(2):service.escalation.note_judgments(lease.run_id,{'answered':{'noul':0.1}})
    upgraded=service._effective_profile(lease,profile)
    assert upgraded.tier=='gemini-argon'
    assert upgraded.allowed_models==('gemini/gemini-4-argon',)


def test_router_model_discovery_keeps_explicit_picker_choices():
    from gmail_search.auth.run_routes import deep_models,_runtime
    available={'pi_manifest','pi_manifest_sonnet_5_5','pi_manifest_gemini'}
    assert deep_models(available)=={'pi':['auto','google/gemini-3.8-flash','anthropic/claude-sonnet-5-5']}
    assert _runtime('pi','auto',available)=='pi_manifest'
    assert _runtime('pi','anthropic/claude-sonnet-5-5',available)=='pi_manifest_sonnet_5_5'
    assert _runtime('pi','google/gemini-4-argon',available) is None


def test_manifest_binders_reserve_worst_case_cache_writes_before_dispatch():
    from gmail_search.gateway.manifest import INPUT_CEILING,ManifestRunService,manifest_binders
    profiles=[]
    service=SimpleNamespace(manifest_routes=routes(),bind_profile=lambda run,profile:profiles.append(profile))
    binders=manifest_binders(service,SimpleNamespace(input_units_per_token=5,output_units_per_token=25),None)
    for bind in binders.values():
        bind('a'*32)
    assert len(profiles)==7
    adapter=object.__new__(ManifestRunService)
    adapter.transport=SimpleNamespace(for_profile=lambda **kwargs:kwargs)
    for profile in profiles:
        assert profile.input_token_limit==2*INPUT_CEILING
        assert adapter._transport_for(profile)['input_limit']==INPUT_CEILING


def test_router_guest_profile_has_only_a_run_capability():
    import importlib,sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).parents[1]/'deploy/public/worker'))
    try:
        runner=importlib.import_module('guest_agent_pi')
        entry=runner.PI_MODELS['mail-agent-pi-manifest-v1']
        assert entry['model']=='auto' and entry['api']=='anthropic-messages'
        assert entry['key']=='ANTHROPIC_API_KEY'
        assert entry['compat']['forceAdaptiveThinking'] is True
    finally:sys.path.pop(0)


@pytest.mark.asyncio
@pytest.mark.parametrize('outcome', ['success', 'cache_write', 'malformed', 'cancel'])
async def test_manifest_service_reserves_before_dispatch_and_settles_cache_or_failure(tmp_path, outcome):
    from gmail_search.gateway.manifest import ManifestProfile, ManifestRunService
    from gmail_search.gateway.manifest_http import ManifestHTTPTransport
    from gmail_search.manifest import ManifestConfig
    registry=Registry(tmp_path/'registry.sqlite',is_active=lambda _:True)
    budget=registry.create_budget('alice',10**9)
    run=registry.start_run('alice','chat',request_key='start',budget_id=budget)
    caps=Capabilities(registry)
    token=caps.issue(run.run_id,audience='inference',operations=['generate']).secret
    started=asyncio.Event()
    closed=[]
    def spend():
        with registry._transaction() as db:
            return tuple(db.execute('SELECT reserved,spent FROM budgets').fetchone())
    def event(kind,**data):
        return ('event: '+kind+'\ndata: '+json.dumps(dict(type=kind,**data))+'\n\n').encode()
    class Wire(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield event('message_start',message={'id':'msg1','type':'message','role':'assistant',
                'model':'claude-sonnet-5-5','content':[],
                'usage':{'input_tokens':7,'cache_read_input_tokens':5,'output_tokens':1,
                    **({'cache_creation_input_tokens':8,'cache_creation':{'ephemeral_5m_input_tokens':8}}
                       if outcome=='cache_write' else {})}})
            if outcome=='cancel':
                await asyncio.Event().wait()
            if outcome=='malformed':
                yield b'data: invalid\n\n'
                return
            yield event('content_block_start',index=0,content_block={'type':'text','text':''})
            yield event('content_block_delta',index=0,delta={'type':'text_delta','text':'Hello'})
            yield event('content_block_stop',index=0)
            yield event('message_delta',delta={'stop_reason':'end_turn'},usage={'output_tokens':3})
            yield event('message_stop')
        async def aclose(self):closed.append(True)
    async def handle(request):
        assert spend()==(750,0)
        assert request.headers['x-session-key']==run.run_id
        assert json.loads(request.content)['model']=='auto'
        started.set()
        return httpx.Response(200,headers={'content-type':'text/event-stream',
            'x-manifest-provider':'anthropic','x-manifest-model':'claude-sonnet-5-5'},stream=Wire())
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle),trust_env=False) as client:
        transport=ManifestHTTPTransport(ManifestConfig('https://router.invalid','mnfst_synthetic'),client=client)
        service=ManifestRunService(caps,transport,routes=routes())
        service.bind_profile(run.run_id,ManifestProfile(model='auto',input_token_limit=100,
            output_token_limit=20,input_units_per_token=5,output_units_per_token=25,
            client_profile='pi-1.5.0',allowed_models=routes()['default']))
        async def collect():
            return [part async for part in service.stream(token,'request',{'model':'auto',
                'messages':[{'role':'user','content':'hello'}],'max_tokens':10,'stream':True})]
        task=asyncio.create_task(collect())
        await asyncio.wait_for(started.wait(),2)
        if outcome=='cancel':
            task.cancel()
            with pytest.raises(asyncio.CancelledError):await task
        elif outcome=='malformed':
            with pytest.raises(RuntimeError,match='Provider transport failed'):await task
        else:
            assert await task
    assert closed and spend()==(0,135 if outcome=='success' else 215 if outcome=='cache_write' else 750)


def test_catalog_profile_is_exact_and_uses_its_context_and_price_bounds(tmp_path):
    from gmail_search.gateway.manifest import ManifestRunService,manifest_binders
    from gmail_search.manifest_catalog import parse_catalog
    from test_manifest_catalog import catalog,changed
    choice=parse_catalog(catalog(changed(context_window=32768,input_price_per_token=.00015,
        output_price_per_token=.0006)))[0]
    registry=Registry(tmp_path/'registry.sqlite',is_active=lambda _:True)
    budget=registry.create_budget('alice',10**9)
    lease=registry.start_run('alice','chat',request_key='start',budget_id=budget)
    captured=[]
    transport=SimpleNamespace(for_profile=lambda **kwargs:captured.append(kwargs) or kwargs)
    service=ManifestRunService(Capabilities(registry),transport,routes=routes(),catalog=(choice,))
    binders=manifest_binders(service,SimpleNamespace(input_units_per_token=5,output_units_per_token=25),None)
    binders[choice.runtime](lease.run_id)
    profile=service.profile(lease.run_id)
    assert profile.model=='auto' and profile.route_model==choice.id
    assert profile.allowed_models==(choice.id,) and profile.tier is None and profile.escalation_step is None
    assert profile.input_token_limit==65536 and profile.output_token_limit==4096
    assert (profile.input_units_per_token,profile.output_units_per_token)==(150,600)
    assert service._compile({'model':'auto','messages':[{'role':'user','content':'hello'}],
        'max_tokens':10,'stream':True},profile)['model']=='auto'
    service._transport_for(profile)
    assert captured[0]['route_model']==choice.id and captured[0]['input_limit']==32768
    with pytest.raises(ValueError):
        service._compile({'model':choice.id,'messages':[{'role':'user','content':'hello'}],
            'max_tokens':10,'stream':True},profile)


@pytest.mark.parametrize('changes',[
    {'route_model':'openai/arbitrary'}, {'tier':'fast'}, {'escalation_step':2},
    {'allowed_models':('openai/gpt-test','openai/other')},
])
def test_explicit_profile_cannot_select_another_model_or_enable_tier_fallback(changes):
    from gmail_search.gateway.manifest import ManifestProfile
    from gmail_search.gateway.registry import AccessDenied
    values=dict(model='auto',input_token_limit=200000,output_token_limit=4096,
        input_units_per_token=5,output_units_per_token=25,client_profile='pi-1.5.0',
        route_model='openai/gpt-test',allowed_models=('openai/gpt-test',))
    values.update(changes)
    with pytest.raises(AccessDenied):ManifestProfile(**values)


def test_catalog_selection_cannot_bind_unapproved_or_underfunded_profile(tmp_path):
    from dataclasses import replace
    from gmail_search.gateway.manifest import ManifestProfile,ManifestRunService
    from gmail_search.gateway.registry import AccessDenied
    from gmail_search.manifest_catalog import parse_catalog
    from test_manifest_catalog import catalog,row
    choice=parse_catalog(catalog(row()))[0]
    registry=Registry(tmp_path/'registry.sqlite',is_active=lambda _:True)
    budget=registry.create_budget('alice',10**9)
    lease=registry.start_run('alice','chat',request_key='start',budget_id=budget)
    profile=ManifestProfile(model='auto',route_model=choice.id,allowed_models=(choice.id,),
        input_token_limit=2*choice.context_window,output_token_limit=choice.max_output_tokens,
        input_units_per_token=choice.input_units_per_token,output_units_per_token=choice.output_units_per_token,
        client_profile='pi-1.5.0')
    service=ManifestRunService(Capabilities(registry),object(),routes=routes())
    with pytest.raises(AccessDenied):service.bind_profile(lease.run_id,profile)
    service=ManifestRunService(Capabilities(registry),object(),routes=routes(),catalog=(choice,))
    for altered in (replace(profile,input_units_per_token=1),replace(profile,input_token_limit=100)):
        with pytest.raises(AccessDenied):service.bind_profile(lease.run_id,altered)
