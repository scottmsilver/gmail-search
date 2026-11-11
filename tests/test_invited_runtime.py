"""Production assembly invariants using synthetic controller state only."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from gmail_search.gateway.capabilities import Capabilities
from gmail_search.gateway.full_agent_remote import validate_bootstrap
from gmail_search.gateway.registry import AccessDenied, Registry


def _envelope(tmp_path):
    from gmail_search.invited_runtime import envelope_factory
    tmp_path.chmod(0o700)
    registry=Registry(tmp_path/'registry.sqlite',is_active=lambda owner:owner=='alice')
    budget=registry.create_budget('alice',10**9)
    lease=registry.start_run('alice','chat',request_key='request',budget_id=budget)
    bound=[]
    provider=SimpleNamespace(bind_profile=lambda run,profile:bound.append((run,profile)))
    rates=SimpleNamespace(input_units_per_token=2,output_units_per_token=3)
    return SimpleNamespace(registry=registry,lease=lease,bound=bound,
        envelope=envelope_factory(Capabilities(registry),provider,rates))


@pytest.mark.parametrize('runtime,profile,client',[
    ('pi','mail-agent-pi-v1','pi-1.5.0'),('claude','mail-agent-claude-v1','claude-2.1.272')])
def test_envelope_has_full_tool_profile_and_only_run_scoped_authority(tmp_path,runtime,profile,client):
    s=_envelope(tmp_path)
    packet=s.envelope(s.lease,'Find my receipts',runtime)
    validate_bootstrap(packet,'Find my receipts',runtime)
    value=json.loads(packet[4:])
    assert value['profile']==profile
    assert value['tool_config']['tool_profile']=='mail-raw-mcp-v3'
    assert set(value['tool_config']['capabilities'])=={'sql','retrieval','artifact','attachment'}
    assert s.bound[0][0]==s.lease.run_id
    assert s.bound[0][1].client_profile==client
    assert s.bound[0][1].model=='claude-sonnet-4-6'
    with s.registry._transaction() as db:
        rows=db.execute('SELECT run_id,audience FROM capabilities').fetchall()
        assert {row['audience'] for row in rows}=={'sql','retrieval','artifact','attachment','inference','events'}
        assert {row['run_id'] for row in rows}=={s.lease.run_id}
    with pytest.raises(AccessDenied):
        Capabilities(s.registry).authorize(value['tool_config']['capabilities']['retrieval'],
            audience='retrieval',operation='document.read')


def test_a_packet_is_refused_under_another_runtime(tmp_path):
    """A Pi envelope must not boot the Claude runner, nor the reverse."""
    s=_envelope(tmp_path)
    packet=s.envelope(s.lease,'Find my receipts','pi')
    with pytest.raises(AccessDenied):
        validate_bootstrap(packet,'Find my receipts','claude')
    with pytest.raises(AccessDenied):
        s.envelope(s.lease,'Find my receipts','shell')


def test_runtime_lock_excludes_second_process_and_releases(tmp_path):
    from gmail_search.invited_runtime import runtime_lock
    tmp_path.chmod(0o700)
    with runtime_lock(tmp_path):
        with pytest.raises(RuntimeError):
            with runtime_lock(tmp_path):
                pass
    with runtime_lock(tmp_path):
        pass


def test_absent_release_gate_prevents_any_runtime_initialization(tmp_path):
    from gmail_search.invited_runtime import require_release
    cfg=SimpleNamespace(state_dir=tmp_path,release=SimpleNamespace(store_id='test-store',release_epoch=1))
    with pytest.raises(AccessDenied):
        require_release(cfg)
    assert list(tmp_path.iterdir())==[]


def test_budget_binding_cannot_select_another_owner_or_create_budget(tmp_path):
    from gmail_search.invited_runtime import verify_budgets
    tmp_path.chmod(0o700)
    registry=Registry(tmp_path/'registry.sqlite',is_active=lambda _:True)
    budget=registry.create_budget('alice',100)
    verify_budgets(registry,[SimpleNamespace(id='alice',budget_id=budget)])
    with pytest.raises(AccessDenied):
        verify_budgets(registry,[SimpleNamespace(id='bob',budget_id=budget)])
    with registry._transaction() as db:
        assert db.execute('SELECT count(*) FROM budgets').fetchone()[0]==1


@pytest.fixture
def assembled(tmp_path,monkeypatch):
    """Real stores/services, with DB, native index and network boundaries doubled."""
    from gmail_search import invited_runtime as module
    from gmail_search.auth.identity_store import IdentityStore,VerifiedGoogleIdentity
    from gmail_search.gateway.database import reader_role
    from gmail_search.gateway.search_reader import search_role
    from gmail_search.gateway.writer import application_writer_role
    from gmail_search.gateway.maintenance import MaintenanceAdmin,ReleaseIdentity
    from gmail_search.gateway.partition_profiles import TEXT_OWNER_PARTITIONS_V1 as TEXT
    from gmail_search.gateway.search_index import LoadedIndex
    from gmail_search.gateway import full_agent_rpc as rpc
    tmp_path.chmod(0o700)
    (tmp_path/'artifacts').mkdir(mode=0o700)
    (tmp_path/'attachments').mkdir(mode=0o700)
    identities=IdentityStore(tmp_path/'identities.sqlite')
    identity=VerifiedGoogleIdentity('alice@example.test','subject-alice',True)
    identities.import_existing_account(owner_id='alice',identity=identity)
    identities.invite(identity.email)
    identities.mark_provisioned('alice')
    cookie=identities.admit(identity)
    old=Registry(tmp_path/'registry.sqlite',is_active=lambda _:True)
    budget=old.create_budget('alice',10**9)
    release=ReleaseIdentity('test-store',TEXT,1)
    admin=MaintenanceAdmin(old.path,verifier=lambda *args,**kwargs:'e'*64)
    snapshot=admin.initialize_closed(release,migration_id='test-migration',owner_set_digest='a'*64,procedure_digest='b'*64)
    snapshot=admin.publish_ready(admin.record_index_pending(snapshot))
    owner=SimpleNamespace(id='alice',email=identity.email,google_subject=identity.subject,budget_id=budget,
        reader_dsn='dbname=synthetic user='+reader_role('alice'),
        search_dsn='dbname=synthetic user='+search_role('alice',profile=TEXT),
        writer_dsn='dbname=synthetic user='+application_writer_role('alice'),
        index=SimpleNamespace(path=tmp_path/'index',generation='one',source_id='source-one'))
    cfg=SimpleNamespace(state_dir=tmp_path,attachment_root=tmp_path/'attachments',owners=(owner,),
        release=SimpleNamespace(store_id='test-store',release_epoch=1),
        worker=SimpleNamespace(host='worker.test',port=22,private_key=tmp_path/'key',known_hosts=tmp_path/'hosts'),
        broker=SimpleNamespace(origin='https://broker.test',bearer='b'*48,signing_secret='h'*48),
        provider=SimpleNamespace(anthropic_key='a'*40,claude_oauth_token=None,claude_login_file=None,openrouter_key=None,gemini_key='g'*40,input_units_per_token=1,
            output_units_per_token=1,embedding_units_per_token=1,rerank_input_units_per_token=1,
            rerank_output_units_per_token=1,fact_model_tag='facts-v1'))
    for key,value in {'GMAIL_MULTI_TENANT':'1','GMS_PUBLIC_ORIGIN':'https://gms.example.test',
        'GMS_PUBLIC_ALLOWED_EMAILS':'alice@example.test','GMS_IDENTITY_BROKER_URL':'https://identity.example.test',
        'GMS_IDENTITY_HANDOFF_SECRET':'i'*48,'GMS_SESSION_SECRET':'s'*48}.items():
        monkeypatch.setenv(key,value)
    observed={};closed=[]
    async def databases(owners,writers,gateway,search_reader):
        assert gateway.admission is search_reader.admission
        observed.update(writers=writers,gateway=gateway,search_reader=search_reader)
    monkeypatch.setattr(module,'verify_databases',databases)
    class Searcher:
        def search(self,*args,**kwargs):return []
        def close(self):closed.append('index')
    monkeypatch.setattr(module,'load_scann_index',lambda binding,path:LoadedIndex(binding,Searcher(),'resource-one'))
    class Transport:
        def __init__(self,*args,**kwargs):pass
        async def aclose(self):closed.append('provider')
    for name in ('AnthropicHTTPTransport','GeminiEmbeddingHTTPTransport','GeminiRerankerHTTPTransport'):
        monkeypatch.setattr(module,name,Transport)
    class SSH:
        def __init__(self,**kwargs):pass
        def exchange(self,header,payload,cancelled):
            assert header['op']=='inventory'
            return rpc.reply(header,'ok')
    monkeypatch.setattr(module,'SSHTransport',SSH)
    return SimpleNamespace(config=cfg,observed=observed,closed=closed,cookie=cookie,admin=admin,snapshot=snapshot)


@pytest.mark.asyncio
async def test_complete_assembly_separates_routes_closes_resources_and_observes_gate(assembled):
    import httpx
    from gmail_search.invited_runtime import open_runtime
    from gmail_search.gateway.maintenance import ReleaseIdentity
    from gmail_search.gateway.partition_profiles import TEXT_OWNER_PARTITIONS_V1 as TEXT
    from gmail_search.auth.public import SESSION_COOKIE
    s=assembled
    async with open_runtime(s.config) as runtime:
        async with runtime.browser_app.router.lifespan_context(runtime.browser_app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=runtime.browser_app),base_url='https://gms.example.test') as browser:
                response=await browser.get('/api/auth/me',headers={'Cookie':SESSION_COOKIE+'='+s.cookie})
                assert response.status_code==200
                assert response.json()['user']['id']=='alice'
                assert (await browser.get('/v1/schema')).status_code==404
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=runtime.gateway_app),base_url='http://127.0.0.1') as gateway:
                assert (await gateway.get('/api/auth/me')).status_code==404
                assert (await gateway.get('/v1/schema')).status_code==401
            s.observed['writers'].credential('alice')
            s.admin.begin_maintenance(ReleaseIdentity('test-store',TEXT,2),migration_id='next',owner_set_digest='a'*64,
                procedure_digest='b'*64,expected_revision=s.snapshot.revision)
            with pytest.raises((AccessDenied,PermissionError)):
                s.observed['writers'].credential('alice')
    assert s.closed.count('provider')==3
    assert s.closed.count('index')==1


@pytest.mark.asyncio
async def test_assembly_failure_after_resources_open_closes_all(assembled,monkeypatch):
    from gmail_search import invited_runtime as module
    def fail(**kwargs):raise RuntimeError('failed browser composition')
    monkeypatch.setattr(module,'create_invited_app',fail)
    with pytest.raises(RuntimeError,match='failed browser composition'):
        async with module.open_runtime(assembled.config):
            pytest.fail('must not publish a partial runtime')
    assert assembled.closed.count('provider')==3
    assert assembled.closed.count('index')==1
    with module.runtime_lock(assembled.config.state_dir):
        pass


@pytest.mark.asyncio
async def test_native_index_load_cancellation_waits_then_closes_resource(monkeypatch):
    import asyncio
    import threading
    from gmail_search import invited_runtime as module
    entered=threading.Event();release=threading.Event();closed=[]
    resource=SimpleNamespace(searcher=SimpleNamespace(close=lambda:closed.append(True)))
    def load(*args):
        entered.set()
        assert release.wait(5)
        return resource
    monkeypatch.setattr(module,'load_scann_index',load)
    task=asyncio.create_task(module._publish_index(None,None,None))
    while not entered.is_set():
        await asyncio.sleep(.005)
    task.cancel()
    await asyncio.sleep(.01)
    assert not task.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):await task
    assert closed==[True]


@pytest.mark.asyncio
async def test_prepared_identity_subject_must_match_config(assembled):
    from gmail_search.invited_runtime import open_runtime
    assembled.config.owners[0].google_subject='another-subject'
    with pytest.raises(AccessDenied):
        async with open_runtime(assembled.config):
            pytest.fail('identity mismatch must prevent startup')
    assert assembled.observed=={}


def test_executable_validates_config_but_missing_gate_exits_without_fallback(tmp_path):
    import os
    import subprocess
    import sys
    from test_invited_config import _value,_write
    config=_write(tmp_path,_value(tmp_path))
    env={**os.environ,'GMS_INVITED_CONFIG':str(config)}
    check=subprocess.run([sys.executable,'-m','gmail_search.invited_server','--check-config'],
        env=env,capture_output=True,text=True,timeout=10)
    assert check.returncode==0,check.stderr
    assert 'deployment readiness was not checked' in check.stdout
    launch=subprocess.run([sys.executable,'-m','gmail_search.invited_server'],
        env=env,capture_output=True,text=True,timeout=10)
    assert launch.returncode==1
    assert launch.stderr=='Invited service startup or shutdown failed; public admission is closed.\n'
    assert list((tmp_path/'state').iterdir())==[]
    assert 'password' not in launch.stderr


@pytest.mark.asyncio
async def test_recovery_finishes_before_either_application_is_published(assembled,monkeypatch):
    from gmail_search.gateway.browser_runs import BrowserRuns
    from gmail_search.invited_runtime import open_runtime
    original=BrowserRuns.recover
    recovered=[]
    async def recover(self):
        await original(self)
        recovered.append(True)
    monkeypatch.setattr(BrowserRuns,'recover',recover)
    async with open_runtime(assembled.config) as runtime:
        assert recovered==[True]
        async with runtime.browser_app.router.lifespan_context(runtime.browser_app):
            assert recovered==[True]


@pytest.mark.asyncio
async def test_recovery_failure_never_publishes_gateway(assembled,monkeypatch):
    from gmail_search.gateway.browser_runs import BrowserRuns
    from gmail_search.invited_runtime import open_runtime
    async def fail(self):raise AccessDenied()
    monkeypatch.setattr(BrowserRuns,'recover',fail)
    with pytest.raises(AccessDenied):
        async with open_runtime(assembled.config):
            pytest.fail('no gateway before recovery')
    assert assembled.closed.count('provider')==3
    assert assembled.closed.count('index')==1


@pytest.mark.asyncio
async def test_gmail_consent_secrets_cannot_reuse_identity_secrets(assembled):
    from gmail_search.invited_runtime import open_runtime
    assembled.config.broker.signing_secret='s'*48
    with pytest.raises(AccessDenied):
        async with open_runtime(assembled.config):
            pytest.fail('independent credentials required')
    assert assembled.observed=={}


def _provider(anthropic_key=None,claude_oauth_token=None,claude_login_file=None):
    return SimpleNamespace(anthropic_key=anthropic_key,claude_oauth_token=claude_oauth_token,
                           claude_login_file=claude_login_file)


@pytest.mark.parametrize('credentials,expected',[
    (dict(anthropic_key='k'),{'pi-1.5.0':'api_key','claude-2.1.272':'api_key'}),
    (dict(claude_oauth_token='t'),{'claude-2.1.272':'oauth'}),
    (dict(anthropic_key='k',claude_oauth_token='t'),{'pi-1.5.0':'api_key','claude-2.1.272':'oauth'}),
    (dict(claude_login_file=Path('/home/owner/.claude/.credentials.json')),{'claude-2.1.272':'oauth'}),
])
def test_each_runtime_gets_only_a_credential_it_may_use(credentials,expected):
    """Claude Code prefers the login; Pi never receives it."""
    from gmail_search.invited_runtime import anthropic_transports
    routes=anthropic_transports(_provider(**credentials))
    assert {client:transport._kind for client,transport in routes.items()}==expected


def test_a_runtime_without_a_credential_is_refused_before_launch(tmp_path):
    from gmail_search.invited_runtime import envelope_factory
    s=_envelope(tmp_path)
    provider=SimpleNamespace(bind_profile=lambda run,profile:None,
        transports_by_client={'claude-2.1.272':object()})
    rates=SimpleNamespace(input_units_per_token=2,output_units_per_token=3)
    envelope=envelope_factory(Capabilities(s.registry),provider,rates)
    envelope(s.lease,'Find my receipts','claude')
    with pytest.raises(AccessDenied):
        envelope(s.lease,'Find my receipts','pi')


def test_pi_on_gemini_binds_a_gemini_profile_at_medium_thinking(tmp_path):
    from gmail_search.invited_runtime import GEMINI_OUTPUT_TOKEN_LIMIT, envelope_factory
    s=_envelope(tmp_path)
    bound=[]
    gemini=SimpleNamespace(bind_profile=lambda run,profile:bound.append((run,profile)))
    rates=SimpleNamespace(input_units_per_token=2,output_units_per_token=3)
    envelope=envelope_factory(Capabilities(s.registry),SimpleNamespace(bind_profile=None),rates,gemini=gemini)
    packet=envelope(s.lease,'Find my receipts','pi_gemini')
    validate_bootstrap(packet,'Find my receipts','pi_gemini')
    assert json.loads(packet[4:])['profile']=='mail-agent-pi-gemini-v1'
    (run,profile),=bound
    assert run==s.lease.run_id and profile.model=='gemini-3.8-flash'
    assert profile.thinking_level=='MEDIUM' and profile.output_token_limit==GEMINI_OUTPUT_TOKEN_LIMIT
    bound.clear()
    argon_packet=envelope(s.lease,'Find my receipts','pi_gemini_argon')
    validate_bootstrap(argon_packet,'Find my receipts','pi_gemini_argon')
    assert json.loads(argon_packet[4:])['profile']=='mail-agent-pi-gemini-v1'
    (run,argon_profile),=bound
    assert run==s.lease.run_id and argon_profile.model=='gemini-4-argon'
    assert argon_profile.thinking_level=='MEDIUM' and argon_profile.output_token_limit==GEMINI_OUTPUT_TOKEN_LIMIT


def test_pi_on_gemini_is_refused_without_the_gemini_service(tmp_path):
    s=_envelope(tmp_path)
    with pytest.raises(AccessDenied):
        s.envelope(s.lease,'Find my receipts','pi_gemini')


def test_the_guest_asks_gemini_for_no_more_than_the_gateway_allows():
    import importlib.util
    from gmail_search.invited_runtime import GEMINI_OUTPUT_TOKEN_LIMIT
    worker=Path(__file__).parents[1]/'deploy/public/worker'
    import sys
    sys.path.insert(0,str(worker))
    try:
        spec=importlib.util.spec_from_file_location('guest_agent_pi_limits',worker/'guest_agent_pi.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(worker))
    assert module.PI_MODELS['mail-agent-pi-gemini-v1']['maxTokens']==GEMINI_OUTPUT_TOKEN_LIMIT


def test_an_unpinned_subject_defers_to_the_identity_store_and_a_pinned_one_must_match():
    from gmail_search.invited_runtime import _subject_matches
    assert _subject_matches(SimpleNamespace(google_subject=None),'any-bound-subject')
    assert _subject_matches(SimpleNamespace(google_subject='pinned'),'pinned')
    assert not _subject_matches(SimpleNamespace(google_subject='pinned'),'someone-else')


def test_the_identity_store_refuses_a_second_subject_after_the_first_binds(tmp_path):
    """What makes leaving the config unpinned safe: first verified sign-in wins."""
    from gmail_search.auth.identity_store import IdentityDenied, IdentityStore, VerifiedGoogleIdentity
    tmp_path.chmod(0o700)
    identities=IdentityStore(tmp_path/'identities')
    identities.invite('owner@example.test')
    identities.prepare_admission(VerifiedGoogleIdentity('owner@example.test','first-subject',True))
    with pytest.raises(IdentityDenied):
        identities.prepare_admission(VerifiedGoogleIdentity('owner@example.test','second-subject',True))


def _identity_store(tmp_path,subject):
    from gmail_search.auth.identity_store import IdentityStore
    tmp_path.chmod(0o700)
    identities=IdentityStore(tmp_path/'identities')
    account=identities.invite('owner@example.test')
    identities.mark_provisioned(account.owner_id)
    if subject is not None:
        with identities._transaction() as db:
            db.execute('UPDATE identities SET google_subject=? WHERE owner_id=?',(subject,account.owner_id))
    return identities,account.owner_id


@pytest.mark.parametrize('pinned,bound,pending',[
    (None,None,True),        # awaiting first sign-in: startup skips its DB checks
    (None,'bound',False),    # signed in: checked in full
    ('bound','bound',False),
])
def test_only_an_unpinned_unbound_owner_is_pending(tmp_path,pinned,bound,pending):
    from gmail_search.invited_runtime import verify_identities
    identities,owner_id=_identity_store(tmp_path,bound)
    owner=SimpleNamespace(id=owner_id,email='owner@example.test',google_subject=pinned)
    assert (owner_id in verify_identities(identities,[owner]))==pending
    assert identities.is_active(owner_id)==(not pending), 'a pending owner can run nothing'


def test_a_pinned_owner_that_never_signed_in_is_refused(tmp_path):
    from gmail_search.invited_runtime import verify_identities
    identities,owner_id=_identity_store(tmp_path,None)
    owner=SimpleNamespace(id=owner_id,email='owner@example.test',google_subject='pinned')
    with pytest.raises(AccessDenied):
        verify_identities(identities,[owner])


def test_every_layer_allows_the_same_deep_turn():
    """A 33-step Claude run died at 3 minutes: the capabilities, controller,
    worker and guest each capped a turn separately. They must agree."""
    import importlib.util,sys
    from gmail_search.gateway.full_agent_remote import FULL_LIMITS, RUN_WALL_SECONDS
    worker=Path(__file__).parents[1]/'deploy/public/worker'
    rpc_dir=Path(__file__).parents[1]/'src/gmail_search/gateway'  # the manager imports full_agent_rpc
    sys.path[:0]=[str(worker),str(rpc_dir)]
    try:
        loaded={}
        for name in ('full_agent_manager','guest_agent_pi'):
            spec=importlib.util.spec_from_file_location(name+'_limits',worker/(name+'.py'))
            loaded[name]=importlib.util.module_from_spec(spec);spec.loader.exec_module(loaded[name])
    finally:
        sys.path.remove(str(worker));sys.path.remove(str(rpc_dir))
    assert FULL_LIMITS.wall_seconds==RUN_WALL_SECONDS==loaded['full_agent_manager'].Limits.wall_seconds==900
    assert RUN_WALL_SECONDS-60<loaded['guest_agent_pi'].RUN_SECONDS<RUN_WALL_SECONDS


def test_capabilities_last_as_long_as_the_turn(tmp_path):
    import time
    s=_envelope(tmp_path)
    s.envelope(s.lease,'Find my receipts','pi')
    with s.registry._transaction() as db:
        expiry=[row['expires_at']-time.time() for row in db.execute('SELECT expires_at FROM capabilities')]
    assert expiry and all(e>850 for e in expiry), 'capabilities must outlive the old 180 s cap'


@pytest.mark.parametrize('runtime,model,guest',[
    ('pi_opus','claude-opus-5','mail-agent-pi-opus-v1'),
    ('pi_sonnet_5_5','claude-sonnet-5-5','mail-agent-pi-sonnet-5-5-v1'),
    ('pi_sonnet_4_6','claude-sonnet-4-6','mail-agent-pi-sonnet-4-6-v1')])
def test_claude_choices_use_native_anthropic_without_openrouter(tmp_path,runtime,model,guest):
    from gmail_search.invited_runtime import envelope_factory
    s=_envelope(tmp_path)
    bound=[]
    provider=SimpleNamespace(bind_profile=lambda run,profile:bound.append(profile),
        transports_by_client={'pi-1.5.0':object()})
    rates=SimpleNamespace(input_units_per_token=2,output_units_per_token=3)
    envelope=envelope_factory(Capabilities(s.registry),provider,rates)
    packet=envelope(s.lease,'Find my receipts',runtime)
    validate_bootstrap(packet,'Find my receipts',runtime)
    assert json.loads(packet[4:])['profile']==guest
    assert bound[0].model==model and bound[0].effort=='medium'
    assert bound[0].family=='anthropic' and bound[0].output_token_limit==16384
    provider.transports_by_client={}
    unavailable=envelope_factory(Capabilities(s.registry),provider,rates,
        openrouter=SimpleNamespace(bind_profile=lambda *args:pytest.fail('OpenRouter fallback')))
    assert runtime not in unavailable.runtimes



def test_a_pending_owner_cannot_run_even_after_signing_in(tmp_path):
    """The startup database checks were skipped for them; signing in must not
    make them runnable until a restart runs those checks."""
    from gmail_search.auth.identity_store import VerifiedGoogleIdentity
    from gmail_search.invited_runtime import run_gate, verify_identities
    identities,owner_id=_identity_store(tmp_path,None)
    owner=SimpleNamespace(id=owner_id,email='owner@example.test',google_subject=None)
    pending=verify_identities(identities,[owner])
    can_run=run_gate({owner_id:owner},pending,identities)
    identities.prepare_admission(VerifiedGoogleIdentity('owner@example.test','first-subject',True))
    assert identities.is_active(owner_id), 'the sign-in bound them'
    assert not can_run(owner_id), 'but they run nothing until restart'
    assert run_gate({owner_id:owner},verify_identities(identities,[owner]),identities)(owner_id)



def test_each_runtime_binds_its_own_profile_when_all_are_configured(tmp_path):
    """The Gemini binder used to close over a loop variable the OpenRouter loop
    then reassigned, so Pi-on-Gemini bound an OpenRouter profile and every run
    was refused before launch."""
    from gmail_search.gateway.gemini import GeminiProfile
    from gmail_search.gateway.provider import ProviderProfile
    from gmail_search.invited_runtime import envelope_factory
    s=_envelope(tmp_path)
    bound={}
    def service(name):
        return SimpleNamespace(bind_profile=lambda run,profile,name=name:bound.__setitem__(name,profile))
    provider=service('anthropic')
    provider.transports_by_client={'pi-1.5.0':object(),'claude-2.1.272':object()}
    rates=SimpleNamespace(input_units_per_token=2,output_units_per_token=3)
    envelope=envelope_factory(Capabilities(s.registry),provider,rates,
                              gemini=service('gemini'),openrouter=service('openrouter'))
    assert sorted(envelope.runtimes)==[
        'claude','pi','pi_gemini','pi_gemini_argon','pi_opus','pi_sonnet_4_6','pi_sonnet_5_5']
    for runtime,expected in (('pi_gemini',GeminiProfile),('pi_gemini_argon',GeminiProfile),
                             ('pi_opus',ProviderProfile),('pi_sonnet_5_5',ProviderProfile),
                             ('pi_sonnet_4_6',ProviderProfile),
                             ('claude',ProviderProfile),('pi',ProviderProfile)):
        bound.clear()
        envelope(s.lease,'Find my receipts',runtime)
        (service_name,profile),=bound.items()
        assert type(profile) is expected, f'{runtime} bound {type(profile).__name__} via {service_name}'


def test_native_google_envelope_uses_verified_owner_and_rechecks_run(tmp_path):
    import time
    from gmail_search.invited_runtime import envelope_factory
    from gmail_search.gateway.google_read_credentials import GoogleReadToken
    s=_envelope(tmp_path)
    observed=[]
    def issue(email,*,deadline,check_active):
        assert check_active() is True
        assert time.monotonic()<deadline<=time.monotonic()+10
        observed.append(email)
        return GoogleReadToken('test-readonly-token',time.time()+300,
            ('https://www.googleapis.com/auth/drive.readonly',))
    envelope=envelope_factory(Capabilities(s.registry),
        SimpleNamespace(bind_profile=lambda *args:None),
        SimpleNamespace(input_units_per_token=2,output_units_per_token=3),
        google_credentials=SimpleNamespace(issue=issue),google_owners={'alice':'alice@example.test'})
    packet=envelope(s.lease,'Read a Doc','pi')
    value=json.loads(packet[4:])
    assert value['version']==2
    assert value['workspace_credential']['access_token']=='test-readonly-token'
    assert observed==['alice@example.test']
    assert json.loads(envelope(s.lease,'Read mail','claude')[4:])['version']==1
    assert observed==['alice@example.test']


def test_native_google_unavailable_keeps_mail_available(tmp_path):
    from gmail_search.invited_runtime import envelope_factory
    from gmail_search.gateway.google_read_credentials import GoogleReadUnavailable
    s=_envelope(tmp_path)
    def unavailable(*args,**kwargs):
        raise GoogleReadUnavailable('not_connected')
    envelope=envelope_factory(Capabilities(s.registry),
        SimpleNamespace(bind_profile=lambda *args:None),
        SimpleNamespace(input_units_per_token=2,output_units_per_token=3),
        google_credentials=SimpleNamespace(issue=unavailable),google_owners={'alice':'alice@example.test'})
    assert json.loads(envelope(s.lease,'Read mail','pi')[4:])['version']==1


def test_native_google_configuration_requires_explicit_enable(monkeypatch):
    from gmail_search.invited_runtime import google_credentials_from_env
    monkeypatch.delenv('GMS_NATIVE_GWS',raising=False)
    assert google_credentials_from_env() is None
    monkeypatch.setenv('GMS_NATIVE_GWS','1')
    monkeypatch.delenv('SILVER_OAUTH_BROKER_URL',raising=False)
    monkeypatch.delenv('SILVER_OAUTH_BEARER',raising=False)
    with pytest.raises(ValueError):
        google_credentials_from_env()
    monkeypatch.setenv('SILVER_OAUTH_BROKER_URL','https://oauth.example.test')
    monkeypatch.setenv('SILVER_OAUTH_BEARER','broker-secret')
    assert google_credentials_from_env() is not None


def test_native_google_cannot_publish_after_run_authority_is_revoked(tmp_path):
    import time
    from gmail_search.invited_runtime import envelope_factory
    from gmail_search.gateway.google_read_credentials import GoogleReadToken
    s=_envelope(tmp_path)
    def issue(*args,**kwargs):
        with s.registry._transaction() as db:
            db.execute('UPDATE capabilities SET revoked=1 WHERE run_id=?',(s.lease.run_id,))
        return GoogleReadToken('test-readonly-token',time.time()+300,
            ('https://www.googleapis.com/auth/drive.readonly',))
    envelope=envelope_factory(Capabilities(s.registry),
        SimpleNamespace(bind_profile=lambda *args:None),
        SimpleNamespace(input_units_per_token=2,output_units_per_token=3),
        google_credentials=SimpleNamespace(issue=issue),google_owners={'alice':'alice@example.test'})
    with pytest.raises(AccessDenied):
        envelope(s.lease,'Read a Doc','pi')


@pytest.mark.asyncio
@pytest.mark.parametrize('fail',[False,True])
async def test_native_google_proxy_is_owned_by_runtime(assembled,monkeypatch,fail):
    from gmail_search import invited_runtime as module
    calls=[]
    class Proxy:
        def __init__(self,*,port):assert port==8093
        def start(self):calls.append('start');return self
        def close(self):calls.append('close')
    monkeypatch.setattr(module,'google_credentials_from_env',lambda:object())
    monkeypatch.setattr(module,'GoogleHTTPSProxy',Proxy)
    if fail:
        def broken(**kwargs):raise RuntimeError('composition failure')
        monkeypatch.setattr(module,'create_invited_app',broken)
        with pytest.raises(RuntimeError):
            async with module.open_runtime(assembled.config):pytest.fail('must fail')
    else:
        async with module.open_runtime(assembled.config):assert calls==['start']
    assert calls==['start','close']


def _manifest_routes():
    from test_gateway_manifest import routes
    return routes()


def _configure_manifest_runtime(config,monkeypatch):
    config.provider.use_manifest=True
    config.provider.manifest_routes=_manifest_routes()
    allowed=sorted({model for models in config.provider.manifest_routes.values() for model in models})
    monkeypatch.setenv('MANIFEST_AGENT_URL','https://manifest.example/v1')
    monkeypatch.setenv('MANIFEST_AGENT_KEY','mnfst_synthetic_test')
    monkeypatch.setenv('MANIFEST_ALLOWED_MODELS',','.join(allowed))


@pytest.mark.parametrize('runtime,tier,model',[
    ('pi_manifest','default','auto'),
    ('pi_manifest_opus','opus','auto'),
    ('pi_manifest_sonnet_5_5','sonnet-5-5','auto'),
    ('pi_manifest_sonnet_4_6','sonnet-4-6','auto'),
    ('pi_manifest_gemini','gemini-medium','auto'),
    ('pi_manifest_gemini_argon','gemini-argon','auto'),
    ('claude','claude-code','claude-sonnet-4-6'),
])
def test_manifest_envelopes_bind_only_manifest_profiles_and_run_session(tmp_path,runtime,tier,model):
    from gmail_search.gateway.manifest import ManifestProfile,ManifestRunService,RUNTIME_TIERS
    from gmail_search.gateway.escalation import RunEscalation
    from gmail_search.invited_runtime import envelope_factory
    s=_envelope(tmp_path)
    provider=ManifestRunService(Capabilities(s.registry),object(),routes=_manifest_routes(),escalation=RunEscalation())
    rates=SimpleNamespace(input_units_per_token=2,output_units_per_token=3)
    envelope=envelope_factory(Capabilities(s.registry),provider,rates)
    assert envelope.runtimes==frozenset(RUNTIME_TIERS)|{'claude'}
    packet=envelope(s.lease,'Find my receipts',runtime)
    validate_bootstrap(packet,'Find my receipts',runtime)
    from gmail_search.gateway.full_agent_remote import GUEST_PROFILES
    assert json.loads(packet[4:])['profile']==GUEST_PROFILES[runtime]
    profile=provider.profile(s.lease.run_id)
    assert type(profile) is ManifestProfile
    assert profile.model==model and profile.effort is None
    assert profile.tier==(None if tier=='default' else tier)
    assert profile.session_key==s.lease.run_id
    assert profile.allowed_models==_manifest_routes()[tier]
    assert profile.input_units_per_token==2 and profile.output_units_per_token==3
    with pytest.raises(AccessDenied):
        envelope(s.lease,'Find my receipts','pi')


@pytest.mark.asyncio
async def test_manifest_assembly_never_creates_direct_generation_transports(assembled,monkeypatch):
    from gmail_search import invited_runtime as module
    from gmail_search.gateway.manifest import ManifestRunService
    _configure_manifest_runtime(assembled.config,monkeypatch)
    # Raw credentials being present must never enable a fallback transport.
    assembled.config.provider.openrouter_key='unused-raw-key'
    def forbidden(*args,**kwargs):
        pytest.fail('Manifest runtime must never construct a direct generation transport')
    for name in ('AnthropicHTTPTransport','GeminiHTTPTransport','OpenRouterHTTPTransport'):
        monkeypatch.setattr(module,name,forbidden)
    seen={}
    class Transport:
        def __init__(self,config):seen['manifest_config']=config
        async def aclose(self):assembled.closed.append('manifest')
    monkeypatch.setattr(module,'ManifestHTTPTransport',Transport,raising=False)
    original=module.create_gateway_app
    def gateway(*args,**kwargs):
        seen.update(kwargs)
        return original(*args,**kwargs)
    monkeypatch.setattr(module,'create_gateway_app',gateway)
    async with module.open_runtime(assembled.config) as runtime:
        assert type(seen['anthropic']) is ManifestRunService
        assert seen['gemini'] is None and seen['openrouter'] is None
        assert seen['judge'].escalation is seen['anthropic'].escalation
        assert seen['manifest_config'].api_key=='mnfst_synthetic_test'
        assert runtime.runtimes==frozenset(module._profile_binders(seen['anthropic'],None,assembled.config.provider))
        assert 'pi_manifest' in runtime.runtimes and 'pi' not in runtime.runtimes
    assert assembled.closed.count('manifest')==1
    assert assembled.closed.count('provider')==2, 'only direct embedding and routed reranking transports'
    assert seen['judge'].client.is_closed


@pytest.mark.asyncio
@pytest.mark.parametrize('failure',['absent','partial','url','upstream-key','empty-allowlist','missing-model'])
async def test_invalid_manifest_runtime_fails_before_raw_credential_fallback(assembled,monkeypatch,failure):
    from gmail_search import invited_runtime as module
    _configure_manifest_runtime(assembled.config,monkeypatch)
    if failure=='absent':
        monkeypatch.delenv('MANIFEST_AGENT_URL');monkeypatch.delenv('MANIFEST_AGENT_KEY')
    elif failure=='partial':monkeypatch.delenv('MANIFEST_AGENT_KEY')
    elif failure=='url':monkeypatch.setenv('MANIFEST_AGENT_URL','http://untrusted.example')
    elif failure=='upstream-key':monkeypatch.setenv('MANIFEST_AGENT_KEY','sk-raw-upstream')
    elif failure=='empty-allowlist':monkeypatch.delenv('MANIFEST_ALLOWED_MODELS')
    else:monkeypatch.setenv('MANIFEST_ALLOWED_MODELS','anthropic/another-model')
    def forbidden(*args,**kwargs):pytest.fail('No transport may open for invalid Manifest configuration')
    for name in ('AnthropicHTTPTransport','GeminiHTTPTransport','OpenRouterHTTPTransport','ManifestHTTPTransport'):
        monkeypatch.setattr(module,name,forbidden,raising=False)
    with pytest.raises((ValueError,RuntimeError)):
        async with module.open_runtime(assembled.config):pytest.fail('must fail closed')
    assert assembled.observed=={}


def _catalog_model():
    from gmail_search.manifest_catalog import parse_catalog
    return parse_catalog({'models':[{'provider':'openai','model':'catalog-test',
        'capabilities':['text','tools','stream'],'context_window':64000,
        'input_price_per_token':0.000001,'output_price_per_token':0.000002,
        'capability_reasoning':False,'input_modalities':['text']} ]})[0]


@pytest.mark.parametrize('workspace',[False,True])
def test_catalog_envelope_preserves_exact_route_and_per_model_limits(tmp_path,workspace):
    import time
    from gmail_search.gateway.manifest import ManifestRunService
    from gmail_search.invited_runtime import envelope_factory
    s=_envelope(tmp_path);model=_catalog_model()
    provider=ManifestRunService(Capabilities(s.registry),object(),routes=_manifest_routes(),catalog=(model,))
    def issue(email,**kwargs):
        assert email=='alice@example.test' and kwargs['check_active']()
        return SimpleNamespace(access_token='catalog-workspace-readonly',expires_at=time.time()+300,
            scopes=('https://www.googleapis.com/auth/drive.readonly',))
    envelope=envelope_factory(Capabilities(s.registry),provider,
        SimpleNamespace(input_units_per_token=5,output_units_per_token=25),
        google_credentials=SimpleNamespace(issue=issue) if workspace else None,
        google_owners={'alice':'alice@example.test'})
    assert model.runtime in envelope.runtimes
    assert envelope.model_choices['pi']==(('auto','pi_manifest'),(model.id,model.runtime))
    packet=envelope(s.lease,'Use my selected model',model.runtime)
    value=json.loads(packet[4:]);validate_bootstrap(packet,'Use my selected model',model.runtime)
    assert value['profile']=='mail-agent-pi-manifest-v1' and value['version']==3
    assert value['inference_limits']=={'context_window':64000,'max_output_tokens':4096,
        'reasoning':False,'adaptive_thinking':True,'input_modalities':['text']}
    assert ('workspace_credential' in value)==workspace
    profile=provider.profile(s.lease.run_id)
    assert profile.model=='auto' and profile.route_model==model.id and profile.allowed_models==(model.id,)
    assert profile.input_token_limit==128000 and profile.input_units_per_token==1
    assert profile.output_token_limit==4096 and profile.output_units_per_token==2
    assert model.id not in json.dumps(value), 'Guests receive limits and capabilities, not model routing authority'


def test_catalog_runtime_requires_approved_identity_before_opening_resources(tmp_path,monkeypatch):
    from gmail_search import invited_runtime as module
    from gmail_search.manifest import ManifestConfig
    monkeypatch.setattr(module,'load_catalog_from_env',lambda:(_catalog_model(),),raising=False)
    with pytest.raises(ValueError):
        module._runtime_catalog(ManifestConfig('https://manifest.example','mnfst_synthetic',('anthropic/allowed',)))
    allowed=ManifestConfig('https://manifest.example','mnfst_synthetic',(_catalog_model().id,))
    assert module._runtime_catalog(allowed)==(_catalog_model(),)


@pytest.mark.asyncio
async def test_catalog_assembly_advertises_only_bound_runtimes(assembled,monkeypatch):
    from gmail_search import invited_runtime as module
    model=_catalog_model();_configure_manifest_runtime(assembled.config,monkeypatch)
    import os
    monkeypatch.setenv('MANIFEST_ALLOWED_MODELS',os.environ['MANIFEST_ALLOWED_MODELS']+','+model.id)
    monkeypatch.setattr(module,'load_catalog_from_env',lambda:(model,))
    class Transport:
        def __init__(self,config):pass
        async def aclose(self):pass
    monkeypatch.setattr(module,'ManifestHTTPTransport',Transport)
    async with module.open_runtime(assembled.config) as runtime:
        assert model.runtime in runtime.runtimes
        assert runtime.runs.runtimes==runtime.runtimes
        assert runtime.model_choices['pi']==(('auto','pi_manifest'),(model.id,model.runtime))


@pytest.mark.asyncio
async def test_catalog_exact_model_reserves_declared_cost_before_send_and_settles(tmp_path):
    import httpx
    from gmail_search.gateway.manifest import ManifestRunService
    from gmail_search.gateway.manifest_http import ManifestHTTPTransport
    from gmail_search.manifest import ManifestConfig
    from gmail_search.invited_runtime import envelope_factory
    s=_envelope(tmp_path);model=_catalog_model()
    caps=Capabilities(s.registry)
    token=caps.issue(s.lease.run_id,audience='inference',operations=['generate']).secret
    def spend():
        with s.registry._transaction() as db:
            return tuple(db.execute('SELECT reserved,spent FROM budgets').fetchone())
    def frame(kind,**value):
        return ('event: '+kind+'\ndata: '+json.dumps({'type':kind,**value})+'\n\n').encode()
    async def handle(request):
        assert spend()==(128020,0)
        assert json.loads(request.content)['model']==model.id
        assert 'x-manifest-tier' not in request.headers
        assert request.headers['x-session-key']==s.lease.run_id
        content=b''.join([
            frame('message_start',message={'id':'msg1','type':'message','role':'assistant',
                'model':'catalog-test','content':[],'usage':{'input_tokens':7,'output_tokens':1}}),
            frame('content_block_start',index=0,content_block={'type':'text','text':''}),
            frame('content_block_delta',index=0,delta={'type':'text_delta','text':'Hello'}),
            frame('content_block_stop',index=0),
            frame('message_delta',delta={'stop_reason':'end_turn'},usage={'output_tokens':3}),
            frame('message_stop')])
        class Wire(httpx.AsyncByteStream):
            async def __aiter__(self):yield content
        return httpx.Response(200,stream=Wire(),headers={'content-type':'text/event-stream',
            'x-manifest-model':'catalog-test','x-manifest-provider':'openai'})
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle),trust_env=False) as client:
        transport=ManifestHTTPTransport(ManifestConfig('https://manifest.example','mnfst_synthetic'),client=client)
        provider=ManifestRunService(caps,transport,routes=_manifest_routes(),catalog=(model,))
        envelope=envelope_factory(caps,provider,SimpleNamespace(input_units_per_token=5,output_units_per_token=25))
        envelope(s.lease,'hello',model.runtime)
        chunks=[part async for part in provider.stream(token,'request',{'model':'auto','max_tokens':10,
            'messages':[{'role':'user','content':'hello'}],'stream':True})]
        assert chunks and spend()==(0,13)
