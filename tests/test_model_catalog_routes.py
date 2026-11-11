from types import SimpleNamespace
import sys

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from gmail_search.auth.identity_store import VerifiedGoogleIdentity
from gmail_search.auth.public import SESSION_COOKIE
from gmail_search.auth.run_routes import deep_models, _runtime
from test_invited_routes import setup as setup


CHOICES = {'pi': (
    ('openai/gpt-6.1-sol', 'pi_manifest_model_'+'a'*24),
    ('auto', 'pi_manifest'),
    ('gemini/gemini-4-carbon', 'pi_manifest_model_'+'b'*24),
)}
RUNTIMES = frozenset({'pi_manifest', 'pi_manifest_model_'+'a'*24,
    'pi_manifest_model_'+'b'*24, 'claude'})


def test_catalog_choices_are_exact_filtered_and_keep_auto_first():
    assert deep_models(RUNTIMES, model_choices=CHOICES) == {
        'pi': ['auto', 'openai/gpt-6.1-sol', 'gemini/gemini-4-carbon'],
        'claude_code': ['sonnet']}
    assert _runtime('pi', 'openai/gpt-6.1-sol', RUNTIMES,
        model_choices=CHOICES) == 'pi_manifest_model_'+'a'*24
    assert _runtime('pi', 'openai/unserved', RUNTIMES, model_choices=CHOICES) is None
    assert _runtime('pi', None, RUNTIMES, model_choices=CHOICES) == 'pi_manifest'
    assert deep_models(RUNTIMES-{'pi_manifest_model_'+'a'*24}, model_choices=CHOICES)['pi'] == [
        'auto', 'gemini/gemini-4-carbon']


def test_catalog_choices_accept_saved_provider_aliases():
    assert _runtime('pi', 'openrouter/google/gemini-4-carbon', RUNTIMES,
        model_choices=CHOICES) == 'pi_manifest_model_'+'b'*24
    assert _runtime('claude_code', 'sonnet', RUNTIMES, model_choices=CHOICES) == 'claude'


def test_full_catalog_has_room_for_auto_choice():
    from gmail_search.manifest_catalog import parse_catalog
    catalog=parse_catalog({'models':[{'provider':'example','model':f'model-{index}',
        'context_window':65536,'capabilities':['text','tools','stream'],
        'input_price_per_token':0.000001,'output_price_per_token':0.000002}
        for index in range(512)]})
    choices={'pi':(('auto','pi_manifest'),)+tuple((model.id,model.runtime) for model in catalog)}
    runtimes=frozenset(runtime for _,runtime in choices['pi'])
    served=deep_models(runtimes,model_choices=choices)['pi']
    assert served==['auto',*[model.id for model in catalog]]
    assert _runtime('pi',catalog[-1].id,runtimes,model_choices=choices)==catalog[-1].runtime


@pytest.mark.parametrize('choices', [
    {'shell': [('x', 'pi_manifest')]}, {'pi': [('x',)]},
    {'pi': [('auto', 'pi_manifest'), ('auto', 'pi_manifest')]},
    {'pi': [('x\n', 'pi_manifest')]}, {'pi': [('auto', 1)]},
])
def test_malformed_trusted_choice_table_fails_closed(choices):
    with pytest.raises(ValueError):
        deep_models(RUNTIMES, model_choices=choices)


def test_invited_auth_reports_same_catalog_choices_used_for_admission(setup):
    from gmail_search.auth.invited_routes import create_invited_auth_router
    store, consent, broker, _, _, _, _ = setup
    account = store.invite('catalog@example.test')
    store.mark_provisioned(account.owner_id)
    token = store.admit(VerifiedGoogleIdentity(account.email, 'catalog-subject', True))
    app = FastAPI()
    app.include_router(create_invited_auth_router(store, consent, broker,
        provision_account=lambda *args: True, runtimes=RUNTIMES, model_choices=CHOICES))
    with TestClient(app, base_url='https://gms.example.test') as client:
        result = client.get('/api/auth/me', headers={'Cookie': SESSION_COOKIE+'='+token})
    assert result.status_code == 200
    capabilities = result.json()['capabilities']
    assert capabilities['full_runtime'] is False
    assert capabilities['deep_models'] == deep_models(RUNTIMES, model_choices=CHOICES)


def test_catalog_http_admission_keeps_exact_runtime_and_rejects_unknown_before_start(setup):
    from gmail_search.auth.run_routes import create_run_router
    store, _, _, _, _, _, _ = setup
    account = store.invite('catalog-run@example.test')
    store.mark_provisioned(account.owner_id)
    token = store.admit(VerifiedGoogleIdentity(account.email, 'catalog-run-subject', True))
    started = []
    async def start(owner, conversation, question, runtime):
        started.append(runtime)
        return 'catalog-run'
    def snapshot(*args, **kwargs):
        return {'events': [], 'state': 'completed', 'answer': 'Done'}
    runs = SimpleNamespace(start=start, snapshot=snapshot)
    app = FastAPI()
    app.include_router(create_run_router(store, runs, origin='https://gms.example.test',
        claim_conversation=lambda *args: True, runtimes=RUNTIMES, model_choices=CHOICES))
    headers = {'Cookie': SESSION_COOKIE+'='+token, 'Origin': 'https://gms.example.test'}
    with TestClient(app, base_url='https://gms.example.test') as client:
        for model in ('openai/gpt-6.1-sol', 'openrouter/google/gemini-4-carbon'):
            result = client.post('/api/agent/analyze', headers=headers, json={
                'question': 'Read my notes', 'conversation_id': 'catalog', 'backend': 'pi', 'model': model})
            assert result.status_code == 200
            assert 'Done' in result.text
        result = client.post('/api/agent/analyze', headers=headers, json={
            'question': 'Read my notes', 'conversation_id': 'catalog', 'backend': 'pi', 'model': 'openai/unknown'})
        assert result.status_code == 400
    assert started == ['pi_manifest_model_'+'a'*24, 'pi_manifest_model_'+'b'*24]


def test_owner_catalog_never_grants_runtime_permission(monkeypatch):
    from gmail_search.auth.routes import _catalog_deep_models
    from gmail_search import manifest
    monkeypatch.setattr(manifest, 'manifest_config_from_env',
        lambda: pytest.fail('Bounded callers must not load model credentials'))
    assert _catalog_deep_models(False) is None


def test_full_owner_catalog_preserves_claude_choices_and_filters_approval(monkeypatch):
    from gmail_search.auth.routes import _catalog_deep_models
    from gmail_search import manifest
    monkeypatch.setattr(manifest, 'manifest_config_from_env',
        lambda: SimpleNamespace(allowed_models=('openai/gpt-6.1-sol',)))
    monkeypatch.setitem(sys.modules, 'gmail_search.manifest_catalog', SimpleNamespace(
        load_catalog_from_env=lambda: (SimpleNamespace(id='openai/gpt-6.1-sol'),
            SimpleNamespace(id='gemini/not-approved'))))
    assert _catalog_deep_models(True) == {
        'pi': ['auto', 'openai/gpt-6.1-sol'],
        'claude_code': ['sonnet', 'opus', 'haiku']}


def test_owner_catalog_requires_explicit_approval(monkeypatch):
    from gmail_search.auth.routes import _catalog_deep_models
    from gmail_search import manifest
    monkeypatch.setattr(manifest,'manifest_config_from_env',lambda:SimpleNamespace(allowed_models=()))
    monkeypatch.setitem(sys.modules,'gmail_search.manifest_catalog',SimpleNamespace(
        load_catalog_from_env=lambda:(SimpleNamespace(id='openai/unapproved'),)))
    assert _catalog_deep_models(True)['pi']==['auto']
