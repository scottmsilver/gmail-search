"""Private Manifest discovery snapshots become bounded, credential-free choices."""
from dataclasses import FrozenInstanceError
import json

import pytest

from gmail_search.manifest_catalog import CatalogError, CatalogModel, load_catalog_from_env, parse_catalog, runtime_for_model


def row(model='gpt-test', **changes):
    return dict(provider='openai', model=model, auth_type='api_key', context_window=1050000,
        input_price_per_token=0.0000021, output_price_per_token=0.0000101,
        capability_reasoning=True, capabilities=['text','tools','stream','image'],
        input_modalities=['text','image'], **changes)


def changed(**changes):
    result=row();result.update(changes);return result


def catalog(*rows):
    return {'agent':'synthetic','count':len(rows),'models':list(rows)}


def test_catalog_deduplicates_auth_routes_at_conservative_bounds_and_sorts():
    models=parse_catalog(catalog(row(),changed(auth_type='subscription',context_window=500000,
        input_price_per_token=0,output_price_per_token=0,input_modalities=['text']),
        changed(provider='anthropic',model='claude-test',context_window=1000000)))
    assert [m.id for m in models]==['anthropic/claude-test','openai/gpt-test']
    selected=models[1]
    assert selected.context_window==1050000
    assert selected.client_context_window==500000
    assert (selected.input_units_per_token,selected.output_units_per_token)==(3,11)
    assert selected.max_output_tokens==16384 and selected.reasoning is True
    assert selected.input_modalities==('text',)
    assert selected.runtime==runtime_for_model('openai/gpt-test')
    assert len(selected.runtime)==len('pi_manifest_model_')+24
    with pytest.raises(FrozenInstanceError):selected.id='different'


def test_small_models_and_free_routes_keep_bounded_positive_reservations():
    selected=parse_catalog(catalog(changed(context_window=32768,input_price_per_token=0,
        output_price_per_token=0,capability_reasoning=None)))[0]
    assert selected.max_output_tokens==4096 and selected.reasoning is False
    assert selected.input_units_per_token==selected.output_units_per_token==1
    assert selected.client_context_window==32768


@pytest.mark.parametrize('changes',[
    {'capabilities':['text','stream']}, {'capabilities':['tools','stream']},
    {'capabilities':['text','tools']}, {'input_price_per_token':None},
    {'output_price_per_token':None}, {'context_window':None},
    {'context_window':8192}, {'context_window':32767},
])
def test_ineligible_or_unknown_metadata_is_not_offered(changes):
    assert parse_catalog(catalog(changed(**changes)))==()


def test_unknown_cost_on_any_auth_route_cannot_be_hidden_by_another_route():
    assert parse_catalog(catalog(row(),changed(auth_type='subscription',input_price_per_token=None)))==()


@pytest.mark.parametrize('changes',[
    {'provider':'openai\n'}, {'model':'bad model'}, {'model':'../leak'},
    {'context_window':True}, {'context_window':0}, {'context_window':16777217},
    {'input_price_per_token':True}, {'input_price_per_token':-1},
    {'output_price_per_token':float('inf')}, {'output_price_per_token':float('nan')},
    {'capability_reasoning':'true'}, {'capabilities':'text,tools,stream'},
    {'input_modalities':['text','image','image']}, {'max_output_tokens':False},
])
def test_malformed_metadata_fails_without_rendering_private_content(changes):
    with pytest.raises(CatalogError) as caught:parse_catalog(catalog(changed(**changes)))
    assert str(caught.value)=='Manifest model catalog is unavailable.'


@pytest.mark.parametrize('value',[None,[],{}, {'models':'bad'}, {'models':[{}]}, {'models':[row()]*513}])
def test_invalid_or_unbounded_snapshot_rejected(value):
    with pytest.raises(CatalogError):parse_catalog(value)


def test_google_identity_is_canonical_and_optional_output_cap_is_preserved():
    selected=parse_catalog(catalog(changed(provider='google',model='gemini-test',max_output_tokens=1024)))[0]
    assert selected.id=='gemini/gemini-test' and selected.max_output_tokens==1024


def write(tmp_path, content=None, mode=0o600):
    path=tmp_path/'models.json';path.write_text(json.dumps(catalog(row())) if content is None else content)
    path.chmod(mode);return path


def test_unset_catalog_preserves_legacy_behavior(monkeypatch):
    monkeypatch.delenv('MANIFEST_MODEL_CATALOG',raising=False)
    assert load_catalog_from_env()==()


def test_private_snapshot_loads_and_never_retains_path_or_auth_material(tmp_path,monkeypatch):
    path=write(tmp_path)
    monkeypatch.setenv('MANIFEST_MODEL_CATALOG',str(path))
    result=load_catalog_from_env()
    assert len(result)==1 and result[0].id=='openai/gpt-test'
    assert str(path) not in repr(result) and 'api_key' not in repr(result)


@pytest.mark.parametrize('mode',[0o400,0o640,0o644,0o700])
def test_catalog_requires_exact_private_file_permissions(tmp_path,monkeypatch,mode):
    monkeypatch.setenv('MANIFEST_MODEL_CATALOG',str(write(tmp_path,mode=mode)))
    with pytest.raises(CatalogError):load_catalog_from_env()


def test_symlinks_relative_paths_and_empty_paths_are_refused(tmp_path,monkeypatch):
    target=write(tmp_path);link=tmp_path/'linked.json';link.symlink_to(target)
    for path in [str(link),'models.json','']:
        monkeypatch.setenv('MANIFEST_MODEL_CATALOG',path)
        with pytest.raises(CatalogError):load_catalog_from_env()


@pytest.mark.parametrize('content',[
    '{"models":[],"models":[]}', '{"models":[NaN]}', 'not json', ' '*1048577,
])
def test_catalog_rejects_duplicate_json_keys_constants_and_oversized_files(tmp_path,monkeypatch,content):
    monkeypatch.setenv('MANIFEST_MODEL_CATALOG',str(write(tmp_path,content=content)))
    with pytest.raises(CatalogError):load_catalog_from_env()


def test_runtime_names_are_stable_and_model_constructor_cannot_forge_limits():
    assert runtime_for_model('openai/gpt-test')==runtime_for_model('openai/gpt-test')
    assert runtime_for_model('openai/gpt-test')!=runtime_for_model('anthropic/gpt-test')
    with pytest.raises(CatalogError):runtime_for_model('openai/gpt-test\n')
    with pytest.raises(CatalogError):
        CatalogModel(id='openai/gpt-test',runtime='forged',context_window=200000,max_output_tokens=16384,
            input_units_per_token=1,output_units_per_token=1,reasoning=True,input_modalities=('text',))


def test_snapshot_owner_must_match_application_uid(tmp_path,monkeypatch):
    import gmail_search.manifest_catalog as module
    path=write(tmp_path);uid=module.os.getuid()
    monkeypatch.setenv('MANIFEST_MODEL_CATALOG',str(path))
    monkeypatch.setattr(module.os,'getuid',lambda:uid+1)
    with pytest.raises(CatalogError):load_catalog_from_env()


def test_duplicate_auth_routes_keep_guest_context_and_output_inside_smallest_window():
    selected=parse_catalog(catalog(row(),changed(context_window=32768,auth_type='subscription')))[0]
    assert selected.context_window==1050000
    assert selected.client_context_window==32768 and selected.max_output_tokens==4096


def test_catalog_count_mismatch_is_refused():
    with pytest.raises(CatalogError):parse_catalog({'models':[row()],'count':2})


@pytest.mark.parametrize('price',['0.00000100000000000000001','0.000001'+'0'*80+'1'])
def test_json_prices_preserve_decimal_precision_before_rounding_up(tmp_path,monkeypatch,price):
    value=catalog(changed(input_price_per_token='EXACT_PRICE'))
    content=json.dumps(value).replace('"EXACT_PRICE"',price)
    monkeypatch.setenv('MANIFEST_MODEL_CATALOG',str(write(tmp_path,content=content)))
    assert load_catalog_from_env()[0].input_units_per_token==2


def test_nested_provider_model_names_are_not_offered_by_this_protocol():
    unsupported=changed(provider='openrouter',model='qwen/qwen3')
    choices=parse_catalog(catalog(unsupported,row()))
    assert tuple(model.id for model in choices)==('openai/gpt-test',)
    with pytest.raises(CatalogError):runtime_for_model('openrouter/qwen/qwen3')
    with pytest.raises(CatalogError):
        CatalogModel(id='openrouter/qwen/qwen3',runtime='pi_manifest_model_'+'a'*24,
            context_window=200000,max_output_tokens=16384,input_units_per_token=1,
            output_units_per_token=1,reasoning=False,input_modalities=('text',))


@pytest.mark.parametrize('model',[
    'claude-haiku-4-5-20251001', 'claude-sonnet-4-5', 'claude-opus-4.5',
    'claude-sonnet-4.5-20250929', 'claude-opus-4-1-20250805',
    'claude-sonnet-4-20250514', 'claude-opus-4',
    'claude-3-7-sonnet-20250219', 'claude-3.5-sonnet', 'claude-3-haiku-20240307',
    'claude-3-opus-latest',
])
def test_legacy_claude_catalog_models_use_manual_thinking(model):
    selected=parse_catalog(catalog(changed(provider='anthropic',model=model)))[0]
    assert selected.adaptive_thinking is False
    assert selected.reasoning is True
    with pytest.raises(FrozenInstanceError):selected.adaptive_thinking=True


@pytest.mark.parametrize('provider,model',[
    ('anthropic','claude-sonnet-4-6'), ('anthropic','claude-opus-4.6-20260205'),
    ('anthropic','claude-opus-4-7'), ('anthropic','claude-sonnet-5'),
    ('anthropic','claude-test'), ('openai','gpt-test'), ('google','gemini-test'),
    ('openai','claude-sonnet-4-5'),
])
def test_other_catalog_models_keep_adaptive_thinking_default(provider,model):
    selected=parse_catalog(catalog(changed(provider=provider,model=model)))[0]
    assert selected.adaptive_thinking is True
