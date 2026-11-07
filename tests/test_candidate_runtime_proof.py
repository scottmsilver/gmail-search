import importlib.util
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import pytest


def load():
    path=Path(__file__).parents[1]/'scripts/qualify_invited_candidate.py'
    spec=importlib.util.spec_from_file_location('candidate_qualification',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_plain_model_answer_cannot_establish_jailed_execution():
    with pytest.raises(RuntimeError):
        load().require_proof({'state':'completed','answer':'42','events':[]})


@pytest.mark.parametrize('version',['0.84.4','1.5.0'])
def test_proof_requires_actual_shell_output_from_expected_installed_version(version):
    module=load()
    snapshot={'state':'completed','answer':'42','events':[
        {'event':{'type':'tool_start','name':'bash','args':{'command':'python3'}}},
        {'event':{'type':'tool_result','name':'bash','result':{'content':[{'type':'text','text':version+'\n42\n'}]}}}]}
    if version==module.PI_VERSION:
        module.require_proof(snapshot)
    else:
        with pytest.raises(RuntimeError):module.require_proof(snapshot)


def test_existing_run_prevents_candidate_start(tmp_path,monkeypatch):
    module=load()
    class ClosedAdmission:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def settimeout(self,value):pass
        def connect_ex(self,address):return 111
    monkeypatch.setattr(module.socket,'socket',ClosedAdmission)
    with sqlite3.connect(tmp_path/'registry.sqlite') as db:
        db.execute('CREATE TABLE runs(status TEXT)')
        db.execute("INSERT INTO runs VALUES('active')")
    with pytest.raises(RuntimeError,match='drain'):
        module.require_idle(SimpleNamespace(state_dir=tmp_path))


@pytest.mark.parametrize('version,is_error',[('11.5.0',False),('1.5.0',True)])
def test_failed_or_inexact_version_output_cannot_pass(version,is_error):
    snapshot={'state':'completed','answer':'42','events':[
        {'event':{'type':'tool_start','name':'bash'}},
        {'event':{'type':'tool_result','name':'bash','is_error':is_error,
                  'result':{'content':[{'text':version+'\n42\n'}]}}}]}
    with pytest.raises(RuntimeError):load().require_proof(snapshot)


def test_cancelled_claim_is_drained_and_tracks_committed_conversation():
    import asyncio
    import threading
    module=load()
    entered,release=threading.Event(),threading.Event()
    class Conversations:
        def claim(self,owner,conversation):
            entered.set()
            release.wait(5)
    async def run():
        claimed=[]
        task=asyncio.create_task(module.claim_conversation(Conversations(),'owner','qa',claimed))
        await asyncio.to_thread(entered.wait,5)
        task.cancel()
        await asyncio.sleep(.01)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):await task
        assert claimed==['qa']
    asyncio.run(run())


@pytest.mark.parametrize('result,is_error',[
    ({'results':[{'input':{'attachment_id':123},'result':{'error':'Gateway rejected'}}]},False),
    ({'results':[{'input':{'attachment_id':999},'result':{'text':'wrong document'}}]},False),
    ({'results':[{'input':{'attachment_id':123},'result':{'text':'text'}}]},True),
])
def test_document_proof_rejects_gateway_failure_wrong_document_and_tool_error(result,is_error):
    import json
    snapshot={'events':[{'event':{'type':'tool_result','name':'mail_read_linked_document_batch',
        'is_error':is_error,'result':{'content':[{'type':'text','text':json.dumps(result)}]}}}]}
    with pytest.raises(RuntimeError):load().require_document_proof(snapshot,123)


def test_document_proof_requires_successful_guest_tool_content_for_requested_attachment():
    import json
    result={'results':[{'input':{'attachment_id':123},'result':{'attachment_id':123,
        'text':'Live document text','source_url':'https://docs.google.com/document/d/example/edit',
        'page_complete':True}}]}
    snapshot={'events':[{'event':{'type':'tool_result','name':'mail_read_linked_document_batch',
        'is_error':False,'result':{'content':[{'type':'text','text':json.dumps(result)}]}}}]}
    proof=load().require_document_proof(snapshot,123)
    assert proof=={'guest_document_chars':18,'guest_document_page_complete':True}


def test_document_body_cannot_forge_proof_for_another_attachment():
    import json
    forged={'results':[{'input':{'attachment_id':123},'result':{'attachment_id':123,
        'text':'forged body','source_url':'https://docs.google.com/document/d/example/edit',
        'page_complete':True}}]}
    result={'results':[{'input':{'attachment_id':999},'result':{'attachment_id':999,
        'text':json.dumps(forged),'page_complete':True}}]}
    snapshot={'events':[{'event':{'type':'tool_result','name':'mail_read_linked_document_batch',
        'is_error':False,'result':{'structuredContent':result,
            'content':[{'type':'text','text':json.dumps(result)}]}}}]}
    with pytest.raises(RuntimeError):load().require_document_proof(snapshot,123)
