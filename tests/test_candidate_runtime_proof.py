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
        {'event':{'type':'tool_start','name':'bash','args':{'command':module.SHELL_COMMAND}}},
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


DOCUMENT_ID = '1MaF1PUdMjek9u8fBzhvM0cOBzEpN43JJXeLYK5F4rbI'


def document_snapshot(module, *, document_id=DOCUMENT_ID, chars=18, version=None, command=None, is_error=False):
    import json
    marker = 'GWS_DOCUMENT_PROOF ' + json.dumps({'document_id':document_id, 'chars':chars,
        'gws_version':version if version is not None else module.GWS_VERSION})
    return {'events':[{'event':{'type':'tool_start','name':'bash',
        'args':{'command':command if command is not None else module.document_command(DOCUMENT_ID)}}},
        {'event':{'type':'tool_result','name':'bash','is_error':is_error,
            'result':{'content':[{'type':'text','text':marker+'\n'}]}}}]}


def test_document_proof_requires_real_successful_native_bash_result():
    module = load()
    proof = module.require_document_proof(document_snapshot(module), DOCUMENT_ID)
    assert proof == {'guest_document_chars':18, 'guest_document_id':DOCUMENT_ID,
        'gws_version':module.GWS_VERSION}


@pytest.mark.parametrize('kwargs', [
    {'document_id':'wrong_document'}, {'chars':0}, {'chars':True}, {'chars':'18'},
    {'version':'wrong-version'}, {'is_error':True}, {'command':'echo forged'},
])
def test_wrong_document_missing_content_version_failed_or_forged_shell_is_refused(kwargs):
    module = load()
    with pytest.raises(RuntimeError):
        module.require_document_proof(document_snapshot(module, **kwargs),DOCUMENT_ID)


def test_model_prose_and_nested_source_content_cannot_forge_native_proof():
    import json
    module = load()
    snapshot = document_snapshot(module)
    marker = snapshot['events'][1]['event']['result']['content'][0]['text']
    for result in ({'nested':{'stdout':marker}}, {'content':[{'type':'text','text':json.dumps({'text':marker})}]}):
        snapshot['events'][1]['event']['result'] = result
        with pytest.raises(RuntimeError):module.require_document_proof(snapshot,DOCUMENT_ID)
    with pytest.raises(RuntimeError):
        module.require_document_proof({'answer':marker,'events':[]},DOCUMENT_ID)


def test_retired_mail_mcp_document_result_cannot_establish_native_execution():
    module=load()
    snapshot=document_snapshot(module)
    snapshot['events'][1]['event']['name']='mail_read_linked_document_batch'
    with pytest.raises(RuntimeError):module.require_document_proof(snapshot,DOCUMENT_ID)


def test_native_command_checks_exact_doc_id_and_prints_no_content(tmp_path, monkeypatch):
    import json
    import os
    import subprocess
    import sys
    module=load()
    executable=tmp_path/'runtime-gws'
    monkeypatch.setattr(module, 'GWS_BINARY', str(executable))
    source = """import json,sys
if sys.argv[1:]==['--version']:
    print('gws VERSION')
else:
    assert sys.argv[1:5]==['docs','documents','get','--params']
    assert json.loads(sys.argv[5])=={'documentId':'DOCUMENT','includeTabsContent':True}
    print(json.dumps({'documentId':'DOCUMENT','tabs':[{'documentTab':{'body':{'content':[{'paragraph':{'elements':[{'textRun':{'content':'private-doc-text'}}]}}]}}}]}))
""".replace('VERSION',module.GWS_VERSION).replace('DOCUMENT',DOCUMENT_ID)
    executable.write_text('#!'+sys.executable+'\n'+source)
    executable.chmod(0o700)
    shadow=tmp_path/'gws'
    shadow.write_text('#!'+sys.executable+'\nraise AssertionError("PATH shadow must never execute")\n')
    shadow.chmod(0o700)
    environment=dict(os.environ,PATH=str(tmp_path)+':'+os.environ['PATH'])
    completed=subprocess.run(module.document_command(DOCUMENT_ID),shell=True,capture_output=True,text=True,env=environment)
    assert completed.returncode==0 and 'private-doc-text' not in completed.stdout
    assert completed.stderr==''
    marker=json.loads(completed.stdout.strip().removeprefix('GWS_DOCUMENT_PROOF '))
    assert marker=={'document_id':DOCUMENT_ID,'chars':16,'gws_version':module.GWS_VERSION}
    executable.write_text(executable.read_text().replace("'documentId':'"+DOCUMENT_ID+"','tabs'", "'documentId':'wrong_document','tabs'"))
    failed=subprocess.run(module.document_command(DOCUMENT_ID),shell=True,capture_output=True,text=True,env=environment)
    assert failed.returncode!=0 and 'GWS_DOCUMENT_PROOF' not in failed.stdout
    assert 'private-doc-text' not in failed.stdout+failed.stderr


def test_question_uses_only_native_document_command_and_retires_attachment_selector():
    module=load()
    question=module.qualification_question(DOCUMENT_ID)
    assert module.document_command(DOCUMENT_ID) in question and module.SHELL_COMMAND in question
    assert 'mail_read_linked_document' not in question and question.endswith('exactly 42.')
    assert module.qualification_question(None)==module.SHELL_QUESTION
    with pytest.raises(ValueError):module.document_command('bad; echo secret')


def test_shell_computation_output_requires_the_exact_requested_command():
    module = load()
    snapshot={'state':'completed','answer':'42','events':[
        {'event':{'type':'tool_start','name':'bash','args':{'command':"echo forged"}}},
        {'event':{'type':'tool_result','name':'bash','result':{'content':[{'type':'text','text':module.PI_VERSION+'\n42\n'}]}}}]}
    with pytest.raises(RuntimeError):module.require_proof(snapshot)


def test_native_qualification_uses_immutable_absolute_binary():
    module = load()
    assert module.GWS_BINARY == '/tmp/runtime/gws'
    command = module.document_command(DOCUMENT_ID)
    assert command.count("['/tmp/runtime/gws',") == 2
    assert "['gws'," not in command


def test_native_document_proof_accepts_shell_terminator_final_newline():
    module=load()
    snapshot=document_snapshot(module,chars=43590,command=module.document_command(DOCUMENT_ID)+'\n')
    assert module.require_document_proof(snapshot,DOCUMENT_ID)['guest_document_chars']==43590


@pytest.mark.parametrize('suffix',['\necho forged','; echo forged','\n# changed command'])
def test_native_document_proof_rejects_changes_beyond_final_line_breaks(suffix):
    module=load()
    snapshot=document_snapshot(module,command=module.document_command(DOCUMENT_ID)+suffix)
    with pytest.raises(RuntimeError):module.require_document_proof(snapshot,DOCUMENT_ID)


def test_expected_provider_payment_canary_requires_exact_browser_refusal():
    from gmail_search.gateway.provider import ProviderPaymentRequired
    module=load()
    snapshot={'state':'failed','reason':'The run stopped: '+str(ProviderPaymentRequired())}
    assert module.require_payment_refusal(snapshot)=={'jailed_payment_required':'passed','status':402}
    for invalid in ({'state':'failed','reason':None},
        {'state':'failed','reason':'Token budget exhausted'},
        {'state':'cancelled','reason':snapshot['reason']},
        {'state':'completed','reason':snapshot['reason']}):
        with pytest.raises(RuntimeError):module.require_payment_refusal(invalid)
