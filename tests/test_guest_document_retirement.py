"""Native Workspace access replaces the former endpoint-specific document tool."""
import asyncio
import sys

import pytest

from test_guest_agent_pi import module
from test_guest_raw_profile import V3


def test_closed_raw_contract_has_nine_tools_and_no_document_endpoint():
    config=module('guest_tool_config');mcp=module('guest_mail_mcp')
    assert len(config.RAW_TOOLS)==9 and 'read_linked_document_batch' not in config.RAW_TOOLS
    assert 'read_linked_document_batch' not in {value['name'] for value in mcp._tool_definitions(mcp.RAW_PROFILE)}
    assert not mcp._valid_arguments('read_linked_document_batch',{'items':[{'attachment_id':1}]})
    runner=module('guest_agent_pi')
    assert 'read_linked_document_batch' not in runner.MAIL_GUIDANCE
    assert 'gws' not in runner.pi_argv()[-1]
    assert 'gws' in runner.pi_argv(workspace=True)[-1]


@pytest.mark.asyncio
async def test_removed_document_dispatch_never_opens_gateway(tmp_path,monkeypatch):
    core=module('guest_mail_tools')
    async def request(*args,**kwargs):pytest.fail('Removed document tool opened gateway')
    tools=core.GuestMailTools(tmp_path,V3)
    monkeypatch.setattr(tools,'_request',request)
    result=await tools.dispatch('read_linked_document_batch',{'items':[{'attachment_id':1}]})
    assert 'error' in result


@pytest.mark.asyncio
async def test_native_reads_are_named_to_completion_judge_without_commands_or_results():
    runner=module('guest_agent_pi');calls=[]
    code='''import sys,json
sys.stdin.readline()
for name in ('bash','read','grep','find','ls'):
 print(json.dumps({'type':'tool_execution_end','toolName':name,'args':{'command':'private command'},'result':{'text':'private document'}}),flush=True)
print(json.dumps({'type':'message_end','message':{'role':'assistant','content':[{'type':'text','text':'Finished native investigation'}]}}),flush=True)
print(json.dumps({'type':'agent_end'}),flush=True)
'''
    proc=await asyncio.create_subprocess_exec(sys.executable,'-u','-c',code,
        stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,start_new_session=True)
    async def judge(prompt,tools,draft):calls.append(tools);return True
    async def emit(event):pass
    await runner.drive(proc,'Investigate',emit,deadline=asyncio.get_running_loop().time()+3,judge=judge)
    assert calls==[['bash','read','grep','find','ls']]
    assert 'native' in runner.FULFILLED_QUESTION['instructions']


@pytest.mark.asyncio
async def test_native_read_after_low_score_uses_completion_judge_with_redacted_draft():
    runner=module('guest_agent_pi');calls=[];token='ya29.private-test-token'
    code='''import sys,json
sys.stdin.readline()
print(json.dumps({'type':'tool_execution_end','toolName':'mail_judge','result':{'content':[{'type':'text','text':json.dumps({'answers':{'answered':{'noul':0.1}}})}]}}),flush=True)
print(json.dumps({'type':'tool_execution_end','toolName':'bash','args':{'command':'private command'},'result':{'text':sys.argv[1]}}),flush=True)
print(json.dumps({'type':'message_end','message':{'role':'assistant','content':[{'type':'text','text':'answer '+sys.argv[1]}]}}),flush=True)
print(json.dumps({'type':'agent_end'}),flush=True)
'''
    proc=await asyncio.create_subprocess_exec(sys.executable,'-u','-c',code,token,
        stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,start_new_session=True)
    async def judge(prompt,tools,draft):calls.append((tools,draft));return True
    async def emit(event):pass
    await runner.drive(proc,'Investigate',emit,deadline=asyncio.get_running_loop().time()+3,secrets=[token],judge=judge)
    assert calls==[(['mail_judge(answered=0.10)','bash'],'answer [REDACTED]')]
