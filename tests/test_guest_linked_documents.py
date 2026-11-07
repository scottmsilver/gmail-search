"""Linked-document reads carry only mailbox attachment IDs across the guest boundary."""
import json

import pytest

from test_guest_mail_tools import V2_CONFIG, V3_CONFIG, load_module
from test_guest_mail_tools import gateway as gateway
from test_guest_mail_mcp import load_module as load_mcp


@pytest.mark.asyncio
async def test_document_batch_routes_only_attachment_options_to_retrieval(tmp_path, monkeypatch):
    module = load_module()
    tools = module.GuestMailTools(tmp_path, V3_CONFIG)
    calls = []

    async def request(method, path, audience, body, budget, **kwargs):
        calls.append((method, path, audience, json.loads(body)))
        return {'attachment_id': 123, 'text': 'Document text', 'source_complete': True}

    monkeypatch.setattr(tools, '_request', request)
    result = await tools.dispatch('read_linked_document_batch', {'items': [{'attachment_id': 123, 'offset': 4, 'limit': 20}]})
    assert calls == [('POST', '/v1/documents/read', 'retrieval', {'attachment_id': 123, 'offset': 4, 'limit': 20})]
    assert result['results'][0]['result']['text'] == 'Document text'


@pytest.mark.parametrize('extra', [{'owner_id': 'someone'}, {'email': 'other@example.test'},
                                    {'url': 'https://docs.google.com/document/d/123'}, {'file_id': '123'}])
def test_document_tool_rejects_identity_and_external_resource_arguments(extra):
    mcp = load_mcp()
    assert not mcp._valid_arguments('read_linked_document_batch', {'items': [{'attachment_id': 123, **extra}]})


def test_document_tool_is_exposed_only_in_current_raw_profile(tmp_path):
    mcp = load_mcp()
    raw = {item['name']: item for item in mcp._tool_definitions(mcp.RAW_PROFILE)}
    assert 'read_linked_document_batch' in raw
    assert mcp._valid_arguments('read_linked_document_batch', {'items': [{'attachment_id': 123}]})
    assert 'read_linked_document_batch' not in {item['name'] for item in mcp._tool_definitions(mcp.READ_PROFILE)}
    assert 'read_linked_document_batch' not in load_module().GuestMailTools(tmp_path, V2_CONFIG).tool_names


@pytest.mark.asyncio
@pytest.mark.parametrize('reason,status,retryable', [('drive_permission_missing',403,False),
    ('source_access_denied',403,False),('not_configured',503,False),('provider_error',502,True),('busy',503,True)])
async def test_document_failures_keep_only_actionable_allowlisted_reason(tmp_path,gateway,reason,status,retryable):
    body=json.dumps({'error':'private provider output','reason':reason}).encode()
    gateway.raw=(f'HTTP/1.1 {status} Error\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n'.encode()+body)
    tools=load_module().GuestMailTools(tmp_path,V3_CONFIG)
    result=await tools.dispatch('read_linked_document_batch',{'items':[{'attachment_id':123}]})
    value=result['results'][0]['result']
    assert value['coverage']['reason']==reason
    assert value['coverage']['retryable'] is retryable
    assert 'private provider output' not in json.dumps(value)
