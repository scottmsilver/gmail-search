"""Real jailed-worker acceptance while invited public admission is stopped.

Uses the normal enrolled ProductionBackend and serves only its private gateway.
Creates and deletes one uniquely named QA conversation; retains run/usage audit.
No release links, worker assets, OAuth settings or service states are changed.
"""
import argparse
import asyncio
import json
from pathlib import Path
import re
import socket
import sqlite3
import uuid

import httpx

from gmail_search.gateway.capabilities import Capabilities
from gmail_search.gateway.event_http import _settled_call
from gmail_search.invited_config import load_runtime_config
from gmail_search.invited_listeners import _build_server_config, _ListenerServer, _open_listener, _signal_owner
from gmail_search.invited_runtime import open_runtime
from gmail_search.pi_version import PI_VERSION

HOST = '127.0.0.1'
BROWSER_PORT = 8091
GATEWAY_PORT = 8092
SHELL_COMMAND = """python3 -c 'import json; print(json.load(open("/tmp/runtime/lib/pi-coding-agent/package.json"))["version"]); print(6*7)'"""
SHELL_QUESTION = (
    'Deployment verification: use the native bash tool to execute exactly this command, '
    'preserving its bare output lines without adding labels:\n'+SHELL_COMMAND+'\n'
    'Do not access mail or documents for this shell check. Your final answer must be exactly 42.'
)


def require_idle(config):
    with socket.socket() as connection:
        connection.settimeout(1)
        if connection.connect_ex((HOST, BROWSER_PORT)) == 0:
            raise RuntimeError('Public admission must be stopped before candidate qualification')
    with sqlite3.connect(f'file:{config.state_dir / "registry.sqlite"}?mode=ro', uri=True) as db:
        if db.execute("SELECT count(*) FROM runs WHERE status='active'").fetchone()[0]:
            raise RuntimeError('Existing runs must drain before candidate qualification')


def _texts(value):
    if isinstance(value, dict):
        for key, child in value.items():
            if key in ('text', 'stdout', 'output') and isinstance(child, str):
                yield child
            elif isinstance(child, (dict, list)):
                yield from _texts(child)
    elif isinstance(value, list):
        for child in value:
            yield from _texts(child)


def require_proof(snapshot):
    if snapshot['state'] != 'completed' or snapshot['answer'].strip() != '42':
        raise RuntimeError('Candidate did not complete the requested answer')
    events = [row['event'] for row in snapshot['events']]
    starts = [e for e in events if e.get('type') == 'tool_start' and e.get('name') in ('bash', 'Bash')]
    outputs = ['\n'.join(_texts(e.get('result'))) for e in events
               if e.get('type') == 'tool_result' and e.get('name') in ('bash', 'Bash')
               and not e.get('is_error')]
    if not starts or not any(re.search(r'(?m)^42\s*$', output)
            and re.search(r'(?m)^'+re.escape(PI_VERSION)+r'\s*$', output) for output in outputs):
        raise RuntimeError('Missing real shell computation and installed PI version proof')


def require_document_proof(snapshot, attachment_id):
    for row in snapshot['events']:
        event = row['event']
        if (event.get('type') != 'tool_result' or event.get('is_error')
                or event.get('name') != 'mail_read_linked_document_batch'):
            continue
        envelope = event.get('result')
        content = envelope.get('content') if isinstance(envelope, dict) else None
        if not isinstance(content, list):
            continue
        # Decode the MCP envelope once. Document text inside that envelope is
        # untrusted source content, never another tool result to inspect.
        for block in content:
            if not isinstance(block, dict) or block.get('type') != 'text' or not isinstance(block.get('text'), str):
                continue
            try:
                payload = json.loads(block['text'])
            except (ValueError, TypeError):
                continue
            if not isinstance(payload, dict) or not isinstance(payload.get('results'), list):
                continue
            for item in payload['results']:
                if not isinstance(item, dict) or item.get('input', {}).get('attachment_id') != attachment_id:
                    continue
                result = item.get('result')
                if (isinstance(result, dict) and result.get('attachment_id') == attachment_id
                        and isinstance(result.get('text'), str) and result['text']
                        and result.get('page_complete') is True and result.get('source_url')):
                    return {'guest_document_chars': len(result['text']), 'guest_document_page_complete': True}
    raise RuntimeError('Missing successful document content from the jailed MCP tool')


def qualification_question(attachment_id):
    if attachment_id is None:
        return SHELL_QUESTION
    arguments = json.dumps({'items': [{'attachment_id': attachment_id, 'offset': 0, 'limit': 1000}]})
    return (SHELL_QUESTION+'\nAfter the shell check, use mail_read_linked_document_batch with '
        +arguments+' to read this mail-linked document through the mail tool. '
        'Do not read other mail or documents. Do not quote the document. Your final answer must be exactly 42.')


async def read_checks(runtime, owner, attachment_id):
    lease = runtime.runs.registry.start_run(owner.id, 'gms-document-qa-'+uuid.uuid4().hex,
        request_key=uuid.uuid4().hex, writer=False, budget_id=owner.budget_id, deadline_ttl=60)
    try:
        token = Capabilities(runtime.runs.registry).issue(lease.run_id, audience='retrieval',
            operations={'document.read', 'query.emails'}, ttl=60).secret
        async with httpx.AsyncClient(trust_env=False, timeout=15) as client:
            headers = {'Authorization': 'Bearer '+token}
            response = await client.post(f'http://{HOST}:{GATEWAY_PORT}/v1/documents/read',
                headers=headers, json={'attachment_id': attachment_id})
            response.raise_for_status()
            document = response.json()
            if not document.get('text') or not document.get('source_url'):
                raise RuntimeError('Linked document returned no readable source')
            filters = {'subject_contains': 'Weekly', 'date_from': '2026-06-26', 'limit': 1}
            response = await client.post(f'http://{HOST}:{GATEWAY_PORT}/v1/query-emails', headers=headers, json=filters)
            response.raise_for_status()
            inventory = response.json()
            if inventory.get('next_cursor'):
                response = await client.post(f'http://{HOST}:{GATEWAY_PORT}/v1/query-emails',
                    headers=headers, json={**filters, 'cursor': inventory['next_cursor']})
                response.raise_for_status()
                if {r['thread_id'] for r in inventory['results']} & {r['thread_id'] for r in response.json()['results']}:
                    raise RuntimeError('Inventory repeated its cursor boundary')
            return {'document_chars': len(document['text']), 'document_scope': document['source_scope'],
                    'inventory_page_complete': inventory['coverage']['page_complete']}
    finally:
        runtime.runs.registry.cancel(lease.run_id)


async def claim_conversation(conversations, owner, conversation, claimed):
    def claim():
        conversations.claim(owner, conversation)
        claimed.append(conversation)
    await _settled_call(claim)


async def qualify(config, owner_id, *, runtime_name='pi_gemini', attachment_id=None):
    owner = next((o for o in config.owners if o.id == owner_id), None)
    if owner is None:
        raise ValueError('Choose a configured owner for qualification')
    require_idle(config)
    listener = _open_listener(HOST, GATEWAY_PORT)
    try:
        async with open_runtime(config) as runtime:
            server = _ListenerServer(_build_server_config(runtime.gateway_app, port=GATEWAY_PORT))
            serving = asyncio.create_task(server.serve(sockets=[listener]))
            conversation = 'gms-deploy-qa-'+uuid.uuid4().hex
            claimed = []
            try:
                async with asyncio.timeout(30):
                    while not server.started:
                        if serving.done():
                            await serving
                            raise RuntimeError('Private gateway failed to start')
                        await asyncio.sleep(.05)
                await claim_conversation(runtime.conversations, owner.id, conversation, claimed)
                run = await runtime.runs.start(owner.id, conversation, qualification_question(attachment_id), runtime_name)
                async with asyncio.timeout(240):
                    while True:
                        snapshot = await asyncio.to_thread(runtime.runs.snapshot, owner.id, conversation, run)
                        if snapshot['state'] in ('completed', 'failed', 'cancelled'):
                            break
                        await asyncio.sleep(.25)
                require_proof(snapshot)
                checks = require_document_proof(snapshot, attachment_id) if attachment_id else {}
                if attachment_id:
                    checks.update(await read_checks(runtime, owner, attachment_id))
                result = {'jailed_runtime': 'passed', 'pi_version': PI_VERSION,
                          'shell_computation': 42, **checks}
            finally:
                try:
                    await runtime.runs.close()
                    if claimed:
                        await _settled_call(runtime.conversations.delete, owner.id, conversation)
                finally:
                    server.should_exit = True
                    await serving
    finally:
        listener.close()
    print(json.dumps(result), flush=True)


async def run_with_signals(args):
    task = asyncio.current_task()
    def cancel_once():
        if not task.cancelling():
            task.cancel()
    with _signal_owner(cancel_once):
        await qualify(load_runtime_config(args.config), args.owner_id,
            runtime_name=args.runtime, attachment_id=args.document_attachment_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--owner-id', required=True)
    parser.add_argument('--runtime', default='pi_gemini')
    parser.add_argument('--document-attachment-id', type=int)
    args = parser.parse_args()
    asyncio.run(run_with_signals(args))


if __name__ == '__main__':
    try:
        main()
    except (Exception, asyncio.CancelledError):
        # Provider/config exception strings can contain private values.
        raise SystemExit('Candidate qualification failed; keep public admission closed.') from None
