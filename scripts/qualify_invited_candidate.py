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

from gmail_search.gateway.event_http import _settled_call
from gmail_search.invited_config import load_runtime_config
from gmail_search.invited_listeners import _build_server_config, _ListenerServer, _open_listener, _signal_owner
from gmail_search.invited_runtime import open_runtime
from gmail_search.pi_version import PI_VERSION
from gmail_search.gateway.provider import ProviderPaymentRequired

HOST = '127.0.0.1'
BROWSER_PORT = 8091
GATEWAY_PORT = 8092
GWS_VERSION = json.loads((Path(__file__).parents[1] / 'deploy/public/worker/gws-runtime-input.json').read_text())['version']
GWS_BINARY = '/tmp/runtime/gws'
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


def require_proof(snapshot):
    if snapshot['state'] != 'completed' or snapshot['answer'].strip() != '42':
        raise RuntimeError('Candidate did not complete the requested answer')
    if not any(re.search(r'(?m)^42\s*$', output)
            and re.search(r'(?m)^'+re.escape(PI_VERSION)+r'\s*$', output)
            for output in _matching_bash_outputs(snapshot, SHELL_COMMAND)):
        raise RuntimeError('Missing real shell computation and installed PI version proof')


def document_command(document_id):
    if not isinstance(document_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]{20,128}', document_id):
        raise ValueError('Invalid qualification document ID')
    # Only the safe aggregate marker reaches the tool result. Native output and
    # diagnostics stay captured inside the VM, including on qualification failure.
    source = """import json, subprocess
try:
    version_result = subprocess.run([EXPECTED_GWS_BINARY, '--version'], capture_output=True, text=True, check=True)
    version = version_result.stdout.splitlines()[0].strip()
    assert version == 'gws ' + EXPECTED_VERSION
    params = json.dumps({'documentId': EXPECTED_DOCUMENT, 'includeTabsContent': True})
    result = subprocess.run([EXPECTED_GWS_BINARY, 'docs', 'documents', 'get', '--params', params], capture_output=True, text=True, check=True)
    document = json.loads(result.stdout)
    assert document.get('documentId') == EXPECTED_DOCUMENT
    pending, chars = [document], 0
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            run = value.get('textRun')
            if isinstance(run, dict) and isinstance(run.get('content'), str):
                chars += len(run['content'])
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
    assert chars > 0
    print('GWS_DOCUMENT_PROOF ' + json.dumps({'document_id': EXPECTED_DOCUMENT, 'chars': chars, 'gws_version': EXPECTED_VERSION}))
except Exception:
    raise SystemExit('Native GWS qualification failed.') from None
""".replace('EXPECTED_VERSION', repr(GWS_VERSION)).replace('EXPECTED_DOCUMENT', repr(document_id)).replace('EXPECTED_GWS_BINARY', repr(GWS_BINARY))
    return "python3 - <<'PY'\n" + source + 'PY'


def _matching_bash_outputs(snapshot, command):
    pending = False
    for row in snapshot['events']:
        event = row['event']
        if event.get('type') == 'tool_start':
            args = event.get('args')
            pending = (event.get('name') in ('bash', 'Bash') and isinstance(args, dict)
                and isinstance(args.get('command'), str)
                and args['command'].rstrip('\n') == command.rstrip('\n'))
        elif event.get('type') == 'tool_result':
            matched, pending = pending, False
            if matched and event.get('name') in ('bash', 'Bash') and not event.get('is_error'):
                result = event.get('result')
                content = result.get('content') if isinstance(result, dict) else None
                if isinstance(content, list):
                    yield '\n'.join(block['text'] for block in content if isinstance(block, dict)
                        and block.get('type') == 'text' and isinstance(block.get('text'), str))


def require_document_proof(snapshot, document_id):
    for output in _matching_bash_outputs(snapshot, document_command(document_id)):
        for line in output.splitlines():
            if not line.startswith('GWS_DOCUMENT_PROOF '):
                continue
            try:
                proof = json.loads(line.removeprefix('GWS_DOCUMENT_PROOF '))
            except ValueError:
                continue
            if (isinstance(proof, dict) and set(proof) == {'document_id', 'chars', 'gws_version'}
                    and proof['document_id'] == document_id and proof['gws_version'] == GWS_VERSION
                    and type(proof['chars']) is int and proof['chars'] > 0):
                return {'guest_document_chars': proof['chars'], 'guest_document_id': document_id,
                    'gws_version': GWS_VERSION}
    raise RuntimeError('Missing successful native GWS document read from the jailed bash tool')


def qualification_question(document_id):
    if document_id is None:
        return SHELL_QUESTION
    return (SHELL_QUESTION+'\nAfter the shell check, use the native bash tool to execute exactly this command:\n'
        +document_command(document_id)+'\nThis reads only the specified document with the native gws binary. '
        'Do not read other mail or documents or print document content, credentials or provider diagnostics. '
        'Keep the safe proof marker in the bash tool output. Your final answer must be exactly 42.')


def require_payment_refusal(snapshot):
    expected='The run stopped: '+str(ProviderPaymentRequired())
    if snapshot.get('state')!='failed' or snapshot.get('reason')!=expected:
        raise RuntimeError('Missing expected provider payment refusal')
    return {'jailed_payment_required':'passed','status':402}


async def claim_conversation(conversations, owner, conversation, claimed):
    def claim():
        conversations.claim(owner, conversation)
        claimed.append(conversation)
    await _settled_call(claim)


async def qualify(config, owner_id, *, runtime_name='pi_gemini', document_id=None, expect_payment_required=False):
    if expect_payment_required and document_id is not None:
        raise ValueError('Payment qualification accepts no document')
    owner = next((o for o in config.owners if o.id == owner_id), None)
    if owner is None:
        raise ValueError('Choose a configured owner for qualification')
    require_idle(config)
    listener = _open_listener(HOST, GATEWAY_PORT)
    try:
        async with open_runtime(config) as runtime:
            from gmail_search.gateway.manifest import RUNTIME_ALIASES
            if runtime.runtimes is not None and runtime_name not in runtime.runtimes:
                runtime_name = RUNTIME_ALIASES.get(runtime_name, runtime_name)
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
                run = await runtime.runs.start(owner.id, conversation, qualification_question(document_id), runtime_name)
                async with asyncio.timeout(240):
                    while True:
                        snapshot = await asyncio.to_thread(runtime.runs.snapshot, owner.id, conversation, run)
                        if snapshot['state'] in ('completed', 'failed', 'cancelled'):
                            break
                        await asyncio.sleep(.25)
                if expect_payment_required:
                    result=require_payment_refusal(snapshot)
                else:
                    require_proof(snapshot)
                    checks = require_document_proof(snapshot, document_id) if document_id else {}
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
            runtime_name=args.runtime, document_id=args.document_id,expect_payment_required=args.expect_payment_required)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--owner-id', required=True)
    parser.add_argument('--runtime', default='pi_gemini')
    parser.add_argument('--document-id')
    parser.add_argument('--expect-payment-required',action='store_true')
    args = parser.parse_args()
    asyncio.run(run_with_signals(args))


if __name__ == '__main__':
    try:
        main()
    except (Exception, asyncio.CancelledError):
        # Provider/config exception strings can contain private values.
        raise SystemExit('Candidate qualification failed; keep public admission closed.') from None
