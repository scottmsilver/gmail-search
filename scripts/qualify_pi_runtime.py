#!/usr/bin/env python3
"""Real local Pi RPC/MCP/subagent qualification against synthetic HTTP services.

Usage: PYTHONPATH=src .venv/bin/python scripts/qualify_pi_runtime.py PACKAGES
PACKAGES is an npm-ci installation directory with the reviewed package lock.
No database, private files, real API credentials, or provider billing are used.
"""
from __future__ import annotations

import argparse
import asyncio
from http.server import ThreadingHTTPServer
import json
import importlib.util
from pathlib import Path
import shutil
import tempfile
import threading

from gmail_search.agents.pi_rpc import PiRpcClient
from gmail_search.agents.pi_workflow import read_trace
from gmail_search.agents.runtime_pi import drive_turn, _workflow_control
from gmail_search.pi_version import PI_VERSION
from gmail_search.gateway.openrouter import compile_openrouter_request
from smoke_pi_workflow import FakeServices, MODEL, TOKEN

ROOT = Path(__file__).resolve().parents[1]


class ForegroundServices(FakeServices):
    def completion(self, body):
        if any(t['function']['name'] == 'subagent' for t in body.get('tools', [])):
            with self.lock:
                self.requests.append(body)
                self.parent_requests += 1
                if self.parent_requests == 1:
                    return self.tool('subagent', {'agent': 'mail-researcher',
                        'task': 'Call gmail_describe_schema, then report SMOKE_SOURCE_1.',
                        'async': False, 'context': 'fresh', 'timeoutMs': 45000})
                return {'content': 'FINAL_SMOKE_SOURCE_1' if self.child_finished else 'Missing child evidence.'}
        return super().completion(body)


class WorkflowServices(ForegroundServices):
    def completion(self, body):
        if any(t['function']['name'] == 'subagent' for t in body.get('tools', [])):
            with self.lock:
                self.requests.append(body)
                self.parent_requests += 1
                if self.parent_requests == 1:
                    return self.tool('write', {'path': '.mail-workflow.js', 'content':
                        'const results = await runs.all([{key: "a", agent: "mail-researcher", task: "Call gmail_describe_schema, then report SMOKE_SOURCE_1."}, '
                        '{key: "b", agent: "mail-researcher", task: "Call gmail_describe_schema, then report SMOKE_SOURCE_1."}]); '
                        'return results.map(r => ({key: r.key, output: r.output}));'})
                if self.parent_requests == 2:
                    return self.tool('subagent', {'async': False, 'workflow': './.mail-workflow.js'})
                return {'content': 'FINAL_SMOKE_SOURCE_1' if self.child_finished else 'Missing child evidence.'}
        return FakeServices.completion(self, body)


async def qualify(packages, *, foreground=False, scripted=False, timeout=90):
    packages = packages.resolve()
    modules = packages / 'node_modules'
    version = json.loads((modules / '@earendil-works/pi-coding-agent/package.json').read_text())['version']
    if version != PI_VERSION:
        raise ValueError('Install the reviewed current Pi version first')
    node = shutil.which('node')
    if node is None:
        raise ValueError('Node >=22.19 must be on PATH')
    services = WorkflowServices() if scripted else ForegroundServices() if foreground else FakeServices()
    spec = importlib.util.spec_from_file_location('qualification_guest_mcp', ROOT / 'deploy/public/worker/guest_mail_mcp.py')
    guest_mcp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guest_mcp)
    services.tool_definitions = guest_mcp._tool_definitions(guest_mcp.RAW_PROFILE)
    server = ThreadingHTTPServer(('127.0.0.1', 0), services.handler())
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    client = None
    try:
        with tempfile.TemporaryDirectory(prefix='gms-pi-qualification-') as temporary:
            scratch = Path(temporary)
            workflow = scratch / 'workflow'
            shutil.copytree(ROOT / 'deploy/pi/workflow', workflow)
            (workflow / 'node_modules').symlink_to(modules)
            for path in (workflow / 'agents').glob('*.md'):
                path.write_text(path.read_text().replace('/opt/pi-workflow', str(workflow)))
            agent = scratch / 'agent'
            agent.mkdir()
            url = f'http://127.0.0.1:{server.server_port}'
            token_path = scratch / '.session-token'
            token_path.write_text(TOKEN)
            config = {'settings': {'directTools': True, 'disableProxyTool': True},
                'mcpServers': {'gmail': {'url': url + '/mcp', 'auth': 'bearer', 'bearerToken': '!cat ' + str(token_path),
                    'lifecycle': 'eager', 'directTools': True}}}
            (agent / 'mcp-adapter.json').write_text(json.dumps(config))
            (agent / 'models.json').write_text(json.dumps({'providers': {'openrouter': {
                'baseUrl': url + '/v1', 'api': 'openai-completions', 'apiKey': 'smoke-only-dummy-key',
                'models': [{'id': MODEL, 'name': 'Synthetic model', 'reasoning': False, 'input': ['text'],
                    'contextWindow': 100000, 'maxTokens': 2048,
                    'cost': {'input': 0, 'output': 0, 'cacheRead': 0, 'cacheWrite': 0}}]}}}))
            (agent / 'settings.json').write_text(json.dumps({'subagents': {
                'disableBuiltins': True, 'agentScanDirs': [str(workflow / 'agents')], 'defaultModel': 'inherit',
                'defaultExtensions': [str(workflow / 'gmail-mcp.ts'), str(workflow / 'telemetry.ts')],
                'modelScope': {'enforce': True, 'strict': True, 'allow': ['inherit']}}}))
            env = {'HOME': str(scratch), 'PATH': f'{Path(node).parent}:{modules / ".bin"}:/usr/bin:/bin',
                'LANG': 'C.UTF-8', 'PI_OFFLINE': '1', 'PI_CODING_AGENT_DIR': str(agent),
                'GMS_MCP_CONFIG': str(agent / 'mcp-adapter.json'),
                'GMS_WORKFLOW_TRACE': str(scratch / 'events.jsonl'), 'GMS_SESSION_ID': 'synthetic-qualification'}
            argv = ['/usr/bin/env', '-i', '--chdir=' + str(scratch),
                *[f'{key}={value}' for key, value in env.items()], node,
                str(modules / '@earendil-works/pi-coding-agent/dist/bundle/cli.js'),
                '--mode', 'rpc', '--provider', 'openrouter', '--model', MODEL, '--thinking', 'off',
                '--session', str(scratch / 'session.jsonl'), '--no-mcp', '--offline', '--no-extensions',
                '-e', str(workflow / 'index.ts'), '--no-skills', '--no-context-files']
            client = await PiRpcClient.spawn(argv)
            events = []

            async def capture(kind, payload):
                events.append({'kind': kind, 'payload': payload})

            result = await drive_turn(client, 'Delegate the synthetic schema lookup.', on_tool_event=capture,
                hard_timeout=timeout, idle_timeout=20, workflow=True)
            state = await _workflow_control(client, 'status')
            assert result.final_text == 'FINAL_SMOKE_SOURCE_1', {'final': result.final_text, 'events': events}
            assert services.gmail_calls == [{'name': 'describe_schema', 'authorized': True}] * (2 if scripted else 1), events
            assert state['ready'] and not state['active'], state
            assert not any(e['payload'].get('response', {}).get('is_error') for e in events), events
            declared = {t['function']['name'] for request in services.requests for t in request.get('tools', [])}
            assert {f"gmail_{t['name']}" for t in services.tool_definitions} <= declared, declared
            for request in services.requests:
                compile_openrouter_request(request, model=MODEL, max_output_tokens=2048, reasoning_effort='medium')
            stats = await client.request({'type': 'get_session_stats'}, timeout=10)
            assert stats.get('success') is True, stats
            await client.close()
            records, complete = read_trace(scratch / 'events.jsonl')
            assert complete, records
            assert any(r.get('parent') is False and r.get('usage') for r in records), records
            print(json.dumps({'status': 'passed', 'pi_version': version,
                'scenario': 'workflow-script' if scripted else 'foreground' if foreground else 'background', 'rpc_stats': True,
                'mail_tool_declarations': len(services.tool_definitions), 'strict_gateway_requests': len(services.requests), 'authorized_mcp_calls': len(services.gmail_calls), 'trace_complete': complete,
                'provider_billing': False}))
    finally:
        if client is not None and client.returncode is None:
            await client.close()
        services.release_child.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('packages', type=Path)
    parser.add_argument('--timeout', type=float, default=90)
    args = parser.parse_args()
    asyncio.run(qualify(args.packages, timeout=args.timeout))
    asyncio.run(qualify(args.packages, foreground=True, timeout=args.timeout))
    asyncio.run(qualify(args.packages, scripted=True, timeout=args.timeout))


if __name__ == '__main__':
    main()
