#!/usr/bin/env python3
"""Real pinned Pi recovery through the worker relay using only synthetic data.

No production credentials, database, messages or provider billing are used.
"""
import argparse
import asyncio
import importlib.util
import json
import os
from pathlib import Path
import shlex
import tempfile
import threading
from http.server import ThreadingHTTPServer

from smoke_pi_workflow import FakeServices, MODEL
from gmail_search.pi_version import PI_VERSION

ROOT=Path(__file__).resolve().parents[1]


def load_worker(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'deploy/public/worker'/f'{name}.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


class TemporaryUnavailable(Exception):
    pass


class RecoveryServices(FakeServices):
    def __init__(self,marker):
        super().__init__();self.marker=marker

    def completion(self,body):
        with self.lock:
            self.requests.append(body)
            count=len(self.requests)
        if count==1:
            return self.tool('bash',{'command':'printf x >> '+shlex.quote(str(self.marker))})
        if count==2:raise TemporaryUnavailable()
        return {'content':'RECOVERED'}

    def handler(self):
        base=super().handler()
        class Handler(base):
            def do_POST(self):
                try:super().do_POST()
                except TemporaryUnavailable:
                    self.json(503,{'error':{'message':'private synthetic provider diagnostic'}})
        return Handler


async def bridge(reader,writer,path):
    peer=None;tasks=[]
    async def copy(source,target):
        while data:=await source.read(65536):
            target.write(data);await target.drain()
    try:
        upstream,peer=await asyncio.open_unix_connection(path)
        tasks=[asyncio.create_task(copy(reader,peer)),asyncio.create_task(copy(upstream,writer))]
        await asyncio.wait(tasks,return_when=asyncio.FIRST_COMPLETED)
    finally:
        for task in tasks:task.cancel()
        await asyncio.gather(*tasks,return_exceptions=True)
        for stream in (peer,writer):
            if stream is not None:
                stream.close()
                try:await stream.wait_closed()
                except (ConnectionError,OSError):pass


async def qualify(inputs):
    if json.loads((inputs/'lib/pi-coding-agent/package.json').read_text())['version']!=PI_VERSION:
        raise ValueError('Use the reviewed Pi runtime inputs')
    import sys
    worker=ROOT/'deploy/public/worker'
    sys.path.insert(0,str(worker))
    runner=load_worker('guest_agent_pi');relay_module=load_worker('vsock_http_relay')
    with tempfile.TemporaryDirectory(prefix='gms-pi-recovery-') as temporary:
        scratch=Path(temporary);marker=scratch/'tool-count';agent=scratch/'agent';agent.mkdir()
        services=RecoveryServices(marker)
        upstream=ThreadingHTTPServer(('127.0.0.1',0),services.handler())
        relay=relay_module.Relay(scratch/'relay.sock',upstream.server_port)
        threads=[threading.Thread(target=server.serve_forever,kwargs={'poll_interval':.01}) for server in (upstream,relay)]
        for thread in threads:thread.start()
        connections=set()
        async def forward(reader,writer):
            task=asyncio.current_task();connections.add(task)
            try:await bridge(reader,writer,str(scratch/'relay.sock'))
            finally:connections.discard(task)
        listener=await asyncio.start_server(forward,'127.0.0.1',0)
        port=listener.sockets[0].getsockname()[1]
        (agent/'models.json').write_text(json.dumps({'providers':{'openrouter':{
            'baseUrl':f'http://127.0.0.1:{port}/v1','api':'openai-completions','apiKey':'smoke-only-dummy-key',
            'models':[{'id':MODEL,'reasoning':False,'input':['text'],'contextWindow':100000,'maxTokens':2048}]}}}))
        (agent/'settings.json').write_text(json.dumps({'retry':{'enabled':True,'maxRetries':1,
            'baseDelayMs':10,'maxAgentDelayMs':1000,'provider':{'maxRetries':0}}}))
        env={'HOME':os.environ['HOME'],'PATH':str(inputs/'bin')+':/usr/bin:/bin','LANG':'C.UTF-8',
            'PI_OFFLINE':'1','PI_CODING_AGENT_DIR':str(agent)}
        command=[str(inputs/'bin/node'),str(inputs/'lib/pi-coding-agent/dist/bundle/cli.js'),
            '--mode','rpc','--provider','openrouter','--model',MODEL,'--thinking','off','--tools','bash',
            '--no-session','--no-extensions','--no-skills','--no-context-files','--no-mcp','--offline']
        events=[];proc=None
        async def emit(event):events.append(event)
        try:
            proc=await asyncio.create_subprocess_exec(*command,cwd=scratch,env=env,
                stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.DEVNULL,
                start_new_session=True,limit=runner.MAX_RPC_RECORD+1)
            await runner.drive(proc,'Run the requested bash tool once, then finish.',emit,
                deadline=asyncio.get_running_loop().time()+40)
            assert marker.read_text()=='x','Tool was replayed during recovery'
            assert [event['text'] for event in events if event['type']=='text']==['RECOVERED']
            assert len(services.requests)==3
            assert any(event.get('state')=='model_retrying' for event in events)
            assert 'private synthetic' not in json.dumps(events)
            print(json.dumps({'result':'passed','pi_version':PI_VERSION,'native_pi_retry':True,'http503_recovered':True,
                'model_requests':3,'tool_executions':1,'provider_billing':False}))
        finally:
            if proc is not None and proc.returncode is None:await runner.stop_process(proc)
            listener.close();await listener.wait_closed()
            pending=list(connections)
            for task in pending:task.cancel()
            await asyncio.gather(*pending,return_exceptions=True)
            for server in (relay,upstream):await asyncio.to_thread(server.shutdown);server.server_close()
            for thread in threads:thread.join(2)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',type=Path)
    asyncio.run(qualify(parser.parse_args().inputs.resolve()))
