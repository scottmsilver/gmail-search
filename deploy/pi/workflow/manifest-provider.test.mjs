import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import manifest from './manifest-provider.mjs';
import telemetry from './telemetry.ts';

function provider() {
  process.env.GMS_MANIFEST_ORIGIN = 'https://manifest.example';
  process.env.GMS_MANIFEST_MODEL = 'auto';
  process.env.GMS_SESSION_ID = 's1';
  let result;
  manifest({ registerProvider(value) { result = value; } });
  return result;
}

test('native auth owns only Bearer header and never resolves upstream credentials', async () => {
  const p = provider();
  assert.equal(p.id, 'manifest');
  assert.deepEqual(p.getModels().map(m => m.id), ['auto']);
  const requested = [];
  const auth = await p.auth.apiKey.resolve({ctx: {env: async name => { requested.push(name); return 'mnfst_test'; }}, signal: new AbortController().signal});
  assert.deepEqual(requested, ['MANIFEST_AGENT_KEY']);
  assert.equal(auth.auth.apiKey, undefined);
  assert.equal(auth.auth.headers.Authorization, 'Bearer mnfst_test');
  assert.equal(auth.auth.headers['x-session-key'], 's1');
  assert.equal(auth.auth.headers['x-manifest-tier'], undefined);
});

test('missing Harness auth fails instead of consulting provider keys', async () => {
  const p = provider();
  await assert.rejects(p.auth.apiKey.resolve({ctx: {env: async () => undefined}, signal: new AbortController().signal}), /Manifest/);
});

test('native SDK streams tool calls via /v1/messages with Bearer alone', async () => {
  const p = provider();
  let request;
  const frames = [
    ['message_start', {type:'message_start', message:{id:'m1', type:'message', role:'assistant', content:[], model:'served', usage:{input_tokens:10,output_tokens:0}}}],
    ['content_block_start', {type:'content_block_start',index:0,content_block:{type:'tool_use',id:'call1',name:'search',input:{}}}],
    ['content_block_delta', {type:'content_block_delta',index:0,delta:{type:'input_json_delta',partial_json:'{"query":"q"}'}}],
    ['content_block_stop', {type:'content_block_stop',index:0}],
    ['message_delta', {type:'message_delta',delta:{stop_reason:'tool_use'},usage:{output_tokens:5}}],
    ['message_stop', {type:'message_stop'}],
  ];
  const fetch = async (url, init) => {
    request = {url:String(url),headers:new Headers(init.headers),body:JSON.parse(init.body),redirect:init.redirect};
    return new Response(frames.map(([name,body]) => `event: ${name}\ndata: ${JSON.stringify(body)}\n\n`).join(''), {headers:{'content-type':'text/event-stream','x-manifest-model':'served','x-manifest-provider':'anthropic'}});
  };
  const auth = await p.auth.apiKey.resolve({ctx:{env:async () => 'mnfst_test'},signal:new AbortController().signal});
  const result = await p.streamSimple(p.getModels()[0], {messages:[{role:'user',content:'search',timestamp:0}],tools:[{name:'search',description:'Search',parameters:{type:'object',properties:{query:{type:'string'}},required:['query']}}]}, {...auth.auth,fetch,maxTokens:100});
  const events = [];
  for await (const event of result) events.push(event);
  const answer = await result.result();
  assert.equal(new URL(request.url).pathname, '/v1/messages');
  assert.equal(request.headers.get('authorization'), 'Bearer mnfst_test');
  assert.equal(request.headers.get('x-api-key'), null);
  assert.equal(request.body.model, 'auto');
  assert.equal(request.redirect, 'error');
  assert.equal(answer.model, 'auto');
  assert.equal(answer.gmsServedModel, 'anthropic/served');
  assert.equal(answer.stopReason,'toolUse');
  assert.deepEqual(answer.content.find(b => b.type === 'toolCall').arguments,{query:'q'});
  assert.ok(events.some(e => e.type === 'toolcall_delta'));
});

test('two-turn signed thinking and tool history keep the configured protocol model', async () => {
  const p = provider();
  const requests = [];
  const frames = [
    ['message_start', {type:'message_start',message:{id:'m1',type:'message',role:'assistant',content:[],model:'served',usage:{input_tokens:10,output_tokens:0}}}],
    ['content_block_start', {type:'content_block_start',index:0,content_block:{type:'thinking',thinking:'',signature:''}}],
    ['content_block_delta', {type:'content_block_delta',index:0,delta:{type:'thinking_delta',thinking:'Inspect mail'}}],
    ['content_block_delta', {type:'content_block_delta',index:0,delta:{type:'signature_delta',signature:'signed-history'}}],
    ['content_block_stop', {type:'content_block_stop',index:0}],
    ['content_block_start', {type:'content_block_start',index:1,content_block:{type:'tool_use',id:'call1',name:'search',input:{}}}],
    ['content_block_delta', {type:'content_block_delta',index:1,delta:{type:'input_json_delta',partial_json:'{"query":"q"}'}}],
    ['content_block_stop', {type:'content_block_stop',index:1}],
    ['message_delta', {type:'message_delta',delta:{stop_reason:'tool_use'},usage:{output_tokens:5}}],
    ['message_stop', {type:'message_stop'}],
  ];
  const fetch = async (_url, init) => {
    requests.push(JSON.parse(init.body));
    return new Response(frames.map(([name,body]) => `event: ${name}\ndata: ${JSON.stringify(body)}\n\n`).join(''),
      {headers:{'content-type':'text/event-stream','x-manifest-model':'served','x-manifest-provider':'anthropic'}});
  };
  const model = p.getModels()[0];
  const first = await p.streamSimple(model, {messages:[{role:'user',content:'search',timestamp:0}]},
    {headers:{Authorization:'Bearer mnfst_test'},fetch,maxTokens:100});
  const answer = await first.result();
  const second = await p.streamSimple(model, {messages:[
    {role:'user',content:'search',timestamp:0}, answer,
    {role:'toolResult',toolCallId:'call1',toolName:'search',content:[{type:'text',text:'mail result'}],isError:false,timestamp:1},
  ]}, {headers:{Authorization:'Bearer mnfst_test'},fetch,maxTokens:100});
  await second.result();
  const assistant = requests[1].messages.find(message => message.role === 'assistant');
  assert.deepEqual(assistant.content.find(block => block.type === 'thinking'),
    {type:'thinking',thinking:'Inspect mail',signature:'signed-history'});
  assert.equal(assistant.content.find(block => block.type === 'tool_use').id, 'call1');
  assert.equal(requests[1].messages.find(message => message.role === 'user' && Array.isArray(message.content)
    && message.content.some(block => block.type === 'tool_result')).content[0].tool_use_id, 'call1');
  assert.equal(answer.model, 'auto');
  assert.equal(answer.gmsServedModel, 'anthropic/served');
});


test('native metadata preserves explicit thinking and cancellation', async () => {
  const p = provider();
  assert.equal(p.getModels()[0].reasoning, true);
  const controller = new AbortController();
  controller.abort();
  const result = p.streamSimple(p.getModels()[0], {messages:[]}, {
    headers:{Authorization:'Bearer mnfst_test'}, signal:controller.signal,
    fetch:async () => {throw new Error('Aborted call must not fetch');},
  });
  const answer = await result.result();
  assert.equal(answer.stopReason, 'aborted');
});

test('workflow usage records served identity without changing protocol history', () => {
  const directory = mkdtempSync(join(tmpdir(), 'gms-manifest-telemetry-'));
  const original = process.env.GMS_WORKFLOW_TRACE;
  process.env.GMS_WORKFLOW_TRACE = join(directory, 'trace.jsonl');
  try {
    const handlers = {};
    telemetry({on(name, handler) {handlers[name] = handler;}});
    const message = {role:'assistant',provider:'manifest',model:'auto',
      gmsServedModel:'anthropic/served',usage:{input:10,output:2},stopReason:'stop'};
    handlers.message_end({message}, {sessionManager:{getSessionId:() => 'session'}});
    const row = JSON.parse(readFileSync(process.env.GMS_WORKFLOW_TRACE, 'utf8'));
    assert.equal(row.provider, 'anthropic');
    assert.equal(row.model, 'served');
    assert.equal(message.model, 'auto');
    assert.deepEqual(row.usage, message.usage);
  } finally {
    if (original === undefined) delete process.env.GMS_WORKFLOW_TRACE;
    else process.env.GMS_WORKFLOW_TRACE = original;
    rmSync(directory, {recursive:true,force:true});
  }
});
