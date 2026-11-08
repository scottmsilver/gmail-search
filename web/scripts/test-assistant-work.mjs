import assert from 'node:assert/strict';
import {test} from 'node:test';
import {tsImport} from 'tsx/esm/api';
const mod=await tsImport(new URL('../lib/messageParts.ts',import.meta.url).pathname,import.meta.url);
const {hasPendingWork}=mod.default??mod;
const stages=Array.from({length:9},()=>({type:'data',name:'deep-stage',data:{kind:'tool_call',payload:{}}}));

test('a deep run stays visibly running between tool calls and while thinking',()=>{
  assert.equal(hasPendingWork(true,stages),true);
});

test('a completed deep run stops its spinner',()=>{
  assert.equal(hasPendingWork(false,stages),false);
});

test('ordinary tool calls still use their pending result state',()=>{
  const tool={type:'tool-call',toolCallId:'t1',toolName:'search',args:{}};
  assert.equal(hasPendingWork(true,[tool]),true);
  assert.equal(hasPendingWork(true,[{...tool,result:{}}]),false);
});
