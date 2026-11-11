import assert from 'node:assert/strict';
import {test} from 'node:test';
import {spawnSync} from 'node:child_process';
import {tsImport} from 'tsx/esm/api';

const load=async path=>{const mod=await tsImport(new URL(path,import.meta.url).pathname,import.meta.url);return mod.default??mod;};
const {catalogModelForRequest}=await load('../lib/config.ts');
const {servedChoice,requestedServedChoice}=await load('../lib/deepModels.ts');
const {modelOptionGroups,modelLabel}=await load('../lib/modelOptions.ts');

test('catalog selection accepts exact qualified IDs and canonical saved aliases',()=>{
  const served={pi:['auto','openai/gpt-6.1-sol','gemini/gemini-4-carbon']};
  assert.deepEqual(servedChoice(served,'pi','openai/gpt-6.1-sol'),{backend:'pi',model:'openai/gpt-6.1-sol'});
  assert.deepEqual(servedChoice(served,'pi','openrouter/google/gemini-4-carbon'),{backend:'pi',model:'gemini/gemini-4-carbon'});
  assert.deepEqual(servedChoice(served,'pi','openai/unserved'),{backend:'pi',model:'auto'});
  assert.equal(requestedServedChoice(served,'pi','openai/unserved'),undefined);
  assert.deepEqual(requestedServedChoice(served,'pi','openai/gpt-6.1-sol'),{backend:'pi',model:'openai/gpt-6.1-sol'});
  assert.equal(requestedServedChoice(served,'shell','openai/gpt-6.1-sol'),undefined);
  assert.equal(catalogModelForRequest('anthropic/claude-sonnet-5.5'),'anthropic/claude-sonnet-5-5');
  for(const value of ['provider/model\n','../bad','https://bad/model',null,7]){
    assert.equal(catalogModelForRequest(value),undefined);
  }
});

test('model options keep Auto first and group the catalog by provider',()=>{
  assert.deepEqual(modelOptionGroups(['openai/gpt-6.1-sol','gemini/gemini-4-carbon','auto','anthropic/claude-opus-5-5']),[
    {label:null,models:['auto']},
    {label:'Anthropic',models:['anthropic/claude-opus-5-5']},
    {label:'Gemini',models:['gemini/gemini-4-carbon']},
    {label:'OpenAI',models:['openai/gpt-6.1-sol']},
  ]);
  assert.match(modelLabel('auto'),/Auto/);
  assert.equal(modelLabel('openai/gpt-6.1-sol'),'GPT 6.1 Sol');
  assert.equal(modelLabel('gemini/gemini-4-carbon'),'Gemini 4 Carbon');
  assert.equal(modelLabel('anthropic/claude-opus-5-5'),'Claude Opus 5.5');
  assert.deepEqual(modelOptionGroups(['sonnet','opus']),[{label:null,models:['sonnet','opus']}]);
  const long='vendor/'+('long-model-name-'.repeat(12));
  assert.equal(modelOptionGroups([long])[0].models[0],long);
  assert.ok(modelLabel(long).length>100);
});

test('a catalog model survives browser storage reload and remains exact',()=>{
  const module=new URL('../lib/chatSettings.ts',import.meta.url).pathname;
  for(const saved of ['openai/gpt-6.1-sol','vendor/'+('long-model-name-'.repeat(12))]){
  const source=`
    import assert from 'node:assert/strict';
    const saved=${JSON.stringify(saved)};
    globalThis.window={localStorage:{getItem:()=>JSON.stringify({model:saved,deepBackend:'pi'}),setItem(){}}};
    const mod=await import(${JSON.stringify(module)});
    const {getChatSettings,setChatSettings}=mod.default??mod;
    assert.equal(getChatSettings().model,saved);
    setChatSettings({model:'gemini/gemini-4-carbon'});
    assert.equal(getChatSettings().model,'gemini/gemini-4-carbon');
  `;
  const result=spawnSync(process.execPath,['--import','tsx','--input-type=module','-e',source],{encoding:'utf8'});
  assert.equal(result.status,0,result.stdout+result.stderr);
  }
});
