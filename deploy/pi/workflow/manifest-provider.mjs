/** Native Messages streaming with header-owned Harness authentication.
 * Loaded explicitly for the owner Pi parent and its inherited children.
 * The Harness secret stays in process environment and request headers.
 */
import { createProvider } from '@earendil-works/pi-ai/models';
import { anthropicMessagesApi } from '@earendil-works/pi-ai/api/anthropic-messages.lazy';
import { AssistantMessageEventStream } from '@earendil-works/pi-ai/utils/event-stream';

function inferenceMetadata() {
  const raw=process.env.GMS_MANIFEST_INFERENCE_LIMITS;
  if(raw===undefined) return undefined;
  try {
    const value=JSON.parse(raw);
    const fields=['context_window','max_output_tokens','reasoning','input_modalities','adaptive_thinking'];
    if(!value || typeof value!=='object' || Array.isArray(value)
        || Object.keys(value).length!==fields.length || fields.some(field=>!Object.hasOwn(value,field))
        || !Number.isInteger(value.context_window) || value.context_window<1 || value.context_window>16777216
        || !Number.isInteger(value.max_output_tokens) || value.max_output_tokens<1
        || value.max_output_tokens>Math.min(16384,value.context_window)
        || typeof value.reasoning!=='boolean' || typeof value.adaptive_thinking!=='boolean'
        || !Array.isArray(value.input_modalities) || value.input_modalities.length<1
        || value.input_modalities.length>2 || !value.input_modalities.includes('text')
        || new Set(value.input_modalities).size!==value.input_modalities.length
        || value.input_modalities.some(input=>input!=='text' && input!=='image')) throw new Error();
    return value;
  } catch {
    throw new Error('Manifest model metadata is invalid.');
  }
}

function routedStream(native, model, context, options = {}) {
  const output = new AssistantMessageEventStream();
  let served;
  const fetch = options.fetch ?? globalThis.fetch;
  const source = native(model, context, {...options, fetch: async (url, init) => {
    const response = await fetch(url, {...init, redirect: 'error'});
    const actual = response.headers.get('x-manifest-model');
    const provider = response.headers.get('x-manifest-provider');
    const identity = actual?.includes('/') ? actual : `${provider}/${actual}`;
    if (actual && provider && identity.startsWith(`${provider}/`)
        && /^[A-Za-z0-9_-]+\/[A-Za-z0-9_./:-]+$/.test(identity)) served = identity;
    return response;
  }});
  (async () => {
    try {
      for await (const event of source) {
        const message = event.type === 'done' ? event.message : event.type === 'error' ? event.error : event.partial;
        // Pi compares message.model to the configured model before replaying
        // signed thinking. Actual routing identity is usage metadata only.
        if (message && served) message.gmsServedModel = served;
        if (event.type === 'done') {
          const text = event.message.content.filter(b => b.type === 'text').map(b => b.text).join('');
          if (event.message.stopReason === 'length' || /\[\s*🦚?\s*Manifest\s+M\d+/.test(text)) {
            event.message.stopReason = 'error';
            event.message.errorMessage = 'Manifest did not return a complete answer.';
            output.push({type:'error',reason:'error',error:event.message});
            continue;
          }
        }
        output.push(event);
      }
      output.end();
    } catch {
      output.push({type:'error',reason:'error',error:{role:'assistant',provider:'manifest',
        model:served ?? model.id,api:'anthropic-messages',content:[],stopReason:'error',
        errorMessage:'Manifest completion is unavailable.',timestamp:Date.now()}});
      output.end();
    }
  })();
  return output;
}

export default function manifestProvider(pi) {
  const baseUrl = process.env.GMS_MANIFEST_ORIGIN;
  if (!baseUrl) return;
  const id = process.env.GMS_MANIFEST_MODEL;
  if (!id || (id !== 'auto' && !/^[A-Za-z0-9_-]+\/[A-Za-z0-9_./:-]+$/.test(id))) {
    throw new Error('Manifest model is not configured correctly.');
  }
  const limits=inferenceMetadata();
  const native = anthropicMessagesApi();
  const api = {
    stream: (model, context, options) => routedStream(native.stream, model, context, options),
    streamSimple: (model, context, options) => routedStream(native.streamSimple, model, context, options),
  };
  const model = {
    id, name: `Manifest ${id}`, provider: 'manifest', api: 'anthropic-messages', baseUrl,
    reasoning: limits?.reasoning ?? true,
    compat: {forceAdaptiveThinking:limits?.adaptive_thinking ?? true},
    input: limits?.input_modalities ?? ['text', 'image'],
    contextWindow: limits?.context_window ?? (Number(process.env.GMS_MANIFEST_CONTEXT_WINDOW) || 200000),
    maxTokens: limits?.max_output_tokens ?? 65536,
    // This is routing metadata, not the unknown concrete upstream's pricing.
    cost: {input:0, output:0, cacheRead:0, cacheWrite:0},
  };
  pi.registerProvider(createProvider({
    id: 'manifest', name: 'Manifest', baseUrl, models: [model], api,
    auth: {apiKey: {
      name: 'Manifest Harness',
      async resolve({ctx, signal}) {
        signal.throwIfAborted();
        const token = await ctx.env('MANIFEST_AGENT_KEY');
        signal.throwIfAborted();
        if (!token) throw new Error('Manifest Harness authentication is unavailable.');
        const headers = {Authorization: `Bearer ${token}`};
        const session = process.env.GMS_MANIFEST_SESSION_KEY ?? process.env.GMS_SESSION_ID;
        if (session) headers['x-session-key'] = session;
        // Deliberately no apiKey: the SDK creates a header-owned auth client
        // with apiKey:null/authToken:null and cannot send x-api-key or read
        // the Anthropic credential chain.
        return {auth: {headers}, source: 'MANIFEST_AGENT_KEY'};
      },
    }},
  }));
}
