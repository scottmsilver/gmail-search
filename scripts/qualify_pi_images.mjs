// Synthetic native-read -> provider payload qualification. No provider calls.
// Run: node scripts/qualify_pi_images.mjs /path/to/node_modules > fixture.json
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const packages = resolve(process.argv[2]);
const load = relative => import(pathToFileURL(join(packages, relative)).href);
const pkg = JSON.parse(await readFile(join(packages, '@earendil-works/pi-ai/package.json')));
const pins = JSON.parse(await readFile(new URL('../deploy/pi/pi-pkgs/package.json', import.meta.url)));
if (pkg.version !== pins.dependencies['@earendil-works/pi-ai']) throw new Error('Qualify the pinned PI contract');
const { createReadToolDefinition } = await load('@earendil-works/pi-coding-agent/dist/core/tools/read.js');
const google = await load('@earendil-works/pi-ai/dist/api/google-shared.js');
const openai = await load('@earendil-works/pi-ai/dist/api/openai-completions.js');
const anthropic = await load('@earendil-works/pi-ai/dist/api/anthropic-messages.js');
// Fail closed even if a provider implementation attempts a request unexpectedly.
globalThis.fetch = async () => { throw new Error('Network disabled for image qualification'); };
const directory = await mkdtemp(join(tmpdir(), 'gms-pi-images-'));
try {
  const path = join(directory, 'screenshot.png');
  await writeFile(path, Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4//8/AAX+Av4N70a4AAAAAElFTkSuQmCC', 'base64'));
  const tool = createReadToolDefinition(directory);
  const outputs = { pi_version: pkg.version };
  for (const [name, api, id] of [
    ['anthropic', 'anthropic-messages', 'claude-sonnet-4-6'],
    ['gemini', 'google-generative-ai', 'gemini-3.8-flash'],
    ['openrouter', 'openai-completions', 'anthropic/claude-opus-5'],
  ]) {
    const model = { id, api, provider: 'gateway', baseUrl: 'http://127.0.0.1:1',
      input: ['text', 'image'], reasoning: false, contextWindow: 200000, maxTokens: 4096,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
      compat: { supportsCacheControlOnTools: false, supportsEagerToolInputStreaming: false } };
    const read = await tool.execute('read_1', { path }, undefined, undefined, { model });
    if (!read.content.some(part => part.type === 'image')) throw new Error('Read omitted image');
    if (read.content.some(part => part.text?.includes('does not support images'))) throw new Error('Read declared text-only');
    const context = { tools: [{ name: 'read', description: 'Read a file', parameters: tool.parameters }], messages: [
      { role: 'user', content: 'Read this screenshot', timestamp: 0 },
      { role: 'assistant', content: [{ type: 'toolCall', id: 'read_1', name: 'read', arguments: { path: 'screenshot.png' } }],
        api, provider: 'gateway', model: id, stopReason: 'toolUse', timestamp: 0,
        usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0,
          cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } } },
      { role: 'toolResult', toolCallId: 'read_1', toolName: 'read', content: read.content, isError: false, timestamp: 0 },
    ] };
    if (name === 'gemini') outputs[name] = { contents: google.convertMessages(model, context),
      tools: [{ functionDeclarations: [{ name: 'read', parametersJsonSchema: { type: 'object' } }] }],
      generationConfig: { maxOutputTokens: 256 } };
    else if (name === 'openrouter') outputs[name] = { model: id, stream: true, max_tokens: 256,
      tools: [{ type: 'function', function: { name: 'read', parameters: { type: 'object' } } }],
      messages: openai.convertMessages(model, context, {}) };
    else {
      let payload;
      const events = anthropic.stream(model, context, { apiKey: 'synthetic', maxTokens: 256,
        onPayload: value => { payload = value; throw new Error('Payload captured before transport'); } });
      for await (const event of events) { void event; }
      if (!payload) throw new Error('Anthropic payload not captured');
      outputs[name] = payload;
    }
  }
  process.stdout.write(JSON.stringify(outputs, null, 2) + '\n');
} finally {
  await rm(directory, { recursive: true, force: true });
}
