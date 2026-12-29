'use strict';

const assert = require('assert');
const test = require('node:test');
const { cleanAnswer, generationSpeed, usedBackend } = require('../lib/answer');
const cases = require('./helpers/llama_cli_output.json');

for (const c of cases) test(c.name, () => assert.strictEqual(cleanAnswer(c.stdout, c.prompt), c.answer));

test('an unknown layout is an error', () => assert.throws(() => cleanAnswer(cases[0].stdout, 'another prompt'), /echo of the prompt/));

test('speed', () => {
  assert.strictEqual(generationSpeed(cases[0].stdout), 20.2);
  assert.strictEqual(generationSpeed('no table'), null);
});

test('the backend that held the model', () => {
  const row = (name, model) => `llama_memory_breakdown_print: | memory breakdown [MiB] | total   free    self\n` +
    `llama_memory_breakdown_print: |   - ${name} |  5882 = 5882 + (  35 =     ${model} +       0 +      35) + 175 |\n`;
  assert.strictEqual(usedBackend(row('Vulkan0 (Mali-G78)', 0)), 'cpu');
  assert.strictEqual(usedBackend(row('Vulkan0 (Mali-G78)', 325)), 'vulkan');
  assert.strictEqual(usedBackend(''), 'unknown');
});

test('unknown options and devices are errors', async () => {
  const { load } = require('../lib/vlm');
  await assert.rejects(load('smolvlm-500m-q4'), /takes an object/);
  await assert.rejects(load({ backend: 'cpu' }), /Unknown option of load\(\): backend/);
  await assert.rejects(load({ device: 'npu' }), /Unknown device 'npu'/);
});

test('the CPU run hides the GPU, the GPU run has the safe options', { skip: process.platform === 'win32' }, async () => {
  const fs = require('fs'), os = require('os'), path = require('path');
  const { NodeVLMContext } = require('../lib/vlm');
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'tv-'));
  const engine = path.join(dir, 'engine');
  fs.writeFileSync(engine, '#!/bin/sh\necho "$GGML_VK_VISIBLE_DEVICES|$*" > "$0.log"\nexit 1\n', { mode: 0o755 });
  const picture = path.join(dir, 'p.png');
  fs.writeFileSync(picture, 'x');
  for (const backend of ['cpu', 'vulkan']) {
    process.env.GGML_VK_VISIBLE_DEVICES = '7';
    const ctx = new NodeVLMContext({ manifest: { modelId: 'm' }, textModelPath: 't', visionModelPath: 'v', executable: engine, backend });
    await assert.rejects(ctx.describe(picture, { quality: 'original' }));
    const seen = fs.readFileSync(engine + '.log', 'utf-8');
    if (backend === 'cpu') assert.match(seen, /^\|.*-ngl 0/s);
    else assert.match(seen, /^7\|.*-ngl 99 .*--device Vulkan0 -fa off --no-mmproj-offload/s);
  }
  delete process.env.GGML_VK_VISIBLE_DEVICES;
  fs.rmSync(dir, { recursive: true });
});
