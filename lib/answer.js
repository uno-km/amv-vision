/**
 * Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 OR Commercial-License
 */
'use strict';

const STOP_TOKENS = ['<|im_end|>', '<end_of_utterance>', '<|eot_id|>', '<|end_of_text|>', '</s>'];

/**
 * The answer in the console output of llama-cli. It prints a banner, the prompt as "> ..." (cut after 500 bytes),
 * a spinner that erases itself with backspaces, the answer, a timing line and "Exiting...".
 * Every character of the answer is kept. The same rules are in amv_vision/vlm/output.py.
 */
function cleanAnswer(stdout, prompt) {
  let text = stdout.replace(/\x1b\[[0-9;]*m/g, '').replace(/\r\n/g, '\n');
  while (text.includes('\b')) {
    const next = text.replace(/[^\x08]\x08/g, '');
    text = next === text ? text.replace(/\x08/g, '') : next;
  }
  if (text.includes('available commands:')) {
    prompt = prompt.replace(/\r\n/g, '\n');
    const raw = Buffer.from(prompt, 'utf-8');
    let end = -1;
    if (raw.length > 500) {
      const start = text.indexOf('\n> ' + raw.subarray(0, 500).toString('utf-8').replace(/\ufffd+$/, ''));
      const marker = ' ... (truncated)\n';
      const at = start < 0 ? -1 : text.indexOf(marker, start);
      if (at >= 0) end = at + marker.length;
    } else {
      const echo = '\n> ' + prompt + '\n';
      const at = text.indexOf(echo);
      if (at >= 0) end = at + echo.length;
    }
    if (end < 0) throw new Error('[FAIL-FAST] llama-cli output could not be read: the echo of the prompt was not found.');
    text = text.slice(end)
      .replace(/\s*\[ Prompt: [\d.]+ t\/s \| Generation: [\d.]+ t\/s \]\s*(?:Exiting\.\.\.)?\s*$/, '')
      .replace(/\s*Exiting\.\.\.\s*$/, '');
  }
  for (const token of STOP_TOKENS) text = text.split(token).join('');
  return text.trim();
}

/** Tokens per second of the answer, or null when the engine did not print it. */
function generationSpeed(stdout) {
  const match = stdout.match(/\| Generation:\s*([\d.]+)\s*t\/s/);
  return match ? parseFloat(match[1]) : null;
}

/** Where the model was: 'vulkan', 'opencl' or 'cpu' from the memory table of llama-cli, 'unknown' without that table. */
function usedBackend(stderr) {
  if (!stderr.includes('memory breakdown')) return 'unknown';
  for (const row of stderr.matchAll(/\|\s+- (Vulkan|OpenCL|GPUOpenCL)[^|]*\|[^|]*?\(\s*\d+\s*=\s*(\d+)\s*\+/g)) {
    if (Number(row[2]) > 0) return row[1] === 'Vulkan' ? 'vulkan' : 'opencl';
  }
  return 'cpu';
}

module.exports = { cleanAnswer, generationSpeed, usedBackend };
