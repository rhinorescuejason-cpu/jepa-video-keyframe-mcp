import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  benchmarkJepaSyntheticVideo,
  estimateVlmVideoBudget,
  exportKeyframesToEdl,
  extractVideoKeyframesJepa,
} from '../src/jepa-video-engine.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const BIN = path.join(ROOT, 'bin', 'jepa-video-keyframe-mcp.mjs');

test('JEPA synthetic 60s video achieves 100% transition recall and 0% nuisance false positives', () => {
  const res = benchmarkJepaSyntheticVideo({ durationSec: 60, sampleFps: 1, sensitivity: 'balanced' });
  assert.equal(res.totalFramesAnalyzed, 60);
  assert.ok(res.transitionRecall.startsWith('5/5'), `Expected 5/5 recall, got ${res.transitionRecall}`);
  assert.ok(res.jepaNuisanceFalsePositives.startsWith('0/'), `Expected 0 nuisance FP, got ${res.jepaNuisanceFalsePositives}`);
  assert.ok(res.tokenReductionPct >= 85, `Expected >=85% token reduction, got ${res.tokenReductionPct}`);
  assert.ok(res.avgRouterMsPerFrame < 15, `Expected <15ms/frame, got ${res.avgRouterMsPerFrame}`);
});

test('VLM video budget calculator reports >90% savings on 30-minute tutorial', () => {
  const res = estimateVlmVideoBudget({ durationSec: 1800, contentType: 'tutorial', model: 'gemini-3.5-flash', sampleFps: 1 });
  assert.equal(res.uniformSampling.frames, 1800);
  assert.ok(res.jepaKeyframeRouting.estimatedKeyframes < 100);
  assert.ok(res.savings.tokenReductionPct > 90);
  assert.ok(res.savings.usdSaved > 0);
});

test('exportKeyframesToEdl generates valid CMX 3600 EDL and YouTube Chapters', () => {
  const res = exportKeyframesToEdl({
    title: 'DEMO_CUT',
    fps: 30,
    keyframes: [
      { timestampSec: 0, eventType: 'opening_frame', surpriseScore: 1.0 },
      { timestampSec: 12.5, eventType: 'slide_or_ui_change', surpriseScore: 0.14 },
      { timestampSec: 45.0, eventType: 'popup_or_overlay', surpriseScore: 0.09 },
    ],
  });
  assert.equal(res.eventCount, 3);
  assert.match(res.cmx3600Edl, /TITLE: DEMO_CUT/);
  assert.match(res.cmx3600Edl, /001\s+AX\s+V\s+C\s+00:00:00:00 00:00:12:15/);
  assert.match(res.youtubeChapters, /0:00 opening_frame/);
  assert.match(res.youtubeChapters, /0:45 popup_or_overlay/);
});

test('MCP stdio protocol initialize, tools/list, and tools/call succeed cleanly', async () => {
  const proc = spawn(process.execPath, [BIN, '--mcp'], { stdio: ['pipe', 'pipe', 'pipe'] });
  const responses = [];
  let buf = '';
  proc.stdout.on('data', (chunk) => {
    buf += chunk.toString('utf8');
    let idx;
    while ((idx = buf.indexOf('\n')) !== -1) {
      const line = buf.slice(0, idx).trim();
      buf = buf.slice(idx + 1);
      if (line) responses.push(JSON.parse(line));
    }
  });

  const send = (msg) => proc.stdin.write(`${JSON.stringify(msg)}\n`);
  send({ jsonrpc: '2.0', id: 1, method: 'initialize', params: { protocolVersion: '2024-11-05', capabilities: {}, clientInfo: { name: 'test', version: '1.0' } } });
  send({ jsonrpc: '2.0', method: 'notifications/initialized' });
  send({ jsonrpc: '2.0', id: 2, method: 'tools/list' });
  send({ jsonrpc: '2.0', id: 3, method: 'tools/call', params: { name: 'benchmark_jepa_synthetic_video', arguments: { durationSec: 40 } } });
  proc.stdin.end();

  await new Promise((resolve) => proc.on('close', resolve));
  assert.equal(responses.length, 3);
  assert.equal(responses[0].result.serverInfo.name, 'jepa-video-keyframe-mcp');
  assert.equal(responses[1].result.tools.length, 4);
  const parsed = JSON.parse(responses[2].result.content[0].text);
  assert.ok(parsed.transitionRecall.startsWith('5/5'));
});

test('Real FFmpeg video extraction detects scene cuts when ffmpeg is available', async (t) => {
  const check = spawnSync('ffmpeg', ['-version'], { encoding: 'utf8' });
  if (check.error || check.status !== 0) {
    t.skip('ffmpeg not installed in test environment');
    return;
  }
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jepa-vid-'));
  const vid = path.join(tmpDir, 'test_scenes.mp4');
  // Generate 9s video with 3 distinct colored scenes (3s blue, 3s yellow, 3s red)
  const gen = spawnSync('ffmpeg', [
    '-v', 'error', '-y',
    '-f', 'lavfi', '-i', 'color=c=0x1e3a8a:s=320x180:d=3',
    '-f', 'lavfi', '-i', 'color=c=0xf59e0b:s=320x180:d=3',
    '-f', 'lavfi', '-i', 'color=c=0xdc2626:s=320x180:d=3',
    '-filter_complex', '[0:v][1:v][2:v]concat=n=3:v=1:a=0',
    '-r', '10', '-pix_fmt', 'yuv420p', vid,
  ]);
  assert.equal(gen.status, 0);

  const res = await extractVideoKeyframesJepa({ videoPath: vid, sampleFps: 1, sensitivity: 'balanced', minGapSec: 1.5 });
  assert.equal(res.totalFramesScanned, 9);
  assert.equal(res.keyframesSelected, 3, `Expected 3 keyframes (0s, 3s, 6s), got ${JSON.stringify(res.keyframes)}`);
  fs.rmSync(tmpDir, { recursive: true, force: true });
});
