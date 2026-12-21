import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  analyzeVisualPacing,
  benchmarkJepaSyntheticVideo,
  estimateVlmVideoBudget,
  exportKeyframesToEdl,
  extractVideoKeyframesJepa,
  measureAudioLoudness,
  rerankHighlightsWithLlm,
} from '../src/jepa-video-engine.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const BIN = path.join(ROOT, 'bin', 'jepa-video-keyframe-mcp.mjs');

test('JEPA-inspired fast-patch synthetic 60s video achieves 100% transition recall and 0% nuisance false positives', () => {
  const res = benchmarkJepaSyntheticVideo({ durationSec: 60, sampleFps: 1, sensitivity: 'balanced' });
  assert.equal(res.totalFramesAnalyzed, 60);
  assert.ok(res.transitionRecall.startsWith('5/5'), `Expected 5/5 recall, got ${res.transitionRecall}`);
  assert.ok(res.jepaNuisanceFalsePositives.startsWith('0/'), `Expected 0 nuisance FP, got ${res.jepaNuisanceFalsePositives}`);
  assert.ok(res.tokenReductionPct >= 85, `Expected >=85% token reduction, got ${res.tokenReductionPct}`);
  assert.ok(res.avgRouterMsPerFrame < 15, `Expected <15ms/frame, got ${res.avgRouterMsPerFrame}`);
});

test('VLM video budget calculator reports >90% savings on 30-minute tutorial (incl. GPT-6.3 Astra)', () => {
  const res = estimateVlmVideoBudget({ durationSec: 1800, contentType: 'tutorial', model: 'gemini-3.5-flash', sampleFps: 1 });
  assert.equal(res.uniformSampling.frames, 1800);
  assert.ok(res.jepaKeyframeRouting.estimatedKeyframes < 100);
  assert.ok(res.savings.tokenReductionPct > 90);
  assert.ok(res.savings.usdSaved > 0);
  const astra = estimateVlmVideoBudget({ durationSec: 1800, contentType: 'tutorial', model: 'gpt-6.3-astra', sampleFps: 1 });
  assert.equal(astra.model, 'gpt-6.3-astra');
  assert.ok(astra.savings.usdSaved > 0);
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

test('MCP stdio protocol initialize, tools/list (7 tools), and tools/call succeed cleanly', async () => {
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
  assert.equal(responses[0].result.serverInfo.version, '0.4.0');
  assert.equal(responses[1].result.tools.length, 7);
  const toolNames = responses[1].result.tools.map((t) => t.name);
  assert.ok(toolNames.includes('reframe_video_916_vjepa21'));
  assert.ok(toolNames.includes('score_shorts_highlights_jepa'));
  const parsed = JSON.parse(responses[2].result.content[0].text);
  assert.ok(parsed.transitionRecall.startsWith('5/5'));
});

test('Real FFmpeg video extraction and visual pacing analyzer work cleanly in fast-patch mode', async (t) => {
  const check = spawnSync('ffmpeg', ['-version'], { encoding: 'utf8' });
  if (check.error || check.status !== 0) {
    t.skip('ffmpeg not installed in test environment');
    return;
  }
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jepa-vid-'));
  const vid = path.join(tmpDir, 'test_scenes.mp4');
  // Generate 12s video with 2 distinct static scenes (7s blue -> triggers dead-air, 5s yellow)
  const gen = spawnSync('ffmpeg', [
    '-v', 'error', '-y',
    '-f', 'lavfi', '-i', 'color=c=0x1e3a8a:s=320x180:d=7',
    '-f', 'lavfi', '-i', 'color=c=0xf59e0b:s=320x180:d=5',
    '-filter_complex', '[0:v][1:v]concat=n=2:v=1:a=0',
    '-r', '10', '-pix_fmt', 'yuv420p', vid,
  ]);
  assert.equal(gen.status, 0);

  const res = await extractVideoKeyframesJepa({ videoPath: vid, engine: 'fast-patch', sampleFps: 1, sensitivity: 'balanced', minGapSec: 1.5 });
  assert.equal(res.engine, 'fast-patch');
  assert.equal(res.totalFramesScanned, 12);
  assert.equal(res.keyframesSelected, 2, `Expected 2 keyframes (0s, 7s), got ${JSON.stringify(res.keyframes)}`);

  const pacing = await analyzeVisualPacing({ videoPath: vid, engine: 'fast-patch', sampleFps: 1, deadAirMinSec: 6 });
  assert.equal(pacing.visualDeadAir.length, 1);
  assert.ok(pacing.visualDeadAir[0].durationSec >= 6);
  fs.rmSync(tmpDir, { recursive: true, force: true });
});

test('rerankHighlightsWithLlm promotes punchline clip #4 -> #1 via OpenAI-compatible endpoint and falls back safely on HTTP 500', async () => {
  let mode = 'ok';
  let seenAuth = '';
  const srv = http.createServer((req, res) => {
    seenAuth = req.headers.authorization || '';
    let body = '';
    req.on('data', (c) => { body += c.toString('utf8'); });
    req.on('end', () => {
      if (mode === 'fail') {
        res.writeHead(500, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ error: 'simulated upstream outage' }));
        return;
      }
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({
        choices: [{
          message: {
            content: JSON.stringify({
              rankings: [
                { index: 0, score: 42, hookTitle: 'Routine transition', reason: 'Mid-talk setup with no standalone payoff.' },
                { index: 1, score: 96, hookTitle: 'AWS wants EU citizenship in Berlin', reason: 'Strong comedic punchline with complete narrative arc.' },
              ],
            }),
          },
        }],
      }));
    });
  });
  await new Promise((resolve) => srv.listen(0, '127.0.0.1', resolve));
  const { port } = srv.address();
  const baseUrl = `http://127.0.0.1:${port}/v1`;

  const candidates = [
    { rank: 1, timeRange: '00:02:10-00:02:40', durationSec: 30, totalScore: 81.0, scoringMode: '3-track', transcript: 'And now let us move to the next slide on governance.' },
    { rank: 4, timeRange: '00:04:12-00:04:37', durationSec: 25, totalScore: 72.0, scoringMode: '3-track', transcript: 'AWS says sovereign cloud requires EU citizenship while I wait in line in Berlin.' },
  ];

  try {
    const okRes = await rerankHighlightsWithLlm(candidates, { llmBaseUrl: baseUrl, llmModel: 'mock-qwen2.5', apiKey: 'test-token-123', llmWeight: 0.65 });
    assert.equal(okRes.llmRerank.applied, true);
    assert.equal(seenAuth, 'Bearer test-token-123');
    assert.equal(okRes.highlights[0].originalHeuristicRank, 4);
    assert.equal(okRes.highlights[0].rank, 1);
    assert.equal(okRes.highlights[0].suggestedHookTitle, 'AWS wants EU citizenship in Berlin');
    assert.ok(okRes.highlights[0].totalScore > okRes.highlights[1].totalScore);
    // Ensure apiKey is never echoed into metadata
    assert.ok(!JSON.stringify(okRes).includes('test-token-123'));

    mode = 'fail';
    const fbRes = await rerankHighlightsWithLlm(candidates, { llmBaseUrl: baseUrl, llmModel: 'mock-qwen2.5', llmWeight: 0.65 });
    assert.equal(fbRes.llmRerank.applied, false);
    assert.match(fbRes.llmRerank.error, /HTTP 500/);
    assert.equal(fbRes.highlights[0].timeRange, '00:02:10-00:02:40');
  } finally {
    srv.close();
  }
});

test('measureAudioLoudness verifies real FFmpeg -14 LUFS loudness normalization on a quiet clip', (t) => {
  const check = spawnSync('ffmpeg', ['-version'], { encoding: 'utf8' });
  if (check.error || check.status !== 0) {
    t.skip('ffmpeg not installed in test environment');
    return;
  }
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jepa-lufs-'));
  const quietVid = path.join(tmpDir, 'quiet.mp4');
  const normVid = path.join(tmpDir, 'norm.mp4');
  const g1 = spawnSync('ffmpeg', [
    '-v', 'error', '-y',
    '-f', 'lavfi', '-i', 'color=c=0x111827:s=320x180:d=4',
    '-f', 'lavfi', '-i', 'sine=f=440:r=48000:d=4,volume=-10dB',
    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '128k', quietVid,
  ]);
  assert.equal(g1.status, 0);

  const before = measureAudioLoudness(quietVid);
  assert.ok(before.integratedLufs !== null && before.integratedLufs < -20, `Expected quiet clip <-20 LUFS, got ${before.integratedLufs}`);

  const g2 = spawnSync('ffmpeg', [
    '-v', 'error', '-y', '-i', quietVid,
    '-c:v', 'copy',
    '-af', 'loudnorm=I=-14.0:TP=-1.0:LRA=11',
    '-c:a', 'aac', '-b:a', '192k', '-ar', '48000', '-movflags', '+faststart', normVid,
  ]);
  assert.equal(g2.status, 0);

  const after = measureAudioLoudness(normVid);
  assert.ok(after.integratedLufs !== null && after.integratedLufs >= -15.5 && after.integratedLufs <= -12.5,
    `Expected normalized clip near -14 LUFS, got ${after.integratedLufs}`);
  fs.rmSync(tmpDir, { recursive: true, force: true });
});
