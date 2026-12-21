#!/usr/bin/env node
import {
  analyzeVisualPacing,
  benchmarkJepaSyntheticVideo,
  estimateVlmVideoBudget,
  exportKeyframesToEdl,
  extractVideoKeyframesJepa,
  reframeVideo916Vjepa21,
  scoreShortsHighlightsJepa,
} from '../src/jepa-video-engine.mjs';
import { startMcpStdioServer } from '../src/mcp-server.mjs';

const args = process.argv.slice(2);

if (args.length === 0 || args.includes('--mcp')) {
  startMcpStdioServer();
} else if (args[0] === '--help' || args[0] === '-h') {
  console.log(`jepa-video-keyframe-mcp v0.4.0 — V-JEPA 2/2.1 + Audio + Whisper + Optional LLM Rerank & -14 LUFS Shorts MCP Server

Usage:
  jepa-video-keyframe-mcp --mcp
  jepa-video-keyframe-mcp benchmark [--duration 60] [--fps 1] [--sensitivity balanced]
  jepa-video-keyframe-mcp extract --video <path> [--engine fast-patch|vjepa2|vjepa2-predictor|auto] [--device auto|mps|cuda|cpu] [--fps 1] [--sensitivity balanced] [--out <dir>] [--edl] [--local-only]
  jepa-video-keyframe-mcp pacing --video <path> [--engine fast-patch|vjepa2|auto] [--dead-air-min 6] [--fps 1] [--local-only]
  jepa-video-keyframe-mcp reframe --video <path> [--fps 2] [--hd] [--lufs -14] [--no-normalize-audio] [--out-mp4 <path>] [--out-storyboard <path>] [--device auto|mps|cuda|cpu] [--local-only]
  jepa-video-keyframe-mcp highlights --video <path> [--clip-sec 15] [--top-k 3] [--fps 2] [--whisper] [--whisper-model auto|small|medium] [--language en] [--llm-base-url <url> --llm-model <name> --llm-api-key-env LLM_API_KEY --llm-weight 0.65] [--hd] [--lufs -14] [--no-normalize-audio] [--burn-captions] [--out-mp4 <path>] [--local-only]
  jepa-video-keyframe-mcp budget --duration <sec> [--type tutorial] [--model gemini-3.5-flash] [--fps 1]
`);
} else {
  const cmd = args[0];
  const flags = parseFlags(args.slice(1));

  try {
    if (cmd === 'benchmark') {
      const res = benchmarkJepaSyntheticVideo({
        durationSec: flags.duration ? Number(flags.duration) : 60,
        sampleFps: flags.fps ? Number(flags.fps) : 1,
        sensitivity: flags.sensitivity || 'balanced',
      });
      console.log(JSON.stringify(res, null, 2));
    } else if (cmd === 'budget') {
      const res = estimateVlmVideoBudget({
        durationSec: flags.duration ? Number(flags.duration) : 1800,
        contentType: flags.type || 'tutorial',
        model: flags.model || 'gemini-3.5-flash',
        sampleFps: flags.fps ? Number(flags.fps) : 1,
      });
      console.log(JSON.stringify(res, null, 2));
    } else if (cmd === 'extract') {
      const res = await extractVideoKeyframesJepa({
        videoPath: flags.video,
        engine: flags.engine || 'fast-patch',
        device: flags.device || 'auto',
        sampleFps: flags.fps ? Number(flags.fps) : 1,
        sensitivity: flags.sensitivity || 'balanced',
        minGapSec: flags['min-gap'] ? Number(flags['min-gap']) : 1.5,
        outDir: flags.out || undefined,
        localOnly: Boolean(flags['local-only']),
      });
      if (flags.edl) {
        res.export = exportKeyframesToEdl({ keyframes: res.keyframes, title: 'JEPA_KEYFRAMES' });
      }
      console.log(JSON.stringify(res, null, 2));
    } else if (cmd === 'pacing') {
      const res = await analyzeVisualPacing({
        videoPath: flags.video,
        engine: flags.engine || 'fast-patch',
        device: flags.device || 'auto',
        sampleFps: flags.fps ? Number(flags.fps) : 1,
        deadAirMinSec: flags['dead-air-min'] ? Number(flags['dead-air-min']) : 6,
        sensitivity: flags.sensitivity || 'balanced',
        localOnly: Boolean(flags['local-only']),
      });
      console.log(JSON.stringify(res, null, 2));
    } else if (cmd === 'reframe') {
      const res = await reframeVideo916Vjepa21({
        videoPath: flags.video,
        sampleFps: flags.fps ? Number(flags.fps) : 2,
        device: flags.device || 'auto',
        hd: Boolean(flags.hd),
        normalizeAudio: flags['no-normalize-audio'] ? false : true,
        targetLufs: flags.lufs !== undefined ? Number(flags.lufs) : undefined,
        outWidth: flags['out-width'] ? Number(flags['out-width']) : undefined,
        outHeight: flags['out-height'] ? Number(flags['out-height']) : undefined,
        outMp4: flags['out-mp4'] || undefined,
        outStoryboard: flags['out-storyboard'] || undefined,
        localOnly: Boolean(flags['local-only']),
      });
      console.log(JSON.stringify(res, null, 2));
    } else if (cmd === 'highlights') {
      const res = await scoreShortsHighlightsJepa({
        videoPath: flags.video,
        clipSec: flags['clip-sec'] ? Number(flags['clip-sec']) : 15,
        topK: flags['top-k'] ? Number(flags['top-k']) : 3,
        sampleFps: flags.fps ? Number(flags.fps) : 2,
        device: flags.device || 'auto',
        whisper: Boolean(flags.whisper),
        whisperModel: flags['whisper-model'] || undefined,
        language: flags.language || undefined,
        llmBaseUrl: flags['llm-base-url'] || undefined,
        llmModel: flags['llm-model'] || undefined,
        llmApiKeyEnv: flags['llm-api-key-env'] || undefined,
        llmWeight: flags['llm-weight'] !== undefined ? Number(flags['llm-weight']) : undefined,
        hd: Boolean(flags.hd),
        normalizeAudio: flags['no-normalize-audio'] ? false : true,
        targetLufs: flags.lufs !== undefined ? Number(flags.lufs) : undefined,
        burnCaptions: Boolean(flags['burn-captions']),
        outMp4: flags['out-mp4'] || undefined,
        localOnly: Boolean(flags['local-only']),
      });
      console.log(JSON.stringify(res, null, 2));
    } else {
      console.error(`Unknown subcommand: ${cmd}. Use --help.`);
      process.exit(1);
    }
  } catch (err) {
    console.error(`Error: ${err?.message || String(err)}`);
    process.exit(1);
  }
}

function parseFlags(list) {
  const out = {};
  for (let i = 0; i < list.length; i++) {
    const cur = list[i];
    if (cur.startsWith('--')) {
      const key = cur.slice(2);
      const next = list[i + 1];
      if (!next || next.startsWith('--')) {
        out[key] = true;
      } else {
        out[key] = next;
        i++;
      }
    }
  }
  return out;
}
