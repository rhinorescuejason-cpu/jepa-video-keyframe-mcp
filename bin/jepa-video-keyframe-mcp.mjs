#!/usr/bin/env node
import {
  benchmarkJepaSyntheticVideo,
  estimateVlmVideoBudget,
  exportKeyframesToEdl,
  extractVideoKeyframesJepa,
} from '../src/jepa-video-engine.mjs';
import { startMcpStdioServer } from '../src/mcp-server.mjs';

const args = process.argv.slice(2);

if (args.length === 0 || args.includes('--mcp')) {
  startMcpStdioServer();
} else if (args[0] === '--help' || args[0] === '-h') {
  console.log(`jepa-video-keyframe-mcp v0.1.0 — CPU JEPA Video Keyframe Router & MCP Server

Usage:
  jepa-video-keyframe-mcp --mcp
  jepa-video-keyframe-mcp benchmark [--duration 60] [--fps 1] [--sensitivity balanced]
  jepa-video-keyframe-mcp extract --video <path> [--fps 1] [--sensitivity balanced] [--out <dir>] [--edl]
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
        sampleFps: flags.fps ? Number(flags.fps) : 1,
        sensitivity: flags.sensitivity || 'balanced',
        minGapSec: flags['min-gap'] ? Number(flags['min-gap']) : 1.5,
        outDir: flags.out || undefined,
      });
      if (flags.edl) {
        res.export = exportKeyframesToEdl({ keyframes: res.keyframes, title: 'JEPA_KEYFRAMES' });
      }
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
