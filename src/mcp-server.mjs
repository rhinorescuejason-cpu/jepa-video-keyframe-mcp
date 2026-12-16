import readline from 'node:readline';
import {
  benchmarkJepaSyntheticVideo,
  estimateVlmVideoBudget,
  exportKeyframesToEdl,
  extractVideoKeyframesJepa,
} from './jepa-video-engine.mjs';

export const SERVER_INFO = {
  name: 'jepa-video-keyframe-mcp',
  version: '0.1.0',
};

export const TOOLS = [
  {
    name: 'extract_video_keyframes_jepa',
    description:
      'Scan a local video file with FFmpeg + a 12x20 patch CPU JEPA latent surprise engine that suppresses chronic background nuisance motion (clocks, VU meters, watermarks) and returns only semantic keyframes, ROI bounding boxes, and VLM token savings.',
    inputSchema: {
      type: 'object',
      properties: {
        videoPath: { type: 'string', description: 'Absolute or relative path to a local video file (.mp4, .mov, .mkv, etc.).' },
        sampleFps: { type: 'number', description: 'Sampling rate in frames per second (default: 1.0).' },
        sensitivity: { type: 'string', enum: ['strict', 'balanced', 'sensitive'], description: 'JEPA surprise sensitivity (default: balanced).' },
        minGapSec: { type: 'number', description: 'Minimum seconds between consecutive keyframes (default: 1.5).' },
        maxKeyframes: { type: 'number', description: 'Maximum keyframes to emit (default: 60).' },
        outDir: { type: 'string', description: 'Optional output directory to save extracted JPEG keyframes.' },
      },
      required: ['videoPath'],
    },
  },
  {
    name: 'benchmark_jepa_synthetic_video',
    description:
      'Run an instant, zero-dependency deterministic synthetic video benchmark comparing the 12x20 JEPA nuisance-suppression router against naive pixel-diff on blinking clocks, live audio VU meters, slide flips, and unexpected modal popups.',
    inputSchema: {
      type: 'object',
      properties: {
        durationSec: { type: 'number', description: 'Simulated video duration in seconds (default: 60).' },
        sampleFps: { type: 'number', description: 'Simulated sampling rate in fps (default: 1.0).' },
        sensitivity: { type: 'string', enum: ['strict', 'balanced', 'sensitive'], description: 'JEPA sensitivity (default: balanced).' },
      },
    },
  },
  {
    name: 'estimate_vlm_video_budget',
    description:
      'Calculate exact VLM image tokens and USD cost savings comparing Uniform 1fps sampling vs JEPA Keyframe Routing across Gemini 3.5 Flash, Kimi K2.7, GPT-4o, and Claude Sonnet.',
    inputSchema: {
      type: 'object',
      properties: {
        durationSec: { type: 'number', description: 'Video length in seconds (default: 1800 = 30 min).' },
        contentType: { type: 'string', enum: ['tutorial', 'podcast', 'lecture', 'screencast', 'vlog'], description: 'Video style (default: tutorial).' },
        sampleFps: { type: 'number', description: 'Baseline uniform sampling FPS (default: 1.0).' },
        model: { type: 'string', enum: ['gemini-3.5-flash', 'kimi-k2.7', 'gpt-4o', 'claude-sonnet'], description: 'Target VLM model (default: gemini-3.5-flash).' },
      },
    },
  },
  {
    name: 'export_keyframes_to_edl',
    description:
      'Convert JEPA-detected keyframes into a standard CMX 3600 .edl timeline (for Adobe Premiere Pro, DaVinci Resolve, Final Cut Pro) and ready-to-paste YouTube chapter timestamps.',
    inputSchema: {
      type: 'object',
      properties: {
        keyframes: {
          type: 'array',
          description: 'Array of keyframe objects containing timestampSec and optional label/eventType.',
          items: {
            type: 'object',
            properties: {
              timestampSec: { type: 'number' },
              label: { type: 'string' },
              eventType: { type: 'string' },
              surpriseScore: { type: 'number' },
            },
            required: ['timestampSec'],
          },
        },
        title: { type: 'string', description: 'EDL timeline title (default: JEPA_KEYFRAMES).' },
        fps: { type: 'number', description: 'Timeline frame rate (default: 30).' },
      },
      required: ['keyframes'],
    },
  },
];

export async function handleToolCall(name, args = {}) {
  switch (name) {
    case 'extract_video_keyframes_jepa':
      return await extractVideoKeyframesJepa(args);
    case 'benchmark_jepa_synthetic_video':
      return benchmarkJepaSyntheticVideo(args);
    case 'estimate_vlm_video_budget':
      return estimateVlmVideoBudget(args);
    case 'export_keyframes_to_edl':
      return exportKeyframesToEdl(args);
    default:
      throw new Error(`Unknown tool: ${name}`);
  }
}

export function startMcpStdioServer() {
  const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });

  function send(msg) {
    process.stdout.write(`${JSON.stringify(msg)}\n`);
  }

  rl.on('line', async (line) => {
    const trimmed = line.trim();
    if (!trimmed) return;
    let req;
    try {
      req = JSON.parse(trimmed);
    } catch {
      return;
    }
    const id = req.id;
    const method = req.method;

    if (method === 'notifications/initialized' || method === 'notifications/cancelled') {
      return;
    }

    try {
      if (method === 'initialize') {
        send({
          jsonrpc: '2.0',
          id,
          result: {
            protocolVersion: req.params?.protocolVersion || '2024-11-05',
            capabilities: { tools: {} },
            serverInfo: SERVER_INFO,
          },
        });
        return;
      }
      if (method === 'ping') {
        send({ jsonrpc: '2.0', id, result: {} });
        return;
      }
      if (method === 'tools/list') {
        send({ jsonrpc: '2.0', id, result: { tools: TOOLS } });
        return;
      }
      if (method === 'tools/call') {
        const { name, arguments: toolArgs } = req.params || {};
        const data = await handleToolCall(name, toolArgs || {});
        send({
          jsonrpc: '2.0',
          id,
          result: {
            content: [{ type: 'text', text: JSON.stringify(data, null, 2) }],
          },
        });
        return;
      }
      if (id !== undefined) {
        send({ jsonrpc: '2.0', id, error: { code: -32601, message: `Method not found: ${method}` } });
      }
    } catch (err) {
      if (id !== undefined) {
        send({
          jsonrpc: '2.0',
          id,
          result: {
            isError: true,
            content: [{ type: 'text', text: `Error: ${err?.message || String(err)}` }],
          },
        });
      }
    }
  });
}
