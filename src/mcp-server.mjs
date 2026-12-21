import readline from 'node:readline';
import {
  analyzeVisualPacing,
  benchmarkJepaSyntheticVideo,
  estimateVlmVideoBudget,
  exportKeyframesToEdl,
  extractVideoKeyframesJepa,
  reframeVideo916Vjepa21,
  scoreShortsHighlightsJepa,
} from './jepa-video-engine.mjs';

export const SERVER_INFO = {
  name: 'jepa-video-keyframe-mcp',
  version: '0.4.0',
};

export const TOOLS = [
  {
    name: 'extract_video_keyframes_jepa',
    description:
      'Extract semantic keyframes and cut VLM video tokens by 80–95% using a Two-Tier architecture: Tier-1 zero-dependency 12x20 Patch-EMA gate ("fast-patch", ~0.2ms/frame CPU for screencasts/UIs) or Tier-2 real Meta V-JEPA 2 ViT-L 326M ("vjepa2" / "vjepa2-predictor", 3D-RoPE overlapping windows immune to exposure flicker & smooth dissolves).',
    inputSchema: {
      type: 'object',
      properties: {
        videoPath: { type: 'string', description: 'Absolute or relative path to a local video file (.mp4, .mov, .mkv, etc.).' },
        engine: {
          type: 'string',
          enum: ['fast-patch', 'vjepa2', 'vjepa2-predictor', 'auto'],
          description: 'Backend engine: fast-patch (default 0-dep CPU), vjepa2 (real Meta V-JEPA 2 ViT-L), vjepa2-predictor (with masked predictor surprise), or auto.',
        },
        device: { type: 'string', enum: ['auto', 'mps', 'cuda', 'cpu'], description: 'Accelerator for vjepa2 engine (default: auto).' },
        sampleFps: { type: 'number', description: 'Sampling rate in frames per second (default: 1.0).' },
        sensitivity: { type: 'string', enum: ['strict', 'balanced', 'sensitive'], description: 'Surprise sensitivity (default: balanced).' },
        minGapSec: { type: 'number', description: 'Minimum seconds between consecutive keyframes (default: 1.5).' },
        maxKeyframes: { type: 'number', description: 'Maximum keyframes to emit (default: 60).' },
        outDir: { type: 'string', description: 'Optional output directory to save extracted JPEG keyframes.' },
        localOnly: { type: 'boolean', description: 'When using vjepa2, require cached Hugging Face weights without network access.' },
      },
      required: ['videoPath'],
    },
  },
  {
    name: 'analyze_visual_pacing',
    description:
      'Detect "Visual Dead-Air" spans (static stretches >=6s with low visual motion) and pacing density across a video using fast-patch or real Meta V-JEPA 2, returning exact timecodes where editors should insert B-roll or jump cuts.',
    inputSchema: {
      type: 'object',
      properties: {
        videoPath: { type: 'string', description: 'Absolute or relative path to a local video file.' },
        engine: { type: 'string', enum: ['fast-patch', 'vjepa2', 'vjepa2-predictor', 'auto'], description: 'Backend engine (default: fast-patch).' },
        sampleFps: { type: 'number', description: 'Sampling rate in fps (default: 1.0).' },
        deadAirMinSec: { type: 'number', description: 'Minimum seconds of low visual motion to flag as Visual Dead-Air (default: 6.0).' },
        sensitivity: { type: 'string', enum: ['strict', 'balanced', 'sensitive'], description: 'Detection sensitivity (default: balanced).' },
        localOnly: { type: 'boolean', description: 'Require locally cached V-JEPA 2 weights when using vjepa2.' },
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
        model: { type: 'string', enum: ['gemini-3.5-flash', 'gpt-6.3-astra', 'kimi-k2.7', 'gpt-4o', 'claude-sonnet'], description: 'Target VLM model (default: gemini-3.5-flash).' },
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
  {
    name: 'reframe_video_916_vjepa21',
    description:
      'Zero-training Interaction-Aware 16:9 -> 9:16 vertical Auto-Reframer powered by Meta V-JEPA 2.1 ViT-B 80M (384px, 24x24 dense patches, ~212 MB MPS VRAM). Tracks physical action & object interactions (not just faces), suppresses corner clocks/VU meters, snaps cleanly on hard scene cuts, and optionally exports a ready-to-post 9:16 .mp4 and heatmap storyboard.',
    inputSchema: {
      type: 'object',
      properties: {
        videoPath: { type: 'string', description: 'Path to local 16:9 video file.' },
        sampleFps: { type: 'number', description: 'Sampling rate in fps (default: 2.0).' },
        device: { type: 'string', enum: ['auto', 'mps', 'cuda', 'cpu'], description: 'Accelerator (default: auto).' },
        outMp4: { type: 'string', description: 'Optional output path to export reframed 9:16 .mp4 (defaults to -14 LUFS audio normalization + faststart).' },
        outStoryboard: { type: 'string', description: 'Optional output path for 6-frame dense heatmap storyboard .png.' },
        normalizeAudio: { type: 'boolean', description: 'Apply FFmpeg loudnorm (-14 LUFS default) to exported outMp4 (default: true).' },
        targetLufs: { type: 'number', description: 'Target integrated loudness in LUFS when normalizeAudio is true (default: -14.0).' },
        hd: { type: 'boolean', description: 'Export publish-ready 1080x1920 (Lanczos, CRF 20) instead of fast 540x960 preview (default: false).' },
        outWidth: { type: 'number', description: 'Custom export width when hd is false (default: 540).' },
        outHeight: { type: 'number', description: 'Custom export height when hd is false (default: 960).' },
        localOnly: { type: 'boolean', description: 'Require locally cached V-JEPA 2.1 weights without network access.' },
      },
      required: ['videoPath'],
    },
  },
  {
    name: 'score_shorts_highlights_jepa',
    description:
      'Multimodal Shorts Highlight Scorer fusing V-JEPA 2.1 (80M) dense visual tracks + FFmpeg 16kHz PCM audio RMS + optional local Whisper transcription + optional OpenAI-compatible/Ollama LLM punchline reranker. Returns Top-K ranked 0-100 clips and optionally exports Top #1 as a -14 LUFS normalized 9:16 .mp4 (540x960 fast or 1080x1920 HD).',
    inputSchema: {
      type: 'object',
      properties: {
        videoPath: { type: 'string', description: 'Path to local video file.' },
        clipSec: { type: 'number', description: 'Target Short clip duration in seconds (default: 15).' },
        topK: { type: 'number', description: 'Number of top non-overlapping highlights to return (default: 3).' },
        sampleFps: { type: 'number', description: 'Sampling rate in fps (default: 2.0).' },
        device: { type: 'string', enum: ['auto', 'mps', 'cuda', 'cpu'], description: 'Accelerator (default: auto).' },
        whisper: { type: 'boolean', description: 'Enable Track 3 local Whisper transcription, sentence-boundary snapping & Safe-Zone .srt/.ass captions.' },
        whisperModel: { type: 'string', enum: ['auto', 'tiny', 'base', 'small', 'medium'], description: 'Local Whisper model size (default: auto — reuses ~/.cache/whisper/*.pt).' },
        language: { type: 'string', description: 'Optional Whisper language code (e.g. en, zh).' },
        llmBaseUrl: { type: 'string', description: 'Optional OpenAI-compatible API base URL (e.g. http://127.0.0.1:11434/v1 for local Ollama or https://api.openai.com/v1) to rerank transcript candidates by punchline & narrative hook.' },
        llmModel: { type: 'string', description: 'Model name for optional LLM reranking (e.g. qwen2.5:7b, gpt-4o-mini).' },
        llmApiKeyEnv: { type: 'string', description: 'Environment variable name containing optional Bearer API key (default: LLM_API_KEY; never pass raw secrets in tool arguments).' },
        llmWeight: { type: 'number', description: 'Blend weight [0..1] for LLM punchline score vs heuristic score (default: 0.65).' },
        burnCaptions: { type: 'boolean', description: 'Burn 9:16 Safe-Zone .ass captions directly into exported outMp4 when ffmpeg has libass.' },
        normalizeAudio: { type: 'boolean', description: 'Apply FFmpeg loudnorm (-14 LUFS default) to exported outMp4 (default: true).' },
        targetLufs: { type: 'number', description: 'Target integrated loudness in LUFS when normalizeAudio is true (default: -14.0).' },
        hd: { type: 'boolean', description: 'Export publish-ready 1080x1920 (Lanczos, CRF 20) instead of fast 540x960 preview (default: false).' },
        outMp4: { type: 'string', description: 'Optional output path to export Top #1 highlight as a reframed 9:16 .mp4 (+ companion .srt/.ass when whisper=true).' },
        localOnly: { type: 'boolean', description: 'Require locally cached V-JEPA 2.1 weights.' },
      },
      required: ['videoPath'],
    },
  },
];

export async function handleToolCall(name, args = {}) {
  switch (name) {
    case 'extract_video_keyframes_jepa':
      return await extractVideoKeyframesJepa(args);
    case 'analyze_visual_pacing':
      return await analyzeVisualPacing(args);
    case 'benchmark_jepa_synthetic_video':
      return benchmarkJepaSyntheticVideo(args);
    case 'estimate_vlm_video_budget':
      return estimateVlmVideoBudget(args);
    case 'export_keyframes_to_edl':
      return exportKeyframesToEdl(args);
    case 'reframe_video_916_vjepa21':
      return await reframeVideo916Vjepa21(args);
    case 'score_shorts_highlights_jepa':
      return await scoreShortsHighlightsJepa(args);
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
