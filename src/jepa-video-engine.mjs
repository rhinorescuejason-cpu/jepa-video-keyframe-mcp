import { spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..');
const VJEPA_WORKER_PATH = path.join(REPO_ROOT, 'python', 'vjepa_worker.py');
const VJEPA21_SHORTS_PATH = path.join(REPO_ROOT, 'python', 'vjepa21_shorts_engine.py');

export const FRAME_W = 160;
export const FRAME_H = 90;
export const GRID_W = 20;
export const GRID_H = 12;
export const NUM_PATCHES = GRID_W * GRID_H; // 240 patches
export const PATCH_DIM = 6; // [meanR, meanG, meanB, stdLuma, edgeH, edgeV]

const MODEL_PRICING = {
  'gemini-3.5-flash': { tokensPerFrame: 774, inputUsdPer1M: 1.50, label: 'Gemini 3.5 Flash' },
  'gpt-6.3-astra': { tokensPerFrame: 1024, inputUsdPer1M: 2.50, label: 'GPT-6.3 Astra (under 272K tier)' },
  'kimi-k2.7': { tokensPerFrame: 1120, inputUsdPer1M: 0.60, label: 'Moonshot Kimi K2.7' },
  'gpt-4o': { tokensPerFrame: 765, inputUsdPer1M: 2.50, label: 'OpenAI GPT-4o' },
  'claude-sonnet': { tokensPerFrame: 1280, inputUsdPer1M: 3.00, label: 'Claude Sonnet' },
};

const CONTENT_TRANSITION_RATES = {
  tutorial: 0.045,    // ~2.7 UI/slide transitions per minute
  podcast: 0.025,     // ~1.5 camera/topic shifts per minute
  lecture: 0.030,     // ~1.8 slide flips per minute
  screencast: 0.055,  // ~3.3 app/UI steps per minute
  vlog: 0.085,        // ~5.1 scene cuts per minute
};

/**
 * Extract 12x20 patch-level 6-dim latent descriptors from a 160x90 RGB24 frame buffer.
 * Pure JS, zero allocations beyond one Float32Array(1440) -> ~0.35ms/frame in V8.
 */
export function extractPatchDescriptors(rgb, w = FRAME_W, h = FRAME_H) {
  const out = new Float32Array(NUM_PATCHES * PATCH_DIM);
  const pw = w / GRID_W;
  const ph = h / GRID_H;

  for (let gy = 0; gy < GRID_H; gy++) {
    const y0 = Math.floor(gy * ph);
    const y1 = Math.min(h, Math.floor((gy + 1) * ph));
    for (let gx = 0; gx < GRID_W; gx++) {
      const x0 = Math.floor(gx * pw);
      const x1 = Math.min(w, Math.floor((gx + 1) * pw));
      let sumR = 0;
      let sumG = 0;
      let sumB = 0;
      let sumL = 0;
      let sumL2 = 0;
      let edgeH = 0;
      let edgeV = 0;
      let count = 0;

      for (let y = y0; y < y1; y++) {
        const rowOff = y * w * 3;
        for (let x = x0; x < x1; x++) {
          const i = rowOff + x * 3;
          const r = rgb[i] / 255;
          const g = rgb[i + 1] / 255;
          const b = rgb[i + 2] / 255;
          const l = 0.299 * r + 0.587 * g + 0.114 * b;
          sumR += r;
          sumG += g;
          sumB += b;
          sumL += l;
          sumL2 += l * l;
          if (x > x0) {
            const pl = (0.299 * rgb[i - 3] + 0.587 * rgb[i - 2] + 0.114 * rgb[i - 1]) / 255;
            edgeH += Math.abs(l - pl);
          }
          if (y > y0) {
            const ui = i - w * 3;
            const ul = (0.299 * rgb[ui] + 0.587 * rgb[ui + 1] + 0.114 * rgb[ui + 2]) / 255;
            edgeV += Math.abs(l - ul);
          }
          count++;
        }
      }

      const inv = count > 0 ? 1 / count : 0;
      const meanL = sumL * inv;
      const variance = Math.max(0, sumL2 * inv - meanL * meanL);
      const base = (gy * GRID_W + gx) * PATCH_DIM;
      out[base] = sumR * inv;
      out[base + 1] = sumG * inv;
      out[base + 2] = sumB * inv;
      out[base + 3] = Math.sqrt(variance);
      out[base + 4] = edgeH * inv;
      out[base + 5] = edgeV * inv;
    }
  }
  return out;
}

/**
 * Online JEPA-inspired Latent Surprise & Nuisance-Suppression Video Router.
 *
 * Patches that change repeatedly on nearly every tick (clocks, live audio VU meters,
 * scrolling tickers, talking-head lip jitter) accumulate high `nuisanceEma[p]` and are
 * automatically down-weighted so they do not wake the VLM. Sudden semantic jumps across
 * previously stable regions (slide flips, UI navigation, B-roll cuts, modal popups)
 * produce high weighted latent surprise and emit a keyframe + tight ROI bounding box.
 */
export class JepaVideoRouter {
  constructor(opts = {}) {
    this.sensitivity = opts.sensitivity ?? 'balanced'; // 'strict' | 'balanced' | 'sensitive'
    this.minGapSec = opts.minGapSec ?? 1.5;
    this.maxKeyframes = opts.maxKeyframes ?? 60;
    this.nuisanceEma = new Float32Array(NUM_PATCHES);
    this.nuisanceFreq = new Float32Array(NUM_PATCHES);
    this.prevDesc = null;
    this.frameCount = 0;
    this.lastKeyframeTime = -Infinity;
    this.surpriseHistory = [];
    this.keyframes = [];
    this.naiveDiffTriggers = 0;
  }

  _thresholds() {
    if (this.sensitivity === 'strict') return { scoreMin: 0.042, zMin: 2.8, patchMin: 0.065 };
    if (this.sensitivity === 'sensitive') return { scoreMin: 0.020, zMin: 1.8, patchMin: 0.040 };
    return { scoreMin: 0.028, zMin: 2.2, patchMin: 0.050 };
  }

  /**
   * Process one RGB24 frame at timestamp `tSec`.
   */
  observeFrame(rgb, tSec, w = FRAME_W, h = FRAME_H) {
    const t0 = performance.now();
    const desc = extractPatchDescriptors(rgb, w, h);
    this.frameCount++;

    // Frame 0 is always the opening establishing keyframe
    if (this.prevDesc === null) {
      this.prevDesc = desc;
      this.lastKeyframeTime = tSec;
      const kf = {
        index: 0,
        timestampSec: round3(tSec),
        timecode: formatTimecode(tSec),
        surpriseScore: 1.0,
        zScore: 0,
        eventType: 'opening_frame',
        changedPatches: NUM_PATCHES,
        roiNorm: [0, 0, 1, 1],
      };
      this.keyframes.push(kf);
      return { isKeyframe: true, keyframe: kf, routerMs: round3(performance.now() - t0), rawDiff: 0 };
    }

    const patchDeltas = new Float32Array(NUM_PATCHES);
    let rawMean = 0;
    let weightedSum = 0;
    let weightTotal = 0;
    let topPatchDelta = 0;
    const { scoreMin, zMin, patchMin } = this._thresholds();

    // Active changed patches (post nuisance suppression) for ROI bounding box
    let minGx = GRID_W;
    let maxGx = -1;
    let minGy = GRID_H;
    let maxGy = -1;
    let activeChangedPatches = 0;

    for (let p = 0; p < NUM_PATCHES; p++) {
      const base = p * PATCH_DIM;
      let d = 0;
      for (let k = 0; k < PATCH_DIM; k++) {
        d += Math.abs(desc[base + k] - this.prevDesc[base + k]);
      }
      d /= PATCH_DIM;
      patchDeltas[p] = d;
      rawMean += d;

      // Recurring-motion nuisance weight: patches that change frequently get heavily suppressed
      // during normal ticks, while stable regions keep weight ~1.0.
      const isChronic = this.frameCount >= 3 && this.nuisanceFreq[p] > 0.35;
      const weight = isChronic
        ? 1 / (1 + 22 * this.nuisanceFreq[p] + 18 * this.nuisanceEma[p])
        : 1 / (1 + 4 * this.nuisanceEma[p]);

      const wd = d * weight;
      weightedSum += wd;
      weightTotal += weight;
      if (wd > topPatchDelta) topPatchDelta = wd;

      if (wd >= patchMin) {
        activeChangedPatches++;
        const gy = Math.floor(p / GRID_W);
        const gx = p % GRID_W;
        if (gx < minGx) minGx = gx;
        if (gx > maxGx) maxGx = gx;
        if (gy < minGy) minGy = gy;
        if (gy > maxGy) maxGy = gy;
      }
    }

    rawMean /= NUM_PATCHES;
    if (rawMean > 0.008) this.naiveDiffTriggers++;

    // Combine global weighted change + localized semantic burst (for popups / UI panels)
    const globalWeighted = weightTotal > 0 ? weightedSum / weightTotal : 0;
    const localBurst = activeChangedPatches >= 3 ? (activeChangedPatches / NUM_PATCHES) * topPatchDelta * 4.5 : 0;
    const surprise = globalWeighted + localBurst;

    // Adaptive z-score against rolling baseline of non-keyframe ticks
    const hist = this.surpriseHistory;
    let zScore = 0;
    if (hist.length >= 3) {
      let mean = 0;
      for (const v of hist) mean += v;
      mean /= hist.length;
      let varSum = 0;
      for (const v of hist) varSum += (v - mean) * (v - mean);
      const std = Math.sqrt(varSum / hist.length) + 0.004;
      zScore = (surprise - mean) / std;
    } else {
      zScore = surprise >= scoreMin * 1.6 ? zMin + 1 : 0;
    }

    const gapOk = tSec - this.lastKeyframeTime >= this.minGapSec;
    const triggered =
      gapOk &&
      this.keyframes.length < this.maxKeyframes &&
      ((surprise >= scoreMin && zScore >= zMin) || activeChangedPatches >= 18);

    // Update nuisance trackers ONLY on non-transition frames (or softly on transitions)
    // so genuine slide cuts don't poison the background nuisance map.
    const alpha = triggered ? 0.03 : (this.frameCount <= 4 ? 0.5 : 0.25);
    for (let p = 0; p < NUM_PATCHES; p++) {
      const d = patchDeltas[p];
      this.nuisanceEma[p] = (1 - alpha) * this.nuisanceEma[p] + alpha * d;
      const moved = d > 0.025 ? 1 : 0;
      this.nuisanceFreq[p] = (1 - alpha) * this.nuisanceFreq[p] + alpha * moved;
    }

    if (!triggered) {
      hist.push(surprise);
      if (hist.length > 30) hist.shift();
    }

    this.prevDesc = desc;

    if (!triggered) {
      return {
        isKeyframe: false,
        keyframe: null,
        routerMs: round3(performance.now() - t0),
        rawDiff: round4(rawMean),
        surpriseScore: round4(surprise),
      };
    }

    this.lastKeyframeTime = tSec;
    const coverage = activeChangedPatches / NUM_PATCHES;
    const eventType =
      coverage >= 0.45
        ? 'scene_cut'
        : coverage >= 0.14
          ? 'slide_or_ui_change'
          : 'popup_or_overlay';

    const roiNorm =
      maxGx >= minGx && maxGy >= minGy
        ? [
            round3(Math.max(0, (minGx - 0.5) / GRID_W)),
            round3(Math.max(0, (minGy - 0.5) / GRID_H)),
            round3(Math.min(1, (maxGx - minGx + 2) / GRID_W)),
            round3(Math.min(1, (maxGy - minGy + 2) / GRID_H)),
          ]
        : [0, 0, 1, 1];

    const kf = {
      index: this.frameCount - 1,
      timestampSec: round3(tSec),
      timecode: formatTimecode(tSec),
      surpriseScore: round4(surprise),
      zScore: round2(zScore),
      eventType,
      changedPatches: activeChangedPatches,
      roiNorm,
    };
    this.keyframes.push(kf);
    return { isKeyframe: true, keyframe: kf, routerMs: round3(performance.now() - t0), rawDiff: round4(rawMean) };
  }
}

/**
 * Deterministic synthetic video stream for zero-dependency benchmarks & CI verification.
 * Simulates a 60s tutorial/screencast with:
 * - Chronic background nuisance: blinking corner clock + live audio VU meter bars + subtle avatar pulse
 * - 5 ground-truth semantic transitions: slide flip, UI tab switch, unexpected modal popup, B-roll cut, final summary slide
 */
export function benchmarkJepaSyntheticVideo(opts = {}) {
  const durationSec = Math.max(20, Math.min(300, Number(opts.durationSec ?? 60)));
  const sampleFps = Math.max(0.5, Math.min(4, Number(opts.sampleFps ?? 1)));
  const totalFrames = Math.floor(durationSec * sampleFps);
  const router = new JepaVideoRouter({
    sensitivity: opts.sensitivity ?? 'balanced',
    minGapSec: opts.minGapSec ?? 1.5,
  });

  // Ground-truth semantic events spread across the timeline
  const gtFrames = [
    Math.floor(totalFrames * 0.18), // Slide 2
    Math.floor(totalFrames * 0.38), // UI panel switch
    Math.floor(totalFrames * 0.55), // Unexpected modal popup
    Math.floor(totalFrames * 0.73), // B-roll scene cut
    Math.floor(totalFrames * 0.88), // Summary screen
  ];
  const gtSet = new Set(gtFrames);

  let stage = 0;
  let popupOn = false;
  let routerTotalMs = 0;
  let caughtGt = 0;
  let nuisanceFp = 0;
  let naiveNuisanceFp = 0;

  const rgb = new Uint8Array(FRAME_W * FRAME_H * 3);

  for (let f = 0; f < totalFrames; f++) {
    if (f === gtFrames[0]) stage = 1;
    else if (f === gtFrames[1]) stage = 2;
    else if (f === gtFrames[2]) popupOn = true;
    else if (f === gtFrames[3]) {
      popupOn = false;
      stage = 3;
    } else if (f === gtFrames[4]) stage = 4;

    renderSyntheticFrame(rgb, f, stage, popupOn);
    const tSec = f / sampleFps;
    const res = router.observeFrame(rgb, tSec);
    routerTotalMs += res.routerMs;

    if (f > 0) {
      if (gtSet.has(f)) {
        if (res.isKeyframe) caughtGt++;
      } else {
        if (res.isKeyframe) nuisanceFp++;
        if (res.rawDiff > 0.008) naiveNuisanceFp++;
      }
    }
  }

  const totalNuisance = Math.max(1, totalFrames - 1 - gtFrames.length);
  const tokenSavingsPct = round2((1 - router.keyframes.length / Math.max(1, totalFrames)) * 100);
  return {
    durationSec,
    sampleFps,
    totalFramesAnalyzed: totalFrames,
    keyframesSelected: router.keyframes.length,
    tokenReductionPct: tokenSavingsPct,
    groundTruthTransitions: gtFrames.length,
    transitionRecall: `${caughtGt}/${gtFrames.length} (${round2((caughtGt / gtFrames.length) * 100)}%)`,
    jepaNuisanceFalsePositives: `${nuisanceFp}/${totalNuisance} (${round2((nuisanceFp / totalNuisance) * 100)}%)`,
    naivePixelDiffFalsePositives: `${naiveNuisanceFp}/${totalNuisance} (${round2((naiveNuisanceFp / totalNuisance) * 100)}%)`,
    avgRouterMsPerFrame: round3(routerTotalMs / Math.max(1, totalFrames)),
    keyframes: router.keyframes,
  };
}

function fillRect(rgb, x0, y0, w, h, r, g, b) {
  const xEnd = Math.min(FRAME_W, x0 + w);
  const yEnd = Math.min(FRAME_H, y0 + h);
  for (let y = Math.max(0, y0); y < yEnd; y++) {
    let off = (y * FRAME_W + Math.max(0, x0)) * 3;
    for (let x = Math.max(0, x0); x < xEnd; x++) {
      rgb[off++] = r;
      rgb[off++] = g;
      rgb[off++] = b;
    }
  }
}

function renderSyntheticFrame(rgb, tick, stage, popupOn) {
  // Base background per scene/slide stage
  const palettes = [
    [24, 28, 38],
    [238, 242, 248],
    [32, 48, 42],
    [72, 36, 44],
    [245, 240, 228],
  ];
  const [br, bg, bb] = palettes[stage % palettes.length];
  fillRect(rgb, 0, 0, FRAME_W, FRAME_H, br, bg, bb);

  // Content blocks depending on stage
  if (stage === 0) {
    fillRect(rgb, 12, 16, 95, 52, 48, 60, 88);
    fillRect(rgb, 20, 26, 70, 8, 220, 230, 250);
  } else if (stage === 1) {
    fillRect(rgb, 10, 14, 105, 16, 30, 90, 200);
    fillRect(rgb, 10, 36, 48, 38, 205, 215, 230);
    fillRect(rgb, 64, 36, 50, 38, 190, 220, 200);
  } else if (stage === 2) {
    fillRect(rgb, 8, 12, 36, 68, 20, 30, 28);
    fillRect(rgb, 50, 14, 72, 62, 54, 82, 72);
    fillRect(rgb, 58, 24, 52, 12, 240, 195, 70);
  } else if (stage === 3) {
    fillRect(rgb, 0, 0, FRAME_W, 45, 110, 58, 68);
    fillRect(rgb, 16, 52, 96, 26, 230, 165, 90);
  } else {
    fillRect(rgb, 16, 18, 96, 14, 28, 28, 34);
    fillRect(rgb, 16, 40, 96, 32, 45, 125, 95);
  }

  // Chronic nuisance #1: blinking top-right timecode / status badge (changes every tick)
  const blink = tick % 2 === 0 ? 245 : 30;
  fillRect(rgb, 134, 4, 22, 14, blink, 255 - blink, (tick * 53) % 255);

  // Chronic nuisance #2: live audio VU meter on bottom-right (oscillates every tick)
  const vuH = 6 + ((tick * 11) % 24);
  fillRect(rgb, 136, 56, 20, 28, 18, 20, 24);
  fillRect(rgb, 139, 84 - vuH, 14, vuH, 40, 230, 110);

  // Unexpected modal popup in center-left (novel region!)
  if (popupOn) {
    fillRect(rgb, 36, 20, 74, 44, 250, 250, 252);
    fillRect(rgb, 36, 20, 74, 10, 220, 55, 55);
    fillRect(rgb, 50, 48, 46, 10, 40, 130, 245);
  }
}

/**
 * Resolve Python interpreter capable of running python/vjepa_worker.py (torch + transformers).
 */
export function resolveVjepaPython(explicitPython) {
  const candidates = [
    explicitPython,
    process.env.JEPA_PYTHON,
    path.join(REPO_ROOT, '.venv-jepa', 'bin', 'python'),
    path.join(REPO_ROOT, '.venv-jepa', 'Scripts', 'python.exe'),
    'python3',
  ].filter(Boolean);

  for (const py of candidates) {
    if (py.includes(path.sep) && !fs.existsSync(py)) continue;
    const probe = spawnSync(py, ['-c', 'import torch, transformers, numpy'], { encoding: 'utf8', timeout: 8000 });
    if (!probe.error && probe.status === 0) return py;
  }
  return null;
}

/**
 * Run real Meta V-JEPA 2 (facebook/vjepa2-vitl-fpc64-256) via python/vjepa_worker.py.
 */
export async function runRealVjepa2Worker(opts = {}) {
  const py = resolveVjepaPython(opts.pythonBin);
  if (!py) {
    throw new Error(
      'Real V-JEPA 2 engine requires Python with torch + transformers. Create .venv-jepa (uv venv --python 3.11 .venv-jepa && uv pip install torch torchvision transformers timm einops numpy pillow) or pass engine="fast-patch" for zero-dependency CPU mode.'
    );
  }
  if (!fs.existsSync(VJEPA_WORKER_PATH)) {
    throw new Error(`V-JEPA worker script missing: ${VJEPA_WORKER_PATH}`);
  }
  const absVideo = path.resolve(opts.videoPath);
  const args = [
    VJEPA_WORKER_PATH,
    '--video', absVideo,
    '--fps', String(opts.sampleFps ?? 1.0),
    '--sensitivity', String(opts.sensitivity ?? 'balanced'),
    '--min-gap', String(opts.minGapSec ?? 1.5),
    '--max-keyframes', String(opts.maxKeyframes ?? 60),
    '--dead-air-min', String(opts.deadAirMinSec ?? 6.0),
    '--device', String(opts.device ?? 'auto'),
  ];
  if (opts.model) args.push('--model', String(opts.model));
  if (opts.usePredictor || opts.engine === 'vjepa2-predictor') args.push('--use-predictor');
  if (opts.localOnly) args.push('--local-only');
  if (opts.outDir) args.push('--out-dir', path.resolve(opts.outDir));

  return await new Promise((resolve, reject) => {
    const proc = spawn(py, args, { stdio: ['ignore', 'pipe', 'pipe'] });
    let stdout = '';
    let stderr = '';
    proc.stdout.on('data', (c) => { stdout += c.toString('utf8'); });
    proc.stderr.on('data', (c) => { stderr += c.toString('utf8'); });
    proc.on('error', reject);
    proc.on('close', (code) => {
      if (code !== 0) {
        return reject(new Error(`vjepa_worker exited ${code}: ${stderr.trim() || stdout.trim()}`));
      }
      try {
        resolve(JSON.parse(stdout));
      } catch (err) {
        reject(new Error(`Failed to parse vjepa_worker JSON: ${err.message}\nRaw: ${stdout.slice(0, 400)}`));
      }
    });
  });
}

async function runVjepa21ShortsWorker(mode, opts = {}) {
  const { videoPath } = opts;
  if (!videoPath || typeof videoPath !== 'string') {
    throw new Error('videoPath is required');
  }
  const absVideo = path.resolve(videoPath);
  if (!fs.existsSync(absVideo)) {
    throw new Error(`Video file not found: ${absVideo}`);
  }
  const py = resolveVjepaPython(opts.pythonBin);
  if (!py) {
    throw new Error(
      'V-JEPA 2.1 (80M) tools require Python with torch + transformers + pillow. Create .venv-jepa: uv venv --python 3.11 .venv-jepa && uv pip install --python .venv-jepa/bin/python torch torchvision transformers timm einops numpy pillow safetensors huggingface_hub'
    );
  }
  if (!fs.existsSync(VJEPA21_SHORTS_PATH)) {
    throw new Error(`V-JEPA 2.1 shorts worker missing: ${VJEPA21_SHORTS_PATH}`);
  }
  const args = [
    VJEPA21_SHORTS_PATH,
    '--mode', mode,
    '--video', absVideo,
    '--fps', String(opts.sampleFps ?? 2.0),
    '--device', String(opts.device ?? 'auto'),
  ];
  if (opts.model) args.push('--model', String(opts.model));
  if (opts.clipSec) args.push('--clip-sec', String(opts.clipSec));
  if (opts.topK) args.push('--top-k', String(opts.topK));
  if (opts.whisper) args.push('--whisper');
  if (opts.whisperModel) args.push('--whisper-model', String(opts.whisperModel));
  if (opts.language) args.push('--language', String(opts.language));
  if (opts.burnCaptions) args.push('--burn-captions');
  if (opts.normalizeAudio === false) args.push('--no-normalize-audio');
  if (opts.targetLufs !== undefined && opts.targetLufs !== null) args.push('--lufs', String(opts.targetLufs));
  if (opts.hd) args.push('--hd');
  if (opts.outWidth) args.push('--out-width', String(opts.outWidth));
  if (opts.outHeight) args.push('--out-height', String(opts.outHeight));
  if (opts.llmBaseUrl) args.push('--llm-base-url', String(opts.llmBaseUrl));
  if (opts.llmModel) args.push('--llm-model', String(opts.llmModel));
  if (opts.llmApiKeyEnv) args.push('--llm-api-key-env', String(opts.llmApiKeyEnv));
  if (opts.llmWeight !== undefined && opts.llmWeight !== null) args.push('--llm-weight', String(opts.llmWeight));
  if (opts.llmTimeoutSec !== undefined && opts.llmTimeoutSec !== null) args.push('--llm-timeout', String(opts.llmTimeoutSec));
  if (opts.outMp4) args.push('--out-mp4', path.resolve(opts.outMp4));
  if (opts.outStoryboard) args.push('--out-storyboard', path.resolve(opts.outStoryboard));
  if (opts.localOnly) args.push('--local-only');

  return await new Promise((resolve, reject) => {
    const proc = spawn(py, args, { stdio: ['ignore', 'pipe', 'pipe'] });
    let stdout = '';
    let stderr = '';
    proc.stdout.on('data', (c) => { stdout += c.toString('utf8'); });
    proc.stderr.on('data', (c) => { stderr += c.toString('utf8'); });
    proc.on('error', reject);
    proc.on('close', (code) => {
      if (code !== 0) {
        return reject(new Error(`vjepa21_shorts_engine exited ${code}: ${stderr.trim() || stdout.trim()}`));
      }
      try {
        resolve(JSON.parse(stdout));
      } catch (err) {
        reject(new Error(`Failed to parse vjepa21_shorts_engine JSON: ${err.message}\nRaw: ${stdout.slice(0, 400)}`));
      }
    });
  });
}

/**
 * Zero-training Interaction-Aware 16:9 -> 9:16 Auto-Reframing powered by
 * Meta V-JEPA 2.1 ViT-B 80M (384px, 24x24 dense patches, ~212 MB MPS VRAM).
 */
export async function reframeVideo916Vjepa21(opts = {}) {
  return await runVjepa21ShortsWorker('reframe', opts);
}

/**
 * Multimodal Audiovisual Shorts Highlight Scorer fusing V-JEPA 2.1 dense
 * visual tracks (Hook, Pacing, Dead-Air, 9:16 Clarity) with FFmpeg 16kHz PCM audio RMS.
 */
export async function scoreShortsHighlightsJepa(opts = {}) {
  return await runVjepa21ShortsWorker('highlights', opts);
}

/**
 * Pure-Node (zero npm deps) EBU R128 loudness meter via local FFmpeg.
 */
export function measureAudioLoudness(videoPath) {
  if (!videoPath || typeof videoPath !== 'string') {
    throw new Error('videoPath is required');
  }
  const absVideo = path.resolve(videoPath);
  if (!fs.existsSync(absVideo)) {
    throw new Error(`Video file not found: ${absVideo}`);
  }
  const proc = spawnSync(
    'ffmpeg',
    ['-hide_banner', '-i', absVideo, '-af', 'ebur128=peak=true', '-f', 'null', '-'],
    { encoding: 'utf8' }
  );
  if (proc.error) {
    throw new Error(`ffmpeg failed: ${proc.error.message}`);
  }
  const stderr = proc.stderr || '';
  const iMatches = [...stderr.matchAll(/^\s*I:\s*(-?[0-9]+(?:\.[0-9]+)?)\s*LUFS/gm)];
  const tpMatches = [...stderr.matchAll(/^\s*Peak:\s*(-?[0-9]+(?:\.[0-9]+)?)\s*dBFS/gm)];
  return {
    videoPath: absVideo,
    integratedLufs: iMatches.length ? Number(iMatches[iMatches.length - 1][1]) : null,
    truePeakDbfs: tpMatches.length ? Number(tpMatches[tpMatches.length - 1][1]) : null,
  };
}

/**
 * Pure-Node (zero npm deps) optional OpenAI-compatible / Ollama LLM highlight reranker.
 * Fails gracefully back to original heuristic ordering if the endpoint errors or returns invalid JSON.
 */
export async function rerankHighlightsWithLlm(highlights, opts = {}) {
  if (!Array.isArray(highlights) || highlights.length === 0) {
    return { highlights: [], llmRerank: { enabled: true, applied: false, reason: 'No candidates provided' } };
  }
  const baseUrl = String(opts.llmBaseUrl || opts.baseUrl || '').trim().replace(/\/+$/, '');
  const model = String(opts.llmModel || opts.model || '').trim();
  const weight = Math.max(0, Math.min(1, Number(opts.llmWeight ?? opts.weight ?? 0.65)));
  const timeoutMs = Math.max(1000, Number(opts.llmTimeoutSec ?? opts.timeoutSec ?? 30) * 1000);
  const apiKeyEnv = String(opts.llmApiKeyEnv || 'LLM_API_KEY').trim();
  const apiKey = String(opts.apiKey ?? (apiKeyEnv ? process.env[apiKeyEnv] || '' : '')).trim();

  if (!baseUrl || !model) {
    return {
      highlights,
      llmRerank: { enabled: false, applied: false, reason: 'llmBaseUrl and llmModel are required' },
    };
  }

  const endpoint = baseUrl.endsWith('/chat/completions') ? baseUrl : `${baseUrl}/chat/completions`;
  const compact = highlights.map((c, index) => ({
    index,
    timeRange: c.timeRange || '',
    durationSec: c.durationSec ?? null,
    heuristicScore: Number(c.totalScore ?? 0),
    opening3sHookText: c.opening3sHookText || '',
    transcript: String(c.transcript || '').slice(0, 900),
  }));

  const headers = {
    'content-type': 'application/json',
    'user-agent': 'jepa-video-keyframe-mcp/0.4.0',
  };
  if (apiKey) headers.authorization = `Bearer ${apiKey}`;

  const started = Date.now();
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const resp = await fetch(endpoint, {
      method: 'POST',
      headers,
      signal: controller.signal,
      body: JSON.stringify({
        model,
        temperature: 0.2,
        messages: [
          {
            role: 'system',
            content:
              'You are an expert short-form video editor evaluating candidate clips for Shorts/TikTok/Reels. ' +
              'Score each clip 0-100 on standalone punchline, narrative payoff, and 3-second verbal hook. ' +
              'Return STRICT JSON ONLY: {"rankings":[{"index":0,"score":0-100,"hookTitle":"<=55 chars","reason":"1 sentence"}]}.',
          },
          { role: 'user', content: JSON.stringify({ candidates: compact }) },
        ],
      }),
    });
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status}`);
    }
    const body = await resp.json();
    let raw = String(body?.choices?.[0]?.message?.content || '').trim();
    const fence = raw.match(/```(?:json)?\s*(\{[\s\S]*?\})\s*```/i);
    if (fence) raw = fence[1].trim();
    else {
      const s = raw.indexOf('{');
      const e = raw.lastIndexOf('}');
      if (s !== -1 && e > s) raw = raw.slice(s, e + 1);
    }
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed?.rankings) || parsed.rankings.length === 0) {
      throw new Error('Missing rankings array');
    }
    const byIdx = new Map();
    for (const row of parsed.rankings) {
      const idx = Number(row?.index);
      const sc = Number(row?.score);
      if (Number.isInteger(idx) && idx >= 0 && idx < highlights.length && Number.isFinite(sc)) {
        byIdx.set(idx, {
          score: round2(Math.max(0, Math.min(100, sc))),
          hookTitle: String(row?.hookTitle || '').trim().slice(0, 80),
          reason: String(row?.reason || '').trim().slice(0, 240),
        });
      }
    }
    if (byIdx.size === 0) throw new Error('No valid indices in rankings');

    const reranked = highlights.map((cand, idx) => {
      const origScore = Number(cand.totalScore ?? 0);
      const item = {
        ...cand,
        originalHeuristicRank: cand.rank ?? idx + 1,
        heuristicScore: origScore,
      };
      if (byIdx.has(idx)) {
        const info = byIdx.get(idx);
        item.llmScore = info.score;
        item.totalScore = Math.round(((1 - weight) * origScore + weight * info.score) * 10) / 10;
        item.scoringMode = `${cand.scoringMode || 'heuristic'} + LLM Rerank (${model})`;
        if (info.hookTitle) item.suggestedHookTitle = info.hookTitle;
        if (info.reason) item.llmReason = info.reason;
      }
      return item;
    });
    reranked.sort((a, b) => b.totalScore - a.totalScore);
    reranked.forEach((item, i) => {
      item.rank = i + 1;
    });
    return {
      highlights: reranked,
      llmRerank: {
        enabled: true,
        applied: true,
        model,
        baseUrl,
        weight,
        candidatesEvaluated: highlights.length,
        scoredCount: byIdx.size,
        elapsedSec: round2((Date.now() - started) / 1000),
      },
    };
  } catch (err) {
    return {
      highlights,
      llmRerank: {
        enabled: true,
        applied: false,
        model,
        baseUrl,
        weight,
        elapsedSec: round2((Date.now() - started) / 1000),
        error: String(err?.message || err).slice(0, 220),
      },
    };
  } finally {
    clearTimeout(timer);
  }
}

/**
 * Stream a real local video file through either:
 * - engine="fast-patch" (default zero-dependency CPU 12x20 Patch-EMA UI/screencast gate, ~0.2ms/frame)
 * - engine="vjepa2" (real Meta V-JEPA 2 ViT-L 326M 3D-RoPE overlapping window encoder)
 * - engine="vjepa2-predictor" (real Meta V-JEPA 2 + masked latent predictor surprise for smooth dissolves)
 * - engine="auto" (uses real V-JEPA 2 when .venv-jepa / torch+transformers is available, else falls back cleanly to fast-patch)
 */
export async function extractVideoKeyframesJepa(opts = {}) {
  const { videoPath } = opts;
  if (!videoPath || typeof videoPath !== 'string') {
    throw new Error('videoPath is required');
  }
  const absVideo = path.resolve(videoPath);
  if (!fs.existsSync(absVideo)) {
    throw new Error(`Video file not found: ${absVideo}`);
  }

  const requestedEngine = opts.engine || 'fast-patch';
  if (requestedEngine === 'vjepa2' || requestedEngine === 'vjepa2-predictor') {
    return await runRealVjepa2Worker({ ...opts, videoPath: absVideo, engine: requestedEngine });
  }
  if (requestedEngine === 'auto' && resolveVjepaPython(opts.pythonBin)) {
    return await runRealVjepa2Worker({ ...opts, videoPath: absVideo, engine: 'vjepa2' });
  }

  const ffmpegBin = opts.ffmpegBin || 'ffmpeg';
  const check = spawnSync(ffmpegBin, ['-version'], { encoding: 'utf8' });
  if (check.error || check.status !== 0) {
    throw new Error('ffmpeg not found on PATH. Install FFmpeg (brew install ffmpeg / apt install ffmpeg) to scan real video files.');
  }

  const sampleFps = Math.max(0.25, Math.min(5, Number(opts.sampleFps ?? 1.0)));
  const router = new JepaVideoRouter({
    sensitivity: opts.sensitivity ?? 'balanced',
    minGapSec: Number(opts.minGapSec ?? 1.5),
    maxKeyframes: Number(opts.maxKeyframes ?? 60),
  });

  const frameBytes = FRAME_W * FRAME_H * 3;
  let routerTotalMs = 0;

  await new Promise((resolve, reject) => {
    const args = [
      '-v', 'error',
      '-i', absVideo,
      '-vf', `fps=${sampleFps},scale=${FRAME_W}:${FRAME_H}`,
      '-f', 'rawvideo',
      '-pix_fmt', 'rgb24',
      '-',
    ];
    const proc = spawn(ffmpegBin, args, { stdio: ['ignore', 'pipe', 'pipe'] });
    let stderr = '';
    let carry = Buffer.alloc(0);

    proc.stderr.on('data', (chunk) => {
      stderr += chunk.toString('utf8');
    });

    proc.stdout.on('data', (chunk) => {
      const buf = carry.length ? Buffer.concat([carry, chunk]) : chunk;
      let offset = 0;
      while (offset + frameBytes <= buf.length) {
        const frameSlice = buf.subarray(offset, offset + frameBytes);
        const tSec = router.frameCount / sampleFps;
        const res = router.observeFrame(frameSlice, tSec);
        routerTotalMs += res.routerMs;
        offset += frameBytes;
      }
      carry = offset < buf.length ? Buffer.from(buf.subarray(offset)) : Buffer.alloc(0);
    });

    proc.on('error', reject);
    proc.on('close', (code) => {
      if (code !== 0) return reject(new Error(`ffmpeg exited ${code}: ${stderr.trim()}`));
      resolve();
    });
  });

  const savedImages = [];
  if (opts.outDir && router.keyframes.length > 0) {
    const absOut = path.resolve(opts.outDir);
    fs.mkdirSync(absOut, { recursive: true });
    for (let i = 0; i < router.keyframes.length; i++) {
      const kf = router.keyframes[i];
      const outPath = path.join(absOut, `kf_${String(i + 1).padStart(3, '0')}_${kf.timestampSec.toFixed(2)}s.jpg`);
      const r = spawnSync(
        ffmpegBin,
        ['-v', 'error', '-y', '-ss', String(kf.timestampSec), '-i', absVideo, '-frames:v', '1', '-q:v', '4', outPath],
        { encoding: 'utf8' }
      );
      if (r.status === 0 && fs.existsSync(outPath)) {
        savedImages.push(outPath);
        kf.imagePath = outPath;
      }
    }
  }

  const totalFrames = router.frameCount;
  const durationSec = round2(totalFrames / sampleFps);
  const reductionPct = totalFrames > 0 ? round2((1 - router.keyframes.length / totalFrames) * 100) : 0;

  return {
    engine: 'fast-patch',
    videoPath: absVideo,
    durationSec,
    sampleFps,
    totalFramesScanned: totalFrames,
    keyframesSelected: router.keyframes.length,
    tokenReductionPct: reductionPct,
    avgRouterMsPerFrame: round3(routerTotalMs / Math.max(1, totalFrames)),
    naiveDiffTriggers: router.naiveDiffTriggers,
    savedImagesCount: savedImages.length,
    keyframes: router.keyframes,
  };
}

/**
 * Analyze visual pacing and detect "Visual Dead-Air" segments (long static spans
 * where Shorts/YouTube viewers drop off and editors should insert B-roll or jump cuts).
 */
export async function analyzeVisualPacing(opts = {}) {
  const deadAirMinSec = Math.max(2, Number(opts.deadAirMinSec ?? 6.0));
  const res = await extractVideoKeyframesJepa({ ...opts, deadAirMinSec });
  if (Array.isArray(res.visualDeadAir)) {
    return {
      engine: res.engine,
      videoPath: res.videoPath,
      durationSec: res.durationSec,
      keyframesSelected: res.keyframesSelected,
      pacingSummary: res.pacingSummary,
      visualDeadAir: res.visualDeadAir,
      keyframes: res.keyframes,
    };
  }
  // Derive visual dead-air spans from gaps between fast-patch keyframes
  const kfs = res.keyframes || [];
  const deadAir = [];
  for (let i = 0; i < kfs.length; i++) {
    const startSec = kfs[i].timestampSec;
    const endSec = i + 1 < kfs.length ? kfs[i + 1].timestampSec : res.durationSec;
    const dur = round2(endSec - startSec);
    if (dur >= deadAirMinSec) {
      deadAir.push({
        startSec: round2(startSec),
        endSec: round2(endSec),
        durationSec: dur,
        startTimecode: formatTimecode(startSec),
        endTimecode: formatTimecode(endSec),
        recommendation: 'Insert B-roll, punch-in zoom, or cut-away to prevent retention drop',
      });
    }
  }
  return {
    engine: res.engine,
    videoPath: res.videoPath,
    durationSec: res.durationSec,
    keyframesSelected: res.keyframesSelected,
    pacingSummary: {
      deadAirCount: deadAir.length,
      totalDeadAirSec: round2(deadAir.reduce((a, b) => a + b.durationSec, 0)),
      avgSecondsBetweenCuts: kfs.length > 0 ? round2(res.durationSec / kfs.length) : res.durationSec,
    },
    visualDeadAir: deadAir,
    keyframes: kfs,
  };
}

/**
 * Estimate VLM image tokens & USD cost savings: Uniform sampling vs JEPA Keyframe Routing.
 */
export function estimateVlmVideoBudget(opts = {}) {
  const durationSec = Math.max(10, Number(opts.durationSec ?? 1800)); // default 30 min
  const sampleFps = Math.max(0.1, Number(opts.sampleFps ?? 1.0));
  const contentType = CONTENT_TRANSITION_RATES[opts.contentType] ? opts.contentType : 'tutorial';
  const modelKey = MODEL_PRICING[opts.model] ? opts.model : 'gemini-3.5-flash';
  const pricing = MODEL_PRICING[modelKey];

  const uniformFrames = Math.ceil(durationSec * sampleFps);
  const jepaFrames = Math.max(3, Math.ceil(durationSec * CONTENT_TRANSITION_RATES[contentType]) + 1);

  const uniformTokens = uniformFrames * pricing.tokensPerFrame;
  const jepaTokens = jepaFrames * pricing.tokensPerFrame;
  const savedTokens = Math.max(0, uniformTokens - jepaTokens);
  const savingsPct = uniformTokens > 0 ? round2((savedTokens / uniformTokens) * 100) : 0;

  const uniformUsd = round4((uniformTokens / 1_000_000) * pricing.inputUsdPer1M);
  const jepaUsd = round4((jepaTokens / 1_000_000) * pricing.inputUsdPer1M);

  return {
    model: modelKey,
    modelLabel: pricing.label,
    contentType,
    durationSec,
    durationLabel: formatTimecode(durationSec),
    uniformSampling: {
      fps: sampleFps,
      frames: uniformFrames,
      imageTokens: uniformTokens,
      estimatedInputUsd: uniformUsd,
    },
    jepaKeyframeRouting: {
      estimatedKeyframes: jepaFrames,
      imageTokens: jepaTokens,
      estimatedInputUsd: jepaUsd,
    },
    savings: {
      tokensSaved: savedTokens,
      tokenReductionPct: savingsPct,
      usdSaved: round4(Math.max(0, uniformUsd - jepaUsd)),
      speedupFactor: round2(uniformFrames / Math.max(1, jepaFrames)),
    },
    companionLinks: {
      repo: 'https://github.com/rhinorescuejason-cpu/jepa-video-keyframe-mcp',
      benchmarks: 'https://shortscutai.com/compare/freefall-jepa-vs-gemini-kimi-qwen-vl-macos-benchmarks',
    },
  };
}

/**
 * Convert JEPA keyframes into CMX 3600 EDL markers + YouTube Chapters.
 */
export function exportKeyframesToEdl(opts = {}) {
  const raw = Array.isArray(opts.keyframes) ? opts.keyframes : [];
  if (raw.length === 0) {
    throw new Error('keyframes array must contain at least 1 keyframe');
  }
  const title = String(opts.title || 'JEPA_KEYFRAMES').replace(/[^A-Za-z0-9_\- ]/g, '').slice(0, 40) || 'JEPA_KEYFRAMES';
  const fps = Math.max(24, Math.min(60, Math.round(Number(opts.fps ?? 30))));

  const sorted = [...raw]
    .map((k, idx) => ({
      timestampSec: Math.max(0, Number(k.timestampSec ?? k.t ?? 0)),
      label: String(k.label || k.eventType || `Keyframe ${idx + 1}`),
      surpriseScore: k.surpriseScore ?? null,
    }))
    .sort((a, b) => a.timestampSec - b.timestampSec);

  const edlLines = [`TITLE: ${title}`, 'FCM: NON-DROP FRAME', ''];
  const chapters = [];

  for (let i = 0; i < sorted.length; i++) {
    const cur = sorted[i];
    const nextSec = i + 1 < sorted.length ? sorted[i + 1].timestampSec : cur.timestampSec + 5;
    const endSec = Math.max(cur.timestampSec + 1 / fps, nextSec);
    const tcIn = toSmpte(cur.timestampSec, fps);
    const tcOut = toSmpte(endSec, fps);
    const num = String(i + 1).padStart(3, '0');
    edlLines.push(`${num}  AX       V     C        ${tcIn} ${tcOut} ${tcIn} ${tcOut}`);
    edlLines.push(`* FROM CLIP NAME: ${cur.label}`);
    if (cur.surpriseScore !== null) {
      edlLines.push(`* JEPA SURPRISE: ${cur.surpriseScore}`);
    }
    edlLines.push('');

    chapters.push(`${formatYoutubeTime(cur.timestampSec)} ${cur.label}`);
  }

  return {
    title,
    fps,
    eventCount: sorted.length,
    cmx3600Edl: edlLines.join('\n').trim() + '\n',
    youtubeChapters: chapters.join('\n'),
  };
}

function toSmpte(sec, fps) {
  const totalFrames = Math.max(0, Math.round(sec * fps));
  const ff = totalFrames % fps;
  const totalSec = Math.floor(totalFrames / fps);
  const ss = totalSec % 60;
  const mm = Math.floor(totalSec / 60) % 60;
  const hh = Math.floor(totalSec / 3600);
  return [hh, mm, ss, ff].map((n) => String(n).padStart(2, '0')).join(':');
}

function formatTimecode(sec) {
  const s = Math.max(0, Math.floor(sec));
  const hh = Math.floor(s / 3600);
  const mm = Math.floor((s % 3600) / 60);
  const ss = s % 60;
  return hh > 0
    ? `${String(hh).padStart(2, '0')}:${String(mm).padStart(2, '0')}:${String(ss).padStart(2, '0')}`
    : `${String(mm).padStart(2, '0')}:${String(ss).padStart(2, '0')}`;
}

function formatYoutubeTime(sec) {
  const s = Math.max(0, Math.floor(sec));
  const hh = Math.floor(s / 3600);
  const mm = Math.floor((s % 3600) / 60);
  const ss = s % 60;
  return hh > 0
    ? `${hh}:${String(mm).padStart(2, '0')}:${String(ss).padStart(2, '0')}`
    : `${mm}:${String(ss).padStart(2, '0')}`;
}

function round2(n) {
  return Math.round(n * 100) / 100;
}
function round3(n) {
  return Math.round(n * 1000) / 1000;
}
function round4(n) {
  return Math.round(n * 10000) / 10000;
}
