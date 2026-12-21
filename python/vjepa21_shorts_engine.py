#!/usr/bin/env python3
"""
Unified Three-Track Short-Form Video Engine for jepa-video-keyframe-mcp v0.4.0:
  - Track 1 (Visual Cortex): Meta V-JEPA 2.1 ViT-B 80M (384px, 24x24 dense patches, ~212 MB MPS)
      -> Interaction-Aware 9:16 Auto-Reframe, Cut Snap, Visual Dead-Air, Action Energy
  - Track 2 (Audio Energy):  FFmpeg 16kHz mono PCM RMS excitement & silence detection
  - Track 3 (Speech/Text):   Local OpenAI Whisper (reusing cached ~/.cache/whisper/*.pt)
      -> Word/segment timestamps, Sentence-Boundary Snapping (never cut mid-sentence!),
         Spoken Hook & WPM Information Density scoring, 9:16 Safe-Zone .srt/.ass captions,
         and optional FFmpeg libass burn-in onto exported vertical Shorts.
  - Track 4 (Optional LLM Rerank + -14 LUFS Mastering):
      -> Optional OpenAI-compatible / Ollama / LM Studio punchline & narrative reranker (stdlib HTTP)
      -> Default -14 LUFS EBU R128 loudness normalization, +faststart, optional 1080x1920 HD preset,
         and verified output loudness metering.

Modes:
  - `reframe`:    Zero-training Interaction-Aware 16:9 -> 9:16 Auto-Reframer
  - `highlights`: 2-Track (Visual+Audio), 3-Track (+Whisper), or 4-Track (+Optional LLM Rerank) Scorer
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from transformers import AutoModel, AutoVideoProcessor


VJEPA21_MODEL = "apiantonio/vjepa2.1-vit-base-384"
GRID_SIZE = 24  # 384 / 16 = 24 -> 576 dense spatial patches
IMG_SIZE = 384

DEAD_INTRO_PATTERNS = [
    r"\bhey guys\b",
    r"\bhello everyone\b",
    r"\bhi everyone\b",
    r"\bwelcome back\b",
    r"\bin today'?s video\b",
    r"\bwhat'?s up guys\b",
    r"大家好",
    r"欢迎回到",
]

HOOK_TRIGGER_PATTERNS = [
    r"\b(why|how|secret|mistake|never|stop|actually|truth|trick|hack|fastest|worst|best|free)\b",
    r"[\?!]",
    r"(\$[0-9]+|[0-9]+%|[0-9]+x)",
    r"(为什么|秘诀|千万别|真相|其实|核心|坑|避坑|免费|省下)",
]


def pick_device(requested: str = "auto") -> tuple[str, torch.dtype]:
    if requested != "auto":
        return requested, (torch.float16 if requested in ("mps", "cuda") else torch.float32)
    if torch.backends.mps.is_available():
        return "mps", torch.float16
    if torch.cuda.is_available():
        return "cuda", torch.float16
    return "cpu", torch.float32


def format_timecode(sec: float) -> str:
    s = max(0, int(sec))
    hh, rem = divmod(s, 3600)
    mm, ss = divmod(rem, 60)
    return f"{hh:02d}:{mm:02d}:{ss:02d}" if hh > 0 else f"{mm:02d}:{ss:02d}"


def format_srt_time(sec: float) -> str:
    ms_total = max(0, int(round(sec * 1000)))
    hh, rem = divmod(ms_total, 3_600_000)
    mm, rem = divmod(rem, 60_000)
    ss, ms = divmod(rem, 1000)
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"


def format_ass_time(sec: float) -> str:
    cs_total = max(0, int(round(sec * 100)))
    hh, rem = divmod(cs_total, 360_000)
    mm, rem = divmod(rem, 6000)
    ss, cs = divmod(rem, 100)
    return f"{hh}:{mm:02d}:{ss:02d}.{cs:02d}"


def probe_video_info(video_path: str) -> dict[str, Any]:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("ffprobe not found on PATH")
    cmd = [
        ffprobe, "-v", "error",
        "-show_entries", "stream=codec_type,width,height,r_frame_rate",
        "-show_entries", "format=duration",
        "-of", "json", video_path,
    ]
    out = json.loads(subprocess.check_output(cmd, text=True))
    v_stream = next((s for s in out.get("streams", []) if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in out.get("streams", []) if s.get("codec_type") == "audio"), None)
    if not v_stream:
        raise RuntimeError("No video stream found")
    return {
        "width": int(v_stream["width"]),
        "height": int(v_stream["height"]),
        "durationSec": float(out["format"]["duration"]),
        "hasAudio": a_stream is not None,
    }


def decode_full_fov_rgb(video_path: str, sample_fps: float, size: int = IMG_SIZE) -> np.ndarray:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH")
    cmd = [
        ffmpeg, "-v", "error", "-i", video_path,
        "-vf", f"fps={sample_fps},scale={size}:{size}",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.check_output(cmd)
    fb = size * size * 3
    n = len(raw) // fb
    if n < 2:
        raise RuntimeError("Video too short or unreadable (<2 decoded frames)")
    return np.frombuffer(raw[: n * fb], dtype=np.uint8).reshape(n, size, size, 3).copy()


def decode_orig_frames(video_path: str, sample_fps: float, w: int, h: int) -> np.ndarray:
    ffmpeg = shutil.which("ffmpeg")
    cmd = [
        ffmpeg, "-v", "error", "-i", video_path,
        "-vf", f"fps={sample_fps},scale={w}:{h}",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.check_output(cmd)
    fb = w * h * 3
    n = len(raw) // fb
    return np.frombuffer(raw[: n * fb], dtype=np.uint8).reshape(n, h, w, 3).copy()


def extract_audio_envelope(video_path: str, step_sec: float, num_steps: int) -> dict[str, Any]:
    ffmpeg = shutil.which("ffmpeg")
    sr = 16000
    cmd = [
        ffmpeg, "-v", "error", "-i", video_path,
        "-vn", "-ac", "1", "-ar", str(sr),
        "-f", "f32le", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or len(proc.stdout) < 400:
        return {
            "hasAudio": False,
            "rmsDb": np.full(num_steps, -60.0, dtype=np.float64),
            "audioEnergy": np.zeros(num_steps, dtype=np.float64),
            "isSilence": np.zeros(num_steps, dtype=bool),
        }

    pcm = np.frombuffer(proc.stdout, dtype=np.float32)
    samples_per_step = max(1, int(round(sr * step_sec)))
    rms_db = np.full(num_steps, -60.0, dtype=np.float64)
    for i in range(num_steps):
        s0 = i * samples_per_step
        s1 = min(len(pcm), s0 + samples_per_step)
        if s1 <= s0:
            break
        seg = pcm[s0:s1]
        rms = float(np.sqrt(np.mean(seg * seg)) + 1e-9)
        rms_db[i] = max(-60.0, 20.0 * math.log10(rms))

    active_vals = rms_db[rms_db > -50.0]
    speech_floor = float(np.median(active_vals)) if len(active_vals) else -30.0
    silence_thresh = min(-38.0, speech_floor - 16.0)
    is_silence = rms_db < silence_thresh
    norm_energy = np.clip((rms_db - (speech_floor - 14.0)) / 22.0, 0.0, 1.0)
    norm_energy[is_silence] = 0.0

    return {
        "hasAudio": True,
        "speechMedianDb": round(speech_floor, 2),
        "rmsDb": rms_db,
        "audioEnergy": norm_energy,
        "isSilence": is_silence,
    }


def resolve_cached_whisper_model(requested: str) -> str:
    if requested != "auto":
        return requested
    cache_dir = Path.home() / ".cache" / "whisper"
    # Prefer complete cached models (small ~483MB, medium ~1.5GB, base ~141MB)
    candidates = [("small", 400_000_000), ("base", 120_000_000), ("medium", 1_400_000_000), ("tiny", 65_000_000)]
    for name, min_bytes in candidates:
        p = cache_dir / f"{name}.pt"
        if p.is_file() and p.stat().st_size >= min_bytes:
            return name
    return "small"


def run_local_whisper(video_path: str, model_name: str = "auto", language: str | None = None) -> dict[str, Any]:
    """
    Transcribe local video using openai-whisper (CPU fp32 for deterministic DTW word timestamps
    on macOS Apple Silicon, reusing ~/.cache/whisper/*.pt with zero extra downloads).
    """
    import whisper  # lazy import so non-whisper mode stays lightweight

    chosen = resolve_cached_whisper_model(model_name)
    t0 = time.perf_counter()
    model = whisper.load_model(chosen, device="cpu")
    load_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    kwargs: dict[str, Any] = {"fp16": False, "word_timestamps": True, "verbose": False}
    if language:
        kwargs["language"] = language
    out = model.transcribe(video_path, **kwargs)
    trans_sec = time.perf_counter() - t1

    segments: list[dict[str, Any]] = []
    words: list[dict[str, Any]] = []
    for seg in out.get("segments", []):
        txt = (seg.get("text") or "").strip()
        if not txt:
            continue
        seg_words = []
        for w in seg.get("words", []) or []:
            wt = (w.get("word") or "").strip()
            if not wt:
                continue
            item = {"word": wt, "start": round(float(w["start"]), 3), "end": round(float(w["end"]), 3)}
            seg_words.append(item)
            words.append(item)
        segments.append({
            "start": round(float(seg["start"]), 3),
            "end": round(float(seg["end"]), 3),
            "text": txt,
            "words": seg_words,
        })

    return {
        "enabled": True,
        "model": chosen,
        "language": out.get("language", "unknown"),
        "loadSec": round(load_sec, 2),
        "transcribeSec": round(trans_sec, 2),
        "segmentCount": len(segments),
        "wordCount": len(words),
        "fullText": (out.get("text") or "").strip(),
        "segments": segments,
        "words": words,
    }


def extract_vjepa21_dense(
    frames_nhwc: np.ndarray,
    model: Any,
    processor: Any,
    device: str,
    dtype: torch.dtype,
    clip_len: int = 16,
) -> tuple[np.ndarray, np.ndarray, float]:
    n_frames = frames_nhwc.shape[0]
    if n_frames % 2 != 0:
        frames_nhwc = np.concatenate([frames_nhwc, frames_nhwc[-1:]], axis=0)
        n_frames = frames_nhwc.shape[0]

    total_t = n_frames // 2
    clip_t = clip_len // 2
    stride_t = max(2, clip_t // 2)
    spatial_n = GRID_SIZE * GRID_SIZE

    starts = list(range(0, max(1, total_t - clip_t + 1), stride_t))
    if starts[-1] + clip_t < total_t:
        starts.append(max(0, total_t - clip_t))

    tok_sum = None
    tok_w = np.zeros(total_t, dtype=np.float64)
    div_sum = np.zeros(total_t, dtype=np.float64)
    div_w = np.zeros(total_t, dtype=np.float64)

    t0 = time.perf_counter()
    for w_start in starts:
        f0 = w_start * 2
        f1 = min(n_frames, f0 + clip_len)
        chunk = frames_nhwc[f0:f1]
        valid_t = chunk.shape[0] // 2
        if chunk.shape[0] < 4:
            chunk = np.concatenate([chunk, np.repeat(chunk[-1:], 4 - chunk.shape[0], axis=0)], axis=0)

        chunk_tchw = np.transpose(chunk, (0, 3, 1, 2))
        inputs = processor(chunk_tchw, return_tensors="pt")
        pv = inputs["pixel_values_videos"].to(device=device, dtype=dtype)
        t_steps = chunk.shape[0] // 2

        with torch.no_grad():
            out = model(pixel_values_videos=pv, skip_predictor=True)
            h = out.last_hidden_state.float()
            d_dim = h.shape[-1]
            h = h.view(1, t_steps, spatial_n, d_dim)[0]
            h_ln = F.layer_norm(h, (d_dim,))
            h_norm = F.normalize(h_ln, dim=-1)
            pooled = F.normalize(h_ln.mean(dim=1), dim=-1)

        h_np = h_norm[:valid_t].cpu().numpy().reshape(valid_t, GRID_SIZE, GRID_SIZE, d_dim)
        p_np = pooled[:valid_t].cpu().numpy()

        if tok_sum is None:
            tok_sum = np.zeros((total_t, GRID_SIZE, GRID_SIZE, d_dim), dtype=np.float64)

        center = (valid_t - 1) / 2.0
        for k in range(valid_t):
            g = w_start + k
            if g >= total_t:
                break
            w = max(0.15, 1.0 - abs(k - center) / max(1.0, center + 0.5))
            tok_sum[g] += h_np[k] * w
            tok_w[g] += w
            if k >= 1:
                d_val = max(0.0, 1.0 - float(np.dot(p_np[k], p_np[k - 1])))
                w_d = w * (0.25 if k == 1 and w_start > 0 else 1.0)
                div_sum[g] += d_val * w_d
                div_w[g] += w_d

    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()
    inf_sec = time.perf_counter() - t0

    dense = tok_sum / np.maximum(tok_w[:, None, None, None], 1e-8)
    dense = dense / np.maximum(np.linalg.norm(dense, axis=-1, keepdims=True), 1e-8)
    scene_div = div_sum / np.maximum(div_w, 1e-8)
    return dense.astype(np.float32), scene_div, inf_sec


def analyze_dense_focus_and_motion(
    dense_tokens: np.ndarray,
    scene_div: np.ndarray,
    orig_w: int,
    orig_h: int,
) -> dict[str, Any]:
    m, g, _, _ = dense_tokens.shape
    target_aspect = 9.0 / 16.0
    src_aspect = orig_w / max(1.0, float(orig_h))
    crop_w_frac = min(1.0, target_aspect / src_aspect)
    crop_cols = max(1, int(round(crop_w_frac * g)))

    vals = scene_div[1:] if m > 1 else scene_div
    med_div = float(np.median(vals)) if len(vals) else 0.0
    mad_div = float(np.median(np.abs(vals - med_div))) if len(vals) else 0.0
    cut_thresh = max(0.022, med_div + max(3.5 * 1.4826 * mad_div, 2.8 * med_div))

    patch_motion = np.zeros((m, g, g), dtype=np.float32)
    cut_flags = np.zeros(m, dtype=bool)
    for t in range(1, m):
        is_cut = bool(scene_div[t] >= cut_thresh and (t == m - 1 or scene_div[t] >= scene_div[t + 1]))
        cut_flags[t] = is_cut
        if not is_cut:
            sim = np.sum(dense_tokens[t] * dense_tokens[t - 1], axis=-1)
            patch_motion[t] = np.clip(1.0 - sim, 0.0, 2.0)

    if m >= 4:
        med_m = float(np.median(patch_motion[1:]))
        active_freq = np.mean(patch_motion[1:] > max(0.06, med_m * 1.8), axis=0)
        corner_mask = np.zeros((g, g), dtype=bool)
        band = max(2, g // 6)
        corner_mask[:band, :band] = True
        corner_mask[:band, -band:] = True
        corner_mask[-band:, :band] = True
        corner_mask[-band:, -band:] = True
        nuisance_weight = np.where(corner_mask & (active_freq > 0.55), 0.12, 1.0).astype(np.float32)
    else:
        nuisance_weight = np.ones((g, g), dtype=np.float32)

    border_mask = np.zeros((g, g), dtype=bool)
    border_mask[0, :] = True
    border_mask[-1, :] = True
    border_mask[:, 0] = True
    border_mask[:, -1] = True

    focus_maps = np.zeros((m, g, g), dtype=np.float32)
    visual_energy = np.zeros(m, dtype=np.float64)
    sharpness_series = np.zeros(m, dtype=np.float64)

    y_coords = np.linspace(-1.0, 1.0, g, dtype=np.float32)[:, None]
    y_prior = np.exp(-0.45 * (y_coords ** 2))

    for t in range(m):
        bg_proto = dense_tokens[t][border_mask].mean(axis=0)
        bg_proto = bg_proto / max(float(np.linalg.norm(bg_proto)), 1e-8)
        fg_dist = 1.0 - np.sum(dense_tokens[t] * bg_proto[None, None, :], axis=-1)
        fg = np.maximum(0.0, fg_dist - float(np.median(fg_dist)))
        fg_n = fg / max(float(np.percentile(fg, 95)), 1e-6)

        mo = patch_motion[t] * nuisance_weight
        mo_n = mo / max(float(np.percentile(mo, 95)), 1e-6) if float(mo.max()) > 1e-5 else np.zeros_like(mo)
        fmap = np.clip(0.55 * fg_n + 0.45 * mo_n, 0.0, 2.0) * nuisance_weight * y_prior
        focus_maps[t] = fmap

        p85 = float(np.percentile(mo, 85)) if t > 0 else 0.0
        visual_energy[t] = min(1.0, (p85 / 0.16) + (0.65 if cut_flags[t] else 0.0))
        mean_v = float(fmap.mean())
        sharpness_series[t] = (float(fmap.max()) / mean_v) if mean_v > 1e-6 else 1.0

    half_frac = crop_w_frac / 2.0
    raw_cx = np.zeros(m, dtype=np.float64)
    center_cap = np.zeros(m, dtype=np.float64)
    raw_cap = np.zeros(m, dtype=np.float64)

    for t in range(m):
        col_e = focus_maps[t].sum(axis=0)
        tot_e = float(col_e.sum()) + 1e-8
        best_l, best_e = 0, -1.0
        for left in range(0, g - crop_cols + 1):
            e = float(col_e[left : left + crop_cols].sum())
            if e > best_e:
                best_e = e
                best_l = left
        raw_cx[t] = np.clip((best_l + crop_cols / 2.0) / g, half_frac, 1.0 - half_frac)
        c_left = (g - crop_cols) // 2
        center_cap[t] = float(col_e[c_left : c_left + crop_cols].sum()) / tot_e
        raw_cap[t] = best_e / tot_e

    smooth_cx = np.zeros(m, dtype=np.float64)
    smooth_cx[0] = raw_cx[0]
    deadband = 0.04
    alpha = 0.45
    snap_count = 0
    for t in range(1, m):
        if cut_flags[t] or abs(raw_cx[t] - smooth_cx[t - 1]) > 0.35:
            smooth_cx[t] = raw_cx[t]
            snap_count += 1
        else:
            delta = raw_cx[t] - smooth_cx[t - 1]
            if abs(delta) < deadband:
                smooth_cx[t] = smooth_cx[t - 1]
            else:
                smooth_cx[t] = np.clip(smooth_cx[t - 1] + alpha * delta, half_frac, 1.0 - half_frac)

    smooth_cap = np.zeros(m, dtype=np.float64)
    for t in range(m):
        col_e = focus_maps[t].sum(axis=0)
        tot_e = float(col_e.sum()) + 1e-8
        left = int(np.clip(round(smooth_cx[t] * g - crop_cols / 2.0), 0, g - crop_cols))
        smooth_cap[t] = float(col_e[left : left + crop_cols].sum()) / tot_e

    shifts = [abs(smooth_cx[t] - smooth_cx[t - 1]) for t in range(1, m) if not cut_flags[t] and abs(smooth_cx[t] - smooth_cx[t - 1]) <= 0.35]

    return {
        "cropWidthFrac": round(crop_w_frac, 4),
        "focusMaps": focus_maps,
        "rawCx": raw_cx,
        "smoothCx": smooth_cx,
        "cutFlags": cut_flags,
        "visualEnergy": visual_energy,
        "sharpnessSeries": sharpness_series,
        "smoothCapSeries": smooth_cap,
        "metrics": {
            "spatialSharpnessPeakToMean": round(float(np.mean(sharpness_series)), 3),
            "centerCropFocusCapturedPct": round(float(np.mean(center_cap)) * 100.0, 2),
            "jepaRawFocusCapturedPct": round(float(np.mean(raw_cap)) * 100.0, 2),
            "jepaGimbalFocusCapturedPct": round(float(np.mean(smooth_cap)) * 100.0, 2),
            "focusGainOverCenterPct": round((float(np.mean(smooth_cap)) - float(np.mean(center_cap))) * 100.0, 2),
            "avgGimbalShiftPerStep": round(float(np.mean(shifts)), 4) if shifts else 0.0,
            "sceneSnaps": snap_count,
        },
    }


def score_transcript_window(
    whisper_data: dict[str, Any] | None,
    start_sec: float,
    end_sec: float,
) -> dict[str, Any] | None:
    if not whisper_data or not whisper_data.get("enabled"):
        return None

    dur = max(1.0, end_sec - start_sec)
    segs = [
        s for s in whisper_data["segments"]
        if s["end"] > start_sec + 0.15 and s["start"] < end_sec - 0.15
    ]
    words = [
        w for w in whisper_data["words"]
        if w["end"] > start_sec + 0.05 and w["start"] < end_sec - 0.05
    ]
    text = " ".join(s["text"] for s in segs).strip()
    if not text:
        return {
            "transcript": "",
            "opening3sHookText": "",
            "estimatedWpm": 0.0,
            "speechScore01": 0.0,
            "deadIntroFlag": False,
            "hookTriggerHits": 0,
            "sentenceAligned": False,
        }

    hook_words = [w["word"] for w in words if w["start"] <= start_sec + 3.0]
    hook_text = " ".join(hook_words).strip() if hook_words else " ".join(text.split()[:10])

    # Estimate WPM (handles English words and CJK characters)
    cjk_chars = len(re.findall(r"[\u4e00-\u9fff]", text))
    latin_words = len(re.findall(r"[A-Za-z0-9']+", text))
    equiv_words = latin_words + (cjk_chars * 0.65)
    wpm = (equiv_words / dur) * 60.0

    # Ideal Shorts speaking pace: 120 - 195 WPM
    if 120 <= wpm <= 195:
        pace_score = 1.0
    elif wpm < 120:
        pace_score = max(0.0, wpm / 120.0)
    else:
        pace_score = max(0.5, 1.0 - (wpm - 195) / 220.0)

    # Check dead intro vs strong hook triggers
    hook_lower = hook_text.lower()
    dead_intro = any(re.search(pat, hook_lower) for pat in DEAD_INTRO_PATTERNS)
    trigger_hits = sum(1 for pat in HOOK_TRIGGER_PATTERNS if re.search(pat, text.lower()))
    trigger_bonus = min(1.0, trigger_hits / 2.5)

    # First word latency check (fast spoken start <= 1.2s boosts retention)
    first_start = words[0]["start"] if words else segs[0]["start"]
    lead_delay = max(0.0, first_start - start_sec)
    fast_start = 1.0 if lead_delay <= 1.2 else max(0.2, 1.0 - (lead_delay - 1.2) / 3.0)

    raw_score = 0.45 * pace_score + 0.30 * fast_start + 0.25 * trigger_bonus
    if dead_intro:
        raw_score *= 0.65

    # Check whether start is cleanly snapped near a Whisper segment start
    near_start = any(abs(s["start"] - start_sec) <= 0.75 for s in whisper_data["segments"])

    return {
        "transcript": text,
        "opening3sHookText": hook_text,
        "estimatedWpm": round(wpm, 1),
        "speechScore01": round(float(np.clip(raw_score, 0.0, 1.0)), 3),
        "deadIntroFlag": dead_intro,
        "hookTriggerHits": trigger_hits,
        "sentenceAligned": near_start,
    }


def snap_bounds_to_sentences(
    start_sec: float,
    end_sec: float,
    duration_sec: float,
    whisper_data: dict[str, Any] | None,
    max_shift_sec: float = 2.0,
) -> tuple[float, float, bool]:
    if not whisper_data or not whisper_data.get("segments"):
        return start_sec, end_sec, False
    segs = whisper_data["segments"]
    snapped = False

    # Snap start to nearest sentence start within +/- max_shift_sec
    best_s = min(segs, key=lambda s: abs(s["start"] - start_sec))
    if abs(best_s["start"] - start_sec) <= max_shift_sec:
        start_sec = max(0.0, best_s["start"])
        snapped = True

    # Snap end to nearest sentence end within +/- max_shift_sec (ensuring positive duration)
    best_e = min(segs, key=lambda s: abs(s["end"] - end_sec))
    if abs(best_e["end"] - end_sec) <= max_shift_sec and best_e["end"] > start_sec + 3.0:
        end_sec = min(duration_sec, best_e["end"])
        snapped = True

    return round(start_sec, 2), round(end_sec, 2), snapped


def score_multimodal_highlights(
    dense_analysis: dict[str, Any],
    audio_env: dict[str, Any],
    whisper_data: dict[str, Any] | None,
    step_sec: float,
    duration_sec: float,
    clip_sec: float = 15.0,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    vis_e = dense_analysis["visualEnergy"]
    sharp = dense_analysis["sharpnessSeries"]
    cap = dense_analysis["smoothCapSeries"]
    cuts = dense_analysis["cutFlags"]
    cx = dense_analysis["smoothCx"]
    aud_e = audio_env["audioEnergy"]
    aud_sil = audio_env["isSilence"]
    has_audio = bool(audio_env["hasAudio"])
    has_whisper = bool(whisper_data and whisper_data.get("enabled") and whisper_data.get("segments"))

    m = len(vis_e)
    win_steps = max(3, int(round(clip_sec / step_sec)))

    # Candidate anchor start times (in seconds): uniform stride + V-JEPA cuts + Whisper sentence starts!
    anchor_secs: set[float] = set()
    if clip_sec >= duration_sec - 0.5:
        anchor_secs.add(0.0)
    else:
        t = 0.0
        while t <= max(0.0, duration_sec - clip_sec + 0.1):
            anchor_secs.add(round(t, 2))
            t += 2.0
        for idx in range(1, m):
            if cuts[idx]:
                ts = round(idx * step_sec, 2)
                if ts <= duration_sec - max(4.0, clip_sec * 0.6):
                    anchor_secs.add(ts)
        if has_whisper:
            for seg in whisper_data["segments"]:
                ts = round(float(seg["start"]), 2)
                if ts <= duration_sec - max(4.0, clip_sec * 0.6):
                    anchor_secs.add(ts)

    hook_steps = max(1, int(round(3.0 / step_sec)))
    dead_thresh = 0.14
    candidates: list[dict[str, Any]] = []

    for raw_start in sorted(anchor_secs):
        raw_end = min(duration_sec, raw_start + clip_sec)
        start_sec, end_sec, snapped = snap_bounds_to_sentences(raw_start, raw_end, duration_sec, whisper_data)
        if end_sec - start_sec < 3.0:
            continue

        s = max(0, min(m - 1, int(round(start_sec / step_sec))))
        e = max(s + 1, min(m, int(round(end_sec / step_sec))))
        seg_v = vis_e[s:e]
        seg_a = aud_e[s:e]
        seg_sil = aud_sil[s:e]
        seg_sharp = sharp[s:e]
        seg_cap = cap[s:e]
        seg_cuts = cuts[s:e]

        tr_info = score_transcript_window(whisper_data, start_sec, end_sec) if has_whisper else None

        # Weights: 3-track (20/20/20/20/20 = 100) when Whisper has speech, else 2-track (25/25/25/25 = 100)
        w_dim = 20.0 if has_whisper else 25.0

        # 1. Opening 3s Hook Score
        h_slice = min(len(seg_v), hook_steps)
        hook_v = float(np.mean(seg_v[:h_slice]))
        hook_a = float(np.mean(seg_a[:h_slice])) if has_audio else hook_v
        hook_score = round(w_dim * min(1.0, 0.60 * hook_v + 0.40 * hook_a), 1)

        # 2. Visual Pacing Score
        dead_air_ratio = float(np.mean(seg_v < dead_thresh))
        cut_bonus = min(1.0, float(np.sum(seg_cuts)) / max(1.0, (end_sec - start_sec) / 7.0))
        pacing_score = round(w_dim * np.clip(0.75 * (1.0 - dead_air_ratio) + 0.25 * cut_bonus, 0.0, 1.0), 1)

        # 3. Audio Engagement Score
        if has_audio:
            silence_ratio = float(np.mean(seg_sil))
            aud_dyn = float(np.percentile(seg_a, 85))
            audio_score = round(w_dim * np.clip(0.55 * (1.0 - silence_ratio) + 0.45 * aud_dyn, 0.0, 1.0), 1)
        else:
            silence_ratio = 0.0
            audio_score = round(w_dim * float(np.mean(seg_v)), 1)

        # 4. Subject Clarity & 9:16 Readiness
        sharp_norm = min(1.0, float(np.mean(seg_sharp)) / 5.5)
        cap_norm = min(1.0, float(np.mean(seg_cap)) / 0.72)
        clarity_score = round(w_dim * (0.50 * sharp_norm + 0.50 * cap_norm), 1)

        breakdown: dict[str, float] = {
            "hookScore": hook_score,
            "pacingScore": pacing_score,
            "audioEngagementScore": audio_score,
            "subjectClarity916Score": clarity_score,
        }

        # 5. Spoken Transcript / Hook Density Score (Track 3 — Whisper)
        if has_whisper and tr_info is not None:
            speech_score = round(w_dim * tr_info["speechScore01"], 1)
            breakdown["spokenHookAndPaceScore"] = speech_score
            total = round(hook_score + pacing_score + audio_score + clarity_score + speech_score, 1)
        else:
            total = round(hook_score + pacing_score + audio_score + clarity_score, 1)

        notes: list[str] = []
        if hook_score >= w_dim * 0.65:
            notes.append("Strong 3-second opening hook")
        else:
            notes.append("Soft opening hook — consider trimming first 1-2s or adding kinetic opener")
        if dead_air_ratio > 0.35:
            notes.append(f"High visual dead-air ({round(dead_air_ratio*100)}%) — insert B-roll or punch-in zoom")
        else:
            notes.append(f"Healthy visual pacing ({round(dead_air_ratio*100)}% dead-air)")
        if has_audio and silence_ratio > 0.30:
            notes.append(f"Audio silence {round(silence_ratio*100)}% — tighten pauses")
        if tr_info:
            if snapped:
                notes.append("Cleanly snapped to Whisper sentence boundaries (no mid-sentence cuts)")
            if tr_info["deadIntroFlag"]:
                notes.append("Detected dead filler intro ('hey guys'/'welcome back') — cut first clause")
            if tr_info["estimatedWpm"] > 0:
                notes.append(f"Spoken pace ~{tr_info['estimatedWpm']} WPM")

        cand: dict[str, Any] = {
            "startSec": start_sec,
            "endSec": end_sec,
            "durationSec": round(end_sec - start_sec, 2),
            "timeRange": f"{format_timecode(start_sec)}-{format_timecode(end_sec)}",
            "totalScore": total,
            "scoringMode": "3-track (V-JEPA 2.1 + Audio + Whisper)" if has_whisper else "2-track (V-JEPA 2.1 + Audio)",
            "sentenceBoundarySnapped": snapped,
            "breakdown": breakdown,
            "metrics": {
                "visualDeadAirPct": round(dead_air_ratio * 100.0, 1),
                "audioSilencePct": round(silence_ratio * 100.0, 1) if has_audio else None,
                "meanCropCx": round(float(np.mean(cx[s:e])), 3),
                "mean916FocusCapturedPct": round(float(np.mean(seg_cap)) * 100.0, 1),
            },
            "recommendations": notes,
        }
        if tr_info:
            cand["transcript"] = tr_info["transcript"]
            cand["opening3sHookText"] = tr_info["opening3sHookText"]
            cand["metrics"]["estimatedWpm"] = tr_info["estimatedWpm"]
        candidates.append(cand)

    candidates.sort(key=lambda c: c["totalScore"], reverse=True)
    selected: list[dict[str, Any]] = []
    for cand in candidates:
        overlaps = False
        for chosen in selected:
            inter = max(0.0, min(cand["endSec"], chosen["endSec"]) - max(cand["startSec"], chosen["startSec"]))
            if inter > 0.40 * min(cand["durationSec"], chosen["durationSec"]):
                overlaps = True
                break
        if not overlaps:
            selected.append(cand)
            if len(selected) >= top_k:
                break

    for rank, item in enumerate(selected, 1):
        item["rank"] = rank
    return selected


def _extract_json_object(raw: str) -> dict[str, Any]:
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S | re.I)
    if fence:
        text = fence.group(1).strip()
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("LLM response JSON must be an object")
    return parsed


def rerank_highlights_llm(
    candidates: list[dict[str, Any]],
    *,
    base_url: str,
    model: str,
    api_key: str = "",
    weight: float = 0.65,
    timeout_sec: float = 30.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Optionally rerank highlight candidates via any OpenAI-compatible / Ollama endpoint.

    Uses Python stdlib urllib.request (zero extra pip deps). Fails gracefully back to
    heuristic ordering if unreachable or invalid JSON; never logs or returns api_key.
    """
    if not candidates:
        return candidates, {"enabled": True, "applied": False, "model": model, "reason": "No candidates to rerank"}

    w = max(0.0, min(1.0, float(weight)))
    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint = f"{endpoint}/chat/completions"

    compact = []
    for idx, c in enumerate(candidates):
        compact.append({
            "index": idx,
            "timeRange": c["timeRange"],
            "durationSec": c["durationSec"],
            "heuristicScore": c["totalScore"],
            "visualDeadAirPct": c.get("metrics", {}).get("visualDeadAirPct"),
            "estimatedWpm": c.get("metrics", {}).get("estimatedWpm"),
            "opening3sHookText": c.get("opening3sHookText", ""),
            "transcript": (c.get("transcript") or "")[:900],
        })

    system_prompt = (
        "You are an expert short-form video editor evaluating candidate clips for YouTube Shorts / TikTok / Reels. "
        "Rank clips primarily on standalone narrative completeness, comedic punchline or contrarian insight, "
        "and a strong opening 3-second verbal hook (penalize routine transitions or mid-topic filler). "
        "Return STRICT JSON ONLY with schema: "
        '{"rankings":[{"index":0,"score":0-100,"hookTitle":"<=55 char hook banner","reason":"1 concise sentence"}]}. '
        "Include every candidate index exactly once."
    )
    user_prompt = json.dumps({"candidates": compact}, ensure_ascii=False)

    payload = {
        "model": model,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "jepa-video-keyframe-mcp/0.4.0",
    }
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
        content = body["choices"][0]["message"]["content"]
        parsed = _extract_json_object(content)
        rows = parsed.get("rankings")
        if not isinstance(rows, list) or not rows:
            raise ValueError("Missing non-empty 'rankings' array in LLM JSON")

        by_idx: dict[int, dict[str, Any]] = {}
        for row in rows:
            if not isinstance(row, dict) or "index" not in row or "score" not in row:
                continue
            i = int(row["index"])
            if 0 <= i < len(candidates):
                sc = max(0.0, min(100.0, float(row["score"])))
                by_idx[i] = {
                    "score": round(sc, 1),
                    "hookTitle": str(row.get("hookTitle") or "").strip()[:80],
                    "reason": str(row.get("reason") or "").strip()[:240],
                }
        if not by_idx:
            raise ValueError("No valid candidate indices in LLM rankings")

        reranked: list[dict[str, Any]] = []
        for idx, cand in enumerate(candidates):
            item = dict(cand)
            orig_score = float(cand["totalScore"])
            item["originalHeuristicRank"] = cand.get("rank", idx + 1)
            item["heuristicScore"] = orig_score
            if idx in by_idx:
                llm_info = by_idx[idx]
                item["llmScore"] = llm_info["score"]
                item["totalScore"] = round((1.0 - w) * orig_score + w * llm_info["score"], 1)
                item["scoringMode"] = f"{cand.get('scoringMode', 'heuristic')} + LLM Rerank ({model})"
                if llm_info["hookTitle"]:
                    item["suggestedHookTitle"] = llm_info["hookTitle"]
                if llm_info["reason"]:
                    item["llmReason"] = llm_info["reason"]
            reranked.append(item)

        reranked.sort(key=lambda c: c["totalScore"], reverse=True)
        for rank, item in enumerate(reranked, 1):
            item["rank"] = rank

        elapsed = round(time.perf_counter() - t0, 2)
        return reranked, {
            "enabled": True,
            "applied": True,
            "model": model,
            "baseUrl": base_url.rstrip("/"),
            "weight": w,
            "candidatesEvaluated": len(candidates),
            "scoredCount": len(by_idx),
            "elapsedSec": elapsed,
        }
    except Exception as exc:
        elapsed = round(time.perf_counter() - t0, 2)
        return candidates, {
            "enabled": True,
            "applied": False,
            "model": model,
            "baseUrl": base_url.rstrip("/"),
            "weight": w,
            "elapsedSec": elapsed,
            "error": f"{type(exc).__name__}: {str(exc)[:220]}",
        }


def measure_loudness_ebur128(video_path: str) -> dict[str, Any]:
    """Measure integrated LUFS and true peak (dBFS) via FFmpeg ebur128 filter."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return {"integratedLufs": None, "truePeakDbfs": None}
    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", video_path, "-af", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True,
        text=True,
    )
    stderr = proc.stderr or ""
    i_matches = re.findall(r"^\s*I:\s*(-?[0-9]+(?:\.[0-9]+)?)\s*LUFS", stderr, re.M)
    tp_matches = re.findall(r"^\s*Peak:\s*(-?[0-9]+(?:\.[0-9]+)?)\s*dBFS", stderr, re.M)
    return {
        "integratedLufs": float(i_matches[-1]) if i_matches else None,
        "truePeakDbfs": float(tp_matches[-1]) if tp_matches else None,
    }


def build_viral_caption_chunks(
    whisper_data: dict[str, Any],
    clip_start: float,
    clip_end: float,
    max_words: int = 4,
    max_chars: int = 24,
) -> list[dict[str, Any]]:
    """
    Group Whisper word timestamps inside [clip_start, clip_end] into punchy 2-4 word Shorts caption chunks
    shifted to clip-relative timestamps starting at 0.0s.
    """
    rel_words = [
        {
            "word": w["word"],
            "start": max(0.0, w["start"] - clip_start),
            "end": min(clip_end - clip_start, w["end"] - clip_start),
        }
        for w in whisper_data.get("words", [])
        if w["end"] > clip_start + 0.05 and w["start"] < clip_end - 0.05
    ]

    chunks: list[dict[str, Any]] = []
    if rel_words:
        cur: list[dict[str, Any]] = []
        for w in rel_words:
            cur_txt = " ".join(x["word"] for x in cur)
            if cur and (len(cur) >= max_words or len(cur_txt) + len(w["word"]) + 1 > max_chars or (w["start"] - cur[-1]["end"]) > 0.55):
                chunks.append({"start": cur[0]["start"], "end": max(cur[0]["start"] + 0.25, cur[-1]["end"]), "text": cur_txt})
                cur = []
            cur.append(w)
        if cur:
            chunks.append({"start": cur[0]["start"], "end": max(cur[0]["start"] + 0.25, cur[-1]["end"]), "text": " ".join(x["word"] for x in cur)})
        return chunks

    # Fallback to segment-level if word timestamps missing
    for seg in whisper_data.get("segments", []):
        if seg["end"] > clip_start + 0.05 and seg["start"] < clip_end - 0.05:
            chunks.append({
                "start": max(0.0, seg["start"] - clip_start),
                "end": min(clip_end - clip_start, seg["end"] - clip_start),
                "text": seg["text"],
            })
    return chunks


def write_safezone_captions(chunks: list[dict[str, Any]], srt_path: Path, ass_path: Path) -> tuple[str, str]:
    """
    Write standard .srt and 9:16 Safe-Zone .ass subtitles (PlayRes 540x960, MarginV=230, MarginR=90, MarginL=36)
    keeping kinetic captions safely ABOVE YouTube Shorts/TikTok bottom 35% UI & LEFT of right action icons.
    """
    srt_path.parent.mkdir(parents=True, exist_ok=True)
    srt_lines: list[str] = []
    for idx, ch in enumerate(chunks, 1):
        srt_lines.append(str(idx))
        srt_lines.append(f"{format_srt_time(ch['start'])} --> {format_srt_time(ch['end'])}")
        srt_lines.append(ch["text"])
        srt_lines.append("")
    srt_path.write_text("\n".join(srt_lines), encoding="utf-8")

    ass_header = """[Script Info]
ScriptType: v4.00+
PlayResX: 540
PlayResY: 960
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: SafeZoneViral,Arial,36,&H00FFFFFF,&H0000FFFF,&H00121212,&H80000000,-1,0,0,0,100,100,0,0,1,3.2,1.5,2,36,90,230,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    ev_lines = []
    for ch in chunks:
        clean_txt = ch["text"].replace("\n", " ").replace("{", "").replace("}", "")
        ev_lines.append(
            f"Dialogue: 0,{format_ass_time(ch['start'])},{format_ass_time(ch['end'])},SafeZoneViral,,0,0,0,,{clean_txt}"
        )
    ass_path.write_text(ass_header + "\n".join(ev_lines) + "\n", encoding="utf-8")
    return str(srt_path), str(ass_path)


def export_reframed_mp4(
    video_path: str,
    smooth_cx: np.ndarray,
    step_sec: float,
    orig_w: int,
    orig_h: int,
    out_mp4: Path,
    out_w: int = 540,
    out_h: int = 960,
    start_sec: float | None = None,
    duration_sec: float | None = None,
    burn_ass_path: Path | None = None,
    normalize_lufs: float | None = -14.0,
    has_audio: bool = True,
    hd_preset: bool = False,
) -> tuple[str, bool, dict[str, Any]]:
    if hd_preset:
        out_w, out_h = 1080, 1920
    crop_w = int(round(orig_h * 9.0 / 16.0))
    crop_w = max(2, crop_w - (crop_w % 2))
    crop_h = max(2, orig_h - (orig_h % 2))

    xs = [int(np.clip(round(cx * orig_w - crop_w / 2.0), 0, max(0, orig_w - crop_w))) for cx in smooth_cx]
    expr = str(xs[-1])
    for i in range(len(xs) - 2, -1, -1):
        t0 = i * step_sec
        t1 = (i + 1) * step_sec
        x0, x1 = xs[i], xs[i + 1]
        if abs(x1 - x0) > crop_w * 0.40:
            seg = f"{x0}"
        else:
            seg = f"({x0}+({x1}-{x0})*(t-{t0:.3f})/{step_sec:.3f})"
        expr = f"if(lt(t,{t1:.3f}),{seg},{expr})"

    scale_flags = ":flags=lanczos" if hd_preset else ""
    vf = f"crop={crop_w}:{crop_h}:'{expr}':0,scale={out_w}:{out_h}{scale_flags}"
    burn_applied = False
    if burn_ass_path and burn_ass_path.is_file():
        chk = subprocess.run([shutil.which("ffmpeg"), "-v", "error", "-filters"], capture_output=True, text=True)
        if re.search(r"\bass\b", chk.stdout):
            escaped = str(burn_ass_path).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
            vf += f",ass='{escaped}'"
            burn_applied = True

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    cmd = [ffmpeg, "-v", "error", "-y"]
    if start_sec is not None:
        cmd += ["-ss", f"{start_sec:.2f}"]
    cmd += ["-i", video_path]
    if duration_sec is not None:
        cmd += ["-t", f"{duration_sec:.2f}"]
    cmd += [
        "-vf", vf,
        "-c:v", "libx264",
        "-preset", "medium" if hd_preset else "veryfast",
        "-crf", "20" if hd_preset else "22",
        "-pix_fmt", "yuv420p",
    ]
    normalized_applied = False
    if has_audio:
        if normalize_lufs is not None:
            cmd += [
                "-af", f"loudnorm=I={float(normalize_lufs):.1f}:TP=-1.0:LRA=11",
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
            ]
            normalized_applied = True
        else:
            cmd += ["-c:a", "aac", "-b:a", "128k"]
    else:
        cmd += ["-an"]
    cmd += ["-movflags", "+faststart", str(out_mp4)]
    subprocess.run(cmd, check=True)

    loudness_info: dict[str, Any] = {
        "normalized": normalized_applied,
        "targetLufs": round(float(normalize_lufs), 1) if normalized_applied else None,
        "exportResolution": f"{out_w}x{out_h}",
    }
    if has_audio:
        measured = measure_loudness_ebur128(str(out_mp4))
        loudness_info["outputIntegratedLufs"] = measured["integratedLufs"]
        loudness_info["outputTruePeakDbfs"] = measured["truePeakDbfs"]
    return str(out_mp4), burn_applied, loudness_info


def export_storyboard_png(
    video_path: str,
    smooth_cx: np.ndarray,
    focus_maps: np.ndarray,
    sample_fps: float,
    orig_w: int,
    orig_h: int,
    out_png: Path,
) -> str:
    frames = decode_orig_frames(video_path, sample_fps, orig_w, orig_h)
    m = len(smooth_cx)
    picks = np.linspace(0, m - 1, min(6, m), dtype=int)
    cols = 3
    rows = math.ceil(len(picks) / cols)
    pad = 14
    header_h = 44
    tile_w, tile_h = 360, int(round(360 * orig_h / orig_w))
    canvas = Image.new("RGB", (cols * tile_w + (cols + 1) * pad, header_h + rows * (tile_h + 24) + (rows + 1) * pad), (16, 18, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (pad, 12),
        "V-JEPA 2.1 (80M, 24x24 Dense) Cut-Snap 9:16 Reframe  |  GREEN = V-JEPA 2.1   RED = Naive Center",
        fill=(240, 244, 248),
    )

    for idx, t_idx in enumerate(picks):
        r, c = divmod(idx, cols)
        f_idx = min(len(frames) - 1, int(t_idx * 2))
        img = Image.fromarray(frames[f_idx]).resize((tile_w, tile_h), Image.Resampling.BILINEAR).convert("RGBA")
        fmap = focus_maps[t_idx]
        fn = np.clip(fmap / max(float(fmap.max()), 1e-6), 0.0, 1.0)
        heat = np.zeros((fmap.shape[0], fmap.shape[1], 4), dtype=np.uint8)
        heat[..., 0] = (np.clip(fn * 1.8, 0, 1) * 255).astype(np.uint8)
        heat[..., 1] = (np.clip((fn - 0.35) * 1.8, 0, 1) * 255).astype(np.uint8)
        heat[..., 2] = 20
        heat[..., 3] = (np.clip(fn * 0.65, 0, 0.55) * 255).astype(np.uint8)
        heat_img = Image.fromarray(heat, mode="RGBA").resize((tile_w, tile_h), Image.Resampling.BILINEAR)
        comp = Image.alpha_composite(img, heat_img).convert("RGB")
        cdraw = ImageDraw.Draw(comp)
        cw_px = int(round(tile_h * 9.0 / 16.0))
        red_x0 = (tile_w - cw_px) // 2
        cdraw.rectangle([red_x0, 2, red_x0 + cw_px, tile_h - 3], outline=(239, 68, 68), width=3)
        cx_px = int(round(smooth_cx[t_idx] * tile_w))
        gx0 = max(1, min(tile_w - cw_px - 1, cx_px - cw_px // 2))
        cdraw.rectangle([gx0, 2, gx0 + cw_px, tile_h - 3], outline=(34, 197, 94), width=4)
        ox = pad + c * (tile_w + pad)
        oy = header_h + pad + r * (tile_h + 24 + pad)
        canvas.paste(comp, (ox, oy))
        sec = (t_idx * 2) / sample_fps
        draw.text((ox + 2, oy + tile_h + 4), f"t={sec:.1f}s  cx={smooth_cx[t_idx]:.2f} (center=0.50)", fill=(195, 205, 218))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    return str(out_png)


def main() -> None:
    parser = argparse.ArgumentParser(description="Three-Track V-JEPA 2.1 + Audio + Whisper Shorts Engine")
    parser.add_argument("--mode", required=True, choices=["reframe", "highlights"])
    parser.add_argument("--video", required=True)
    parser.add_argument("--model", default=VJEPA21_MODEL)
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--clip-sec", type=float, default=15.0)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--whisper", action="store_true", help="Enable Track 3 local Whisper transcription, sentence-boundary snapping & safe-zone captions")
    parser.add_argument("--whisper-model", default="auto", help="Whisper model size: auto|tiny|base|small|medium")
    parser.add_argument("--language", default="", help="Optional Whisper language code (e.g. en, zh)")
    parser.add_argument("--burn-captions", action="store_true", help="Burn 9:16 Safe-Zone .ass captions directly into exported --out-mp4")
    parser.add_argument("--lufs", type=float, default=-14.0, help="Target integrated loudness in LUFS for exported MP4 (default: -14.0)")
    parser.add_argument("--no-normalize-audio", action="store_true", help="Disable -14 LUFS loudnorm pass on exported MP4")
    parser.add_argument("--hd", action="store_true", help="Export publish-ready 1080x1920 (Lanczos, CRF 20, medium preset) instead of fast 540x960")
    parser.add_argument("--out-width", type=int, default=540, help="Export width when --hd is not set (default: 540)")
    parser.add_argument("--out-height", type=int, default=960, help="Export height when --hd is not set (default: 960)")
    parser.add_argument("--llm-base-url", default="", help="Optional OpenAI-compatible base URL (e.g. http://127.0.0.1:11434/v1 for Ollama or https://api.openai.com/v1) for Track 4 punchline reranking")
    parser.add_argument("--llm-model", default="", help="Model name for optional LLM highlight reranking (e.g. qwen2.5:7b, gpt-4o-mini)")
    parser.add_argument("--llm-api-key-env", default="LLM_API_KEY", help="Environment variable name holding optional Bearer API key (never passed on CLI)")
    parser.add_argument("--llm-weight", type=float, default=0.65, help="Blend weight [0..1] for LLM punchline score vs heuristic score (default: 0.65)")
    parser.add_argument("--llm-timeout", type=float, default=30.0, help="HTTP timeout in seconds for LLM reranking (default: 30)")
    parser.add_argument("--out-mp4", default="")
    parser.add_argument("--out-storyboard", default="")
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()

    target_lufs: float | None = None if args.no_normalize_audio else args.lufs

    vp = str(Path(args.video).resolve())
    info = probe_video_info(vp)
    device, dtype = pick_device(args.device)

    frames = decode_full_fov_rgb(vp, args.fps, size=IMG_SIZE)
    processor = AutoVideoProcessor.from_pretrained(args.model, trust_remote_code=True, local_files_only=args.local_only)
    model = AutoModel.from_pretrained(args.model, dtype=dtype, trust_remote_code=True, local_files_only=args.local_only).to(device).eval()

    dense, scene_div, inf_sec = extract_vjepa21_dense(frames, model, processor, device, dtype)
    mem_mb = round(torch.mps.current_allocated_memory() / (1024 * 1024), 1) if device == "mps" else None
    step_sec = 2.0 / args.fps

    analysis = analyze_dense_focus_and_motion(dense, scene_div, info["width"], info["height"])

    result: dict[str, Any] = {
        "mode": args.mode,
        "engine": "vjepa2.1-vitb-80m-384",
        "model": args.model,
        "device": device,
        "videoPath": vp,
        "origResolution": f"{info['width']}x{info['height']}",
        "durationSec": round(info["durationSec"], 2),
        "sampleFps": args.fps,
        "framesAnalyzed": int(frames.shape[0]),
        "inferenceSec": round(inf_sec, 3),
        "avgMsPerFrame": round((inf_sec * 1000.0) / max(1, frames.shape[0]), 2),
        "allocatedMemoryMb": mem_mb,
        "reframeMetrics": analysis["metrics"],
    }

    if args.mode == "reframe":
        result["trajectory"] = [
            {
                "t": round(i * step_sec, 2),
                "rawCx": round(float(analysis["rawCx"][i]), 3),
                "gimbalCx": round(float(analysis["smoothCx"][i]), 3),
                "cutSnap": bool(analysis["cutFlags"][i]),
            }
            for i in range(len(analysis["smoothCx"]))
        ]
        if args.out_mp4:
            mp4_path, _, loud_info = export_reframed_mp4(
                vp,
                analysis["smoothCx"],
                step_sec,
                info["width"],
                info["height"],
                Path(args.out_mp4).resolve(),
                out_w=args.out_width,
                out_h=args.out_height,
                normalize_lufs=target_lufs,
                has_audio=info["hasAudio"],
                hd_preset=args.hd,
            )
            result["exported916Mp4"] = mp4_path
            result["exportAudioLoudness"] = loud_info
        if args.out_storyboard:
            result["storyboardPng"] = export_storyboard_png(
                vp, analysis["smoothCx"], analysis["focusMaps"], args.fps, info["width"], info["height"], Path(args.out_storyboard).resolve()
            )
    else:
        audio_env = extract_audio_envelope(vp, step_sec, len(analysis["smoothCx"]))
        whisper_data = None
        if args.whisper and info["hasAudio"]:
            whisper_data = run_local_whisper(vp, model_name=args.whisper_model, language=args.language or None)

        use_llm = bool(args.llm_base_url.strip() and args.llm_model.strip())
        pool_k = max(args.top_k * 4, 12) if use_llm else args.top_k

        highlights = score_multimodal_highlights(
            analysis,
            audio_env,
            whisper_data=whisper_data,
            step_sec=step_sec,
            duration_sec=info["durationSec"],
            clip_sec=args.clip_sec,
            top_k=pool_k,
        )
        if use_llm:
            api_key = os.environ.get(args.llm_api_key_env, "") if args.llm_api_key_env else ""
            highlights, llm_meta = rerank_highlights_llm(
                highlights,
                base_url=args.llm_base_url.strip(),
                model=args.llm_model.strip(),
                api_key=api_key,
                weight=args.llm_weight,
                timeout_sec=args.llm_timeout,
            )
            highlights = highlights[: args.top_k]
            result["llmRerank"] = llm_meta

        result["audioAnalysis"] = {
            "hasAudio": audio_env["hasAudio"],
            "speechMedianDb": audio_env.get("speechMedianDb"),
        }
        if whisper_data:
            result["whisperAnalysis"] = {
                "model": whisper_data["model"],
                "language": whisper_data["language"],
                "loadSec": whisper_data["loadSec"],
                "transcribeSec": whisper_data["transcribeSec"],
                "segmentCount": whisper_data["segmentCount"],
                "wordCount": whisper_data["wordCount"],
            }
        result["highlights"] = highlights

        if args.out_mp4 and highlights:
            top1 = highlights[0]
            out_mp4_path = Path(args.out_mp4).resolve()
            burn_ass: Path | None = None
            if whisper_data and whisper_data.get("segments"):
                chunks = build_viral_caption_chunks(whisper_data, top1["startSec"], top1["endSec"])
                if chunks:
                    srt_p = out_mp4_path.with_suffix(".srt")
                    ass_p = out_mp4_path.with_suffix(".ass")
                    srt_str, ass_str = write_safezone_captions(chunks, srt_p, ass_p)
                    result["exportedSrt"] = srt_str
                    result["exportedSafeZoneAss"] = ass_str
                    if args.burn_captions:
                        burn_ass = ass_p

            s_idx = int(round(top1["startSec"] / step_sec))
            e_idx = max(s_idx + 1, int(round(top1["endSec"] / step_sec)))
            mp4_path, burned, loud_info = export_reframed_mp4(
                vp,
                analysis["smoothCx"][s_idx:e_idx],
                step_sec,
                info["width"],
                info["height"],
                out_mp4_path,
                out_w=args.out_width,
                out_h=args.out_height,
                start_sec=top1["startSec"],
                duration_sec=top1["durationSec"],
                burn_ass_path=burn_ass,
                normalize_lufs=target_lufs,
                has_audio=info["hasAudio"],
                hd_preset=args.hd,
            )
            result["exportedTopHighlight916Mp4"] = mp4_path
            result["exportAudioLoudness"] = loud_info
            if args.burn_captions and burn_ass is not None and not burned:
                result["captionBurnNote"] = "Local ffmpeg build lacks libass; exported ready-to-import .ass and .srt alongside .mp4."

    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
