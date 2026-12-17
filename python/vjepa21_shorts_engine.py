#!/usr/bin/env python3
"""
Unified V-JEPA 2.1 (80M ViT-B, 384px, 24x24 dense patches, ~212 MB MPS)
Short-Form Video Engine for jepa-video-keyframe-mcp v0.2.0:

  Mode 1 (`reframe`):
    Zero-training Interaction-Aware 16:9 -> 9:16 Auto-Reframing with
    relative-spike Cut Snap (instant camera cut on scene transitions),
    gimbal deadband damping, chronic corner-nuisance suppression, and
    real FFmpeg 9:16 .mp4 + optional heatmap storyboard export.

  Mode 2 (`highlights`):
    Multimodal Audiovisual Shorts Highlight Scorer fusing V-JEPA 2.1's
    dense visual action/dead-air/focus tracks with FFmpeg 16kHz PCM audio
    RMS excitement & silence detection -> ranked Top-K vertical-ready clips
    with explainable 0-100 retention breakdowns (Hook, Pacing, Audio, 9:16 Clarity).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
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
    """
    Fast zero-dependency FFmpeg 16kHz mono PCM audio envelope aligned to V-JEPA 2.1 tubelet steps.
    Computes per-step RMS (dBFS), normalized vocal/excitement punch, and silence flags.
    """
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

    # Silence: below -42 dBFS or >18 dB below active speech median
    active_vals = rms_db[rms_db > -50.0]
    speech_floor = float(np.median(active_vals)) if len(active_vals) else -30.0
    silence_thresh = min(-38.0, speech_floor - 16.0)
    is_silence = rms_db < silence_thresh

    # Excitement / vocal punch normalized [0, 1]: rewards loud/dynamic moments above floor
    norm_energy = np.clip((rms_db - (speech_floor - 14.0)) / 22.0, 0.0, 1.0)
    norm_energy[is_silence] = 0.0

    return {
        "hasAudio": True,
        "speechMedianDb": round(speech_floor, 2),
        "rmsDb": rms_db,
        "audioEnergy": norm_energy,
        "isSilence": is_silence,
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
    """
    Upgraded V-JEPA 2.1 dense analysis with relative-ratio Cut Snap (calibrated for
    V-JEPA 2.1's ultra-low steady floor ~0.004 vs ~0.03+ cut spikes -> instant snap!).
    """
    m, g, _, _ = dense_tokens.shape
    target_aspect = 9.0 / 16.0
    src_aspect = orig_w / max(1.0, float(orig_h))
    crop_w_frac = min(1.0, target_aspect / src_aspect)
    crop_cols = max(1, int(round(crop_w_frac * g)))

    # Detect scene cuts via relative spike above V-JEPA 2.1's low steady floor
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

    # Chronic corner-nuisance suppression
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

    # Border background prototype -> foreground semantic saliency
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

        # Per-step visual action energy (top-15% active patch mean + cut impulse)
        p85 = float(np.percentile(mo, 85)) if t > 0 else 0.0
        visual_energy[t] = min(1.0, (p85 / 0.16) + (0.65 if cut_flags[t] else 0.0))
        mean_v = float(fmap.mean())
        sharpness_series[t] = (float(fmap.max()) / mean_v) if mean_v > 1e-6 else 1.0

    # Optimal 9:16 horizontal window + relative cut-snap gimbal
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
        # Snap on semantic scene cut OR large sudden subject jump (>35% width)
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


def score_audiovisual_highlights(
    dense_analysis: dict[str, Any],
    audio_env: dict[str, Any],
    step_sec: float,
    clip_sec: float = 15.0,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """
    Score candidate short-form segments by fusing V-JEPA 2.1 visual tracks + FFmpeg audio RMS track.
    Returns Top-K non-overlapping highlights with explainable 0-100 Shorts Viral Readiness breakdown.
    """
    vis_e = dense_analysis["visualEnergy"]
    sharp = dense_analysis["sharpnessSeries"]
    cap = dense_analysis["smoothCapSeries"]
    cuts = dense_analysis["cutFlags"]
    cx = dense_analysis["smoothCx"]
    aud_e = audio_env["audioEnergy"]
    aud_sil = audio_env["isSilence"]
    has_audio = bool(audio_env["hasAudio"])

    m = len(vis_e)
    win_steps = max(3, int(round(clip_sec / step_sec)))
    if win_steps >= m:
        starts = [0]
        win_steps = m
    else:
        stride = max(1, int(round(2.0 / step_sec)))
        starts = list(range(0, m - win_steps + 1, stride))
        # Also include every detected scene cut as an exact candidate anchor!
        for t_idx in range(1, m - win_steps + 1):
            if cuts[t_idx] and t_idx not in starts:
                starts.append(t_idx)
        starts.sort()

    hook_steps = max(1, min(win_steps, int(round(3.0 / step_sec))))
    dead_thresh = 0.14
    candidates: list[dict[str, Any]] = []

    for s in starts:
        e = min(m, s + win_steps)
        seg_v = vis_e[s:e]
        seg_a = aud_e[s:e]
        seg_sil = aud_sil[s:e]
        seg_sharp = sharp[s:e]
        seg_cap = cap[s:e]
        seg_cuts = cuts[s:e]

        # 1. Hook Score (0-25): first 3 seconds visual + audio punch
        hook_v = float(np.mean(seg_v[:hook_steps]))
        hook_a = float(np.mean(seg_a[:hook_steps])) if has_audio else hook_v
        hook_score = round(25.0 * min(1.0, 0.60 * hook_v + 0.40 * hook_a), 1)

        # 2. Visual Pacing Score (0-25): penalize visual dead-air + reward healthy pattern interrupts
        dead_air_ratio = float(np.mean(seg_v < dead_thresh))
        cut_bonus = min(1.0, float(np.sum(seg_cuts)) / max(1.0, (e - s) * step_sec / 7.0))
        pacing_raw = 0.75 * (1.0 - dead_air_ratio) + 0.25 * cut_bonus
        pacing_score = round(25.0 * np.clip(pacing_raw, 0.0, 1.0), 1)

        # 3. Audio Engagement Score (0-25): active vocal density + RMS excitement bursts
        if has_audio:
            silence_ratio = float(np.mean(seg_sil))
            aud_dyn = float(np.percentile(seg_a, 85))
            aud_raw = 0.55 * (1.0 - silence_ratio) + 0.45 * aud_dyn
            audio_score = round(25.0 * np.clip(aud_raw, 0.0, 1.0), 1)
        else:
            silence_ratio = 0.0
            audio_score = round(25.0 * float(np.mean(seg_v)), 1)

        # 4. Subject Clarity & 9:16 Reframe Readiness (0-25)
        sharp_norm = min(1.0, float(np.mean(seg_sharp)) / 5.5)
        cap_norm = min(1.0, float(np.mean(seg_cap)) / 0.72)
        clarity_score = round(25.0 * (0.50 * sharp_norm + 0.50 * cap_norm), 1)

        total = round(hook_score + pacing_score + audio_score + clarity_score, 1)

        notes: list[str] = []
        if hook_score >= 16:
            notes.append("Strong 3-second opening hook")
        else:
            notes.append("Soft opening hook — consider trimming first 1-2s or adding kinetic opener")
        if dead_air_ratio > 0.35:
            notes.append(f"High visual dead-air ({round(dead_air_ratio*100)}%) — insert B-roll or punch-in zoom")
        else:
            notes.append(f"Healthy visual pacing ({round(dead_air_ratio*100)}% dead-air)")
        if has_audio and silence_ratio > 0.30:
            notes.append(f"Audio silence {round(silence_ratio*100)}% — tighten silent pauses")

        start_sec = round(s * step_sec, 2)
        end_sec = round(e * step_sec, 2)
        candidates.append({
            "startSec": start_sec,
            "endSec": end_sec,
            "durationSec": round(end_sec - start_sec, 2),
            "timeRange": f"{format_timecode(start_sec)}-{format_timecode(end_sec)}",
            "totalScore": total,
            "breakdown": {
                "hookScore": hook_score,
                "pacingScore": pacing_score,
                "audioEngagementScore": audio_score,
                "subjectClarity916Score": clarity_score,
            },
            "metrics": {
                "visualDeadAirPct": round(dead_air_ratio * 100.0, 1),
                "audioSilencePct": round(silence_ratio * 100.0, 1) if has_audio else None,
                "meanCropCx": round(float(np.mean(cx[s:e])), 3),
                "mean916FocusCapturedPct": round(float(np.mean(seg_cap)) * 100.0, 1),
            },
            "recommendations": notes,
        })

    # Greedy non-maximum suppression (avoid >40% overlap between selected top clips)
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
) -> str:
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

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    cmd = [ffmpeg, "-v", "error", "-y"]
    if start_sec is not None:
        cmd += ["-ss", f"{start_sec:.2f}"]
    cmd += ["-i", video_path]
    if duration_sec is not None:
        cmd += ["-t", f"{duration_sec:.2f}"]
    cmd += [
        "-vf", f"crop={crop_w}:{crop_h}:'{expr}':0,scale={out_w}:{out_h}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True)
    return str(out_mp4)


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
    parser = argparse.ArgumentParser(description="V-JEPA 2.1 (80M) 9:16 Auto-Reframe & Audiovisual Highlight Scorer")
    parser.add_argument("--mode", required=True, choices=["reframe", "highlights"])
    parser.add_argument("--video", required=True)
    parser.add_argument("--model", default=VJEPA21_MODEL)
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--clip-sec", type=float, default=15.0, help="Target Short length in seconds (highlights mode)")
    parser.add_argument("--top-k", type=int, default=3, help="Number of top highlights to return")
    parser.add_argument("--out-mp4", default="", help="Optional output path for reframed 9:16 .mp4")
    parser.add_argument("--out-storyboard", default="", help="Optional output path for heatmap storyboard .png")
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()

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
            result["exported916Mp4"] = export_reframed_mp4(
                vp, analysis["smoothCx"], step_sec, info["width"], info["height"], Path(args.out_mp4).resolve()
            )
        if args.out_storyboard:
            result["storyboardPng"] = export_storyboard_png(
                vp, analysis["smoothCx"], analysis["focusMaps"], args.fps, info["width"], info["height"], Path(args.out_storyboard).resolve()
            )
    else:
        audio_env = extract_audio_envelope(vp, step_sec, len(analysis["smoothCx"]))
        highlights = score_audiovisual_highlights(
            analysis, audio_env, step_sec=step_sec, clip_sec=args.clip_sec, top_k=args.top_k
        )
        result["audioAnalysis"] = {
            "hasAudio": audio_env["hasAudio"],
            "speechMedianDb": audio_env.get("speechMedianDb"),
        }
        result["highlights"] = highlights
        if args.out_mp4 and highlights:
            top1 = highlights[0]
            s_idx = int(round(top1["startSec"] / step_sec))
            e_idx = max(s_idx + 1, int(round(top1["endSec"] / step_sec)))
            result["exportedTopHighlight916Mp4"] = export_reframed_mp4(
                vp,
                analysis["smoothCx"][s_idx:e_idx],
                step_sec,
                info["width"],
                info["height"],
                Path(args.out_mp4).resolve(),
                start_sec=top1["startSec"],
                duration_sec=top1["durationSec"],
            )

    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
