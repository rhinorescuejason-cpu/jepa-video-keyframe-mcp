#!/usr/bin/env python3
"""
Real Meta V-JEPA 2 spatiotemporal keyframe & visual-pacing worker for jepa-video-keyframe-mcp.

Loads official `facebook/vjepa2-vitl-fpc64-256` (326M ViT-L Encoder + Predictor) via Hugging Face
transformers, streams RGB24 frames through FFmpeg (no decord/torchcodec required), computes
3D tubelet latent divergence + optional masked JEPA predictor surprise, detects semantic
event boundaries & visual dead-air segments, and prints structured JSON to stdout.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoVideoProcessor


DEFAULT_MODEL = "facebook/vjepa2-vitl-fpc64-256"
IMG_SIZE = 256
TUBELET_SIZE = 2
SPATIAL_TOKENS = (IMG_SIZE // 16) * (IMG_SIZE // 16)  # 16 * 16 = 256


def pick_device(requested: str = "auto") -> tuple[str, torch.dtype]:
    if requested != "auto":
        dtype = torch.float16 if requested in ("mps", "cuda") else torch.float32
        return requested, dtype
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


def decode_video_rgb(video_path: str, sample_fps: float, size: int = IMG_SIZE) -> np.ndarray:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH")
    vf = f"fps={sample_fps},scale={size}:{size}:force_original_aspect_ratio=increase,crop={size}:{size}"
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        video_path,
        "-vf",
        vf,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {proc.stderr.decode('utf-8', 'ignore').strip()}")
    raw = proc.stdout
    frame_bytes = size * size * 3
    n_frames = len(raw) // frame_bytes
    if n_frames == 0:
        raise RuntimeError("No frames decoded from video")
    arr = np.frombuffer(raw[: n_frames * frame_bytes], dtype=np.uint8)
    return arr.reshape(n_frames, size, size, 3)


def compute_vjepa_embeddings(
    frames_nhwc: np.ndarray,
    model: Any,
    processor: Any,
    device: str,
    dtype: torch.dtype,
    clip_len: int = 16,
    use_predictor: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Encode video frames using Meta V-JEPA 2 with overlapping 3D-RoPE sliding windows.

    Crucial architectural insight: comparing tubelets across *separate* non-overlapping
    windows introduces artificial RoPE boundary seams at multiples of `clip_len` (e.g.
    16s, 32s, 48s). Instead, we slide with 50% overlap and compute every adjacent tubelet
    divergence strictly *inside* the same forward pass (using interior tubelets whenever
    available), eliminating chunk-boundary false positives completely.

    Returns:
      tubelet_vecs: [M, 1024] L2-normalized pooled embeddings per tubelet
      tubelet_times_idx: [M] starting frame index of each tubelet
      in_window_cos_div: [M] seam-free cosine divergence (1 - cos(z_t, z_{t-1})) computed inside shared RoPE context
      pred_surprise: [M] optional masked predictor L1 surprise (in LayerNorm space)
    """
    n_frames = frames_nhwc.shape[0]
    if n_frames % TUBELET_SIZE != 0:
        frames_nhwc = np.concatenate([frames_nhwc, frames_nhwc[-1:]], axis=0)
        n_frames = frames_nhwc.shape[0]

    total_tubelets = n_frames // TUBELET_SIZE
    clip_len = max(8, (clip_len // 2) * 2)
    clip_tubelets = clip_len // TUBELET_SIZE
    stride_tubelets = max(2, clip_tubelets // 2)  # 50% overlap

    # Accumulate weighted interior estimates per global tubelet index
    vec_sum = np.zeros((total_tubelets, 1024), dtype=np.float64)
    vec_w = np.zeros(total_tubelets, dtype=np.float64)
    div_sum = np.zeros(total_tubelets, dtype=np.float64)
    div_w = np.zeros(total_tubelets, dtype=np.float64)
    pred_sum = np.zeros(total_tubelets, dtype=np.float64)
    pred_w = np.zeros(total_tubelets, dtype=np.float64)

    # Build window start tubelet indices covering [0, total_tubelets)
    starts = list(range(0, max(1, total_tubelets - clip_tubelets + 1), stride_tubelets))
    if starts[-1] + clip_tubelets < total_tubelets:
        starts.append(max(0, total_tubelets - clip_tubelets))

    for w_start_t in starts:
        f0 = w_start_t * TUBELET_SIZE
        f1 = min(n_frames, f0 + clip_len)
        chunk = frames_nhwc[f0:f1]
        valid_t = chunk.shape[0] // TUBELET_SIZE
        if chunk.shape[0] < 4:
            pad_n = 4 - chunk.shape[0]
            chunk = np.concatenate([chunk, np.repeat(chunk[-1:], pad_n, axis=0)], axis=0)

        chunk_tchw = np.transpose(chunk, (0, 3, 1, 2))
        inputs = processor(chunk_tchw, return_tensors="pt")
        pv = inputs["pixel_values_videos"].to(device=device, dtype=dtype)
        t_steps = chunk.shape[0] // TUBELET_SIZE

        with torch.no_grad():
            enc_out = model(pixel_values_videos=pv, skip_predictor=True)
            tokens = enc_out.last_hidden_state.float()
            tokens_t = tokens.view(1, t_steps, SPATIAL_TOKENS, -1)[0]
            tokens_ln = F.layer_norm(tokens_t, (tokens_t.shape[-1],))
            pooled = F.normalize(tokens_ln.mean(dim=1), dim=-1)  # [t_steps, 1024]

            step_pred = np.zeros(valid_t, dtype=np.float64)
            if use_predictor and valid_t >= 2:
                for k in range(1, valid_t):
                    ctx = [torch.arange(0, k * SPATIAL_TOKENS, device=device).unsqueeze(0)]
                    tgt = [torch.arange(k * SPATIAL_TOKENS, (k + 1) * SPATIAL_TOKENS, device=device).unsqueeze(0)]
                    p_out = model(pixel_values_videos=pv, context_mask=ctx, target_mask=tgt)
                    pred_k = F.layer_norm(p_out.predictor_output.last_hidden_state.float(), (tokens_t.shape[-1],))
                    actual_k = tokens_ln[k : k + 1]
                    step_pred[k] = float((pred_k - actual_k).abs().mean().item())

        pooled_np = pooled[:valid_t].cpu().numpy()
        center = (valid_t - 1) / 2.0
        for k in range(valid_t):
            g_idx = w_start_t + k
            if g_idx >= total_tubelets:
                break
            # Triangular interior weight: strongly prefer transitions away from window edges
            w = max(0.15, 1.0 - abs(k - center) / max(1.0, center + 0.5))
            vec_sum[g_idx] += pooled_np[k] * w
            vec_w[g_idx] += w
            if k >= 1:
                # Pure 1-step seam-free divergence strictly within the SAME RoPE window
                d_val = max(0.0, 1.0 - float(np.dot(pooled_np[k], pooled_np[k - 1])))
                # Edge k=1 gets lower weight when covered by an earlier overlapping window
                w_div = w * (0.25 if k == 1 and w_start_t > 0 else 1.0)
                div_sum[g_idx] += d_val * w_div
                div_w[g_idx] += w_div
                if use_predictor:
                    pred_sum[g_idx] += step_pred[k] * w_div
                    pred_w[g_idx] += w_div

    tubelet_vecs = vec_sum / np.maximum(vec_w[:, None], 1e-8)
    norms = np.linalg.norm(tubelet_vecs, axis=1, keepdims=True)
    tubelet_vecs = tubelet_vecs / np.maximum(norms, 1e-8)
    in_win_div = div_sum / np.maximum(div_w, 1e-8)
    pred_out_arr = pred_sum / np.maximum(pred_w, 1e-8)
    frame_indices = np.arange(total_tubelets, dtype=np.float64) * TUBELET_SIZE

    return tubelet_vecs, frame_indices, in_win_div, pred_out_arr


def detect_keyframes_and_pacing(
    tubelet_vecs: np.ndarray,
    frame_indices: np.ndarray,
    in_window_cos_div: np.ndarray,
    pred_surprise: np.ndarray,
    sample_fps: float,
    sensitivity: str = "balanced",
    min_gap_sec: float = 1.5,
    max_keyframes: int = 60,
    dead_air_min_sec: float = 6.0,
) -> dict[str, Any]:
    m = tubelet_vecs.shape[0]
    times = frame_indices / sample_fps
    cos_div = in_window_cos_div.copy()

    # Combine seam-free cosine divergence with normalized predictor surprise when available
    has_pred = bool(np.any(pred_surprise > 0))
    if has_pred:
        p_med = float(np.median(pred_surprise[1:])) if m > 1 else 0.0
        p_excess = np.maximum(0.0, pred_surprise - p_med)
        surprise = cos_div + 0.5 * p_excess
    else:
        surprise = cos_div.copy()

    # Robust median + MAD z-score on interior steps (skip i=0 dummy zero & i=1 RoPE start edge)
    vals = surprise[2:] if m > 3 else (surprise[1:] if m > 1 else surprise)
    med = float(np.median(vals)) if len(vals) else 0.0
    mad = float(np.median(np.abs(vals - med))) if len(vals) else 0.0
    robust_std = max(1.4826 * mad, float(np.std(vals)) * 0.3, 0.015)

    if sensitivity == "strict":
        div_min, z_min, prom_min = 0.14, 2.2, 0.055
    elif sensitivity == "sensitive":
        div_min, z_min, prom_min = 0.085, 1.2, 0.025
    else:
        div_min, z_min, prom_min = 0.11, 1.5, 0.038

    z_scores = (surprise - med) / robust_std

    keyframes: list[dict[str, Any]] = [
        {
            "index": 0,
            "timestampSec": round(float(times[0]), 3),
            "timecode": format_timecode(float(times[0])),
            "surpriseScore": 1.0,
            "cosineDivergence": 1.0,
            "predictorSurprise": round(float(pred_surprise[0]), 4),
            "zScore": 0.0,
            "eventType": "opening_frame",
        }
    ]
    last_t = float(times[0])

    # Local peak picking with prominence guard (avoids fake i=1 start-edge peaks from dummy cosDiv[0]=0)
    for i in range(1, m):
        t = float(times[i])
        s = float(surprise[i])
        z = float(z_scores[i])
        left_val = surprise[i - 1] if i >= 2 else surprise[min(m - 1, 2)]
        right_val = surprise[i + 1] if i < m - 1 else surprise[i - 1]
        is_local_peak = s >= left_val and s >= right_val
        if not is_local_peak:
            continue
        # Local prominence above immediate neighbors (window +/-2 tubelets)
        l_min = float(np.min(surprise[max(1, i - 2) : i])) if i >= 2 else left_val
        r_min = float(np.min(surprise[i + 1 : min(m, i + 3)])) if i < m - 1 else right_val
        prominence = s - max(l_min, r_min)
        if (t - last_t) < min_gap_sec:
            continue
        if len(keyframes) >= max_keyframes:
            break
        if (s >= div_min and z >= z_min and prominence >= prom_min) or (cos_div[i] >= div_min * 1.9 and prominence >= prom_min * 0.8):
            event_type = (
                "scene_cut"
                if cos_div[i] >= 0.22
                else ("action_or_beat_shift" if cos_div[i] >= 0.11 else "subtle_semantic_shift")
            )
            keyframes.append(
                {
                    "index": int(frame_indices[i]),
                    "timestampSec": round(t, 3),
                    "timecode": format_timecode(t),
                    "surpriseScore": round(s, 4),
                    "cosineDivergence": round(float(cos_div[i]), 4),
                    "predictorSurprise": round(float(pred_surprise[i]), 4),
                    "zScore": round(z, 2),
                    "eventType": event_type,
                }
            )
            last_t = t

    # Visual Dead-Air detection: spans where latent motion stays below 0.045 for >= dead_air_min_sec
    dead_air_segments: list[dict[str, Any]] = []
    dead_thresh = 0.045
    span_start: float | None = None
    for i in range(1, m):
        t = float(times[i])
        if cos_div[i] < dead_thresh:
            if span_start is None:
                span_start = float(times[i - 1])
        else:
            if span_start is not None:
                dur = t - span_start
                if dur >= dead_air_min_sec:
                    dead_air_segments.append(
                        {
                            "startSec": round(span_start, 2),
                            "endSec": round(t, 2),
                            "durationSec": round(dur, 2),
                            "startTimecode": format_timecode(span_start),
                            "endTimecode": format_timecode(t),
                            "recommendation": "Insert B-roll, punch-in zoom, or cut-away to prevent retention drop",
                        }
                    )
                span_start = None
    if span_start is not None and m > 0:
        end_t = float(times[-1]) + (TUBELET_SIZE / sample_fps)
        dur = end_t - span_start
        if dur >= dead_air_min_sec:
            dead_air_segments.append(
                {
                    "startSec": round(span_start, 2),
                    "endSec": round(end_t, 2),
                    "durationSec": round(dur, 2),
                    "startTimecode": format_timecode(span_start),
                    "endTimecode": format_timecode(end_t),
                    "recommendation": "Insert B-roll, punch-in zoom, or cut-away to prevent retention drop",
                }
            )

    curve = [
        {
            "t": round(float(times[i]), 2),
            "surprise": round(float(surprise[i]), 4),
            "cosDiv": round(float(cos_div[i]), 4),
            "z": round(float(z_scores[i]), 2),
        }
        for i in range(m)
    ]

    return {
        "keyframes": keyframes,
        "visualDeadAir": dead_air_segments,
        "pacingSummary": {
            "medianLatentMotion": round(med, 4),
            "deadAirCount": len(dead_air_segments),
            "totalDeadAirSec": round(sum(s["durationSec"] for s in dead_air_segments), 2),
        },
        "surpriseCurve": curve,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Meta V-JEPA 2 video keyframe & pacing worker")
    parser.add_argument("--video", required=True, help="Path to local video file")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face V-JEPA 2 model ID")
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--fps", type=float, default=1.0, help="Frame sampling rate")
    parser.add_argument("--clip-len", type=int, default=16, help="Frames per V-JEPA 2 temporal window")
    parser.add_argument("--sensitivity", default="balanced", choices=["strict", "balanced", "sensitive"])
    parser.add_argument("--min-gap", type=float, default=1.5)
    parser.add_argument("--max-keyframes", type=int, default=60)
    parser.add_argument("--dead-air-min", type=float, default=6.0)
    parser.add_argument("--use-predictor", action="store_true", help="Also run masked JEPA predictor surprise")
    parser.add_argument("--local-only", action="store_true", help="Do not hit network; require local HF cache")
    parser.add_argument("--out-dir", default="", help="Optional directory to save JPEG keyframes")
    args = parser.parse_args()

    video_path = str(Path(args.video).resolve())
    if not Path(video_path).is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    device, dtype = pick_device(args.device)
    t_decode0 = time.perf_counter()
    frames = decode_video_rgb(video_path, args.fps, size=IMG_SIZE)
    decode_sec = time.perf_counter() - t_decode0

    t_load0 = time.perf_counter()
    processor = AutoVideoProcessor.from_pretrained(args.model, local_files_only=args.local_only)
    model = AutoModel.from_pretrained(args.model, dtype=dtype, local_files_only=args.local_only).to(device).eval()
    load_sec = time.perf_counter() - t_load0

    t_inf0 = time.perf_counter()
    vecs, f_idx, in_win_div, pred_err = compute_vjepa_embeddings(
        frames,
        model=model,
        processor=processor,
        device=device,
        dtype=dtype,
        clip_len=args.clip_len,
        use_predictor=args.use_predictor,
    )
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()
    inf_sec = time.perf_counter() - t_inf0

    mem_mb = None
    if device == "mps":
        mem_mb = round(torch.mps.current_allocated_memory() / (1024 * 1024), 1)
    elif device == "cuda":
        mem_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)

    res = detect_keyframes_and_pacing(
        vecs,
        f_idx,
        in_win_div,
        pred_err,
        sample_fps=args.fps,
        sensitivity=args.sensitivity,
        min_gap_sec=args.min_gap,
        max_keyframes=args.max_keyframes,
        dead_air_min_sec=args.dead_air_min,
    )

    saved_count = 0
    if args.out_dir and res["keyframes"]:
        out_dir = Path(args.out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        ffmpeg = shutil.which("ffmpeg")
        for idx, kf in enumerate(res["keyframes"], 1):
            out_img = out_dir / f"kf_{idx:03d}_{kf['timestampSec']:.2f}s.jpg"
            r = subprocess.run(
                [ffmpeg, "-v", "error", "-y", "-ss", str(kf["timestampSec"]), "-i", video_path, "-frames:v", "1", "-q:v", "4", str(out_img)],
                capture_output=True,
            )
            if r.returncode == 0 and out_img.is_file():
                kf["imagePath"] = str(out_img)
                saved_count += 1

    total_frames = int(frames.shape[0])
    duration_sec = round(total_frames / args.fps, 2)
    reduction_pct = round((1.0 - len(res["keyframes"]) / max(1, total_frames)) * 100.0, 2)

    output = {
        "engine": "vjepa2-predictor" if args.use_predictor else "vjepa2",
        "model": args.model,
        "device": device,
        "dtype": str(dtype).replace("torch.", ""),
        "videoPath": video_path,
        "durationSec": duration_sec,
        "sampleFps": args.fps,
        "totalFramesScanned": total_frames,
        "keyframesSelected": len(res["keyframes"]),
        "tokenReductionPct": reduction_pct,
        "decodeSec": round(decode_sec, 3),
        "modelLoadSec": round(load_sec, 3),
        "inferenceSec": round(inf_sec, 3),
        "avgMsPerFrame": round((inf_sec * 1000.0) / max(1, total_frames), 2),
        "allocatedMemoryMb": mem_mb,
        "savedImagesCount": saved_count,
        "pacingSummary": res["pacingSummary"],
        "visualDeadAir": res["visualDeadAir"],
        "keyframes": res["keyframes"],
        "surpriseCurve": res["surpriseCurve"],
    }
    print(json.dumps(output, ensure_ascii=False))


if __name__ == "__main__":
    main()
