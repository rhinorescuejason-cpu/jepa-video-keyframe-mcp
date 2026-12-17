#!/usr/bin/env python3
"""
V-JEPA 2.1 (80M ViT-B, 384px, 24x24 dense patches) Interaction-Aware 9:16 Auto-Reframer
and Dense Spatial Saliency Benchmark vs V-JEPA 2 (326M ViT-L, 256px, 16x16).

Key idea for short-form video:
Traditional 16:9 -> 9:16 auto-reframe only tracks faces. When a creator demos a product,
unboxes an item, draws on a whiteboard, or performs a physical action off-center, face-only
trackers cut off the action. V-JEPA 2.1's Dense Predictive Loss + Deep Self-Supervision
preserves sharp patch-level spatiotemporal semantics across all 24x24=576 patches, enabling
zero-training Interaction-Aware 9:16 virtual camera framing (with cut-aware snap & gimbal
damping + chronic corner-nuisance suppression).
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
VJEPA2_MODEL = "facebook/vjepa2-vitl-fpc64-256"


def pick_device() -> tuple[str, torch.dtype]:
    if torch.backends.mps.is_available():
        return "mps", torch.float16
    if torch.cuda.is_available():
        return "cuda", torch.float16
    return "cpu", torch.float32


def probe_video_dims(video_path: str) -> tuple[int, int, float]:
    ffprobe = shutil.which("ffprobe")
    cmd = [
        ffprobe,
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate",
        "-show_entries", "format=duration",
        "-of", "json",
        video_path,
    ]
    out = json.loads(subprocess.check_output(cmd, text=True))
    st = out["streams"][0]
    w, h = int(st["width"]), int(st["height"])
    dur = float(out["format"]["duration"])
    return w, h, dur


def decode_full_fov_rgb(video_path: str, sample_fps: float, size: int) -> np.ndarray:
    """
    Decode full horizontal field-of-view (NO center crop!) resized to size x size so the
    encoder sees the entire left-to-right 16:9 canvas when computing 9:16 crop targets.
    """
    ffmpeg = shutil.which("ffmpeg")
    cmd = [
        ffmpeg, "-v", "error", "-i", video_path,
        "-vf", f"fps={sample_fps},scale={size}:{size}",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.check_output(cmd)
    fb = size * size * 3
    n = len(raw) // fb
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


def extract_dense_tubelets(
    frames_nhwc: np.ndarray,
    model: Any,
    processor: Any,
    device: str,
    dtype: torch.dtype,
    grid_size: int,
    clip_len: int = 16,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Returns:
      dense_tokens: [M, grid_size, grid_size, D] L2-normalized per-patch embeddings
      scene_div: [M] seam-free global cosine divergence per tubelet (for cut-aware camera snap)
      inf_sec: pure model inference time in seconds
    """
    n_frames = frames_nhwc.shape[0]
    if n_frames % 2 != 0:
        frames_nhwc = np.concatenate([frames_nhwc, frames_nhwc[-1:]], axis=0)
        n_frames = frames_nhwc.shape[0]

    total_t = n_frames // 2
    clip_t = clip_len // 2
    stride_t = max(2, clip_t // 2)
    spatial_n = grid_size * grid_size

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
            h = out.last_hidden_state.float()  # [1, t_steps * spatial_n, D]
            d_dim = h.shape[-1]
            h = h.view(1, t_steps, spatial_n, d_dim)[0]  # [t_steps, spatial_n, D]
            h_ln = F.layer_norm(h, (d_dim,))
            h_norm = F.normalize(h_ln, dim=-1)  # per-patch unit vectors
            pooled = F.normalize(h_ln.mean(dim=1), dim=-1)  # global tubelet vectors

        h_np = h_norm[:valid_t].cpu().numpy().reshape(valid_t, grid_size, grid_size, d_dim)
        p_np = pooled[:valid_t].cpu().numpy()

        if tok_sum is None:
            tok_sum = np.zeros((total_t, grid_size, grid_size, d_dim), dtype=np.float64)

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


def compute_interaction_focus_maps(
    dense_tokens: np.ndarray,
    scene_div: np.ndarray,
    orig_w: int,
    orig_h: int,
) -> dict[str, Any]:
    """
    Compute 2D Interaction Focus Maps [M, G, G] combining:
      1. Spatial Foreground Distinctiveness (cosine distance from frame border/background prototype)
      2. Patch-Level Spatiotemporal Motion Energy (with chronic corner-nuisance frequency suppression)
    Then solve the optimal 9:16 horizontal crop center cx(t) in [0, 1] with cut-aware snap & gimbal damping.
    """
    m, g, _, d = dense_tokens.shape
    # Target 9:16 crop width fraction on the original canvas
    target_aspect = 9.0 / 16.0
    src_aspect = orig_w / max(1.0, float(orig_h))
    crop_w_frac = min(1.0, target_aspect / src_aspect)
    crop_cols = max(1, int(round(crop_w_frac * g)))

    # 1. Per-patch temporal delta (suppressed on hard scene cuts)
    patch_motion = np.zeros((m, g, g), dtype=np.float32)
    cut_flags = np.zeros(m, dtype=bool)
    med_div = float(np.median(scene_div[1:])) if m > 1 else 0.0
    for t in range(1, m):
        is_cut = scene_div[t] > max(0.14, med_div * 2.2)
        cut_flags[t] = is_cut
        if not is_cut:
            sim = np.sum(dense_tokens[t] * dense_tokens[t - 1], axis=-1)
            patch_motion[t] = np.clip(1.0 - sim, 0.0, 2.0)

    # Chronic corner-nuisance suppression: patches that flicker at high frequency in outer corners
    # (blinking clocks, VU meters, watermarks) get downweighted so they never hijack the 9:16 crop.
    if m >= 4:
        med_m = float(np.median(patch_motion[1:]))
        active_freq = np.mean(patch_motion[1:] > max(0.08, med_m * 1.8), axis=0)
        corner_mask = np.zeros((g, g), dtype=bool)
        band = max(2, g // 6)
        corner_mask[:band, :band] = True
        corner_mask[:band, -band:] = True
        corner_mask[-band:, :band] = True
        corner_mask[-band:, -band:] = True
        nuisance_weight = np.where(corner_mask & (active_freq > 0.55), 0.12, 1.0).astype(np.float32)
    else:
        nuisance_weight = np.ones((g, g), dtype=np.float32)

    # 2. Spatial Foreground Distinctiveness vs border background prototype
    fg_saliency = np.zeros((m, g, g), dtype=np.float32)
    border_mask = np.zeros((g, g), dtype=bool)
    border_mask[0, :] = True
    border_mask[-1, :] = True
    border_mask[:, 0] = True
    border_mask[:, -1] = True

    for t in range(m):
        bg_proto = dense_tokens[t][border_mask].mean(axis=0)
        bg_proto = bg_proto / max(float(np.linalg.norm(bg_proto)), 1e-8)
        fg_dist = 1.0 - np.sum(dense_tokens[t] * bg_proto[None, None, :], axis=-1)
        # Keep above-median foreground contrast (zero out flat background)
        fg_saliency[t] = np.maximum(0.0, fg_dist - float(np.median(fg_dist)))

    # Normalize each component per frame so neither dominates arbitrarily
    focus_maps = np.zeros((m, g, g), dtype=np.float32)
    peak_to_mean_list = []
    for t in range(m):
        fg = fg_saliency[t]
        fg_n = fg / max(float(np.percentile(fg, 95)), 1e-6)
        mo = patch_motion[t] * nuisance_weight
        mo_n = mo / max(float(np.percentile(mo, 95)), 1e-6) if float(mo.max()) > 1e-5 else np.zeros_like(mo)
        # 55% semantic foreground + 45% spatiotemporal interaction energy
        comb = np.clip(0.55 * fg_n + 0.45 * mo_n, 0.0, 2.0) * nuisance_weight
        # Subtle vertical prior (avoid pure top ceiling/sky or bottom floor strips)
        y_coords = np.linspace(-1.0, 1.0, g, dtype=np.float32)[:, None]
        y_prior = np.exp(-0.45 * (y_coords ** 2))
        fmap = comb * y_prior
        focus_maps[t] = fmap
        mean_v = float(fmap.mean())
        if mean_v > 1e-6:
            peak_to_mean_list.append(float(fmap.max()) / mean_v)

    # 3. Optimal 9:16 horizontal window per tubelet + cut-aware gimbal smoother
    half_frac = crop_w_frac / 2.0
    raw_cx = np.zeros(m, dtype=np.float64)
    center_capture = []
    jepa_capture = []

    for t in range(m):
        col_energy = focus_maps[t].sum(axis=0)  # [G]
        total_e = float(col_energy.sum()) + 1e-8

        # Slide window of width `crop_cols`
        best_left = 0
        best_e = -1.0
        for left in range(0, g - crop_cols + 1):
            e = float(col_energy[left : left + crop_cols].sum())
            if e > best_e:
                best_e = e
                best_left = left

        cx_norm = (best_left + crop_cols / 2.0) / g
        raw_cx[t] = np.clip(cx_norm, half_frac, 1.0 - half_frac)

        # Center crop energy baseline
        c_left = (g - crop_cols) // 2
        c_e = float(col_energy[c_left : c_left + crop_cols].sum())
        center_capture.append(c_e / total_e)
        jepa_capture.append(best_e / total_e)

    # Gimbal damping with deadband hysteresis + instant snap on scene cuts
    smooth_cx = np.zeros(m, dtype=np.float64)
    smooth_cx[0] = raw_cx[0]
    deadband = 0.04  # ignore <4% jitter
    alpha = 0.42
    for t in range(1, m):
        if cut_flags[t]:
            smooth_cx[t] = raw_cx[t]  # instant snap on scene cut!
        else:
            delta = raw_cx[t] - smooth_cx[t - 1]
            if abs(delta) < deadband:
                smooth_cx[t] = smooth_cx[t - 1]
            else:
                smooth_cx[t] = np.clip(smooth_cx[t - 1] + alpha * delta, half_frac, 1.0 - half_frac)

    # Compute smoothed capture & camera jitter
    smooth_capture = []
    for t in range(m):
        col_energy = focus_maps[t].sum(axis=0)
        total_e = float(col_energy.sum()) + 1e-8
        left = int(np.clip(round(smooth_cx[t] * g - crop_cols / 2.0), 0, g - crop_cols))
        smooth_capture.append(float(col_energy[left : left + crop_cols].sum()) / total_e)

    # Intra-scene jitter (avg frame-to-frame shift excluding cuts)
    shifts = [abs(smooth_cx[t] - smooth_cx[t - 1]) for t in range(1, m) if not cut_flags[t]]

    return {
        "cropWidthFrac": round(crop_w_frac, 4),
        "focusMaps": focus_maps,
        "rawCx": raw_cx,
        "smoothCx": smooth_cx,
        "cutFlags": cut_flags,
        "metrics": {
            "spatialSharpnessPeakToMean": round(float(np.mean(peak_to_mean_list)), 3) if peak_to_mean_list else 0.0,
            "centerCropFocusCapturedPct": round(float(np.mean(center_capture)) * 100.0, 2),
            "jepaRawFocusCapturedPct": round(float(np.mean(jepa_capture)) * 100.0, 2),
            "jepaGimbalFocusCapturedPct": round(float(np.mean(smooth_capture)) * 100.0, 2),
            "focusGainOverCenterPct": round((float(np.mean(smooth_capture)) - float(np.mean(center_capture))) * 100.0, 2),
            "avgGimbalShiftPerStep": round(float(np.mean(shifts)), 4) if shifts else 0.0,
            "sceneSnaps": int(cut_flags.sum()),
        },
    }


def export_reframed_video_and_storyboard(
    video_path: str,
    smooth_cx: np.ndarray,
    focus_maps: np.ndarray,
    sample_fps: float,
    orig_w: int,
    orig_h: int,
    out_mp4: Path,
    out_storyboard: Path,
) -> None:
    """
    Export:
      1. A real 9:16 vertical .mp4 using FFmpeg piece-wise crop segments smoothly following V-JEPA 2.1's gimbal path.
      2. A 6-frame visual proof storyboard PNG showing:
         Original 16:9 + V-JEPA 2.1 Dense Saliency Heatmap + Red (Naive Center Crop) vs Green (V-JEPA 2.1 Crop).
    """
    crop_w = int(round(orig_h * 9.0 / 16.0))
    crop_w = crop_w - (crop_w % 2)  # even for yuv420p
    crop_h = orig_h - (orig_h % 2)

    # Render storyboard from decoded original frames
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
        "V-JEPA 2.1 (80M, 24x24 Dense) Interaction-Aware 9:16 Reframe  |  GREEN = V-JEPA 2.1   RED = Naive Center Crop",
        fill=(240, 244, 248),
    )

    for idx, t_idx in enumerate(picks):
        r, c = divmod(idx, cols)
        f_idx = min(len(frames) - 1, int(t_idx * 2))
        img = Image.fromarray(frames[f_idx]).resize((tile_w, tile_h), Image.Resampling.BILINEAR).convert("RGBA")

        # Upsample 24x24 dense focus map to fiery semi-transparent heatmap overlay
        fmap = focus_maps[t_idx]
        fmax = max(float(fmap.max()), 1e-6)
        fn = np.clip(fmap / fmax, 0.0, 1.0)
        heat = np.zeros((fmap.shape[0], fmap.shape[1], 4), dtype=np.uint8)
        heat[..., 0] = (np.clip(fn * 1.8, 0, 1) * 255).astype(np.uint8)
        heat[..., 1] = (np.clip((fn - 0.35) * 1.8, 0, 1) * 255).astype(np.uint8)
        heat[..., 2] = 20
        heat[..., 3] = (np.clip(fn * 0.65, 0, 0.55) * 255).astype(np.uint8)
        heat_img = Image.fromarray(heat, mode="RGBA").resize((tile_w, tile_h), Image.Resampling.BILINEAR)
        comp = Image.alpha_composite(img, heat_img).convert("RGB")
        cdraw = ImageDraw.Draw(comp)

        cw_px = int(round(tile_h * 9.0 / 16.0))
        # Red dashed-feel box: Naive Center Crop
        red_x0 = (tile_w - cw_px) // 2
        cdraw.rectangle([red_x0, 2, red_x0 + cw_px, tile_h - 3], outline=(239, 68, 68), width=3)

        # Green box: V-JEPA 2.1 Interaction-Aware Crop
        cx_px = int(round(smooth_cx[t_idx] * tile_w))
        gx0 = max(1, min(tile_w - cw_px - 1, cx_px - cw_px // 2))
        cdraw.rectangle([gx0, 2, gx0 + cw_px, tile_h - 3], outline=(34, 197, 94), width=4)

        ox = pad + c * (tile_w + pad)
        oy = header_h + pad + r * (tile_h + 24 + pad)
        canvas.paste(comp, (ox, oy))
        sec = (t_idx * 2) / sample_fps
        draw.text((ox + 2, oy + tile_h + 4), f"t={sec:.1f}s  cx={smooth_cx[t_idx]:.2f} (center=0.50)", fill=(195, 205, 218))

    out_storyboard.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_storyboard)

    # Export actual 9:16 vertical .mp4 using FFmpeg expression interpolating smooth_cx(t)
    # Build piecewise-linear FFmpeg x expression (fast & clean for <=60s clips)
    step_sec = 2.0 / sample_fps
    xs = [int(np.clip(round(cx * orig_w - crop_w / 2.0), 0, orig_w - crop_w)) for cx in smooth_cx]
    # Nest between(t, t0, t1) expression
    expr = str(xs[-1])
    for i in range(len(xs) - 2, -1, -1):
        t0 = i * step_sec
        t1 = (i + 1) * step_sec
        x0, x1 = xs[i], xs[i + 1]
        if abs(x1 - x0) > crop_w * 0.45:
            # Cut snap (step)
            seg = f"{x0}"
        else:
            seg = f"({x0}+({x1}-{x0})*(t-{t0:.3f})/{step_sec:.3f})"
        expr = f"if(lt(t,{t1:.3f}),{seg},{expr})"

    ffmpeg = shutil.which("ffmpeg")
    cmd = [
        ffmpeg, "-v", "error", "-y", "-i", video_path,
        "-vf", f"crop={crop_w}:{crop_h}:'{expr}':0,scale=540:960",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p", "-an",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark V-JEPA 2.1 vs V-JEPA 2 Dense 9:16 Auto-Reframe")
    parser.add_argument("--video", required=True)
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--out-dir", default="benchmarks/cache/reframe_demo")
    args = parser.parse_args()

    vp = str(Path(args.video).resolve())
    orig_w, orig_h, dur = probe_video_dims(vp)
    device, dtype = pick_device()

    # Load V-JEPA 2.1 (80M, 384px, 24x24 dense)
    proc21 = AutoVideoProcessor.from_pretrained(VJEPA21_MODEL, trust_remote_code=True, local_files_only=True)
    mod21 = AutoModel.from_pretrained(VJEPA21_MODEL, dtype=dtype, trust_remote_code=True, local_files_only=True).to(device).eval()
    frames21 = decode_full_fov_rgb(vp, args.fps, size=384)
    # Warmup
    _ = extract_dense_tubelets(frames21[:16], mod21, proc21, device, dtype, grid_size=24)
    dense21, div21, inf21 = extract_dense_tubelets(frames21, mod21, proc21, device, dtype, grid_size=24)
    mem21 = round(torch.mps.current_allocated_memory() / (1024 * 1024), 1) if device == "mps" else None
    res21 = compute_interaction_focus_maps(dense21, div21, orig_w, orig_h)
    del mod21
    if device == "mps":
        torch.mps.empty_cache()

    # Load V-JEPA 2 (326M, 256px, 16x16)
    proc20 = AutoVideoProcessor.from_pretrained(VJEPA2_MODEL, local_files_only=True)
    mod20 = AutoModel.from_pretrained(VJEPA2_MODEL, dtype=dtype, local_files_only=True).to(device).eval()
    frames20 = decode_full_fov_rgb(vp, args.fps, size=256)
    _ = extract_dense_tubelets(frames20[:16], mod20, proc20, device, dtype, grid_size=16)
    dense20, div20, inf20 = extract_dense_tubelets(frames20, mod20, proc20, device, dtype, grid_size=16)
    mem20 = round(torch.mps.current_allocated_memory() / (1024 * 1024), 1) if device == "mps" else None
    res20 = compute_interaction_focus_maps(dense20, div20, orig_w, orig_h)

    out_dir = Path(args.out_dir).resolve()
    out_mp4 = out_dir / (Path(vp).stem + "_vjepa21_916.mp4")
    out_png = out_dir / (Path(vp).stem + "_vjepa21_storyboard.png")
    export_reframed_video_and_storyboard(vp, res21["smoothCx"], res21["focusMaps"], args.fps, orig_w, orig_h, out_mp4, out_png)

    summary = {
        "video": Path(vp).name,
        "origResolution": f"{orig_w}x{orig_h}",
        "durationSec": round(dur, 2),
        "sampleFps": args.fps,
        "framesAnalyzed": int(frames21.shape[0]),
        "device": device,
        "vjepa21_vitb_80m_384": {
            "grid": "24x24 (576 patches)",
            "inferenceSec": round(inf21, 3),
            "msPerFrame": round((inf21 * 1000.0) / max(1, frames21.shape[0]), 2),
            "mpsMemoryMb": mem21,
            **res21["metrics"],
            "exported916Mp4": str(out_mp4),
            "storyboardPng": str(out_png),
        },
        "vjepa2_vitl_326m_256": {
            "grid": "16x16 (256 patches)",
            "inferenceSec": round(inf20, 3),
            "msPerFrame": round((inf20 * 1000.0) / max(1, frames20.shape[0]), 2),
            "mpsMemoryMb": mem20,
            **res20["metrics"],
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
