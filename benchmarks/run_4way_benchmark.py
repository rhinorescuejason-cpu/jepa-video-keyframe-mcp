#!/usr/bin/env python3
"""
Reproducible 4-way real-video benchmark on Apple Silicon / CUDA / CPU:
  1. FFmpeg scdet (pixel-level scene detection)
  2. Google SigLIP (google/siglip-base-patch16-224, frame-by-frame vision encoder)
  3. Fast-Patch EMA (jepa-video-keyframe-mcp v0.1 zero-dep Node.js CPU router)
  4. Meta V-JEPA 2 (facebook/vjepa2-vitl-fpc64-256, 326M 3D spatiotemporal encoder + optional predictor)

Builds 3 reproducible real-world test videos with exact millisecond ground-truth boundaries
from the downloaded Kinetics-mini real video clips in benchmarks/cache/clips/.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModel, AutoVideoProcessor, SiglipVisionModel

ROOT = Path(__file__).resolve().parent.parent
CLIPS_DIR = ROOT / "benchmarks" / "cache" / "clips"
OUT_DIR = ROOT / "benchmarks" / "cache" / "suites"
sys.path.insert(0, str(ROOT / "python"))

from vjepa_worker import compute_vjepa_embeddings, decode_video_rgb, detect_keyframes_and_pacing, pick_device


def build_test_suites() -> list[dict[str, Any]]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clips = sorted(CLIPS_DIR.glob("*.mp4"))
    if len(clips) < 5:
        raise RuntimeError(f"Expected >=5 clips in {CLIPS_DIR}, found {len(clips)}")
    clips = clips[:5]
    n_clips = len(clips)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found")

    suites: list[dict[str, Any]] = []

    # Suite 1: 50s real multi-scene video (5 x 10s real Kinetics clips, exact cuts at 10, 20, 30, 40s)
    s1 = OUT_DIR / "suite1_real_multiscene_50s.mp4"
    if not s1.exists():
        inputs = []
        filters = []
        for idx, c in enumerate(clips):
            inputs += ["-i", str(c)]
            filters.append(f"[{idx}:v]trim=duration=10,setpts=PTS-STARTPTS,fps=15,scale=480:270:force_original_aspect_ratio=increase,crop=480:270,setsar=1[v{idx}]")
        concat = "".join(f"[v{i}]" for i in range(n_clips)) + f"concat=n={n_clips}:v=1:a=0[vout]"
        cmd = [ffmpeg, "-v", "error", "-y", *inputs, "-filter_complex", ";".join(filters + [concat]), "-map", "[vout]", "-pix_fmt", "yuv420p", str(s1)]
        subprocess.run(cmd, check=True)
    suites.append({
        "id": "suite1_real_multiscene",
        "label": "Real 50s Multi-Scene Action Footage (5 Kinetics clips)",
        "path": s1,
        "durationSec": 50.0,
        "gtCuts": [10.0, 20.0, 30.0, 40.0],
    })

    # Suite 2: Same 50s real footage + harsh creator nuisance (exposure flicker + blinking corner clock + oscillating VU bar)
    s2 = OUT_DIR / "suite2_real_nuisance_flicker_50s.mp4"
    if not s2.exists():
        vf = (
            "eq=brightness='0.10*sin(2*PI*t/2.5)':eval=frame,"
            "drawbox=x=405:y=10:w=65:h=26:color=black@0.8:t=fill,"
            "drawbox=x=410:y=14:w=55:h=18:color=yellow@0.9:t=fill:enable='lt(mod(t,1.0),0.5)',"
            "drawbox=x=410:y=14:w=55:h=18:color=blue@0.9:t=fill:enable='gte(mod(t,1.0),0.5)',"
            "drawbox=x=420:y=170:w=42:h=85:color=black@0.75:t=fill,"
            "drawbox=x=426:y=195:w=30:h=55:color=lime@0.9:t=fill:enable='lt(mod(t*3,1.0),0.5)'"
        )
        cmd = [ffmpeg, "-v", "error", "-y", "-i", str(s1), "-vf", vf, "-pix_fmt", "yuv420p", str(s2)]
        subprocess.run(cmd, check=True)
    suites.append({
        "id": "suite2_real_nuisance_flicker",
        "label": "Real 50s Footage + Auto-Exposure Flicker + Clock + VU Meter",
        "path": s2,
        "durationSec": 50.0,
        "gtCuts": [10.0, 20.0, 30.0, 40.0],
    })

    # Suite 3: 44s Smooth Cross-Dissolves (1.5s xfade between 5 real clips — classic FFmpeg scdet killer!)
    s3 = OUT_DIR / "suite3_real_dissolves_44s.mp4"
    if not s3.exists():
        inputs = []
        filters = []
        for idx, c in enumerate(clips):
            inputs += ["-i", str(c)]
            filters.append(f"[{idx}:v]trim=duration=10,setpts=PTS-STARTPTS,fps=15,scale=480:270:force_original_aspect_ratio=increase,crop=480:270,setsar=1,format=yuv420p[v{idx}]")
        prev = "v0"
        offsets = [8.5, 17.0, 25.5, 34.0]
        for k, off in enumerate(offsets, 1):
            out_lbl = "vout" if k == len(offsets) else f"xf{k}"
            filters.append(f"[{prev}][v{k}]xfade=transition=fade:duration=1.5:offset={off}[{out_lbl}]")
            prev = out_lbl
        cmd = [ffmpeg, "-v", "error", "-y", *inputs, "-filter_complex", ";".join(filters), "-map", "[vout]", "-pix_fmt", "yuv420p", str(s3)]
        subprocess.run(cmd, check=True)
    suites.append({
        "id": "suite3_real_dissolves",
        "label": "Real 44s Smooth 1.5s Cross-Dissolves (FFmpeg scdet Killer)",
        "path": s3,
        "durationSec": 44.0,
        "gtCuts": [9.25, 17.75, 26.25, 34.75],
    })

    return suites


def score_detections(pred_times: list[float], gt_cuts: list[float], tol_sec: float = 2.0) -> dict[str, Any]:
    # Ignore opening frame near t <= 1.5s
    cuts = [t for t in pred_times if t > 1.5]
    matched_gt = set()
    tp = 0
    fp = 0
    for pt in cuts:
        best_i = None
        best_d = 1e9
        for i, gt in enumerate(gt_cuts):
            if i in matched_gt:
                continue
            d = abs(pt - gt)
            if d <= tol_sec and d < best_d:
                best_d = d
                best_i = i
        if best_i is not None:
            matched_gt.add(best_i)
            tp += 1
        else:
            fp += 1
    fn = len(gt_cuts) - tp
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / len(gt_cuts) if gt_cuts else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "detectedCount": len(cuts),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 3),
        "recall": round(rec, 3),
        "f1": round(f1, 3),
        "detectedTimes": [round(t, 2) for t in cuts],
    }


def run_ffmpeg_scdet(video_path: Path, threshold: float = 10.0) -> tuple[list[float], float]:
    t0 = time.perf_counter()
    cmd = ["ffmpeg", "-v", "info", "-i", str(video_path), "-vf", f"scdet=t={threshold}", "-f", "null", "-"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    times = [0.0]
    for m in re.finditer(r"lavfi\.scd\.time:\s*([0-9.]+)", proc.stderr):
        times.append(float(m.group(1)))
    return times, dt


def run_fast_patch_node(video_path: Path, fps: float = 1.0) -> tuple[list[float], float, dict[str, Any]]:
    t0 = time.perf_counter()
    cmd = ["node", str(ROOT / "bin" / "jepa-video-keyframe-mcp.mjs"), "extract", "--video", str(video_path), "--fps", str(fps), "--sensitivity", "balanced"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    dt = time.perf_counter() - t0
    data = json.loads(proc.stdout)
    times = [kf["timestampSec"] for kf in data.get("keyframes", [])]
    return times, dt, data


def run_siglip(video_path: Path, siglip_model: Any, siglip_proc: Any, device: str, dtype: torch.dtype, fps: float = 1.0) -> tuple[list[float], float]:
    frames = decode_video_rgb(str(video_path), fps, size=224)
    t0 = time.perf_counter()
    vecs = []
    batch_size = 16
    with torch.no_grad():
        for i in range(0, len(frames), batch_size):
            batch = list(frames[i : i + batch_size])
            inputs = siglip_proc(images=batch, return_tensors="pt")
            pv = inputs["pixel_values"].to(device=device, dtype=dtype)
            out = siglip_model(pixel_values=pv)
            emb = F.normalize(out.pooler_output.float(), dim=-1)
            vecs.append(emb.cpu().numpy())
    if device == "mps":
        torch.mps.synchronize()
    dt = time.perf_counter() - t0
    vecs_np = np.concatenate(vecs, axis=0)
    divs = np.zeros(len(vecs_np))
    for i in range(1, len(vecs_np)):
        divs[i] = max(0.0, 1.0 - float(np.dot(vecs_np[i], vecs_np[i - 1])))
    med = float(np.median(divs[1:]))
    mad = float(np.median(np.abs(divs[1:] - med)))
    std = max(1.4826 * mad, float(np.std(divs[1:])) * 0.35, 0.02)
    z = (divs - med) / std
    times = [0.0]
    last_t = 0.0
    for i in range(1, len(divs)):
        t = i / fps
        is_peak = (i == len(divs) - 1 or divs[i] >= divs[i + 1]) and (divs[i] >= divs[i - 1])
        if is_peak and (t - last_t) >= 1.5 and ((divs[i] >= 0.14 and z[i] >= 2.3) or divs[i] >= 0.28):
            times.append(t)
            last_t = t
    return times, dt


def run_vjepa2(video_path: Path, vjepa_model: Any, vjepa_proc: Any, device: str, dtype: torch.dtype, fps: float = 1.0, use_predictor: bool = False) -> tuple[list[float], float, dict[str, Any]]:
    frames = decode_video_rgb(str(video_path), fps, size=256)
    t0 = time.perf_counter()
    vecs, f_idx, in_win_div, pred_err = compute_vjepa_embeddings(
        frames, vjepa_model, vjepa_proc, device=device, dtype=dtype, clip_len=16, use_predictor=use_predictor
    )
    if device == "mps":
        torch.mps.synchronize()
    dt = time.perf_counter() - t0
    res = detect_keyframes_and_pacing(vecs, f_idx, in_win_div, pred_err, sample_fps=fps, sensitivity="balanced", min_gap_sec=1.5)
    times = [kf["timestampSec"] for kf in res["keyframes"]]
    return times, dt, res


def main() -> None:
    device, dtype = pick_device("auto")
    suites = build_test_suites()
    print(f"Device: {device} ({dtype}); Suites: {len(suites)}", file=sys.stderr)

    print("Loading SigLIP vision encoder...", file=sys.stderr)
    siglip_proc = AutoImageProcessor.from_pretrained("google/siglip-base-patch16-224")
    siglip_model = SiglipVisionModel.from_pretrained("google/siglip-base-patch16-224", dtype=dtype).to(device).eval()

    print("Loading Meta V-JEPA 2 ViT-L (326M)...", file=sys.stderr)
    vjepa_proc = AutoVideoProcessor.from_pretrained("facebook/vjepa2-vitl-fpc64-256", local_files_only=True)
    vjepa_model = AutoModel.from_pretrained("facebook/vjepa2-vitl-fpc64-256", dtype=dtype, local_files_only=True).to(device).eval()

    # Warmup MPS kernels
    _ = run_siglip(suites[0]["path"], siglip_model, siglip_proc, device, dtype, fps=1.0)
    _ = run_vjepa2(suites[0]["path"], vjepa_model, vjepa_proc, device, dtype, fps=1.0, use_predictor=False)

    report: dict[str, Any] = {"device": device, "dtype": str(dtype), "suites": []}

    for s in suites:
        vp = s["path"]
        gt = s["gtCuts"]
        row: dict[str, Any] = {"id": s["id"], "label": s["label"], "durationSec": s["durationSec"], "gtCuts": gt, "methods": {}}

        t_ff, dt_ff = run_ffmpeg_scdet(vp, threshold=10.0)
        row["methods"]["ffmpeg_scdet"] = {**score_detections(t_ff, gt), "wallSec": round(dt_ff, 3)}

        t_fp, dt_fp, _ = run_fast_patch_node(vp, fps=1.0)
        row["methods"]["fast_patch_v01"] = {**score_detections(t_fp, gt), "wallSec": round(dt_fp, 3)}

        t_sig, dt_sig = run_siglip(vp, siglip_model, siglip_proc, device, dtype, fps=1.0)
        row["methods"]["siglip_base_224"] = {**score_detections(t_sig, gt), "wallSec": round(dt_sig, 3)}

        t_vj, dt_vj, vj_res = run_vjepa2(vp, vjepa_model, vjepa_proc, device, dtype, fps=1.0, use_predictor=False)
        row["methods"]["vjepa2_vitl_enc"] = {
            **score_detections(t_vj, gt),
            "wallSec": round(dt_vj, 3),
            "msPerFrame": round((dt_vj * 1000.0) / max(1, s["durationSec"]), 2),
            "deadAirSegments": len(vj_res["visualDeadAir"]),
        }

        t_vjp, dt_vjp, _ = run_vjepa2(vp, vjepa_model, vjepa_proc, device, dtype, fps=1.0, use_predictor=True)
        row["methods"]["vjepa2_vitl_predictor"] = {
            **score_detections(t_vjp, gt),
            "wallSec": round(dt_vjp, 3),
            "msPerFrame": round((dt_vjp * 1000.0) / max(1, s["durationSec"]), 2),
        }

        report["suites"].append(row)

    out_json = ROOT / "benchmarks" / "benchmark_4way_m4max_20261217.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
