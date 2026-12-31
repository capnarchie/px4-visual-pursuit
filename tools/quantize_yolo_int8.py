#!/usr/bin/env python3
"""Quantize OpenVINO YOLO11s FP32 -> INT8 using NNCF calibrated on real Gazebo target frames."""

import argparse
from pathlib import Path
import time

import cv2
import nncf
import numpy as np
import openvino as ov


def letterbox_blob(bgr: np.ndarray, size: int = 416) -> np.ndarray:
    h, w = bgr.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    pad_x, pad_y = (size - nw) // 2, (size - nh) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.transpose(rgb, (2, 0, 1))[None, ...]


def load_images(dirs: list[Path], size: int = 416) -> list[np.ndarray]:
    blobs = []
    for d in dirs:
        if not d.exists():
            continue
        for p in sorted(list(d.glob("*.jpg")) + list(d.glob("*.png"))):
            img = cv2.imread(str(p))
            if img is not None:
                blobs.append(letterbox_blob(img, size))
    return blobs


def bench_model(core: ov.Core, model_path: Path, blobs: list[np.ndarray], conf: float = 0.45):
    compiled = core.compile_model(str(model_path), "CPU", {"PERFORMANCE_HINT": "LATENCY"})
    req = compiled.create_infer_request()
    # Warmup
    for b in blobs[:3]:
        req.infer({0: b})
    times = []
    det_frames = 0
    for b in blobs:
        t0 = time.perf_counter()
        out = req.infer({0: b})[0]
        times.append((time.perf_counter() - t0) * 1000.0)
        # rows 4..83 class scores; vehicle IDs car=2, bus=5, truck=7
        scores = out[0, [2, 5, 7], :]
        if float(scores.max()) >= conf:
            det_frames += 1
    arr = np.array(times)
    return {
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "det_frames": det_frames,
        "total": len(blobs),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp32", default="/home/dev/Documents/antigravity/epic-salk/models/yolo11s_416_fp32.xml")
    parser.add_argument("--out", default="/home/dev/Documents/antigravity/epic-salk/models/yolo11s_416_int8.xml")
    parser.add_argument("--calib-dir", action="append", required=True)
    args = parser.parse_args()

    blobs = load_images([Path(d) for d in args.calib_dir], size=416)
    if len(blobs) < 8:
        raise SystemExit(f"Need >= 8 calibration images, found {len(blobs)}")
    print(f"Loaded {len(blobs)} calibration frames.")

    core = ov.Core()
    model = core.read_model(args.fp32)
    input_name = model.input().get_any_name()
    calib_ds = nncf.Dataset(blobs, lambda item: {input_name: item})

    print("Running NNCF MIXED INT8 quantization...")
    q_model = nncf.quantize(
        model,
        calib_ds,
        preset=nncf.QuantizationPreset.MIXED,
        subset_size=min(len(blobs), 80),
    )
    ov.save_model(q_model, args.out)
    print(f"Saved INT8 model -> {args.out}")

    fp32_m = bench_model(core, Path(args.fp32), blobs)
    int8_m = bench_model(core, Path(args.out), blobs)
    print(f"FP32: p50={fp32_m['p50']:.1f}ms p95={fp32_m['p95']:.1f}ms det={fp32_m['det_frames']}/{fp32_m['total']}")
    print(f"INT8: p50={int8_m['p50']:.1f}ms p95={int8_m['p95']:.1f}ms det={int8_m['det_frames']}/{int8_m['total']}")
    print(f"Speedup: {fp32_m['p50'] / max(0.1, int8_m['p50']):.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
