#!/usr/bin/env python3
"""Quantize models/midas_small.onnx -> models/midas_small_int8.xml via NNCF + OpenVINO."""
import glob
import time
from pathlib import Path

import cv2
import nncf
import numpy as np
import openvino as ov

REPO = Path(__file__).resolve().parent.parent
SRC_ONNX = REPO / "models" / "midas_small.onnx"
OUT_XML = REPO / "models" / "midas_small_int8.xml"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    flt = rgb.astype(np.float32) / 255.0
    norm = (flt - MEAN) / STD
    return np.transpose(norm, (2, 0, 1))[None, ...]


def build_calibration_samples(n: int = 32):
    samples = []
    # 1) Use real Baylands crops from existing orthomap if available
    ortho_path = REPO / "maps" / "baylands_ortho_ref.jpg"
    if ortho_path.is_file():
        img = cv2.imread(str(ortho_path), cv2.IMREAD_COLOR)
        if img is not None:
            h, w = img.shape[:2]
            rng = np.random.default_rng(42)
            for _ in range(16):
                cw = int(rng.integers(240, min(w, 560)))
                ch = int(cw * 3 / 4)
                if ch >= h:
                    ch = h - 1
                x0 = int(rng.integers(0, max(1, w - cw)))
                y0 = int(rng.integers(0, max(1, h - ch)))
                samples.append(preprocess(img[y0:y0 + ch, x0:x0 + cw]))

    # 2) Use any captured frames under docs/media/yolo_verify/
    for fp in sorted(glob.glob(str(REPO / "docs" / "media" / "yolo_verify" / "*.jpg")))[:8]:
        im = cv2.imread(fp, cv2.IMREAD_COLOR)
        if im is not None:
            samples.append(preprocess(im))

    # 3) Pad with realistic synthetic sky-horizon-tree-grass outdoor frames
    rng = np.random.default_rng(123)
    while len(samples) < n:
        canvas = np.zeros((240, 320, 3), dtype=np.uint8)
        hor = int(rng.integers(75, 130))
        sky = np.array([rng.integers(190, 240), rng.integers(165, 210), rng.integers(125, 175)], dtype=np.float32)
        gnd = np.array([rng.integers(45, 95), rng.integers(85, 145), rng.integers(55, 105)], dtype=np.float32)
        canvas[:hor, :] = np.clip(sky, 0, 255).astype(np.uint8)
        canvas[hor:, :] = np.clip(gnd, 0, 255).astype(np.uint8)
        # Add dark green tree canopy blobs straddling the horizon
        for _ in range(int(rng.integers(2, 6))):
            cx = int(rng.integers(20, 300))
            cy = int(rng.integers(max(20, hor - 45), min(210, hor + 20)))
            rx = int(rng.integers(18, 52))
            ry = int(rng.integers(22, 58))
            col = (int(rng.integers(25, 65)), int(rng.integers(55, 110)), int(rng.integers(30, 70)))
            cv2.ellipse(canvas, (cx, cy), (rx, ry), 0, 0, 360, col, -1)
        samples.append(preprocess(canvas))
    return samples[:n]


def bench(compiled_model, inp_tensor: np.ndarray, iters: int = 20) -> float:
    req = compiled_model.create_infer_request()
    for _ in range(3):
        req.infer([inp_tensor])
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        req.infer([inp_tensor])
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def main() -> None:
    if not SRC_ONNX.is_file():
        raise SystemExit(f"Missing source model: {SRC_ONNX}")

    core = ov.Core()
    print(f"[QUANT] Reading {SRC_ONNX} ...", flush=True)
    model = core.read_model(str(SRC_ONNX))
    inp_name = model.inputs[0].get_any_name()
    print(f"[QUANT] Input '{inp_name}' shape={model.inputs[0].partial_shape}", flush=True)

    samples = build_calibration_samples(32)
    calib_ds = nncf.Dataset(samples, lambda x: {inp_name: x})

    print("[QUANT] Running NNCF INT8 PTQ (preset=PERFORMANCE, subset_size=32) ...", flush=True)
    q_model = nncf.quantize(
        model,
        calib_ds,
        preset=nncf.QuantizationPreset.PERFORMANCE,
        subset_size=32,
    )
    ov.save_model(q_model, str(OUT_XML))
    print(f"[QUANT] Saved {OUT_XML} ({OUT_XML.stat().st_size // 1024} KB xml, "
          f"{OUT_XML.with_suffix('.bin').stat().st_size // 1024} KB bin)", flush=True)

    cfg = {"INFERENCE_NUM_THREADS": 2, "PERFORMANCE_HINT": "LATENCY"}
    fp32_c = core.compile_model(model, "CPU", cfg)
    int8_c = core.compile_model(q_model, "CPU", cfg)
    fp32_ms = bench(fp32_c, samples[0])
    int8_ms = bench(int8_c, samples[0])
    print(f"[BENCH] 2 CPU threads LATENCY p50: FP32={fp32_ms:.1f} ms | INT8={int8_ms:.1f} ms | speedup={fp32_ms / max(0.1, int8_ms):.2f}x", flush=True)


if __name__ == "__main__":
    main()
