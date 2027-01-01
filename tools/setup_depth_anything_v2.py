#!/usr/bin/env python3
"""Download, reshape (224x224), INT8-quantize, and benchmark Depth Anything V2 Small."""
import glob
import time
import urllib.request
from pathlib import Path

import cv2
import nncf
import numpy as np
import openvino as ov

REPO = Path(__file__).resolve().parent.parent
URL = "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx"
SRC_ONNX = REPO / "models" / "depth_anything_v2_small.onnx"
OUT_XML = REPO / "models" / "depth_anything_v2_small_int8.xml"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SIZE = 168  # 12 * 14 ViT-S patch multiple (3.2x fewer attention FLOPs than 224x224)


def preprocess(bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(cv2.resize(bgr, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    flt = rgb.astype(np.float32) / 255.0
    norm = (flt - MEAN) / STD
    return np.transpose(norm, (2, 0, 1))[None, ...]


def build_calibration_samples(n: int = 32):
    samples = []
    # Real Baylands FPV frames from v10 verification
    for fp in sorted(glob.glob("/home/dev/.gemini/antigravity/brain/2f7e9ee8-bf14-478a-b3ec-8a256edc778f/scratch/v10_frames/*.jpg")):
        im = cv2.imread(fp, cv2.IMREAD_COLOR)
        if im is not None:
            samples.append(preprocess(im[45:355, 10:415]))

    ortho_path = REPO / "maps" / "baylands_ortho_ref.jpg"
    if ortho_path.is_file():
        img = cv2.imread(str(ortho_path), cv2.IMREAD_COLOR)
        if img is not None:
            h, w = img.shape[:2]
            rng = np.random.default_rng(42)
            for _ in range(12):
                cw = int(rng.integers(240, min(w, 560)))
                ch = min(h - 1, int(cw * 3 / 4))
                x0 = int(rng.integers(0, max(1, w - cw)))
                y0 = int(rng.integers(0, max(1, h - ch)))
                samples.append(preprocess(img[y0:y0 + ch, x0:x0 + cw]))

    for fp in sorted(glob.glob(str(REPO / "docs" / "media" / "yolo_verify" / "*.jpg")))[:8]:
        im = cv2.imread(fp, cv2.IMREAD_COLOR)
        if im is not None:
            samples.append(preprocess(im))

    rng = np.random.default_rng(123)
    while len(samples) < n:
        canvas = np.zeros((240, 320, 3), dtype=np.uint8)
        hor = int(rng.integers(75, 130))
        sky = np.array([rng.integers(190, 240), rng.integers(165, 210), rng.integers(125, 175)], dtype=np.float32)
        gnd = np.array([rng.integers(45, 95), rng.integers(85, 145), rng.integers(55, 105)], dtype=np.float32)
        canvas[:hor, :] = np.clip(sky, 0, 255).astype(np.uint8)
        canvas[hor:, :] = np.clip(gnd, 0, 255).astype(np.uint8)
        for _ in range(int(rng.integers(2, 6))):
            cx = int(rng.integers(20, 300))
            cy = int(rng.integers(max(20, hor - 45), min(210, hor + 20)))
            col = (int(rng.integers(25, 65)), int(rng.integers(55, 110)), int(rng.integers(30, 70)))
            cv2.ellipse(canvas, (cx, cy), (int(rng.integers(18, 52)), int(rng.integers(22, 58))), 0, 0, 360, col, -1)
        samples.append(preprocess(canvas))
    return samples[:n]


def bench(compiled_model, inp_tensor: np.ndarray, iters: int = 15) -> float:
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
    SRC_ONNX.parent.mkdir(parents=True, exist_ok=True)
    if not SRC_ONNX.is_file() or SRC_ONNX.stat().st_size < 10_000_000:
        print(f"[DAV2] Downloading {URL} -> {SRC_ONNX} ...", flush=True)
        urllib.request.urlretrieve(URL, str(SRC_ONNX))
    print(f"[DAV2] ONNX size: {SRC_ONNX.stat().st_size // (1024 * 1024)} MB", flush=True)

    core = ov.Core()
    model = core.read_model(str(SRC_ONNX))
    inp_name = model.inputs[0].get_any_name()
    out_name = model.outputs[0].get_any_name()
    print(f"[DAV2] Input '{inp_name}' shape={model.inputs[0].partial_shape} | Output '{out_name}' shape={model.outputs[0].partial_shape}", flush=True)

    # Reshape to 224x224 (16 x 14 patch multiple for ViT-S)
    print(f"[DAV2] Reshaping input to [1, 3, {SIZE}, {SIZE}] ...", flush=True)
    model.reshape({inp_name: [1, 3, SIZE, SIZE]})
    print(f"[DAV2] Reshaped output shape={model.outputs[0].partial_shape}", flush=True)

    samples = build_calibration_samples(32)
    calib_ds = nncf.Dataset(samples, lambda x: {inp_name: x})

    print("[DAV2] Quantizing via NNCF INT8 (preset=PERFORMANCE, subset_size=32) ...", flush=True)
    q_model = nncf.quantize(
        model,
        calib_ds,
        preset=nncf.QuantizationPreset.PERFORMANCE,
        subset_size=32,
    )
    ov.save_model(q_model, str(OUT_XML))
    print(f"[DAV2] Saved {OUT_XML} ({OUT_XML.stat().st_size // 1024} KB xml, "
          f"{OUT_XML.with_suffix('.bin').stat().st_size // 1024} KB bin)", flush=True)

    for threads in (1, 2):
        cfg = {"INFERENCE_NUM_THREADS": threads, "PERFORMANCE_HINT": "LATENCY"}
        c_int8 = core.compile_model(q_model, "CPU", cfg)
        ms = bench(c_int8, samples[0])
        print(f"[BENCH] DAV2 INT8 {SIZE}x{SIZE} ({threads} CPU thread{'s' if threads > 1 else ''}): {ms:.1f} ms p50", flush=True)

    # Polarity + ground-row affine check on Baylands FPV frames
    c_chk = core.compile_model(q_model, "CPU", {"INFERENCE_NUM_THREADS": 2, "PERFORMANCE_HINT": "LATENCY"})
    req = c_chk.create_infer_request()
    fy, cy = 160.0, 120.0
    for name, alt in [("t12", 7.6), ("t18", 8.3), ("t38", 15.1), ("t50", 12.5)]:
        fp = f"/home/dev/.gemini/antigravity/brain/2f7e9ee8-bf14-478a-b3ec-8a256edc778f/scratch/v10_frames/{name}.jpg"
        im = cv2.imread(fp)
        if im is None:
            continue
        out = np.squeeze(req.infer([preprocess(im[45:355, 10:415])])[0]).astype(np.float32)
        sky_p50 = float(np.median(out[:25, :]))
        gnd_p50 = float(np.median(out[int(out.shape[0] * 0.72):, :]))
        out_r = cv2.resize(out, (320, 240))
        rs, izs = [], []
        for y in range(148, 226, 2):
            ang = np.arctan2(y - cy, fy)
            z_exp = alt / np.sin(ang)
            if 2.0 <= z_exp <= 35.0:
                rs.append(float(np.median(out_r[y, ::4])))
                izs.append(1.0 / z_exp)
        rs, izs = np.array(rs), np.array(izs)
        corr = float(np.corrcoef(rs, izs)[0, 1]) if np.std(rs) > 1e-4 else 0.0
        print(f"[POLARITY] {name} (alt={alt}m): sky_p50={sky_p50:.2f} gnd_p50={gnd_p50:.2f} higher_is_closer={gnd_p50 > sky_p50} gnd_corr={corr:.2f}", flush=True)


if __name__ == "__main__":
    main()
