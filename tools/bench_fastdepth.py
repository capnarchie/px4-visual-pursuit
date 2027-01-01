#!/usr/bin/env python3
"""Quantize FastDepth (224x224 NYU-v2) to INT8 and benchmark speed & outdoor accuracy vs DAV2 Small."""
import glob
import time
from pathlib import Path

import cv2
import nncf
import numpy as np
import openvino as ov

REPO = Path(__file__).resolve().parent.parent
FD_ONNX = REPO / "models" / "fastdepth.onnx"
FD_XML = REPO / "models" / "fastdepth_int8.xml"
DAV2_XML = REPO / "models" / "depth_anything_v2_small_int8.xml"
OUT_PNG = Path("/home/dev/.gemini/antigravity/brain/2f7e9ee8-bf14-478a-b3ec-8a256edc778f/scratch/fastdepth_vs_dav2.png")
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def prep_nchw(bgr: np.ndarray, size: int) -> np.ndarray:
    rgb = cv2.cvtColor(cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    flt = rgb.astype(np.float32) / 255.0
    norm = (flt - MEAN) / STD
    return np.transpose(norm, (2, 0, 1))[None, ...]


def prep_fd(bgr: np.ndarray, h: int, w: int, is_nhwc: bool, scale01: bool = True) -> np.ndarray:
    rgb = cv2.cvtColor(cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32)
    if scale01:
        rgb = rgb / 255.0
    if is_nhwc:
        return rgb[None, ...]
    return np.transpose(rgb, (2, 0, 1))[None, ...]


def bench(cm, x: np.ndarray, iters: int = 25) -> float:
    req = cm.create_infer_request()
    for _ in range(5):
        req.infer([x])
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        req.infer([x])
        ts.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(ts))


def colorize(d: np.ndarray, invert_for_vis: bool = False) -> np.ndarray:
    v = d.astype(np.float32).copy()
    lo, hi = np.percentile(v, 2), np.percentile(v, 98)
    n = np.clip((v - lo) / max(1e-5, hi - lo), 0.0, 1.0)
    if invert_for_vis:
        n = 1.0 - n
    return cv2.applyColorMap((n * 255).astype(np.uint8), cv2.COLORMAP_TURBO)


def main() -> None:
    core = ov.Core()
    model = core.read_model(str(FD_ONNX))
    inp = model.inputs[0]
    out = model.outputs[0]
    ishape = [int(d.get_length()) for d in inp.partial_shape]
    oshape = [int(d.get_length()) if d.is_static else -1 for d in out.partial_shape]
    is_nhwc = (ishape[-1] == 3)
    h, w = (ishape[1], ishape[2]) if is_nhwc else (ishape[2], ishape[3])
    print(f"[FD] Input '{inp.get_any_name()}' shape={ishape} ({'NHWC' if is_nhwc else 'NCHW'}) | Output shape={oshape}", flush=True)

    # Check whether [0,1] RGB produces sensible metric range on Baylands FPV
    c_fp32_2 = core.compile_model(model, "CPU", {"INFERENCE_NUM_THREADS": 2, "PERFORMANCE_HINT": "LATENCY"})
    t18_full = cv2.imread("/home/dev/.gemini/antigravity/brain/2f7e9ee8-bf14-478a-b3ec-8a256edc778f/scratch/v10_frames/t18.jpg")
    t18_fpv = t18_full[45:355, 10:415]
    r01 = np.squeeze(c_fp32_2.create_infer_request().infer([prep_fd(t18_fpv, h, w, is_nhwc, True)])[0])
    r255 = np.squeeze(c_fp32_2.create_infer_request().infer([prep_fd(t18_fpv, h, w, is_nhwc, False)])[0])
    print(f"[FD] [0,1] out range: [{r01.min():.2f}, {r01.max():.2f}] med={np.median(r01):.2f}", flush=True)
    print(f"[FD] [0,255] out range: [{r255.min():.2f}, {r255.max():.2f}] med={np.median(r255):.2f}", flush=True)

    # Quantize with 32 Baylands samples (using [0,1] RGB, standard MIT FastDepth transform)
    frames = []
    for fp in sorted(glob.glob("/home/dev/.gemini/antigravity/brain/2f7e9ee8-bf14-478a-b3ec-8a256edc778f/scratch/v10_frames/*.jpg")):
        im = cv2.imread(fp)
        if im is not None:
            frames.append(prep_fd(im[45:355, 10:415], h, w, is_nhwc, True))
    ortho = cv2.imread(str(REPO / "maps" / "baylands_ortho_ref.jpg"))
    rng = np.random.default_rng(7)
    while len(frames) < 32:
        ch, cw = 300, 400
        y0 = int(rng.integers(0, ortho.shape[0] - ch))
        x0 = int(rng.integers(0, ortho.shape[1] - cw))
        frames.append(prep_fd(ortho[y0:y0 + ch, x0:x0 + cw], h, w, is_nhwc, True))

    inp_name = inp.get_any_name()
    q_model = nncf.quantize(model, nncf.Dataset(frames[:32], lambda x: {inp_name: x}), preset=nncf.QuantizationPreset.PERFORMANCE, subset_size=32)
    ov.save_model(q_model, str(FD_XML))
    print(f"[FD] Saved {FD_XML} ({FD_XML.stat().st_size // 1024} KB xml, {FD_XML.with_suffix('.bin').stat().st_size // 1024} KB bin)", flush=True)

    for threads in (1, 2):
        cfg = {"INFERENCE_NUM_THREADS": threads, "PERFORMANCE_HINT": "LATENCY"}
        fp32_ms = bench(core.compile_model(model, "CPU", cfg), frames[0])
        int8_ms = bench(core.compile_model(q_model, "CPU", cfg), frames[0])
        print(f"[BENCH] FastDepth {h}x{w} ({threads} thread{'s' if threads>1 else ''}): FP32={fp32_ms:.2f} ms | INT8={int8_ms:.2f} ms", flush=True)

    # Outdoor accuracy check on t12, t18, t38, t50
    fd_req = core.compile_model(q_model, "CPU", {"INFERENCE_NUM_THREADS": 2}).create_infer_request()
    dav2_req = core.compile_model(core.read_model(str(DAV2_XML)), "CPU", {"INFERENCE_NUM_THREADS": 2}).create_infer_request()
    fy, cy = 160.0, 120.0
    rows = []
    for name, alt in [("t12", 7.6), ("t18", 8.3), ("t38", 15.1), ("t50", 12.5)]:
        im = cv2.imread(f"/home/dev/.gemini/antigravity/brain/2f7e9ee8-bf14-478a-b3ec-8a256edc778f/scratch/v10_frames/{name}.jpg")
        fpv = im[45:355, 10:415]
        fd_d = np.squeeze(fd_req.infer([prep_fd(fpv, h, w, is_nhwc, True)])[0]).astype(np.float32)
        sky_p50 = float(np.median(fd_d[:25, :]))
        gnd_p50 = float(np.median(fd_d[int(fd_d.shape[0] * 0.72):, :]))
        dr = cv2.resize(fd_d, (320, 240))
        rs, zs, izs = [], [], []
        for y in range(148, 226, 2):
            ang = np.arctan2(y - cy, fy)
            z_exp = alt / np.sin(ang)
            if 2.0 <= z_exp <= 35.0:
                rs.append(float(np.median(dr[y, ::4])))
                zs.append(z_exp)
                izs.append(1.0 / z_exp)
        corr_z = float(np.corrcoef(rs, zs)[0, 1]) if np.std(rs) > 1e-4 else 0.0
        corr_iz = float(np.corrcoef(rs, izs)[0, 1]) if np.std(rs) > 1e-4 else 0.0
        print(f"[OUTDOOR] {name} (alt={alt}m): sky_p50={sky_p50:.2f}m gnd_p50={gnd_p50:.2f}m corr(d,Z)={corr_z:.2f} corr(d,1/Z)={corr_iz:.2f}", flush=True)

        if name in ("t18", "t38"):
            dv = np.squeeze(dav2_req.infer([prep_nchw(fpv, 168)])[0]).astype(np.float32)
            p1 = cv2.resize(fpv, (320, 240))
            p2 = colorize(cv2.resize(dv, (320, 240)), invert_for_vis=False)
            p3 = colorize(cv2.resize(fd_d, (320, 240)), invert_for_vis=True)
            for p, txt in [(p1, f"{name} Baylands FPV"), (p2, "DAV2 Small 168x168 INT8"), (p3, f"FastDepth NYU {h}x{w} INT8")]:
                cv2.rectangle(p, (0, 0), (320, 24), (18, 18, 18), -1)
                cv2.putText(p, txt, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1, cv2.LINE_AA)
            rows.append(np.hstack([p1, p2, p3]))

    cv2.imwrite(str(OUT_PNG), np.vstack(rows))
    print(f"[SAVED] {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()
