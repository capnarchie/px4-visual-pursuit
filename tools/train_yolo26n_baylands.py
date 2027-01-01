#!/usr/bin/env python3
"""Fine-tune YOLO26n (NMS-free) on Baylands target_car frames, quantize to OpenVINO INT8,
and A/B-benchmark latency + detection accuracy vs yolo11s_416_int8.xml.
"""
from pathlib import Path
import time

import cv2
import nncf
import numpy as np
import openvino as ov
from ultralytics import YOLO

REPO = Path("/home/dev/Documents/antigravity/epic-salk")
DS_DIR = Path("/home/dev/.gemini/antigravity/brain/2f7e9ee8-bf14-478a-b3ec-8a256edc778f/scratch/baylands_yolo_ds")
OUT_FP32 = REPO / "models" / "yolo26n_baylands_416_fp32.xml"
OUT_INT8 = REPO / "models" / "yolo26n_baylands_416_int8.xml"
BASE_Y11 = REPO / "models" / "yolo11s_416_int8.xml"
IMGSZ = 416


def letterbox_blob(bgr: np.ndarray, size: int = IMGSZ) -> np.ndarray:
    h, w = bgr.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    pad_x, pad_y = (size - nw) // 2, (size - nh) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.transpose(rgb, (2, 0, 1))[None, ...]


def load_split(split: str) -> list[tuple[np.ndarray, bool]]:
    img_dir = DS_DIR / "images" / split
    lbl_dir = DS_DIR / "labels" / split
    items = []
    for p in sorted(img_dir.glob("*.jpg")):
        img = cv2.imread(str(p))
        if img is None:
            continue
        lbl = lbl_dir / f"{p.stem}.txt"
        is_pos = lbl.exists() and len(lbl.read_text(encoding="utf-8").strip()) > 0
        items.append((letterbox_blob(img, IMGSZ), is_pos))
    return items


def bench_ov(core: ov.Core, xml_path: Path, val_items: list[tuple[np.ndarray, bool]], conf: float = 0.28) -> dict:
    compiled = core.compile_model(str(xml_path), "CPU", {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_NUM_THREADS": 2})
    req = compiled.create_infer_request()
    for b, _ in val_items[:3]:
        req.infer({0: b})

    times = []
    tp = fp = pos_tot = neg_tot = 0
    out_shape = None
    for b, is_pos in val_items:
        t0 = time.perf_counter()
        out = req.infer({0: b})[0]
        times.append((time.perf_counter() - t0) * 1000.0)
        out_shape = out.shape
        if out.ndim == 3 and out.shape[2] == 6:
            # YOLO26 NMS-free [1, 300, 6]: x1, y1, x2, y2, conf, cls
            hit = bool(float(out[0, :, 4].max()) >= conf)
        elif out.ndim == 3 and out.shape[1] == 5:
            # 1-class YOLO [1, 5, N]
            hit = bool(float(out[0, 4, :].max()) >= conf)
        else:
            # COCO YOLO11 [1, 84, N]: car=2, bus=5, truck=7
            scores = out[0, [2, 5, 7], :]
            hit = bool(float(scores.max()) >= conf)
        if is_pos:
            pos_tot += 1
            if hit:
                tp += 1
        else:
            neg_tot += 1
            if hit:
                fp += 1
    arr = np.array(times)
    return {
        "shape": out_shape,
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "tp": tp,
        "pos": pos_tot,
        "fp": fp,
        "neg": neg_tot,
    }


def main() -> int:
    data_yaml = DS_DIR / "data.yaml"
    if not data_yaml.exists():
        raise SystemExit(f"Missing dataset yaml: {data_yaml}")

    print("[TRAIN] Loading yolo26n.pt ...", flush=True)
    model = YOLO("yolo26n.pt")
    run_dir = DS_DIR / "runs"
    model.train(
        data=str(data_yaml),
        imgsz=IMGSZ,
        epochs=35,
        batch=16,
        device="cpu",
        workers=2,
        patience=12,
        project=str(run_dir),
        name="yolo26n_baylands",
        exist_ok=True,
        verbose=False,
        plots=False,
        mosaic=0.8,
        mixup=0.1,
        degrees=18.0,
        scale=0.5,
        fliplr=0.5,
    )
    best_pt = run_dir / "yolo26n_baylands" / "weights" / "best.pt"
    print(f"[TRAIN] Best weights -> {best_pt}", flush=True)

    best = YOLO(str(best_pt))
    metrics = best.val(data=str(data_yaml), imgsz=IMGSZ, device="cpu", plots=False, verbose=False)
    print(
        f"[VAL] mAP50={metrics.box.map50:.3f} mAP50-95={metrics.box.map:.3f} "
        f"P={metrics.box.mp:.3f} R={metrics.box.mr:.3f}",
        flush=True,
    )

    print("[EXPORT] Exporting OpenVINO FP32 ...", flush=True)
    ov_dir = best.export(format="openvino", imgsz=IMGSZ, half=False, simplify=True)
    ov_dir_p = Path(ov_dir)
    xml_src = next(ov_dir_p.glob("*.xml"))
    bin_src = xml_src.with_suffix(".bin")
    OUT_FP32.write_bytes(xml_src.read_bytes())
    OUT_FP32.with_suffix(".bin").write_bytes(bin_src.read_bytes())
    print(f"[EXPORT] Saved FP32 -> {OUT_FP32}", flush=True)

    print("[QUANT] Running NNCF MIXED INT8 quantization ...", flush=True)
    train_items = load_split("train")
    val_items = load_split("val")
    calib_blobs = [b for b, _ in train_items]
    core = ov.Core()
    ov_model = core.read_model(str(OUT_FP32))
    in_name = ov_model.input().get_any_name()
    calib_ds = nncf.Dataset(calib_blobs, lambda item: {in_name: item})
    q_model = nncf.quantize(
        ov_model,
        calib_ds,
        preset=nncf.QuantizationPreset.MIXED,
        subset_size=min(len(calib_blobs), 100),
    )
    ov.save_model(q_model, str(OUT_INT8))
    print(f"[QUANT] Saved INT8 -> {OUT_INT8} ({OUT_INT8.with_suffix('.bin').stat().st_size / 1e6:.2f} MB)", flush=True)

    print("\n=== A/B BENCHMARK (val split, conf=0.28, 2 CPU threads) ===")
    for label, path in [
        ("yolo11s_416_int8 (baseline)", BASE_Y11),
        ("yolo26n_baylands_416_fp32", OUT_FP32),
        ("yolo26n_baylands_416_int8", OUT_INT8),
    ]:
        if not path.exists():
            continue
        r = bench_ov(core, path, val_items, conf=0.28)
        rec = (100.0 * r["tp"] / max(1, r["pos"]))
        fpr = (100.0 * r["fp"] / max(1, r["neg"]))
        print(
            f"{label:28s} shape={str(r['shape']):14s} "
            f"p50={r['p50']:5.1f}ms p95={r['p95']:5.1f}ms "
            f"recall={r['tp']}/{r['pos']} ({rec:5.1f}%) "
            f"FP={r['fp']}/{r['neg']} ({fpr:4.1f}%)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
