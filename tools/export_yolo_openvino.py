#!/usr/bin/env python3
"""
Export off-the-shelf pretrained YOLO11n to static ONNX and OpenVINO IR (FP32).

Usage (from repo root):
    .venv-ml/bin/python tools/export_yolo_openvino.py
    .venv-ml/bin/python tools/export_yolo_openvino.py --imgsz 320 --out-dir models
"""

import argparse
import os
import shutil
from pathlib import Path

import openvino as ov
from ultralytics import YOLO


def export_model(weights: str, imgsz: int, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[1/3] Loading pretrained model: {weights}")
    model = YOLO(weights)

    print(f"[2/3] Exporting static ONNX (imgsz={imgsz}x{imgsz}, opset=12, simplify=True)...")
    onnx_path = Path(
        model.export(
            format="onnx",
            imgsz=imgsz,
            dynamic=False,
            simplify=False,
            opset=12,
        )
    )
    target_onnx = out_dir / f"{Path(weights).stem}_{imgsz}.onnx"
    if onnx_path.resolve() != target_onnx.resolve():
        shutil.move(str(onnx_path), str(target_onnx))
    print(f"      Saved ONNX: {target_onnx}")

    print("[3/3] Converting ONNX -> OpenVINO IR (FP32, static shape)...")
    core = ov.Core()
    ov_model = core.read_model(str(target_onnx))
    ov_xml = out_dir / f"{Path(weights).stem}_{imgsz}_fp32.xml"
    ov.save_model(ov_model, str(ov_xml), compress_to_fp16=False)
    print(f"      Saved OpenVINO IR: {ov_xml}")
    print(f"                         {ov_xml.with_suffix('.bin')}")

    # Print tensor contract for C++ OpenVINO node
    print("\n--- OpenVINO Model Contract (for pursuit_detector C++) ---")
    for inp in ov_model.inputs:
        print(f"  Input : {inp.get_any_name()} | shape={list(inp.get_shape())} | type={inp.get_element_type()}")
    for out in ov_model.outputs:
        print(f"  Output: {out.get_any_name()} | shape={list(out.get_shape())} | type={out.get_element_type()}")

    # Also verify CPU compilation works
    compiled = core.compile_model(ov_model, "CPU")
    print(f"  CPU compile check: OK (devices available: {core.available_devices})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export YOLO11n to static ONNX + OpenVINO FP32")
    parser.add_argument("--weights", default="yolo11n.pt", help="Ultralytics weights name/path")
    parser.add_argument("--imgsz", type=int, default=416, help="Static square input size (e.g. 320, 416, 640)")
    parser.add_argument("--out-dir", type=Path, default=Path("models"), help="Output directory")
    args = parser.parse_args()

    export_model(args.weights, args.imgsz, args.out_dir)


if __name__ == "__main__":
    main()
