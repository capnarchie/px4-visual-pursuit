#!/usr/bin/env python3
"""
Quick verification script for Week 4 Step 3:
Run the exported OpenVINO FP32 YOLO11n model on a rosbag or video file,
report vehicle detection rate (COCO car=2, truck=7, bus=5), latency stats,
and save annotated sample frames for visual sanity checking.

Usage:
    # Run against an MP4 exported from a bag (no ROS env needed):
    .venv-ml/bin/python tools/verify_yolo_bag.py bags/my_test_bag.mp4

    # Or pass a rosbag folder directly (source ROS 2 first):
    source /opt/ros/kilted/setup.bash
    .venv-ml/bin/python tools/verify_yolo_bag.py bags/my_test_bag
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import openvino as ov

VEHICLE_CLASSES = {2: "car", 5: "bus", 7: "truck"}


def letterbox(img: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    h, w = img.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    pad_x = (size - nw) // 2
    pad_y = (size - nh) // 2
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    return canvas, scale, (pad_x, pad_y)


def decode_yolov8_v11(
    output: np.ndarray,
    img_shape: tuple[int, int],
    scale: float,
    pad: tuple[int, int],
    conf_thresh: float,
    iou_thresh: float,
):
    """Decode [1, 84, N] YOLO11 output tensor into vehicle boxes."""
    preds = np.squeeze(output).T  # [N, 84]
    cx, cy, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    cls_scores = preds[:, 4:]
    cls_ids = np.argmax(cls_scores, axis=1)
    confs = cls_scores[np.arange(len(cls_ids)), cls_ids]

    mask = (confs >= conf_thresh) & np.isin(cls_ids, list(VEHICLE_CLASSES.keys()))
    if not np.any(mask):
        return []

    cx, cy, bw, bh = cx[mask], cy[mask], bw[mask], bh[mask]
    cls_ids, confs = cls_ids[mask], confs[mask]

    pad_x, pad_y = pad
    x1 = (cx - bw / 2 - pad_x) / scale
    y1 = (cy - bh / 2 - pad_y) / scale
    w = bw / scale
    h = bh / scale

    ih, iw = img_shape
    x1 = np.clip(x1, 0, iw)
    y1 = np.clip(y1, 0, ih)
    w = np.clip(w, 0, iw - x1)
    h = np.clip(h, 0, ih - y1)

    boxes = np.stack([x1, y1, w, h], axis=1).tolist()
    idxs = cv2.dnn.NMSBoxes(boxes, confs.tolist(), conf_thresh, iou_thresh)
    results = []
    if len(idxs) > 0:
        for i in np.array(idxs).flatten():
            results.append((boxes[i], int(cls_ids[i]), float(confs[i])))
    return results


def iter_frames_from_video(path: Path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        sys.exit(f"Error: Could not open video {path}")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield frame
    cap.release()


def iter_frames_from_bag(bag_path: Path, topic_name: str):
    try:
        import cv_bridge
        import rosbag2_py
        from rclpy.serialization import deserialize_message
        from sensor_msgs.msg import Image
    except ImportError as e:
        sys.exit(
            f"ROS 2 Python packages not found ({e}).\n"
            "Either pass an MP4 video, or run:\n"
            "  source /opt/ros/kilted/setup.bash\n"
            "  python3 tools/bag_to_video.py bags/<name> /tmp/test.mp4\n"
            "  .venv-ml/bin/python tools/verify_yolo_bag.py /tmp/test.mp4"
        )

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag_path), storage_id="mcap"),
        rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"),
    )
    bridge = cv_bridge.CvBridge()
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == topic_name:
            msg = deserialize_message(data, Image)
            yield bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify OpenVINO YOLO11n on Gazebo bag/video")
    parser.add_argument("input", type=Path, help="Path to MP4 video or rosbag directory")
    parser.add_argument("--model", type=Path, default=Path("models/yolo11n_416_fp32.xml"))
    parser.add_argument("--topic", default="/camera/image_raw")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--save-samples", type=int, default=12)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/media/yolo_verify"))
    args = parser.parse_args()

    if not args.model.exists():
        sys.exit(f"Model not found: {args.model}. Run tools/export_yolo_openvino.py first.")

    core = ov.Core()
    ov_model = core.read_model(str(args.model))
    imgsz = int(ov_model.inputs[0].get_shape()[2])
    compiled = core.compile_model(ov_model, "CPU")
    infer_req = compiled.create_infer_request()

    frames = (
        iter_frames_from_bag(args.input, args.topic)
        if args.input.is_dir()
        else iter_frames_from_video(args.input)
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    detected_frames = 0
    total_boxes = 0
    latencies_ms = []
    saved = 0
    confs_all = []

    for frame in frames:
        if total >= args.max_frames:
            break
        lb, scale, pad = letterbox(frame, imgsz)
        rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...]

        t0 = time.perf_counter()
        output = infer_req.infer({0: blob})[0]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        dets = decode_yolov8_v11(output, frame.shape[:2], scale, pad, args.conf, args.iou)
        if dets:
            detected_frames += 1
            total_boxes += len(dets)
            confs_all.extend(c for _, _, c in dets)

        if saved < args.save_samples and (total % max(1, args.max_frames // args.save_samples) == 0):
            vis = frame.copy()
            for (x, y, w, h), cls_id, conf in dets:
                x1, y1, x2, y2 = int(x), int(y), int(x + w), int(y + h)
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"{VEHICLE_CLASSES.get(cls_id, cls_id)} {conf:.2f}"
                cv2.putText(vis, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
            out_file = args.out_dir / f"frame_{total:04d}.jpg"
            cv2.imwrite(str(out_file), vis)
            saved += 1

        total += 1

    if total == 0:
        sys.exit("No frames processed!")

    lat = np.array(latencies_ms)
    print("\n=== OpenVINO YOLO11n FP32 Verification ===")
    print(f"Frames processed : {total}")
    print(f"Frames w/ car    : {detected_frames} ({100.0 * detected_frames / total:.1f}%)")
    print(f"Total detections : {total_boxes}")
    if confs_all:
        print(f"Confidence       : mean={np.mean(confs_all):.2f}, min={np.min(confs_all):.2f}, max={np.max(confs_all):.2f}")
    print(f"Infer latency    : p50={np.percentile(lat, 50):.1f} ms | p95={np.percentile(lat, 95):.1f} ms | mean FPS={1000.0/np.mean(lat):.1f}")
    print(f"Sample previews  : {args.out_dir}/ ({saved} images saved)")


if __name__ == "__main__":
    main()
