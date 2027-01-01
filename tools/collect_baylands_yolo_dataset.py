#!/usr/bin/env python3
"""Collect auto-labeled Baylands target-car RGB frames + negative backgrounds for YOLO26n fine-tuning.

Uses 3D projection of /target/pose (from Gazebo ground-truth) + red-hue HSV refinement so every
bounding box is tightly cropped to the visible red hatchback without manual labeling.
Saves a YOLO-format dataset (train/val split + data.yaml) to scratch/baylands_yolo_ds/.
"""
import math
import os
import random
import shutil
import signal
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import psutil

OUT_DIR = Path("/home/dev/.gemini/antigravity/brain/2f7e9ee8-bf14-478a-b3ec-8a256edc778f/scratch/baylands_yolo_ds")
TARGET_POS_FRAMES = 260
TARGET_NEG_FRAMES = 90
IMG_W, IMG_H = 480, 360
FX = FY = 240.0  # HFOV 1.5708 rad on 480px width
CX, CY = IMG_W * 0.5, IMG_H * 0.5
CAM_OFFSET_FLU = np.array([0.14, 0.0, 0.20], dtype=np.float64)


def safe_cleanup() -> None:
    me = os.getpid()
    tokens = ["px4_sitl", "gz sim", "parameter_bridge", "MicroXRCEAgent", "valley_planner_node", "yolo_detector"]
    for p in psutil.process_iter(["pid", "cmdline"]):
        if p.info["pid"] == me:
            continue
        cl = " ".join(p.info["cmdline"] or [])
        if any(t in cl for t in tokens):
            try:
                os.kill(p.info["pid"], signal.SIGKILL)
            except Exception:
                pass


def quat_xyzw_to_R(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-9:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def detect_red_hatchback_box(
    bgr: np.ndarray,
    drone_p: np.ndarray,
    R_enu_flu: np.ndarray,
    tgt_p: np.ndarray,
    cam_pitch_rad: float = -0.244346,
) -> tuple[float, float, float, float] | None:
    """Project 3D target pose into RGB optical frame and refine tightly with the red HSV mask."""
    # R_flu_cam (pitch about +Y in FLU; negative = uptilt)
    cp, sp = math.cos(cam_pitch_rad), math.sin(cam_pitch_rad)
    R_flu_cam = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    # FLU (x fwd, y left, z up) -> optical (x right, y down, z fwd)
    R_cam_opt = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    R_enu_opt = R_enu_flu @ R_flu_cam @ R_cam_opt
    cam_p = drone_p + R_enu_flu @ CAM_OFFSET_FLU

    p_opt = R_enu_opt.T @ ((tgt_p + np.array([0.0, 0.0, 0.85])) - cam_p)
    z = float(p_opt[2])
    if z < 2.2 or z > 95.0:
        return None
    u = CX + FX * (float(p_opt[0]) / z)
    v = CY + FY * (float(p_opt[1]) / z)
    if u < -20 or u > IMG_W + 20 or v < -20 or v > IMG_H + 20:
        return None

    # Expected apparent size of hatchback (~4.2m long x 1.6m tall) with generous search margin
    half_w = max(18.0, min(140.0, FX * 2.6 / z + 14.0))
    half_h = max(14.0, min(110.0, FY * 1.4 / z + 12.0))
    sx1 = max(0, int(round(u - half_w)))
    sy1 = max(0, int(round(v - half_h)))
    sx2 = min(IMG_W, int(round(u + half_w)))
    sy2 = min(IMG_H, int(round(v + half_h)))
    if sx2 <= sx1 + 6 or sy2 <= sy1 + 6:
        return None

    roi = bgr[sy1:sy2, sx1:sx2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, (0, 95, 50), (12, 255, 255))
    m2 = cv2.inRange(hsv, (166, 95, 50), (180, 255, 255))
    mask = cv2.bitwise_or(m1, m2)
    nz = cv2.findNonZero(mask)
    if nz is None or len(nz) < 10:
        return None
    rx, ry, rw, rh = cv2.boundingRect(nz)
    # Reject tiny speckles or huge non-car spills
    if rw < 5 or rh < 4 or rw * rh > (IMG_W * IMG_H * 0.45):
        return None
    pad = max(2, int(round(0.08 * max(rw, rh))))
    x1 = max(0, sx1 + rx - pad)
    y1 = max(0, sy1 + ry - pad)
    x2 = min(IMG_W, sx1 + rx + rw + pad)
    y2 = min(IMG_H, sy1 + ry + rh + pad)
    bw = x2 - x1
    bh = y2 - y1
    cx = x1 + 0.5 * bw
    cy = y1 + 0.5 * bh
    return (cx / IMG_W, cy / IMG_H, bw / IMG_W, bh / IMG_H)


def write_dataset_yaml(root: Path) -> None:
    yaml_txt = (
        f"path: {root}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: target_car\n"
    )
    (root / "data.yaml").write_text(yaml_txt, encoding="utf-8")


def main() -> int:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
    from cv_bridge import CvBridge
    from geometry_msgs.msg import PoseStamped
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import Image
    from std_msgs.msg import String

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    raw_dir = OUT_DIR / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    safe_cleanup()

    # Collect using the real mono BOM camera view (cruise 12 m/s so approach lasts longer for more frames!)
    # We'll do up to 2 short flights if needed to gather ~260 positive frames across varied ranges/angles.
    saved: list[tuple[Path, tuple[float, float, float, float] | None]] = []
    pos_cnt = 0
    neg_cnt = 0

    for run_idx in range(3):
        if pos_cnt >= TARGET_POS_FRAMES and neg_cnt >= TARGET_NEG_FRAMES:
            break
        safe_cleanup()
        time.sleep(1.5)
        cmd = (
            "ros2 launch pursuit_bringup baylands_mission.launch.py "
            "headless:=true view:=false depth_source:=mono_openvino cruise_speed:=12.0 camera_fps:=30"
        )
        print(f"[YOLO DS] Run {run_idx + 1}: launching Baylands mono @ 12.0 m/s (have pos={pos_cnt} neg={neg_cnt}) ...", flush=True)
        proc = subprocess.Popen(["bash", "-lc", cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)

        rclpy.init()
        node = Node(f"baylands_yolo_collector_{run_idx}")
        br = CvBridge()
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=2)
        img_qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=1)

        st = {
            "fsm": "BOOT",
            "sim_t": 0.0,
            "drone_p": None,
            "drone_R": None,
            "tgt_p": None,
            "last_pos_t": -1.0,
            "last_neg_t": -1.0,
            "done": False,
        }

        def on_clk(m: Clock):
            st["sim_t"] = float(m.clock.sec) + float(m.clock.nanosec) * 1e-9

        def on_state(m: String):
            st["fsm"] = m.data.strip()
            if st["fsm"] == "IMPACT":
                st["done"] = True

        def on_gt(m: PoseStamped):
            st["drone_p"] = np.array([m.pose.position.x, m.pose.position.y, m.pose.position.z], dtype=np.float64)
            q = m.pose.orientation
            st["drone_R"] = quat_xyzw_to_R(q.x, q.y, q.z, q.w)

        def on_tgt(m: PoseStamped):
            st["tgt_p"] = np.array([m.pose.position.x, m.pose.position.y, m.pose.position.z], dtype=np.float64)

        def on_rgb(m: Image):
            nonlocal pos_cnt, neg_cnt
            if st["drone_p"] is None or st["drone_R"] is None or st["tgt_p"] is None:
                return
            t = st["sim_t"]
            if st["fsm"] == "TAKEOFF" or st["fsm"] == "IMPACT":
                return
            try:
                bgr = br.imgmsg_to_cv2(m, "bgr8")
            except Exception:
                return
            if bgr is None or bgr.shape[:2] != (IMG_H, IMG_W):
                return

            dist = float(np.linalg.norm(st["tgt_p"][:2] - st["drone_p"][:2]))
            box = None
            if dist < 95.0:
                box = detect_red_hatchback_box(bgr, st["drone_p"], st["drone_R"], st["tgt_p"], cam_pitch_rad=-0.244346)

            if box is not None and pos_cnt < TARGET_POS_FRAMES and (t - st["last_pos_t"]) >= 0.08:
                fp = raw_dir / f"pos_{pos_cnt:04d}.jpg"
                cv2.imwrite(str(fp), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                saved.append((fp, box))
                pos_cnt += 1
                st["last_pos_t"] = t
            elif box is None and dist > 110.0 and neg_cnt < TARGET_NEG_FRAMES and (t - st["last_neg_t"]) >= 0.8:
                fp = raw_dir / f"neg_{neg_cnt:04d}.jpg"
                cv2.imwrite(str(fp), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                saved.append((fp, None))
                neg_cnt += 1
                st["last_neg_t"] = t

        node.create_subscription(Clock, "/clock", on_clk, qos)
        node.create_subscription(String, "/valley/state", on_state, 10)
        node.create_subscription(PoseStamped, "/drone/ground_truth/pose", on_gt, qos)
        node.create_subscription(PoseStamped, "/target/pose", on_tgt, qos)
        node.create_subscription(Image, "/camera/image_raw", on_rgb, img_qos)

        t0 = time.monotonic()
        last_log = 0.0
        try:
            while not st["done"] and (time.monotonic() - t0) < 210.0:
                rclpy.spin_once(node, timeout_sec=0.05)
                el = time.monotonic() - t0
                if el - last_log >= 15.0:
                    last_log = el
                    print(f"  [t={el:.0f}s] fsm={st['fsm']} pos={pos_cnt}/{TARGET_POS_FRAMES} neg={neg_cnt}/{TARGET_NEG_FRAMES}", flush=True)
                if pos_cnt >= TARGET_POS_FRAMES and neg_cnt >= TARGET_NEG_FRAMES:
                    break
        finally:
            node.destroy_node()
            rclpy.shutdown()
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
            safe_cleanup()
            time.sleep(1.0)

    print(f"[YOLO DS] Collected {pos_cnt} positive + {neg_cnt} negative frames.", flush=True)
    if pos_cnt < 20:
        raise SystemExit(f"Too few positive frames collected ({pos_cnt}); aborting.")

    # Split 80/20 stratified
    rng = random.Random(42)
    pos_items = [x for x in saved if x[1] is not None]
    neg_items = [x for x in saved if x[1] is None]
    rng.shuffle(pos_items)
    rng.shuffle(neg_items)

    splits = {
        "train": pos_items[: int(0.8 * len(pos_items))] + neg_items[: int(0.8 * len(neg_items))],
        "val": pos_items[int(0.8 * len(pos_items)) :] + neg_items[int(0.8 * len(neg_items)) :],
    }
    for sp, items in splits.items():
        (OUT_DIR / "images" / sp).mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "labels" / sp).mkdir(parents=True, exist_ok=True)
        for img_p, box in items:
            dst_img = OUT_DIR / "images" / sp / img_p.name
            dst_lbl = OUT_DIR / "labels" / sp / f"{img_p.stem}.txt"
            shutil.move(str(img_p), str(dst_img))
            if box is None:
                dst_lbl.write_text("", encoding="utf-8")
            else:
                cx, cy, bw, bh = box
                dst_lbl.write_text(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n", encoding="utf-8")
    shutil.rmtree(raw_dir, ignore_errors=True)
    write_dataset_yaml(OUT_DIR)
    print(f"[YOLO DS] Wrote YOLO dataset -> {OUT_DIR} (train={len(splits['train'])}, val={len(splits['val'])})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
