#!/usr/bin/env python3
"""Collect sub-pixel-aligned Baylands RGB + metric depth pairs during a 0-hit RGB-D flight."""
import math
import os
import signal
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import psutil

OUT_DIR = Path("/home/dev/.gemini/antigravity/brain/2f7e9ee8-bf14-478a-b3ec-8a256edc778f/scratch/baylands_depth_ds")
DEPTH_PITCH_RAD = 0.08  # valley_depth_cam is pitched downward +0.08 rad about FLU-Y
MAX_PAIRS = 450
MIN_DT_S = 0.25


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


def build_depth_to_rgb_homography(w: int = 320, h: int = 240, pitch_rad: float = DEPTH_PITCH_RAD) -> np.ndarray:
    """Warp depth image from pitch=+0.08 rad (down) into pitch=0.0 rad RGB optical frame.
    In optical frame (X right, Y down, Z forward), rotating a ray from pitched-down cam
    back to level RGB cam is R_x(-pitch_rad).
    """
    fx = fy = w * 0.5
    cx, cy = w * 0.5, h * 0.5
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    c, s = math.cos(-pitch_rad), math.sin(-pitch_rad)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)
    H = K @ Rx @ np.linalg.inv(K)
    return H.astype(np.float32)


def main() -> None:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
    from cv_bridge import CvBridge
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import Image
    from std_msgs.msg import String

    if OUT_DIR.exists():
        for f in OUT_DIR.glob("*"):
            f.unlink()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    safe_cleanup()

    H_align = build_depth_to_rgb_homography(320, 240, DEPTH_PITCH_RAD)
    cmd = "ros2 launch pursuit_bringup baylands_mission.launch.py headless:=true depth_source:=rgbd cruise_speed:=12.0"
    print(f"[DS] Launching Baylands RGB-D collection -> {OUT_DIR}", flush=True)
    proc = subprocess.Popen(["bash", "-lc", cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)

    rclpy.init()
    node = Node("baylands_depth_collector")
    br = CvBridge()
    qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=2)
    img_qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=1)

    state = {"fsm": "BOOT", "rgb": None, "depth": None, "sim_t": 0.0, "last_save_t": -1.0, "count": 0, "done": False}

    def on_clk(msg: Clock):
        state["sim_t"] = float(msg.clock.sec) + float(msg.clock.nanosec) * 1e-9

    def on_state(msg: String):
        s = msg.data.strip()
        state["fsm"] = s
        if s == "IMPACT":
            state["done"] = True

    def on_rgb(msg: Image):
        try:
            state["rgb"] = br.imgmsg_to_cv2(msg, "bgr8")
        except Exception:
            pass

    def on_depth(msg: Image):
        try:
            d = br.imgmsg_to_cv2(msg, "32FC1")
            state["depth"] = d
        except Exception:
            pass

    node.create_subscription(Clock, "/clock", on_clk, qos)
    node.create_subscription(String, "/valley/state", on_state, 10)
    node.create_subscription(Image, "/camera/image_raw", on_rgb, img_qos)
    node.create_subscription(Image, "/camera/depth_image", on_depth, img_qos)

    t0 = time.time()
    try:
        while not state["done"] and state["count"] < MAX_PAIRS and (time.time() - t0) < 280.0:
            rclpy.spin_once(node, timeout_sec=0.02)
            if state["fsm"] not in ("VALLEY_3D_PLAN", "VILLAGE_ACQUIRE"):
                continue
            if state["rgb"] is None or state["depth"] is None:
                continue
            if state["sim_t"] - state["last_save_t"] < MIN_DT_S:
                continue
            state["last_save_t"] = state["sim_t"]

            d_clean = state["depth"].copy()
            d_clean[~np.isfinite(d_clean)] = 38.0
            d_clean = np.clip(d_clean, 0.5, 38.0)
            # Warp depth from +0.08 rad down into level RGB frame
            d_aligned = cv2.warpPerspective(
                d_clean, H_align, (d_clean.shape[1], d_clean.shape[0]),
                flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=38.0,
            )
            rgb_160 = cv2.resize(state["rgb"], (160, 160), interpolation=cv2.INTER_AREA)
            dep_160 = cv2.resize(d_aligned, (160, 160), interpolation=cv2.INTER_NEAREST).astype(np.float16)

            idx = state["count"]
            cv2.imwrite(str(OUT_DIR / f"rgb_{idx:04d}.jpg"), rgb_160, [cv2.IMWRITE_JPEG_QUALITY, 94])
            np.save(str(OUT_DIR / f"depth_{idx:04d}.npy"), dep_160)
            state["count"] += 1
            if state["count"] % 50 == 0:
                print(f"[DS] Saved {state['count']} pairs (t={state['sim_t']:.1f}s, fsm={state['fsm']})", flush=True)
    finally:
        print(f"[DS] Done: collected {state['count']} pairs in {time.time() - t0:.1f}s wall", flush=True)
        try:
            node.destroy_node()
            rclpy.shutdown()
        except Exception:
            pass
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            pass
        time.sleep(1.0)
        safe_cleanup()


if __name__ == "__main__":
    main()
