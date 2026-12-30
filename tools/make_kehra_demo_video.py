#!/usr/bin/env python3
"""Render a 1280x480 split-screen v2.0 Kehra->Paasiku GPS-denied + YOLO pursuit video/GIF."""

import argparse
from collections import deque
import math
import os
from pathlib import Path
import subprocess
import sys

import cv2
import cv_bridge
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from px4_msgs.msg import VehicleOdometry
from sensor_msgs.msg import Image
from std_msgs.msg import Float32, String

# Reuse polished v1.1 camera HUD & plain-English EKF radar
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_demo_video import (
    PANEL_H,
    PANEL_W,
    SPAWN_Z,
    TRAIL_MAX,
    draw_camera_hud,
    draw_radar_panel,
    quat_ned_to_yaw_enu,
)


def stamp_badge(frame: np.ndarray, text: str, bg: tuple[int, int, int]) -> np.ndarray:
    out = frame.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.56
    (tw, th), _ = cv2.getTextSize(text, font, scale, 2)
    x2 = out.shape[1] - 12
    x1 = x2 - tw - 18
    y1 = 6
    y2 = y1 + th + 12
    cv2.rectangle(out, (x1, y1), (x2, y2), bg, -1)
    cv2.rectangle(out, (x1, y1), (x2, y2), (255, 255, 255), 1)
    cv2.putText(out, text, (x1 + 9, y2 - 6), font, scale, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def render_kehra_demo(bag_path: str, out_mp4: str, out_gif: str | None = None, fps: float = 15.0) -> int:
    if not os.path.exists(bag_path):
        print(f"Error: bag not found: {bag_path}", file=sys.stderr)
        return 1

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=bag_path, storage_id="mcap"),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )

    bridge = cv_bridge.CvBridge()
    tmp_mp4 = out_mp4 + ".raw.mp4"
    Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(tmp_mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps, (PANEL_W * 2, PANEL_H))

    mission_state = "TAKEOFF_CLIMB"
    guidance_state = "SEARCH"
    yolo_lat = None

    drone_enu = None
    drone_yaw_enu = 0.0
    drone_alt = 0.0
    ekf_pos = None
    ekf_cov = (0.5, 0.5)
    gt_pos = None

    drone_trail: deque = deque(maxlen=TRAIL_MAX)
    ekf_trail: deque = deque(maxlen=TRAIL_MAX)
    gt_trail: deque = deque(maxlen=TRAIL_MAX)

    transit_skip = 0
    counts = {"climb": 0, "cruise": 0, "descent": 0, "pursuit": 0}
    in_handoff = False

    while reader.has_next():
        topic, data, _ = reader.read_next()

        if topic == "/mission/state":
            mission_state = deserialize_message(data, String).data
            if mission_state == "HANDOFF" and not in_handoff:
                in_handoff = True
                drone_trail.clear()
                ekf_trail.clear()
                gt_trail.clear()

        elif topic == "/guidance/state":
            guidance_state = deserialize_message(data, String).data

        elif topic == "/detector/latency_ms":
            yolo_lat = float(deserialize_message(data, Float32).data)

        elif topic == "/fmu/out/vehicle_odometry":
            msg = deserialize_message(data, VehicleOdometry)
            ex = float(msg.position[1])
            ey = float(msg.position[0])
            ez = -float(msg.position[2]) + SPAWN_Z
            drone_alt = max(0.0, -float(msg.position[2]))
            drone_enu = (ex, ey, ez)
            drone_yaw_enu = quat_ned_to_yaw_enu(msg.q)
            if in_handoff and (
                not drone_trail or math.hypot(ex - drone_trail[-1][0], ey - drone_trail[-1][1]) > 0.08
            ):
                drone_trail.append((ex, ey))

        elif topic == "/localizer/target_odom":
            msg = deserialize_message(data, Odometry)
            tx = float(msg.pose.pose.position.x)
            ty = float(msg.pose.pose.position.y)
            ekf_pos = (tx, ty)
            ekf_cov = (float(msg.pose.covariance[0]), float(msg.pose.covariance[7]))
            if in_handoff and (
                not ekf_trail or math.hypot(tx - ekf_trail[-1][0], ty - ekf_trail[-1][1]) > 0.08
            ):
                ekf_trail.append((tx, ty))

        elif topic == "/target/ground_truth/pose":
            msg = deserialize_message(data, PoseStamped)
            gx = float(msg.pose.position.x)
            gy = float(msg.pose.position.y)
            gt_pos = (gx, gy)
            if in_handoff and (
                not gt_trail or math.hypot(gx - gt_trail[-1][0], gy - gt_trail[-1][1]) > 0.08
            ):
                gt_trail.append((gx, gy))

        elif topic == "/vps/debug_image" and not in_handoff:
            if drone_alt <= 0.5:
                continue
            if mission_state == "GPS_DENIED_TRANSIT":
                transit_skip += 1
                if transit_skip % 6 != 0:
                    continue
                img = bridge.imgmsg_to_cv2(deserialize_message(data, Image), desired_encoding="bgr8")
                img = cv2.resize(img, (PANEL_W * 2, PANEL_H))
                img = stamp_badge(img, "6x CRUISE (6.11 km ROAD)", (20, 120, 235))
                counts["cruise"] += 1
            elif mission_state == "TERMINAL_DESCENT":
                img = bridge.imgmsg_to_cv2(deserialize_message(data, Image), desired_encoding="bgr8")
                img = cv2.resize(img, (PANEL_W * 2, PANEL_H))
                img = stamp_badge(img, "1x DESCENT -> TARGET", (35, 165, 65))
                counts["descent"] += 1
            else:
                img = bridge.imgmsg_to_cv2(deserialize_message(data, Image), desired_encoding="bgr8")
                img = cv2.resize(img, (PANEL_W * 2, PANEL_H))
                img = stamp_badge(img, "1x CLIMB (NO GPS)", (180, 120, 30))
                counts["climb"] += 1
            writer.write(img)

        elif topic == "/tracker/debug_image" and in_handoff:
            cam = bridge.imgmsg_to_cv2(deserialize_message(data, Image), desired_encoding="bgr8")
            left = draw_camera_hud(cam, guidance_state, "GPS-DENIED -> PN", drone_alt, yolo_lat)
            right = draw_radar_panel(
                drone_enu, drone_yaw_enu, ekf_pos, ekf_cov, gt_pos,
                drone_trail, ekf_trail, gt_trail
            )
            frame = np.hstack([left, right])
            frame = stamp_badge(frame, "1x TARGET YOLO PURSUIT", (30, 145, 220))
            writer.write(frame)
            counts["pursuit"] += 1

    writer.release()
    total = sum(counts.values())
    print(f"Frames written: {total} | {counts}")
    if total == 0:
        if os.path.exists(tmp_mp4):
            os.remove(tmp_mp4)
        print("Error: zero frames written!", file=sys.stderr)
        return 1

    subprocess.run([
        "ffmpeg", "-y", "-r", f"{fps:.2f}", "-i", tmp_mp4,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
        "-movflags", "+faststart", out_mp4,
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    os.remove(tmp_mp4)
    print(f"Wrote MP4 -> {out_mp4}")

    if out_gif:
        Path(out_gif).parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([
            "ffmpeg", "-y", "-i", out_mp4,
            "-vf", "fps=8,scale=720:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=64[p];[s1][p]paletteuse=dither=bayer",
            out_gif,
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        print(f"Wrote GIF -> {out_gif}")

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Render v2.0 Kehra->Paasiku demo MP4 + GIF.")
    parser.add_argument("bag", help="Input MCAP rosbag2 directory")
    parser.add_argument("out_mp4", help="Output H.264 MP4 path")
    parser.add_argument("--gif", default=None, help="Optional output GIF path")
    parser.add_argument("--fps", type=float, default=15.0, help="Output video FPS")
    args = parser.parse_args()
    return render_kehra_demo(args.bag, args.out_mp4, args.gif, args.fps)


if __name__ == "__main__":
    raise SystemExit(main())
