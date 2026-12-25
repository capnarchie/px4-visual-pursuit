#!/usr/bin/env python3
"""Render a 1280x480 split-screen v1.0 demo video + GIF from an MCAP rosbag2."""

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

PANEL_W = 640
PANEL_H = 480
SCALE_PX_M = 10.5  # 10.5 px per meter so 18m outer ring fits cleanly inside 640x480 panel
GRID_STEP_M = 4.0
TRAIL_MAX = 200
SPAWN_Z = 0.2


def quat_ned_to_yaw_enu(q) -> float:
    """Convert PX4 NED quaternion [w, x, y, z] to ENU yaw (rad CCW from East)."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    # NED yaw (CW from North)
    yaw_ned = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    # ENU yaw (CCW from East): pi/2 - yaw_ned
    return (math.pi * 0.5) - yaw_ned


def world_to_radar(wx: float, wy: float, cx: float, cy: float) -> tuple[int, int]:
    px = int(round(PANEL_W * 0.5 + (wx - cx) * SCALE_PX_M))
    py = int(round(PANEL_H * 0.5 - (wy - cy) * SCALE_PX_M))
    return px, py


def draw_radar_panel(
    drone_enu: tuple[float, float, float] | None,
    drone_yaw_enu: float,
    ekf_pos: tuple[float, float] | None,
    ekf_cov: tuple[float, float],
    gt_pos: tuple[float, float] | None,
    drone_trail: deque,
    ekf_trail: deque,
    gt_trail: deque,
) -> np.ndarray:
    canvas = np.full((PANEL_H, PANEL_W, 3), (24, 26, 30), dtype=np.uint8)

    if drone_enu is None:
        cv2.putText(
            canvas, "Waiting for drone odometry...", (150, PANEL_H // 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 2, cv2.LINE_AA
        )
        return canvas

    cx, cy, _ = drone_enu

    # 4m tactical grid centered on drone
    x_min = cx - (PANEL_W * 0.5) / SCALE_PX_M
    x_max = cx + (PANEL_W * 0.5) / SCALE_PX_M
    y_min = cy - (PANEL_H * 0.5) / SCALE_PX_M
    y_max = cy + (PANEL_H * 0.5) / SCALE_PX_M

    gx = math.floor(x_min / GRID_STEP_M) * GRID_STEP_M
    while gx <= x_max:
        px, _ = world_to_radar(gx, cy, cx, cy)
        color = (56, 62, 70) if abs(gx) < 1e-3 else (38, 42, 48)
        cv2.line(canvas, (px, 0), (px, PANEL_H), color, 1)
        gx += GRID_STEP_M

    gy = math.floor(y_min / GRID_STEP_M) * GRID_STEP_M
    while gy <= y_max:
        _, py = world_to_radar(cx, gy, cx, cy)
        color = (56, 62, 70) if abs(gy) < 1e-3 else (38, 42, 48)
        cv2.line(canvas, (0, py), (PANEL_W, py), color, 1)
        gy += GRID_STEP_M

    # Range rings around drone (9.5m reverse threshold + 18m chase cutoff)
    d_px, d_py = world_to_radar(cx, cy, cx, cy)
    r_in = int(round(9.5 * SCALE_PX_M))
    r_out = int(round(18.0 * SCALE_PX_M))
    cv2.circle(canvas, (d_px, d_py), r_in, (85, 120, 130), 1, cv2.LINE_AA)
    cv2.circle(canvas, (d_px, d_py), r_out, (68, 78, 90), 1, cv2.LINE_AA)

    def draw_ring_label(text: str, lx: int, ly: int, color: tuple[int, int, int]) -> None:
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.40
        (tw, th), baseline = cv2.getTextSize(text, font, scale, 1)
        pad_x, pad_y = 5, 3
        x1 = lx - tw // 2 - pad_x
        y1 = ly - th // 2 - pad_y
        x2 = lx + (tw - tw // 2) + pad_x
        y2 = ly + (th - th // 2) + baseline + pad_y - 2
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (24, 26, 30), -1)
        tx = lx - tw // 2
        ty = ly + th // 2
        cv2.putText(canvas, text, (tx, ty), font, scale, color, 1, cv2.LINE_AA)

    draw_ring_label("Too close - backs up (9.5m)", d_px, d_py - r_in, (175, 215, 225))
    draw_ring_label("Too far - stops chasing (18m)", d_px, d_py - r_out, (150, 165, 180))

    def draw_trail(trail: deque, color: tuple[int, int, int], thickness: int = 2) -> None:
        if len(trail) < 2:
            return
        pts = np.array(
            [world_to_radar(tx, ty, cx, cy) for tx, ty in trail],
            dtype=np.int32,
        ).reshape((-1, 1, 2))
        cv2.polylines(canvas, [pts], False, color, thickness, cv2.LINE_AA)

    draw_trail(gt_trail, (60, 210, 80), 2)
    draw_trail(ekf_trail, (230, 220, 40), 2)
    draw_trail(drone_trail, (215, 215, 215), 2)

    range_m = None
    err_m = None

    # Bearing ray + translucent 95% covariance ellipse + EKF sphere
    if ekf_pos is not None:
        ex, ey = ekf_pos
        e_px, e_py = world_to_radar(ex, ey, cx, cy)
        range_m = math.hypot(ex - cx, ey - cy)

        # Bearing ray (blue)
        cv2.line(canvas, (d_px, d_py), (e_px, e_py), (255, 145, 40), 2, cv2.LINE_AA)

        # Translucent 95% covariance ellipse (chi2 = 5.991 for 2 DoF)
        rx = int(round(math.sqrt(5.991 * max(0.01, ekf_cov[0])) * SCALE_PX_M))
        ry = int(round(math.sqrt(5.991 * max(0.01, ekf_cov[1])) * SCALE_PX_M))
        rx = max(8, min(60, rx))
        ry = max(8, min(60, ry))
        overlay = canvas.copy()
        cv2.ellipse(overlay, (e_px, e_py), (rx, ry), 0, 0, 360, (220, 210, 30), -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0, canvas)
        cv2.ellipse(canvas, (e_px, e_py), (rx, ry), 0, 0, 360, (235, 225, 60), 1, cv2.LINE_AA)

        # EKF circle (cyan)
        cv2.circle(canvas, (e_px, e_py), 6, (240, 235, 30), -1, cv2.LINE_AA)
        cv2.circle(canvas, (e_px, e_py), 7, (255, 255, 255), 1, cv2.LINE_AA)

    # Ground-truth square (green)
    if gt_pos is not None:
        gx_w, gy_w = gt_pos
        gp_x, gp_y = world_to_radar(gx_w, gy_w, cx, cy)
        cv2.rectangle(canvas, (gp_x - 6, gp_y - 6), (gp_x + 6, gp_y + 6), (60, 235, 80), -1)
        cv2.rectangle(canvas, (gp_x - 7, gp_y - 7), (gp_x + 7, gp_y + 7), (255, 255, 255), 1)
        if ekf_pos is not None:
            err_m = math.hypot(ekf_pos[0] - gx_w, ekf_pos[1] - gy_w)

    # Drone oriented white triangle
    def rot_pt(lx: float, ly: float) -> tuple[int, int]:
        wx = cx + lx * math.cos(drone_yaw_enu) - ly * math.sin(drone_yaw_enu)
        wy = cy + lx * math.sin(drone_yaw_enu) + ly * math.cos(drone_yaw_enu)
        return world_to_radar(wx, wy, cx, cy)

    tri = np.array([rot_pt(1.15, 0.0), rot_pt(-0.65, 0.58), rot_pt(-0.65, -0.58)], dtype=np.int32)
    cv2.fillPoly(canvas, [tri], (245, 245, 245), cv2.LINE_AA)
    cv2.polylines(canvas, [tri], True, (30, 30, 30), 1, cv2.LINE_AA)

    # Top header bar
    cv2.rectangle(canvas, (0, 0), (PANEL_W, 34), (16, 18, 22), -1)
    r_txt = f"{range_m:.1f}m" if range_m is not None else "--"
    e_txt = f"{err_m:.2f}m" if err_m is not None else "--"
    header = f"TOP-DOWN EKF RADAR | Dist={r_txt} | Err={e_txt}"
    cv2.putText(
        canvas, header, (12, 23),
        cv2.FONT_HERSHEY_SIMPLEX, 0.56, (230, 235, 240), 1, cv2.LINE_AA
    )

    # Bottom legend bar
    cv2.rectangle(canvas, (0, PANEL_H - 30), (PANEL_W, PANEL_H), (16, 18, 22), -1)
    cv2.circle(canvas, (22, PANEL_H - 15), 5, (245, 245, 245), -1, cv2.LINE_AA)
    cv2.putText(canvas, "DRONE", (34, PANEL_H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 230, 230), 1, cv2.LINE_AA)

    cv2.circle(canvas, (124, PANEL_H - 15), 5, (240, 235, 30), -1, cv2.LINE_AA)
    cv2.putText(canvas, "AI ESTIMATE", (136, PANEL_H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 235, 30), 1, cv2.LINE_AA)

    cv2.rectangle(canvas, (276, PANEL_H - 20), (286, PANEL_H - 10), (60, 235, 80), -1)
    cv2.putText(canvas, "REAL CAR", (294, PANEL_H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (80, 235, 95), 1, cv2.LINE_AA)

    cv2.putText(canvas, "4m grid", (PANEL_W - 80, PANEL_H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (140, 150, 160), 1, cv2.LINE_AA)

    return canvas


def draw_camera_hud(frame: np.ndarray, state: str, mode: str, alt: float, lat_ms: float | None) -> np.ndarray:
    img = cv2.resize(frame, (PANEL_W, PANEL_H)) if frame.shape[:2] != (PANEL_H, PANEL_W) else frame.copy()
    cv2.rectangle(img, (0, PANEL_H - 34), (PANEL_W, PANEL_H), (16, 18, 22), -1)
    lat_txt = f"{lat_ms:.1f}ms" if lat_ms is not None else "--"
    hud = f"STATE: {state} | MODE: {mode} | ALT: {alt:.1f}m | YOLO: {lat_txt}"
    cv2.putText(
        img, hud, (12, PANEL_H - 11),
        cv2.FONT_HERSHEY_SIMPLEX, 0.56, (100, 240, 170) if state == "PURSUE" else (240, 220, 100),
        1, cv2.LINE_AA
    )
    return img


def render_bag(
    bag_path: str,
    out_mp4: str,
    out_gif: str | None,
    preview_png: str | None,
    mode_label: str,
    fps: float,
) -> int:
    if not os.path.isdir(bag_path):
        print(f"Error: bag not found: {bag_path}", file=sys.stderr)
        return 1

    reader = rosbag2_py.SequentialReader()
    storage_opts = rosbag2_py.StorageOptions(uri=bag_path, storage_id="mcap")
    conv_opts = rosbag2_py.ConverterOptions("cdr", "cdr")
    reader.open(storage_opts, conv_opts)

    bridge = cv_bridge.CvBridge()
    tmp_mp4 = out_mp4 + ".raw.mp4"
    Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(tmp_mp4, fourcc, fps, (PANEL_W * 2, PANEL_H))

    drone_enu = None
    drone_yaw_enu = 0.0
    drone_alt = 0.0
    ekf_pos = None
    ekf_cov = (0.5, 0.5)
    gt_pos = None
    fsm_state = "TAKEOFF"
    yolo_lat = None

    drone_trail: deque = deque(maxlen=TRAIL_MAX)
    ekf_trail: deque = deque(maxlen=TRAIL_MAX)
    gt_trail: deque = deque(maxlen=TRAIL_MAX)

    frames_written = 0
    best_preview = None
    preview_saved = False
    timestamps_ns = []

    while reader.has_next():
        topic, data, stamp = reader.read_next()

        if topic == "/fmu/out/vehicle_odometry":
            msg = deserialize_message(data, VehicleOdometry)
            # PX4 NED (N, E, D) -> ENU (E, N, -D + spawn_z)
            ex = float(msg.position[1])
            ey = float(msg.position[0])
            ez = -float(msg.position[2]) + SPAWN_Z
            drone_alt = max(0.0, -float(msg.position[2]))
            drone_enu = (ex, ey, ez)
            drone_yaw_enu = quat_ned_to_yaw_enu(msg.q)
            if drone_alt > 0.5 and (not drone_trail or math.hypot(ex - drone_trail[-1][0], ey - drone_trail[-1][1]) > 0.08):
                drone_trail.append((ex, ey))

        elif topic == "/localizer/target_odom":
            msg = deserialize_message(data, Odometry)
            tx = float(msg.pose.pose.position.x)
            ty = float(msg.pose.pose.position.y)
            ekf_pos = (tx, ty)
            ekf_cov = (float(msg.pose.covariance[0]), float(msg.pose.covariance[7]))
            if drone_alt > 0.5 and (not ekf_trail or math.hypot(tx - ekf_trail[-1][0], ty - ekf_trail[-1][1]) > 0.08):
                ekf_trail.append((tx, ty))

        elif topic == "/target/ground_truth/pose":
            msg = deserialize_message(data, PoseStamped)
            gx = float(msg.pose.position.x)
            gy = float(msg.pose.position.y)
            gt_pos = (gx, gy)
            if drone_alt > 0.5 and (not gt_trail or math.hypot(gx - gt_trail[-1][0], gy - gt_trail[-1][1]) > 0.08):
                gt_trail.append((gx, gy))

        elif topic == "/guidance/state":
            msg = deserialize_message(data, String)
            fsm_state = msg.data

        elif topic == "/detector/latency_ms":
            msg = deserialize_message(data, Float32)
            yolo_lat = float(msg.data)

        elif topic == "/tracker/debug_image":
            # Skip pre-arming ground idle so video starts cleanly at takeoff
            if drone_alt <= 0.5:
                continue
            msg = deserialize_message(data, Image)
            cam = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            left = draw_camera_hud(cam, fsm_state, mode_label, drone_alt, yolo_lat)
            right = draw_radar_panel(
                drone_enu, drone_yaw_enu, ekf_pos, ekf_cov, gt_pos,
                drone_trail, ekf_trail, gt_trail
            )
            frame = np.hstack([left, right])
            writer.write(frame)
            frames_written += 1
            timestamps_ns.append(stamp)

            if preview_png and fsm_state == "PURSUE" and len(ekf_trail) >= 12 and not preview_saved:
                cv2.imwrite(preview_png, frame)
                preview_saved = True
            elif preview_png and frames_written == 80 and best_preview is None:
                best_preview = frame.copy()

    writer.release()

    if frames_written == 0:
        if os.path.exists(tmp_mp4):
            os.remove(tmp_mp4)
        print("Error: zero flight frames written (did drone take off?)", file=sys.stderr)
        return 1

    # Estimate true playback fps from timestamps if valid
    actual_fps = fps
    if len(timestamps_ns) >= 10:
        dur_s = (timestamps_ns[-1] - timestamps_ns[0]) * 1e-9
        if dur_s > 1.0:
            est = frames_written / dur_s
            if 5.0 <= est <= 60.0:
                actual_fps = est

    if preview_png and not preview_saved and best_preview is not None:
        cv2.imwrite(preview_png, best_preview)

    # Transcode to H.264 MP4 (universally playable)
    ffmpeg_mp4 = [
        "ffmpeg", "-y", "-r", f"{actual_fps:.2f}", "-i", tmp_mp4,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
        "-movflags", "+faststart", out_mp4,
    ]
    res = subprocess.run(ffmpeg_mp4, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if os.path.exists(tmp_mp4):
        os.remove(tmp_mp4)
    if res.returncode != 0:
        print(f"ffmpeg MP4 failed: {res.stderr}", file=sys.stderr)
        return res.returncode

    print(f"Wrote {frames_written} frames ({actual_fps:.1f} FPS) -> {out_mp4}")

    if out_gif:
        Path(out_gif).parent.mkdir(parents=True, exist_ok=True)
        ffmpeg_gif = [
            "ffmpeg", "-y", "-i", out_mp4,
            "-vf", "fps=10,scale=800:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=64[p];[s1][p]paletteuse=dither=bayer",
            out_gif,
        ]
        res_g = subprocess.run(ffmpeg_gif, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if res_g.returncode != 0:
            print(f"ffmpeg GIF failed: {res_g.stderr}", file=sys.stderr)
            return res_g.returncode
        print(f"Wrote GIF -> {out_gif}")

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Render split-screen v1.0 demo MP4 + GIF from rosbag2.")
    parser.add_argument("bag", help="Input MCAP rosbag2 directory")
    parser.add_argument("out_mp4", help="Output H.264 MP4 path")
    parser.add_argument("--gif", default=None, help="Optional output GIF path")
    parser.add_argument("--preview", default=None, help="Optional mid-flight PNG preview path")
    parser.add_argument("--mode", default="PN", help="HUD mode label (default: PN)")
    parser.add_argument("--fps", type=float, default=20.0, help="Fallback FPS (default: 20)")
    args = parser.parse_args()
    return render_bag(args.bag, args.out_mp4, args.gif, args.preview, args.mode, args.fps)


if __name__ == "__main__":
    sys.exit(main())
