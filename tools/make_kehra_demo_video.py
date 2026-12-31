#!/usr/bin/env python3
"""Render a unified 3x2 1920x1080 Mission Control Wall video + GIF from a MCAP bag.

Layout (6 panels, 640x540 each — zero jump cuts, all 6 live continuously):
  Row 1 (Cameras):
    (0,   0) 3D CHASE CAM            (/chase_camera/image_raw + phase badge)
    (640, 0) FORWARD YOLO + SORT     (/tracker/debug_image + HUD)
    (1280,0) NADIR VPS INTERNALS     (left half of /vps/debug_image: NORTH-UP + NCC PEAK + LK flow)
  Row 2 (Spatial & Telemetry):
    (0,   540) 6.11 km SATELLITE MAP (right half of /vps/debug_image)
    (640, 540) TACTICAL EKF RADAR    (live drone + AI estimate + real car)
    (1280,540) AVIONICS & TELEMETRY  (Artificial Horizon + heading tape + 3 live scrolling plots)
"""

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
from std_msgs.msg import Float32, Float32MultiArray, String

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_demo_video import (
    PANEL_H,
    PANEL_W,
    SPAWN_Z,
    TRAIL_MAX,
    draw_camera_hud,
    draw_radar_panel,
)

TILE_W = 640
TILE_H = 540
HIST_MAX = 180


def quat_ned_to_euler_deg(q) -> tuple[float, float, float]:
    """Convert PX4 NED quaternion [w, x, y, z] -> (roll_deg, pitch_deg, yaw_ned_deg)."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    roll = math.degrees(math.atan2(sinr, cosr))
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.degrees(math.asin(sinp))
    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    yaw_ned = math.degrees(math.atan2(siny, cosy)) % 360.0
    return roll, pitch, yaw_ned


def quat_ned_to_yaw_enu(q) -> float:
    _, _, yaw_ned_deg = quat_ned_to_euler_deg(q)
    return math.radians(90.0 - yaw_ned_deg)


def stamp_header(tile: np.ndarray, title: str, badge: str | None = None,
                 badge_bg: tuple[int, int, int] = (20, 120, 235)) -> np.ndarray:
    out = tile
    cv2.rectangle(out, (0, 0), (TILE_W, 30), (14, 17, 22), -1)
    cv2.putText(out, title, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (225, 235, 245), 1, cv2.LINE_AA)
    if badge:
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.46
        (tw, th), _ = cv2.getTextSize(badge, font, scale, 1)
        x2 = TILE_W - 8
        x1 = x2 - tw - 14
        cv2.rectangle(out, (x1, 4), (x2, 26), badge_bg, -1)
        cv2.rectangle(out, (x1, 4), (x2, 26), (255, 255, 255), 1)
        cv2.putText(out, badge, (x1 + 7, 20), font, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def make_placeholder(title: str, subtitle: str) -> np.ndarray:
    img = np.full((TILE_H, TILE_W, 3), (18, 22, 28), dtype=np.uint8)
    cv2.putText(img, subtitle, (TILE_W // 2 - 120, TILE_H // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.60, (120, 135, 155), 1, cv2.LINE_AA)
    return stamp_header(img, title)


def draw_sparkline(canvas: np.ndarray, x: int, y: int, w: int, h: int,
                   title: str, values: deque, vmin: float, vmax: float,
                   color: tuple[int, int, int], unit: str = "",
                   ref_val: float | None = None, ref_label: str = "",
                   values2: deque | None = None, color2: tuple[int, int, int] = (240, 180, 50),
                   vmax2: float | None = None, label2: str = "") -> None:
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (22, 26, 34), -1)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (48, 56, 70), 1)

    cur_str = f"{values[-1]:.1f}{unit}" if values else "--"
    cv2.putText(canvas, f"{title}: {cur_str}", (x + 8, y + 17),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 1, cv2.LINE_AA)
    if values2 and label2:
        cv2.putText(canvas, f"{label2}: {values2[-1]:.1f}", (x + w - 120, y + 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, color2, 1, cv2.LINE_AA)

    px, py, pw, ph = x + 8, y + 24, w - 16, h - 32
    # Faint horizontal grid
    for frac in (0.25, 0.5, 0.75):
        gy = int(py + ph * frac)
        cv2.line(canvas, (px, gy), (px + pw, gy), (34, 40, 50), 1)

    def val_to_y(v: float, lo: float, hi: float) -> int:
        t = (v - lo) / max(1e-6, hi - lo)
        t = max(0.0, min(1.0, t))
        return int(round(py + ph * (1.0 - t)))

    if ref_val is not None:
        ry = val_to_y(ref_val, vmin, vmax)
        for sx in range(px, px + pw, 10):
            cv2.line(canvas, (sx, ry), (min(px + pw, sx + 5), ry), (120, 125, 135), 1)
        if ref_label:
            cv2.putText(canvas, ref_label, (px + 2, max(py + 10, ry - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.34, (165, 175, 190), 1, cv2.LINE_AA)

    if len(values) >= 2:
        pts = np.array([
            [int(px + pw * i / max(1, HIST_MAX - 1)), val_to_y(v, vmin, vmax)]
            for i, v in enumerate(values)
        ], dtype=np.int32)
        cv2.polylines(canvas, [pts], False, color, 2, cv2.LINE_AA)

    if values2 and len(values2) >= 2 and vmax2 is not None:
        pts2 = np.array([
            [int(px + pw * i / max(1, HIST_MAX - 1)), val_to_y(v, 0.0, vmax2)]
            for i, v in enumerate(values2)
        ], dtype=np.int32)
        cv2.polylines(canvas, [pts2], False, color2, 2, cv2.LINE_AA)


def draw_avionics_panel(
    roll_deg: float, pitch_deg: float, yaw_ned_deg: float,
    alt_m: float, spd_mps: float, vps_err_m: float, vps_corr: float,
    vps_mode: str, mission_state: str, guidance_state: str,
    yolo_lat: float | None, target_range: float | None,
    err_hist: deque, alt_hist: deque, spd_hist: deque,
    corr_hist: deque, range_hist: deque, in_handoff: bool,
) -> np.ndarray:
    panel = np.full((TILE_H, TILE_W, 3), (14, 17, 22), dtype=np.uint8)
    stamp_header(panel, "AVIONICS & LIVE TELEMETRY",
                 "GPS: DENIED" if not in_handoff else "TERMINAL PN",
                 (35, 75, 200) if not in_handoff else (30, 145, 220))

    # --- Top-Left: Fighter-jet Artificial Horizon (340 x 200) ---
    ax, ay, aw, ah = 12, 38, 340, 200
    ah_img = np.zeros((ah, aw, 3), dtype=np.uint8)
    cx, cy = aw // 2, ah // 2

    # Build oversized sky/ground canvas rotated by roll & shifted by pitch
    big = 420
    sg = np.zeros((big, big, 3), dtype=np.uint8)
    px_per_deg = 3.2
    horizon_y = int(big // 2 + pitch_deg * px_per_deg)
    horizon_y = max(0, min(big, horizon_y))
    sg[:horizon_y, :] = (165, 110, 52)   # sky (muted aviation blue in BGR)
    sg[horizon_y:, :] = (46, 78, 56)     # ground (olive terrain in BGR)
    cv2.line(sg, (0, horizon_y), (big, horizon_y), (245, 245, 245), 2, cv2.LINE_AA)
    for deg in (-20, -10, 10, 20):
        ly = int(horizon_y - deg * px_per_deg)
        if 10 < ly < big - 10:
            half_w = 34 if abs(deg) == 20 else 22
            cv2.line(sg, (big // 2 - half_w, ly), (big // 2 + half_w, ly), (225, 235, 240), 1, cv2.LINE_AA)
            cv2.putText(sg, f"{deg:+d}", (big // 2 + half_w + 4, ly + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.34, (235, 240, 245), 1, cv2.LINE_AA)
    M = cv2.getRotationMatrix2D((big / 2.0, big / 2.0), -roll_deg, 1.0)
    rot = cv2.warpAffine(sg, M, (big, big))
    off_x, off_y = (big - aw) // 2, (big - ah) // 2
    ah_img[:] = rot[off_y:off_y + ah, off_x:off_x + aw]

    # Fixed aircraft reticle
    cv2.line(ah_img, (cx - 48, cy), (cx - 14, cy), (40, 235, 255), 2, cv2.LINE_AA)
    cv2.line(ah_img, (cx + 14, cy), (cx + 48, cy), (40, 235, 255), 2, cv2.LINE_AA)
    cv2.line(ah_img, (cx - 14, cy), (cx - 14, cy + 7), (40, 235, 255), 2, cv2.LINE_AA)
    cv2.line(ah_img, (cx + 14, cy), (cx + 14, cy + 7), (40, 235, 255), 2, cv2.LINE_AA)
    cv2.circle(ah_img, (cx, cy), 3, (40, 235, 255), -1, cv2.LINE_AA)

    # Top compass tape
    cv2.rectangle(ah_img, (0, 0), (aw, 22), (10, 12, 16), -1)
    cardinals = {0: "N", 45: "NE", 90: "E", 135: "SE", 180: "S", 225: "SW", 270: "W", 315: "NW"}
    for deg in range(-45, 46, 5):
        hdg = int(round((yaw_ned_deg + deg) % 360))
        tx = int(cx + deg * 3.4)
        if 8 < tx < aw - 8:
            near_card = min(cardinals.keys(), key=lambda c: min((hdg - c) % 360, (c - hdg) % 360))
            if min((hdg - near_card) % 360, (near_card - hdg) % 360) <= 2:
                cv2.putText(ah_img, cardinals[near_card], (tx - 6, 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.40, (80, 235, 255), 1, cv2.LINE_AA)
            elif hdg % 15 == 0:
                cv2.line(ah_img, (tx, 14), (tx, 21), (180, 195, 210), 1)
    cv2.putText(ah_img, f"HDG {yaw_ned_deg:03.0f}  R {roll_deg:+4.1f}  P {pitch_deg:+4.1f}",
                (8, ah - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (235, 245, 255), 1, cv2.LINE_AA)

    panel[ay:ay + ah, ax:ax + aw] = ah_img
    cv2.rectangle(panel, (ax, ay), (ax + aw, ay + ah), (65, 80, 100), 1)

    # --- Top-Right: Crisp Status Readouts (264 x 200) ---
    sx, sy, sw = 364, 38, 264
    rows = [
        ("PHASE", "PURSUIT" if in_handoff else mission_state.replace("GPS_DENIED_", ""), (80, 235, 255)),
        ("VPS MODE", vps_mode, (120, 245, 140) if "SAT" in vps_mode else (245, 210, 90)),
        ("FSM", guidance_state if in_handoff else "STANDBY", (255, 185, 80) if in_handoff else (140, 155, 175)),
        ("ALT / SPD", f"{alt_m:5.1f}m  {spd_mps:4.1f}m/s", (230, 240, 250)),
        ("VPS ERR", f"{vps_err_m:5.2f} m" if vps_err_m >= 0 else "--", (80, 245, 255)),
        ("NCC CORR", f"{vps_corr:4.2f}", (255, 165, 80)),
        ("YOLO LAT", f"{yolo_lat:4.1f} ms" if yolo_lat is not None else "--", (195, 165, 255)),
    ]
    row_h = 28
    for i, (k, v, col) in enumerate(rows):
        ry = sy + i * row_h
        cv2.rectangle(panel, (sx, ry), (sx + sw, ry + row_h - 3), (22, 26, 34), -1)
        cv2.putText(panel, k, (sx + 8, ry + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (145, 160, 180), 1, cv2.LINE_AA)
        cv2.putText(panel, v, (sx + 98, ry + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.43, col, 1, cv2.LINE_AA)

    # --- Bottom half: 3 Live Scrolling Sparkline Plots (616 x 284) ---
    draw_sparkline(
        panel, 12, 248, 616, 88,
        "VPS POSITION ERROR", err_hist, 0.0, 15.0, (245, 235, 30), "m",
        ref_val=5.0, ref_label="5m target",
    )
    draw_sparkline(
        panel, 12, 344, 616, 88,
        "ALTITUDE", alt_hist, 0.0, 125.0, (90, 235, 120), "m",
        values2=spd_hist, color2=(60, 190, 255), vmax2=22.0, label2="SPD m/s",
    )
    if in_handoff and range_hist:
        draw_sparkline(
            panel, 12, 440, 616, 88,
            "TARGET RANGE", range_hist, 0.0, 24.0, (120, 160, 255), "m",
            ref_val=9.5, ref_label="9.5m standoff",
        )
    else:
        draw_sparkline(
            panel, 12, 440, 616, 88,
            "NCC CORRELATION", corr_hist, 0.0, 1.0, (60, 165, 255), "",
            ref_val=0.42, ref_label="0.42 lock gate",
        )

    return panel


def render_mission_control(bag_path: str, out_mp4: str, out_gif: str | None = None, fps: float = 15.0) -> int:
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
    writer = cv2.VideoWriter(tmp_mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps, (TILE_W * 3, TILE_H * 2))

    mission_state = "TAKEOFF_CLIMB"
    guidance_state = "SEARCH"
    vps_mode = "ANCHOR"
    yolo_lat = None

    drone_enu = None
    drone_yaw_enu = 0.0
    roll_deg = pitch_deg = 0.0
    yaw_ned_deg = 320.0
    drone_alt = 0.0
    drone_spd = 0.0
    vps_err_m = -1.0
    vps_corr = 0.0

    ekf_pos = None
    ekf_cov = (0.5, 0.5)
    gt_pos = None
    target_range = None

    drone_trail: deque = deque(maxlen=TRAIL_MAX)
    ekf_trail: deque = deque(maxlen=TRAIL_MAX)
    gt_trail: deque = deque(maxlen=TRAIL_MAX)

    err_hist: deque = deque(maxlen=HIST_MAX)
    alt_hist: deque = deque(maxlen=HIST_MAX)
    spd_hist: deque = deque(maxlen=HIST_MAX)
    corr_hist: deque = deque(maxlen=HIST_MAX)
    range_hist: deque = deque(maxlen=HIST_MAX)

    last_chase = None
    last_fwd = None
    last_nadir = None
    last_map = None

    transit_skip = 0
    counts = {"climb": 0, "cruise": 0, "descent": 0, "pursuit": 0}
    in_handoff = False

    def emit_frame(phase_badge: str, badge_bg: tuple[int, int, int]) -> None:
        # Row 1: 3D Chase | Forward YOLO | Nadir VPS Internals
        if last_chase is not None:
            t_chase = cv2.resize(last_chase, (TILE_W, TILE_H))
            stamp_header(t_chase, "3D CHASE CAM (OSM BUILDINGS + TREES)", phase_badge, badge_bg)
        else:
            t_chase = make_placeholder("3D CHASE CAM", "Waiting for /chase_camera...")

        if last_fwd is not None:
            fwd_hud = draw_camera_hud(
                last_fwd,
                guidance_state if in_handoff else "STANDBY",
                "GPS-DENIED -> PN" if in_handoff else "VPS TRANSIT",
                drone_alt,
                yolo_lat,
            )
            t_fwd = cv2.resize(fwd_hud, (TILE_W, TILE_H))
            stamp_header(t_fwd, "FORWARD CAMERA (YOLO11s + SORT)")
        else:
            t_fwd = make_placeholder("FORWARD YOLO + SORT", "Waiting for /tracker/debug_image...")

        if last_nadir is not None:
            t_nadir = cv2.resize(last_nadir, (TILE_W, TILE_H))
            stamp_header(t_nadir, "NADIR VPS (NORTH-UP + NCC HEATMAP + FLOW)")
        else:
            t_nadir = make_placeholder("NADIR VPS", "Waiting for /down_camera...")

        # Row 2: Satellite Route Map | EKF Radar | Avionics & Scrolling Plots
        if last_map is not None:
            t_map = cv2.resize(last_map, (TILE_W, TILE_H))
            stamp_header(t_map, "6.11 KM OSRM ROUTE (NO GPS)")
        else:
            t_map = make_placeholder("6.11 KM SATELLITE MAP", "Loading route map...")

        radar_raw = draw_radar_panel(
            drone_enu, drone_yaw_enu, ekf_pos, ekf_cov, gt_pos,
            drone_trail, ekf_trail, gt_trail,
        )
        t_radar = cv2.resize(radar_raw, (TILE_W, TILE_H))
        stamp_header(t_radar, "TACTICAL EKF RADAR")

        t_avio = draw_avionics_panel(
            roll_deg, pitch_deg, yaw_ned_deg,
            drone_alt, drone_spd, vps_err_m, vps_corr,
            vps_mode, mission_state, guidance_state,
            yolo_lat, target_range,
            err_hist, alt_hist, spd_hist, corr_hist, range_hist, in_handoff,
        )

        row1 = np.hstack([t_chase, t_fwd, t_nadir])
        row2 = np.hstack([t_map, t_radar, t_avio])
        writer.write(np.vstack([row1, row2]))

    while reader.has_next():
        topic, data, _ = reader.read_next()

        if topic == "/mission/state":
            mission_state = deserialize_message(data, String).data
            if mission_state == "HANDOFF" and not in_handoff:
                in_handoff = True
                drone_trail.clear()
                ekf_trail.clear()
                gt_trail.clear()
                range_hist.clear()

        elif topic == "/guidance/state":
            guidance_state = deserialize_message(data, String).data

        elif topic == "/detector/latency_ms":
            yolo_lat = float(deserialize_message(data, Float32).data)

        elif topic == "/vps/metrics":
            arr = deserialize_message(data, Float32MultiArray).data
            if len(arr) >= 5:
                vps_err_m = float(arr[0])
                vps_corr = float(arr[1])

        elif topic == "/fmu/out/vehicle_odometry":
            msg = deserialize_message(data, VehicleOdometry)
            ex = float(msg.position[1])
            ey = float(msg.position[0])
            ez = -float(msg.position[2]) + SPAWN_Z
            drone_alt = max(0.0, -float(msg.position[2]))
            drone_enu = (ex, ey, ez)
            roll_deg, pitch_deg, yaw_ned_deg = quat_ned_to_euler_deg(msg.q)
            drone_yaw_enu = math.radians(90.0 - yaw_ned_deg)
            if math.isfinite(msg.velocity[0]) and math.isfinite(msg.velocity[1]):
                drone_spd = math.hypot(float(msg.velocity[0]), float(msg.velocity[1]))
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
            if drone_enu is not None:
                target_range = math.hypot(tx - drone_enu[0], ty - drone_enu[1])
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

        elif topic == "/chase_camera/image_raw":
            last_chase = bridge.imgmsg_to_cv2(deserialize_message(data, Image), desired_encoding="bgr8")

        elif topic == "/tracker/debug_image":
            last_fwd = bridge.imgmsg_to_cv2(deserialize_message(data, Image), desired_encoding="bgr8")
            if in_handoff:
                alt_hist.append(drone_alt)
                spd_hist.append(drone_spd)
                err_hist.append(max(0.0, vps_err_m))
                if target_range is not None:
                    range_hist.append(target_range)
                emit_frame("1x TARGET PURSUIT", (30, 145, 220))
                counts["pursuit"] += 1

        elif topic == "/vps/debug_image":
            img = bridge.imgmsg_to_cv2(deserialize_message(data, Image), desired_encoding="bgr8")
            last_nadir = img[:, :PANEL_W]
            last_map = img[:, PANEL_W:]
            if not in_handoff:
                if drone_alt <= 0.5:
                    continue
                if mission_state == "GPS_DENIED_TRANSIT":
                    vps_mode = "SAT-NCC" if drone_alt >= 65.0 else "OPTFLOW"
                    transit_skip += 1
                    if transit_skip % 6 != 0:
                        continue
                    badge, bg, key = "6x CRUISE (6.11 km ROAD)", (20, 120, 235), "cruise"
                elif mission_state == "TERMINAL_DESCENT":
                    vps_mode = "SAT-NCC" if drone_alt >= 65.0 else "OPTFLOW"
                    badge, bg, key = "1x DESCENT -> TARGET", (35, 165, 65), "descent"
                else:
                    vps_mode = "ANCHOR" if drone_alt < 65.0 else "SAT-NCC"
                    badge, bg, key = "1x CLIMB (NO GPS)", (180, 120, 30), "climb"
                alt_hist.append(drone_alt)
                spd_hist.append(drone_spd)
                err_hist.append(max(0.0, vps_err_m))
                corr_hist.append(max(0.0, min(1.0, vps_corr)))
                emit_frame(badge, bg)
                counts[key] += 1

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
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22",
        "-movflags", "+faststart", out_mp4,
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    os.remove(tmp_mp4)
    print(f"Wrote MP4 -> {out_mp4}")

    if out_gif:
        Path(out_gif).parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([
            "ffmpeg", "-y", "-i", out_mp4,
            "-vf", "fps=8,scale=960:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=64[p];[s1][p]paletteuse=dither=bayer",
            out_gif,
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        print(f"Wrote GIF -> {out_gif}")

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Render 3x2 1080p Mission Control demo MP4 + GIF.")
    parser.add_argument("bag", help="Input MCAP rosbag2 directory")
    parser.add_argument("out_mp4", help="Output H.264 MP4 path")
    parser.add_argument("--gif", default=None, help="Optional output GIF path")
    parser.add_argument("--fps", type=float, default=15.0, help="Output video FPS")
    args = parser.parse_args()
    return render_mission_control(args.bag, args.out_mp4, args.gif, args.fps)


if __name__ == "__main__":
    raise SystemExit(main())
