#!/usr/bin/env python3
"""v9.0 PX4 Baylands 1.2 km Unified Autonomy Recorder & Live 3x2 Telemetry Wall.

Clean separated 3x2 1080p layout (640x521 per tile, ZERO vertically squished strips, ZERO end-card):
  TL: FPV Camera + Tactical HUD + live YOLO11s target bounding box
  TM: 3rd-Person Chase Cam (real PX4 OpenRobotics/Baylands park)
  TR: True 3D Isometric Voxel Occupancy + 3D A* Spline (native 640x521)
  BL: Depth Perception (RGB-D or OpenVINO MiDaS CPU, natural 4:3 aspect)
  BM: Nadir Patch + SAT-NCC Correlation Heatmap (top) + Live EW Spoof CUSUM Plot (bottom)
  BR: Baylands Overhead Map (1.2 km circuit, true track, spoofed GNSS drift ghost)
      + Live 0-1.25 km Elevation Profile Strip + 6-KPI Telemetry Deck
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import os
import pathlib
import signal
import struct
import subprocess
import sys
import threading
import time

import cv2
import numpy as np
from PIL import Image as PilImage, ImageDraw

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
ORTHO_JPG = REPO_ROOT / "maps" / "baylands_ortho_ref.jpg"
DEM_BIN = REPO_ROOT / "maps" / "baylands_dem.bin"
OBS_PTS_NPY = REPO_ROOT / "maps" / "baylands_obs_pts.npy"
META_JSON = REPO_ROOT / "maps" / "baylands_meta.json"
ABLATION_CSV = REPO_ROOT / "docs" / "results" / "baylands_ablation.csv"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import tactical_hud  # noqa: E402

BANNER_H = 38
TILE_W, TILE_H = 640, 521
CLEANUP_TOKENS = ["gz sim", "px4_sitl", "/px4", "MicroXRCEAgent", "parameter_bridge", "valley_planner_node", "yolo_detector"]


def safe_cleanup() -> None:
    my_pid = os.getpid()
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            out = subprocess.check_output(["ps", "-eo", "pid,args"], text=True, timeout=3.0)
        except Exception:
            return
        killed = False
        for line in out.splitlines()[1:]:
            parts = line.strip().split(None, 1)
            if len(parts) != 2:
                continue
            try:
                pid = int(parts[0])
            except ValueError:
                continue
            args = parts[1]
            if pid == my_pid or "python3 -c" in args or "record_baylands_demo.py" in args:
                continue
            if any(tok in args for tok in CLEANUP_TOKENS):
                try:
                    os.kill(pid, sig)
                    killed = True
                except OSError:
                    pass
        if not killed:
            break
        time.sleep(1.0 if sig == signal.SIGTERM else 0.4)


def load_dem_binary(path: pathlib.Path):
    if not path.is_file():
        return None
    raw = path.read_bytes()
    nx, ny = struct.unpack_from("<ii", raw, 0)
    xmin, xmax, ymin, ymax = struct.unpack_from("<dddd", raw, 8)
    arr = np.frombuffer(raw, dtype=np.float32, offset=40).reshape((ny, nx))
    return arr, (nx, ny, xmin, xmax, ymin, ymax)


def sample_dem(dem_tuple, x: float, y: float) -> float:
    if dem_tuple is None:
        return -1.5
    arr, (nx, ny, xmin, xmax, ymin, ymax) = dem_tuple
    fx = max(0.0, min(nx - 1.001, (x - xmin) / (xmax - xmin) * (nx - 1)))
    fy = max(0.0, min(ny - 1.001, (y - ymin) / (ymax - ymin) * (ny - 1)))
    ix, iy = int(fx), int(fy)
    tx, ty = fx - ix, fy - iy
    v00, v10 = float(arr[iy, ix]), float(arr[iy, ix + 1])
    v01, v11 = float(arr[iy + 1, ix]), float(arr[iy + 1, ix + 1])
    return (v00 * (1 - tx) + v10 * tx) * (1 - ty) + (v01 * (1 - tx) + v11 * tx) * ty


def stamp_bar(tile: np.ndarray, title: str, badge: str = "", badge_rgb=(56, 189, 248)) -> np.ndarray:
    """Fast pure-OpenCV header bar (zero PIL round-trip, <0.2ms per tile)."""
    roi = tile[0:30, 0:TILE_W]
    cv2.multiply(roi, 0.14, dst=roi, dtype=cv2.CV_8U)
    cv2.add(roi, (15.0, 11.0, 8.0, 0.0), dst=roi)
    cv2.rectangle(tile, (0, 0), (TILE_W - 1, 29), (58, 44, 32), 1)
    cv2.putText(tile, title, (10, 19), cv2.FONT_HERSHEY_DUPLEX, 0.42, (240, 232, 226), 1, cv2.LINE_AA)
    if badge:
        bgr = (int(badge_rgb[2]), int(badge_rgb[1]), int(badge_rgb[0]))
        (tw, _), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_DUPLEX, 0.40, 1)
        cv2.putText(tile, badge, (TILE_W - 10 - tw, 19), cv2.FONT_HERSHEY_DUPLEX, 0.40, bgr, 1, cv2.LINE_AA)
    return tile


def make_banner(dist_m: float, total_m: float, t_elapsed: float, depth_src: str, fsm: str, metrics: dict, obs_hits: int) -> np.ndarray:
    """Fast pure-OpenCV top banner (zero PIL round-trip, pure ASCII)."""
    bar = np.full((BANNER_H, 1920, 3), (16, 11, 7), dtype=np.uint8)
    cv2.line(bar, (0, BANNER_H - 1), (1920, BANNER_H - 1), (180, 130, 48), 1)
    cv2.putText(bar, "AEGIS // v10.0 | BAYLANDS 1.3 km | CLOSED-LOOP VPS + LIDAR + WIND 3.5m/s + 60 FPS", (16, 24), cv2.FONT_HERSHEY_DUPLEX, 0.46, (249, 245, 241), 1, cv2.LINE_AA)
    ew = metrics.get("ew_state", "NOMINAL")
    ew_bgr = (68, 68, 239) if ew == "SPOOF" else (129, 185, 16)
    mid_txt = f"{fsm}  |  WP {metrics.get('wp_idx', 0)}/{max(1, metrics.get('wp_tot', 1)-1)}  |  EW: {ew}"
    (mtw, _), _ = cv2.getTextSize(mid_txt, cv2.FONT_HERSHEY_DUPLEX, 0.46, 1)
    cv2.putText(bar, mid_txt, (1110 - mtw // 2, 24), cv2.FONT_HERSHEY_DUPLEX, 0.46, ew_bgr, 1, cv2.LINE_AA)
    hit_bgr = (129, 185, 16) if obs_hits == 0 else (68, 68, 239)
    rt_txt = f"{dist_m:.0f}/{total_m:.0f}m  |  HITS: {obs_hits}  |  {depth_src.upper()}  |  T+{t_elapsed:05.1f}s"
    (rtw, _), _ = cv2.getTextSize(rt_txt, cv2.FONT_HERSHEY_DUPLEX, 0.46, 1)
    cv2.putText(bar, rt_txt, (1904 - rtw, 24), cv2.FONT_HERSHEY_DUPLEX, 0.46, hit_bgr, 1, cv2.LINE_AA)
    return bar


def stabilize_chase_frame(chase_im: np.ndarray, roll_deg: float, pitch_deg: float) -> np.ndarray:
    """Horizon-levelled 3rd-person chase camera with zero black borders (correct counter-roll sign)."""
    h, w = chase_im.shape[:2]
    angle = max(-25.0, min(25.0, -roll_deg))
    dy = max(-32.0, min(32.0, -pitch_deg * 2.0))
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, 1.0)
    M[1, 2] += dy
    rot = cv2.warpAffine(chase_im, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # Crop center 84% so rotation & pitch shift never expose edge clamping
    cw, ch = int(w * 0.84), int(h * 0.84)
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    return cv2.resize(rot[y0:y0 + ch, x0:x0 + cw], (TILE_W, TILE_H), interpolation=cv2.INTER_LINEAR)


def render_bl_panel(depth_im, metrics: dict, depth_src: str) -> np.ndarray:
    """BL (640x521): Depth perception with forward-corridor threat box & closest-obstacle reticle."""
    if depth_im is None:
        bl = tactical_hud.render_standby_frame(TILE_W, TILE_H, "DEPTH MAP", "Waiting...")
        return stamp_bar(bl, f"DEPTH PERCEPTION ({depth_src.upper()})", f"MIN {metrics.get('min_depth', 38.0):.1f}m")
    bl = cv2.resize(depth_im, (TILE_W, TILE_H))
    # Subtle corner-bracketed forward-corridor box
    x1, y1, x2, y2 = int(TILE_W * 0.16), int(TILE_H * 0.18), int(TILE_W * 0.84), int(TILE_H * 0.82)
    bc = (150, 175, 200)
    blen = 22
    for (cx, cy, sx, sy) in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
        cv2.line(bl, (cx, cy), (cx + sx * blen, cy), bc, 1, cv2.LINE_AA)
        cv2.line(bl, (cx, cy), (cx, cy + sy * blen), bc, 1, cv2.LINE_AA)
    cv2.putText(bl, "FWD CORRIDOR", (x1 + 8, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.36, bc, 1, cv2.LINE_AA)

    min_d = float(metrics.get("min_depth", 38.0))
    mu_mv = metrics.get("min_uv", [-1, -1])
    if min_d < 30.0 and isinstance(mu_mv, list) and len(mu_mv) == 2 and mu_mv[0] >= 0 and mu_mv[1] >= 0:
        rx = int(max(18, min(TILE_W - 18, mu_mv[0] * (TILE_W / 320.0))))
        ry = int(max(44, min(TILE_H - 18, mu_mv[1] * (TILE_H / 240.0))))
        rcol = (68, 68, 245) if min_d < 6.5 else (40, 185, 250)
        cv2.circle(bl, (rx, ry), 13, rcol, 2, cv2.LINE_AA)
        cv2.line(bl, (rx - 19, ry), (rx - 7, ry), rcol, 1, cv2.LINE_AA)
        cv2.line(bl, (rx + 7, ry), (rx + 19, ry), rcol, 1, cv2.LINE_AA)
        cv2.line(bl, (rx, ry - 19), (rx, ry - 7), rcol, 1, cv2.LINE_AA)
        cv2.line(bl, (rx, ry + 7), (rx, ry + 19), rcol, 1, cv2.LINE_AA)
        cv2.putText(bl, f"{min_d:.1f}m", (rx + 16, ry + 5), cv2.FONT_HERSHEY_DUPLEX, 0.44, rcol, 1, cv2.LINE_AA)
    return stamp_bar(bl, f"DEPTH PERCEPTION ({depth_src.upper()})", f"MIN {min_d:.1f}m")


def render_bm_panel(vps_im, ew_hist: collections.deque, metrics: dict) -> np.ndarray:
    """BM (640x521): Top = Nadir + SAT-NCC Heatmap; Bottom = Scrolling EW Spoof CUSUM Plot."""
    tile = np.full((TILE_H, TILE_W, 3), (14, 18, 26), dtype=np.uint8)
    # Top: Nadir rectified patch + SAT-NCC correlation heatmap
    if vps_im is not None:
        vh = 266
        vw = TILE_W - 20
        tile[36:36 + vh, 10:10 + vw] = cv2.resize(vps_im, (vw, vh), interpolation=cv2.INTER_LINEAR)
        cv2.line(tile, (TILE_W // 2, 36), (TILE_W // 2, 36 + vh), (56, 72, 96), 1)
        cv2.putText(tile, "NADIR PATCH", (20, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (226, 232, 240), 1, cv2.LINE_AA)
        cv2.putText(tile, "SAT-NCC HEATMAP", (TILE_W // 2 + 10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (56, 205, 248), 1, cv2.LINE_AA)
    else:
        stand = tactical_hud.render_standby_frame(TILE_W - 20, 266, "SAT-NCC VPS", "Waiting...")
        tile[36:302, 10:TILE_W - 10] = stand

    # Bottom: Live Scrolling EW Spoof Integrity Plot (Innovation & CUSUM vs threshold)
    px0, py0, pw, ph = 14, 314, TILE_W - 28, 194
    cv2.rectangle(tile, (px0, py0), (px0 + pw, py0 + ph), (12, 16, 24), -1)
    cv2.rectangle(tile, (px0, py0), (px0 + pw, py0 + ph), (50, 66, 90), 1)
    # Grid lines
    for frac in (0.25, 0.5, 0.75):
        gy = int(py0 + ph - frac * (ph - 28))
        cv2.line(tile, (px0 + 1, gy), (px0 + pw - 1, gy), (28, 36, 52), 1)
    # CUSUM threshold line (14.0 on dynamic log10(1+y) scale so curves never clip!)
    ew_snap = list(ew_hist)
    max_raw = max([45.0] + [max(a, b) for a, b in ew_snap])
    max_log = math.log10(1.0 + max_raw * 1.15)
    def y_to_px(v: float) -> int:
        frac = math.log10(1.0 + max(0.0, v)) / max(1e-5, max_log)
        return int(py0 + ph - 8 - max(0.0, min(1.0, frac)) * (ph - 36))

    th_y = y_to_px(14.0)
    for gx in range(px0 + 4, px0 + pw - 4, 12):
        cv2.line(tile, (gx, th_y), (min(px0 + pw - 4, gx + 6), th_y), (80, 90, 240), 1)
    cv2.putText(tile, "SPOOF ALARM LIMIT (14)", (px0 + pw - 160, max(py0 + 30, th_y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (110, 120, 245), 1, cv2.LINE_AA)

    if len(ew_snap) >= 2:
        pts_in = []
        pts_cu = []
        n = len(ew_snap)
        for i, (innov, cusum) in enumerate(ew_snap):
            x = int(px0 + 6 + (i / max(1, n - 1)) * (pw - 12))
            pts_in.append((x, y_to_px(innov)))
            pts_cu.append((x, y_to_px(cusum)))
        cv2.polylines(tile, [np.array(pts_in, dtype=np.int32)], False, (248, 189, 56), 2, cv2.LINE_AA)
        cv2.polylines(tile, [np.array(pts_cu, dtype=np.int32)], False, (80, 110, 250), 2, cv2.LINE_AA)

    ew_state = metrics.get("ew_state", "NOMINAL")
    nav_src = metrics.get("nav_source", "GNSS")
    badge_c = (239, 68, 68) if ew_state == "SPOOF" else (16, 185, 129)
    hdr_txt = "GPS SPOOFED! -> CAMERA MAP NAV" if ew_state == "SPOOF" else "GPS HEALTHY (CHECKING vs CAMERA)"
    cv2.putText(tile, hdr_txt, (px0 + 10, py0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40,
                (70, 75, 245) if ew_state == "SPOOF" else (90, 220, 130), 1, cv2.LINE_AA)
    cv2.putText(tile, f"GPS vs CAM GAP {metrics.get('gnss_innov_m', 0.0):.1f}m | SPOOF METER {metrics.get('cusum', 0.0):.0f}",
                (px0 + pw - 295, py0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (210, 220, 232), 1, cv2.LINE_AA)

    return stamp_bar(tile, "CAMERA MAP MATCHER  +  ANTI-SPOOF GUARD", "CAM NAV" if ew_state == "SPOOF" else "GPS OK", badge_c)


def render_br_panel(ortho_bg, meta: dict, dem_tuple, trail_3d: list, spoof_trail: list, pos, yaw_deg: float, fsm: str, speed: float, metrics: dict, dist_m: float, total_m: float, min_true_clr: float, obs_hits: int) -> np.ndarray:
    """BR (640x521): Baylands Overhead Map + Elevation Profile + 6-KPI Telemetry Deck."""
    tile = np.full((TILE_H, TILE_W, 3), (18, 13, 9), dtype=np.uint8)
    mx0, my0, mx1, my1 = 12, 36, TILE_W - 12, 286  # 250 px map
    mw, mh = mx1 - mx0, my1 - my0
    tile[my0:my1, mx0:mx1] = ortho_bg
    cv2.rectangle(tile, (mx0, my0), (mx1, my1), (78, 60, 44), 1)
    xmin, xmax = float(meta["x_min"]), float(meta["x_max"])
    ymin, ymax = float(meta["y_min"]), float(meta["y_max"])

    def to_px(x: float, y: float):
        sx = int(mx0 + max(0.0, min(1.0, (x - xmin) / (xmax - xmin))) * (mw - 1))
        sy = int(my0 + max(0.0, min(1.0, (ymax - y) / (ymax - ymin))) * (mh - 1))
        return (sx, sy)

    # Planned 1.2 km circuit (subtle yellow)
    wps = meta.get("waypoints_xy", [])
    if len(wps) >= 2:
        pts = np.array([to_px(w[0], w[1]) for w in wps], dtype=np.int32)
        cv2.polylines(tile, [pts], False, (40, 195, 220), 1, cv2.LINE_AA)
        for w in wps[1:-1]:
            cv2.circle(tile, to_px(w[0], w[1]), 3, (40, 195, 220), -1)

    # Spoofed GNSS drift ghost track (dashed red)
    if len(spoof_trail) >= 2 and metrics.get("ew_state") == "SPOOF":
        for i in range(0, len(spoof_trail) - 1, 2):
            p1 = to_px(spoof_trail[i][0], spoof_trail[i][1])
            p2 = to_px(spoof_trail[i + 1][0], spoof_trail[i + 1][1])
            cv2.line(tile, p1, p2, (70, 70, 245), 2, cv2.LINE_AA)

    # Altitude-colored true drone track (emerald <=9m, cyan 9-16m, amber >16m AGL)
    if len(trail_3d) >= 2:
        for i in range(len(trail_3d) - 1):
            p0, p1 = trail_3d[i], trail_3d[i + 1]
            agl_s = 0.5 * ((p0[2] - sample_dem(dem_tuple, p0[0], p0[1])) + (p1[2] - sample_dem(dem_tuple, p1[0], p1[1])))
            col = (120, 225, 85) if agl_s <= 9.0 else ((248, 195, 56) if agl_s <= 16.0 else (40, 175, 250))
            cv2.line(tile, to_px(p0[0], p0[1]), to_px(p1[0], p1[1]), col, 2, cv2.LINE_AA)

    goal = metrics.get("tgt_xy", meta.get("goal_enu_m", [-95.0, 82.0]))
    gx, gy = to_px(goal[0], goal[1])
    cv2.circle(tile, (gx, gy), 7, (68, 68, 239), -1, cv2.LINE_AA)
    cv2.circle(tile, (gx, gy), 10, (255, 255, 255), 1, cv2.LINE_AA)

    if pos is not None:
        dx, dy = to_px(pos[0], pos[1])
        # Translucent live +-45 deg FOV heading cone
        fov_ov = tile.copy()
        y_rad = math.radians(yaw_deg)
        a_l = y_rad - math.radians(45.0)
        a_r = y_rad + math.radians(45.0)
        cone_r = 30.0
        cone = np.array([
            [dx, dy],
            [int(dx + cone_r * math.sin(a_l)), int(dy - cone_r * math.cos(a_l))],
            [int(dx + cone_r * math.sin(y_rad)), int(dy - cone_r * math.cos(y_rad))],
            [int(dx + cone_r * math.sin(a_r)), int(dy - cone_r * math.cos(a_r))],
        ], dtype=np.int32)
        cv2.fillConvexPoly(fov_ov, cone, (248, 189, 56), cv2.LINE_AA)
        cv2.addWeighted(fov_ov, 0.24, tile, 0.76, 0.0, tile)
        cv2.circle(tile, (dx, dy), 5, (129, 185, 16), -1, cv2.LINE_AA)
        cv2.circle(tile, (dx, dy), 7, (255, 255, 255), 1, cv2.LINE_AA)

    # Middle (74 px): Live Altitude vs Ground Elevation Profile Strip (dynamic scale + 6.2m NOE ref)
    ex0, ey0, ew, eh = 12, 294, TILE_W - 24, 74
    cv2.rectangle(tile, (ex0, ey0), (ex0 + ew, ey0 + eh), (15, 22, 34), -1)
    cv2.rectangle(tile, (ex0, ey0), (ex0 + ew, ey0 + eh), (52, 68, 92), 1)
    max_d = max(total_m, 100.0)
    z_lo = -3.0
    max_tz = max([p[2] for p in trail_3d], default=12.0)
    z_hi = max(20.0, max_tz + 2.5)
    # Dashed 6.2m NOE reference line (around z=4.7m ENU)
    noe_y = int(ey0 + eh - 4 - max(0.0, min(1.0, (4.7 - z_lo) / (z_hi - z_lo))) * (eh - 18))
    for rx in range(ex0 + 4, ex0 + ew - 4, 10):
        cv2.line(tile, (rx, noe_y), (min(ex0 + ew - 4, rx + 5), noe_y), (70, 125, 85), 1)
    cv2.putText(tile, "NOE", (ex0 + ew - 28, max(ey0 + 13, noe_y - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (95, 165, 110), 1, cv2.LINE_AA)
    if len(trail_3d) >= 2:
        ds = [0.0]
        for i in range(1, len(trail_3d)):
            ds.append(ds[-1] + math.hypot(trail_3d[i][0] - trail_3d[i - 1][0], trail_3d[i][1] - trail_3d[i - 1][1]))
        g_pts = []
        a_pts = []
        for i in range(len(trail_3d)):
            px = int(ex0 + max(0.0, min(1.0, ds[i] / max_d)) * (ew - 1))
            gz = sample_dem(dem_tuple, trail_3d[i][0], trail_3d[i][1])
            py_g = int(ey0 + eh - 4 - max(0.0, min(1.0, (gz - z_lo) / (z_hi - z_lo))) * (eh - 18))
            py_a = int(ey0 + eh - 4 - max(0.0, min(1.0, (trail_3d[i][2] - z_lo) / (z_hi - z_lo))) * (eh - 18))
            g_pts.append((px, py_g))
            a_pts.append((px, py_a))
        poly = [(g_pts[0][0], ey0 + eh - 2)] + g_pts + [(g_pts[-1][0], ey0 + eh - 2)]
        cv2.fillPoly(tile, [np.array(poly, dtype=np.int32)], (48, 66, 52))
        cv2.polylines(tile, [np.array(g_pts, dtype=np.int32)], False, (108, 168, 118), 1, cv2.LINE_AA)
        cv2.polylines(tile, [np.array(a_pts, dtype=np.int32)], False, (248, 189, 56), 2, cv2.LINE_AA)
    cv2.putText(tile, f"ALT / DEM PROFILE (0-{max_d/1000:.2f} km, max {z_hi:.0f}m)", (ex0 + 8, ey0 + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (175, 194, 218), 1, cv2.LINE_AA)

    # Bottom: 6-card KPI Deck
    nav_err = float(metrics.get("nav_err_m", 0.0))
    vps_str = f"{nav_err:.1f}m | c={metrics.get('vps_corr', 0.0):.2f}"
    yolo_ok = metrics.get("yolo_ok", False)
    cards = [
        ("FSM / WP", f"{fsm[:9]} W{metrics.get('wp_idx', 0)}", (56, 189, 248)),
        ("NAV / WIND", f"{'CAM-VPS' if metrics.get('ew_state') == 'SPOOF' else 'GPS'} | 3.5m/s",
         (239, 68, 68) if metrics.get("ew_state") == "SPOOF" else (16, 185, 129)),
        ("CLOSED-LOOP VPS", vps_str, (16, 185, 129)),
        ("DIST / SPD", f"{dist_m:.0f}m | {speed:.1f}m/s", (245, 158, 11)),
        ("A* / YOLO", f"{metrics.get('plan_ms', 0.0):.0f}ms | {'LOCK' if yolo_ok else 'IDLE'}",
         (16, 185, 129) if yolo_ok else (148, 163, 184)),
        ("3D CLR / HITS", f"{min_true_clr:.1f}m | H:{obs_hits}",
         (16, 185, 129) if obs_hits == 0 else (239, 68, 68)),
    ]
    cw = (TILE_W - 24 - 12) // 3
    ch = 64
    for idx, (lbl, val, col) in enumerate(cards):
        row, ci = divmod(idx, 3)
        x0 = 12 + ci * (cw + 6)
        y0 = 376 + row * (ch + 6)
        cv2.rectangle(tile, (x0, y0), (x0 + cw, y0 + ch), (34, 22, 15), -1)
        cv2.rectangle(tile, (x0, y0), (x0 + cw, y0 + ch), (74, 52, 36), 1)
        cv2.putText(tile, lbl, (x0 + 8, y0 + 21), cv2.FONT_HERSHEY_DUPLEX, 0.36, (173, 148, 130), 1, cv2.LINE_AA)
        bgr = (int(col[2]), int(col[1]), int(col[0]))
        cv2.putText(tile, val, (x0 + 8, y0 + 49), cv2.FONT_HERSHEY_DUPLEX, 0.48, bgr, 1, cv2.LINE_AA)
    return stamp_bar(tile, "BAYLANDS OVERHEAD MAP  (1.3 km CIRCUIT)", f"{dist_m:.0f}/{total_m:.0f}m")


class ArOverlaySmoother:
    """Screen-space EMA smoother for FPV AR centerline + corridor gates, plus jitter telemetry."""

    def __init__(self, alpha_path: float = 0.25, alpha_gate: float = 0.22, max_step_px: float = 14.0, n_pts: int = 16):
        self.alpha_path = alpha_path
        self.alpha_gate = alpha_gate
        self.max_step_px = max_step_px
        self.n_pts = n_pts
        self.path_ema: np.ndarray | None = None
        self.gates_ema: dict[int, tuple[np.ndarray, float]] = {}  # t_tenths -> (box4, last_t)
        self.last_center_mid: np.ndarray | None = None

    def _resample(self, pts: list) -> np.ndarray | None:
        arr = np.array([[float(p[0]), float(p[1])] for p in pts if len(p) >= 2], dtype=np.float32)
        if len(arr) < 2:
            return None
        seg = np.linalg.norm(arr[1:] - arr[:-1], axis=1)
        s = np.concatenate(([0.0], np.cumsum(seg)))
        if s[-1] < 1.0:
            return None
        u = np.linspace(0.0, s[-1], self.n_pts)
        rx = np.interp(u, s, arr[:, 0])
        ry = np.interp(u, s, arr[:, 1])
        return np.stack([rx, ry], axis=1).astype(np.float32)

    def update(self, metrics: dict, now_t: float | None = None) -> tuple[np.ndarray | None, list[list[int]], float | None]:
        t = time.monotonic() if now_t is None else now_t
        ar_pts = metrics.get("ar_path") or []
        raw_gates = metrics.get("ar_gates") or []
        jitter_px: float | None = None

        rs = self._resample(ar_pts)
        if rs is not None:
            if self.path_ema is None:
                self.path_ema = rs
            else:
                delta = self.alpha_path * (rs - self.path_ema)
                norms = np.linalg.norm(delta, axis=1, keepdims=True)
                scale = np.where(norms > self.max_step_px, self.max_step_px / np.maximum(norms, 1e-6), 1.0)
                self.path_ema = self.path_ema + delta * scale
            mid = self.path_ema[self.n_pts // 2]
            if self.last_center_mid is not None:
                jitter_px = float(np.linalg.norm(mid - self.last_center_mid))
            self.last_center_mid = mid.copy()
        else:
            self.path_ema = None
            self.last_center_mid = None

        seen_keys = set()
        out_gates: list[list[int]] = []
        for g in raw_gates:
            if len(g) < 5:
                continue
            key = int(g[4])
            seen_keys.add(key)
            box = np.array([float(g[0]), float(g[1]), float(g[2]), float(g[3])], dtype=np.float32)
            prev = self.gates_ema.get(key)
            if prev is None or (t - prev[1]) > 0.35:
                cur = box
            else:
                c_prev = 0.5 * (prev[0][:2] + prev[0][2:])
                delta = self.alpha_gate * (box - prev[0])
                c_delta = 0.5 * (delta[:2] + delta[2:])
                cn = float(np.linalg.norm(c_delta))
                if cn > self.max_step_px:
                    delta = delta * (self.max_step_px / cn)
                cur = prev[0] + delta
                if key in (14, 28) and jitter_px is None:
                    jitter_px = float(np.linalg.norm(0.5 * (cur[:2] + cur[2:]) - c_prev))
            self.gates_ema[key] = (cur, t)
            out_gates.append([int(round(cur[0])), int(round(cur[1])), int(round(cur[2])), int(round(cur[3])), key])

        for k in list(self.gates_ema.keys()):
            if k not in seen_keys and (t - self.gates_ema[k][1]) > 0.35:
                del self.gates_ema[k]
        return self.path_ema, out_gates, jitter_px


def draw_ar_path_on_fpv(fpv_bgr: np.ndarray, metrics: dict, smoother: ArOverlaySmoother | None = None) -> np.ndarray:
    """Aviation Highway-in-the-Sky AR: slender glowing centerline + 0.5s/1.0s/1.5s corridor gates."""
    if smoother is not None:
        sm_path, ar_gates, _ = smoother.update(metrics)
        ar_pts = sm_path.tolist() if sm_path is not None else []
    else:
        ar_pts = metrics.get("ar_path")
        ar_gates = metrics.get("ar_gates") or []
    if (not ar_pts or len(ar_pts) < 2) and not ar_gates:
        return fpv_bgr
    intent = metrics.get("intent", "NOE")
    palette = {
        "NOE":     ((85, 235, 120), (135, 255, 165)),
        "CLIMB":   ((248, 210, 56), (255, 240, 120)),
        "DESCEND": ((185, 232, 95), (210, 255, 140)),
        "CAUTION": ((40, 168, 250), (95, 210, 255)),
        "STRIKE":  ((68, 68, 245),  (110, 125, 255)),
        "EVADE":   ((255, 110, 235), (255, 185, 250)),
    }
    fill_c, line_c = palette.get(intent, palette["NOE"])
    out = fpv_bgr.copy()

    # 1) Corridor gates (drawn behind centerline; crisp 1px tactical brackets, skip tiny/off-screen)
    if ar_gates:
        g_ov = out.copy()
        for g in ar_gates:
            if len(g) < 5:
                continue
            x1, y1, x2, y2, _ = int(g[0]), int(g[1]), int(g[2]), int(g[3]), int(g[4])
            if (x2 - x1) < 14 or (y2 - y1) < 10 or x2 < 0 or x1 > out.shape[1] or y2 < 0 or y1 > out.shape[0]:
                continue
            cv2.rectangle(g_ov, (x1, y1), (x2, y2), fill_c, -1)
        cv2.addWeighted(g_ov, 0.08, out, 0.92, 0.0, out)
        for g in ar_gates:
            if len(g) < 5:
                continue
            x1, y1, x2, y2, dist_m = int(g[0]), int(g[1]), int(g[2]), int(g[3]), int(g[4])
            if (x2 - x1) < 14 or (y2 - y1) < 10 or x2 < 0 or x1 > out.shape[1] or y2 < 0 or y1 > out.shape[0]:
                continue
            bw = max(4, int(round((x2 - x1) * 0.24)))
            bh = max(4, int(round((y2 - y1) * 0.24)))
            cv2.line(out, (x1, y1), (x1 + bw, y1), line_c, 1, cv2.LINE_AA)
            cv2.line(out, (x1, y1), (x1, y1 + bh), line_c, 1, cv2.LINE_AA)
            cv2.line(out, (x2, y1), (x2 - bw, y1), line_c, 1, cv2.LINE_AA)
            cv2.line(out, (x2, y1), (x2, y1 + bh), line_c, 1, cv2.LINE_AA)
            cv2.line(out, (x1, y2), (x1 + bw, y2), line_c, 1, cv2.LINE_AA)
            cv2.line(out, (x1, y2), (x1, y2 - bh), line_c, 1, cv2.LINE_AA)
            cv2.line(out, (x2, y2), (x2 - bw, y2), line_c, 1, cv2.LINE_AA)
            cv2.line(out, (x2, y2), (x2, y2 - bh), line_c, 1, cv2.LINE_AA)
            cv2.putText(out, f"{dist_m}m", (x1, max(12, y1 - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.30, (18, 22, 28), 2, cv2.LINE_AA)
            cv2.putText(out, f"{dist_m}m", (x1, max(12, y1 - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.30, line_c, 1, cv2.LINE_AA)

    # 2) Slender glowing centerline with dark contrast outline (pops on both sky and grass)
    if ar_pts and len(ar_pts) >= 2:
        center = np.array([[int(p[0]), int(p[1])] for p in ar_pts if len(p) >= 2], dtype=np.int32)
        if len(center) >= 2:
            glow = out.copy()
            cv2.polylines(glow, [center], False, fill_c, 6, cv2.LINE_AA)
            cv2.addWeighted(glow, 0.28, out, 0.72, 0.0, out)
            cv2.polylines(out, [center], False, (18, 22, 28), 4, cv2.LINE_AA)
            cv2.polylines(out, [center], False, line_c, 2, cv2.LINE_AA)

    # 3) Aviation Flight Path Vector (exact live velocity direction symbol)
    fpv_vel = metrics.get("fpv_vel")
    if fpv_vel and len(fpv_vel) == 2:
        vx, vy = int(fpv_vel[0]), int(fpv_vel[1])
        if 10 <= vx <= out.shape[1] - 10 and 10 <= vy <= out.shape[0] - 10:
            col_v = (255, 250, 220)
            cv2.circle(out, (vx, vy), 6, (18, 22, 28), 3, cv2.LINE_AA)
            cv2.line(out, (vx - 13, vy), (vx - 6, vy), (18, 22, 28), 3, cv2.LINE_AA)
            cv2.line(out, (vx + 6, vy), (vx + 13, vy), (18, 22, 28), 3, cv2.LINE_AA)
            cv2.line(out, (vx, vy - 6), (vx, vy - 11), (18, 22, 28), 3, cv2.LINE_AA)
            cv2.circle(out, (vx, vy), 6, col_v, 1, cv2.LINE_AA)
            cv2.line(out, (vx - 13, vy), (vx - 6, vy), col_v, 1, cv2.LINE_AA)
            cv2.line(out, (vx + 6, vy), (vx + 13, vy), col_v, 1, cv2.LINE_AA)
            cv2.line(out, (vx, vy - 6), (vx, vy - 11), col_v, 1, cv2.LINE_AA)
    return out


def draw_yolo_box(fpv_tile: np.ndarray, metrics: dict, src_w: int = 480, src_h: int = 360) -> None:
    if not metrics.get("yolo_ok"):
        return
    box = metrics.get("yolo_box", [0, 0, 0, 0])
    if len(box) != 4 or box[2] <= box[0] or box[3] <= box[1]:
        return
    sx = TILE_W / float(max(1, src_w))
    sy = TILE_H / float(max(1, src_h))
    x1, y1, x2, y2 = int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy)
    cv2.rectangle(fpv_tile, (x1, y1), (x2, y2), (55, 70, 245), 2, cv2.LINE_AA)
    lbl = f"YOLO26n TARGET {metrics.get('yolo_conf', 0.0)*100:.0f}%"
    cv2.putText(fpv_tile, lbl, (x1, max(44, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (70, 85, 255), 2, cv2.LINE_AA)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--depth-source", choices=["rgbd", "mono_openvino"], default="rgbd")
    parser.add_argument("--cruise-speed", type=float, default=12.0)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--attach", action="store_true")
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--fps", type=int, default=0, help="Target FPS (default: 60 when --record, 30 when --display)")
    parser.add_argument("--timeout", type=float, default=260.0)
    parser.add_argument("--fail-fast", dest="fail_fast", action="store_true", default=None, help="Abort non-recording runs on hit/crash/drift")
    parser.add_argument("--no-fail-fast", dest="fail_fast", action="store_false", help="Disable fail-fast early abort")
    args = parser.parse_args()
    if args.fps <= 0:
        args.fps = 60 if args.record else 30
    if args.fail_fast is None:
        args.fail_fast = (not args.record) and (not args.attach)

    meta = json.loads(META_JSON.read_text(encoding="utf-8"))
    ortho = cv2.imread(str(ORTHO_JPG), cv2.IMREAD_COLOR)
    if ortho is None:
        ortho_bg = np.full((250, TILE_W - 24, 3), (24, 34, 24), dtype=np.uint8)
    else:
        ortho_bg = np.clip(cv2.resize(ortho, (TILE_W - 24, 250), interpolation=cv2.INTER_AREA).astype(np.float32) * 0.85, 0, 255).astype(np.uint8)
    dem_tuple = load_dem_binary(DEM_BIN)
    obs_tree = None
    if OBS_PTS_NPY.is_file():
        from scipy.spatial import cKDTree
        obs_pts = np.load(OBS_PTS_NPY)
        obs_tree = cKDTree(obs_pts)
        print(f"[OBS CHECK] Loaded {len(obs_pts)} exact 1.0m 3D Baylands obstacle points", flush=True)
    goal = meta.get("goal_enu_m", [-95.0, 82.0])
    total_m = float(meta.get("total_route_m", 1213.3))

    proc = None
    if not args.attach:
        safe_cleanup()

    import rclpy
    from rclpy.node import Node
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
    from cv_bridge import CvBridge
    from geometry_msgs.msg import PoseStamped
    from sensor_msgs.msg import Image
    from std_msgs.msg import String
    from rosgraph_msgs.msg import Clock
    from px4_msgs.msg import VehicleOdometry

    if not args.attach:
        cam_fps = 60 if (args.record and args.fps >= 50) else 30
        viz_hz = 60.0 if (args.record and args.fps >= 50) else 30.0
        cmd = (
            f"ros2 launch pursuit_bringup baylands_mission.launch.py headless:=true "
            f"depth_source:={args.depth_source} cruise_speed:={args.cruise_speed} "
            f"camera_fps:={cam_fps} viz_rate_hz:={viz_hz}"
        )
        print(f"[BAYLANDS v9.4] Launching {args.depth_source} @ {args.cruise_speed} m/s (cam={cam_fps}Hz, viz={viz_hz:.0f}Hz, fps={args.fps}) ...", flush=True)
        proc = subprocess.Popen(["bash", "-lc", cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    else:
        print(f"[BAYLANDS v9.4] Attached to live ROS 2 topics (display={args.display}, fps={args.fps})", flush=True)

    rclpy.init()
    node = Node("baylands_demo_recorder")
    cv_br = CvBridge()
    qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=3)
    img_qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=2)

    data_lock = threading.Lock()
    data = {
        "fpv": None, "fpv_ar": None, "chase": None, "depth": None, "vmap": None, "vps": None,
        "fsm": "BOOT", "pos": None, "speed": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 90.0,
        "metrics": {}, "impact": False,
    }
    trail_3d = []
    spoof_trail = []
    ew_hist = collections.deque(maxlen=120)
    infer_samples, plan_samples, speed_samples, vps_errs, vps_corrs, nav_err_samples = [], [], [], [], [], []
    yaw_rate_samples, az_samples, ar_jitter_samples, alt_err_samples = [], [], [], []
    ar_smoother = ArOverlaySmoother(alpha_path=0.25, alpha_gate=0.22, max_step_px=14.0)
    min_depth_seen = 99.0
    min_true_clr = 99.0
    obs_hits = 0
    hit_samples = []
    crashes = 0
    ew_detected = False
    yolo_ever_ok = False
    t_start = time.time()
    t_transit = None
    t_impact = None
    sim_t = 0.0
    sim_t_start = None
    sim_t_transit = None
    sim_t_impact = None
    has_sim_clock = False
    prev_odom_t = None
    prev_yaw_deg = None
    prev_vz = None
    chase_roll_filt = 0.0
    chase_pitch_filt = 0.0

    def on_clock(msg: Clock):
        nonlocal sim_t, sim_t_start, has_sim_clock
        t = float(msg.clock.sec) + float(msg.clock.nanosec) * 1e-9
        sim_t = t
        if not has_sim_clock:
            sim_t_start = t
            has_sim_clock = True

    def on_img(key):
        def _cb(msg):
            try:
                im = cv_br.imgmsg_to_cv2(msg, "bgr8").copy()
                with data_lock:
                    data[key] = im
            except Exception:
                pass
        return _cb

    def on_state(msg: String):
        nonlocal t_transit, t_impact, sim_t_transit, sim_t_impact
        s = msg.data.strip()
        data["fsm"] = s
        if s == "VALLEY_3D_PLAN" and t_transit is None:
            t_transit = time.time()
            sim_t_transit = sim_t if has_sim_clock else None
        if s == "IMPACT":
            data["impact"] = True
            if t_impact is None:
                t_impact = time.time()
                sim_t_impact = sim_t if has_sim_clock else None

    def on_metrics(msg: String):
        nonlocal min_depth_seen, ew_detected, yolo_ever_ok
        try:
            m = json.loads(msg.data)
            data["metrics"] = m
            if m.get("infer_ms", 0.0) > 0: infer_samples.append(m["infer_ms"])
            if m.get("plan_ms", 0.0) > 0: plan_samples.append(m["plan_ms"])
            if m.get("vps_err_m", -1.0) >= 0: vps_errs.append(m["vps_err_m"])
            if m.get("vps_corr", 0.0) > 0: vps_corrs.append(m["vps_corr"])
            md = float(m.get("min_depth", 99.0))
            if data["fsm"] == "VALLEY_3D_PLAN" and md < min_depth_seen:
                min_depth_seen = md
            if m.get("ew_state") == "SPOOF":
                ew_detected = True
                if data["fsm"] == "VALLEY_3D_PLAN" and m.get("nav_err_m") is not None:
                    nav_err_samples.append(float(m["nav_err_m"]))
            if data["fsm"] == "VALLEY_3D_PLAN":
                if m.get("alt_err_m") is not None:
                    alt_err_samples.append(abs(float(m["alt_err_m"])))
                if m.get("ar_jitter_px") is not None:
                    ar_jitter_samples.append(float(m["ar_jitter_px"]))
                elif (not args.display) and (not args.record):
                    _, _, jp = ar_smoother.update(m)
                    if jp is not None:
                        ar_jitter_samples.append(jp)
                sx, sy = m.get("spoof_x"), m.get("spoof_y")
                if sx is not None and sy is not None:
                    if not spoof_trail or math.hypot(sx - spoof_trail[-1][0], sy - spoof_trail[-1][1]) > 2.5:
                        spoof_trail.append((sx, sy))
            if m.get("yolo_ok"):
                yolo_ever_ok = True
            ew_hist.append((float(m.get("gnss_innov_m", 0.0)), float(m.get("cusum", 0.0))))
        except Exception:
            pass

    def on_odom(msg: VehicleOdometry):
        nonlocal prev_odom_t, prev_yaw_deg, prev_vz, crashes
        vx, vy, vz = float(msg.velocity[1]), float(msg.velocity[0]), -float(msg.velocity[2])
        spd = math.sqrt(vx * vx + vy * vy + vz * vz)
        data["speed"] = spd
        if data["fsm"] == "VALLEY_3D_PLAN": speed_samples.append(spd)
        w, x, y, z = float(msg.q[0]), float(msg.q[1]), float(msg.q[2]), float(msg.q[3])
        roll = math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))))
        yaw = math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))) % 360.0
        data["roll"] = roll
        data["pitch"] = pitch
        data["yaw"] = yaw
        if data["fsm"] == "VALLEY_3D_PLAN":
            if abs(roll) > 65.0 or abs(pitch) > 65.0:
                crashes += 1
            cur_t = sim_t if has_sim_clock else time.time()
            if prev_odom_t is not None and (cur_t - prev_odom_t) >= 0.04:
                dt = cur_t - prev_odom_t
                dy = (yaw - prev_yaw_deg + 540.0) % 360.0 - 180.0
                yaw_rate_samples.append(abs(dy) / dt)
                az_samples.append(abs(vz - prev_vz) / dt)
                prev_odom_t = cur_t
                prev_yaw_deg = yaw
                prev_vz = vz
            elif prev_odom_t is None:
                prev_odom_t = cur_t
                prev_yaw_deg = yaw
                prev_vz = vz

    def on_pose(msg: PoseStamped):
        nonlocal min_true_clr, obs_hits
        p = msg.pose.position
        data["pos"] = (p.x, p.y, p.z)
        if not trail_3d or math.hypot(p.x - trail_3d[-1][0], p.y - trail_3d[-1][1]) > 1.5:
            trail_3d.append((p.x, p.y, p.z))
        if obs_tree is not None and data["fsm"] in ("VALLEY_3D_PLAN", "VILLAGE_ACQUIRE"):
            d_pt, _ = obs_tree.query([p.x, p.y, p.z])
            clr = float(d_pt) - 0.35
            if clr < min_true_clr:
                min_true_clr = clr
            if clr < 0.45:
                obs_hits += 1
                if len(hit_samples) < 8:
                    hit_samples.append((round(p.x, 1), round(p.y, 1), round(p.z, 1), round(clr, 2)))

    node.create_subscription(Image, "/camera/image_raw", on_img("fpv"), img_qos)
    node.create_subscription(Image, "/valley/fpv_ar", on_img("fpv_ar"), img_qos)
    node.create_subscription(Image, "/chase_camera/image_raw", on_img("chase"), img_qos)
    node.create_subscription(Image, "/valley/debug_depth", on_img("depth"), img_qos)
    node.create_subscription(Image, "/valley/debug_map", on_img("vmap"), img_qos)
    node.create_subscription(Image, "/valley/debug_vps", on_img("vps"), img_qos)
    node.create_subscription(String, "/valley/state", on_state, 10)
    node.create_subscription(String, "/valley/metrics", on_metrics, 10)
    node.create_subscription(VehicleOdometry, "/fmu/out/vehicle_odometry", on_odom, qos)
    node.create_subscription(PoseStamped, "/drone/ground_truth/pose", on_pose, 10)
    node.create_subscription(Clock, "/clock", on_clock, qos)

    executor = SingleThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()

    master_mp4 = REPO_ROOT / "docs" / "media" / "v9_baylands_hero_1080p60.mp4"
    mp4_path = REPO_ROOT / "docs" / "media" / "v9_baylands_hero.mp4"
    gif_path = REPO_ROOT / "docs" / "media" / "v9_baylands_hero.gif"
    ff_proc = None
    if args.record:
        mp4_path.parent.mkdir(parents=True, exist_ok=True)
        ff_proc = subprocess.Popen([
            "ffmpeg", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", "1920x1080", "-pix_fmt", "bgr24",
            "-r", str(args.fps),
            "-i", "-",
            "-c:v", "libx264", "-preset", "fast", "-crf", "20",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(master_mp4),
        ], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    win_name = "AEGIS v9.4 - PX4 Baylands 1.3km Smooth 3D NOE"
    if args.display:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, 1280, 720)

    stop_requested = False
    def _on_sig(_s, _f):
        nonlocal stop_requested
        stop_requested = True
    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    last_wall_frame_t = 0.0
    next_sim_frame_t = None
    frame_dt = 1.0 / float(max(1, args.fps))
    frames_written = 0
    need_render = (ff_proc is not None) or args.display
    wall_hard_cap = max(750.0, args.timeout * 3.2)
    next_hb_t = 15.0
    nav_bad_since = None
    last_wp_idx = None
    last_wp_t = 0.0
    try:
        while not stop_requested:
            now = time.time()
            wall_elapsed = now - t_start
            sim_el = (sim_t - sim_t_start) if (has_sim_clock and sim_t_start is not None) else wall_elapsed
            if not args.attach:
                if has_sim_clock and sim_t_start is not None:
                    if sim_el >= args.timeout or wall_elapsed >= wall_hard_cap:
                        break
                elif wall_elapsed >= args.timeout:
                    break
                if sim_el >= next_hb_t:
                    next_hb_t += 15.0
                    mh = data["metrics"]
                    clr_hb = min_true_clr if min_true_clr < 90.0 else 99.9
                    print(
                        f"[HEARTBEAT] t={sim_el:.0f}s fsm={data['fsm']} wp={mh.get('wp_idx', 0)}/{max(1, mh.get('wp_tot', 1)-1)} "
                        f"dist={float(mh.get('dist_m', 0.0)):.0f}m agl={float(mh.get('agl', 0.0)):.1f}m "
                        f"nav_err={float(mh.get('nav_err_m', 0.0)):.2f}m obs_hits={obs_hits} min_clr={clr_hb:.2f}m",
                        flush=True,
                    )
                if args.fail_fast and data["fsm"] in ("VALLEY_3D_PLAN", "VILLAGE_ACQUIRE"):
                    if crashes > 0 or obs_hits > 0:
                        clr_ab = min_true_clr if min_true_clr < 90.0 else 99.9
                        print(f"[FAIL-FAST ABORT] t={sim_el:.1f}s crashes={crashes} obs_hits={obs_hits} min_clr={clr_ab:.2f}m", flush=True)
                        break
                    nav_e_now = float(data["metrics"].get("nav_err_m", 0.0))
                    if ew_detected and nav_e_now > 12.0:
                        if nav_bad_since is None:
                            nav_bad_since = sim_el
                        elif (sim_el - nav_bad_since) > 2.0:
                            print(f"[FAIL-FAST ABORT] t={sim_el:.1f}s sustained nav_err={nav_e_now:.2f}m > 12.0m", flush=True)
                            break
                    else:
                        nav_bad_since = None
                    if data["fsm"] == "VALLEY_3D_PLAN":
                        wp_now = int(data["metrics"].get("wp_idx", 0))
                        if last_wp_idx is None or wp_now != last_wp_idx:
                            last_wp_idx = wp_now
                            last_wp_t = sim_el
                        elif (sim_el - last_wp_t) > 50.0:
                            print(f"[FAIL-FAST ABORT] t={sim_el:.1f}s wp stalled at {wp_now} for >50s", flush=True)
                            break
            time.sleep(0.004)
            with data_lock:
                fpv_im = data["fpv"].copy() if data["fpv"] is not None else None
                chase_im = data["chase"].copy() if data["chase"] is not None else None
                depth_im = data["depth"].copy() if data["depth"] is not None else None
                vmap_im = data["vmap"].copy() if data["vmap"] is not None else None
                vps_im = data["vps"].copy() if data["vps"] is not None else None

            should_emit = False
            emit_copies = 1
            if need_render and fpv_im is not None:
                if args.record and has_sim_clock:
                    if next_sim_frame_t is None:
                        next_sim_frame_t = sim_t
                    if sim_t >= next_sim_frame_t:
                        behind = int((sim_t - next_sim_frame_t) / frame_dt)
                        emit_copies = max(1, min(2, behind + 1))
                        next_sim_frame_t += emit_copies * frame_dt
                        if sim_t - next_sim_frame_t > 0.25:
                            next_sim_frame_t = sim_t
                        should_emit = True
                elif (now - last_wall_frame_t) >= frame_dt:
                    last_wall_frame_t = now
                    should_emit = True

            if should_emit:
                pos = data["pos"]
                m = data["metrics"]
                dist_m = float(m.get("dist_m", 0.0))
                rng_m = math.hypot(goal[0] - pos[0], goal[1] - pos[1]) if pos else None
                chase_roll_filt = 0.70 * chase_roll_filt + 0.30 * data["roll"]
                chase_pitch_filt = 0.70 * chase_pitch_filt + 0.30 * data["pitch"]
                t_disp = (sim_t - (sim_t_transit or sim_t_start)) if (has_sim_clock and sim_t_start is not None) else (now - (t_transit or t_start))
                tel = {
                    "mode": "v9.5-BAY",
                    "state": data["fsm"],
                    "nav_source": m.get("nav_source", "GNSS"),
                    "feed_label": "FPV-3D",
                    "ew_status": m.get("ew_state", "NOMINAL"),
                    "speed_mps": data["speed"],
                    "alt_m": m.get("agl", 0.0),
                    "roll_deg": data["roll"],
                    "pitch_deg": data["pitch"],
                    "yaw_deg": data["yaw"],
                    "range_m": rng_m,
                    "fps": float(args.fps),
                    "locked": bool(m.get("yolo_ok")) or data["fsm"] in ("TERMINAL_STRIKE", "IMPACT"),
                }
                fpv_ar = data["fpv_ar"] if data["fpv_ar"] is not None else draw_ar_path_on_fpv(fpv_im, m, ar_smoother)
                tl = tactical_hud.render_clean_hud(fpv_ar, tel, (TILE_W, TILE_H))
                draw_yolo_box(tl, m, fpv_im.shape[1], fpv_im.shape[0])
                if chase_im is not None:
                    tm = stabilize_chase_frame(chase_im, chase_roll_filt, chase_pitch_filt)
                else:
                    tm = tactical_hud.render_standby_frame(TILE_W, TILE_H, "CHASE CAM", "Waiting...")
                tm = stamp_bar(tm, "3RD-PERSON CHASE CAM - STABILIZED", f"WP {m.get('wp_idx', 0)}/{max(1, m.get('wp_tot', 1)-1)}")
                tr = cv2.resize(vmap_im, (TILE_W, TILE_H)) if vmap_im is not None else tactical_hud.render_standby_frame(TILE_W, TILE_H, "3D LIDAR", "Waiting...")
                tr = stamp_bar(tr, "3D LIDAR POINT CLOUD + SPLINE (HEADING-LOCKED)", f"{m.get('plan_ms', 0.0):.0f} ms")

                bl = render_bl_panel(depth_im, m, args.depth_source)
                bm = render_bm_panel(vps_im, ew_hist, m)
                clr_disp = min_true_clr if min_true_clr < 90.0 else 9.9
                br = render_br_panel(ortho_bg, meta, dem_tuple, list(trail_3d), list(spoof_trail), pos, data["yaw"], data["fsm"], data["speed"], m, dist_m, total_m, clr_disp, obs_hits)

                banner = make_banner(dist_m, total_m, max(0.0, t_disp), args.depth_source, data["fsm"], m, obs_hits)
                canvas = np.vstack([banner, np.hstack([tl, tm, tr]), np.hstack([bl, bm, br])])

                if ff_proc is not None and ff_proc.stdin is not None:
                    raw_bytes = canvas.tobytes()
                    for _ in range(emit_copies):
                        try:
                            ff_proc.stdin.write(raw_bytes)
                            frames_written += 1
                        except BrokenPipeError:
                            break
                if args.display:
                    cv2.imshow(win_name, cv2.resize(canvas, (1280, 720), interpolation=cv2.INTER_AREA))
                    if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                        break

            # Stop cleanly 1.5s sim-time after IMPACT (NO synthetic end-card!)
            if (not args.attach) and data["impact"]:
                if has_sim_clock and sim_t_impact is not None and (sim_t - sim_t_impact) > 1.5:
                    break
                if (not has_sim_clock) and t_impact is not None and (now - t_impact) > 1.5:
                    break
    finally:
        if args.display:
            try: cv2.destroyAllWindows()
            except Exception: pass
        if ff_proc is not None:
            try:
                if ff_proc.stdin is not None:
                    ff_proc.stdin.close()
                ff_proc.wait(timeout=120)
            except Exception:
                try: ff_proc.kill()
                except Exception: pass
        try: executor.shutdown()
        except Exception: pass
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()
        if proc is not None:
            try: os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception: pass
            safe_cleanup()

    if args.attach:
        return

    wall_total = max(1e-3, time.time() - t_start)
    sim_total = (sim_t - sim_t_start) if (has_sim_clock and sim_t_start is not None) else wall_total
    rtf = sim_total / wall_total
    if has_sim_clock and sim_t_impact is not None and sim_t_transit is not None:
        transit_s = sim_t_impact - sim_t_transit
    else:
        transit_s = (t_impact - t_transit) if (t_impact and t_transit) else (time.time() - (t_transit or t_start))
    avg_spd = float(np.mean(speed_samples)) if speed_samples else 0.0
    inf_p50 = float(np.median(infer_samples)) if infer_samples else 0.0
    pln_p50 = float(np.median(plan_samples)) if plan_samples else 0.0
    vps_p50 = float(np.median(vps_errs)) if vps_errs else -1.0
    corr_p50 = float(np.median(vps_corrs)) if vps_corrs else 0.0
    yr_p95 = float(np.percentile(yaw_rate_samples, 95)) if yaw_rate_samples else 0.0
    az_p95 = float(np.percentile(az_samples, 95)) if az_samples else 0.0
    dist_final = float(data["metrics"].get("dist_m", 0.0))
    clr_out = min_depth_seen if min_depth_seen < 90.0 else 0.0
    true_clr_out = min_true_clr if min_true_clr < 90.0 else 0.0

    nav_p50 = float(np.median(nav_err_samples)) if nav_err_samples else float(data["metrics"].get("nav_err_m", 0.0))
    ar_j_p95 = float(np.percentile(ar_jitter_samples, 95)) if ar_jitter_samples else 0.0
    alt_e_p50 = float(np.median(alt_err_samples)) if alt_err_samples else 0.0
    print(
        f"[BAYLANDS v10.0 RESULT] src={args.depth_source} impact={data['impact']} dist={dist_final:.1f}m "
        f"wp={data['metrics'].get('wp_idx', 0)}/{max(1, data['metrics'].get('wp_tot', 1)-1)} "
        f"crashes={crashes} obs_hits={obs_hits} min_true_clr={true_clr_out:.2f}m min_depth={clr_out:.2f}m "
        f"ew_spoof={ew_detected} yolo_ok={yolo_ever_ok} transit={transit_s:.2f}s avg_spd={avg_spd:.2f}m/s "
        f"yaw_rate_p95={yr_p95:.1f}deg/s az_p95={az_p95:.2f}m/s2 rtf={rtf:.2f}x fps={args.fps} "
        f"nav_err_p50={nav_p50:.2f}m vps_err_p50={vps_p50:.2f}m vps_corr_p50={corr_p50:.2f} "
        f"ar_jitter_p95={ar_j_p95:.1f}px alt_err_p50={alt_e_p50:.2f}m "
        f"infer_p50={inf_p50:.1f}ms plan_p50={pln_p50:.2f}ms tgt_xy={data['metrics'].get('tgt_xy', goal)} frames={frames_written}"
    )
    if hit_samples:
        print(f"[BAYLANDS v10.0 HIT SAMPLES] {hit_samples}")

    write_hdr = not ABLATION_CSV.is_file()
    ABLATION_CSV.parent.mkdir(parents=True, exist_ok=True)
    with ABLATION_CSV.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if write_hdr:
            w.writerow(["depth_source", "dist_m", "impact", "crashes", "obs_hits", "min_true_clr_m", "min_depth_m", "ew_spoof", "yolo_ok", "transit_s", "avg_speed_mps", "vps_err_p50_m", "vps_corr_p50", "infer_ms_p50", "plan_ms_p50"])
        w.writerow([args.depth_source, round(dist_final, 1), data["impact"], crashes, obs_hits, round(true_clr_out, 2), round(clr_out, 2), ew_detected, yolo_ever_ok, round(transit_s, 2), round(avg_spd, 2), round(vps_p50, 2), round(corr_p50, 2), round(inf_p50, 1), round(pln_p50, 2)])

    if args.record and master_mp4.is_file() and frames_written > 0:
        # GitHub-safe 720p60 H.264 shareable video
        subprocess.run([
            "ffmpeg", "-y", "-i", str(master_mp4),
            "-vf", "scale=1280:720",
            "-c:v", "libx264", "-preset", "fast", "-crf", "25",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(mp4_path),
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        # Compact GIF preview
        subprocess.run([
            "ffmpeg", "-y", "-i", str(mp4_path),
            "-vf", "fps=6,scale=760:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=80[p];[s1][p]paletteuse=dither=bayer",
            str(gif_path),
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        print(
            f"[BAYLANDS v9.4] Saved master {master_mp4} ({master_mp4.stat().st_size // 1024} KB), "
            f"720p60 {mp4_path} ({mp4_path.stat().st_size // 1024} KB) & {gif_path} ({gif_path.stat().st_size // 1024} KB)"
        )


if __name__ == "__main__":
    main()
