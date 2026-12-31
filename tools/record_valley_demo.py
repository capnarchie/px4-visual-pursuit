#!/usr/bin/env python3
"""v8.1 Steep Real Mountain Gorge DEM (AWS Terrarium) + PBR Rock/Meadow/Road
+ Shaded-Relief DEM Contour Map + Live Elevation Profile + Unified Zero-GPS SAT-NCC + 3D Voxel A*.

Records raw, authentic 1920x1080 H.264 MP4 + 800px GIF (ZERO end-card).
"""
from __future__ import annotations

import argparse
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
OBS_JSON = REPO_ROOT / "docs" / "results" / "valley_obstacles.json"
DEM_TOPO_PNG = REPO_ROOT / "maps" / "carpathian_dem_topo.png"
DEM_BIN = REPO_ROOT / "maps" / "carpathian_dem.bin"
SAT_META_JSON = REPO_ROOT / "maps" / "carpathian_meta.json"
ABLATION_CSV = REPO_ROOT / "docs" / "results" / "valley_ablation.csv"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import tactical_hud  # noqa: E402

BANNER_H = 38
TILE_W, TILE_H = 960, 521
CLEANUP_TOKENS = ["gz sim", "px4_sitl", "/px4", "MicroXRCEAgent", "parameter_bridge", "valley_planner_node"]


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
            if pid == my_pid or "python3 -c" in args or "record_valley_demo.py" in args:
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
        return 0.0
    arr, (nx, ny, xmin, xmax, ymin, ymax) = dem_tuple
    fx = max(0.0, min(nx - 1.001, (x - xmin) / (xmax - xmin) * (nx - 1)))
    fy = max(0.0, min(ny - 1.001, (y - ymin) / (ymax - ymin) * (ny - 1)))
    ix, iy = int(fx), int(fy)
    tx, ty = fx - ix, fy - iy
    v00, v10 = float(arr[iy, ix]), float(arr[iy, ix + 1])
    v01, v11 = float(arr[iy + 1, ix]), float(arr[iy + 1, ix + 1])
    return (v00 * (1 - tx) + v10 * tx) * (1 - ty) + (v01 * (1 - tx) + v11 * tx) * ty


def current_sector(x: float) -> str:
    if x < 18.0:
        return "SECTOR 1: CLEARING"
    if x < 155.0:
        return "SECTOR 2: GORGE FOREST"
    if x < 238.0:
        return "SECTOR 3: OUTPOST CHICANE"
    return "SECTOR 4: VILLAGE PLAZA"


def stamp_panel_bar(tile: np.ndarray, title: str, badge: str = "", badge_rgb=(56, 189, 248)) -> np.ndarray:
    tactical_hud._alpha_rect(tile, 0, 0, TILE_W, 32, (18, 13, 9), 0.88, (58, 44, 32), 1)
    rgb = cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)
    pil = PilImage.fromarray(rgb)
    draw = ImageDraw.Draw(pil)
    draw.text((12, 16), title, font=tactical_hud.get_font("ui_bold", 12), fill=(226, 232, 240), anchor="lm")
    if badge:
        draw.text((TILE_W - 12, 16), badge, font=tactical_hud.get_font("mono_bold", 11), fill=badge_rgb, anchor="rm")
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def make_broadcast_banner(x_m: float, t_elapsed: float, cols: int, depth_src: str, fsm: str, metrics: dict) -> np.ndarray:
    bar = np.full((BANNER_H, 1920, 3), (16, 11, 7), dtype=np.uint8)
    cv2.line(bar, (0, BANNER_H - 1), (1920, BANNER_H - 1), (180, 130, 48), 1)
    rgb = cv2.cvtColor(bar, cv2.COLOR_BGR2RGB)
    pil = PilImage.fromarray(rgb)
    draw = ImageDraw.Draw(pil)
    draw.text((18, 19), "AEGIS  //  v8.1  ·  3D CARPATHIAN DEM GORGE  ·  ZERO-GPS SAT-NCC + 3D VOXEL A*", font=tactical_hud.get_font("ui_bold", 14), fill=(241, 245, 249), anchor="lm")
    draw.text((1020, 19), f"{current_sector(x_m)}   |   {fsm}", font=tactical_hud.get_font("mono_bold", 12), fill=(56, 189, 248), anchor="mm")
    vps_corr = metrics.get("vps_corr", 0.0)
    col_rgb = (16, 185, 129) if cols == 0 else (239, 68, 68)
    draw.text((1902, 19), f"NCC {vps_corr:.2f}  |  {depth_src.upper()}  |  COLS: {cols}  |  T+{t_elapsed:05.1f}s", font=tactical_hud.get_font("mono_bold", 12), fill=col_rgb, anchor="rm")
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def prepare_topo_bg(sat_meta: dict, mw: int, mh: int) -> tuple[np.ndarray, float, float, float, float]:
    """Crop pre-rendered Shaded-Relief DEM Contour Map covering the gorge walls + corridor."""
    crop_x0, crop_x1 = -24.0, 384.0
    crop_y0, crop_y1 = -82.0, 82.0
    img = cv2.imread(str(DEM_TOPO_PNG), cv2.IMREAD_COLOR)
    if img is None:
        return np.full((mh, mw, 3), (22, 18, 12), dtype=np.uint8), crop_x0, crop_x1, crop_y0, crop_y1
    xmin, xmax = float(sat_meta["x_min"]), float(sat_meta["x_max"])
    ymin, ymax = float(sat_meta["y_min"]), float(sat_meta["y_max"])
    H, W = img.shape[:2]
    px0 = max(0, int((crop_x0 - xmin) / (xmax - xmin) * W))
    px1 = min(W, int((crop_x1 - xmin) / (xmax - xmin) * W))
    py0 = max(0, int((ymax - crop_y1) / (ymax - ymin) * H))
    py1 = min(H, int((ymax - crop_y0) / (ymax - ymin) * H))
    sub = img[py0:py1, px0:px1]
    rs = cv2.resize(sub, (mw, mh), interpolation=cv2.INTER_AREA)
    rs = np.clip(rs.astype(np.float32) * 0.86, 0, 255).astype(np.uint8)
    return rs, crop_x0, crop_x1, crop_y0, crop_y1


def render_elevation_profile(tile: np.ndarray, dem_tuple, trail_3d: list, pos, x0: int, y0: int, w: int, h: int, goal_x: float) -> None:
    """Draw live terrain elevation profile strip (X = 0..320 m) with filled DEM silhouette + drone track."""
    cv2.rectangle(tile, (x0, y0), (x0 + w, y0 + h), (15, 22, 34), -1)
    cv2.rectangle(tile, (x0, y0), (x0 + w, y0 + h), (52, 68, 92), 1)

    max_x = 320.0
    xs = np.linspace(0.0, max_x, 120)
    # Centerline terrain elevation along y = 4.6*sin(...)
    gzs = []
    for x in xs:
        y = 4.6 * math.sin(x * 0.032) + 1.8 * math.cos(x * 0.068)
        t = max(0.0, min(1.0, (x - 230.0) / 55.0))
        st = t * t * (3.0 - 2.0 * t)
        y = (1.0 - st) * y + st * (-6.0)
        gzs.append(sample_dem(dem_tuple, float(x), float(y)))
    gzs = np.array(gzs, dtype=np.float32)
    z_max = max(24.0, float(gzs.max()) + 12.0)

    def to_pt(x_m: float, z_m: float):
        px = int(x0 + max(0.0, min(1.0, x_m / max_x)) * (w - 1))
        py = int(y0 + h - 4 - max(0.0, min(1.0, z_m / z_max)) * (h - 16))
        return (px, py)

    # Subtle grid lines
    for frac in (0.33, 0.66):
        gy = int(y0 + h - 4 - frac * (h - 16))
        cv2.line(tile, (x0 + 1, gy), (x0 + w - 1, gy), (32, 44, 62), 1)

    # Filled real DEM silhouette
    poly = [to_pt(0.0, 0.0)] + [to_pt(float(xs[i]), float(gzs[i])) for i in range(len(xs))] + [to_pt(max_x, 0.0)]
    cv2.fillPoly(tile, [np.array(poly, dtype=np.int32)], (48, 66, 52))
    cv2.polylines(tile, [np.array([to_pt(float(xs[i]), float(gzs[i])) for i in range(len(xs))], dtype=np.int32)], False, (108, 168, 118), 2, cv2.LINE_AA)

    # Goal marker
    gpx, gpy = to_pt(goal_x, sample_dem(dem_tuple, goal_x, -6.0) + 1.0)
    cv2.circle(tile, (gpx, gpy), 4, (68, 68, 239), -1, cv2.LINE_AA)

    # Live drone altitude track
    if len(trail_3d) >= 2:
        pts = np.array([to_pt(p[0], p[2]) for p in trail_3d], dtype=np.int32)
        cv2.polylines(tile, [pts], False, (248, 189, 56), 2, cv2.LINE_AA)
    if pos is not None:
        dx, dy = to_pt(pos[0], pos[2])
        cv2.circle(tile, (dx, dy), 4, (129, 185, 16), -1, cv2.LINE_AA)
        cv2.circle(tile, (dx, dy), 6, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.putText(tile, "ELEV PROFILE (0-320m)", (x0 + 8, y0 + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (175, 194, 218), 1, cv2.LINE_AA)
    cv2.putText(tile, f"MAX {z_max:.0f}m", (x0 + w - 68, y0 + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (148, 163, 184), 1, cv2.LINE_AA)


def render_valley_map(topo_bg, bounds, dem_tuple, obs: dict, trail_3d: list, pos, fsm: str, speed: float, depth_src: str, metrics: dict, min_clr: float, cols: int, goal: dict, sat_meta: dict) -> np.ndarray:
    tile = np.full((TILE_H, TILE_W, 3), (18, 13, 9), dtype=np.uint8)
    mx0, my0, mx1, my1 = 18, 42, TILE_W - 18, 292  # 250 px tall Shaded-Relief DEM Contour Map
    mw, mh = mx1 - mx0, my1 - my0
    tile[my0:my1, mx0:mx1] = topo_bg
    cv2.rectangle(tile, (mx0, my0), (mx1, my1), (78, 60, 44), 1)
    cx0, cx1, cy0, cy1 = bounds

    def to_px(x: float, y: float):
        sx = int(mx0 + (x - cx0) / (cx1 - cx0) * mw)
        sy = int(my0 + (cy1 - y) / (cy1 - cy0) * mh)
        return (sx, sy)

    for tr in obs.get("trees", []):
        px, py = to_px(tr["x"], tr["y"])
        if mx0 <= px < mx1 and my0 <= py < my1:
            cv2.circle(tile, (px, py), 2, (70, 205, 85), -1)
    for w in obs.get("walls", []):
        px, py = to_px(w["x"], w["y"])
        hh = max(4, int(w["hy"] * 1.4))
        cv2.rectangle(tile, (px - 2, py - hh), (px + 2, py + hh), (56, 205, 248), -1)
    for h in obs.get("houses", []):
        px, py = to_px(h["x"], h["y"])
        hw, hh = max(3, int(h["hx"] * 1.3)), max(3, int(h["hy"] * 1.3))
        cv2.rectangle(tile, (px - hw, py - hh), (px + hw, py + hh), (225, 232, 242), 1)

    gx, gy = to_px(goal["x"], goal["y"])
    cv2.circle(tile, (gx, gy), 7, (68, 68, 239), -1, cv2.LINE_AA)
    cv2.circle(tile, (gx, gy), 11, (255, 255, 255), 1, cv2.LINE_AA)

    if len(trail_3d) >= 2:
        pts = np.array([to_px(p[0], p[1]) for p in trail_3d], dtype=np.int32)
        cv2.polylines(tile, [pts], False, (248, 189, 56), 3, cv2.LINE_AA)

    if pos is not None:
        dx, dy = to_px(pos[0], pos[1])
        cv2.circle(tile, (dx, dy), 5, (129, 185, 16), -1, cv2.LINE_AA)
        cv2.circle(tile, (dx, dy), 7, (255, 255, 255), 1, cv2.LINE_AA)

    # Middle (78 px): Live Terrain Elevation Profile Strip
    render_elevation_profile(tile, dem_tuple, trail_3d, pos, 18, 300, TILE_W - 36, 78, goal["x"])

    # Bottom: 6-KPI Telemetry Deck
    vps_err = metrics.get("vps_err_m", -1.0)
    vps_str = f"{vps_err:.1f}m | c={metrics.get('vps_corr', 0.0):.2f}" if vps_err >= 0 else f"c={metrics.get('vps_corr', 0.0):.2f}"
    dem_z = metrics.get("dem_z", 0.0)
    agl = (pos[2] - dem_z) if pos else 0.0
    cards = [
        ("FSM STATE", fsm, (56, 189, 248)),
        ("RECON SAT-NCC", vps_str, (16, 185, 129)),
        ("SPEED", f"{speed:.1f} m/s", (245, 158, 11)),
        ("COLS / CLR", f"{cols} (clr {min_clr:.1f}m)" if min_clr < 900 else "0", (16, 185, 129) if cols == 0 else (239, 68, 68)),
        ("3D A* PLAN", f"{metrics.get('plan_ms', 0.0):.1f} ms", (56, 189, 248)),
        ("DEM ELEV / AGL", f"{dem_z:+.1f}m / {agl:.1f}m" if pos else "--", (196, 181, 253)),
    ]
    cw = (TILE_W - 36 - 16) // 3
    ch = 56
    rgb = cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)
    pil = PilImage.fromarray(rgb)
    draw = ImageDraw.Draw(pil)
    f_lbl = tactical_hud.get_font("ui_bold", 9)
    f_val = tactical_hud.get_font("mono_bold", 14)
    for idx, (lbl, val, col) in enumerate(cards):
        row, ci = divmod(idx, 3)
        x0 = 18 + ci * (cw + 8)
        y0 = 390 + row * (ch + 8)
        draw.rectangle([x0, y0, x0 + cw, y0 + ch], fill=(15, 22, 34), outline=(36, 52, 74), width=1)
        draw.text((x0 + 10, y0 + 16), lbl, font=f_lbl, fill=(130, 148, 173), anchor="lm")
        draw.text((x0 + 10, y0 + 38), val, font=f_val, fill=col, anchor="lm")
    tile = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    relief = sat_meta.get("sim_relief_m", 0.0)
    return stamp_panel_bar(tile, f"SHADED-RELIEF DEM CONTOUR MAP ({sat_meta.get('origin_lat', 48.168):.3f}°N, {sat_meta.get('origin_lon', 24.525):.3f}°E)", f"RELIEF {relief:.0f}m | 15m CONTOURS")


def check_min_clearance(px: float, py: float, pz: float, obs: dict) -> float:
    best = 999.0
    for tr in obs.get("trees", []):
        if pz < tr.get("z", 0.0) + tr["h"]:
            best = min(best, math.hypot(px - tr["x"], py - tr["y"]) - tr["r"])
    for b in obs.get("boulders", []):
        if pz < b.get("z", 0.0) + b["h"] + 0.4:
            best = min(best, math.hypot(px - b["x"], py - b["y"]) - b["r"])
    for tw in obs.get("towers", []):
        if pz < tw.get("z", 0.0) + tw["h"] + 0.4:
            best = min(best, math.hypot(px - tw["x"], py - tw["y"]) - tw["r"])
    for box in obs.get("walls", []) + obs.get("houses", []):
        if pz < box.get("z", 0.0) + box["h"] + 0.3:
            dx = max(0.0, abs(px - box["x"]) - box["hx"])
            dy = max(0.0, abs(py - box["y"]) - box["hy"])
            best = min(best, math.hypot(dx, dy))
    return best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--depth-source", choices=["rgbd", "mono_openvino"], default="rgbd")
    parser.add_argument("--cruise-speed", type=float, default=9.0)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--attach", action="store_true")
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--timeout", type=float, default=115.0)
    args = parser.parse_args()

    obs = json.loads(OBS_JSON.read_text(encoding="utf-8"))
    sat_meta = json.loads(SAT_META_JSON.read_text(encoding="utf-8")) if SAT_META_JSON.is_file() else {"x_min": -40, "x_max": 440, "y_min": -180, "y_max": 180}
    topo_bg, *bounds = prepare_topo_bg(sat_meta, TILE_W - 36, 292 - 42)
    dem_tuple = load_dem_binary(DEM_BIN)
    goal = obs.get("goal", {"x": 292.0, "y": -6.0})
    n_obs = sum(len(obs.get(k, [])) for k in ("trees", "boulders", "walls", "towers", "houses"))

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
    from px4_msgs.msg import VehicleOdometry

    if not args.attach:
        cmd = (
            f"ros2 launch pursuit_bringup valley_mission.launch.py headless:=true "
            f"depth_source:={args.depth_source} cruise_speed:={args.cruise_speed} "
            f"goal_x:={goal['x']} goal_y:={goal['y']}"
        )
        print(f"[CARPATHIAN v8.1] Launching {args.depth_source} @ {args.cruise_speed} m/s ({n_obs} obstacles) ...", flush=True)
        proc = subprocess.Popen(["bash", "-lc", cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    else:
        print(f"[CARPATHIAN v8.1] Attached to live ROS 2 topics (display={args.display})", flush=True)

    rclpy.init()
    node = Node("valley_demo_recorder")
    cv_br = CvBridge()
    qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=3)
    img_qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=2)

    data_lock = threading.Lock()
    data = {
        "fpv": None, "chase": None, "depth": None, "vmap": None, "vps": None,
        "fsm": "BOOT", "pos": None, "speed": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 90.0,
        "metrics": {}, "impact": False,
    }
    trail_3d = []
    infer_samples, plan_samples, speed_samples, vps_errs, vps_corrs = [], [], [], [], []
    min_clr = 999.0
    collisions = 0
    t_start = time.time()
    t_transit = None
    t_impact = None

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
        nonlocal t_transit, t_impact
        s = msg.data.strip()
        data["fsm"] = s
        if s == "VALLEY_3D_PLAN" and t_transit is None:
            t_transit = time.time()
        if s == "IMPACT":
            data["impact"] = True
            if t_impact is None:
                t_impact = time.time()

    def on_metrics(msg: String):
        try:
            m = json.loads(msg.data)
            data["metrics"] = m
            if m.get("infer_ms", 0.0) > 0: infer_samples.append(m["infer_ms"])
            if m.get("plan_ms", 0.0) > 0: plan_samples.append(m["plan_ms"])
            if m.get("vps_err_m", -1.0) >= 0: vps_errs.append(m["vps_err_m"])
            if m.get("vps_corr", 0.0) > 0: vps_corrs.append(m["vps_corr"])
        except Exception:
            pass

    def on_odom(msg: VehicleOdometry):
        vx, vy, vz = float(msg.velocity[1]), float(msg.velocity[0]), -float(msg.velocity[2])
        spd = math.sqrt(vx * vx + vy * vy + vz * vz)
        data["speed"] = spd
        if data["fsm"] == "VALLEY_3D_PLAN": speed_samples.append(spd)
        w, x, y, z = float(msg.q[0]), float(msg.q[1]), float(msg.q[2]), float(msg.q[3])
        data["roll"] = math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
        data["pitch"] = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))))
        data["yaw"] = math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))) % 360.0

    def on_pose(msg: PoseStamped):
        nonlocal min_clr, collisions
        p = msg.pose.position
        data["pos"] = (p.x, p.y, p.z)
        if not trail_3d or math.hypot(p.x - trail_3d[-1][0], p.y - trail_3d[-1][1]) > 0.7:
            trail_3d.append((p.x, p.y, p.z))
        if data["fsm"] in ("VALLEY_3D_PLAN", "VILLAGE_ACQUIRE") and p.z > 1.5:
            clr = check_min_clearance(p.x, p.y, p.z, obs)
            if clr < min_clr: min_clr = clr
            if clr < 0.0: collisions += 1

    node.create_subscription(Image, "/camera/image_raw", on_img("fpv"), img_qos)
    node.create_subscription(Image, "/chase_camera/image_raw", on_img("chase"), img_qos)
    node.create_subscription(Image, "/valley/debug_depth", on_img("depth"), img_qos)
    node.create_subscription(Image, "/valley/debug_map", on_img("vmap"), img_qos)
    node.create_subscription(Image, "/valley/debug_vps", on_img("vps"), img_qos)
    node.create_subscription(String, "/valley/state", on_state, 10)
    node.create_subscription(String, "/valley/metrics", on_metrics, 10)
    node.create_subscription(VehicleOdometry, "/fmu/out/vehicle_odometry", on_odom, qos)
    node.create_subscription(PoseStamped, "/drone/ground_truth/pose", on_pose, 10)

    executor = SingleThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()

    raw_mp4 = REPO_ROOT / "docs" / "media" / "v7_valley_raw.mp4"
    mp4_path = REPO_ROOT / "docs" / "media" / "v7_valley_hero.mp4"
    gif_path = REPO_ROOT / "docs" / "media" / "v7_valley_hero.gif"
    writer = None
    if args.record:
        mp4_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (1920, 1080))

    win_name = "AEGIS v8.1 - 3D DEM Gorge Zero-GPS"
    if args.display:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, 1280, 720)

    stop_requested = False
    def _on_sig(_s, _f):
        nonlocal stop_requested
        stop_requested = True
    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    last_frame_t = 0.0
    frames_written = 0
    need_render = (writer is not None) or args.display
    try:
        while not stop_requested and (args.attach or (time.time() - t_start) < args.timeout):
            now = time.time()
            time.sleep(0.015)
            with data_lock:
                fpv_im = data["fpv"].copy() if data["fpv"] is not None else None
                chase_im = data["chase"].copy() if data["chase"] is not None else None
                depth_im = data["depth"].copy() if data["depth"] is not None else None
                vmap_im = data["vmap"].copy() if data["vmap"] is not None else None
                vps_im = data["vps"].copy() if data["vps"] is not None else None
            if need_render and (now - last_frame_t) >= 0.083:
                last_frame_t = now
                pos = data["pos"]
                x_m = pos[0] if pos else 0.0
                rng_m = math.hypot(goal["x"] - pos[0], goal["y"] - pos[1]) if pos else None
                tel = {
                    "mode": "v8.1-DEM",
                    "state": data["fsm"],
                    "nav_source": f"SAT-NCC+{args.depth_source.upper()[:4]}",
                    "feed_label": "FPV-3D",
                    "ew_status": "NOMINAL",
                    "speed_mps": data["speed"],
                    "alt_m": pos[2] if pos else 0.0,
                    "roll_deg": data["roll"],
                    "pitch_deg": data["pitch"],
                    "yaw_deg": data["yaw"],
                    "range_m": rng_m,
                    "fps": 15.0,
                    "locked": data["fsm"] in ("VILLAGE_ACQUIRE", "TERMINAL_STRIKE", "IMPACT"),
                }
                tl = tactical_hud.render_clean_hud(fpv_im, tel, (TILE_W, TILE_H)) if fpv_im is not None else tactical_hud.render_standby_frame(TILE_W, TILE_H, "FPV CAMERA", "Waiting...")
                tr = cv2.resize(chase_im, (TILE_W, TILE_H)) if chase_im is not None else tactical_hud.render_standby_frame(TILE_W, TILE_H, "CHASE CAM", "Waiting...")
                tr = stamp_panel_bar(tr, "3RD-PERSON CHASE CAM — 3D MOUNTAIN GORGE DEM + PBR CLIFFS", f"X={x_m:.0f}m")

                bl = np.full((TILE_H, TILE_W, 3), (14, 18, 26), dtype=np.uint8)
                pw = 308
                ph = 468
                d_img = cv2.resize(depth_im, (pw, ph)) if depth_im is not None else tactical_hud.render_standby_frame(pw, ph, "DEPTH", "Waiting...")
                m_img = cv2.resize(vmap_im, (pw, ph)) if vmap_im is not None else tactical_hud.render_standby_frame(pw, ph, "VOXEL A*", "Waiting...")
                v_img = cv2.resize(vps_im, (pw, ph)) if vps_im is not None else tactical_hud.render_standby_frame(pw, ph, "SAT-NCC", "Waiting...")
                bl[42:42 + ph, 10:10 + pw] = d_img
                bl[42:42 + ph, 326:326 + pw] = m_img
                bl[42:42 + ph, 642:642 + pw] = v_img
                bl = stamp_panel_bar(bl, f"DEPTH ({args.depth_source.upper()})   |   3D VOXEL A*   |   NADIR + SAT-NCC HEATMAP", "LIVE")

                br = render_valley_map(topo_bg, bounds, dem_tuple, obs, trail_3d, pos, data["fsm"], data["speed"], args.depth_source, data["metrics"], min_clr, collisions, goal, sat_meta)
                banner = make_broadcast_banner(x_m, now - (t_transit or t_start), collisions, args.depth_source, data["fsm"], data["metrics"])
                canvas = np.vstack([banner, np.hstack([tl, tr]), np.hstack([bl, br])])

                if writer is not None and fpv_im is not None:
                    writer.write(canvas)
                    frames_written += 1
                if args.display:
                    cv2.imshow(win_name, cv2.resize(canvas, (1280, 720), interpolation=cv2.INTER_AREA))
                    if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                        break

            # Stop cleanly 1.5s after IMPACT (NO synthetic end-card!)
            if (not args.attach) and data["impact"] and t_impact is not None and (now - t_impact) > 1.5:
                break
    finally:
        if args.display:
            try: cv2.destroyAllWindows()
            except Exception: pass
        if writer is not None:
            writer.release()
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

    transit_s = (t_impact - t_transit) if (t_impact and t_transit) else (time.time() - (t_transit or t_start))
    avg_spd = float(np.mean(speed_samples)) if speed_samples else 0.0
    inf_p50 = float(np.median(infer_samples)) if infer_samples else 0.0
    pln_p50 = float(np.median(plan_samples)) if plan_samples else 0.0
    vps_p50 = float(np.median(vps_errs)) if vps_errs else -1.0
    corr_p50 = float(np.median(vps_corrs)) if vps_corrs else 0.0
    max_x = max((p[0] for p in trail_3d), default=0.0)
    clr_out = min_clr if min_clr < 900.0 else 0.0

    print(
        f"[CARPATHIAN v8.1 RESULT] src={args.depth_source} impact={data['impact']} cols={collisions} "
        f"min_clr={clr_out:.2f}m max_x={max_x:.1f}m transit={transit_s:.2f}s avg_spd={avg_spd:.2f}m/s "
        f"vps_err_p50={vps_p50:.2f}m vps_corr_p50={corr_p50:.2f} infer_p50={inf_p50:.1f}ms plan_p50={pln_p50:.2f}ms frames={frames_written}"
    )

    write_hdr = not ABLATION_CSV.is_file()
    ABLATION_CSV.parent.mkdir(parents=True, exist_ok=True)
    with ABLATION_CSV.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if write_hdr:
            w.writerow(["depth_source", "obstacles", "impact", "collisions", "min_clearance_m", "max_x_m", "transit_s", "avg_speed_mps", "vps_err_p50_m", "vps_corr_p50", "infer_ms_p50", "plan_ms_p50"])
        w.writerow([args.depth_source, n_obs, data["impact"], collisions, round(clr_out, 2), round(max_x, 1), round(transit_s, 2), round(avg_spd, 2), round(vps_p50, 2), round(corr_p50, 2), round(inf_p50, 1), round(pln_p50, 2)])

    if args.record and raw_mp4.is_file() and frames_written > 0:
        subprocess.run([
            "ffmpeg", "-y", "-i", str(raw_mp4),
            "-c:v", "libx264", "-preset", "fast", "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(mp4_path),
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        if mp4_path.is_file() and mp4_path.stat().st_size > 10000:
            raw_mp4.unlink(missing_ok=True)
        else:
            raw_mp4.rename(mp4_path)
        subprocess.run([
            "ffmpeg", "-y", "-i", str(mp4_path),
            "-vf", "fps=5,scale=800:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=96[p];[s1][p]paletteuse=dither=bayer",
            str(gif_path),
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        print(f"[CARPATHIAN v8.1] Saved {mp4_path} ({mp4_path.stat().st_size // 1024} KB) & {gif_path} ({gif_path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
