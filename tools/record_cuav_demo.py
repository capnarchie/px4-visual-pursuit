#!/usr/bin/env python3
"""Zero-rosbag live 2x2 1920x1080 Counter-UAV Air-to-Air Intercept demo recorder."""

import argparse
from collections import deque
import math
from pathlib import Path
import signal
import subprocess
import sys
import time

import cv2
import cv_bridge
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from px4_msgs.msg import VehicleOdometry
from sensor_msgs.msg import Image
from std_msgs.msg import String

TILE_W, TILE_H = 960, 540
HEADER_H = 34
BG_DARK = (18, 22, 28)
PANEL_DARK = (24, 30, 38)
GRID_COLOR = (44, 52, 64)


def stamp_header(tile: np.ndarray, title: str, badge: str = "", badge_bg: tuple[int, int, int] = (40, 110, 200)) -> None:
    cv2.rectangle(tile, (0, 0), (TILE_W, HEADER_H), (12, 16, 22), -1)
    cv2.line(tile, (0, HEADER_H), (TILE_W, HEADER_H), (60, 74, 92), 1)
    cv2.putText(tile, title, (14, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (225, 232, 240), 1, cv2.LINE_AA)
    if badge:
        (tw, _), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
        bx1 = TILE_W - tw - 26
        cv2.rectangle(tile, (bx1, 5), (TILE_W - 8, HEADER_H - 5), badge_bg, -1)
        cv2.putText(tile, badge, (bx1 + 9, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)


def make_placeholder(title: str, subtitle: str) -> np.ndarray:
    tile = np.full((TILE_H, TILE_W, 3), BG_DARK, dtype=np.uint8)
    stamp_header(tile, title)
    cv2.putText(tile, subtitle, (40, TILE_H // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (140, 155, 175), 1, cv2.LINE_AA)
    return tile


def draw_3d_radar(
    drone_trail: deque,
    tgt_trail: deque,
    ekf_trail: deque,
    drone_pos: tuple[float, float, float] | None,
    tgt_pos: tuple[float, float, float] | None,
    ekf_pos: tuple[float, float, float] | None,
    alt_drone_hist: deque,
    alt_tgt_hist: deque,
    alt_ekf_hist: deque,
    range_3d: float | None,
) -> np.ndarray:
    tile = np.full((TILE_H, TILE_W, 3), PANEL_DARK, dtype=np.uint8)
    half_w = TILE_W // 2

    # --- Left half: Top-down XY intercept geometry ---
    cx, cy = half_w // 2, HEADER_H + (TILE_H - HEADER_H) // 2 + 8
    plot_r = 210
    cv2.rectangle(tile, (10, HEADER_H + 10), (half_w - 8, TILE_H - 12), (16, 20, 26), -1)
    cv2.rectangle(tile, (10, HEADER_H + 10), (half_w - 8, TILE_H - 12), (56, 68, 84), 1)
    cv2.putText(tile, "TOP-DOWN XY INTERCEPT", (22, HEADER_H + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (190, 210, 230), 1, cv2.LINE_AA)

    pts = list(drone_trail) + list(tgt_trail)
    if drone_pos:
        pts.append((drone_pos[0], drone_pos[1]))
    if tgt_pos:
        pts.append((tgt_pos[0], tgt_pos[1]))
    if pts:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        mid_x = 0.5 * (min(xs) + max(xs))
        mid_y = 0.5 * (min(ys) + max(ys))
        span = max(35.0, max(max(xs) - min(xs), max(ys) - min(ys)) * 0.65)
    else:
        mid_x, mid_y, span = 22.0, 0.0, 45.0

    def to_xy(px: float, py: float) -> tuple[int, int]:
        sx = int(cx + (px - mid_x) / span * (plot_r - 20))
        sy = int(cy - (py - mid_y) / span * (plot_r - 20))
        return (max(14, min(half_w - 14, sx)), max(HEADER_H + 40, min(TILE_H - 18, sy)))

    for frac in (0.33, 0.66, 1.0):
        cv2.circle(tile, (cx, cy), int((plot_r - 20) * frac), GRID_COLOR, 1)

    if len(tgt_trail) >= 2:
        cv2.polylines(tile, [np.array([to_xy(p[0], p[1]) for p in tgt_trail], dtype=np.int32)], False, (0, 140, 255), 2, cv2.LINE_AA)
    if len(ekf_trail) >= 2:
        cv2.polylines(tile, [np.array([to_xy(p[0], p[1]) for p in ekf_trail], dtype=np.int32)], False, (0, 255, 180), 2, cv2.LINE_AA)
    if len(drone_trail) >= 2:
        cv2.polylines(tile, [np.array([to_xy(p[0], p[1]) for p in drone_trail], dtype=np.int32)], False, (255, 220, 0), 2, cv2.LINE_AA)

    if drone_pos and tgt_pos:
        dp = to_xy(drone_pos[0], drone_pos[1])
        tp = to_xy(tgt_pos[0], tgt_pos[1])
        cv2.line(tile, dp, tp, (120, 255, 160), 1, cv2.LINE_AA)
        cv2.circle(tile, tp, 7, (0, 140, 255), -1)
        if ekf_pos is not None:
            ep = to_xy(ekf_pos[0], ekf_pos[1])
            cv2.circle(tile, ep, 6, (0, 255, 180), 2)
        cv2.circle(tile, dp, 6, (255, 220, 0), -1)
        if range_3d is not None:
            cv2.putText(tile, f"R3D={range_3d:.1f}m", (22, TILE_H - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (130, 255, 170), 1, cv2.LINE_AA)

    # --- Right half: Altitude (Z) vs Time ---
    x0, y0 = half_w + 10, HEADER_H + 10
    x1, y1 = TILE_W - 12, TILE_H - 12
    cv2.rectangle(tile, (x0, y0), (x1, y1), (16, 20, 26), -1)
    cv2.rectangle(tile, (x0, y0), (x1, y1), (56, 68, 84), 1)
    cv2.putText(tile, "ALTITUDE (Z) PROFILE (0 - 40m)", (x0 + 12, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (190, 210, 230), 1, cv2.LINE_AA)

    gx0, gy0 = x0 + 38, y0 + 42
    gx1, gy1 = x1 - 16, y1 - 30
    z_max = 40.0
    for z_tick in (0, 10, 20, 30, 40):
        yy = int(gy1 - (z_tick / z_max) * (gy1 - gy0))
        cv2.line(tile, (gx0, yy), (gx1, yy), GRID_COLOR, 1)
        cv2.putText(tile, f"{z_tick}m", (x0 + 6, yy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (140, 155, 175), 1, cv2.LINE_AA)

    def draw_z_curve(hist: deque, color: tuple[int, int, int]) -> None:
        if len(hist) < 2:
            return
        n = len(hist)
        pts_z = []
        for i, val in enumerate(hist):
            px = int(gx0 + (i / max(1, n - 1)) * (gx1 - gx0))
            py = int(gy1 - (max(0.0, min(z_max, val)) / z_max) * (gy1 - gy0))
            pts_z.append((px, py))
        cv2.polylines(tile, [np.array(pts_z, dtype=np.int32)], False, color, 2, cv2.LINE_AA)

    draw_z_curve(alt_tgt_hist, (0, 140, 255))
    draw_z_curve(alt_ekf_hist, (0, 255, 180))
    draw_z_curve(alt_drone_hist, (255, 220, 0))
    cv2.putText(tile, "SHAHED", (gx0 + 6, gy1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 140, 255), 1, cv2.LINE_AA)
    cv2.putText(tile, "EKF 3D", (gx0 + 82, gy1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 180), 1, cv2.LINE_AA)
    cv2.putText(tile, "INTERCEPTOR", (gx0 + 150, gy1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 220, 0), 1, cv2.LINE_AA)

    stamp_header(tile, "3D INTERCEPT RADAR (XY + ALTITUDE Z)")
    return tile


def draw_telemetry_panel(
    state: str,
    range_3d: float | None,
    min_range_3d: float | None,
    closing_spd: float,
    drone_alt: float,
    ekf_err_3d: float | None,
    range_hist: deque,
) -> np.ndarray:
    tile = np.full((TILE_H, TILE_W, 3), PANEL_DARK, dtype=np.uint8)
    state_color = {
        "TAKEOFF": (220, 180, 60),
        "ACQUIRE": (0, 220, 255),
        "INTERCEPT_3D": (40, 60, 255),
        "SPLASH": (60, 255, 110),
    }.get(state, (200, 200, 200))

    # Big metric cards
    cards = [
        ("FSM STATE", state, state_color),
        ("3D RANGE", f"{range_3d:.1f} m" if range_3d is not None else "--", (140, 240, 255)),
        ("MIN 3D MISS", f"{min_range_3d:.2f} m" if min_range_3d is not None else "--", (80, 255, 120)),
        ("CLOSING SPD", f"{closing_spd:+.1f} m/s", (255, 210, 90)),
        ("INTERCEPTOR ALT", f"{drone_alt:.1f} m", (255, 220, 0)),
        ("EKF 3D ERR", f"{ekf_err_3d:.2f} m" if ekf_err_3d is not None else "--", (0, 255, 180)),
    ]
    cw, ch = 294, 92
    for idx, (label, val, col) in enumerate(cards):
        r, c = divmod(idx, 3)
        x0 = 20 + c * (cw + 18)
        y0 = HEADER_H + 18 + r * (ch + 14)
        cv2.rectangle(tile, (x0, y0), (x0 + cw, y0 + ch), (16, 20, 26), -1)
        cv2.rectangle(tile, (x0, y0), (x0 + cw, y0 + ch), (56, 68, 84), 1)
        cv2.putText(tile, label, (x0 + 14, y0 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (150, 165, 185), 1, cv2.LINE_AA)
        cv2.putText(tile, val, (x0 + 14, y0 + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.92, col, 2, cv2.LINE_AA)

    # Scrolling 3D Range sparkline
    sx0, sy0 = 20, HEADER_H + 240
    sx1, sy1 = TILE_W - 20, TILE_H - 20
    cv2.rectangle(tile, (sx0, sy0), (sx1, sy1), (16, 20, 26), -1)
    cv2.rectangle(tile, (sx0, sy0), (sx1, sy1), (56, 68, 84), 1)
    cv2.putText(tile, "3D RANGE TO SHAHED (m)  [SPLASH GATE = 2.5 m]", (sx0 + 14, sy0 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (190, 210, 230), 1, cv2.LINE_AA)

    gx0, gy0 = sx0 + 42, sy0 + 40
    gx1, gy1 = sx1 - 18, sy1 - 24
    r_max = 65.0
    for tick in (0, 20, 40, 60):
        yy = int(gy1 - (tick / r_max) * (gy1 - gy0))
        cv2.line(tile, (gx0, yy), (gx1, yy), GRID_COLOR, 1)
        cv2.putText(tile, f"{tick}", (sx0 + 10, yy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (140, 155, 175), 1, cv2.LINE_AA)
    # Splash threshold line (2.5m)
    y_splash = int(gy1 - (2.5 / r_max) * (gy1 - gy0))
    cv2.line(tile, (gx0, y_splash), (gx1, y_splash), (60, 255, 110), 1, cv2.LINE_AA)

    if len(range_hist) >= 2:
        pts_r = []
        n = len(range_hist)
        for i, rv in enumerate(range_hist):
            px = int(gx0 + (i / max(1, n - 1)) * (gx1 - gx0))
            py = int(gy1 - (max(0.0, min(r_max, rv)) / r_max) * (gy1 - gy0))
            pts_r.append((px, py))
        cv2.polylines(tile, [np.array(pts_r, dtype=np.int32)], False, (100, 230, 255), 2, cv2.LINE_AA)

    stamp_header(tile, "C-UAV TACTICAL TELEMETRY (6-STATE EKF + 3D PN)")
    return tile


class CuavDemoRecorder(Node):
    def __init__(self, out_mp4: str, fps: float = 20.0, max_duration_s: float = 45.0, post_splash_s: float = 3.0):
        super().__init__("cuav_demo_recorder")
        self.out_mp4 = out_mp4
        self.fps = fps
        self.max_duration_s = max_duration_s
        self.post_splash_s = post_splash_s
        self.bridge = cv_bridge.CvBridge()

        Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{TILE_W * 2}x{TILE_H * 2}", "-r", f"{fps:.2f}",
            "-i", "-",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            out_mp4,
        ]
        self.ffmpeg = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

        self.state = "TAKEOFF"
        self.drone_pos = None
        self.tgt_pos = None
        self.ekf_pos = None
        self.ekf_err_3d = None
        self.drone_alt = 0.0
        self.range_3d = None
        self.min_range_3d = None
        self.prev_range_3d = None
        self.prev_range_t = None
        self.closing_spd = 0.0

        self.drone_trail = deque(maxlen=400)
        self.tgt_trail = deque(maxlen=400)
        self.ekf_trail = deque(maxlen=400)
        self.alt_drone_hist = deque(maxlen=260)
        self.alt_tgt_hist = deque(maxlen=260)
        self.alt_ekf_hist = deque(maxlen=260)
        self.range_hist = deque(maxlen=260)

        self.last_fpv = None
        self.last_chase = None
        self.start_wall = time.monotonic()
        self.splash_wall = None
        self.last_emit_wall = 0.0
        self.frames = 0
        self.done = False

        qos_sensor = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.create_subscription(String, "/guidance/state", self._on_state, 10)
        self.create_subscription(VehicleOdometry, "/fmu/out/vehicle_odometry", self._on_odom, qos_sensor)
        self.create_subscription(PoseStamped, "/drone/ground_truth/pose", self._on_drone_gt, 10)
        self.create_subscription(PoseStamped, "/aerial_target/ground_truth/pose", self._on_tgt_gt, 10)
        self.create_subscription(Odometry, "/cuav/target_odom", self._on_ekf_odom, 10)
        self.create_subscription(Image, "/chase_camera/image_raw", self._on_chase, 5)
        self.create_subscription(Image, "/tracker/debug_image", self._on_fpv, 5)

    def _on_state(self, msg: String) -> None:
        self.state = msg.data
        if self.state == "SPLASH" and self.splash_wall is None:
            self.splash_wall = time.monotonic()
            print("SPLASH detected! Holding post-splash frames...", flush=True)

    def _on_odom(self, msg: VehicleOdometry) -> None:
        self.drone_alt = max(0.0, -float(msg.position[2]))

    def _update_range(self) -> None:
        if self.drone_pos is None or self.tgt_pos is None:
            return
        dx = self.tgt_pos[0] - self.drone_pos[0]
        dy = self.tgt_pos[1] - self.drone_pos[1]
        dz = self.tgt_pos[2] - self.drone_pos[2]
        r = math.sqrt(dx * dx + dy * dy + dz * dz)
        self.range_3d = r
        if self.min_range_3d is None or r < self.min_range_3d:
            self.min_range_3d = r
        now = time.monotonic()
        if self.prev_range_3d is not None and self.prev_range_t is not None:
            dt = now - self.prev_range_t
            if dt > 0.05:
                inst = (self.prev_range_3d - r) / dt
                self.closing_spd = 0.75 * self.closing_spd + 0.25 * inst
                self.prev_range_3d = r
                self.prev_range_t = now
        else:
            self.prev_range_3d = r
            self.prev_range_t = now

    def _on_drone_gt(self, msg: PoseStamped) -> None:
        p = msg.pose.position
        self.drone_pos = (float(p.x), float(p.y), float(p.z))
        if not self.drone_trail or math.hypot(p.x - self.drone_trail[-1][0], p.y - self.drone_trail[-1][1]) > 0.25:
            self.drone_trail.append((float(p.x), float(p.y)))
        self._update_range()

    def _on_tgt_gt(self, msg: PoseStamped) -> None:
        p = msg.pose.position
        self.tgt_pos = (float(p.x), float(p.y), float(p.z))
        if not self.tgt_trail or math.hypot(p.x - self.tgt_trail[-1][0], p.y - self.tgt_trail[-1][1]) > 0.25:
            self.tgt_trail.append((float(p.x), float(p.y)))
        self._update_range()
        if self.ekf_pos is not None:
            self.ekf_err_3d = math.sqrt(
                (self.ekf_pos[0] - self.tgt_pos[0]) ** 2
                + (self.ekf_pos[1] - self.tgt_pos[1]) ** 2
                + (self.ekf_pos[2] - self.tgt_pos[2]) ** 2
            )

    def _on_ekf_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        self.ekf_pos = (float(p.x), float(p.y), float(p.z))
        if not self.ekf_trail or math.hypot(p.x - self.ekf_trail[-1][0], p.y - self.ekf_trail[-1][1]) > 0.25:
            self.ekf_trail.append((float(p.x), float(p.y)))
        if self.tgt_pos is not None:
            self.ekf_err_3d = math.sqrt(
                (self.ekf_pos[0] - self.tgt_pos[0]) ** 2
                + (self.ekf_pos[1] - self.tgt_pos[1]) ** 2
                + (self.ekf_pos[2] - self.tgt_pos[2]) ** 2
            )

    def _on_chase(self, msg: Image) -> None:
        self.last_chase = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

    def _on_fpv(self, msg: Image) -> None:
        self.last_fpv = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        if self.done or self.drone_alt < 0.2:
            return
        now = time.monotonic()
        if (now - self.last_emit_wall) < (1.0 / max(1.0, self.fps)):
            return
        self.last_emit_wall = now

        self.alt_drone_hist.append(self.drone_pos[2] if self.drone_pos else self.drone_alt)
        self.alt_tgt_hist.append(self.tgt_pos[2] if self.tgt_pos else 0.0)
        self.alt_ekf_hist.append(self.ekf_pos[2] if self.ekf_pos else (self.tgt_pos[2] if self.tgt_pos else 0.0))
        if self.range_3d is not None:
            self.range_hist.append(self.range_3d)

        badge, bg = {
            "TAKEOFF": ("CLIMB", (180, 120, 30)),
            "ACQUIRE": ("ACQUIRE", (0, 165, 210)),
            "INTERCEPT_3D": ("3D INTERCEPT", (30, 30, 220)),
            "SPLASH": ("SPLASH!", (30, 185, 65)),
        }.get(self.state, (self.state, (90, 90, 90)))

        t_fpv = cv2.resize(self.last_fpv, (TILE_W, TILE_H))
        stamp_header(t_fpv, "105 DEG INTERCEPTOR FPV HUD (+12 DEG UP)", badge, bg)

        if self.last_chase is not None:
            t_chase = cv2.resize(self.last_chase, (TILE_W, TILE_H))
            stamp_header(t_chase, "3RD-PERSON CHASE CAM (SHAHED INTERCEPT)", badge, bg)
        else:
            t_chase = make_placeholder("3RD-PERSON CHASE CAM", "Waiting for /chase_camera...")

        t_radar = draw_3d_radar(
            self.drone_trail, self.tgt_trail, self.ekf_trail,
            self.drone_pos, self.tgt_pos, self.ekf_pos,
            self.alt_drone_hist, self.alt_tgt_hist, self.alt_ekf_hist,
            self.range_3d,
        )
        t_tele = draw_telemetry_panel(
            self.state, self.range_3d, self.min_range_3d,
            self.closing_spd,
            self.drone_pos[2] if self.drone_pos else self.drone_alt,
            self.ekf_err_3d,
            self.range_hist,
        )

        frame = np.vstack([
            np.hstack([t_fpv, t_chase]),
            np.hstack([t_radar, t_tele]),
        ])
        if self.ffmpeg.stdin and not self.ffmpeg.stdin.closed:
            try:
                self.ffmpeg.stdin.write(frame.tobytes())
                self.frames += 1
            except BrokenPipeError:
                self.done = True

        if self.splash_wall is not None and (now - self.splash_wall) >= self.post_splash_s:
            self.done = True
        elif (now - self.start_wall) >= self.max_duration_s:
            self.done = True

    def close(self) -> int:
        if self.ffmpeg.stdin and not self.ffmpeg.stdin.closed:
            self.ffmpeg.stdin.close()
        self.ffmpeg.wait()
        print(f"Frames written: {self.frames} | min_range_3d={self.min_range_3d}", flush=True)
        return self.frames


def main() -> int:
    parser = argparse.ArgumentParser(description="Zero-rosbag 2x2 1080p C-UAV demo recorder.")
    parser.add_argument("out_mp4")
    parser.add_argument("--gif", default=None)
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--max-duration-s", type=float, default=45.0)
    parser.add_argument("--post-splash-s", type=float, default=3.0)
    args = parser.parse_args()

    rclpy.init()
    node = CuavDemoRecorder(args.out_mp4, fps=args.fps, max_duration_s=args.max_duration_s, post_splash_s=args.post_splash_s)

    def _sig(_s, _f):
        node.done = True

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        total = node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    if total == 0:
        print("Error: zero frames captured!", file=sys.stderr)
        return 1

    print(f"Wrote MP4 -> {args.out_mp4}", flush=True)
    if args.gif:
        subprocess.run([
            "ffmpeg", "-y", "-i", args.out_mp4,
            "-vf", "fps=10,scale=960:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=64[p];[s1][p]paletteuse=dither=bayer",
            args.gif,
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        print(f"Wrote GIF -> {args.gif}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
