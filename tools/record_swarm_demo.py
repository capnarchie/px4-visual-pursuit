#!/usr/bin/env python3
"""Zero-rosbag live 2x2 1920x1080 1-to-Many Cooperative Counter-UAV (2v2) demo recorder."""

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
    cv2.putText(tile, title, (14, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (225, 232, 240), 1, cv2.LINE_AA)
    if badge:
        (tw, _), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)
        bx1 = TILE_W - tw - 24
        cv2.rectangle(tile, (bx1, 5), (TILE_W - 8, HEADER_H - 5), badge_bg, -1)
        cv2.putText(tile, badge, (bx1 + 8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA)


def make_placeholder(title: str, subtitle: str) -> np.ndarray:
    tile = np.full((TILE_H, TILE_W, 3), BG_DARK, dtype=np.uint8)
    stamp_header(tile, title)
    cv2.putText(tile, subtitle, (40, TILE_H // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (140, 155, 175), 1, cv2.LINE_AA)
    return tile


def draw_swarm_radar(rec: "SwarmDemoRecorder") -> np.ndarray:
    tile = np.full((TILE_H, TILE_W, 3), PANEL_DARK, dtype=np.uint8)
    half_w = TILE_W // 2

    # --- Left: Top-down XY Swarm Tactical Map ---
    cx, cy = half_w // 2, HEADER_H + (TILE_H - HEADER_H) // 2 + 8
    plot_r = 210
    cv2.rectangle(tile, (10, HEADER_H + 10), (half_w - 8, TILE_H - 12), (16, 20, 26), -1)
    cv2.rectangle(tile, (10, HEADER_H + 10), (half_w - 8, TILE_H - 12), (56, 68, 84), 1)
    cv2.putText(tile, "TOP-DOWN XY SWARM RADAR", (22, HEADER_H + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (190, 210, 230), 1, cv2.LINE_AA)

    pts = list(rec.u1_trail) + list(rec.u2_trail) + list(rec.s1_trail) + list(rec.s2_trail)
    if pts:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        mid_x = 0.5 * (min(xs) + max(xs))
        mid_y = 0.5 * (min(ys) + max(ys))
        span = max(42.0, max(max(xs) - min(xs), max(ys) - min(ys)) * 0.62)
    else:
        mid_x, mid_y, span = 22.0, 0.0, 50.0

    def to_xy(px: float, py: float) -> tuple[int, int]:
        sx = int(cx + (px - mid_x) / span * (plot_r - 20))
        sy = int(cy - (py - mid_y) / span * (plot_r - 20))
        return (max(14, min(half_w - 14, sx)), max(HEADER_H + 40, min(TILE_H - 18, sy)))

    for frac in (0.33, 0.66, 1.0):
        cv2.circle(tile, (cx, cy), int((plot_r - 20) * frac), GRID_COLOR, 1)

    for trail, col in (
        (rec.s1_trail, (0, 140, 255)),
        (rec.s2_trail, (60, 60, 255)),
        (rec.u1_trail, (255, 220, 0)),
        (rec.u2_trail, (255, 80, 220)),
    ):
        if len(trail) >= 2:
            cv2.polylines(tile, [np.array([to_xy(p[0], p[1]) for p in trail], dtype=np.int32)], False, col, 2, cv2.LINE_AA)

    # Assignment lines + cue rings
    for upos, cue, col in ((rec.u1_pos, rec.u1_cue, (255, 220, 0)), (rec.u2_pos, rec.u2_cue, (255, 80, 220))):
        if upos and cue:
            dp = to_xy(upos[0], upos[1])
            cp = to_xy(cue[0], cue[1])
            cv2.line(tile, dp, cp, col, 1, cv2.LINE_AA)
            cv2.circle(tile, cp, 11, col, 1)

    for pos, col, lbl in (
        (rec.s1_pos, (0, 140, 255), "S1"),
        (rec.s2_pos, (60, 60, 255), "S2"),
        (rec.u1_pos, (255, 220, 0), "U1"),
        (rec.u2_pos, (255, 80, 220), "U2"),
    ):
        if pos:
            p = to_xy(pos[0], pos[1])
            cv2.circle(tile, p, 6, col, -1)
            cv2.putText(tile, lbl, (p[0] + 7, p[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)

    # --- Right: Altitude (Z) vs Time ---
    x0, y0 = half_w + 10, HEADER_H + 10
    x1, y1 = TILE_W - 12, TILE_H - 12
    cv2.rectangle(tile, (x0, y0), (x1, y1), (16, 20, 26), -1)
    cv2.rectangle(tile, (x0, y0), (x1, y1), (56, 68, 84), 1)
    cv2.putText(tile, "ALTITUDE (Z) PROFILE (0 - 40m)", (x0 + 12, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (190, 210, 230), 1, cv2.LINE_AA)

    gx0, gy0 = x0 + 38, y0 + 42
    gx1, gy1 = x1 - 16, y1 - 30
    z_max = 40.0
    for z_tick in (0, 10, 20, 30, 40):
        yy = int(gy1 - (z_tick / z_max) * (gy1 - gy0))
        cv2.line(tile, (gx0, yy), (gx1, yy), GRID_COLOR, 1)
        cv2.putText(tile, f"{z_tick}m", (x0 + 6, yy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (140, 155, 175), 1, cv2.LINE_AA)

    for hist, col in (
        (rec.z_s1, (0, 140, 255)),
        (rec.z_s2, (60, 60, 255)),
        (rec.z_u1, (255, 220, 0)),
        (rec.z_u2, (255, 80, 220)),
    ):
        if len(hist) >= 2:
            n = len(hist)
            pts_z = [(int(gx0 + (i / max(1, n - 1)) * (gx1 - gx0)), int(gy1 - (max(0.0, min(z_max, v)) / z_max) * (gy1 - gy0))) for i, v in enumerate(hist)]
            cv2.polylines(tile, [np.array(pts_z, dtype=np.int32)], False, col, 2, cv2.LINE_AA)

    cv2.putText(tile, "U1", (gx0 + 6, gy1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 220, 0), 1, cv2.LINE_AA)
    cv2.putText(tile, "U2", (gx0 + 42, gy1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 80, 220), 1, cv2.LINE_AA)
    cv2.putText(tile, "S1", (gx0 + 78, gy1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 140, 255), 1, cv2.LINE_AA)
    cv2.putText(tile, "S2", (gx0 + 114, gy1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 60, 255), 1, cv2.LINE_AA)

    stamp_header(tile, "1-OPERATOR 3D SWARM RADAR (ACOUSTIC CUE + MIN-TTI)")
    return tile


def draw_swarm_telemetry(rec: "SwarmDemoRecorder") -> np.ndarray:
    tile = np.full((TILE_H, TILE_W, 3), PANEL_DARK, dtype=np.uint8)
    s_col = lambda s: {"TAKEOFF": (220, 180, 60), "ACQUIRE": (0, 220, 255), "INTERCEPT_3D": (40, 60, 255), "SPLASH": (60, 255, 110)}.get(s, (200, 200, 200))

    cards = [
        ("UAV-1 STATE", rec.u1_state, s_col(rec.u1_state)),
        ("UAV-1 MIN MISS", f"{rec.u1_min_r:.2f} m" if rec.u1_min_r is not None else "--", (255, 220, 0)),
        ("SWARM STATUS", f"{rec.splash_count}/2 SPLASH", (60, 255, 110) if rec.splash_count == 2 else (140, 240, 255)),
        ("UAV-2 STATE", rec.u2_state, s_col(rec.u2_state)),
        ("UAV-2 MIN MISS", f"{rec.u2_min_r:.2f} m" if rec.u2_min_r is not None else "--", (255, 80, 220)),
        ("INTER-UAV SEP", f"{rec.sep_m:.1f} m" if rec.sep_m is not None else "--", (80, 255, 160)),
    ]
    cw, ch = 294, 92
    for idx, (label, val, col) in enumerate(cards):
        r, c = divmod(idx, 3)
        x0 = 20 + c * (cw + 18)
        y0 = HEADER_H + 18 + r * (ch + 14)
        cv2.rectangle(tile, (x0, y0), (x0 + cw, y0 + ch), (16, 20, 26), -1)
        cv2.rectangle(tile, (x0, y0), (x0 + cw, y0 + ch), (56, 68, 84), 1)
        cv2.putText(tile, label, (x0 + 14, y0 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (150, 165, 185), 1, cv2.LINE_AA)
        cv2.putText(tile, val, (x0 + 14, y0 + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.80, col, 2, cv2.LINE_AA)

    # Dual 3D range sparklines
    sx0, sy0 = 20, HEADER_H + 240
    sx1, sy1 = TILE_W - 20, TILE_H - 20
    cv2.rectangle(tile, (sx0, sy0), (sx1, sy1), (16, 20, 26), -1)
    cv2.rectangle(tile, (sx0, sy0), (sx1, sy1), (56, 68, 84), 1)
    cv2.putText(tile, "3D RANGE TO ASSIGNED SHAHED (m)  [SPLASH GATE = 3.0 m]", (sx0 + 14, sy0 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (190, 210, 230), 1, cv2.LINE_AA)

    gx0, gy0 = sx0 + 42, sy0 + 40
    gx1, gy1 = sx1 - 18, sy1 - 24
    r_max = 65.0
    for tick in (0, 20, 40, 60):
        yy = int(gy1 - (tick / r_max) * (gy1 - gy0))
        cv2.line(tile, (gx0, yy), (gx1, yy), GRID_COLOR, 1)
        cv2.putText(tile, f"{tick}", (sx0 + 10, yy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (140, 155, 175), 1, cv2.LINE_AA)
    y_sp = int(gy1 - (3.0 / r_max) * (gy1 - gy0))
    cv2.line(tile, (gx0, y_sp), (gx1, y_sp), (60, 255, 110), 1, cv2.LINE_AA)

    for hist, col in ((rec.r1_hist, (255, 220, 0)), (rec.r2_hist, (255, 80, 220))):
        if len(hist) >= 2:
            n = len(hist)
            pts_r = [(int(gx0 + (i / max(1, n - 1)) * (gx1 - gx0)), int(gy1 - (max(0.0, min(r_max, rv)) / r_max) * (gy1 - gy0))) for i, rv in enumerate(hist)]
            cv2.polylines(tile, [np.array(pts_r, dtype=np.int32)], False, col, 2, cv2.LINE_AA)

    if rec.splash_count == 2:
        cv2.rectangle(tile, (sx0 + 220, sy0 + 82), (sx1 - 220, sy0 + 148), (22, 130, 50), -1)
        cv2.putText(tile, "DOUBLE SPLASH!", (sx0 + 262, sy0 + 128), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (255, 255, 255), 3, cv2.LINE_AA)

    stamp_header(tile, f"SWARM KILL-CHAIN TELEMETRY  [{rec.swarm_status}]")
    return tile


class SwarmDemoRecorder(Node):
    def __init__(self, out_mp4: str, fps: float = 16.0, max_duration_s: float = 48.0, post_splash_s: float = 2.5):
        super().__init__("swarm_demo_recorder")
        self.fps = fps
        self.max_duration_s = max_duration_s
        self.post_splash_s = post_splash_s
        self.bridge = cv_bridge.CvBridge()

        Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
        self.ffmpeg = subprocess.Popen([
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{TILE_W * 2}x{TILE_H * 2}", "-r", f"{fps:.2f}", "-i", "-",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_mp4,
        ], stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

        self.u1_state = "TAKEOFF"
        self.u2_state = "TAKEOFF"
        self.swarm_status = "INIT"
        self.u1_pos = self.u2_pos = self.s1_pos = self.s2_pos = None
        self.u1_cue = self.u2_cue = self.u1_gt = self.u2_gt = None
        self.u1_r = self.u2_r = self.u1_min_r = self.u2_min_r = self.sep_m = None
        self.splash_count = 0

        self.u1_trail, self.u2_trail = deque(maxlen=350), deque(maxlen=350)
        self.s1_trail, self.s2_trail = deque(maxlen=350), deque(maxlen=350)
        self.z_u1, self.z_u2, self.z_s1, self.z_s2 = (deque(maxlen=220) for _ in range(4))
        self.r1_hist, self.r2_hist = deque(maxlen=220), deque(maxlen=220)

        self.last_u1_img = None
        self.last_u2_img = None
        self.start_wall = time.monotonic()
        self.all_splash_wall = None
        self.last_emit_wall = 0.0
        self.frames = 0
        self.done = False

        self.create_subscription(String, "/uav1/guidance/state", lambda m: self._on_state(1, m), 10)
        self.create_subscription(String, "/uav2/guidance/state", lambda m: self._on_state(2, m), 10)
        self.create_subscription(String, "/swarm/status", lambda m: setattr(self, "swarm_status", m.data), 10)
        self.create_subscription(PoseStamped, "/uav1/drone/gt_pose", lambda m: self._on_pos("u1", m), 10)
        self.create_subscription(PoseStamped, "/uav2/drone/gt_pose", lambda m: self._on_pos("u2", m), 10)
        self.create_subscription(PoseStamped, "/shahed_1/ground_truth/pose", lambda m: self._on_pos("s1", m), 10)
        self.create_subscription(PoseStamped, "/shahed_2/ground_truth/pose", lambda m: self._on_pos("s2", m), 10)
        self.create_subscription(PoseStamped, "/uav1/swarm/cue", lambda m: setattr(self, "u1_cue", (m.pose.position.x, m.pose.position.y, m.pose.position.z)), 10)
        self.create_subscription(PoseStamped, "/uav2/swarm/cue", lambda m: setattr(self, "u2_cue", (m.pose.position.x, m.pose.position.y, m.pose.position.z)), 10)
        self.create_subscription(PoseStamped, "/uav1/swarm/assigned_gt", lambda m: self._on_assigned_gt(1, m), 10)
        self.create_subscription(PoseStamped, "/uav2/swarm/assigned_gt", lambda m: self._on_assigned_gt(2, m), 10)
        self.create_subscription(Image, "/uav1/tracker/debug_image", self._on_u1_img, 5)
        self.create_subscription(Image, "/uav2/tracker/debug_image", self._on_u2_img, 5)

    def _on_state(self, idx: int, msg: String) -> None:
        if idx == 1:
            self.u1_state = msg.data
        else:
            self.u2_state = msg.data
        self.splash_count = (1 if self.u1_state == "SPLASH" else 0) + (1 if self.u2_state == "SPLASH" else 0)
        if self.splash_count == 2 and self.all_splash_wall is None:
            self.all_splash_wall = time.monotonic()
            print("DOUBLE SPLASH detected! Holding final frames...", flush=True)

    def _on_pos(self, key: str, msg: PoseStamped) -> None:
        p = msg.pose.position
        tup = (float(p.x), float(p.y), float(p.z))
        setattr(self, f"{key}_pos", tup)
        trail = getattr(self, f"{key}_trail")
        if not trail or math.hypot(tup[0] - trail[-1][0], tup[1] - trail[-1][1]) > 0.3:
            trail.append((tup[0], tup[1]))
        if self.u1_pos and self.u2_pos:
            self.sep_m = math.sqrt(sum((self.u1_pos[i] - self.u2_pos[i]) ** 2 for i in range(3)))

    def _on_assigned_gt(self, idx: int, msg: PoseStamped) -> None:
        p = msg.pose.position
        gt = (float(p.x), float(p.y), float(p.z))
        up = self.u1_pos if idx == 1 else self.u2_pos
        if up is None:
            return
        r = math.sqrt(sum((gt[i] - up[i]) ** 2 for i in range(3)))
        if idx == 1:
            self.u1_r = r
            self.u1_min_r = r if self.u1_min_r is None else min(self.u1_min_r, r)
        else:
            self.u2_r = r
            self.u2_min_r = r if self.u2_min_r is None else min(self.u2_min_r, r)

    def _on_u1_img(self, msg: Image) -> None:
        self.last_u1_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        self._maybe_emit()

    def _on_u2_img(self, msg: Image) -> None:
        self.last_u2_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

    def _maybe_emit(self) -> None:
        if self.done:
            return
        now = time.monotonic()
        if (now - self.last_emit_wall) < (1.0 / max(1.0, self.fps)):
            return
        if self.u1_pos is None and self.u2_pos is None:
            return
        self.last_emit_wall = now

        if self.u1_pos: self.z_u1.append(self.u1_pos[2])
        if self.u2_pos: self.z_u2.append(self.u2_pos[2])
        if self.s1_pos: self.z_s1.append(self.s1_pos[2])
        if self.s2_pos: self.z_s2.append(self.s2_pos[2])
        if self.u1_r is not None: self.r1_hist.append(self.u1_r)
        if self.u2_r is not None: self.r2_hist.append(self.u2_r)

        def badge_for(st: str):
            return {"TAKEOFF": ("CLIMB", (180, 120, 30)), "ACQUIRE": ("CUE SLEW", (0, 165, 210)), "INTERCEPT_3D": ("3D INTERCEPT", (30, 30, 220)), "SPLASH": ("SPLASH!", (30, 185, 65))}.get(st, (st, (90, 90, 90)))

        b1, bg1 = badge_for(self.u1_state)
        b2, bg2 = badge_for(self.u2_state)
        t1 = cv2.resize(self.last_u1_img, (TILE_W, TILE_H)) if self.last_u1_img is not None else make_placeholder("UAV-1 FPV HUD", "Waiting for /uav1/tracker/debug_image...")
        stamp_header(t1, "UAV-1 INTERCEPTOR FPV (+12 DEG UP)", b1, bg1)
        t2 = cv2.resize(self.last_u2_img, (TILE_W, TILE_H)) if self.last_u2_img is not None else make_placeholder("UAV-2 FPV HUD", "Waiting for /uav2/tracker/debug_image...")
        stamp_header(t2, "UAV-2 INTERCEPTOR FPV (+12 DEG UP)", b2, bg2)
        t3 = draw_swarm_radar(self)
        t4 = draw_swarm_telemetry(self)

        frame = np.vstack([np.hstack([t1, t2]), np.hstack([t3, t4])])
        if self.ffmpeg.stdin and not self.ffmpeg.stdin.closed:
            try:
                self.ffmpeg.stdin.write(frame.tobytes())
                self.frames += 1
            except BrokenPipeError:
                self.done = True

        if self.all_splash_wall is not None and (now - self.all_splash_wall) >= self.post_splash_s:
            self.done = True
        elif (now - self.start_wall) >= self.max_duration_s:
            self.done = True

    def close(self) -> int:
        if self.ffmpeg.stdin and not self.ffmpeg.stdin.closed:
            self.ffmpeg.stdin.close()
        self.ffmpeg.wait()
        print(f"Frames={self.frames} | u1_min={self.u1_min_r} | u2_min={self.u2_min_r} | splash={self.splash_count}/2", flush=True)
        return self.frames


def main() -> int:
    parser = argparse.ArgumentParser(description="Record 2x2 1080p 2v2 Swarm C-UAV demo.")
    parser.add_argument("out_mp4")
    parser.add_argument("--gif", default=None)
    parser.add_argument("--fps", type=float, default=16.0)
    parser.add_argument("--max-duration-s", type=float, default=48.0)
    parser.add_argument("--post-splash-s", type=float, default=2.5)
    args = parser.parse_args()

    rclpy.init()
    node = SwarmDemoRecorder(args.out_mp4, fps=args.fps, max_duration_s=args.max_duration_s, post_splash_s=args.post_splash_s)
    signal.signal(signal.SIGINT, lambda _s, _f: setattr(node, "done", True))
    signal.signal(signal.SIGTERM, lambda _s, _f: setattr(node, "done", True))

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
