#!/usr/bin/env python3
"""Zero-rosbag live 2x2 1920x1080 Monocular Optical-Flow NOE Avoidance + Strike demo recorder."""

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

from geometry_msgs.msg import PoseStamped
from px4_msgs.msg import VehicleOdometry
from sensor_msgs.msg import Image
from std_msgs.msg import String
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

TILE_W, TILE_H = 960, 540
HEADER_H = 34
BG_DARK = (18, 22, 28)
PANEL_DARK = (24, 30, 38)
GRID_COLOR = (44, 52, 64)

# Exact obstacle coordinates matching worlds/noe_corridor.sdf: (x, y, radius_m, is_tree)
OBSTACLES = [
    (24.0, 0.0, 1.8, False),
    (46.0, -5.5, 2.2, True),
    (46.0, 9.0, 2.0, False),
    (68.0, 3.5, 2.2, True),
    (68.0, -9.5, 2.0, False),
    (92.0, -2.5, 1.8, False),
    (92.0, 10.0, 2.2, True),
    (116.0, 1.0, 2.0, True),
    (116.0, -10.5, 2.2, True),
    (116.0, 12.0, 2.2, True),
]
GOAL_X, GOAL_Y = 152.0, 0.0


def stamp_header(tile: np.ndarray, title: str, badge: str = "", badge_bg: tuple[int, int, int] = (40, 110, 200)) -> None:
    cv2.rectangle(tile, (0, 0), (TILE_W, HEADER_H), (12, 16, 22), -1)
    cv2.line(tile, (0, HEADER_H), (TILE_W, HEADER_H), (60, 74, 92), 1)
    cv2.putText(tile, title, (14, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (225, 232, 240), 1, cv2.LINE_AA)
    if badge:
        (tw, _), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)
        bx1 = TILE_W - tw - 24
        cv2.rectangle(tile, (bx1, 5), (TILE_W - 8, HEADER_H - 5), badge_bg, -1)
        cv2.putText(tile, badge, (bx1 + 8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA)


def make_placeholder(title: str, subtitle: str) -> np.ndarray:
    tile = np.full((TILE_H, TILE_W, 3), BG_DARK, dtype=np.uint8)
    stamp_header(tile, title)
    cv2.putText(tile, subtitle, (40, TILE_H // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (140, 155, 175), 1, cv2.LINE_AA)
    return tile


def draw_corridor_map(trail: deque, pos: tuple[float, float, float] | None) -> np.ndarray:
    tile = np.full((TILE_H, TILE_W, 3), PANEL_DARK, dtype=np.uint8)
    mx0, my0, mx1, my1 = 22, HEADER_H + 18, TILE_W - 22, TILE_H - 22
    cv2.rectangle(tile, (mx0, my0), (mx1, my1), (16, 20, 26), -1)
    cv2.rectangle(tile, (mx0, my0), (mx1, my1), (56, 68, 84), 1)

    def to_px(wx: float, wy: float) -> tuple[int, int]:
        sx = int(mx0 + 24 + (wx / 165.0) * (mx1 - mx0 - 48))
        sy = int(0.5 * (my0 + my1) - (wy / 26.0) * (0.44 * (my1 - my0)))
        return (sx, sy)

    # Center dashed reference line (straight crash trajectory if avoidance OFF)
    cv2.line(tile, to_px(0, 0), to_px(GOAL_X, 0), (55, 65, 80), 1, cv2.LINE_AA)

    for ox, oy, rad, is_tree in OBSTACLES:
        px, py = to_px(ox, oy)
        r_px = max(7, int(rad / 26.0 * (0.44 * (my1 - my0))))
        if is_tree:
            cv2.circle(tile, (px, py), r_px, (38, 130, 52), -1)
            cv2.circle(tile, (px, py), r_px, (80, 190, 95), 1)
        else:
            cv2.rectangle(tile, (px - r_px, py - r_px), (px + r_px, py + r_px), (120, 120, 125), -1)
            cv2.rectangle(tile, (px - r_px, py - r_px), (px + r_px, py + r_px), (185, 185, 190), 1)

    # Strike target
    gx, gy = to_px(GOAL_X, GOAL_Y)
    cv2.rectangle(tile, (gx - 12, gy - 7), (gx + 12, gy + 7), (35, 35, 230), -1)
    cv2.putText(tile, "TARGET", (gx - 28, gy - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (90, 90, 255), 1, cv2.LINE_AA)

    if len(trail) >= 2:
        pts = np.array([to_px(p[0], p[1]) for p in trail], dtype=np.int32)
        cv2.polylines(tile, [pts], False, (255, 220, 0), 3, cv2.LINE_AA)

    if pos is not None:
        dx, dy = to_px(pos[0], pos[1])
        cv2.circle(tile, (dx, dy), 7, (80, 255, 140), -1)

    cv2.putText(tile, "TREES", (mx0 + 16, my1 - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 190, 95), 1, cv2.LINE_AA)
    cv2.putText(tile, "RUINS", (mx0 + 82, my1 - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (185, 185, 190), 1, cv2.LINE_AA)
    cv2.putText(tile, "FLIGHT PATH", (mx0 + 148, my1 - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 220, 0), 1, cv2.LINE_AA)
    stamp_header(tile, "TOP-DOWN NOE CORRIDOR MAP (160m SLALOM -> STRIKE)")
    return tile


def draw_telemetry(state: str, pos: tuple[float, float, float] | None, dist_m: float | None, speed_mps: float, alt_hist: deque, dist_hist: deque) -> np.ndarray:
    tile = np.full((TILE_H, TILE_W, 3), PANEL_DARK, dtype=np.uint8)
    sc = {"TAKEOFF": (220, 180, 60), "NOE_TRANSIT": (0, 220, 255), "TERMINAL_STRIKE": (40, 60, 255), "IMPACT": (60, 255, 110)}.get(state, (200, 200, 200))

    cards = [
        ("FSM STATE", state, sc),
        ("AGL ALTITUDE", f"{pos[2]:.1f} m" if pos else "--", (80, 255, 140)),
        ("DIST TO TARGET", f"{dist_m:.1f} m" if dist_m is not None else "--", (140, 240, 255)),
        ("CORRIDOR X", f"{pos[0]:.1f} / 152 m" if pos else "--", (255, 220, 0)),
        ("GROUND SPEED", f"{speed_mps:.1f} m/s", (255, 180, 90)),
        ("SENSOR SUITE", "1x RGB ONLY", (180, 255, 180)),
    ]
    cw, ch = 294, 92
    for idx, (label, val, col) in enumerate(cards):
        r, c = divmod(idx, 3)
        x0 = 20 + c * (cw + 18)
        y0 = HEADER_H + 18 + r * (ch + 14)
        cv2.rectangle(tile, (x0, y0), (x0 + cw, y0 + ch), (16, 20, 26), -1)
        cv2.rectangle(tile, (x0, y0), (x0 + cw, y0 + ch), (56, 68, 84), 1)
        cv2.putText(tile, label, (x0 + 14, y0 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (150, 165, 185), 1, cv2.LINE_AA)
        cv2.putText(tile, val, (x0 + 14, y0 + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.78, col, 2, cv2.LINE_AA)

    sx0, sy0, sx1, sy1 = 20, HEADER_H + 240, TILE_W - 20, TILE_H - 20
    cv2.rectangle(tile, (sx0, sy0), (sx1, sy1), (16, 20, 26), -1)
    cv2.rectangle(tile, (sx0, sy0), (sx1, sy1), (56, 68, 84), 1)
    cv2.putText(tile, "AGL ALTITUDE (m) - NAP-OF-THE-EARTH PROFILE (TARGET 4.8m)", (sx0 + 14, sy0 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (190, 210, 230), 1, cv2.LINE_AA)

    gx0, gy0, gx1, gy1 = sx0 + 42, sy0 + 40, sx1 - 18, sy1 - 24
    z_max = 10.0
    for tick in (0, 2, 4, 6, 8, 10):
        yy = int(gy1 - (tick / z_max) * (gy1 - gy0))
        cv2.line(tile, (gx0, yy), (gx1, yy), GRID_COLOR, 1)
        cv2.putText(tile, f"{tick}m", (sx0 + 6, yy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (140, 155, 175), 1, cv2.LINE_AA)
    y_ref = int(gy1 - (4.8 / z_max) * (gy1 - gy0))
    cv2.line(tile, (gx0, y_ref), (gx1, y_ref), (80, 255, 140), 1, cv2.LINE_AA)

    if len(alt_hist) >= 2:
        n = len(alt_hist)
        pts = [(int(gx0 + (i / max(1, n - 1)) * (gx1 - gx0)), int(gy1 - (max(0.0, min(z_max, v)) / z_max) * (gy1 - gy0))) for i, v in enumerate(alt_hist)]
        cv2.polylines(tile, [np.array(pts, dtype=np.int32)], False, (255, 220, 0), 2, cv2.LINE_AA)

    if state == "IMPACT":
        cv2.rectangle(tile, (sx0 + 250, sy0 + 82), (sx1 - 250, sy0 + 148), (22, 130, 50), -1)
        cv2.putText(tile, "TARGET IMPACT!", (sx0 + 275, sy0 + 128), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (255, 255, 255), 3, cv2.LINE_AA)

    stamp_header(tile, "NOE OPTICAL-FLOW TELEMETRY (ZERO LIDAR / ZERO STEREO)")
    return tile


class NoeDemoRecorder(Node):
    def __init__(self, out_mp4: str, fps: float = 18.0, max_duration_s: float = 55.0, post_impact_s: float = 2.5):
        super().__init__("noe_demo_recorder")
        self.fps = fps
        self.max_duration_s = max_duration_s
        self.post_impact_s = post_impact_s
        self.bridge = cv_bridge.CvBridge()

        Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
        self.ffmpeg = subprocess.Popen([
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{TILE_W * 2}x{TILE_H * 2}", "-r", f"{fps:.2f}", "-i", "-",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_mp4,
        ], stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

        self.state = "TAKEOFF"
        self.pos = None
        self.dist_m = None
        self.min_clearance_m = 999.0
        self.collisions = 0
        self.min_alt_transit = 999.0
        self.max_alt_transit = -1.0
        self.max_abs_roll_deg = 0.0
        self.max_abs_pitch_deg = 0.0
        self.speed_mps = 0.0
        self.transit_start_wall = None
        self.transit_end_wall = None
        self.transit_start_x = None
        self.transit_end_x = None
        self.trail = deque(maxlen=500)
        self.alt_hist = deque(maxlen=260)
        self.dist_hist = deque(maxlen=260)
        self.last_fpv = None
        self.last_chase = None
        self.start_wall = time.monotonic()
        self.impact_wall = None
        self.last_emit_wall = 0.0
        self.frames = 0
        self.done = False

        qos_sensor = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.create_subscription(String, "/noe/state", self._on_state, 10)
        self.create_subscription(VehicleOdometry, "/fmu/out/vehicle_odometry", self._on_odom, qos_sensor)
        self.create_subscription(PoseStamped, "/drone/ground_truth/pose", self._on_gt, 10)
        self.create_subscription(Image, "/chase_camera/image_raw", self._on_chase, 5)
        self.create_subscription(Image, "/noe/debug_image", self._on_fpv, 5)

    def _on_odom(self, msg: VehicleOdometry) -> None:
        w, x, y, z = float(msg.q[0]), float(msg.q[1]), float(msg.q[2]), float(msg.q[3])
        roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
        sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
        pitch = math.asin(sinp)
        vx, vy, vz = float(msg.velocity[0]), float(msg.velocity[1]), float(msg.velocity[2])
        if math.isfinite(vx) and math.isfinite(vy) and math.isfinite(vz):
            self.speed_mps = math.sqrt(vx * vx + vy * vy + vz * vz)
        if self.state == "NOE_TRANSIT":
            self.max_abs_roll_deg = max(self.max_abs_roll_deg, abs(math.degrees(roll)))
            self.max_abs_pitch_deg = max(self.max_abs_pitch_deg, abs(math.degrees(pitch)))

    def _on_state(self, msg: String) -> None:
        prev = self.state
        self.state = msg.data
        if prev != "NOE_TRANSIT" and self.state == "NOE_TRANSIT" and self.transit_start_wall is None:
            self.transit_start_wall = time.monotonic()
            self.transit_start_x = self.pos[0] if self.pos else 0.0
        if prev == "NOE_TRANSIT" and self.state != "NOE_TRANSIT" and self.transit_end_wall is None:
            self.transit_end_wall = time.monotonic()
            self.transit_end_x = self.pos[0] if self.pos else 0.0
        if self.state == "IMPACT" and self.impact_wall is None:
            self.impact_wall = time.monotonic()
            print("IMPACT detected! Holding post-impact frames...", flush=True)

    def _on_gt(self, msg: PoseStamped) -> None:
        p = msg.pose.position
        self.pos = (float(p.x), float(p.y), float(p.z))
        self.dist_m = math.sqrt((GOAL_X - p.x) ** 2 + (GOAL_Y - p.y) ** 2 + (1.0 - p.z) ** 2)
        if self.state == "NOE_TRANSIT":
            self.min_alt_transit = min(self.min_alt_transit, float(p.z))
            self.max_alt_transit = max(self.max_alt_transit, float(p.z))
            drone_r = 0.35
            for ox, oy, rad, is_tree in OBSTACLES:
                if is_tree:
                    clr = math.hypot(p.x - ox, p.y - oy) - rad - drone_r
                else:
                    dx = max(0.0, abs(p.x - ox) - rad)
                    dy = max(0.0, abs(p.y - oy) - rad)
                    clr = math.hypot(dx, dy) - drone_r
                if clr < self.min_clearance_m:
                    self.min_clearance_m = clr
                if clr <= 0.0:
                    self.collisions += 1
        if not self.trail or math.hypot(p.x - self.trail[-1][0], p.y - self.trail[-1][1]) > 0.3:
            self.trail.append((float(p.x), float(p.y)))

    def _on_chase(self, msg: Image) -> None:
        self.last_chase = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

    def _on_fpv(self, msg: Image) -> None:
        self.last_fpv = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        if self.done or self.pos is None:
            return
        now = time.monotonic()
        if (now - self.last_emit_wall) < (1.0 / max(1.0, self.fps)):
            return
        self.last_emit_wall = now

        self.alt_hist.append(self.pos[2])
        if self.dist_m is not None:
            self.dist_hist.append(self.dist_m)

        badge, bg = {
            "TAKEOFF": ("CLIMB", (180, 120, 30)),
            "NOE_TRANSIT": ("NOE WEAVE", (0, 165, 210)),
            "TERMINAL_STRIKE": ("STRIKE", (30, 30, 220)),
            "IMPACT": ("IMPACT!", (30, 185, 65)),
        }.get(self.state, (self.state, (90, 90, 90)))

        t1 = cv2.resize(self.last_fpv, (TILE_W, TILE_H))
        stamp_header(t1, "MONOCULAR OPTICAL-FLOW NOE FPV HUD (1x RGB)", badge, bg)
        t2 = cv2.resize(self.last_chase, (TILE_W, TILE_H)) if self.last_chase is not None else make_placeholder("3RD-PERSON CHASE CAM", "Waiting for /chase_camera...")
        if self.last_chase is not None:
            stamp_header(t2, "3RD-PERSON CHASE CAM (4.8m AGL SLALOM)", badge, bg)
        t3 = draw_corridor_map(self.trail, self.pos)
        t4 = draw_telemetry(self.state, self.pos, self.dist_m, self.speed_mps, self.alt_hist, self.dist_hist)

        frame = np.vstack([np.hstack([t1, t2]), np.hstack([t3, t4])])
        if self.ffmpeg.stdin and not self.ffmpeg.stdin.closed:
            try:
                self.ffmpeg.stdin.write(frame.tobytes())
                self.frames += 1
            except BrokenPipeError:
                self.done = True

        if self.impact_wall is not None and (now - self.impact_wall) >= self.post_impact_s:
            self.done = True
        elif (now - self.start_wall) >= self.max_duration_s:
            self.done = True

    def close(self) -> int:
        if self.ffmpeg.stdin and not self.ffmpeg.stdin.closed:
            self.ffmpeg.stdin.close()
        self.ffmpeg.wait()
        print("=== END-TO-END FLIGHT QUALITY REPORT ===", flush=True)
        print(f"Frames={self.frames} | final_state={self.state} | final_pos={self.pos}", flush=True)
        print(f"COLLISIONS={self.collisions} | min_clearance={self.min_clearance_m:.2f}m", flush=True)
        print(f"TRANSIT ALT=[{self.min_alt_transit:.2f}, {self.max_alt_transit:.2f}]m", flush=True)
        print(f"MAX ROLL={self.max_abs_roll_deg:.1f}deg | MAX PITCH={self.max_abs_pitch_deg:.1f}deg", flush=True)
        if self.transit_start_wall is not None and self.transit_end_wall is not None:
            dt_t = max(0.1, self.transit_end_wall - self.transit_start_wall)
            dx_t = (self.transit_end_x or 0.0) - (self.transit_start_x or 0.0)
            print(f"TRANSIT TIME={dt_t:.2f}s | AVG TRANSIT SPEED={dx_t / dt_t:.2f}m/s", flush=True)
        return self.frames


def main() -> int:
    parser = argparse.ArgumentParser(description="Record 2x2 1080p NOE optical-flow demo.")
    parser.add_argument("out_mp4")
    parser.add_argument("--gif", default=None)
    parser.add_argument("--fps", type=float, default=18.0)
    parser.add_argument("--max-duration-s", type=float, default=55.0)
    parser.add_argument("--post-impact-s", type=float, default=2.5)
    args = parser.parse_args()

    rclpy.init()
    node = NoeDemoRecorder(args.out_mp4, fps=args.fps, max_duration_s=args.max_duration_s, post_impact_s=args.post_impact_s)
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
            "-vf", "fps=8,scale=854:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=64[p];[s1][p]paletteuse=dither=bayer",
            args.gif,
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        print(f"Wrote GIF -> {args.gif}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
