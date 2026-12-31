#!/usr/bin/env python3
"""Live-stream a unified 3x2 1920x1080 Mission Control Wall straight to H.264 MP4 (zero rosbag)."""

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
from std_msgs.msg import Bool, Float32, Float32MultiArray, String

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_kehra_demo_video import (
    HIST_MAX,
    PANEL_W,
    SPAWN_Z,
    TILE_H,
    TILE_W,
    TRAIL_MAX,
    draw_avionics_panel,
    draw_camera_hud,
    draw_radar_panel,
    make_placeholder,
    quat_ned_to_euler_deg,
    stamp_header,
)


class MissionControlRecorder(Node):
    def __init__(self, out_mp4: str, fps: float = 15.0, post_handoff_s: float = 38.0,
                 origin_e: float = 0.0, origin_n: float = 0.0,
                 auto_dive_after_s: float = 18.0, post_impact_s: float = 3.0):
        super().__init__("mission_control_recorder")
        self.out_mp4 = out_mp4
        self.fps = fps
        self.post_handoff_s = post_handoff_s
        self.origin_e = origin_e
        self.origin_n = origin_n
        self.auto_dive_after_s = auto_dive_after_s
        self.post_impact_s = post_impact_s
        self.dive_sent = False
        self.impact_time = None
        self.last_fwd_emit = 0.0
        self.dive_pub = self.create_publisher(Bool, "/guidance/dive_cmd", 10)
        self.bridge = cv_bridge.CvBridge()

        Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{TILE_W * 3}x{TILE_H * 2}", "-r", f"{fps:.2f}",
            "-i", "-",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            out_mp4,
        ]
        self.ffmpeg = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

        self.mission_state = "TAKEOFF_CLIMB"
        self.guidance_state = "SEARCH"
        self.vps_mode = "ANCHOR"
        self.yolo_lat = None

        self.drone_enu = None
        self.drone_yaw_enu = 0.0
        self.roll_deg = 0.0
        self.pitch_deg = 0.0
        self.yaw_ned_deg = 320.0
        self.drone_alt = 0.0
        self.drone_spd = 0.0
        self.vps_err_m = -1.0
        self.vps_corr = 0.0

        self.ekf_pos = None
        self.ekf_cov = (0.5, 0.5)
        self.gt_pos = None
        self.target_range = None

        self.drone_trail: deque = deque(maxlen=TRAIL_MAX)
        self.ekf_trail: deque = deque(maxlen=TRAIL_MAX)
        self.gt_trail: deque = deque(maxlen=TRAIL_MAX)

        self.err_hist: deque = deque(maxlen=HIST_MAX)
        self.alt_hist: deque = deque(maxlen=HIST_MAX)
        self.spd_hist: deque = deque(maxlen=HIST_MAX)
        self.corr_hist: deque = deque(maxlen=HIST_MAX)
        self.range_hist: deque = deque(maxlen=HIST_MAX)

        self.last_chase = None
        self.last_fwd = None
        self.last_nadir = None
        self.last_map = None

        self.in_handoff = False
        self.handoff_time = None
        self.done = False
        self.transit_skip = 0
        self.counts = {"climb": 0, "cruise": 0, "descent": 0, "pursuit": 0}

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.create_subscription(String, "/mission/state", self._on_mission, 10)
        self.create_subscription(String, "/guidance/state", self._on_guidance, 10)
        self.create_subscription(String, "/vps/status", self._on_vps_status, 10)
        self.create_subscription(Float32, "/detector/latency_ms", self._on_yolo_lat, 10)
        self.create_subscription(Float32MultiArray, "/vps/metrics", self._on_metrics, 10)
        self.create_subscription(VehicleOdometry, "/fmu/out/vehicle_odometry", self._on_odom, sensor_qos)
        self.create_subscription(Odometry, "/localizer/target_odom", self._on_ekf, 10)
        self.create_subscription(PoseStamped, "/target/ground_truth/pose", self._on_gt, 10)
        self.create_subscription(Image, "/chase_camera/image_raw", self._on_chase, sensor_qos)
        self.create_subscription(Image, "/tracker/debug_image", self._on_fwd, sensor_qos)
        self.create_subscription(Image, "/vps/debug_image", self._on_vps, sensor_qos)

    def _on_mission(self, msg: String) -> None:
        self.mission_state = msg.data
        if self.mission_state == "HANDOFF" and not self.in_handoff:
            self.in_handoff = True
            self.handoff_time = time.monotonic()
            self.drone_trail.clear()
            self.ekf_trail.clear()
            self.gt_trail.clear()
            self.range_hist.clear()
            self.get_logger().info(f"HANDOFF detected — recording {self.post_handoff_s:.0f}s of pursuit...")

    def _on_guidance(self, msg: String) -> None:
        self.guidance_state = msg.data

    def _on_vps_status(self, msg: String) -> None:
        self.vps_mode = msg.data

    def _on_yolo_lat(self, msg: Float32) -> None:
        self.yolo_lat = float(msg.data)

    def _on_metrics(self, msg: Float32MultiArray) -> None:
        if len(msg.data) >= 5:
            self.vps_err_m = float(msg.data[0])
            self.vps_corr = float(msg.data[1])

    def _on_odom(self, msg: VehicleOdometry) -> None:
        ex = float(msg.position[1])
        ey = float(msg.position[0])
        ez = -float(msg.position[2]) + SPAWN_Z
        self.drone_alt = max(0.0, -float(msg.position[2]))
        self.drone_enu = (ex, ey, ez)
        self.roll_deg, self.pitch_deg, self.yaw_ned_deg = quat_ned_to_euler_deg(msg.q)
        self.drone_yaw_enu = math.radians(90.0 - self.yaw_ned_deg)
        if math.isfinite(msg.velocity[0]) and math.isfinite(msg.velocity[1]):
            self.drone_spd = math.hypot(float(msg.velocity[0]), float(msg.velocity[1]))
        if self.in_handoff and (
            not self.drone_trail or math.hypot(ex - self.drone_trail[-1][0], ey - self.drone_trail[-1][1]) > 0.08
        ):
            self.drone_trail.append((ex, ey))

    def _on_ekf(self, msg: Odometry) -> None:
        tx = float(msg.pose.pose.position.x)
        ty = float(msg.pose.pose.position.y)
        self.ekf_pos = (tx, ty)
        self.ekf_cov = (float(msg.pose.covariance[0]), float(msg.pose.covariance[7]))
        if self.drone_enu is not None:
            self.target_range = math.hypot(tx - self.drone_enu[0], ty - self.drone_enu[1])
        if self.in_handoff and (
            not self.ekf_trail or math.hypot(tx - self.ekf_trail[-1][0], ty - self.ekf_trail[-1][1]) > 0.08
        ):
            self.ekf_trail.append((tx, ty))

    def _on_gt(self, msg: PoseStamped) -> None:
        gx = float(msg.pose.position.x) - self.origin_e
        gy = float(msg.pose.position.y) - self.origin_n
        self.gt_pos = (gx, gy)
        if self.in_handoff and (
            not self.gt_trail or math.hypot(gx - self.gt_trail[-1][0], gy - self.gt_trail[-1][1]) > 0.08
        ):
            self.gt_trail.append((gx, gy))

    def _on_chase(self, msg: Image) -> None:
        self.last_chase = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

    def _on_fwd(self, msg: Image) -> None:
        self.last_fwd = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        if self.in_handoff and not self.done:
            now = time.monotonic()
            if (now - self.last_fwd_emit) < (1.0 / max(1.0, self.fps)):
                return
            self.last_fwd_emit = now

            if (
                self.auto_dive_after_s > 0.0
                and not self.dive_sent
                and self.handoff_time is not None
                and (now - self.handoff_time) >= self.auto_dive_after_s
                and self.guidance_state in ("PURSUE", "TRACK")
            ):
                dive_msg = Bool()
                dive_msg.data = True
                self.dive_pub.publish(dive_msg)
                self.dive_sent = True
                print("Auto-triggering TERMINAL INTERCEPT DIVE!", flush=True)

            if self.guidance_state == "IMPACT" and self.impact_time is None:
                self.impact_time = now
                print("IMPACT detected! Holding post-impact frames...", flush=True)

            if self.guidance_state == "IMPACT":
                badge, bg = "IMPACT! (INTERCEPT)", (20, 20, 230)
            elif self.guidance_state == "DIVE":
                badge, bg = "1x TERMINAL DIVE", (30, 30, 210)
            else:
                badge, bg = "1x CSRT PURSUIT", (30, 145, 220)

            self.alt_hist.append(self.drone_alt)
            self.spd_hist.append(self.drone_spd)
            self.err_hist.append(max(0.0, self.vps_err_m))
            if self.target_range is not None:
                self.range_hist.append(self.target_range)
            self._emit(badge, bg)
            self.counts["pursuit"] += 1

            if self.impact_time is not None and (now - self.impact_time) >= self.post_impact_s:
                self.done = True
            elif self.handoff_time and (now - self.handoff_time) >= self.post_handoff_s:
                self.done = True

    def _on_vps(self, msg: Image) -> None:
        img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        self.last_nadir = img[:, :PANEL_W]
        self.last_map = img[:, PANEL_W:]
        if self.in_handoff or self.done or self.drone_alt <= 0.5:
            return
        if self.mission_state == "GPS_DENIED_TRANSIT":
            self.vps_mode = "SAT-NCC" if self.drone_alt >= 65.0 else "OPTFLOW"
            self.transit_skip += 1
            if self.transit_skip % 4 != 0:
                return
            badge, bg, key = "4x CRUISE (6.11 km ROAD)", (20, 120, 235), "cruise"
        elif self.mission_state == "TERMINAL_DESCENT":
            self.vps_mode = "SAT-NCC" if self.drone_alt >= 65.0 else "OPTFLOW"
            badge, bg, key = "1x DESCENT -> TARGET", (35, 165, 65), "descent"
        else:
            self.vps_mode = "ANCHOR" if self.drone_alt < 65.0 else "SAT-NCC"
            badge, bg, key = "1x CLIMB (NO GPS)", (180, 120, 30), "climb"
        self.alt_hist.append(self.drone_alt)
        self.spd_hist.append(self.drone_spd)
        self.err_hist.append(max(0.0, self.vps_err_m))
        self.corr_hist.append(max(0.0, min(1.0, self.vps_corr)))
        self._emit(badge, bg)
        self.counts[key] += 1

    def _emit(self, phase_badge: str, badge_bg: tuple[int, int, int]) -> None:
        if self.last_chase is not None:
            t_chase = cv2.resize(self.last_chase, (TILE_W, TILE_H))
            stamp_header(t_chase, "3D CHASE CAM (OSM BUILDINGS + TREES)", phase_badge, badge_bg)
        else:
            t_chase = make_placeholder("3D CHASE CAM", "Waiting for /chase_camera...")

        if self.last_fwd is not None:
            fwd_hud = draw_camera_hud(
                self.last_fwd,
                self.guidance_state if self.in_handoff else "STANDBY",
                "GPS-DENIED -> PN" if self.in_handoff else "VPS TRANSIT",
                self.drone_alt,
                self.yolo_lat,
            )
            t_fwd = cv2.resize(fwd_hud, (TILE_W, TILE_H))
            stamp_header(t_fwd, "105 DEG FPV (YOLO INT8 + CSRT + RE-ID)")
        else:
            t_fwd = make_placeholder("FORWARD YOLO + SORT", "Waiting for /tracker/debug_image...")

        if self.last_nadir is not None:
            t_nadir = cv2.resize(self.last_nadir, (TILE_W, TILE_H))
            stamp_header(t_nadir, "NADIR VPS (NORTH-UP + NCC HEATMAP + FLOW)")
        else:
            t_nadir = make_placeholder("NADIR VPS", "Waiting for /down_camera...")

        if self.last_map is not None:
            t_map = cv2.resize(self.last_map, (TILE_W, TILE_H))
            stamp_header(t_map, "6.11 KM OSRM ROUTE (NO GPS)")
        else:
            t_map = make_placeholder("6.11 KM SATELLITE MAP", "Loading route map...")

        radar_raw = draw_radar_panel(
            self.drone_enu, self.drone_yaw_enu, self.ekf_pos, self.ekf_cov, self.gt_pos,
            self.drone_trail, self.ekf_trail, self.gt_trail,
        )
        t_radar = cv2.resize(radar_raw, (TILE_W, TILE_H))
        stamp_header(t_radar, "TACTICAL EKF RADAR")

        t_avio = draw_avionics_panel(
            self.roll_deg, self.pitch_deg, self.yaw_ned_deg,
            self.drone_alt, self.drone_spd, self.vps_err_m, self.vps_corr,
            self.vps_mode, self.mission_state, self.guidance_state,
            self.yolo_lat, self.target_range,
            self.err_hist, self.alt_hist, self.spd_hist,
            self.corr_hist, self.range_hist, self.in_handoff,
        )

        frame = np.vstack([
            np.hstack([t_chase, t_fwd, t_nadir]),
            np.hstack([t_map, t_radar, t_avio]),
        ])
        if self.ffmpeg.stdin and not self.ffmpeg.stdin.closed:
            try:
                self.ffmpeg.stdin.write(frame.tobytes())
            except BrokenPipeError:
                self.done = True

    def close(self) -> int:
        if self.ffmpeg.stdin and not self.ffmpeg.stdin.closed:
            self.ffmpeg.stdin.close()
        self.ffmpeg.wait()
        total = sum(self.counts.values())
        print(f"Frames written: {total} | {self.counts}", flush=True)
        return total


def main() -> int:
    parser = argparse.ArgumentParser(description="Zero-rosbag live 3x2 1080p Mission Control recorder.")
    parser.add_argument("out_mp4", help="Output H.264 MP4 path")
    parser.add_argument("--gif", default=None, help="Optional output GIF path")
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--post-handoff-s", type=float, default=38.0)
    parser.add_argument("--origin-e", type=float, default=0.0)
    parser.add_argument("--origin-n", type=float, default=0.0)
    parser.add_argument("--auto-dive-after-s", type=float, default=18.0)
    parser.add_argument("--post-impact-s", type=float, default=3.0)
    args = parser.parse_args()

    rclpy.init()
    node = MissionControlRecorder(
        args.out_mp4, fps=args.fps, post_handoff_s=args.post_handoff_s,
        origin_e=args.origin_e, origin_n=args.origin_n,
        auto_dive_after_s=args.auto_dive_after_s, post_impact_s=args.post_impact_s,
    )

    def _sigint(_sig, _frame):
        node.done = True

    signal.signal(signal.SIGINT, _sigint)
    signal.signal(signal.SIGTERM, _sigint)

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
        Path(args.gif).parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([
            "ffmpeg", "-y", "-i", args.out_mp4,
            "-vf", "fps=8,scale=960:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=64[p];[s1][p]paletteuse=dither=bayer",
            args.gif,
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        print(f"Wrote GIF -> {args.gif}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
