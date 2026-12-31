#!/usr/bin/env python3
"""AEGIS Unified Web GCS & Verification Dashboard Server.

Zero-dependency Python stdlib HTTP/SSE/MJPEG server bridging live ROS 2 topics
(all modes v2.1-v6.0) + qualification CSV/JSON reports + mission launcher.

Usage:
    python3 tools/gcs_server.py --demo            # instant preview, no Gazebo needed
    python3 tools/gcs_server.py --port 8080       # live ROS 2 DDS bridge
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import http.server
import json
import math
import mimetypes
import os
import pathlib
import queue
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

# Ensure tools/ directory is importable regardless of cwd
REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
UI_DIR = TOOLS_DIR / "gcs_ui"
DOCS_MEDIA_DIR = REPO_ROOT / "docs" / "media"
DOCS_RESULTS_DIR = REPO_ROOT / "docs" / "results"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import tactical_hud  # noqa: E402

FEED_TOPICS: Dict[str, str] = {
    "tracker": "/tracker/debug_image",
    "noe": "/noe/debug_image",
    "vps": "/vps/debug_image",
    "depth": "/valley/debug_depth",
    "vmap": "/valley/debug_map",
    "chase": "/chase_camera/image_raw",
    "fpv": "/camera/image_raw",
    "uav1": "/uav1/tracker/debug_image",
    "uav2": "/uav2/tracker/debug_image",
}

FEED_PRIORITY = ["vmap", "depth", "noe", "tracker", "vps", "uav1", "uav2", "chase", "fpv"]

MISSION_COMMANDS: Dict[str, str] = {
    "v7_valley": "ros2 launch pursuit_bringup valley_mission.launch.py depth_source:=rgbd",
    "v7_valley_mono": "ros2 launch pursuit_bringup valley_mission.launch.py depth_source:=mono_openvino",
    "v2_kehra": "ros2 launch pursuit_bringup mission_kehra.launch.py",
    "v3_cuav": "ros2 launch pursuit_bringup cuav_intercept.launch.py",
    "v4_swarm": "ros2 launch pursuit_bringup cuav_swarm.launch.py",
    "v5_noe": "ros2 launch pursuit_bringup noe_strike.launch.py",
    "v6_ew": "python3 tools/run_ew_spoof_demo.py",
}

ALLOWED_MEDIA_EXTS = {".gif", ".png", ".jpg", ".jpeg", ".mp4"}

SIM_KILL_TOKENS = [
    "gz sim",
    "px4_sitl",
    "/px4 -",
    "MicroXRCEAgent",
    "parameter_bridge",
    "noe_pilot_node",
    "cuav_interceptor_node",
    "swarm_coordinator_node",
    "vps_node",
    "ew_spoof_node",
    "mission_node",
    "yolo_detector",
    "sort_tracker",
]


def _quat_to_euler_deg(qx: float, qy: float, qz: float, qw: float) -> Tuple[float, float, float]:
    """Convert quaternion (x,y,z,w) to roll, pitch, yaw in degrees."""
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = math.degrees(math.atan2(sinr_cosp, cosr_cosp))

    sinp = 2.0 * (qw * qy - qz * qx)
    sinp = max(-1.0, min(1.0, sinp))
    pitch = math.degrees(math.asin(sinp))

    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = math.degrees(math.atan2(siny_cosp, cosy_cosp))
    return roll, pitch, yaw


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        f = float(v)
        return default if math.isnan(f) or math.isinf(f) else f
    except (TypeError, ValueError):
        return default


def _now_iso() -> str:
    return dt.datetime.now().strftime("%H:%M:%S")


class TelemetryStore:
    """Thread-safe shared state for live ROS 2 telemetry, demo generator, and video frames."""

    def __init__(self, demo_enabled: bool = False) -> None:
        self.lock = threading.Lock()
        self.demo_enabled = demo_enabled
        self.ros_available = False
        self.ros_connected = False
        self.last_ros_msg_ts = 0.0
        self.mode_override: Optional[str] = None

        self.start_ts = time.time()
        self.topic_ts: Dict[str, float] = {}
        self.feeds: Dict[str, Tuple[np.ndarray, float]] = {}
        self.feed_fps: Dict[str, float] = {}

        self.own_pos: Optional[List[float]] = None     # [x, y, z] ENU meters
        self.own_vel: List[float] = [0.0, 0.0, 0.0]
        self.own_euler: List[float] = [0.0, 0.0, 0.0]  # [roll, pitch, yaw] deg
        self.peer_pos: Optional[List[float]] = None
        self.target_pos: Optional[List[float]] = None
        self.target2_pos: Optional[List[float]] = None
        self.ekf_pos: Optional[List[float]] = None
        self.ekf_std: float = 0.0
        self.vps_pos: Optional[List[float]] = None
        self.gnss_pos: Optional[List[float]] = None

        self.state_text: Dict[str, str] = {}
        self.ew_status: str = "NOMINAL"
        self.spoof_detected: bool = False
        self.comms_cut: bool = False
        self.nav_source: str = "GNSS"
        self.locked: bool = False

        self.own_trail: Deque[List[float]] = collections.deque(maxlen=300)
        self.peer_trail: Deque[List[float]] = collections.deque(maxlen=300)
        self.target_trail: Deque[List[float]] = collections.deque(maxlen=300)
        self.gnss_trail: Deque[List[float]] = collections.deque(maxlen=300)
        self.history: Deque[Dict[str, float]] = collections.deque(maxlen=120)
        self.events: Deque[Dict[str, str]] = collections.deque(maxlen=80)

        self.mission_runner: Dict[str, Any] = {
            "active_mode": "demo" if demo_enabled else None,
            "pid": None,
            "status": "DEMO RUNNING" if demo_enabled else "IDLE",
        }
        self.qual_job: Dict[str, Any] = {
            "running": False,
            "progress": 0,
            "message": "Ready",
            "last_run": None,
            "unit_tests_summary": None,
        }

        self.add_event("INFO", "AEGIS Web GCS initialized" + (" (demo mode)" if demo_enabled else ""))

    def add_event(self, level: str, message: str) -> None:
        with self.lock:
            self.events.appendleft({
                "time": _now_iso(),
                "level": level.upper(),
                "msg": str(message)[:200],
            })

    def update_feed(self, key: str, bgr_img: np.ndarray) -> None:
        now = time.time()
        with self.lock:
            prev = self.feeds.get(key)
            if prev is not None:
                dt_s = max(1e-3, now - prev[1])
                inst_fps = min(120.0, 1.0 / dt_s)
                old_fps = self.feed_fps.get(key, inst_fps)
                self.feed_fps[key] = 0.85 * old_fps + 0.15 * inst_fps
            else:
                self.feed_fps[key] = 15.0
            self.feeds[key] = (bgr_img, now)
            self.topic_ts[f"feed:{key}"] = now
            self.last_ros_msg_ts = max(self.last_ros_msg_ts, now)

    def _detect_mode_locked(self, now: float) -> str:
        fresh = lambda k: (now - self.topic_ts.get(k, 0.0)) < 3.0
        if fresh("valley_state") or fresh("feed:vmap") or fresh("feed:depth"):
            return "v7.0-VALLEY"
        if fresh("noe_state") or fresh("feed:noe"):
            return "v5.0-NOE"
        if fresh("swarm_status") or fresh("feed:uav1") or fresh("feed:uav2"):
            return "v4.0-SWARM"
        if fresh("ew_status") or fresh("gnss_pose"):
            return "v6.0-EW"
        if fresh("vps_status") or fresh("feed:vps") or fresh("mission_state"):
            return "v2.1-KEHRA"
        if fresh("guidance_state") or fresh("air_ekf"):
            return "v3.0-CUAV"
        if self.demo_enabled:
            return "DEMO"
        return "STANDBY"

    def _pick_state_locked(self, mode: str) -> str:
        if mode == "v7.0-VALLEY":
            return self.state_text.get("valley", "VALLEY_3D_PLAN")
        if mode == "v5.0-NOE":
            return self.state_text.get("noe", "ACTIVE")
        if mode == "v4.0-SWARM":
            return self.state_text.get("swarm", "SWARM_ACTIVE")
        if mode == "v6.0-EW":
            return self.ew_status
        if mode == "v2.1-KEHRA":
            return self.state_text.get("mission", self.state_text.get("vps", "CRUISE"))
        if mode == "v3.0-CUAV":
            return self.state_text.get("guidance", "INTERCEPT")
        if mode == "DEMO":
            return self.state_text.get("demo", "EVADE_LEFT")
        return "STANDBY"

    def snapshot(self, compact: bool = False) -> Dict[str, Any]:
        now = time.time()
        with self.lock:
            ros_active = (now - self.last_ros_msg_ts) < 3.0 and not self.demo_enabled
            mode = self._detect_mode_locked(now)
            state = self._pick_state_locked(mode)

            speed = math.sqrt(sum(v * v for v in self.own_vel))
            alt = self.own_pos[2] if self.own_pos else 0.0
            rng = None
            if self.own_pos and self.target_pos:
                rng = math.sqrt(sum((self.own_pos[i] - self.target_pos[i]) ** 2 for i in range(3)))

            active_feeds = {}
            for k in FEED_PRIORITY:
                item = self.feeds.get(k)
                age = (now - item[1]) if item else 999.0
                active_feeds[k] = {
                    "active": age < 3.0,
                    "age_s": round(age, 2) if age < 99.0 else None,
                    "fps": round(self.feed_fps.get(k, 0.0), 1) if age < 3.0 else 0.0,
                }
            if self.demo_enabled:
                active_feeds["fpv"] = {"active": True, "age_s": 0.0, "fps": 20.0}

            data = {
                "ts": round(now, 3),
                "mode": mode,
                "state": state,
                "demo_enabled": self.demo_enabled,
                "ros_available": self.ros_available,
                "ros_connected": ros_active or self.ros_connected,
                "own": {
                    "pos": [round(x, 2) for x in self.own_pos] if self.own_pos else None,
                    "vel": [round(x, 2) for x in self.own_vel],
                    "speed_mps": round(speed, 2),
                    "alt_m": round(max(0.0, alt), 2),
                    "roll_deg": round(self.own_euler[0], 1),
                    "pitch_deg": round(self.own_euler[1], 1),
                    "yaw_deg": round(self.own_euler[2] % 360.0, 1),
                },
                "peer_pos": [round(x, 2) for x in self.peer_pos] if self.peer_pos else None,
                "target_pos": [round(x, 2) for x in self.target_pos] if self.target_pos else None,
                "target2_pos": [round(x, 2) for x in self.target2_pos] if self.target2_pos else None,
                "ekf_pos": [round(x, 2) for x in self.ekf_pos] if self.ekf_pos else None,
                "ekf_std_m": round(self.ekf_std, 2),
                "vps_pos": [round(x, 2) for x in self.vps_pos] if self.vps_pos else None,
                "gnss_pos": [round(x, 2) for x in self.gnss_pos] if self.gnss_pos else None,
                "range_m": round(rng, 2) if rng is not None else None,
                "nav_source": self.nav_source,
                "ew_status": self.ew_status,
                "spoof_detected": self.spoof_detected,
                "comms_cut": self.comms_cut,
                "locked": self.locked,
                "feeds": active_feeds,
                "mission_runner": dict(self.mission_runner),
                "qual_job": dict(self.qual_job),
                "events": list(self.events)[:20 if compact else 80],
            }
            if not compact:
                data["trails"] = {
                    "own": list(self.own_trail),
                    "peer": list(self.peer_trail),
                    "target": list(self.target_trail),
                    "gnss": list(self.gnss_trail),
                }
                data["history"] = list(self.history)
            else:
                # Include compact trails every SSE tick so radar stays super smooth
                data["trails"] = {
                    "own": list(self.own_trail)[-120:],
                    "peer": list(self.peer_trail)[-120:],
                    "target": list(self.target_trail)[-120:],
                    "gnss": list(self.gnss_trail)[-120:],
                }
            return data

    def get_frame(self, feed: str, apply_hud: bool = True) -> np.ndarray:
        now = time.time()
        with self.lock:
            chosen = feed
            if feed == "auto":
                chosen = "fpv" if self.demo_enabled else ""
                for k in FEED_PRIORITY:
                    item = self.feeds.get(k)
                    if item and (now - item[1]) < 3.0:
                        chosen = k
                        break
            item = self.feeds.get(chosen)
            frame = item[0].copy() if (item and (now - item[1]) < 5.0) else None
            fps = self.feed_fps.get(chosen, 0.0)
            mode = self._detect_mode_locked(now)
            state = self._pick_state_locked(mode)
            speed = math.sqrt(sum(v * v for v in self.own_vel))
            alt = self.own_pos[2] if self.own_pos else 0.0
            roll, pitch, yaw = self.own_euler
            rng = None
            if self.own_pos and self.target_pos:
                rng = math.sqrt(sum((self.own_pos[i] - self.target_pos[i]) ** 2 for i in range(3)))
            tel = {
                "mode": mode,
                "state": state,
                "nav_source": self.nav_source,
                "feed_label": (chosen or "STANDBY").upper(),
                "ew_status": self.ew_status,
                "speed_mps": speed,
                "alt_m": max(0.0, alt),
                "roll_deg": roll,
                "pitch_deg": pitch,
                "yaw_deg": yaw % 360.0,
                "range_m": rng,
                "fps": 20.0 if (self.demo_enabled and frame is None) else fps,
                "spoof_detected": self.spoof_detected,
                "comms_cut": self.comms_cut,
                "locked": self.locked,
            }
            demo_on = self.demo_enabled

        if frame is None:
            if demo_on:
                frame = tactical_hud.render_demo_camera_frame(now - self.start_ts, tel, 960, 540)
            else:
                label = (feed or "AUTO").upper()
                return tactical_hud.render_standby_frame(
                    960, 540, f"{label} FEED STANDBY", "No live camera frames received — launch a mission or enable Demo Mode"
                )
        elif frame.shape[1] > 960:
            scale = 960.0 / frame.shape[1]
            frame = cv2.resize(frame, (960, int(frame.shape[0] * scale)), interpolation=cv2.INTER_LINEAR)

        if apply_hud:
            return tactical_hud.render_clean_hud(frame, tel)
        return frame


class DemoGenerator(threading.Thread):
    """Generates smooth 20 Hz synthetic telemetry when --demo is enabled."""

    def __init__(self, store: TelemetryStore) -> None:
        super().__init__(daemon=True)
        self.store = store
        self.stop_event = threading.Event()

    def run(self) -> None:
        t0 = time.time()
        last_event = 0.0
        while not self.stop_event.is_set():
            if not self.store.demo_enabled:
                time.sleep(0.2)
                continue
            t = time.time() - t0
            # Figure-8 style ownship patrol
            ox = 42.0 * math.sin(t * 0.22)
            oy = 26.0 * math.sin(t * 0.44)
            oz = 11.5 + 2.2 * math.sin(t * 0.5)
            vx = 42.0 * 0.22 * math.cos(t * 0.22)
            vy = 26.0 * 0.44 * math.cos(t * 0.44)
            vz = 2.2 * 0.5 * math.cos(t * 0.5)
            yaw = math.degrees(math.atan2(vy, vx))
            roll = 16.0 * math.sin(t * 0.44)
            pitch = -6.0 + 3.0 * math.cos(t * 0.5)

            tx = ox + 28.0 * math.cos(t * 0.18 + 0.6)
            ty = oy + 18.0 * math.sin(t * 0.30)
            tz = 10.0 + 1.5 * math.sin(t * 0.4)

            phase = t % 30.0
            spoof = 16.0 <= phase < 22.0
            cut = 22.0 <= phase < 26.0
            gx = ox + ((phase - 16.0) * 4.5 if spoof else 0.4 * math.sin(t * 3.1))
            gy = oy + ((phase - 16.0) * 2.1 if spoof else 0.4 * math.cos(t * 2.7))

            with self.store.lock:
                self.store.own_pos = [ox, oy, oz]
                self.store.own_vel = [vx, vy, vz]
                self.store.own_euler = [roll, pitch, yaw]
                self.store.peer_pos = [ox - 12.0, oy - 9.0, oz + 2.0]
                self.store.target_pos = [tx, ty, tz]
                self.store.ekf_pos = [tx + 0.9 * math.sin(t * 1.3), ty + 0.9 * math.cos(t * 1.1), tz]
                self.store.ekf_std = 2.8 if not spoof else 4.2
                self.store.vps_pos = [ox, oy, oz]
                self.store.gnss_pos = [gx, gy, oz]
                self.store.spoof_detected = spoof
                self.store.comms_cut = cut
                self.store.nav_source = "VISUAL-VPS" if (spoof or cut) else "GNSS+VPS"
                self.store.ew_status = "SPOOF_LATCHED" if spoof else ("COMMS_CUT" if cut else "NOMINAL")
                self.store.locked = True
                self.store.state_text["demo"] = "EW_FAILOVER" if spoof else ("TERM_AUTON" if cut else "NOE_PURSUIT")

                self.store.own_trail.append([round(ox, 2), round(oy, 2)])
                self.store.peer_trail.append([round(ox - 12.0, 2), round(oy - 9.0, 2)])
                self.store.target_trail.append([round(tx, 2), round(ty, 2)])
                self.store.gnss_trail.append([round(gx, 2), round(gy, 2)])
                self.store.history.append({
                    "t": round(t, 1),
                    "spd": round(math.sqrt(vx * vx + vy * vy + vz * vz), 2),
                    "alt": round(oz, 2),
                    "err": round(abs(gx - ox) + abs(gy - oy), 2),
                })

            if spoof and (t - last_event) > 8.0:
                self.store.add_event("ALERT", "DEMO: GNSS meaconing drift detected -> latched VISUAL-VPS")
                last_event = t
            elif cut and (t - last_event) > 6.0:
                self.store.add_event("WARN", "DEMO: Datalink timeout -> autonomous terminal hold")
                last_event = t

            time.sleep(0.05)


class RosBridge:
    """Optional background rclpy subscriber spinning in a daemon thread."""

    def __init__(self, store: TelemetryStore) -> None:
        self.store = store
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

    def start(self) -> bool:
        try:
            import rclpy
            from rclpy.node import Node
            from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
            from std_msgs.msg import String, Bool
            from geometry_msgs.msg import PoseStamped
            from nav_msgs.msg import Odometry
            from sensor_msgs.msg import Image
            from cv_bridge import CvBridge
        except ImportError:
            self.store.add_event("WARN", "ROS 2 Python modules not found; running without live DDS")
            return False

        try:
            from px4_msgs.msg import VehicleOdometry
            has_px4 = True
        except ImportError:
            VehicleOdometry = None
            has_px4 = False

        self.store.ros_available = True

        def _spin() -> None:
            try:
                rclpy.init(args=None)
            except Exception:
                pass
            node = Node("aegis_gcs_bridge")
            bridge = CvBridge()
            sensor_qos = QoSProfile(
                reliability=ReliabilityPolicy.BEST_EFFORT,
                durability=DurabilityPolicy.VOLATILE,
                history=HistoryPolicy.KEEP_LAST,
                depth=5,
            )

            def touch(key: str) -> None:
                now = time.time()
                with self.store.lock:
                    self.store.topic_ts[key] = now
                    self.store.last_ros_msg_ts = now
                    self.store.ros_connected = True

            def make_img_cb(feed_key: str):
                def _cb(msg: Image) -> None:
                    try:
                        img = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
                        self.store.update_feed(feed_key, img)
                    except Exception:
                        pass
                return _cb

            for fk, topic in FEED_TOPICS.items():
                node.create_subscription(Image, topic, make_img_cb(fk), sensor_qos)

            def make_state_cb(name: str, topic_key: str):
                def _cb(msg: String) -> None:
                    val = str(msg.data).strip()
                    with self.store.lock:
                        self.store.state_text[name] = val
                        if name == "ew":
                            self.store.ew_status = val
                            if "VPS" in val.upper() or "SPOOF=1" in val.upper():
                                self.store.nav_source = "VISUAL-VPS"
                            if "comms_cut=1" in val.lower() or "COMMS_CUT" in val.upper():
                                self.store.comms_cut = True
                            else:
                                self.store.comms_cut = False
                        elif name == "noe" and val:
                            self.store.nav_source = "OPTICAL-FLOW"
                        elif name == "vps" and "LOCK" in val.upper():
                            self.store.nav_source = "SAT-VPS"
                        if any(k in val.upper() for k in ("LOCK", "INTERCEPT", "PURSUIT", "IMPACT", "SPLASH")):
                            self.store.locked = True
                    touch(topic_key)
                return _cb

            node.create_subscription(String, "/valley/state", make_state_cb("valley", "valley_state"), 10)
            node.create_subscription(String, "/mission/state", make_state_cb("mission", "mission_state"), 10)
            node.create_subscription(String, "/guidance/state", make_state_cb("guidance", "guidance_state"), 10)
            node.create_subscription(String, "/noe/state", make_state_cb("noe", "noe_state"), 10)
            node.create_subscription(String, "/swarm/status", make_state_cb("swarm", "swarm_status"), 10)
            node.create_subscription(String, "/vps/status", make_state_cb("vps", "vps_status"), 10)
            node.create_subscription(String, "/ew/integrity_status", make_state_cb("ew", "ew_status"), 10)

            def _on_spoof(msg: Bool) -> None:
                prev = self.store.spoof_detected
                with self.store.lock:
                    self.store.spoof_detected = bool(msg.data)
                if msg.data and not prev:
                    self.store.add_event("ALERT", "ROS: /ew/spoof_detected = TRUE -> failover latched")
                touch("ew_status")

            node.create_subscription(Bool, "/ew/spoof_detected", _on_spoof, 10)

            def make_pose_cb(kind: str):
                def _cb(msg: PoseStamped) -> None:
                    p = msg.pose.position
                    pt = [float(p.x), float(p.y), float(p.z)]
                    with self.store.lock:
                        if kind == "own":
                            self.store.own_pos = pt
                            self.store.own_trail.append([round(pt[0], 2), round(pt[1], 2)])
                            q = msg.pose.orientation
                            self.store.own_euler = list(_quat_to_euler_deg(q.x, q.y, q.z, q.w))
                        elif kind == "target":
                            self.store.target_pos = pt
                            self.store.target_trail.append([round(pt[0], 2), round(pt[1], 2)])
                        elif kind == "target2":
                            self.store.target2_pos = pt
                        elif kind == "vps":
                            self.store.vps_pos = pt
                        elif kind == "gnss":
                            self.store.gnss_pos = pt
                            self.store.gnss_trail.append([round(pt[0], 2), round(pt[1], 2)])
                        elif kind == "active_nav":
                            if self.store.own_pos is None:
                                self.store.own_pos = pt
                    touch(f"{kind}_pose")
                return _cb

            node.create_subscription(PoseStamped, "/drone/ground_truth/pose", make_pose_cb("own"), 10)
            node.create_subscription(PoseStamped, "/drone/gt_pose", make_pose_cb("own"), 10)
            node.create_subscription(PoseStamped, "/aerial_target/ground_truth/pose", make_pose_cb("target"), 10)
            node.create_subscription(PoseStamped, "/target/gt_pose", make_pose_cb("target"), 10)
            node.create_subscription(PoseStamped, "/shahed_1/pose", make_pose_cb("target"), 10)
            node.create_subscription(PoseStamped, "/shahed_2/pose", make_pose_cb("target2"), 10)
            node.create_subscription(PoseStamped, "/vps/pose", make_pose_cb("vps"), 10)
            node.create_subscription(PoseStamped, "/gnss/pose", make_pose_cb("gnss"), 10)
            node.create_subscription(PoseStamped, "/ew/active_nav_pose", make_pose_cb("active_nav"), 10)

            def _on_air_ekf(msg: Odometry) -> None:
                p = msg.pose.pose.position
                cov = msg.pose.covariance
                std = math.sqrt(max(0.0, float(cov[0]) + float(cov[7]) + float(cov[14])))
                with self.store.lock:
                    self.store.ekf_pos = [float(p.x), float(p.y), float(p.z)]
                    self.store.ekf_std = std
                touch("air_ekf")

            node.create_subscription(Odometry, "/cuav/target_odom", _on_air_ekf, 10)
            node.create_subscription(Odometry, "/air_ekf/odom", _on_air_ekf, 10)

            if has_px4:
                def make_odom_cb(is_peer: bool = False):
                    def _cb(msg) -> None:
                        # Convert PX4 NED -> ENU
                        x, y, z = float(msg.position[1]), float(msg.position[0]), -float(msg.position[2])
                        vx, vy, vz = float(msg.velocity[1]), float(msg.velocity[0]), -float(msg.velocity[2])
                        # PX4 q is [w, x, y, z]
                        r, p, yw = _quat_to_euler_deg(float(msg.q[1]), float(msg.q[2]), float(msg.q[3]), float(msg.q[0]))
                        with self.store.lock:
                            if is_peer:
                                self.store.peer_pos = [x, y, z]
                                self.store.peer_trail.append([round(x, 2), round(y, 2)])
                            else:
                                self.store.own_pos = [x, y, z]
                                self.store.own_vel = [vx, vy, vz]
                                self.store.own_euler = [r, p, yw]
                                self.store.own_trail.append([round(x, 2), round(y, 2)])
                                self.store.history.append({
                                    "t": round(time.time() - self.store.start_ts, 1),
                                    "spd": round(math.sqrt(vx * vx + vy * vy + vz * vz), 2),
                                    "alt": round(max(0.0, z), 2),
                                    "err": 0.0,
                                })
                        touch("uav2_odom" if is_peer else "uav1_odom")
                    return _cb

                node.create_subscription(VehicleOdometry, "/fmu/out/vehicle_odometry", make_odom_cb(False), sensor_qos)
                node.create_subscription(VehicleOdometry, "/uav1/fmu/out/vehicle_odometry", make_odom_cb(False), sensor_qos)
                node.create_subscription(VehicleOdometry, "/uav2/fmu/out/vehicle_odometry", make_odom_cb(True), sensor_qos)

            self.store.add_event("INFO", "ROS 2 DDS bridge online (listening to v2.1-v6.0 topics)")
            while not self._stop.is_set() and rclpy.ok():
                rclpy.spin_once(node, timeout_sec=0.05)

            node.destroy_node()
            try:
                rclpy.shutdown()
            except Exception:
                pass

        self._thread = threading.Thread(target=_spin, daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop.set()


class MissionManager:
    """Safely starts/stops mission processes in their own process group."""

    def __init__(self, store: TelemetryStore) -> None:
        self.store = store
        self.lock = threading.Lock()
        self.proc: Optional[subprocess.Popen] = None

    def start(self, mode: str) -> Tuple[bool, str]:
        if mode == "demo":
            self.stop()
            with self.store.lock:
                self.store.demo_enabled = True
                self.store.mission_runner = {"active_mode": "demo", "pid": None, "status": "DEMO RUNNING"}
            self.store.add_event("INFO", "Switched to interactive DEMO mode")
            return True, "Demo mode enabled"

        if mode not in MISSION_COMMANDS:
            return False, f"Unknown mode: {mode}"

        self.stop()
        cmd = (
            "source /opt/ros/kilted/setup.bash && "
            f"source {REPO_ROOT}/ros2_ws/install/setup.bash && "
            f"{MISSION_COMMANDS[mode]}"
        )
        try:
            proc = subprocess.Popen(
                ["bash", "-lc", cmd],
                cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
        except Exception as exc:
            return False, f"Launch failed: {exc}"

        with self.lock:
            self.proc = proc
        with self.store.lock:
            self.store.demo_enabled = False
            self.store.mission_runner = {"active_mode": mode, "pid": proc.pid, "status": f"RUNNING ({mode})"}
        self.store.add_event("INFO", f"Launched {mode} (pid={proc.pid})")

        def _tail() -> None:
            if not proc.stdout:
                return
            for line in proc.stdout:
                s = line.strip()
                if s and any(k in s for k in ("ERROR", "WARN", "IMPACT", "SPLASH", "SPOOF", "LOCK", "COLLISION")):
                    self.store.add_event("INFO", f"[{mode}] {s[:140]}")
            rc = proc.poll()
            with self.store.lock:
                if self.store.mission_runner.get("pid") == proc.pid:
                    self.store.mission_runner = {"active_mode": None, "pid": None, "status": f"EXITED ({rc})"}
            self.store.add_event("INFO", f"Mission {mode} exited (code={rc})")

        threading.Thread(target=_tail, daemon=True).start()
        return True, f"Launched {mode}"

    def stop(self) -> Tuple[bool, str]:
        with self.lock:
            proc = self.proc
            self.proc = None

        if proc is not None and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass

        # Safe explicit cleanup of any stray sim processes (never self-kills)
        self._cleanup_stray_sim()

        with self.store.lock:
            self.store.demo_enabled = False
            self.store.mission_runner = {"active_mode": None, "pid": None, "status": "STOPPED"}
        self.store.add_event("INFO", "Mission processes stopped & cleaned")
        return True, "Stopped"

    @staticmethod
    def _cleanup_stray_sim() -> None:
        my_pid = os.getpid()
        try:
            out = subprocess.check_output(["ps", "-eo", "pid,args"], text=True, timeout=3.0)
        except Exception:
            return
        for line in out.splitlines()[1:]:
            parts = line.strip().split(None, 1)
            if len(parts) != 2:
                continue
            try:
                pid = int(parts[0])
            except ValueError:
                continue
            args = parts[1]
            if pid == my_pid or "gcs_server.py" in args or "python3 -c" in args:
                continue
            if any(tok in args for tok in SIM_KILL_TOKENS):
                try:
                    os.kill(pid, signal.SIGTERM)
                except OSError:
                    pass


def load_qualification_data() -> Dict[str, Any]:
    """Aggregate qualification_report.json (when present) + all existing docs/results/*.csv files."""
    report_path = DOCS_RESULTS_DIR / "qualification_report.json"
    external_report = None
    if report_path.is_file():
        try:
            external_report = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception:
            external_report = None

    trials: List[Dict[str, Any]] = []
    sources: List[str] = []

    # 1. v3.0 C-UAV Monte Carlo CSV
    cuav_csv = DOCS_RESULTS_DIR / "cuav_monte_carlo.csv"
    if cuav_csv.is_file():
        sources.append(cuav_csv.name)
        with cuav_csv.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                splash = str(row.get("splash", "")).lower() == "true"
                miss = _safe_float(row.get("min_miss_3d_m"))
                trials.append({
                    "mode": "v3.0 C-UAV",
                    "scenario": f"{row.get('scenario', 'Run')} ({row.get('mode', '')})",
                    "metric_label": "Time / Speed",
                    "metric_val": f"{_safe_float(row.get('time_to_splash_s')):.1f}s @ {_safe_float(row.get('target_speed')):.1f}m/s",
                    "error_val": miss,
                    "error_unit": "m",
                    "status": "PASS" if splash else "FAIL",
                    "details": row,
                })

    # 2. v1/v2 PN/IBVS Monte Carlo CSV
    mc_csv = DOCS_RESULTS_DIR / "monte_carlo.csv"
    if mc_csv.is_file():
        sources.append(mc_csv.name)
        with mc_csv.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                ok = str(row.get("success", "")).lower() == "true" and str(row.get("crashed", "")).lower() != "true"
                ekf_err = _safe_float(row.get("mean_ekf_err_m"), -1.0)
                trials.append({
                    "mode": "v1 Pursuit",
                    "scenario": f"{row.get('pattern', 'pat')} ({row.get('mode', '')}, {row.get('delay_ms', 0)}ms)",
                    "metric_label": "Active Lock",
                    "metric_val": f"{_safe_float(row.get('active_pct')):.1f}% @ {_safe_float(row.get('speed_mps')):.1f}m/s",
                    "error_val": ekf_err if ekf_err >= 0 else 0.0,
                    "error_unit": "m",
                    "status": "PASS" if ok else "FAIL",
                    "details": row,
                })

    # 3. Latency sweep CSV
    lat_csv = DOCS_RESULTS_DIR / "latency_sweep.csv"
    if lat_csv.is_file():
        sources.append(lat_csv.name)
        with lat_csv.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                ok = str(row.get("success", "")).lower() == "true" and str(row.get("crashed", "")).lower() != "true"
                trials.append({
                    "mode": "Latency Sweep",
                    "scenario": f"{row.get('mode', '')} +{row.get('delay_ms', 0)}ms ({row.get('pattern', '')})",
                    "metric_label": "Active Lock",
                    "metric_val": f"{_safe_float(row.get('active_pct')):.1f}%",
                    "error_val": _safe_float(row.get("mean_ekf_err_m")),
                    "error_unit": "m",
                    "status": "PASS" if ok else "FAIL",
                    "details": row,
                })

    # 4. v6.0 EW Spoof A/B CSV (summarize into condition rows)
    ew_csv = DOCS_RESULTS_DIR / "ew_spoof_ab.csv"
    if ew_csv.is_file():
        sources.append(ew_csv.name)
        with ew_csv.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        if rows:
            max_ung = max(_safe_float(r.get("ung_err_m")) for r in rows)
            max_pro = max(_safe_float(r.get("pro_err_m")) for r in rows)
            detect_row = next((r for r in rows if int(_safe_float(r.get("spoof"))) == 1), None)
            det_t = _safe_float(detect_row.get("t_s")) - 6.0 if detect_row else -1.0
            trials.append({
                "mode": "v6.0 EW Spoof",
                "scenario": "+4.0 m/s Meaconing Ramp (Protected)",
                "metric_label": "Detect Latency",
                "metric_val": f"{det_t:.2f}s" if det_t >= 0 else "N/A",
                "error_val": round(max_pro, 2),
                "error_unit": "m",
                "status": "PASS" if (0.0 < det_t < 5.0 and max_pro < 6.0) else "FAIL",
                "details": {"max_protected_err_m": round(max_pro, 2), "max_unguarded_err_m": round(max_ung, 2), "samples": len(rows)},
            })
            trials.append({
                "mode": "v6.0 EW Spoof",
                "scenario": "+4.0 m/s Meaconing Ramp (Unguarded Baseline)",
                "metric_label": "Baseline Drift",
                "metric_val": f"{max_ung:.2f}m max",
                "error_val": round(max_ung, 2),
                "error_unit": "m",
                "status": "FAIL" if max_ung > 20.0 else "PASS",
                "details": {"max_unguarded_err_m": round(max_ung, 2), "samples": len(rows)},
            })

    # Merge any external Milestone-2 suite trials
    has_full = False
    condition_breakdown: List[Dict[str, Any]] = []
    t1_count = 0
    t2_count = 0
    if external_report and isinstance(external_report.get("trials"), list):
        has_full = True
        sources.append(report_path.name)
        ext_trials = external_report["trials"]
        t1_count = sum(1 for t in ext_trials if t.get("tier") == "Tier-1 SIL")
        t2_count = sum(1 for t in ext_trials if t.get("tier") == "Tier-2 PX4+GZ")
        condition_breakdown = external_report.get("condition_breakdown", [])
        # Keep full qualification suite as primary clean dataset
        trials = ext_trials

    # Build per-mode cards
    mode_specs = [
        ("v2.1 Zero-GPS", "SAT-NCC + Real Kehra Orthomap", "v2.1"),
        ("v3.0 C-UAV", "3D AirTargetEKF + PN3D Intercept", "v3.0"),
        ("v4.0 Swarm", "2v2 Hungarian Cooperative Swarm", "v4.0"),
        ("v5.0 NOE", "1x RGB Optical-Flow Avoidance", "v5.0"),
        ("v6.0 EW Spoof", "CUSUM Spoof Guard + VPS Latch", "v6.0"),
    ]
    mode_cards = []
    for label, desc, match in mode_specs:
        mt = [t for t in trials if match in t["mode"]]
        passed = sum(1 for t in mt if t["status"] == "PASS")
        total = len(mt)
        rate = round(100.0 * passed / total, 1) if total > 0 else None
        avg_err = round(sum(t["error_val"] for t in mt) / total, 2) if total > 0 else None
        mode_cards.append({
            "name": label,
            "desc": desc,
            "trials": total,
            "passed": passed,
            "pass_rate": rate,
            "avg_error": avg_err,
            "status": "QUALIFIED" if (total >= 20 and (rate or 0) >= 90.0) else ("BASELINE" if total > 0 else "AWAITING_SWEEP"),
        })

    total_trials = len(trials)
    total_pass = sum(1 for t in trials if t["status"] == "PASS")
    qualified_modes = sum(1 for c in mode_cards if c["status"] == "QUALIFIED")

    return {
        "generated_at": external_report.get("generated_at", _now_iso()) if external_report else _now_iso(),
        "sources": sources,
        "summary": {
            "total_trials": total_trials,
            "passed_trials": total_pass,
            "pass_rate": round(100.0 * total_pass / total_trials, 1) if total_trials > 0 else 0.0,
            "tier1_trials": t1_count,
            "tier2_trials": t2_count,
            "modes_qualified": qualified_modes,
            "modes_total": len(mode_cards),
            "has_full_suite": has_full,
        },
        "mode_cards": mode_cards,
        "condition_breakdown": condition_breakdown,
        "trials": trials,
    }


def start_qualification_job(store: TelemetryStore) -> Tuple[bool, str]:
    with store.lock:
        if store.qual_job.get("running"):
            return False, "Qualification job already running"
        store.qual_job = {
            "running": True,
            "progress": 5,
            "message": "Starting qualification check...",
            "last_run": _now_iso(),
            "unit_tests_summary": None,
        }

    def _run() -> None:
        suite_script = TOOLS_DIR / "qualification_suite.py"
        if suite_script.is_file():
            cmd = f"python3 {suite_script}"
            label = "500-run SIL Qualification Suite"
        else:
            cmd = (
                "source /opt/ros/kilted/setup.bash && "
                f"source {REPO_ROOT}/ros2_ws/install/setup.bash && "
                f"cd {REPO_ROOT}/ros2_ws && "
                "colcon test-result --all --verbose | tail -n 12"
            )
            label = "Unit Test Result Check"

        store.add_event("INFO", f"Started {label}")
        try:
            with store.lock:
                store.qual_job["progress"] = 35
                store.qual_job["message"] = f"Running {label}..."
            proc = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=180)
            out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
            summary_line = [ln.strip() for ln in out.splitlines() if ln.strip()][-1] if out.strip() else f"exit={proc.returncode}"
            with store.lock:
                store.qual_job = {
                    "running": False,
                    "progress": 100,
                    "message": "Complete",
                    "last_run": _now_iso(),
                    "unit_tests_summary": summary_line[:160],
                }
            store.add_event("INFO", f"Qualification check done: {summary_line[:120]}")
        except Exception as exc:
            with self_lock(store):
                store.qual_job = {
                    "running": False,
                    "progress": 100,
                    "message": f"Error: {exc}",
                    "last_run": _now_iso(),
                    "unit_tests_summary": str(exc)[:160],
                }
            store.add_event("WARN", f"Qualification check failed: {exc}")

    threading.Thread(target=_run, daemon=True).start()
    return True, "Started"


def self_lock(store: TelemetryStore):
    return store.lock


class GcsHandler(http.server.BaseHTTPRequestHandler):
    store: TelemetryStore
    mission_mgr: MissionManager

    def log_message(self, fmt: str, *args: Any) -> None:
        return  # keep console clean

    def _send_json(self, payload: Any, status: int = 200) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_file(self, path: pathlib.Path) -> None:
        if not path.is_file():
            self.send_error(404, "Not found")
            return
        mime, _ = mimetypes.guess_type(str(path))
        raw = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mime or "application/octet-stream")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-cache" if path.suffix in (".html", ".js", ".css") else "max-age=60")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path == "/" or path == "/index.html":
            self._send_file(UI_DIR / "index.html")
            return
        if path in ("/style.css", "/app.js"):
            self._send_file(UI_DIR / path.lstrip("/"))
            return

        if path.startswith("/media/"):
            rel = path[len("/media/"):]
            if ".." in rel or "/" in rel or "yolo_verify" in rel:
                self.send_error(403, "Forbidden")
                return
            target = (DOCS_MEDIA_DIR / rel).resolve()
            if not str(target).startswith(str(DOCS_MEDIA_DIR.resolve())) or target.suffix.lower() not in ALLOWED_MEDIA_EXTS:
                self.send_error(404, "Not found")
                return
            self._send_file(target)
            return

        if path == "/api/state":
            self._send_json(self.store.snapshot(compact=False))
            return

        if path == "/api/qualification":
            self._send_json(load_qualification_data())
            return

        if path == "/api/stream":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            try:
                while True:
                    payload = json.dumps(self.store.snapshot(compact=True))
                    self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    time.sleep(0.1)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        if path.startswith("/snapshot/"):
            feed = path[len("/snapshot/"):] or "auto"
            hud = qs.get("hud", ["1"])[0] not in ("0", "false", "False")
            frame = self.store.get_frame(feed, apply_hud=hud)
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
            if not ok:
                self.send_error(500, "Encode failed")
                return
            raw = buf.tobytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)
            return

        if path.startswith("/video/"):
            feed = path[len("/video/"):] or "auto"
            hud = qs.get("hud", ["1"])[0] not in ("0", "false", "False")
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                while True:
                    t0 = time.time()
                    frame = self.store.get_frame(feed, apply_hud=hud)
                    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                    if ok:
                        raw = buf.tobytes()
                        header = (
                            b"--frame\r\nContent-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii")
                        )
                        self.wfile.write(header + raw + b"\r\n")
                        self.wfile.flush()
                    elapsed = time.time() - t0
                    time.sleep(max(0.01, 0.066 - elapsed))  # ~15 FPS
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        self.send_error(404, "Not found")

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0") or "0")
        body_raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(body_raw.decode("utf-8"))
        except Exception:
            body = {}

        if parsed.path == "/api/mission/start":
            mode = str(body.get("mode", "")).strip()
            ok, msg = self.mission_mgr.start(mode)
            self._send_json({"ok": ok, "message": msg}, 200 if ok else 400)
            return

        if parsed.path == "/api/mission/stop":
            ok, msg = self.mission_mgr.stop()
            self._send_json({"ok": ok, "message": msg})
            return

        if parsed.path == "/api/demo":
            enabled = bool(body.get("enabled", not self.store.demo_enabled))
            with self.store.lock:
                self.store.demo_enabled = enabled
                self.store.mission_runner["active_mode"] = "demo" if enabled else None
                self.store.mission_runner["status"] = "DEMO RUNNING" if enabled else "IDLE"
            self.store.add_event("INFO", f"Demo mode {'enabled' if enabled else 'disabled'}")
            self._send_json({"ok": True, "demo_enabled": enabled})
            return

        if parsed.path == "/api/qualification/run":
            ok, msg = start_qualification_job(self.store)
            self._send_json({"ok": ok, "message": msg}, 200 if ok else 409)
            return

        self.send_error(404, "Not found")


class ReusableThreadingServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def main() -> None:
    parser = argparse.ArgumentParser(description="AEGIS Web GCS & Verification Dashboard")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address (default 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8080, help="HTTP port (default 8080)")
    parser.add_argument("--demo", action="store_true", help="Enable synthetic telemetry & video demo mode")
    parser.add_argument("--no-ros", action="store_true", help="Disable ROS 2 DDS bridge")
    args = parser.parse_args()

    store = TelemetryStore(demo_enabled=args.demo)
    demo_gen = DemoGenerator(store)
    demo_gen.start()

    ros_bridge = RosBridge(store)
    if not args.no_ros:
        ros_bridge.start()

    mission_mgr = MissionManager(store)

    GcsHandler.store = store
    GcsHandler.mission_mgr = mission_mgr
    server = ReusableThreadingServer((args.host, args.port), GcsHandler)

    def _shutdown(_sig, _frame) -> None:
        ros_bridge.stop()
        demo_gen.stop_event.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    print(f"[AEGIS GCS] Serving http://{args.host}:{args.port} (demo={args.demo}, ros={not args.no_ros})")
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
