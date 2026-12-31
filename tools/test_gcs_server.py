#!/usr/bin/env python3
"""End-to-end verification suite for tactical_hud.py and gcs_server.py."""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.error
import urllib.request

import cv2
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
sys.path.insert(0, str(TOOLS_DIR))

import tactical_hud  # noqa: E402


def http_get(url: str, timeout: float = 5.0):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.status, resp.headers.get("Content-Type", ""), resp.read()


def test_tactical_hud() -> None:
    print("[1/3] Benchmarking tactical_hud.py ...")
    tel = {
        "mode": "v5.0-NOE",
        "state": "EVADE_LEFT",
        "nav_source": "OPTICAL-FLOW",
        "feed_label": "FPV-NOE",
        "ew_status": "NOMINAL",
        "speed_mps": 12.3,
        "alt_m": 4.8,
        "roll_deg": -14.2,
        "pitch_deg": 6.5,
        "yaw_deg": 42.0,
        "range_m": 38.4,
        "fps": 30.0,
        "locked": True,
        "spoof_detected": False,
        "comms_cut": False,
    }
    base = tactical_hud.render_demo_camera_frame(1.2, tel)
    times = []
    out = None
    for _ in range(30):
        t0 = time.perf_counter()
        out = tactical_hud.render_clean_hud(base, tel)
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    p50 = times[len(times) // 2]
    p95 = times[int(len(times) * 0.95)]
    assert out is not None and out.shape == (540, 960, 3)
    cv2.imwrite("/tmp/gcs_hud_preview.png", out)

    # Also save a spoof-alert variant preview
    tel_spoof = dict(tel, mode="v6.0-EW", state="SPOOF_LATCHED", nav_source="VISUAL-VPS", spoof_detected=True)
    out_spoof = tactical_hud.render_clean_hud(base, tel_spoof)
    cv2.imwrite("/tmp/gcs_hud_spoof_preview.png", out_spoof)

    print(f"      HUD p50={p50:.2f} ms | p95={p95:.2f} ms | saved /tmp/gcs_hud_preview.png")
    assert p50 < 25.0, f"HUD render too slow: {p50:.2f} ms"


def test_demo_server() -> None:
    print("[2/3] Testing gcs_server.py --demo --no-ros on :18080 ...")
    proc = subprocess.Popen(
        [sys.executable, str(TOOLS_DIR / "gcs_server.py"), "--demo", "--no-ros", "--port", "18080"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        base = "http://127.0.0.1:18080"
        # Wait for boot
        for _ in range(25):
            try:
                st, _, _ = http_get(f"{base}/api/state", timeout=2.0)
                if st == 200:
                    break
            except Exception:
                time.sleep(0.15)
        else:
            raise RuntimeError("Server failed to boot on :18080")

        # Static assets
        for p in ("/", "/style.css", "/app.js"):
            st, _, body = http_get(f"{base}{p}")
            assert st == 200 and len(body) > 200, f"Static {p} failed: {st}"

        # Media allowed vs blocked
        st, ct, body = http_get(f"{base}/media/v6_ew_spoof_demo.gif")
        assert st == 200 and "gif" in ct and len(body) > 10000
        try:
            http_get(f"{base}/media/yolo_verify/test.png")
            raise AssertionError("yolo_verify should be blocked!")
        except urllib.error.HTTPError as e:
            assert e.code in (403, 404)

        # Wait briefly for demo trails to fill
        time.sleep(0.4)
        st, _, raw = http_get(f"{base}/api/state")
        data = json.loads(raw)
        assert st == 200 and data["demo_enabled"] is True
        assert len(data["trails"]["own"]) >= 3, "Demo trail not populating"

        # Qualification API
        st, _, raw = http_get(f"{base}/api/qualification")
        qdata = json.loads(raw)
        assert st == 200 and qdata["summary"]["total_trials"] > 0
        print(f"      Qualification API: {qdata['summary']['total_trials']} trials from {qdata['sources']}")

        # Snapshot JPEG with clean HUD
        st, ct, jpg = http_get(f"{base}/snapshot/auto?hud=1")
        assert st == 200 and "jpeg" in ct and len(jpg) > 10000, f"Snapshot invalid: {st} {ct} {len(jpg)}"
        arr = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        assert arr is not None and arr.shape[1] == 960

        # SSE stream >= 3 events in < 1 s
        t0 = time.time()
        events = 0
        with urllib.request.urlopen(f"{base}/api/stream", timeout=3.0) as resp:
            for line in resp:
                if line.startswith(b"data: "):
                    events += 1
                    if events >= 3:
                        break
                if time.time() - t0 > 2.0:
                    break
        assert events >= 3, f"Expected >=3 SSE events, got {events}"
        print(f"      Static + API + Media + JPEG({len(jpg)//1024}KB) + SSE({events} msgs in {time.time()-t0:.2f}s) OK")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_ros_bridge() -> None:
    print("[3/3] Testing live ROS 2 DDS bridge on :18081 ...")
    try:
        import rclpy  # noqa: F401
        from cv_bridge import CvBridge  # noqa: F401
    except ImportError:
        print("      SKIP (ROS 2 Python env not sourced in this shell)")
        return

    server = subprocess.Popen(
        [sys.executable, str(TOOLS_DIR / "gcs_server.py"), "--port", "18081"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        base = "http://127.0.0.1:18081"
        for _ in range(30):
            try:
                st, _, _ = http_get(f"{base}/api/state", timeout=2.0)
                if st == 200:
                    break
            except Exception:
                time.sleep(0.15)
        else:
            raise RuntimeError("ROS GCS server failed to boot on :18081")

        # Publish synthetic ROS 2 topics for 2 seconds
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
        from std_msgs.msg import String
        from geometry_msgs.msg import PoseStamped
        from sensor_msgs.msg import Image
        from cv_bridge import CvBridge

        rclpy.init()
        node = Node("test_gcs_pub")
        br = CvBridge()
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )
        p_noe = node.create_publisher(String, "/noe/state", 10)
        p_ew = node.create_publisher(String, "/ew/integrity_status", 10)
        p_gt = node.create_publisher(PoseStamped, "/drone/gt_pose", 10)
        p_img = node.create_publisher(Image, "/noe/debug_image", qos)

        frame = np.full((360, 640, 3), (40, 60, 40), dtype=np.uint8)
        cv2.circle(frame, (320, 180), 40, (56, 189, 248), 3, cv2.LINE_AA)

        for i in range(12):
            m1 = String(); m1.data = "CRUISE_FAST"; p_noe.publish(m1)
            m2 = String(); m2.data = "NOMINAL"; p_ew.publish(m2)
            ps = PoseStamped()
            ps.pose.position.x = float(i) * 1.5
            ps.pose.position.y = 2.0
            ps.pose.position.z = 5.5
            ps.pose.orientation.w = 1.0
            p_gt.publish(ps)
            p_img.publish(br.cv2_to_imgmsg(frame, encoding="bgr8"))
            rclpy.spin_once(node, timeout_sec=0.02)
            time.sleep(0.1)

        st, _, raw = http_get(f"{base}/api/state")
        data = json.loads(raw)
        assert data["ros_connected"] is True, f"Expected ros_connected=True, got {data['ros_connected']}"
        assert data["mode"] == "v5.0-NOE", f"Expected mode=v5.0-NOE, got {data['mode']}"
        assert data["feeds"]["noe"]["active"] is True, "Expected /noe/debug_image feed active"

        st, ct, jpg = http_get(f"{base}/snapshot/noe?hud=1")
        assert st == 200 and "jpeg" in ct and len(jpg) > 8000
        print(f"      ROS 2 DDS live bridge OK (mode={data['mode']}, state={data['state']}, jpg={len(jpg)//1024}KB)")

        node.destroy_node()
        rclpy.shutdown()
    finally:
        server.terminate()
        try:
            server.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == "__main__":
    test_tactical_hud()
    test_demo_server()
    test_ros_bridge()
    print("\nALL GCS CHECKS PASSED!")
