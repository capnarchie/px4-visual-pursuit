#!/usr/bin/env python3
"""Tier-2 Real PX4 + Gazebo Full-Physics & Live ROS 2 DDS Qualification Matrix.

Runs fast, fail-fast end-to-end tests with guaranteed safe process teardown:
  1. v5.0 NOE Corridor (12.0 m/s)  -> COLLISIONS=0, IMPACT
  2. v5.0 NOE High-Speed (14.5 m/s) -> COLLISIONS=0, IMPACT
  3. v3.0 C-UAV Intercept (pn3d)    -> SPLASH (min_miss_3d < 3.0 m)
  4. v6.0 EW Spoof Live DDS — Ramp (+4.0 m/s)
  5. v6.0 EW Spoof Live DDS — Teleport (+80 m) + Comms-Cut

Writes: docs/results/tier2_gazebo_results.json
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import signal
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_JSON = REPO_ROOT / "docs" / "results" / "tier2_gazebo_results.json"

# Exact obstacle layout matching worlds/noe_corridor.sdf
NOE_OBSTACLES = [
    (24.0, 0.0, 1.8),
    (46.0, -5.5, 2.2),
    (46.0, 9.0, 2.0),
    (68.0, 3.5, 2.2),
    (68.0, -9.5, 2.0),
    (92.0, -2.5, 1.8),
    (92.0, 10.0, 2.2),
    (116.0, 1.0, 2.0),
    (116.0, -10.5, 2.2),
    (116.0, 12.0, 2.2),
]

CLEANUP_TOKENS = [
    "gz sim",
    "px4_sitl",
    "/px4",
    "MicroXRCEAgent",
    "parameter_bridge",
    "noe_pilot_node",
    "cuav_interceptor_node",
    "aerial_target_driver",
    "sky_detector",
    "tracker_node",
    "air_localizer_node",
    "ew_spoof_node",
]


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
            if pid == my_pid or "python3 -c" in args or "run_tier2_gazebo.py" in args or "gcs_server.py" in args:
                continue
            if any(tok in args for tok in CLEANUP_TOKENS):
                try:
                    os.kill(pid, sig)
                    killed = True
                except OSError:
                    pass
        if not killed:
            break
        time.sleep(1.2 if sig == signal.SIGTERM else 0.5)


def run_noe_trial(label: str, cruise_speed: float, timeout_s: float = 55.0) -> dict:
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import PoseStamped
    from std_msgs.msg import String

    print(f"\n[TIER-2] Launching {label} (cruise_speed={cruise_speed} m/s) ...", flush=True)
    safe_cleanup()
    cmd = (
        f"ros2 launch pursuit_bringup noe_strike.launch.py headless:=true "
        f"enable_avoidance:=true cruise_speed:={cruise_speed}"
    )
    proc = subprocess.Popen(
        ["bash", "-lc", cmd],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )

    rclpy.init()
    node = Node("tier2_noe_verifier")
    state = {"fsm": "", "x": 0.0, "y": 0.0, "z": 0.0, "got_pose": False}
    min_clear = 999.0
    collisions = 0
    impact = False
    t_start = time.time()
    t_transit = None
    max_x = 0.0

    def on_state(msg: String) -> None:
        nonlocal impact, t_transit
        s = msg.data.strip()
        state["fsm"] = s
        if s == "NOE_TRANSIT" and t_transit is None:
            t_transit = time.time()
        if "IMPACT" in s:
            impact = True

    def on_pose(msg: PoseStamped) -> None:
        nonlocal min_clear, collisions, max_x
        x = msg.pose.position.x
        y = msg.pose.position.y
        z = msg.pose.position.z
        state.update({"x": x, "y": y, "z": z, "got_pose": True})
        if x > max_x:
            max_x = x
        if state["fsm"] in ("NOE_TRANSIT", "TERMINAL_STRIKE") and z > 1.2:
            for ox, oy, rad in NOE_OBSTACLES:
                clr = math.hypot(x - ox, y - oy) - rad
                if clr < min_clear:
                    min_clear = clr
                if clr < 0.0:
                    collisions += 1

    node.create_subscription(String, "/noe/state", on_state, 10)
    node.create_subscription(PoseStamped, "/drone/ground_truth/pose", on_pose, 10)

    try:
        while (time.time() - t_start) < timeout_s:
            rclpy.spin_once(node, timeout_sec=0.05)
            if impact:
                break
            if state["got_pose"] and t_transit is not None and state["z"] < 0.45 and max_x > 10.0 and not impact:
                break
    finally:
        node.destroy_node()
        rclpy.shutdown()
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            pass
        safe_cleanup()

    elapsed = round(time.time() - t_start, 2)
    clr_out = round(min_clear, 2) if min_clear < 900.0 else 0.0
    passed = bool(impact and collisions == 0 and clr_out >= 1.0)
    print(f"         -> {'PASS' if passed else 'FAIL'} | impact={impact} cols={collisions} min_clr={clr_out}m max_x={max_x:.1f}m t={elapsed}s", flush=True)
    return {
        "mode": "v5.0 NOE",
        "tier": "Tier-2 PX4+GZ",
        "bucket": "Real Gazebo Flight",
        "scenario": label,
        "metric_label": "Collisions / Time",
        "metric_val": f"cols={collisions} t={elapsed}s",
        "error_val": clr_out,
        "error_unit": "m clr",
        "status": "PASS" if passed else "FAIL",
        "details": {"impact": impact, "collisions": collisions, "min_clearance_m": clr_out, "max_x_m": round(max_x, 1), "elapsed_s": elapsed},
    }


def run_cuav_trial(timeout_s: float = 80.0) -> dict:
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import PoseStamped
    from std_msgs.msg import String

    print("\n[TIER-2] Launching v3.0 C-UAV Intercept (headless Gazebo, pn3d) ...", flush=True)
    safe_cleanup()
    cmd = (
        "ros2 launch pursuit_bringup cuav_intercept.launch.py headless:=true "
        "target_speed:=8.0 vz_amp:=2.0 guidance_mode:=pn3d"
    )
    proc = subprocess.Popen(
        ["bash", "-lc", cmd],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )

    rclpy.init()
    node = Node("tier2_cuav_verifier")
    dpos = [None]
    tpos = [None]
    fsm = [""]
    min_miss = 999.0
    splash = False
    t_start = time.time()

    def update_miss() -> None:
        nonlocal min_miss, splash
        if dpos[0] is not None and tpos[0] is not None:
            r = math.sqrt(sum((dpos[0][i] - tpos[0][i]) ** 2 for i in range(3)))
            if r < min_miss:
                min_miss = r
            if r < 3.0:
                splash = True

    def on_state(msg: String) -> None:
        nonlocal splash
        fsm[0] = msg.data.strip()
        if "SPLASH" in fsm[0]:
            splash = True

    def on_drone(msg: PoseStamped) -> None:
        p = msg.pose.position
        dpos[0] = (p.x, p.y, p.z)
        update_miss()

    def on_tgt(msg: PoseStamped) -> None:
        p = msg.pose.position
        tpos[0] = (p.x, p.y, p.z)
        update_miss()

    node.create_subscription(String, "/guidance/state", on_state, 10)
    node.create_subscription(PoseStamped, "/drone/ground_truth/pose", on_drone, 10)
    node.create_subscription(PoseStamped, "/aerial_target/ground_truth/pose", on_tgt, 10)

    try:
        while (time.time() - t_start) < timeout_s:
            rclpy.spin_once(node, timeout_sec=0.05)
            if splash:
                break
    finally:
        node.destroy_node()
        rclpy.shutdown()
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            pass
        safe_cleanup()

    elapsed = round(time.time() - t_start, 2)
    miss_out = round(min_miss, 2) if min_miss < 900.0 else 99.0
    passed = bool(splash or miss_out < 3.0)
    print(f"         -> {'PASS' if passed else 'FAIL'} | splash={splash} min_miss_3d={miss_out}m fsm={fsm[0]} t={elapsed}s", flush=True)
    return {
        "mode": "v3.0 C-UAV",
        "tier": "Tier-2 PX4+GZ",
        "bucket": "Real Gazebo Flight",
        "scenario": "Gazebo 1v1 Intercept (8 m/s weave, pn3d)",
        "metric_label": "Result / Time",
        "metric_val": f"{'SPLASH' if passed else 'DNF'} {elapsed}s",
        "error_val": miss_out,
        "error_unit": "m miss",
        "status": "PASS" if passed else "FAIL",
        "details": {"splash": splash, "min_miss_3d_m": miss_out, "last_fsm": fsm[0], "elapsed_s": elapsed},
    }


def run_ew_live_trial(label: str, mode: str) -> dict:
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import PoseStamped
    from std_msgs.msg import Bool, Empty, String

    print(f"\n[TIER-2] Launching live C++ ew_spoof_node DDS test: {label} ...", flush=True)
    safe_cleanup()
    proc = subprocess.Popen(
        ["ros2", "run", "pursuit_vps", "ew_spoof_node"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    time.sleep(0.9)

    rclpy.init()
    node = Node("tier2_ew_verifier")
    p_gnss = node.create_publisher(PoseStamped, "/gnss/pose", 10)
    p_vps = node.create_publisher(PoseStamped, "/vps/pose", 10)
    p_hb = node.create_publisher(Empty, "/gcs/heartbeat", 10)

    state = {"spoof": False, "status": "", "nav_x": 0.0, "nav_y": 0.0, "det_lat": None, "max_err": 0.0, "cut": False}
    t_inject = 3.0
    t0 = time.time()

    def on_spoof(msg: Bool) -> None:
        if msg.data and not state["spoof"]:
            state["det_lat"] = (time.time() - t0) - t_inject
        state["spoof"] = bool(msg.data)

    def on_status(msg: String) -> None:
        state["status"] = msg.data
        if "comms_cut=1" in msg.data.lower() or "COMMS_CUT" in msg.data:
            state["cut"] = True

    def on_nav(msg: PoseStamped) -> None:
        state["nav_x"] = msg.pose.position.x
        state["nav_y"] = msg.pose.position.y

    node.create_subscription(Bool, "/ew/spoof_detected", on_spoof, 10)
    node.create_subscription(String, "/ew/integrity_status", on_status, 10)
    node.create_subscription(PoseStamped, "/ew/active_nav_pose", on_nav, 10)

    try:
        while (time.time() - t0) < 11.0:
            t = time.time() - t0
            tx = t * 8.0
            gx = tx
            if mode == "ramp" and t >= t_inject:
                gx += 4.0 * (t - t_inject)
            elif mode == "teleport" and t >= t_inject:
                gx += 80.0

            mg = PoseStamped(); mg.pose.position.x = gx; mg.pose.position.y = 0.0; p_gnss.publish(mg)
            mv = PoseStamped(); mv.pose.position.x = tx; mv.pose.position.y = 0.0; p_vps.publish(mv)
            if mode == "ramp" or t < (t_inject + 1.0):
                p_hb.publish(Empty())

            rclpy.spin_once(node, timeout_sec=0.02)
            err = abs(state["nav_x"] - tx)
            if t > 0.5 and err > state["max_err"]:
                state["max_err"] = err
            time.sleep(0.05)
    finally:
        node.destroy_node()
        rclpy.shutdown()
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            pass
        safe_cleanup()

    det = round(state["det_lat"], 2) if state["det_lat"] is not None else 99.0
    max_err = round(state["max_err"], 2)
    if mode == "ramp":
        passed = bool(state["spoof"] and det < 5.0 and max_err < 16.0)
    else:
        passed = bool(state["spoof"] and det < 1.0 and state["cut"])

    print(f"         -> {'PASS' if passed else 'FAIL'} | spoof={state['spoof']} det={det}s cut={state['cut']} max_err={max_err}m", flush=True)
    return {
        "mode": "v6.0 EW Spoof",
        "tier": "Tier-2 PX4+GZ",
        "bucket": "Live ROS 2 DDS Node",
        "scenario": label,
        "metric_label": "Detect Latency",
        "metric_val": f"{det:.2f}s (cut={state['cut']})",
        "error_val": max_err,
        "error_unit": "m max",
        "status": "PASS" if passed else "FAIL",
        "details": {"spoof_detected": state["spoof"], "detect_latency_s": det, "comms_cut": state["cut"], "max_nav_err_m": max_err},
    }


def main() -> None:
    results = []
    results.append(run_ew_live_trial("Live C++ ew_spoof_node: +4.0 m/s Meaconing Ramp", "ramp"))
    results.append(run_ew_live_trial("Live C++ ew_spoof_node: +80m Teleport + Comms-Cut", "teleport"))
    results.append(run_noe_trial("Gazebo NOE Corridor (12.0 m/s, 1x RGB)", 12.0, timeout_s=55.0))
    results.append(run_noe_trial("Gazebo NOE High-Speed (14.5 m/s, 1x RGB)", 14.5, timeout_s=55.0))
    results.append(run_cuav_trial(timeout_s=80.0))

    passed = sum(1 for r in results if r["status"] == "PASS")
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"total": len(results), "passed": passed, "trials": results}, indent=2), encoding="utf-8")
    print(f"\n=== TIER-2 MATRIX COMPLETE: {passed}/{len(results)} PASS -> {OUT_JSON} ===")


if __name__ == "__main__":
    main()
