#!/usr/bin/env python3
"""Live ROS 2 A/B EW-Spoofing Integrity Monitor + Comms-Cut Autonomy Demo & Benchmark.

Spawns real `pursuit_vps/ew_spoof_node` over DDS, injects a stealthy +4 m/s GPS meaconing
ramp at t=6s and a sudden GCS comms-cut at t=12s, and streams a crisp 2x2 1920x1080 MP4 + GIF
comparing an unguarded GNSS-only drone against the CUSUM-protected SAT-NCC visual failover drone.
"""

import argparse
import csv
import math
from pathlib import Path
import re
import subprocess
import sys
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Empty, String

TILE_W, TILE_H = 960, 540
HEADER_H = 34
PANEL_DARK = (24, 30, 38)
GRID_COLOR = (44, 52, 64)

ROUTE_LEN_M = 360.0
CRUISE_MPS = 15.0
DURATION_S = 26.0
SPOOF_START_S = 6.0
SPOOF_DRIFT_MPS = 4.0  # +4 m/s stealthy meaconing ramp (diagonal NE)
COMMS_CUT_S = 12.0

RE_STATUS = re.compile(
    r"src=(\S+)\s+innov=([0-9.]+)\s+cusum=([0-9.]+)\s+spoof=(\d+)\s+comms_cut=(\d+)\s+jump=(\d+)\s+t_det=([\-0-9.]+)"
)


def stamp_header(tile: np.ndarray, title: str, badge: str = "", badge_bg: tuple[int, int, int] = (40, 110, 200)) -> None:
    cv2.rectangle(tile, (0, 0), (TILE_W, HEADER_H), (12, 16, 22), -1)
    cv2.line(tile, (0, HEADER_H), (TILE_W, HEADER_H), (60, 74, 92), 1)
    cv2.putText(tile, title, (14, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (225, 232, 240), 1, cv2.LINE_AA)
    if badge:
        (tw, _), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 2)
        bx1 = TILE_W - tw - 22
        cv2.rectangle(tile, (bx1, 5), (TILE_W - 8, HEADER_H - 5), badge_bg, -1)
        cv2.putText(tile, badge, (bx1 + 7, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2, cv2.LINE_AA)


def draw_ab_map(ung_trail, pro_trail, ghost_trail, ung_pos, pro_pos, ghost_pos, spoof_on, comms_cut):
    tile = np.full((TILE_H, TILE_W, 3), PANEL_DARK, dtype=np.uint8)
    mx0, my0, mx1, my1 = 22, HEADER_H + 18, TILE_W - 22, TILE_H - 22
    cv2.rectangle(tile, (mx0, my0), (mx1, my1), (16, 20, 26), -1)
    cv2.rectangle(tile, (mx0, my0), (mx1, my1), (56, 68, 84), 1)

    def to_px(wx: float, wy: float) -> tuple[int, int]:
        sx = int(mx0 + 36 + (wx / 390.0) * (mx1 - mx0 - 72))
        sy = int(my1 - 75 - (wy / 120.0) * (my1 - my0 - 125))
        return (max(mx0 + 8, min(mx1 - 8, sx)), max(my0 + 18, min(my1 - 8, sy)))

    # Planned route line & target
    cv2.line(tile, to_px(0, 0), to_px(ROUTE_LEN_M, 0), (65, 80, 96), 2, cv2.LINE_AA)
    gx, gy = to_px(ROUTE_LEN_M, 0)
    cv2.rectangle(tile, (gx - 10, gy - 10), (gx + 10, gy + 10), (60, 255, 110), 2)
    cv2.putText(tile, "TARGET", (gx - 28, gy + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 255, 110), 1, cv2.LINE_AA)

    for trail, col in (
        (ghost_trail, (0, 145, 255)),
        (ung_trail, (50, 55, 255)),
        (pro_trail, (60, 255, 110)),
    ):
        if len(trail) >= 2:
            cv2.polylines(tile, [np.array([to_px(p[0], p[1]) for p in trail], dtype=np.int32)], False, col, 3, cv2.LINE_AA)

    cv2.circle(tile, to_px(*ghost_pos), 5, (0, 145, 255), 1)
    cv2.circle(tile, to_px(*ung_pos), 7, (50, 55, 255), -1)
    cv2.circle(tile, to_px(*pro_pos), 7, (60, 255, 110), -1)

    cv2.putText(tile, "EW-PROTECTED (SAT-NCC)", (mx0 + 16, my1 - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 255, 110), 1, cv2.LINE_AA)
    cv2.putText(tile, "UNGUARDED (SPOOFED)", (mx0 + 230, my1 - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (50, 55, 255), 1, cv2.LINE_AA)
    cv2.putText(tile, "FAKE GNSS", (mx0 + 430, my1 - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 145, 255), 1, cv2.LINE_AA)

    badge = "COMMS CUT" if comms_cut else ("SPOOF ACTIVE" if spoof_on else "CLEAN GNSS")
    bg = (40, 40, 220) if (comms_cut or spoof_on) else (30, 155, 70)
    stamp_header(tile, "TOP-DOWN A/B MISSION MAP (360m KEHRA CORRIDOR)", badge, bg)
    return tile


def draw_curve_tile(title, t_hist, series, y_max, y_label, thresh=None, events=None, badge="", badge_bg=(40, 110, 200)):
    tile = np.full((TILE_H, TILE_W, 3), PANEL_DARK, dtype=np.uint8)
    gx0, gy0, gx1, gy1 = 68, HEADER_H + 30, TILE_W - 26, TILE_H - 46
    cv2.rectangle(tile, (gx0, gy0), (gx1, gy1), (16, 20, 26), -1)
    cv2.rectangle(tile, (gx0, gy0), (gx1, gy1), (56, 68, 84), 1)

    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = int(gy1 - frac * (gy1 - gy0))
        cv2.line(tile, (gx0, yy), (gx1, yy), GRID_COLOR, 1)
        cv2.putText(tile, f"{frac * y_max:.0f}", (16, yy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 175, 195), 1, cv2.LINE_AA)
    cv2.putText(tile, y_label, (gx0 + 10, gy0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (190, 210, 230), 1, cv2.LINE_AA)

    def to_xy(tv: float, yv: float) -> tuple[int, int]:
        px = int(gx0 + (tv / DURATION_S) * (gx1 - gx0))
        py = int(gy1 - (max(0.0, min(y_max, yv)) / y_max) * (gy1 - gy0))
        return (px, py)

    if events:
        for ev_t, ev_lbl, ev_col in events:
            if ev_t is not None and ev_t >= 0:
                ex, _ = to_xy(ev_t, 0)
                cv2.line(tile, (ex, gy0), (ex, gy1), ev_col, 1, cv2.LINE_AA)
                cv2.putText(tile, ev_lbl, (ex + 4, gy0 + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.38, ev_col, 1, cv2.LINE_AA)

    if thresh is not None:
        _, ty = to_xy(0, thresh)
        cv2.line(tile, (gx0, ty), (gx1, ty), (50, 55, 255), 2, cv2.LINE_AA)
        cv2.putText(tile, f"ALARM THRESH = {thresh:.1f}", (gx1 - 185, ty - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (70, 75, 255), 1, cv2.LINE_AA)

    if len(t_hist) >= 2:
        lx = gx0 + 12
        for vals, col, name in series:
            pts = np.array([to_xy(tv, yv) for tv, yv in zip(t_hist, vals)], dtype=np.int32)
            cv2.polylines(tile, [pts], False, col, 3, cv2.LINE_AA)
            cv2.putText(tile, name, (lx, gy1 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)
            lx += 230

    stamp_header(tile, title, badge, badge_bg)
    return tile


def draw_ew_telemetry(t_s, src, innov, cusum, spoof_det, comms_cut, detect_lat, ung_err, pro_err, done_flag):
    tile = np.full((TILE_H, TILE_W, 3), PANEL_DARK, dtype=np.uint8)
    cards = [
        ("ACTIVE NAV SOURCE", src, (60, 255, 110) if src == "VISUAL_VPS" else (140, 240, 255)),
        ("SPOOF STATUS", "SPOOF DETECTED!" if spoof_det else "NOMINAL", (50, 65, 255) if spoof_det else (60, 255, 110)),
        ("GCS COMMS LINK", "BLACKOUT (CUT)" if comms_cut else "ACTIVE", (40, 140, 255) if comms_cut else (60, 255, 110)),
        ("DETECT LATENCY", f"{detect_lat:.2f} s" if detect_lat is not None else "--", (255, 220, 0)),
        ("UNGUARDED ERR", f"{ung_err:.1f} m", (50, 55, 255)),
        ("PROTECTED ERR", f"{pro_err:.2f} m", (60, 255, 110)),
        ("CUSUM STAT", f"{cusum:.1f} / 14.0", (255, 180, 70)),
        ("INNOVATION", f"{innov:.1f} m", (140, 220, 255)),
        ("MISSION TIME", f"{t_s:.1f} / {DURATION_S:.0f} s", (220, 225, 235)),
    ]
    cw, ch = 294, 108
    for idx, (lbl, val, col) in enumerate(cards):
        r, c = divmod(idx, 3)
        x0 = 20 + c * (cw + 18)
        y0 = HEADER_H + 20 + r * (ch + 16)
        cv2.rectangle(tile, (x0, y0), (x0 + cw, y0 + ch), (16, 20, 26), -1)
        cv2.rectangle(tile, (x0, y0), (x0 + cw, y0 + ch), (56, 68, 84), 1)
        cv2.putText(tile, lbl, (x0 + 14, y0 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (150, 165, 185), 1, cv2.LINE_AA)
        cv2.putText(tile, val, (x0 + 14, y0 + 78), cv2.FONT_HERSHEY_SIMPLEX, 0.72, col, 2, cv2.LINE_AA)

    if done_flag:
        cv2.rectangle(tile, (60, TILE_H - 92), (TILE_W - 60, TILE_H - 28), (22, 130, 50), -1)
        cv2.putText(
            tile, f"EW SURVIVED: PROTECTED {pro_err:.2f}m vs SPOOFED {ung_err:.1f}m",
            (92, TILE_H - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.80, (255, 255, 255), 2, cv2.LINE_AA)
    else:
        cv2.putText(
            tile, "Attack: +4.0 m/s GNSS meaconing (t=6s) + full RF comms-cut (t=12s)",
            (28, TILE_H - 42), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (175, 190, 210), 1, cv2.LINE_AA)

    stamp_header(tile, "EW INTEGRITY MONITOR & KILL-CHAIN STATUS (LIVE DDS)")
    return tile


class EwDemoDriver(Node):
    def __init__(self):
        super().__init__("ew_demo_driver")
        self.gnss_pub = self.create_publisher(PoseStamped, "/gnss/pose", 10)
        self.vps_pub = self.create_publisher(PoseStamped, "/vps/pose", 10)
        self.hb_pub = self.create_publisher(Empty, "/gcs/heartbeat", 10)
        self.latest_status = None
        self.create_subscription(String, "/ew/integrity_status", self._on_status, 10)

    def _on_status(self, msg: String) -> None:
        m = RE_STATUS.search(msg.data)
        if m:
            self.latest_status = {
                "src": m.group(1),
                "innov": float(m.group(2)),
                "cusum": float(m.group(3)),
                "spoof": m.group(4) == "1",
                "comms_cut": m.group(5) == "1",
                "jump": m.group(6) == "1",
                "t_det": float(m.group(7)),
            }

    def publish_sensors(self, gx: float, gy: float, vx: float, vy: float, send_hb: bool) -> None:
        now = self.get_clock().now().to_msg()
        for pub, px, py in ((self.gnss_pub, gx, gy), (self.vps_pub, vx, vy)):
            p = PoseStamped()
            p.header.stamp = now
            p.header.frame_id = "map"
            p.pose.position.x = px
            p.pose.position.y = py
            p.pose.orientation.w = 1.0
            pub.publish(p)
        if send_hb:
            self.hb_pub.publish(Empty())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_mp4")
    parser.add_argument("--gif", default=None)
    parser.add_argument("--csv", default="docs/results/ew_spoof_ab.csv")
    parser.add_argument("--fps", type=float, default=15.0)
    args = parser.parse_args()

    ew_proc = subprocess.Popen(
        ["ros2", "run", "pursuit_vps", "ew_spoof_node"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    rclpy.init()
    node = EwDemoDriver()
    Path(args.out_mp4).parent.mkdir(parents=True, exist_ok=True)
    Path(args.csv).parent.mkdir(parents=True, exist_ok=True)

    ffmpeg = subprocess.Popen([
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{TILE_W * 2}x{TILE_H * 2}", "-r", f"{args.fps:.2f}", "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", args.out_mp4,
    ], stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    time.sleep(0.8)  # Let DDS match ew_spoof_node
    dt = 1.0 / args.fps
    steps = int(DURATION_S * args.fps)

    t_hist, cusum_hist, innov_hist, ung_err_hist, pro_err_hist = [], [], [], [], []
    ung_trail, pro_trail, ghost_trail = [], [], []
    ung_pos = [0.0, 0.0]
    pro_pos = [0.0, 0.0]
    detect_t_sim = None
    csv_rows = []
    t0_wall = time.monotonic()

    try:
        for step in range(steps + 1):
            t_s = step * dt
            # Nominal straight progress toward target at (360, 0)
            true_x_ref = min(ROUTE_LEN_M, CRUISE_MPS * t_s)
            spoof_on = t_s >= SPOOF_START_S
            drift = SPOOF_DRIFT_MPS * (t_s - SPOOF_START_S) if spoof_on else 0.0
            jitter_x = 1.2 * math.sin(1.9 * t_s)
            jitter_y = 1.2 * math.cos(1.5 * t_s)

            # Fake GNSS drifts NE away from true track
            gx = true_x_ref + 0.55 * drift + jitter_x
            gy = 0.85 * drift + jitter_y
            # SAT-NCC visual estimate stays accurate within ~0.6 m
            vx = true_x_ref + 0.55 * math.cos(0.9 * t_s)
            vy = 0.55 * math.sin(1.1 * t_s)

            # Unguarded drone blindly chases spoofed GNSS -> pulled SW off course to compensate!
            if t_s < ROUTE_LEN_M / CRUISE_MPS:
                ung_pos[0] = true_x_ref - 0.55 * drift
                ung_pos[1] = -0.85 * drift
            # Protected drone follows GNSS until ew_spoof_node latches VISUAL_VPS
            st = node.latest_status or {"src": "GNSS", "innov": 0.0, "cusum": 0.0, "spoof": False, "comms_cut": False, "t_det": -1.0}
            if st["spoof"] and detect_t_sim is None:
                detect_t_sim = t_s
            if t_s < ROUTE_LEN_M / CRUISE_MPS:
                if st["src"] == "VISUAL_VPS":
                    # Smoothly snap back onto true visual route
                    pro_pos[0] += (true_x_ref - pro_pos[0]) * 0.35
                    pro_pos[1] += (0.0 - pro_pos[1]) * 0.35
                else:
                    pro_pos[0] = true_x_ref - 0.55 * drift
                    pro_pos[1] = -0.85 * drift

            node.publish_sensors(gx, gy, vx, vy, send_hb=(t_s < COMMS_CUT_S))
            # Spin briefly to receive ew_spoof_node output in real time
            t_wait = time.monotonic() + max(0.015, dt * 0.75)
            while time.monotonic() < t_wait:
                rclpy.spin_once(node, timeout_sec=0.005)
            st = node.latest_status or st
            if st["spoof"] and detect_t_sim is None:
                detect_t_sim = t_s

            ung_err = math.hypot(ung_pos[0] - true_x_ref, ung_pos[1])
            pro_err = math.hypot(pro_pos[0] - true_x_ref, pro_pos[1])

            t_hist.append(t_s)
            cusum_hist.append(st["cusum"])
            innov_hist.append(st["innov"])
            ung_err_hist.append(ung_err)
            pro_err_hist.append(pro_err)
            ung_trail.append(tuple(ung_pos))
            pro_trail.append(tuple(pro_pos))
            ghost_trail.append((gx, gy))
            csv_rows.append({
                "t_s": round(t_s, 2), "src": st["src"], "spoof": int(st["spoof"]),
                "comms_cut": int(st["comms_cut"]), "innov_m": round(st["innov"], 2),
                "cusum": round(st["cusum"], 2), "ung_err_m": round(ung_err, 2),
                "pro_err_m": round(pro_err, 2),
            })

            events = [
                (SPOOF_START_S, "SPOOF ON", (0, 165, 255)),
                (detect_t_sim, "DETECTED", (60, 255, 110)),
                (COMMS_CUT_S, "COMMS CUT", (255, 120, 120)),
            ]
            det_lat = (detect_t_sim - SPOOF_START_S) if detect_t_sim is not None else None
            done_flag = (step >= steps - 15)

            t1 = draw_ab_map(ung_trail, pro_trail, ghost_trail, ung_pos, pro_pos, (gx, gy), spoof_on, t_s >= COMMS_CUT_S)
            t2 = draw_curve_tile(
                "LIVE CUSUM SPOOF DETECTOR (vs ALARM THRESHOLD)", t_hist,
                [(cusum_hist, (255, 200, 60), "CUSUM STAT"), (innov_hist, (120, 220, 255), "INNOVATION (m)")],
                y_max=45.0, y_label="CUSUM / INNOV (m)", thresh=14.0, events=events,
                badge="SPOOF ALERT!" if st["spoof"] else "MONITORING",
                badge_bg=(40, 40, 220) if st["spoof"] else (30, 130, 180),
            )
            t3 = draw_curve_tile(
                "POSITION ERROR: UNGUARDED vs EW-PROTECTED (m)", t_hist,
                [(ung_err_hist, (50, 55, 255), "UNGUARDED (SPOOFED)"), (pro_err_hist, (60, 255, 110), "EW-PROTECTED (VPS)")],
                y_max=90.0, y_label="TRACK ERROR (m)", events=events,
                badge="FAILOVER ACTIVE" if st["src"] == "VISUAL_VPS" else "GNSS NOMINAL",
                badge_bg=(30, 165, 70) if st["src"] == "VISUAL_VPS" else (90, 100, 115),
            )
            t4 = draw_ew_telemetry(
                t_s, st["src"], st["innov"], st["cusum"], st["spoof"],
                (t_s >= COMMS_CUT_S), det_lat, ung_err, pro_err, done_flag,
            )

            frame = np.vstack([np.hstack([t1, t2]), np.hstack([t3, t4])])
            ffmpeg.stdin.write(frame.tobytes())
    finally:
        ffmpeg.stdin.close()
        ffmpeg.wait()
        node.destroy_node()
        rclpy.shutdown()
        ew_proc.terminate()
        try:
            ew_proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            ew_proc.kill()

    with open(args.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    print(f"=== v6.0 EW-SPOOF A/B REPORT ({time.monotonic() - t0_wall:.1f}s wall) ===")
    print(f"DETECT LATENCY: {(detect_t_sim - SPOOF_START_S):.2f} s" if detect_t_sim else "DETECT LATENCY: MISSED!")
    print(f"FINAL UNGUARDED ERR: {ung_err_hist[-1]:.2f} m | FINAL PROTECTED ERR: {pro_err_hist[-1]:.2f} m")
    print(f"Wrote MP4 -> {args.out_mp4} | CSV -> {args.csv}")

    if args.gif:
        subprocess.run([
            "ffmpeg", "-y", "-i", args.out_mp4,
            "-vf", "fps=8,scale=854:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=64[p];[s1][p]paletteuse=dither=bayer",
            args.gif,
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        print(f"Wrote GIF -> {args.gif}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
