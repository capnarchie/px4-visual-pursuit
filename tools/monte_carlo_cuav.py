#!/usr/bin/env python3
"""Automated headless Monte Carlo benchmark comparing pn3d vs optical C-UAV guidance."""

import csv
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
ROS_WS = REPO_ROOT / "ros2_ws"
OUT_CSV = REPO_ROOT / "docs" / "results" / "cuav_monte_carlo.csv"
OUT_PNG = REPO_ROOT / "docs" / "media" / "cuav_pn3d_vs_optical.png"

SCENARIOS = [
    ("Nominal Weave", 8.0, 2.0),
    ("Fast Crossing", 11.0, 2.0),
    ("Aggressive 3D Weave", 9.5, 3.5),
]
MODES = ["pn3d", "optical"]
MAX_TRIAL_S = 40.0

SIM_PROCS = (
    "MicroXRCEAgent",
    "build/px4_sitl_default/bin/px4",
    "gz sim",
    "parameter_bridge",
    "aerial_target_driver",
    "sky_detector",
    "tracker_node",
    "air_localizer_node",
    "cuav_interceptor_node",
)

RE_SPLASH = re.compile(r"SPLASH!\s+3D MISS\s*=\s*([0-9.]+)\s*m\s*\(min=([0-9.]+)\s*m\)")
RE_CUAV = re.compile(r"CUAV \|.*min=([\-0-9.]+)m.*armed=(\d+)")
RE_EKF = re.compile(r"AIR-EKF \|.*RMSE3d=([\-0-9.]+)m")
RE_TAKEOFF_DONE = re.compile(r"FSM TAKEOFF -> ACQUIRE")


def cleanup_sim_procs() -> None:
    my_pid = os.getpid()
    for sig in (signal.SIGTERM, signal.SIGKILL):
        found = []
        try:
            out = subprocess.check_output(["ps", "-eo", "pid,args"], text=True)
        except subprocess.SubprocessError:
            break
        for line in out.splitlines()[1:]:
            parts = line.strip().split(None, 1)
            if len(parts) != 2:
                continue
            pid_s, args = parts
            try:
                pid = int(pid_s)
            except ValueError:
                continue
            if pid == my_pid:
                continue
            if any(tok in args for tok in SIM_PROCS):
                found.append(pid)
        if not found:
            break
        for pid in found:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        time.sleep(1.5 if sig == signal.SIGTERM else 0.5)


def run_trial(scenario_name: str, target_speed: float, vz_amp: float, mode: str) -> dict:
    cleanup_sim_procs()
    cmd = (
        f"cd {ROS_WS} && "
        "source /opt/ros/kilted/setup.bash && "
        "source install/setup.bash && "
        f"exec ros2 launch pursuit_bringup cuav_intercept.launch.py "
        f"headless:=true hud:=false "
        f"target_speed:={target_speed} vz_amp:={vz_amp} guidance_mode:={mode}"
    )
    print(f"=== Trial: {scenario_name} | speed={target_speed} vz={vz_amp} | mode={mode} ===", flush=True)
    proc = subprocess.Popen(
        ["bash", "-lc", cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
    )

    t0 = time.monotonic()
    t_armed = None
    splash = False
    min_miss = 999.0
    time_to_splash = None
    ekf_rmse = -1.0
    timeout_hit = False

    try:
        while True:
            elapsed = time.monotonic() - t0
            if elapsed >= MAX_TRIAL_S:
                timeout_hit = True
                break
            line = proc.stdout.readline()
            if not line:
                if proc.poll() is not None:
                    break
                time.sleep(0.05)
                continue

            if "MAG #0 failed" in line:
                print(f"  [WARN] {line.strip()}", flush=True)

            m_c = RE_CUAV.search(line)
            if m_c:
                mv = float(m_c.group(1))
                if mv >= 0.0:
                    min_miss = min(min_miss, mv)
                if t_armed is None and m_c.group(2) == "1":
                    t_armed = time.monotonic()

            m_e = RE_EKF.search(line)
            if m_e:
                ev = float(m_e.group(1))
                if ev >= 0.0:
                    ekf_rmse = ev

            if t_armed is None and RE_TAKEOFF_DONE.search(line):
                t_armed = time.monotonic()

            m_s = RE_SPLASH.search(line)
            if m_s:
                splash = True
                miss_val = float(m_s.group(2))
                min_miss = min(min_miss, miss_val)
                ref = t_armed if t_armed is not None else t0
                time_to_splash = time.monotonic() - ref
                print(f"  [SPLASH] miss={min_miss:.2f}m | t={time_to_splash:.1f}s | ekf_rmse={ekf_rmse:.2f}m", flush=True)
                break
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        cleanup_sim_procs()

    if not splash:
        print(f"  [MISS/TIMEOUT={timeout_hit}] min_miss={min_miss:.2f}m | ekf_rmse={ekf_rmse:.2f}m", flush=True)

    return {
        "scenario": scenario_name,
        "target_speed": target_speed,
        "vz_amp": vz_amp,
        "mode": mode,
        "splash": splash,
        "min_miss_3d_m": round(min_miss, 3) if min_miss < 999.0 else -1.0,
        "time_to_splash_s": round(time_to_splash, 2) if time_to_splash is not None else -1.0,
        "ekf_rmse_3d_m": round(ekf_rmse, 3) if ekf_rmse >= 0.0 else -1.0,
    }


def save_outputs(rows: list[dict]) -> None:
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)

    with OUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["scenario", "target_speed", "vz_amp", "mode", "splash", "min_miss_3d_m", "time_to_splash_s", "ekf_rmse_3d_m"],
        )
        writer.writeheader()
        writer.writerows(rows)

    labels = [s[0] for s in SCENARIOS]
    x = np.arange(len(labels))
    w = 0.35

    def get_vals(mode: str, key: str) -> list[float]:
        out = []
        for s_name, _, _ in SCENARIOS:
            match = next((r for r in rows if r["scenario"] == s_name and r["mode"] == mode), None)
            out.append(float(match[key]) if match and float(match[key]) >= 0.0 else 0.0)
        return out

    miss_pn3d = get_vals("pn3d", "min_miss_3d_m")
    miss_opt = get_vals("optical", "min_miss_3d_m")
    time_pn3d = get_vals("pn3d", "time_to_splash_s")
    time_opt = get_vals("optical", "time_to_splash_s")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), facecolor="#11161d")
    for ax in (ax1, ax2):
        ax.set_facecolor("#18202a")
        ax.tick_params(colors="#d0d8e2")
        for sp in ax.spines.values():
            sp.set_color("#3a4858")
        ax.grid(axis="y", color="#2c3745", linestyle="--", linewidth=0.7)

    b1 = ax1.bar(x - w / 2, miss_pn3d, w, label="True 3D PN (EKF)", color="#22c55e")
    b2 = ax1.bar(x + w / 2, miss_opt, w, label="Optical PN", color="#f59e0b")
    ax1.axhline(2.5, color="#ef4444", linestyle="--", linewidth=1.2, label="SPLASH Gate (2.5 m)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("Min 3D Miss Distance (m)", color="#d0d8e2")
    ax1.set_title("Min 3D Miss Distance (lower is better)", color="#f1f5f9", fontsize=11)
    ax1.legend(facecolor="#11161d", edgecolor="#3a4858", labelcolor="#e2e8f0", fontsize=8)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}", ha="center", va="bottom", color="#e2e8f0", fontsize=8)

    b3 = ax2.bar(x - w / 2, time_pn3d, w, label="True 3D PN (EKF)", color="#38bdf8")
    b4 = ax2.bar(x + w / 2, time_opt, w, label="Optical PN", color="#a78bfa")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylabel("Time to SPLASH (s)", color="#d0d8e2")
    ax2.set_title("Time to Intercept (lower is better)", color="#f1f5f9", fontsize=11)
    ax2.legend(facecolor="#11161d", edgecolor="#3a4858", labelcolor="#e2e8f0", fontsize=8)
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.3, f"{h:.1f}s", ha="center", va="bottom", color="#e2e8f0", fontsize=8)

    fig.suptitle("Counter-UAV Guidance Benchmark: True 3D PN (6-State EKF) vs Optical PN", color="#f8fafc", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def print_table(rows: list[dict]) -> None:
    print("\n| Scenario | Speed / Vz | Mode | SPLASH | Min 3D Miss (m) | Time (s) | EKF RMSE (m) |")
    print("|---|---:|---|:---:|---:|---:|---:|")
    for r in rows:
        t_s = f"{r['time_to_splash_s']:.1f}" if r["time_to_splash_s"] >= 0 else "DNF"
        e_s = f"{r['ekf_rmse_3d_m']:.2f}" if r["ekf_rmse_3d_m"] >= 0 else "--"
        m_s = f"{r['min_miss_3d_m']:.2f}" if r["min_miss_3d_m"] >= 0 else "--"
        print(
            f"| {r['scenario']} | {r['target_speed']:.1f} / ±{r['vz_amp']:.1f} m/s | `{r['mode']}` | "
            f"{'YES' if r['splash'] else 'NO'} | {m_s} | {t_s} | {e_s} |"
        )


def main() -> int:
    rows = []
    for scenario_name, speed, vz_amp in SCENARIOS:
        for mode in MODES:
            rows.append(run_trial(scenario_name, speed, vz_amp, mode))
    save_outputs(rows)
    print_table(rows)
    print(f"\nSaved CSV -> {OUT_CSV}")
    print(f"Saved PNG -> {OUT_PNG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
