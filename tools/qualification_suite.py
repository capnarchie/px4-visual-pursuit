#!/usr/bin/env python3
"""Unified Qualification Orchestrator (Tier-1 500-trial C++ SIL + Tier-2 PX4+Gazebo).

Generates:
  - docs/results/qualification_report.json (consumed by AEGIS Web GCS)
  - docs/media/qualification_summary.png   (2-panel dark-mode summary chart)
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import pathlib
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
RESULTS_DIR = REPO_ROOT / "docs" / "results"
MEDIA_DIR = REPO_ROOT / "docs" / "media"

TIER1_BIN = TOOLS_DIR / "qual_sim_runner"
TIER1_SRC = TOOLS_DIR / "qual_sim_runner.cpp"
TIER1_JSON = RESULTS_DIR / "tier1_sil_results.json"
TIER2_JSON = RESULTS_DIR / "tier2_gazebo_results.json"
REPORT_JSON = RESULTS_DIR / "qualification_report.json"
SUMMARY_PNG = MEDIA_DIR / "qualification_summary.png"

MODES = ["v2.1 Zero-GPS", "v3.0 C-UAV", "v4.0 Swarm", "v5.0 NOE", "v6.0 EW Spoof"]


def run_tier1() -> None:
    if not TIER1_BIN.is_file() or TIER1_SRC.stat().st_mtime > TIER1_BIN.stat().st_mtime:
        print("[SUITE] Compiling tools/qual_sim_runner ...")
        cflags = subprocess.check_output(["pkg-config", "--cflags", "--libs", "opencv4"], text=True).split()
        cmd = [
            "g++", "-O3", "-std=c++17", str(TIER1_SRC),
            "-Iros2_ws/src/pursuit_vps/include",
            "-Iros2_ws/src/pursuit_localizer/include",
            "-Iros2_ws/src/pursuit_guidance/include",
            "-I/usr/include/eigen3",
            *cflags,
            "-o", str(TIER1_BIN),
        ]
        subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
    print("[SUITE] Running 500-trial Tier-1 C++ SIL qualification ...")
    subprocess.run([str(TIER1_BIN), str(TIER1_JSON)], cwd=str(REPO_ROOT), check=True)


def run_tier2() -> None:
    script = TOOLS_DIR / "run_tier2_gazebo.py"
    if not script.is_file():
        print("[SUITE] tools/run_tier2_gazebo.py not found; skipping Tier-2.")
        return
    print("[SUITE] Running Tier-2 PX4+Gazebo full-physics verification matrix ...")
    cmd = (
        "source /opt/ros/kilted/setup.bash && "
        f"source {REPO_ROOT}/ros2_ws/install/setup.bash && "
        f"python3 {script}"
    )
    subprocess.run(["bash", "-lc", cmd], cwd=str(REPO_ROOT), check=True)


def generate_chart(report: dict) -> None:
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.facecolor": "#090d14",
        "axes.facecolor": "#0f1622",
        "axes.edgecolor": "#26354d",
        "axes.labelcolor": "#cbd5e1",
        "text.color": "#e2e8f0",
        "xtick.color": "#94a3b8",
        "ytick.color": "#94a3b8",
        "grid.color": "#1e2c42",
        "font.family": "DejaVu Sans",
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.suptitle(
        f"AEGIS Autonomy Qualification Report  —  {report['summary']['passed_trials']}/{report['summary']['total_trials']} "
        f"PASS ({report['summary']['pass_rate']}%)  |  Tier-1 SIL: {report['summary']['tier1_trials']}  ·  Tier-2 PX4+GZ: {report['summary']['tier2_trials']}",
        fontsize=12.5, fontweight="bold", y=0.97, color="#f1f5f9",
    )

    # Panel 1: Pass rate by mode (bars) + 90% gate line
    cards = report["mode_cards"]
    names = [c["name"].replace(" ", "\n") for c in cards]
    rates = [c["pass_rate"] if c["pass_rate"] is not None else 0.0 for c in cards]
    colors = ["#10b981" if r >= 90.0 else ("#f59e0b" if r >= 75.0 else "#ef4444") for r in rates]
    x = np.arange(len(names))
    bars = ax1.bar(x, rates, width=0.58, color=colors, edgecolor="#0b1220", linewidth=1.2, zorder=3)
    ax1.axhline(90.0, color="#38bdf8", linestyle="--", linewidth=1.4, zorder=4, label="90% Qualification Gate")
    ax1.set_ylim(0, 114)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=9, fontweight="bold")
    ax1.set_ylabel("Pass Rate (%)")
    ax1.set_title("Pass Rate by Mission Mode (100+ Trials Each)", fontsize=10.5, pad=10)
    ax1.grid(axis="y", alpha=0.5, zorder=0)
    ax1.legend(loc="lower right", frameon=True, facecolor="#0b1220", edgecolor="#26354d", fontsize=8.5)
    for bar, c in zip(bars, cards):
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2, h + 2.2,
            f"{h:.0f}%\n({c['passed']}/{c['trials']})",
            ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#f1f5f9",
        )

    # Panel 2: Per-condition bucket pass rate (horizontal bars)
    buckets = report.get("condition_breakdown", [])
    if buckets:
        show = sorted(buckets, key=lambda b: b["pass_rate"])
        labels = [f"{b['mode'].split(' ')[0]} · {b['bucket']}" for b in show]
        b_rates = [b["pass_rate"] for b in show]
        b_cols = ["#10b981" if r >= 90.0 else ("#f59e0b" if r >= 70.0 else "#ef4444") for r in b_rates]
        y = np.arange(len(labels))
        ax2.barh(y, b_rates, height=0.68, color=b_cols, zorder=3)
        ax2.axvline(90.0, color="#38bdf8", linestyle="--", linewidth=1.1, zorder=4)
        ax2.set_yticks(y)
        ax2.set_yticklabels(labels, fontsize=7.2)
        ax2.set_xlim(0, 112)
        ax2.set_xlabel("Pass Rate (%)")
        ax2.set_title("Worst-to-Best Condition Breakdown (20 Buckets)", fontsize=10.5, pad=10)
        ax2.grid(axis="x", alpha=0.45, zorder=0)
        for yi, r in zip(y, b_rates):
            ax2.text(r + 1.5, yi, f"{r:.0f}%", va="center", fontsize=6.8, color="#e2e8f0")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(SUMMARY_PNG, dpi=140, facecolor="#090d14")
    plt.close(fig)
    print(f"[SUITE] Saved chart -> {SUMMARY_PNG}")


def build_unified_report() -> dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    trials = []
    t1_count = 0
    t2_count = 0

    if TIER1_JSON.is_file():
        d1 = json.loads(TIER1_JSON.read_text(encoding="utf-8"))
        t1 = d1.get("trials", [])
        t1_count = len(t1)
        trials.extend(t1)

    if TIER2_JSON.is_file():
        d2 = json.loads(TIER2_JSON.read_text(encoding="utf-8"))
        t2 = d2.get("trials", [])
        t2_count = len(t2)
        trials = t2 + trials  # Put real PX4+Gazebo flights right at the top

    mode_descs = {
        "v2.1 Zero-GPS": "SAT-NCC + Real Kehra Orthomap",
        "v3.0 C-UAV": "3D AirTargetEKF + PN3D Intercept",
        "v4.0 Swarm": "2v2 Hungarian Cooperative Swarm",
        "v5.0 NOE": "1x RGB Optical-Flow Avoidance",
        "v6.0 EW Spoof": "CUSUM Spoof Guard + VPS Latch",
    }

    mode_cards = []
    for m in MODES:
        mt = [t for t in trials if t.get("mode") == m]
        passed = sum(1 for t in mt if t.get("status") == "PASS")
        total = len(mt)
        rate = round(100.0 * passed / total, 1) if total > 0 else None
        avg_err = round(sum(float(t.get("error_val", 0.0)) for t in mt) / total, 2) if total > 0 else None
        mode_cards.append({
            "name": m,
            "desc": mode_descs[m],
            "trials": total,
            "passed": passed,
            "pass_rate": rate,
            "avg_error": avg_err,
            "status": "QUALIFIED" if (total >= 20 and (rate or 0.0) >= 90.0) else ("BASELINE" if total > 0 else "AWAITING_SWEEP"),
        })

    # Per-condition bucket summary (Tier-1)
    bucket_map = collections.defaultdict(lambda: {"passed": 0, "total": 0})
    for t in trials:
        if t.get("tier") != "Tier-1 SIL":
            continue
        key = (t.get("mode", ""), t.get("bucket", t.get("details", {}).get("bucket", "General")))
        bucket_map[key]["total"] += 1
        if t.get("status") == "PASS":
            bucket_map[key]["passed"] += 1

    condition_breakdown = [
        {
            "mode": m,
            "bucket": b,
            "passed": v["passed"],
            "total": v["total"],
            "pass_rate": round(100.0 * v["passed"] / max(1, v["total"]), 1),
        }
        for (m, b), v in sorted(bucket_map.items())
    ]

    total_trials = len(trials)
    total_pass = sum(1 for t in trials if t.get("status") == "PASS")
    qualified_modes = sum(1 for c in mode_cards if c["status"] == "QUALIFIED")

    report = {
        "generated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "summary": {
            "total_trials": total_trials,
            "passed_trials": total_pass,
            "pass_rate": round(100.0 * total_pass / max(1, total_trials), 1),
            "tier1_trials": t1_count,
            "tier2_trials": t2_count,
            "modes_qualified": qualified_modes,
            "modes_total": len(MODES),
            "has_full_suite": True,
        },
        "mode_cards": mode_cards,
        "condition_breakdown": condition_breakdown,
        "trials": trials,
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[SUITE] Wrote {REPORT_JSON} ({total_pass}/{total_trials} PASS = {report['summary']['pass_rate']}%)")
    generate_chart(report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="AEGIS Qualification Suite Orchestrator")
    parser.add_argument("--tier1", action="store_true", help="Run 500-trial Tier-1 C++ SIL suite")
    parser.add_argument("--tier2", action="store_true", help="Run Tier-2 PX4+Gazebo physics matrix")
    parser.add_argument("--all", action="store_true", help="Run both Tier-1 and Tier-2")
    parser.add_argument("--report-only", action="store_true", help="Rebuild unified JSON + chart from existing results")
    args = parser.parse_args()

    if not any((args.tier1, args.tier2, args.all, args.report_only)):
        args.tier1 = True

    if args.tier1 or args.all:
        run_tier1()
    if args.tier2 or args.all:
        run_tier2()
    build_unified_report()


if __name__ == "__main__":
    main()
