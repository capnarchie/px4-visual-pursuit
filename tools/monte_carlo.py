#!/usr/bin/env python3
"""Headless Monte Carlo benchmark runner for PX4 visual pursuit (PN vs IBVS)."""

import argparse
import csv
import math
import os
from pathlib import Path
import random
import re
import signal
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
STOP_SCRIPT = REPO_ROOT / "stop_sim.sh"
ROS_SETUP = "/opt/ros/kilted/setup.bash"
WS_SETUP = REPO_ROOT / "ros2_ws" / "install" / "setup.bash"

GUIDANCE_RE = re.compile(
    r"GUIDANCE\s*\|\s*state=(\w+)\s*\|\s*alt=([-\d.]+)m\s*\|"
    r".*?armed=([01])\s+offb=([01])"
)
EKF_RE = re.compile(
    r"EKF id=#(\S+)\s*\|.*?err=([-\d.]+)m(.*)"
)
FSM_LOST_RE = re.compile(r"FSM\s+\w+\s*->\s*LOST\b")


def stop_sim(wait_s: float = 2.0) -> None:
    subprocess.run(
        [str(STOP_SCRIPT)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if wait_s > 0.0:
        time.sleep(wait_s)


def parse_trial_log(text: str) -> dict:
    has_taken_off = False
    crashed = False
    post_ticks = 0
    active_ticks = 0
    lost_events = 0
    min_alt = math.inf
    max_alt = -math.inf
    ekf_errs = []

    for line in text.splitlines():
        m_g = GUIDANCE_RE.search(line)
        if m_g:
            state = m_g.group(1)
            alt = float(m_g.group(2))
            armed = int(m_g.group(3))

            if not has_taken_off and state != "TAKEOFF" and armed == 1:
                has_taken_off = True

            if has_taken_off:
                post_ticks += 1
                if state in ("TRACK", "PURSUE"):
                    active_ticks += 1
                if alt < min_alt:
                    min_alt = alt
                if alt > max_alt:
                    max_alt = alt
                if alt < 1.5 or armed == 0:
                    crashed = True
            continue

        if has_taken_off and FSM_LOST_RE.search(line):
            lost_events += 1
            continue

        if has_taken_off:
            m_e = EKF_RE.search(line)
            if m_e and "[COAST]" not in m_e.group(3):
                ekf_errs.append(float(m_e.group(2)))

    active_pct = (100.0 * active_ticks / post_ticks) if post_ticks > 0 else 0.0
    mean_ekf_err = (sum(ekf_errs) / len(ekf_errs)) if ekf_errs else math.nan
    boot_ok = has_taken_off
    success = boot_ok and (not crashed) and (active_pct >= 60.0)

    return {
        "boot_ok": boot_ok,
        "crashed": crashed,
        "post_ticks": post_ticks,
        "active_pct": active_pct,
        "lost_events": lost_events,
        "mean_ekf_err_m": mean_ekf_err,
        "ekf_samples": len(ekf_errs),
        "min_alt_m": min_alt if math.isfinite(min_alt) else math.nan,
        "max_alt_m": max_alt if math.isfinite(max_alt) else math.nan,
        "success": success,
    }


def run_once(mode: str, delay_ms: int, pattern: str, speed: float, duration: int) -> tuple[dict, str]:
    stop_sim(wait_s=2.0)

    launch_cmd = (
        f"source {ROS_SETUP} && source {WS_SETUP} && "
        f"ros2 launch pursuit_bringup pursuit.launch.py "
        f"headless:=true rqt:=false pattern:={pattern} speed:={speed} "
        f"guidance_mode:={mode} delay_ms:={delay_ms}"
    )

    output_chunks: list[str] = []
    proc = subprocess.Popen(
        ["bash", "-lc", launch_cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )

    try:
        out, _ = proc.communicate(timeout=duration)
        if out:
            output_chunks.append(out)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGINT)
        except ProcessLookupError:
            pass
        try:
            out, _ = proc.communicate(timeout=8)
            if out:
                output_chunks.append(out)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            out, _ = proc.communicate()
            if out:
                output_chunks.append(out)
    finally:
        stop_sim(wait_s=1.0)

    log_text = "".join(output_chunks)
    return parse_trial_log(log_text), log_text


def fmt_float(val: float, digits: int = 2) -> str:
    return "nan" if math.isnan(val) else f"{val:.{digits}f}"


def summarize_by_mode_delay(rows: list[dict], modes: list[str], delays: list[int]) -> list[dict]:
    summaries = []
    for mode in modes:
        for delay_ms in delays:
            m_rows = [r for r in rows if r["mode"] == mode and r["delay_ms"] == delay_ms]
            if not m_rows:
                continue
            n = len(m_rows)
            succ = sum(1 for r in m_rows if r["success"])
            crashes = sum(1 for r in m_rows if r["crashed"])
            mean_active = sum(r["active_pct"] for r in m_rows) / n
            avg_lost = sum(r["lost_events"] for r in m_rows) / n
            errs = [r["mean_ekf_err_m"] for r in m_rows if not math.isnan(r["mean_ekf_err_m"])]
            mean_err = (sum(errs) / len(errs)) if errs else math.nan
            summaries.append({
                "mode": mode,
                "delay_ms": delay_ms,
                "trials": n,
                "success_rate": 100.0 * succ / n,
                "mean_active_pct": mean_active,
                "mean_ekf_err_m": mean_err,
                "avg_lost": avg_lost,
                "crashes": crashes,
            })
    return summaries


def print_markdown_table(summaries: list[dict]) -> None:
    print("\n### Monte Carlo Summary\n")
    print("| Mode | Delay (ms) | Trials | Success Rate | Mean Active % | Mean EKF Err (m) | Avg Lost Events | Crashes |")
    print("|------|------------|--------|--------------|---------------|------------------|-----------------|---------|")
    for s in summaries:
        print(
            f"| {s['mode']} | {s['delay_ms']} | {s['trials']} | {s['success_rate']:.1f}% | "
            f"{s['mean_active_pct']:.1f}% | {fmt_float(s['mean_ekf_err_m'])} | "
            f"{s['avg_lost']:.2f} | {s['crashes']} |"
        )


def save_summary_chart(summaries: list[dict], out_path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False

    if not summaries:
        return False

    labels = [f"{s['mode'].upper()}\n{s['delay_ms']}ms" for s in summaries]
    active = [s["mean_active_pct"] for s in summaries]
    errs = [0.0 if math.isnan(s["mean_ekf_err_m"]) else s["mean_ekf_err_m"] for s in summaries]
    palette = ["#00b4d8", "#f77f00", "#2a9d8f", "#e63946", "#6c757d", "#457b9d"]
    colors = [palette[i % len(palette)] for i in range(len(labels))]

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    axes[0].bar(labels, active, color=colors)
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Mean Active Tracking (%)")
    axes[0].set_title("TRACK/PURSUE Time")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(labels, errs, color=colors)
    axes[1].set_ylabel("Mean EKF Error (m)")
    axes[1].set_title("Localization Accuracy (lower is better)")
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Headless Monte Carlo pursuit benchmark.")
    parser.add_argument("--trials", type=int, default=5, help="Trials per mode (default: 5)")
    parser.add_argument("--modes", nargs="+", default=["pn", "ibvs"], help="Guidance modes to compare")
    parser.add_argument("--delays", nargs="+", type=int, default=[0], help="Artificial perception delays in ms (e.g. 0 50 100 200)")
    parser.add_argument("--patterns", nargs="+", default=["figure8", "circle", "evasive"])
    parser.add_argument("--speeds", nargs="+", type=float, default=[1.5, 1.8])
    parser.add_argument("--duration", type=int, default=45, help="Seconds per trial (default: 45)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="docs/results/monte_carlo.csv")
    parser.add_argument("--max-retries", type=int, default=1, help="Retries on PX4 preflight boot failure")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    scenarios = [
        (rng.choice(args.patterns), rng.choice(args.speeds))
        for _ in range(args.trials)
    ]

    total = args.trials * len(args.modes) * len(args.delays)
    rows: list[dict] = []
    idx = 0

    print(
        f"Running {total} headless trials ({args.trials}/cfg, modes={args.modes}, "
        f"delays={args.delays}ms, duration={args.duration}s, seed={args.seed})..."
    )

    try:
        for mode in args.modes:
            for delay_ms in args.delays:
                for trial_num, (pattern, speed) in enumerate(scenarios, start=1):
                    idx += 1
                    attempts = 0
                    metrics = None
                    while attempts <= args.max_retries:
                        attempts += 1
                        metrics, _ = run_once(mode, delay_ms, pattern, speed, args.duration)
                        if metrics["boot_ok"]:
                            break
                        if attempts <= args.max_retries:
                            print(
                                f"[{idx}/{total}] mode={mode} delay={delay_ms}ms trial={trial_num} "
                                f"({pattern} @ {speed} m/s) boot failed (attempt {attempts}), retrying...",
                                flush=True,
                            )

                    assert metrics is not None
                    row = {
                        "mode": mode,
                        "delay_ms": delay_ms,
                        "trial": trial_num,
                        "pattern": pattern,
                        "speed_mps": speed,
                        "attempts": attempts,
                        "boot_ok": metrics["boot_ok"],
                        "success": metrics["success"],
                        "crashed": metrics["crashed"],
                        "active_pct": round(metrics["active_pct"], 2),
                        "lost_events": metrics["lost_events"],
                        "mean_ekf_err_m": round(metrics["mean_ekf_err_m"], 3)
                        if not math.isnan(metrics["mean_ekf_err_m"])
                        else math.nan,
                        "ekf_samples": metrics["ekf_samples"],
                        "min_alt_m": round(metrics["min_alt_m"], 2)
                        if not math.isnan(metrics["min_alt_m"])
                        else math.nan,
                        "max_alt_m": round(metrics["max_alt_m"], 2)
                        if not math.isnan(metrics["max_alt_m"])
                        else math.nan,
                    }
                    rows.append(row)
                    print(
                        f"[{idx}/{total}] mode={mode} delay={delay_ms}ms trial={trial_num} {pattern}@{speed}m/s | "
                        f"boot={row['boot_ok']} ok={row['success']} crash={row['crashed']} | "
                        f"active={row['active_pct']:.1f}% lost={row['lost_events']} "
                        f"ekf_err={fmt_float(row['mean_ekf_err_m'])}m "
                        f"alt=[{fmt_float(row['min_alt_m'])},{fmt_float(row['max_alt_m'])}]m",
                        flush=True,
                    )
    except KeyboardInterrupt:
        print("\nInterrupted — cleaning up simulation...", flush=True)
        stop_sim(wait_s=0.5)
        return 130

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = REPO_ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "mode", "delay_ms", "trial", "pattern", "speed_mps", "attempts",
        "boot_ok", "success", "crashed", "active_pct", "lost_events",
        "mean_ekf_err_m", "ekf_samples", "min_alt_m", "max_alt_m",
    ]
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summaries = summarize_by_mode_delay(rows, args.modes, args.delays)
    print_markdown_table(summaries)
    print(f"\nSaved CSV: {out_path}")

    chart_path = REPO_ROOT / "docs" / "media" / "monte_carlo_summary.png"
    if save_summary_chart(summaries, chart_path):
        print(f"Saved chart: {chart_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
