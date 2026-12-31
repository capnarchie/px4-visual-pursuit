# PX4 Visual Pursuit: Zero-GPS Navigation & Autonomous Terminal Intercept (v2.1)

[![CI](https://github.com/capnarchie/px4-visual-pursuit/actions/workflows/ci.yml/badge.svg)](https://github.com/capnarchie/px4-visual-pursuit/actions/workflows/ci.yml)

End-to-end **GPS-denied** satellite map-matching and **fixed-camera FPV visual terminal intercept** running in real time on a laptop CPU (C++, ROS 2 Kilted, OpenVINO INT8, OpenCV CSRT, Eigen, PX4 SITL, Gazebo Harmonic).

---

## Live Uncut Demo (v2.1 — 3×2 1080p Mission Control Wall)

![v2.1 Zero-GPS 6.11 km Flight to Aerial Lock and Direct-Hit Dive](docs/media/v2_kehra_demo.gif)

*One single seamless shot — **zero GPS, zero gimbal, zero scene cuts**: climbs over 3D OSM buildings/trees in Kehra, Estonia → flies 6.11 km along real roads via satellite NCC map-matching (`0.48 m` cruise error) → acquires the moving red hatchback high in the air at `24.7 m` → executes a steep pure-visual optical-homing dive directly into the target (`IMPACT!`).*

<details>
<summary>Compare with v1.0 Visual Pursuit & v0 Baseline</summary>

![v1.0 Autonomous Visual Pursuit Split-Screen Demo](docs/media/v1_demo.gif)

**[▶ Watch v1.0 61 s HD split-screen video (`v1_demo.mp4`, 5.2 MB)](docs/media/v1_demo.mp4)**

![Week 3 Baseline Pursuit](docs/media/v0_pursuit.gif)

</details>

---

## System Architecture (v2.1)

```text
[ Gazebo Harmonic: 6.4×4.8 km Kehra→Salumetsa + 220 3D OSM Buildings + 143 Trees ]
          │ /down_camera (640×480 @ 10 Hz)            │ /camera (105° FOV, 640×480 @ 60 Hz)
          ▼                                           ▼
[ pursuit_vps: SAT-NCC + OPTFLOW ]       [ pursuit_detector: OpenVINO INT8 YOLO11s ]
(yaw-bias recovery, NCC heatmap,         (NNCF MIXED, idle during transit, throttled
 EV pose -> PX4 EKF2, GPS_CTRL=0)         to 2 Hz once CSRT locks)
          │ /mission/state & /handoff                 │ /detector/detections
          ▼                                           ▼
[ pursuit_vps: mission_node ]            [ pursuit_tracker: SORT+CMC → 60 Hz CSRT ]
(18-wp OSRM road route, hands off        (background optical-flow CMC, HSV drift guard,
 on aerial lock @ alt <= 30 m)            1-frame Re-ID, native click-to-lock HUD)
          │                                           │ /tracker/target & /csrt_locked
          │                          ┌────────────────┴────────────────┐
          │                          ▼                                 │
          │              [ pursuit_localizer: 4-state ENU EKF ]        │
          │              (ground-contact ray-plane + TF2 + RViz2)      │
          │                          │ /localizer/target_odom          │
          ▼                          ▼                                 ▼
      [ pursuit_guidance: 8-state FSM (TAKEOFF/SEARCH/ACQUIRE/TRACK/PURSUE/LOST/DIVE/IMPACT) ]
      (PN standoff pursuit + pure-visual body-frame optical-homing DIVE, immune to VPS drift)
                                     │ /fmu/in/trajectory_setpoint
                                     ▼
                           [ PX4 Autopilot SITL ]
```

---

## Headline Metrics (Ryzen 5 4500U, CPU-Only)

| Subsystem | Metric | Result |
|---|---|---|
| **Zero-GPS VPS (`SAT-NCC`)** | 6.11 km Kehra → Salumetsa cruise | **0.48 m** cruise err (`1.51 m` mean across 18/18 wps, `0.86–0.96` corr, `2.9 ms` latency) |
| **OpenVINO INT8 `yolo11s`** | `416×416` NNCF MIXED (72 Gazebo frames) | **19.5 ms p50 / 21.1 ms p95** (`1.45×` p50 / `2.07×` p95 vs FP32, 72/72 recall) |
| **Tracker (`pursuit_tracker`)** | Unit tests (`colcon test`) | **19 / 19 passing** *(SORT + CMC + CSRT + HSV Re-ID)* |
| **CPU Offload During Lock** | YOLO throttle via `/tracker/csrt_locked` | **~11 FPS → 2.0 FPS** while CSRT runs independently at up to 60 Hz |
| **Seamless Aerial Intercept** | Full uncut 6.11 km mission | **`24.7 m` aerial lock → direct-hit `IMPACT!`** (`0` drops, `0` ID switches) |
| **Localization (`pursuit_localizer`)** | Unit tests (`colcon test`) | **3 / 3 passing** (`0.16–1.50 m` live error on moving car) |
| **Guidance (v1.0 PN vs IBVS)** | 6 arena trials (`4.5 m` alt) | **100.0% success / 0 crashes** *(both modes)* |

---

## Quick Start

### Build Workspace
```bash
cd ros2_ws
source /opt/ros/kilted/setup.bash
colcon build --symlink-install
source install/setup.bash
```

### Run v2.1 Zero-GPS Mission (Full 6.11 km → Aerial Lock → Dive)
```bash
source /opt/ros/kilted/setup.bash && source ros2_ws/install/setup.bash
ros2 launch pursuit_bringup mission_kehra.launch.py mission_range:=full
```
**Native 60 FPS HUD Controls:**
- **Left-click** any vehicle to lock / switch targets manually (snaps to nearest YOLO box or creates a CSRT patch).
- **Right-click / `C`** to clear lock & abort dive.
- **`D` / `Space`** to engage or abort **Terminal Intercept Dive (`DIVE → IMPACT`)**, and press again to reset.

*(Pass `viewer:=rqt` to fall back to Python `rqt_image_view`.)*

### Fast 35 s Terminal Pursuit & Dive Test (No 6 km Transit)
```bash
ros2 launch pursuit_bringup mission_kehra.launch.py mission_range:=pursuit_only rqt:=true
```

### Record Zero-Rosbag 3×2 1080p Mission Control MP4 + GIF
```bash
# Terminal 1 (headless for maximum FPS)
ros2 launch pursuit_bringup mission_kehra.launch.py mission_range:=full headless:=true rqt:=false

# Terminal 2 (streams straight to H.264 MP4, auto-triggers dive)
python3 tools/record_mission_control.py docs/media/v2_kehra_demo.mp4 \
  --gif docs/media/v2_kehra_demo.gif --fps 20 --auto-dive-after-s 1.0 --post-handoff-s 22
```

### Run v1.0 Fuel Arena Stack & Clean Shutdown
```bash
# v1.0 arena pursuit (PN default, or guidance_mode:=ibvs)
ros2 launch pursuit_bringup pursuit.launch.py pattern:=figure8 speed:=1.5

# Clean shutdown
./stop_sim.sh
```

---

## v1.0 Arena Benchmarks

### PN vs IBVS (`evasive`, `figure8` @ `1.5–1.8 m/s`, `4.5 m` alt)

| Mode | Delay (ms) | Trials | Success Rate | Mean Active % | Mean EKF Err (m) | Avg Lost Events | Crashes |
|---|---|---|---|---|---|---|---|
| `pn` (tuned) | 0 | 3 | **100.0%** | **90.9%** | 3.90 | 1.00 | 0 |
| `ibvs` | 0 | 3 | **100.0%** | 87.9% | **3.37** | **0.67** | 0 |

![PN vs IBVS Benchmark](docs/media/monte_carlo_pn_vs_ibvs.png)

### Artificial Latency Robustness Sweep (`figure8` @ `1.5 m/s`, `0–200 ms`)

| Mode | Delay (ms) | Trials | Success Rate | Mean Active % | Mean EKF Err (m) | Avg Lost Events | Crashes |
|---|---|---|---|---|---|---|---|
| `pn` | 0 | 1 | 100.0% | 80.0% | 2.04 | 2.00 | 0 |
| `pn` | 50 | 1 | 100.0% | 60.0% | 2.12 | 2.00 | 0 |
| `pn` | 100 | 1 | 0.0% | 50.0% | 1.57 | 2.00 | 0 |
| `pn` | 200 | 1 | 100.0% | 60.0% | **0.61** | 3.00 | 0 |
| `ibvs` | 0 | 1 | 100.0% | 90.0% | 1.33 | 1.00 | 0 |
| `ibvs` | 50 | 1 | 100.0% | **100.0%** | 1.14 | 1.00 | 0 |
| `ibvs` | 100 | 1 | 100.0% | **100.0%** | 2.35 | **0.00** | 0 |
| `ibvs` | 200 | 1 | 100.0% | **100.0%** | 1.59 | 1.00 | 0 |

![Latency Sweep](docs/media/latency_sweep.png)

---

## Documentation
- [Week 1: Environment Setup & Offboard Flight](docs/01-setup.md)
- [Week 2: World, Moving Target & Data Pipeline](docs/02-world-and-data.md)
- [Week 3: Colour Detector & Visual Servoing (v0)](docs/03-detector-and-servoing.md)
- [Week 4: Realistic Arena & C++ OpenVINO YOLO11n FP32](docs/04-detector.md)
- [Week 6: 3D Localization EKF, TF2 & RViz2 Radar](docs/06-localization.md)
- [Week 7: 6-State FSM, Proportional Navigation & Evaluation](docs/07-guidance-and-eval.md)
- [Coordinate Frames & Transforms Reference](docs/frames.md)
- [Project Plan](portfolio_project_plan.md)
