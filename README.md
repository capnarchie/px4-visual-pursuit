# PX4 Visual Pursuit: Autonomous Monocular Target Tracking (v1.0)

[![CI](https://github.com/capnarchie/px4-visual-pursuit/actions/workflows/ci.yml/badge.svg)](https://github.com/capnarchie/px4-visual-pursuit/actions/workflows/ci.yml)

Camera-only detect–track–localize–pursue pipeline for a simulated quadrotor running in real time on a laptop CPU (C++, ROS 2 Kilted, OpenVINO, Eigen, PX4 SITL, Gazebo Harmonic).

---

## Live Split-Screen Demo (v1.0)

![v1.0 Autonomous Visual Pursuit Split-Screen Demo](docs/media/v1_demo.gif)

**[▶ Watch full 61 s HD split-screen video (`v1_demo.mp4`, 5.2 MB)](docs/media/v1_demo.mp4)**

*Left: live onboard camera with OpenVINO YOLO11n FP32 detections, 8-state Eigen SORT track lock, FSM state, altitude, and latency HUD. Right: auto-following top-down ENU EKF radar showing bearing ray, 95% covariance ellipse, ground-truth car, and rolling path trails.*

<details>
<summary>Compare with Week 3 Baseline (v0 HSV + IBVS)</summary>

![Week 3 Baseline Pursuit](docs/media/v0_pursuit.gif)

</details>

---

## System Architecture

```text
[ Gazebo Harmonic: Fuel Arena + Moving Car + Distractors + Camera ]
                              │  /camera/image_raw (640x480 @ 25–30 Hz)
                              ▼
             [ pursuit_detector: OpenVINO YOLO11n FP32 ]
             (latest-frame buffer + custom greedy NMS)
                              │  /detector/detections
                              ▼
             [ pursuit_tracker: 8-state Eigen SORT ]
             (Kalman + IoU/distance assoc + class/area lock)
                              │  /tracker/target
              ┌───────────────┴───────────────┐
              ▼                               │
  [ pursuit_localizer: 4-state ENU EKF ]      │
  (ground-contact ray-plane + TF2 + RViz2)    │
              │  /localizer/target_odom       │
              ▼                               ▼
      [ pursuit_guidance: 6-state FSM + PN / IBVS ]
      (range filter, deadband, asymmetric accel, delay hook)
                              │  /fmu/in/trajectory_setpoint
                              ▼
                 [ PX4 Autopilot SITL ]
```

---

## Headline Metrics (Ryzen 5 4500U, CPU-Only)

| Stage | Metric | Result |
|---|---|---|
| Detection (`yolo11s` FP32 `416×416`, default) | Live SITL latency (`conf=0.45`) | **~51 ms p50** (18.9 FPS closed-loop; `yolo11n`: 21.0/34.0 ms on bag) |
| Tracking (`pursuit_tracker` SORT) | Unit tests (`colcon test`) | **8 / 8 passing** *(incl. motion-gated re-lock)* |
| Localization (`pursuit_localizer` EKF) | Unit tests (`colcon test`) | **3 / 3 passing** |
| Localization (bbox bottom-center) | Live error on moving car | **0.16 – 1.50 m** *(see `docs/06` & `07`)* |
| Guidance (PN vs IBVS, 6 trials) | Success / Crashes | **100.0% / 0 crashes** *(both modes)* |

### PN vs IBVS Benchmark (`evasive`, `figure8` @ `1.5–1.8 m/s`, `4.5 m` alt)

| Mode | Delay (ms) | Trials | Success Rate | Mean Active % | Mean EKF Err (m) | Avg Lost Events | Crashes |
|---|---|---|---|---|---|---|---|
| `pn` (tuned) | 0 | 3 | **100.0%** | **90.9%** | 3.90 | 1.00 | 0 |
| `ibvs` | 0 | 3 | **100.0%** | 87.9% | **3.37** | **0.67** | 0 |

*Before Option A tuning (`nav_gain=3.5`, `max_lat_vel=1.2`, `1.0×` feedforward, `4.0 m` alt), PN scored 60.0% success / 62.1% active / 6.80 lost / 1 crash over 5 trials. Reducing lateral roll aggression, adding yaw-rate lead, and raising altitude to `4.5 m` raised PN to **100.0% success / 90.9% active / 0 crashes**.*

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

## Quick Start

### Build Workspace
```bash
cd ros2_ws
source /opt/ros/kilted/setup.bash
colcon build --symlink-install
source install/setup.bash
```

### Run Full Autonomous Stack (Single Command)
```bash
source /opt/ros/kilted/setup.bash && source ros2_ws/install/setup.bash
ros2 launch pursuit_bringup pursuit.launch.py pattern:=figure8 speed:=1.5

# Live A/B switch: PN (default) vs IBVS
ros2 launch pursuit_bringup pursuit.launch.py guidance_mode:=ibvs pattern:=figure8 speed:=1.5

# Inject artificial perception latency (ms) for robustness testing
ros2 launch pursuit_bringup pursuit.launch.py guidance_mode:=pn delay_ms:=100 pattern:=figure8 speed:=1.5
```

### Live Telemetry & RViz2 Radar
```bash
# Watch 6-state FSM transitions (TAKEOFF / SEARCH / ACQUIRE / TRACK / PURSUE / LOST)
source /opt/ros/kilted/setup.bash && ros2 topic echo /guidance/state --field data

# Open top-down auto-following radar
source /opt/ros/kilted/setup.bash && ros2 run rviz2 rviz2 -d ros2_ws/src/pursuit_localizer/rviz/localizer.rviz
```

### Reproduce Benchmarks & Split-Screen Video
```bash
# PN vs IBVS Monte Carlo
python3 tools/monte_carlo.py --trials 3 --modes pn ibvs \
  --patterns figure8 circle evasive --speeds 1.5 1.8 --duration 40 \
  --out docs/results/monte_carlo.csv

# Artificial latency sweep (0 / 50 / 100 / 200 ms)
python3 tools/monte_carlo.py --trials 1 --modes pn ibvs --delays 0 50 100 200 \
  --patterns figure8 --speeds 1.5 --duration 38 \
  --out docs/results/latency_sweep.csv

# Render split-screen MP4 + GIF from any recorded MCAP rosbag
python3 tools/make_demo_video.py /tmp/bag_v1_demo docs/media/v1_demo.mp4 --gif docs/media/v1_demo.gif
```

### Clean Shutdown
```bash
./stop_sim.sh
```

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
