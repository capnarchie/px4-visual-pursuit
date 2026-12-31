# AEGIS / PX4 Visual Pursuit: Baylands 1.28 km Closed-Loop VPS + Wind 60 FPS Autonomy (v10.0) · Zero-GPS (v2.1) · C-UAV (v3.0) · Swarm (v4.0) · EW Guard (v6.0)

[![CI](https://github.com/capnarchie/px4-visual-pursuit/actions/workflows/ci.yml/badge.svg)](https://github.com/capnarchie/px4-visual-pursuit/actions/workflows/ci.yml)

End-to-end **multi-kilometer autonomous UAV stack** running live inside **PX4's official `OpenRobotics/models/baylands` (`783×553 m` artist-built park)** — combining **Closed-Loop Visual-VPS Navigation** (`VpsNavFilter` fusing exact odometry increments + `SAT-NCC` map-matching, **`0.55 m` median nav error**), **mid-flight EW GPS Spoof Cutover** with plain-English HUD (`GPS vs CAM GAP`, `SPOOF METER`), **`3.5 m/s` crosswind + `±45%` gusts**, **Hybrid 3D LiDAR Point Cloud + Catmull-Rom 3D Spline A***, **50 Hz lock-free jerk-limited smooth dynamics**, and **OpenVINO INT8 `yolo11s` lead-pursuit terminal strike on a moving red hatchback** on a laptop CPU (C++, ROS 2 Kilted, Eigen, PX4 SITL, Gazebo Harmonic), verified across **505 qualification trials** and **56/56 unit tests**.

---

## Flagship Demo: PX4 Baylands 1.28 km Closed-Loop VPS + Wind 60 FPS Autonomy (v10.0)

![v10.0 PX4 Baylands 1.28 km Closed-Loop VPS + Wind 60 FPS Showreel](docs/media/v9_baylands_hero.gif)

**[▶ Watch v10.0 720p60 H.264 Shareable Video (`v9_baylands_hero.mp4`, 25.1 MB)](docs/media/v9_baylands_hero.mp4)** *(local unconstrained `1080p60` master saved at `docs/media/v9_baylands_hero_1080p60.mp4`, `96.9 MB`, `8,102` frames @ `60.00 FPS`)*

*One raw uncut **1× sim-time 60 FPS** mission (zero cuts, zero end-card, **`8,102` frames @ `60.00 FPS`**, `135.03 s`) spanning **`1.28 km`** across **`OpenRobotics/models/baylands`** under **`3.5 m/s` crosswind + `±45%` gusts**: launches in GNSS → **detects live EW GPS spoof** and latches autonomously into **Closed-Loop Visual-VPS Navigation** (`VpsNavFilter` integrating exact odometry deltas + uncertainty-gated 2-frame `SAT-NCC` fixes → **`0.55 m` median nav error**, `2.55 m` raw match error, `0.55` corr) → flies **Long-Horizon (`79×79×32`, `38 m` depth, `-4.6°` depth tilt) Weighted 3D A\* (`inflate_xy=4`, `5.4 m` cached repulsion) + centripetal Catmull-Rom 3D spline** with **true post-canopy NOE climb & descent** (`AGL 7.6 m → 15.1 m → 8.6 m`, clearing all **`45,766`** exact 3D obstacle points with **`0` hits** and **`4.36 m` min clearance**) and **age+range-pruned `60 Hz` Hybrid 3D LiDAR point cloud (`3,200` pts)** → wakes **OpenVINO INT8 `yolo11s`** at the NW Baylands parking lot → executes **dynamic lead-pursuit `IMPACT!`** on the **oval-patrolling red hatchback** in **`123.84 s`** (`0` crashes).*

### Clean Separated 3×2 Telemetry Layout (`640×521` per panel, `60.00 FPS`)
- **Top Row:** `FPV + Tactical HUD + Intent-Colored 60 Hz AR Catmull-Rom Ribbon & Chevrons + YOLO11s Box` · `Stabilized 3rd-Person Chase Cam (Baylands, counter-roll gimbal)` · **`Heading-Locked Hybrid 3D LiDAR Point Cloud + Translucent Canopy Shells + 10/20/30 m Radar Rings + Animated Spline`** (`BELOW` / `BAND` / `ABOVE` height-graded points, lock-free `60 Hz` render)
- **Bottom Row:** `Depth Perception (38 m) + Forward-Corridor Box & Threat Reticle` · `Nadir Patch + SAT-NCC Heatmap + Plain-English Anti-Spoof Guard (GPS vs CAM GAP, SPOOF METER, SPOOF ALARM LIMIT)` · `Baylands Overhead Orthomap (altitude-colored track + live ±45° FOV cone + red dashed spoofed GPS track + moving target ring) + Dynamic Elevation Profile w/ NOE Ref + 6-KPI Deck (CLOSED-LOOP VPS)`

### A/B Sensor Ablation: RGB-D Depth vs Single-RGB OpenVINO MiDaS v2.1 Small (CPU)

| Depth Source | Dist Flown | Impact | Crashes | 3D Obs Hits | EW Spoof | YOLO11s Lock | Closed-Loop Nav Err (p50) | SAT-NCC Err (p50) | Corr (p50) | Avg Speed | 3D A* Plan |
|---|:---:|:---:|:---:|:---:|:---:|:---:|---:|---:|---:|---:|---:|
| **`rgbd` v10.0** (60 FPS record) | **`1,280.1 m`** | **YES** | **`0`** | **`0`** (`4.36 m` clr) | **YES** | **YES** | **`0.55 m`** | **`2.55 m`** | **`0.55`** | **`10.18 m/s`** | `19.64 ms` |
| **`rgbd` v10.0** (30 Hz fail-fast) | **`1,327.2 m`** | **YES** | **`0`** | **`0`** (`4.79 m` clr) | **YES** | **YES** | **`0.97 m`** | `3.63 m` | **`0.58`** | **`10.19 m/s`** | `20.03 ms` |
| **`rgbd` v9.5.2** (open-loop VPS) | `1,230.7 m` | **YES** | **`0`** | **`0`** (`3.67 m` clr) | **YES** | **YES** | — | `2.85 m` | `0.69` | `10.79 m/s` | `21.79 ms` |
| **`mono_openvino`** (v9.3, MiDaS CPU) | `726.4 m` (timeout) | — | **`0`** | **`0`** (`2.61 m` clr) | **YES** | — | — | `23.58 m` | `0.29` | `3.24 m/s` | `19.64 ms` |

- **Baylands World & C++ Stack:** [build_baylands_world.py](tools/build_baylands_world.py), [baylands_mission.launch.py](ros2_ws/src/pursuit_bringup/launch/baylands_mission.launch.py), [vps_nav_filter.hpp](ros2_ws/src/pursuit_vps/include/pursuit_vps/vps_nav_filter.hpp) (exact `predict_delta`, uncertainty-gated 2-frame `SAT-NCC` fusion), [voxel_planner_3d.hpp](ros2_ws/src/pursuit_guidance/include/pursuit_guidance/voxel_planner_3d.hpp) (`79×79×32`, `RES=0.9 m`, DEM-anchored Z, `38 m` depth, `cam_pitch_rad=0.08`, Weighted `1.25×` A*, `MAX_EXPANSIONS=14000`, centripetal Catmull-Rom spline), [valley_planner_node.cpp](ros2_ws/src/pursuit_guidance/src/valley_planner_node.cpp) (lock-free `50 Hz` jerk-limited sim-dt control + moving target lead-pursuit + `MultiThreadedExecutor(5)` + `60 Hz` Hybrid LiDAR viz), [record_baylands_demo.py](tools/record_baylands_demo.py) (with `--fail-fast` early-abort & 15 s heartbeats; **56 / 56 unit tests passing** across `pursuit_vps` + `pursuit_guidance`).
- **Launch:** `ros2 launch pursuit_bringup baylands_mission.launch.py depth_source:=rgbd` (or `depth_source:=mono_openvino`).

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

## Mission Mode 2: Counter-UAV Air-to-Air Interceptor (v3.0)

![v3.0 Counter-UAV Air-to-Air Intercept Demo](docs/media/v3_cuav_demo.gif)

*Autonomous air-to-air intercept of a 3D-weaving `2.5 m` Shahed-style delta-wing UAV (`8.0 m/s`, `±2.0 m/s` vertical weave) achieving a **`1.90 m` 3D `SPLASH!`** direct fuselage collision.*

- **Interceptor & Sensor:** Dedicated baro-locked PX4 airframe `4098_gz_x500_interceptor` with an upward-tilted (`+12° UP`) `105°` FPV camera (`30 Hz`).
- **Detection:** Fast C++ `sky_detector` combining above-horizon sky-silhouette with below-horizon dark fuselage and orange nosecone masks.
- **3D State Estimation:** Header-only 6-state ENU **`AirTargetEKF`** fusing monocular bearing rays + wingspan-range (`2.5 m`) with anisotropic covariance, body-rate lag scaling, and chi-square (`d² > 16`) outlier gating (**25/25 `pursuit_localizer` unit tests**).
- **Guidance (A/B Switchable):** Zero-lag exact 3D collision-course + PN LOS-rate nulling (`guidance_mode:=pn3d`) with mild optical terminal vernier, compared head-to-head against pure optical PN (`guidance_mode:=optical`).

### Monte Carlo Guidance Benchmark (`pn3d` vs `optical`)

![Counter-UAV Guidance Benchmark](docs/media/cuav_pn3d_vs_optical.png)

| Scenario | Speed / Vz | Mode | SPLASH | Min 3D Miss (m) | Time (s) | EKF RMSE (m) |
|---|---:|---|:---:|---:|---:|---:|
| Nominal Weave | 8.0 / ±2.0 m/s | `pn3d` | YES | 2.44 | 20.5 | 14.58 |
| Nominal Weave | 8.0 / ±2.0 m/s | `optical` | YES | 2.49 | 18.1 | 11.54 |
| Fast Crossing | 11.0 / ±2.0 m/s | `pn3d` | NO | 16.70 | DNF | 17.89 |
| Fast Crossing | 11.0 / ±2.0 m/s | `optical` | NO | 5.40 | DNF | 23.33 |
| Aggressive 3D Weave | 9.5 / ±3.5 m/s | `pn3d` | NO | 6.00 | DNF | 18.29 |
| Aggressive 3D Weave | 9.5 / ±3.5 m/s | `optical` | NO | 7.40 | DNF | 11.55 |

---

## Mission Mode 3: 1-to-Many Cooperative Counter-UAV Swarm (v4.0)

![v4.0 1-to-Many Cooperative Counter-UAV Demo](docs/media/v4_swarm_demo.gif)

*One operator supervising **2 autonomous PX4 SITL interceptors** against a **2-Shahed weaving wave**: noisy acoustic/RF cueing → exact min-TTI assignment (`A1=S1 A2=S2`) → bearing-gated visual lock → **`2/2 DOUBLE SPLASH!`** (`UAV-1: 2.80 m`, `UAV-2: 2.94 m`) with neutralized targets plummeting out of the sky.*

- **Exact Min-TTI Allocator & Separation Bubble:** Header-only `swarm_allocator.hpp` (optimal Hungarian 1-to-1 assignment with `0.6 s` hysteresis, automatic teammate re-tasking, and `5.0 m` repulsive separation bubble).
- **Unit Tests:** **30 / 30 passing** (`pursuit_localizer` + `pursuit_guidance`).
- **Dual-PX4 SITL Stack:** Namespaced `px4 -i 0` (`uav1`) & `px4 -i 1` (`uav2`, `PX4_GZ_STANDALONE=1`), `20 Hz` FPV cameras, **zero `MAG #0` timeouts** on a 6-core laptop CPU.

---

## Mission Mode 4: Monocular Optical-Flow NOE Avoidance + Strike (v5.0)

![v5.0 Monocular Optical-Flow NOE Avoidance Demo](docs/media/v5_noe_demo.gif)

*Single forward RGB camera (`x500_noe`, **zero LiDAR, zero stereo depth**) weaving through a `160 m` tree-line & concrete-ruins slalom corridor at **`12.3 m/s` peak** (`9.66 m/s` avg, `12.57 s` transit) with **`COLLISIONS = 0`** (`min_clearance = 1.86 m`) into a direct **`IMPACT!`**.*

- **IMU Virtual-Horizon Stabilization:** `stabilize_horizon()` cancels roll/pitch before computing Farnebäck `160×120` optical flow (`4.6–7.9 ms` CPU), keeping the threat detector silent (`0.0`) in open sky.
- **Early ~28 m Lookahead + Coordinated Yaw:** Strictly above-horizon sky-column occupancy fused with translational flow (`y ∈ [17, 56]`), evade-side hysteresis, `14 m/s²` slew limit, and `±24°` yaw-steer curves into turns.
- **A/B Verified End-to-End:** Baseline (`enable_avoidance:=false`) slams straight into `pillar_1` (`x = 24 m`); NOE (`enable_avoidance:=true`) clears all 5 gates with **`0` collisions** and scores **`IMPACT!`** (`dist = 1.9 m`).
- **Unit Tests:** **36 / 36 passing** across `pursuit_localizer` + `pursuit_guidance`.

---

## Mission Mode 5: EW Spoof Guard & Comms-Cut Autonomy (v6.0)

![v6.0 EW Spoof Guard & Comms-Cut Autonomy Demo](docs/media/v6_ew_spoof_demo.gif)

*Real-time CUSUM GNSS integrity monitor (`ew_spoof_node`) comparing GNSS against visual/VPS odometry: detects `+4.0 m/s` meaconing drift in **`2.80 s`** and permanently latches **`VISUAL_VPS`** failover (`2.86 m` protected error vs **`73.17 m`** unguarded baseline), while flagging datalink loss (`comms_cut=1`) for autonomous terminal completion.*

---

## AEGIS Unified Web GCS & TrueType Tactical HUD

Zero-dependency dark-mode browser Ground Control Station (`tools/gcs_server.py`) with anti-aliased Pillow/OpenCV `LINE_AA` HUD rendering (`8.0 ms p50`), interactive pan/zoom/follow ENU radar, SVG artificial horizon, live ROS 2 DDS bridge across all 5 modes, mission launcher, replay gallery, and a live **Qualification** dashboard.

```bash
python3 tools/gcs_server.py --demo --port 8080   # instant offline preview -> http://localhost:8080
# Live ROS 2 DDS mode:
source /opt/ros/kilted/setup.bash && source ros2_ws/install/setup.bash
python3 tools/gcs_server.py --port 8080
```

---

## Multi-Condition Qualification Matrix (`498 / 505 PASS — 98.6%`)

![AEGIS Autonomy Qualification Report](docs/media/qualification_summary.png)

**Tier-1 C++ SIL (500 trials, exact production headers)** + **Tier-2 Real PX4+Gazebo & Live ROS 2 DDS (5 scenarios)**:

| Mode | Trials | Pass Rate | Highlights & Conditions Tested |
|---|---:|---:|---|
| **v2.1 Zero-GPS** | 100 | **93.0%** | Real Kehra orthomap: Daylight `25/25`, Dusk `25/25`, Haze/Fog `25/25`, Attitude+Cloud `18/25` |
| **v3.0 C-UAV** | 101 | **100.0%** | 100 SIL (`Nominal`, `Fast Crossing`, `Latency/Dropouts`, `Wind+3D Weave`) + live Gazebo **`2.91 m SPLASH!`** |
| **v4.0 Swarm** | 100 | **100.0%** | 2v2 `Nominal`, `Crossing`, `Noisy RF/Acoustic Cues`, `Asymmetric+Wind` (100% double-splash & sep) |
| **v5.0 NOE** | 102 | **100.0%** | 100 SIL (`Daylight`, `13–15 m/s`, `Dusk/Overcast/Fog`, `Wind`) + live Gazebo `12.0 m/s` (`0` cols) & `14.5 m/s` (`0` cols, `14.27 m` clr) |
| **v6.0 EW Spoof** | 102 | **100.0%** | 100 SIL (`60 s Jitter` 0 FA, `Ramps`, `Teleports`, `Spoof+Cut`) + live `ew_spoof_node` DDS (`3.89 s` ramp / `0.58 s` teleport) |

*Real bugs caught & fixed by this qualification suite:*
1. **Dusk/Overcast/Fog false obstacle walls (`v5.0 NOE`):** Hardcoded blue-sky rule `(B >= 185 && B-R >= 18)` caused `21/25` in Tier-1 dusk/fog. Replaced with an illumination-adaptive top-strip sky model in `noe_optical_flow.hpp` (`+2` regression gtests → **`25/25`**).
2. **High-speed `14.5 m/s` edge clip (`v5.0 NOE`):** Tier-2 Gazebo caught a `-0.1 m` clip (`cols=2`). Added `speed_scale` evade gain/slew + throttle-back during evasion in `noe_pilot_node.cpp` → **`cols=0`, `14.27 m` min clearance, `IMPACT!`**.
3. **Topic mismatch in live GCS/eval bridges:** Aligned subscribers to `/drone/ground_truth/pose`, `/aerial_target/ground_truth/pose`, `/cuav/target_odom`, and lowercase `comms_cut=1`.

```bash
python3 tools/qualification_suite.py --tier1   # 500-trial C++ SIL + report + chart
python3 tools/qualification_suite.py --all     # Tier-1 + Tier-2 PX4+Gazebo physics matrix
```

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
| **Localization (`pursuit_localizer`)** | Unit tests (`colcon test`) | **25 / 25 passing** *(4-state ground EKF + 6-state 3D air-to-air EKF & PN3D)* |
| **Guidance (`pursuit_guidance`)** | Unit tests + v1.0 arena trials | **10 / 10 gtest passing** *(allocator + sep bubble + horizon-stabilized NOE flow)* · **100%** v1.0 success |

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

### Run v3.0 Counter-UAV Air-to-Air Interceptor
```bash
source /opt/ros/kilted/setup.bash && source ros2_ws/install/setup.bash
# Default 6-state 3D EKF + zero-lag 3D collision-course PN (or guidance_mode:=optical)
ros2 launch pursuit_bringup cuav_intercept.launch.py guidance_mode:=pn3d

# Re-run automated 6-trial Monte Carlo benchmark (CSV + chart)
python3 tools/monte_carlo_cuav.py

# Record zero-rosbag 2x2 1080p C-UAV demo MP4 + GIF
python3 tools/record_cuav_demo.py docs/media/v3_cuav_demo.mp4 --gif docs/media/v3_cuav_demo.gif
```

### Run v4.0 1-to-Many Cooperative Swarm (2v2)
```bash
source /opt/ros/kilted/setup.bash && source ros2_ws/install/setup.bash
ros2 launch pursuit_bringup cuav_swarm.launch.py guidance_mode:=pn3d

# Record zero-rosbag 2x2 1080p 1-Operator Swarm Tactical Wall MP4 + GIF
python3 tools/record_swarm_demo.py docs/media/v4_swarm_demo.mp4 --gif docs/media/v4_swarm_demo.gif
```

### Run v5.0 Monocular Optical-Flow NOE Avoidance + Strike
```bash
source /opt/ros/kilted/setup.bash && source ros2_ws/install/setup.bash
# Fast combat NOE (12 m/s cruise, 0 collisions -> IMPACT!) or enable_avoidance:=false for A/B crash test
ros2 launch pursuit_bringup noe_strike.launch.py enable_avoidance:=true

# Record 2x2 1080p MP4 + GIF with automated collision, altitude & speed verification
python3 tools/record_noe_demo.py docs/media/v5_noe_demo.mp4 --gif docs/media/v5_noe_demo.gif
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
