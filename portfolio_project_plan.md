# Portfolio Project: Vision-Based Target Tracking & Pursuit (Simulated Quadrotor)

**Goal:** A simulated quadrotor that detects, tracks, works out the 3D position of, and pursues a moving target **using only its onboard camera**. Written in C++ on ROS2, with measured latency.
**Hardware:** Ryzen 5 4500U laptop (Ubuntu 24.04 + ROS2 already installed). The RTX 2060 PC on Windows is used only for detector training, which is optional.
**Budget:** about 8–10 h/week for 10 weeks. Realistically expect 12. Falling behind is fine; skipping the "done means" checks is not.

---

## 0. What changed with the laptop (and why it's actually a better story)

| Before (RTX 2060) | Now (Ryzen 5 4500U, 15 W) |
|---|---|
| TensorRT on CUDA | **OpenVINO on CPU** (ONNX Runtime as fallback) |
| Lots of compute headroom | **Edge compute budget**, close to real drone onboard computers |
| — | Directly continues your Cleveron work (OpenVINO, INT8, low-power CPU) |

The pitch becomes: *"The whole perception and guidance loop runs in real time on a 15 W laptop CPU."* Drone and defense companies care about that, because their onboard compute is limited too.

> [!WARNING]
> **Laptop limits to plan around**
> - **RAM:** run `free -h`. With 16 GB you're fine. With 8 GB, build PX4 with `-j2`, close the browser while simulating, and add a swap file of 8 GB or more.
> - **Gazebo rendering on the Vega iGPU** is the bottleneck. Run headless (`HEADLESS=1`), use a camera of 640×480 or smaller at 15–30 Hz, and keep the world simple.
> - **Real-time factor below 1.0 is fine.** PX4 and Gazebo run in *lockstep*, and your nodes use `use_sim_time`, so the control loop stays consistent even when the simulation runs slower than real time. Measure **inference latency in wall-clock time** and **control behaviour in sim time**.
> - Benchmark **plugged in**, using the performance power profile. The 4500U throttles on battery.

---

## 1. Detection: pretrained or synthetic dataset? (Both, in that order. No manual labeling.)

1. **Week 3: no YOLO yet.** Paint the target bright red and detect it with an OpenCV colour threshold. This gets the full loop working without spending a week on ML.
2. **Week 4: try a pretrained COCO YOLO** (`yolo11n`, class `car`) on frames from your simulation. It may work. More likely it only half-works, because COCO is mostly side-on photos of real cars, while you have rendered cars seen **from above or at an angle, at a distance**.
3. **Measure it, don't guess.** To measure recall you need ground-truth boxes. You get them **for free from Gazebo**: you know the target's 3D pose, its size and the camera pose, so you project the 8 corners of the 3D bounding box into the image and take the enclosing 2D box. That is an **auto-labeling tool**, the same idea as your 1UP auto-label pipeline.
4. **Decision point:** if the pretrained model's recall at your pursuit distances is good enough (say ≥ 0.8), keep it. Otherwise **fine-tune on the auto-labeled synthetic data**. No hand-labeling either way.
5. **Training happens on the RTX 2060 under Windows** (Ultralytics runs natively on Windows with CUDA) or on free Google Colab. Copy the dataset over, train, and copy the `.pt` back. The laptop only runs inference.

> [!TIP]
> In interviews, "I generated a synthetic dataset with automatic ground-truth labels and showed a recall improvement from X to Y" is a stronger story than "I used pretrained YOLO". Synthetic data and sim-to-real are an active area in defense and drone work.

---

## 2. Stack

| Layer | Choice | Notes |
|---|---|---|
| OS | Ubuntu 24.04 (laptop) | already installed |
| Middleware | ROS2 **Jazzy** | check with `echo $ROS_DISTRO` |
| Simulator | **Gazebo Harmonic** | installed by the PX4 setup script; `ros-jazzy-ros-gz` for bridges |
| Flight stack | **PX4 SITL**, camera-equipped x500 model | ROS2 link via **uXRCE-DDS** agent + `px4_msgs` |
| Inference | **OpenVINO** C++ API (CPU, FP32 → INT8 via NNCF) | ONNX Runtime as fallback |
| Math | **Eigen** | `sudo apt install libeigen3-dev` |
| Vision | OpenCV (ships with ROS) + `cv_bridge` | |
| Tests/CI | gtest (`ament_cmake_gtest`), GitHub Actions, clang-format | |
| Tooling | Python for scripts (auto-label, training, eval, Monte Carlo) | runtime nodes in **C++** |

> [!IMPORTANT]
> **Version pinning.** `px4_msgs` must match your PX4 version. Check out the PX4 release branch (e.g. `release/1.xx`) and the **same-named branch** of `px4_msgs`. A mismatch causes silent "no data" bugs. Write the versions in your README.

---

## 3. Architecture

```mermaid
flowchart LR
    GZ["Gazebo Harmonic: world + moving target + x500 camera"] -->|"Image + CameraInfo"| DET["detector_node (C++, OpenVINO YOLO)"]
    DET -->|"Detection2DArray"| TRK["tracker_node (C++, Kalman + association)"]
    PX4["PX4 SITL"] -->|"VehicleOdometry"| LOC
    TRK -->|"Track"| LOC["localizer_node (C++, 3D EKF)"]
    LOC -->|"TargetState"| GUI["guidance_node (C++, state machine + PN)"]
    PX4 -->|"VehicleStatus, Odometry"| GUI
    GUI -->|"OffboardControlMode + TrajectorySetpoint"| PX4
    DRV["target_driver (moves target)"] -->|"cmd_vel"| GZ
    GZ -.->|"ground-truth poses"| EVAL["tools: auto-label, metrics, Monte Carlo"]
```

### Repo layout
```
px4-visual-pursuit/
├── src/
│   ├── pursuit_bringup/      # launch files, params, worlds, models (SDF)
│   ├── pursuit_msgs/         # Track.msg, TargetState.msg, GuidanceState.msg
│   ├── pursuit_target_driver/# moves target along scripted/random paths
│   ├── pursuit_detector/     # C++ colour detector (v0) + OpenVINO YOLO
│   ├── pursuit_tracker/      # C++ Kalman + association (+ gtest)
│   ├── pursuit_localizer/    # C++ EKF (+ gtest)
│   └── pursuit_guidance/     # C++ state machine + IBVS + PN
├── tools/                    # Python: autolabel, train, eval, monte_carlo, plots
├── docs/                     # design notes, one per week (interview prep!)
├── .github/workflows/ci.yml
└── README.md
```

---

## 4. Week-by-week, step by step

Each week has: **Steps**, **Done means** (the definition of done), **Pitfalls**, and **C++ topic** (what to study that week, matched to what you're building).

### Week 1: Environment + first offboard flight from C++
**Steps**
- [x] 1. Clone PX4 (release branch) with `--recursive`, then run `bash Tools/setup/ubuntu.sh`.
- [x] 2. Test the sim with the GUI once: `make px4_sitl gz_x500`. In the `pxh>` shell, run `commander takeoff`, then `commander land`.
- [x] 3. Find the camera-equipped variant: `ls Tools/simulation/gz/models/` (`x500_mono_cam`). Run it and confirm camera topic appears in `gz topic -l`.
- [x] 4. Build and run the **Micro XRCE-DDS Agent**: `MicroXRCEAgent udp4 -p 8888`.
- [x] 5. Create ROS 2 workspace (`ros2_ws`), clone `px4_msgs`, `px4_ros_com`, and build.
- [x] 6. Check data arrives: `ros2 topic list | grep fmu`, `ros2 topic echo /fmu/out/vehicle_odometry`.
- [x] 7. Inspect the **`offboard_control`** C++ example from `px4_ros_com`.
- [x] 8. Write **your own** node (`offboard_square.cpp`) typed by you: take off to 5 m, fly a 10 m square, land.
- [x] 9. `git init`, push to GitHub, and write `docs/01-setup.md` with your exact versions and the commands that worked.

**Done means:** your own C++ node flies a square, and the repo is on GitHub.
**Pitfalls**
- **PX4 uses NED/FRD; ROS uses ENU/FLU.** In NED, up is *negative z*, so `z = -5` means 5 m altitude. This frame confusion will bite you every week, so write the conventions down in `docs/frames.md` now.
- PX4 topics need **best-effort QoS** on your subscribers. Copy the QoS from the example.
- Offboard mode requires setpoints streaming **before** you switch modes and **continuously at more than 2 Hz**, or PX4 fails over to a safe mode.
- Some topic names carry a version suffix in newer PX4 (e.g. `vehicle_status_v1`). Trust `ros2 topic list`, not old tutorials.

**C++ topic:** classes, constructors, RAII, `std::shared_ptr` (all of `rclcpp` uses it), headers vs source files, CMake basics (`ament_cmake`).

---

### Week 2: World, moving target, camera bridge, ground truth, rosbags
**Steps**
- [x] 1. Create `pursuit_bringup/worlds/pursuit.sdf`: a flat ground plane, sun, and a **target car model** (any simple box car, or a Gazebo Fuel vehicle model). Colour it bright red for week 3.
- [x] 2. Add the **`VelocityControl`** system plugin to the target so it moves when it receives a `cmd_vel` twist. Add a **`PosePublisher`** system for ground-truth pose.
- [x] 3. Launch PX4 with your world (PX4 accepts a world name through an env var such as `PX4_GZ_WORLD`; check your release's docs for how custom worlds are found).
- [x] 4. **Bridges** (`ros_gz_bridge` with a YAML config in `pursuit_bringup`): camera image + camera_info (Gazebo → ROS), target cmd_vel (ROS → Gazebo), target pose (Gazebo → ROS). Find exact topic names with `gz topic -l`.
- [x] 5. **Lower the camera load:** copy the x500 camera model into your package and set 640×480 at 20–30 Hz.
- [x] 6. Write `pursuit_target_driver` (C++): path modes `circle`, `figure8`, `random_walk` with ROS parameters for speed and radius.
- [x] 7. Write one launch file that starts the agent, PX4 (headless), bridges, target driver and RViz/`rqt_image_view`.
- [x] 8. **Record rosbags** (`ros2 bag record` of image, camera_info, drone odometry, target pose). You'll replay these for detector work later without running the sim.

**Done means:** a single `ros2 launch` gives you a drone hovering while a red car drives a figure-8, with the camera image showing in `rqt_image_view`. At least 3 rosbags recorded.
**Pitfalls:** check that the image actually renders headless on the iGPU (Mesa/EGL). If it's black or empty, try running with the GUI once. Pose topics give the target's pose in the **Gazebo world frame (ENU)**, while PX4 odometry is in a **local NED frame** with its origin at the spawn point. Write the transform down.
**C++ topic:** lambdas and callbacks, `std::function`, ROS2 parameters, timers.

---

### Week 3: End-to-end v0 (colour detector + visual servoing)
**Steps**
1. `pursuit_detector` v0: subscribe to the image, `cv_bridge` → `cv::Mat`, HSV threshold, largest contour, bounding box. Publish `vision_msgs/Detection2DArray`.
2. `pursuit_guidance` v1: state machine `TAKEOFF → SEARCH → TRACK`.
   - **SEARCH:** slow yaw rotation at fixed altitude.
   - **TRACK (IBVS):** pixel error from image centre → PID → yaw rate and forward/lateral velocity. Hold altitude. Keep the target box at a target size, which acts as a stand-in for distance.
3. Make the gains ROS parameters and tune live with `ros2 param set`.
4. Screen-record the Gazebo GUI, or render camera frames with an overlay, to make **GIF v0**.

**Done means:** 🎯 **the drone finds the red car and follows it around the figure-8**, even if badly. Put GIF v0 in the README. *This is the most important milestone: from here on you're improving something that works.*
**Pitfalls:** use velocity setpoints (`TrajectorySetpoint.velocity`, with position set to NaN) and **clamp** them. Rate-limit yaw. If the target leaves the frame, go to SEARCH and don't freeze.
**C++ topic:** references vs pointers, `const`-correctness, passing `cv::Mat` efficiently (it's reference-counted).

---

### Week 4: Auto-labeling tool + pretrained YOLO evaluation (decision point)
**Steps**
1. `tools/autolabel.py`: read rosbags and synchronize image + camera_info + drone pose + target pose by timestamp. Project the 8 corners of the target's 3D box with the camera intrinsics and extrinsics, take the min/max box, and write **YOLO-format labels**. Drop frames where the target is off-screen or tiny.
2. Visual sanity check: draw the projected boxes on 50 random frames. If they're offset, your camera mount transform or frame convention is wrong (back to `docs/frames.md`).
3. Generate a dataset by recording more bags: varied altitudes (5–30 m), distances, target speeds and lighting. **Remove the red paint** and use a realistic car texture. Aim for about 2–5k images, split by **bag, not frame**, to avoid leakage.
4. Evaluate pretrained `yolo11n.pt` (Ultralytics, Python, fine for tooling): mAP@0.5 and **recall vs distance** plot.
5. Write `docs/04-detector-decision.md` with the numbers and your decision.

**Done means:** you have an auto-labeled dataset, a recall-vs-distance plot, and a written decision.
**Pitfalls:** timestamp sync. Use sim time consistently. Gazebo's camera frame convention differs from the optical frame (z-forward) used by OpenCV projection. This is the #1 bug here.
**C++ topic:** (Python week) read ahead: move semantics, `std::vector` memory layout, `reserve`.

---

### Week 5: Fine-tune (if needed) + export + INT8 quantization
**Steps**
1. On the RTX 2060 (Windows) or Colab, fine-tune `yolo11n` on your dataset. Start from COCO weights, imgsz 416 or 320 (faster on CPU), about 50 epochs. Log runs.
2. Compare against pretrained on the **same test bags**: recall vs distance, before and after.
3. Export to ONNX (static input shape) and convert to OpenVINO IR (FP32).
4. **INT8 post-training quantization** with OpenVINO **NNCF**, using about 300 calibration images from your train set. Check the mAP drop.
5. Quick Python benchmark on the laptop: FP32 vs INT8 at 320/416/640 (`benchmark_app` ships with OpenVINO).

**Done means:** you have the IR models (FP32 + INT8), a before/after recall plot, and a first latency table.
**Pitfalls:** don't tune on the test bags. Fix the input size: dynamic shapes are slower on CPU.
**C++ topic:** move semantics, `std::unique_ptr`, why you avoid copies in a 30 Hz loop.

---

### Week 6: C++ OpenVINO detector node + latency instrumentation
**Steps**
1. `pursuit_detector` YOLO mode: load the IR model **once** at startup, compile for CPU with a latency performance hint.
2. Preprocessing in C++: letterbox resize, BGR→RGB, normalize, HWC→CHW (or OpenVINO's `PrePostProcessor` API).
3. Postprocessing in C++: decode the output tensor, confidence filter, **write NMS yourself** (it's an interview favourite), and undo the letterbox scaling.
4. **Latency instrumentation:** stamp each stage (image header stamp → preprocessing → inference → post-processing → publish). Publish timings on a debug topic and log p50/p95.
5. Use a **single-slot "latest frame" buffer**: if inference is slower than the camera, drop old frames rather than queueing them. Queueing makes latency grow without limit.
6. Benchmark script → `docs/06-benchmarks.md` table: model × precision × input size → FPS, p50/p95 latency, mAP.
7. *(Optional)* The same model through TensorRT on the RTX 2060 as a comparison column. This makes the TensorRT entry on your CV defensible.

**Done means:** the C++ YOLO node replaces the colour detector and the loop from week 3 still works. You have the benchmark table.
**Pitfalls:** don't allocate in the hot loop (reuse buffers). Run inference in a separate callback group or thread so the ROS executor isn't blocked.
**C++ topic:** threads, `std::mutex`, `std::atomic`, ROS2 callback groups and executors, the cost of allocation.

---

### Week 7: Multi-object tracker + unit tests + CI
**Steps**
1. `pursuit_tracker`: SORT-style tracker.
   - Kalman filter state `[cx, cy, w, h, vx, vy, vw, vh]`, constant velocity, written with **Eigen**.
   - Association using an IoU cost matrix + Hungarian algorithm (write it yourself or a greedy fallback first).
   - Track lifecycle: tentative → confirmed (N hits) → lost (M misses) → deleted.
   - Publish the **primary target track** with a stable ID.
2. Add **distractors** to the world (2–3 other cars) to test identity switches.
3. **gtest:** KF predict/update maths, IoU, association edge cases, lifecycle.
4. **GitHub Actions:** `ros:jazzy` container → `colcon build` + `colcon test`. Add a clang-format check.

**Done means:** tracking survives 1–2 s occlusions and distractors without switching ID, and CI is green (badge in README).
**Pitfalls:** tuning process vs measurement noise. Log the innovation and plot it.
**C++ topic:** templates (Eigen is template-heavy), `auto`, unit-testing structure.

---

### Week 8: 3D localization EKF ("where is the target in the world?")
**Steps**
1. Geometry: pixel → normalized camera ray (intrinsics) → rotate with the camera mount and drone attitude → **world-frame bearing ray**.
2. **v1 ground-plane intersection:** the target is on the ground (z = 0), so intersect the ray with the plane. That gives a 3D position immediately.
3. **v2 EKF:** state `[x, y, vx, vy]` (ground target). The measurement is either the ground-plane point or, better, the **bearing angles** themselves (a proper nonlinear EKF update with a Jacobian). It predicts through detection dropouts.
4. Evaluate against Gazebo ground truth: position RMSE vs range, and velocity error.
5. gtest the projection maths with synthetic cases (known pose → known pixel → recovered point).

**Done means:** the RMSE vs range plot is in `docs/08-localization.md`, and the EKF keeps estimating through 1 s detection gaps.
**Pitfalls:** frames again. Watch the attitude quaternion order (PX4 is `w,x,y,z`; Eigen's constructor is also `w,x,y,z` but its storage is `x,y,z,w`). Time-align the drone pose to the **image timestamp**, not "now".
**C++ topic:** Eigen geometry (`Quaterniond`, `Isometry3d`), numerical stability.

---

### Week 9: Guidance v2 (proportional navigation) + Monte Carlo
**Steps**
1. Full state machine: `TAKEOFF → SEARCH → ACQUIRE → TRACK → PURSUE → LOST → SEARCH`, with timeouts and transition logic. Publish the state on a topic.
2. **PURSUE with proportional navigation:** acceleration command = N × closing velocity × line-of-sight rate (N ≈ 3–5), using the EKF's target state. Convert to velocity setpoints with limits. Keep IBVS as a fallback when the EKF is uncertain.
3. Define success, e.g. "drone within 3 m horizontal of the target for 2 s", or an intercept-point criterion.
4. `tools/monte_carlo.py`: N runs (start with 20, aim for 50+) with randomized target path, speed, start offset and distractors. Relaunch the sim per run (or reset poses) and log the outcome, time to intercept, and lost-track events.
5. Robustness sweeps: add artificial latency (delay node, 0/50/100/200 ms) and image noise. Plot success rate against each.

**Done means:** a success-rate table + latency-vs-success plot, with PN compared against plain IBVS.
**Pitfalls:** the laptop is slow, so run Monte Carlo overnight, headless. Make every run reproducible (random seed per run, logged).
**C++ topic:** state machine design (enum class + switch, or a small state pattern), `std::chrono`.

---

### Week 10: Polish and publish
**Steps**
1. **Demo video, 30–60 s:** split screen with the Gazebo view on one side and the drone camera on the other (boxes, track ID, state, latency overlay).
2. **README:** GIF at the top, a one-line pitch, a headline numbers table (latency p95, success rate, RMSE), architecture diagram, how to run (single launch command), versions, and a "design decisions" section linking `docs/`.
3. Clean up: clang-format, remove dead code, tag release `v1.0`.
4. LinkedIn post with the video.
5. Update the CVs (bullet below) and add the repo link.
6. **Interview rehearsal:** for each node, explain out loud in 2 minutes what it does, why you chose that approach, what broke, and what you'd do with more time.

**Done means:** a stranger can clone, launch and see it work, and you can defend every line.

---

## 5. Rules for using LLMs
> [!IMPORTANT]
> - **Allowed:** explaining concepts, reviewing your code, debugging error messages, writing Python tooling, CMake boilerplate.
> - **Type it yourself:** NMS, Kalman filter, Hungarian/association, EKF + Jacobians, projection maths, PN guidance, the state machine.
> - **Test:** if an interviewer points at any line, you can explain it *and* say what you'd change.

## 6. Outputs to put on the CV
**Selected Projects, listed first, once finished:**
> **Vision-Based Target Pursuit (PX4, ROS2, C++)**: Camera-only detect–track–localize–pursue pipeline for a simulated quadrotor, running in real time on a **15 W laptop CPU**: INT8 OpenVINO YOLO (**X ms p95**) fine-tuned on **auto-labeled synthetic data** (recall **A → B**), Kalman tracking, EKF 3D localization (**Y m RMSE**), proportional-navigation guidance; **Z% success** over N Monte Carlo runs.
