# Week 2: Simulation World, Moving Target & Data Pipeline

This document details the architecture, design choices, and pitfalls encountered during the implementation of Week 2.

---

## 1. Components Built

### A. Gazebo Simulation World (`pursuit.sdf`)
- **Flat ground plane** with checkerboard grid for visual odometry texture.
- **Green Helipad:** Centered at $(0, 0, 0.005)$ for takeoff and landing reference.
- **Red Target Car:** Spawned at $(6.0, 0, 0.2)$. Uses:
  - `gz::sim::systems::VelocityControl` listening on `/target/cmd_vel`.
  - `gz::sim::systems::PosePublisher` publishing ground truth on `/target/pose` at 30 Hz.
  - White roof marker to provide clear visual orientation.
- **Landmark Pillars:** Blue pillar at $(10, 6, 1.5)$, Yellow pillar at $(10, -6, 1.5)$ providing depth and scale cues.

### B. ROS 2 - Gazebo Bridges (`ros_gz_bridge.yaml`)
1. `/camera` (`gz.msgs.Image`) $\rightarrow$ `/camera/image_raw` (`sensor_msgs/msg/Image`)
2. `/camera_info` (`gz.msgs.CameraInfo`) $\rightarrow$ `/camera/camera_info` (`sensor_msgs/msg/CameraInfo`)
3. `/target/cmd_vel` (`geometry_msgs/msg/Twist`) $\rightarrow$ `/target/cmd_vel` (`gz.msgs.Twist`)
4. `/target/pose` (`gz.msgs.Pose`) $\rightarrow$ `/target/ground_truth/pose` (`geometry_msgs/msg/PoseStamped`)
5. `/clock` (`gz.msgs.Clock`) $\rightarrow$ `/clock` (`rosgraph_msgs/msg/Clock`)

### C. Target Driver Node (`pursuit_target_driver`)
- C++ node publishing velocity setpoints at 20 Hz to `/target/cmd_vel`.
- Supports patterns: `circle` ($v = \text{speed}$, $\omega = \text{turn\_rate}$), `figure8` ($\omega = \text{turn\_rate} \cdot \sin(0.4t)$).

### D. Offboard Hover Node (`drone_control/src/offboard_hover.cpp`)
- Ascends and stabilizes at configurable altitude (default $2.5\,\text{m}$).
- Commands heading `yaw = 1.5708` ($90^\circ$ East) to point drone camera directly at the car circle trajectory.

---

## 2. Key Pitfalls & Solutions

1. **PX4 Best-Effort QoS in Rosbags:**
   - *Problem:* `ros2 bag record` uses Reliable QoS by default. DDS fails compatibility check against PX4's Best-Effort publishers, silently recording 0 odometry messages.
   - *Solution:* Created `qos_overrides.yaml` specifying `reliability: best_effort` for `/fmu/out/vehicle_odometry`.

2. **Frame Conventions (NED vs ENU):**
   - *Problem:* Drone camera at yaw 0 faced North ($+Y_{Gazebo}$), while the car was at East ($+X_{Gazebo}$), putting the car $90^\circ$ outside the camera FOV.
   - *Solution:* Commanded $\psi_{NED} = \frac{\pi}{2}$ ($90^\circ$ East). See [`docs/frames.md`](frames.md).

3. **Rosbag File Size Optimization:**
   - *Problem:* Raw uncompressed image bags ballooned to over 3.6 GB in seconds.
   - *Solution:* Enabled MCAP with Zstandard chunk compression (`--storage-preset-profile zstd_fast`), reducing size to ~11–13 MB per run with zero frame loss.

---

## 3. How to Reproduce

```bash
# 1. Run full simulation
ros2 launch pursuit_bringup pursuit.launch.py

# 2. Record a custom dataset
./record_scenario.sh my_dataset circle 1.0 20 2.5

# 3. Play back dataset with viewer
./play_bag.sh bags/bag_circle
```
