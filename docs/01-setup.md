# Week 1: Environment Setup & First Offboard Flight

## 1. Overview
In Week 1, we set up the core robotics and simulation toolchain on Ubuntu 24.04 LTS (Noble), verified communication bridging between ROS 2 and PX4 SITL via Micro-XRCE-DDS, and authored a custom C++ offboard node commanding a multi-waypoint square trajectory.

---

## 2. Software Versions & Pinned Stack

| Component | Version | Installation Method |
|---|---|---|
| **OS** | Ubuntu 24.04 LTS (`noble`) | Native |
| **ROS 2** | ROS 2 Kilted Kaiju (`ROS_DISTRO=kilted`) | `/opt/ros/kilted` |
| **Gazebo** | Gazebo Harmonic (`gz-sim 8.15.0`) | Open Robotics Apt Repo (`packages.osrfoundation.org`) |
| **PX4 Autopilot** | v1.15.2 | Built from source (`make px4_sitl gz_x500_mono_cam`) |
| **Micro-XRCE-DDS Agent** | 3.0.1 (`MicroXRCEAgent`) | Built from source, installed to `/usr/local/bin` |
| **OpenVINO** | 2024.6.0 (C++ Runtime) | Intel Apt Repo (`apt.repos.intel.com`) |
| **Eigen** | 3.4.0 (`libeigen3-dev`) | System Apt |
| **Compiler** | GCC / G++ 13.3.0 | System Apt |

---

## 3. Architecture & Topics Verified

```
[ Gazebo Harmonic: gz_x500_mono_cam ]
      ▲                    │
      │ lockstep / sim     │ /camera (gz.msgs.Image)
      ▼                    ▼
[ PX4 SITL ]       [ ros_gz_bridge / view_camera.py ]
      ▲
      │ uORB (UDP 8888)
      ▼
[ MicroXRCEAgent ]
      ▲
      │ ROS 2 DDS
      ▼
[ drone_control: offboard_square ]
      - /fmu/in/offboard_control_mode
      - /fmu/in/trajectory_setpoint
      - /fmu/in/vehicle_command
      - /fmu/out/vehicle_odometry
```

---

## 4. Key Commands Executed

### Step A: Terminal 1 — Start the DDS Bridge
```bash
MicroXRCEAgent udp4 -p 8888
```

### Step B: Terminal 2 — Start Gazebo Simulation
```bash
cd PX4-Autopilot
make px4_sitl gz_x500_mono_cam
```

### Step C: Terminal 3 — Build and Run Custom Flight Node
```bash
cd ros2_ws
source /opt/ros/kilted/setup.bash
colcon build --packages-select drone_control
source install/setup.bash
ros2 run drone_control offboard_square
```

---

## 5. Lessons Learned & Pitfalls Avoided

1. **Coordinate Systems (NED vs ENU):**
   PX4 SITL setpoints expect **NED** (North-East-Down). An altitude of 5 meters corresponds to **`Z = -5.0`**.
2. **Quality of Service (QoS):**
   PX4 publishers output on sensor QoS (Best Effort). Subscribers in ROS 2 must use `rclcpp::SensorDataQoS()` to match.
3. **Offboard Heartbeat Requirement:**
   `OffboardControlMode` must stream continuously at $\ge 2\text{ Hz}$ before and during offboard flight mode, or the flight controller fails over to a failsafe mode.
4. **Clean Shutdown (`ksim`):**
   Gazebo background lockstep processes can orphan on simple `Ctrl+C`. Added `ksim` alias (`./stop_sim.sh`) for clean process termination.
