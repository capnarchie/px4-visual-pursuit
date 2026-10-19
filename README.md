# PX4 Visual Pursuit: Vision-Based Target Tracking (Simulated Quadrotor)

An autonomous simulated quadrotor that detects, tracks, and pursues ground targets using onboard monocular vision. Developed in C++ on ROS 2 with PX4 Autopilot SITL and Gazebo Harmonic.

---

## System Overview

```text
[ Gazebo Harmonic: Scene + Target + Camera ]
                    │
                    ▼ /camera
        [ OpenVINO YOLO Detection ]
                    │
                    ▼ Bounding Boxes
       [ 3D Estimation & Kalman Tracker ]
                    │
                    ▼ Trajectory Setpoint
           [ PX4 Autopilot SITL ]
```

## Quick Start

### Prerequisites
- Ubuntu 24.04 LTS
- ROS 2 Kilted / Jazzy
- Gazebo Harmonic
- PX4 Autopilot SITL & Micro-XRCE-DDS Agent

### Build Workspace
```bash
cd ros2_ws
source /opt/ros/kilted/setup.bash
colcon build
source install/setup.bash
```

### Run Simulation & Offboard Square Mission
In three separate terminals:
```bash
# Terminal 1: DDS Agent
MicroXRCEAgent udp4 -p 8888

# Terminal 2: PX4 Simulation
cd PX4-Autopilot && make px4_sitl gz_x500_mono_cam

# Terminal 3: Flight Node
source /opt/ros/kilted/setup.bash && source ros2_ws/install/setup.bash
ros2 run drone_control offboard_square
```

To cleanly stop all simulation processes:
```bash
./stop_sim.sh
```

---

## Documentation
- [Week 1: Environment Setup & Offboard Flight](docs/01-setup.md)
- [Project Plan](portfolio_project_plan.md)
