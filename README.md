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

### Run Full Pursuit Simulation (Week 2)
Launch Gazebo, PX4 SITL, bridges, moving target in circle mode, and offboard hover with camera view:
```bash
source /opt/ros/kilted/setup.bash && source ros2_ws/install/setup.bash
ros2 launch pursuit_bringup pursuit.launch.py
```

### Dataset Recording & Replay
```bash
# Record a scenario (e.g. circle, figure8)
./record_scenario.sh bag_circle circle 1.0 20 2.5

# Replay bag with live camera viewer
./play_bag.sh bags/bag_circle

# Export any rosbag to MP4 video
python3 tools/bag_to_video.py bags/bag_circle
```

To cleanly stop all simulation processes:
```bash
./stop_sim.sh
```

---

## Documentation
- [Week 1: Environment Setup & Offboard Flight](docs/01-setup.md)
- [Week 2: World, Moving Target & Data Pipeline](docs/02-world-and-data.md)
- [Coordinate Frames & Transforms Reference](docs/frames.md)
- [Project Plan](portfolio_project_plan.md)
