# PX4 Visual Pursuit: Vision-Based Target Tracking (Simulated Quadrotor)

[![CI](https://github.com/capnarchie/px4-visual-pursuit/actions/workflows/ci.yml/badge.svg)](https://github.com/capnarchie/px4-visual-pursuit/actions/workflows/ci.yml)

An autonomous simulated quadrotor that detects, tracks, and pursues ground targets using onboard monocular vision. Developed in C++ on ROS 2 with PX4 Autopilot SITL and Gazebo Harmonic.

---

## Autonomous Visual Pursuit (Baseline v0)

![Week 3 Baseline Pursuit](docs/media/v0_pursuit.gif)

*Autonomous end-to-end pursuit: the drone takes off into Offboard mode, acquires the red target vehicle via OpenCV HSV segmentation, and pursues it along a figure-8 trajectory using Image-Based Visual Servoing (IBVS).*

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

### Run Autonomous Pursuit Simulation (Week 3)
Launch PX4 SITL, Gazebo, moving target, C++ color detector, and autonomous IBVS guidance node:
```bash
source /opt/ros/kilted/setup.bash && source ros2_ws/install/setup.bash
# Run with evasive pattern (or pattern:=figure8 / circle / zigzag)
ros2 launch pursuit_bringup pursuit.launch.py pattern:=evasive speed:=1.8
```

### Record Scenarios & Generate GIF
```bash
# Automated GIF generator for Week 3 visual pursuit
./generate_v0_gif.sh figure8 1.5 15 2.5

# Record custom scenario
./record_scenario.sh bag_figure8 figure8 1.5 20 2.5

# Replay bag with live camera viewer
./play_bag.sh bags/bag_figure8

# Export any rosbag to MP4 video or GIF
python3 tools/bag_to_video.py bags/bag_figure8 output.mp4
python3 tools/bag_to_video.py bags/bag_figure8 output.gif --topic /detector/debug_image
```

To cleanly stop all simulation processes:
```bash
./stop_sim.sh
```

---

## Documentation
- [Week 1: Environment Setup & Offboard Flight](docs/01-setup.md)
- [Week 2: World, Moving Target & Data Pipeline](docs/02-world-and-data.md)
- [Week 3: Colour Detector & Visual Servoing (v0)](docs/03-detector-and-servoing.md)
- [Coordinate Frames & Transforms Reference](docs/frames.md)
- [Project Plan](portfolio_project_plan.md)
