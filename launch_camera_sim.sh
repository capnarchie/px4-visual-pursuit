#!/usr/bin/env bash
set -e

# Cleanup on exit
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT

WORKSPACE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== Sourcing ROS 2 and workspace ==="
source /opt/ros/kilted/setup.bash
if [ -f "$WORKSPACE_DIR/ros2_ws/install/setup.bash" ]; then
    source "$WORKSPACE_DIR/ros2_ws/install/setup.bash"
fi

echo "=== Starting ROS 2 <-> Gazebo Bridge ==="
ros2 run ros_gz_bridge parameter_bridge \
    /camera@sensor_msgs/msg/Image@gz.msgs.Image \
    /camera_info@sensor_msgs/msg/CameraInfo@gz.msgs.CameraInfo &
BRIDGE_PID=$!

echo "=== Launching rqt_image_view GUI ==="
ros2 run rqt_image_view rqt_image_view /camera &
VIEWER_PID=$!

echo "=== Starting PX4 SITL with x500_mono_cam ==="
cd "$WORKSPACE_DIR/PX4-Autopilot"
make px4_sitl gz_x500_mono_cam
