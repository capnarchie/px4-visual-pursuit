#!/usr/bin/env bash
# Plays a rosbag and automatically opens rqt_image_view to watch the video
set -e

BAG_PATH=${1:-"bags/bag_circle"}

source /opt/ros/kilted/setup.bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/ros2_ws/install/setup.bash"

echo "=============================================="
echo "Playing rosbag: ${BAG_PATH}"
echo "Launching rqt_image_view..."
echo "=============================================="

# Launch image viewer in background
ros2 run rqt_image_view rqt_image_view /camera/image_raw &
VIEWER_PID=$!

sleep 1.5

# Play bag in loop so you can inspect playback continuously
echo "Playing bag (press Ctrl+C in this terminal to stop)..."
ros2 bag play "${BAG_PATH}" --loop "${@:2}" || true

kill "${VIEWER_PID}" 2>/dev/null || true
