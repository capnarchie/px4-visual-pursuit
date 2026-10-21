#!/usr/bin/env bash
# Automated scenario recorder for pursuit rosbags
set -e

BAG_NAME=${1:-"bag_circle"}
PATTERN=${2:-"circle"}
SPEED=${3:-"1.0"}
DURATION=${4:-20}
ALTITUDE=${5:-"2.5"}

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=========================================================="
echo "Starting Scenario Recording:"
echo "  Bag:      ${BAG_NAME}"
echo "  Pattern:  ${PATTERN}"
echo "  Speed:    ${SPEED} m/s"
echo "  Altitude: ${ALTITUDE} m"
echo "  Duration: ${DURATION} s"
echo "=========================================================="

# 1. Clean up any previous runs
"${DIR}/stop_sim.sh"
sleep 2

# 2. Source ROS environments
source /opt/ros/kilted/setup.bash
source "${DIR}/ros2_ws/install/setup.bash"

# 3. Start launch in background
ros2 launch pursuit_bringup pursuit.launch.py \
  headless:=true \
  rqt:=false \
  pattern:="${PATTERN}" \
  speed:="${SPEED}" \
  altitude:="${ALTITUDE}" &
LAUNCH_PID=$!

echo "Waiting for PX4 & Gazebo startup and takeoff (14s)..."
sleep 14

# 4. Start rosbag recorder
echo "Starting recording for ${DURATION} seconds..."
"${DIR}/record_bag.sh" "${BAG_NAME}" &
RECORDER_PID=$!

# Wait for desired recording duration
sleep "${DURATION}"

# 5. Gracefully stop recorder with SIGINT so it flushes metadata.yaml
echo "Stopping recorder cleanly (SIGINT)..."
kill -INT "${RECORDER_PID}"
wait "${RECORDER_PID}" || true
sleep 2

# 6. Stop simulation
echo "Stopping simulation..."
kill "${LAUNCH_PID}" || true
"${DIR}/stop_sim.sh"

echo "=========================================================="
echo "Rosbag recording complete: bags/${BAG_NAME}"
echo "=========================================================="
ros2 bag info "${DIR}/bags/${BAG_NAME}"
