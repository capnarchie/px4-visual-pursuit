#!/usr/bin/env bash
# Helper script to record pursuit rosbags with proper QoS overrides
set -e

BAG_NAME=${1:-"bag_$(date +%Y%m%d_%H%M%S)"}
OUTPUT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/bags/${BAG_NAME}"
QOS_CONFIG="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/ros2_ws/src/pursuit_bringup/config/qos_overrides.yaml"

source /opt/ros/kilted/setup.bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/ros2_ws/install/setup.bash"

echo "=============================================="
echo "Recording pursuit rosbag to: ${OUTPUT_DIR}"
echo "Topics:"
echo "  - /camera/image_raw"
echo "  - /camera/camera_info"
echo "  - /fmu/out/vehicle_odometry (PX4 best-effort QoS)"
echo "  - /target/ground_truth/pose"
echo "  - /clock"
echo "Press Ctrl+C when finished recording."
echo "=============================================="

mkdir -p "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/bags"

exec ros2 bag record \
  --storage-preset-profile zstd_fast \
  --topics \
  /camera/image_raw \
  /camera/camera_info \
  /detector/debug_image \
  /detector/detections \
  /fmu/out/vehicle_odometry \
  /target/ground_truth/pose \
  /clock \
  --qos-profile-overrides-path "${QOS_CONFIG}" \
  -o "${OUTPUT_DIR}" "${@:2}"
