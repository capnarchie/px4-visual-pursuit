#!/usr/bin/env bash
# Record Week 3 visual pursuit scenario and generate GIF v0 for README
set -e

PATTERN=${1:-"figure8"}
SPEED=${2:-"1.5"}
DURATION=${3:-15}
ALTITUDE=${4:-"2.5"}

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BAG_NAME="bag_v0_pursuit"
OUTPUT_GIF="${DIR}/docs/media/v0_pursuit.gif"

echo "=========================================================="
echo "Generating Week 3 GIF v0 (Closed-Loop Visual Pursuit):"
echo "  Pattern:    ${PATTERN}"
echo "  Speed:      ${SPEED} m/s"
echo "  Duration:   ${DURATION} s"
echo "  Output GIF: ${OUTPUT_GIF}"
echo "=========================================================="

# Remove previous bag if exists
rm -rf "${DIR}/bags/${BAG_NAME}"

# Record scenario
"${DIR}/record_scenario.sh" "${BAG_NAME}" "${PATTERN}" "${SPEED}" "${DURATION}" "${ALTITUDE}"

# Convert bag to GIF using detector debug image (showing bbox + centroid)
echo "Converting bag to animated GIF..."
source /opt/ros/kilted/setup.bash
python3 "${DIR}/tools/bag_to_video.py" \
  "${DIR}/bags/${BAG_NAME}" \
  "${OUTPUT_GIF}" \
  --topic /detector/debug_image \
  --fps 20

echo "=========================================================="
echo "GIF v0 generation complete!"
ls -lh "${OUTPUT_GIF}"
echo "=========================================================="
