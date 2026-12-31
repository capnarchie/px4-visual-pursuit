#!/usr/bin/env bash
set -euo pipefail
mkdir -p models
if [[ ! -f models/midas_small.onnx ]]; then
  echo "Downloading MiDaS v2.1 Small ONNX..."
  curl -L -o models/midas_small.onnx \
    "https://github.com/isl-org/MiDaS/releases/download/v2_1/model-small.onnx"
fi
ls -lh models/midas_small.onnx
