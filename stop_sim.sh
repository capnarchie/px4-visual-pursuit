#!/usr/bin/env bash

echo "Cleaning up any running PX4 or Gazebo simulation processes..."
killall -9 px4 2>/dev/null || true
killall -9 gz 2>/dev/null || true
killall -9 ruby 2>/dev/null || true
pkill -9 -f "MicroXRCEAgent" 2>/dev/null || true

echo "Done. All simulation processes stopped."
