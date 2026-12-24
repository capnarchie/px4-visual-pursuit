# Week 4: Realistic Gazebo Arena & C++ OpenVINO YOLO11n (FP32)

## Arena Upgrade (`pursuit.sdf`)
- Replaced the red box with official `OpenRobotics` Gazebo Fuel models vendored offline into `ros2_ws/src/pursuit_bringup/models/` (~3.3 MB total):
  - Moving target: `hatchback_red` (`target_car` on `/target/cmd_vel` and `/target/pose`)
  - Static distractors: `hatchback_blue`, `suv` (positioned at `(18.0, -7.5, 0.02)`), `pickup`
  - Occlusion props: concrete walls (`occlusion_wall_north`, `occlusion_wall_south`) and pillars (`pillar_blue`, `pillar_yellow`)
- Asphalt ground plane for realistic contrast with pretrained COCO weights.

## Model & Tensor Contract
- Source: off-the-shelf pretrained `yolo11n.pt` (no autolabeling or fine-tuning).
- Exported via [export_yolo_openvino.py](../tools/export_yolo_openvino.py) to static ONNX and OpenVINO IR FP32 (`models/yolo11n_416_fp32.xml` + `.bin`, IR v11, compatible with system OpenVINO 2024.6.0).
- **Input:** `images` — `[1, 3, 416, 416]` `float32` (RGB normalized `[0, 1]`, CHW, letterboxed)
- **Output:** `output0` — `[1, 84, 3549]` `float32` (`[cx, cy, w, h, 80 COCO scores]`)
- Filtered classes: COCO `car (2)`, `bus (5)`, `truck (7)`.

## Benchmark (Ryzen 5 4500U, CPU FP32)
Verified on `bags/bag_fuel_cars` (300 frames, `conf=0.35`, [verify_yolo_bag.py](../tools/verify_yolo_bag.py)):

| Metric | Value |
|---|---|
| Detection rate (frames w/ vehicle) | 49.0% (147 / 300) |
| Confidence (mean / min / max) | 0.56 / 0.35 / 0.85 |
| Inference latency (p50 / p95) | **21.0 ms / 34.0 ms** |
| Mean throughput | **43.1 FPS** |

## C++ Node (`pursuit_detector/src/yolo_detector.cpp`)
- Loads and compiles OpenVINO IR once at startup with `ov::hint::PerformanceMode::LATENCY`.
- **Single-slot latest-frame buffer:** subscriber overwrites `latest_msg_` under a mutex and wakes a dedicated worker thread, dropping stale frames to bound latency.
- **Pre-allocated buffers:** `letterbox_buf_`, `input_blob_`, and `candidates_` reused every frame.
- **Preprocessing:** uniform letterbox resize into gray `(114, 114, 114)` canvas + `cv::dnn::blobFromImage` (BGR→RGB, normalize `1/255.0`, HWC→CHW).
- **Postprocessing:** decodes `[1, 84, 3549]`, undoes letterbox scale/pad, clamps to image bounds, and runs custom class-agnostic greedy NMS (`compute_iou` + `run_nms`).
- **Telemetry:** live HUD bar on `/detector/debug_image` (`ms | FPS | dets`), rolling `p50/p95` console log every 2 s, and `/detector/latency_ms`.

## Launch Switch
```bash
ros2 launch pursuit_bringup pursuit.launch.py detector:=yolo pattern:=figure8 speed:=1.5
# Compare against Week 3 baseline:
ros2 launch pursuit_bringup pursuit.launch.py detector:=color pattern:=figure8 speed:=1.5
```
