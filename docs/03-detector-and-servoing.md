# Week 3: Colour Detector & Visual Servoing (End-to-End v0)

This document details the architecture, design choices, control theory, and pitfalls encountered during the implementation of Week 3: the initial closed-loop monocular pursuit baseline.

---

## 1. System Architecture

```text
[ Camera Sensor ] (640x480 @ 30 Hz)
       │
       ▼ /camera/image_raw
[ pursuit_detector ] (OpenCV HSV Segmentation & Contours)
       │
       ├──► /detector/debug_image (HUD Overlay with BBox & Centroid)
       ▼ /detector/detections (vision_msgs/Detection2DArray)
[ pursuit_guidance ] (FSM: TAKEOFF -> SEARCH -> TRACK)
       │
       ▼ /fmu/in/trajectory_setpoint (Velocity & Yawspeed in NED)
[ PX4 Autopilot SITL ] (Offboard Position & Rate Controllers)
```

---

## 2. Components Built

### A. Colour Detector Node (`pursuit_detector/src/color_detector.cpp`)
- **Memory Management & cv::Mat**: Implemented zero-copy bridge conversions (`cv_bridge::toCvShare`) and passed images via `const cv::Mat&` to preserve memory bandwidth in a 30 Hz loop.
- **Dual-Range HSV Thresholding**: Red wraps around $0^\circ$ and $180^\circ$ in OpenCV HSV space. Extracted both lower red ($[0, 15]$) and upper red ($[165, 180]$) masks and combined them via bitwise OR.
- **Morphological Filtering**: Removed noise artifacts using `cv::MORPH_OPEN` and filled internal target holes using `cv::MORPH_CLOSE`.
- **Target Selection**: Queried external contours via `cv::findContours`, evaluated pixel area with `cv::contourArea`, and extracted the largest bounding box satisfying `min_area`.
- **Debug Visualizer**: Rendered green bounding boxes and red centroid targets on `/detector/debug_image`.

### B. Pursuit Guidance Node (`pursuit_guidance/src/guidance_node.cpp`)
- **State Machine (`FlightState`)**: Strongly typed `enum class` preventing implicit integer conversions:
  - `TAKEOFF`: Commands position hold $(0, 0, -2.5\,\text{m})$ until altitude threshold is met.
  - `SEARCH`: Rotates in place at $\omega_{\text{search}}$ to sweep the horizon if target is lost.
  - `TRACK`: Engages Image-Based Visual Servoing (IBVS).
- **Quaternion to Heading Math**:
  $$\psi = \operatorname{atan2}\left(2(wz + xy),\, 1 - 2(y^2 + z^2)\right)$$
- **Image-Based Visual Servoing (IBVS)**:
  - *Horizontal Pixel Error $\rightarrow$ Yaw Rate*:
    $$e_x = \frac{c_x - c_{x,\text{center}}}{c_{x,\text{center}}}, \quad \dot{\psi} = k_{p,\text{yaw}} \cdot e_x$$
  - *Area Error $\rightarrow$ Forward Velocity*:
    $$e_{\text{area}} = \frac{A_{\text{desired}} - A_{\text{target}}}{A_{\text{desired}}}, \quad v_{x,\text{body}} = k_{p,\text{vel}} \cdot e_{\text{area}}$$
- **Body-to-World NED Projection**:
  $$v_{\text{North}} = v_{x,\text{body}} \cos(\psi) - v_{y,\text{body}} \sin(\psi)$$
  $$v_{\text{East}}  = v_{x,\text{body}} \sin(\psi) + v_{y,\text{body}} \cos(\psi)$$

### C. Dynamic Target Driver (`pursuit_target_driver/src/target_driver.cpp`)
- Added **`evasive`** (speed bursts and multi-frequency harmonic jinks) and **`zigzag`** (rapid slalom weaving) patterns to challenge the tracker beyond circular and figure-8 paths.

---

## 3. Key Pitfalls & Solutions

1. **PX4 Offboard Yaw vs. Yawspeed Conflict:**
   - *Problem:* `px4_msgs::msg::TrajectorySetpoint` default-initializes `sp.yaw = 0.0f`. PX4's offboard controller prioritizes absolute yaw over `sp.yawspeed` whenever `sp.yaw` is finite. The drone stayed locked facing North ($0^\circ$) and ignored all IBVS yaw rate commands.
   - *Solution:* Explicitly assigned `sp.yaw = NAN` when commanding visual servoing yaw speed in `TRACK` and `SEARCH` states.

2. **ROS 2 Time Source Subtraction Crash:**
   - *Problem:* `rclcpp::Time` default-constructs with `RCL_SYSTEM_TIME` (source 1), whereas `node->now()` uses `RCL_ROS_TIME` (source 2). Subtracting uninitialized detection timestamps caused an uncaught `std::runtime_error: can't subtract times with different time sources [1 != 2]`, aborting `guidance_node` on startup.
   - *Solution:* Initialized `last_detection_time_` with `this->now()` in the constructor and guarded the timeout calculation with `if (target_detected_)`.

3. **Takeoff in Velocity Mode vs. Position Hold:**
   - *Problem:* Streaming velocity setpoints with $X/Y = \text{NaN}$ on the ground caused arming drift.
   - *Solution:* Used discrete position setpoints $(0, 0, z_{\text{target}})$ during `TAKEOFF`, transitioning to velocity setpoints only once airborne.

4. **Distant Detection Thresholds:**
   - *Problem:* As the car pulled away, bilinear anti-aliasing in Gazebo blended red pixels with the grey ground, lowering saturation below 120 and dropping contour area below 200 pixels.
   - *Solution:* Widened hue bounds, lowered $S_{\min}$ to 70, and decreased `min_area` from 200 to 40 pixels.

---

## 4. How to Reproduce Week 3 Baseline

```bash
# 1. Launch full pursuit stack (simulation + detector + guidance + rqt HUD)
ros2 launch pursuit_bringup pursuit.launch.py pattern:=figure8 speed:=1.5

# 2. Automated GIF generation pipeline
./generate_v0_gif.sh figure8 1.5 15 2.5
```
