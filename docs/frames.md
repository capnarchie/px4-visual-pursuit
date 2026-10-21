# Coordinate Frames & Transforms Reference

This document formalizes the coordinate frames, conventions, and transformations used throughout the PX4 visual pursuit system.

---

## 1. Frame Conventions

| Frame | Origin | +X | +Y | +Z | Used By |
|---|---|---|---|---|---|
| **Gazebo World (ENU)** | World origin $(0,0,0)$ | East | North | Up | Target pose (`/target/ground_truth/pose`), landmarks |
| **PX4 Local (NED)** | Drone takeoff spawn point | North | East | Down | Drone state & odometry (`/fmu/out/vehicle_odometry`) |
| **Drone Body (FRD)** | Drone center of mass | Forward | Right | Down | PX4 internal body rates, actuators |
| **Drone Body (FLU)** | Drone center of mass | Forward | Left | Up | ROS 2 standard robotics body frame |
| **Camera Sensor (Gazebo)** | Camera lens center | Forward (optical axis) | Left | Up | Gazebo sensor pose definition |
| **Camera Optical (OpenCV)** | Camera image plane | Right | Down | Forward (depth) | 2D/3D projection, YOLO, OpenCV intrinsics |

---

## 2. Transformations

### A. PX4 Local (NED) $\leftrightarrow$ Gazebo World (ENU)

Given spawn position $P_0 = (X_0, Y_0, Z_0)$ in Gazebo (where $Z_0 \approx 0.2\,\text{m}$ on helipad):

$$
\begin{pmatrix} X_{Gazebo} \\ Y_{Gazebo} \\ Z_{Gazebo} \end{pmatrix} = 
\begin{pmatrix} 0 & 1 & 0 \\ 1 & 0 & 0 \\ 0 & 0 & -1 \end{pmatrix}
\begin{pmatrix} X_{NED} \\ Y_{NED} \\ Z_{NED} \end{pmatrix} +
\begin{pmatrix} X_0 \\ Y_0 \\ Z_0 \end{pmatrix}
$$

$$
X_{Gazebo} = Y_{NED} + X_0, \quad Y_{Gazebo} = X_{NED} + Y_0, \quad Z_{Gazebo} = -Z_{NED} + Z_0
$$

### B. Yaw Angle Mapping

- **PX4 Yaw $\psi_{NED}$:** $0$ rad is due North. Positive yaw turns clockwise (East).
- **Gazebo Yaw $\psi_{Gazebo}$:** $0$ rad is due East. Positive yaw turns counter-clockwise (North).

$$\psi_{Gazebo} = \frac{\pi}{2} - \psi_{NED}$$

> **Key takeaway:** To face the target car situated at East ($+X$ in Gazebo), the drone must command $\psi_{NED} = +\frac{\pi}{2} \approx 1.5708\,\text{rad}$.

---

### C. Camera Mount Offset & Pitch

The monocular camera is rigidly mounted to `base_link` with a downward pitch:
- Translation: `(0.12, 0.03, 0.242)` meters relative to drone body.
- Pitch: $+0.42\,\text{rad}$ ($\approx 24^\circ$ downward tilt around body Y).

```xml
<pose relative_to="base_link">0.12 0.03 0.242 0 0.42 0</pose>
```

At $Z = 2.5\,\text{m}$ hover altitude, this downward pitch centers ground targets at horizontal distance $D \approx 5.8\,\text{m}$ directly on the camera optical center.
