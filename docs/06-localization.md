# Week 6: 3D Localization EKF, TF2 & RViz2 Radar

## Frame Chain
`PX4 Local (NED/FRD)` → `map (ENU)` → `base_link (FLU)` → `camera_link (+0.42 rad pitch)` → `camera_optical_frame (OpenCV)`

- `R_enu_ned` swaps North/East and flips Down → Up (`spawn_z = 0.2 m`).
- `R_frd_flu = diag(1, -1, -1)`.
- Camera mount: `t = (0.12, 0.03, 0.242) m`, downward pitch `+0.42 rad` around FLU `+Y` (left).
- `R_cam_opt` maps OpenCV optical `(X right, Y down, Z fwd)` into Gazebo/ROS camera `(X fwd, Y left, Z up)`.

## Ray-Plane Intersection (`pursuit_localizer/target_localizer.hpp`)
- Back-projects bbox center `(u, v)` through live `/camera/camera_info` intrinsics `K` (`fx ≈ 270, fy ≈ 270, cx = 320, cy = 240`).
- Intersects the rotated world-ENU ray with horizontal plane `z = target_z_height` (default `0.75 m`, hatchback body center).
- **Grazing-ray guard:** rejects shallow near-horizon rays (`ray_dir.z >= -0.05`) and out-of-range hits (`t < 0.5 m` or `t > 45.0 m`).

## 4-State ENU EKF (`GroundTargetEKF`)
- State: `[x, y, vx, vy]` in `map` (ENU).
- Measurement variance scales with range: `var = (base_meas_std * max(0.5, range / 10.0))^2`.
- **Track-ID reset:** resets EKF state, covariance, trail, and RMSE window when `/tracker/target` ID changes so switching targets never spikes velocity.
- **Outlier gating:** rejects single-frame jumps `> 6.0 m` on the same track ID.
- **Coasting:** predicts at 20 Hz with mild velocity damping (`×0.98`) through detection dropouts.

## Visualization (TF2 + RViz2)
- Broadcasts `map → base_link → camera_link → camera_optical_frame`.
- Preset [localizer.rviz](../ros2_ws/src/pursuit_localizer/rviz/localizer.rviz): auto-following `TopDownOrtho` 2D radar (`Target Frame: base_link`, `160 m × 160 m` grid).
- Markers on `/localizer/markers`: white `DRONE` arrow + trail, blue bearing ray, cyan `EKF` sphere + trail + 95% covariance ellipse (capped at `6 m`), green `GT` cube + trail, and live `R` / `Err` text.

## Supporting Fixes
- **`pursuit_tracker`:** added `target_class = "car"` lock filtering + `min_lock_area = 1500` so parked `truck` distractors (pickup/SUV) never steal the lock.
- **`pursuit_target_driver`:** added `start_delay_s = 17.0` (holds car at spawn through PX4 boot) and replaced drifting sinusoidal `figure8` with a true closed two-lobe loop (`±omega` for `2π / omega` s each).

## Verification
- **Unit tests (`colcon test`):** `test_localizer` `3/3` passing (`Px4NedToEnuHeadingEast`, `SyntheticProjectionRecoversExactGroundPoint`, `EkfConvergesAndCoastsThroughDropout`) and `test_sort_tracker` `7/7` passing (`10/10` total tests).
- **Live 35 s headless Gazebo run (`29–30 FPS`):**

| Segment | Range | Error | Rolling RMSE |
|---|---|---|---|
| Initial takeoff lock (`id=#1`) | `8.6 m` | `1.03 m` | `3.62 m` |
| Mid-chase (`id=#1`) | `14.3 m` | `2.55 m` | `1.51 m` |
| Pre-turn (`id=#1`) | `10.0 m` | `1.32 m` | `2.78 m` |
| Post-`SEARCH` re-acquire (`id=#15`) | `10.7 m` | **`0.58 m`** | **`1.28 m`** |
| Following loop (`id=#17`) | `13.6 m` | `1.85 m` | `1.75 m` |
