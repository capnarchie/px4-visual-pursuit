#!/usr/bin/env python3
"""Build the v9.0 PX4 Baylands 1.2 km Unified Autonomy world & reference maps.

Uses OpenRobotics/models/baylands (151 MB artist-built park, downloaded to Fuel cache).
Outputs:
  - maps/baylands_dem.bin           Binary float32 ground elevation grid (exact from .DAE)
  - maps/baylands_topo.png          Semantic overhead map from exact .DAE geometry
  - maps/baylands_ortho_ref.jpg     Authentic overhead orthomosaic captured from Gazebo ogre2
  - maps/baylands_meta.json         Bounds, m_per_px, 1.2+ km waypoint circuit, convoy goal
  - ros2_ws/src/pursuit_bringup/worlds/baylands_mission.sdf
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import re
import struct
import subprocess
import tempfile
import time

import cv2
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
MAPS_DIR = REPO_ROOT / "maps"
BRINGUP_DIR = REPO_ROOT / "ros2_ws" / "src" / "pursuit_bringup"
WORLDS_DIR = BRINGUP_DIR / "worlds"
OUT_WORLD = WORLDS_DIR / "baylands_mission.sdf"
PX4_DIR = REPO_ROOT / "PX4-Autopilot"

# Exact park transform matching PX4 baylands.sdf:
#   world include pose: (205, 155, -1) + internal model pose: (0, 0, -1.3)
PARK_TX, PARK_TY, PARK_TZ = 205.0, 155.0, -2.3

# Coverage bounds in ENU meters (centered cleanly around Baylands trails, pond, hills, parking lot)
X_MIN, X_MAX = -180.0, 560.0   # 740 m East-West
Y_MIN, Y_MAX = -220.0, 300.0   # 520 m North-South
DEM_NX, DEM_NY = 149, 105      # 5.0 m grid spacing

# 1.24 km multi-waypoint Baylands circuit starting at (0, 0), ending at the open NW parking lot convoy
WAYPOINTS_XY = [
    [0.0, 0.0],
    [122.0, 25.0],
    [265.0, -105.0],
    [415.0, -90.0],
    [455.0, 55.0],
    [340.0, 175.0],
    [170.0, 195.0],
    [35.0, 150.0],
    [-95.0, 82.0],   # Real paved NW Baylands parking lot (ParkingMarkings/Asphalt)
]
GOAL_X, GOAL_Y = WAYPOINTS_XY[-1][0], WAYPOINTS_XY[-1][1]


def find_baylands_dir() -> pathlib.Path:
    root = pathlib.Path.home() / ".gz/fuel/fuel.gazebosim.org/openrobotics/models/baylands"
    if not root.is_dir():
        raise FileNotFoundError(f"Baylands Fuel model not found at {root}. Run gz fuel download first.")
    versions = sorted([p for p in root.iterdir() if p.is_dir() and p.name.isdigit()], key=lambda p: int(p.name))
    return versions[-1]


def parse_dae_nodes(path: pathlib.Path) -> list[tuple[str, np.ndarray]]:
    txt = path.read_text(encoding="utf-8", errors="ignore")
    geoms: dict[str, np.ndarray] = {}
    for m in re.finditer(r'<geometry[^>]*id="([^"]+)"[^>]*>(.*?)</geometry>', txt, re.S):
        gid, body = m.group(1), m.group(2)
        fa = re.search(r'<float_array[^>]*id="[^"]*(?:position|pos)[^"]*"[^>]*>([^<]+)</float_array>', body, re.I)
        if not fa:
            continue
        arr = np.fromstring(fa.group(1), sep=" ", dtype=np.float32)
        if arr.size >= 9 and arr.size % 3 == 0:
            geoms[gid] = arr.reshape(-1, 3)

    nodes: list[tuple[str, np.ndarray]] = []
    vs = txt[txt.find("<library_visual_scenes>"):]
    for m in re.finditer(r'<node[^>]*name="([^"]+)"[^>]*>(.*?)</node>', vs, re.S):
        name, body = m.group(1), m.group(2)
        mat_m = re.search(r"<matrix[^>]*>([^<]+)</matrix>", body)
        ig = re.search(r'<instance_geometry[^>]*url="#([^"]+)"', body)
        if not ig or ig.group(1) not in geoms:
            continue
        M = np.eye(4, dtype=np.float64)
        if mat_m:
            vals = np.fromstring(mat_m.group(1), sep=" ", dtype=np.float64)
            if vals.size == 16:
                M = vals.reshape(4, 4)
        pts = geoms[ig.group(1)].astype(np.float64)
        hom = np.hstack([pts, np.ones((len(pts), 1))])
        wpts = (hom @ M.T)[:, :3]
        wpts[:, 0] += PARK_TX
        wpts[:, 1] += PARK_TY
        wpts[:, 2] += PARK_TZ
        nodes.append((name, wpts.astype(np.float32)))
    return nodes


def build_dem_and_topo(baylands_dir: pathlib.Path) -> tuple[np.ndarray, np.ndarray]:
    media = baylands_dir / "media"
    ground_pts = []
    tree_pts = []
    bldg_pts = []
    road_pts = []
    water_pts = []
    asphalt_pts = []
    obs_raw = []

    for fn in ("baylands_01.DAE", "baylands_02.DAE", "baylands_03.DAE"):
        p = media / fn
        if not p.is_file():
            continue
        for name, wpts in parse_dae_nodes(p):
            nl = name.lower()
            if fn in ("baylands_01.DAE", "baylands_02.DAE") or any(k in nl for k in ("leaves", "bark")):
                # Subsample dense tree vertices for fast semantic map & 1m 3D obstacle cloud
                tree_pts.append(wpts[::12])
                obs_raw.append(wpts[::4])
            elif any(k in nl for k in ("murkywater",)):
                water_pts.append(wpts)
            elif any(k in nl for k in ("asphalt", "parking")):
                asphalt_pts.append(wpts)
                ground_pts.append(wpts)
            elif any(k in nl for k in ("road", "dirtpath", "sidewalk", "curb")):
                road_pts.append(wpts)
                ground_pts.append(wpts)
            elif any(k in nl for k in ("grass", "sand", "concrete")):
                ground_pts.append(wpts)
            elif any(k in nl for k in ("metal_roof", "rustymetal", "metal")):
                bldg_pts.append(wpts)
                obs_raw.append(wpts)
            elif "picnictable" in nl:
                obs_raw.append(wpts[::2])

    g = np.vstack(ground_pts)
    # Bin ground vertices to DEM grid (take 25th percentile per cell so curbs/berms don't bias low ground)
    ix = np.clip(((g[:, 0] - X_MIN) / (X_MAX - X_MIN) * (DEM_NX - 1)).astype(np.int32), 0, DEM_NX - 1)
    iy = np.clip(((g[:, 1] - Y_MIN) / (Y_MAX - Y_MIN) * (DEM_NY - 1)).astype(np.int32), 0, DEM_NY - 1)
    dem = np.full((DEM_NY, DEM_NX), np.nan, dtype=np.float32)
    buckets: dict[int, list[float]] = {}
    for i in range(0, len(g), 2):
        key = int(iy[i]) * DEM_NX + int(ix[i])
        buckets.setdefault(key, []).append(float(g[i, 2]))
    for key, vals in buckets.items():
        r, c = divmod(key, DEM_NX)
        dem[r, c] = float(np.percentile(vals, 30))

    # Fill empty cells via nearest-neighbor distance transform
    valid = np.isfinite(dem)
    fallback_z = float(np.nanmedian(dem))
    if not valid.any():
        dem[:] = -1.5
    else:
        from scipy.ndimage import distance_transform_edt
        _, inds = distance_transform_edt(~valid, return_indices=True)
        dem = dem[tuple(inds)]
    dem = cv2.GaussianBlur(dem, (5, 5), 1.1).astype(np.float32)
    print(f"[DEM] Baylands DEM built ({DEM_NX}x{DEM_NY}): Z=[{dem.min():.2f}, {dem.max():.2f}]m, fallback={fallback_z:.2f}m")

    # Export exact 1.0 m voxel-downsampled 3D ground-truth obstacle point cloud (trees/buildings/pavilions)
    if obs_raw:
        op = np.vstack(obs_raw)
        in_box = (op[:, 0] >= X_MIN) & (op[:, 0] <= X_MAX) & (op[:, 1] >= Y_MIN) & (op[:, 1] <= Y_MAX)
        op = op[in_box]
        oix = np.clip(((op[:, 0] - X_MIN) / (X_MAX - X_MIN) * (DEM_NX - 1)).astype(np.int32), 0, DEM_NX - 1)
        oiy = np.clip(((op[:, 1] - Y_MIN) / (Y_MAX - Y_MIN) * (DEM_NY - 1)).astype(np.int32), 0, DEM_NY - 1)
        gz_at = dem[oiy, oix]
        op = op[op[:, 2] > (gz_at + 1.0)]
        obs_vox = np.unique(np.round(op).astype(np.int16), axis=0).astype(np.float32)
        obs_path = MAPS_DIR / "baylands_obs_pts.npy"
        np.save(obs_path, obs_vox)
        from scipy.spatial import cKDTree
        kt = cKDTree(obs_vox)
        d_take, _ = kt.query([0.0, 0.0, float(dem_sample(dem, 0.0, 0.0)) + 5.8])
        d_goal, _ = kt.query([GOAL_X, GOAL_Y, float(dem_sample(dem, GOAL_X, GOAL_Y)) + 5.8])
        print(f"[OBS] Saved {obs_path} ({len(obs_vox)} 1.0m 3D obstacle pts | clr takeoff={d_take:.1f}m, goal={d_goal:.1f}m)")

    # Render semantic overhead topo map (1480x1040 -> 0.5 m/px)
    TW, TH = 1480, 1040
    topo = np.full((TH, TW, 3), (38, 68, 42), dtype=np.uint8)  # deep park grass BGR

    def to_px(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        px = np.clip(((pts[:, 0] - X_MIN) / (X_MAX - X_MIN) * (TW - 1)).astype(np.int32), 0, TW - 1)
        py = np.clip(((Y_MAX - pts[:, 1]) / (Y_MAX - Y_MIN) * (TH - 1)).astype(np.int32), 0, TH - 1)
        return px, py

    # Subtle elevation shading on background
    z_ns = np.flipud(cv2.resize(dem, (TW, TH), interpolation=cv2.INTER_LINEAR))
    z_norm = np.clip((z_ns - dem.min()) / max(0.5, float(dem.max() - dem.min())), 0.0, 1.0)
    topo[:, :, 0] = np.clip(30 + z_norm * 24, 0, 255).astype(np.uint8)
    topo[:, :, 1] = np.clip(56 + z_norm * 42, 0, 255).astype(np.uint8)
    topo[:, :, 2] = np.clip(32 + z_norm * 32, 0, 255).astype(np.uint8)

    # Stamp water, asphalt, roads, trees, buildings
    if water_pts:
        px, py = to_px(np.vstack(water_pts))
        if len(px) >= 4:
            # Fill bounding box of main pond softly using polygon hull
            cv2.fillConvexPoly(topo, cv2.convexHull(np.column_stack([px, py])), (95, 68, 36))
    if asphalt_pts:
        for arr in asphalt_pts:
            px, py = to_px(arr)
            if len(px) >= 3:
                for i in range(len(px)):
                    cv2.circle(topo, (int(px[i]), int(py[i])), 14, (74, 76, 80), -1)
    if road_pts:
        for arr in road_pts:
            px, py = to_px(arr)
            for i in range(0, len(px), 2):
                cv2.circle(topo, (int(px[i]), int(py[i])), 4, (112, 118, 122), -1)
    if tree_pts:
        tp = np.vstack(tree_pts)
        px, py = to_px(tp)
        for i in range(0, len(px), 3):
            cv2.circle(topo, (int(px[i]), int(py[i])), 2, (28, 92, 34), -1)
    if bldg_pts:
        bp = np.vstack(bldg_pts)
        px, py = to_px(bp)
        for i in range(0, len(px), 2):
            cv2.circle(topo, (int(px[i]), int(py[i])), 3, (165, 168, 178), -1)

    return dem, topo


def dem_sample(dem: np.ndarray, x: float, y: float) -> float:
    fx = max(0.0, min(DEM_NX - 1.001, (x - X_MIN) / (X_MAX - X_MIN) * (DEM_NX - 1)))
    fy = max(0.0, min(DEM_NY - 1.001, (y - Y_MIN) / (Y_MAX - Y_MIN) * (DEM_NY - 1)))
    ix, iy = int(fx), int(fy)
    tx, ty = fx - ix, fy - iy
    v00, v10 = float(dem[iy, ix]), float(dem[iy, ix + 1])
    v01, v11 = float(dem[iy + 1, ix]), float(dem[iy + 1, ix + 1])
    return (v00 * (1 - tx) + v10 * tx) * (1 - ty) + (v01 * (1 - tx) + v11 * tx) * ty


def write_dem_binary(dem: np.ndarray, path: pathlib.Path) -> None:
    with path.open("wb") as fh:
        fh.write(struct.pack("<ii", DEM_NX, DEM_NY))
        fh.write(struct.pack("<dddd", X_MIN, X_MAX, Y_MIN, Y_MAX))
        fh.write(dem.astype(np.float32).tobytes())


def write_baylands_world(dem: np.ndarray, baylands_dir: pathlib.Path) -> float:
    gz_models = (BRINGUP_DIR / "models").resolve().as_posix()
    bl_media = (baylands_dir / "media").resolve().as_posix()
    z0 = dem_sample(dem, 0.0, 0.0)
    zg = dem_sample(dem, GOAL_X, GOAL_Y)
    # Check convoy neighbor heights
    p1x, p1y = GOAL_X + 10.0, GOAL_Y - 5.0
    p2x, p2y = GOAL_X - 9.0, GOAL_Y + 6.5

    sdf = f"""<?xml version="1.0" encoding="UTF-8"?>
<sdf version="1.9">
  <world name="baylands_mission">
    <physics type="ode">
      <max_step_size>0.004</max_step_size>
      <real_time_factor>1.0</real_time_factor>
      <real_time_update_rate>250</real_time_update_rate>
    </physics>
    <plugin name="gz::sim::systems::Physics" filename="gz-sim-physics-system"/>
    <plugin name="gz::sim::systems::UserCommands" filename="gz-sim-user-commands-system"/>
    <plugin name="gz::sim::systems::SceneBroadcaster" filename="gz-sim-scene-broadcaster-system"/>
    <plugin name="gz::sim::systems::Contact" filename="gz-sim-contact-system"/>
    <plugin name="gz::sim::systems::Imu" filename="gz-sim-imu-system"/>
    <plugin name="gz::sim::systems::AirPressure" filename="gz-sim-air-pressure-system"/>
    <plugin name="gz::sim::systems::Magnetometer" filename="gz-sim-magnetometer-system"/>
    <plugin name="gz::sim::systems::ApplyLinkWrench" filename="gz-sim-apply-link-wrench-system"/>
    <plugin name="gz::sim::systems::NavSat" filename="gz-sim-navsat-system"/>
    <plugin name="gz::sim::systems::Sensors" filename="gz-sim-sensors-system">
      <render_engine>ogre2</render_engine>
    </plugin>
    <gravity>0 0 -9.8</gravity>
    <magnetic_field>6e-06 2.3e-05 -4.2e-05</magnetic_field>
    <atmosphere type="adiabatic"/>
    <scene>
      <ambient>0.78 0.80 0.84 1</ambient>
      <background>0.58 0.75 0.92 1</background>
      <grid>false</grid>
      <sky>
        <clouds>true</clouds>
      </sky>
      <shadows>false</shadows>
    </scene>
    <light name="sunUTC" type="directional">
      <pose>0 0 500 0 0 0</pose>
      <cast_shadows>false</cast_shadows>
      <intensity>1.25</intensity>
      <direction>0.18 0.45 -0.87</direction>
      <diffuse>0.96 0.94 0.88 1</diffuse>
      <specular>0.22 0.22 0.22 1</specular>
    </light>
    <!-- Fast analytic ground plane so ODE runs at 1.0x real-time instead of colliding 1.4M DAE triangles -->
    <model name="baylands_ground_plane">
      <static>true</static>
      <pose>0 0 {z0:.2f} 0 0 0</pose>
      <link name="link">
        <collision name="c">
          <geometry><plane><normal>0 0 1</normal><size>1400 1400</size></plane></geometry>
        </collision>
      </link>
    </model>
    <!-- Full-fidelity local OpenRobotics/models/baylands visuals (no 1.4M-tri ODE collision stall) -->
    <model name="park">
      <pose>205 155 -2.3 0 0 0</pose>
      <static>true</static>
      <link name="body">
        <visual name="v1">
          <geometry><mesh><uri>file://{bl_media}/baylands_01.DAE</uri></mesh></geometry>
        </visual>
      </link>
      <link name="body2">
        <visual name="v2">
          <geometry><mesh><uri>file://{bl_media}/baylands_02.DAE</uri></mesh></geometry>
        </visual>
      </link>
      <link name="body3">
        <visual name="v3">
          <geometry><mesh><uri>file://{bl_media}/baylands_03.DAE</uri></mesh></geometry>
        </visual>
      </link>
    </model>
    <include>
      <uri>https://fuel.gazebosim.org/1.0/OpenRobotics/models/Coast Water</uri>
      <name>coast_water</name>
      <pose>205 155 -3.0 0 0 0</pose>
    </include>
    <spherical_coordinates>
      <surface_model>EARTH_WGS84</surface_model>
      <world_frame_orientation>ENU</world_frame_orientation>
      <latitude_deg>37.412173071650805</latitude_deg>
      <longitude_deg>-121.998878727967</longitude_deg>
      <elevation>38</elevation>
    </spherical_coordinates>
    <!-- Target Fuel vehicle convoy parked in NW Baylands asphalt lot -->
    <include>
      <name>target_red</name>
      <uri>file://{gz_models}/hatchback_red</uri>
      <pose>{GOAL_X:.2f} {GOAL_Y:.2f} {zg + 0.05:.2f} 0 0 0.25</pose>
      <static>true</static>
    </include>
    <include>
      <name>escort_pickup</name>
      <uri>file://{gz_models}/pickup</uri>
      <pose>{p1x:.2f} {p1y:.2f} {dem_sample(dem, p1x, p1y) + 0.05:.2f} 0 0 0.12</pose>
      <static>true</static>
    </include>
    <include>
      <name>escort_suv</name>
      <uri>file://{gz_models}/suv</uri>
      <pose>{p2x:.2f} {p2y:.2f} {dem_sample(dem, p2x, p2y) + 0.05:.2f} 0 0 2.95</pose>
      <static>true</static>
    </include>
    <include>
      <uri>model://x500_valley</uri>
      <name>x500_valley_0</name>
      <pose>0 0 {z0 + 0.28:.2f} 0 0 0</pose>
    </include>
  </world>
</sdf>
"""
    WORLDS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_WORLD.write_text(sdf, encoding="utf-8")
    print(f"[WORLD] Wrote {OUT_WORLD} (takeoff_z={z0:.2f}m, goal_z={zg:.2f}m)")
    return z0


def capture_ortho_from_gazebo(dem: np.ndarray) -> bool:
    """Launch a quick headless Gazebo world with a nadir ortho camera grid to capture
    an authentic top-down Baylands reference map (maps/baylands_ortho_ref.jpg)."""
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
    from sensor_msgs.msg import Image
    from cv_bridge import CvBridge

    # 2x2 nadir cameras covering X in [-180, 560] (740m), Y in [-220, 300] (520m)
    # Each tile = 370m x 260m. With HFOV=1.5708 (90 deg), W=740, H=520:
    #   tan(45 deg) = 1.0 -> alt = half_width = 185.0 m!
    # Vertical ground span = 2 * 185 * (520/740) = 260.0 m exact!
    cx_list = [X_MIN + 185.0, X_MIN + 555.0]
    cy_list = [Y_MAX - 130.0, Y_MAX - 390.0]  # top row (North), bottom row (South)
    z_cam = 185.0
    cam_models = []
    topics = []
    bridge_args = []
    for r, cy in enumerate(cy_list):
        for c, cx in enumerate(cx_list):
            tname = f"ortho_r{r}_c{c}"
            topics.append((r, c, f"/{tname}"))
            bridge_args.append(f"/{tname}@sensor_msgs/msg/Image[gz.msgs.Image")
            # Nadir camera: rotate +90 deg about Y (pitch=+1.5708) and -90 deg about X?
            # Wait: standard Gazebo camera points +X with +Z up, so pitch=+1.5708 points -Z (down),
            # with image UP pointing +X (East). Add yaw=+1.5708 so image UP points +Y (North) & RIGHT points +X (East)!
            cam_models.append(f"""
    <model name="{tname}_m"><static>true</static><pose>{cx:.1f} {cy:.1f} {z_cam:.1f} 0 1.5707963 1.5707963</pose>
      <link name="l">
        <sensor name="{tname}_s" type="camera">
          <always_on>true</always_on>
          <update_rate>2</update_rate>
          <topic>{tname}</topic>
          <camera>
            <horizontal_fov>1.5707963</horizontal_fov>
            <image><width>740</width><height>520</height><format>R8G8B8</format></image>
            <clip><near>1.0</near><far>600.0</far></clip>
          </camera>
        </sensor>
      </link>
    </model>""")

    ortho_sdf = f"""<?xml version="1.0" encoding="UTF-8"?>
<sdf version="1.9"><world name="baylands_ortho">
  <plugin name="gz::sim::systems::Sensors" filename="gz-sim-sensors-system"><render_engine>ogre2</render_engine></plugin>
  <plugin name="gz::sim::systems::SceneBroadcaster" filename="gz-sim-scene-broadcaster-system"/>
  <scene><ambient>0.82 0.84 0.88 1</ambient><background>0.58 0.75 0.92 1</background><grid>false</grid><shadows>false</shadows></scene>
  <light name="sun" type="directional"><pose>0 0 500 0 0 0</pose><cast_shadows>false</cast_shadows><intensity>1.2</intensity><direction>0.15 0.35 -0.92</direction><diffuse>0.98 0.96 0.92 1</diffuse></light>
  <include><uri>https://fuel.gazebosim.org/1.0/OpenRobotics/models/baylands</uri><name>park</name><pose>205 155 -1 0 0 0</pose></include>
  <include><uri>https://fuel.gazebosim.org/1.0/OpenRobotics/models/Coast Water</uri><name>coast_water</name><pose>205 155 -3.0 0 0 0</pose></include>
  {''.join(cam_models)}
</world></sdf>"""

    with tempfile.NamedTemporaryFile("w", suffix=".sdf", delete=False) as tf:
        tf.write(ortho_sdf)
        tmp_sdf = tf.name

    print("[ORTHO] Capturing authentic 1480x1040 Baylands orthomosaic from Gazebo ogre2...", flush=True)
    gz_proc = subprocess.Popen(
        ["gz", "sim", "-s", "-r", "--headless-rendering", tmp_sdf],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
    )
    br_proc = subprocess.Popen(
        ["ros2", "run", "ros_gz_bridge", "parameter_bridge"] + bridge_args,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
    )

    got: dict[tuple[int, int], np.ndarray] = {}
    rclpy.init()
    node = Node("baylands_ortho_capturer")
    cv_br = CvBridge()
    qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)

    for r, c, top in topics:
        def _make_cb(rr, cc):
            def _cb(msg):
                if (rr, cc) not in got:
                    try:
                        got[(rr, cc)] = cv_br.imgmsg_to_cv2(msg, "bgr8").copy()
                    except Exception:
                        pass
            return _cb
        node.create_subscription(Image, top, _make_cb(r, c), qos)

    t0 = time.time()
    try:
        while len(got) < 4 and (time.time() - t0) < 40.0:
            rclpy.spin_once(node, timeout_sec=0.25)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        for p in (br_proc, gz_proc):
            try:
                import signal
                os.killpg(os.getpgid(p.pid), signal.SIGTERM)
            except Exception:
                pass
        time.sleep(1.0)
        for p in (br_proc, gz_proc):
            try:
                import signal
                os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            except Exception:
                pass
        pathlib.Path(tmp_sdf).unlink(missing_ok=True)

    if len(got) < 4:
        print(f"[ORTHO] WARNING: Only captured {len(got)}/4 tiles!")
        return False

    top_row = np.hstack([got[(0, 0)], got[(0, 1)]])
    bot_row = np.hstack([got[(1, 0)], got[(1, 1)]])
    mosaic = np.vstack([top_row, bot_row])
    out_jpg = MAPS_DIR / "baylands_ortho_ref.jpg"
    cv2.imwrite(str(out_jpg), mosaic, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(f"[ORTHO] Saved {out_jpg} ({mosaic.shape[1]}x{mosaic.shape[0]}, {(X_MAX-X_MIN)/mosaic.shape[1]:.3f} m/px, mean_rgb={mosaic.mean():.1f})")
    return True


def main() -> None:
    MAPS_DIR.mkdir(parents=True, exist_ok=True)
    baylands_dir = find_baylands_dir()
    print(f"[BAYLANDS] Using Fuel model: {baylands_dir}")

    dem, topo = build_dem_and_topo(baylands_dir)
    write_dem_binary(dem, MAPS_DIR / "baylands_dem.bin")
    cv2.imwrite(str(MAPS_DIR / "baylands_topo.png"), topo)

    z0 = write_baylands_world(dem, baylands_dir)
    route_m = sum(
        math.hypot(WAYPOINTS_XY[i + 1][0] - WAYPOINTS_XY[i][0], WAYPOINTS_XY[i + 1][1] - WAYPOINTS_XY[i][1])
        for i in range(len(WAYPOINTS_XY) - 1)
    )
    print(f"[ROUTE] {len(WAYPOINTS_XY)} waypoints, total planned circuit length = {route_m:.1f} m ({route_m/1000:.2f} km)")

    meta = {
        "world": "baylands_mission",
        "source_model": "https://fuel.gazebosim.org/1.0/OpenRobotics/models/baylands",
        "x_min": X_MIN, "x_max": X_MAX,
        "y_min": Y_MIN, "y_max": Y_MAX,
        "width_m": X_MAX - X_MIN, "height_m": Y_MAX - Y_MIN,
        "width_px": 1480, "height_px": 1040,
        "m_per_px": (X_MAX - X_MIN) / 1480.0,
        "dem_nx": DEM_NX, "dem_ny": DEM_NY,
        "takeoff_z_m": round(z0, 3),
        "waypoints_xy": WAYPOINTS_XY,
        "goal_enu_m": [GOAL_X, GOAL_Y],
        "goal_z_m": round(dem_sample(dem, GOAL_X, GOAL_Y), 3),
        "total_route_m": round(route_m, 1),
    }
    (MAPS_DIR / "baylands_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Capture authentic Gazebo overhead orthomosaic for SAT-NCC (skip if already exists)
    if not (MAPS_DIR / "baylands_ortho_ref.jpg").is_file():
        ok = capture_ortho_from_gazebo(dem)
        if not ok:
            print("[BAYLANDS] Fallback: copying baylands_topo.png -> baylands_ortho_ref.jpg")
            cv2.imwrite(str(MAPS_DIR / "baylands_ortho_ref.jpg"), topo)
    else:
        print(f"[ORTHO] Reusing existing {MAPS_DIR / 'baylands_ortho_ref.jpg'}")


if __name__ == "__main__":
    main()
