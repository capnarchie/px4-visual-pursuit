#!/usr/bin/env python3
"""Generate lightweight visual-only 3D Gazebo scenery (real OSM buildings + 3D trees).

Outputs:
  ros2_ws/src/pursuit_bringup/models/kehra_3d_scenery/model.config
  ros2_ws/src/pursuit_bringup/models/kehra_3d_scenery/model.sdf
"""

import json
import math
from pathlib import Path
import random
import urllib.parse
import urllib.request

import cv2
import numpy as np

R_EARTH = 6378137.0
OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]
USER_AGENT = "px4-visual-pursuit-3d-gen/1.0"


def enu_from_latlon(lat: float, lon: float, lat0: float, lon0: float) -> tuple[float, float]:
    e = math.radians(lon - lon0) * R_EARTH * math.cos(math.radians(lat0))
    n = math.radians(lat - lat0) * R_EARTH
    return e, n


def dist_to_polyline(px: float, py: float, poly: list[tuple[float, float]]) -> float:
    best = float("inf")
    for i in range(len(poly) - 1):
        ax, ay = poly[i]
        bx, by = poly[i + 1]
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        if l2 < 1e-6:
            d = math.hypot(px - ax, py - ay)
        else:
            t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
            d = math.hypot(px - (ax + t * dx), py - (ay + t * dy))
        if d < best:
            best = d
    return best


def fetch_osm_buildings(lat_s: float, lon_w: float, lat_n: float, lon_e: float) -> list[dict]:
    query = (
        f"[out:json][timeout:25];"
        f'(way["building"]({lat_s:.5f},{lon_w:.5f},{lat_n:.5f},{lon_e:.5f}););'
        f"out geom;"
    )
    data = urllib.parse.urlencode({"data": query}).encode("utf-8")
    for url in OVERPASS_URLS:
        try:
            req = urllib.request.Request(url, data=data, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=25) as resp:
                js = json.loads(resp.read().decode("utf-8"))
            elems = js.get("elements", [])
            if elems:
                print(f"Fetched {len(elems)} OSM building ways from {url}")
                return elems
        except Exception as exc:
            print(f"Overpass query failed ({url}): {exc}")
    return []


def building_visual_xml(idx: int, cx: float, cy: float, sx: float, sy: float, h: float, yaw: float, btype: str) -> str:
    rng = random.Random(idx * 9173)
    if btype in ("industrial", "warehouse", "factory", "commercial") or sx * sy > 700.0:
        wall = (0.58, 0.59, 0.60)
        roof = (0.34, 0.36, 0.39)
    elif rng.random() < 0.35:
        wall = (0.76, 0.69, 0.58)  # muted plaster
        roof = (0.52, 0.25, 0.19)  # terracotta
    elif rng.random() < 0.6:
        wall = (0.68, 0.52, 0.42)  # warm brick
        roof = (0.28, 0.29, 0.31)  # slate
    else:
        wall = (0.80, 0.79, 0.74)  # light Nordic siding
        roof = (0.33, 0.24, 0.20)  # dark brown

    r_th = 0.28
    return f"""      <visual name="b_{idx}_w">
        <pose>{cx:.2f} {cy:.2f} {h * 0.5:.2f} 0 0 {yaw:.4f}</pose>
        <geometry><box><size>{sx:.2f} {sy:.2f} {h:.2f}</size></box></geometry>
        <material>
          <ambient>{wall[0]:.2f} {wall[1]:.2f} {wall[2]:.2f} 1</ambient>
          <diffuse>{wall[0]:.2f} {wall[1]:.2f} {wall[2]:.2f} 1</diffuse>
          <specular>0.04 0.04 0.04 1</specular>
        </material>
      </visual>
      <visual name="b_{idx}_r">
        <pose>{cx:.2f} {cy:.2f} {h + r_th * 0.5:.2f} 0 0 {yaw:.4f}</pose>
        <geometry><box><size>{sx + 0.5:.2f} {sy + 0.5:.2f} {r_th:.2f}</size></box></geometry>
        <material>
          <ambient>{roof[0]:.2f} {roof[1]:.2f} {roof[2]:.2f} 1</ambient>
          <diffuse>{roof[0]:.2f} {roof[1]:.2f} {roof[2]:.2f} 1</diffuse>
          <specular>0.05 0.05 0.05 1</specular>
        </material>
      </visual>"""


def tree_visual_xml(idx: int, x: float, y: float, height: float, rad: float, rng: random.Random) -> str:
    trunk_h = height * 0.42
    trunk_r = max(0.18, rad * 0.14)
    g1 = rng.uniform(0.24, 0.36)
    g2 = rng.uniform(0.30, 0.44)
    c1_h = height * 0.42
    c2_h = height * 0.34
    c1_z = trunk_h + c1_h * 0.38
    c2_z = trunk_h + c1_h * 0.72 + c2_h * 0.28
    return f"""      <visual name="t_{idx}_k">
        <pose>{x:.2f} {y:.2f} {trunk_h * 0.5:.2f} 0 0 0</pose>
        <geometry><cylinder><radius>{trunk_r:.2f}</radius><length>{trunk_h:.2f}</length></cylinder></geometry>
        <material>
          <ambient>0.30 0.22 0.14 1</ambient>
          <diffuse>0.36 0.26 0.16 1</diffuse>
        </material>
      </visual>
      <visual name="t_{idx}_c1">
        <pose>{x:.2f} {y:.2f} {c1_z:.2f} 0 0 0</pose>
        <geometry><cylinder><radius>{rad:.2f}</radius><length>{c1_h:.2f}</length></cylinder></geometry>
        <material>
          <ambient>0.12 {g1:.2f} 0.11 1</ambient>
          <diffuse>0.15 {g1 + 0.05:.2f} 0.13 1</diffuse>
        </material>
      </visual>
      <visual name="t_{idx}_c2">
        <pose>{x:.2f} {y:.2f} {c2_z:.2f} 0 0 0</pose>
        <geometry><cylinder><radius>{rad * 0.62:.2f}</radius><length>{c2_h:.2f}</length></cylinder></geometry>
        <material>
          <ambient>0.14 {g2:.2f} 0.12 1</ambient>
          <diffuse>0.17 {g2 + 0.06:.2f} 0.14 1</diffuse>
        </material>
      </visual>"""


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    meta = json.loads((repo_root / "maps" / "kehra_paasiku_meta.json").read_text())
    origin_lat = float(meta["origin_lat"])
    origin_lon = float(meta["origin_lon"])
    tgt_e, tgt_n = float(meta["target_enu_m"][0]), float(meta["target_enu_m"][1])
    route_pts = [(float(e), float(n)) for e, n in meta["route_enu_m"]]

    raw_ways = fetch_osm_buildings(59.332, 25.265, 59.350, 25.358)
    candidates = []

    for w in raw_ways:
        geom = w.get("geometry") or []
        if len(geom) < 4:
            continue
        pts_enu = np.array(
            [enu_from_latlon(p["lat"], p["lon"], origin_lat, origin_lon) for p in geom[:-1]],
            dtype=np.float32,
        )
        cx = float(pts_enu[:, 0].mean())
        cy = float(pts_enu[:, 1].mean())
        if math.hypot(cx, cy) < 22.0 or math.hypot(cx - tgt_e, cy - tgt_n) < 75.0:
            continue
        d_route = dist_to_polyline(cx, cy, route_pts)
        if d_route > 350.0:
            continue
        rect = cv2.minAreaRect(pts_enu)
        (rcx, rcy), (rw, rh), angle_deg = rect
        sx, sy = float(rw), float(rh)
        area = sx * sy
        if area < 20.0 or sx > 140.0 or sy > 140.0:
            continue
        tags = w.get("tags") or {}
        btype = str(tags.get("building", "yes"))
        levels = tags.get("building:levels")
        try:
            h = max(4.2, min(14.0, float(levels) * 3.1)) if levels else None
        except Exception:
            h = None
        if h is None:
            if btype in ("industrial", "warehouse", "factory") or area > 700.0:
                h = 8.5
            elif area > 220.0:
                h = 7.0
            else:
                h = 4.8
        yaw = math.radians(angle_deg)
        # Prioritize larger/closer landmarks along the route
        score = area / max(40.0, d_route)
        candidates.append((score, rcx, rcy, max(3.5, sx), max(3.5, sy), h, yaw, btype))

    candidates.sort(key=lambda item: item[0], reverse=True)
    buildings = candidates[:220]

    rng = random.Random(42)
    if not buildings:
        print("Overpass unavailable; generating procedural village & industrial buildings...")
        fallback_anchors = [
            (-90, 90), (-180, 260), (-480, 760), (-640, 880),
            (-960, 620), (-1060, 520), (-1240, 460), (-1500, 620),
            (-2220, 920), (-2900, 1060), (-4420, 1100),
        ]
        idx = 0
        for ax, ay in fallback_anchors:
            for _ in range(8):
                bx = ax + rng.uniform(-110, 110)
                by = ay + rng.uniform(-90, 90)
                if math.hypot(bx, by) < 35.0 or math.hypot(bx - tgt_e, by - tgt_n) < 75.0:
                    continue
                sx = rng.uniform(8.0, 22.0)
                sy = rng.uniform(7.0, 16.0)
                h = rng.uniform(4.8, 9.0)
                yaw = rng.uniform(-0.8, 0.8)
                btype = "industrial" if -1100 < bx < -850 else "house"
                buildings.append((1.0, bx, by, sx, sy, h, yaw, btype))
                idx += 1

    print(f"Emitting {len(buildings)} 3D buildings...")

    def near_building(x: float, y: float, pad: float = 12.0) -> bool:
        for _, bx, by, sx, sy, _, _, _ in buildings:
            if math.hypot(x - bx, y - by) < max(sx, sy) * 0.65 + pad:
                return True
        return False

    trees: list[tuple[float, float, float, float]] = []

    # 1. Home launchpad perimeter trees (keep 0-28 m clear)
    for _ in range(42):
        ang = rng.uniform(0.0, 2.0 * math.pi)
        r = rng.uniform(32.0, 125.0)
        tx, ty = r * math.cos(ang), r * math.sin(ang)
        if not near_building(tx, ty) and dist_to_polyline(tx, ty, route_pts) > 20.0:
            trees.append((tx, ty, rng.uniform(9.5, 14.5), rng.uniform(2.6, 4.2)))

    # 2. Road corridor forest clusters (35-140 m off-road)
    for i in range(0, len(route_pts) - 1, 2):
        ax, ay = route_pts[i]
        bx, by = route_pts[i + 1]
        dx, dy = bx - ax, by - ay
        llen = math.hypot(dx, dy)
        if llen < 1e-3:
            continue
        nx, ny = -dy / llen, dx / llen
        for side in (-1.0, 1.0):
            if rng.random() < 0.35:
                continue
            off = rng.uniform(38.0, 120.0)
            tx = 0.5 * (ax + bx) + side * nx * off + rng.uniform(-18.0, 18.0)
            ty = 0.5 * (ay + by) + side * ny * off + rng.uniform(-18.0, 18.0)
            if math.hypot(tx, ty) < 32.0 or math.hypot(tx - tgt_e, ty - tgt_n) < 75.0:
                continue
            if not near_building(tx, ty):
                trees.append((tx, ty, rng.uniform(9.5, 15.0), rng.uniform(2.8, 4.5)))

    # 3. Salumetsa target clearing perimeter trees (keep inner 75 m open for descent & figure-8)
    for _ in range(56):
        ang = rng.uniform(0.0, 2.0 * math.pi)
        r = rng.uniform(75.0, 155.0)
        tx, ty = tgt_e + r * math.cos(ang), tgt_n + r * math.sin(ang)
        if not near_building(tx, ty):
            trees.append((tx, ty, rng.uniform(10.0, 15.5), rng.uniform(2.8, 4.5)))

    print(f"Emitting {len(trees)} procedural 3D trees...")

    visuals = []
    for i, (_, cx, cy, sx, sy, h, yaw, btype) in enumerate(buildings):
        visuals.append(building_visual_xml(i, cx, cy, sx, sy, h, yaw, btype))
    for i, (tx, ty, th, tr) in enumerate(trees):
        visuals.append(tree_visual_xml(i, tx, ty, th, tr, rng))

    out_dir = repo_root / "ros2_ws" / "src" / "pursuit_bringup" / "models" / "kehra_3d_scenery"
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "model.config").write_text(
        """<?xml version="1.0"?>
<model>
  <name>kehra_3d_scenery</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <author><name>pursuit_bringup</name></author>
  <description>Visual-only OSM 3D buildings and forest clusters for Kehra->Salumetsa route.</description>
</model>
"""
    )

    sdf_text = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<sdf version="1.9">\n'
        '  <model name="kehra_3d_scenery">\n'
        '    <static>true</static>\n'
        '    <link name="scenery_link">\n'
        + "\n".join(visuals)
        + "\n    </link>\n"
        "  </model>\n"
        "</sdf>\n"
    )
    (out_dir / "model.sdf").write_text(sdf_text)
    print(f"Wrote {out_dir / 'model.sdf'} ({len(sdf_text) / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
