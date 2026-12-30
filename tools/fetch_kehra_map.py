#!/usr/bin/env python3
"""Fetch expanded Esri World Imagery + OSRM driving route for Home (Kehra/Ülejõe) -> Salumetsa.

Outputs:
  maps/kehra_paasiku_ref.jpg    Clean onboard reference map (5120x3840, 1.25 m/px)
  maps/kehra_paasiku_gz.jpg     Season/lighting-shifted map for Gazebo ground plane
  maps/kehra_paasiku_meta.json  Georeferencing metadata + full & simplified ENU route
  maps/kehra_paasiku_route.csv  Simplified road-following waypoints (e,n per line)
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
import urllib.request

import cv2
import numpy as np

# Anchors (WGS84)
ORIGIN_LAT = 59.0 + 20.0 / 60.0 + 11.1 / 3600.0   # 59°20'11.1"N (Home, Ülejõe/Kehra)
ORIGIN_LON = 25.0 + 21.0 / 60.0 + 8.8 / 3600.0    # 25°21'08.8"E
TARGET_LAT = 59.0 + 20.0 / 60.0 + 41.5 / 3600.0   # 59°20'41.5"N (red pin west of Salumetsa)
TARGET_LON = 25.0 + 16.0 / 60.0 + 17.2 / 3600.0   # 25°16'17.2"E

R_EARTH = 6378137.0
ZOOM = 16
TILE_SIZE = 256

# Exact 4:3 orthomap covering full 6.11 km road route with >900 m margin on all sides
MAP_CENTER_E = -2300.0
MAP_CENTER_N = 550.0
MAP_WIDTH_M = 6400.0
MAP_HEIGHT_M = 4800.0
OUT_WIDTH_PX = 5120
OUT_HEIGHT_PX = 3840

TILE_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
OSRM_URL = (
    "https://router.project-osrm.org/route/v1/driving/"
    "{lon0:.6f},{lat0:.6f};{lon1:.6f},{lat1:.6f}?overview=full&geometries=geojson"
)
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) pursuit-vps-map-fetcher/2.1"


def enu_from_latlon(lat: float, lon: float, lat0: float, lon0: float) -> tuple[float, float]:
    dlat = math.radians(lat - lat0)
    dlon = math.radians(lon - lon0)
    east = dlon * R_EARTH * math.cos(math.radians(lat0))
    north = dlat * R_EARTH
    return east, north


def latlon_from_enu(east: float, north: float, lat0: float, lon0: float) -> tuple[float, float]:
    lat = lat0 + math.degrees(north / R_EARTH)
    lon = lon0 + math.degrees(east / (R_EARTH * math.cos(math.radians(lat0))))
    return lat, lon


def latlon_to_world_px(lat: float, lon: float, z: int) -> tuple[float, float]:
    n = float(1 << z) * TILE_SIZE
    x = (lon + 180.0) / 360.0 * n
    lat_rad = math.radians(lat)
    y = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) * 0.5 * n
    return x, y


def fetch_tile(z: int, x: int, y: int) -> tuple[int, int, np.ndarray]:
    url = TILE_URL.format(z=z, y=y, x=x)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=20) as resp:
        raw = resp.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to decode tile z={z} x={x} y={y}")
    return x, y, img


def fetch_osrm_route() -> tuple[float, list[tuple[float, float]]]:
    url = OSRM_URL.format(lon0=ORIGIN_LON, lat0=ORIGIN_LAT, lon1=TARGET_LON, lat1=TARGET_LAT)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if not data.get("routes"):
        raise RuntimeError(f"OSRM returned no routes: {data}")
    route = data["routes"][0]
    dist_m = float(route["distance"])
    coords = route["geometry"]["coordinates"]
    route_enu = [enu_from_latlon(lat, lon, ORIGIN_LAT, ORIGIN_LON) for lon, lat in coords]
    return dist_m, route_enu


def _perp_dist(pt: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    denom = math.hypot(dx, dy)
    if denom < 1e-6:
        return math.hypot(pt[0] - a[0], pt[1] - a[1])
    return abs(dx * (a[1] - pt[1]) - (a[0] - pt[0]) * dy) / denom


def douglas_peucker(pts: list[tuple[float, float]], eps: float) -> list[tuple[float, float]]:
    if len(pts) <= 2:
        return list(pts)
    dmax = 0.0
    idx = 0
    for i in range(1, len(pts) - 1):
        d = _perp_dist(pts[i], pts[0], pts[-1])
        if d > dmax:
            dmax = d
            idx = i
    if dmax > eps:
        left = douglas_peucker(pts[: idx + 1], eps)
        right = douglas_peucker(pts[idx:], eps)
        return left[:-1] + right
    return [pts[0], pts[-1]]


def apply_season_lighting_shift(bgr: np.ndarray) -> np.ndarray:
    """Create a realistic Gazebo ground texture that differs from the reference map."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 0] = (hsv[:, :, 0] - 5.0) % 180.0
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 0.86, 0.0, 255.0)
    shifted = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    lut = np.array([
        np.clip(((i / 255.0) ** (1.0 / 1.12)) * 255.0, 0, 255)
        for i in range(256)
    ], dtype=np.uint8)
    shifted = cv2.LUT(shifted, lut)
    shifted = cv2.convertScaleAbs(shifted, alpha=1.06, beta=-6.0)
    shifted = cv2.GaussianBlur(shifted, (3, 3), 0.7)
    return shifted


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    maps_dir = repo_root / "maps"
    maps_dir.mkdir(parents=True, exist_ok=True)

    target_e, target_n = enu_from_latlon(TARGET_LAT, TARGET_LON, ORIGIN_LAT, ORIGIN_LON)
    straight_m = math.hypot(target_e, target_n)
    print(f"Home (0, 0) -> Target ENU=({target_e:.2f} m, {target_n:.2f} m), straight={straight_m:.1f} m")

    route_dist_m, route_enu = fetch_osrm_route()
    waypoints_enu = douglas_peucker(route_enu, eps=18.0)
    # Ensure exact destination is the final waypoint
    if math.hypot(waypoints_enu[-1][0] - target_e, waypoints_enu[-1][1] - target_n) > 1.0:
        waypoints_enu.append((target_e, target_n))
    else:
        waypoints_enu[-1] = (target_e, target_n)

    print(
        f"OSRM route: {route_dist_m / 1000.0:.2f} km, raw={len(route_enu)} pts -> "
        f"simplified={len(waypoints_enu)} waypoints (eps=18 m)"
    )

    print(
        f"Map center ENU=({MAP_CENTER_E:.1f} m, {MAP_CENTER_N:.1f} m), "
        f"box={MAP_WIDTH_M:.0f}x{MAP_HEIGHT_M:.0f} m -> {OUT_WIDTH_PX}x{OUT_HEIGHT_PX} px "
        f"({MAP_WIDTH_M / OUT_WIDTH_PX:.2f} m/px)"
    )

    half_w = 0.5 * MAP_WIDTH_M
    half_h = 0.5 * MAP_HEIGHT_M
    lat_n, lon_w = latlon_from_enu(MAP_CENTER_E - half_w, MAP_CENTER_N + half_h, ORIGIN_LAT, ORIGIN_LON)
    lat_s, lon_e = latlon_from_enu(MAP_CENTER_E + half_w, MAP_CENTER_N - half_h, ORIGIN_LAT, ORIGIN_LON)

    px_w, py_n = latlon_to_world_px(lat_n, lon_w, ZOOM)
    px_e, py_s = latlon_to_world_px(lat_s, lon_e, ZOOM)

    tx0 = int(math.floor(px_w / TILE_SIZE))
    tx1 = int(math.floor(px_e / TILE_SIZE))
    ty0 = int(math.floor(py_n / TILE_SIZE))
    ty1 = int(math.floor(py_s / TILE_SIZE))

    coords = [(x, y) for y in range(ty0, ty1 + 1) for x in range(tx0, tx1 + 1)]
    print(f"Fetching {len(coords)} Esri World Imagery tiles at z={ZOOM} (x={tx0}..{tx1}, y={ty0}..{ty1})...")

    canvas_w = (tx1 - tx0 + 1) * TILE_SIZE
    canvas_h = (ty1 - ty0 + 1) * TILE_SIZE
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

    with ThreadPoolExecutor(max_workers=10) as pool:
        futs = [pool.submit(fetch_tile, ZOOM, x, y) for x, y in coords]
        for fut in as_completed(futs):
            x, y, tile = fut.result()
            ox = (x - tx0) * TILE_SIZE
            oy = (y - ty0) * TILE_SIZE
            canvas[oy:oy + TILE_SIZE, ox:ox + TILE_SIZE] = tile

    cx0 = int(round(px_w - tx0 * TILE_SIZE))
    cx1 = int(round(px_e - tx0 * TILE_SIZE))
    cy0 = int(round(py_n - ty0 * TILE_SIZE))
    cy1 = int(round(py_s - ty0 * TILE_SIZE))
    crop = canvas[cy0:cy1, cx0:cx1]
    print(f"Cropped Web Mercator region: {crop.shape[1]}x{crop.shape[0]} px -> resizing to {OUT_WIDTH_PX}x{OUT_HEIGHT_PX}")

    ref_img = cv2.resize(crop, (OUT_WIDTH_PX, OUT_HEIGHT_PX), interpolation=cv2.INTER_AREA)
    gz_img = apply_season_lighting_shift(ref_img)

    ref_path = maps_dir / "kehra_paasiku_ref.jpg"
    gz_path = maps_dir / "kehra_paasiku_gz.jpg"
    meta_path = maps_dir / "kehra_paasiku_meta.json"
    csv_path = maps_dir / "kehra_paasiku_route.csv"

    cv2.imwrite(str(ref_path), ref_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(gz_path), gz_img, [cv2.IMWRITE_JPEG_QUALITY, 90])

    m_per_px = MAP_WIDTH_M / OUT_WIDTH_PX
    meta = {
        "origin_lat": round(ORIGIN_LAT, 8),
        "origin_lon": round(ORIGIN_LON, 8),
        "target_lat": round(TARGET_LAT, 8),
        "target_lon": round(TARGET_LON, 8),
        "target_enu_m": [round(target_e, 2), round(target_n, 2)],
        "map_center_enu_m": [MAP_CENTER_E, MAP_CENTER_N],
        "width_m": MAP_WIDTH_M,
        "height_m": MAP_HEIGHT_M,
        "width_px": OUT_WIDTH_PX,
        "height_px": OUT_HEIGHT_PX,
        "meters_per_pixel": round(m_per_px, 4),
        "zoom": ZOOM,
        "source": "Esri World Imagery + OSRM driving route",
        "route_distance_m": round(route_dist_m, 1),
        "route_enu_m": [[round(e, 2), round(n, 2)] for e, n in route_enu],
        "waypoints_enu_m": [[round(e, 2), round(n, 2)] for e, n in waypoints_enu],
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    lines = [f"{e:.2f},{n:.2f}" for e, n in waypoints_enu]
    csv_path.write_text("\n".join(lines) + "\n")

    # Write temporary 1280x960 preview for visual verification against screenshot
    prev = cv2.resize(ref_img, (1280, 960), interpolation=cv2.INTER_AREA)

    def enu_to_prev(e: float, n: float) -> tuple[int, int]:
        mx = (OUT_WIDTH_PX - 1) * 0.5 + (e - MAP_CENTER_E) / m_per_px
        my = (OUT_HEIGHT_PX - 1) * 0.5 - (n - MAP_CENTER_N) / m_per_px
        return int(round(mx * 1280.0 / OUT_WIDTH_PX)), int(round(my * 960.0 / OUT_HEIGHT_PX))

    pts = np.array([enu_to_prev(e, n) for e, n in route_enu], dtype=np.int32)
    cv2.polylines(prev, [pts], False, (255, 110, 40), 5, cv2.LINE_AA)
    for e, n in waypoints_enu:
        cv2.circle(prev, enu_to_prev(e, n), 4, (0, 240, 255), -1, cv2.LINE_AA)
    p0 = enu_to_prev(0.0, 0.0)
    p1 = enu_to_prev(target_e, target_n)
    cv2.circle(prev, p0, 9, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(prev, p0, 9, (40, 180, 40), 2, cv2.LINE_AA)
    cv2.putText(prev, "HOME", (p0[0] + 12, p0[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.circle(prev, p1, 9, (40, 40, 255), -1, cv2.LINE_AA)
    cv2.putText(prev, "TARGET", (p1[0] + 12, p1[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 140, 255), 2, cv2.LINE_AA)
    cv2.imwrite("/tmp/route_map_preview.jpg", prev, [cv2.IMWRITE_JPEG_QUALITY, 90])

    print(f"Saved:\n  {ref_path}\n  {gz_path}\n  {meta_path}\n  {csv_path}\n  /tmp/route_map_preview.jpg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
