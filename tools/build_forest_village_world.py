#!/usr/bin/env python3
"""Generate 360m 4-Sector Tactical Valley for Gazebo Harmonic (v7.1).

Sectors:
  1. Clearing & Ridge Entry (x in [0, 22])
  2. Dense Pine & Oak Forest + Mossy Boulders (x in [18, 155])
  3. Fortified Outpost: Concrete Chicane Walls + Watchtowers (x in [155, 238])
  4. Extended Village Compound: 14 Textured Houses + Target Plaza (x in [238, 318])
"""
from __future__ import annotations

import json
import math
import pathlib
import random
from typing import List, Tuple

import cv2
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BRINGUP_DIR = REPO_ROOT / "ros2_ws" / "src" / "pursuit_bringup"
ASSETS_DIR = BRINGUP_DIR / "models" / "valley_assets"
WORLDS_DIR = BRINGUP_DIR / "worlds"
OUT_WORLD = WORLDS_DIR / "forest_village_valley.sdf"
OUT_OBS = REPO_ROOT / "docs" / "results" / "valley_obstacles.json"

X_MIN, X_MAX = -20.0, 340.0
Y_MIN, Y_MAX = -75.0, 75.0
GOAL_X, GOAL_Y = 292.0, -6.0


def z_ground(x: float, y: float) -> float:
    """Analytical elevation matching pursuit_guidance::valley_ground_z."""
    d0 = math.hypot(x, y)
    takeoff_blend = max(0.0, min(1.0, (d0 - 10.0) / 14.0))
    roll = 0.0
    if 10.0 < x < 245.0:
        w = math.sin(math.pi * (x - 10.0) / 235.0)
        roll = w * (1.05 + 0.65 * math.sin(x * 0.055) * math.cos(y * 0.08) + 0.35 * math.sin((x + y) * 0.04))
    plat_w = max(0.0, min(1.0, (x - 232.0) / 18.0))
    plat_fade = max(0.0, min(1.0, (332.0 - x) / 20.0))
    plateau = 1.0 * plat_w * plat_fade
    wy = max(0.0, abs(y) - 28.0)
    wall = min(9.5, 0.0085 * wy * wy)
    return takeoff_blend * (max(roll, plateau) + wall)


def lane_center(x: float) -> float:
    """Winding S-curve track center across 360m valley."""
    base = 4.6 * math.sin(x * 0.032) + 1.8 * math.cos(x * 0.068)
    # Smoothly guide track toward GOAL_Y near village plaza
    t = max(0.0, min(1.0, (x - 230.0) / 55.0))
    smooth_t = t * t * (3.0 - 2.0 * t)
    return (1.0 - smooth_t) * base + smooth_t * GOAL_Y


def _write_obj_with_normals(
    name: str,
    verts: List[Tuple[float, float, float]],
    uvs: List[Tuple[float, float]],
    faces: List[Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]],
) -> None:
    obj_path = ASSETS_DIR / f"{name}.obj"
    lines = [f"v {vx:.4f} {vy:.4f} {vz:.4f}" for vx, vy, vz in verts]
    lines += [f"vt {u:.4f} {v:.4f}" for u, v in uvs]
    face_lines = []
    n_idx = 0
    for (i1, t1), (i2, t2), (i3, t3) in faces:
        p1 = np.array(verts[i1 - 1], dtype=np.float64)
        p2 = np.array(verts[i2 - 1], dtype=np.float64)
        p3 = np.array(verts[i3 - 1], dtype=np.float64)
        n = np.cross(p2 - p1, p3 - p1)
        norm = float(np.linalg.norm(n))
        n = (n / norm) if norm > 1e-8 else np.array([0.0, 0.0, 1.0])
        n_idx += 1
        lines.append(f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}")
        face_lines.append(f"f {i1}/{t1}/{n_idx} {i2}/{t2}/{n_idx} {i3}/{t3}/{n_idx}")
    lines.extend(face_lines)
    obj_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_textures() -> None:
    rng = np.random.default_rng(42)

    bark = np.full((256, 256, 3), (48, 72, 108), dtype=np.uint8)
    for _ in range(95):
        x = int(rng.integers(0, 256))
        c = int(rng.integers(-18, 20))
        cv2.line(bark, (x, 0), (x + int(rng.integers(-6, 7)), 256), (max(18, 48 + c), max(28, 72 + c), max(40, 108 + c)), int(rng.integers(2, 6)))
    cv2.imwrite(str(ASSETS_DIR / "bark.png"), cv2.GaussianBlur(bark, (3, 3), 0.7))

    pine = np.full((256, 256, 3), (44, 102, 46), dtype=np.uint8)
    for _ in range(2000):
        cv2.circle(pine, (int(rng.integers(0, 256)), int(rng.integers(0, 256))), int(rng.integers(2, 7)),
                   (int(rng.integers(28, 62)), int(rng.integers(76, 142)), int(rng.integers(32, 64))), -1)
    cv2.imwrite(str(ASSETS_DIR / "pine_foliage.png"), pine)

    oak = np.full((256, 256, 3), (46, 118, 68), dtype=np.uint8)
    for _ in range(1800):
        col = (int(rng.integers(36, 62)), int(rng.integers(118, 168)), int(rng.integers(110, 160))) if rng.random() < 0.25 else \
              (int(rng.integers(34, 66)), int(rng.integers(98, 158)), int(rng.integers(48, 88)))
        cv2.circle(oak, (int(rng.integers(0, 256)), int(rng.integers(0, 256))), int(rng.integers(3, 9)), col, -1)
    cv2.imwrite(str(ASSETS_DIR / "oak_foliage.png"), oak)

    # Mossy rock boulder texture
    rock = np.full((256, 256, 3), (112, 118, 122), dtype=np.uint8)
    rock = np.clip(rock.astype(np.int16) + rng.integers(-22, 22, rock.shape, dtype=np.int16), 0, 255).astype(np.uint8)
    for _ in range(60):
        cv2.circle(rock, (int(rng.integers(0, 256)), int(rng.integers(0, 256))), int(rng.integers(8, 26)),
                   (int(rng.integers(68, 92)), int(rng.integers(98, 124)), int(rng.integers(72, 96))), -1)
    cv2.imwrite(str(ASSETS_DIR / "rock.png"), cv2.GaussianBlur(rock, (5, 5), 1.2))

    # Concrete barrier wall with subtle yellow/black tactical hazard stripe
    cw = np.full((256, 256, 3), (144, 148, 152), dtype=np.uint8)
    cw = np.clip(cw.astype(np.int16) + rng.integers(-12, 12, cw.shape, dtype=np.int16), 0, 255).astype(np.uint8)
    for y in range(0, 256, 64):
        cv2.line(cw, (0, y), (256, y), (105, 108, 112), 2)
    cv2.rectangle(cw, (0, 200), (256, 232), (38, 185, 228), -1)
    for sx in range(-32, 288, 32):
        pts = np.array([[sx, 232], [sx + 16, 232], [sx + 32, 200], [sx + 16, 200]], np.int32)
        cv2.fillConvexPoly(cw, pts, (34, 38, 42))
    cv2.imwrite(str(ASSETS_DIR / "concrete_wall.png"), cw)

    # Watchtower weathered timber/metal texture
    wt = np.full((256, 256, 3), (62, 84, 114), dtype=np.uint8)
    for x in range(0, 256, 16):
        cv2.line(wt, (x, 0), (x, 256), (44, 62, 88), 2)
    wt = np.clip(wt.astype(np.int16) + rng.integers(-10, 10, wt.shape, dtype=np.int16), 0, 255).astype(np.uint8)
    cv2.imwrite(str(ASSETS_DIR / "wood_tower.png"), wt)

    ha = np.full((256, 256, 3), (192, 214, 228), dtype=np.uint8)
    ha = np.clip(ha.astype(np.int16) + rng.integers(-8, 9, ha.shape, dtype=np.int16), 0, 255).astype(np.uint8)
    cv2.rectangle(ha, (0, 212), (256, 256), (112, 118, 122), -1)
    cv2.rectangle(ha, (108, 162), (148, 256), (56, 78, 118), -1)
    for wx in (28, 176):
        cv2.rectangle(ha, (wx, 72), (wx + 50, 126), (132, 108, 82), -1)
        cv2.rectangle(ha, (wx, 72), (wx + 50, 126), (235, 240, 244), 4)
        cv2.line(ha, (wx + 25, 72), (wx + 25, 126), (235, 240, 244), 3)
        cv2.line(ha, (wx, 99), (wx + 50, 99), (235, 240, 244), 3)
    cv2.imwrite(str(ASSETS_DIR / "house_a_wall.png"), ha)

    ra = np.full((256, 256, 3), (62, 92, 182), dtype=np.uint8)
    for y in range(0, 256, 16): cv2.line(ra, (0, y), (256, y), (42, 62, 140), 2)
    for x in range(0, 256, 20): cv2.line(ra, (x, 0), (x, 256), (52, 76, 158), 1)
    cv2.imwrite(str(ASSETS_DIR / "roof_terracotta.png"), ra)

    hb = np.full((256, 256, 3), (118, 134, 176), dtype=np.uint8)
    for row, y in enumerate(range(0, 256, 14)):
        cv2.line(hb, (0, y), (256, y), (182, 190, 198), 1)
        for x in range(12 if row % 2 else 0, 256, 24):
            cv2.line(hb, (x, y), (x, y + 14), (182, 190, 198), 1)
    cv2.rectangle(hb, (0, 218), (256, 256), (98, 102, 106), -1)
    for wx in (34, 108, 180):
        cv2.rectangle(hb, (wx, 68), (wx + 44, 122), (96, 86, 76), -1)
        cv2.rectangle(hb, (wx, 68), (wx + 44, 122), (225, 228, 232), 3)
        cv2.line(hb, (wx + 22, 68), (wx + 22, 122), (225, 228, 232), 2)
    cv2.imwrite(str(ASSETS_DIR / "house_b_wall.png"), hb)

    rb = np.full((256, 256, 3), (104, 98, 92), dtype=np.uint8)
    for y in range(0, 256, 14): cv2.line(rb, (0, y), (256, y), (74, 70, 66), 2)
    cv2.imwrite(str(ASSETS_DIR / "roof_slate.png"), rb)

    # 360m ground texture (1024x1024)
    GW, GH = 1024, 1024
    xs = np.linspace(X_MIN, X_MAX, GW)[None, :]
    ys = np.linspace(Y_MAX, Y_MIN, GH)[:, None]
    pat = np.sin(xs * 0.11) * np.cos(ys * 0.14) + 0.6 * np.sin((xs + ys) * 0.06) + 0.4 * np.cos((xs - ys) * 0.22)
    fine = rng.normal(0.0, 7.0, (GH, GW))

    g_b = np.clip(62 + 12 * pat + fine, 30, 105)
    g_g = np.clip(126 + 22 * pat + fine * 1.2, 70, 180)
    g_r = np.clip(84 + 16 * pat + fine, 46, 134)

    # Darker pine floor in forest sector
    forest_m = np.clip((xs - 14.0) / 14.0, 0.0, 1.0) * np.clip((158.0 - xs) / 14.0, 0.0, 1.0)
    g_b = g_b * (1 - 0.35 * forest_m) + 46 * (0.35 * forest_m)
    g_g = g_g * (1 - 0.35 * forest_m) + 94 * (0.35 * forest_m)
    g_r = g_r * (1 - 0.35 * forest_m) + 70 * (0.35 * forest_m)

    # Packed gravel pad in Outpost sector [156, 236]
    out_m = np.clip((xs - 154.0) / 5.0, 0.0, 1.0) * np.clip((238.0 - xs) / 5.0, 0.0, 1.0) * np.clip((26.0 - np.abs(ys)) / 5.0, 0.0, 1.0)
    g_b = g_b * (1 - 0.65 * out_m) + (108 + fine * 0.6) * (0.65 * out_m)
    g_g = g_g * (1 - 0.65 * out_m) + (116 + fine * 0.6) * (0.65 * out_m)
    g_r = g_r * (1 - 0.65 * out_m) + (122 + fine * 0.6) * (0.65 * out_m)

    # Winding dirt road following lane_center(x)
    road_cy = np.array([lane_center(float(xv)) for xv in xs[0, :]])[None, :]
    road_m = np.clip((4.4 - np.abs(ys - road_cy)) / 1.4, 0.0, 1.0) * np.clip((310.0 - xs) / 12.0, 0.0, 1.0)
    g_b = g_b * (1 - road_m) + (116 + fine * 0.7) * road_m
    g_g = g_g * (1 - road_m) + (146 + fine * 0.7) * road_m
    g_r = g_r * (1 - road_m) + (168 + fine * 0.7) * road_m

    # Village plaza
    plaza_m = np.clip((xs - 246.0) / 5.0, 0.0, 1.0) * np.clip((318.0 - xs) / 5.0, 0.0, 1.0) * np.clip((24.0 - np.abs(ys + 3.0)) / 4.0, 0.0, 1.0)
    g_b = g_b * (1 - plaza_m) + (128 + fine * 0.5) * plaza_m
    g_g = g_g * (1 - plaza_m) + (132 + fine * 0.5) * plaza_m
    g_r = g_r * (1 - plaza_m) + (136 + fine * 0.5) * plaza_m

    ground = np.stack([np.clip(g_b, 0, 255), np.clip(g_g, 0, 255), np.clip(g_r, 0, 255)], axis=2).astype(np.uint8)
    cv2.imwrite(str(ASSETS_DIR / "valley_ground.png"), ground)


def _add_box(v, uv, f, cx, cy, z0, sx, sy, sz):
    hx, hy = sx * 0.5, sy * 0.5
    z1 = z0 + sz
    quads = [
        ((cx - hx, cy - hy, z0), (cx + hx, cy - hy, z0), (cx + hx, cy - hy, z1), (cx - hx, cy - hy, z1)),
        ((cx + hx, cy + hy, z0), (cx - hx, cy + hy, z0), (cx - hx, cy + hy, z1), (cx + hx, cy + hy, z1)),
        ((cx + hx, cy - hy, z0), (cx + hx, cy + hy, z0), (cx + hx, cy + hy, z1), (cx + hx, cy - hy, z1)),
        ((cx - hx, cy + hy, z0), (cx - hx, cy - hy, z0), (cx - hx, cy - hy, z1), (cx - hx, cy + hy, z1)),
        ((cx - hx, cy - hy, z1), (cx + hx, cy - hy, z1), (cx + hx, cy + hy, z1), (cx - hx, cy + hy, z1)),
    ]
    for p0, p1, p2, p3 in quads:
        b, t = len(v) + 1, len(uv) + 1
        v.extend([p0, p1, p2, p3])
        uv.extend([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
        f.append(((b, t), (b + 1, t + 1), (b + 2, t + 2)))
        f.append(((b, t), (b + 2, t + 2), (b + 3, t + 3)))


def _add_cylinder(verts, uvs, faces, z0, z1, r0, r1, sides=10):
    bv, bt = len(verts) + 1, len(uvs) + 1
    for i in range(sides + 1):
        ang = 2.0 * math.pi * i / sides
        verts.append((r0 * math.cos(ang), r0 * math.sin(ang), z0)); uvs.append((i / sides, 0.0))
    for i in range(sides + 1):
        ang = 2.0 * math.pi * i / sides
        verts.append((r1 * math.cos(ang), r1 * math.sin(ang), z1)); uvs.append((i / sides, 1.0))
    for i in range(sides):
        a, b = bv + i, bv + i + 1
        c, d = bv + (sides + 1) + i + 1, bv + (sides + 1) + i
        ta, tb = bt + i, bt + i + 1
        tc, td = bt + (sides + 1) + i + 1, bt + (sides + 1) + i
        faces.append(((a, ta), (b, tb), (c, tc)))
        faces.append(((a, ta), (c, tc), (d, td)))


def _add_cone(verts, uvs, faces, z0, z1, r_base, sides=11):
    bv, bt = len(verts) + 1, len(uvs) + 1
    for i in range(sides + 1):
        ang = 2.0 * math.pi * i / sides
        verts.append((r_base * math.cos(ang), r_base * math.sin(ang), z0)); uvs.append((i / sides, 0.0))
    av, at = len(verts) + 1, len(uvs) + 1
    verts.append((0.0, 0.0, z1)); uvs.append((0.5, 1.0))
    cv_, ct = len(verts) + 1, len(uvs) + 1
    verts.append((0.0, 0.0, z0)); uvs.append((0.5, 0.5))
    for i in range(sides):
        faces.append(((bv + i, bt + i), (bv + i + 1, bt + i + 1), (av, at)))
        faces.append(((bv + i + 1, bt + i + 1), (bv + i, bt + i), (cv_, ct)))


def build_meshes() -> None:
    # Terrain
    nx, ny = 96, 52
    v, uv, f = [], [], []
    for iy in range(ny + 1):
        vv = iy / ny
        y = Y_MIN + vv * (Y_MAX - Y_MIN)
        for ix in range(nx + 1):
            uu = ix / nx
            x = X_MIN + uu * (X_MAX - X_MIN)
            v.append((x, y, z_ground(x, y))); uv.append((uu, vv))
    for iy in range(ny):
        for ix in range(nx):
            a = iy * (nx + 1) + ix + 1
            b, c, d = a + 1, a + (nx + 1) + 1, a + (nx + 1)
            f.append(((a, a), (b, b), (c, c)))
            f.append(((a, a), (c, c), (d, d)))
    _write_obj_with_normals("valley_terrain", v, uv, f)

    # Pine & Oak
    v, uv, f = [], [], []; _add_cylinder(v, uv, f, 0.0, 4.6, 0.42, 0.24, 8); _write_obj_with_normals("pine_trunk", v, uv, f)
    v, uv, f = [], [], []
    for z0, z1, r in ((2.6, 5.8, 3.0), (4.4, 7.6, 2.55), (6.3, 9.6, 2.05), (8.2, 11.6, 1.45)):
        _add_cone(v, uv, f, z0, z1, r, 11)
    _write_obj_with_normals("pine_canopy", v, uv, f)

    v, uv, f = [], [], []; _add_cylinder(v, uv, f, 0.0, 4.2, 0.48, 0.30, 8); _write_obj_with_normals("oak_trunk", v, uv, f)
    v, uv, f = [], [], []
    for ox, oy, oz, rad in ((0.0, 0.0, 6.2, 2.7), (1.3, 0.8, 5.8, 2.0), (-1.2, 0.9, 5.9, 2.0), (0.9, -1.1, 5.7, 1.9), (-1.0, -0.9, 6.0, 1.9)):
        bv, bt = len(v) + 1, len(uv) + 1
        for il in range(6):
            phi = math.pi * il / 5
            for io in range(9):
                th = 2.0 * math.pi * io / 8
                v.append((ox + rad * math.sin(phi) * math.cos(th), oy + rad * math.sin(phi) * math.sin(th), oz + rad * 0.78 * math.cos(phi)))
                uv.append((io / 8, il / 5))
        for il in range(5):
            for io in range(8):
                a = bv + il * 9 + io; b, c, d = a + 1, a + 10, a + 9
                ta = bt + il * 9 + io; tb, tc, td = ta + 1, ta + 10, ta + 9
                f.append(((a, ta), (d, td), (c, tc))); f.append(((a, ta), (c, tc), (b, tb)))
    _write_obj_with_normals("oak_canopy", v, uv, f)

    # Faceted mossy boulder
    v, uv, f = [], [], []
    bv, bt = 1, 1
    rng = random.Random(77)
    for il in range(6):
        phi = math.pi * il / 5
        for io in range(9):
            th = 2.0 * math.pi * io / 8
            jitter = rng.uniform(0.84, 1.18) if (0 < il < 5) else 1.0
            rad = 2.0 * jitter
            v.append((rad * math.sin(phi) * math.cos(th), rad * math.sin(phi) * math.sin(th), 1.6 + rad * 0.85 * math.cos(phi)))
            uv.append((io / 8, il / 5))
    for il in range(5):
        for io in range(8):
            a = bv + il * 9 + io; b, c, d = a + 1, a + 10, a + 9
            f.append(((a, a), (d, d), (c, c))); f.append(((a, a), (c, c), (b, b)))
    _write_obj_with_normals("boulder", v, uv, f)

    # Concrete barrier wall (1.2m thick x 8.0m wide x 4.6m tall)
    v, uv, f = [], [], []
    _add_box(v, uv, f, 0.0, 0.0, 0.0, 1.2, 8.0, 4.6)
    _write_obj_with_normals("barrier_wall", v, uv, f)

    # Outpost Watchtower (4 legs + platform + roof cab, ~9.5m tall)
    v, uv, f = [], [], []
    for lx in (-1.1, 1.1):
        for ly in (-1.1, 1.1):
            _add_box(v, uv, f, lx, ly, 0.0, 0.32, 0.32, 7.2)
    _add_box(v, uv, f, 0.0, 0.0, 6.2, 3.0, 3.0, 0.45)
    _add_box(v, uv, f, 0.0, 0.0, 6.65, 2.7, 2.7, 1.1)
    _add_box(v, uv, f, 0.0, 0.0, 9.0, 3.4, 3.4, 0.45)
    _write_obj_with_normals("watchtower", v, uv, f)

    # Houses
    for name, sx, sy, hw, hr in (("village_house_a", 9.0, 7.0, 4.1, 2.3), ("village_house_b", 10.2, 7.4, 4.5, 2.5)):
        hx, hy, oh = sx * 0.5, sy * 0.5, 0.45
        vw, uvw, fw, vr, uvr, fr = [], [], [], [], [], []
        def q(v_, uv_, fl, p0, p1, p2, p3):
            b, t = len(v_) + 1, len(uv_) + 1
            v_.extend([p0, p1, p2, p3]); uv_.extend([(0, 0), (1, 0), (1, 1), (0, 1)])
            fl.append(((b, t), (b + 1, t + 1), (b + 2, t + 2))); fl.append(((b, t), (b + 2, t + 2), (b + 3, t + 3)))
        def tr(v_, uv_, fl, p0, p1, p2):
            b, t = len(v_) + 1, len(uv_) + 1
            v_.extend([p0, p1, p2]); uv_.extend([(0, 0), (1, 0), (0.5, 1)])
            fl.append(((b, t), (b + 1, t + 1), (b + 2, t + 2)))
        q(vw, uvw, fw, (-hx, -hy, 0), (hx, -hy, 0), (hx, -hy, hw), (-hx, -hy, hw))
        q(vw, uvw, fw, (hx, hy, 0), (-hx, hy, 0), (-hx, hy, hw), (hx, hy, hw))
        q(vw, uvw, fw, (hx, -hy, 0), (hx, hy, 0), (hx, hy, hw), (hx, -hy, hw))
        q(vw, uvw, fw, (-hx, hy, 0), (-hx, -hy, 0), (-hx, -hy, hw), (-hx, hy, hw))
        tr(vw, uvw, fw, (hx, -hy, hw), (hx, hy, hw), (hx, 0, hw + hr))
        tr(vw, uvw, fw, (-hx, hy, hw), (-hx, -hy, hw), (-hx, 0, hw + hr))
        q(vr, uvr, fr, (-hx - oh, -hy - oh, hw - 0.15), (hx + oh, -hy - oh, hw - 0.15), (hx + oh, 0, hw + hr), (-hx - oh, 0, hw + hr))
        q(vr, uvr, fr, (hx + oh, hy + oh, hw - 0.15), (-hx - oh, hy + oh, hw - 0.15), (-hx - oh, 0, hw + hr), (hx + oh, 0, hw + hr))
        _write_obj_with_normals(f"{name}_walls", vw, uvw, fw)
        _write_obj_with_normals(f"{name}_roof", vr, uvr, fr)


def _mat(asset_uri: str, tex: str, diff: str = "1 1 1 1") -> str:
    return (
        f'<material><ambient>0.75 0.75 0.75 1</ambient><diffuse>{diff}</diffuse>'
        f'<pbr><metal><albedo_map>file://{asset_uri}/{tex}</albedo_map>'
        f'<roughness>0.92</roughness><metalness>0.0</metalness></metal></pbr></material>'
    )


def place_world_objects():
    rng = random.Random(20261231)

    # Sector 2: Dense Pine & Oak Forest (~148 trees, flanking outpost too)
    trees = []
    attempts = 0
    while len(trees) < 148 and attempts < 6000:
        attempts += 1
        x = rng.uniform(16.0, 232.0)
        y = rng.uniform(-42.0, 42.0)
        if 155.0 <= x <= 236.0 and abs(y) < 17.0:
            continue  # Outpost compound clearing inside walls
        if abs(y - lane_center(x)) < 3.6:
            continue
        if any(math.hypot(x - tx, y - ty) < 5.3 for tx, ty, *_ in trees):
            continue
        is_pine = rng.random() < 0.65
        scale = rng.uniform(0.86, 1.24)
        trees.append((x, y, z_ground(x, y), is_pine, scale, rng.uniform(0.0, 6.28), 1.25 * scale))

    # Sector 2 ridge boulders (10)
    boulders = []
    for bx, by_off, sc in [
        (34.0, -7.8, 1.0), (52.0, 8.6, 1.15), (71.0, -8.8, 0.95), (89.0, 7.6, 1.1),
        (106.0, -7.9, 1.05), (124.0, 8.5, 1.2), (140.0, -7.2, 0.9), (150.0, 9.2, 1.1),
        (44.0, -14.5, 1.25), (115.0, 14.0, 1.15),
    ]:
        by = lane_center(bx) + by_off
        boulders.append((bx, by, z_ground(bx, by), sc, 2.0 * sc, 3.2 * sc))

    # Sector 3: Fortified Outpost staggered concrete walls (6) + watchtowers (4)
    walls = []
    for wx, off, yaw in [
        (166.0, -8.0, 0.0), (179.0, 8.5, 0.0), (194.0, -8.5, 0.0),
        (209.0, 8.0, 0.0), (222.0, -8.5, 0.0), (233.0, 9.0, 0.0),
    ]:
        wy = lane_center(wx) + off
        walls.append((wx, wy, z_ground(wx, wy), yaw, 0.6, 4.0, 4.6))

    towers = [
        (162.0, lane_center(162.0) + 12.5),
        (188.0, lane_center(188.0) - 12.8),
        (215.0, lane_center(215.0) + 12.5),
        (232.0, lane_center(232.0) - 12.5),
    ]
    towers = [(tx, ty, z_ground(tx, ty), 1.6, 9.5) for tx, ty in towers]

    # Sector 4: Extended Village Compound (14 houses)
    houses = [
        ("house_w1", 248.0, 16.0, 0.18, "a", 4.6, 3.6, 6.4),
        ("house_w2", 249.0, -24.0, -0.15, "b", 5.2, 3.8, 7.0),
        ("house_n1", 264.0, 17.5, 0.05, "b", 5.2, 3.8, 7.0),
        ("house_n2", 280.0, 16.5, -0.06, "a", 4.6, 3.6, 6.4),
        ("house_n3", 296.0, 15.0, 0.08, "b", 5.2, 3.8, 7.0),
        ("house_n4", 310.0, 12.0, 0.45, "a", 4.6, 3.6, 6.4),
        ("house_s1", 265.0, -26.0, -0.04, "a", 4.6, 3.6, 6.4),
        ("house_s2", 281.0, -27.0, 0.05, "b", 5.2, 3.8, 7.0),
        ("house_s3", 297.0, -25.0, -0.10, "a", 4.6, 3.6, 6.4),
        ("house_s4", 312.0, -21.0, -0.40, "b", 5.2, 3.8, 7.0),
        ("house_e1", 316.0, -1.0, 1.57, "a", 3.6, 4.6, 6.4),
        ("house_e2", 316.0, -12.0, 1.52, "b", 3.8, 5.2, 7.0),
        ("house_fl1", 254.0, 29.0, 0.02, "a", 4.6, 3.6, 6.4),
        ("house_fl2", 274.0, -39.0, -0.05, "b", 5.2, 3.8, 7.0),
    ]
    return trees, boulders, walls, towers, houses


def write_sdf(trees, boulders, walls, towers, houses) -> None:
    asset_uri = ASSETS_DIR.resolve().as_posix()
    gz_models = (BRINGUP_DIR / "models").resolve().as_posix()

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<sdf version="1.9"><world name="forest_village_valley">',
        '  <physics type="ode"><max_step_size>0.004</max_step_size><real_time_factor>1.0</real_time_factor><real_time_update_rate>250</real_time_update_rate></physics>',
        '  <plugin name="gz::sim::systems::Physics" filename="gz-sim-physics-system"/>',
        '  <plugin name="gz::sim::systems::UserCommands" filename="gz-sim-user-commands-system"/>',
        '  <plugin name="gz::sim::systems::SceneBroadcaster" filename="gz-sim-scene-broadcaster-system"/>',
        '  <plugin name="gz::sim::systems::Contact" filename="gz-sim-contact-system"/>',
        '  <plugin name="gz::sim::systems::Imu" filename="gz-sim-imu-system"/>',
        '  <plugin name="gz::sim::systems::AirPressure" filename="gz-sim-air-pressure-system"/>',
        '  <plugin name="gz::sim::systems::Magnetometer" filename="gz-sim-magnetometer-system"/>',
        '  <plugin name="gz::sim::systems::ApplyLinkWrench" filename="gz-sim-apply-link-wrench-system"/>',
        '  <plugin name="gz::sim::systems::NavSat" filename="gz-sim-navsat-system"/>',
        '  <plugin name="gz::sim::systems::Sensors" filename="gz-sim-sensors-system"><render_engine>ogre2</render_engine></plugin>',
        '  <gravity>0 0 -9.8</gravity><magnetic_field>0 2.38e-05 -4.2e-05</magnetic_field><atmosphere type="adiabatic"/>',
        '  <scene><grid>false</grid><ambient>0.72 0.74 0.78 1</ambient><background>0.56 0.74 0.92 1</background><shadows>false</shadows></scene>',
        '  <light name="sun" type="directional"><pose>0 0 300 0 0 0</pose><cast_shadows>false</cast_shadows><intensity>1.4</intensity><direction>-0.42 0.30 -0.82</direction><diffuse>1.0 0.95 0.86 1</diffuse><specular>0.15 0.15 0.15 1</specular></light>',
        '  <model name="valley_collision_plane"><static>true</static><link name="link"><collision name="c"><geometry><plane><normal>0 0 1</normal><size>800 800</size></plane></geometry></collision></link></model>',
        f'  <model name="valley_terrain"><static>true</static><link name="link"><visual name="v"><geometry><mesh><uri>file://{asset_uri}/valley_terrain.obj</uri></mesh></geometry>{_mat(asset_uri, "valley_ground.png", "0.95 0.95 0.95 1")}</visual></link></model>',
    ]

    obs = {"trees": [], "boulders": [], "walls": [], "towers": [], "houses": [], "goal": {"x": GOAL_X, "y": GOAL_Y, "z": round(z_ground(GOAL_X, GOAL_Y), 2)}}
    for idx, (x, y, zg, is_pine, scale, yaw, col_r) in enumerate(trees):
        pref, tex = ("pine", "pine_foliage.png") if is_pine else ("oak", "oak_foliage.png")
        h_col = (11.2 if is_pine else 8.8) * scale
        lines.append(
            f'  <model name="tree_{idx:03d}"><static>true</static><pose>{x:.2f} {y:.2f} {zg-0.15:.2f} 0 0 {yaw:.3f}</pose><link name="l">'
            f'<collision name="c"><pose>0 0 {h_col*0.5:.2f} 0 0 0</pose><geometry><cylinder><radius>{col_r:.2f}</radius><length>{h_col:.2f}</length></cylinder></geometry></collision>'
            f'<visual name="vt"><geometry><mesh><uri>file://{asset_uri}/{pref}_trunk.obj</uri><scale>{scale:.3f} {scale:.3f} {scale:.3f}</scale></mesh></geometry>{_mat(asset_uri, "bark.png", "0.9 0.85 0.8 1")}</visual>'
            f'<visual name="vc"><geometry><mesh><uri>file://{asset_uri}/{pref}_canopy.obj</uri><scale>{scale:.3f} {scale:.3f} {scale:.3f}</scale></mesh></geometry>{_mat(asset_uri, tex, "0.95 0.98 0.92 1")}</visual></link></model>'
        )
        obs["trees"].append({"x": round(x, 2), "y": round(y, 2), "z": round(zg, 2), "r": round(col_r, 2), "h": round(h_col, 2), "pine": is_pine})

    for idx, (bx, by, zg, sc, r, h) in enumerate(boulders):
        lines.append(
            f'  <model name="boulder_{idx:02d}"><static>true</static><pose>{bx:.2f} {by:.2f} {zg-0.3:.2f} 0 0 {idx*0.9:.2f}</pose><link name="l">'
            f'<collision name="c"><pose>0 0 {h*0.5:.2f} 0 0 0</pose><geometry><cylinder><radius>{r:.2f}</radius><length>{h:.2f}</length></cylinder></geometry></collision>'
            f'<visual name="v"><geometry><mesh><uri>file://{asset_uri}/boulder.obj</uri><scale>{sc:.2f} {sc:.2f} {sc:.2f}</scale></mesh></geometry>{_mat(asset_uri, "rock.png")}</visual></link></model>'
        )
        obs["boulders"].append({"x": round(bx, 2), "y": round(by, 2), "r": round(r, 2), "h": round(h, 2)})

    for idx, (wx, wy, zg, yaw, hx, hy, h) in enumerate(walls):
        lines.append(
            f'  <model name="wall_{idx:02d}"><static>true</static><pose>{wx:.2f} {wy:.2f} {zg-0.1:.2f} 0 0 {yaw:.2f}</pose><link name="l">'
            f'<collision name="c"><pose>0 0 {h*0.5:.2f} 0 0 0</pose><geometry><box><size>{hx*2:.2f} {hy*2:.2f} {h:.2f}</size></box></geometry></collision>'
            f'<visual name="v"><geometry><mesh><uri>file://{asset_uri}/barrier_wall.obj</uri></mesh></geometry>{_mat(asset_uri, "concrete_wall.png")}</visual></link></model>'
        )
        obs["walls"].append({"x": round(wx, 2), "y": round(wy, 2), "hx": hx, "hy": hy, "h": h})

    for idx, (tx, ty, zg, r, h) in enumerate(towers):
        lines.append(
            f'  <model name="tower_{idx:02d}"><static>true</static><pose>{tx:.2f} {ty:.2f} {zg-0.1:.2f} 0 0 0</pose><link name="l">'
            f'<collision name="c"><pose>0 0 {h*0.5:.2f} 0 0 0</pose><geometry><box><size>{r*2:.2f} {r*2:.2f} {h:.2f}</size></box></geometry></collision>'
            f'<visual name="v"><geometry><mesh><uri>file://{asset_uri}/watchtower.obj</uri></mesh></geometry>{_mat(asset_uri, "wood_tower.png")}</visual></link></model>'
        )
        obs["towers"].append({"x": round(tx, 2), "y": round(ty, 2), "r": r, "h": h})

    for name, x, y, yaw, kind, hx, hy, h in houses:
        zg = z_ground(x, y)
        wt = "house_a_wall.png" if kind == "a" else "house_b_wall.png"
        rt = "roof_terracotta.png" if kind == "a" else "roof_slate.png"
        lines.append(
            f'  <model name="{name}"><static>true</static><pose>{x:.2f} {y:.2f} {zg-0.1:.2f} 0 0 {yaw:.3f}</pose><link name="l">'
            f'<collision name="c"><pose>0 0 {h*0.5:.2f} 0 0 0</pose><geometry><box><size>{hx*2:.2f} {hy*2:.2f} {h:.2f}</size></box></geometry></collision>'
            f'<visual name="vw"><geometry><mesh><uri>file://{asset_uri}/village_house_{kind}_walls.obj</uri></mesh></geometry>{_mat(asset_uri, wt)}</visual>'
            f'<visual name="vr"><geometry><mesh><uri>file://{asset_uri}/village_house_{kind}_roof.obj</uri></mesh></geometry>{_mat(asset_uri, rt)}</visual></link></model>'
        )
        obs["houses"].append({"name": name, "x": x, "y": y, "hx": hx, "hy": hy, "h": h})

    vehicles = [
        ("target_red", f"file://{gz_models}/hatchback_red", GOAL_X, GOAL_Y, 0.25),
        ("outpost_pickup", f"file://{gz_models}/pickup", 184.0, lane_center(184.0) + 11.5, 0.15),
        ("outpost_suv", f"file://{gz_models}/suv", 212.0, lane_center(212.0) - 11.0, -0.22),
        ("village_pickup", f"file://{gz_models}/pickup", 272.0, 4.5, -0.30),
        ("village_suv", f"file://{gz_models}/suv", 279.0, -15.5, 0.18),
        ("village_blue", f"file://{gz_models}/hatchback_blue", 302.0, -12.5, 2.85),
    ]
    for vn, uri, vx, vy, vyaw in vehicles:
        lines.append(f'  <include><name>{vn}</name><uri>{uri}</uri><pose>{vx:.2f} {vy:.2f} {z_ground(vx, vy):.2f} 0 0 {vyaw:.2f}</pose><static>true</static></include>')

    lines += ['  <include><uri>model://x500_valley</uri><name>x500_valley_0</name><pose>0 0 0.25 0 0 0</pose></include>', '</world></sdf>', '']
    OUT_WORLD.write_text("\n".join(lines), encoding="utf-8")
    OUT_OBS.parent.mkdir(parents=True, exist_ok=True)
    OUT_OBS.write_text(json.dumps(obs, indent=2), encoding="utf-8")
    total_obs = len(trees) + len(boulders) + len(walls) + len(towers) + len(houses)
    print(f"[VALLEY v7.1] {total_obs} 3D obstacles ({len(trees)} trees, {len(boulders)} boulders, {len(walls)} walls, {len(towers)} towers, {len(houses)} houses) -> {OUT_WORLD}")


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    WORLDS_DIR.mkdir(parents=True, exist_ok=True)
    generate_textures()
    build_meshes()
    write_sdf(*place_world_objects())


if __name__ == "__main__":
    main()
