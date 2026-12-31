#!/usr/bin/env python3
"""Anti-aliased TrueType Tactical HUD renderer for live FPV/chase/GCS video feeds.

Uses OpenCV LINE_AA vector graphics + Pillow TrueType typography (zero Hershey text).
Designed for low CPU overhead (< 10 ms per 960x540 frame) with cached fonts.
"""
from __future__ import annotations

import math
import os
import time
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# BGR color palette matching the dark-mode AEGIS GCS theme
COL_BG_DARK = (14, 11, 8)        # #080b0e
COL_PANEL = (28, 20, 14)         # #0e141c
COL_BORDER = (80, 62, 46)        # slate border
COL_CYAN = (248, 189, 56)        # #38bdf8
COL_CYAN_DIM = (160, 120, 40)
COL_EMERALD = (129, 185, 16)     # #10b981
COL_AMBER = (11, 158, 245)       # #f59e0b
COL_CRIMSON = (68, 68, 239)      # #ef4444
COL_WHITE = (245, 242, 236)      # soft white
COL_MUTED = (160, 150, 138)      # slate-300

# RGB equivalents for Pillow text
RGB_WHITE = (236, 242, 245)
RGB_CYAN = (56, 189, 248)
RGB_EMERALD = (16, 185, 129)
RGB_AMBER = (245, 158, 11)
RGB_CRIMSON = (239, 68, 68)
RGB_MUTED = (148, 163, 184)
RGB_DARK = (9, 13, 20)

_FONT_CANDIDATES = {
    "mono_bold": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ],
    "mono": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ],
    "ui_bold": [
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ],
    "ui": [
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ],
}

_FONT_CACHE: Dict[Tuple[str, int], ImageFont.ImageFont] = {}
_RESOLVED_PATHS: Dict[str, Optional[str]] = {}


def _resolve_font_path(kind: str) -> Optional[str]:
    if kind not in _RESOLVED_PATHS:
        found = None
        for path in _FONT_CANDIDATES.get(kind, []):
            if os.path.isfile(path):
                found = path
                break
        _RESOLVED_PATHS[kind] = found
    return _RESOLVED_PATHS[kind]


def get_font(kind: str = "mono_bold", size: int = 14) -> ImageFont.ImageFont:
    key = (kind, size)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    path = _resolve_font_path(kind)
    if path is not None:
        try:
            font = ImageFont.truetype(path, size=size)
            _FONT_CACHE[key] = font
            return font
        except OSError:
            pass
    font = ImageFont.load_default()
    _FONT_CACHE[key] = font
    return font


def _alpha_rect(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color_bgr: Tuple[int, int, int] = COL_PANEL,
    alpha: float = 0.68,
    border_bgr: Optional[Tuple[int, int, int]] = COL_BORDER,
    border_thickness: int = 1,
) -> None:
    h, w = img.shape[:2]
    x1c, y1c = max(0, x1), max(0, y1)
    x2c, y2c = min(w, x2), min(h, y2)
    if x2c <= x1c or y2c <= y1c:
        return
    roi = img[y1c:y2c, x1c:x2c]
    patch = np.empty_like(roi)
    patch[:] = color_bgr
    cv2.addWeighted(patch, alpha, roi, 1.0 - alpha, 0.0, roi)
    if border_bgr is not None and border_thickness > 0:
        cv2.rectangle(img, (x1c, y1c), (x2c - 1, y2c - 1), border_bgr, border_thickness, cv2.LINE_AA)


def _state_palette(state: str, spoof_detected: bool, comms_cut: bool):
    s = (state or "").upper()
    if spoof_detected or any(k in s for k in ("SPOOF", "FAIL", "ABORT", "CRASH")):
        return COL_CRIMSON, RGB_CRIMSON
    if any(k in s for k in ("IMPACT", "SPLASH")):
        return COL_CRIMSON, RGB_CRIMSON
    if comms_cut or any(k in s for k in ("EVADE", "AVOID", "SEARCH", "REACQ", "WARN", "HOLD", "COAST")):
        return COL_AMBER, RGB_AMBER
    if any(k in s for k in ("LOCK", "INTERCEPT", "PURSUIT", "CRUISE", "NOMINAL", "ACTIVE", "NAV", "OK")):
        return COL_EMERALD, RGB_EMERALD
    return COL_CYAN, RGB_CYAN


def _draw_compass_tape(
    img: np.ndarray,
    cx: int,
    y_top: int,
    width: int,
    yaw_deg: float,
    texts: list,
) -> None:
    x1 = cx - width // 2
    x2 = cx + width // 2
    y2 = y_top + 38
    _alpha_rect(img, x1, y_top, x2, y2, COL_PANEL, 0.62, COL_BORDER, 1)

    yaw_norm = yaw_deg % 360.0
    px_per_deg = width / 90.0  # +/- 45 deg visible
    cardinals = {0: "N", 45: "NE", 90: "E", 135: "SE", 180: "S", 225: "SW", 270: "W", 315: "NW"}
    font_sm = get_font("mono_bold", 11)

    start_deg = int(math.floor((yaw_norm - 45.0) / 5.0) * 5)
    end_deg = int(math.ceil((yaw_norm + 45.0) / 5.0) * 5)
    for deg in range(start_deg, end_deg + 1, 5):
        delta = deg - yaw_norm
        x = int(round(cx + delta * px_per_deg))
        if x < x1 + 6 or x > x2 - 6:
            continue
        d_mod = deg % 360
        if d_mod % 15 == 0:
            cv2.line(img, (x, y2 - 12), (x, y2 - 2), COL_CYAN, 1, cv2.LINE_AA)
            label = cardinals.get(d_mod, f"{d_mod:03d}")
            col = RGB_CYAN if d_mod in (0, 90, 180, 270) else RGB_MUTED
            texts.append((x, y_top + 8, label, font_sm, col, "ma"))
        else:
            cv2.line(img, (x, y2 - 6), (x, y2 - 2), COL_MUTED, 1, cv2.LINE_AA)

    # Center marker caret + readout pill
    pts = np.array([[cx - 5, y2 + 2], [cx + 5, y2 + 2], [cx, y2 - 5]], np.int32)
    cv2.fillConvexPoly(img, pts, COL_CYAN, cv2.LINE_AA)
    _alpha_rect(img, cx - 28, y2 + 4, cx + 28, y2 + 24, COL_BG_DARK, 0.85, COL_CYAN, 1)
    texts.append((cx, y2 + 14, f"{int(round(yaw_norm)) % 360:03d}°", get_font("mono_bold", 12), RGB_WHITE, "mm"))


def _draw_pitch_ladder(
    img: np.ndarray,
    cx: int,
    cy: int,
    roll_deg: float,
    pitch_deg: float,
    accent_bgr: Tuple[int, int, int],
    accent_rgb: Tuple[int, int, int],
    texts: list,
) -> None:
    h, w = img.shape[:2]
    safe_r = min(w, h) * 0.27
    px_per_deg = 4.2
    rad = math.radians(-roll_deg)
    ca, sa = math.cos(rad), math.sin(rad)

    def rot(dx: float, dy: float) -> Tuple[int, int]:
        return (int(round(cx + dx * ca - dy * sa)), int(round(cy + dx * sa + dy * ca)))

    # Boresight / flight path marker
    cv2.circle(img, (cx, cy), 7, accent_bgr, 1, cv2.LINE_AA)
    cv2.line(img, (cx - 18, cy), (cx - 8, cy), accent_bgr, 2, cv2.LINE_AA)
    cv2.line(img, (cx + 8, cy), (cx + 18, cy), accent_bgr, 2, cv2.LINE_AA)
    cv2.line(img, (cx, cy - 13), (cx, cy - 8), accent_bgr, 2, cv2.LINE_AA)

    font_rung = get_font("mono", 10)
    # Horizon line (0 deg) + +/-10, +/-20 rungs
    for p_deg in (-20, -10, 0, 10, 20):
        dy = (pitch_deg - p_deg) * px_per_deg
        if abs(dy) > safe_r:
            continue
        if p_deg == 0:
            p1, p2 = rot(-96, dy), rot(-28, dy)
            p3, p4 = rot(28, dy), rot(96, dy)
            cv2.line(img, p1, p2, accent_bgr, 1, cv2.LINE_AA)
            cv2.line(img, p3, p4, accent_bgr, 1, cv2.LINE_AA)
        else:
            half_w = 56 if abs(p_deg) == 10 else 44
            gap = 22
            tick = 6 if p_deg > 0 else -6
            l1, l2 = rot(-half_w, dy), rot(-gap, dy)
            r1, r2 = rot(gap, dy), rot(half_w, dy)
            lt, rt = rot(-half_w, dy + tick), rot(half_w, dy + tick)
            col = COL_CYAN_DIM if p_deg > 0 else COL_MUTED
            cv2.line(img, l1, l2, col, 1, cv2.LINE_AA)
            cv2.line(img, r1, r2, col, 1, cv2.LINE_AA)
            cv2.line(img, l1, lt, col, 1, cv2.LINE_AA)
            cv2.line(img, r2, rt, col, 1, cv2.LINE_AA)
            tx, ty = rot(half_w + 14, dy)
            texts.append((tx, ty, f"{p_deg:+d}", font_rung, RGB_MUTED, "mm"))

    # Subtle top bank angle arc
    arc_r = int(min(w, h) * 0.24)
    if arc_r > 70:
        cv2.ellipse(img, (cx, cy), (arc_r, arc_r), 0, -120, -60, COL_BORDER, 1, cv2.LINE_AA)
        br = math.radians(max(-35.0, min(35.0, roll_deg)) - 90.0)
        bx = int(round(cx + (arc_r - 2) * math.cos(br)))
        by = int(round(cy + (arc_r - 2) * math.sin(br)))
        cv2.circle(img, (bx, by), 3, accent_bgr, -1, cv2.LINE_AA)


def _draw_side_tape(
    img: np.ndarray,
    side: str,
    x_edge: int,
    cy: int,
    height: int,
    value: float,
    step: int,
    unit: str,
    label: str,
    texts: list,
) -> None:
    tape_w = 54
    y1 = cy - height // 2
    y2 = cy + height // 2
    x1 = x_edge if side == "left" else x_edge - tape_w
    x2 = x1 + tape_w
    _alpha_rect(img, x1, y1, x2, y2, COL_PANEL, 0.56, COL_BORDER, 1)

    font_lbl = get_font("ui_bold", 10)
    font_tick = get_font("mono", 10)
    font_val = get_font("mono_bold", 13)

    texts.append(((x1 + x2) // 2, y1 - 12, label, font_lbl, RGB_MUTED, "mm"))
    px_per_unit = height / (step * 4.0)
    lo = int(math.floor((value - step * 2.2) / step) * step)
    hi = int(math.ceil((value + step * 2.2) / step) * step)

    box_h = 26
    for v in range(lo, hi + 1, step):
        if v < 0:
            continue
        y = int(round(cy - (v - value) * px_per_unit))
        if y < y1 + 10 or y > y2 - 10:
            continue
        if abs(y - cy) < (box_h // 2 + 10):
            continue
        if side == "left":
            cv2.line(img, (x2 - 8, y), (x2 - 1, y), COL_CYAN_DIM, 1, cv2.LINE_AA)
            texts.append((x2 - 12, y, f"{v}", font_tick, RGB_MUTED, "rm"))
        else:
            cv2.line(img, (x1 + 1, y), (x1 + 8, y), COL_CYAN_DIM, 1, cv2.LINE_AA)
            texts.append((x1 + 12, y, f"{v}", font_tick, RGB_MUTED, "lm"))

    # Active readout callout box
    _alpha_rect(img, x1 - 2, cy - box_h // 2, x2 + 2, cy + box_h // 2, COL_BG_DARK, 0.90, COL_CYAN, 1)
    texts.append(((x1 + x2) // 2, cy, f"{value:.1f}", font_val, RGB_WHITE, "mm"))
    texts.append(((x1 + x2) // 2, y2 + 11, unit, font_tick, RGB_CYAN, "mm"))


def render_clean_hud(
    bgr_frame: np.ndarray,
    telemetry: Optional[Dict] = None,
    target_size: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Render anti-aliased TrueType Tactical HUD onto a BGR frame."""
    t = telemetry or {}
    if bgr_frame is None or bgr_frame.size == 0:
        w, h = target_size or (960, 540)
        return render_standby_frame(w, h, "NO VIDEO SIGNAL", "Awaiting camera stream")

    out = bgr_frame.copy()
    if target_size is not None and (out.shape[1], out.shape[0]) != target_size:
        out = cv2.resize(out, target_size, interpolation=cv2.INTER_LINEAR)

    h, w = out.shape[:2]
    cx, cy = w // 2, h // 2

    mode = str(t.get("mode", "STANDBY")).upper()
    state = str(t.get("state", "IDLE")).upper()
    nav_source = str(t.get("nav_source", "GNSS")).upper()
    feed_label = str(t.get("feed_label", "FPV")).upper()
    ew_status = str(t.get("ew_status", "NOMINAL")).upper()
    speed_mps = float(t.get("speed_mps", 0.0) or 0.0)
    alt_m = float(t.get("alt_m", 0.0) or 0.0)
    roll_deg = float(t.get("roll_deg", 0.0) or 0.0)
    pitch_deg = float(t.get("pitch_deg", 0.0) or 0.0)
    yaw_deg = float(t.get("yaw_deg", 0.0) or 0.0)
    range_m = t.get("range_m", None)
    fps = float(t.get("fps", 0.0) or 0.0)
    spoof_detected = bool(t.get("spoof_detected", False))
    comms_cut = bool(t.get("comms_cut", False))
    locked = bool(t.get("locked", False))

    accent_bgr, accent_rgb = _state_palette(state, spoof_detected, comms_cut)
    texts = []  # (x, y, string, font, rgb, anchor)

    # Subtle edge corner brackets
    blen = 22
    pad = 10
    for (px, py, sx, sy) in (
        (pad, pad, 1, 1),
        (w - pad, pad, -1, 1),
        (pad, h - pad, 1, -1),
        (w - pad, h - pad, -1, -1),
    ):
        cv2.line(out, (px, py), (px + sx * blen, py), COL_CYAN_DIM, 2, cv2.LINE_AA)
        cv2.line(out, (px, py), (px, py + sy * blen), COL_CYAN_DIM, 2, cv2.LINE_AA)

    # Top-left mode + state badge
    _alpha_rect(out, 18, 16, 268, 62, COL_PANEL, 0.72, COL_BORDER, 1)
    cv2.rectangle(out, (18, 16), (22, 62), accent_bgr, -1)
    texts.append((32, 29, mode, get_font("ui_bold", 12), RGB_CYAN, "lm"))
    texts.append((32, 48, state[:22], get_font("mono_bold", 14), accent_rgb, "lm"))

    # Top-center compass tape (hide if frame too narrow)
    if w >= 640:
        _draw_compass_tape(out, cx, 16, min(320, w // 3), yaw_deg, texts)

    # Top-right nav source + FPS + feed tag
    _alpha_rect(out, w - 234, 16, w - 18, 62, COL_PANEL, 0.72, COL_BORDER, 1)
    nav_rgb = RGB_EMERALD if "VPS" in nav_source or "FLOW" in nav_source else (RGB_CRIMSON if spoof_detected else RGB_CYAN)
    texts.append((w - 28, 29, f"NAV  {nav_source[:14]}", get_font("mono_bold", 12), nav_rgb, "rm"))
    texts.append((w - 28, 48, f"{feed_label[:12]}  |  {fps:4.1f} FPS", get_font("mono", 11), RGB_MUTED, "rm"))

    # Center pitch ladder + boresight reticle
    if h >= 320 and w >= 480:
        _draw_pitch_ladder(out, cx, cy, roll_deg, pitch_deg, accent_bgr, accent_rgb, texts)

    # Side tapes (speed left, altitude right)
    if h >= 340 and w >= 560:
        tape_h = min(210, int(h * 0.42))
        _draw_side_tape(out, "left", 18, cy + 8, tape_h, max(0.0, speed_mps), 5, "m/s", "SPD", texts)
        _draw_side_tape(out, "right", w - 18, cy + 8, tape_h, max(0.0, alt_m), 5, "m", "AGL", texts)

    # Bottom-left lock pill
    lock_col = COL_EMERALD if locked else COL_BORDER
    lock_rgb = RGB_EMERALD if locked else RGB_MUTED
    lock_txt = "LOCK: ACTIVE" if locked else "LOCK: SEARCH"
    _alpha_rect(out, 18, h - 50, 178, h - 18, COL_PANEL, 0.74, lock_col, 1)
    cv2.circle(out, (33, h - 34), 4, lock_col if locked else COL_MUTED, -1, cv2.LINE_AA)
    texts.append((46, h - 34, lock_txt, get_font("mono_bold", 11), lock_rgb, "lm"))

    # Bottom-right compact status card
    _alpha_rect(out, w - 252, h - 50, w - 18, h - 18, COL_PANEL, 0.74, COL_BORDER, 1)
    rng_str = f"{float(range_m):.1f} m" if range_m is not None else "--.- m"
    ew_short = "SPOOF!" if spoof_detected else ("CUT" if comms_cut else ew_status[:8])
    ew_rgb = RGB_CRIMSON if spoof_detected else (RGB_AMBER if comms_cut else RGB_EMERALD)
    texts.append((w - 240, h - 34, f"RNG {rng_str}", get_font("mono_bold", 11), RGB_WHITE, "lm"))
    texts.append((w - 30, h - 34, f"EW {ew_short}", get_font("mono_bold", 11), ew_rgb, "rm"))

    # Alert banner when spoof detected or comms cut
    if spoof_detected or comms_cut:
        pulse = 0.55 + 0.35 * (0.5 + 0.5 * math.sin(time.time() * 7.0))
        if spoof_detected:
            b_bgr, b_rgb = COL_CRIMSON, RGB_WHITE
            msg = "ALERT: GNSS SPOOF DETECTED  |  FAILOVER TO VISUAL-VPS LATCHED"
        else:
            b_bgr, b_rgb = COL_AMBER, RGB_DARK
            msg = "CAUTION: DATALINK LOST  |  AUTONOMOUS TERMINAL MODE ACTIVE"
        bw = min(w - 60, 560)
        bx1, bx2 = cx - bw // 2, cx + bw // 2
        by1, by2 = 76, 108
        _alpha_rect(out, bx1, by1, bx2, by2, b_bgr, pulse, RGB_WHITE[::-1], 1)
        texts.append((cx, (by1 + by2) // 2, msg, get_font("ui_bold", 12), b_rgb, "mm"))

    # Single Pillow TrueType draw pass
    rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_img)
    for (x, y, s, font, col, anchor) in texts:
        draw.text((x, y), s, font=font, fill=col, anchor=anchor)

    return cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)


def render_standby_frame(width: int = 960, height: int = 540, title: str = "NO SIGNAL", subtitle: str = "Waiting for stream...") -> np.ndarray:
    """Clean dark-grid standby canvas rendered with TrueType typography."""
    img = np.empty((height, width, 3), dtype=np.uint8)
    img[:] = COL_BG_DARK

    # Subtle tactical grid
    step = 48
    for x in range(0, width, step):
        cv2.line(img, (x, 0), (x, height), (24, 19, 14), 1)
    for y in range(0, height, step):
        cv2.line(img, (0, y), (width, y), (24, 19, 14), 1)

    cx, cy = width // 2, height // 2
    cv2.circle(img, (cx, cy - 8), 72, (48, 36, 26), 1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy - 8), 118, (36, 26, 18), 1, cv2.LINE_AA)
    cv2.line(img, (cx - 140, cy - 8), (cx + 140, cy - 8), (38, 28, 20), 1, cv2.LINE_AA)
    cv2.line(img, (cx, cy - 130), (cx, cy + 114), (38, 28, 20), 1, cv2.LINE_AA)

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_img)
    draw.text((cx, cy - 14), title.upper(), font=get_font("ui_bold", 22), fill=RGB_CYAN, anchor="mm")
    draw.text((cx, cy + 16), subtitle, font=get_font("mono", 13), fill=RGB_MUTED, anchor="mm")
    return cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)


def render_demo_camera_frame(t_sec: float, telemetry: Dict, width: int = 960, height: int = 540) -> np.ndarray:
    """Animated synthetic terrain + target horizon frame for --demo mode."""
    img = np.empty((height, width, 3), dtype=np.uint8)
    pitch_px = int(telemetry.get("pitch_deg", 0.0) * 4.0)
    horizon_y = max(80, min(height - 80, height // 2 + pitch_px))

    # Sky gradient (deep twilight aerospace blue)
    sky_y = np.linspace(0, 1, horizon_y, dtype=np.float32)[:, None]
    sky_b = (42 + 48 * sky_y).astype(np.uint8)
    sky_g = (26 + 32 * sky_y).astype(np.uint8)
    sky_r = (16 + 18 * sky_y).astype(np.uint8)
    img[:horizon_y, :, 0] = sky_b
    img[:horizon_y, :, 1] = sky_g
    img[:horizon_y, :, 2] = sky_r

    # Ground gradient (dark olive/slate terrain)
    g_h = height - horizon_y
    g_y = np.linspace(0, 1, g_h, dtype=np.float32)[:, None]
    img[horizon_y:, :, 0] = (32 - 14 * g_y).astype(np.uint8)
    img[horizon_y:, :, 1] = (46 - 18 * g_y).astype(np.uint8)
    img[horizon_y:, :, 2] = (30 - 12 * g_y).astype(np.uint8)

    # Perspective ground grid scrolling forward
    cx = width // 2
    scroll = (t_sec * 1.8) % 1.0
    for i in range(-10, 11):
        bx = int(cx + i * 95)
        cv2.line(img, (cx + i * 8, horizon_y), (bx, height), (48, 66, 46), 1, cv2.LINE_AA)
    for k in range(1, 10):
        z = (k - scroll) / 9.0
        if z <= 0.02:
            continue
        gy = int(horizon_y + (z ** 1.8) * (height - horizon_y))
        cv2.line(img, (0, gy), (width, gy), (44, 62, 42), 1, cv2.LINE_AA)

    # Subtle horizon haze line
    cv2.line(img, (0, horizon_y), (width, horizon_y), (110, 96, 82), 1, cv2.LINE_AA)

    # Simulated target box smoothly weaving across field of view
    tx = int(cx + math.sin(t_sec * 0.7) * 180)
    ty = int(horizon_y + 18 + math.cos(t_sec * 0.5) * 28)
    bw, bh = 54, 34
    cv2.rectangle(img, (tx - bw // 2, ty - bh // 2), (tx + bw // 2, ty + bh // 2), COL_AMBER, 1, cv2.LINE_AA)
    cv2.rectangle(img, (tx - 16, ty - 9), (tx + 16, ty + 9), (45, 52, 165), -1)
    cv2.line(img, (tx - bw // 2, ty - bh // 2), (tx - bw // 2 + 12, ty - bh // 2), COL_EMERALD, 2, cv2.LINE_AA)
    cv2.line(img, (tx + bw // 2, ty + bh // 2), (tx + bw // 2 - 12, ty + bh // 2), COL_EMERALD, 2, cv2.LINE_AA)

    # Optical-flow debug vectors on right/left flanks
    for side_x in (200, 260, 700, 760):
        for sy in (horizon_y - 40, horizon_y - 10):
            dx = int((side_x - cx) * 0.04)
            dy = int(-6 * math.sin(t_sec * 2.0 + side_x * 0.02))
            cv2.arrowedLine(img, (side_x, sy), (side_x + dx, sy + dy), COL_CYAN, 1, cv2.LINE_AA, tipLength=0.35)

    return img


if __name__ == "__main__":
    # Quick benchmark + preview image export
    sample_tel = {
        "mode": "v5.0-NOE",
        "state": "EVADE_LEFT",
        "nav_source": "OPTICAL-FLOW",
        "feed_label": "FPV-NOE",
        "ew_status": "NOMINAL",
        "speed_mps": 12.3,
        "alt_m": 4.8,
        "roll_deg": -14.2,
        "pitch_deg": 6.5,
        "yaw_deg": 42.0,
        "range_m": 38.4,
        "fps": 30.0,
        "locked": True,
        "spoof_detected": False,
        "comms_cut": False,
    }
    base = render_demo_camera_frame(1.2, sample_tel)
    times = []
    out = None
    for _ in range(30):
        t0 = time.perf_counter()
        out = render_clean_hud(base, sample_tel)
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    cv2.imwrite("/tmp/gcs_hud_preview.png", out)
    print(f"HUD render p50={times[len(times)//2]:.2f} ms | p95={times[int(len(times)*0.95)]:.2f} ms | saved /tmp/gcs_hud_preview.png")
