#!/usr/bin/env python3
"""v9.0 PX4 Baylands 1.2 km Unified Autonomy Recorder & Live 3x2 Telemetry Wall.

Clean separated 3x2 1080p layout (640x521 per tile, ZERO vertically squished strips, ZERO end-card):
  TL: FPV Camera + Tactical HUD + live YOLO11s target bounding box
  TM: 3rd-Person Chase Cam (real PX4 OpenRobotics/Baylands park)
  TR: True 3D Isometric Voxel Occupancy + 3D A* Spline (native 640x521)
  BL: Depth Perception (RGB-D or OpenVINO MiDaS CPU, natural 4:3 aspect)
  BM: Nadir Patch + SAT-NCC Correlation Heatmap (top) + Live EW Spoof CUSUM Plot (bottom)
  BR: Baylands Overhead Map (1.2 km circuit, true track, spoofed GNSS drift ghost)
      + Live 0-1.25 km Elevation Profile Strip + 6-KPI Telemetry Deck
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import os
import pathlib
import signal
import struct
import subprocess
import sys
import threading
import time

import cv2
import numpy as np
from PIL import Image as PilImage, ImageDraw

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
ORTHO_JPG = REPO_ROOT / "maps" / "baylands_ortho_ref.jpg"
DEM_BIN = REPO_ROOT / "maps" / "baylands_dem.bin"
OBS_PTS_NPY = REPO_ROOT / "maps" / "baylands_obs_pts.npy"
META_JSON = REPO_ROOT / "maps" / "baylands_meta.json"
ABLATION_CSV = REPO_ROOT / "docs" / "results" / "baylands_ablation.csv"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import tactical_hud  # noqa: E402

BANNER_H = 38
TILE_W, TILE_H = 640, 521
CLEANUP_TOKENS = ["gz sim", "px4_sitl", "/px4", "MicroXRCEAgent", "parameter_bridge", "valley_planner_node", "yolo_detector"]


def safe_cleanup() -> None:
    my_pid = os.getpid()
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            out = subprocess.check_output(["ps", "-eo", "pid,args"], text=True, timeout=3.0)
        except Exception:
            return
        killed = False
        for line in out.splitlines()[1:]:
            parts = line.strip().split(None, 1)
            if len(parts) != 2:
                continue
            try:
                pid = int(parts[0])
            except ValueError:
                continue
            args = parts[1]
            if pid == my_pid or "python3 -c" in args or "record_baylands_demo.py" in args:
                continue
            if any(tok in args for tok in CLEANUP_TOKENS):
                try:
                    os.kill(pid, sig)
                    killed = True
                except OSError:
                    pass
        if not killed:
            break
        time.sleep(1.0 if sig == signal.SIGTERM else 0.4)


def load_dem_binary(path: pathlib.Path):
    if not path.is_file():
        return None
    raw = path.read_bytes()
    nx, ny = struct.unpack_from("<ii", raw, 0)
    xmin, xmax, ymin, ymax = struct.unpack_from("<dddd", raw, 8)
    arr = np.frombuffer(raw, dtype=np.float32, offset=40).reshape((ny, nx))
    return arr, (nx, ny, xmin, xmax, ymin, ymax)


def sample_dem(dem_tuple, x: float, y: float) -> float:
    if dem_tuple is None:
        return -1.5
    arr, (nx, ny, xmin, xmax, ymin, ymax) = dem_tuple
    fx = max(0.0, min(nx - 1.001, (x - xmin) / (xmax - xmin) * (nx - 1)))
    fy = max(0.0, min(ny - 1.001, (y - ymin) / (ymax - ymin) * (ny - 1)))
    ix, iy = int(fx), int(fy)
    tx, ty = fx - ix, fy - iy
    v00, v10 = float(arr[iy, ix]), float(arr[iy, ix + 1])
    v01, v11 = float(arr[iy + 1, ix]), float(arr[iy + 1, ix + 1])
    return (v00 * (1 - tx) + v10 * tx) * (1 - ty) + (v01 * (1 - tx) + v11 * tx) * ty


_PIL_FONTS: dict = {}
_FONT_PATHS = {
    "sans_bold": "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "sans": "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "mono_bold": "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
}

# Anduril / Skydio obsidian-slate palette (BGR)
_BG_CANVAS = (15, 11, 9)      # #090B0F
_BG_CARD = (31, 22, 17)       # #11161F
_BG_CARD_ALT = (24, 17, 13)   # #0D1118
_BG_GLASS = (23, 15, 11)      # #0B0F17
_BORDER = (61, 45, 36)        # #242D3D
_BORDER_SUBTLE = (46, 35, 28)
_C_CYAN = (248, 189, 56)      # #38BDF8
_C_EMERALD = (94, 197, 34)    # #22C55E
_C_AMBER = (11, 158, 245)     # #F59E0B
_C_CRIMSON = (68, 68, 239)    # #EF4444
_C_MUTED_BGR = (184, 163, 148)

# RGB equivalents for Pillow text
_RGB_WHITE = (241, 245, 249)
_RGB_MUTED = (148, 163, 184)
_RGB_CYAN = (56, 189, 248)
_RGB_EMERALD = (34, 197, 94)
_RGB_AMBER = (245, 158, 11)
_RGB_CRIMSON = (239, 68, 68)

_PHASE_LABELS = {
    "INIT": "STANDBY",
    "ARM": "ARMING",
    "TAKEOFF": "TAKEOFF",
    "VALLEY_3D_PLAN": "TERRAIN FLIGHT",
    "VILLAGE_ACQUIRE": "TARGET ACQUIRE",
    "TERMINAL_STRIKE": "TERMINAL STRIKE",
    "IMPACT": "IMPACT",
    "LAND": "LANDING",
}

_INTENT_STYLE = {
    "NOE":     ((94, 197, 34),  (34, 197, 94)),
    "CLIMB":   ((248, 189, 56), (56, 189, 248)),
    "DESCEND": ((129, 212, 85), (85, 212, 129)),
    "CAUTION": ((11, 158, 245), (245, 158, 11)),
    "STRIKE":  ((68, 68, 239),  (239, 68, 68)),
    "EVADE":   ((235, 110, 255), (255, 110, 235)),
}


def _get_font(size: int, kind: str = "sans_bold"):
    if kind is True:
        kind = "sans_bold"
    elif kind is False:
        kind = "sans"
    size = max(10, int(size))
    key = (kind, size)
    if key in _PIL_FONTS:
        return _PIL_FONTS[key]
    try:
        from PIL import ImageFont
        path = _FONT_PATHS.get(kind, _FONT_PATHS["sans_bold"])
        font = ImageFont.truetype(path, size)
    except Exception:
        font = None
    _PIL_FONTS[key] = font
    return font


def _glass_rect(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    bgr=_BG_GLASS,
    alpha: float = 0.72,
    border_bgr=None,
    border_w: int = 1,
) -> None:
    h, w = img.shape[:2]
    x1c, y1c = max(0, int(x1)), max(0, int(y1))
    x2c, y2c = min(w, int(x2)), min(h, int(y2))
    if x2c <= x1c or y2c <= y1c:
        return
    roi = img[y1c:y2c, x1c:x2c]
    patch = np.empty_like(roi)
    patch[:] = bgr
    cv2.addWeighted(patch, alpha, roi, 1.0 - alpha, 0.0, roi)
    if border_bgr is not None and border_w > 0:
        cv2.rectangle(img, (x1c, y1c), (x2c - 1, y2c - 1), border_bgr, border_w, cv2.LINE_AA)


def _draw_brackets(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color_bgr,
    thickness: int = 2,
    frac: float = 0.22,
    min_len: int = 10,
    max_len: int = 28,
) -> None:
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    seg = max(min_len, min(max_len, int(min(bw, bh) * frac)))
    for px, py, sx, sy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (px, py), (px + sx * seg, py), color_bgr, thickness, cv2.LINE_AA)
        cv2.line(img, (px, py), (px, py + sy * seg), color_bgr, thickness, cv2.LINE_AA)


_TEXT_CACHE: dict = {}


def _render_text_alpha(text: str, font, max_cache: int = 512):
    """Cache tight grayscale anti-aliased alpha mask for (text, font) — zero full-frame PIL copy."""
    key = (text, id(font))
    hit = _TEXT_CACHE.get(key)
    if hit is not None:
        return hit
    from PIL import Image, ImageDraw
    box = font.getbbox(text)
    tw = max(1, box[2] - box[0] + 2)
    th = max(1, box[3] - box[1] + 2)
    im = Image.new("L", (tw, th), 0)
    draw = ImageDraw.Draw(im)
    draw.text((-box[0] + 1, -box[1] + 1), text, font=font, fill=255)
    alpha = np.asarray(im, dtype=np.float32) * (1.0 / 255.0)
    res = (alpha, box[0] - 1, box[1] - 1, tw, th)
    if len(_TEXT_CACHE) > max_cache:
        _TEXT_CACHE.clear()
    _TEXT_CACHE[key] = res
    return res


def _blit_text(canvas: np.ndarray, x: int, y: int, text: str, font, rgb, anchor: str = "lm") -> None:
    """Alpha-blend a cached tight TrueType glyph mask directly onto a BGR canvas ROI."""
    if not text or font is None:
        return
    alpha, bx, by, tw, th = _render_text_alpha(text, font)
    ch, cw = canvas.shape[:2]
    # Compute top-left matching Pillow's common anchors (lm, rm, mm, lb, rb)
    if anchor.startswith("r"):
        ox = x - tw
    elif anchor.startswith("m"):
        ox = x - tw // 2
    else:
        ox = x
    if anchor.endswith("b"):
        oy = y - th
    elif anchor.endswith("m"):
        oy = y - th // 2
    else:
        oy = y

    x1, y1 = max(0, ox), max(0, oy)
    x2, y2 = min(cw, ox + tw), min(ch, oy + th)
    if x2 <= x1 or y2 <= y1:
        return
    mx1, my1 = x1 - ox, y1 - oy
    mx2, my2 = mx1 + (x2 - x1), my1 + (y2 - y1)
    a = alpha[my1:my2, mx1:mx2, None]
    roi = canvas[y1:y2, x1:x2]
    col = np.array([rgb[2], rgb[1], rgb[0]], dtype=np.float32)
    roi[:] = np.clip(roi.astype(np.float32) * (1.0 - a) + col * a, 0.0, 255.0).astype(np.uint8)


def _fit_resize(src: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Fast bilinear resize for live 30-60 FPS panels."""
    sh, sw = src.shape[:2]
    if sw == target_w and sh == target_h:
        return src
    return cv2.resize(src, (target_w, target_h), interpolation=cv2.INTER_LINEAR)


def _standby_card(w: int, h: int, title: str, subtitle: str, texts: list, s: float) -> np.ndarray:
    img = np.full((h, w, 3), _BG_CARD_ALT, dtype=np.uint8)
    step = max(24, int(round(42 * s)))
    for x in range(0, w, step):
        cv2.line(img, (x, 0), (x, h), (34, 25, 20), 1)
    for y in range(0, h, step):
        cv2.line(img, (0, y), (w, y), (34, 25, 20), 1)
    cx, cy = w // 2, h // 2
    r = max(18, int(round(36 * s)))
    cv2.circle(img, (cx, cy - int(6 * s)), r, (58, 44, 34), 1, cv2.LINE_AA)
    return img


def stabilize_chase_frame(chase_im: np.ndarray, roll_deg: float, pitch_deg: float, target_size=None) -> np.ndarray:
    """Horizon-levelled 3rd-person chase camera with zero black borders (correct counter-roll sign)."""
    tw, th = target_size if target_size is not None else (TILE_W, TILE_H)
    h, w = chase_im.shape[:2]
    angle = max(-25.0, min(25.0, -roll_deg))
    dy = max(-32.0, min(32.0, -pitch_deg * 2.0))
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, 1.0)
    M[1, 2] += dy
    rot = cv2.warpAffine(chase_im, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    cw, ch = int(w * 0.84), int(h * 0.84)
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    return _fit_resize(rot[y0:y0 + ch, x0:x0 + cw], tw, th)


_COMPOSITOR_CACHE: dict = {"size": None, "canvas": None, "last_bg_t": 0.0, "ortho_key": None, "ortho_bg": None}


def compose_teaser_frame(
    out_w: int,
    out_h: int,
    fpv_im,
    fpv_ar_im,
    chase_im,
    vmap_im,
    depth_im,
    vps_im,
    ortho_raw,
    meta: dict,
    dem_tuple,
    trail_3d: list,
    spoof_trail: list,
    ew_hist: list,
    pos,
    yaw_deg: float,
    roll_filt: float,
    pitch_filt: float,
    fsm: str,
    speed: float,
    metrics: dict,
    dist_m: float,
    total_m: float,
    t_disp: float,
    depth_src: str,
    min_true_clr: float,
    obs_hits: int,
    ar_smoother=None,
    bg_refresh_s: float = 0.125,
    live_fps: float = 0.0,
) -> np.ndarray:
    """Dirty-region 60 FPS Asymmetric Hero compositor: Hero FPV updates every frame, secondary panels cached at ~15 Hz."""
    sx = out_w / 1920.0
    sy = out_h / 1080.0
    s = min(sx, sy)

    def rx(v: float) -> int:
        return int(round(v * sx))

    def ry(v: float) -> int:
        return int(round(v * sy))

    def fsz(px: float, floor: int = 12) -> int:
        return max(floor, int(round(px * s)))

    def t_len(text: str, font) -> int:
        if font is None:
            return len(text) * 8
        return int(round(font.getlength(text)))

    now_m = time.monotonic()
    size_key = (out_w, out_h)
    need_bg = (
        _COMPOSITOR_CACHE["size"] != size_key
        or _COMPOSITOR_CACHE["canvas"] is None
        or (now_m - _COMPOSITOR_CACHE["last_bg_t"]) >= bg_refresh_s
    )
    if need_bg:
        canvas = np.full((out_h, out_w, 3), _BG_CANVAS, dtype=np.uint8)
        _COMPOSITOR_CACHE["size"] = size_key
        _COMPOSITOR_CACHE["canvas"] = canvas
        _COMPOSITOR_CACHE["last_bg_t"] = now_m
    else:
        canvas = _COMPOSITOR_CACHE["canvas"]
    texts: list = []  # (x, y, text, font, rgb, anchor)

    def queue_txt(x, y, text, kind, px, rgb, anchor="lm", floor=11):
        font = _get_font(fsz(px, floor=floor), kind)
        texts.append((int(x), int(y), str(text), font, rgb, anchor))

    def draw_pill(x, y_mid, text, accent_bgr, text_rgb, h_px=28, font_px=13, filled=False, align="left") -> int:
        font = _get_font(fsz(font_px, floor=11), "sans_bold")
        tw = t_len(text, font)
        pad_l = max(14, rx(22))
        pad_r = max(10, rx(13))
        pw = tw + pad_l + pad_r
        hh = max(16, ry(h_px)) // 2
        px1 = int(x) if align == "left" else int(x - pw)
        px2 = px1 + pw
        py1 = int(y_mid - hh)
        py2 = int(y_mid + hh)
        if filled:
            _glass_rect(canvas, px1, py1, px2, py2, bgr=accent_bgr, alpha=0.88, border_bgr=accent_bgr, border_w=1)
            dot_c = (255, 255, 255)
        else:
            _glass_rect(canvas, px1, py1, px2, py2, bgr=(28, 22, 17), alpha=0.88, border_bgr=accent_bgr, border_w=1)
            dot_c = accent_bgr
        cv2.circle(canvas, (px1 + max(8, rx(11)), int(y_mid)), max(3, int(round(3.5 * s))), dot_c, -1, cv2.LINE_AA)
        texts.append((px1 + pad_l, int(y_mid), text, font, text_rgb, "lm"))
        return pw

    ew_state = str(metrics.get("ew_state", "NOMINAL")).upper()
    is_spoof = ew_state == "SPOOF"
    yolo_ok = bool(metrics.get("yolo_ok")) or fsm in ("TERMINAL_STRIKE", "IMPACT")
    phase_lbl = _PHASE_LABELS.get(fsm, fsm.replace("_", " "))
    intent = str(metrics.get("intent", "NOE")).upper()
    intent_bgr, intent_rgb = _INTENT_STYLE.get(intent, _INTENT_STYLE["NOE"])

    # ── 1) TOP COMMAND BAR (y: 0..52) — refreshed at ~15 Hz ──────────────────
    if need_bg:
        bar_h = ry(52)
        cv2.rectangle(canvas, (0, 0), (out_w, bar_h), (20, 15, 11), -1)
        cv2.rectangle(canvas, (0, 0), (max(3, rx(4)), bar_h), _C_CYAN, -1)
        cv2.line(canvas, (0, bar_h - 1), (out_w, bar_h - 1), _BORDER, 1)
        bar_cy = bar_h // 2

        # Left: Wordmark + mission subtitle
        queue_txt(rx(20), bar_cy, "AEGIS", "sans_bold", 24, _RGB_WHITE, "lm", floor=15)
        f_brand = _get_font(fsz(24, floor=15), "sans_bold")
        div_x = rx(20) + t_len("AEGIS", f_brand) + rx(16)
        cv2.line(canvas, (div_x, ry(14)), (div_x, bar_h - ry(14)), _BORDER, 1)
        queue_txt(div_x + rx(16), bar_cy, "BAYLANDS 1.3 km", "sans_bold", 14, _RGB_WHITE, "lm", floor=11)
        f_sub = _get_font(fsz(14, floor=11), "sans_bold")
        sub_x = div_x + rx(16) + t_len("BAYLANDS 1.3 km", f_sub) + rx(12)
        queue_txt(sub_x, bar_cy, "MONO AUTONOMY", "sans", 13, _RGB_MUTED, "lm", floor=11)

        # Center: 3 clean status pills
        cx_p = rx(640)
        phase_bgr = _C_CRIMSON if fsm in ("TERMINAL_STRIKE", "IMPACT") else _C_CYAN
        phase_rgb = _RGB_CRIMSON if fsm in ("TERMINAL_STRIKE", "IMPACT") else _RGB_CYAN
        cx_p += draw_pill(cx_p, bar_cy, phase_lbl, phase_bgr, _RGB_WHITE if fsm == "IMPACT" else phase_rgb, h_px=30, font_px=13, filled=(fsm == "IMPACT")) + rx(10)
        if is_spoof:
            cx_p += draw_pill(cx_p, bar_cy, "GPS SPOOFED  •  CAMERA NAV", _C_CRIMSON, _RGB_WHITE, h_px=30, font_px=13, filled=True) + rx(10)
        else:
            cx_p += draw_pill(cx_p, bar_cy, "GPS LOCK", _C_EMERALD, _RGB_EMERALD, h_px=30, font_px=13) + rx(10)
        draw_pill(
            cx_p, bar_cy,
            "TARGET LOCK" if yolo_ok else "SEARCHING",
            _C_EMERALD if yolo_ok else (84, 70, 58),
            _RGB_EMERALD if yolo_ok else _RGB_MUTED,
            h_px=30, font_px=13,
        )

        # Right: Progress • Timer • Live FPS • Fullscreen hint
        mm, ss = divmod(max(0.0, t_disp), 60.0)
        rx_cur = out_w - rx(18)
        f_hint = _get_font(fsz(12, floor=10), "sans_bold")
        hint_txt = "F: FULLSCREEN"
        queue_txt(rx_cur, bar_cy, hint_txt, "sans_bold", 12, _RGB_MUTED, "rm", floor=10)
        rx_cur -= t_len(hint_txt, f_hint) + rx(14)
        cv2.line(canvas, (rx_cur, ry(15)), (rx_cur, bar_h - ry(15)), _BORDER, 1)
        rx_cur -= rx(14)

        fps_txt = f"{live_fps:4.1f} FPS" if live_fps > 0.0 else "--.- FPS"
        fps_rgb = _RGB_EMERALD if live_fps >= 55.0 else (_RGB_AMBER if live_fps >= 40.0 else _RGB_CRIMSON)
        f_fps = _get_font(fsz(14, floor=11), "mono_bold")
        queue_txt(rx_cur, bar_cy, fps_txt, "mono_bold", 14, fps_rgb if live_fps > 0.0 else _RGB_MUTED, "rm", floor=11)
        rx_cur -= t_len(fps_txt, f_fps) + rx(14)
        cv2.line(canvas, (rx_cur, ry(15)), (rx_cur, bar_h - ry(15)), _BORDER, 1)
        rx_cur -= rx(14)

        tm_txt = f"{int(mm):02d}:{ss:04.1f}"
        f_tm = _get_font(fsz(15, floor=11), "mono_bold")
        queue_txt(rx_cur, bar_cy, tm_txt, "mono_bold", 15, _RGB_WHITE, "rm", floor=11)
        rx_cur -= t_len(tm_txt, f_tm) + rx(14)
        cv2.line(canvas, (rx_cur, ry(15)), (rx_cur, bar_h - ry(15)), _BORDER, 1)
        rx_cur -= rx(14)

        dist_txt = f"{dist_m:.0f} / {total_m:.0f} m"
        queue_txt(rx_cur, bar_cy, dist_txt, "mono_bold", 15, _RGB_CYAN, "rm", floor=11)

    # ── 2) HERO FPV CARD (x: 12..1268, y: 62..738) ────────────────────────────
    hx1, hy1, hx2, hy2 = rx(12), ry(62), rx(1268), ry(738)
    hw, hh = hx2 - hx1, hy2 - hy1
    hero_src = fpv_ar_im if fpv_ar_im is not None else (draw_ar_path_on_fpv(fpv_im, metrics, ar_smoother) if fpv_im is not None else None)
    if hero_src is not None:
        canvas[hy1:hy2, hx1:hx2] = _fit_resize(hero_src, hw, hh)
    else:
        canvas[hy1:hy2, hx1:hx2] = _standby_card(hw, hh, "FPV FEED", "Awaiting stream", texts, s)
        queue_txt(hx1 + hw // 2, hy1 + hh // 2 - ry(6), "FPV FEED", "sans_bold", 24, _RGB_CYAN, "mm", floor=14)
        queue_txt(hx1 + hw // 2, hy1 + hh // 2 + ry(22), "Awaiting optical camera stream", "sans", 14, _RGB_MUTED, "mm", floor=11)

    # Target lock brackets (scaled accurately from fpv_im resolution to hero card)
    if metrics.get("yolo_ok") and fpv_im is not None:
        box = metrics.get("yolo_box", [0, 0, 0, 0])
        if len(box) == 4 and box[2] > box[0] and box[3] > box[1]:
            bsx = hw / float(max(1, fpv_im.shape[1]))
            bsy = hh / float(max(1, fpv_im.shape[0]))
            bx1 = hx1 + int(round(box[0] * bsx))
            by1 = hy1 + int(round(box[1] * bsy))
            bx2 = hx1 + int(round(box[2] * bsx))
            by2 = hy1 + int(round(box[3] * bsy))
            _glass_rect(canvas, bx1, by1, bx2, by2, bgr=_C_CRIMSON, alpha=0.10)
            _draw_brackets(canvas, bx1, by1, bx2, by2, _C_CRIMSON, thickness=max(2, int(round(3 * s))), frac=0.25, min_len=12, max_len=36)
            lbl = f"TARGET  {float(metrics.get('yolo_conf', 0.0)) * 100:.0f}%"
            f_tgt = _get_font(fsz(13, floor=11), "mono_bold")
            lw = t_len(lbl, f_tgt) + rx(18)
            lh = ry(24)
            ly1 = by1 - lh - ry(6) if by1 - lh - ry(6) > hy1 + ry(52) else by2 + ry(6)
            _glass_rect(canvas, bx1, ly1, bx1 + lw, ly1 + lh, bgr=_BG_GLASS, alpha=0.84, border_bgr=_C_CRIMSON, border_w=1)
            queue_txt(bx1 + rx(9), ly1 + lh // 2, lbl, "mono_bold", 13, _RGB_WHITE, "lm", floor=11)

    # Top-left floating glass badge (dynamic width so NOE pill never overlaps at 720p)
    fpv_lbl = "FPV  •  OPTICAL GUIDANCE"
    f_fpv_lbl = _get_font(fsz(13, floor=11), "sans_bold")
    fpv_bw = t_len(fpv_lbl, f_fpv_lbl) + rx(28)
    _glass_rect(canvas, hx1 + rx(14), hy1 + ry(14), hx1 + rx(14) + fpv_bw, hy1 + ry(48), alpha=0.74, border_bgr=_BORDER)
    cv2.rectangle(canvas, (hx1 + rx(14), hy1 + ry(14)), (hx1 + rx(17), hy1 + ry(48)), intent_bgr, -1)
    queue_txt(hx1 + rx(26), hy1 + ry(31), fpv_lbl, "sans_bold", 13, _RGB_WHITE, "lm", floor=11)
    draw_pill(hx1 + rx(14) + fpv_bw + rx(10), hy1 + ry(31), intent, intent_bgr, intent_rgb, h_px=34, font_px=13)

    # Top-right heading badge
    hdg_txt = f"HEADING {int(round(yaw_deg % 360.0)) % 360:03d}°"
    f_hdg = _get_font(fsz(14, floor=11), "mono_bold")
    hdg_w = t_len(hdg_txt, f_hdg) + rx(26)
    _glass_rect(canvas, hx2 - rx(14) - hdg_w, hy1 + ry(14), hx2 - rx(14), hy1 + ry(48), alpha=0.74, border_bgr=_BORDER)
    queue_txt(hx2 - rx(14) - hdg_w // 2, hy1 + ry(31), hdg_txt, "mono_bold", 14, _RGB_WHITE, "mm", floor=11)

    # GPS Spoof alert ribbon (only when SPOOF active)
    if is_spoof:
        al_txt = "GPS SPOOFED  —  USING CAMERA MAP NAVIGATION"
        f_al = _get_font(fsz(14, floor=11), "sans_bold")
        al_w = min(hw - rx(40), t_len(al_txt, f_al) + rx(40))
        ax1 = hx1 + (hw - al_w) // 2
        ay1 = hy1 + ry(58)
        ay2 = ay1 + ry(34)
        _glass_rect(canvas, ax1, ay1, ax1 + al_w, ay2, bgr=_C_CRIMSON, alpha=0.88, border_bgr=(255, 255, 255), border_w=1)
        queue_txt(hx1 + hw // 2, (ay1 + ay2) // 2, al_txt, "sans_bold", 14, _RGB_WHITE, "mm", floor=11)

    # Bottom-center floating glass telemetry dock (4 crisp KPIs — plain English, zero jargon)
    goal = metrics.get("tgt_xy", meta.get("goal_enu_m", [-95.0, 82.0]))
    rng_m = math.hypot(goal[0] - pos[0], goal[1] - pos[1]) if pos is not None else None
    clr_val = min_true_clr if min_true_clr < 90.0 else 9.9
    dock_w = min(hw - rx(48), rx(720))
    dock_h = ry(68)
    dx1 = hx1 + (hw - dock_w) // 2
    dy2 = hy2 - ry(14)
    dy1 = dy2 - dock_h
    _glass_rect(canvas, dx1, dy1, dx1 + dock_w, dy2, bgr=_BG_GLASS, alpha=0.78, border_bgr=_BORDER, border_w=1)
    cv2.line(canvas, (dx1 + rx(1), dy1), (dx1 + dock_w - rx(1), dy1), _C_CYAN, 2)
    hero_kpis = [
        ("SPEED", f"{speed:4.1f} m/s", _RGB_WHITE),
        ("HEIGHT", f"{float(metrics.get('agl', 0.0)):4.1f} m", _RGB_WHITE),
        ("DISTANCE", f"{rng_m:.0f} m" if rng_m is not None else "-- m", _RGB_CYAN),
        ("CLEARANCE", f"{clr_val:.1f} m", _RGB_EMERALD if clr_val >= 2.0 else _RGB_AMBER),
    ]
    seg_w = dock_w / 4.0
    for i, (klbl, kval, krgb) in enumerate(hero_kpis):
        kcx = int(dx1 + (i + 0.5) * seg_w)
        if i > 0:
            vx = int(dx1 + i * seg_w)
            cv2.line(canvas, (vx, dy1 + ry(13)), (vx, dy2 - ry(13)), _BORDER, 1)
        queue_txt(kcx, dy1 + ry(19), klbl, "sans_bold", 11, _RGB_MUTED, "mm", floor=9)
        queue_txt(kcx, dy1 + ry(44), kval, "mono_bold", 24, krgb, "mm", floor=14)

    cv2.rectangle(canvas, (hx1, hy1), (hx2 - 1, hy2 - 1), _BORDER, 1, cv2.LINE_AA)

    if not need_bg:
        # Fast 60 FPS path: only blit the Hero FPV text and return cached secondary panels!
        for (tx, ty, txt, font, col, anchor) in texts:
            _blit_text(canvas, tx, ty, txt, font, col, anchor)
        return canvas

    # ── 3) RIGHT SIDEBAR: CHASE CAM + 3D PLANNER ──────────────────────────────
    rx1, rx2 = rx(1278), rx(1908)
    rw = rx2 - rx1

    # 3A) Top-Right: CHASE CAM (y: 62..395)
    cy1, cy2 = ry(62), ry(395)
    ch_h = cy2 - cy1
    if chase_im is not None:
        canvas[cy1:cy2, rx1:rx2] = stabilize_chase_frame(chase_im, roll_filt, pitch_filt, (rw, ch_h))
    else:
        canvas[cy1:cy2, rx1:rx2] = _standby_card(rw, ch_h, "CHASE CAM", "Waiting", texts, s)
        queue_txt(rx1 + rw // 2, cy1 + ch_h // 2, "CHASE CAM  •  WAITING", "sans_bold", 15, _RGB_MUTED, "mm", floor=11)
    _glass_rect(canvas, rx1, cy1, rx2, cy1 + ry(36), bgr=_BG_GLASS, alpha=0.72)
    cv2.rectangle(canvas, (rx1, cy1), (rx1 + max(3, rx(3)), cy1 + ry(36)), _C_CYAN, -1)
    queue_txt(rx1 + rx(14), cy1 + ry(18), "CHASE CAM  •  STABILIZED", "sans_bold", 13, _RGB_WHITE, "lm", floor=11)
    wp_lbl = f"POINT {metrics.get('wp_idx', 0)}/{max(1, metrics.get('wp_tot', 1) - 1)}"
    draw_pill(rx2 - rx(8), cy1 + ry(18), wp_lbl, _C_CYAN, _RGB_CYAN, h_px=24, font_px=12, align="right")
    cv2.rectangle(canvas, (rx1, cy1), (rx2 - 1, cy2 - 1), _BORDER, 1, cv2.LINE_AA)

    # 3B) Mid-Right: 3D OCCUPANCY & PATH (y: 405..738)
    my1, my2 = ry(405), ry(738)
    mh = my2 - my1
    if vmap_im is not None:
        canvas[my1:my2, rx1:rx2] = _fit_resize(vmap_im, rw, mh)
    else:
        canvas[my1:my2, rx1:rx2] = _standby_card(rw, mh, "3D PLANNER", "Waiting", texts, s)
        queue_txt(rx1 + rw // 2, my1 + mh // 2, "3D PLANNER  •  WAITING", "sans_bold", 15, _RGB_MUTED, "mm", floor=11)
    _glass_rect(canvas, rx1, my1, rx2, my1 + ry(36), bgr=_BG_GLASS, alpha=0.72)
    cv2.rectangle(canvas, (rx1, my1), (rx1 + max(3, rx(3)), my1 + ry(36)), _C_EMERALD, -1)
    queue_txt(rx1 + rx(14), my1 + ry(18), "3D PLANNER  •  VOXEL + SPLINE", "sans_bold", 13, _RGB_WHITE, "lm", floor=11)
    draw_pill(rx2 - rx(8), my1 + ry(18), f"{float(metrics.get('plan_ms', 0.0)):.0f} ms", _C_EMERALD, _RGB_EMERALD, h_px=24, font_px=12, align="right")

    # Crisp TrueType legend pill inside 3D Planner card (dynamic item widths so zero overlap at 720p)
    leg_items = [
        ((210, 145, 45), "BELOW"),
        ((68, 118, 250), "BAND"),
        ((48, 200, 252), "ABOVE"),
        (intent_bgr, intent),
    ]
    f_leg = _get_font(fsz(11, floor=9), "sans_bold")
    leg_h = ry(26)
    leg_pad = max(8, rx(12))
    leg_gap = max(10, rx(14))
    dot_gap = max(9, rx(11))
    leg_widths = [dot_gap + t_len(lt, f_leg) for _, lt in leg_items]
    leg_w = leg_pad * 2 + sum(leg_widths) + leg_gap * (len(leg_items) - 1)
    lx1, ly1 = rx2 - leg_w - rx(10), my2 - leg_h - ry(10)
    _glass_rect(canvas, lx1, ly1, lx1 + leg_w, ly1 + leg_h, bgr=_BG_GLASS, alpha=0.82, border_bgr=_BORDER)
    cur_lx = lx1 + leg_pad
    for (lcol, ltxt), lw_i in zip(leg_items, leg_widths):
        cv2.circle(canvas, (cur_lx + max(3, rx(3)), ly1 + leg_h // 2), max(3, int(round(3.5 * s))), lcol, -1, cv2.LINE_AA)
        queue_txt(cur_lx + dot_gap, ly1 + leg_h // 2, ltxt, "sans_bold", 11, _RGB_WHITE, "lm", floor=9)
        cur_lx += lw_i + leg_gap
    cv2.rectangle(canvas, (rx1, my1), (rx2 - 1, my2 - 1), _BORDER, 1, cv2.LINE_AA)

    # ── 4) BOTTOM SENSOR DOCK (y: 748..1068, 3 cards) ─────────────────────────
    by1, by2 = ry(748), ry(1068)
    bh = by2 - by1
    hdr_h = ry(34)

    def card_header(x1, x2, title, accent_bgr, badge_txt="", badge_bgr=None, badge_rgb=None):
        cv2.rectangle(canvas, (x1, by1), (x2, by2), _BG_CARD, -1)
        cv2.rectangle(canvas, (x1, by1), (x2, by1 + hdr_h), (24, 17, 13), -1)
        cv2.rectangle(canvas, (x1, by1), (x1 + max(3, rx(3)), by1 + hdr_h), accent_bgr, -1)
        cv2.line(canvas, (x1, by1 + hdr_h - 1), (x2, by1 + hdr_h - 1), _BORDER_SUBTLE, 1)
        queue_txt(x1 + rx(12), by1 + hdr_h // 2, title, "sans_bold", 13, _RGB_WHITE, "lm", floor=11)
        if badge_txt:
            b_bgr = badge_bgr or accent_bgr
            b_rgb = badge_rgb or _RGB_WHITE
            draw_pill(x2 - rx(8), by1 + hdr_h // 2, badge_txt, b_bgr, b_rgb, h_px=22, font_px=11, align="right")
        cv2.rectangle(canvas, (x1, by1), (x2 - 1, by2 - 1), _BORDER, 1, cv2.LINE_AA)

    # 4A) Bottom-Left: MONO DEPTH (x: 12..637)
    blx1, blx2 = rx(12), rx(637)
    blw = blx2 - blx1
    min_d = float(metrics.get("min_depth", 38.0))
    d_title = f"MONO DEPTH  •  {'FASTDEPTH' if 'mono' in depth_src else depth_src.upper()}"
    card_header(blx1, blx2, d_title, _C_AMBER if min_d < 6.5 else _C_CYAN, f"MIN {min_d:.1f} m", _C_CRIMSON if min_d < 6.5 else _C_CYAN, _RGB_WHITE)
    d_y1, d_y2 = by1 + hdr_h + ry(2), by2 - ry(2)
    d_x1, d_x2 = blx1 + rx(2), blx2 - rx(2)
    dw, dh = d_x2 - d_x1, d_y2 - d_y1
    if depth_im is not None:
        d_res = _fit_resize(depth_im, dw, dh)
        canvas[d_y1:d_y2, d_x1:d_x2] = d_res
        # Forward corridor brackets
        fx1, fy1, fx2, fy2 = d_x1 + int(dw * 0.16), d_y1 + int(dh * 0.16), d_x1 + int(dw * 0.84), d_y1 + int(dh * 0.84)
        _draw_brackets(canvas, fx1, fy1, fx2, fy2, (200, 210, 224), thickness=1, frac=0.14, min_len=10, max_len=20)
        queue_txt(fx1 + rx(8), fy1 - ry(10), "CLEAR PATH", "sans_bold", 11, _RGB_WHITE, "lb", floor=9)
        mu_mv = metrics.get("min_uv", [-1, -1])
        if min_d < 30.0 and isinstance(mu_mv, list) and len(mu_mv) == 2 and mu_mv[0] >= 0 and mu_mv[1] >= 0:
            ox = int(max(d_x1 + rx(18), min(d_x2 - rx(18), d_x1 + mu_mv[0] * (dw / 320.0))))
            oy = int(max(d_y1 + ry(18), min(d_y2 - ry(18), d_y1 + mu_mv[1] * (dh / 240.0))))
            rcol = _C_CRIMSON if min_d < 6.5 else _C_AMBER
            rr = max(9, int(round(12 * s)))
            cv2.circle(canvas, (ox, oy), rr, rcol, 2, cv2.LINE_AA)
            cv2.circle(canvas, (ox, oy), max(2, int(round(2.5 * s))), rcol, -1, cv2.LINE_AA)
            _glass_rect(canvas, ox + rr + rx(5), oy - ry(11), ox + rr + rx(64), oy + ry(11), alpha=0.82, border_bgr=rcol)
            queue_txt(ox + rr + rx(34), oy, f"{min_d:.1f} m", "mono_bold", 12, _RGB_WHITE, "mm", floor=10)
    else:
        canvas[d_y1:d_y2, d_x1:d_x2] = _standby_card(dw, dh, "DEPTH", "Waiting", texts, s)
        queue_txt(d_x1 + dw // 2, d_y1 + dh // 2, "MONO DEPTH  •  WAITING", "sans_bold", 14, _RGB_MUTED, "mm", floor=11)

    # 4B) Bottom-Middle: VISUAL MAP & EW GUARD (x: 647..1272)
    bmx1, bmx2 = rx(647), rx(1272)
    bmw = bmx2 - bmx1
    card_header(
        bmx1, bmx2,
        "CAMERA MAP  •  ANTI-SPOOF",
        _C_CRIMSON if is_spoof else _C_EMERALD,
        "SPOOF REJECTED" if is_spoof else "GPS HEALTHY",
        _C_CRIMSON if is_spoof else _C_EMERALD,
        _RGB_WHITE if is_spoof else _RGB_EMERALD,
    )
    vy1, vy2 = by1 + hdr_h + ry(6), by1 + hdr_h + ry(156)
    vx1, vx2 = bmx1 + rx(8), bmx2 - rx(8)
    vw, vh = vx2 - vx1, vy2 - vy1
    if vps_im is not None:
        canvas[vy1:vy2, vx1:vx2] = _fit_resize(vps_im, vw, vh)
        mid_x = (vx1 + vx2) // 2
        cv2.line(canvas, (mid_x, vy1), (mid_x, vy2), _BORDER, 1)
        _glass_rect(canvas, vx1 + rx(6), vy1 + ry(6), vx1 + rx(96), vy1 + ry(26), alpha=0.78)
        queue_txt(vx1 + rx(51), vy1 + ry(16), "DOWN CAM", "sans_bold", 11, _RGB_WHITE, "mm", floor=9)
        _glass_rect(canvas, mid_x + rx(6), vy1 + ry(6), mid_x + rx(104), vy1 + ry(26), alpha=0.78)
        queue_txt(mid_x + rx(55), vy1 + ry(16), "MAP MATCH", "sans_bold", 11, _RGB_CYAN, "mm", floor=9)
    else:
        canvas[vy1:vy2, vx1:vx2] = _standby_card(vw, vh, "SAT-NCC", "Waiting", texts, s)
        queue_txt(vx1 + vw // 2, vy1 + vh // 2, "SAT-NCC  •  WAITING", "sans_bold", 13, _RGB_MUTED, "mm", floor=10)

    # Anti-spoof chart (innovation & CUSUM vs alarm threshold)
    px1, py1, px2, py2 = bmx1 + rx(8), vy2 + ry(8), bmx2 - rx(8), by2 - ry(8)
    pw, ph = px2 - px1, py2 - py1
    cv2.rectangle(canvas, (px1, py1), (px2, py2), _BG_CARD_ALT, -1)
    cv2.rectangle(canvas, (px1, py1), (px2, py2), _BORDER_SUBTLE, 1)
    for frac in (0.33, 0.66):
        gy = int(py2 - frac * (ph - ry(26)))
        cv2.line(canvas, (px1 + 1, gy), (px2 - 1, gy), (38, 29, 22), 1)

    ew_snap = list(ew_hist)
    max_raw = max([45.0] + [max(a, b) for a, b in ew_snap]) if ew_snap else 45.0
    max_log = math.log10(1.0 + max_raw * 1.15)

    def y_ew(v: float) -> int:
        frac = math.log10(1.0 + max(0.0, v)) / max(1e-5, max_log)
        return int(py2 - ry(8) - max(0.0, min(1.0, frac)) * (ph - ry(34)))

    th_y = y_ew(14.0)
    dash = max(6, rx(10))
    for gx in range(px1 + rx(4), px2 - rx(4), dash * 2):
        cv2.line(canvas, (gx, th_y), (min(px2 - rx(4), gx + dash), th_y), _C_CRIMSON, 1)
    f_lim = _get_font(fsz(11, floor=9), "mono_bold")
    lim_txt = "LIMIT 14"
    lim_w = t_len(lim_txt, f_lim) + rx(10)
    lim_h = ry(18)
    lim_y2 = max(py1 + ry(34), th_y - ry(3))
    _glass_rect(canvas, px2 - rx(8) - lim_w, lim_y2 - lim_h, px2 - rx(8), lim_y2, bgr=_BG_CARD_ALT, alpha=0.90, border_bgr=_C_CRIMSON)
    queue_txt(px2 - rx(8) - lim_w // 2, lim_y2 - lim_h // 2, lim_txt, "mono_bold", 11, _RGB_CRIMSON, "mm", floor=9)

    if len(ew_snap) >= 2:
        n = len(ew_snap)
        pts_in = [(int(px1 + rx(6) + (i / max(1, n - 1)) * (pw - rx(12))), y_ew(a)) for i, (a, _) in enumerate(ew_snap)]
        pts_cu = [(int(px1 + rx(6) + (i / max(1, n - 1)) * (pw - rx(12))), y_ew(b)) for i, (_, b) in enumerate(ew_snap)]
        cv2.polylines(canvas, [np.array(pts_in, dtype=np.int32)], False, _C_CYAN, 2, cv2.LINE_AA)
        cv2.polylines(canvas, [np.array(pts_cu, dtype=np.int32)], False, _C_CRIMSON, 2, cv2.LINE_AA)

    queue_txt(
        px1 + rx(10), py1 + ry(13),
        "SPOOF ACTIVE  •  CAMERA NAV" if is_spoof else "GPS HEALTHY  •  ANTI-SPOOF",
        "sans_bold", 11, _RGB_CRIMSON if is_spoof else _RGB_EMERALD, "lm", floor=9,
    )
    queue_txt(
        px2 - rx(10), py1 + ry(13),
        f"GPS ERROR {float(metrics.get('gnss_innov_m', 0.0)):.1f} m  •  SCORE {float(metrics.get('cusum', 0.0)):.0f}",
        "mono_bold", 11, _RGB_MUTED, "rm", floor=9,
    )

    # 4C) Bottom-Right: MISSION TRACK & TELEMETRY (x: 1282..1907)
    brx1, brx2 = rx(1282), rx(1907)
    card_header(brx1, brx2, "MISSION TRACK  •  TELEMETRY", _C_CYAN, f"{dist_m:.0f}/{total_m:.0f} m", _C_CYAN, _RGB_CYAN)

    # Left: Overhead Baylands Ortho map
    ox1, oy1, ox2, oy2 = brx1 + rx(8), by1 + hdr_h + ry(8), brx1 + rx(362), by2 - ry(8)
    ow, oh = ox2 - ox1, oy2 - oy1
    if ortho_raw is not None:
        if _COMPOSITOR_CACHE["ortho_key"] != (ow, oh) or _COMPOSITOR_CACHE["ortho_bg"] is None:
            _COMPOSITOR_CACHE["ortho_key"] = (ow, oh)
            _COMPOSITOR_CACHE["ortho_bg"] = np.clip(_fit_resize(ortho_raw, ow, oh).astype(np.float32) * 0.86, 0, 255).astype(np.uint8)
        bg = _COMPOSITOR_CACHE["ortho_bg"].copy()
    else:
        bg = np.full((oh, ow, 3), _BG_CARD_ALT, dtype=np.uint8)
    canvas[oy1:oy2, ox1:ox2] = bg
    cv2.rectangle(canvas, (ox1, oy1), (ox2 - 1, oy2 - 1), _BORDER_SUBTLE, 1)

    xmin, xmax = float(meta["x_min"]), float(meta["x_max"])
    ymin, ymax = float(meta["y_min"]), float(meta["y_max"])

    def to_px(x: float, y: float):
        px = int(ox1 + max(0.0, min(1.0, (x - xmin) / (xmax - xmin))) * (ow - 1))
        py = int(oy1 + max(0.0, min(1.0, (ymax - y) / (ymax - ymin))) * (oh - 1))
        return (px, py)

    wps = meta.get("waypoints_xy", [])
    if len(wps) >= 2:
        pts = np.array([to_px(w[0], w[1]) for w in wps], dtype=np.int32)
        cv2.polylines(canvas, [pts], False, (48, 195, 220), 1, cv2.LINE_AA)
        for w in wps[1:-1]:
            cv2.circle(canvas, to_px(w[0], w[1]), max(2, int(round(3 * s))), (48, 195, 220), -1, cv2.LINE_AA)

    if len(spoof_trail) >= 2 and is_spoof:
        for i in range(0, len(spoof_trail) - 1, 2):
            cv2.line(canvas, to_px(spoof_trail[i][0], spoof_trail[i][1]), to_px(spoof_trail[i + 1][0], spoof_trail[i + 1][1]), _C_CRIMSON, 2, cv2.LINE_AA)

    if len(trail_3d) >= 2:
        for i in range(len(trail_3d) - 1):
            p0, p1 = trail_3d[i], trail_3d[i + 1]
            agl_s = 0.5 * ((p0[2] - sample_dem(dem_tuple, p0[0], p0[1])) + (p1[2] - sample_dem(dem_tuple, p1[0], p1[1])))
            col = _C_EMERALD if agl_s <= 9.0 else (_C_CYAN if agl_s <= 16.0 else _C_AMBER)
            cv2.line(canvas, to_px(p0[0], p0[1]), to_px(p1[0], p1[1]), col, 2, cv2.LINE_AA)

    gx, gy = to_px(goal[0], goal[1])
    cv2.circle(canvas, (gx, gy), max(5, int(round(6 * s))), _C_CRIMSON, -1, cv2.LINE_AA)
    cv2.circle(canvas, (gx, gy), max(7, int(round(9 * s))), (255, 255, 255), 1, cv2.LINE_AA)

    if pos is not None:
        dpx, dpy = to_px(pos[0], pos[1])
        fov_ov = canvas[oy1:oy2, ox1:ox2].copy()
        y_rad = math.radians(yaw_deg)
        a_l, a_r = y_rad - math.radians(40.0), y_rad + math.radians(40.0)
        cr = 26.0 * s
        cone = np.array([
            [dpx - ox1, dpy - oy1],
            [int(dpx - ox1 + cr * math.sin(a_l)), int(dpy - oy1 - cr * math.cos(a_l))],
            [int(dpx - ox1 + cr * math.sin(y_rad)), int(dpy - oy1 - cr * math.cos(y_rad))],
            [int(dpx - ox1 + cr * math.sin(a_r)), int(dpy - oy1 - cr * math.cos(a_r))],
        ], dtype=np.int32)
        cv2.fillConvexPoly(fov_ov, cone, _C_CYAN, cv2.LINE_AA)
        cv2.addWeighted(fov_ov, 0.28, canvas[oy1:oy2, ox1:ox2], 0.72, 0.0, canvas[oy1:oy2, ox1:ox2])
        cv2.circle(canvas, (dpx, dpy), max(4, int(round(5 * s))), _C_EMERALD, -1, cv2.LINE_AA)
        cv2.circle(canvas, (dpx, dpy), max(6, int(round(7 * s))), (255, 255, 255), 1, cv2.LINE_AA)

    # Right column: ALT / DEM sparkline + 2x2 KPI cards
    kx1, kx2 = ox2 + rx(10), brx2 - rx(8)
    kw = kx2 - kx1
    ey1, ey2 = oy1, oy1 + ry(106)
    eh = ey2 - ey1
    cv2.rectangle(canvas, (kx1, ey1), (kx2, ey2), _BG_CARD_ALT, -1)
    cv2.rectangle(canvas, (kx1, ey1), (kx2, ey2), _BORDER_SUBTLE, 1)
    max_d = max(total_m, 100.0)
    z_lo = -3.0
    z_hi = max(20.0, max([p[2] for p in trail_3d], default=12.0) + 2.5)
    noe_y = int(ey2 - ry(6) - max(0.0, min(1.0, (4.7 - z_lo) / (z_hi - z_lo))) * (eh - ry(28)))
    for gx_l in range(kx1 + rx(4), kx2 - rx(4), max(8, rx(10))):
        cv2.line(canvas, (gx_l, noe_y), (min(kx2 - rx(4), gx_l + rx(5)), noe_y), (74, 130, 88), 1)
    if len(trail_3d) >= 2:
        ds = [0.0]
        for i in range(1, len(trail_3d)):
            ds.append(ds[-1] + math.hypot(trail_3d[i][0] - trail_3d[i - 1][0], trail_3d[i][1] - trail_3d[i - 1][1]))
        g_pts, a_pts = [], []
        for i, pt in enumerate(trail_3d):
            px_i = int(kx1 + max(0.0, min(1.0, ds[i] / max_d)) * (kw - 1))
            gz = sample_dem(dem_tuple, pt[0], pt[1])
            py_g = int(ey2 - ry(6) - max(0.0, min(1.0, (gz - z_lo) / (z_hi - z_lo))) * (eh - ry(28)))
            py_a = int(ey2 - ry(6) - max(0.0, min(1.0, (pt[2] - z_lo) / (z_hi - z_lo))) * (eh - ry(28)))
            g_pts.append((px_i, py_g))
            a_pts.append((px_i, py_a))
        poly = [(g_pts[0][0], ey2 - 2)] + g_pts + [(g_pts[-1][0], ey2 - 2)]
        cv2.fillPoly(canvas, [np.array(poly, dtype=np.int32)], (48, 66, 52))
        cv2.polylines(canvas, [np.array(g_pts, dtype=np.int32)], False, (108, 168, 118), 1, cv2.LINE_AA)
        cv2.polylines(canvas, [np.array(a_pts, dtype=np.int32)], False, _C_CYAN, 2, cv2.LINE_AA)
    queue_txt(kx1 + rx(8), ey1 + ry(13), "HEIGHT PROFILE", "sans_bold", 11, _RGB_MUTED, "lm", floor=9)
    queue_txt(kx2 - rx(8), ey1 + ry(13), f"{z_hi:.0f}m", "mono_bold", 11, _RGB_EMERALD, "rm", floor=9)

    # 2x2 crisp KPI deck
    nav_err = float(metrics.get("nav_err_m", 0.0))
    vps_corr = float(metrics.get("vps_corr", 0.0))
    k_gap = rx(8)
    k_top = ey2 + ry(8)
    kcw = (kw - k_gap) // 2
    kch = (oy2 - k_top - k_gap) // 2
    k_cards = [
        ("POS ERROR", f"{nav_err:.1f} m", _RGB_EMERALD if nav_err < 6.0 else _RGB_AMBER),
        ("MAP MATCH", f"{vps_corr:.2f}", _RGB_CYAN),
        ("SPEED", f"{speed:.1f} m/s", _RGB_WHITE),
        ("COLLISIONS", f"{obs_hits}", _RGB_EMERALD if obs_hits == 0 else _RGB_CRIMSON),
    ]
    for idx, (lbl, val, vrgb) in enumerate(k_cards):
        rr, cc = divmod(idx, 2)
        cx1 = kx1 + cc * (kcw + k_gap)
        cy_1 = k_top + rr * (kch + k_gap)
        cv2.rectangle(canvas, (cx1, cy_1), (cx1 + kcw, cy_1 + kch), _BG_CARD_ALT, -1)
        cv2.rectangle(canvas, (cx1, cy_1), (cx1 + kcw, cy_1 + kch), _BORDER_SUBTLE, 1)
        queue_txt(cx1 + rx(10), cy_1 + int(kch * 0.30), lbl, "sans_bold", 10, _RGB_MUTED, "lm", floor=9)
        queue_txt(cx1 + rx(10), cy_1 + int(kch * 0.68), val, "mono_bold", 18, vrgb, "lm", floor=12)

    # ── 5) FAST CACHED ROI TRUETYPE BLIT (zero full-frame BGR<->RGB copy!) ────
    for (tx, ty, txt, font, col, anchor) in texts:
        _blit_text(canvas, tx, ty, txt, font, col, anchor)
    return canvas


class ArOverlaySmoother:
    """Screen-space EMA smoother for FPV AR centerline + corridor gates, plus jitter telemetry."""

    def __init__(self, alpha_path: float = 0.25, alpha_gate: float = 0.22, max_step_px: float = 14.0, n_pts: int = 16):
        self.alpha_path = alpha_path
        self.alpha_gate = alpha_gate
        self.max_step_px = max_step_px
        self.n_pts = n_pts
        self.path_ema: np.ndarray | None = None
        self.gates_ema: dict[int, tuple[np.ndarray, float]] = {}  # t_tenths -> (box4, last_t)
        self.last_center_mid: np.ndarray | None = None

    def _resample(self, pts: list) -> np.ndarray | None:
        arr = np.array([[float(p[0]), float(p[1])] for p in pts if len(p) >= 2], dtype=np.float32)
        if len(arr) < 2:
            return None
        seg = np.linalg.norm(arr[1:] - arr[:-1], axis=1)
        s = np.concatenate(([0.0], np.cumsum(seg)))
        if s[-1] < 1.0:
            return None
        u = np.linspace(0.0, s[-1], self.n_pts)
        rx = np.interp(u, s, arr[:, 0])
        ry = np.interp(u, s, arr[:, 1])
        return np.stack([rx, ry], axis=1).astype(np.float32)

    def update(self, metrics: dict, now_t: float | None = None) -> tuple[np.ndarray | None, list[list[int]], float | None]:
        t = time.monotonic() if now_t is None else now_t
        ar_pts = metrics.get("ar_path") or []
        raw_gates = metrics.get("ar_gates") or []
        jitter_px: float | None = None

        rs = self._resample(ar_pts)
        if rs is not None:
            if self.path_ema is None:
                self.path_ema = rs
            else:
                delta = self.alpha_path * (rs - self.path_ema)
                norms = np.linalg.norm(delta, axis=1, keepdims=True)
                scale = np.where(norms > self.max_step_px, self.max_step_px / np.maximum(norms, 1e-6), 1.0)
                self.path_ema = self.path_ema + delta * scale
            mid = self.path_ema[self.n_pts // 2]
            if self.last_center_mid is not None:
                jitter_px = float(np.linalg.norm(mid - self.last_center_mid))
            self.last_center_mid = mid.copy()
        else:
            self.path_ema = None
            self.last_center_mid = None

        seen_keys = set()
        out_gates: list[list[int]] = []
        for g in raw_gates:
            if len(g) < 5:
                continue
            key = int(g[4])
            seen_keys.add(key)
            box = np.array([float(g[0]), float(g[1]), float(g[2]), float(g[3])], dtype=np.float32)
            prev = self.gates_ema.get(key)
            if prev is None or (t - prev[1]) > 0.35:
                cur = box
            else:
                c_prev = 0.5 * (prev[0][:2] + prev[0][2:])
                delta = self.alpha_gate * (box - prev[0])
                c_delta = 0.5 * (delta[:2] + delta[2:])
                cn = float(np.linalg.norm(c_delta))
                if cn > self.max_step_px:
                    delta = delta * (self.max_step_px / cn)
                cur = prev[0] + delta
                if key in (14, 28) and jitter_px is None:
                    jitter_px = float(np.linalg.norm(0.5 * (cur[:2] + cur[2:]) - c_prev))
            self.gates_ema[key] = (cur, t)
            out_gates.append([int(round(cur[0])), int(round(cur[1])), int(round(cur[2])), int(round(cur[3])), key])

        for k in list(self.gates_ema.keys()):
            if k not in seen_keys and (t - self.gates_ema[k][1]) > 0.35:
                del self.gates_ema[k]
        return self.path_ema, out_gates, jitter_px


def draw_ar_path_on_fpv(fpv_bgr: np.ndarray, metrics: dict, smoother: ArOverlaySmoother | None = None) -> np.ndarray:
    """Aviation Highway-in-the-Sky AR: slender glowing centerline + 0.5s/1.0s/1.5s corridor gates."""
    if smoother is not None:
        sm_path, ar_gates, _ = smoother.update(metrics)
        ar_pts = sm_path.tolist() if sm_path is not None else []
    else:
        ar_pts = metrics.get("ar_path")
        ar_gates = metrics.get("ar_gates") or []
    if (not ar_pts or len(ar_pts) < 2) and not ar_gates:
        return fpv_bgr
    intent = metrics.get("intent", "NOE")
    palette = {
        "NOE":     ((85, 235, 120), (135, 255, 165)),
        "CLIMB":   ((248, 210, 56), (255, 240, 120)),
        "DESCEND": ((185, 232, 95), (210, 255, 140)),
        "CAUTION": ((40, 168, 250), (95, 210, 255)),
        "STRIKE":  ((68, 68, 245),  (110, 125, 255)),
        "EVADE":   ((255, 110, 235), (255, 185, 250)),
    }
    fill_c, line_c = palette.get(intent, palette["NOE"])
    out = fpv_bgr.copy()

    # 1) Corridor gates (drawn behind centerline; crisp 1px tactical brackets, skip tiny/off-screen)
    if ar_gates:
        g_ov = out.copy()
        for g in ar_gates:
            if len(g) < 5:
                continue
            x1, y1, x2, y2, _ = int(g[0]), int(g[1]), int(g[2]), int(g[3]), int(g[4])
            if (x2 - x1) < 14 or (y2 - y1) < 10 or x2 < 0 or x1 > out.shape[1] or y2 < 0 or y1 > out.shape[0]:
                continue
            cv2.rectangle(g_ov, (x1, y1), (x2, y2), fill_c, -1)
        cv2.addWeighted(g_ov, 0.08, out, 0.92, 0.0, out)
        for g in ar_gates:
            if len(g) < 5:
                continue
            x1, y1, x2, y2, dist_m = int(g[0]), int(g[1]), int(g[2]), int(g[3]), int(g[4])
            if (x2 - x1) < 14 or (y2 - y1) < 10 or x2 < 0 or x1 > out.shape[1] or y2 < 0 or y1 > out.shape[0]:
                continue
            bw = max(4, int(round((x2 - x1) * 0.24)))
            bh = max(4, int(round((y2 - y1) * 0.24)))
            cv2.line(out, (x1, y1), (x1 + bw, y1), line_c, 1, cv2.LINE_AA)
            cv2.line(out, (x1, y1), (x1, y1 + bh), line_c, 1, cv2.LINE_AA)
            cv2.line(out, (x2, y1), (x2 - bw, y1), line_c, 1, cv2.LINE_AA)
            cv2.line(out, (x2, y1), (x2, y1 + bh), line_c, 1, cv2.LINE_AA)
            cv2.line(out, (x1, y2), (x1 + bw, y2), line_c, 1, cv2.LINE_AA)
            cv2.line(out, (x1, y2), (x1, y2 - bh), line_c, 1, cv2.LINE_AA)
            cv2.line(out, (x2, y2), (x2 - bw, y2), line_c, 1, cv2.LINE_AA)
            cv2.line(out, (x2, y2), (x2, y2 - bh), line_c, 1, cv2.LINE_AA)
            cv2.putText(out, f"{dist_m}m", (x1, max(12, y1 - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.30, (18, 22, 28), 2, cv2.LINE_AA)
            cv2.putText(out, f"{dist_m}m", (x1, max(12, y1 - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.30, line_c, 1, cv2.LINE_AA)

    # 2) Slender glowing centerline with dark contrast outline (pops on both sky and grass)
    if ar_pts and len(ar_pts) >= 2:
        center = np.array([[int(p[0]), int(p[1])] for p in ar_pts if len(p) >= 2], dtype=np.int32)
        if len(center) >= 2:
            glow = out.copy()
            cv2.polylines(glow, [center], False, fill_c, 6, cv2.LINE_AA)
            cv2.addWeighted(glow, 0.28, out, 0.72, 0.0, out)
            cv2.polylines(out, [center], False, (18, 22, 28), 4, cv2.LINE_AA)
            cv2.polylines(out, [center], False, line_c, 2, cv2.LINE_AA)

    # 3) Aviation Flight Path Vector (exact live velocity direction symbol)
    fpv_vel = metrics.get("fpv_vel")
    if fpv_vel and len(fpv_vel) == 2:
        vx, vy = int(fpv_vel[0]), int(fpv_vel[1])
        if 10 <= vx <= out.shape[1] - 10 and 10 <= vy <= out.shape[0] - 10:
            col_v = (255, 250, 220)
            cv2.circle(out, (vx, vy), 6, (18, 22, 28), 3, cv2.LINE_AA)
            cv2.line(out, (vx - 13, vy), (vx - 6, vy), (18, 22, 28), 3, cv2.LINE_AA)
            cv2.line(out, (vx + 6, vy), (vx + 13, vy), (18, 22, 28), 3, cv2.LINE_AA)
            cv2.line(out, (vx, vy - 6), (vx, vy - 11), (18, 22, 28), 3, cv2.LINE_AA)
            cv2.circle(out, (vx, vy), 6, col_v, 1, cv2.LINE_AA)
            cv2.line(out, (vx - 13, vy), (vx - 6, vy), col_v, 1, cv2.LINE_AA)
            cv2.line(out, (vx + 6, vy), (vx + 13, vy), col_v, 1, cv2.LINE_AA)
            cv2.line(out, (vx, vy - 6), (vx, vy - 11), col_v, 1, cv2.LINE_AA)
    return out


def draw_yolo_box(fpv_tile: np.ndarray, metrics: dict, src_w: int = 480, src_h: int = 360) -> None:
    if not metrics.get("yolo_ok"):
        return
    box = metrics.get("yolo_box", [0, 0, 0, 0])
    if len(box) != 4 or box[2] <= box[0] or box[3] <= box[1]:
        return
    sx = TILE_W / float(max(1, src_w))
    sy = TILE_H / float(max(1, src_h))
    x1, y1, x2, y2 = int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy)
    cv2.rectangle(fpv_tile, (x1, y1), (x2, y2), (55, 70, 245), 2, cv2.LINE_AA)
    lbl = f"YOLO26n TARGET {metrics.get('yolo_conf', 0.0)*100:.0f}%"
    cv2.putText(fpv_tile, lbl, (x1, max(44, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (70, 85, 255), 2, cv2.LINE_AA)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--depth-source", choices=["rgbd", "mono_openvino"], default="rgbd")
    parser.add_argument("--cruise-speed", type=float, default=12.0)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--attach", action="store_true")
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--fps", type=int, default=0, help="Target FPS (default: 60)")
    parser.add_argument("--timeout", type=float, default=260.0)
    parser.add_argument("--fail-fast", dest="fail_fast", action="store_true", default=None, help="Abort non-recording runs on hit/crash/drift")
    parser.add_argument("--no-fail-fast", dest="fail_fast", action="store_false", help="Disable fail-fast early abort")
    args = parser.parse_args()
    if args.fps <= 0:
        args.fps = 60
    if args.fail_fast is None:
        args.fail_fast = (not args.record) and (not args.attach)

    meta = json.loads(META_JSON.read_text(encoding="utf-8"))
    ortho = cv2.imread(str(ORTHO_JPG), cv2.IMREAD_COLOR)
    if ortho is None:
        ortho_bg = np.full((250, TILE_W - 24, 3), (24, 34, 24), dtype=np.uint8)
    else:
        ortho_bg = np.clip(cv2.resize(ortho, (TILE_W - 24, 250), interpolation=cv2.INTER_AREA).astype(np.float32) * 0.85, 0, 255).astype(np.uint8)
    dem_tuple = load_dem_binary(DEM_BIN)
    obs_tree = None
    if OBS_PTS_NPY.is_file():
        from scipy.spatial import cKDTree
        obs_pts = np.load(OBS_PTS_NPY)
        obs_tree = cKDTree(obs_pts)
        print(f"[OBS CHECK] Loaded {len(obs_pts)} exact 1.0m 3D Baylands obstacle points", flush=True)
    goal = meta.get("goal_enu_m", [-95.0, 82.0])
    total_m = float(meta.get("total_route_m", 1213.3))

    proc = None
    if not args.attach:
        safe_cleanup()

    import rclpy
    from rclpy.node import Node
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
    from cv_bridge import CvBridge
    from geometry_msgs.msg import PoseStamped
    from sensor_msgs.msg import Image
    from std_msgs.msg import String
    from rosgraph_msgs.msg import Clock
    from px4_msgs.msg import VehicleOdometry

    if not args.attach:
        cam_fps = 60 if args.fps >= 50 else 30
        viz_hz = 60.0 if (args.record and args.fps >= 50) else 15.0
        cmd = (
            f"ros2 launch pursuit_bringup baylands_mission.launch.py headless:=true view:=false "
            f"depth_source:={args.depth_source} cruise_speed:={args.cruise_speed} "
            f"camera_fps:={cam_fps} viz_rate_hz:={viz_hz}"
        )
        print(f"[BAYLANDS v9.4] Launching {args.depth_source} @ {args.cruise_speed} m/s (cam={cam_fps}Hz, viz={viz_hz:.0f}Hz, fps={args.fps}) ...", flush=True)
        proc = subprocess.Popen(["bash", "-lc", cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    else:
        print(f"[BAYLANDS v9.4] Attached to live ROS 2 topics (display={args.display}, fps={args.fps})", flush=True)

    rclpy.init()
    node = Node("baylands_demo_recorder")
    cv_br = CvBridge()
    qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=3)
    img_qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=2)

    data_lock = threading.Lock()
    fpv_event = threading.Event()
    fpv_seq = 0
    has_fpv_ar = False
    last_rendered_seq = -1
    disp_ts = collections.deque()
    data = {
        "fpv": None, "fpv_ar": None, "chase": None, "depth": None, "vmap": None, "vps": None,
        "fsm": "BOOT", "pos": None, "speed": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 90.0,
        "metrics": {}, "impact": False,
    }
    trail_3d = []
    spoof_trail = []
    ew_hist = collections.deque(maxlen=120)
    infer_samples, plan_samples, speed_samples, vps_errs, vps_corrs, nav_err_samples = [], [], [], [], [], []
    yaw_rate_samples, az_samples, ar_jitter_samples, alt_err_samples = [], [], [], []
    ar_smoother = ArOverlaySmoother(alpha_path=0.25, alpha_gate=0.22, max_step_px=14.0)
    min_depth_seen = 99.0
    min_true_clr = 99.0
    obs_hits = 0
    hit_samples = []
    crashes = 0
    ew_detected = False
    yolo_ever_ok = False
    t_start = time.time()
    t_transit = None
    t_impact = None
    sim_t = 0.0
    sim_t_start = None
    sim_t_transit = None
    sim_t_impact = None
    has_sim_clock = False
    prev_odom_t = None
    prev_yaw_deg = None
    prev_vz = None
    chase_roll_filt = 0.0
    chase_pitch_filt = 0.0

    def on_clock(msg: Clock):
        nonlocal sim_t, sim_t_start, has_sim_clock
        t = float(msg.clock.sec) + float(msg.clock.nanosec) * 1e-9
        sim_t = t
        if not has_sim_clock:
            sim_t_start = t
            has_sim_clock = True

    def on_img(key):
        def _cb(msg):
            nonlocal fpv_seq, has_fpv_ar
            try:
                im = cv_br.imgmsg_to_cv2(msg, "bgr8").copy()
                with data_lock:
                    data[key] = im
                    if key == "fpv_ar":
                        has_fpv_ar = True
                        fpv_seq += 1
                        fpv_event.set()
                    elif key == "fpv" and not has_fpv_ar:
                        fpv_seq += 1
                        fpv_event.set()
            except Exception:
                pass
        return _cb

    def on_state(msg: String):
        nonlocal t_transit, t_impact, sim_t_transit, sim_t_impact
        s = msg.data.strip()
        data["fsm"] = s
        if s == "VALLEY_3D_PLAN" and t_transit is None:
            t_transit = time.time()
            sim_t_transit = sim_t if has_sim_clock else None
        if s == "IMPACT":
            data["impact"] = True
            if t_impact is None:
                t_impact = time.time()
                sim_t_impact = sim_t if has_sim_clock else None

    def on_metrics(msg: String):
        nonlocal min_depth_seen, ew_detected, yolo_ever_ok
        try:
            m = json.loads(msg.data)
            data["metrics"] = m
            if m.get("infer_ms", 0.0) > 0: infer_samples.append(m["infer_ms"])
            if m.get("plan_ms", 0.0) > 0: plan_samples.append(m["plan_ms"])
            if m.get("vps_err_m", -1.0) >= 0: vps_errs.append(m["vps_err_m"])
            if m.get("vps_corr", 0.0) > 0: vps_corrs.append(m["vps_corr"])
            md = float(m.get("min_depth", 99.0))
            if data["fsm"] == "VALLEY_3D_PLAN" and md < min_depth_seen:
                min_depth_seen = md
            if m.get("ew_state") == "SPOOF":
                ew_detected = True
                if data["fsm"] == "VALLEY_3D_PLAN" and m.get("nav_err_m") is not None:
                    nav_err_samples.append(float(m["nav_err_m"]))
            if data["fsm"] == "VALLEY_3D_PLAN":
                if m.get("alt_err_m") is not None:
                    alt_err_samples.append(abs(float(m["alt_err_m"])))
                if m.get("ar_jitter_px") is not None:
                    ar_jitter_samples.append(float(m["ar_jitter_px"]))
                elif (not args.display) and (not args.record):
                    _, _, jp = ar_smoother.update(m)
                    if jp is not None:
                        ar_jitter_samples.append(jp)
                sx, sy = m.get("spoof_x"), m.get("spoof_y")
                if sx is not None and sy is not None:
                    if not spoof_trail or math.hypot(sx - spoof_trail[-1][0], sy - spoof_trail[-1][1]) > 2.5:
                        spoof_trail.append((sx, sy))
            if m.get("yolo_ok"):
                yolo_ever_ok = True
            ew_hist.append((float(m.get("gnss_innov_m", 0.0)), float(m.get("cusum", 0.0))))
        except Exception:
            pass

    def on_odom(msg: VehicleOdometry):
        nonlocal prev_odom_t, prev_yaw_deg, prev_vz, crashes
        vx, vy, vz = float(msg.velocity[1]), float(msg.velocity[0]), -float(msg.velocity[2])
        spd = math.sqrt(vx * vx + vy * vy + vz * vz)
        data["speed"] = spd
        if data["fsm"] == "VALLEY_3D_PLAN": speed_samples.append(spd)
        w, x, y, z = float(msg.q[0]), float(msg.q[1]), float(msg.q[2]), float(msg.q[3])
        roll = math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))))
        yaw = math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))) % 360.0
        data["roll"] = roll
        data["pitch"] = pitch
        data["yaw"] = yaw
        if data["fsm"] == "VALLEY_3D_PLAN":
            if abs(roll) > 65.0 or abs(pitch) > 65.0:
                crashes += 1
                if crashes == 1:
                    mh = data["metrics"]
                    t_el = (sim_t - sim_t_start) if (has_sim_clock and sim_t_start is not None) else (time.time() - t_start)
                    print(
                        f"[CRASH DETAIL] t={t_el:.2f}s "
                        f"roll={roll:.1f}deg pitch={pitch:.1f}deg yaw={yaw:.1f}deg "
                        f"v=({vx:.1f},{vy:.1f},{vz:.1f}) spd={spd:.1f} agl={float(mh.get('agl', 0.0)):.1f}m "
                        f"min_clr={min_true_clr:.2f}m min_depth={float(mh.get('min_depth', 99.0)):.1f}m "
                        f"wp={mh.get('wp_idx', 0)} intent={mh.get('intent', '?')}",
                        flush=True,
                    )
            cur_t = sim_t if has_sim_clock else time.time()
            if prev_odom_t is not None and (cur_t - prev_odom_t) >= 0.04:
                dt = cur_t - prev_odom_t
                dy = (yaw - prev_yaw_deg + 540.0) % 360.0 - 180.0
                yaw_rate_samples.append(abs(dy) / dt)
                az_samples.append(abs(vz - prev_vz) / dt)
                prev_odom_t = cur_t
                prev_yaw_deg = yaw
                prev_vz = vz
            elif prev_odom_t is None:
                prev_odom_t = cur_t
                prev_yaw_deg = yaw
                prev_vz = vz

    def on_pose(msg: PoseStamped):
        nonlocal min_true_clr, obs_hits
        p = msg.pose.position
        data["pos"] = (p.x, p.y, p.z)
        if not trail_3d or math.hypot(p.x - trail_3d[-1][0], p.y - trail_3d[-1][1]) > 1.5:
            trail_3d.append((p.x, p.y, p.z))
        if obs_tree is not None and data["fsm"] in ("VALLEY_3D_PLAN", "VILLAGE_ACQUIRE"):
            d_pt, _ = obs_tree.query([p.x, p.y, p.z])
            clr = float(d_pt) - 0.35
            if clr < min_true_clr:
                min_true_clr = clr
            if clr < 0.45:
                obs_hits += 1
                if len(hit_samples) < 8:
                    hit_samples.append((round(p.x, 1), round(p.y, 1), round(p.z, 1), round(clr, 2)))

    node.create_subscription(Image, "/camera/image_raw", on_img("fpv"), img_qos)
    node.create_subscription(Image, "/valley/fpv_ar", on_img("fpv_ar"), img_qos)
    node.create_subscription(Image, "/chase_camera/image_raw", on_img("chase"), img_qos)
    node.create_subscription(Image, "/valley/debug_depth", on_img("depth"), img_qos)
    node.create_subscription(Image, "/valley/debug_map", on_img("vmap"), img_qos)
    node.create_subscription(Image, "/valley/debug_vps", on_img("vps"), img_qos)
    node.create_subscription(String, "/valley/state", on_state, 10)
    node.create_subscription(String, "/valley/metrics", on_metrics, 10)
    node.create_subscription(VehicleOdometry, "/fmu/out/vehicle_odometry", on_odom, qos)
    node.create_subscription(PoseStamped, "/drone/ground_truth/pose", on_pose, 10)
    node.create_subscription(Clock, "/clock", on_clock, qos)

    executor = SingleThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()

    master_mp4 = REPO_ROOT / "docs" / "media" / "v9_baylands_hero_1080p60.mp4"
    mp4_path = REPO_ROOT / "docs" / "media" / "v9_baylands_hero.mp4"
    gif_path = REPO_ROOT / "docs" / "media" / "v9_baylands_hero.gif"
    ff_proc = None
    if args.record:
        mp4_path.parent.mkdir(parents=True, exist_ok=True)
        ff_proc = subprocess.Popen([
            "ffmpeg", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", "1920x1080", "-pix_fmt", "bgr24",
            "-r", str(args.fps),
            "-i", "-",
            "-c:v", "libx264", "-preset", "fast", "-crf", "20",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(master_mp4),
        ], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    win_name = "AEGIS — Autonomous Mono Flight System"
    is_fullscreen = False
    cached_dw, cached_dh = 1280, 720
    last_rect_q_t = 0.0
    disp_frames_shown = 0
    if args.display:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, 1600, 900)

    stop_requested = False
    def _on_sig(_s, _f):
        nonlocal stop_requested
        stop_requested = True
    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    last_wall_frame_t = 0.0
    next_sim_frame_t = None
    frame_dt = 1.0 / float(max(1, args.fps))
    frames_written = 0
    need_render = (ff_proc is not None) or args.display
    wall_hard_cap = max(750.0, args.timeout * 3.2)
    next_hb_t = 15.0
    nav_bad_since = None
    last_wp_idx = None
    last_wp_t = 0.0
    try:
        while not stop_requested:
            now = time.time()
            wall_elapsed = now - t_start
            sim_el = (sim_t - sim_t_start) if (has_sim_clock and sim_t_start is not None) else wall_elapsed
            if not args.attach:
                if has_sim_clock and sim_t_start is not None:
                    if sim_el >= args.timeout or wall_elapsed >= wall_hard_cap:
                        break
                elif wall_elapsed >= args.timeout:
                    break
                if sim_el >= next_hb_t:
                    next_hb_t += 15.0
                    mh = data["metrics"]
                    clr_hb = min_true_clr if min_true_clr < 90.0 else 99.9
                    print(
                        f"[HEARTBEAT] t={sim_el:.0f}s fsm={data['fsm']} wp={mh.get('wp_idx', 0)}/{max(1, mh.get('wp_tot', 1)-1)} "
                        f"dist={float(mh.get('dist_m', 0.0)):.0f}m agl={float(mh.get('agl', 0.0)):.1f}m "
                        f"nav_err={float(mh.get('nav_err_m', 0.0)):.2f}m obs_hits={obs_hits} min_clr={clr_hb:.2f}m",
                        flush=True,
                    )
                if args.fail_fast and data["fsm"] in ("VALLEY_3D_PLAN", "VILLAGE_ACQUIRE"):
                    if crashes > 0 or obs_hits > 0:
                        clr_ab = min_true_clr if min_true_clr < 90.0 else 99.9
                        print(f"[FAIL-FAST ABORT] t={sim_el:.1f}s crashes={crashes} obs_hits={obs_hits} min_clr={clr_ab:.2f}m", flush=True)
                        break
                    nav_e_now = float(data["metrics"].get("nav_err_m", 0.0))
                    if ew_detected and nav_e_now > 12.0:
                        if nav_bad_since is None:
                            nav_bad_since = sim_el
                        elif (sim_el - nav_bad_since) > 2.0:
                            print(f"[FAIL-FAST ABORT] t={sim_el:.1f}s sustained nav_err={nav_e_now:.2f}m > 12.0m", flush=True)
                            break
                    else:
                        nav_bad_since = None
                    if data["fsm"] == "VALLEY_3D_PLAN":
                        wp_now = int(data["metrics"].get("wp_idx", 0))
                        if last_wp_idx is None or wp_now != last_wp_idx:
                            last_wp_idx = wp_now
                            last_wp_t = sim_el
                        elif (sim_el - last_wp_t) > 50.0:
                            print(f"[FAIL-FAST ABORT] t={sim_el:.1f}s wp stalled at {wp_now} for >50s", flush=True)
                            break
            if args.display and not args.record:
                fpv_event.wait(timeout=0.016)
                fpv_event.clear()
            else:
                time.sleep(0.004)
            with data_lock:
                cur_seq = fpv_seq
                fpv_im = data["fpv"]
                fpv_ar_im = data["fpv_ar"]
                chase_im = data["chase"]
                depth_im = data["depth"]
                vmap_im = data["vmap"]
                vps_im = data["vps"]

            should_emit = False
            emit_copies = 1
            if need_render and fpv_im is not None:
                if args.record and has_sim_clock:
                    if next_sim_frame_t is None:
                        next_sim_frame_t = sim_t
                    if sim_t >= next_sim_frame_t:
                        behind = int((sim_t - next_sim_frame_t) / frame_dt)
                        emit_copies = max(1, min(2, behind + 1))
                        next_sim_frame_t += emit_copies * frame_dt
                        if sim_t - next_sim_frame_t > 0.25:
                            next_sim_frame_t = sim_t
                        should_emit = True
                elif args.display and not args.record:
                    if cur_seq != last_rendered_seq:
                        last_rendered_seq = cur_seq
                        should_emit = True
                elif (now - last_wall_frame_t) >= frame_dt:
                    last_wall_frame_t = now
                    should_emit = True

            if should_emit:
                now_fps = time.monotonic()
                disp_ts.append(now_fps)
                while disp_ts and (now_fps - disp_ts[0]) > 1.0:
                    disp_ts.popleft()
                live_fps = float(len(disp_ts) - 1) / max(1e-3, now_fps - disp_ts[0]) if len(disp_ts) >= 2 else 0.0
                pos = data["pos"]
                m = data["metrics"]
                dist_m = float(m.get("dist_m", 0.0))
                chase_roll_filt = 0.70 * chase_roll_filt + 0.30 * data["roll"]
                chase_pitch_filt = 0.70 * chase_pitch_filt + 0.30 * data["pitch"]
                t_disp = (sim_t - (sim_t_transit or sim_t_start)) if (has_sim_clock and sim_t_start is not None) else (now - (t_transit or t_start))
                clr_disp = min_true_clr if min_true_clr < 90.0 else 9.9
                common_args = dict(
                    fpv_im=fpv_im,
                    fpv_ar_im=fpv_ar_im,
                    chase_im=chase_im,
                    vmap_im=vmap_im,
                    depth_im=depth_im,
                    vps_im=vps_im,
                    ortho_raw=ortho,
                    meta=meta,
                    dem_tuple=dem_tuple,
                    trail_3d=list(trail_3d),
                    spoof_trail=list(spoof_trail),
                    ew_hist=list(ew_hist),
                    pos=pos,
                    yaw_deg=data["yaw"],
                    roll_filt=chase_roll_filt,
                    pitch_filt=chase_pitch_filt,
                    fsm=data["fsm"],
                    speed=data["speed"],
                    metrics=m,
                    dist_m=dist_m,
                    total_m=total_m,
                    t_disp=max(0.0, t_disp),
                    depth_src=args.depth_source,
                    min_true_clr=clr_disp,
                    obs_hits=obs_hits,
                    ar_smoother=ar_smoother,
                    live_fps=live_fps,
                )

                canvas_1080 = None
                if ff_proc is not None and ff_proc.stdin is not None:
                    canvas_1080 = compose_teaser_frame(1920, 1080, **common_args)
                    raw_bytes = canvas_1080.tobytes()
                    for _ in range(emit_copies):
                        try:
                            ff_proc.stdin.write(raw_bytes)
                            frames_written += 1
                        except BrokenPipeError:
                            break
                if args.display:
                    # Always preserve strict 16:9 aspect ratio (fixes fullscreen gray letterboxing)
                    if is_fullscreen:
                        dw, dh = 1920, 1080
                    else:
                        if (now - last_rect_q_t) >= 0.25:
                            last_rect_q_t = now
                            try:
                                _, _, rw_q, rh_q = cv2.getWindowImageRect(win_name)
                                if rw_q >= 960 and rh_q >= 540:
                                    cached_dw = int(max(960, min(1920, rw_q)))
                                    cached_dh = int(round(cached_dw * 9.0 / 16.0))
                            except Exception:
                                pass
                        dw, dh = cached_dw, cached_dh
                    disp_frame = canvas_1080 if (canvas_1080 is not None and dw == 1920 and dh == 1080) else compose_teaser_frame(dw, dh, **common_args)
                    cv2.imshow(win_name, disp_frame)
                    disp_frames_shown += 1
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if key in (ord("f"), ord("F")):
                        is_fullscreen = not is_fullscreen
                        cv2.setWindowProperty(
                            win_name,
                            cv2.WND_PROP_FULLSCREEN,
                            cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL,
                        )

            # Stop cleanly 1.5s sim-time after IMPACT (NO synthetic end-card!)
            if (not args.attach) and data["impact"]:
                if has_sim_clock and sim_t_impact is not None and (sim_t - sim_t_impact) > 1.5:
                    break
                if (not has_sim_clock) and t_impact is not None and (now - t_impact) > 1.5:
                    break
    finally:
        if args.display:
            try: cv2.destroyAllWindows()
            except Exception: pass
        if ff_proc is not None:
            try:
                if ff_proc.stdin is not None:
                    ff_proc.stdin.close()
                ff_proc.wait(timeout=120)
            except Exception:
                try: ff_proc.kill()
                except Exception: pass
        try: executor.shutdown()
        except Exception: pass
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()
        if proc is not None:
            try: os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception: pass
            safe_cleanup()

    if args.attach:
        return

    wall_total = max(1e-3, time.time() - t_start)
    sim_total = (sim_t - sim_t_start) if (has_sim_clock and sim_t_start is not None) else wall_total
    rtf = sim_total / wall_total
    if has_sim_clock and sim_t_impact is not None and sim_t_transit is not None:
        transit_s = sim_t_impact - sim_t_transit
    else:
        transit_s = (t_impact - t_transit) if (t_impact and t_transit) else (time.time() - (t_transit or t_start))
    avg_spd = float(np.mean(speed_samples)) if speed_samples else 0.0
    inf_p50 = float(np.median(infer_samples)) if infer_samples else 0.0
    pln_p50 = float(np.median(plan_samples)) if plan_samples else 0.0
    vps_p50 = float(np.median(vps_errs)) if vps_errs else -1.0
    corr_p50 = float(np.median(vps_corrs)) if vps_corrs else 0.0
    yr_p95 = float(np.percentile(yaw_rate_samples, 95)) if yaw_rate_samples else 0.0
    az_p95 = float(np.percentile(az_samples, 95)) if az_samples else 0.0
    dist_final = float(data["metrics"].get("dist_m", 0.0))
    clr_out = min_depth_seen if min_depth_seen < 90.0 else 0.0
    true_clr_out = min_true_clr if min_true_clr < 90.0 else 0.0

    nav_p50 = float(np.median(nav_err_samples)) if nav_err_samples else float(data["metrics"].get("nav_err_m", 0.0))
    ar_j_p95 = float(np.percentile(ar_jitter_samples, 95)) if ar_jitter_samples else 0.0
    alt_e_p50 = float(np.median(alt_err_samples)) if alt_err_samples else 0.0
    print(
        f"[BAYLANDS v10.0 RESULT] src={args.depth_source} impact={data['impact']} dist={dist_final:.1f}m "
        f"wp={data['metrics'].get('wp_idx', 0)}/{max(1, data['metrics'].get('wp_tot', 1)-1)} "
        f"crashes={crashes} obs_hits={obs_hits} min_true_clr={true_clr_out:.2f}m min_depth={clr_out:.2f}m "
        f"ew_spoof={ew_detected} yolo_ok={yolo_ever_ok} transit={transit_s:.2f}s avg_spd={avg_spd:.2f}m/s "
        f"yaw_rate_p95={yr_p95:.1f}deg/s az_p95={az_p95:.2f}m/s2 rtf={rtf:.2f}x fps={args.fps} "
        f"nav_err_p50={nav_p50:.2f}m vps_err_p50={vps_p50:.2f}m vps_corr_p50={corr_p50:.2f} "
        f"ar_jitter_p95={ar_j_p95:.1f}px alt_err_p50={alt_e_p50:.2f}m "
        f"infer_p50={inf_p50:.1f}ms plan_p50={pln_p50:.2f}ms tgt_xy={data['metrics'].get('tgt_xy', goal)} frames={frames_written if args.record else disp_frames_shown}"
    )
    if hit_samples:
        print(f"[BAYLANDS v10.0 HIT SAMPLES] {hit_samples}")

    write_hdr = not ABLATION_CSV.is_file()
    ABLATION_CSV.parent.mkdir(parents=True, exist_ok=True)
    with ABLATION_CSV.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if write_hdr:
            w.writerow(["depth_source", "dist_m", "impact", "crashes", "obs_hits", "min_true_clr_m", "min_depth_m", "ew_spoof", "yolo_ok", "transit_s", "avg_speed_mps", "vps_err_p50_m", "vps_corr_p50", "infer_ms_p50", "plan_ms_p50"])
        w.writerow([args.depth_source, round(dist_final, 1), data["impact"], crashes, obs_hits, round(true_clr_out, 2), round(clr_out, 2), ew_detected, yolo_ever_ok, round(transit_s, 2), round(avg_spd, 2), round(vps_p50, 2), round(corr_p50, 2), round(inf_p50, 1), round(pln_p50, 2)])

    if args.record and master_mp4.is_file() and frames_written > 0:
        # GitHub-safe 720p60 H.264 shareable video
        subprocess.run([
            "ffmpeg", "-y", "-i", str(master_mp4),
            "-vf", "scale=1280:720",
            "-c:v", "libx264", "-preset", "fast", "-crf", "25",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(mp4_path),
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        # Compact GIF preview
        subprocess.run([
            "ffmpeg", "-y", "-i", str(mp4_path),
            "-vf", "fps=6,scale=760:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=80[p];[s1][p]paletteuse=dither=bayer",
            str(gif_path),
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        print(
            f"[BAYLANDS v9.4] Saved master {master_mp4} ({master_mp4.stat().st_size // 1024} KB), "
            f"720p60 {mp4_path} ({mp4_path.stat().st_size // 1024} KB) & {gif_path} ({gif_path.stat().st_size // 1024} KB)"
        )


if __name__ == "__main__":
    main()
