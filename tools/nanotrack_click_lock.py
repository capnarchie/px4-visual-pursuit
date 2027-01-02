#!/usr/bin/env python3
"""Single-click NanoTrack v2 target designation (SOT) for FPV terminal dive.

Uses OpenCV 4.6.0 cv2.dnn with:
  - models/nanotrack_backbone_sim.onnx
  - models/nanotrack_head_cv2.onnx (Clip nodes patched for OpenCV 4.6.0)

Modes:
  1) ROS 2 live FPV (default):
       python3 tools/nanotrack_click_lock.py
     Left-click any object/car on the FPV window to lock with a fixed box.
     Right-click or press 'r' to unlock. Press 'q' to quit.
  2) Quick webcam/video test:
       python3 tools/nanotrack_click_lock.py --webcam
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Optional, Tuple

import cv2
import numpy as np


def _make_grid(score_size: int = 16, total_stride: int = 16) -> np.ndarray:
    ori = -(score_size // 2) * total_stride
    x, y = np.meshgrid(
        [ori + total_stride * dx for dx in range(score_size)],
        [ori + total_stride * dy for dy in range(score_size)],
    )
    return np.stack([x, y], axis=0).astype(np.float32)  # (2, H, W)


def _crop_patch(
    img: np.ndarray,
    center: Tuple[float, float],
    crop_size: float,
    out_size: int,
    avg_ch: np.ndarray,
) -> np.ndarray:
    """Subwindow crop with border padding using image mean color."""
    cx, cy = center
    s = max(1.0, float(crop_size))
    h, w = img.shape[:2]
    half = s * 0.5
    x1, y1 = int(round(cx - half)), int(round(cy - half))
    x2, y2 = int(round(cx + half)), int(round(cy + half))

    pad_l = max(0, -x1)
    pad_t = max(0, -y1)
    pad_r = max(0, x2 - w)
    pad_b = max(0, y2 - h)

    if pad_l or pad_t or pad_r or pad_b:
        patch = img[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
        patch = cv2.copyMakeBorder(
            patch,
            pad_t,
            pad_b,
            pad_l,
            pad_r,
            cv2.BORDER_CONSTANT,
            value=avg_ch.tolist(),
        )
    else:
        patch = img[y1:y2, x1:x2]

    if patch.shape[0] != out_size or patch.shape[1] != out_size:
        patch = cv2.resize(patch, (out_size, out_size), interpolation=cv2.INTER_LINEAR)
    return patch


class NanoTrackV2:
    """Minimal NanoTrack v2 Siamese tracker running on OpenCV DNN CPU."""

    EXEMPLAR_SIZE = 127
    INSTANCE_SIZE = 255
    SCORE_SIZE = 16
    STRIDE = 16
    CONTEXT_AMOUNT = 0.5
    WINDOW_INFLUENCE = 0.455
    PENALTY_K = 0.138
    LR = 0.348

    def __init__(self, backbone_path: str, head_path: str):
        self.backbone = cv2.dnn.readNetFromONNX(backbone_path)
        self.head = cv2.dnn.readNetFromONNX(head_path)
        self.backbone.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.backbone.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.head.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.head.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

        hanning = np.hanning(self.SCORE_SIZE)
        self.window = np.outer(hanning, hanning).astype(np.float32)
        self.points = _make_grid(self.SCORE_SIZE, self.STRIDE)

        self.zf: Optional[np.ndarray] = None
        self.center = np.zeros(2, dtype=np.float32)
        self.size = np.zeros(2, dtype=np.float32)
        self.avg_ch = np.zeros(3, dtype=np.float32)
        self.ref_hist: Optional[np.ndarray] = None

    @staticmethod
    def _hsv_hist(img: np.ndarray, bbox: Tuple[float, float, float, float]) -> Optional[np.ndarray]:
        h, w = img.shape[:2]
        x, y, bw, bh = bbox
        x1, y1 = max(0, int(round(x))), max(0, int(round(y)))
        x2, y2 = min(w, int(round(x + bw))), min(h, int(round(y + bh)))
        if x2 - x1 < 4 or y2 - y1 < 4:
            return None
        hsv = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
        return hist

    def appearance_sim(self, img: np.ndarray, bbox: Tuple[float, float, float, float]) -> float:
        if self.ref_hist is None:
            return 1.0
        hist = self._hsv_hist(img, bbox)
        if hist is None:
            return 0.0
        dist = float(cv2.compareHist(self.ref_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
        return float(np.clip(1.0 - dist, 0.0, 1.0))

    @staticmethod
    def _to_blob(patch: np.ndarray) -> np.ndarray:
        return patch.transpose(2, 0, 1)[np.newaxis, ...].astype(np.float32)

    def init(self, img: np.ndarray, bbox: Tuple[float, float, float, float]) -> None:
        x, y, w, h = bbox
        self.center = np.array([x + w * 0.5, y + h * 0.5], dtype=np.float32)
        self.size = np.array([max(8.0, w), max(8.0, h)], dtype=np.float32)
        self.avg_ch = np.mean(img, axis=(0, 1))

        wc = self.size[0] + self.CONTEXT_AMOUNT * (self.size[0] + self.size[1])
        hc = self.size[1] + self.CONTEXT_AMOUNT * (self.size[0] + self.size[1])
        s_z = float(np.sqrt(wc * hc))

        z_patch = _crop_patch(img, tuple(self.center), s_z, self.EXEMPLAR_SIZE, self.avg_ch)
        self.backbone.setInput(self._to_blob(z_patch))
        self.zf = self.backbone.forward().copy()
        self.ref_hist = self._hsv_hist(img, bbox)

    def track(self, img: np.ndarray) -> Tuple[Tuple[float, float, float, float], float]:
        if self.zf is None:
            return (0.0, 0.0, 0.0, 0.0), 0.0

        wc = self.size[0] + self.CONTEXT_AMOUNT * (self.size[0] + self.size[1])
        hc = self.size[1] + self.CONTEXT_AMOUNT * (self.size[0] + self.size[1])
        s_z = float(np.sqrt(wc * hc))
        scale_z = self.EXEMPLAR_SIZE / s_z
        s_x = s_z * (self.INSTANCE_SIZE / self.EXEMPLAR_SIZE)

        x_patch = _crop_patch(img, tuple(self.center), s_x, self.INSTANCE_SIZE, self.avg_ch)
        self.backbone.setInput(self._to_blob(x_patch))
        xf = self.backbone.forward()

        self.head.setInput(self.zf, "input1")
        self.head.setInput(xf, "input2")
        cls_out, loc_out = self.head.forward(["output1", "output2"])

        # Softmax over 2 classes (bg, fg)
        cls_logits = cls_out[0]  # (2, 16, 16)
        cls_exp = np.exp(cls_logits - np.max(cls_logits, axis=0, keepdims=True))
        score = (cls_exp[1] / np.sum(cls_exp, axis=0)).astype(np.float32)

        # Anchor-free bbox decode: [l, t, r, b] distances from grid point
        ltrb = loc_out[0]
        x1 = self.points[0] - ltrb[0]
        y1 = self.points[1] - ltrb[1]
        x2 = self.points[0] + ltrb[2]
        y2 = self.points[1] + ltrb[3]
        px = (x1 + x2) * 0.5
        py = (y1 + y2) * 0.5
        pw = np.maximum(1.0, x2 - x1)
        ph = np.maximum(1.0, y2 - y1)

        def _sz(w: np.ndarray, h: np.ndarray) -> np.ndarray:
            pad = (w + h) * 0.5
            return np.sqrt((w + pad) * (h + pad))

        def _chg(r: np.ndarray) -> np.ndarray:
            return np.maximum(r, 1.0 / np.maximum(r, 1e-6))

        sz_prev = float(_sz(self.size[0] * scale_z, self.size[1] * scale_z))
        s_c = _chg(_sz(pw, ph) / max(sz_prev, 1e-6))
        r_prev = self.size[0] / max(self.size[1], 1e-6)
        r_c = _chg(r_prev / (pw / np.maximum(ph, 1e-6)))
        penalty = np.exp(-(r_c * s_c - 1.0) * self.PENALTY_K)
        pscore = penalty * score
        pscore = pscore * (1.0 - self.WINDOW_INFLUENCE) + self.window * self.WINDOW_INFLUENCE

        best_idx = int(np.argmax(pscore))
        by, bx = divmod(best_idx, self.SCORE_SIZE)

        cx = float(self.center[0] + px[by, bx] / scale_z)
        cy = float(self.center[1] + py[by, bx] / scale_z)
        lr = float(penalty[by, bx] * score[by, bx] * self.LR)
        nw = float(self.size[0] * (1.0 - lr) + (pw[by, bx] / scale_z) * lr)
        nh = float(self.size[1] * (1.0 - lr) + (ph[by, bx] / scale_z) * lr)

        ih, iw = img.shape[:2]
        cx = float(np.clip(cx, 0, iw - 1))
        cy = float(np.clip(cy, 0, ih - 1))
        nw = float(np.clip(nw, 10, iw))
        nh = float(np.clip(nh, 10, ih))

        self.center = np.array([cx, cy], dtype=np.float32)
        self.size = np.array([nw, nh], dtype=np.float32)
        conf = float(score[by, bx])
        return (cx - nw * 0.5, cy - nh * 0.5, nw, nh), conf


class RobustTracker:
    """Wraps NanoTrackV2 with decoy rejection (HSV histogram + jump gate) and CV coasting."""

    def __init__(
        self,
        tracker: NanoTrackV2,
        min_conf: float = 0.35,
        min_sim: float = 0.35,
        max_jump_px: float = 95.0,
        coast_s: float = 1.2,
    ):
        self.tracker = tracker
        self.min_conf = min_conf
        self.min_sim = min_sim
        self.max_jump_px = max_jump_px
        self.coast_s = coast_s

        self.mode = "IDLE"  # IDLE | LOCKED | COASTING
        self.bbox: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self.conf = 0.0
        self.sim = 1.0
        self.ms = 0.0
        self.vel = np.zeros(2, dtype=np.float32)  # px/s
        self.last_t = 0.0
        self.coast_start_t = 0.0
        self.reason = ""

    def reset(self) -> None:
        self.mode = "IDLE"
        self.vel[:] = 0.0
        self.conf = 0.0
        self.sim = 1.0
        self.reason = ""

    def lock(self, img: np.ndarray, bbox: Tuple[float, float, float, float]) -> None:
        self.tracker.init(img, bbox)
        self.bbox = bbox
        self.mode = "LOCKED"
        self.vel[:] = 0.0
        self.conf = 1.0
        self.sim = 1.0
        self.last_t = time.monotonic()
        self.reason = ""

    def update(self, img: np.ndarray) -> Tuple[str, Tuple[float, float, float, float], float, float, float, str]:
        if self.mode == "IDLE":
            return self.mode, self.bbox, 0.0, 0.0, 0.0, ""

        now = time.monotonic()
        dt = max(1e-3, min(0.25, now - self.last_t))
        self.last_t = now

        prev_center = self.tracker.center.copy()
        prev_size = self.tracker.size.copy()

        # Predict forward while coasting so re-acquisition searches along target trajectory
        if self.mode == "COASTING":
            h, w = img.shape[:2]
            pred_c = prev_center + self.vel * dt
            self.tracker.center = np.array(
                [np.clip(pred_c[0], 0, w - 1), np.clip(pred_c[1], 0, h - 1)], dtype=np.float32
            )
            self.vel *= 0.96

        t0 = time.perf_counter()
        cand_bbox, conf = self.tracker.track(img)
        self.ms = (time.perf_counter() - t0) * 1000.0
        sim = self.tracker.appearance_sim(img, cand_bbox)

        cand_cx = cand_bbox[0] + cand_bbox[2] * 0.5
        cand_cy = cand_bbox[1] + cand_bbox[3] * 0.5
        jump = float(np.hypot(cand_cx - prev_center[0], cand_cy - prev_center[1]))

        reject_reason = ""
        if conf < self.min_conf:
            reject_reason = f"low_conf({conf:.2f})"
        elif sim < self.min_sim:
            reject_reason = f"decoy_sim({sim:.2f})"
        elif self.mode == "LOCKED" and jump > self.max_jump_px:
            reject_reason = f"jump({jump:.0f}px)"

        if not reject_reason:
            # Accept measurement and update damped velocity estimate
            meas_v = np.array([(cand_cx - prev_center[0]) / dt, (cand_cy - prev_center[1]) / dt], dtype=np.float32)
            self.vel = 0.7 * self.vel + 0.3 * np.clip(meas_v, -600.0, 600.0)
            self.mode = "LOCKED"
            self.bbox = cand_bbox
            self.conf = conf
            self.sim = sim
            self.reason = ""
        else:
            # Roll back tracker state to predicted position so decoy never pollutes center/size
            self.tracker.size = prev_size
            if self.mode == "LOCKED":
                self.mode = "COASTING"
                self.coast_start_t = now
            self.tracker.center = prev_center + self.vel * dt
            h, w = img.shape[:2]
            cx = float(np.clip(self.tracker.center[0], 0, w - 1))
            cy = float(np.clip(self.tracker.center[1], 0, h - 1))
            self.tracker.center = np.array([cx, cy], dtype=np.float32)
            bw, bh = float(prev_size[0]), float(prev_size[1])
            self.bbox = (cx - bw * 0.5, cy - bh * 0.5, bw, bh)
            self.conf = conf
            self.sim = sim
            self.reason = reject_reason

            if now - self.coast_start_t > self.coast_s:
                self.reset()

        return self.mode, self.bbox, self.conf, self.sim, self.ms, self.reason


def _draw_panel(vis: np.ndarray, x1: int, y1: int, x2: int, y2: int, alpha: float = 0.58, color=(12, 16, 22)) -> None:
    h, w = vis.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = vis[y1:y2, x1:x2]
    overlay = np.empty_like(roi)
    overlay[:] = color
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, roi)


def _draw_text(
    vis: np.ndarray,
    text: str,
    org: Tuple[int, int],
    scale: float,
    color: Tuple[int, int, int],
    thickness: int = 1,
) -> None:
    cv2.putText(vis, text, (org[0] + 1, org[1] + 1), cv2.FONT_HERSHEY_DUPLEX, scale, (0, 0, 0), thickness + 1, cv2.LINE_AA)
    cv2.putText(vis, text, org, cv2.FONT_HERSHEY_DUPLEX, scale, color, thickness, cv2.LINE_AA)


def _draw_brackets(
    vis: np.ndarray, x: int, y: int, bw: int, bh: int, color: Tuple[int, int, int], thickness: int = 2
) -> None:
    seg = max(8, min(bw, bh) // 4)
    x2, y2 = x + bw, y + bh
    # Subtle inner fill
    _draw_panel(vis, x, y, x2, y2, alpha=0.08, color=color)
    # 4 corner brackets
    for px, py, dx, dy in (
        (x, y, seg, seg),
        (x2, y, -seg, seg),
        (x, y2, seg, -seg),
        (x2, y2, -seg, -seg),
    ):
        cv2.line(vis, (px, py), (px + dx, py), color, thickness, cv2.LINE_AA)
        cv2.line(vis, (px, py), (px, py + dy), color, thickness, cv2.LINE_AA)


def _draw_hud(
    frame: np.ndarray,
    mode: str,
    bbox: Tuple[float, float, float, float],
    conf: float,
    sim: float,
    ms: float,
    reason: str,
    box_size: int,
) -> np.ndarray:
    vis = frame.copy()
    h, w = vis.shape[:2]

    # Top translucent status strip
    _draw_panel(vis, 0, 0, w, 34, alpha=0.60)
    if mode == "LOCKED":
        badge_col = (60, 235, 110)
        badge_txt = "LOCKED"
        right_txt = f"{ms:.1f} ms"
    elif mode == "COASTING":
        badge_col = (0, 190, 255)
        badge_txt = f"COASTING [{reason}]"
        right_txt = f"{ms:.1f} ms"
    else:
        badge_col = (0, 220, 255)
        badge_txt = "READY"
        right_txt = f"BOX {box_size}px"

    # Colored status dot + badge text
    cv2.circle(vis, (14, 17), 5, badge_col, -1, cv2.LINE_AA)
    _draw_text(vis, badge_txt, (26, 22), 0.52, badge_col, 1)

    hint = "L-Click: Lock  |  R-Click / R: Reset  |  Q: Quit"
    hw, _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_DUPLEX, 0.42, 1)[0]
    if w >= 520:
        _draw_text(vis, hint, (w - hw - 110, 21), 0.42, (215, 220, 228), 1)
    rw, _ = cv2.getTextSize(right_txt, cv2.FONT_HERSHEY_DUPLEX, 0.44, 1)[0]
    _draw_text(vis, right_txt, (w - rw - 12, 21), 0.44, (240, 245, 250), 1)

    # Target brackets + floating dark pill label
    if mode in ("LOCKED", "COASTING"):
        x, y, bw, bh = [int(round(v)) for v in bbox]
        color = (60, 235, 110) if mode == "LOCKED" else (0, 190, 255)
        _draw_brackets(vis, x, y, bw, bh, color, thickness=2)

        cx, cy = x + bw // 2, y + bh // 2
        cv2.circle(vis, (cx, cy), 3, color, -1, cv2.LINE_AA)
        cv2.drawMarker(vis, (cx, cy), color, cv2.MARKER_CROSS, 16, 1, cv2.LINE_AA)

        label = f"CONF {conf:.2f}  |  SIM {sim:.2f}"
        lw, lh = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.44, 1)[0]
        py = y - 10 if y - 28 > 34 else min(h - 10, y + bh + lh + 12)
        px = max(6, min(w - lw - 16, x))
        _draw_panel(vis, px - 4, py - lh - 6, px + lw + 8, py + 6, alpha=0.68)
        cv2.rectangle(vis, (px - 4, py - lh - 6), (px - 1, py + 6), color, -1)
        _draw_text(vis, label, (px + 2, py), 0.44, (245, 248, 252), 1)

    # Bottom-right subtle telemetry pill
    res_txt = f"{w}x{h}"
    tw, th = cv2.getTextSize(res_txt, cv2.FONT_HERSHEY_DUPLEX, 0.40, 1)[0]
    _draw_panel(vis, w - tw - 18, h - th - 14, w - 6, h - 4, alpha=0.52)
    _draw_text(vis, res_txt, (w - tw - 12, h - 9), 0.40, (200, 208, 218), 1)
    return vis


def _run_webcam(robust: RobustTracker, box_size: int) -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam 0")

    pending = {"pt": None}

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            pending["pt"] = (x, y)
        elif event == cv2.EVENT_RBUTTONDOWN:
            robust.reset()
            pending["pt"] = None

    win = "NanoTrack v2 Click-to-Lock"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if pending["pt"] is not None:
            px, py = pending["pt"]
            pending["pt"] = None
            b = float(box_size)
            robust.lock(frame, (px - b * 0.5, py - b * 0.5, b, b))
        mode, bbox, conf, sim, ms, reason = robust.update(frame)
        cv2.imshow(win, _draw_hud(frame, mode, bbox, conf, sim, ms, reason, box_size))
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("r") or k == 27:
            robust.reset()

    cap.release()
    cv2.destroyAllWindows()


def _run_ros(robust: RobustTracker, image_topic: str, det_topic: str, box_size: int) -> None:
    import rclpy
    from cv_bridge import CvBridge
    from rclpy.node import Node
    from sensor_msgs.msg import Image
    from std_msgs.msg import Bool
    from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

    class ClickLockNode(Node):
        def __init__(self):
            super().__init__("nanotrack_click_lock")
            self.bridge = CvBridge()
            self.pending: Optional[Tuple[int, int]] = None
            self.last_frame: Optional[np.ndarray] = None
            self.last_hud = ("IDLE", (0.0, 0.0, 0.0, 0.0), 0.0, 0.0, 0.0, "")

            self.det_pub = self.create_publisher(Detection2DArray, det_topic, 10)
            self.lock_pub = self.create_publisher(Bool, "/tracker/csrt_locked", 10)
            self.sub = self.create_subscription(Image, image_topic, self.on_image, 10)
            self.get_logger().info(f"NanoTrack click-lock listening on {image_topic} -> {det_topic}")

        def on_image(self, msg: Image):
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            self.last_frame = frame

            if self.pending is not None:
                px, py = self.pending
                self.pending = None
                b = float(box_size)
                robust.lock(frame, (px - b * 0.5, py - b * 0.5, b, b))

            mode, bbox, conf, sim, ms, reason = robust.update(frame)
            self.last_hud = (mode, bbox, conf, sim, ms, reason)

            lock_msg = Bool()
            lock_msg.data = mode == "LOCKED"
            self.lock_pub.publish(lock_msg)

            if mode == "LOCKED":
                x, y, bw, bh = bbox
                arr = Detection2DArray()
                arr.header = msg.header
                det = Detection2D()
                det.header = msg.header
                det.bbox.center.position.x = float(x + bw * 0.5)
                det.bbox.center.position.y = float(y + bh * 0.5)
                det.bbox.size_x = float(bw)
                det.bbox.size_y = float(bh)
                hyp = ObjectHypothesisWithPose()
                hyp.hypothesis.class_id = "2"  # car
                hyp.hypothesis.score = float(conf * sim)
                det.results.append(hyp)
                arr.detections.append(det)
                self.det_pub.publish(arr)

    rclpy.init()
    node = ClickLockNode()
    win = "NanoTrack v2 Click-to-Lock (FPV)"
    cv2.namedWindow(win)

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            node.pending = (x, y)
        elif event == cv2.EVENT_RBUTTONDOWN:
            robust.reset()
            node.pending = None

    cv2.setMouseCallback(win, on_mouse)

    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.01)
            if node.last_frame is not None:
                mode, bbox, conf, sim, ms, reason = node.last_hud
                cv2.imshow(
                    win,
                    _draw_hud(node.last_frame, mode, bbox, conf, sim, ms, reason, box_size),
                )
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("r") or k == 27:
                robust.reset()
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()


def main() -> int:
    parser = argparse.ArgumentParser(description="Single-click NanoTrack v2 target designation")
    parser.add_argument("--backbone", default="models/nanotrack_backbone_sim.onnx")
    parser.add_argument("--head", default="models/nanotrack_head_cv2.onnx")
    parser.add_argument("--image-topic", default="/valley/fpv_ar")
    parser.add_argument("--det-topic", default="/detections")
    parser.add_argument("--box-size", type=int, default=64, help="Fixed box width/height around click (px)")
    parser.add_argument("--min-conf", type=float, default=0.35, help="NanoTrack confidence gate")
    parser.add_argument("--min-sim", type=float, default=0.35, help="HSV appearance similarity decoy gate")
    parser.add_argument("--max-jump-px", type=float, default=95.0, help="Max single-frame jump (px)")
    parser.add_argument("--coast-s", type=float, default=1.2, help="Coasting re-acquire timeout (s)")
    parser.add_argument("--webcam", action="store_true", help="Test on webcam 0 without ROS")
    args = parser.parse_args()

    for p in (args.backbone, args.head):
        if not os.path.exists(p):
            print(f"Missing model: {p}", file=sys.stderr)
            return 1

    tracker = NanoTrackV2(args.backbone, args.head)
    robust = RobustTracker(
        tracker,
        min_conf=args.min_conf,
        min_sim=args.min_sim,
        max_jump_px=args.max_jump_px,
        coast_s=args.coast_s,
    )
    if args.webcam:
        _run_webcam(robust, args.box_size)
    else:
        _run_ros(robust, args.image_topic, args.det_topic, args.box_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
