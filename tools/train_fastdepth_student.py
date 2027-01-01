#!/usr/bin/env python3
"""Train & INT8-quantize a tiny attention-free FastDepth MobileNet-UNet student on Baylands RGB+depth."""
import glob
import time
from pathlib import Path

import cv2
import nncf
import numpy as np
import openvino as ov
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO = Path(__file__).resolve().parent.parent
DS_DIR = Path("/home/dev/.gemini/antigravity/brain/2f7e9ee8-bf14-478a-b3ec-8a256edc778f/scratch/baylands_depth_ds")
OUT_ONNX = REPO / "models" / "fastdepth_baylands.onnx"
OUT_XML = REPO / "models" / "fastdepth_baylands_int8.xml"
OUT_PNG = Path("/home/dev/.gemini/antigravity/brain/2f7e9ee8-bf14-478a-b3ec-8a256edc778f/scratch/fastdepth_distilled_vs_gt.png")
MAX_D = 38.0
MIN_D = 1.0


class DSConv(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1, k: int = 3):
        super().__init__()
        p = k // 2
        self.net = nn.Sequential(
            nn.Conv2d(in_c, in_c, k, stride=stride, padding=p, groups=in_c, bias=False),
            nn.BatchNorm2d(in_c),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_c, out_c, 1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU6(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class NNConv5(nn.Module):
    """FastDepth decoder block: 5x5 depthwise + 1x1 pointwise + 2x nearest upsample."""
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.conv = DSConv(in_c, out_c, stride=1, k=5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.interpolate(self.conv(x), scale_factor=2.0, mode="nearest")


class FastDepthStudent(nn.Module):
    """Attention-free ~0.48M-param MobileNet-UNet predicting normalized inverse depth (higher=closer)."""
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU6(inplace=True),
        )                                    # 80x80
        self.e2 = nn.Sequential(DSConv(24, 48, 2), DSConv(48, 48, 1))    # 40x40
        self.e3 = nn.Sequential(DSConv(48, 96, 2), DSConv(96, 96, 1))    # 20x20
        self.e4 = nn.Sequential(DSConv(96, 160, 2), DSConv(160, 160, 1)) # 10x10
        self.e5 = nn.Sequential(DSConv(160, 256, 2), DSConv(256, 256, 1))# 5x5

        self.d5 = NNConv5(256, 160)  # -> 10x10
        self.d4 = NNConv5(160, 96)   # -> 20x20
        self.d3 = NNConv5(96, 48)    # -> 40x40
        self.d2 = NNConv5(48, 24)    # -> 80x80
        self.d1 = NNConv5(24, 16)    # -> 160x160
        self.head = nn.Conv2d(16, 1, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.stem(x)
        s2 = self.e2(s1)
        s3 = self.e3(s2)
        s4 = self.e4(s3)
        b = self.e5(s4)
        x = self.d5(b) + s4
        x = self.d4(x) + s3
        x = self.d3(x) + s2
        x = self.d2(x) + s1
        x = self.d1(x)
        return torch.sigmoid(self.head(x))


class BaylandsDepthDataset(Dataset):
    def __init__(self, rgb_paths, dep_paths, augment: bool = False):
        self.rgbs = [cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 for p in rgb_paths]
        self.deps = [np.clip(np.load(p).astype(np.float32), MIN_D, MAX_D) for p in dep_paths]
        self.augment = augment
        self.rng = np.random.default_rng(42)

    def __len__(self) -> int:
        return len(self.rgbs)

    def __getitem__(self, i: int):
        rgb = self.rgbs[i].copy()
        dep = self.deps[i].copy()
        if self.augment:
            if self.rng.random() < 0.5:
                rgb = np.fliplr(rgb).copy()
                dep = np.fliplr(dep).copy()
            gain = float(self.rng.uniform(0.82, 1.18))
            bias = float(self.rng.uniform(-0.08, 0.08))
            rgb = np.clip(rgb * gain + bias, 0.0, 1.0)
        inv = 1.0 / dep  # in [1/38, 1.0]
        return torch.from_numpy(np.transpose(rgb, (2, 0, 1))), torch.from_numpy(inv[None, ...])


def depth_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    # Upweight close obstacles (< 16.7 m => inv > 0.06) by 2.5x
    w = torch.where(target > 0.06, torch.tensor(2.5, device=pred.device), torch.tensor(1.0, device=pred.device))
    l1 = (w * torch.abs(pred - target)).mean()
    gx_p = torch.abs(pred[:, :, :, 1:] - pred[:, :, :, :-1])
    gx_t = torch.abs(target[:, :, :, 1:] - target[:, :, :, :-1])
    gy_p = torch.abs(pred[:, :, 1:, :] - pred[:, :, :-1, :])
    gy_t = torch.abs(target[:, :, 1:, :] - target[:, :, :-1, :])
    grad = (torch.abs(gx_p - gx_t).mean() + torch.abs(gy_p - gy_t).mean())
    return l1 + 0.5 * grad


def colorize_metric(d: np.ndarray) -> np.ndarray:
    inv = 1.0 / np.clip(d, MIN_D, MAX_D)
    n = np.clip((inv - 1.0 / MAX_D) / (1.0 / 3.0 - 1.0 / MAX_D), 0.0, 1.0)
    return cv2.applyColorMap((n * 255).astype(np.uint8), cv2.COLORMAP_TURBO)


def bench(cm, x: np.ndarray, iters: int = 30) -> float:
    req = cm.create_infer_request()
    for _ in range(5):
        req.infer([x])
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        req.infer([x])
        ts.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(ts))


def main() -> None:
    torch.set_num_threads(6)
    rgb_paths = sorted(glob.glob(str(DS_DIR / "rgb_*.jpg")))
    dep_paths = sorted(glob.glob(str(DS_DIR / "depth_*.npy")))
    assert len(rgb_paths) >= 100 and len(rgb_paths) == len(dep_paths), f"Bad dataset: {len(rgb_paths)} / {len(dep_paths)}"

    # Contiguous 85/15 split so val frames are an unseen Baylands leg
    n_tr = int(len(rgb_paths) * 0.85)
    tr_ds = BaylandsDepthDataset(rgb_paths[:n_tr], dep_paths[:n_tr], augment=True)
    va_ds = BaylandsDepthDataset(rgb_paths[n_tr:], dep_paths[n_tr:], augment=False)
    tr_loader = DataLoader(tr_ds, batch_size=16, shuffle=True, drop_last=False)
    va_loader = DataLoader(va_ds, batch_size=16, shuffle=False)
    print(f"[TRAIN] {len(tr_ds)} train / {len(va_ds)} val pairs", flush=True)

    model = FastDepthStudent()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[TRAIN] FastDepthStudent params: {n_params / 1e6:.3f}M", flush=True)

    epochs = 28
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    t0 = time.time()
    best_mae = 1e9
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for x, y in tr_loader:
            opt.zero_grad()
            loss = depth_loss(model(x), y)
            loss.backward()
            opt.step()
            tr_loss += float(loss.item()) * len(x)
        sched.step()
        if ep in (1, 7, 14, 18, 21, 24, epochs):
            model.eval()
            errs = []
            sky_preds = []
            with torch.no_grad():
                for x, y in va_loader:
                    p = model(x)
                    zp = 1.0 / torch.clamp(p, 1.0 / MAX_D, 1.0)
                    zt = 1.0 / torch.clamp(y, 1.0 / MAX_D, 1.0)
                    obs_m = zt < 18.0
                    if obs_m.any():
                        errs.append(float(torch.abs(zp[obs_m] - zt[obs_m]).mean().item()))
                    sky_m = zt >= 37.0
                    if sky_m.any():
                        sky_preds.append(float(torch.median(zp[sky_m]).item()))
            obs_mae = float(np.mean(errs)) if errs else -1.0
            sky_med = float(np.median(sky_preds)) if sky_preds else -1.0
            if 0.0 < obs_mae < best_mae and sky_med >= 30.0:
                best_mae = obs_mae
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            print(f"[EP {ep:02d}/{epochs}] loss={tr_loss/len(tr_ds):.4f} val_obs_MAE(<18m)={obs_mae:.2f}m val_sky_p50={sky_med:.1f}m ({time.time()-t0:.1f}s)", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"[TRAIN] Loaded best checkpoint (val_obs_MAE={best_mae:.2f}m)", flush=True)
    model.eval()
    pt_path = REPO / "models" / "fastdepth_baylands.pt"
    torch.save(model.state_dict(), str(pt_path))
    dummy = torch.zeros(1, 3, 160, 160)
    try:
        torch.onnx.export(model, dummy, str(OUT_ONNX), opset_version=13, input_names=["rgb"], output_names=["inv_depth"], dynamo=False)
        print(f"[EXPORT] Saved {OUT_ONNX} ({OUT_ONNX.stat().st_size // 1024} KB)", flush=True)
    except Exception as e:
        print(f"[EXPORT] ONNX skipped ({e}), converting directly via OpenVINO", flush=True)

    # Convert & NNCF INT8 PTQ on 32 train frames
    core = ov.Core()
    ov_m = ov.convert_model(model, example_input=dummy)
    inp_name = ov_m.inputs[0].get_any_name()
    calib = [tr_ds[i][0].numpy()[None, ...] for i in np.linspace(0, len(tr_ds) - 1, 32, dtype=int)]
    q_m = nncf.quantize(ov_m, nncf.Dataset(calib, lambda z: {inp_name: z}), preset=nncf.QuantizationPreset.PERFORMANCE, subset_size=32)
    ov.save_model(q_m, str(OUT_XML))
    print(f"[QUANT] Saved {OUT_XML} ({OUT_XML.stat().st_size // 1024} KB xml, {OUT_XML.with_suffix('.bin').stat().st_size // 1024} KB bin)", flush=True)

    for threads in (1, 2):
        ms = bench(core.compile_model(q_m, "CPU", {"INFERENCE_NUM_THREADS": threads, "PERFORMANCE_HINT": "LATENCY"}), calib[0])
        print(f"[BENCH] Distilled FastDepth INT8 160x160 ({threads} thread{'s' if threads>1 else ''}): {ms:.2f} ms p50", flush=True)

    # Visual validation on 3 unseen val frames
    req = core.compile_model(q_m, "CPU", {"INFERENCE_NUM_THREADS": 2}).create_infer_request()
    idxs = np.linspace(0, len(va_ds) - 1, 3, dtype=int)
    rows = []
    for k in idxs:
        x_t, y_t = va_ds[int(k)]
        pred_inv = np.squeeze(req.infer([x_t.numpy()[None, ...]])[0])
        pred_z = 1.0 / np.clip(pred_inv, 1.0 / MAX_D, 1.0)
        gt_z = 1.0 / np.clip(np.squeeze(y_t.numpy()), 1.0 / MAX_D, 1.0)
        rgb_u8 = cv2.cvtColor((np.transpose(x_t.numpy(), (1, 2, 0)) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        p1 = cv2.resize(rgb_u8, (240, 200))
        p2 = cv2.resize(colorize_metric(gt_z), (240, 200))
        p3 = cv2.resize(colorize_metric(pred_z), (240, 200))
        for p, lbl in [(p1, f"Val #{int(k)} RGB"), (p2, "GT Sim Depth (aligned)"), (p3, "Distilled FastDepth INT8")]:
            cv2.rectangle(p, (0, 0), (240, 22), (18, 18, 18), -1)
            cv2.putText(p, lbl, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (240, 240, 240), 1, cv2.LINE_AA)
        rows.append(np.hstack([p1, p2, p3]))
    cv2.imwrite(str(OUT_PNG), np.vstack(rows))
    print(f"[SAVED] {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()
