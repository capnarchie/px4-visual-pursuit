# Ultra-Budget 5" RK3588S Zero-RGBD Autonomy BOM (~€265–€310 all-in)

Optimized for **lowest cost** using a **used 5" freestyle quad** + your existing **65W USB-C PD laptop charger**. Runs the **AEGIS Mono-Camera + MTF-01** stack (`baylands_mono_bom.launch.py`) with no 3D RGB-D camera.

## Bill of Materials (All-In incl. Battery & Charger Adapter)

| Part | Recommended Model (Buy Used Where Possible) | Est. Weight | Price (EUR) | Role |
|---|---|---:|---:|---|
| Complete 5" Quad (Used) | Any 5" freestyle quad w/ 2207/2306 motors, 4-in-1 ESC & FC | ~360 g | €80–110 | Frame + motors + props + ESC + FC bundled |
| Companion Computer | Radxa Rock 5C Lite / Orange Pi 5 (RK3588S, 6 TOPS) | 40 g | €50–70 | FastDepth INT8 + YOLO26n / NanoTrack v2 + SAT-NCC VPS |
| 5V Companion BEC | Matek/Pololu 5V 3–5A step-down BEC | 5 g | €8 | Clean power rail for RK3588S (avoids FC 5V brownout) |
| Forward RGB Camera | IMX219 MIPI-CSI (120° FOV, 15 cm ribbon) | 3 g | €12 | Monocular AI depth + YOLO26n / NanoTrack terminal lock |
| Downward RGB Camera | Lightweight USB UVC module (120° FOV, nadir mount) | 5 g | €12 | Closed-loop `SAT-NCC` map-matching VPS (single-CSI safe) |
| Optical Flow + ToF | MicoAir MTF-01 (UART, 0.1–12 m ToF) | 5 g | €22 | Metric AGL scale anchor + GPS-denied velocity |
| Radio Controller + RX | Used RadioMaster Pocket ELRS 2.4 GHz + RP1 RX | 2 g (RX) | €45–55 | Mandatory hardware kill-switch & manual override |
| LiPo Battery | 1× 4S 1300–1500 mAh (new recommended) | ~160 g | €20–25 | Matches typical used 5" 4S build |
| Charger Adapter | ISDT PD60 / ToolkitRC M4 Pocket (USB-C PD) | ground | €15–20 | Powered by your **existing 65W USB-C laptop charger** |
| **Total (ready to fly)** | | **~580 g AUW** | **~€264–€334** | **Plenty of thrust on 5" 4S (~3:1+ TWR)** |

> **Used-buying tip:** Check what FC is inside the used 5" quad:
> - **F7 / H7 FC** → run **native PX4** (matches our SITL topics directly).
> - **F405 FC** (most common on cheap used 5") → run **ArduPilot** (`AP_OpticalFlow` + MAVLink2 to RK3588S).

## Wiring Map
```text
[IMX219 Forward]   ---MIPI-CSI0---> [RK3588S SBC] <---USB UVC--- [Nadir RGB Cam]
[5V 3-5A BEC]      ---5V GPIO-----> [RK3588S SBC]
[Quad FC (F7/F4)]  <---UART1 921k-> [RK3588S SBC] (MAVLink / uXRCE-DDS)
[MicoAir MTF-01]   ---UART2 115k--> [Quad FC]     (OPTICAL_FLOW + DISTANCE_SENSOR)
[ELRS RP1 RX]      ---UART3 CRSF--> [Quad FC]     (Hardware RC kill-switch)
```

## RK3588S NPU Conversion (ONNX → INT8 RKNN)
```python
from rknn.api import RKNN

def export_rknn(onnx_path, out_path, size):
    rknn = RKNN()
    rknn.config(mean_values=[[123.675, 116.28, 103.53]], std_values=[[58.395, 57.12, 57.375]], target_platform='rk3588')
    rknn.load_onnx(model=onnx_path, input_size_list=[[1, 3, size, size]])
    rknn.build(do_quantization=True, dataset='calib_list.txt')
    rknn.export_rknn(out_path)

export_rknn('models/fastdepth_baylands.onnx', 'models/fastdepth_baylands_int8.rknn', 224)
export_rknn('models/nanotrack_backbone_sim.onnx', 'models/nanotrack_backbone_int8.rknn', 255)
```
