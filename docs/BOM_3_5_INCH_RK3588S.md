# 3.5-Inch RK3588S Zero-RGBD Autonomy BOM (~€335)

Hardware-matched build for the **AEGIS v11.0 Mono-Camera + MTF-01** stack (`baylands_mono_bom.launch.py`). No 3D RGB-D camera required.

## Bill of Materials

| Part | Recommended Model | Weight | Price (EUR) | Role |
|---|---|---:|---:|---|
| Frame + Motors + Props | DarwinFPV BabyApe II 3.5" (BNF/PNP) | 125 g | €110 | 4S 3.5" airframe (~650 g max thrust/motor) |
| Flight Controller + ESC | SpeedyBee F405 Mini stack (35A) | 14 g | €45 | Inner attitude/rate loop (MAVLink UART) |
| Companion Computer | Orange Pi CM5 / Radxa Rock 5C Lite (RK3588S, 6 TOPS) | 40 g | €70 | Distilled FastDepth INT8 (`378 KB`, `5.2 ms` live!) + YOLO11n + SAT-NCC VPS |
| Forward RGB Camera | IMX219 MIPI-CSI (wide 120° FOV, 15 cm ribbon) | 3 g | €12 | Monocular AI depth + YOLO terminal lock |
| Downward RGB Camera | IMX219 MIPI-CSI (wide 120° FOV, nadir mount) | 3 g | €12 | Closed-loop `SAT-NCC` map-matching VPS |
| Optical Flow + ToF | MicoAir MTF-01 (UART, 0.1–12 m ToF) | 5 g | €22 | Metric AGL scale anchor + GPS-denied velocity |
| Radio Controller + RX | RadioMaster Pocket ELRS 2.4 GHz + RP1 RX | — (ground) | €65 | Mandatory hardware kill-switch & manual override |
| **Total (excl. LiPo/charger)** | | **~190 g dry** | **~€336** | **~275 g AUW w/ 4S 850 mAh (~2.3:1+ TWR)** |

*(Add ~€35 for 1× 4S 850 mAh LiPo + ISDT PD60 USB-C charger.)*

## Wiring Map
```text
[IMX219 Forward]  ---MIPI-CSI0---> [RK3588S SBC] <---MIPI-CSI1--- [IMX219 Nadir]
[SpeedyBee F405]  <---UART1 921k--> [RK3588S SBC]  (MAVLink offboard / Odometry)
[MicoAir MTF-01]  ---UART2 115k---> [SpeedyBee F405] (OPTICAL_FLOW + DISTANCE_SENSOR)
[ELRS RP1 RX]     ---UART3 CRSF---> [SpeedyBee F405] (Hardware RC kill-switch)
```

## Firmware Note (PX4 vs ArduPilot)
- **SpeedyBee F405 Mini** has 1 MB flash → run **ArduPilot** (`AP_OpticalFlow`, `MAVLink2` to companion).
- If you want **native PX4** on real hardware without changing MAVLink/uXRCE code, swap the FC for an **F7/H7** board (+~€20, e.g. Kakute H7 Mini).

## RK3588S NPU Conversion (ONNX → INT8 RKNN)
```python
from rknn.api import RKNN
rknn = RKNN()
rknn.config(mean_values=[[123.675, 116.28, 103.53]], std_values=[[58.395, 57.12, 57.375]], target_platform='rk3588')
rknn.load_onnx(model='models/depth_anything_v2_small.onnx', input_size_list=[[1, 3, 224, 224]])
rknn.build(do_quantization=True, dataset='calib_list.txt')
rknn.export_rknn('models/depth_anything_v2_small_int8.rknn')
```
