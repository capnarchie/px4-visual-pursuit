# Week 7: Guidance v2 (6-State FSM + Proportional Navigation) & Evaluation

## 1. 6-State Guidance FSM (`pursuit_guidance`)

Published at 20 Hz on `/guidance/state` (`std_msgs/msg/String`):

```text
TAKEOFF ─(alt ≥ target-0.3m)─► SEARCH ◄─(coast timeout)─┐
   │                              │                      │
   └─(target visible)────────► ACQUIRE ──(N hits)──► TRACK ◄──(EKF stale / mode=ibvs)──┐
                                  ▲                   │ │                               │
                                  │                   │ └─(mode=pn & EKF ready)─────► PURSUE
                                  │                   ▼                                 │
                                  └─────(re-acquire)─ LOST ◄──(det timeout)────────────┘
```

| State | Behaviour | Exit Condition |
|---|---|---|
| `TAKEOFF` | Position hold `(0, 0, -4.0 m)` facing East (`1.5708 rad`) | `alt ≥ target_alt - 0.3 m` → `ACQUIRE` or `SEARCH` |
| `SEARCH` | Hover, rotate at `search_yaw_rate` (`0.35 rad/s`) | Detection received → `ACQUIRE` |
| `ACQUIRE` | Gentle visual yaw centering (`0.5 * kp_yaw`) | `acquire_hits=3` → `TRACK`; timeout → `SEARCH` |
| `TRACK` | IBVS pixel centering + box-area distance control | EKF fresh & `std ≤ 4.0 m` (`mode=pn`) → `PURSUE`; timeout → `LOST` |
| `PURSUE` | ENU Proportional Navigation + standoff closing + visual yaw | Timeout → `LOST`; EKF stale/uncertain or `mode=ibvs` → `TRACK` |
| `LOST` | Gentle coast (`≤ 1.0 m/s`) toward last EKF estimate | Re-detect → `TRACK`; `lost_timeout_s=2.5 s` → `SEARCH` |

## 2. Stabilizing Proportional Navigation on a Monocular Drone

Raw monocular PN oscillates and dives when fed unguarded ray-plane estimates. Four safeguards make it flight-safe:

- **Ground-contact ray projection** (`pursuit_localizer`): projecting bbox bottom-center (`cy + h/2`) onto `z = 0.05 m` cut initial range bias from `4–13 m` down to **`0.16–1.5 m`**.
- **Bounded PN + EKF velocity clamping**: EKF `(vx, vy)` clamped to `4.0 m/s` (`3.0 m/s` feedforward), `Vc ∈ [0.5, 4.0]`, `λ̇ ∈ [-1.0, 1.0]`, and yaw kept anchored to live visual pixel error so an EKF glitch never whips the drone away.
- **Range filter, deadband & asymmetric slew rate**: `filt_range = 0.25*R + 0.75*filt_range`, `standoff_deadband = 1.5 m` around `8.5 m`, smooth cruise accel (`1.8 m/s²`), and snappy braking/reverse (`3.0 m/s²`, stripping positive radial EKF feedforward when `v_close < 0`).
- **Altitude-floor & bottom-edge guards**: emergency reverse activates when `target_bottom_y > 380 px`; horizontal velocity zeros below `1.2 m` altitude.
- **Option A fixed-camera PN tuning (`4.5 m` alt)**: lowered `nav_gain: 3.5 → 2.0`, `max_lat_vel: 1.2 → 0.65 m/s`, scaled EKF feedforward to `0.5×`, and added ENU→NED yaw-rate lead (`-0.35 * lambda_dot`) so the camera stays centered through turns while clearing all `4.0 m` arena obstacles.

## 3. Final Benchmark Results

### PN vs IBVS (`docs/results/monte_carlo.csv`)

| Mode | Delay (ms) | Trials | Success Rate | Mean Active % | Mean EKF Err (m) | Avg Lost Events | Crashes |
|---|---|---|---|---|---|---|---|
| `pn` (tuned) | 0 | 3 | **100.0%** | **90.9%** | 3.90 | 1.00 | 0 |
| `ibvs` | 0 | 3 | **100.0%** | 87.9% | **3.37** | **0.67** | 0 |

*Takeaway:* Untuned PN (`nav_gain=3.5`, `max_lat_vel=1.2`, `1.0×` feedforward, `4.0 m` alt) rolled sideways and dropped lock (`60.0%` success, `62.1%` active, `6.80` lost/trial, `1` crash over 5 trials). Softening lateral aggression and adding yaw-rate lead flipped PN to **`100.0%` success / `90.9%` active / `0` crashes**.

### Artificial Latency Sweep (`docs/results/latency_sweep.csv`)

| Mode | Delay (ms) | Trials | Success Rate | Mean Active % | Mean EKF Err (m) | Avg Lost Events | Crashes |
|---|---|---|---|---|---|---|---|
| `pn` | 0 | 1 | 100.0% | 80.0% | 2.04 | 2.00 | 0 |
| `pn` | 50 | 1 | 100.0% | 60.0% | 2.12 | 2.00 | 0 |
| `pn` | 100 | 1 | 0.0% | 50.0% | 1.57 | 2.00 | 0 |
| `pn` | 200 | 1 | 100.0% | 60.0% | 0.61 | 3.00 | 0 |
| `ibvs` | 0 | 1 | 100.0% | 90.0% | 1.33 | 1.00 | 0 |
| `ibvs` | 50 | 1 | 100.0% | 100.0% | 1.14 | 1.00 | 0 |
| `ibvs` | 100 | 1 | 100.0% | 100.0% | 2.35 | 0.00 | 0 |
| `ibvs` | 200 | 1 | 100.0% | 100.0% | 1.59 | 1.00 | 0 |

*Takeaway:* Zero crashes even at `200 ms` delay. Under added latency, IBVS stays locked longer (`90–100%` active) because it acts directly in pixel space, whereas delayed ENU velocity feedforward causes PN to momentarily lose FOV during sharp reversals (`50–60%` active).

## 4. Artificial Latency Injection, Monte Carlo & Demo Video

`guidance_node` exposes `artificial_delay_ms` (launch arg `delay_ms:=...`), queuing `/tracker/target` and `/localizer/target_odom` in `std::deque` buffers until the simulated delay elapses.

```bash
# PN vs IBVS benchmark
python3 tools/monte_carlo.py --trials 3 --modes pn ibvs \
  --patterns figure8 circle evasive --speeds 1.5 1.8 --duration 40 \
  --out docs/results/monte_carlo.csv

# Artificial latency sweep (0 / 50 / 100 / 200 ms)
python3 tools/monte_carlo.py --trials 1 --modes pn ibvs --delays 0 50 100 200 \
  --patterns figure8 --speeds 1.5 --duration 38 \
  --out docs/results/latency_sweep.csv

# Render split-screen MP4 + README GIF from recorded MCAP rosbag
python3 tools/make_demo_video.py /tmp/bag_v1_demo docs/media/v1_demo.mp4 --gif docs/media/v1_demo.gif
```
