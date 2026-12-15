# Validation gate (Handoff Section 4 step 2): PiPER sim vs Ramy's 2026-12-13 records

Date 2026-12-14 (Toronto). Code: `piper_sim/cell.py` (model), `piper_sim/validation/{replay,metrics,run_gate,sweep,per_step}.py`.
Raw outputs: `notes/gate_delay0.010.json`, `notes/gate_delay0.085.json`.

## Method
The sim is driven **open-loop by the recorded 20 Hz joint-command stream** of every recorded move, starting from the
recorded joint readings (presses: a rigid table placed where the real fingertips touched). The **same analysis code**
(re-implementation of the laptop scripts `rev_data/{split,lag2,stick}.py`, FK from the same URDF) then runs on the
real trace and on the sim trace.

## Model (engineering choices, Handoff 1.1 "your engineering choice, validated by replicas")
| Element | Realisation | Why |
|---|---|---|
| Command path | BRAID `Arm.send`: each 20 Hz joint target is linearly interpolated from the previous target over 50 ms, sent at 100 Hz | `arm.py:252-268` |
| Transport delay | the servo receives the sent stream `delay` later (exact interpolation of the piecewise-linear stream; physics 100 Hz) | |
| Servo | PhysX joint drive to the received target, stiffness (6000,6000,6000,1600,1600,800) N m/rad → visible tool stiffness ≈ 15-37 N/mm | records: reading-vs-target lead grows only 0.05-0.17 mm/N and is ≈0 at rest under 10 N |
| "Stick-slip" | on the **reported reading**: a joint reading holds until the joint is θ (~1.3 mrad) away, then jumps J (per-joint medians 1.52/1.33/1.47/1.88/1.83/2.00 mrad ± 0.15) | presses: force follows the sent target (R² 0.84) better than the reading (0.60), and **falls from 8.5 to 3.7 N while the reading stays frozen** when the target backs off 0.3 mm — impossible if the joint itself were stuck |
| Compliance behind the encoders | tool body on a 6-DoF spring chain under gripper_base; axial k_b, lateral k_b (U[3,6] N/mm), rotation log-U[20,200] N m/rad (no data: wide) | presses: readings advance 1.5-2.3 mm into the rigid table at 8-11 N |
| Gravity | off on all bodies (firmware holds the arm; constant payload sag removed by the teach calibration) | |
| Force | contact impulse/dt on tool-side bodies from the environment, last physics step, + N(0, σ) per axis, σ ~ U[0.1,0.4] N | Bota 200 Hz |

## Results (nominal sim: delay 10 ms, θ 1.3 mrad, k_b 5.0 N/mm; and with the Handoff's delay midpoint 85 ms)

| Quantity | Real | Sim, delay 10 ms | Sim, delay 85 ms |
|---|---|---|---|
| (a) press: force vs sent-target travel past touch, pooled R² / k | **0.84 / 3.95 N/mm** | 0.86 / 4.30 | 0.67 / 3.30 |
| (a) force vs reading (FK) travel, R² / k | 0.60 / 3.72 | 0.58 / 3.81 | 0.71 / 3.50 |
| (a) force vs visible lead (reading − target), R² | 0.11 | 0.14 | 0.00 |
| (a) median peak force over 8 presses | 8.63 N | 8.63 N | 8.81 N |
| (b) free-air lag joint command → reading, horizontal moves (median of 6) | **~100 ms** (95-105) | 120 ms | **190-200 ms** |
| (b) diagonal horizontal moves | 115-125 ms | 125 ms | 200-205 ms |
| (b) vertical moves | 30-35 ms | 75 ms | 150-155 ms |
| (b) reading still fraction j1..j6 | .42 .67 .42 .52 .84 .49 | .56 .70 .53 .63 .86 .57 | same |
| (b) jump size j1..j6 (mrad) | 1.52 1.33 1.47 1.88 1.83 2.00 | 1.51 1.33 1.47 1.88 1.84 1.99 | same |
| (b) error before a jump (mrad) | 1.54-1.63 | 1.46-1.81 | 2.16-3.81 |
| (c) rest error target vs reading (n=32 holds): median / p90 / max | 0.51 / 0.73 / 1.20 mm | 0.50 / 0.67 / 0.83 mm | 0.39 / 0.70 / 0.81 |

Grid over delay {0,10,20,40} ms × θ {1.2,1.4,1.6} × k_b (`piper_sim/validation/sweep.py`): horizontal lag 112-135 ms needs
delay 0-20 ms; every delay ≥ 40 ms gives ≥ 155 ms.

**Far off: the transport delay range.** With the Handoff's U[45,125] ms the sim lags 150-250 ms in free air vs the real
95-125 ms. Reason: the 1.5 mrad reading deadband by itself adds ~50 ms of apparent lag at 6 mm/s (and the 50 ms interpolation
another ~50 ms), so the measured 94-124 ms leaves only ~0-20 ms for a transport delay. **Proposal: U[0, 40] ms.**
Vertical lag does matter: the insertion axis is 45° below horizontal, so the approach and seating motion has a vertical
component. Free-air lag along the relevant directions:

| move | real | sim, transport delay 0 ms → 40 ms |
|---|---|---|
| x-z diagonal (the insertion-axis direction) | 65-70 ms | 80-85 ms (0 ms) → 120-125 ms (40 ms) |
| pure vertical | 30-35 ms | 65-105 ms |

No sim setting reproduces the fast real vertical response. Qingxin decided 2026-12-15 to keep the transport delay at
U[0,40] ms and to record the sim as slower than the real arm along the insertion axis (conservative: the policy is trained
and evaluated on a laggier arm than the real one).

**Mapping of the episode stiffness k.** The Handoff's k (U[3,6] N/mm) is "force per sent-target travel past touch" =
the series of the hidden spring k_b and the visible servo stiffness k_s along the insertion axis at the episode's pose.
The sim sets k_b = 1/(1/k − 1/k_s) per episode (k_s from J K⁻¹ Jᵀ), so F̂ = k·(...) uses the same k.

## (d) Per-step actual motion when every step commands the 0.9 mm limit (layout below, free space, 8 random episodes each)
| delay range | u_cap | axial, true tool: median (p10-p90) | axial, from readings | lateral, true |
|---|---|---|---|---|
| U[45,125] ms | none | 0.90 | 0.81 (0.72-1.25) | 0.90 |
| U[45,125] ms | 2.0 mm | 0.63 (0.42-0.82) | 0.68 | 0.53 |
| U[45,125] ms | 1.25 mm | 0.35 (0.10-0.46) | 0.42 (28 % zero steps) | 0.36 |
| U[0,20] ms | 2.0 mm | 0.90 | 0.83 | 0.90 |
| U[0,20] ms | 1.25 mm | 0.66 (0.51-0.81) | 0.74 | 0.60 |
| U[0,40] ms (chosen) | none | 0.90 | 0.82 (0.72-1.25) | 0.90 |
| U[0,40] ms (chosen) | 2.0 mm | 0.90 (0.84-0.90) | 0.83 | 0.90 |
| U[0,40] ms (chosen) | 1.25 mm | 0.57 (0.42-0.79) | 0.48 (1 % zero steps) | 0.63 |

(U[0,40] rows: `python -m piper_sim.validation.per_step`, re-run 2026-12-14 after adding `DELAY_RANGE`; the U[45,125] and
U[0,20] rows reproduce unchanged in the same run.)
240 steps: the farthest start (21 mm tip gap) needs ≤ 35-60 steps to reach the face even at 0.35 mm/step, leaving
≥ 180 steps for search and seating (v2: 11-31 median search steps, ~18 to seat) → 240 suffices.

## Layout (Handoff 1.2: report it)
Horizontal insertion (as v2) is not usable: with the Bota cable limit j5 ≥ −0.41 rad and the 0.28 m wrist-to-plug stack the
best horizontal layout keeps ≤ 5° joint margin. Straight-down insertion: j5 runs into its upper limit (1.20 rad).
Chosen: insertion axis **45° below horizontal**, facing +x, goal (hole-region centre, pin roots at the face) at
**(0.48, 0.00, 0.12) m** in the robot root frame; every corner pose (hole offset ±22 mm, start 38.5 mm back, ±3.4° about each
axis) solves by bounded IK with **≥ 29.9° joint margin**; nominal q = (0.02, 1.61, −1.05, 0, 0.30, 0) rad. Gravity is off,
so the tilt has no physical effect; the policy acts in g.

## Grasp (nominal, Handoff 1.2: report it)
Plug x (insertion) = gripper_base z (approach), plug y = gripper_base y (jaw closing direction), pin roots 0.140 m along
gripper_base z (closed fingertips at 0.136 → housing front 4 mm ahead of the fingertips). Jitter as v2: pitch ±2° (about
plug y), position ±1 mm (along plug x).

## Implications to note (no decision needed yet)
* The policy's contact signal (lead u = command − reading) is weakly related to force on this arm, in reality (R² 0.11) and in
  the sim (0.14): most compliance sits behind the encoders and the readings keep following the target. So the force cannot be
  bounded by k·u_cap; only the contact rules (retreat at 3 N) and the 14.7 N stop bound it. The rules' executed overrides are
  visible to the policy through the command change da.
* F̂ = k·u_ax·1[d ≥ 0] (rule 4) ignores the reading's penetration past the face; at the 1-3 N rule thresholds the lag still
  dominates, so agreement may be fair. Will be measured in the smoke run as the Handoff asks.
