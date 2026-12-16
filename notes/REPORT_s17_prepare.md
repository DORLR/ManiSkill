# REPORT Section 17 — sim arm dead zone + fitted delay (PREPARE ONLY)

Status: prepared on 2026-12-15, Toronto evening. Nothing has been launched. The pool re-collection, the
scripted-controller check and the pipeline wait for Qingxin's go and for the camera-error measurement.

## 0. Conclusion (plain)
- **Best fit.** Per-joint servo dead zone θ_j ~ U[0.7, 0.9] × the cell-file floor [2.62, 1.91, 1.84, 1.99, 2.49, 2.31]
  mrad (about 1.3–2.4 mrad), transport delay U[10, 30] ms, and the joint reading equal to the true joint.
- **Score.** It passes **37 of 58** acceptance rows. The current sim passes **32 of 58**.
- **What it fixes.** The 0.9 mm −tool_z step now moves (0.48 mm vs real 0.59 mm; the current sim gives a median of 0).
  The 18 mm/s −tool_z ramp lag also passes now. Single steps and turns pass in both.
- **What fails in both sims (plainly).**
  - Almost every ramp row: lag, "first motion after", and "rest short" on −tool_z, tool_x and the turns.
  - All three staircase reversals.
  - The fit also misses the tool_x staircase jump: 0.88 vs 0.40–0.73 mm.
  - The real arm is FASTER and OVERSHOOTS on tool_x ramps: lag 59–79 ms, first motion after 0.6–0.9 mm, rests
    0.08–0.21 mm PAST the target.
  - The real arm is SLOWER and STOPS SHORT on −tool_z ramps at 2–6 mm/s: rest 0.75–0.79 mm short.
  - One direction-independent dead zone plus one delay cannot do both. As instructed, I added no extra mechanism and
    report this instead.
- **Delay.** The fitted transport delay is 10–30 ms, not the 40–140 ms the HANDOFF expected.
  - The real first-motion times (85–145 ms on −tool_z, 40–88 ms on tool_x) are reproduced by the 50 ms interpolation,
    plus the time for the error to cross θ, plus the drive response, plus 0–10 ms tick quantisation of the replay.
  - The delay is the whole command → reading latency, because the sim has no readback latency.
  - It is fitted on a 10 ms grid and is provisional: tool_x ramps want a faster arm at any delay.
- **Open design question for Qingxin (not decided).**
  - The fit uses the joint reading = the true joint, which drops the 12-14 stick-slip reading model. That model
    imitated a hold-and-jump that the servo dead zone now produces.
  - With the stick-slip reading kept, the best config passes 37/58 in the single-replay grid, which ties the
    no-dead-zone cell.
  - `READING_STICK_S17` in `cell.py` switches this.
- **Contact.** The dead zone does not change pressing. At delay 30 ms, θ = 0.5 × floor and table depths 0.5 / 1 / 2 mm,
  |F| is 7.13 / 8.78 / 12.26 N with the dead zone vs 7.15 / 8.80 / 12.00 N without, with no ripple
  (`piper_sim/validation/press_dz.py`).

## 1. Correction of the first draft (review found it)
The first implementation latched the drive at q as soon as the error was below θ, so every move stopped about θ short
of the target. The HANDOFF says the joint "moves to its target once it exceeds θ_j". That version also made the
pressing force chatter (about 0.7 N peak-to-peak). Its draft table showed only 24 of the 36 rows its scoring covered,
and claimed 20/24. Both points are corrected here. The old results are kept in `results_piper_s17/v1_stopshort/`.

## 2. Implementation (default off; old sim bit-identical)
- **`piper_sim/cell.py`:**
  - `CellParams.dead_zone` (rad per joint; None = off). Joint j holds while |received target_j − q_j| < θ_j. Once
    the error reaches θ_j it moves to its target: it tracks the target until it is within 0.1·θ_j, then holds there.
    The 0.1 is an implementation tolerance for "arrived", not a fitted value.
  - `CellParams.reading_stick` (default True = old reading).
  - `PIPER_SIM17=1` (read at import, inherited by the spawned workers) makes `sample_params` draw the fitted ranges.
- **Check.** With the default, a probe replay over 1,500 ticks × 3 random parameter draws gives bit-identical
  readings, true joints and wrench compared with HEAD, so the running Section 16/18 jobs are unaffected.
- **`piper_sim/validation/probe_fit.py`.** Open-loop replay of the REAL joint-command stream from the recorded start
  joints.
  - The observable is FK of the joint readings at the real 30 Hz reading times. The real tool pose equals FK of the
    readings (0.000 mm on every row).
  - The same metric code runs on real and sim: the probe's `analyse` (copied) for steps, plus ramp and staircase
    metrics.
  - Modes: `grid`, `accept`, `table`. The table below is produced by `table`.
- **Tests.** `dreamin/tests/test_sim17_cell.py` covers: default draws unchanged; hold inside the zone; move to the
  target outside it; zero zone = off; the switch's draws. 52 tests pass.

## 3. Acceptance table (all 58 scored rows; `results_piper_s17/acceptance_table.md`)
- **Runs.** Each of the 8 probe runs × 4 episodes, with the parameters drawn per episode:
  - "accept_current" = the current sim: delay U[0, 40] ms, no dead zone, stick-slip reading;
  - "accept_fit" = the fit above.
- **Pass rule.** The sim median lies inside the real [min, max] ± 15 ms / 0.1 mm / 0.03 deg / 1 tread. With one real
  value (ramps, reversals) this is that value ± the tolerance. On wide real ranges (turn first motion 36–754 ms) it is
  weak.
- **Metric definitions.** Ramp lag is the median time shift at 30–70 % of the ramp height. These definitions differ
  from those behind the HANDOFF's quoted numbers, but real and sim are measured identically.

| row | real: median [min, max] | accept_current:accept: median [min, max] | pass | accept_fit:accept: median [min, max] | pass |
|---|---|---|---|---|---|
| 0.5 mm step: travel (mm) | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | yes | 0.00 [0.00, 0.00] | yes |
| 0.9 mm -tool_z: first motion (ms) | 116.22 [84.57, 145.19] | 109.44 [84.57, 128.10] | yes | 93.71 [73.50, 119.80] | yes |
| 0.9 mm -tool_z: moved share (of steps) | 1.00 [1.00, 1.00] | 0.00 [0.00, 1.00] | **NO** | 1.00 [0.00, 1.00] | yes |
| 0.9 mm -tool_z: travel (mm) | 0.59 [0.58, 0.64] | 0.00 [0.00, 0.77] | **NO** | 0.48 [0.00, 0.88] | yes |
| 0.9 mm -tool_z: sideways (mm) | 0.24 [0.21, 0.74] | 0.47 [0.06, 0.71] | yes | 0.52 [0.00, 0.74] | yes |
| 0.9 mm tool_x: first motion (ms) | 67.28 [40.38, 87.63] | 78.49 [53.66, 115.81] | yes | 78.49 [65.86, 104.29] | yes |
| 0.9 mm tool_x: travel (mm) | 0.94 [0.57, 0.97] | 0.68 [0.10, 0.79] | yes | 0.85 [0.79, 0.88] | yes |
| 0.27 deg turn tool_x: travel (deg) | 0.14 [0.01, 0.45] | 0.12 [0.00, 0.38] | yes | 0.17 [0.01, 0.26] | yes |
| 0.27 deg turn tool_x: first motion (ms) | 73.56 [36.02, 753.82] | 80.85 [39.31, 118.64] | yes | 77.00 [43.58, 141.51] | yes |
| 0.27 deg turn tool_x: t90 (ms) | 83.23 [36.02, 753.82] | 99.14 [54.71, 153.25] | yes | 109.92 [75.13, 157.22] | yes |
| 0.27 deg turn tool_y: travel (deg) | 0.13 [0.05, 0.27] | 0.13 [0.00, 0.35] | yes | 0.15 [0.05, 0.27] | yes |
| 0.27 deg turn tool_y: first motion (ms) | 78.03 [40.97, 117.99] | 70.18 [26.63, 112.65] | yes | 73.88 [44.96, 112.39] | yes |
| 0.27 deg turn tool_y: t90 (ms) | 98.00 [70.18, 308.12] | 98.00 [40.97, 170.02] | yes | 102.94 [64.37, 122.44] | yes |
| 0.27 deg turn tool_z: travel (deg) | 0.00 [0.00, 0.35] | 0.12 [0.00, 0.26] | yes | 0.10 [0.00, 0.26] | yes |
| ramp 18 mm/s -tool_z: lag (ms) | 113.54 [113.54, 113.54] | 129.56 [113.54, 146.50] | **NO** | 104.87 [95.96, 113.64] | yes |
| ramp 18 mm/s -tool_z: first motion after (mm) | 1.80 [1.80, 1.80] | 1.80 [1.80, 2.70] | yes | 1.80 [1.80, 1.80] | yes |
| ramp 18 mm/s -tool_z: rest short (mm) | 0.39 [0.39, 0.39] | 0.56 [0.43, 0.62] | **NO** | 0.04 [0.03, 0.05] | **NO** |
| ramp 6 mm/s -tool_z: lag (ms) | 243.68 [243.68, 243.68] | 260.89 [192.69, 310.61] | **NO** | 159.96 [142.80, 177.12] | **NO** |
| ramp 6 mm/s -tool_z: first motion after (mm) | 1.50 [1.50, 1.50] | 1.65 [1.50, 2.10] | **NO** | 1.20 [1.20, 1.50] | **NO** |
| ramp 6 mm/s -tool_z: rest short (mm) | 0.75 [0.75, 0.75] | 0.95 [0.67, 1.41] | **NO** | 0.39 [0.27, 0.40] | **NO** |
| ramp 2 mm/s -tool_z: lag (ms) | 441.31 [441.31, 441.31] | 509.06 [424.65, 726.22] | **NO** | 499.43 [459.22, 559.46] | **NO** |
| ramp 2 mm/s -tool_z: first motion after (mm) | 1.10 [1.10, 1.10] | 1.30 [1.10, 1.70] | **NO** | 1.30 [1.20, 1.40] | **NO** |
| ramp 2 mm/s -tool_z: rest short (mm) | 0.79 [0.79, 0.79] | 1.08 [0.99, 1.20] | **NO** | 0.62 [0.51, 0.79] | **NO** |
| stair 0.3 mm -tool_z: treads held per jump | 2.00 [1.00, 5.00] | 2.00 [1.00, 5.00] | yes | 2.50 [1.00, 4.00] | yes |
| stair 0.3 mm -tool_z: jump (mm) | 0.49 [0.38, 0.59] | 0.45 [0.30, 0.74] | yes | 0.60 [0.30, 0.92] | yes |
| stair 0.3 mm -tool_z: settled error (mm) | -0.90 [-1.20, -0.30] | -0.88 [-1.20, -0.30] | yes | -0.60 [-1.02, -0.30] | yes |
| stair 0.3 mm -tool_z: reversal back (mm) | 1.50 [1.50, 1.50] | 1.35 [1.20, 1.50] | **NO** | 0.90 [0.90, 1.20] | **NO** |
| ramp 18 mm/s tool_x: lag (ms) | 78.67 [78.67, 78.67] | 113.36 [95.93, 145.90] | **NO** | 95.93 [95.93, 112.09] | **NO** |
| ramp 18 mm/s tool_x: first motion after (mm) | 0.90 [0.90, 0.90] | 1.80 [1.80, 2.70] | **NO** | 1.80 [1.80, 1.80] | **NO** |
| ramp 18 mm/s tool_x: rest short (mm) | -0.21 [-0.21, -0.21] | 0.47 [0.29, 0.79] | **NO** | 0.05 [0.04, 0.08] | **NO** |
| ramp 6 mm/s tool_x: lag (ms) | 58.96 [58.96, 58.96] | 166.85 [93.33, 191.55] | **NO** | 108.42 [108.42, 108.42] | **NO** |
| ramp 6 mm/s tool_x: first motion after (mm) | 0.60 [0.60, 0.60] | 1.20 [0.90, 1.20] | **NO** | 1.05 [0.90, 1.20] | **NO** |
| ramp 6 mm/s tool_x: rest short (mm) | -0.08 [-0.08, -0.08] | 0.47 [0.15, 0.85] | **NO** | 0.06 [0.04, 0.07] | **NO** |
| stair 0.3 mm tool_x: treads held per jump | 1.50 [1.00, 3.00] | 1.00 [1.00, 3.00] | yes | 2.00 [2.00, 2.00] | yes |
| stair 0.3 mm tool_x: jump (mm) | 0.65 [0.40, 0.73] | 0.50 [0.13, 0.59] | yes | 0.88 [0.45, 0.92] | **NO** |
| stair 0.3 mm tool_x: settled error (mm) | -0.62 [-1.24, 0.23] | -0.43 [-1.00, -0.09] | yes | -0.13 [-0.52, 0.26] | yes |
| stair 0.3 mm tool_x: reversal back (mm) | 0.60 [0.60, 0.60] | 0.60 [0.60, 0.90] | yes | 0.60 [0.60, 0.60] | yes |
| ramp 5.392 deg/s turn tool_x: lag (ms) | 65.75 [65.75, 65.75] | 125.60 [117.39, 133.80] | **NO** | 100.40 [100.40, 115.40] | **NO** |
| ramp 5.392 deg/s turn tool_x: first motion after (deg) | 0.54 [0.54, 0.54] | 0.54 [0.54, 0.54] | yes | 0.54 [0.54, 0.54] | yes |
| ramp 5.392 deg/s turn tool_x: rest short (deg) | -0.20 [-0.20, -0.20] | 0.09 [0.08, 0.17] | **NO** | 0.01 [0.01, 0.01] | **NO** |
| stair 0.1 deg turn tool_x: treads held per jump | 1.00 [1.00, 1.00] | 1.00 [1.00, 2.00] | yes | 1.00 [1.00, 2.00] | yes |
| stair 0.1 deg turn tool_x: jump (deg) | 0.10 [0.07, 0.22] | 0.11 [0.08, 0.21] | yes | 0.11 [0.09, 0.18] | yes |
| stair 0.1 deg turn tool_x: settled error (deg) | 0.12 [-0.02, 0.17] | -0.05 [-0.19, 0.04] | **NO** | -0.03 [-0.09, -0.00] | yes |
| stair 0.1 deg turn tool_x: reversal back (deg) | 0.20 [0.20, 0.20] | 0.15 [0.10, 0.20] | **NO** | 0.15 [0.10, 0.20] | **NO** |
| ramp 5.392 deg/s turn tool_y: lag (ms) | 104.02 [104.02, 104.02] | 95.82 [87.64, 104.02] | yes | 104.01 [87.52, 104.02] | yes |
| ramp 5.392 deg/s turn tool_y: first motion after (deg) | 0.54 [0.54, 0.54] | 0.54 [0.54, 0.54] | yes | 0.54 [0.54, 0.54] | yes |
| ramp 5.392 deg/s turn tool_y: rest short (deg) | 0.07 [0.07, 0.07] | 0.02 [-0.03, 0.06] | **NO** | 0.00 [-0.00, 0.02] | **NO** |
| stair 0.1 deg turn tool_y: treads held per jump | 1.00 [1.00, 2.00] | 1.00 [1.00, 2.00] | yes | 1.00 [1.00, 2.00] | yes |
| stair 0.1 deg turn tool_y: jump (deg) | 0.11 [0.06, 0.14] | 0.13 [0.08, 0.14] | yes | 0.14 [0.06, 0.15] | yes |
| stair 0.1 deg turn tool_y: settled error (deg) | -0.02 [-0.07, 0.00] | -0.03 [-0.11, 0.03] | yes | 0.00 [-0.01, 0.05] | yes |
| stair 0.1 deg turn tool_y: reversal back (deg) | 0.10 [0.10, 0.10] | 0.10 [0.10, 0.10] | yes | 0.10 [0.10, 0.10] | yes |
| ramp 5.392 deg/s turn tool_z: lag (ms) | 94.78 [94.78, 94.78] | 111.98 [94.78, 128.62] | **NO** | 95.22 [95.22, 95.22] | yes |
| ramp 5.392 deg/s turn tool_z: first motion after (deg) | 0.81 [0.81, 0.81] | 0.54 [0.27, 0.54] | **NO** | 0.54 [0.54, 0.54] | **NO** |
| ramp 5.392 deg/s turn tool_z: rest short (deg) | -0.03 [-0.03, -0.03] | 0.03 [0.02, 0.06] | **NO** | 0.01 [0.01, 0.02] | **NO** |
| stair 0.1 deg turn tool_z: treads held per jump | 1.00 [1.00, 4.00] | 1.00 [1.00, 2.00] | yes | 1.00 [1.00, 2.00] | yes |
| stair 0.1 deg turn tool_z: jump (deg) | 0.11 [0.11, 0.35] | 0.12 [0.11, 0.12] | yes | 0.10 [0.10, 0.20] | yes |
| stair 0.1 deg turn tool_z: settled error (deg) | -0.04 [-0.30, 0.03] | -0.03 [-0.14, 0.04] | yes | -0.01 [-0.13, -0.01] | yes |
| stair 0.1 deg turn tool_z: reversal back (deg) | 0.20 [0.20, 0.20] | 0.15 [0.10, 0.20] | **NO** | 0.20 [0.10, 0.20] | yes |

Rows passed: accept_current:accept 32 / 58, accept_fit:accept 37 / 58

## 4. Fit grid (one replay per config; `results_piper_s17/grid2_*.json`)
| variant | best | rows passed (of 58) |
|---|---|---|
| reading = true joint, θ = c × floor | c 0.8, delay 20 ms | 38 |
| reading = true joint | c 0.8, delay 30 ms | 37 |
| stick-slip reading | c 0.3–0.4, delay 10 ms | 37 |
| stick-slip reading, no dead zone (≈ current cell) | delay 20 ms | 37 |

## 5. Not done (waits for Qingxin's go)
- Re-collect the pool with the Section 17 cell. Note: with the switch on, later draws in `sample_episode_spec` shift.
- Check the scripted pool controller (success and coverage vs the old pool).
- The long pipeline. Per 16-L it also waits for the camera-error measurement.
