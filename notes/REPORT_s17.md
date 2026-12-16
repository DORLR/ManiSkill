# REPORT Section 17 — training in the dead-zone sim (Section 15 Cont, seed 0) — RUNNING

Status: relaunched 21:45 Toronto (2026-12-15) after amendments 17-P and 17-Q. The 20:46 launch was stopped during
pool collection (no pool written; log in `runs_piper_s17/logs_stopped_2046`). Script:
`dreamin/scripts/s17_pipeline.sh` (tmux `qingxin-s17`).

## 0. Setup (HANDOFF 17-L, 17-P, 17-Q)
- **Arm (17-P, per-joint refit).**
  - Coordinate descent over a per-joint scale s_j (θ_j = s_j × cell floor) and the delay, on the 58-row acceptance score.
    Each config replays the 8 probe runs once; 131 configs in 2 sweeps, 4 threads, under the 30 min budget.
    Result in `results_piper_s17/cd_perjoint.json`.
  - Best: s = [0.3, 0.6, 0.8, 0.8, 0.8, 0.8], delay 20 ms (41/58 single replay).
  - Sim ranges: θ_j ~ U[s_j ± 0.1] × floor (joint 1 0.2–0.4, joint 2 0.5–0.7, joints 3–6 0.7–0.9); delay U[10, 30] ms;
    reading = true joint.
  - **Acceptance with these ranges (8 runs × 4 episodes): 40/58.** First fit: 37/58; current sim: 32/58. It beats the
    first fit, so it is used. Full table: `results_piper_s17/acceptance_table_17P.md`.
  - **Rows still failing (18):** .
  - In short: the slow ramps, ramp lags and rest offsets, and all staircase reversals, still differ from the real arm.
    One dead zone and one delay per joint cannot reproduce the overshoot on tool_x and the stop-short on −tool_z at the
    same time.
- **Sensor noise (17-P), with the switch on, in the cell and in imagination (`core.sample_wrench_sensor`):**
  - σ_F ~ U[0.04, 0.34] N;
  - torque σ about tool x and y ~ U[0.012, 0.019] N·m (one draw for both axes);
  - torque σ about tool z ~ U[0.0016, 0.0021] N·m, drawn on its own;
  - offsets unchanged;
  - the WM loss-scale floor follows the new means (0.19 N; 0.0155 / 0.0155 / 0.00185 N·m).
  - A test, run with the switch on, checks that the cell and imagination draw the same law.
- **Goal-estimate error (17-Q), `PIPER_EPS17=1`:**
  - Lateral (e_y, e_z) ~ independent N(0, 1.5²) mm, redrawn beyond 5 mm, 4-quadrant balanced. About 13 % of draws
    are above 3 mm.
  - Used in pool, online episodes, imagination starts, dev selection and the main evaluation.
  - The old area-uniform 5 mm `test` suite also runs as a secondary "wide error" line, for the new policy and for the
    Section 15 r17 policy.
- **Switches.** All three are off by default and bit-identical when off (checked: cell replay, numpy and torch error
  sampler). They are exported only in the Section 17 script. Tests: 56 pass.
- **Algorithm.** Exactly Section 15 Cont: old reward, PPO 48, newest-round WM slice, no peak output. Seed 0, 24 rounds.
- **Pool.** The same collector, seed and press-16 settings as `data/piper_train_states_s13_press16.npz`, in the new
  sim and with the new error law.
  - The pool check compares against the old pool, which used the old sim and the 5 mm disk. Smaller goal errors should
    raise success.
  - Collapse = success, contact, tip-inside or any face_rel coverage bin below 50 % of the old pool → stop and report.

## 1. Scripted-controller check (new pool vs old pool)
(pending: `results_piper_s17/pool_check.json`)

## 2. The Section 15 r17 policy in the new sim (no retraining)
(pending: main = Gaussian goal error on 4 suites; secondary = old 5 mm `test`; old-sim reference: test 72.8 %,
test_inj 50.6 %, unseen_f 54.2 %, unseen_g 67.4 %)

## 3. Online rounds
(pending)

## 4. Dev selection and final evaluation in the new sim
(pending)
