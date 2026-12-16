# REPORT Section 17 — training in the dead-zone sim (Section 15 Cont, seed 0) — RUNNING

Status: relaunched 21:08 Toronto (2026-12-15) per 17-R. Earlier launches stopped during pool collection, with no pool
written: 20:46 (before 17-P), log in `runs_piper_s17/logs_stopped_2046`; 21:04 (with the 17-Q error law, withdrawn), log
in `runs_piper_s17/logs_stopped_2104_eps17`. Script: `dreamin/scripts/s17_pipeline.sh` (tmux `qingxin-s17`).

## 0. Setup (HANDOFF 17-L, 17-P, 17-R)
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
- **Goal-estimate error (17-R): the original area-uniform 5 mm disc** in pool, online, imagination, dev selection and
  the main evaluation.
  - 17-Q (Gaussian 1.5 mm per axis, capped at 5 mm, from the wrist-camera marker scatter) is withdrawn. That
    measurement checks the calibration chain; it is not the accuracy of the port estimate.
  - The switch `PIPER_EPS17` stays in the code, default off. It is used in ONE secondary final-evaluation line (`test`
    suite), labelled "calibration-chain error only (lower bound, not a pose-estimate accuracy)". It is never the
    headline.
  - A real goal-estimate error (port estimate vs encoder pose of the seated plug) is still missing.
- **Switches.** All three are off by default and bit-identical when off (checked: cell replay, numpy and torch error
  sampler). They are exported only in the Section 17 script. Tests: 56 pass.
- **Algorithm.** Exactly Section 15 Cont: old reward, PPO 48, newest-round WM slice, no peak output. Seed 0, 24 rounds.
- **Pool.** The same collector, seed and press-16 settings as `data/piper_train_states_s13_press16.npz`, in the new
  sim and with the new error law.
  - The pool check compares against the old pool, which used the old sim; the goal-error law (5 mm disc) is the same.
  - Collapse = success, contact, tip-inside or any face_rel coverage bin below 50 % of the old pool → stop and report.

## 1. Scripted-controller check (new pool vs old pool)
**Passed, no collapse.**
- Pool: `data/piper_train_states_s17_press16.npz`, collected 21:08–21:15 (405 s, 10 workers).
- Same collector, seed and press-16 settings as the old pool. The collector ran with `PIPER_SIM17=1` (checked in the
  process environment). Goal error: the 5 mm disc (pool meta `eps_sampler`).
- Check: `results_piper_s17/pool_check.json`. Old = `piper_train_states_s13_press16` (old sim); new = dead-zone sim.

| quantity | old pool | new pool | new / old |
|---|---|---|---|
| success trajectories | 227 | 248 | 1.09 |
| of which by hole entry | 208 | 224 | 1.08 |
| force-stop trajectories | 479 | 453 | 0.95 |
| contact rows | 29,444 | 31,621 | 1.07 |
| rows with tip inside the hole | 7,133 | 7,548 | 1.06 |
| IK failures | 35 | 26 | — |
| face_rel < −10 mm (rows) | 17,673 | 17,754 | 1.00 |
| face_rel −10 to −2 mm | 67,964 | 64,811 | 0.95 |
| face_rel −2 to 0 mm | 31,626 | 33,289 | 1.05 |
| face_rel ≥ 0 mm | 36,337 | 37,746 | 1.04 |

The scripted controller does about as well in the new sim (slightly more successes and fewer force stops), and the
coverage over approach depth is unchanged. The new arm model does not break the scripted insertion.

## 2. The Section 15 r17 policy in the new sim (no retraining)
- Section 15 Cont s0 r17, unchanged, evaluated in the dead-zone sim. Goal error: the 5 mm disc. Same eval seed and
  suites as REPORT_s15.
- File: `results_piper_s17/s15_r17_newsim_eval.json` (21:15–21:21, 375 s). `straight_push` stays at 0–4 %.

| sim | test | test_inj | unseen_f | unseen_g |
|---|---|---|---|---|
| old sim (REPORT_s15) | 72.8 % [65.9, 78.8] | 50.6 % [43.3, 57.8] | 54.2 % [42.7, 65.2] | 67.4 % [61.7, 72.7] |
| **dead-zone sim (17-P)** | **67.8 %** [60.6, 74.2] | **48.3 %** [41.1, 55.6] | **44.4 %** [33.5, 55.9] | **64.5 %** [58.7, 69.9] |
| new sim: force stop / time-out | 25.6 / 6.7 % | 36.7 / 14.4 % | 30.6 / 25.0 % | 21.7 / 13.8 % |

Episodes per suite: 180, 180, 72, 276. Brackets: 95 % Wilson intervals.

- The policy loses 2–10 points without retraining. The intervals overlap on every suite.
- The biggest drop is on unseen_f (−9.8 points, n = 72). Its time-outs reach 25 %, which suggests the policy moves the
  arm too little against the dead zone.
- The new sim is harder but does not break the old policy. Section 3 shows whether training in it recovers the loss.

## 3. Runs (17-S, 17-T, 17-U, 17-V)
All three runs use the measured-parameter sim (`PIPER_SIM17=1`; 5 mm disc goal error), the Section 15 Cont algorithm,
seed 0, 40 online rounds and the shared pool. Each changes ONE thing:

| run | change | dir | tmux | workers | started |
|---|---|---|---|---|---|
| baseline | none | `runs_piper_s17/cont_mse_s0` | `qingxin-s17s0` (train), `qingxin-s17base` (dev / eval) | 10 | 21:23 |
| A stopmargin_s0 | `--stop-margin` | `runs_piper_s17/stopmargin_s0` | `qingxin-s17A` | 5 | 21:40 |
| B forcepen_s0 | `--force-pen` | `runs_piper_s17/forcepen_s0` | `qingxin-s17B` | 5 | 21:40 |

- **Seed 1 (17-S)** is postponed (17-T). Its waiter was stopped before it started anything.
- **Workers.** A and B run on 5 workers each, to stay inside the 32-thread cap: baseline 10 + Section 19 10 + 5 + 5.
  The online episodes of a round do not depend on the worker count; only the speed does.
- **A, stop margin.**
  - The imagined stop limits are lowered: 14.7 N − m_r for force and 1.91 N·m − mt_r for torque.
  - m_r is the mean of |F_true| − |F_hat| over the sim force-stop steps of round r − 1, using the WM ensemble mean
    before the WM update. It is clipped to [0, 4] N.
  - mt_r is the same quantity on torque-stop steps. It is clipped to [0, 0.52] N·m, which is my choice: the same share
    of the limit as 4 N of 14.7 N.
  - A round with no stop step keeps the previous margin.
  - m_0 comes from the offline pool's stop steps after the offline WM fit. Smoke values: force 0.71 N (453 stop
    steps); torque 0.52 N·m, at the clip, from the pool's single torque-stop step (residual 2.25 N·m). The torque
    margin rests on almost no data. The per-round log shows whether sim torque stops ever update it.
  - The sim and every evaluation keep 14.7 N and 1.91 N·m.
- **B, force penalty.**
  - Each imagined step's reward gets −max(0, |F_hat| − 10 N) / 4.7 N on the noise-free WM force, on top of −w_f |F_hat|.
  - Like the −w_f |F| term, it is part of r_t before the absorbing-end scaling. On the last step of an episode it is
    therefore multiplied by 1/(1 − γ) = 100: a stop at 14.7 N pays about −100 more, and a success ending at 12.35 N
    loses about 50.
  - The imagined stop rule is unchanged.
- **Checks before launch.**
  - Both switches are off by default and identical to before when off (reviewed).
  - 59 tests pass, including new ones for the margin, the ramp, the clipping and the pool stop steps.
  - Independent review: no defect. Its minor notes were applied: a guard against `--stop-margin` with the peak output,
    and file handling in the budget script.
  - Smoke: 2 rounds plus 1 resumed round for each variant in the new sim.
- **Budgets (17-U).** For each run: N_r = cumulative real online steps (completed episodes × mean steps), logged per
  round. The dev sweep covers all 40 rounds. A best checkpoint is picked at each of three budgets
  (`dreamin/scripts/s17_budgets.py`):
  1. 18 rounds;
  2. N_r ≤ 414,720 real steps (**headline**);
  3. 40 rounds.

  The picked checkpoints are evaluated on the four suites. The one 17-R calibration-chain line runs on `test` for the
  headline checkpoint only.
- **Logged per round.** Success, force stop, time-out, imagined stop rate, the margin used (A), and the largest force
  of the episode in successes (quartiles, p90, share below 10 N). The baseline was started before that last log
  existed. For it, the largest-force spread in successes comes from the dev-sweep episodes, which exist for all three
  runs.
- **Results:** `results_piper_s17/{baseline,stopmargin_s0,forcepen_s0}/`.

## 4. Online rounds
(pending; per round: N_r, success, force stop, time-out, imagined stop rate, margin, largest force in successes)

## 5. Dev selection at three budgets and final evaluation in the measured-parameter sim
(pending)
