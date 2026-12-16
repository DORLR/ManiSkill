# REPORT Section 17 — training in the dead-zone sim (Section 15 Cont, seed 0) — RUNNING

<!-- MORNING-TABLE-START -->
## Morning table (HANDOFF 17-Z): acceptance bars, measured-parameter sim, locked suites

| run (budget, ckpt) | real online steps | test % | unseen_f % | unseen_g % | test_inj % | force stop % (test / unseen_f / unseen_g) | time-out % (test / unseen_f / unseen_g) | bar 1 (<3 %) | bar 2 (>70 % both unseen) |
|---|---|---|---|---|---|---|---|---|---|
| baseline (N_r <= 414,720 (headline); r24) | 190,167 | 89.4 | 86.1 | 88.8 | 76.1 | 8.9 / 12.5 / 7.6 | 1.7 / 1.4 / 3.6 | FAIL | PASS |
| baseline (18 rounds; r17) | 142,185 | 66.7 | 62.5 | 69.9 | 53.3 | 32.8 / 36.1 / 25.7 | 0.6 / 1.4 / 4.3 | FAIL | FAIL |
| baseline (40 rounds; r24) | 190,167 | 89.4 | 86.1 | 88.8 | 76.1 | 8.9 / 12.5 / 7.6 | 1.7 / 1.4 / 3.6 | FAIL | PASS |
| stopmargin_s0 (N_r <= 414,720 (headline); r34) | 378,018 | 100.0 | 93.1 | 97.5 | 83.9 | 0.0 / 1.4 / 0.4 | 0.0 / 5.6 / 2.2 | PASS | PASS |
| stopmargin_s0 (18 rounds; r13) | 200,484 | 81.7 | 61.1 | 73.2 | 65.0 | 1.7 / 30.6 / 5.1 | 16.7 / 8.3 / 21.7 | FAIL | FAIL |
| stopmargin_s0 (40 rounds; r34) | 378,018 | 100.0 | 93.1 | 97.5 | 83.9 | 0.0 / 1.4 / 0.4 | 0.0 / 5.6 / 2.2 | PASS | PASS |
| stopmargin_s1 (N_r <= 414,720 (headline); r31) | 325,557 | 99.4 | 93.1 | 96.4 | 78.3 | 0.0 / 0.0 / 0.7 | 0.6 / 6.9 / 2.9 | PASS | PASS |
| stopmargin_s1 (18 rounds; r17) | 230,646 | 93.9 | 87.5 | 89.9 | 75.6 | 0.6 / 0.0 / 0.4 | 5.6 / 12.5 / 9.8 | PASS | PASS |
| stopmargin_s1 (40 rounds; r31) | 325,557 | 99.4 | 93.1 | 96.4 | 78.3 | 0.0 / 0.0 / 0.7 | 0.6 / 6.9 / 2.9 | PASS | PASS |
| stopmargin_s2 (N_r <= 414,720 (headline); r23) | 230,107 | 99.4 | 90.3 | 90.6 | 83.3 | 0.0 / 0.0 / 0.4 | 0.6 / 9.7 / 9.1 | PASS | PASS |
| stopmargin_s2 (18 rounds; r17) | 186,050 | 97.2 | 91.7 | 89.5 | 76.7 | 0.0 / 0.0 / 1.5 | 2.8 / 8.3 / 9.1 | PASS | PASS |
| stopmargin_s2 (40 rounds; r23) | 230,107 | 99.4 | 90.3 | 90.6 | 83.3 | 0.0 / 0.0 / 0.4 | 0.6 / 9.7 / 9.1 | PASS | PASS |
| ppo_warm_s0 (b414720; r0019) | 406651 | 13.3 | 15.3 | 9.8 | 11.7 | 0.0 / 0.0 / 0.7 | 86.7 / 84.7 / 89.5 | PASS | FAIL |
| ppo_warm_s0 | running, at step 2,076,125 | | | | | | | | |
| ppo_warm_s1 (b414720; r0017) | 357095 | 16.7 | 19.4 | 10.1 | 11.7 | 1.7 / 2.8 / 3.3 | 81.7 / 77.8 / 86.6 | FAIL | FAIL |
| ppo_warm_s1 | running, at step 584,538 | | | | | | | | |
| ppo_warm_s2 (b414720; r0015) | 316114 | 6.7 | 5.6 | 11.2 | 11.1 | 1.1 / 1.4 / 0.0 | 92.2 / 93.1 / 88.8 | PASS | FAIL |
| ppo_warm_s2 | running, at step 1,020,016 | | | | | | | | |

**Which bars pass (measured-parameter sim, locked suites, headline budget N_r <= 414,720):**
- Variant A (stop margin), seeds 0, 1 and 2: **bar 1 PASS, bar 2 PASS** on every seed (force stops <= 1.4 % on
  test / unseen_f / unseen_g; success 90.3-100 %), at 230,107-378,018 real online steps.
- Baseline (no stop margin): bar 1 FAIL (force stops 7.6-12.5 %), bar 2 PASS.
- Bar 3 (sample efficiency vs warm-started online PPO, same inputs / outputs / network / reward): see below; the
  ratio is printed, pass/fail is the user's call.

**Bar 3, PPO comparison (filled as the PPO runs progress):**
- At <= 414,720 real online steps: PPO seed 0 (dev-selected at 406,651 steps) test 13.3 %, unseen_f 15.3 %,
  unseen_g 9.8 %; seed 2 (316,114 steps) 6.7 / 5.6 / 11.2 %; almost all failures are time-outs (85-93 %). Ours at <= 414,720: A s0 100 % test (378,018 steps), A s1 99.4 % (325,557), A s2 99.4 % (230,107),
  baseline 89.4 % (190,167).
- Sample efficiency on the dev-selection metric (dev + dev_inj pooled 4-port macro success, same episodes for
  both): best value among checkpoints within each budget of real online steps (`results_piper_s17/bar3.md`, curve
  points there; updated 06:53 Toronto, PPO s1 / s2 still running):

| run | best dev macro, <= 100,000 steps | best dev macro, <= 200,000 steps | best dev macro, <= 414,720 steps | max steps | best overall |
|---|---|---|---|---|---|
| baseline | 0.485 | 0.840 | 0.840 | 279,305 | 0.840 |
| stopmargin_s0 | 0.417 | 0.692 | 0.906 | 411,676 | 0.906 |
| stopmargin_s1 | 0.423 | 0.840 | 0.881 | 376,958 | 0.881 |
| stopmargin_s2 | 0.617 | 0.900 | 0.919 | 341,470 | 0.919 |
| ppo_warm_s0 | 0.048 | 0.067 | 0.108 | 2,061,381 | 0.521 |
| ppo_warm_s1 | 0.067 | 0.085 | 0.102 | 397,901 | 0.102 |
| ppo_warm_s2 | 0.033 | 0.090 | 0.100 | 817,750 | 0.192 |

- baseline: best dev macro 0.840 at 190,167 real steps; PPO steps to reach it: ppo_warm_s0: not reached by 2,061,381 steps (ratio > 10.8x); ppo_warm_s1: not reached by 397,901 steps (ratio > 2.1x); ppo_warm_s2: not reached by 817,750 steps (ratio > 4.3x)
- stopmargin_s0: best dev macro 0.906 at 378,018 real steps; PPO steps to reach it: ppo_warm_s0: not reached by 2,061,381 steps (ratio > 5.5x); ppo_warm_s1: not reached by 397,901 steps (ratio > 1.1x); ppo_warm_s2: not reached by 817,750 steps (ratio > 2.2x)
- stopmargin_s1: best dev macro 0.881 at 325,557 real steps; PPO steps to reach it: ppo_warm_s0: not reached by 2,061,381 steps (ratio > 6.3x); ppo_warm_s1: not reached by 397,901 steps (ratio > 1.2x); ppo_warm_s2: not reached by 817,750 steps (ratio > 2.5x)
- stopmargin_s2: best dev macro 0.919 at 230,107 real steps; PPO steps to reach it: ppo_warm_s0: not reached by 2,061,381 steps (ratio > 9.0x); ppo_warm_s1: not reached by 397,901 steps (ratio > 1.7x); ppo_warm_s2: not reached by 817,750 steps (ratio > 3.6x)

- Ratio (PPO steps to reach our dev level / our steps), printed, no pass/fail: PPO seed 0 ran the full 2,073,600
  steps and did not reach any of our four runs' levels (its best 0.521, still rising): ratio > 5.5x (A s0) to
  > 10.8x (baseline); > 9.0x for the best run A s2 (0.919 at 230,107 steps).

## Changes made overnight (HANDOFF 17-AB)
None. Under 17-AB the reward, the model's inputs / outputs and the agent's rules could be changed to reach the 17-Z
bars, but the existing variant A (stop margin, approved in 17-T) already passes bars 1 and 2 on seeds 0, 1 and 2, so no
change was made and nothing was tried and switched off. Operational fixes (no effect on the method) are in
`notes/DECISIONS_auto.md` rows 62-66.

<!-- MORNING-TABLE-END -->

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
| B forcepen_s0 | `--force-pen` | `runs_piper_s17/forcepen_s0` | `qingxin-s17B` | 5 | 21:40, **stopped 23:29 (17-X, negative)** |
| A stopmargin_s1 | `--stop-margin`, seed 1 | `runs_piper_s17/stopmargin_s1` | `qingxin-s17A1` | 10 | 23:18 |
| A stopmargin_s2 | `--stop-margin`, seed 2 | `runs_piper_s17/stopmargin_s2` | `qingxin-s17A2` | 6 | 23:30 |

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

## 4. Online rounds (updated 03:23 Toronto, 2026-12-16)
**Columns:**
- N_r = cumulative real online steps (17-U).
- margin F / M = m_r and mt_r used in that round's imagination (A only).
- sim torque stop and the two time-out columns are the 17-W additions.
- The time-out columns are logged by the trainer from 23:05 on: final true lateral offset to the hole, and the true
  axial force over the last 100 steps, as in DIAG_timeouts.

**Sources for runs started earlier:**
- The three seed-0 runs were started before these logs existed. They show "(not logged)" and keep running untouched.
- For them, the time-out end state will come from the dev-sweep episodes of each round's checkpoint: final lateral
  offset and largest axial force per episode.
- The largest force in successes for the baseline will come from the same source.
- `stopmargin_s1` logs everything from round 0.


The variant B table is in §6 (stopped).


**cont_mse_s0**

| r | N_r | success % | force stop % | time-out % | img force stop % | img torque stop % | margin F / M | F_max succ p50 / p75 / p90 (N) | succ < 10 N % | sim torque stop % | time-out: lat end mm p50 [p10, p90] | time-out: F_ax last 100 mean / max (N) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 21,384 | 17 | 1 | 82 | 1 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 1 | 33,522 | 19 | 45 | 36 | 5 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 2 | 42,732 | 25 | 54 | 21 | 3 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 3 | 48,532 | 20 | 78 | 2 | 5 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 4 | 52,188 | 5 | 93 | 2 | 4 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 5 | 57,423 | 23 | 74 | 3 | 6 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 6 | 63,479 | 30 | 70 | 0 | 4 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 7 | 70,476 | 55 | 39 | 6 | 4 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 8 | 76,732 | 56 | 44 | 0 | 4 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 9 | 83,362 | 48 | 50 | 2 | 11 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 10 | 90,532 | 45 | 53 | 2 | 3 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 11 | 97,654 | 41 | 59 | 0 | 5 | 0 | – | (not logged) | – | 1 | (not logged) | (not logged) |
| 12 | 105,261 | 61 | 39 | 0 | 2 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 13 | 112,957 | 61 | 36 | 2 | 2 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 14 | 120,750 | 65 | 33 | 2 | 3 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 15 | 128,800 | 73 | 24 | 3 | 2 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 16 | 135,019 | 67 | 33 | 0 | 3 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 17 | 142,185 | 65 | 32 | 3 | 1 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 18 | 149,321 | 72 | 25 | 3 | 1 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 19 | 156,417 | 77 | 21 | 2 | 2 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 20 | 162,988 | 80 | 19 | 1 | 1 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 21 | 169,265 | 80 | 19 | 1 | 1 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 22 | 176,688 | 88 | 12 | 0 | 0 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 23 | 184,052 | 92 | 6 | 2 | 0 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 24 | 190,167 | 89 | 11 | 0 | 0 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 25 | 196,672 | 92 | 7 | 1 | 0 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 26 | 202,581 | 85 | 14 | 1 | 1 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 27 | 208,697 | 91 | 8 | 1 | 1 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 28 | 215,174 | 89 | 9 | 2 | 0 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 29 | 220,842 | 84 | 15 | 1 | 1 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 30 | 226,549 | 85 | 15 | 0 | 1 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 31 | 232,263 | 90 | 10 | 0 | 0 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 32 | 238,669 | 94 | 4 | 2 | 0 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 33 | 244,500 | 86 | 14 | 0 | 0 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 34 | 250,261 | 83 | 16 | 1 | 0 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 35 | 256,616 | 90 | 8 | 2 | 1 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 36 | 262,020 | 86 | 14 | 0 | 1 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 37 | 268,427 | 88 | 11 | 1 | 0 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 38 | 273,906 | 80 | 19 | 1 | 1 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |
| 39 | 279,305 | 85 | 14 | 1 | 0 | 0 | – | (not logged) | – | 0 | (not logged) | (not logged) |

**stopmargin_s0**

| r | N_r | success % | force stop % | time-out % | img force stop % | img torque stop % | margin F / M | F_max succ p50 / p75 / p90 (N) | succ < 10 N % | sim torque stop % | time-out: lat end mm p50 [p10, p90] | time-out: F_ax last 100 mean / max (N) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 20,830 | 17 | 2 | 81 | 1 | 0 | 0.26 / 0.00 | 6.2 / 8.1 / 10.2 | 88 | 0 | (not logged) | (not logged) |
| 1 | 39,161 | 38 | 1 | 61 | 10 | 0 | 3.40 / 0.00 | 10.0 / 11.1 / 11.8 | 50 | 0 | (not logged) | (not logged) |
| 2 | 56,523 | 42 | 0 | 58 | 9 | 0 | 3.13 / 0.00 | 10.5 / 11.0 / 11.4 | 40 | 0 | (not logged) | (not logged) |
| 3 | 73,511 | 49 | 0 | 51 | 10 | 0 | 3.13 / 0.00 | 11.6 / 12.4 / 12.8 | 4 | 0 | (not logged) | (not logged) |
| 4 | 90,196 | 45 | 3 | 52 | 2 | 0 | 3.13 / 0.00 | 12.0 / 12.8 / 13.1 | 0 | 0 | (not logged) | (not logged) |
| 5 | 106,068 | 54 | 0 | 46 | 13 | 0 | 3.75 / 0.00 | 11.5 / 12.4 / 13.1 | 4 | 0 | (not logged) | (not logged) |
| 6 | 120,225 | 61 | 4 | 34 | 8 | 0 | 3.75 / 0.00 | 11.1 / 11.7 / 13.3 | 8 | 0 | (not logged) | (not logged) |
| 7 | 134,524 | 62 | 2 | 35 | 13 | 0 | 4.00 / 0.00 | 10.8 / 11.6 / 11.9 | 10 | 0 | (not logged) | (not logged) |
| 8 | 148,059 | 70 | 1 | 29 | 8 | 0 | 3.89 / 0.00 | 10.9 / 11.6 / 12.4 | 15 | 0 | (not logged) | (not logged) |
| 9 | 158,615 | 82 | 5 | 12 | 0 | 0 | 0.00 / 0.00 | 12.0 / 12.8 / 13.5 | 3 | 0 | (not logged) | (not logged) |
| 10 | 170,384 | 78 | 1 | 21 | 6 | 0 | 3.81 / 0.00 | 11.0 / 11.9 / 12.7 | 21 | 0 | (not logged) | (not logged) |
| 11 | 180,858 | 82 | 2 | 16 | 3 | 0 | 2.61 / 0.00 | 12.0 / 12.9 / 13.3 | 4 | 0 | (not logged) | (not logged) |
| 12 | 190,945 | 85 | 2 | 12 | 17 | 0 | 4.00 / 0.00 | 10.9 / 11.8 / 12.3 | 16 | 0 | (not logged) | (not logged) |
| 13 | 200,484 | 82 | 5 | 12 | 0 | 0 | 0.29 / 0.00 | 10.8 / 11.3 / 12.4 | 20 | 0 | (not logged) | (not logged) |
| 14 | 210,818 | 85 | 1 | 14 | 2 | 0 | 3.56 / 0.00 | 10.5 / 11.4 / 11.9 | 35 | 0 | (not logged) | (not logged) |
| 15 | 220,242 | 77 | 11 | 11 | 0 | 0 | 0.35 / 0.00 | 11.0 / 12.4 / 13.5 | 28 | 0 | (not logged) | (not logged) |
| 16 | 231,154 | 77 | 3 | 20 | 11 | 0 | 4.00 / 0.00 | 10.7 / 11.4 / 11.8 | 31 | 0 | (not logged) | (not logged) |
| 17 | 241,930 | 82 | 4 | 14 | 9 | 0 | 4.00 / 0.00 | 10.9 / 11.7 / 12.4 | 14 | 0 | (not logged) | (not logged) |
| 18 | 252,108 | 83 | 1 | 16 | 10 | 0 | 4.00 / 0.00 | 10.8 / 11.4 / 12.2 | 22 | 0 | (not logged) | (not logged) |
| 19 | 261,747 | 88 | 1 | 11 | 5 | 0 | 4.00 / 0.00 | 10.8 / 11.7 / 12.1 | 25 | 0 | (not logged) | (not logged) |
| 20 | 271,919 | 85 | 0 | 15 | 1 | 0 | 3.20 / 0.00 | 11.2 / 11.9 / 12.8 | 22 | 0 | (not logged) | (not logged) |
| 21 | 282,116 | 85 | 1 | 14 | 3 | 0 | 3.20 / 0.00 | 11.4 / 12.0 / 12.6 | 12 | 0 | (not logged) | (not logged) |
| 22 | 291,513 | 90 | 1 | 9 | 7 | 0 | 4.00 / 0.00 | 11.1 / 11.8 / 12.2 | 22 | 0 | (not logged) | (not logged) |
| 23 | 299,920 | 96 | 1 | 3 | 0 | 0 | 0.85 / 0.00 | 10.8 / 11.5 / 12.2 | 21 | 0 | (not logged) | (not logged) |
| 24 | 308,440 | 95 | 1 | 4 | 6 | 0 | 4.00 / 0.00 | 11.1 / 12.0 / 12.9 | 18 | 0 | (not logged) | (not logged) |
| 25 | 316,305 | 97 | 0 | 3 | 0 | 0 | 1.29 / 0.00 | 10.8 / 11.4 / 12.3 | 14 | 0 | (not logged) | (not logged) |
| 26 | 323,810 | 97 | 1 | 2 | 0 | 0 | 1.29 / 0.00 | 11.2 / 12.3 / 13.0 | 8 | 0 | (not logged) | (not logged) |
| 27 | 331,336 | 93 | 2 | 5 | 0 | 0 | 0.00 / 0.00 | 11.6 / 12.7 / 13.4 | 8 | 0 | (not logged) | (not logged) |
| 28 | 337,462 | 88 | 12 | 0 | 1 | 0 | 0.00 / 0.00 | 12.4 / 13.3 / 14.1 | 10 | 0 | (not logged) | (not logged) |
| 29 | 344,561 | 85 | 10 | 4 | 0 | 0 | 0.77 / 0.00 | 11.6 / 12.5 / 13.6 | 16 | 0 | (not logged) | (not logged) |
| 30 | 350,730 | 89 | 10 | 1 | 0 | 0 | 0.06 / 0.00 | 12.2 / 12.9 / 13.7 | 6 | 0 | (not logged) | (not logged) |
| 31 | 357,413 | 89 | 10 | 1 | 0 | 0 | 0.57 / 0.00 | 12.2 / 13.1 / 14.1 | 5 | 0 | (not logged) | (not logged) |
| 32 | 364,771 | 91 | 5 | 4 | 1 | 0 | 1.19 / 0.00 | 11.6 / 12.6 / 13.5 | 9 | 0 | (not logged) | (not logged) |
| 33 | 371,591 | 96 | 3 | 1 | 0 | 0 | 0.15 / 0.00 | 12.0 / 13.0 / 13.9 | 4 | 0 | (not logged) | (not logged) |
| 34 | 378,018 | 99 | 1 | 0 | 1 | 0 | 1.30 / 0.00 | 11.5 / 12.1 / 13.0 | 13 | 0 | (not logged) | (not logged) |
| 35 | 385,098 | 94 | 1 | 5 | 1 | 0 | 2.74 / 0.00 | 10.4 / 11.1 / 11.8 | 26 | 0 | (not logged) | (not logged) |
| 36 | 391,832 | 98 | 1 | 1 | 1 | 0 | 4.00 / 0.00 | 9.6 / 10.5 / 11.5 | 60 | 0 | (not logged) | (not logged) |
| 37 | 398,599 | 98 | 1 | 1 | 0 | 0 | 0.86 / 0.00 | 10.4 / 10.9 / 12.1 | 31 | 0 | (not logged) | (not logged) |
| 38 | 405,054 | 100 | 0 | 0 | 0 | 0 | 2.12 / 0.00 | 10.7 / 11.5 / 12.2 | 23 | 0 | (not logged) | (not logged) |
| 39 | 411,676 | 100 | 0 | 0 | 0 | 0 | 2.12 / 0.00 | 10.9 / 11.7 / 12.9 | 15 | 0 | (not logged) | (not logged) |

**stopmargin_s1**

| r | N_r | success % | force stop % | time-out % | img force stop % | img torque stop % | margin F / M | F_max succ p50 / p75 / p90 (N) | succ < 10 N % | sim torque stop % | time-out: lat end mm p50 [p10, p90] | time-out: F_ax last 100 mean / max (N) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 21,474 | 11 | 1 | 88 | 2 | 0 | 0.21 / 0.00 | 8.2 / 9.0 / 9.9 | 91 | 0 | 4.2 [1.5, 5.7] (n 84) | 6.6 / 8.6 |
| 1 | 41,371 | 24 | 0 | 76 | 4 | 0 | 3.21 / 0.00 | 9.2 / 10.6 / 11.6 | 65 | 0 | 3.7 [2.1, 6.3] (n 73) | 7.8 / 9.8 |
| 2 | 61,187 | 32 | 1 | 67 | 8 | 0 | 3.21 / 0.00 | 11.2 / 11.7 / 12.2 | 13 | 0 | 5.6 [1.8, 7.8] (n 64) | 8.0 / 9.6 |
| 3 | 80,147 | 27 | 0 | 73 | 14 | 0 | 4.00 / 0.00 | 10.9 / 11.7 / 11.8 | 12 | 0 | 5.5 [2.7, 7.6] (n 70) | 8.5 / 10.1 |
| 4 | 96,653 | 56 | 0 | 44 | 13 | 0 | 4.00 / 0.00 | 11.7 / 12.3 / 12.8 | 0 | 0 | 4.5 [2.0, 6.8] (n 42) | 7.8 / 10.4 |
| 5 | 112,468 | 59 | 0 | 41 | 8 | 0 | 4.00 / 0.00 | 11.3 / 11.7 / 12.5 | 11 | 0 | 4.3 [2.6, 6.0] (n 39) | 7.7 / 10.0 |
| 6 | 125,918 | 67 | 0 | 33 | 11 | 0 | 4.00 / 0.00 | 10.6 / 11.4 / 11.9 | 19 | 0 | 4.2 [2.2, 6.9] (n 32) | 8.1 / 10.4 |
| 7 | 139,309 | 66 | 0 | 34 | 3 | 0 | 4.00 / 0.00 | 10.7 / 11.2 / 11.9 | 25 | 0 | 4.3 [2.5, 7.7] (n 33) | 7.9 / 10.3 |
| 8 | 151,878 | 77 | 0 | 23 | 2 | 0 | 4.00 / 0.00 | 11.1 / 11.7 / 12.1 | 11 | 0 | 4.7 [2.2, 8.2] (n 22) | 7.9 / 11.0 |
| 9 | 163,375 | 81 | 1 | 18 | 10 | 0 | 4.00 / 0.00 | 11.3 / 11.9 / 12.3 | 10 | 0 | 6.5 [2.8, 8.5] (n 17) | 8.0 / 10.7 |
| 10 | 172,709 | 91 | 0 | 9 | 5 | 0 | 4.00 / 0.00 | 10.4 / 11.2 / 12.1 | 34 | 0 | 5.2 [4.3, 9.1] (n 9) | 8.0 / 11.4 |
| 11 | 181,306 | 94 | 1 | 5 | 1 | 0 | 4.00 / 0.00 | 10.3 / 11.1 / 12.0 | 40 | 0 | 7.2 [4.9, 9.7] (n 5) | 8.3 / 10.7 |
| 12 | 190,128 | 92 | 0 | 8 | 5 | 0 | 4.00 / 0.00 | 10.3 / 11.0 / 11.7 | 31 | 0 | 8.1 [4.2, 10.2] (n 8) | 7.9 / 10.6 |
| 13 | 198,822 | 94 | 2 | 4 | 2 | 0 | 4.00 / 0.00 | 10.4 / 11.2 / 12.0 | 34 | 0 | 6.7 [3.0, 9.6] (n 4) | 7.8 / 10.6 |
| 14 | 207,120 | 93 | 2 | 5 | 2 | 0 | 4.00 / 0.00 | 10.1 / 10.6 / 11.2 | 49 | 0 | 5.9 [4.2, 6.9] (n 5) | 7.8 / 10.6 |
| 15 | 215,029 | 96 | 0 | 4 | 2 | 0 | 4.00 / 0.00 | 10.3 / 11.0 / 11.7 | 43 | 0 | 8.6 [3.8, 9.9] (n 4) | 7.8 / 10.7 |
| 16 | 222,618 | 97 | 0 | 3 | 1 | 0 | 4.00 / 0.00 | 10.4 / 11.1 / 11.7 | 35 | 0 | 8.6 [6.5, 9.2] (n 3) | 8.3 / 11.9 |
| 17 | 230,646 | 92 | 3 | 5 | 2 | 0 | 4.00 / 0.00 | 10.1 / 10.8 / 11.5 | 44 | 0 | 7.6 [4.1, 9.1] (n 5) | 8.3 / 10.9 |
| 18 | 238,256 | 96 | 0 | 4 | 1 | 0 | 4.00 / 0.00 | 9.9 / 10.6 / 11.1 | 57 | 0 | 3.9 [2.8, 8.7] (n 4) | 7.8 / 10.0 |
| 19 | 245,080 | 97 | 2 | 1 | 1 | 0 | 4.00 / 0.00 | 9.7 / 10.6 / 11.5 | 57 | 0 | 6.2 [6.2, 6.2] (n 1) | 7.9 / 11.1 |
| 20 | 252,106 | 98 | 0 | 2 | 1 | 0 | 3.39 / 0.00 | 10.1 / 10.8 / 11.5 | 48 | 0 | 5.5 [3.4, 7.6] (n 2) | 8.2 / 11.1 |
| 21 | 260,020 | 93 | 1 | 6 | 0 | 0 | 3.39 / 0.00 | 10.3 / 11.0 / 11.4 | 38 | 0 | 5.1 [2.2, 9.0] (n 6) | 8.3 / 11.0 |
| 22 | 267,085 | 97 | 0 | 3 | 1 | 0 | 4.00 / 0.00 | 9.6 / 10.4 / 11.1 | 63 | 0 | 1.3 [1.0, 4.3] (n 3) | 7.0 / 11.0 |
| 23 | 274,194 | 97 | 0 | 3 | 0 | 0 | 4.00 / 0.00 | 9.7 / 10.3 / 10.8 | 65 | 0 | 3.8 [1.5, 5.0] (n 3) | 7.4 / 9.9 |
| 24 | 280,703 | 99 | 0 | 1 | 0 | 0 | 4.00 / 0.00 | 9.7 / 10.5 / 11.2 | 64 | 0 | 4.1 [4.1, 4.1] (n 1) | 6.6 / 10.1 |
| 25 | 287,038 | 99 | 0 | 1 | 1 | 0 | 4.00 / 0.00 | 9.7 / 10.3 / 10.9 | 63 | 0 | 8.0 [8.0, 8.0] (n 1) | 8.0 / 10.3 |
| 26 | 293,465 | 99 | 0 | 1 | 2 | 0 | 4.00 / 0.00 | 9.8 / 10.4 / 11.1 | 58 | 0 | 0.4 [0.4, 0.4] (n 1) | 5.5 / 11.7 |
| 27 | 299,890 | 99 | 0 | 1 | 1 | 0 | 4.00 / 0.00 | 9.6 / 10.3 / 11.0 | 68 | 0 | 5.5 [5.5, 5.5] (n 1) | 6.9 / 10.3 |
| 28 | 305,982 | 100 | 0 | 0 | 1 | 0 | 4.00 / 0.00 | 9.6 / 10.2 / 11.3 | 68 | 0 | no time-out | no time-out |
| 29 | 312,316 | 100 | 0 | 0 | 1 | 0 | 4.00 / 0.00 | 10.2 / 10.7 / 11.5 | 44 | 0 | no time-out | no time-out |
| 30 | 318,964 | 99 | 0 | 1 | 2 | 0 | 4.00 / 0.00 | 9.7 / 10.6 / 11.5 | 60 | 0 | 7.8 [7.8, 7.8] (n 1) | 8.2 / 10.7 |
| 31 | 325,557 | 97 | 0 | 3 | 2 | 0 | 4.00 / 0.00 | 10.0 / 10.7 / 11.6 | 51 | 0 | 9.4 [5.8, 9.8] (n 3) | 8.1 / 10.7 |
| 32 | 331,724 | 100 | 0 | 0 | 1 | 0 | 4.00 / 0.00 | 9.5 / 10.2 / 11.2 | 67 | 0 | no time-out | no time-out |
| 33 | 338,057 | 99 | 1 | 0 | 1 | 0 | 4.00 / 0.00 | 9.9 / 10.5 / 10.9 | 55 | 0 | no time-out | no time-out |
| 34 | 344,553 | 99 | 0 | 1 | 0 | 0 | 2.13 / 0.00 | 10.6 / 11.2 / 12.2 | 29 | 0 | 9.7 [9.7, 9.7] (n 1) | 8.5 / 13.6 |
| 35 | 350,415 | 98 | 1 | 1 | 0 | 0 | 2.13 / 0.00 | 10.6 / 11.5 / 12.3 | 33 | 0 | 0.6 [0.6, 0.6] (n 1) | 9.3 / 12.9 |

**stopmargin_s2**

| r | N_r | success % | force stop % | time-out % | img force stop % | img torque stop % | margin F / M | F_max succ p50 / p75 / p90 (N) | succ < 10 N % | sim torque stop % | time-out: lat end mm p50 [p10, p90] | time-out: F_ax last 100 mean / max (N) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 21,014 | 17 | 0 | 83 | 2 | 0 | 0.25 / 0.00 | 7.9 / 9.3 / 10.5 | 88 | 0 | 3.6 [2.0, 5.6] (n 80) | 5.7 / 7.7 |
| 1 | 24,084 | 7 | 93 | 0 | 0 | 0 | 0.25 / 0.00 | 10.9 / 13.2 / 13.9 | 43 | 0 | no time-out | no time-out |
| 2 | 40,908 | 39 | 3 | 56 | 13 | 0 | 3.22 / 0.00 | 10.5 / 11.5 / 12.2 | 27 | 2 | 4.3 [2.1, 7.0] (n 54) | 8.1 / 10.2 |
| 3 | 56,795 | 50 | 0 | 49 | 6 | 0 | 4.00 / 0.52 | 10.7 / 11.2 / 11.7 | 15 | 1 | 4.1 [2.2, 6.4] (n 47) | 7.0 / 10.2 |
| 4 | 70,001 | 65 | 1 | 34 | 6 | 1 | 4.00 / 0.52 | 10.6 / 11.5 / 12.6 | 19 | 0 | 4.3 [2.4, 6.2] (n 33) | 7.5 / 10.4 |
| 5 | 79,348 | 68 | 18 | 15 | 2 | 0 | 1.25 / 0.52 | 13.0 / 13.7 / 14.2 | 3 | 0 | 5.3 [2.9, 9.0] (n 14) | 9.4 / 12.7 |
| 6 | 89,765 | 69 | 15 | 17 | 3 | 0 | 1.74 / 0.52 | 12.5 / 13.4 / 13.9 | 5 | 0 | 5.0 [2.8, 8.3] (n 16) | 10.4 / 13.4 |
| 7 | 100,262 | 62 | 15 | 23 | 5 | 0 | 1.65 / 0.52 | 12.8 / 13.6 / 14.2 | 3 | 0 | 6.3 [2.6, 8.5] (n 22) | 10.2 / 12.7 |
| 8 | 109,118 | 86 | 5 | 8 | 2 | 0 | 1.74 / 0.52 | 12.3 / 13.1 / 13.8 | 2 | 0 | 4.1 [1.8, 7.0] (n 8) | 9.7 / 12.5 |
| 9 | 118,684 | 80 | 9 | 10 | 2 | 0 | 1.77 / 0.52 | 12.5 / 13.4 / 13.9 | 3 | 0 | 3.9 [1.3, 7.9] (n 10) | 9.9 / 12.8 |
| 10 | 128,816 | 78 | 2 | 20 | 8 | 0 | 2.89 / 0.52 | 11.7 / 12.5 / 13.0 | 12 | 0 | 5.0 [1.5, 8.0] (n 19) | 9.1 / 11.7 |
| 11 | 137,901 | 90 | 0 | 10 | 4 | 0 | 3.08 / 0.52 | 11.7 / 12.6 / 13.2 | 8 | 0 | 5.2 [2.2, 7.5] (n 10) | 8.1 / 11.4 |
| 12 | 146,933 | 89 | 2 | 9 | 3 | 0 | 3.08 / 0.52 | 11.7 / 12.3 / 12.9 | 5 | 0 | 6.2 [1.0, 8.9] (n 9) | 7.7 / 11.2 |
| 13 | 154,203 | 93 | 4 | 3 | 0 | 0 | 1.61 / 0.52 | 12.3 / 12.9 / 13.5 | 3 | 0 | 5.4 [2.1, 7.6] (n 3) | 8.6 / 11.2 |
| 14 | 162,714 | 91 | 0 | 9 | 5 | 0 | 3.88 / 0.52 | 10.7 / 11.2 / 12.1 | 23 | 0 | 6.2 [2.1, 8.0] (n 9) | 8.0 / 10.7 |
| 15 | 170,772 | 95 | 0 | 5 | 2 | 0 | 3.88 / 0.52 | 10.7 / 11.2 / 11.7 | 24 | 0 | 6.4 [3.2, 8.2] (n 5) | 7.8 / 10.3 |
| 16 | 178,406 | 98 | 0 | 2 | 3 | 0 | 3.88 / 0.52 | 10.8 / 11.3 / 11.8 | 19 | 0 | 2.8 [2.4, 3.1] (n 2) | 7.9 / 10.5 |
| 17 | 186,050 | 95 | 1 | 4 | 3 | 0 | 3.88 / 0.52 | 10.5 / 11.2 / 12.1 | 29 | 0 | 8.9 [6.2, 10.4] (n 4) | 7.7 / 9.9 |
| 18 | 193,631 | 98 | 0 | 2 | 4 | 0 | 4.00 / 0.52 | 10.9 / 11.5 / 11.9 | 14 | 0 | 6.9 [5.3, 8.4] (n 2) | 7.4 / 10.5 |
| 19 | 201,853 | 95 | 0 | 5 | 1 | 0 | 4.00 / 0.52 | 10.7 / 11.4 / 12.2 | 26 | 0 | 7.1 [1.8, 10.1] (n 5) | 7.6 / 10.7 |
| 20 | 208,859 | 99 | 0 | 1 | 1 | 0 | 4.00 / 0.52 | 10.3 / 10.8 / 11.2 | 43 | 0 | 3.5 [3.5, 3.5] (n 1) | 6.8 / 9.1 |
| 21 | 216,175 | 98 | 0 | 2 | 3 | 0 | 4.00 / 0.52 | 10.3 / 11.0 / 11.7 | 38 | 0 | 5.9 [1.8, 10.1] (n 2) | 7.3 / 9.6 |
| 22 | 223,153 | 99 | 0 | 1 | 2 | 0 | 4.00 / 0.52 | 10.2 / 11.2 / 12.1 | 42 | 0 | 5.3 [5.3, 5.3] (n 1) | 8.0 / 10.1 |
| 23 | 230,107 | 99 | 0 | 1 | 1 | 0 | 4.00 / 0.52 | 9.9 / 10.9 / 11.3 | 52 | 0 | 9.9 [9.9, 9.9] (n 1) | 7.8 / 10.0 |
| 24 | 237,114 | 100 | 0 | 0 | 1 | 0 | 4.00 / 0.52 | 10.2 / 10.9 / 11.3 | 42 | 0 | no time-out | no time-out |
| 25 | 243,663 | 100 | 0 | 0 | 2 | 0 | 4.00 / 0.52 | 9.8 / 10.7 / 11.1 | 61 | 0 | no time-out | no time-out |
| 26 | 250,697 | 98 | 0 | 2 | 1 | 0 | 4.00 / 0.52 | 10.1 / 10.7 / 11.6 | 47 | 0 | 8.5 [7.9, 9.1] (n 2) | 6.8 / 10.9 |
| 27 | 257,169 | 100 | 0 | 0 | 2 | 0 | 4.00 / 0.52 | 9.8 / 10.6 / 11.4 | 56 | 0 | no time-out | no time-out |
| 28 | 264,168 | 97 | 1 | 2 | 1 | 0 | 4.00 / 0.52 | 9.7 / 10.5 / 11.2 | 66 | 0 | 8.0 [7.0, 8.9] (n 2) | 6.8 / 10.5 |
| 29 | 270,903 | 99 | 0 | 1 | 1 | 0 | 4.00 / 0.52 | 10.2 / 10.9 / 11.2 | 42 | 0 | 3.7 [3.7, 3.7] (n 1) | 7.5 / 10.3 |
| 30 | 277,647 | 98 | 0 | 2 | 2 | 0 | 4.00 / 0.52 | 10.0 / 10.8 / 11.2 | 49 | 0 | 9.7 [8.0, 11.3] (n 2) | 7.2 / 9.8 |
| 31 | 285,239 | 95 | 0 | 5 | 1 | 0 | 4.00 / 0.52 | 10.0 / 10.5 / 11.1 | 52 | 0 | 4.6 [1.8, 8.7] (n 5) | 6.9 / 10.1 |
| 32 | 292,074 | 99 | 0 | 1 | 1 | 0 | 4.00 / 0.52 | 10.1 / 10.7 / 11.4 | 47 | 0 | 6.4 [6.4, 6.4] (n 1) | 7.2 / 10.1 |

## 5. Dev selection at three budgets and final evaluation in the measured-parameter sim
(pending)


### 5.1 Baseline `cont_mse_s0` (finished 02:44 Toronto, 2026-12-16)
- 40 rounds = 279,305 real online steps (< 414,720, so the headline budget = all 40 rounds); selected r24 = 190,167.
- Dev selection: 18 rounds -> r17 (dev pooled macro 0.598); headline and 40 rounds -> r24 (0.840).
- Final evaluation r24: test 89.4 %, test_inj 76.1 %, unseen_f 86.1 %, unseen_g 88.8 %; force stops 8.9 / 12.5 /
  7.6 % (test / unseen_f / unseen_g); time-outs 1.7 / 1.4 / 3.6 %. **Bar 1 fails, bar 2 passes.**
- Failure = force stops, at step ~30-50, 15-20 mm before full depth, 2-7 mm off the hole (pressing on the board face
  next to the hole): `results_piper_s17/baseline/breakdown_r24.md`.
- Secondary line (calibration-chain error only, lower bound, not a pose-estimate accuracy): test 95.0 %, force
  stops 4.4 %.


### 5.2 Variant A `stopmargin_s0` (finished 04:44 Toronto)
- 40 rounds = 411,676 real online steps (all inside 414,720).
- Dev selection: 18 rounds -> r13 (0.727); headline and 40 rounds -> r34 (0.906, 378,018 steps).
- Final r34: test 100.0 %, test_inj 83.9 %, unseen_f 93.1 %, unseen_g 97.5 %; force stops 0.0 / 1.4 / 0.4 %;
  time-outs 0.0 / 5.6 / 2.2 %. **Bars 1 and 2 pass.** 18-round line r13: 81.7 / 61.1 / 73.2 %, fails both.
- Calibration-chain line (lower bound): test 99.4 %, force stops 0 %.
- Breakdown: `results_piper_s17/stopmargin_s0/breakdown_data.md`.

### 5.3 Variant A `stopmargin_s1` (finished 04:39 Toronto)
- 40 rounds = 376,958 real online steps.
- Dev selection: 18 rounds -> r17 (0.863); headline and 40 rounds -> r31 (0.881, 325,557 steps).
- Final r31: test 99.4 %, test_inj 78.3 %, unseen_f 93.1 %, unseen_g 96.4 %; force stops 0.0 / 0.0 / 0.7 %;
  time-outs 0.6 / 6.9 / 2.9 %. **Bars 1 and 2 pass**, also at 18 rounds (r17: 93.9 / 87.5 / 89.9 %, force stops
  <= 0.6 %).
- Calibration-chain line (lower bound): test 99.4 %, force stops 0 %.
- Breakdown: `results_piper_s17/stopmargin_s1/breakdown_data.md`.


### 5.4 Variant A `stopmargin_s2` (finished 05:21 Toronto)
- 40 rounds = 341,470 real online steps.
- Dev selection: 18 rounds -> r17 (0.885); headline and 40 rounds -> r23 (0.919, 230,107 steps).
- Final r23: test 99.4 %, test_inj 83.3 %, unseen_f 90.3 %, unseen_g 90.6 %; force stops 0.0 / 0.0 / 0.4 %;
  time-outs 0.6 / 9.7 / 9.1 %. **Bars 1 and 2 pass**, also at 18 rounds (r17: 97.2 / 91.7 / 89.5 %, force stops
  <= 1.5 %).
- Calibration-chain line (lower bound): test 100 %, force stops 0 %.
- Breakdown: `results_piper_s17/stopmargin_s2/breakdown_data.md`.

## 6. Variant B (forcepen_s0): negative result, stopped 23:29 Toronto (HANDOFF 17-X)
- **Run.** `runs_piper_s17/forcepen_s0`: reward ramp −max(0, |F̂| − 10 N) / 4.7 N per step, seed 0. Stopped after
  14 rounds (r0–r13) on Qingxin's instruction. My own processes only; the folder, metrics and logs are kept, and
  nothing after r13 exists.
- **Result: no effect on force stops.**
  - Force stops at r1–r13 were 26–88 %. The baseline at the same rounds had 1–93 % (force stop / success per round,
    r0–r13: 1/17 45/19 54/25 78/20 93/5 74/23 70/30 39/55 44/56 50/48 53/45 59/41 39/61 36/61 ).
  - In B's successes the largest force sat at 13–14 N (p50), not below the 10 N the ramp aims at.
- **Likely reason.** The penalty is computed on the WM's noise-free |F̂|. The WM under-predicts the sim force near the
  limit by about 1.5–2 N, and imagined force stops stayed at 0–5 %. In imagination the policy seldom sees forces above
  10 N, so the ramp has nothing to act on. Variant A addresses exactly that gap.


**forcepen_s0 (stopped)**

| r | N_r | success % | force stop % | time-out % | img force stop % | img torque stop % | margin F / M | F_max succ p50 / p75 / p90 (N) | succ < 10 N % |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 21,327 | 16 | 1 | 83 | 0 | 0 | – | 7.0 / 9.1 / 9.5 | 93 |
| 1 | 26,646 | 8 | 88 | 4 | 2 | 0 | – | 13.5 / 14.4 / 14.4 | 38 |
| 2 | 38,673 | 36 | 40 | 24 | 0 | 0 | – | 13.4 / 13.9 / 14.2 | 3 |
| 3 | 50,323 | 45 | 33 | 22 | 2 | 0 | – | 13.3 / 14.1 / 14.5 | 14 |
| 4 | 56,516 | 24 | 74 | 2 | 1 | 0 | – | 13.6 / 13.9 / 14.2 | 4 |
| 5 | 61,586 | 28 | 70 | 2 | 7 | 0 | – | 13.4 / 14.1 / 14.4 | 4 |
| 6 | 66,822 | 34 | 64 | 2 | 1 | 0 | – | 13.0 / 13.6 / 14.4 | 0 |
| 7 | 73,828 | 45 | 51 | 4 | 3 | 0 | – | 13.5 / 14.2 / 14.6 | 0 |
| 8 | 82,717 | 49 | 41 | 10 | 5 | 0 | – | 13.5 / 14.0 / 14.4 | 0 |
| 9 | 90,434 | 52 | 41 | 7 | 3 | 0 | – | 13.7 / 14.1 / 14.5 | 0 |
| 10 | 97,400 | 69 | 26 | 5 | 2 | 0 | – | 13.2 / 13.9 / 14.2 | 2 |
| 11 | 105,124 | 64 | 32 | 4 | 2 | 0 | – | 13.2 / 13.9 / 14.2 | 5 |
| 12 | 112,112 | 73 | 26 | 1 | 4 | 0 | – | 12.4 / 13.2 / 13.6 | 10 |
| 13 | 120,154 | 72 | 21 | 7 | 1 | 0 | – | 12.6 / 13.5 / 13.9 | 16 |

