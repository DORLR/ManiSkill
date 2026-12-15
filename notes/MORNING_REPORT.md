# MORNING REPORT — DreamIn PiPER, night of 2026-12-14/15 (Toronto)

Last update: see the bottom of the file. Every number below comes from `results_piper/*.json` and
`runs_piper/*/metrics.jsonl`.

## 0. Results in one paragraph
- The full Section 5 pipeline (Section 12.1 design) **finished cleanly at 06:39**:
  - 7 runs × 18 rounds, then the dev sweep, the dev selection and the locked final evaluation.
  - No crash, no NaN, no episode that never ended.
- **Best controller: Cont MSE seed 1 at round 17, with 56.7 % strict success on the locked test suite**
  (180 episodes, Wilson 95 % CI 49–64 %).
- **Mean test success over 3 seeds:**
  - Cont MSE 47.6 % (47.8 / 56.7 / 38.3);
  - Cat AR (min-p 0.03) 23.7 % (33.9 / 17.8 / 19.4);
  - straight push 0 %.
- **Almost every failure is a cell force stop** along the insertion axis (axial).
  - There were no lateral force stops and no torque stops in any evaluation.
  - Test force-stop rate: 41–57 % for Cont, 47–78 % for Cat.
- **This is above Section 11's 10 % line.** The gate is reported only. It is not a code bug; the diagnosis is in Section 3.
- **The extra run** (Cont, seed 0, offline pool with scripted presses up to 16 N; Sections 4 and 7) gets 51.7 % on
  test, against 47.8 % for the same seed on the normal pool. It has the same force-stop problem, so data alone does not
  fix it.

## 1. What was done tonight
1. **Section 10** (no hand-written rules; reward −0.02·|F|; WM force target |F|; cell 14.7 N stop):
   - implemented by two sub-agents plus me as integrator; 3 reviewers CLEAN;
   - 2-round smoke: sim force stops 95–100 % → 25–83 %.
2. **Section 12** (policy gets |F|): implemented, 2 reviewers CLEAN. Superseded by 12.1 before launch.
3. **Section 12.1** (full 6-axis wrench), implemented:
   - sim wrench at Ramy's tool point, in tool axes, with the sensor noise and per-episode offset model;
   - cell torque stop at 1.91 N·m;
   - WM 6-D wrench head; 12-D policy observation [x_g, W_obs].
   - 1 short review CLEAN; 4-round smoke OK; change report final (`notes/CHANGES_after_review.md`).
4. **Full Section 5 launch at 02:43.** Pool of 153,600 rows (0 force or torque stops, 191 scripted successes).
   - 7 runs: cont_mse s0/s1/s2, cat_ar_mp03 s0/s1/s2, cat_ar_mp15 s0; 18 rounds × 96 online episodes each.
   - Then the dev sweep (odd rounds), `v2_select_dev`, and the final evaluation on test, test_inj, unseen_f and unseen_g.
5. **Extra run beside the main runs** (data mix only, no design change; DECISIONS 29): the pool was re-collected with
   scripted presses up to 16 N, so it contains real 14.7 N stops.

**Timeline (Toronto):**
- training waves 02:43–05:29;
- dev sweep 05:29–06:16;
- final evaluation 06:16–06:39;
- extra run: rounds 0–4 at 04:57–05:29, paused during the evaluation (16-thread cap), resumed at 06:39 with 12 workers.

## 2. Final locked evaluation (`results_piper/final_eval.json`)
Checkpoints were selected on dev only, by pooled dev + dev_inj macro (`results_piper/selected_dev.json`):

| Controller | Selected checkpoint | Pooled dev macro |
|---|---|---|
| cont_mse_s0 | r17 | 0.41 |
| cont_mse_s1 | r17 | 0.44 |
| cont_mse_s2 | r15 | 0.30 |
| cat_ar_s0 | mp03_r09 | 0.28 |
| cat_ar_s1 | r15 | 0.15 |
| cat_ar_s2 | r11 | 0.14 |

- For cat_ar_s0, min-p 0.03 and min-p 0.15 competed. The best mp15 checkpoint (r11) scored 0.11, so mp15 is not in the
  final set.

**Columns in the tables below:**
- **success:** strict true pose, micro, with its Wilson 95 % CI.
- **force stop:** all axial; lateral and torque stops are 0 everywhere.
- **F:** mean |F| per contact step, in N.
- **slide:** sliding in mm per episode, p50 / mean.
- **never_entered:** timed out before reaching the port.

### test (180 episodes)
| controller | success | CI95 | force stop | timeout | F (N) | slide p50/mean |
|---|---|---|---|---|---|---|
| cont_mse_s1 (r17) | **0.567** | 0.49–0.64 | 0.41 | 0.03 | 11.2 | 24 / 30 |
| cont_mse_s0 (r17) | 0.478 | 0.41–0.55 | 0.49 | 0.03 | 10.7 | 18 / 27 |
| cont_mse_s2 (r15) | 0.383 | 0.32–0.46 | 0.57 | 0.05 | 11.2 | 22 / 31 |
| cat_ar_s0 (mp03 r09) | 0.339 | 0.27–0.41 | 0.47 | 0.19 | 11.9 | 37 / 43 |
| cat_ar_s2 (r11) | 0.194 | 0.14–0.26 | 0.77 | 0.04 | 11.7 | 15 / 22 |
| cat_ar_s1 (r15) | 0.178 | 0.13–0.24 | 0.78 | 0.04 | 11.8 | 19 / 22 |
| straight_push | 0.000 | 0–0.02 | 1.00 | 0 | 9.7 | 1.6 / 1.7 |

### Success on the other suites (force-stop rate in brackets)
| controller | test_inj (180) | unseen_f (72) | unseen_g (276) |
|---|---|---|---|
| cont_mse_s0 | 0.367 (0.51) | 0.333 (0.65) | **0.442** (0.49) |
| cont_mse_s1 | **0.400** (0.56) | **0.389** (0.58) | 0.319 (0.65) |
| cont_mse_s2 | 0.217 (0.63) | 0.250 (0.72) | 0.265 (0.65) |
| cat_ar_s0 | 0.267 (0.47) | 0.208 (0.64) | 0.235 (0.57) |
| cat_ar_s1 | 0.117 (0.81) | 0.125 (0.82) | 0.152 (0.82) |
| cat_ar_s2 | 0.144 (0.79) | 0.153 (0.83) | 0.192 (0.77) |
| straight_push | 0.028 (0.97) | 0.000 (1.00) | 0.007 (0.99) |

- **test_inj:** one of the 180 scenes (`test_inj_B_g15_e11`) failed at setup: "IK failed at the seated pose (residual
  1e-5)". By protocol, it counts as a failure for every controller (full denominator).
- **Success falls with the initial lateral error.** Example, cat_ar_s0 on test: < 1 mm 63 %, 2–3 mm 48 %, 4–5 mm 21 %.
  The other controllers' bins are in the JSON (`by_eps_lat_bin`).

## 3. Main finding: the policy presses until the 14.7 N cell stop (needs Qingxin)

### What happens
- **Rounds 1–4:** online force stops are 0–8 % (cautious policy; success 0–15 %, mean contact |F| 2–4 N).
  Round 0 (initial policy) varies by seed: 5–99 %.
- **From round 5 on, every run switches to pressing hard:**
  - mean contact |F| rises from 2–4 N to 10–12 N;
  - sim force stops jump to 50–100 %, then settle at 40–95 %;
  - success climbs slowly (Cont s0: 0.02 → 0.22 → 0.32 → 0.39 at rounds 5 / 9 / 13 / 17).
- **Imagination is much more optimistic than the sim (rounds 9–17):**
  - imagined strict success 0.73–0.97, against sim success 0.01–0.45;
  - imagined force stops 0.02–0.21, against sim force stops 0.53–0.99.

### Why (from the round-17 WM telemetry, `real_online.force_tel`)
**1. The WM under-predicts reaching the stop.**
- Contact RMSE on Fz is 1.7–2.0 N (Fx, Fy 0.5–0.6 N).
- The Fz bias is +0.2 to +0.6 N toward less pressing; pressing gives Fz < 0.
- One-step stop recall is 0–7 % exact (≤ 15 % at ±2 steps). Precision is higher, but the WM almost never predicts a
  stop.
- This is regression to the mean: the offline pool has no stops and its scripted presses peak at ~11 N. The online data
  do contain stops, but they are a small share of each 1500-step WM batch.

**2. The stop criteria differ by construction (Sections 10 / 12.1, kept as written).**
- The sim stops on any 100 Hz tick of the noisy reading (component max).
- Imagination stops on the end-of-step noise-free |Ŵ[:3]|.
- Peaks inside a step are therefore invisible to imagination.

**3. The force cost is small.**
- At 11 N, −0.02·|F| costs 0.22 per step, while success pays +1/(1−γ) at the end.
- So pressing up to the limit is the return-maximising behaviour in imagination.

**4. Torque carries almost no signal.**
- Torque stops: 0 everywhere.
- Contact |M| in the pool has p50 0.026 N·m, about the sensor noise.
- WM torque RMSE is 0.004–0.036 N·m.

### Gates (Sections 10.5 / 12.1; reported, not blocking per Section 11)
| | Value at round 17, 7 runs | Target |
|---|---|---|
| Sim online force stop | 0.53–0.95 | ≤ 10 % |
| Torque stop (sim and imagination) | 0 | |
| Critic explained variance | 0.76–0.85 | healthy |
| WM wrench contact RMSE: Fx / Fy / Fz | 0.49–0.68 / 0.46–0.60 / 1.74–2.02 N | |
| WM wrench contact RMSE: Mx / My / Mz | 0.017–0.023 / 0.027–0.036 / 0.004–0.007 N·m | |
| WM stop recall exact / ±2 steps | 0–0.07 / 0–0.15 | |

- Force-stop gate: FAILS.
- Critic EV: healthy, so the critic is not the problem.
- Stop recall: poor.

### Questions for Qingxin (design-level; not changed tonight)
1. **Should imagination use the same stop criterion as the cell?**
   - Option A: predict the per-step peak |F|, including noise, instead of the end-of-step value.
   - Option B: add a margin, e.g. an imagined stop at |F̂| > 12 N.
   - Either changes the WM output or the stop rule, so both are design changes.
2. **Is −0.02·|F| the intended force price?** With it, pressing at 11–12 N is cheap. Today the force stop, not the cost,
   is what limits pressing.
3. **Data mix.** The offline pool never reaches the stop. The extra run (Section 4) tests whether a pool with real stops
   alone fixes the WM recall.
4. **Torque.** Should the scripted pool include tilted or edge contacts, so that the torque channels and the 1.91 N·m
   stop are ever exercised?

## 4. Extra run: Cont MSE seed 0 on the press-16 pool (`runs_piper/x_cont_mse_s0_press16`)
- **Pool:** `data/piper_train_states_press16.npz`, 153,600 rows, 1,665 trajectories, 461 force-stop trajectories, 230
  successes, mean contact |F| 6.5 N.
- **Same code, design and seed as cont_mse_s0;** only the offline pool differs (DECISIONS 29).
- **After its training:** `scratchpad/extra_phase2.sh` (tmux `qingxin-extra2`) runs its dev sweep (odd rounds plus
  straight push), selection, and final evaluation. Outputs:
  - `results_piper/x_dev_sweep.json`
  - `results_piper/x_selected_dev.json`
  - `results_piper/x_final_eval.json`
- Results: Section 7.

## 5. Bugs fixed and decisions taken tonight (`notes/DECISIONS_auto.md` rows 17–30)
- **Bugs fixed:**
  - offline/online workspace filter mismatch (review R2-1);
  - the gate-0 rollout skipped the 0.9 mm limit;
  - pipeline logs were overwritten on retry;
  - collector `global PRESS_F_MAX` SyntaxError (DECISIONS 30; the extra pool collection was restarted at 04:32).
- **Tuning / reporting decisions:**
  - wrench frame at the tool point (19);
  - torque noise and offset model (20);
  - imagined stops (21);
  - eval metrics (22–24);
  - wrench scales (25);
  - stop-agreement scoring (26);
  - PAR = 4 × 3 workers (27);
  - main runs not restarted despite force stops > 10 % (28);
  - extra run (29).

## 6. Per-round online tables (`dreamin/scripts/piper_round_table.py runs_piper`)
**Columns:**
- success, force stop (axial / lateral) and torque stop: 96 sim online episodes per round;
- img success / img force stop / img torque stop: imagination rollouts of that round's PPO;
- mean contact F: sim, N per contact step;
- sliding: sim, mm per episode;
- critic EV: explained variance.

#### cat_ar_mp03_s0

| round | success | force stop (ax/lat) | torque stop | img success | img force stop | img torque stop | mean contact F (N) | sliding mm/ep | critic EV |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.01 | 0.24 (0.18/0.06) | 0.00 | 0.00 | 0.00 | 0.00 | 5.3 | 41.4 | 0.00 |
| 1 | 0.04 | 0.03 (0.02/0.01) | 0.00 | 0.00 | 0.00 | 0.00 | 2.6 | 43.7 | -0.00 |
| 2 | 0.06 | 0.00 (0.00/0.00) | 0.00 | 0.00 | 0.00 | 0.00 | 2.1 | 40.3 | -0.00 |
| 3 | 0.07 | 0.00 (0.00/0.00) | 0.00 | 0.00 | 0.00 | 0.00 | 1.9 | 36.0 | 0.55 |
| 4 | 0.07 | 0.00 (0.00/0.00) | 0.00 | 0.03 | 0.00 | 0.00 | 3.1 | 63.0 | 0.90 |
| 5 | 0.00 | 1.00 (1.00/0.00) | 0.00 | 0.98 | 0.01 | 0.00 | 9.5 | 10.6 | 0.91 |
| 6 | 0.06 | 0.51 (0.51/0.00) | 0.00 | 0.85 | 0.13 | 0.00 | 12.3 | 33.8 | 0.88 |
| 7 | 0.03 | 0.48 (0.48/0.00) | 0.00 | 0.83 | 0.10 | 0.00 | 11.6 | 46.1 | 0.91 |
| 8 | 0.16 | 0.48 (0.48/0.00) | 0.00 | 0.73 | 0.14 | 0.00 | 11.9 | 36.0 | 0.89 |
| 9 | 0.22 | 0.64 (0.64/0.00) | 0.00 | 0.81 | 0.13 | 0.00 | 11.7 | 34.2 | 0.87 |
| 10 | 0.15 | 0.81 (0.81/0.00) | 0.00 | 0.82 | 0.15 | 0.00 | 11.5 | 14.7 | 0.82 |
| 11 | 0.14 | 0.86 (0.86/0.00) | 0.00 | 0.90 | 0.08 | 0.00 | 11.4 | 13.3 | 0.86 |
| 12 | 0.08 | 0.90 (0.90/0.00) | 0.00 | 0.88 | 0.11 | 0.00 | 11.3 | 12.4 | 0.82 |
| 13 | 0.06 | 0.94 (0.94/0.00) | 0.00 | 0.91 | 0.08 | 0.00 | 10.7 | 9.3 | 0.82 |
| 14 | 0.14 | 0.84 (0.84/0.00) | 0.00 | 0.92 | 0.06 | 0.00 | 11.1 | 16.9 | 0.83 |
| 15 | 0.14 | 0.84 (0.84/0.00) | 0.00 | 0.89 | 0.09 | 0.00 | 11.1 | 15.9 | 0.80 |
| 16 | 0.12 | 0.88 (0.88/0.00) | 0.00 | 0.89 | 0.09 | 0.00 | 10.8 | 10.8 | 0.79 |
| 17 | 0.15 | 0.85 (0.85/0.00) | 0.00 | 0.91 | 0.09 | 0.00 | 11.1 | 13.4 | 0.80 |

#### cat_ar_mp03_s1

| round | success | force stop (ax/lat) | torque stop | img success | img force stop | img torque stop | mean contact F (N) | sliding mm/ep | critic EV |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.00 | 0.05 (0.01/0.04) | 0.00 | 0.00 | 0.00 | 0.00 | 3.5 | 40.2 | 0.00 |
| 1 | 0.00 | 0.05 (0.00/0.05) | 0.00 | 0.00 | 0.00 | 0.00 | 2.4 | 49.0 | -0.00 |
| 2 | 0.07 | 0.00 (0.00/0.00) | 0.00 | 0.00 | 0.00 | 0.00 | 2.1 | 35.0 | 0.00 |
| 3 | 0.05 | 0.00 (0.00/0.00) | 0.00 | 0.00 | 0.00 | 0.00 | 2.0 | 35.5 | 0.25 |
| 4 | 0.11 | 0.00 (0.00/0.00) | 0.00 | 0.00 | 0.00 | 0.00 | 2.4 | 48.2 | 0.87 |
| 5 | 0.01 | 0.99 (0.99/0.00) | 0.00 | 1.00 | 0.00 | 0.00 | 9.4 | 10.5 | 0.90 |
| 6 | 0.03 | 0.95 (0.95/0.00) | 0.00 | 0.93 | 0.07 | 0.00 | 10.8 | 13.1 | 0.85 |
| 7 | 0.08 | 0.47 (0.47/0.00) | 0.00 | 0.78 | 0.05 | 0.00 | 11.1 | 50.7 | 0.91 |
| 8 | 0.10 | 0.57 (0.57/0.00) | 0.00 | 0.81 | 0.06 | 0.00 | 11.1 | 43.9 | 0.91 |
| 9 | 0.04 | 0.85 (0.85/0.00) | 0.00 | 0.84 | 0.09 | 0.00 | 11.8 | 26.0 | 0.90 |
| 10 | 0.09 | 0.86 (0.86/0.00) | 0.00 | 0.86 | 0.13 | 0.00 | 11.4 | 19.9 | 0.88 |
| 11 | 0.03 | 0.97 (0.97/0.00) | 0.00 | 0.83 | 0.17 | 0.00 | 11.6 | 10.4 | 0.81 |
| 12 | 0.04 | 0.96 (0.96/0.00) | 0.00 | 0.80 | 0.20 | 0.00 | 11.5 | 10.9 | 0.81 |
| 13 | 0.01 | 0.99 (0.99/0.00) | 0.00 | 0.90 | 0.10 | 0.00 | 11.6 | 12.8 | 0.84 |
| 14 | 0.07 | 0.93 (0.93/0.00) | 0.00 | 0.85 | 0.14 | 0.00 | 11.4 | 14.8 | 0.82 |
| 15 | 0.17 | 0.80 (0.80/0.00) | 0.00 | 0.90 | 0.09 | 0.00 | 11.4 | 20.2 | 0.86 |
| 16 | 0.16 | 0.81 (0.81/0.00) | 0.00 | 0.94 | 0.05 | 0.00 | 11.3 | 15.4 | 0.85 |
| 17 | 0.08 | 0.91 (0.91/0.00) | 0.00 | 0.93 | 0.06 | 0.00 | 11.4 | 15.2 | 0.85 |

#### cat_ar_mp03_s2

| round | success | force stop (ax/lat) | torque stop | img success | img force stop | img torque stop | mean contact F (N) | sliding mm/ep | critic EV |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.00 | 0.76 (0.74/0.02) | 0.00 | 0.00 | 0.00 | 0.00 | 6.5 | 25.0 | 0.00 |
| 1 | 0.10 | 0.03 (0.03/0.00) | 0.00 | 0.00 | 0.00 | 0.00 | 2.7 | 51.3 | 0.00 |
| 2 | 0.08 | 0.02 (0.00/0.02) | 0.00 | 0.00 | 0.00 | 0.00 | 2.2 | 42.4 | -0.00 |
| 3 | 0.08 | 0.00 (0.00/0.00) | 0.00 | 0.00 | 0.00 | 0.00 | 2.0 | 37.7 | 0.52 |
| 4 | 0.10 | 0.08 (0.07/0.01) | 0.00 | 0.12 | 0.00 | 0.00 | 4.0 | 56.0 | 0.89 |
| 5 | 0.02 | 0.98 (0.98/0.00) | 0.00 | 0.83 | 0.17 | 0.00 | 10.5 | 14.8 | 0.87 |
| 6 | 0.02 | 0.88 (0.88/0.00) | 0.00 | 0.79 | 0.18 | 0.00 | 12.3 | 23.7 | 0.85 |
| 7 | 0.16 | 0.44 (0.44/0.00) | 0.00 | 0.74 | 0.17 | 0.00 | 11.8 | 32.7 | 0.89 |
| 8 | 0.15 | 0.66 (0.66/0.00) | 0.00 | 0.84 | 0.09 | 0.00 | 11.7 | 27.3 | 0.88 |
| 9 | 0.23 | 0.66 (0.66/0.00) | 0.00 | 0.90 | 0.07 | 0.00 | 11.6 | 30.3 | 0.85 |
| 10 | 0.19 | 0.74 (0.74/0.00) | 0.00 | 0.94 | 0.04 | 0.00 | 11.7 | 23.5 | 0.86 |
| 11 | 0.19 | 0.80 (0.80/0.00) | 0.00 | 0.95 | 0.04 | 0.00 | 11.4 | 20.6 | 0.87 |
| 12 | 0.14 | 0.84 (0.84/0.00) | 0.00 | 0.95 | 0.04 | 0.00 | 11.4 | 19.1 | 0.87 |
| 13 | 0.07 | 0.93 (0.93/0.00) | 0.00 | 0.97 | 0.02 | 0.00 | 11.1 | 9.8 | 0.87 |
| 14 | 0.08 | 0.92 (0.92/0.00) | 0.00 | 0.91 | 0.09 | 0.00 | 11.0 | 7.5 | 0.82 |
| 15 | 0.03 | 0.97 (0.97/0.00) | 0.00 | 0.88 | 0.12 | 0.00 | 11.0 | 6.8 | 0.77 |
| 16 | 0.08 | 0.91 (0.91/0.00) | 0.00 | 0.92 | 0.07 | 0.00 | 11.3 | 9.8 | 0.81 |
| 17 | 0.05 | 0.95 (0.95/0.00) | 0.00 | 0.94 | 0.05 | 0.00 | 11.3 | 8.8 | 0.85 |

#### cat_ar_mp15_s0

| round | success | force stop (ax/lat) | torque stop | img success | img force stop | img torque stop | mean contact F (N) | sliding mm/ep | critic EV |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.01 | 0.30 (0.22/0.08) | 0.00 | 0.00 | 0.00 | 0.00 | 5.4 | 41.1 | 0.00 |
| 1 | 0.02 | 0.01 (0.00/0.01) | 0.00 | 0.00 | 0.00 | 0.00 | 2.6 | 45.2 | -0.00 |
| 2 | 0.02 | 0.01 (0.00/0.01) | 0.00 | 0.00 | 0.00 | 0.00 | 2.2 | 43.5 | 0.00 |
| 3 | 0.08 | 0.01 (0.01/0.00) | 0.00 | 0.01 | 0.00 | 0.00 | 2.0 | 40.2 | 0.35 |
| 4 | 0.07 | 0.05 (0.05/0.00) | 0.00 | 0.03 | 0.00 | 0.00 | 2.8 | 59.2 | 0.80 |
| 5 | 0.01 | 0.99 (0.99/0.00) | 0.00 | 0.94 | 0.05 | 0.00 | 9.7 | 8.4 | 0.86 |
| 6 | 0.06 | 0.54 (0.54/0.00) | 0.00 | 0.82 | 0.14 | 0.00 | 11.4 | 31.5 | 0.89 |
| 7 | 0.05 | 0.76 (0.76/0.00) | 0.00 | 0.83 | 0.15 | 0.00 | 12.2 | 26.7 | 0.86 |
| 8 | 0.09 | 0.54 (0.54/0.00) | 0.00 | 0.80 | 0.09 | 0.00 | 11.7 | 41.5 | 0.91 |
| 9 | 0.08 | 0.88 (0.88/0.00) | 0.00 | 0.73 | 0.20 | 0.00 | 11.7 | 19.0 | 0.88 |
| 10 | 0.09 | 0.88 (0.88/0.00) | 0.00 | 0.81 | 0.17 | 0.00 | 11.7 | 16.8 | 0.85 |
| 11 | 0.09 | 0.90 (0.90/0.00) | 0.00 | 0.82 | 0.17 | 0.00 | 11.4 | 14.7 | 0.83 |
| 12 | 0.15 | 0.82 (0.82/0.00) | 0.00 | 0.86 | 0.13 | 0.00 | 11.4 | 14.4 | 0.84 |
| 13 | 0.10 | 0.90 (0.90/0.00) | 0.00 | 0.86 | 0.13 | 0.00 | 11.2 | 11.9 | 0.80 |
| 14 | 0.05 | 0.94 (0.94/0.00) | 0.00 | 0.85 | 0.15 | 0.00 | 11.8 | 12.0 | 0.79 |
| 15 | 0.08 | 0.92 (0.92/0.00) | 0.00 | 0.84 | 0.15 | 0.00 | 11.4 | 11.4 | 0.79 |
| 16 | 0.06 | 0.93 (0.93/0.00) | 0.00 | 0.86 | 0.14 | 0.00 | 11.3 | 10.5 | 0.80 |
| 17 | 0.08 | 0.91 (0.91/0.00) | 0.00 | 0.85 | 0.14 | 0.00 | 11.3 | 9.4 | 0.76 |

#### cont_mse_s0

| round | success | force stop (ax/lat) | torque stop | img success | img force stop | img torque stop | mean contact F (N) | sliding mm/ep | critic EV |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.01 | 0.11 (0.04/0.07) | 0.00 | 0.00 | 0.00 | 0.00 | 4.2 | 40.0 | 0.00 |
| 1 | 0.02 | 0.01 (0.00/0.01) | 0.00 | 0.00 | 0.00 | 0.00 | 2.3 | 41.8 | -0.00 |
| 2 | 0.01 | 0.02 (0.00/0.02) | 0.00 | 0.00 | 0.00 | 0.00 | 2.0 | 40.7 | 0.00 |
| 3 | 0.03 | 0.00 (0.00/0.00) | 0.00 | 0.00 | 0.00 | 0.00 | 1.9 | 41.8 | 0.31 |
| 4 | 0.05 | 0.00 (0.00/0.00) | 0.00 | 0.05 | 0.00 | 0.00 | 2.6 | 53.3 | 0.90 |
| 5 | 0.02 | 0.97 (0.97/0.00) | 0.00 | 0.88 | 0.11 | 0.00 | 9.8 | 21.3 | 0.89 |
| 6 | 0.15 | 0.34 (0.34/0.00) | 0.00 | 0.62 | 0.25 | 0.00 | 10.5 | 52.1 | 0.91 |
| 7 | 0.12 | 0.42 (0.42/0.00) | 0.00 | 0.80 | 0.13 | 0.00 | 10.6 | 57.1 | 0.88 |
| 8 | 0.24 | 0.41 (0.41/0.01) | 0.00 | 0.70 | 0.22 | 0.00 | 11.2 | 44.5 | 0.88 |
| 9 | 0.22 | 0.67 (0.67/0.00) | 0.00 | 0.74 | 0.17 | 0.00 | 11.0 | 29.3 | 0.87 |
| 10 | 0.34 | 0.52 (0.52/0.00) | 0.00 | 0.84 | 0.10 | 0.00 | 10.6 | 32.4 | 0.84 |
| 11 | 0.22 | 0.74 (0.74/0.00) | 0.00 | 0.85 | 0.14 | 0.00 | 10.7 | 26.7 | 0.81 |
| 12 | 0.40 | 0.56 (0.56/0.00) | 0.00 | 0.87 | 0.11 | 0.00 | 10.4 | 25.2 | 0.80 |
| 13 | 0.32 | 0.65 (0.65/0.00) | 0.00 | 0.87 | 0.12 | 0.00 | 10.1 | 20.4 | 0.77 |
| 14 | 0.40 | 0.58 (0.58/0.00) | 0.00 | 0.88 | 0.11 | 0.00 | 10.1 | 22.0 | 0.78 |
| 15 | 0.43 | 0.54 (0.54/0.00) | 0.00 | 0.90 | 0.09 | 0.00 | 10.0 | 22.2 | 0.78 |
| 16 | 0.38 | 0.61 (0.61/0.00) | 0.00 | 0.90 | 0.09 | 0.00 | 10.3 | 24.7 | 0.77 |
| 17 | 0.39 | 0.54 (0.54/0.00) | 0.00 | 0.90 | 0.09 | 0.00 | 10.8 | 27.0 | 0.77 |

#### cont_mse_s1

| round | success | force stop (ax/lat) | torque stop | img success | img force stop | img torque stop | mean contact F (N) | sliding mm/ep | critic EV |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.00 | 0.98 (0.98/0.00) | 0.00 | 0.08 | 0.00 | 0.00 | 8.5 | 13.7 | 0.00 |
| 1 | 0.02 | 0.08 (0.01/0.07) | 0.00 | 0.00 | 0.00 | 0.00 | 3.1 | 52.3 | -0.00 |
| 2 | 0.05 | 0.00 (0.00/0.00) | 0.00 | 0.00 | 0.00 | 0.00 | 2.3 | 43.0 | -0.00 |
| 3 | 0.09 | 0.00 (0.00/0.00) | 0.00 | 0.00 | 0.00 | 0.00 | 2.0 | 37.3 | 0.76 |
| 4 | 0.11 | 0.01 (0.01/0.00) | 0.00 | 0.03 | 0.00 | 0.00 | 3.0 | 52.2 | 0.88 |
| 5 | 0.02 | 0.44 (0.44/0.00) | 0.00 | 0.61 | 0.15 | 0.00 | 9.6 | 65.0 | 0.89 |
| 6 | 0.10 | 0.55 (0.55/0.00) | 0.00 | 0.61 | 0.29 | 0.00 | 10.9 | 48.3 | 0.88 |
| 7 | 0.26 | 0.48 (0.48/0.00) | 0.00 | 0.62 | 0.27 | 0.00 | 10.7 | 39.6 | 0.90 |
| 8 | 0.36 | 0.52 (0.52/0.00) | 0.00 | 0.76 | 0.15 | 0.00 | 10.6 | 36.7 | 0.90 |
| 9 | 0.26 | 0.62 (0.62/0.00) | 0.00 | 0.83 | 0.12 | 0.00 | 11.1 | 31.9 | 0.87 |
| 10 | 0.25 | 0.68 (0.68/0.00) | 0.00 | 0.82 | 0.15 | 0.00 | 11.0 | 26.5 | 0.81 |
| 11 | 0.33 | 0.62 (0.62/0.00) | 0.00 | 0.82 | 0.17 | 0.00 | 11.2 | 22.5 | 0.79 |
| 12 | 0.28 | 0.67 (0.67/0.00) | 0.00 | 0.83 | 0.17 | 0.00 | 11.1 | 20.1 | 0.75 |
| 13 | 0.28 | 0.69 (0.69/0.00) | 0.00 | 0.85 | 0.15 | 0.00 | 11.4 | 24.1 | 0.77 |
| 14 | 0.35 | 0.64 (0.64/0.00) | 0.00 | 0.85 | 0.15 | 0.00 | 10.9 | 19.3 | 0.75 |
| 15 | 0.39 | 0.60 (0.60/0.00) | 0.00 | 0.84 | 0.15 | 0.00 | 10.9 | 23.7 | 0.77 |
| 16 | 0.43 | 0.54 (0.54/0.00) | 0.00 | 0.88 | 0.11 | 0.00 | 10.8 | 23.7 | 0.78 |
| 17 | 0.45 | 0.53 (0.53/0.00) | 0.00 | 0.87 | 0.12 | 0.00 | 11.1 | 25.7 | 0.78 |

#### cont_mse_s2

| round | success | force stop (ax/lat) | torque stop | img success | img force stop | img torque stop | mean contact F (N) | sliding mm/ep | critic EV |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.01 | 0.99 (0.98/0.01) | 0.00 | 0.14 | 0.00 | 0.00 | 8.3 | 10.9 | 0.00 |
| 1 | 0.15 | 0.00 (0.00/0.00) | 0.00 | 0.00 | 0.00 | 0.00 | 3.8 | 49.2 | 0.00 |
| 2 | 0.15 | 0.00 (0.00/0.00) | 0.00 | 0.01 | 0.00 | 0.00 | 2.8 | 51.3 | 0.00 |
| 3 | 0.10 | 0.00 (0.00/0.00) | 0.00 | 0.02 | 0.00 | 0.00 | 2.6 | 58.5 | 0.05 |
| 4 | 0.14 | 0.01 (0.01/0.00) | 0.00 | 0.07 | 0.00 | 0.00 | 3.3 | 63.3 | 0.84 |
| 5 | 0.04 | 0.80 (0.80/0.00) | 0.00 | 0.44 | 0.49 | 0.00 | 9.6 | 32.9 | 0.87 |
| 6 | 0.16 | 0.52 (0.52/0.00) | 0.00 | 0.49 | 0.39 | 0.00 | 10.3 | 36.7 | 0.88 |
| 7 | 0.16 | 0.50 (0.50/0.00) | 0.00 | 0.57 | 0.30 | 0.00 | 10.4 | 38.7 | 0.86 |
| 8 | 0.26 | 0.62 (0.62/0.00) | 0.00 | 0.68 | 0.24 | 0.00 | 10.7 | 35.2 | 0.86 |
| 9 | 0.20 | 0.74 (0.74/0.00) | 0.00 | 0.75 | 0.21 | 0.00 | 10.9 | 28.9 | 0.83 |
| 10 | 0.22 | 0.74 (0.74/0.00) | 0.00 | 0.78 | 0.20 | 0.00 | 10.8 | 26.9 | 0.83 |
| 11 | 0.30 | 0.67 (0.67/0.00) | 0.00 | 0.79 | 0.17 | 0.00 | 10.7 | 28.8 | 0.82 |
| 12 | 0.26 | 0.71 (0.71/0.00) | 0.00 | 0.77 | 0.20 | 0.00 | 10.7 | 28.2 | 0.79 |
| 13 | 0.25 | 0.73 (0.73/0.00) | 0.00 | 0.81 | 0.17 | 0.00 | 10.9 | 21.5 | 0.80 |
| 14 | 0.28 | 0.68 (0.68/0.00) | 0.00 | 0.81 | 0.17 | 0.00 | 11.2 | 27.0 | 0.80 |
| 15 | 0.45 | 0.53 (0.53/0.00) | 0.00 | 0.86 | 0.12 | 0.00 | 11.0 | 24.8 | 0.80 |
| 16 | 0.27 | 0.71 (0.71/0.00) | 0.00 | 0.83 | 0.16 | 0.00 | 11.1 | 18.9 | 0.78 |
| 17 | 0.22 | 0.74 (0.74/0.00) | 0.00 | 0.85 | 0.13 | 0.00 | 11.5 | 21.0 | 0.77 |

#### x_cont_mse_s0_press16

| round | success | force stop (ax/lat) | torque stop | img success | img force stop | img torque stop | mean contact F (N) | sliding mm/ep | critic EV |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.00 | 0.03 (0.00/0.03) | 0.00 | 0.00 | 0.00 | 0.00 | 3.0 | 33.8 | 0.00 |
| 1 | 0.01 | 0.00 (0.00/0.00) | 0.00 | 0.00 | 0.00 | 0.00 | 2.3 | 35.4 | -0.00 |
| 2 | 0.02 | 0.00 (0.00/0.00) | 0.00 | 0.00 | 0.00 | 0.00 | 2.0 | 33.1 | 0.00 |
| 3 | 0.07 | 0.02 (0.02/0.00) | 0.00 | 0.01 | 0.00 | 0.00 | 2.5 | 50.0 | 0.90 |
| 4 | 0.07 | 0.01 (0.01/0.00) | 0.00 | 0.14 | 0.00 | 0.00 | 3.9 | 74.5 | 0.92 |

## 7. Extra run results (press-16 pool; Cont MSE seed 0)
- **Run history:**
  - training finished at 06:57 (rounds 5–17 with 12 workers, after the pause);
  - its own dev sweep, selection and final evaluation finished at 07:12.
- **Outputs:** `results_piper/x_dev_sweep.json`, `x_selected_dev.json`, `x_final_eval.json`.
- **Dev selection:** r17, pooled dev macro 0.433. For comparison, the same seed on the normal pool (cont_mse_s0 r17)
  scored 0.413.
- **Test scenes:** identical to the main evaluation (same seeds, same broken test_inj scene).

| suite | press-16 pool: success (CI95) | force stop | normal pool, cont_mse_s0: success | force stop |
|---|---|---|---|---|
| test (180) | **0.517** (0.44–0.59) | 0.46 | 0.478 | 0.49 |
| test_inj (180) | 0.350 (0.28–0.42) | 0.57 | 0.367 | 0.51 |
| unseen_f (72) | **0.417** (0.31–0.53) | 0.51 | 0.333 | 0.65 |
| unseen_g (276) | 0.366 (0.31–0.42) | 0.48 | 0.442 | 0.49 |

**Reading:**
- **The two pools perform about the same.** The press-16 pool is better on test and unseen_f, worse on unseen_g and about
  equal on test_inj. All differences are inside the 95 % CIs, and there is only 1 seed.
- **Learning is faster.** Sim success at rounds 7 / 9 / 13 is 0.31 / 0.31 / 0.43, against 0.22 at round 9 and 0.32 at
  round 13 for cont_mse_s0.
- **The force-stop problem is NOT solved by data alone:**
  - sim online force stops stay at 0.46–0.67 from round 5 on;
  - mean contact |F| is 10–11 N;
  - imagined force stops are 0.10–0.15;
  - at round 17, one-step WM stop recall is 0 exact and 0.06 at ±2 steps; contact Fz RMSE is 2.06 N with a bias of
    +0.33 N.
- **So the gap is mainly cause 2 of Section 3** (the end-of-step, noise-free imagined stop versus the any-tick, noisy
  sim stop), together with the small force price. Fixing it needs Qingxin's design decision (Section 3, questions 1–2).

Per-round table:

#### x_cont_mse_s0_press16

| round | success | force stop (ax/lat) | torque stop | img success | img force stop | img torque stop | mean contact F (N) | sliding mm/ep | critic EV |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.00 | 0.03 (0.00/0.03) | 0.00 | 0.00 | 0.00 | 0.00 | 3.0 | 33.8 | 0.00 |
| 1 | 0.01 | 0.00 (0.00/0.00) | 0.00 | 0.00 | 0.00 | 0.00 | 2.3 | 35.4 | -0.00 |
| 2 | 0.02 | 0.00 (0.00/0.00) | 0.00 | 0.00 | 0.00 | 0.00 | 2.0 | 33.1 | 0.00 |
| 3 | 0.07 | 0.02 (0.02/0.00) | 0.00 | 0.01 | 0.00 | 0.00 | 2.5 | 50.0 | 0.90 |
| 4 | 0.07 | 0.01 (0.01/0.00) | 0.00 | 0.14 | 0.00 | 0.00 | 3.9 | 74.5 | 0.92 |
| 5 | 0.14 | 0.46 (0.46/0.00) | 0.00 | 0.54 | 0.34 | 0.00 | 10.0 | 61.0 | 0.91 |
| 6 | 0.19 | 0.46 (0.46/0.00) | 0.00 | 0.58 | 0.37 | 0.00 | 10.7 | 42.1 | 0.90 |
| 7 | 0.31 | 0.49 (0.49/0.00) | 0.00 | 0.72 | 0.15 | 0.00 | 10.2 | 39.4 | 0.91 |
| 8 | 0.33 | 0.61 (0.61/0.00) | 0.00 | 0.86 | 0.10 | 0.00 | 10.1 | 28.9 | 0.87 |
| 9 | 0.31 | 0.64 (0.64/0.00) | 0.00 | 0.88 | 0.11 | 0.00 | 10.4 | 27.7 | 0.81 |
| 10 | 0.40 | 0.54 (0.54/0.00) | 0.00 | 0.86 | 0.12 | 0.00 | 10.4 | 29.0 | 0.81 |
| 11 | 0.31 | 0.64 (0.64/0.00) | 0.00 | 0.85 | 0.13 | 0.00 | 10.7 | 29.3 | 0.78 |
| 12 | 0.28 | 0.67 (0.67/0.00) | 0.00 | 0.85 | 0.14 | 0.00 | 11.0 | 25.5 | 0.77 |
| 13 | 0.43 | 0.56 (0.56/0.00) | 0.00 | 0.87 | 0.13 | 0.00 | 10.6 | 21.1 | 0.77 |
| 14 | 0.40 | 0.60 (0.60/0.00) | 0.00 | 0.87 | 0.13 | 0.00 | 10.7 | 20.2 | 0.75 |
| 15 | 0.38 | 0.59 (0.59/0.00) | 0.00 | 0.85 | 0.15 | 0.00 | 11.0 | 24.1 | 0.74 |
| 16 | 0.47 | 0.50 (0.50/0.00) | 0.00 | 0.87 | 0.13 | 0.00 | 10.9 | 22.4 | 0.76 |
| 17 | 0.46 | 0.52 (0.52/0.00) | 0.00 | 0.88 | 0.11 | 0.00 | 10.8 | 24.5 | 0.78 |

---
Last update: 2026-12-15 07:13 Toronto (all runs and evaluations finished).
