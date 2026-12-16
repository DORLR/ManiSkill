# REPORT — HANDOFF Section 15: online WM follows the newest data + PPO 48 (2026-12-15, Toronto)

Status: FINAL for Cont (training 16:39–18:48, final eval done 19:10 Toronto).

**Cat dropped (Qingxin's decision, HANDOFF 16-L).** Both Cat runs were stopped at 18:30 Toronto:
`cat_ar_mp03_s0` after round 12 (13 rounds logged) and `cat_ar_mp15_s0` after round 11 (12 rounds logged). Because
of that, the Section 15 pipeline ends after training, so Cont s0's dev sweep, selection and final eval run separately
under the same protocol (odd rounds 3–17 + straight_push, `v2_select_dev`, locked test suites), from
`dreamin/scripts/piper_s16_lib.sh` (`s15_eval`).

## 0. What changed (DECISIONS 49); everything else is as in Section 14.1 with 5 readings
- **PPO:** 48 iterations per round for every run (was 12).
- **Online WM batch per member:**
  - 0.40 B offline (quad_balance);
  - 0.25 B online face_strata;
  - **0.25 B uniform over the newest round's transitions**, which replaces the epistemic slice;
  - the rest online uniform.
  - Round 0 is unchanged.
- **New per-round log:** `force_tel.wm_absf_resid_mean_member`. It is |F_true| − |F̂| (member mean) on the newest
  round's episodes, before the WM update, on contact steps and on cell force-stop steps.
- **Review and tests:** two independent reviewers found no defects against the spec. A round with no WM rows stops the
  run with an error instead of falling back. Tests: 43 passed. Smoke runs: Cont for 3 rounds and Cat for 2 rounds.
- **Runs:** seed 0, from scratch: cont_mse_s0, cat_ar_mp03_s0 and cat_ar_mp15_s0. They run together with 10 sim workers
  each, inside a 32-core scope. The pool is `data/piper_train_states_s13_press16.npz`; the offline WM gets 18k steps.

## 1. Reference: Section 14.1 with 5 readings, final locked test (n = 180), from REPORT_s14.md
| controller | test | test_inj | unseen_f | unseen_g |
|---|---|---|---|---|
| Cont ppo48 (14.2 extra) | 57.2 % | 44.4 % | 54.2 % | 56.5 % |
| Cont (12 PPO iterations) | 41.7 % | 30.0 % | 25.0 % | 28.3 % |
| Cat mp03 r17 | 21.1 % | 13.9 % | 9.7 % | 28.3 % |

Stop-step |F| residual on the 14.1 Cont policy (DIAG_stop_gap.md): 1.8 N (WM r17), 2.3 N (WM r8).

## 2. Online rounds (Cont s0; `piper_round_table.py`)
| round | success | force stop (ax/lat) | torque stop | img success | img force stop | img torque stop | stop recall/prec exact | stop recall/prec +-2 | mean contact F (N) | sliding mm/ep | critic EV | PPO KL | policy std | img ghost 1.5 mm | |F| resid contact | |F| resid stop | entry stage share | time-out | p resid stop |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.06 | 0.07 (0.02/0.05) | 0.00 | 0.04 | 0.00 | 0.00 | 0.00/- | 0.00/- | 3.4 | 57.9 | 0.88 | 0.0061 | 0.233 | 0.99 | -0.35 | 9.43 | - | 0.86 | - |
| 1 | 0.17 | 0.12 (0.11/0.01) | 0.00 | 0.24 | 0.02 | 0.00 | 0.00/0.00 | 0.25/0.60 | 6.3 | 79.6 | 0.82 | 0.0055 | 0.249 | 1.00 | 0.24 | 2.50 | - | 0.71 | - |
| 2 | 0.19 | 0.34 (0.33/0.01) | 0.00 | 0.55 | 0.03 | 0.00 | 0.00/0.00 | 0.00/0.00 | 8.0 | 68.4 | 0.90 | 0.0075 | 0.261 | 1.00 | 0.18 | 3.07 | - | 0.47 | - |
| 3 | 0.08 | 0.67 (0.67/0.00) | 0.00 | 0.90 | 0.03 | 0.00 | 0.00/0.00 | 0.00/0.00 | 9.1 | 36.5 | 0.89 | 0.0075 | 0.272 | 1.00 | 0.52 | 3.73 | - | 0.25 | - |
| 4 | 0.27 | 0.31 (0.28/0.03) | 0.00 | 0.68 | 0.06 | 0.00 | 0.00/0.00 | 0.03/0.50 | 7.7 | 68.4 | 0.89 | 0.0062 | 0.286 | 1.00 | 0.16 | 4.74 | - | 0.42 | - |
| 5 | 0.45 | 0.16 (0.16/0.00) | 0.00 | 0.45 | 0.02 | 0.00 | 0.07/0.33 | 0.07/0.33 | 7.9 | 65.4 | 0.86 | 0.0065 | 0.300 | 1.00 | 0.19 | 3.45 | - | 0.40 | - |
| 6 | 0.45 | 0.17 (0.17/0.00) | 0.00 | 0.58 | 0.02 | 0.00 | 0.06/0.50 | 0.06/0.50 | 8.3 | 64.8 | 0.89 | 0.0060 | 0.304 | 1.00 | 0.10 | 1.76 | - | 0.39 | - |
| 7 | 0.47 | 0.26 (0.26/0.00) | 0.00 | 0.82 | 0.03 | 0.00 | 0.04/0.20 | 0.12/0.60 | 8.8 | 57.9 | 0.92 | 0.0058 | 0.306 | 1.00 | 0.16 | 1.93 | - | 0.27 | - |
| 8 | 0.50 | 0.25 (0.24/0.01) | 0.00 | 0.47 | 0.08 | 0.00 | 0.04/1.00 | 0.04/1.00 | 8.9 | 61.4 | 0.87 | 0.0069 | 0.321 | 1.00 | 0.15 | 2.29 | - | 0.25 | - |
| 9 | 0.47 | 0.33 (0.33/0.00) | 0.00 | 0.70 | 0.06 | 0.00 | 0.06/0.29 | 0.09/0.43 | 9.6 | 45.8 | 0.89 | 0.0055 | 0.328 | 1.00 | 0.08 | 1.50 | - | 0.20 | - |
| 10 | 0.52 | 0.42 (0.42/0.00) | 0.00 | 0.68 | 0.09 | 0.00 | 0.07/0.50 | 0.07/0.50 | 9.3 | 37.3 | 0.83 | 0.0077 | 0.330 | 1.00 | 0.24 | 1.53 | - | 0.06 | - |
| 11 | 0.54 | 0.27 (0.26/0.01) | 0.00 | 0.75 | 0.03 | 0.00 | 0.00/0.00 | 0.00/0.00 | 8.8 | 52.2 | 0.85 | 0.0071 | 0.338 | 0.99 | 0.13 | 1.68 | - | 0.19 | - |
| 12 | 0.57 | 0.30 (0.30/0.00) | 0.00 | 0.68 | 0.06 | 0.00 | 0.07/0.33 | 0.07/0.33 | 8.8 | 47.9 | 0.87 | 0.0073 | 0.343 | 1.00 | 0.14 | 1.58 | - | 0.12 | - |
| 13 | 0.52 | 0.35 (0.35/0.00) | 0.00 | 0.87 | 0.03 | 0.00 | 0.00/- | 0.00/- | 8.9 | 47.0 | 0.86 | 0.0062 | 0.344 | 1.00 | 0.15 | 1.95 | - | 0.12 | - |
| 14 | 0.67 | 0.17 (0.17/0.00) | 0.00 | 0.83 | 0.03 | 0.00 | 0.06/0.20 | 0.06/0.20 | 8.2 | 53.3 | 0.87 | 0.0070 | 0.342 | 1.00 | 0.13 | 1.83 | - | 0.17 | - |
| 15 | 0.71 | 0.22 (0.22/0.00) | 0.00 | 0.80 | 0.02 | 0.00 | 0.00/- | 0.00/- | 7.8 | 41.2 | 0.90 | 0.0070 | 0.340 | 1.00 | 0.18 | 1.86 | - | 0.07 | - |
| 16 | 0.62 | 0.26 (0.26/0.00) | 0.00 | 0.91 | 0.01 | 0.00 | 0.00/- | 0.00/- | 7.7 | 50.9 | 0.89 | 0.0069 | 0.340 | 1.00 | 0.12 | 1.83 | - | 0.11 | - |
| 17 | 0.66 | 0.26 (0.26/0.00) | 0.00 | 0.83 | 0.01 | 0.00 | 0.00/0.00 | 0.04/1.00 | 7.4 | 44.4 | 0.90 | 0.0076 | 0.340 | 1.00 | 0.17 | 1.66 | - | 0.08 | - |
- Online success rose from 0.45 (r5) to 0.62–0.71 (r14–17), and time-outs fell from 0.86 to 0.07–0.17.
- The sim's force-stop rate stays at 0.17–0.35 (almost all axial). Imagination still predicts only 1–9 % stops, and
  the stop-step |F| residual stays 1.5–2.0 N after r6. That stop gap is what Section 18 addresses.
- The entry stage share was added in Section 16, so it is "-" here.

Cat (stopped at the user's decision, 18:30): mp03 reached r12, mp15 reached r11. Force stops were 0.7–0.97 and success ≤ 0.24.


## 3. Dev selection and final evaluation
`v2_select_dev` over the odd rounds 3–17 picked **r17**. Final locked suites (seed 20261208; results in
`results_piper_s15/final_eval.json`):

| controller | test (n = 180) | test_inj (180) | unseen_f (72) | unseen_g (276) |
|---|---|---|---|---|
| **Section 15 Cont s0 r17** | **72.8 %** [65.9, 78.8] | **50.6 %** [43.3, 57.8] | **54.2 %** [42.7, 65.2] | **67.4 %** [61.7, 72.7] |
| Section 14.2 Cont ppo48 (reference) | 57.2 % | 44.4 % | 54.2 % | 56.5 % |
| straight_push | 0.0 % | 2.8 % | 0.0 % | 0.7 % |

Brackets are 95 % Wilson intervals.

Test success by goal-estimate lateral error bin: < 1 mm 1.00 (n 8), 1–2 mm 0.81 (27), 2–3 mm 0.93 (29), 3–4 mm 0.73 (48),
4–5 mm 0.57 (68).

**Reading:**
- The two Section 15 changes (online WM batch follows the newest round; PPO 48) give +15.6 points on test and +10.9 on
  unseen_g over the Section 14.2 ppo48 run. The intervals of test overlap only barely.
- test_inj and unseen_f do not improve clearly.
- The 4–5 mm bin is still the weakest. That matches DIAG_timeouts: time-outs grow with the goal-estimate error.
- This is one seed. Section 16 runs seeds 0–2.
