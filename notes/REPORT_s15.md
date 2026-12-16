# REPORT — HANDOFF Section 15: online WM follows the newest data + PPO 48 (2026-12-15, Toronto)

Status: Cont training finished 18:48 (18 rounds); dev selection + final eval running (launched 16:39).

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

## 2. Online rounds
(filled in as rounds finish)

## 3. Dev selection and final evaluation
(pending)
