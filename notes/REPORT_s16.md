# REPORT Section 16 (16-R reward, Cont seeds 0/1/2) — RUNNING

Status: s0 and s1 launched 18:52 Toronto (2026-12-15); s2 starts when the first slot frees (the third slot runs Section 18 s0).

## 0. What changed vs Section 15 Cont (one change: the reward)
- **Reward (16-R).** r = −0.05·e_in − 0.05·|d| − 0.025·tilt + 1·[success] − 0.0025·|r_pred| − 0.02·|F̂|, where:
  - e_in = √(max(d − d_in, 0)² + lat²) is the distance to the insertion pose (aligned at the hole mouth, pin tips
    just inside);
  - d_in = L − 1 mm (`tips_1mm`, Qingxin 16-L).
  - Terminal values are unchanged.
- **Deviation.** |d| is used instead of d. It is the same for every real state (d ≥ 0). It only stops imagination
  from being paid for an imagined over-insertion (d < 0).
- **Rounds.** 24 instead of 18. Nothing in the trainer depends on the total, so rounds 0–17 are identical to an
  18-round run.
- **Unchanged:** PPO 48, the Section 15 WM batch (newest-round slice), the current sim, the press-16 pool and 18k
  offline WM steps.
- **Logs added per round:**
  - entry stage share: TRUE minimum depth left ≤ d_in at any step. A joint-reading version is also logged; it reads 1.0
    because pressing on the face moves the joint readings 1–3 mm past it.
  - time-out share;
  - outcome split by goal-estimate lateral error bin.
- **Review, tests and smoke:**
  - Two reviewers found one shared defect: the entry share was not written to the metrics. Fixed.
  - Tests: 46 passed, later 48 with the Section 18 tests.
  - Smoke: Cont, 2 rounds, OK.

## 1. Rounds vs Section 15 Cont s0
(filled in as rounds finish: `piper_round_table.py runs_piper_s16` next to `runs_piper_s15 cont_mse_s0`)

## 2. Dev selection and final evaluation
(pending; the reference is Section 15 Cont s0 r17: test 72.8 %, test_inj 50.6 %, unseen_f 54.2 %, unseen_g 67.4 %)
