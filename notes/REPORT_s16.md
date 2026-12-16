# REPORT Section 16 (16-R reward, Cont seeds 0/1/2) — RUNNING

Status: s0 running to 24 rounds (launched 18:52 Toronto, 2026-12-15).

**Seed 1 stopped, seed 2 cancelled (Qingxin's decision, HANDOFF 19, 20:27).**
- `cont_mse_s1` was stopped after round 13 (14 rounds logged). Its logs and checkpoints are kept.
- Seed 2 never started. The coordinator skipped it via a marker file, `runs_piper_s16/cont_mse_s2/ckpt_r23.pt`, which
  is not a checkpoint.
- Seed 0's dev selection and final evaluation run on their own once it finishes (`dreamin/scripts/s16_s0_eval.sh`).
  The coordinator skips them because seed 1 counts as a failed run there.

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

## 1. Rounds vs Section 15 Cont s0 (full tables: `piper_round_table.py runs_piper_s16`)

### Progress at 20:20 Toronto (rounds 0–12)
| round | S15 s0 success / time-out | S16 s0 success / time-out / entry | S16 s1 success / time-out / entry |
|---|---|---|---|
| 4 | 0.27 / 0.42 | 0.16 / 0.65 / 0.16 | 0.14 / 0.75 / 0.14 |
| 8 | 0.50 / 0.25 | 0.24 / 0.31 / 0.24 | 0.32 / 0.50 / 0.34 |
| 10 | 0.52 / 0.06 | 0.19 / 0.54 / 0.20 | 0.26 / 0.30 / 0.26 |
| 12 | 0.57 / 0.12 | 0.36 / 0.45 / 0.36 | 0.30 / 0.22 / 0.30 |

- **Behind Section 15.** With the 16-R reward, both seeds are behind Section 15 Cont at the same round: success
  0.30–0.36 vs 0.57 at r12, with more time-outs.
- **Entry stage ≈ success.** The entry stage share (true depth ≤ L − 1 mm) is almost equal to the success rate. Episodes
  that reach the insertion pose finish; the shortfall is in getting there.
- **No decision yet.** The runs continue to 24 rounds, as decided (16-L). This is one comparison at r12, not a gate.

## 2. Dev selection and final evaluation
(pending; the reference is Section 15 Cont s0 r17: test 72.8 %, test_inj 50.6 %, unseen_f 54.2 %, unseen_g 67.4 %)
