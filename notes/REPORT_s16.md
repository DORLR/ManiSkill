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

### All rounds, s0 (final; old sim)
| round | S15 s0 success / force stop / time-out | S16 s0 success / force stop / time-out / entry | S16 img force stop |
|---|---|---|---|
| 0 | 0.06 / 0.07 / 0.86 | 0.04 / 0.05 / 0.91 / 0.11 | 0.00 |
| 1 | 0.17 / 0.12 / 0.71 | 0.09 / 0.36 / 0.54 / 0.10 | 0.10 |
| 2 | 0.19 / 0.34 / 0.47 | 0.10 / 0.09 / 0.80 / 0.11 | 0.03 |
| 3 | 0.08 / 0.67 / 0.25 | 0.14 / 0.26 / 0.60 / 0.14 | 0.01 |
| 4 | 0.27 / 0.31 / 0.42 | 0.16 / 0.20 / 0.65 / 0.16 | 0.02 |
| 5 | 0.45 / 0.16 / 0.40 | 0.24 / 0.03 / 0.73 / 0.25 | 0.01 |
| 6 | 0.45 / 0.17 / 0.39 | 0.16 / 0.30 / 0.54 / 0.16 | 0.03 |
| 7 | 0.47 / 0.26 / 0.27 | 0.20 / 0.30 / 0.50 / 0.20 | 0.05 |
| 8 | 0.50 / 0.25 / 0.25 | 0.24 / 0.45 / 0.31 / 0.24 | 0.04 |
| 9 | 0.47 / 0.33 / 0.20 | 0.19 / 0.45 / 0.36 / 0.20 | 0.08 |
| 10 | 0.52 / 0.42 / 0.06 | 0.19 / 0.27 / 0.54 / 0.20 | 0.04 |
| 11 | 0.54 / 0.27 / 0.19 | 0.21 / 0.22 / 0.57 / 0.22 | 0.04 |
| 12 | 0.57 / 0.30 / 0.12 | 0.36 / 0.19 / 0.45 / 0.36 | 0.03 |
| 13 | 0.52 / 0.35 / 0.12 | 0.35 / 0.16 / 0.49 / 0.36 | 0.02 |
| 14 | 0.67 / 0.17 / 0.17 | 0.35 / 0.33 / 0.31 / 0.35 | 0.05 |
| 15 | 0.71 / 0.22 / 0.07 | 0.21 / 0.67 / 0.12 / 0.25 | 0.10 |
| 16 | 0.62 / 0.26 / 0.11 | 0.17 / 0.79 / 0.04 / 0.18 | 0.06 |
| 17 | 0.66 / 0.26 / 0.08 | 0.21 / 0.68 / 0.11 / 0.22 | 0.12 |
| 18 | – / – / – | 0.44 / 0.42 / 0.15 / 0.44 | 0.05 |
| 19 | – / – / – | 0.42 / 0.50 / 0.08 / 0.42 | 0.05 |
| 20 | – / – / – | 0.51 / 0.35 / 0.14 / 0.51 | 0.06 |
| 21 | – / – / – | 0.43 / 0.40 / 0.18 / 0.43 | 0.05 |
| 22 | – / – / – | 0.51 / 0.29 / 0.20 / 0.51 | 0.01 |
| 23 | – / – / – | 0.57 / 0.21 / 0.22 / 0.57 | 0.05 |

- **Behind Section 15 at every round from r1 on.** Section 16 reaches 0.51–0.57 only at r20–r23. Section 15 was at
  0.62–0.71 by r14–r17.
- **Collapse at r15–r17.** Force stops rose to 0.67–0.79 there, then recovered.
- **Imagined force stops stay at 0–12 %**, against 16–79 % in the sim.
- The entry-stage share still tracks success.

### Progress at 20:20 Toronto (kept)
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

## 2. Dev selection and final evaluation (old sim; reference line only, HANDOFF 17-V)
- Dev selection (odd rounds 3..23, dev + dev_inj) picked **r23** (pooled macro 0.465). Final evaluation finished
  21:37 Toronto. Files: `results_piper_s16/selected_dev.json`, `results_piper_s16/final_eval.json`.

| run | test | test_inj | unseen_f | unseen_g |
|---|---|---|---|---|
| Section 15 Cont s0 r17 (old reward) | 72.8 % [65.9, 78.8] | 50.6 % [43.3, 57.8] | 54.2 % [42.7, 65.2] | 67.4 % [61.7, 72.7] |
| **Section 16 s0 r23 (16-R reward)** | **55.6 %** [48.3, 62.6] | **45.6 %** [38.5, 52.8] | **37.5 %** [27.2, 49.0] | **44.6 %** [38.8, 50.5] |
| Section 16: force stop / time-out | 31.7 / 12.8 % | 36.1 / 17.8 % | 41.7 / 20.8 % | 44.6 / 10.9 % |

- The 16-R insertion-pose reward is worse than the old reward on every suite. The gap is 17 points on test, with
  non-overlapping intervals, and 23 points on unseen_g.
- Force stops are higher (32–45 % vs about 20–26 %), and so are time-outs.
- This is an old-sim result. Under the standing rule 17-V it is a reference line only and never a headline.
