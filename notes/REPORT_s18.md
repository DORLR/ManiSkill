# REPORT Section 18 (peak-force output restored, Cont seed 0) — STOPPED

**Stopped at 20:45 Toronto after round 12 (13 rounds logged), to free the slot for Section 17 (Qingxin's decision,
HANDOFF 17-L).** Logs and checkpoints are kept. No dev selection or final evaluation will run.
`results_piper_s18/dev_sweep.json` is a cancel marker, not a result.

Status (original): launched 19:14 Toronto (2026-12-15) in `runs_piper_s18/cont_mse_s0`. It is compared with
`runs_piper_s16/cont_mse_s0`: the same seed and reward; they differ only in the peak output.

## 0. Change (= Section 13 + DECISIONS 31, 33, restored from git; DECISIONS 52)
- **Peak output.** The WM gets one more output, p = max over the 5 ticks of max(|F_ax|, |F_lat|), noise-free.
- **Imagined force stop.** max_k (p̂ + n_k) > 14.7 N. The torque stop stays on the 5 imagined readings. Everything
  else is as Section 16 seed 0.
- **Switch.** `PIPER_WM_PEAK=1` is set only on this run's command, so the Section 16 processes don't have it (checked
  in `/proc/<pid>/environ`).
- **Review.** No defect in the training path. The gaps it found are fixed:
  - the deleted Section 13 tests are restored;
  - the offline check now reports the run's stop law;
  - the noise-free diagnostic now uses p̂.
- **Tests:** 48 passed.
- **Offline stop check** (check pool `data/piper_check_s13_press16.npz`; Cont WM, 18k offline steps; recall / precision
  within ±2 steps):

| WM | recall | precision | p RMSE contact | p̂ on stop rows (true 15.0 N) |
|---|---|---|---|---|
| Section 18 (peak force OR torque on 5 readings) | **0.77** | **0.79** | 0.83 N | 14.9 N |
| Section 13 reference | 0.79 | 0.78 | 0.83 N | 14.9 N |
| same WM, 14.1 law (5 imagined readings) | 0.73 | 0.84 | – | – |
| ceiling: true p with the same tick noise | 0.96 | 0.92 | 0 | – |

  Torque adds no stop rows on this pool, so peak-only gives the same numbers.
- **Smoke:** 2 rounds, OK. Imagined force stops were 5.5 % in round 1, and p̂ residuals are logged.

## 1. Rounds: imagined vs sim stops, and the stop-step error of p̂ (vs Section 16 s0)

### Progress at 20:20 Toronto (rounds 0–8)
| round | S18 sim force stop / imagined force stop | S18 p̂ error on stop steps (N) | S18 success / time-out | S16 s0 sim / imagined force stop | S16 s0 success |
|---|---|---|---|---|---|
| 2 | 0.25 / 0.05 | 1.96 | 0.15 / 0.60 | 0.09 / 0.03 | 0.10 |
| 4 | 0.03 / 0.01 | 0.63 | 0.16 / 0.81 | 0.20 / 0.02 | 0.16 |
| 6 | 0.03 / 0.01 | 1.98 | 0.22 / 0.75 | 0.30 / 0.03 | 0.16 |
| 8 | 0.09 / 0.03 | 4.67 | 0.21 / 0.70 | 0.45 / 0.04 | 0.24 |

- **Fewer stops, more time-outs.** The Section 18 policy is hit by far fewer sim force stops than Section 16 s0
  (0.03–0.09 vs 0.20–0.45 after r3), but it times out 70–80 % of the time.
- **Imagined stops still below the sim.** Imagined stops stay at 1–5 %, below the sim's 3–25 %.
- **p̂ under-predicts.** p̂ under-predicts the true peak at stop steps by 0.6–4.7 N. This rests on only a few stop
  episodes per round, because sim stops are rare.

## 2. Dev selection and final evaluation
(pending)
