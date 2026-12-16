# REPORT Section 18 (peak-force output restored, Cont seed 0) — RUNNING

Status: launched 19:14 Toronto (2026-12-15) in `runs_piper_s18/cont_mse_s0`. It is compared with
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
(filled in as rounds finish)

## 2. Dev selection and final evaluation
(pending)
