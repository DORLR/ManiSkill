# REPORT Section 19 — old reward + peak-force output (Cont seed 0) — RUNNING

Status: launched 20:27 Toronto (2026-12-15), `runs_piper_s19/cont_mse_s0`, 24 rounds, then dev selection + final
evaluation (`dreamin/scripts/s19_train_eval.sh`).

## 0. Change vs Section 15 Cont s0 (one change: the peak output)
- **Code.** This is the Section 15 code with the Section 18 peak output and peak stop test switched on
  (`PIPER_WM_PEAK=1`, set on this command only). No new code; the switch and its tests come from Section 18
  (DECISIONS 52).
- **Command line.** It is the Section 15 Cont command without `--reward`, so the OLD reward (v2) applies. The only other
  difference is `--rounds 24` instead of 18.
- **Config diff vs `runs_piper_s15/cont_mse_s0/config.json`:**
  - the WM force target description;
  - `w_scale_floor` and `wm_w_scale` gain a 7th entry for p;
  - rounds 18 → 24;
  - the output path;
  - `entry_depth` shows the CLI default `tips_1mm`. It is unused, because the 16-R switch is off.
- **Switch scope.** The trainer process carries `PIPER_WM_PEAK=1`. The Section 16 and 18 processes are unchanged.

## 1. Rounds vs Section 15 Cont s0
(filled in as rounds finish: success / force stop / time-out, imagined vs sim stops, p̂ error at stop steps)

### Rounds 0–23 (old sim; training finished 22:54 Toronto)
| round | S15 s0 success / force stop / time-out | S19 s0 success / force stop / time-out | S19 img force stop | p resid at stop (N) |
|---|---|---|---|---|
| 0 | 0.06 / 0.07 / 0.86 | 0.11 / 0.01 / 0.88 | 0.00 | 0.25 |
| 1 | 0.17 / 0.12 / 0.71 | 0.16 / 0.08 / 0.76 | 0.01 | 3.05 |
| 2 | 0.19 / 0.34 / 0.47 | 0.15 / 0.31 / 0.54 | 0.05 | 2.59 |
| 3 | 0.08 / 0.67 / 0.25 | 0.26 / 0.05 / 0.69 | 0.01 | 1.64 |
| 4 | 0.27 / 0.31 / 0.42 | 0.24 / 0.23 / 0.53 | 0.03 | 2.13 |
| 5 | 0.45 / 0.16 / 0.40 | 0.21 / 0.16 / 0.64 | 0.05 | 2.47 |
| 6 | 0.45 / 0.17 / 0.39 | 0.31 / 0.09 / 0.59 | 0.07 | 2.50 |
| 7 | 0.47 / 0.26 / 0.27 | 0.25 / 0.17 / 0.58 | 0.12 | 1.91 |
| 8 | 0.50 / 0.25 / 0.25 | 0.34 / 0.20 / 0.46 | 0.08 | 2.38 |
| 9 | 0.47 / 0.33 / 0.20 | 0.41 / 0.25 / 0.34 | 0.03 | 2.34 |
| 10 | 0.52 / 0.42 / 0.06 | 0.46 / 0.27 / 0.27 | 0.06 | 1.92 |
| 11 | 0.54 / 0.27 / 0.19 | 0.43 / 0.27 / 0.30 | 0.07 | 2.24 |
| 12 | 0.57 / 0.30 / 0.12 | 0.45 / 0.29 / 0.26 | 0.07 | 1.90 |
| 13 | 0.52 / 0.35 / 0.12 | 0.51 / 0.22 / 0.27 | 0.03 | 1.62 |
| 14 | 0.67 / 0.17 / 0.17 | 0.49 / 0.27 / 0.24 | 0.07 | 2.13 |
| 15 | 0.71 / 0.22 / 0.07 | 0.65 / 0.09 / 0.26 | 0.02 | 2.35 |
| 16 | 0.62 / 0.26 / 0.11 | 0.58 / 0.17 / 0.25 | 0.04 | 1.93 |
| 17 | 0.66 / 0.26 / 0.08 | 0.55 / 0.24 / 0.21 | 0.07 | 1.96 |
| 18 | – / – / – | 0.62 / 0.26 / 0.11 | 0.04 | 1.97 |
| 19 | – / – / – | 0.69 / 0.14 / 0.18 | 0.03 | 2.03 |
| 20 | – / – / – | 0.72 / 0.15 / 0.14 | 0.03 | 1.85 |
| 21 | – / – / – | 0.75 / 0.20 / 0.05 | 0.07 | 1.61 |
| 22 | – / – / – | 0.76 / 0.18 / 0.06 | 0.06 | 2.02 |
| 23 | – / – / – | 0.69 / 0.18 / 0.14 | 0.04 | 2.19 |

- **Success follows Section 15 a little lower.** r15–r18 are at 0.55–0.65; Section 15 was at 0.62–0.71 at r14–r17.
- **Force stops are lower** (0.09–0.27 against 0.17–0.42). **Time-outs are higher** (0.11–0.30).
- **The peak output does not close the imagined-stop gap.** Imagined force stops stay at 2–12 %. The predicted peak
  at sim stop steps is still too low by about 2 N (p_true − p̂, mean 1.6–3.0 N), so the policy rarely meets the stop
  in imagination.
- Old sim: reference line only (HANDOFF 17-V).

## 2. Final evaluation (old sim; the LAST old-sim line, HANDOFF 17-V; never a headline)
- Dev selection (odd rounds 3..23) picked **r19** (pooled macro 0.629). The final evaluation finished 23:17 Toronto.
  Files: `results_piper_s19/selected_dev.json`, `results_piper_s19/final_eval.json`.

| run (old sim) | test | test_inj | unseen_f | unseen_g |
|---|---|---|---|---|
| Section 15 Cont s0 r17 | 72.8 % [65.9, 78.8] | 50.6 % [43.3, 57.8] | 54.2 % [42.7, 65.2] | 67.4 % [61.7, 72.7] |
| **Section 19 s0 r19 (+ peak output)** | **69.4 %** [62.4, 75.7] | **58.3 %** [51.0, 65.3] | **70.8 %** [59.5, 80.1] | **59.4 %** [53.5, 65.0] |
| Section 19: force stop / time-out | 21.7 / 8.9 % | 20.0 / 21.1 % | 23.6 / 5.6 % | 23.2 / 17.4 % |

- **Mixed against Section 15; no clear winner.** Section 19 is lower on test (−3.4) and unseen_g (−8.0), and higher
  on test_inj (+7.7) and unseen_f (+16.6, n = 72). Every interval overlaps Section 15's except unseen_f, where they
  overlap only slightly.
- **Force stops are similar** (20–24 %).
- **Imagined stops stay at 3–7 %** through r23, and the predicted peak at sim stops is still about 2 N low. The peak
  output does not close the imagined-stop gap that 17-T variant A targets.
- Per 17-T item 4, whether the peak output goes onto the measured-parameter sim is Qingxin's call. I am not starting
  it.
