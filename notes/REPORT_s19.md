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

## 2. Final evaluation
(pending; reference Section 15 Cont s0 r17: test 72.8 %, test_inj 50.6 %, unseen_f 54.2 %, unseen_g 67.4 %)
