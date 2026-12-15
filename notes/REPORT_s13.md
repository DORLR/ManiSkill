# REPORT — HANDOFF Section 13 (WM predicts the per-step peak force), 2026-12-15 (Toronto)

Status: STOPPED at 12:37 on Qingxin's order (HANDOFF 14: stop penalty). Outputs are archived as
`runs_piper_s13_nopenalty/` and `results_piper_s13_nopenalty/`. The successor is `notes/REPORT_s14.md`.

## 0. Scope, as decided by Qingxin
- **Run set** (DECISIONS 38/39): seed 0 only, three runs.
  - cont_mse_s0, cat_ar_mp03_s0 and cat_ar_mp15_s0.
  - Dropped: seeds 1/2.
  - Dev selection compares mp03 against mp15, as in v2. Then the final evaluation.
- **CPU budget:** 32 threads (DECISIONS 37/38/44). All three runs start together, 60 s apart, with 9 sim workers each.
- **Order of work:**
  1. Offline check: does the WM's peak output predict the cell stop on held-out data? Bar: recall and precision
     ≥ 0.8 within ±2 steps.
  2. Watch Cont s0 round by round: imagined vs sim force-stop rate (within 2×), sim success rising, sim force stops falling.
  3. Only then the dev selection and the final evaluation.

## 1. What changed (code)
- **Sim** (DECISIONS 31):
  - p_t = the maximum over the 5 ticks of max(|F_ax|, |F_lat|) of the noise-free force in port axes. This is exactly
    the cell stop's test quantity, before noise.
  - Logged as `f_peak_next` per step and in the pool.
- **WM output** (DECISIONS 32):
  - The output is [W (6), p] (7 columns). p uses the same head and loss as the wrench.
  - p is scaled by max(std p, 0.25 N).
- **Imagination force stop** (DECISIONS 33):
  - stop if max_k (p̂ + n_k) > 14.7 N, over k = 1..5 ticks.
  - n_k = −b_ep[z] + σ_F·N(0,1), the per-episode offset and noise on the insertion axis (insertion axis = tool −z).
  - The torque stop, reward, policy input and critic are unchanged.
- **Design change approved by Qingxin** (DECISIONS 42; evidence in Section 2):
  - The WM input gains W_obs_t, the noisy 6-axis reading at the start of the step (13 → 19-D).
  - In imagination, the WM gets its own imagined reading, which is the same input the policy sees.
- **Data fix** (DECISIONS 41):
  - The training pool now uses scripted presses U[2, 16] N (`data/piper_train_states_s13_press16.npz`, seed 20261214).
  - The normal pool (U[2, 8] N) never reaches the stop: its max p is 11.7 N.
- **Review and tests:**
  - 1 independent review; one real bug found and fixed (resume / `--init-wm` scale-shape guard).
  - Tests: 39 passed.
  - 2-round smoke, Cont + Cat: no crash or NaN.

## 2. Step 1 — offline peak check (held-out pool, `data/piper_check_s13_press16.npz`)
- **Held-out pool:** seed 20261299, presses U[2, 16] N, 153,600 rows, 1,662 trajectories, 505–508 cell-stop rows.
- **Check:** one-step prediction with the true history, using the same WM call as imagination. Script:
  `dreamin/scripts/piper_wm_peak_check.py`. Outputs: `results_piper_s13/peak_check_*.json`.

| WM (offline round 0) | input | training pool | recall ±2 | precision ±2 | p RMSE contact (N) | p̂ on stop rows (true 15.0 N) |
|---|---|---|---|---|---|---|
| Cont | 13-D | normal (presses ≤ 8 N) | 0.00 | – (no predicted stops) | 2.46 | 8.4 |
| Cont | 13-D | press-16 | 0.34 | 0.34 | 1.95 | 12.8 |
| Cat mp03 | 13-D | press-16 | 0.20 | 0.39 | 1.74 | 12.5 |
| Cont | 19-D (+W_obs_t) | press-16 | 0.73 | 0.83 | 0.76 | 14.8 |
| Cat mp03 | 19-D (+W_obs_t) | press-16 | 0.64 | 0.90 | 0.65 | 14.6 |
| Cont, 18k offline steps | 19-D | press-16 | **0.79** | **0.78** | 0.83 | 14.9 |
| Cat mp03, 18k offline steps | 19-D | press-16 | **0.78** | **0.86** | 0.66 | 14.8 |
| ceiling: true p plus the same tick-noise law | – | – | 0.96 | 0.94 | 0 | – |

**Root causes found:**
1. **Data.** The normal pool never reaches the stop, so the WM cannot extrapolate to 14.7 N.
2. **Hidden stiffness.** k_ep (3–6 N/mm) is not observable from pose and command alone.
   - The residual of the 13-D WM correlates −0.6 with k_ep.
   - A stand-alone probe network: 0.20 / 0.47 without the reading, 0.77 / 0.90 with W_obs_t.

**Remaining gap to 0.8:** about 0.7 N of peak error. This is consistent with what a single noisy reading cannot resolve
(per-episode offset up to ±0.41 N, plus noise).

**Decision:** Qingxin chose to launch at this level (DECISIONS 44), with 18k offline WM steps, and to watch the online
stop recall each round.

## 3. Step 2 — online rounds (`runs_piper_s13_nopenalty/`), stopped at Cont r13 / Cat mp03 r11 / Cat mp15 r10
**Columns:**
- success, force stop and torque stop: 96 sim online episodes per round;
- img: imagination rollouts of that round's PPO;
- stop recall / precision: one-step WM stop prediction (the HANDOFF 13 law) against the sim stop step on the policy's
  own episodes.

#### cont_mse_s0

| round | success | force stop (ax/lat) | torque stop | img success | img force stop | img torque stop | stop recall/prec exact | stop recall/prec +-2 | mean contact F (N) | sliding mm/ep | critic EV |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.00 | 0.02 (0.01/0.01) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00/- | 0.00/- | 3.2 | 42.2 | 0.00 |
| 1 | 0.02 | 0.03 (0.01/0.02) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00/- | 0.00/- | 2.5 | 42.7 | 0.00 |
| 2 | 0.03 | 0.01 (0.00/0.01) | 0.00 | 0.01 | 0.00 | 0.00 | 0.00/- | 0.00/- | 2.3 | 38.8 | 0.00 |
| 3 | 0.14 | 0.06 (0.06/0.00) | 0.00 | 0.03 | 0.00 | 0.00 | 0.50/0.23 | 0.50/0.31 | 3.6 | 51.2 | 0.86 |
| 4 | 0.06 | 0.17 (0.17/0.00) | 0.00 | 0.07 | 0.03 | 0.00 | 0.50/0.19 | 0.56/0.45 | 4.6 | 59.4 | 0.85 |
| 5 | 0.11 | 0.29 (0.29/0.00) | 0.00 | 0.09 | 0.25 | 0.00 | 0.32/0.36 | 0.46/0.76 | 7.4 | 57.5 | 0.81 |
| 6 | 0.11 | 0.31 (0.31/0.00) | 0.00 | 0.14 | 0.22 | 0.00 | 0.53/0.24 | 0.67/0.54 | 8.3 | 55.6 | 0.84 |
| 7 | 0.08 | 0.27 (0.26/0.01) | 0.00 | 0.14 | 0.22 | 0.00 | 0.50/0.20 | 0.50/0.38 | 8.4 | 66.0 | 0.86 |
| 8 | 0.11 | 0.40 (0.40/0.01) | 0.00 | 0.13 | 0.21 | 0.00 | 0.39/0.50 | 0.42/0.73 | 8.7 | 57.9 | 0.85 |
| 9 | 0.08 | 0.51 (0.51/0.00) | 0.00 | 0.13 | 0.30 | 0.00 | 0.24/0.39 | 0.29/0.61 | 9.2 | 57.2 | 0.85 |
| 10 | 0.21 | 0.39 (0.39/0.01) | 0.00 | 0.16 | 0.33 | 0.00 | 0.30/0.46 | 0.32/0.67 | 9.3 | 56.4 | 0.84 |
| 11 | 0.21 | 0.33 (0.33/0.00) | 0.00 | 0.13 | 0.23 | 0.00 | 0.19/0.35 | 0.28/0.53 | 8.8 | 64.4 | 0.86 |
| 12 | 0.24 | 0.36 (0.36/0.00) | 0.00 | 0.20 | 0.30 | 0.00 | 0.17/0.25 | 0.26/0.42 | 8.8 | 52.5 | 0.88 |
| 13 | 0.34 | 0.47 (0.47/0.00) | 0.00 | 0.34 | 0.36 | 0.00 | 0.04/0.13 | 0.07/0.20 | 9.9 | 43.2 | 0.89 |

#### cat_ar_mp03_s0

| round | success | force stop (ax/lat) | torque stop | img success | img force stop | img torque stop | stop recall/prec exact | stop recall/prec +-2 | mean contact F (N) | sliding mm/ep | critic EV |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.00 | 0.04 (0.01/0.03) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00/- | 0.00/- | 3.4 | 42.9 | 0.00 |
| 1 | 0.00 | 0.00 (0.00/0.00) | 0.00 | 0.00 | 0.00 | 0.00 | -/- | -/- | 2.6 | 48.8 | 0.00 |
| 2 | 0.03 | 0.00 (0.00/0.00) | 0.00 | 0.00 | 0.00 | 0.00 | -/- | -/- | 2.3 | 44.2 | 0.00 |
| 3 | 0.06 | 0.02 (0.01/0.01) | 0.00 | 0.01 | 0.00 | 0.00 | 0.00/- | 0.00/- | 2.6 | 56.5 | 0.79 |
| 4 | 0.10 | 0.09 (0.09/0.00) | 0.00 | 0.09 | 0.05 | 0.00 | 0.11/0.14 | 0.33/0.57 | 5.5 | 65.9 | 0.89 |
| 5 | 0.11 | 0.55 (0.55/0.00) | 0.00 | 0.23 | 0.33 | 0.00 | 0.13/0.50 | 0.15/0.64 | 9.3 | 41.8 | 0.82 |
| 6 | 0.07 | 0.76 (0.76/0.00) | 0.00 | 0.12 | 0.61 | 0.00 | 0.41/0.28 | 0.48/0.42 | 9.8 | 31.6 | 0.86 |
| 7 | 0.02 | 0.97 (0.97/0.00) | 0.00 | 0.17 | 0.71 | 0.00 | 0.30/0.32 | 0.32/0.45 | 9.9 | 17.9 | 0.85 |
| 8 | 0.05 | 0.94 (0.94/0.00) | 0.00 | 0.20 | 0.75 | 0.00 | 0.16/0.18 | 0.26/0.38 | 9.8 | 15.1 | 0.86 |
| 9 | 0.06 | 0.94 (0.94/0.00) | 0.00 | 0.20 | 0.77 | 0.00 | 0.23/0.54 | 0.26/0.82 | 9.2 | 12.1 | 0.90 |
| 10 | 0.03 | 0.97 (0.97/0.00) | 0.00 | 0.20 | 0.78 | 0.00 | 0.27/0.45 | 0.29/0.77 | 9.5 | 10.1 | 0.90 |
| 11 | 0.06 | 0.94 (0.94/0.00) | 0.00 | 0.22 | 0.77 | 0.00 | 0.22/0.44 | 0.29/0.76 | 9.7 | 10.9 | 0.89 |

#### cat_ar_mp15_s0

| round | success | force stop (ax/lat) | torque stop | img success | img force stop | img torque stop | stop recall/prec exact | stop recall/prec +-2 | mean contact F (N) | sliding mm/ep | critic EV |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.00 | 0.03 (0.01/0.02) | 0.00 | 0.00 | 0.00 | 0.00 | 0.33/1.00 | 0.33/1.00 | 3.3 | 43.3 | 0.00 |
| 1 | 0.00 | 0.00 (0.00/0.00) | 0.00 | 0.00 | 0.00 | 0.00 | -/- | -/- | 2.5 | 43.7 | 0.00 |
| 2 | 0.00 | 0.02 (0.00/0.02) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00/- | 0.00/- | 2.2 | 40.1 | 0.00 |
| 3 | 0.06 | 0.03 (0.03/0.00) | 0.00 | 0.01 | 0.00 | 0.00 | 0.00/0.00 | 0.00/0.00 | 3.1 | 60.6 | 0.91 |
| 4 | 0.07 | 0.08 (0.08/0.00) | 0.00 | 0.04 | 0.01 | 0.00 | 0.00/0.00 | 0.00/0.00 | 4.5 | 58.9 | 0.91 |
| 5 | 0.15 | 0.26 (0.26/0.00) | 0.00 | 0.13 | 0.23 | 0.00 | 0.12/0.27 | 0.12/0.36 | 8.1 | 53.2 | 0.85 |
| 6 | 0.10 | 0.78 (0.78/0.00) | 0.00 | 0.18 | 0.54 | 0.00 | 0.16/0.08 | 0.17/0.13 | 10.8 | 31.0 | 0.83 |
| 7 | 0.05 | 0.92 (0.92/0.00) | 0.00 | 0.22 | 0.65 | 0.00 | 0.23/0.25 | 0.32/0.44 | 11.4 | 15.5 | 0.85 |
| 8 | 0.03 | 0.94 (0.94/0.00) | 0.00 | 0.18 | 0.75 | 0.00 | 0.21/0.34 | 0.23/0.46 | 11.3 | 13.5 | 0.84 |
| 9 | 0.07 | 0.90 (0.90/0.00) | 0.00 | 0.20 | 0.77 | 0.00 | 0.21/0.26 | 0.24/0.39 | 10.9 | 14.8 | 0.84 |
| 10 | 0.03 | 0.97 (0.97/0.00) | 0.00 | 0.23 | 0.75 | 0.00 | 0.16/0.22 | 0.24/0.42 | 10.2 | 11.4 | 0.86 |

**Reading:**
- **Cont s0:**
  - Imagined force stops are within 2× of the sim from round 5 on (e.g. r12: 0.30 vs 0.36).
  - Imagined success matches the sim (0.13–0.20 vs 0.08–0.24). The 12.1 ghosting (imagined success 0.75–0.98) is gone.
  - Sim success rose 0.08 → 0.24 over rounds 9–12, and force stops fell 0.51 → 0.36.
- **Cat mp03 / mp15:**
  - The policy pressed into the stop: sim force stops 0.90–0.97 from round 7, success 0.02–0.10.
  - Imagination also predicted stops (0.65–0.78), and imagined success was 0.18–0.22, so the policy accepted the stop.
  - Root cause (Qingxin, HANDOFF 14): with the absorbing terminal r_T/(1−γ), a stop at the face cost about the same as
    failing slowly. This led to the Section 14 stop penalty.
- **Online one-step stop recall:** lower than offline (0.17–0.53 at ±2). The policy's own states differ from the scripted
  pool.

## 4. Dev selection and final evaluation
Not run: the runs were stopped for Section 14.
