# REPORT — HANDOFF Section 13 (WM predicts the per-step peak force), 2026-12-15 (Toronto)

Status: IN PROGRESS. The last update time is at the bottom of the file.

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

## 3. Step 2 — Cont s0 round by round (`runs_piper_s13/cont_mse_s0`)
(filled in as rounds finish)

## 4. Cat mp03 / mp15, dev selection, final evaluation
(pending)
