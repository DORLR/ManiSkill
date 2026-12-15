# REPORT — HANDOFF Sections 14 / 14.1 (stop penalty; imagined stop on the imagined reading), 2026-12-15 (Toronto)

Status: IN PROGRESS. The last update time is at the bottom of the file.

## 0. Design in force (Qingxin)
- **Policy input:** [x_g, W_obs].
- **WM input:** [x, face_rel, u_now, W_obs_t] (19-D, DECISIONS 42).
- **WM output:** dx (6) + the next noise-free wrench W (6). No peak output (14.1).
- **Imagined cell stop (14.1):**
  - The imagined reading W_obs_next = Ŵ + b_ep + n is tested against the cell limits:
    - force: |F_ax| or |F_lat| > 14.7 N, with F_ax = −Fz and F_lat = |(Fx, Fy)|;
    - torque: |M| > 1.91 N·m. This is the norm, as the sim cell tests it (DECISIONS 46).
  - It is the same reading the policy and the WM receive next.
- **Rewards (14):**
  - cell-stop terminal: r_T/(1−γ) − 1/(1−γ), i.e. 100 lower at γ = 0.99;
  - success terminal and time-limit truncation: unchanged.
- **Pool:** `data/piper_train_states_s13_press16.npz` (scripted presses up to 16 N). Offline WM: 18k steps.
- **Runs:** seed 0 only: cont_mse_s0, cat_ar_mp03_s0 and cat_ar_mp15_s0, together, sharing 32 threads (3 runs × 9
  sim workers).
- **Comparison runs, archived:**
  - `runs_piper_s13_nopenalty/` — Section 13 (peak output, no stop penalty), stopped at Cont r13. See
    `notes/REPORT_s13.md`.
  - `runs_piper_s14_peak/` — Section 14 with the peak output, stopped at round 1 when 14.1 arrived.
- **Tests:** 41 passed.

## 1. Offline stop check (held-out pool `data/piper_check_s13_press16.npz`, 505 stop rows)
- **Method:** one-step WM with the true history, using the same WM call as imagination. Recall and precision of the
  predicted stop against the cell's stop step.
- **Outputs:** `results_piper_s14/stop_check_s141_*_r0.json` (14.1) and
  `results_piper_s13_nopenalty/peak_check_wobs18k_*_r0.json` (13.1).

| WM (offline round 0, 19-D input, 18k steps) | stop law | recall ±2 | precision ±2 | recall exact | precision exact |
|---|---|---|---|---|---|
| Cont | 13.1: peak output p̂ + 5-tick noise | 0.79 | 0.78 | 0.73 | 0.47 |
| Cat mp03 | 13.1: peak output p̂ + 5-tick noise | 0.78 | 0.86 | 0.75 | 0.59 |
| Cont | **14.1: imagined reading Ŵ + b + n** | **0.60** | **0.84** | 0.51 | 0.54 |
| Cat mp03 | **14.1: imagined reading Ŵ + b + n** | **0.54** | **0.95** | 0.49 | 0.65 |
| Cont | 14.1 law on the noise-free Ŵ | 0.57 | 0.84 | 0.49 | 0.54 |
| ceiling for 14.1: the TRUE end-of-step W + b + n | | 0.70 | 0.99 | 0.67 | 0.88 |
| ceiling for 13.1: the true peak + 5-tick noise | | 0.96 | 0.94 | 0.96 | 0.76 |

**Reading:**
- The 14.1 law is more precise but misses more stops. Recall is 0.54–0.60, against 0.78–0.79 for the peak law.
- **Its ceiling is a recall of 0.70.** Even a perfect prediction of the end-of-step wrench misses about 30 % of the cell
  stops. Those stops are intra-step peaks, or noise excursions over the 5 ticks, that the single end-of-step reading
  does not see.
- WM error on contact |F| is 0.92 N (Cont) and 0.73 N (Cat).

## 2. Online rounds (`runs_piper_s14/`)
(filled in as rounds finish)

## 3. Dev selection and final evaluation
(pending)
