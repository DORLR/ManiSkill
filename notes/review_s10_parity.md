# Review: Section 10 sim/imagination parity and data correctness (HEAD fe8fb39)

Scope: dreamin/blindins/piper_episode.py, piper_sim/insertion.py (f_true_mag), dreamin/blindins/action_limits.py,
dreamin/scripts/train_cam_dyna.py (imagination, online worker, offline loading, force telemetry),
dreamin/scripts/piper_collect_offline.py, dreamin/blindins/cat_wm.py / cont_wm.py (force target / output).

**Verdict: CLEAN (no blocker, no major).** Two minor points and two nits below.

## Verified (with evidence)

1. **f_mag_next is the noise-free |F| at the end of step t, on the dx row of step t, everywhere.**
   - Sim: `insertion.advance()` gives `f_true_mag = ||cell.last_force||` after the 5th tick (`last_force` is the contact
     impulse sum / dt, no Bota noise; noise is added only in `cell.bota()`). `PiperEpisode.step` stores it as
     `f_mag_next` in the same record as `x_next`.
   - Collector: `dx[t] = x_next - x` and `f_mag_next[t]` come from the same record (`_run_traj`).
   - Online worker: `f_mag_next[t] = rec["f_mag_next"]`; transitions push `dx = x[t0+1] - x[t0]` with `f = f_mag_next[t0]`
     (train_cam_dyna.py:759-760).
   - Offline: `extract_1step_transitions(..., f=z["f_mag_next"])` returns `f[t0]` with `dx[t0]` (cat_wm.py:897ff).
   - WM loss: cont_wm/cat_wm regress `f / f_scale` on those rows; imagination uses `wm.step(..., return_force=True)`,
     clamped at 0, for both the reward term (`- w_f * f_mag`, w_f = 0.02) and the stop (`f_mag > 14.7`).
   - Empirical (scratchpad s10_collect/pool.npz, 3 grasps, 4320 rows; and the 32-grasp s10smoke pool, 30720 rows):
     keys = x, xc, dx, t, traj, grasp, port, pin_mm, k_ep, u_cap, bota_sigma, mode, f_ax_next, f_true_ax_next,
     f_mag_next, fmax_ax, fmax_lat, strict_true, protocol, rot_lever_mm (no rule columns, matches the contract);
     t consecutive from 0 in every traj; max |x[t]+dx[t]-x[t+1]| = 3.5e-6 mm; f_mag_next >= |f_true_ax_next|
     everywhere; f_mag_next = 0 exactly on every free-air row (face_rel < -2); corr(f_mag_next[t], tick-max[t]) = 0.96
     vs 0.77 against tick-max[t-1] (no off-by-one); strict rows and stop rows occur only on the last row of a traj;
     terminal (success) rows are kept with their dx and f.
2. **Executed action parity (numpy vs torch).** 200k random actions (unclipped exploration, u up to 3 sigma), random
   x / cmd / eps / u_cap: `limit_action_np` vs `limit_action_t` max diff 1.8e-7 mm, translation norm <= 0.9 exactly;
   `apply_cmd_limits_np` vs `core.apply_cmd_limits` (per-env u_cap tensor) max diff 4.1e-6 mm (float32). Order is the same
   in both (limit -> box/lead cap -> step), the policy obs is x + eps in both, the obs normalisation is a policy buffer
   (shipped via state_dict to the worker), PPO keeps u_act in both.
3. **History construction.** Imagination start: hist_x = x0 repeated, hist_xc = x0 repeated, cmd = x0, matching the sim
   (cmd = x at reset) and `padded_wm_history`. Checked on the pool: for every traj, `padded_wm_history` rows t >= 3 equal
   `extract_1step_transitions` rows exactly (hx, hxc, cmd, dx, f; 4195/4195 rows, 0 mismatches); the online worker
   builds x[t0-3..t0], xc[t0-3..t0-1], cmd = xc[t0], identical to the offline extractor and to `wm.step(hx[:, -4:],
   hxc[:, -3:], cmd_new)` in imagination.
4. **Reward / termination in imagination** match 10.1/10.2: fail wins over strict; done step pays r_T / (1 - gamma)
   including the force term; force stop removes the +1; truncation bootstraps with `last_val * alive`.
5. **Integration.** The 3-grasp pool is insufficient for the trainer (it requires all 32 train grasps:
   `Train grasp ... missing`, `TrainStandoffSampler` n != 32), so it was skipped; ran instead on a copy of the complete
   32-grasp Section-10 pool (scratchpad s10smoke/train.npz, `complete: true`, `rules: none`):
   `--mode cont_mse_gru --seed 0 --rounds 1 --online-eps-per-round 8 --wm-members 2 --workers 4` plus
   `--wm-steps-r0 600 --wm-steps-online 200 --ppo-iters 2 --ppo-batch 256` (to stay < 10 min). Exit 0 in 28 s:
   R0 WM val_f_mae 0.17 N; 8/8 online episodes ok, 0 errors, force_tel computed (no contact in these 8 episodes, so
   RMSE / stop numbers None); img_F 3.73 N, contact rate 0.0011. Output in scratchpad rr_s10. Tests
   test_action_limits_metrics / test_wm_force / test_trainer_piper: 22 passed.

## Findings

### minor-1: offline pool never reaches the stop force; imagination's 14.7 N stop is learned from online data only
piper_collect_offline.py:73 (`PRESS_F_MIN, PRESS_F_MAX = 2.0, 8.0`). Both pools: max f_mag_next 10.9-11.0 N, 0 force
stops, 0 rows > 14.7 N. The R0 WM therefore has no target above ~11 N, and imagination's stop (`f_mag > 14.7`) can only
fire by extrapolation until the policy produces sim force stops online. Concrete consequence: early rounds may show
imagination force-stop rate ~0 while sim online is > 0, i.e. the 10.5 "imagination within x2 of sim" gate can fail for
data reasons, not code. Conforms to 10.4 ("same size and mix"; the rule era never pressed above 3 N either), so no
change requested; worth stating in the morning report next to the gate numbers.

### minor-2: sim and imagination stop on different quantities (spec-conformant)
insertion.py:275 vs train_cam_dyna.py:431. Sim stops when any of 5 ticks has noisy |F_ax| or |F_lat| > 14.7 N;
imagination stops on the predicted noise-free end-of-step |F| > 14.7 N. Measured gap on 3506 contact rows:
tick-max minus end |F|: p50 +0.2 N, p90 +2.1 N (+0.95 N at |F| >= 8 N); tick-max exceeds end |F| on 75 % of rows.
So for the same trajectory the sim tends to stop slightly earlier than imagination. Exactly as written in 10.1; the
10.5 stop-agreement metric (force_telemetry, ±2 steps) is the right place to see it. No action.

### nit-1: force head not gated in free space
cat_wm.py:784-787 / cont_wm.py:438-439. dx is replaced by the linear model when face_rel < -FREE_SPACE_GATE_MM, but the
force output is still the regression head, while the sim |F| there is exactly 0. The head is trained on free rows
(workspace mask down to -40 mm), so the residual is small (val_f_mae 0.17 N overall), costing ~0.02 x residual per step.
Not a rule question worth changing; noted for parity completeness.

### nit-2: IK-failure hold and the first 3 padded steps exist only on one side (pre-existing)
Sim IK failure -> cmd_exec = x (2 holds in 8 online episodes) has no imagination counterpart; WM training rows need
t0 >= 3, so the padded start histories imagination uses are never in the training set (the start is 25-35 mm in free
air where the dx gate applies, so only the force head sees them; see nit-1). Pre-existing, unchanged by Section 10.
