# Review of Section 12.1 (commits 6b1fc98 + 35a291e), 2026-12-15

Scope: correctness only (crash / NaN / sim-vs-imagination mismatch) ahead of the unattended launch.

## Verdict: CLEAN (no blocker, no major)

## Checked and consistent
- Frame / sign: sim `cell.wrench_tool` = tool-side contact force and torque about the URDF `tool` point, rotated into
  tool axes (piper_sim/cell.py:365-372); `force_port_from` maps back to port axes with the old sign
  (insertion.py:243-246). Smoke pool (s121smoke/train.npz, 30,720 rows, 3,665 contact rows): Fz mean -4.09 N on
  contact, corr(Fz, f_true_ax) = -0.99999, `f_mag_next == |w_true_next[:3]|` (max diff 1e-6). WM target, imagination
  reading, stops and reward all work on that same tool-frame vector, so no frame conversion is needed anywhere.
- Sensor law: core.sample_wrench_sensor / imagined_w_obs use the cell's own constants (imported from piper_sim.cell)
  and the same form as cell.sample_params + wrench_tool: sigma_F ~ U[0.1,0.4], sigma_M = 0.038 sigma_F, b_ep
  U[+-0.41 N]/U[+-0.026 N m], one noise draw per reading. Pool check of W_obs - W_true on free rows: std 0.35 N /
  0.018 N m, as expected from that law (0.355 / 0.018).
- Timing: PiperEpisode.w_obs = reset reading (reset_joints zeroes last_force -> b_ep + n), then the last-tick reading
  of each step (piper_episode.py:35, 85); imagination W_obs_0 = b_ep + n, then W_hat + b_ep + n of the step, finished
  envs frozen with a (B,1) mask (train_cam_dyna.py collect_imagined_rollout). Worker and piper_eval build
  [x + eps, ep.w_obs] identically.
- Stops / terminal: imagination fail = |W_hat[:3]| > 14.7 OR |W_hat[3:]| > 1.91; success masked by fail; strict +1
  removed on stop; r_T/(1-gamma) as before. Sim: per tick on the noisy reading, port-axis ax/lat 14.7 N, |M| 1.91.
- Normalisation: policy w_scale buffer = WM bundle w_obs_scale (std W_obs on train-grasp pool rows) set once in
  set_stats, saved in the state dict; worker loads the policy state dict strict; piper_eval guards w_scale (6,) > 0.
  Offline loading checks w_true_next / w_obs_next shape (N,6) and finiteness; resume checks obs/limit consts, policy
  input dim 12 and both WM scales; TransitionBank/extract_1step_transitions enforce (N,6).
- No stale f_scale / f_obs references outside tests (only piper_sim/validation/replay.py uses cell.bota(), unrelated).

## Minor / notes (not blocking)
1. Imagination force stop is on |W_hat[:3]| (norm) at the last tick, the sim on max over 5 ticks of |F_ax| or |F_lat|
   of the noisy reading. Documented (DECISIONS 21, "as before" from Section 10), not new; the stop-agreement telemetry
   reports it.
2. Torque stop never trips in the smoke pool (tmax max 0.216 N m vs 1.91; contact |M| p99 0.11 N m), so the
   torque-stop path is untested on real data; it is covered by unit tests only.
3. Policy W input is not mean-centred and contact Fz reaches ~ -14.7 / 1.55 ~ -9.5 in normalised units, torque up to
   ~0.2 / 0.018 ~ 11. Finite, no NaN risk; just large inputs to the GRU (by design, DECISIONS 25).
4. Gate-0 policy diagnostic runs a policy whose w_scale may still be the default ones before set_stats (diagnostic
   only, does not affect training).

## Tests run
test_policy_obs, test_wm_force, test_action_limits_metrics, test_trainer_piper: 35 passed (single-threaded, 51 s).
