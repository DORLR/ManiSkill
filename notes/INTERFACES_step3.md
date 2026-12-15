# Step 3 interfaces (integrator: main session). Sub-agents MUST meet these and MUST NOT edit files they do not own.

Repo root `R = /mnt/storage3/qingxin/dreamin_piper`. Python: `R/envs/wmins_piper/bin/python`.
Run code with `PYTHONPATH=R:R/dreamin` (packages `piper_sim`, `blindins`). `dreamin/` = verbatim DreamIn v2 copy
(commit e3f15c2) being ported; `git diff e3f15c2 -- dreamin/` shows every port change.

## Already done (owned by the integrator; read, import, do not edit)
- `piper_sim/cell.py` PiPER cell physics (validated, notes/gate_report.md). Delay U[0,40] ms (Qingxin decision).
- `piper_sim/insertion.py`: `PiperInsertion` (one per worker process; caches one articulation per port),
  `EpisodeSpec`, `sample_episode_spec(rng, port, hole_yz_m, eps, u_cap, xg0=None, seed=None)` (start box, grasp
  jitter, cell params, k_ep U[3,6]), `register_port_spec(name, spec)`, `SCALE`, `FORCE_STOP_N`.
  `env.reset(spec)` -> x0 (mm, lever-mm, from joint readings); `env.pin_mm`; `env.truth()`; `env.force_port()`.
- `dreamin/blindins/contact_rules.py`: rules numpy + torch (`limit_action_np/_t`, `apply_rules_np/_t`,
  `RuleStateNP`, `init_rule_state_t`, `f_hat_np/_t`, `apply_cmd_limits_np`), constants (F_STOP_N 14.7,
  STRICT_HOLD_STEPS 10, ...).
- `dreamin/blindins/piper_episode.py`: `PiperEpisode(env, spec)`; `.step(a_mm)` applies limit -> rules -> cmd limits
  (BOX around g, u_cap) -> IK -> 5 ticks; returns a record dict (x, cmd_exec, a_exec, f_ax, f_hat, f_ax_next,
  f_true_ax_next, fmax_ax, fmax_lat, rule1, rule2, touch_set, entered, strict_true, held, success, fail_force, ...);
  attributes `.x .cmd .done .success .fail_force .held .t .ik_fails .pin_mm .k_ep .eps .u_cap`. `a_mm` is the policy
  action in mm (= u * act_scale); the step does the 0.9 mm norm limit itself.
- `dreamin/blindins/piper_grasps.py`: `load_split_grasps()` -> {"train"(32), "dev"(9), "test"(12)} records with
  grasp, port, port_id, gid, split, episode_seed, hole_yz_m.
- `dreamin/blindins/core.py`: ACT_SCALE = [0.9,0.9,0.9,.08,.08,.08]; `XG0_AX_RANGE_MM=(-35,-25)`,
  `XG0_LAT_HALF_MM=2`; `RewardCfg.terminal_bonus` ("remaining"|"none"), `RewardCfg.retreat_penalty` (0.0).
- `dreamin/blindins/cat_wm.py`, `cont_wm.py`: the 6-D cond is gone. The old `cond` argument slot is now an "extra"
  input of width `extra_dim` (constructor arg, default 0 -> 13-D input). Every caller passes a `(N, 0)` float32
  array/tensor where `cond` used to go (`TransitionBank(cap, cond_dim=0, ...)`). `use_free_space_gate` must be False
  (constructor raises otherwise). The A_lin/B_lin anchor stays, used only for r_pred in the reward.

## Offline dataset format (collector writes, trainer reads) - `data/piper_train_states.npz`
Keys: `protocol` = "dreamin_piper_v1" (0-d str), `rot_lever_mm` = 17.0, and per row (one row per step t of a
trajectory; row t holds the state BEFORE step t): `x` (N,6) f32, `xc` (N,6) f32 = executed command of step t (post rules
/limits/IK-hold), `dx` (N,6) = x[t+1]-x[t], `traj` (N,) int32 global trajectory id, `t` (N,) int16, `grasp` (N,) int16
gid, `port` (N,) int8 port id, `pin_mm` (N,) f32, `k_ep` (N,) f32, `u_cap` (N,) f32, `f_ax` (N,) f32 (Bota axial
reading used by the rules at step t), `f_hat` (N,) f32, `f_ax_next`, `f_true_ax_next`, `fmax_ax`, `fmax_lat` (N,) f32,
`rule1`, `rule2`, `touch_set`, `entered`, `strict_true` (N,) bool, `mode` (N,) int8 primitive id. No `cond` key.
Plus `<out>_meta.json` with `complete: true`, protocol, counts, act_scale, box, u_cap_range, rule-fire rates, force
stats, timing.

## Online transitions (worker -> trainer), same as v2 but cond = (n, 0).

## Resource rules for every sub-agent (Section 0 of HANDOFF; caps are shared by all agents together)
- Only short tests. Each agent: <= 4 CPU threads (`OMP_NUM_THREADS=4`, Pool workers <= 4), `nice -n 19`, inside
  `systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0`. GPU: only `CUDA_VISIBLE_DEVICES=0`, < 4 GB,
  only if needed. Never touch processes you did not start. Write only under R (storage3). Do not git commit.
- No change to the model, reward, rules or success criterion beyond HANDOFF_dreamin_piper.md. If something seems
  to need one, stop and report it instead.

## CHANGE 2026-12-15 ~00:45 (Handoff Section 7, Qingxin): imagination force formula
`F_hat_t = k_ep * max(0, c_t,ax + L) * 1[not entered]` (c = current executed axial command, L = pin_mm, entered =
rule state BEFORE this step's update). New signatures: `f_hat_t(x, cmd, pin, k, entered)`, `f_hat_np(x, cmd, pin, k,
entered)`; helpers `entered_t(x_ax, st)` / `entered_np(x_ax, st)`. PiperEpisode logs `f_hat` with the new formula.
Acceptance check (smoke, sim rollouts): per rule (rule 2: F>=3 & not entered; rule 1: F>=1 & not entered), decide
from the sim force and from F_hat on the same steps: recall (true fires also fired by F_hat) and precision (F_hat fires
also fired by true); pass if both >= 0.8 for both rules; count a fire within +-2 steps as matched and also report
exact-step numbers.

## CHANGE 2026-12-15 ~01:30 (HANDOFF 7.4 + Qingxin answers A/B/C) - supersedes the 00:45 block
- Rules (sim = imagination = real): `apply_rules_np(a, f_ax, x_ax, st, xg_ax)` / `apply_rules_t(a, f_ax, x_ax, st, xg_ax)`.
  entered = (z_touch set and x_ax - z_touch >= 2) OR xg_ax >= -6 mm (xg_ax = x_ax + eps_ax). Touch registration needs
  two consecutive steps with F >= 1 N (z_touch = position of the first); a single F >= 3 N registers at once.
  New rule state field `pend` (RuleStateNP.pend; torch state dict key "pend"). `entered_np/_t(x_ax, st, xg_ax)`.
- Imagination force: alignment latch `hole_latch_t(latch_prev, past_prev, x, pins_yz_mm(B,P,2), pin_mask(B,P),
  pin_mm) -> (latch, past, bottom_blocks)`; init latch=False, past = x0_ax > -L. Per step (pre-step state x_t):
  latch, past, al = hole_latch_t(...x_t...); F_hat = f_hat_t(x_t, cmd_t, pin, k, entered_t(x_t_ax, st, xg_t_ax), al).
  Stop after the WM step: update the latch with xn (this updated latch IS the next step's pre-step latch, update once
  per state), fail = f_stop_t(cmd_exec, pin, k, al_next) > 14.7 (NO entered factor).
  numpy twins: hole_latch_np, f_stop_np, f_hat_np(x, cmd, pin, k, entered, aligned).
- Pin layout per port for imagination: `[[1000*v for v in p.center_yz_m] for p in port_spec(port).pins]` (mm, plug
  frame), padded to P=4 with a mask.
- PiperEpisode records now also carry `aligned` (bottom_blocks) and `f_stop_hat`. Offline npz adds keys `aligned`
  (bool) and `f_stop_hat` (f32).

## SECTION 9 + 9.7 CONTRACT (2026-12-15 ~06:30) — supersedes every earlier rule / F_hat / bonus block above
Done by the integrator (HEAD): `blindins/contact_rules.py` (R1/R2 only) and `blindins/piper_episode.py`.
- Rules: `apply_rules_np(a, f_ax, x_ax, st)` / `apply_rules_t(a, f_ax, x_ax, st)`; state RuleStateNP(retreating, x_end) /
  torch dict {"retreating", "x_end"} from `init_rule_state_t(B, device)`; flags {rule1, rule2, r2_fire}.
  Constants F_R1_N 1, F_R2_N 3, RETREAT_CLEAR_MM 1.5, RETREAT_STEP_MM 0.9, TRANS_STEP_MAX_MM 0.9, F_STOP_N 14.7.
  Gone: z_touch, pend, entered, alignment, latch, F_hat, f_stop, STRICT_HOLD_STEPS, NEAR_SEAT, F_HAT_ALIGN_TOL.
- PiperEpisode: success = strict TRUE pose at the end of the step (no hold); force stop wins. Record keys: t, x, cmd_prev,
  cmd_exec, x_next, a_policy, a_exec, f_ax (reading used by the rules = end of previous step), f_ax_next (reading at the
  end of this step), f_true_ax_next (noise-free), fmax_ax, fmax_lat, f_true_max, rule1, rule2, r2_fire, strict_true,
  depth_left_mm, lateral_mm, angle_deg, success, fail_force. Attribute `bota_sigma` (per-episode noise sd, N).
- WM force output (owner: WM agent; files cat_wm.py, cont_wm.py):
  * target of transition row t = `f_true_ax_next[t]` (noise-free axial force at the end of step t, N).
  * `TransitionBank.push_np(hx, hxc, cmd, cond, pin, dx, f, round_id=..., ...)`; `sample()` returns
    (hx, hxc, cmd, cond, pin, dx, f). `state_dict_cpu` includes f.
  * transition extraction from an offline npz returns f alongside dx (same rows).
  * `loss_member_batches` takes 7-tuples, adds MSE on f / F_SCALE (force scale stored in the bundle; set by
    `set_force_stats(sd)` from the offline data); info gets "f_mse".
  * `step(hist_x, hist_xc, cmd, cond, pin, min_p=..., return_mi=False, return_force=False)`: with return_force the last
    returned element is f_next (B,) in N, noise-free, from the SAME member choice as dx (Cont: TS1 member; Cat: member mean
    of the regression output).
  * `predict_force(hist_x, hist_xc, cmd, cond, pin)` -> (B,) member-mean force, N (for the 9.5 one-step check).
- Force agreement metric (owner: collector agent, new module `blindins/force_agreement.py`):
  `rule_fire_agreement(f_true_reading, f_pred_noisy, tol=2) -> dict` per rule (R1 >= 1 N, R2 >= 3 N): n_true, n_pred,
  recall/precision exact and +-tol; `merge_agreement(list)`, `agreement_rates(tot)`. Used by the collector check script,
  the trainer (online episodes) and eval. Prediction "with noise" = WM force + N(0, bota_sigma_episode).
- Policy (9.7; owner: policy agent; files core.py, gru_policy.py, piper_eval.py, closed_loop_spiral.py if needed):
  obs per step = x_g = x + eps (6 numbers, goal frame), normalised as v2 (running mean/std over the 6 dims), GRU 192,
  action 6 (ACT_SCALE unchanged). `BlindGRUPolicy(hidden_dim=192)` takes (B, 6) per step. Coverage / cmd / da features
  and their builders are deleted. core.RewardCfg: delete terminal_bonus and retreat_penalty fields.
- Trainer (owner: trainer agent; train_cam_dyna.py, tests/test_trainer_piper.py): imagination with WM force + noise
  (sigma_ep ~ U[0.1, 0.4] per env), F_0 = N(0, sigma) free-air reading, rules on F_t, stop if noisy F_t+1 > 14.7 N,
  success if strict at the end of the step, both -> failure; terminal reward r_T / (1 - gamma) on the done step
  (r_T = v2 per-step reward of that step); truncation at H bootstraps as v2. Critic: privileged input unchanged (25-D);
  its observation input becomes the 6-D policy obs.
- Correction (review S9-04): policy / critic observation normalisation uses fixed statistics set once with the v2 rule
  (column mean / std, std < 1e-2 -> 1), not running statistics. Offline npz keys (collector, Section 9): x, xc, dx, t,
  traj, grasp, port, pin_mm, k_ep, u_cap, f_ax, f_ax_next, f_true_ax_next, bota_sigma, fmax_ax, fmax_lat, rule1, rule2,
  r2_fire, strict_true, mode, protocol (no f_hat / touch_set / entered / aligned / f_stop_hat).

## SECTION 10 CONTRACT (2026-12-15) — supersedes the Section 9 contract's rule / force-agreement parts
Done by the integrator: `blindins/action_limits.py` (replaces contact_rules.py: limit_action_np/_t, apply_cmd_limits_np,
TRANS_STEP_MAX_MM 0.9, F_STOP_N 14.7; NO rules), `piper_episode.py` (no rules), `piper_sim/insertion.py` advance()
returns "f_true_mag" = noise-free |F| (vector magnitude) at the last tick.
- PiperEpisode record: t, x, cmd_prev, cmd_exec, x_next, a_policy, a_exec, f_ax_next, f_true_ax_next, f_mag_next
  (noise-free |F| at the end of the step = reward force and WM target), fmax_ax, fmax_lat, f_true_max, strict_true,
  strict_enc, depth_left_mm, lateral_mm, angle_deg, success, fail_force. No rule1/rule2/r2_fire/f_ax.
- Offline npz: same as before minus rule1/rule2/r2_fire, plus `f_mag_next`. WM force target = `f_mag_next`.
- Reward (10.2): r_t = r_t(v2) - 0.02 * |F|_t (|F|_t = noise-free magnitude at the end of step t; imagination = WM
  prediction, no noise). Terminal r_T / (1 - gamma) incl. the force term; force-stop r_T without the strict +1.
  core.RewardCfg gets `w_f = 0.02`.
- Imagination stop (10.1): predicted |F|_t+1 > 14.7 N (no noise) -> failure.
- 10.5 metrics (owner: collector/eval agent, module `blindins/force_metrics.py` replacing force_agreement.py):
  `stop_agreement(stop_true (T,), f_pred (T,), thr=14.7, tol=2)` recall / precision exact and +-tol (per sequence,
  mergeable), `contact_rmse(f_true, f_pred, min_f=1.0)`, `sliding_mm(x, f_mag, min_f=1.0)` = lateral travel (y,z) of x
  while |F| >= 1 N, `mean_contact_force(f_mag, min_f=1.0)`.

## SECTION 12 CONTRACT (2026-12-15) — policy observation = [x_g (6), F_obs (1)]
Done by the integrator: `insertion.advance()` returns "f_obs" = |noisy Bota vector| at the last tick (noise
N(0, sigma_ep^2 I3), sigma_ep = spec.params.bota_sigma ~ U[0.1, 0.4]); PiperEpisode keeps `self.f_obs` (initial value =
one noisy free-air reading at reset) and records "f_obs" (input of step t) and "f_obs_next".
- Policy input at step t: obs_t = [x_t + eps, F_obs_t] (7-D). F_obs_t = reading at the end of step t-1 (t = 0: reset
  reading). Normalisation: dims 0..5 as v2 (fixed stats from the first imagined rollout, `set_stats`), dim 6 = F_obs /
  f_scale (the WM bundle's force scale), stored in the policy (buffer) and the checkpoint. GRU 192, action unchanged.
- Imagination: per imagined episode sigma_ep ~ U[0.1, 0.4]; F_obs_0 = |n| (start in free air); after each WM step
  F_obs_t+1 = |F_hat_t+1 * e_ax + n|, n ~ N(0, sigma_ep^2 I3), F_hat = WM noise-free |F| clamped at 0
  (= sqrt((F_hat + n1)^2 + n2^2 + n3^2)). No thresholds / overrides from F_obs anywhere.
- Critic unchanged (its observation part stays the 6-D x_g; privileged input unchanged).
- Eval / online worker: obs = [x + eps, ep.f_obs]. Checkpoint guard: GRU input dim 7.
- Scripted baseline (straight_push) uses obs[..., :6] only.
- Offline npz: add `f_obs_next` (collector) for the record; WM training unchanged.

## SECTION 12.1 CONTRACT (2026-12-15) — policy observation = [x_g (6), W_obs (6)]; replaces F_obs of Section 12
Done by the integrator (piper_sim/cell.py, insertion.py, blindins/piper_episode.py):
- W = 6-axis wrench (Fx, Fy, Fz, Mx, My, Mz) on the tool side at Ramy's tool point (URDF link `tool`, rigid, upstream of
  the hidden compliance chain) in the tool link's axes (= braid force_sensor._at_tool). Insertion axis = tool -z
  (pressing gives Fz < 0). Torque about the tool point from the contact points.
- Sensor model: W_obs = W_true + b_ep + n_t; n_t ~ N(0, diag(sigma_F^2 I3, sigma_M^2 I3)) per tick, sigma_F ~ U[0.1,0.4]
  N per episode (spec.params.bota_sigma), sigma_M = 0.038 m * sigma_F (cell.BOTA_SIGMA_M_PER_F, ratio of Ramy's tare
  spreads); b_ep = spec.params.bota_offset (6): force U[-0.41, 0.41] N, torque U[-0.026, 0.026] N m per axis.
- Stops (cell): any tick on the noisy reading: |F_ax| or |F_lat| (port axes) > 14.7 N, or |M| > 1.91 N m
  (cell.TORQUE_STOP_NM). advance() returns w_obs (last tick), w_true (noise-free, last tick), tmax, stop_force,
  stop_torque, stop; f_true_mag = |W_true[:3]| (reward force, unchanged).
- PiperEpisode: self.w_obs (reset reading, free air = b_ep + n); record keys w_obs (input of step t), w_obs_next,
  w_true_next (6), tmax, fail_force_only, fail_torque, fail_force (= any stop), f_mag_next (= |w_true_next[:3]|).
  f_obs / f_obs_next are gone.
- WM: force head outputs the noise-free wrench W (6) in the tool frame (target `w_true_next`), replacing |F|;
  per-channel scale w_scale (6,) = std of W_true per channel on the offline pool (bundle key), loss = MSE on W/w_scale.
- Imagination: per episode sigma_F ~ U[0.1,0.4], sigma_M = 0.038 sigma_F, b_ep as above; W_obs_0 = b_ep + n (free
  air); W_obs_t+1 = W_hat_t+1 + b_ep + n. Reward unchanged: -0.02 * |W_hat[:3]|. Stops: |W_hat[:3]| > 14.7 N (force,
  as Section 10) OR |W_hat[3:]| > 1.91 N m (torque) -> failure; both with strict -> failure, r_T without +1.
- Policy: obs 12-D [x+eps, W_obs]; dims 0..5 v2 stats; dims 6..11 = W_obs / w_scale (per channel, from the WM bundle,
  stored as a buffer in the policy / checkpoint). Critic unchanged (6-D x_g + privileged). No thresholds on W anywhere
  except the two cell stops.
- Collector npz: w_obs_next (6), w_true_next (6), tmax, fail_torque; f_mag_next kept (= |w_true_next[:3]|).
- Telemetry / eval add: per-channel WM wrench RMSE on contact steps (|F| >= 1 N), torque-stop rate (sim, imagination,
  eval), force-stop rate, mean contact |F|, sliding, v_ev, success — per round.
