# Review S9: sim / imagination / real parity, off-by-one, privileged leaks (HEAD 2cb3202)

Scope: HANDOFF Sections 9 and 9.7. Code: blindins/{contact_rules,piper_episode,force_agreement,gru_policy,core,cat_wm,cont_wm}.py,
scripts/{train_cam_dyna,piper_collect_offline,piper_eval,piper_wm_force_check}.py. All findings below are verified by code
reading and, where stated, by the replay run.

## Replay test (item 3)

- Collector run as requested: `piper_collect_offline.py --limit-grasps 1 --trajs-per-grasp 4` ->
  `/mnt/storage3/qingxin/tmp/claude-1000/s/416167843052/scratchpad/rev_s9/c.npz` (480 rows, 5 trajectories).
- Replay script: `/mnt/storage3/qingxin/tmp/claude-1000/s/416167843052/scratchpad/rev_s9/replay.py`.
  - Part A (npz): R1 / R2 / r2_fire flags rebuilt with `apply_rules_t` from `f_ax[t]` and `x[t,0]`: 480 rows, **0 flag
    mismatches**. The reading chain `f_ax[t] == f_ax_next[t-1]` holds on every row: 0 mismatches.
  - Part B (in process, full `ep.log`, 2 grasps x 12 trajectories, 27 episodes, 2880 steps, 72 R2 fires, 306 retreat
    steps, 58 R1 steps): torch path in imagination order (`limit_action_t` -> `apply_rules_t(F_t, x_t,ax)` ->
    `core.apply_cmd_limits`) vs the sim: **0 mismatches** in executed actions, 0 in flags, 0 in executed commands
    (0 IK fails), 0 reading-chain breaks.
  - Termination in imagination order (end-of-step reading > 14.7 N, `strict_pose(x_next)`): no force stop occurred
    (0 / 0). Success: the sim ended 6 episodes on the strict TRUE pose; `strict_pose(x_next)` (the quantity imagination
    tests) was False on **2 of those 6 terminal steps** (see P1).

Checked and consistent (no finding): F_0 (sim: `last_force` zeroed at `reset_joints`, so a noise-only reading; imagination
`sigma * randn`); F_t used at step t = reading at the end of step t-1 in sim, worker, eval, collector and imagination;
retreat end test before the fire test, start `x - 1.5`, `x <= x_end` in both backends; the noise is N(0, sigma_ep^2) per
env and drawn once per step (axial component of isotropic Bota noise has the same sd); Cont force from the same TS1 member
as dx, Cat force = member mean; WM force target row t = `f_true_ax_next[t]` (noise-free, end of step t), matching
`f_wm` used as F_{t+1}; WM window hx = x[t-3..t], hxc = cmd[t-3..t-1], cmd = executed command of step t in extraction,
online worker, `wm_force_rule_check` (padding with x_0, cmd_0 = x_0, same as `TrainStandoffSampler`) and
`piper_wm_force_check`; the WM force output depends only on x_t and cmd_t (13-D input), so padding cannot change it;
frozen envs keep x / cmd / reading / rule state / histories; done step paid `r_T / (1 - gamma)`, GAE cuts at `done`,
H-bootstrap only for alive envs; `step_blind` and `forward_seq` are the same recurrence from h = 0.
Leaks: policy input is x_g (6) only (worker, eval, imagination); critic = x_g (6) + 25-D priv `[x, eps, cmd, fr, lat,
tilt, u_cap, in_hole, strict_now(x), mi]`, no force, no rule state; WM input `[x, face_rel, u_now]` = 13-D, no force.
Offline npz from the collector holds train grasps only (guard in `_collect_job`), `is_test` / `assert_test_split_integrity`
in training, online worker asserts train gid; no dev/test data path into WM, PPO or stats found.

## Findings

| id | severity | file:line quote | problem | failure scenario | minimal fix |
|---|---|---|---|---|---|
| P1 | major | `train_cam_dyna.py:434` `succ_t = strict_pose(xn_new, pin) & ~fail_t` vs `piper_episode.py:159` `self.success = bool(tr["strict"]) and not self.fail_force` | Success is tested on different quantities: sim / eval / worker use the TRUE plug pose (`env.truth()`, HANDOFF 9.2), imagination uses the WM-predicted ENCODER pose x (the WM is trained on `observe()`). They differ by the hidden compliance / encoder effects. | Replay: on 2 of 6 sim success steps `strict_pose(x_next)` is False, e.g. x_next = (-1.343, -0.973, 0.191, ...) while true depth 1.112 mm, lateral 0.60 mm. Imagination keeps running (and pays the per-step reward, not r_T/(1-gamma)) where the sim terminates with success; the absorbing terminal reward and episode length differ between the two worlds. Also `strict_now` in the critic priv and the +1 bonus are on encoder x. | Decision for Qingxin (spec says "true pose"; imagination has none): either test success on the observed x in the sim / eval as well, or give the WM a success output trained on `strict_true`. No patch here. |
| P2 | major | `cat_wm.py` `extract_1step_transitions`: `step_ok = (traj[:-1] == traj[1:]) & (t_i64[1:] == t_i64[:-1] + 1) & ...`, `dx = (x[starts + 1] - x[starts])` (used by `train_cam_dyna.py:1273`) | Offline extraction needs row t0+1 of the same trajectory, so the LAST step of every collector trajectory is dropped. Under 9.2 the episode ends on the success / force-stop step, so exactly those terminal transitions (entering the strict pose, force > 14.7 N) never reach the offline WM fit. The npz already stores `dx` and `f_true_ax_next` for that row. | Verified on c.npz: 480 rows / 5 trajs -> 460 transitions (= 480 - 3x5 - 5); the only strict row (the success step) is excluded. The WM's offline force and dx targets never contain a strict-entering step or a force-stop step; only the online bank (worker keeps `x_traj[T_ep]`) has them. | In `extract_1step_transitions` take `dx` from the npz `dx` column (or `x_next`) and require only rows t0-3..t0 to be consecutive / valid, so the terminal row is kept (keep the workspace test on x_t + dx). |
| P3 | minor | `train_cam_dyna.py:436-437` `r_t = reward(xn_new, rp, pin, rew_cfg)` / `r_t = torch.where(done_t, r_t * term_scale, r_t)` | On a force-stop step whose predicted pose is also strict, `reward` still contains `+bonus * strict` and is multiplied by 1/(1-gamma) (= +100), although 9.2 calls the step a failure. Literal reading of 9.2 ("r_T ... already contains +1 when strict") gives this, so it is a spec ambiguity. | Imagined step that enters the strict pose and has predicted F > 14.7 N pays about the same as a success; a policy can be paid for slamming into the seat. Rare (needs entry and stop on one step) but unbounded by any rule. | Ask Qingxin; if failure must not pay the bonus: `reward(...)` with `strict & ~fail_t` for the bonus term. |
| P4 | low | `train_cam_dyna.py:433` `fail_t = f_next > float(F_STOP_N)` vs `insertion.py:276` `"stop": bool(fmax_ax > FORCE_STOP_N or fmax_lat > FORCE_STOP_N)` | Stop test differs: sim = max over 5 ticks of |noisy F_ax| or |F_lat|; imagination = one end-of-step axial reading. The spec sanctions it (9.2), but the WM is trained on the end-of-step force only, so intra-step peaks and lateral stops are invisible in imagination. | A step whose force peaks above 14.7 N mid-step and relaxes by the last tick stops the sim but not imagination; lateral stops never happen in imagination. Not observed in the replay (0 stops). | Report the sim `stop_lat` rate and peak-vs-end gap in the 9.5 acceptance; no code change unless the rate is non-zero. |
| P5 | low | `piper_wm_force_check.py:51-53` `idx = np.arange(HIST, len(traj))` (rows t < 3 skipped) vs `train_cam_dyna.py:1008-1009` padding with x_0 | The two 9.5 checks score different step sets: the collector check skips the first 3 steps of each trajectory, the online check pads them as imagination does. The force output does not depend on history, so the skip is unnecessary. | Small count difference between the two reports (free-air rows only); R1/R2 firings in steps 0-2 (never in practice) would be uncounted. | Pad like `wm_force_rule_check` and score all rows. |

Counts: blocker 0, major 2, minor 1, low 2.
