# Review S12 parity: F_obs definition across sim / episode / worker / eval / imagination (commits 0aafc46 + c99dda7)

Scope: HANDOFF Section 12 (amends 9.7, 10) and INTERFACES_step3.md "SECTION 12 CONTRACT".
Verdict: **CLEAN** (0 blocker, 0 major, 1 minor, 2 nits). `pytest dreamin/tests`: 30 passed (57.8 s).

## Checked and matching the contract
- Sim (`piper_sim/insertion.py:260-276`): `f_obs = |f_last|`, f_last = `force_port(noisy=True)` at the last of the 5
  ticks = `last_force + N(0, bota_sigma^2 I3)` (`piper_sim/cell.py:343-345`), the same draw the force-stop max sees.
  bota_sigma ~ U[0.1, 0.4] per episode (`cell.py:71`) = `core.F_OBS_SIGMA_RANGE`. Free air: `last_force` = 0 (contact
  impulses only, gravity off, zeroed in `reset_joints`), so the reading is |n|.
- PiperEpisode (`blindins/piper_episode.py:34,76,83`): reset reading = one noisy free-air reading; record "f_obs" = input
  of step t, "f_obs_next" = reading at the end of step t; `self.f_obs` advanced after the step. Verified empirically
  (assert in the script below: rec["f_obs"] of step t == rec["f_obs_next"] of step t-1 for every step).
- Online worker (`train_cam_dyna.py:735`) and eval (`piper_eval.py:215`): obs = [ep.x + eps, ep.f_obs] before
  `ep.step`. Online episodes are only WM data / telemetry, not PPO data.
- Imagination (`train_cam_dyna.py:425-483`): sigma_ep per imagined episode, F_obs_0 = |n| (all imagined starts are in
  the free-air start box, `TrainStandoffSampler`), obs_t built from the previous step's reading, after the WM step
  F_obs = |F_hat e_ax + n| with F_hat = clamped WM |F| (same tensor as reward/stop), frozen for finished envs
  (`torch.where(alive, ...)`). `core.imagined_f_obs` = sqrt((F_hat+n1)^2+n2^2+n3^2), clamp inside. Because the noise
  is isotropic, |F_vec + n| and ||F| e_ax + n| have exactly the same distribution, so the imagination law is the sim
  law with |F| replaced by the WM prediction.
- PPO: `obs_seq[t] = obs_t` (the exact 7-D tensor passed to `step_blind`); `ppo_update` feeds 7-D obs to
  `policy.forward_seq` and `obs[..., :6]` to the critic (`train_cam_dyna.py:605,639`).
- Critic unchanged: 6-D x_g + 25-D priv in rollout, PPO, bootstrap (`x_end + eps`), `set_stats`.
- Normalisation: `policy.set_stats(xg, f_scale=wm.f_scale)` once (`train_cam_dyna.py:1562`); wm.f_scale set once from
  the offline rows (`:1396`), restored from the bundle on resume, never refit. f_scale is a policy buffer -> in
  `ckpt_r{r}.pt`, `train_state.pt`, worker state_dict (strict load) and eval (strict load + guard). Same divisor in
  imagination, online and eval.
- No thresholds / overrides from F_obs: every use of f_obs is listed by grep (core, trainer, worker, eval, gate-0,
  collector record); none is compared to anything.
- Gate-0 (`cat_wm.py:1540-1550`): same law, F_obs_0 = |n|, updated from `ens.step(..., return_force=True)`.
- Guards: `_check_policy_obs_dim` on resume and before saving the deploy ckpt; `obs_consts` checked on resume; eval
  guard on input dim 7 and a finite positive f_scale. Straight-push uses obs[..., :6] only.

## Empirical check (scratchpad fobs_check.py; PiperEpisode on train grasps, eps = 0; 15 free-air steps with zero action,
then a straight axial push until done; sim F_obs compared per step with 400 draws of `imagined_f_obs(|F_true|, sigma_ep)`)
| run | condition | n | sim | imagination law |
|---|---|---|---|---|
| 24 eps, 0.3 mm/step | free-air steps, mean F_obs/sigma | 360 | 1.625 | sqrt(8/pi) = 1.596 |
| | free-air steps, mean (F_obs/sigma)^2 | 360 | 3.09 | 3 |
| | reset reading, mean F_obs/sigma | 24 | 1.43 (SE ~0.14) | 1.596 |
| | all |F|=0 steps: mean F_obs - |F|, PIT mean / sd | 1111 | 0.422 N, 0.488 / 0.285 | 0.429 N, 0.5 / 0.289 |
| | contact 1-5 N: mean F_obs - |F|, PIT mean | 66 | 0.021 N, 0.44 | 0.030 N, 0.5 |
| | contact >= 5 N: mean F_obs - |F|, PIT mean | 183 | 0.061 N, 0.545 | 0.009 N, 0.5 |
| 8 eps, 0.9 mm/step | free-air steps, mean F_obs/sigma | 120 | 1.667 | 1.596 |
Within sampling error (steps within an episode share sigma and are correlated) the sim reading follows the imagination
law in free air and in contact.

## Findings
- **minor** — imagined free-air F_obs depends on the WM force head's free-space residual. `cat_wm.py:779-790`,
  `cont_wm.py:424-439`: the free-space gate replaces dx and zeroes MI but returns the raw force head output; after the
  clamp at 0 (`train_cam_dyna.py:452`) any small positive free-air prediction (MSE regression on mostly-zero targets)
  enters F_obs = |F_hat e_ax + n|, while the sim reads exactly |n| (mean ~0.43 N here). With sigma 0.1-0.4 N, a WM bias of
  0.2-0.3 N is the same size as the noise, so the policy may see a free-air level in imagination that it never sees in
  sim. This is design-conformant (Section 12 says F_hat = the WM prediction; reward/stop already use the same value since
  Section 10), so no code change requested; report in the smoke the mean imagined F_obs (or F_hat) on gated free-space
  steps next to the sim free-air mean to show whether the offset is material.
- **nit** — `piper_episode.py:34`: the reset reading draws 3 normals from the cell RNG, so every later Bota noise sample
  is shifted relative to pre-S12 code; pools collected before 0aafc46 are not bit-reproducible with the current code
  (no effect on correctness; WM training does not use F_obs).
- **nit** — `cat_wm.py:1542-1550` and `train_cam_dyna.py:425`: sigma and noise draws use the global torch RNG, changing
  the downstream random stream relative to Section 10 runs (reproducibility only).
