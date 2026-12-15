# Review r1: fidelity to the original DreamIn v2 code

Reviewer dimension: does everything that should be unchanged still behave as v2 (e3f15c2 = dreamin-v2-baselines @180f0cb)?
Scope: `git diff e3f15c2 HEAD -- dreamin/` at HEAD 54470a3 (includes `dreamin/scripts/piper_pipeline.sh`), the new
`dreamin/blindins/{contact_rules,piper_episode,piper_grasps,piper_unseen}.py`, `dreamin/scripts/{piper_collect_offline,piper_eval,piper_wm_cmdhist_check}.py`.
v2 launch hyperparameters come from `dreamin/scripts/v2_run_stage{1,2}.sh` (unchanged).

Line numbers: "v2:" = file at e3f15c2, "now:" = HEAD 54470a3.

## What I checked and found unchanged

- PPO: clip 0.2, ent 0.005, pre_reg 1e-3, target_kl 0.03, 4 epochs x 4 minibatches, 12 iters, batch 1024, Huber beta 5,
  grad clip 1.0, pi_lr 3e-4, v_lr 5e-4, LOG_STD bounds, max_std 0.40, critic warm-up with lam=1. (argparse defaults
  and `ppo_update` body unchanged except the alive/done masks.)
- GAE gamma 0.99 / lam 0.95 (RewardCfg unchanged); with no early termination the masked code reduces exactly to v2's.
- WM: `train_wm_steps`, TransitionBank sampling mix, shrink-and-perturb, wm-steps 6000/1500, lr 5e-4/2e-4, width 512,
  depth 4, 5 members, 101 bins, min-p, Cat/Cont heads: not in the diff. Only the input width (19 -> 13) and the
  free-space gate (forced off, `min_fr_mm` = -40 as v2's `--no-free-gate` path) changed.
- Round structure (2/3 uniform + 1/3 failure-weighted grasp quota, `fail_rate` from grasp_stats), det/stoch
  alternation `((round_idx + ep_global) % 2)`, eps per round 96, round rng seeding: unchanged.
- o23 observation: 8-frame [x+eps, cmd-x, cmd-cmd_prev] window + coverage; identical in imagination, online worker
  and eval.
- Reward terms `reward()` unchanged (w_p 0.05, w_r 0.025, bonus 1, w_c 0.0025).
- Eval plan identity: I rebuilt every PiPER plan with `build_piper_plan(seed 20261208, inject 5 mm)` and compared to
  the archived v2 `final_eval.json` / `dev_sweep.json` (container backup): ep_id lists identical for dev (90), dev_inj
  (90), test (180), test_inj (180), unseen_f (72), unseen_g (276); per-episode injection magnitudes identical (all
  888 episodes). Bootstrap (`_cluster_bootstrap_ci`, seed 20261208, 2000 resamples, grasp/shape clusters), Wilson CI,
  `EPISODES_PER_GRASP_BY_SUITE`, `SUITE_CODE`, exception guard: identical to v2.
- Dev selection (`v2_select_dev.py`): only the protocol guard changed; metric (4-port macro of `roll.strict`,
  tie-breaks, 90/90 guard) unchanged. PiPER `roll.strict` = success (strict held 10 steps), as Handoff 1.2 defines.

## (a) Provenance table

| # | Function / constant (now) | v2 origin | What changed | Required by | Verdict |
|---|---|---|---|---|---|
| 1 | `core.ACT_SCALE` core.py:29 | core.py:29 `[1.2,1,1,.08,.08,.08]` | -> `[0.9,0.9,0.9,.08,.08,.08]` | 1.2 asks for a 0.9 mm 3-D norm limit (applied by `limit_action_*`); the per-axis rescale is an interpretation | defensible, see N1 |
| 2 | `core.XG0_AX_RANGE_MM`, `XG0_LAT_HALF_MM` | new (replaces use of `XG0_AXIAL_MM` + hover noise) | start box | 1.2 | required |
| 3 | `core.RewardCfg.terminal_bonus`, `.retreat_penalty` | core.py:147 RewardCfg | two fields added, defaults "remaining", 0.0 | 2.1, 2.2, 5.2 | required |
| 4 | `cat_wm.CAT_WM_BASE_DIM/IN_DIM/FEATURE_MODE`, `wm_feature_mode` | cat_wm.py:52-53 (19, "markov19") | 13-D, "markov13", optional extra width | 1.4, 2.3 (measurement only) | required |
| 5 | `CatARWorldModelEnsemble.__init__/to_bundle/from_bundle` | cat_wm.py:~300-800 | `use_free_space_gate` default False and raises if True; `extra_dim` | 1.4 (nogate) | required |
| 6 | `cat_wm._run_gate0_impl` reshape | cat_wm.py:1233 | `reshape(-1, 0)` -> `reshape(G*A, 0)` | none (bug fix for zero-width cond, same values) | neutral |
| 7 | `ContMSEWorldModelEnsemble` same edits | cont_wm.py:~75-460 | as #5 | 1.4 | required |
| 8 | `train_cam_dyna.PRIV_DIM`, `pack_priv` | v2:105, v2:338 `pack_priv_32` | 32 -> 25 (pin column + cond(6) removed) | 1.4 critic "minus port/grasp identity" | required |
| 9 | `MF_PRIV_MU/SD` | v2:126-141 | pin + cond entries removed | follows #8 (modelfree only, not ported) | neutral |
| 10 | `PIPER_MODES`, mode guard now:118, 1455 | new | only cat/cont gru (+frozen) runnable | 1.4 (Cont + Cat) | required scope cut |
| 11 | `K_EP_RANGE` now:122 | new | U[3,6] N/mm per imagined episode | 1.1 / 1.3 / 7 | required |
| 12 | `_WORKER_STATE`, `_close_worker_env`, `_setup_worker`, `_worker_env` now:159-183 | v2:143-168 | ManiSkill Robot -> one `PiperInsertion` per process | 1.1 | required |
| 13 | `load_grasp_metadata` (removed) -> `piper_grasps.load_split_grasps` | v2:276 | no `cond`, no `axis`; hole offset from `sample_hole_offset(episode_seed)`; same (port, grasp) sort | 1.4 / 1.2 | required |
| 14 | `TrainStandoffSampler.__init__/sample` now:333 | v2:363-440 | cond -> (B,0); xg0 from start box (v2 hover noise removed); k_ep, pin layout added; gate-distance assert removed | 1.2, 1.4, 7.4 | required |
| 15 | `_compute_gae(done=)` now:441 | v2:463 | `done` cuts bootstrap and trace | 1.2 (termination) | required; see M1 |
| 16 | `_masked_mean` now:467 | new | alive-masked means | follows 1.2 | required |
| 17 | `collect_imagined_rollout` now:472 | v2:484 | 0.9 mm limit, rules with F_hat, alignment latch, held counter, success/force termination, terminal bonus, retreat penalty, freezing of finished envs, alive/done outputs, `last_val` zeroed for finished envs, metrics (strict_rate := success) | 1.2, 1.3, 2.1, 2.2, 7, 7.4-7.7 | required; see M1, m1 |
| 18 | `ppo_update` now:690 | v2:633 | GAE with done; adv normalised over alive steps; surrogate, entropy, KL, clip-frac, pre-reg, value loss alive-masked | follows 1.2 | required; reduces exactly to v2 without termination |
| 19 | `_real_rollout_worker` now:826 | v2:758 | ManiSkill/standoff/IK -> `PiperEpisode`; per-episode spec (grasp jitter per episode, v2 per job); early end; strict := success; rule/force telemetry; record_ppo unsupported; WM windows only up to the last real step | 1.1, 1.2, 1.3, 1.5(5) | required |
| 20 | `collect_online_real_round` now:1038 | v2:1017 | `min_fr_mm` default -12 -> -40; no `sample_fixed_grasp` draw per job; telemetry; cond (n,0) | 1.4 (nogate) | required |
| 21 | `build_modelfree_ppo_batch` | v2:1216 | `pack_priv` call | follows #8 (dead code, modelfree not ported) | neutral |
| 22 | `main()` argparse | v2:1330 | `--states/--split` defaults, `--grasps-dir` ignored, `--no-free-gate` no-op, `--terminal-bonus`, `--retreat-penalty` | 1.4, 2.1, 2.2 | required |
| 23 | `main()` offline load now:1530-1570 | v2:1447-1490 | protocol "dreamin_piper_v1", refuses a `cond` key, `pin_by_gid` from port spec (guarded against data) instead of data median | 1.4 / 1.5 | required (equivalent) |
| 24 | `main()` banks now:1655-1658 | v2:1572-1575 | `cond_dim` 6 -> 0 | 1.4 | required |
| 25 | `main()` resume / protocol strings | v2:1638-1680, 2180, 2226 | protocol string | rename | neutral; see m4 |
| 26 | `main()` stats init now:1918 | v2:1835 | obs/priv normalisation stats only over alive steps | follows 1.2 | required |
| 27 | `main()` cfg_meta / metrics / log line | v2:1860-1880, 2200-2260 | new keys (xg0 box, k_ep, terminal bonus, rule rates, F_hat agreement) | 5.2, 7.2 telemetry | neutral |
| 28 | `v2_select_dev.py:64` | v2:64 | accepts protocol "dreamin_piper_v1" | 1.4 "same eval" | required |
| 29 | `contact_rules.py` (all) | new | rules 1-2, touch registration, entered, F_hat, alignment latch, stop, `limit_action`, `apply_cmd_limits_np` (= numpy twin of v2 `core.apply_cmd_limits` / v2 worker v2:845-850) | 1.2, 1.3, 7, 7.4-7.7 | required |
| 30 | `piper_episode.PiperEpisode` | new; replaces v2 worker/eval step (v2 train v2:845-860, eval v2_eval_cadfree.py:486-506) | limit -> rules -> box/u_cap -> IK (hold on failure = v2 `cmd_exec = x`) -> 5 ticks; truth strict counter | 1.1-1.3 | required |
| 31 | `piper_grasps.load_split_grasps` | replaces v2 `load_grasp_metadata` | see #13 | 1.2 | required |
| 32 | `piper_unseen` | v2 `blindins/unseen_shapes.py`, `eval_live_cam._build_episode_plan` (unseen branch) | same generators, same rng consumption; verified ep_id identity (276 / 72) | "same eval suites" | required, verified |
| 33 | `piper_eval.py` | `v2_eval_cadfree.py` | no perception/hover; eps from DiskErrorSampler; PiperEpisode rollout with early end; `*_inj` = base episodes + injection (v2: independent scenes); F_hat acceptance telemetry | 1.2, 7.2; inj semantics unrequested | see m2 |
| 34 | `piper_collect_offline.py` | `v2_collect_offline_wm.py` | rule-obeying primitives (search 35/hole 30/free 20/rot 15 vs v2 5 primitives), executed cmd, force logs; same 32 x 40 x 120 = 153,600 rows, 4 jitter blocks | 1.5 | required (redesign mandated) |
| 35 | `piper_wm_cmdhist_check.py` | new | 13-D vs 13+18-D one-step error | 2.3 / 5.2 | required |
| 36 | `piper_pipeline.sh` | `v2_run_stage1.sh` + `v2_run_stage2.sh` (main Cont/Cat lanes) | 3 seeds x {cont, cat mp03}; dev sweep rounds 3..17 odd for all seeds; final suites test/test_inj/unseen_f/unseen_g; collector seed 20261214 | 1.4, 5.1 | mostly required; see m3, N4 |

## (b) Findings

| id | severity | file:line | what differs from v2 | why it matters (concrete scenario) | suggested fix |
|---|---|---|---|---|---|
| M1 | major (needs a decision, not a code slip) | train_cam_dyna.py:590-591 (bonus), :441-463 (GAE), :654 (bootstrap); critic design v2:105 "stationary infinite-horizon PEB critic, no t_frac" | The Handoff 2.1 terminal bonus `bonus x (H-1-t)` makes the return depend on the time step, but the v2 critic (and the 25-D priv state) deliberately has no time input; v2's design had a stationary value (seated state ~ 1/(1-gamma) = 100). | The same near-seated imagined state is worth 1+(239-t): ~210 at t=30 but ~40 at t=200. A time-free critic must regress to an average, so the advantage of seating carries a large state-independent error term; and at the H=240 truncation `last_val` bootstraps a near-seated, not-yet-held state with this averaged value (~100+), while under the new termination semantics an unfinished episode at H earns nothing more. Both are regressions from v2's internally consistent stationary setup. The size of the lump (up to ~230, undiscounted) is also ~2x the discounted v2 equivalent (<=100). | Ask Qingxin (method-level, Section 8.1): either use a stationary terminal value `bonus*gamma/(1-gamma)` (= what v2's critic would have predicted for staying seated; keeps "seat earlier is better" through discounting) or add a time feature to the critic only. Do not change without her yes. |
| m1 | minor (unverified reachability) | train_cam_dyna.py:588-593, :441-463 | Force-stop termination ends the return with 0 and no penalty; v2 had no termination. Per-step rewards are negative (-0.05\|x\|, about -0.8/step at the face). | Wherever the imagined stop (`k*max(0, c_ax - z_block) > 14.7`) is reachable, failing is worth ~0 versus about -80 (discounted) for continuing to search, so PPO is pushed toward the stop. From face contact with pins outside the face it is unreachable (c_ax + L <= u_cap <= 2 mm < 14.7/k >= 2.45 mm); it is reachable when the WM puts the pins past the face with the latch "not aligned" (7.6A) and `entered` is true, for example a WM-predicted entry with 0.8-1 mm offset. I did not measure how often this happens. | Log `img_fail_force` per round (already logged) and check it stays ~0 in the smoke run; if it is not ~0, ask whether a failure penalty (for example -(H-1-t) x the current step cost, or a fixed one) is wanted. |
| m2 | minor | piper_eval.py:160-181 (`build_piper_plan`) vs v2_eval_cadfree.py:757-762 | v2 `*_inj` suites use **independent** scenes (new `ep_seed` from `[seed, code, i, 1]`, new cam seed) with the same grasp groups. PiPER `*_inj` reuses the base suite's episodes (same spec seed, hole offset, eps) and only adds the injection. The docstring calls this the "integrator's interpretation". It is not asked for in the handoff. | Dev selection pools dev and dev_inj macro rates 50/50 (v2_select_dev.py). With paired episodes the two halves are strongly correlated (same holes / same start / same delay), so the selection sees about 90 independent scenes instead of v2's 180. Ties and the noise of the round choice get worse, and test_inj stops being an independent replicate of test in the final table. ep_ids and injection magnitudes still match v2 exactly. | Draw the `*_inj` spec seed and eps from the suite's own code (`[seed, code, i, 5/6]`) and the hole from a fresh `ep_seed` as v2 does (`default_rng([seed, code, i, 1]).integers(1e6, 2e9)`), keeping the injection formula. Alternatively record it as a decision in DECISIONS_auto.md. |
| m3 | minor | piper_pipeline.sh:62-83 vs v2_run_stage1.sh (seed 0: mp03 + mp15 pooled, rounds 3..17 odd) and v2_run_stage2.sh:156-163 (seeds 1/2: rounds 7, 11, 13, 15, 17) | The dev candidate set differs. Seed 0 Cat no longer includes min-p 0.15. Seeds 1/2 get 8 candidate rounds instead of v2's 5. | This is the "dev selection logic" item. More candidates per seed means more selection optimism on dev for s1/s2, and the s0 min-p choice is gone. v2's winner was mp03 for s0, so the effect is small, but the protocol is not the one v2 used. | Either restore v2's candidate sets (s0: mp03 + mp15 x r3..17; s1/s2: r7, 11, 13, 15, 17, mp03 only) or log the change in DECISIONS_auto.md as a deliberate simplification. |
| m4 | minor | train_cam_dyna.py:1721-1733 (resume guards) | Resume checks protocol, mode, seed, horizon, min_p and the gate, but not the new reward knobs (`terminal_bonus`, `retreat_penalty`) or the rule/F_hat constants. v2 had no such knobs. | If a run is resumed with different flags (for example after a later "none" decision, or a pipeline edit), rounds before and after the resume silently mix reward definitions in one checkpoint chain. Dev selection would then pick among checkpoints trained under different objectives. | Save `terminal_bonus` and `retreat_penalty` (and F_HAT_ALIGN_TOL_MM, F_STOP_N, STRICT_HOLD_STEPS) in `full_state` and refuse a resume on mismatch, as is done for min_p. |
| N1 | note | core.py:29 | ACT_SCALE per-axis translation 1.2/1.0/1.0 -> 0.9/0.9/0.9. The handoff asks only for a 0.9 mm norm limit, which `limit_action_*` applies anyway. | Changes the policy's action units (tanh output x 0.9) and therefore what `log_std` / `max_std` = 0.40 mean in mm (std 0.36 mm vs v2's 0.48/0.40). A diagonal max command (0.9 per axis -> 1.56 mm norm) is still clipped to 0.9. Consistent in imagination, sim worker, collector and eval (eval asserts act_scale). | Record it in CHANGES_after_review.md as an interpretation of 1.2. |
| N2 | note | train_cam_dyna.py:1519, 1055 | `min_fr_mm` -12 -> -40 (v2 `--no-free-gate` setting). BOX axial is +-55 mm around g, so a policy that backs off far can reach fr < -40 mm, which is outside the WM training mask. In v2 (gated) the linear law covered that region. | OOD imagined free-space motion after large retreats. This is the same as v2's nogate ablation and a direct consequence of Handoff 1.4. | Optionally watch the imagined fr distribution in the smoke run. |
| N3 | note | train_cam_dyna.py:670, 1184; piper_eval.py:328 | Metric semantics: `img_strict`, the round `strict_rate`, grasp_stats (failure-weighted quota) and eval `roll.strict` now mean success (strict held 10 steps), not strict-at-step-240. `strict_end_*` keeps the old meaning. | Intended (Handoff 1.2 success criterion). Numbers are not directly comparable with v2 logs. | none |
| N4 | note | piper_pipeline.sh | The v2 Stage-2 stress lanes (clearance 0.25 / 0.15 mm, jitter 5 deg / 3 mm), the baselines and the ablations are not ported. The collector seed is 20261214 (v2 20261208). | Handoff 1.4 lists only "same eval suites" for Cont/Cat; I read stress lanes as outside that. Seed choice is irrelevant (new sim). | Mention in the change report. |
| N5 | note | train_cam_dyna.py:576-591 (imagination), piper_episode.py | The PPO log-prob is of the policy's raw `u_act` even on steps where rule 2 replaces the action (environment override). | Standard "environment dynamics" treatment, but those steps carry no causal credit. Rule-2 step rate is logged (`img_rule2`), which is enough to judge it. | none |
| N6 | note | train_cam_dyna.py:5-7 (module docstring), cat_wm.py:800 (error text) | Stale text: `AsymGRUValue(priv_dim=32)`; the error message prints `CAT_WM_IN_DIM` (13) even for extra-width bundles. | Cosmetic. | Update the text. |

No blocker found. With no termination (no success/stop inside H), the masked PPO/GAE path reduces exactly to v2's (I checked by reading: `nd = 1`, all masks 1, `last_val` unchanged, the adv normalisation is over all steps). Normalisation statistics, RNG streams (deterministic, different draw order from v2 only where the sim changed), WM training/sampling, the round structure, det/stoch alternation, eval seeds / plans / bootstrap and the dev metric are all faithful.
