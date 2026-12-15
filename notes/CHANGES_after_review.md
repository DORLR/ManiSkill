# DreamIn-PiPER: every change versus DreamIn v2, and every review finding

Baseline: DreamIn v2 = `dreamin-v2-baselines @ 180f0cb`, copied verbatim in commit `e3f15c2` (`dreamin/`).
Full diff: `git diff e3f15c2 HEAD -- dreamin/` plus the new files listed below. Provenance table with v2 file:line for
every touched function: `notes/review_r1_v2fidelity.md` section (a). Decisions by Qingxin: HANDOFF 1-9.7 (Section 9 = simplified design,
supersedes 1.3, 2.1, 2.2, 5.2, 7.x, 8.1-2/3) and STATUS; decisions taken by the agent: `notes/DECISIONS_auto.md`.

## 1. Environment (simulator) — new

| change | reason | files |
|---|---|---|
| ManiSkill Franka + CAD-free board replaced by a sapien 3 (PhysX CPU) PiPER cell: BRAID 50 ms linear interpolation of the 20 Hz command, transport delay U[0,40] ms, stick-slip deadband on the encoder readings, hidden 6-DoF spring chain between encoders and tool, servo stiffness, gravity off, Bota force = contact impulse/dt + noise (sigma U[0.1, 0.4] N per episode, cell.py), 100 Hz ticks | HANDOFF 1.1; delay U[0,40] decided by Qingxin 12-14 (replaces U[45,125]) | `piper_sim/cell.py`, `piper_sim/build_urdf.py`, `piper_sim/validation/*` |
| Validation gate vs Ramy's records (free motion, rest error, press slope) | HANDOFF 1.1 | `notes/gate_report.md` |
| Insertion task: same four ports as WMInsertion-v2 (pins 14/16/18/20 mm, 0.5 mm clearance), hole offset `sample_hole_offset(episode_seed)`, layout 45 deg down, goal (0.48, 0, 0.12); per-episode contact stiffness k_ep U[3,6] N/mm via series hidden spring; force stop when any 100 Hz tick has axial or lateral force > 14.7 N | HANDOFF 1.1-1.3, DECISIONS #3, #4 | `piper_sim/insertion.py` |
| One sim step = limit -> rules -> command limits -> IK -> 5 ticks; success = strict TRUE pose at the end of a step (terminates, no hold); force stop terminates as failure and wins over success on the same step; the rules read the last tick's Bota reading | HANDOFF 9.2; DECISIONS #12 | `dreamin/blindins/piper_episode.py` |
| Grasps: same split.json (train 32 / dev 9 / test 12), grasp jitter per episode | HANDOFF 1.2; DECISIONS #5 | `dreamin/blindins/piper_grasps.py` |

## 2. Rules (identical in sim, imagination and on the robot) — new (HANDOFF 9.1)

| change | reason | files |
|---|---|---|
| Per-step 3-D translation norm <= 0.9 mm applied to the action before the rules (rotation as v2: tanh x 0.08 bounds the deterministic action, exploration noise unclipped) | HANDOFF 1.2 | `blindins/contact_rules.py` |
| R2: F_t >= 3 N (not already retreating) -> actions replaced by (-0.9, 0, 0, 0, 0, 0) until the axial position is 1.5 mm behind the R2 position, then the policy resumes | 9.1 | same |
| R1: otherwise F_t >= 1 N -> lateral and rotation components of the action set to 0 | 9.1 | same |
| F_t = axial force at the end of step t: Bota reading at the last tick (sim / robot), WM force + Bota noise (imagination) | 9.1 | `piper_episode.py`, `train_cam_dyna.py` |

## 3. Episode end, reward and imagination — changed (HANDOFF 9.2, 9.3)

| change | reason | files |
|---|---|---|
| Termination: success = strict pose at the end of a step; force stop (sim any tick axial or lateral > 14.7 N; imagination predicted noisy axial F > 14.7 N) = failure; both -> failure. Imagination judges strict on the WM-predicted encoder pose (no true pose there); the sim/eval-vs-encoder mismatch is reported | 9.2; Qingxin 12-15 (keep true pose, report mismatch); DECISIONS #16 | `piper_episode.py`, `train_cam_dyna.py` |
| Terminal reward r_T / (1 - gamma) on the done step, r_T = v2 per-step reward of that step; on a force-stop step r_T excludes the strict +1; truncation at 240 bootstraps as v2 | 9.2; Qingxin 12-15 | `train_cam_dyna.py` |
| GAE cut at done; finished envs frozen; PPO losses and normalisation statistics over alive steps only (reduces exactly to v2 without termination) | 9.2 | `train_cam_dyna.py` |
| Imagination force: WM force output (same member choice as dx: Cont TS1 member, Cat member mean) + N(0, sigma_ep^2), sigma_ep ~ U[0.1, 0.4] N per env; F_0 = free-air noise | 9.3 | `train_cam_dyna.py` |

## 4. Networks: inputs / outputs

| change | reason | files |
|---|---|---|
| Policy observation = x_g (6 numbers, goal frame) per step; GRU 192; normalisation by fixed v2-rule statistics; the 17 other o23 numbers (cmd - x, last executed action, coverage) and their builders deleted | HANDOFF 9.7 | `gru_policy.py`, `core.py`, `train_cam_dyna.py`, `piper_eval.py` |
| Critic: privileged 25-D input (32-D v2 minus pin and grasp condition; the pin is still inferable as fr - x0, kept by Qingxin) + the 6-D policy observation | HANDOFF 1.4, 8.1-1, 9.7; DECISIONS #13 | `train_cam_dyna.py pack_priv`, `gru_policy.py` |
| WM input 19-D -> 13-D [x(6), face_rel, u_now(6)] (grasp condition removed); free-space gate removed (linear anchor kept for r_pred, v2 nogate path) | HANDOFF 1.4 | `cat_wm.py`, `cont_wm.py` |
| WM output: dx (unchanged) + F_t+1 (noise-free axial force at the end of the step). Cont: 7th output of the MSE head; Cat: small MSE head on the shared trunk; force normalised by its std (stored in the bundle); loss weight 1 | HANDOFF 9.3; DECISIONS #15 | `cat_wm.py`, `cont_wm.py` |
| ACT_SCALE translation 1.2/1.0/1.0 -> 0.9/0.9/0.9 | interpretation of HANDOFF 1.2 | `core.py` |
| Optional extra WM input width only in the command-history measurement script (result 0.84 / 0.83 >= 0.7: input unchanged) | HANDOFF 2.3 / 5.2 | `scripts/piper_wm_cmdhist_check.py` |

## 5. Data

| change | reason | files |
|---|---|---|
| Offline pool: same size (32 grasps x 40 trajectories x 120 steps = 153,600 rows, 4 jitter blocks), collected under the two rules with scripted primitives (search 35 %, hole entry 30 %, free air 20 %, rot 15 %); executed command, readings, noise-free force and per-row Bota sigma stored; protocol `dreamin_piper_v1`; collector seed 20261214 | HANDOFF 1.5, 9.4; DECISIONS #8 | `scripts/piper_collect_offline.py` |
| The terminal step of each offline trajectory (success / force stop) is a WM transition (stored dx), unlike v2 | review S9 (parity P2) | `cat_wm.py`, callers |

## 6. Training settings

| change | reason | files |
|---|---|---|
| Runs: cont_mse_s{0,1,2}, cat_ar_mp03_s{0,1,2}, cat_ar_mp15_s0; 18 rounds x 96 online episodes; ensemble 5; PPO, GAE, WM schedule, round structure as v2 | HANDOFF 5.1; v2_run_stage1/2.sh; DECISIONS #10 | `scripts/piper_pipeline.sh` |
| Start box x_g axial U[-35,-25] mm, lateral +-2 mm; u_cap U[1.25,2] train, 2.0 eval; horizon 240 | HANDOFF 1.2 | `core.py`, `train_cam_dyna.py` |
| Only the Cont / Cat GRU modes exist (MLP and model-free lanes deleted) | HANDOFF 1.4 / 5.1 | `train_cam_dyna.py` |
| Resume refuses mismatching rule constants / Bota sigma range | review R17 | `train_cam_dyna.py` |
| Per-round telemetry: WM-force rule agreement on the policy's own episodes (9.5), force-stop rates (imagined, sim axial / lateral), rule rates, critic explained variance, true-vs-encoder strict mismatch | 9.5 | `train_cam_dyna.py` |

## 7. Evaluation

| change | reason | files |
|---|---|---|
| Same suites, episode lists and injection sizes as v2 (dev 90, dev_inj 90, test 180, test_inj 180, unseen_f 72, unseen_g 276); *_inj = independent scenes + area-uniform 0-5 mm lateral injection; no look/hover/camera phase (eps from v2's error model) | HANDOFF 1.2; DECISIONS #6, #11 | `scripts/piper_eval.py`, `blindins/piper_unseen.py` |
| Metric "strict" = success (strict pose at the end of a step); dev selection logic unchanged; force-stop rate with axial / lateral split per suite | 9.2, 9.5 | `piper_eval.py`, `v2_select_dev.py` |
| straight_push baseline steers on x_g only | 9.7; DECISIONS #14 | `closed_loop_spiral.py` |
| 9.5 collector-data check: one-step WM force + noise vs the true reading, R1 / R2 agreement | 9.5 | `scripts/piper_wm_force_check.py`, `blindins/force_agreement.py` |

## 7b. Deleted (HANDOFF 9.6: obsolete code removed, not flagged)

- Section 7 imagination force formula F_hat, per-pin alignment test, alignment latch, 0.8 mm tolerance, imagined stop
  formula, "entered" (z_touch + 2 mm, near-seat x_g >= -6 mm), two-reading touch filter, z_touch reset, per-episode
  imagined k_ep and pin layouts, the 10-step strict hold, the "remaining steps" success bonus and the retreat-penalty
  flag, with their tests, npz keys and metrics.
- Policy features cmd - x, last executed action, coverage (o23 -> 6) and the 8-frame stack builders; MLPPolicy and the
  MLP critic; the model-free training lane; no-op CLI flags; the BC warm-start path.
- Unused v2 modules: dreamerv3, gen_policy, norender, wm_glue, v2 eval / collector / smoke scripts and stage shell
  scripts, camera / hover helpers (originals stay in `third_party/ms_dreamin-v2-baselines` and git history).

## 8. Review findings and their resolution

Round 1: four independent reviewers (`notes/review_r1_spec.md`, `_v2fidelity.md`, `_physics.md`, `_parity.md`) and a
referee (`notes/review_r1_referee.md`, 45 merged items). Round 2: `notes/review_r2.md` (all 10 fixes verified; 2 new majors).
Round 3: `notes/review_r3.md` -> CLEAN (0 blocker, 0 major).

| id | finding | resolution |
|---|---|---|
| R1 | success and force stop on the same step counted as success | fixed: force stop wins (sim, eval, worker, imagination) + 2 tests |
| R2 | docstrings claimed a 0.08 rotation clip | fixed docstrings; behaviour = v2 |
| R3 | critic can infer the port (fr - x0 = pin) | Qingxin: keep, stated honestly |
| R4 | trainer default --states path | fixed |
| R5 | imagination stops on axial force only; sim also on lateral | accepted (spec F_hat is axial); sim axial/lateral split reported in smoke |
| R6 | --rounds default 10 | accepted: launcher passes 18 |
| R7 | modelfree/MLP/IL/stress lanes not ported | accepted: Section 5.1 scope |
| R8 | stale 85 ms default delay | fixed (20 ms default; episodes draw U[0,40]) |
| R9 | flag spelling with hyphens | accepted |
| R10 | r_pred nonzero in free space | accepted: v2 nogate path |
| R11 | acceptance used post-update entered | rejected: identical by construction (400k-step check) |
| R12 | reset IK failures resampled | accepted; counts reported in smoke |
| R13 | time-dependent success bonus, critic has no time input | Qingxin: keep; smoke reports critic explained variance |
| R14 | force stop has no penalty (incentive to trip it) | Qingxin: keep; smoke gate force-stop rate ~0 |
| R15 | *_inj suites reused base episodes | fixed: independent scenes as v2 |
| R16 | dev candidate set / missing mp15 run | fixed: restored v2 sets and run |
| R17 | resume did not check reward / rule settings | fixed |
| R18 | ACT_SCALE per-axis change | accepted (documented above) |
| R19 | min_fr -40: far back-offs leave the WM mask | accepted (v2 nogate) |
| R20 | strict := success | accepted (HANDOFF 1.2) |
| R21 | PPO credits the raw action on rule-overridden steps | accepted (rules are environment dynamics) |
| R22 | stale docstrings | fixed |
| R23 | sim 15-55 ms slower than real along the 45 deg axis | Qingxin: keep U[0,40], documented in gate_report |
| R24-R39 | physics checks (delay, interpolation, timing offset, deadband tail short: sim rest error max 0.83 vs real 1.20 mm, stiffness slope 0.97-0.98 k_ep, force sign, no Bota bias (real offsets up to 0.41 N), real stop uses |f|+3 sigma and a 1.91 Nm torque stop, joint limits, speed cap, gripper, rotational compliance without data, press peak overshoot, k*u_cap bound not holding, servo lead) | accepted and documented; R34 fixed (U[0,40] per-step rows in gate_report: 0.90 mm/step axial at u_cap 2.0) |
| R40 | held-10 success uses the true pose (no real-robot counterpart) | accepted: success criterion of HANDOFF 1.2; real deployment out of scope |
| R41 | last offline row dropped from WM data | accepted (as v2) |
| R42 | gate-0 actor metrics ignore rules | fixed: renamed *_norules |
| R43 | executed cmd in o23 reveals rule firing | accepted: available on the robot |
| R44 | imagined k_ep independent of WM | accepted (HANDOFF 7) |
| R45 | sim strict (true pose) vs imagination strict (readings) | to be measured in smoke |
| R2-1 | launcher accepted any "complete" pool meta (a smoke pool at the same path would silently replace the 153,600-row pool) | fixed: only the full pool (rows, grasps, trajs, steps, seed) counts; otherwise the launch stops |
| R2-2 | critic explained variance (requested by Qingxin 8.1-2) not computed | fixed: `v_ev` per PPO update in metrics.jsonl (`ppo_last.v_ev`) |
| R2-3 | eval inject_semantics label stale after R15 | fixed |
| R2-4 / R3-1 | "19D" docstrings in cat_wm/cont_wm | fixed |
| R2 notes | resume guard does not cover literal 1.5 mm / 2 mm rule numbers; pipeline does not self-check its scope; GPU memory of 3 parallel runs unmeasured; dev sweep / final eval restart from zero after a crash | accepted; GPU memory measured in smoke |
| R3 notes | v_ev logged for the last PPO update per round only; pre-check message wording; narrow crash-between-writes case | accepted |

### Section 9 review (3 reviewers: `notes/review_s9_spec.md`, `_parity.md`, `_v2wm.md`; re-review `notes/review_s9_r2.md` -> CLEAN)

| id | finding | resolution |
|---|---|---|
| P1 | success judged on the true pose (sim/eval) vs WM-predicted encoder pose (imagination); 2 of 6 replayed sim successes not yet strict on the encoder pose | Qingxin (9.8.1): keep; mismatch reported as `strict_true_vs_enc` (online worker, eval) |
| S9-02 / P3 | a force stop at the strict pose paid the strict +1 / (1 - gamma) (~ +97) | Qingxin (9.8.2): force-stop r_T excludes the strict +1 |
| P2 / S9V-1 | offline WM data dropped the terminal (success / force-stop) step of every trajectory | fixed: stored dx used, terminal row kept; workspace checked on pose and next pose (R2-1) |
| S9-01 | rules got a fresh noise draw instead of the last tick's reading | fixed (insertion.py) |
| P5 | the two WM-force checks scored the first 3 steps differently | fixed: shared `padded_wm_history` |
| S9V-2 | force loss weight unspecified | DECISIONS #15 (weight 1; held-out dx not worse) |
| S9V-3 | earlier force-check numbers were in-sample | the 9.5 check uses a WM trained on the training pool and a collector npz with another seed |
| S9-03 / S9-04 | change report / INTERFACES stale | updated |
| S9-05 + notes | dead v2 code, no-op flags, init-policy path, reset_state branch | deleted |
| P4 | imagination stops only on end-of-step axial force; sim on any tick, axial or lateral | per 9.2; DECISIONS #16; lateral / axial split reported |
| R2-2 | noise stream changed by S9-01: pools from before cc9f52e differ | all smoke and production pools collected after the fix |

## 10. Section 10 (no hand-written rules) — final, supersedes the rule parts above (2026-12-15 Toronto)

**What changed**
- Rules removed everywhere (sim, imagination, collector, eval, robot path). Executed action = policy action after the
  0.9 mm per-step translation limit, then the v2 command box / lead cap (`blindins/action_limits.py`).
- Reward: r_t = r_t(v2) - 0.02 * |F|_t (|F| = noise-free contact force magnitude at the end of step t; imagination: WM
  prediction clamped at 0, DECISIONS #17). Terminal r_T/(1-gamma) incl. the force term; force-stop r_T without the strict
  +1; truncation at 240 bootstraps.
- Stops: sim = the cell's own (any 100 Hz tick |F_ax| or |F_lat| > 14.7 N); imagination = predicted |F| > 14.7 N.
  Both -> failure; strict true pose at the end of a step -> success (9.2, 9.8.1).
- WM: force output target is |F| (`f_mag_next`), noise-free; everything else as 9.3/9.7.
- Collector: scripted press / back-off / shift without rules (DECISIONS #18); npz drops rule1/rule2/r2_fire and f_ax,
  adds f_mag_next; meta `rules: none`, contact block (mean |F| per contact step, sliding).
- Metrics: `blindins/force_metrics.py` (stop agreement exact / +-2, contact RMSE and bias, mean contact |F|, sliding mm
  while |F| >= 1 N) used by the online telemetry, `piper_wm_force_check.py` and `piper_eval.py`.
- Pipeline: refuses rule-era pools; step logs are appended per attempt (review S10 pipeline minor 1).

**Deleted**: `blindins/contact_rules.py`, `blindins/force_agreement.py`, `tests/test_contact_rules.py`, the rule state
and rule telemetry in the trainer (`wm_force_rule_check`, R1/R2 rates, `_RULE_CONSTS`, `BOTA_SIGMA_RANGE` and the
imagination Bota noise), the collector's rule-driven retreat, the eval rule counts.

**Review** (3 reviewers: `notes/review_s10_spec.md`, `_parity.md`, `_pipeline.md`; all CLEAN, no blocker / major)

| id | finding | resolution |
|---|---|---|
| spec M1 | gate-0 diagnostic rollout skipped the 0.9 mm limit and has no force cost, logged as comparable to img return | limit added; key renamed `gate0_actor_noforce` |
| spec nits | stale comments (piper_episode, closed_loop_spiral); DECISIONS 1-16 not marked superseded | fixed |
| parity minor-1 | offline pool never reaches 14.7 N (max ~11 N): imagination learns the stop from online data only | reported with the 10.5 gate numbers (10.4 as written) |
| parity minor-2 | sim stops on any-tick noisy components, imagination on end-of-step |F| | as specified (10.1); stop agreement reported |
| parity nit-1 | WM free-air dx override does not zero the predicted force | left (no extra design change; residual small, reported) |
| pipeline minor 1 | retried step overwrote its log | append per attempt |
| pipeline minor 2/3 | smoke outputs in runs_piper/ would skip training; a failed run stops the pipeline | smoke stays in scratchpad; watcher checks FAIL in pipeline_status.tsv |
| pipeline nits | workers start together; min-p label; stop precision counts every step above 14.7; sliding on encoder pose | noted; reported where relevant |

## 12. Section 12 (policy observation [x_g, F_obs]) — final (2026-12-15 Toronto)

**What changed**: policy input 7-D = [x + eps, F_obs]; F_obs = |noisy Bota vector| at the last tick of the previous step
(sim / robot: |F_true + n|; imagination: |F_hat e_ax + n|, n ~ N(0, sigma_ep^2 I3), sigma_ep ~ U[0.1, 0.4] per episode,
F_obs_0 = one free-air reading); dim 6 normalised by the WM force scale `f_scale` (stored in the policy / checkpoint).
Critic unchanged (6-D x_g + privileged). No thresholds or overrides from F_obs. Guards: checkpoint / resume require
input dim 7 and a finite f_scale; eval rejects 6-D checkpoints. Collector also stores `f_obs_next`.
**Deleted**: the 6-D-only policy path (core.OBS_DIM no longer used by the policy).

**Review** (`notes/review_s12_parity.md`, `notes/review_s12_pipeline.md`; both CLEAN)

| id | finding | resolution |
|---|---|---|
| parity minor | free-space gate replaces dx but not the WM force: a small free-air bias enters imagined F_obs (sim free air = |n|, ~0.43 N) | as designed (F_hat = WM prediction); smoke / morning report compare imagined vs sim F_obs levels |
| parity nits | reset reading and imagination noise change RNG streams | reproducibility only; no change |
| pipeline minor 1 | caps only in the header comment | launched with the exact systemd-run line (MemoryMax 48G, CPUQuota 1600 %, nice 19) in tmux qingxin-* |
| pipeline minor 2 | resume does not check --states / eps / members | smoke outputs stay in the scratchpad, never runs_piper/ or data/ |
| pipeline minor 3 | a failed run stops the pipeline after the others | watcher checks FAIL in pipeline_status.tsv; restart resumes |
| pipeline nits | Cont min_p label; crashed dev episode counts as failure for all | labels only; <= 4/90 |

## 12.1 Full 6-axis wrench — final (2026-12-15 Toronto, overnight mode)
Replaces the Section 12 |F| input. Policy obs 12-D [x+eps, W_obs]; W = Bota wrench at Ramy's tool point in tool axes
(DECISIONS 19), W_obs = W_true + b_ep + n (sigma_M = 0.038 sigma_F, torque offset U[-0.026, 0.026] N m; DECISIONS 20);
WM outputs dx + noise-free W (6); imagination W_obs = W_hat + b_ep + n; stops: |F| > 14.7 N (sim: any-tick |F_ax|/|F_lat|)
and |M| > 1.91 N m (cell torque stop); reward unchanged -0.02 |F|. Scales: policy W_obs / std(W_obs), WM loss on
W / max(std(W_true), noise floor) (DECISIONS 25). Collector / eval / telemetry report torque stops and per-channel
wrench RMSE. **Deleted**: Section 12 F_obs code (core.imagined_f_obs, F_OBS_*, f_scale buffers), clamp DECISIONS 17.
Review: Section 12 reviews (CLEAN) superseded; 12.1 short review `notes/review_s121.md` CLEAN (minors: documented
force-stop rule difference, torque stop not exercised by the scripted pool, normalised contact inputs up to ~10,
gate-0 diagnostic scale before set_stats — diagnostic only).
