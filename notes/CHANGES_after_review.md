# DreamIn-PiPER: every change versus DreamIn v2, and every review finding

Baseline: DreamIn v2 = `dreamin-v2-baselines @ 180f0cb`, copied verbatim in commit `e3f15c2` (`dreamin/`).
Full diff: `git diff e3f15c2 HEAD -- dreamin/` plus the new files listed below. Provenance table with v2 file:line for
every touched function: `notes/review_r1_v2fidelity.md` section (a). Decisions by Qingxin: HANDOFF 1-8.1 and
STATUS; decisions taken by the agent: `notes/DECISIONS_auto.md`.

## 1. Environment (simulator) — new

| change | reason | files |
|---|---|---|
| ManiSkill Franka + CAD-free board replaced by a sapien 3 (PhysX CPU) PiPER cell: BRAID 50 ms linear interpolation of the 20 Hz command, transport delay U[0,40] ms, stick-slip deadband on the encoder readings, hidden 6-DoF spring chain between encoders and tool, servo stiffness, gravity off, Bota force = contact impulse/dt + noise (sigma U[0.1, 0.4] N per episode, cell.py), 100 Hz ticks | HANDOFF 1.1; delay U[0,40] decided by Qingxin 12-14 (replaces U[45,125]) | `piper_sim/cell.py`, `piper_sim/build_urdf.py`, `piper_sim/validation/*` |
| Validation gate vs Ramy's records (free motion, rest error, press slope) | HANDOFF 1.1 | `notes/gate_report.md` |
| Insertion task: same four ports as WMInsertion-v2 (pins 14/16/18/20 mm, 0.5 mm clearance), hole offset `sample_hole_offset(episode_seed)`, layout 45 deg down, goal (0.48, 0, 0.12); per-episode contact stiffness k_ep U[3,6] N/mm via series hidden spring; force stop when any 100 Hz tick has axial or lateral force > 14.7 N | HANDOFF 1.1-1.3, DECISIONS #3, #4 | `piper_sim/insertion.py` |
| One sim step = limit -> rules -> command limits -> IK -> 5 ticks; success = true strict pose held 10 consecutive steps (terminates); force stop terminates as failure and wins over success on the same step | HANDOFF 1.2; DECISIONS #12 (review R1) | `dreamin/blindins/piper_episode.py` |
| Grasps: same split.json (train 32 / dev 9 / test 12), grasp jitter per episode | HANDOFF 1.2; DECISIONS #5 | `dreamin/blindins/piper_grasps.py` |

## 2. Rules (identical in sim, imagination and on the robot) — new

| change | reason | files |
|---|---|---|
| Per-step 3-D translation norm <= 0.9 mm applied to the action before the rules (rotation as v2: tanh x 0.08 bounds the deterministic action, exploration noise unclipped, ~1-2 % of components exceed 0.08) | HANDOFF 1.2; review R2 | `contact_rules.py` `limit_action_*` |
| Touch registers after 2 consecutive readings >= 1 N (position of the first) or one reading >= 3 N; resets on back-off to z_touch - 1.5 mm | HANDOFF 1.3 + Qingxin answer C; DECISIONS #2 | `contact_rules.py` |
| Entered = advanced >= 2 mm past z_touch OR x_g axial >= -6 mm | HANDOFF 7.4 + Qingxin Q2 and correction | same |
| Rule 1 (F >= 1 N, not entered): lateral/rotational action zeroed; Rule 2 (F >= 3 N, not entered): action overridden by (-0.9, 0, ...) until back 1.5 mm behind z_touch | HANDOFF 1.3; DECISIONS #1 | same |
| Rule force F_t = Bota axial reading at the last tick of the step | DECISIONS #3 | `piper_episode.py` |

## 3. Imagination — changed

| change | reason | files |
|---|---|---|
| Same 0.9 mm limit and rules as the sim, driven by F_hat = k_ep * max(0, c_ax - z_block) * [not entered]; z_block = 0 if all pins aligned within 0.8 mm (judged when the tips cross the face, latched while past) else -L | HANDOFF 7, 7.4, answers A/B, 7.7 (0.8 mm chosen on smoke5: rule2 R/P 0.88/0.97, rule1 0.90/0.99 at +-2 steps; 0.5 mm failed P 0.63) | `contact_rules.py`, `train_cam_dyna.py collect_imagined_rollout` |
| Imagined force stop: k_ep * max(0, c_ax - z_block) > 14.7 N (no entered factor), axial only (sim also stops on lateral; review R5) | answer B | same |
| Termination (success / force) with done masks; GAE cut at done; finished envs frozen; PPO losses and normalisation statistics over alive steps only (reduces exactly to v2 without termination) | HANDOFF 1.2 | `train_cam_dyna.py` `_compute_gae`, `_masked_mean`, `ppo_update` |
| Success bonus "remaining" = bonus x (H-1-t) on the success step; retreat penalty flag (0.0) | HANDOFF 2.1, 2.2, 5.2; kept by Qingxin 8.1-2 | `core.py RewardCfg`, `train_cam_dyna.py` |
| Force stop gives value 0 with no penalty (new; v2 had no termination) | kept by Qingxin 8.1-3; smoke gate: force-stop rates ~0 | same |

## 4. Networks: inputs / outputs

| change | reason | files |
|---|---|---|
| WM input 19-D -> 13-D [x(6), face_rel, u_now(6)]: grasp condition (6) removed; output unchanged | HANDOFF 1.4 | `cat_wm.py`, `cont_wm.py` |
| WM free-space gate removed (constructor raises if on); linear anchor kept only for r_pred (v2 nogate path); WM training mask min_fr -40 mm | HANDOFF 1.4; review R10, R19 | same, `train_cam_dyna.py` |
| Optional extra WM input width (0 in production; 18 only for the command-history measurement) | HANDOFF 2.3 / 5.2 | same, `scripts/piper_wm_cmdhist_check.py` |
| Critic privileged input 32-D -> 25-D (pin column and grasp condition removed). The critic can still infer the pin length (= port) as fr - x0 | HANDOFF 1.4; kept by Qingxin 8.1-1 (review R3) | `train_cam_dyna.py pack_priv` |
| Policy o23 / GRU 192 unchanged | HANDOFF 1.4 | — |
| ACT_SCALE translation 1.2/1.0/1.0 -> 0.9/0.9/0.9 mm (std now in the same mm units on all axes) | interpretation of HANDOFF 1.2; review R18 | `core.py` |
| Bug fix: zero-width cond reshape in gate-0 diagnostics | needed for 13-D | `cat_wm.py` |

## 5. Data

| change | reason | files |
|---|---|---|
| Offline pool: same size (32 grasps x 40 trajectories x 120 steps = 153,600 rows, 4 jitter blocks) but rule-obeying scripted primitives (search 35 %, hole entry 30 %, free air 20 %, rot 15 %), executed command stored, force / F_hat / alignment logged; npz protocol `dreamin_piper_v1`; collector seed 20261214 | HANDOFF 1.5; DECISIONS #8 | `scripts/piper_collect_offline.py` |
| Last row of each offline trajectory is not a WM transition (as v2) | review R41 | `cat_wm.py` |

## 6. Training settings

| change | reason | files |
|---|---|---|
| Runs: cont_mse_s{0,1,2}, cat_ar_mp03_s{0,1,2}, cat_ar_mp15_s0; 18 rounds x 96 online episodes; ensemble 5; everything else v2 (PPO, GAE, WM schedule, round structure) | HANDOFF 5.1; v2_run_stage1/2.sh; DECISIONS #10 (review R16) | `scripts/piper_pipeline.sh` |
| Start box x_g axial U[-35,-25] mm, lateral +-2 mm; u_cap U[1.25,2] train, 2.0 eval; horizon 240 | HANDOFF 1.2 | `core.py`, `train_cam_dyna.py` sampler |
| Only Cont / Cat GRU modes ported (modelfree, MLP, IL and stress lanes not ported) | HANDOFF 1.4 / 5.1 name Cont and Cat only; review R7 | `train_cam_dyna.py` |
| Resume refuses mismatching reward settings or rule constants | review R17 | `train_cam_dyna.py` |

## 7. Evaluation

| change | reason | files |
|---|---|---|
| Same suites, episode lists and injection sizes as v2 (dev 90, dev_inj 90, test 180, test_inj 180, unseen_f 72, unseen_g 276; verified against v2 archives); no look/hover/camera phase: eps sampled as in v2's error model; *_inj = independent scenes + area-uniform 0-5 mm lateral injection | HANDOFF 1.2 "same eval"; DECISIONS #6, #7, #11 (review R15) | `scripts/piper_eval.py`, `blindins/piper_unseen.py` |
| Metric "strict" = success (strict pose held 10 steps); dev selection logic unchanged | HANDOFF 1.2; review R20 | `scripts/v2_select_dev.py` |
| F vs F_hat rule agreement (sec. 7.2) and force-stop agreement logged | HANDOFF 7.2 | `piper_eval.py`, `train_cam_dyna.py` |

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
