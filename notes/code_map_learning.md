# DreamIn v2 learning pipeline: code map for the PiPER port

Repo root `R = third_party/ms_dreamin-v2-baselines`. All paths below are relative to `R` unless stated otherwise.
Line numbers are for the current checkout (read-only study, 2026-12-14). `wm.*` imports (Robot, geometry, Explorer,
diagnosis) resolve to `third_party/ms_automate-autodl/world_model/src/wm/`. The scripts insert
`ROOT/third_party/ManiSkill/world_model/src` on `sys.path` (train_cam_dyna.py:159, v2_collect_offline_wm.py:88,
v2_eval_cadfree.py:597), and that directory does not exist in this layout, so the path has to be fixed.

---------------------------------------------------------------------------------------------------------------------
## 0. Conventions (read this first)

| symbol | meaning | where |
|---|---|---|
| `x` (6) | hand pose relative to the true inserted pose H* in port axes: `[ax, y, z]` in mm, plus `rotvec*ROT_LEVER_MM` (17 mm lever, so the rot dims are in mm). `x[0]=0` means seated; negative means backed out | `relative_state(hand, H_star, R)*scale` train_cam_dyna.py:851,922; `scale=[1000]*3+[17]*3` :830; geometry in world_model `wm/sim/geometry.py:55` |
| `eps` (6) | pose of H* relative to the policy goal frame g. The policy sees `xg = x + eps` | core.py docstring:9-15; DiskErrorSampler v2_sim.py:35-120 |
| `cmd` (6) | commanded target pose (same frame as x). It integrates the actions: `cmd_t = limits(cmd_{t-1} + a_t)` | core.apply_cmd_limits core.py:223-252 |
| `a` (6) | policy action is a delta on `cmd`: `a = tanh(pre) * ACT_SCALE` (+ Gaussian noise u in imagination and the worker) | gru_policy.py:140-149; train_cam_dyna.py:555-560, 887-905 |
| lead `u` | `cmd - x`, the compliance lead. This is what the WM calls **`u_now`**. It is NOT the policy action | cat_wm.py:389 |
| `face_rel` / `fr` / `d_t` | `x[0] + pin_mm`: the pin tip position relative to the faceplate plane (>0 means the tip is in the hole). It uses the **true** pin length, so it is privileged (sim and imagination only) | cat_wm.py:388, cont_wm.py:138, train_cam_dyna.py:349,574,931,998, cat_wm.py:77 |
| `pin` | true pin length per grasp, in mm. Imagination uses the median over the grasp's offline rows | train_cam_dyna.py:1478-1483; worker train_cam_dyna.py:829 |
| `cond` (6) | `[port one-hot(4), grasp_pos_m*100, pitch_deg/45]` | v2_sim.grasp_cond v2_sim.py:134-143 |
| o23 / x23 | policy input per step: `[xg(6), ug=cmd-x (6), da=cmd_t-cmd_{t-1} (6), cov(5)]`. cov = running `[min dy, max dy, min dz, max dz, max dx0]` of xg relative to xg_0 | gru_policy.py:109-138 (`x23 = cat([f18, cov])` :133); f18 built at train_cam_dyna.py:871-880 (sim), :580 (imagination), v2_eval_cadfree.py:478-481 (eval, x already in cam frame), core.build_causal_start_obs core.py:255 |

Key constants (core.py): `HIST=8` :28, `ACT_SCALE=[1.2,1,1,.08,.08,.08]` :29 (a per-axis clip, so the max 3-D translation
step is 1.86 mm), `BOX=[55,14,14,3,3,3]` :30, `U_CAP=2.0` :31, `U_PHYS/V_PHYS` :37-38, `V2_STEPS=240` :46,
`ROT_LEVER_MM=17` :47, `L_HOVER_NOM_MM=20, HOVER_GAP_MM=15, APPROACH_GAP_MM=25` :48-50, `XG0_AXIAL_MM=-35` :51,
`EPS_LAT_RADIUS_MM=5, EPS_AX_MM=1.5, EPS_ROT_MM=0.75` :52-54, `FREE_SPACE_GATE_MM=4` :55,
`FIXED_GRASP_PITCH_DEG=-35, FIXED_GRASP_POS_M=-0.020, jitter 2deg / 1mm` :57-60.

The "1.2 mm per-step limit" is `ACT_SCALE[0]` (axial). Lateral is 1.0 per axis and rotation is 0.08 mm at the 17 mm lever
(0.27 deg) per axis. There is **no** 3-D-norm limit on `a`. The actual robot motion per step is bounded by the lead cap
`u_cap` (a 6-D norm over translation and lever-mm rotation) and not by `a`.

---------------------------------------------------------------------------------------------------------------------
## 1. End-to-end pipeline

### 1.1 Stages and processes
1. **Offline collection** `scripts/v2_collect_offline_wm.py` (orchestrated by v2_collect_and_stage1.sh: `--workers 24`).
   - The main process builds one job per train grasp (32 jobs; main :487-491) and runs a `spawn` Pool of CPU PhysX workers
     (:499-502). Each worker calls `_collect_grasp_worker` (:158-444) with `norender.apply()` and `wm_glue.state_only_robot()`
     (`_setup` :84-96).
   - Per grasp there are `jitter_blocks=4` fixed-grasp jitter draws (`sample_fixed_grasp` :202). For each draw:
     `robot.reset(episode_seed, pitch, pos)` → `setup_standoff_v2` (H* computed analytically, lift, corridor move to the
     standoff; v2_sim.py:170-220) → PhysX snapshot `st_standoff` (:207) → `cond_vec = grasp_cond(...)` (:208).
   - 40 trajectories x 120 steps per grasp, with 5 scripted primitives (`_sample_mode_plan` :133-155): far_push 25%,
     face_sweep 30%, hole_entry 20%, rot_jam 15%, free_air 10%. Placement is at :220-259. The primitive logic is at
     :293-389. The common limit and IK step is at :391-408.
   - Output: `data_v2/v2_train_states.npz` with keys `protocol, rot_lever_mm, x, xc, dx, cond, grasp, port, pin_mm, t, traj`
     (:591-604), plus `_meta.json` (:610-651).
   - CLI flags: `--split --grasps-dir --out --trajs-per-grasp 40 --steps-per-traj 120 --jitter-blocks 4 --workers 16
     --seed 20261208` (:449-456).
2. **Main loop** `scripts/train_cam_dyna.py` (one GPU process plus a `spawn` Pool of `--workers` CPU PhysX workers; :1751).
   - Load the npz. Guards check `protocol`, `rot_lever_mm` and `cond` (:1455-1473). Split masks are applied (:1474-1476).
     The 1-step transitions are built by `extract_1step_transitions` (cat_wm.py:809-865), returning hx (4x6), hxc (3x6),
     cmd, cond, pin, dx. Only rows inside `workspace_mask_np(min_fr_mm)` are used (:1485-1495).
   - Free-space anchor `A_lin, B_lin` (:1497-1543; `fit_free_space_anchor` cat_wm.py:164-223).
   - WM: CatAR or ContMSE ensemble (:1584-1621). **Round 0**: `train_wm_steps` runs 6000 steps (:1777-1790). Then come
     gate-0 diagnostics (`run_gate0_diagnostics` cat_wm.py:1095-1475) and saving `wm_r0.pt` (:1805).
   - Observation and critic normalization stats come from one exploratory imagined rollout (`explore_random=True`,
     :1818-1842).
   - **Per round r** (`--rounds 18` in the .sh files; argparse default 10, :1338):
     a. `--ppo-iters 12` iterations, each: `collect_imagined_rollout` (B=`--ppo-batch 1024`, H=`--horizon 240`) → `ppo_update`
        (:2015-2052).
     b. `collect_online_real_round` (:2064-2084) collects `--online-eps-per-round 96` real PhysX episodes over the 32 train grasps.
        Two thirds of the budget is spread uniformly. The remaining third is weighted by failure rate (:1042-1056). Each job is
        one grasp with one fixed-grasp jitter draw (:1090). The worker is `_real_rollout_worker` (:758-1014). Episodes alternate
        deterministic and stochastic: `stoch = (round+ep)%2==1` (:1081).
     c. Transitions are pushed to `online_bank` (cap 220k, :1575, :2092-2102). The anchor is refit from free rows (:2103-2130).
        Then come JS0 priorities (:2131-2132), `shrink_and_perturb(0.98)` (:2133), and `train_wm_steps` for 1500 steps with a
        40% base, 25% face_strata, 25% epistemic, 10% uniform mix (:1264-1327, :2134-2146).
     d. Gate-0 runs (:2161-2173). Saved per round: `wm_r{r+1}.pt`, `ckpt_r{r}.pt` (actor only, :2179-2192), `metrics.jsonl`
        and `train_state.pt` (:2225-2251).
   - So the totals are 18 rounds x 96 real episodes, and an ensemble of 5 (`--wm-members 5`, :1347).
   - The PPO update is recurrent PPO over full 240-step sequences (`ppo_update` :633-755, GAE :463-480,
     `gamma=.99, lam=.95` in RewardCfg). The critic is `AsymGRUValue(priv_dim=32, gru 128)` (gru_policy.py:171-241). The actor
     is `BlindGRUPolicy(192)` (gru_policy.py:39-168). `log_std` is a learned 6-vector clamped to [log .04, log `--max-std`].
3. **Eval** `scripts/v2_eval_cadfree.py` (Pool of Vulkan-rendering workers; `_init_worker` :593-618).
   - Per episode: `robot.reset` → `run_cadfree_port_perception` (:290-422: lift, Look-1 overview, Look-2 close-up with the D405
     noise model; returns `H_star_cam`) → optional `*_inj` lateral injection (:664-666) → `place_at_cam_preinsert` hover
     (cam_goal.py:1643-1786) at `L_HOVER_NOM+HOVER_GAP=35 mm` (:670-673) → PhysX snapshot. Then every controller runs
     `_run_blind_rollout` (:454-536) from the same snapshot.
   - Strict success and the max force are determined post hoc.
   - CLI flags: `--suites {dev,test,unseen_f,unseen_g,dev_inj,test_inj} --ctrl name=spec --t-hp --inject-radius-mm 5
     --clearance-mm --grasp-pitch-jitter-deg --grasp-pos-jitter-mm --steps 240 --u-cap 2.0 --seed --workers --vk-icd
     --limit --diag-only --allow-test --out` (:891-907). Controllers are loaded via `scripts/eval_live_cam.load_controller`
     (eval_live_cam.py:95-168), and the act_scale is guarded against ACT_SCALE (v2_eval_cadfree.py:445).

### 1.2 Mode / variant selection
`--mode` choices are at train_cam_dyna.py:95-104. The derived flags are at :1545-1548:
```
is_cat      = mode in (cat_ar_gru, cat_ar_frozen_gru, cat_ar_mlp, cat_ar_frozen_mlp)   # else ContMSE
freeze_wm   = mode in (*_frozen_*)          # no real collection, no pool
policy_type = "mlp" if mode in (cat_ar_mlp, cat_ar_frozen_mlp, cont_mse_frozen_mlp) else "gru"
modelfree_gru: no WM; PPO on real worker trajectories (record_ppo=True, :1896-2001)
```
Run names map to flags as follows (scripts/v2_run_stage1.sh:65-67, v2_run_stage2.sh:99-151):

| run name | command |
|---|---|
| `cont_mse_s0` | `--mode cont_mse_gru --seed 0` (min_p default 0.15; for Cont, `min_p<1` means TS1 random-member sampling, cont_wm.py:358-363) |
| `cat_ar_mp03_s0` / `cat_ar_mp15_s0` | `--mode cat_ar_gru --min-p 0.03` / `0.15` |
| `cat_ar_nogate_s0` | `--mode cat_ar_gru --min-p 0.03 --no-free-gate` |
| `cat_ar_mlp_s0` | `--mode cat_ar_mlp --min-p 0.03` |
| `*_xfer_*`, `cat_ar_r0frozen_gru_s0` | `*_frozen_*` with `--init-wm runs/.../wm_r18.pt` (or `wm_r0.pt`) |
| `modelfree_s*` | `--mode modelfree_gru` (staged `--resume` 24→54→84→108 rounds) |

Every train flag: `--mode --states --split --grasps-dir --out --seed --rounds --horizon --wm-steps-r0 --wm-steps-online
--wm-batch --wm-lr-r0 --wm-lr-online --wm-width --wm-depth --wm-members --wm-bins --min-p --no-free-gate --init-wm
--init-policy --init-log-std --critic-warmup-rounds --ppo-batch --ppo-iters --ppo-epochs --ppo-minibatches --target-kl
--max-std --grasp-stats-decay --pi-lr --v-lr --gru-hidden --online-eps-per-round --workers --resume` (:1331-1389).
Legacy shell scripts (`run_rs2_overnight.sh`, `run_b1_b2_followup.sh`) pass `--cam-bank`, which this argparse does
**not** accept. They are v1 leftovers.

### 1.3 Cont and Cat heads
- Both use the same input `_pack_from_x`: `cat([x, face_rel, clamp(cmd-x, ±u_feat_cap), cond])` with dimension 19
  (cat_wm.py:381-390, cont_wm.py:131-140). Both use the same E=5 Pre-LN ResMLP trunk (width 512, depth 4).
- **Cat**: 6 autoregressive 101-bin symlog heads (cat_wm.py:239-285). Training uses two-hot CE plus a z-loss (:508-553). The
  step uses PoE logit averaging, then min-p mode sampling, then a local 3-bin expectation (:627-720). Bins come from
  `build_symlog_bins(dx_f, pos_floor=2.0, rot_floor=0.14)` (train_cam_dyna.py:1586-1588).
- **Cont**: a 6-D regression head with variance-normalised MSE. The step uses the ensemble mean if `min_p>=1`, otherwise the
  TS1 random member (cont_wm.py:335-385).

---------------------------------------------------------------------------------------------------------------------
## 2. Exact locations

### 2.1 Action definition and clipping
- Actor: `a = tanh(pre) * act_scale` (gru_policy.py:145). `act_scale` is a buffer copied from `ACT_SCALE` (gru_policy.py:49,
  core.py:76-85), so it is stored in each checkpoint.
- Imagination: `u_act = tanh(pre) + std*N` (there is **no** clamp, so |u| can exceed 1), then `a = u_act*act_scale`
  (train_cam_dyna.py:555-560). Round-0 exploratory actions: `u_act ~ N(0, .65)`, axial `*0.4+0.55`, clamped to ±1 (:549-553).
- Sim worker: same at :887-905. Eval: `ctrl.act(obs, noise=False)` (v2_eval_cadfree.py:482-484).
- `apply_cmd_limits` (core.py:223-252), the shared limit function, is used in imagination (:562) and gate-0 (cat_wm.py:1422):
  ```python
  new_cmd = torch.clamp(cmd + a, -eps - box, -eps + box)   # BOX around g
  lead = new_cmd - x;  scale = min(1, u_cap / |lead|_6D);   return x + lead*scale
  ```
  Numpy copies of the same logic: train worker :906-911, collector :391-396 (box around `g_anchor`), eval :486-494
  (box around the cam origin = g), baselines/blind_env_core.py:314-320. After the limits, IK runs (`local_dls_ik`). If IK
  fails, the robot holds and `cmd_exec = x` (train :912-918, collector :397-403, eval :496-502). The stored `xc` and next
  `cmd` are **`cmd_exec`**, which means the executed command is already what gets stored.
- **The lead cap `u_cap`**: `U_CAP=2.0` (core.py:31). The training range is `U_CAP_MIN/MAX=1.25/2.0` (train_cam_dyna.py:106-107).
  Imagination draws per episode (:425-428). The worker draws per episode (:1080) and applies it at :907-911. The collector
  draws at :70-71 and :217. Eval uses `--u-cap` (:900). Gate-0 uses `U_CAP` (cat_wm.py:1260,1316,1422). The WM feature clamp
  `CAT_WM_U_FEAT_CAP=[3,3,3,U_CAP×3]` is at cat_wm.py:55. `u_cap` also enters the critic's privileged state.

### 2.2 Reward, anchor, strict, horizon
- `RewardCfg(w_p=.05, w_r=.025, bonus=1, w_c=.0025, gamma=.99, lam=.95)` (core.py:145-153).
- `reward(x, r_pred, pin, cfg)` (core.py:181-187):
  `-w_p|x[:3]| - w_r|x[3:]| + bonus*strict_pose(x) - w_c|r_pred|`. Here `x` is the NEXT state.
- `strict_pose` (core.py:156-178) requires `|x0|<1.25 & |x[1:3]|<2 & |x[3:]| < rad(4°)*17`. The pin argument is used only for
  shape checking.
- Ground-truth strict in sim, end of episode only: `diagnosis(_truth_rel(robot))` with depth <1.25 mm, lat <2 mm, ang <4°
  (train :968-972, collector :410-415, eval :511-516).
- `r_pred = dx - f_lin` where `f_lin = clip(cmd-x, ±U_PHYS)@A_lin.T + clip(x_t - x_{t-1}, ±V_PHYS)@B_lin.T`
  (cat_wm.py:705-717, cont_wm.py:366-377). This holds **even with the gate off**: r_pred still depends on the anchor. Sim
  version (modelfree only): train :930-938 (r_pred=0 when free); baselines/blind_env_core.py:88-111.
- Anchor fit: offline at :1497-1533. The offline core is stored permanently (:1534-1543). Online refit happens at :2103-2130 and
  is pushed via `wm.update_free_space_anchor`. The modelfree zero-offline fit is at :1959-1997.
- Horizon: `V2_STEPS=240` (core.py:46). `--horizon` (train :1339) drives the imagination loop (:533) and the worker loop (:870).
  Eval uses `--steps` (:899, loop :477). The collector uses `--steps-per-traj 120`.
- **There is no early termination and no done mask anywhere.** Imagination always runs H steps and bootstraps at t=H
  (:583-607, GAE :474-476). Worker and eval also always run `steps`. Force is only *logged* in eval (`max_force_n`,
  :507-509 via `scene.get_pairwise_contact_forces(charger, receptacle)`; see also scripts/v2_trace_force.py).

### 2.3 Free-space linear law and its gate
- Gate: `free = (x[0]+pin) < -FREE_SPACE_GATE_MM; dx = where(free, f_lin, dx_nn)` (cat_wm.py:709-715, cont_wm.py:370-375).
  MI/epistemic is zeroed where free (cat_wm.py:719, cont_wm.py:383).
- Switch: `use_free_space_gate = not args.no_free_gate` (train :1441). That sets `min_fr_mm = -12 if gate else -40` (:1442),
  which is the WM training workspace (`workspace_mask_np` cat_wm.py:73-85). The value is stored in the bundle cfg
  (cat_wm.py:773, cont_wm.py:433) and checked on resume and `--init-wm` (:1664-1668, :1766-1770).
- Other gate consumers: the sampler assertion that x0 lies outside the gate (:420-421); worker r_pred (:931); collector `free_air`
  mode and the ≥500-free-rows check (:294-308, :570-572); baselines step_reward (blind_env_core.py:96).

### 2.4 `grasp_cond()` and every consumer of `cond`
- Definition: v2_sim.py:134-143. A duplicate encoding exists in `load_grasp_metadata` (train :295-298, `rec["cond"]`, unused
  afterwards) and in `TrainStandoffSampler.sample` (:405-411, using the fixed grasp plus its own jitter, not the episode's real
  jitter).
- Collector: :208 (`cond_vec`), :425 (per row), :544/:554/:598 (saved as `cond`).
- Train: npz load guard (:1468-1473); `extract_1step_transitions(..., cond, ...)` (:1488-1506); `TransitionBank(cond_dim=6)`
  (:1572, :1575, cat_wm.py:871-1092, which stores, samples and persists cond); `set_input_stats` (:1615-1621); imagination
  `wm.step(..., cond, ...)` (:563); `pack_priv_32(..., cond, ...)` (:543, :585, :1242); worker `cond_vec` (:833) stored in
  transitions (:991) and ppo_trajs (:963); merge (:1109, :1157, :1185); modelfree batch (:1234); gate-0 (:1792-1803,
  :2161-2173).
- WM: `_pack_from_x`, `pack_features`, `set_input_stats`, `_norm_feat`, `_norm_from_x`, `loss_batch`, `loss_member_batches`,
  `score_js0`, `score_nll`, `step`, `forward` in both cat_wm.py (:381-739) and cont_wm.py (:131-403). Also gate-0
  (cat_wm.py:1197, :1227-1233, :1355-1360, :1408, :1423).
- Analysis: scripts/v2_shadow_wm_check.py:157, :267, :290.

### 2.5 Critic privileged state (`pack_priv_32`, train :338-360)
`[x(6), eps(6), cmd(6), fr=x0+pin, lat, tilt(rad), pin, cond(6), u_cap, in_hole=(fr>1), strict_now, mi]` = 32.
`PRIV_DIM=32` (:105). Modelfree fixed normalisation: `MF_PRIV_MU/SD` (:126-141). `mi` is the WM epistemic value from the
previous step (0 for modelfree). Port and grasp identity enter through `cond(6)`, and **also implicitly through `pin`**.

### 2.6 Observation o23
See §0. Sim: :871-880 (f18 window) → `pi.step_blind(f18_cur)`. Imagination: `ow` window (:517, :580) → `policy.step_blind`.
cov is computed inside the policy (gru_policy.py:116-131). Terminal obs is at :586-604. Modelfree batch uses
`compute_blind_coverage_seq` (gru_policy.py:22-36). The 8-frame window only matters for MLPPolicy, because the GRU uses only
the last 18 values (gru_policy.py:143).

### 2.7 Camera error ε
- v2 training uses **`DiskErrorSampler`** (v2_sim.py:35-120): axial U(±1.5), lateral area-uniform 5 mm disk with 4 quadrants
  balanced, rotation as a 3-D ball of 0.75 lever-mm. Imagination: `sampler.sample` → `eps_sampler.sample_torch` (:413).
  Real: `sample_np` with quad cycling (:1079).
- `cam_eps_bank` / `CameraErrorBank` (cam_goal.py:1792-1922, built by scripts/build_cam_eps_bank.py) is **not used by v2**
  `train_cam_dyna.py`. Only the v1 IL scripts use it (train_gen_il.py:142, train_il_bc.py:886).
- In eval, ε is not sampled. It is whatever the D405 perception error is (`D405NoiseCfg`, `sample_episode_hand_eye_bias`,
  cam_goal.py:154-217), plus the `*_inj` lateral injection (v2_eval_cadfree.py:768-775).

### 2.8 Look/hover phase and start state
- Imagination: `TrainStandoffSampler.sample` (:387-438) sets `xg0=[-35,0,0,0,0,0] + N(0,.06 mm / .006)`, `x0 = xg0 - eps`.
  The history is filled with x0 and `cmd=x0`.
- Sim train/collect: `setup_standoff_v2` (v2_sim.py:170-220: analytic `H_star = T_goal @ inv(T_hp0)`, lift, corridor move via
  `place_at_cam_preinsert`) then `place_with_offset_v2` (v2_sim.py:223-258). The true gap is `35 - L + eps0`
  (`v2_true_gap_mm` :146-154), placement is at `-eps` lateral and rotation, and there is a 2-waypoint kinematic fallback.
- Eval: perception (v2_eval_cadfree.py:290-422) then hover `place_at_cam_preinsert` (cam_goal.py:1643-1786).

### 2.9 Grasp jitter and port/split
- `sample_fixed_grasp` (v2_sim.py:123-131) gives -35±2°, -20±1 mm. Used in the collector (:202), worker job (:1090), and eval plan
  (:760-766, where the split.json pitch and pos are *ignored*, `plan_grasp_ignored` :762).
- `split.json`: `load_locked_split` (analysis_common.py:77) and `load_grasp_metadata` (train :276-320). Only `episode_seed`,
  `port` and `gid` from split.json are used for training. The axis comes from `grasps_dir/*/*/grasp.json`. The split is
  train 32 / dev 9 / test 12 grasps over ports A-D (`PORT_TO_ID` analysis_common.py:61).
- Imagination picks a grasp uniformly over the 32 train grasps (:398-403). The real round picks by quota (:1042-1056) and the
  worker builds `Robot(port)` (:817-819). Eval plan: eval_live_cam.py:275-330.

### 2.10 WM state and inputs
- Markov state `x(6)` = current pose. The input is `[x, face_rel, u_now=clamp(cmd-x), cond]` and the target is `dx = x_{t+1}-x_t`.
- `hist_x` (4 frames) and `hist_xc` (3 frames) are carried only for `v_now = x_t - x_{t-1}` in f_lin and r_pred
  (cat_wm.py:707) and for API compatibility. They do not enter the trunk (cat_wm.py:400-406).

---------------------------------------------------------------------------------------------------------------------
## 3. Imagination rollout (`collect_imagined_rollout`, train_cam_dyna.py:483-630)
```
st = sampler.sample(B, randomize_u_cap=True)               # x0, eps, pin, cond, u_cap        :505-512
ow = build_causal_start_obs(hx, hxc, eps)                   #                                   :517
for t in range(H):                                          #                                   :533
    pre, x23 = policy.step_blind(ow[:, -1])                 # actor                             :537
    s_priv = pack_priv_32(x, eps, cmd, pin, cond, u_cap, mi_prev); v_t = critic.step_value(...)  :543-545
    u_act = tanh(pre) + std*N ; lp = logp                   #                                   :555-558
    a = u_act*act_scale ; cmd = apply_cmd_limits(cmd, a, x, eps, box, u_cap)   # <-- RULES HERE (A) :560-562
    xn, rp, mi = wm.step(hx[:, -4:], hxc[:, -3:], cmd, cond, pin, min_p, return_mi=True)          :563
    r_t = reward(xn, rp, pin, rew_cfg)                      # <-- force / termination / bonus (B)  :564
    ghost metric g_15 |= (fr>1)&(lat>=1.5)                  #                                   :574-576
    roll hx, hxc(cmd), ow(nf=[xn+eps, cmd-xn, cmd-prev_cmd])   # rule-modified cmd must go here   :578-581
last_val = critic(obs_end, priv_end)                        # bootstrap, no done mask           :583-607
```
Where the rules go so that sim, imagination and real behave identically:
- **(A) pre-step action rules**: between :560 and :562. This needs per-env state tensors added at :530-531, namely `touched`,
  `z_touch` (axial x at first contact) and `retreating`, plus the previous-step force `F_prev`. With F̂ = k_ep·u_ax·1[d≥0],
  `u_ax = cmd[0]-x[0]` and `d = x[0]+pin`. Apply: if F≥1 and not entered (`x0 - z_touch < 2`), set `a[1:] = 0` (decide whether
  to also freeze the lateral/rot part of `cmd`, because the lead can still be nonzero). If F≥3 and not entered, set retreat mode:
  `a = [-0.9,0,...]` (or `cmd[0] = x[0]-0.9`) until `x0 ≤ z_touch-1.5`. The *executed* cmd goes into `hxc`, `ow` and `da`.
  The PPO `act_u`/`logp` keep the policy sample (the override is environment dynamics).
- **(B) post-step**: after :563, compute `F̂_{t+1}` from `xn` and `cmd`. Set `done_fail = F̂ > 14.7`. Update the strict counter
  `held = (held+1)*strict_pose(xn)` and set `done_succ = held>=10`. Apply the terminal bonus. Freeze finished envs (mask reward,
  value and obs after done). This needs a `done` tensor in the batch, plus `_compute_gae` (:463-480) and `ppo_update` (:633-755)
  must honour it (`v_next*(1-done)`). The terminal `last_val` (:583-607) only applies to envs that are not done. The metric
  `strict_rate` (:609) must become "succeeded".
- The exact same code must live in: the sim worker (:905-923 before IK, force read after `robot._command` as in eval :507-509,
  loop break on done); the eval rollout (v2_eval_cadfree.py:477-509); baselines/blind_env_core.py `step` (:303-340,
  returning `done`); the collector (:391-404); and the real-robot runner. Recommended: one shared `apply_contact_rules`
  function (torch + numpy) in core.py next to `apply_cmd_limits` (core.py:223), and one `ContactRuleState` dataclass.
- k_ep: sample per episode in `TrainStandoffSampler.sample` (:387-438) and the worker `ep_specs` (:1078-1087). It should probably
  go into the critic's privileged state.

---------------------------------------------------------------------------------------------------------------------
## 4. Change checklist for (a)–(h)

### (a) Drop `cond` from the WM input (19 → 13)
- [ ] cat_wm.py:50-53: `CAT_WM_IN_DIM = 6+1+6`. Rename `CAT_WM_FEATURE_MODE` (e.g. "markov13") so that old bundles are rejected
      by `from_bundle` (cat_wm.py:783, cont_wm.py:443).
- [ ] cat_wm.py:381-390 and cont_wm.py:131-140 `_pack_from_x`: drop `cond`. Then remove the `cond` argument from every method
      listed in §2.4, or keep the argument and ignore it.
- [ ] cat_wm.py:809-865 `extract_1step_transitions`: remove the cond column. `TransitionBank` (cat_wm.py:868-1092): remove
      `cond`, `cond_dim`, and the sample tuple arity (this changes `loss_member_batches` unpacking at cat_wm.py:526 and
      cont_wm.py:254, and `train_wm_steps` at :1310).
- [ ] Gate-0 (cat_wm.py:1095-1475): remove `cond`, `cond_g`, `cd_w`, `cd`.
- [ ] train_cam_dyna.py: the npz `cond` guard (:1468-1473), extract calls (:1488-1506), banks (:1572-1575), `set_input_stats`
      (:1615-1621), sampler `cond_b` (:405-411, :434), imagination (:511, :563), worker `cond_vec`/`out["cond"]`
      (:808, :833, :963, :991), merge (:1109-1188), modelfree (:1234), gate-0 calls (:1792-1803, :2161-2173),
      `load_grasp_metadata` cond (:295-298).
- [ ] v2_collect_offline_wm.py: stop writing `cond` (:208, :425, :538-561, :598), or keep it for analysis only.
- [ ] v2_sim.grasp_cond (v2_sim.py:134-143): delete it or keep it for analysis. Also scripts/v2_shadow_wm_check.py:157, :267, :290.

### (b) No free-space law: the WM predicts every step
- [ ] Make `use_free_space_gate=False` the default and remove the flag (train :1350-1354, :1441-1442). `min_fr_mm` follows the
      new start box (-40 now; the box start must lie inside `workspace_mask_np`, cat_wm.py:73-85, `lat<=16`, `x0<=5`).
- [ ] cat_wm.py:709-715 / cont_wm.py:370-375: delete the gate branch. Decide what happens to `r_pred` (cat_wm.py:717,
      cont_wm.py:377). Either drop the `-w_c|r_pred|` term and the A_lin/B_lin anchor entirely (train :1497-1543,
      :2103-2130, :1959-1997; `update_free_space_anchor`; `A_lin/B_lin` buffers; worker r_pred :930-938; blind_env_core
      anchor), or keep the anchor only for r_pred.
- [ ] Remove the sampler gate assertion (train :420-421). Review the bin floors `pos_floor=2.0, rot_floor=0.14` (:1586-1588) for
      the 0.9 mm steps. The neural WM now also needs free-space data (the collector must supply it, see (g)).

### (c) Policy unchanged; privileged critic without port/grasp identity
- [ ] `pack_priv_32` (train :338-360): drop `cond(6)`. Consider dropping `pin` (it identifies the port), or replacing it with
      `fr` only. Add rule state (`F̂`, `touched`, `z_touch - x0`, `retreating`, `held`, `k_ep`).
- [ ] `PRIV_DIM` (:105). Modelfree constants `MF_PRIV_MU/SD` (:126-141). `AsymGRUValue(priv_dim=…)` (:1552), `AsymMLPValue`
      (:238, :1555), `build_modelfree_ppo_batch` (:1240-1244).
- [ ] The actor (gru_policy.py) needs no change. However, `ACT_SCALE` is saved in its buffer, so (e) changes checkpoints and
      guards (v2_eval_cadfree.py:445, train :1726, scripts/v2_train_il.py:99, v2_collect_il_demos.py:97,
      baselines/make_ext_ckpt.py:16).

### (d) Contact rules in sim, imagination and real; WM stores executed actions
- [ ] Add a shared rule function and state in core.py (beside :223-252). Call it in imagination (train :560-562, state init
      :530-531), the sim worker (:905-911), eval (v2_eval_cadfree.py:486-494), the collector (:391-396), and blind_env_core.py
      (:314-320).
- [ ] Add a force read to the train worker, collector and blind_env_core, copying v2_eval_cadfree.py:507-509 (net
      charger↔receptacle force, last substep only; see v2_trace_force.py:10-11). Define F identically to the real F/T sensor.
- [ ] Imagination force F̂ = k_ep·(cmd0−x0)·1[x0+pin ≥ 0]: compute it from the WM state, and add k_ep sampling to the sampler.
- [ ] Executed actions are already stored: `xc_traj[t] = cmd_exec` (train :926, collector :408). Make sure the rule override
      happens **before** `cmd_cand`/IK so that `cmd_exec` is post-rule.

### (e) 0.9 mm 3-D translation per step, rot 0.08/axis, u_cap, horizon 240, early stop, force failure
- [ ] Translation norm: add a projection `a[:3] *= min(1, 0.9/|a[:3]|)` after `tanh*act_scale`. Put it in one shared place:
      `BlindGRUPolicy.act` (gru_policy.py:145), imagination (:560), worker (:905), and `apply_cmd_limits`. Change `ACT_SCALE`
      (core.py:29) to e.g. `[0.9,0.9,0.9,.08,.08,.08]`. Rot 0.08 is "lever-mm" (0.08/17 rad ≈ 0.27°); confirm the intended unit.
      Optional: does the 0.9 mm limit apply to `a` (the cmd increment) or to the robot motion? Robot motion is bounded by the
      lead `u_cap`, not by `a`.
- [ ] u_cap: U[1.25,2.0] train (train :106-107, :425-428, :1080; collector :70-71, :217) and 2.0 in eval (`--u-cap` :900). This is
      unchanged, but note it is a 6-D norm including lever-mm rotation.
- [ ] Early termination after strict held for 10 steps, and failure when F>14.7 N: there is no `done` anywhere today. Add it to
      imagination (§3B), GAE `_compute_gae` (:463-480), `ppo_update` batch masks (:657-663, :701-733), the worker loop
      (:870-946, break), the eval loop (:477), the blind_env_core step return, and gate-0 policy rollout (cat_wm.py:1418-1438).
      The sim strict-per-step check needs `diagnosis(_truth_rel(robot))` each step, or `strict_pose(x)` using H* (equivalent
      in sim).
- [ ] Horizon cap 240 stays as is (`V2_STEPS` core.py:46).

### (f) Terminal-bonus flag
- [ ] `RewardCfg` (core.py:145-153): add `term_bonus` and `use_term_bonus`. In `reward()` (core.py:181-187) or at the call sites
      (train :564, :939-946, blind_env_core.py:88-111), add the bonus on the `done_succ` step. Pass it through `rew_cfg_dict`
      (train :1060-1067) and `cfg_meta` (:1862-1890).

### (g) Offline collector redesign (touch → retreat → shift → touch, no sliding)
- [ ] Replace the primitives in v2_collect_offline_wm.py:293-389 and the mode plan :133-155. Remove the sliding modes:
      `face_sweep` spiral :331-356, `hole_entry` spiral :357-379, `far_push` "slide" :321-324, and free_air bounce :294-308.
      The new loop: touch (axial advance until the F rule triggers) → retreat (rule-driven) → lateral/rot shift in free air →
      touch.
- [ ] Apply the same contact rules and force read (d) inside the collector step (:391-408). Starting placements (:220-259)
      should come from the new box start (h).
- [ ] Update the free-rows sanity check (:570-572) and the meta fields (:610-643: `u_cap_range`, `act_scale`, mode counts).

### (h) Episode starts directly in a box in goal frame g (no look/hover)
- [ ] Imagination: `TrainStandoffSampler.sample` (train :387-438). Replace `xg0=[-35,0,…]` with a uniform box sample in g; keep
      `x0 = xg0 - eps`. Remove the gate assertion (:420). Update `MF_OBS_MU/SD` (:114-125), which is centred at -18/-35.
- [ ] Sim training: `place_with_offset_v2` (v2_sim.py:223-258) only places at axial `xg0=-35` with lateral `-eps`; generalise it
      to an arbitrary `x0 = xg0 - eps`. `v2_true_gap_mm` (v2_sim.py:146-154) has `XG0_AXIAL_MM` hard-coded. `setup_standoff_v2`
      (v2_sim.py:170-220) is still needed in sim to compute H* and park (Franka-specific motions: lift, overview pose,
      `place_at_cam_preinsert`). Worker call site: train :845. Collector call sites: :231, :238-259.
- [ ] Eval: drop `run_cadfree_port_perception` and `place_at_cam_preinsert` (v2_eval_cadfree.py:655-680) and use the new
      box start (env agent). Also remove the hover constants (`L_HOVER_NOM_MM`, `HOVER_GAP_MM`, `APPROACH_GAP_MM`,
      `XG0_AXIAL_MM`, core.py:48-51) from all consumers.

### Robot-specific (Franka → PiPER) items touched by the learning code
- `local_dls_ik` and `robust_kinematic_move` (cam_goal.py:635-878); `place_at_cam_preinsert` (7-DOF corridor IK, cam_goal.py:1643);
  `robot._command(q7)` (world_model `wm/sim/env_adapter.py:149-152`, which appends a gripper `-1.0`); `qpos()[:7]` slices in
  cam_goal.py. These need to become PiPER 6-DOF.
- `FIXED_GRASP_*` and the jitter (core.py:57-60). Eval validates them against env ranges and the housing window
  (v2_eval_cadfree.py:733-749).
