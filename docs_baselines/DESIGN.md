# Fair baselines for DreamIn v2 — design and provenance (draft, 2026-12-10 Toronto)

Status: code written, review rounds 1-2 done (fixes applied); numbers below are measured unless marked "planned".

## 1. Fairness rule (decided by Qingxin)

Every learning baseline gets the same data as DreamIn: the same offline pool (1280 trajectories x 120 steps =
153,600 transitions, all from the 32 train grasps) plus 414,720 real online simulator steps, on the same task
(32 train grasps of data/split.json, grasp jitter `sample_fixed_grasp`, start error `DiskErrorSampler` with quadrant
cycling, u_cap ~ U(1.25, 2.0) mm, 240-step episodes, same reward, same observation information), official default
hyper-parameters (no tuning), 3 seeds, the same locked evaluation. Budgets are reported as real simulator steps.

Budget extension (Qingxin, 2026-12-10): every online baseline trains to 10 x 414,720 = 4,147,200 learner env steps
and saves an agent snapshot after exactly k x 414,720 learner env steps, k = 1..10 (pre-registered). Every snapshot
gets the same locked evaluation; no snapshot is chosen on test. Main table: k = 1 (the equal budget). Also reported:
strict success vs. real simulator steps, and per baseline the first k reaching DreamIn's test success
(Cont 89-99 %, Cat 84-93 %) or "not reached by 10x". How each codebase counts steps:
| baseline | learner env steps counted by | 10x setting | snapshot rule |
|---|---|---|---|
| DreamerV3 | Driver steps incl. the reset obs (241 per episode, no action repeat) | run.steps 4,164,480 | step = k x 416,448 (= k x 1728 episodes) |
| TD-MPC2 | `_step` (one env step per iteration, no action repeat) | steps 4,147,199 (loop runs steps+1) | after env step k x 414,720 |
| RLPD | loop index i (one env step per iteration) | max_steps 4,147,199 (loop runs max_steps+1) | after env step k x 414,720 |
| WSRL | online iterations after the resumed offline step 250,000 | num_online_steps 4,147,200 | after k x 414,720 online steps |
Not counted (official behaviour, kept): the codebases' own periodic evaluation episodes (RLPD 10 every 5k steps,
WSRL 20 every 20k, TD-MPC2 10 every 50k, DreamerV3 none) run extra simulator episodes that never enter training
data; RLPD/WSRL use a separate env for them, TD-MPC2 uses its training env. BC has no online data (unaffected).

DreamIn's own online data, measured from runs_v2_cadfree/{cont_mse,cat_ar_mp03}_s*/metrics.jsonl: 18 rounds x 96
episodes, 0 placement failures, 0 worker errors -> exactly 414,720 steps per seed.

## 2. Shared environment (baselines/blind_env_core.py)

* Episode logic is a copy of `_dv3_rollout_worker` (scripts/v2_train_dreamerv3.py), which matches DreamIn's
  `_real_rollout_worker`. **Measured equivalence** (baselines/test_env_equivalence.py, 3 grasps x 2 episodes, same
  grasp/jitter/eps/u_cap/actions): max |obs difference| = 0, max |reward difference| = 0, identical final
  depth/strict. Speed: ~35 simulator steps/s per CPU core including setup (480 steps + setup in 13-15 s).
* Runs in its own process with the simulator Python (`wmins`), reached over a local socket
  (blind_env_client.py / blind_env_server.py), so each official codebase keeps its own Python environment.
* Differences from DreamIn's collector (intentional):
  1. Grasp choice: uniform over the 32 train grasps. DreamIn allocates 2/3 uniformly and 1/3 weighted by each
     grasp's recent failure rate — that curriculum is part of DreamIn, not of the baselines.
  2. Reward anchor (A_lin, B_lin) of the small free-space term (w_c = 0.0025): DreamIn's initial anchor read from
     wm_r0.pt, fixed. All 6 DreamIn runs (cont_mse_s0-2, cat_ar_mp03_s0-2) have identical wm_r0 anchors (max
     difference 0.0). DreamIn refits it each round; baselines keep the initial one.
  3. Placement / standoff failure: the env redraws (counted in `stats`). DreamIn records it as a failed episode
     without data; DreamIn had 0 such failures, so this does not change budgets.
  4. 3 episodes per grasp setup (DreamIn: 2-3 per grasp per round from one standoff snapshot).
* Observations: `o23` (f18 + 5-number search record, exactly `_make_o23`) for recurrent DreamerV3; `stack8` =
  the last 8 o23 frames (184 numbers, oldest first; frames before t=0 repeat o23_0) for the memoryless learners
  (RLPD, WSRL, BC, TD-MPC2). 8 = DreamIn's history window HIST. o23 of a "before start" frame equals o23_0 because
  the evaluator's history repeats x_0 with zero command terms, so the convention is identical at train and eval.

### 2b. Why stack8 for the memoryless baselines (confirmed by Qingxin, 2026-12-10)
TD-MPC2, RLPD, WSRL and BC get `stack8` (the last 8 o23 frames, 184 numbers); DreamerV3 gets o23 with its own RSSM memory.
1. Their official networks have no recurrence. Adding a GRU would rewrite the algorithms (recurrent replay, burn-in),
   which breaks the minimal-change rule; frame stacking is the only minimal way to give them history.
2. 8 = HIST, the same window DreamIn's own memoryless ablation uses (cat_ar_mlp: MLPPolicy on 8 x f18 = 144 numbers,
   no cov5). The baselines get 8 x o23 = 184 (with cov5), which is still no more information than DreamIn's GRU
   policy (all past o23).
3. Reference numbers, seed 0, strict success on test / test_inj / unseen_f / unseen_g: Cat GRU 92.8 / 72.8 / 95.8 /
   60.9 vs Cat MLP stack8 84.4 / 38.9 / 73.6 / 19.6 (results_v2_cadfree/final_eval_s2_abl.json). Memory matters, so
   the set includes both memory-based baselines (DreamerV3, recurrent PPO) and memoryless ones.

## 3. Offline pool conversion (baselines/convert_pool.py, ONE file for every baseline)

Output: /root/autodl-tmp/bl_runs/pool/pool_conv_C_s20261210.npz (seed 20261210, `--eps_mode start_frame`, option C
chosen by Qingxin). Per trajectory: eps lateral/rotation = -x_0[1:6] (every start lies at lateral/rotation 0 in the
policy frame, as (up to placement error, <= 1 mm / 0.6 deg) in every online and evaluation episode, and as in the scripted collector's own g frame whose BOX it
used); eps axial from DiskErrorSampler U(-1.5, 1.5) mm (the sampler's lateral quadrant cycling has no effect here). Measured with option C:
all starts have |xg_0[1:6]| = 0, xg_0[0] in [-42.2, -15.3] mm (online/eval starts: about -35 mm; 901 of 1280 pool
trajectories start 2.5-22 mm from the faceplate — a property of the pool). 231 of 1280 trajectories (7 of the 98
strict-success ones) have |x_0 lateral| > 5.0 mm (max 6.05) or |x_0 rotation| > 0.75 mm at 17 mm (max 1.04 mm =
3.5 deg), i.e. eps slightly outside the online sampler's support; flagged per trajectory (`eps_in_range`).
Handling (Qingxin, Q2 = a): all 1280 trajectories are used (BC: all 98 strict-success ones), as is — the same data
DreamIn uses (its world model trains on all 1280); the flag is only recorded. The first conversion (eps independent of the start pose,
pool_conv_s20261210.npz) is superseded. o23/stack8 built with the env's own O23Tracker,
a_t = clip((c_t - c_{t-1}) / ACT_SCALE, -1, 1) with c_{-1} = x_0, rewards with the env's step reward and the fixed
anchor, x_120 = x_119 + dx_119, first step flagged, last step = time-limit truncation.
Measured: 98 trajectories end in strict success (same as the collector's count), 380 of 153,600 action steps
(0.25%) needed clipping (371 of them axial, the first push step where the command jumps by the full lead),
mean reward -1.03 per step.
Checks (baselines/test_converter_equivalence.py, live env episodes): rebuilt o23/stack8 differ from the env's by
at most 3.8e-6 (float32 storage of x), rewards identical; replaying the recovered actions reproduces the executed
commands to 0.001 mm when no action needed clipping; a clipped first step changes the trajectory (up to ~1.5 mm)
— a property of the incremental-command action space, reported above.

## 4. Per baseline

Common: 3 seeds (0, 1, 2), snapshots at k x 1x (k = 1..10, section 1), each evaluated by the locked evaluator through an external-controller
adapter (baselines/ext_controller.py: the policy runs in its own env/process; the adapter rebuilds o23 / stack8
from the evaluator's f18 history with the same arithmetic, clips the action to [-1, 1], scales by ACT_SCALE).

### 4.1 DreamerV3 — github.com/danijar/dreamerv3 @ e01491f (ext/dreamerv3)
Config `dmc_proprio` (size1m, train_ratio 1024, batch 16 x 64, replay_context 1), all defaults except:
| change | reason |
|---|---|
| suite `blind` registered in main.py ctor + `env.blind: {use_seed, use_logdir}` in configs.yaml | plug in the shared env (per-env seeds = hash(seed, index), as upstream does for other suites) |
| `run.prefill` + `_prefill_replay` in embodied/run/train.py | pre-fill replay with the converted pool: rows laid out exactly as the Driver records online steps; replay-context latents = zeros (= RSSM initial state); DreamerV3 recomputes stored latents when it trains on them; online-queue disabled during prefill |
| final `cp.save()` at the end of train() | upstream only saves every 15 min; we evaluate the final agent |
| `run.steps 4164480` (10x) | DreamerV3 counts the reset observation of every episode as a step (241 per episode): 1x = 1728 x 241 = 416,448 gives 414,720 real simulator steps |
| `run.debug False`, `jax.prealloc False`, `logger.outputs jsonl` | execution/logging only (parallel env processes; several runs share the GPU) |
| `run.envs` 16 (official default) where >= 18 CPUs are free, 8 on the 12-CPU container | default 16 parallel envs > 12-CPU budget; execution setting; must divide 1728 so every snapshot falls on an episode boundary |
| `run.milestones` | agent-only snapshots at k x 416,448 (10x budget) |
Eval: official `agent.policy` (always samples; upstream has no deterministic mode; upstream eval_only does the same).
Smoke (4 envs, 4,820 steps): prefill 1280 episodes OK; 18.5 env steps/s with ~1 update per step (GPU 46% busy).

### 4.2 TD-MPC2 — github.com/nicklashansen/tdmpc2 @ 332f19e (ext/tdmpc2)
Default config, model_size 5 (README default), task `blind-insert`, steps 4,147,199 = 10x - 1 (loop runs steps+1 env steps).
Discount: official heuristic from episode length, 240 -> 47/48 ~ 0.979 (Qingxin: keep official).
| change | reason |
|---|---|
| envs/blind.py + one line in envs/__init__.py | the shared env as a TD-MPC2 task (stack8, Timeout 240, never terminal); import errors are not silenced |
| buffer capacity = buffer_size (1M) when prefill is set | upstream caps capacity at `steps`; the pool would be evicted |
| `prefill` config key + `_prefill` in train.py (Buffer.load) | rows laid out as OnlineTrainer.to_td (NaN placeholders on row 0) |
| final agent.save (duplicate of the logger's own final.pt, harmless); `milestone_every` snapshots (models/milestone_<n>.pt) | explicit final save; 10x budget |
Eval: agent.act(obs, t0, eval_mode=True) (as TD-MPC2's own eval), on GPU (official code is cuda-only).

### 4.3 RLPD — github.com/ikostrikov/rlpd @ c90fd4b (ext/rlpd)
README defaults: configs/rlpd_config.py (10 critics, 2 min-Q, LayerNorm), utd 20, start_training 5000, batch 256,
offline_ratio 0.5; max_steps 4,147,199 = 10x - 1 (loop runs max_steps+1 env steps).
| change | reason |
|---|---|
| drop d4rl/dmcgym imports; register BlindInsertion-v0 | no D4RL tasks |
| `PoolDataset` (same post-processing as D4RLDataset) | the converted pool as the offline dataset |
| (none for `log_dir`) | `log_dir` is absl.logging's own flag, used as upstream; the launcher passes the run directory (an earlier extra definition crashed with DuplicateFlagError and was removed) |
| final checkpoint save (absolute log dir for orbax); `--milestone_every` snapshots (log_dir/.../milestones); log training strict success | evaluate every k x 1x snapshot |
Eval: agent.eval_actions (deterministic, as RLPD's evaluate()).

### 4.4 WSRL — github.com/zhouzypaul/wsrl @ ad4dc12 (ext/wsrl)
Pre-train: Cal-QL (Qingxin's decision), `--use_redq`, config locomotion_cql (dense reward family), 250k offline
steps, reward scale 1 / bias 0 (locomotion settings; upstream has no Cal-QL script for locomotion — it uses CQL
there because MC returns are hard to estimate). Known limitation: MC returns of the 120-step pool trajectories are
computed to the truncation point without bootstrap (upstream behaviour); with mostly negative rewards they are not
lower bounds. Fine-tune: WSRL script defaults — SAC, config locomotion_wsrl, utd 4, batch 1024, warmup 5000,
no offline data retention, 4,147,200 (10x) online steps.
| change | reason |
|---|---|
| guard d4rl/mj_envs imports; env type `blind` (dense, handled like locomotion) | no D4RL tasks |
| pool via `qlearning_dataset_and_calc_mc(..., dataset=pool)` / get_d4rl_dataset body | same functions as for D4RL data |
| eval success = strict success | upstream uses D4RL normalized score |
| save the final online checkpoint; `--milestone_every` snapshots (save_dir/milestones, never pruned); resume asserts step == 250,000; gym seed passed to the env | 10x budget; upstream keep=30 would prune snapshots |

### 4.5 BC — WSRL's BCAgent (ext/wsrl/wsrl/agents/bc.py)
Defaults of BCAgent.create (MLP 256x256, Gaussian policy, Adam 3e-4, 1000 warmup + cosine decay over 1M steps),
1M gradient steps (WSRL's default num_offline_steps), batch 256, trained only on the 98 pool trajectories that end
in strict success (98 x 119 = 11,662 transitions after dropping the time-limit transition), no online data. Eval: mode of the policy (argmax=True).

Offline data layout: like d4rl.qlearning_dataset (terminate_on_end=False) the time-limit transition of every pool
trajectory is dropped for RLPD, WSRL-SAC and BC (119 of 120 kept); Cal-QL's own loader drops it itself.

### 4.6 Kept / dropped
Kept: model-free PPO `mf_strong` (online only, compare on total real steps) and straight push.
Dropped: BC / diffusion policies distilled from DreamIn's own seed-0 policies (il_bc_s*, il_dm_s*): not independent.

## 5. Evaluation
`scripts/v2_eval_cadfree.py --allow-test --seed 20261208 --suites test test_inj unseen_f unseen_g` plus stress
tests `--clearance-mm 0.25`, `--clearance-mm 0.15` (suites test test_inj unseen_f), and
`--grasp-pitch-jitter-deg 5 --grasp-pos-jitter-mm 3` (suites test test_inj). Evaluator change: a 5-line branch in
eval_live_cam.load_controller for policy_type "external", and external controllers receive the per-episode seed
on reset (like the generative policies). Episodes whose rollout raises are recorded by the evaluator as
"exception": we check that count is 0 for every result file.

## 5b. Portability
All launchers source baselines/paths.sh: repository root from the script location, pool / python paths from
BL_POOL, BL_PY_{DV3,TDMPC2,RLPD,WSRL}, BLIND_SIM_PY (defaults = AutoDL container paths). Policy descriptors (make_ext_ckpt.py) store absolute paths: they are generated on the evaluation machine. Run directories are
command-line arguments. The final evaluation of all methods (DreamIn included) runs on one machine stack, or a
per-episode equivalence check between stacks must pass first.

## 6. Open items
* RESOLVED (HANDOFF 35.6): the paper and the true count are 568,320 real sim steps = 414,720 online + 153,600
  offline pool transitions (1,280 x 120); the earlier "545,280" here was wrong. Note: RLPD's D4RL-style loader
  (gym_blind_env.pool_d4rl_dict(drop_timeouts=True), ext/rlpd/rlpd/data/pool_dataset.py:16) drops the final
  (time-limit) transition of each of the 1,280 pool trajectories, so RLPD trains on 152,320 of the 153,600.

## 7. Decision log (newest last; Toronto time)
| when | decision | by | reason |
|---|---|---|---|
| 12-10 | WSRL pre-training = Cal-QL as in the official code | Qingxin | official WSRL recipe |
| 12-10 | TD-MPC2 discount = official heuristic (0.979 for 240 steps) | Qingxin | official default |
| 12-10 | pool eps option C (start at lateral/rotation 0 in the policy frame) | Qingxin (Q1) | matches every online/eval start and the collector's own frame |
| 12-10 | use all 1280 pool trajectories, incl. 231 with eps slightly outside the online range | Qingxin (Q2) | same data as DreamIn (its world model uses all 1280) |
| 12-10 | 10x budget, snapshots at k x 1x (k=1..10), all evaluated | Qingxin | HANDOFF sections 7-8 |
| 12-10 | split: DreamerV3 on Trillium (24 h jobs, resumes from its logdir checkpoint incl. replay chunks); RLPD/WSRL/TD-MPC2 on Fir (7 d) or the AutoDL container | Qingxin (HANDOFF 10) | only DreamerV3 has official resume; no resume code added to other codebases (minimal-change rule) |
| 12-10 | drop the time-limit transition of each pool trajectory for RLPD/WSRL-SAC/BC (119 of 120 kept) | agent | what d4rl.qlearning_dataset does for the official D4RL loaders; Cal-QL's loader does it itself |
| 12-10 | DreamerV3 eval: official sampled policy (mode='eval'), sampling counter set from the evaluator's episode seed | agent | official eval behaviour; makes results independent of worker scheduling |
| 12-10 | official periodic in-training evaluations kept (not counted in the budget) | agent | official defaults; they never enter training data |
| 12-10 | DreamerV3 run.envs: 16 (official default) where >= 18 CPUs are available (Trillium quarter node: 24), 8 on the 12-CPU container | agent | execution setting; must divide 1728 episodes so every snapshot is an episode boundary |
| 12-10 | DreamerV3 snapshots stay on its counted steps (k x 416,448); a real-simulator-step counter (transitions without reset obs) is saved in every checkpoint and snapshot | agent | each resume across 24 h jobs abandons the in-progress episodes of all envs, so real steps at a snapshot = k x 414,720 minus about ENVS per resume (16 per resume, < 0.001 %); the counter reports the exact number |
| 12-10 | launchers refuse a non-empty run directory (WSRL: an existing finetune dir) | agent | RLPD's snapshot save would fail hours in, TD-MPC2's would silently overwrite |
| 12-10 | runs on the AutoDL container are checked at 2x before anything else: as soon as the 1x and 2x snapshots exist they get the locked evaluation (plus a training-curve sanity check); the runs themselves keep going toward 10x and are stopped only if the check shows a problem | Qingxin (request) + agent (how) | RLPD/WSRL/TD-MPC2 have no official resume, so stopping at 2x and continuing later would mean retraining from step 0; the snapshots are identical either way |
| 12-10 | placement: TD-MPC2 on an H100 (Fir, 7-day jobs, no resume code added); RLPD, WSRL, BC on the AutoDL container; DreamerV3 on Trillium (official resume) | Qingxin | TD-MPC2 measured ~4.1 env steps/s on the RTX 4080 SUPER (10x = ~11.7 days); lighter methods fit the container |
| 12-10 | container hosts at most 4 concurrent runs (measured/derived RAM: RLPD ~10 GB, WSRL ~6.7 GB, BC ~3.7 GB peak per run; 2 CPU workers each; budget 41 GB / 12 CPU shared with another team): 3 WSRL seeds + BC seeds one after another; the 3 RLPD seeds go to Fir (7-day GPU jobs, ~3.4 d each) | agent | no steps/seeds cut; RLPD's official replay capacity = max_steps (6.2 GB at 10x) does not fit next to WSRL |
| 12-10 | WSRL keeps its official replay_buffer_capacity 2e6 (FIFO: at 10x it trains on the latest 2M of 4.15M online steps) | agent | official default; at 1x (414,720) nothing is evicted, so the main table is unaffected |
| 12-11 | container envs: RLPD = venv on the dv3 env (jax 0.4.33, numpy 1.26.4, optax 0.2.5, chex 0.1.90 shared; flax 0.8.5, tfp 0.24.0, gym 0.23.1, orbax 0.6.4 added); a sitecustomize.py imports tensorflow_probability.substrates.jax | agent | avoids re-downloading CUDA wheels; RLPD's requirements are lower bounds and all are met; optax/chex differences do not touch the ops RLPD uses; the tfp attribute access in rlpd/distributions needs the explicit import when TensorFlow is absent (code unchanged) |
| 12-11 | WSRL env: README pins (jax/jaxlib 0.4.20, flax 0.7.5, orbax 0.3.5, distrax 0.1.2, chex 0.1.82, optax 0.1.5, numpy 1.26.4, scipy 1.11.2, gym 0.23.1) but the cuda12/cudnn89 jaxlib build instead of the README's cuda11 | agent | the container driver/GPU stack is CUDA 12+; same jax version |
| 12-11 | requirements used only by D4RL/MuJoCo/video/dev paths are not installed (RLPD: gym[mujoco], dm_control, dmcgym, d4rl, moviepy, imageio; WSRL: mujoco, mujoco-py, dm_control, pre-commit, cython, patchelf) | agent | those code paths are not used (imports guarded/removed, video off) |
| 12-11 | add checkpoint/resume to RLPD, WSRL and TD-MPC2 (agent incl. optimizer states and RNG, replay buffer, loop counters; saved at episode boundaries) plus a stop-at-k option; algorithm, hyper-parameters and data unchanged | Qingxin | run to 2x first and continue later without retraining; lets TD-MPC2 use 24 h / 7 d job chains |
| 12-11 | RLPD x3 on the container after all, run to 2x first (BL_STOP_K=2; RAM ~5 GB each at 2x); later continuation from the resume state on whichever machine has room | Qingxin + agent | Qingxin: maximise parallel use, 2x first; with resume no work is lost |
| 12-11 | resume of the simulator is restored exactly at the task level (grasp, placement error, u_cap from the saved numpy RNG and counters); the motion planner's own RNGs (mplib/OMPL) are not part of the state and are not seeded, as in DreamIn's training env | agent | seeding them would change the env relative to DreamIn's; measured: 12/12 episodes after a restore bit-identical (2 seeds) |
| 12-11 | DreamerV3 env seed salted with the number of episodes the env index already finished (adapter only, official code unchanged) | agent | official resume restarts envs with the same seeds and would replay the first job's task sequence; the salt gives a fresh independent sequence, same distribution |
| 12-11 | Qingxin (HANDOFF section 16): container GPU/CPU saturated by 9 jobs; RLPD s0-s2 and WSRL s0-s2 also submitted, same seeds and settings, from scratch, to Trillium/Fir (1 GPU per job, 24 h chains with resume states every 48,000 steps); the container copy of a seed is stopped only after the remote copy runs and is confirmed faster; one result per seed is kept; no state is moved across machines | Qingxin | speed; reproducibility (different GPUs) |
| 12-11 | the locked evaluator renders cameras and needs a GPU: Alliance evaluations run on GPU nodes (Fir CPU-only test failed: "failed to find a rendering device"); the per-episode equivalence check is repeated on a Trillium GPU node | agent | measured |
| 12-11 | evaluator equivalence Trillium vs container (dev + dev_inj, 12 episodes each, straight push + DreamIn cat_ar_s1@r17): NOT bit-identical (perception/physics differ by ~0.001-0.2 mm across CPU/GPU stacks); strict outcome agrees on 47/48 controller-episodes (DreamIn dev_inj 7/12 vs 6/12). Rule (5) therefore applies literally: the FINAL evaluation of every method, DreamIn included, runs on ONE machine stack. Chosen: Trillium GPU nodes (1 H100 + 24 cores per job; the container is saturated by training); DreamIn and the kept baselines (mf_strong, straight push) are re-evaluated there with the same locked command. Interim 1x/2x numbers are labelled with the machine they ran on | agent | measured; speed; one stack for the paper table |
| 12-11 | DreamerV3 x3 launched on Trillium (24 h chains, 16 envs, official resume); measured ~37-39 counted steps/s on an H100 (10x ~ 30 h) | agent | smoke: checkpoint loaded, prefill skipped, salted env seeds, milestones exact |
| 12-11 ~23:45 | Qingxin (HANDOFF section 17, overrides the container part of section 16): to get 2x results fast the container keeps only RLPD s0, WSRL s0 and BC s0/s1/s2 (BC seeds in parallel). RLPD s1/s2 and WSRL s1/s2 were stopped on the container at Toronto 23:45 (process groups 69859, 69861, 58239, 58241, command lines checked first; they had run ~50 min / ~1.6 h, results discarded) and restarted from scratch on Trillium (rrg-cglee, 1 H100 each, BL_STOP_K=2); Fir copies stay queued as alternates, whichever starts first is kept and the other cancelled; Fir s0 jobs cancelled. RLPD s0 / WSRL s0 are evaluated with the locked evaluation at 1x and 2x as soon as the snapshots exist | Qingxin | container saturated (RLPD ~4 env steps/s with 9 jobs) |
| 12-11 | Trillium forbids sbatch from compute jobs: chains are pre-submitted from the login node as N dependent jobs (afterany); a job finding DONE exits at once | agent | measured (smoke) |
| 12-11 ~00:00 (before any baseline evaluation exists) | RACE RULE for duplicate copies of the same seed (container vs Trillium vs Fir; same settings, each from scratch): the copy whose 2x resume state (state_829440) is written FIRST (file mtime, compared in UTC) is kept; every other copy of that seed is cancelled at that moment and its snapshots are never evaluated or reported. Never chosen by performance | Qingxin (HANDOFF section 18) | prevents selection on results |
| 12-11 | Qingxin (HANDOFF section 18): fill the idle half of the container (measured ~6/12 CPU, GPU ~6%): add jobs one at a time, a few minutes apart, measuring RLPD s0 / WSRL s0 speed; stop adding if either drops by more than ~15 %; target ~10-11 busy cores. Order: RLPD s1 and WSRL s1 race copies (new run dirs main/*_s1_race, from scratch, BL_STOP_K=2), then TD-MPC2 s0 only once its resume code is reviewed | Qingxin | use the idle capacity without slowing the main seeds |
| 12-11 ~00:10 | BC seed 2 (container) diverged to NaN between update 40k and 60k (official defaults); stopped by WSRL's action-range assert. Question Q3 to Qingxin (options: report as diverged / last-finite-checkpoint rule with denser saving / numerical fix for all BC seeds); seed 2 not restarted until decided | agent | fairness/method question, no rule settles it |
| 12-11 ~00:15 | resume equivalence tests PASSED on the container (CPU JAX): RLPD and WSRL runs resumed from the uninterrupted run's own state at m equal it bit for bit at 2m (agent incl. optimizer/RNG, replay buffer, data RNGs, simulator states); stop_at -> BL_RESUME=1 path works for both | agent | baselines/test_resume.sh |
| 12-11 | TD-MPC2 keeps its official buffer_size 1M (FIFO): pool 154,880 rows + online rows; nothing evicted up to 2x (984,320 rows), the pool is overwritten after ~845k online steps (beyond 2x) | agent | official default, same policy as WSRL's 2e6 capacity; the 1x main table is unaffected |
| 12-11 ~00:35 (pre-registered before any baseline evaluation exists) | Qingxin (HANDOFF section 19): RLPD and WSRL seeds 0, 1, 2 run on Trillium (rrg-cglee, 1 H100 each) from scratch to 10x without stopping at 2x. The FINAL result of every seed is the Trillium copy (same GPU type, same machine stack as all final evaluations). The container copies (RLPD s0 / WSRL s0 to 2x, RLPD s1 / WSRL s1 race copies) are previews only: never final results, never continued on another machine. This REPLACES the section 18 race rule ("first to reach 2x is kept"). Fir copies of RLPD/WSRL are cancelled (Fir is a different machine stack) | Qingxin | one GPU type / one machine stack for every final number |
| 12-11 ~00:40 | Trillium 10x chains submitted: RLPD s0-s2 as 5 x 24 h dependent jobs (measured ~30 env steps/s on H100 -> ~38 h training + ~10 h official evals), WSRL s0-s2 as 4 x 24 h (~38 steps/s -> ~30 h + ~5 h evals + 0.5 h Cal-QL); surplus jobs exit at once on DONE. Resume states every 48,000 steps. The earlier 2x chains (s1/s2, never started) were cancelled, as were all Fir RLPD/WSRL copies | agent | section 19 |
| 12-11 ~00:45 (pre-registered before any baseline evaluation exists) | Qingxin (HANDOFF section 20, replaces the section 19 "final = Trillium copy" rule): copies of each seed run on Trillium (rrg-cglee), Fir (def-cglee) and the container, all from scratch to 10x with identical settings. FINAL COPY RULE (time only, never results): for each method and seed, the copy that FIRST reaches 10x (time its final 10x snapshot is written, UTC) is the final result; the others are cancelled or discarded and never evaluated or reported. When one copy is clearly ahead in time, the other copies of that seed may be cancelled early to free resources (decided on progress only, never on evaluations). The machine each final seed came from is recorded. All final evaluations (DreamIn included) run on Trillium. Container: RLPD s0 and WSRL s0 continue in place after 2x (BL_RESUME=1, same machine) to 10x; s1 race copies stay only while they do not slow s0 by more than ~15 %. States are never moved between machines | Qingxin | time-only, outcome-blind selection |
| 12-11 ~00:55 (pre-registered before any BC result is seen) | Qingxin, Q3 = (b): BC keeps every official BCAgent hyper-parameter; only the saving frequency changes to every 10,000 updates (--save_interval 10000; saving only, training unchanged). RULE for all three BC seeds alike: evaluate the LAST checkpoint whose parameters are all finite (a seed that never diverges is evaluated at its final 1M checkpoint). Seed 2 is re-run from scratch with the same seed; seeds 0 and 1 (running without 10k checkpoints) are also re-run from scratch with the same saving, so the rule is identical for all seeds. Paper note: this is early stopping that only acts on numerical divergence | Qingxin | Q3 |
| 12-11 ~01:05 | container RLPD s1 race copy stopped (RLPD s0 measured 16.6 -> 11.6 env steps/s, -30 %, after adding the s1 race copies; rule: stop s1 copies that slow s0 by > ~15 %); its partial run is discarded | agent | section 18/20 rule, measured |
| 12-11 ~01:15 | Qingxin (HANDOFF section 21, amends "all final evaluations on Trillium, DreamIn included"): DreamIn is NOT re-evaluated for now. Baseline locked evaluations run on Trillium or Fir (whichever has a free GPU; each snapshot evaluated exactly once; the machine is recorded), starting with the 1x snapshots, and are compared directly with the existing DreamIn results evaluated on the container (results_v2_cadfree final_eval / stress files, same seed 20261208, same suites). Known small difference: per-episode agreement between the two machine stacks measured 47/48 (Trillium vs container, dev + dev_inj, 12 episodes x 2 controllers x 2 suites). If the paper needs it, DreamIn is re-evaluated later on the same machine stack | Qingxin | section 21 |
| 12-11 ~01:10 | container RLPD s1 race copy stopped (pid 83300, pgid killed after command-line check); RLPD s0 had dropped 16.6 -> 11.6 env steps/s | agent | section 18/20 15 % rule |
| 12-11 ~00:20 | Qingxin (HANDOFF 23): TD-MPC2 keeps the official single-env loop (~4.1 env steps/s measured, latency-bound); no vectorised envs, no UTD changes for RLPD/WSRL; wall-clock is side information only. Consequence: 10x needs ~12 days per seed, so TD-MPC2 chains are sized for ~290 h on each cluster | Qingxin | section 23 |
| 12-11 ~00:20 | HANDOFF 24: laptop off; this session runs all baseline work alone, logging decisions here and in STATUS.md | Qingxin | section 24 |
| 12-11 ~00:30 | PREVIEW ONLY, NOT A FINAL RESULT (Qingxin's request): BC seed 0, old run (100k saving), checkpoint_300000, locked evaluator on dev / dev_inj (90 episodes each, seed 20261208, container, 3 workers). Strict: BC 15/90 = 16.7 % (Wilson 10.4-25.7) dev, 5/90 = 5.6 % (2.4-12.4) dev_inj; straight_push 36/90 = 40.0 % dev, 4/90 = 4.4 % dev_inj. File bl_runs/preview/bc_s0_300k_dev/eval_dev.json (container). Not in results_for_paper | agent | preview |
| 12-11 ~00:50 | Container disk budget (HANDOFF 25; 11 GB free of 50 GB). Measured: replay-buffer rows are 1,505 B (RLPD: obs + next_obs 2 x 184 float32, act, rew, mask, done) -> raw resume state at 10x ~6.2 GB RLPD, <= 3.0 GB WSRL (capacity 2e6), ~0.8 GB TD-MPC2; during a save the old state exists until the new one is verified, so the raw peak (~19 GB for three runs) does not fit. Fix (storage only, bit-exact): resume_util deflates arrays.npz when BL_RESUME_COMPRESS=1 (default on the container only; stack8 observations measured 8.5x smaller) and reads every array back and compares it before the rename and before deleting the older state. Expected container peak < 5 GB. Only the newest complete state is kept (as before); k x 1x snapshots are never deleted (small: agent only). RLPD's official periodic checkpoints keep a bounded set (~190 MB). Disk watchdog every 10 min (bl_runs/disk_use.log; ALERT > 85 % in disk_alert.log). Removed discarded partial runs (*.stopped_2312, rlpd_s1_race; 174 MB). Under review; not pushed until reviewed + resume test passes with compression | agent | HANDOFF 25, measured |
| 12-11 ~01:30 | TD-MPC2 resume test (compile=true, deterministic flags warn_only): B's state at 2m != A's. RNG states, simulator states and counters are equal; differences are numerical (weights, optimizer moments, then actions/buffer). Diagnosis running: (1) control = two resumes from the same state (B2 vs B3) -> measures the run's own GPU nondeterminism; (2) full test with compile=false. TD-MPC2 chains are not submitted until this is settled | agent | review/test rule |
| 12-11 ~01:30 | Resume-state deflate + read-back verify: 3 reviews (bug found: NaN false-fail -> bitwise compare; RAM transient -> 64 MiB slices; re-review clean). Pushed to the container; RLPD/WSRL equivalence tests re-running with BL_RESUME_COMPRESS=1 | agent | HANDOFF 25 |
| 12-11 ~02:15 | TD-MPC2 determinism control: two resumes from the SAME state (B2 vs B3, compile=true) differ in the same 190 entries with similar magnitudes as A vs B. So the official TD-MPC2 GPU run is itself not bit-reproducible here (torch.compile/CUDA graphs; deterministic mode is warn_only upstream); the resume difference is not a resume bug. Acceptance for TD-MPC2 resume therefore = RNG/simulator/counter states equal + A-vs-B difference within the run-to-run difference + (pending) bit-exact resume with compile=false | agent | measured control |
| 12-11 ~02:45 | TD-MPC2 resume ACCEPTED: with compile=false the resumed run equals the uninterrupted one bit for bit (0 of 1,113 meta leaves and 9 arrays differ; deflated states; stop_at / already-at-stop / resume-to-end / empty-loop / three refusals all pass). With compile=true (official default, used for training) the run is not bit-reproducible even without resume (control above). Training keeps compile=true. Cluster chains: resume state every 14,400 steps (~1 h at ~4 steps/s; multiple of 240) to lose at most ~1 h per 24 h job | agent | measured |
| 12-11 ~03:00 | TD-MPC2 relay: chain change reviewed by two reviewers (clean; notes: a seed can never move between machines because states record the pool path - consistent with the no-splicing rule). Fir: TD-MPC2 s0-s2 submitted as 6 x 3-day jobs each (BL_RESUME_EVERY=14400, BL_TIMEOUT 71h40m; ~281 h needed at the container's 4.1 steps/s, H100 speed not yet measured; surplus jobs exit on DONE). The first job of each chain doubles as the cluster smoke: its log is checked in its first hour and the chain cancelled on any problem (the Fir speed test 9852415 has been queued for >1 day, so a separate smoke would only add queue time) | agent | speed of getting a queue position; risk bounded by early check |
| 12-11 ~10:50 | HANDOFF 26: locked 1x evaluations on the AutoDL container (same machine as DreamIn's final_eval / stress files; same evaluator, seed 20261208, suites and stress flags). Controllers: RLPD s0, WSRL s0, WSRL s1 (container copy) at their 414,720 milestones; BC s0 and s1 at 1M updates (all parameters finite), BC s2 at 50,000 updates = its last checkpoint with all-finite parameters (pre-registered rule; the re-run diverged to NaN again between 50k and 60k updates; finiteness checked for every saved checkpoint). Smoke (2 dev episodes) passed. 6 workers; output bl_runs/evals/k1/{main,c025,c015,jitter}.json | Qingxin + agent | HANDOFF 26, Q3 rule |
| 12-11 ~10:50 | Resume equivalence tests with deflated states PASSED for RLPD and WSRL (container, CPU JAX) | agent | test |
| 12-11 ~11:00 | Queue measurement (sbatch --test-only, rlpd job, Toronto times). Fir (clock = Pacific): 3-day -> Dec 17 ~12:45; 24 h -> Dec 11 ~23:35; 12 h -> Dec 11 ~11:50; 3 h -> ~12:00; 4 vs 2 CPUs / 40 vs 16 GB: no difference. Trillium: 1 h / 3 h / 6 h / 12 h / 24 h all -> Dec 15 16:12 (no gain). Decision: all 36 pending Fir chains cancelled (none had started) and resubmitted as 12 h relays (BL_TIMEOUT / DV3_TIMEOUT 11h40m; same settings, from scratch): RLPD 6, WSRL 5, DV3 6, TD-MPC2 26 jobs per seed (TD-MPC2 ~281 h at 4.1 steps/s; surplus jobs exit on DONE). Trillium chains unchanged (24 h); TD-MPC2 s0-s2 added on Trillium (env verified: freeze diff 0), 14 x 24 h each, resume state every 14,400 steps | agent | measured start estimates |
| 12-11 ~11:15 | HANDOFF 27: container WSRL s1 copy (wsrl_s1_race, pgid 84507, command line checked) stopped at ~450k online steps; run dir, 1x snapshot and resume state_414720 kept (resumable). DreamerV3 s0 started on the container: run_dv3.sh (same launcher, official config, pool prefill, milestones k x 416,448 counted = k x 414,720 real, official resume) with 8 envs (the 12-CPU container setting fixed on 12-10; clusters use 16; 1728 % 8 == 0, so snapshots stay episode boundaries). Running 1x eval unchanged (6 controllers). TD-MPC2 stays cluster-only | Qingxin | HANDOFF 27 |
| 12-11 ~11:45 | Measured after HANDOFF 27 (container, 1x eval with 6 workers running): DreamerV3 s0 (8 envs) 20 counted steps/s (-> 10x in ~58 h); RLPD s0 15.2 env steps/s (16.6 alone, 11.6 with both race copies); WSRL s0 online 15.0 env steps/s; container CPU 10.4 cores, GPU 11 %, 6.1 GB | agent | measured |
| 12-11 ~12:25 | HANDOFF 28 wiring checks (container, 3 CPUs, out bl_runs/wiring). A (pool replay through the baseline env; grasp + jitter decoded from the pool's cond, start placed at the recorded true pose with the collector's _place_at_true_pose, converted eps, pool actions through the real wrapper stacks): RLPD path 88/98 strict, WSRL/BC path 90/98; start obs diff <= 0.126 (median 0.012, placement tolerance); successful replays track the pool closely (median max|x diff| 0.03 mm, max 0.5 mm); the misses diverge by ~17-20 mm, 9 of 10 from the kinematic fallback placement, and the two paths miss different sets although their actions differ only by float rounding (<= 1e-5): contact chaos / placement state, not wiring. Evaluator-path obs vs training obs over all replays: max 3.8e-6. Wrapper stacks: RLPD env action = pool action (max 6e-8), WSRL (+-0.99999 rescale) max 1e-5. B (straight push as an external policy through the RLPD/WSRL/BC adapter): dev 36/90 vs native 36/90, dev_inj 4/90 vs 4/90, all 180 episodes same outcome (end metrics max diff 0.88 mm on one dev_inj episode). C (conventions): action order/sign/units identical on training, pool and eval paths (same ACT_SCALE, same command integration: box around the policy-frame origin, u_cap lead cap, IK hold); stack8 o23 identical (A). Verdict: no adapter/wiring error; 1x numbers stand | agent | HANDOFF 28 |
| 12-11 ~14:50 | 1x locked evaluation finished on the container (bl_runs/evals/k1/{main,c025,c015,jitter}.json; 6 controllers; same evaluator/seed/suites as DreamIn's container files). 72 rows appended to results_for_paper/results_long.csv (eval_machine container_autodl). WSRL s1 row = container copy (labelled in README) | agent | HANDOFF 26 |
| 12-11 ~15:25 | Container WSRL s1 copy resumed in place (BL_RESUME=1 from its own state_414720, same machine, no stop -> 10x). Reason: after the 1x eval the container used 6.4 of 12 cores and no cluster job has started; HANDOFF 27 kept the copy resumable. Stays only while RLPD s0 / WSRL s0 / DV3 s0 slow by <= ~15 % (measured next). Section 20 rule unchanged: the first copy of seed 1 to reach 10x is final | agent | HANDOFF 18/20/27 |
| 12-11 ~16:20 | DreamerV3 s0 (container, 8 envs) reached 1x (milestone_416448 counted = 414,720 real steps); locked 1x eval started on the container (same evaluator/seed/suites, 4 workers; 2-episode smoke passed), out bl_runs/evals/k1_dv3 | agent | HANDOFF 26 |
| 12-11 ~18:40 | WSRL s0 (container) passed 2x without a stop (milestone checkpoint_829440 + resume state_829440 written; the same process continues to 10x, so the continue_after_stop watcher stays idle). 2x locked eval queued on the container (descriptor = the 1x one with only the ckpt path changed; 2-episode smoke passed), starts when the DV3 1x eval ends so the container stays within the 12-worker booking | agent | HANDOFF 22/26 |
| 12-11 ~19:05 | DreamerV3 s0 1x locked eval finished (bl_runs/evals/k1_dv3, rc=0 for all four); 12 rows appended to results_long.csv. Test strict 60.0 % (straight push 44.4 %), test_inj 18.9 %, unseen_f 16.7 %, unseen_g 16.7 % | agent | HANDOFF 26 |
| 12-11 ~20:20 | RLPD s0 (container) stopped at 2x (STOPPED at env_steps=829440; milestone + resume state_829440), watcher resumed it in place (RESUMED at env step 829440, new pid 86249) toward 10x. Its 2x locked eval queued behind the WSRL s0 2x eval (descriptor = 1x one with step 829440; flax restore with an explicit step fails if missing; 2-episode smoke passed) | agent | HANDOFF 20/26 |
| 12-11 ~20:55 | WSRL s0 2x eval done (12 rows appended; test 8.9 %). RLPD s0 2x eval started 09:40 container time. DreamerV3 s0 reached 2x (milestone_832896 counted = 829,440 real); its 2x eval queued behind RLPD (smoke passed). 2x chat report waits for all three seed-0 2x evals (HANDOFF 22) | agent | HANDOFF 22/26 |
| 12-11 ~22:50 | RLPD s0 2x eval done (12 rows appended). DV3 s0 2x eval started 11:39 container time | agent | HANDOFF 22 |
| 12-12 ~01:50 | DreamerV3 s0 2x eval done (12 rows). All seed-0 2x evals (RLPD, WSRL, DV3) complete on the container. DV3 3x eval started 14:18 CST (HANDOFF 29.4) | agent | HANDOFF 22 |
| 12-12 ~02:10 | HANDOFF 29 health audit finished (AUDIT_baseline_health.md; reports in agent_work/audit_work/; 4 passes, 13 reviewers + BC settling test). No bug on our side for any method. DreamerV3 official (moderate), RLPD 1x/2x official (medium-high), post-2x RLPD Q divergence not determined (on near-start pool states, cov4 off-manifold), WSRL not determined (Cal-QL vs README CQL), BC official (settling test 63/98 from pool starts vs 90/98 replay). Corrections: (1) the WSRL row above calling Cal-QL "the official WSRL recipe" should read "upstream default; README uses CQL for dense locomotion rewards"; (2) BC seeds fix the initial weights only - WSRL never seeds NumPy, so batch order is not reproducible (official code). Q4 asked | agent | HANDOFF 29 |
| 12-12 ~04:00 | DreamerV3 s0 3x eval done (12 rows; test 0.0 / test_inj 1.1 / unseen_f 0.0 / unseen_g 0.0 %). The 1x->2x drop continued (audit section 2: training replay showed the tilt failure). 4x snapshot milestone_1665792 already existed, so its locked eval was started at once (pid 590339, 4 workers; smoke 2 dev eps OK); each snapshot evaluated once (HANDOFF 26) | agent | HANDOFF 22/26 |
| 12-12 ~05:00 | WSRL s0 reached 3x (milestones/checkpoint_1244160, continued in place). Descriptor wsrl_s0_k3.pt = k2 descriptor with ckpt path swapped; smoke 2 dev eps OK. Locked 3x eval queued after DV3 4x eval (evals run one at a time to stay inside 12 CPU workers) | agent | HANDOFF 26 |
| 12-12 ~07:00 | DreamerV3 s0 4x eval done (12 rows; 0.0 % on all four main suites). WSRL s0 3x eval started 19:26 CST. RLPD s0 at 1.22M (training slowed to ~10 env steps/s while evals share the CPUs) | agent | HANDOFF 22/26 |
| 12-12 ~07:45 | RLPD s0 reached 3x (milestones checkpoint_1244160; continues to 10x in place). Descriptor rlpd_s0_k3.pt = k2 descriptor with step 1244160; smoke 2 dev eps OK. Locked 3x eval queued after the WSRL s0 3x eval. The audit (section 3) flagged post-2x Q inflation on near-start pool states; this snapshot is evaluated as is (no change to official settings) | agent | HANDOFF 26/29 |
| 12-12 ~08:45 | WSRL s0 3x eval done (12 rows; test 7.8 / test_inj 1.7 / unseen_f 1.4 / unseen_g 0.4 %). RLPD s0 3x eval running (started 21:36 CST). DV3 s0 5x snapshot milestone_2082240 appeared; descriptor + smoke OK; its locked eval queued after RLPD (pid 703394) | agent | HANDOFF 22/26 |
| 12-12 ~10:45 | RLPD s0 3x eval done (12 rows; test 0.0 / test_inj 7.8 / unseen_f 0.0 / unseen_g 7.2 %; 2x test was 19.4 %), consistent with the post-2x Q inflation in the audit (section 3; settling test = cluster copy at 3x). DV3 5x eval started 23:41 CST. WSRL s1 container copy: its 2x milestone (checkpoint_829440) had not been queued when it appeared (missed by the loop); its 2x and 3x (checkpoint_1244160) locked evals are now queued back to back after DV3 5x (pid 752125); descriptors = k1 descriptor with ckpt path swapped; smoke 2 dev eps OK for both. Each snapshot still evaluated once | agent | HANDOFF 26/27 |
| 12-12 ~13:30 | DreamerV3 s0 5x eval done (12 rows; test 13.9 / test_inj 12.2 / unseen_f 16.7 / unseen_g 6.5 %; 3x and 4x were ~0). 6x snapshot milestone_2498688 queued (pid 823169, smoke OK) after the WSRL s1 container-copy 2x/3x evals (running since 02:10 CST) | agent | HANDOFF 22/26 |

## 8. HANDOFF 31 (2026-12-12): setup fixes; every baseline retrained from scratch
Spec: HANDOFF section 31 (an independent review found recipe and input errors; user: "find the problems; if they are
big, retrain directly and throw away what is useless"). Everything above that conflicts with this section is
superseded (in particular: 4.4 Cal-QL, 4.5 untanh'd BC, the 12-10 "WSRL keeps 2e6" and 12-11 "TD-MPC2 keeps 1M"
rows, WANDB_MODE=disabled). All runs and evaluations made before 12-12 are superseded
(results_for_paper/superseded_2026-12-12.csv). New container code root: /root/autodl-tmp/bi2_v31.

| # | change (file) | reason / source |
|---|---|---|
| P1 | fixed per-dimension input standardisation o23' = (o23 - mu) / sd for ALL five baselines, in one function (baselines/obs_norm.py) used by the online env (blind_env_core._obs, enabled by BL_OBS_NORM which paths.sh exports), the pool (convert_pool.py --normalize_from -> pool_conv_C_s20261210_std.npz) and the evaluator (ext_controller, descriptors with ext["obs_norm"]) | DreamIn's deployed policy z-scores every input (gru_policy.set_stats / _norm); raw o23 per-dim std spans 0.016 to 7.4. Departs from every official baseline recipe (none normalise inputs); precedent TD3+BC. Paper: "all methods receive standardised inputs, as DreamIn's own policy does" |
| P1 constants | baselines/obs_norm_o23.json, sha256 856a162c7cf3821e7f0cf69978ad63e23758fecc4613875b845373526d1cbd62; mean and std (ddof=1, as torch) per dim over ALL 154,880 o23 frames of the raw pool (sha256 28b3b0df...; 1280 x 121 frames incl. t=0 and the final frame; stack8 is not used, so the repeated t=0 padding frames are not over-weighted); sd < 1e-2 -> 1 (DreamIn's floor; no dim is floored, smallest sd 0.0165) | same rule as DreamIn; data differ: DreamIn computes its stats once from its round-0 imagined rollouts, the baselines from the offline pool (the only data all five share). DreamerV3 additionally applies its own symlog encoder (official, unchanged) |
| P1 guards | pool loaders (RLPD/WSRL/BC pool_d4rl_dict, DreamerV3 _prefill_replay, TD-MPC2 _prefill) refuse a pool whose meta obs_norm_sha256 differs from the env's BL_OBS_NORM; each launcher writes RUNDIR/obs_norm_sha256 (bl_record_norm, must stay equal on resume); make_ext_ckpt.py --run-dir derives ext["obs_norm"] from that file; straight push refuses it (it decodes raw f18) | raw and standardised data can never be mixed silently |
| P2 | RLPD = README Adroit command: `--config.backup_entropy=False --config.hidden_dims="(256, 256, 256)"`; num_min_qs 2, UTD 20, offline_ratio 0.5, start_training 5000 unchanged. Eval adapter policy_rlpd.py rebuilds the agent with the same overrides (args config_overrides) and refuses a partial restore (check_full_restore) | RLPD paper Sec 4.5 (start a new environment with 2-critic subset, no entropy backup, 3-layer MLP) and Table 2's Adroit (manipulation) row; README lines 73-81. (Fig. 8's "always results in worse performance" is measured on Relocate Sparse / AntMaze / Humanoid only.) A review found flax restores a 3-layer checkpoint into a 2-layer target WITHOUT error - hence the guard |
| P3 | WSRL stage 1 = `--agent cql --config locomotion_cql --use_redq`, 250k steps (= experiments/scripts/locomotion/launch_cql_finetune.sh + --use_redq); stage 2 unchanged (launch_wsrl_finetune.sh: sac, locomotion_wsrl, utd 4, batch 1024, warmup 5000) | WSRL README:82-83 - CQL pre-training for dense-reward data "because MC returns are hard to estimate"; supersedes the earlier Cal-QL choice |
| P3b | WSRL stage 2 `--replay_buffer_capacity 4147200` (= 10x online budget) | review: with the 2e6 default WSRL would be the only method that forgets online data after ~4.8x (RLPD, DreamerV3, TD-MPC2 keep everything); the official ~300k-step runs never reach the cap, so it is not part of the recipe |
| P4 | BC config blind_bc: policy_kwargs tanh_squash_distribution=True, std_parameterization exp (WSRL's own SAC actor setting, experiments/configs/sac_config.py); all other BCAgent defaults kept (MLP 256x256, Adam 3e-4, 1000 warmup + cosine decay to 0 at 1M, NLL loss, std clip [1e-5, 10], batch 256, 1M updates); `--keep_checkpoints 1000` (new flag, default 30 = official) keeps all 100 checkpoints (every 10k) for the dev selection | no official BC recipe exists; tanh squash is the repo's own actor setting; data stay the 98 strict trajectories (Q2; paper: only 15/98 start like the eval task) |
| P5 | TD-MPC2 buffer_size=4,319,360 (official knob): pool 1280 x 121 rows + at most 17,279 stored online episodes x 241 rows = 4,319,119 rows, never evicted (~3.3 GB storage: GPU if 2.5x free, else CPU); speed sbatch steps=8639 milestone_every=2880. The SliceSampler draws episodes uniformly, so a 121-row pool episode weighs ~2x per transition vs a 241-row online one - official sampler, documented, unchanged | parity: DreamerV3 and RLPD keep the pool for the whole run |
| P6 | training logs to files: RLPD WANDB_MODE=offline, WANDB_DIR=RUNDIR; WSRL/BC keep --debug but its logger mode comes from BL_WANDB_MODE=offline (wsrl/common/wandb.py, logging only) with run files in RUNDIR/{pretrain_wandb,finetune_wandb,wandb}; TD-MPC2 enable_wandb=true (project dreamin_v2_baselines, entity "offline") + WANDB_MODE=offline (eval.csv as before; the only side effect: logger.finish also writes models/final.pt, identical to train.py's own final save); DreamerV3 jsonl as before. WANDB_CONSOLE=off, WANDB__DISABLE_STATS=true (disk). Reader: baselines/wandb_read.py (wandb 0.31 has no offline reader) | HANDOFF 31 P6; wandb init/logging does not touch python/numpy RNG state (checked) |
| P7 | dev-selection row per baseline seed with DreamIn's rule (scripts/v2_select_dev.py: dev + dev_inj macro strict success, 90 episodes each) over its k-snapshots (k = 1..10) and over BC's 10k checkpoints, reported separately from the fixed-k table | same rule as DreamIn; note: DreamIn selects among 18 rounds inside 1x, the baselines among 1x..10x snapshots (QUESTIONS Q5) |
| DV3 eval | primary = official sampled action (unchanged); a supplementary deterministic row (tanh(mean) via .pred()) is added, labelled | HANDOFF 31 kept-as-is list |

Eval action choice per method (parity table): DreamIn deterministic (tanh(pre), noise=False); RLPD eval_actions
(deterministic); WSRL / BC sample_actions(argmax=True) = tanh(mean) (deterministic); TD-MPC2 eval_mode=True (official,
still stochastic via MPPI); DreamerV3 sampled (official) + supplementary .pred() row.

Checks before launch (31.2.3):
* BC fit with vs without the scaling (WSRL BCAgent, blind_bc config, the 98 strict trajectories, 10 held out, 50k
  updates, CPU; review31/bc_fit.py, bc_fit_50k.{json,log} in /mnt/storage2/qingxin/agent_work/review31):
  held-out MSE (sum over 6 action dims, mode vs data) raw 1.68 / 0.54 / 0.37 / 1.56 / 0.33 at 10k..50k (unstable),
  standardised 0.199 / 0.179 / 0.171 / 0.159 / 0.153; training MSE raw 0.05-1.38, standardised 0.013-0.015.
  Held-out NLL is very large in both (raw 17 to 2.7e7, standardised 1e4 to 5.6e6): the untuned BCAgent's std shrinks
  to the floor on training data (training NLL -15 to -23) - an overfitting property of BC's defaults, not of the scaling.
* Identity: standardised pool == obs_norm.normalize(raw pool) exactly (max abs diff 0.0, o23 and stack8; all other
  arrays byte-identical); per-dim mean of the standardised pool |m| < 2e-6, std 0.99995-1.00012.
  Training env vs evaluator observation path (check_wiring_replay.py, BL_OBS_NORM set, std pool, 10 strict pool
  trajectories replayed in the simulator): max abs diff of the standardised stack8 1.2e-7 to 4.8e-7 (float32 rounding;
  raw run had 3.8e-6); replayed trajectories identical to the raw run's (same strict flags and pose errors).

Review and smoke (31.2): reviewers 1 (P1 parity), 2 (recipe per method), 3 (logging/launchers/disk); findings fixed:
RLPD eval loader rebuilt the default 2x256 net and flax restored the 3-layer checkpoint into it silently (BLOCKER ->
config_overrides + check_full_restore, which reads orbax metadata for RLPD and the msgpack tree for WSRL/BC);
descriptor/normalisation coupling (RUNDIR/obs_norm_sha256 + make_ext_ckpt --run-dir); WSRL replay capacity;
wandb console/stats off; offline .wandb reader; DV3 guard against resuming a pre-P1 logdir. Re-review: CLEAN.
Smoke on the container (bl_runs/smoke31, 2026-12-13 02:48-03:05 CST): all five launchers ran to their small budgets
without errors; resolved configs read back from the offline wandb files (RLPD backup_entropy false, hidden_dims
(256,256,256), num_min_qs 2, utd 20, start_training 5000; WSRL stage 1 cql_alpha 5, use_calql False, ensemble 10/2;
stage 2 sac, utd 4, batch 1024, warmup 5000, replay 4,147,200; BC tanh_squash True; TD-MPC2 "Buffer capacity:
4,319,360", storage on CUDA); metrics written by every method (wandb offline runs, DV3 metrics.jsonl, TD-MPC2
eval.csv); the eval smoke caught the orbax issue of check_full_restore (fixed, re-run: all six descriptors incl. the
DV3 deterministic one ran 2 dev episodes each, 0 exceptions).

| 12-12 ~14:10 Toronto | HANDOFF 31 relaunch from scratch. Container (code root /root/autodl-tmp/bi2_v31, runs bl_runs/main31): DreamerV3 s0 (8 envs), RLPD s0, WSRL s0, BC s0 -> s1 -> s2 sequentially. Trillium: RLPD/WSRL/TD-MPC2/DreamerV3 s0-s2 chains (5/4/14/3 x 24 h, as before). Fir: the same (6/5/26/6 x 12 h, as before) + TD-MPC2 speed test (8,639 steps). Old container runs stopped (before the smoke: the 12-CPU booking had no room for both) and deleted; old pending cluster jobs (79 Trillium, 130 Fir) cancelled; wm320v2 untouched | agent | HANDOFF 31.2-31.4 |
| 12-12 ~14:10 Toronto | BC dev selection (P7) over all 100 checkpoints (every 10k updates) per seed | agent | spec: "BC's 10k checkpoints" |

## 9. HANDOFF 32 (2026-12-12 ~14:35 Toronto, user answer to Q5): 1/18-x snapshots for budget-matched dev selection
Change: every online baseline run saves an agent-only snapshot (same place/format as the k x 1x milestones, no resume
state) every 23,040 env steps (= one DreamIn round = 96 episodes) up to 1x: flags snapshot_every / snapshot_until
(RLPD train_finetuning.py, WSRL finetune.py stage 2 online steps, TD-MPC2 config + online_trainer.py; all in the
resume-consistency checks) and 17 extra DreamerV3 run.milestones k x 23,136 counted steps (= 96 x 241 = 23,040 real
steps; 8 and 16 envs land on episode boundaries; after a cluster chain resume DreamerV3 abandons in-progress episodes,
so real steps can differ by ~16 per resume - the saved realsteps counter is exact). Beyond 1x: k x 1x milestones only.
Disk (measured snapshot sizes RLPD 14 MB, WSRL 39 MB, DV3 7.7 MB, TD-MPC2 42 MB): +17 snapshots per run ~0.2-0.7 GB;
container peak to 10x estimated ~76 % (< 85 %).
Reviews: A (code: exact step, 18 files, no training/RNG change, resume, adapters) CLEAN; B (rule, disk, clusters): no
blocker; its should-fix items are recorded here as pre-registered rules (before any dev evaluation exists):
* Candidates at budget 1x: all 18 snapshots (23,040 ... 414,720) per run - the user's decision. Note (correcting
  HANDOFF 32's wording): DreamIn did not evaluate all 18 rounds; seed 0 used rounds {3,5,...,17} x 2 min_p values
  (16 candidates, scripts/v2_run_stage1.sh:74-81), seeds 1-2 rounds {7,11,13,15,17} (5 candidates,
  v2_run_stage2.sh:158-163). 18 candidates give the baselines at least as many choices as DreamIn (conservative for
  DreamIn's claim). Secondary row (no extra evaluation): selection over DreamIn's seed-1/2 set, steps 184,320 /
  276,480 / 322,560 / 368,640 / 414,720.
* Budget k >= 2 (DreamIn has no rule): candidates = every saved snapshot with step <= k x 1x (the 18 plus the 2x..kx
  milestones), "best within budget". (DreamIn's own earlier DreamerV3 baseline used only the end of the window.)
* BC: all 100 checkpoints (every 10k updates), checkpoints with non-finite parameters dropped first (Q3 rule).
* Evaluation of candidates: scripts/v2_eval_cadfree.py --suites dev dev_inj --seed 20261208, default flags (as
  v2_run_stage1.sh:83), all candidates of one run on one machine stack, in the policy mode of the reported row
  (DreamerV3: sampled). Selection with scripts/v2_select_dev.py's rule (pooled macro strict success over dev +
  dev_inj); if a run's candidates sit in several JSON files, a merge wrapper reuses its functions and asserts identical
  seed/flags.
* Tie-break (the selector prefers the higher round number parsed from the tag, then the tag string): controller tags are
  <method>_s<seed>@r<NN> with NN = step / 23,040 - 1 (r00..r17 within 1x, r35 = 2x, r53 = 3x, ...); BC
  <method>_s<seed>@r<updates/10000>. So the later snapshot wins a tie, as for DreamIn.
* Report per method / seed / budget: selected tag and step, pooled macro, dev and dev_inj macro and per port, the full
  candidate table; then the locked test evaluation of the selected snapshot (reusing the k x 1x evaluation when the
  selected snapshot is a milestone). Separate rows from the fixed-k table.
Cluster chains (none had started): the queued jobs call $BL_ROOT/baselines/run_*.sh at run time, so the code was updated
in place: the head jobs were put on hold (scontrol hold), the code rsynced to both clusters, then released. Submission
environment checked from the submission commands (BL_STOP_K / BL_RESUME_EVERY unset, TD-MPC2 BL_RESUME_EVERY=14400 per
command, no BL_DV3_MILESTONES / DV3_EXTRA / BL_EXTRA_ARGS); every cluster run's first job is checked for its first
snapshot (milestone 23,040; DreamerV3 23,136). No cluster run directory existed.
| 12-12 ~15:00 Toronto (13-12 03:56 CST) | BC s0 (HANDOFF 31 tanh BC) diverged: parameters non-finite at checkpoint_250000 (240,000 and all earlier checkpoints finite, checked leaf by leaf). The run stopped there because wandb (offline, the official logging path) cannot serialise the NaN histogram; without logging the run would continue with NaN parameters, so no candidate is lost. Handling = the pre-registered Q3 rule: candidates are the finite checkpoints (10k..240k, 24) for the dev selection; the fixed-budget BC row uses the last finite checkpoint (240k). Not re-run (no selection by outcome). BC s1 / s2 continue in the queue under the same rule | agent | Q3 rule, HANDOFF 31 P4/P7 |
| 12-12 ~16:30 Toronto | HANDOFF 32 smoke on the live container runs: snapshot 1 (23,040 real steps) appeared for DreamerV3 s0 (milestone_23136), RLPD s0 (checkpoint_23040) and WSRL s0 (online checkpoint_23040) and each loaded in the locked evaluator (2 dev episodes each, rc 0, no exception; bl_runs/smoke32/eval). TD-MPC2 runs only on the clusters: its first cluster job is checked for milestone_23040.pt | agent | HANDOFF 32 |

## 10. HANDOFF 34 (2026-12-12, user decision): BC NaN fix + rerun, robustness fixes A-E
### 10.1 Named deviation from official code: WSRL Policy log-std capped before exp (user-approved)
ext/wsrl/wsrl/networks/actor_critic_nets.py, "exp" branch: official `stds = exp(log_stds)` -> ours
`stds = exp(minimum(log_stds, log(std_max)))`; the official clip(stds, std_min, std_max) * sqrt(T) below is kept.
Why: above std_max the official clip has zero gradient, the raw log-std drifts with no restoring force, and past 88.72
float32 exp overflows to inf; forward stays finite (clip -> 10) but the backward is 0*inf = NaN and one Adam step makes
every parameter NaN. BC s0 (HANDOFF 31) had finite parameters at 240k and NaN at 250k.
Why upper cap only (HANDOFF 34 suggested clipping both ends): exp(log(10)) is exactly 10 in float32, while
exp(log(1e-5)) = 1.0000003e-5 != float32(1e-5) (1 ulp; found by review). With the upper cap only, the forward value
is bitwise equal to the official code for every raw log-std where the official forward is finite (checked on 1e5 values
in [-40, 120]), and gradients are identical wherever the official gradient is finite (1e5 values in [-11.4, 2.2];
outside the range both are 0); only the 0*inf = NaN path is removed. Remaining caveat: different compiled graph, so
results are "same forward and gradient up to float rounding/compilation", not bit-identical runs.
Evidence (review34/ scripts, container): unit check at raw log-std 95: official grad NaN, fixed 0. One BC update from
BC s1 checkpoint 710k on the 256 pool states with the largest raw log-std (max 214): official -> non-finite
parameters, fixed -> finite. Raw log-std of the BC actor on all pool states: s0 240k max 46, s1 400k max 95, s1 710k
max 155; on the 98 strict-end training trajectories only 3.3 (s0 240k) / 3.6 (s1 710k) at the checkpoints, but
resuming s0 from 240k (params + Adam state, uniform batches of 256 from the training states) the training-state max
swings 3 -> 68 within 5k updates (identical under both codes; no NaN in 15k updates with our batch sequence, so the
exact s0 failure was not reproduced here; the laptop verifier reports reproducing it). Two reviews: fix correct and
minimal, no blocker (wording of identity claims corrected as above).
WSRL: the same Policy class is the SAC/CQL actor. The container WSRL s0 process started before the fix and keeps its
loaded code (no hot reload; if it ever resumes from a resume state it would continue on the fixed code - log it then).
The cluster WSRL chains (none started) run the fixed code. Raw actor log-std of WSRL s0 checkpoints on pool states:
CQL pre-training 100k/200k/250k max 3.9/8.1/4.4, online 23,040/46,080/latest max 1.6/1.2/1.5 (min -22.9); far below
88.72, so the official and fixed code give the same forward and the same gradients (the cap at log 10 = the official
clip's zero gradient): same algorithm, differences only at float-rounding level.
BC rerun: old BC queue stopped 12-12 ~17:05 Toronto (bc_s1 at 710k, still finite; bc_s2 not started); bc_s0 / bc_s1
moved to bl_runs/superseded_2026-12-12/main31_bc_pre34 (checkpoints deleted except s0 240k/250k and s1 240k/250k/710k
as evidence). BC s0 -> s1 -> s2 relaunched from scratch with the fix (same tanh head, same everything else,
checkpoints every 10k, code bi2_v31, bl_runs/main31/bc_s{0,1,2}). The last-finite-checkpoint rule stays as a
safeguard.
### 10.2 Robustness fixes (glue only)
* A: make_ext_ckpt writes obs_mode "o23_std" / "stack8_std" for policies trained on standardised inputs; the new
  ext_controller strips the suffix and requires it to agree with obs_norm. The pre-P1 root
  (/root/autodl-tmp/blind_insertion_v2, untouched) refuses such descriptors (ValueError: stack8_std, checked). All
  baseline evaluations run from /root/autodl-tmp/bi2_v31 (container) or the cluster copies of the same code only.
* B: every descriptor carries obs_norm ("raw" or the constants sha256); ext_controller raises when a learned-policy
  descriptor has none (checked); straight push must be raw.
* C: policy_wsrl requires args agent and config (no default SAC/locomotion_wsrl; checked: KeyError).
* Review (2 reviewers): one BLOCKER found and fixed (the edit had dropped `self.gpu` from ext_controller), straight-push
  guard added; re-review CLEAN. Smoke (staging copy, 2 dev episodes each, locked evaluator): RLPD, WSRL, BC, TD-MPC2
  (GPU path) and DreamerV3 descriptors all ran (rc 0); the 3 negative checks refused. Descriptors made before
  HANDOFF 34 no longer load: re-create them with the new make_ext_ckpt.
* D: TD-MPC2 chain length: to be computed when the Fir speed job (pending) has run: whether 26 x 11h40 (Fir) / 14 x
  23h40 (Trillium) reach 10x at the measured speed incl. eval episodes and resume writes; jobs appended if not.
### 10.3 Paper notes (E)
* DreamerV3 s0 has a container copy (8 envs; CH = 16 env chunk, same counted-step schedule) and cluster copies (16
  envs). The final copy per seed is decided by the HANDOFF 20 time rule (first to 10x); the copy used is recorded in
  the results table with its env count.
* DreamIn's dev selection used 16 (seed 0) / 5 (seeds 1-2) candidate rounds, not 18; the main table uses the last
  checkpoint of each budget (HANDOFF 33); the baseline dev-selection row is supplementary.
* TD-MPC2's logged episode counter includes the 1,280 pool episodes loaded into its buffer at start (online episodes =
  logged - 1,280).
* speed_tdmpc2.sbatch: its comment said 9000 steps; it runs steps=8639 (8,640 env steps, milestone every 2,880); comment corrected (the queued job keeps its submitted copy; no effect).
| 12-12 ~19:30 Toronto | DreamerV3 s0 (container, 8 envs, HANDOFF 32 relaunch) reached 1x (milestone_416448 counted). Locked 1x eval started at once on the container (agent_work/evalk.sh: main + c025 + c015 + jitter, seed 20261208, 4 workers alongside training as before; code bi2_v31; descriptor obs_mode o23_std; out bl_runs/evals31/k1_dv3). This is the main-table checkpoint (last checkpoint of budget 1x, HANDOFF 33). RLPD / WSRL s0 1x evaluations follow when they reach 414,720 | agent | HANDOFF 26/33 |

## 11. HANDOFF 35 (2026-12-12 ~20:00 Toronto, outside audit): fixes and measurements
### 11.x Paper wording (record for the paper's baseline section)
* "All methods receive the same observations at deployment (o23 per control step: f18 + cov5; standardised with the
  same pool constants for every baseline)." At TRAINING time DreamIn additionally has a 32-D privileged critic input,
  full-episode GRU memory and the failure-weighted episode curriculum; the baselines use their official
  architectures/memory (stack8 frames for RLPD / WSRL / BC / TD-MPC2, the RSSM for DreamerV3). Say this explicitly.
* DreamerV3: the container copy of seed 0 uses 8 parallel envs, the cluster copies 16 (same counted-step schedule;
  final copy per seed by the HANDOFF 20 time rule, recorded in the table).
* Budget accounting: 1x = 414,720 online real sim steps; with the 153,600-transition offline pool, 568,320 in total
  for every method that uses the pool (RLPD's loader uses 152,320 of them, see section 6).
### 11.1 Reference table (35.1)
/root/autodl-tmp/dreamin_reference.csv held only cat_ar_mp03 rows labelled "dreamin" (confirmed). New file
dreamin_reference_v35.csv (built by baselines/make_ref35.sh from DreamIn's own result files with the new
eval_to_rows.py; old file kept unchanged; copy in agent_work/results_for_paper, sha256 d146a948...): dreamin_cont =
cont_mse_s{0,1,2}, dreamin_cat = cat_ar_mp03_s{0,1,2}, straight_push, mf_strong_ppo. Selected rounds verified: r17 for
all three cont_mse seeds (selected_v2_dev.json seed 0, selected_s2_main.json seeds 1-2). Check against the paper:
dreamin_cont 3-seed mean macro main = 95.6 / 89.5 / 87.0 / 75.6 % (test / test_inj / unseen_f / unseen_g) = paper, no
mismatch. Fact recorded: DreamIn's stress_clearance_015.json has 1 evaluator exception on test (all controllers share the
episode); the reference rows carry n_exceptions; baseline result files must have 0.
### 11.2 eval_to_rows.py + action guard (35.2)
Primary metric = macro_success (evaluator macro_by_group); primary CI = the evaluator's micro_ci95_cluster (as the user
specified; it is the CI of the pooled rate: on test / test_inj, with ports of 45/60/45/30 episodes, pooled != macro and
the caption must say so; a warning is printed if the macro falls outside it). Secondary: macro_ci95_withinport (grasp
clusters resampled within ports; test suites only; anti-conservative with 2-4 grasps per port), micro + Wilson.
Guards: every evaluator setting, suite list, episode count, group set and ep_id list equal DreamIn's file for the
condition; complete; n_exceptions = 0 (--allow-exceptions only for files inside DreamIn's results directory); dedupe
on (method, seed, budget_k, condition, suite, snapshot_path), and (method, seed, budget_k, condition, suite) unique.
ext_controller raises ExternalPolicyError on a non-finite / malformed action (aborts the evaluation; never clipped into
the IK). Review: no blocker; 4 should-fix applied; re-review CLEAN. Smoke: rebuild 140 rows, rerun +0, refusals checked.
### 11.3 Obsolete smoke dirs (35.3)
Deleted bl_runs smoke2_{bc,rlpd,wsrl}, smoke31, smoke32, smoke34, smoke_{bc,dv3,dv3_8env,env,env2,rlpd,tdmpc2,wsrl}
(+ logs), ~2.6 GB, after checking no process command line / cwd / open file used them; 117 small text files kept in
bl_runs/audit/smoke_records/smoke_records_2026-12-12.tgz. (bi2_v34 staging root was already removed.)
### 11.4 Monitoring (35.4 / 35.5)
baselines/health_loop.sh runs on the container (setsid; no tmux there), nice 19 + ionice idle, hourly: health.py ->
bl_runs/health.log (env steps, steps/s, Q, critic loss, temperature, entropy, grad norm, strict success of the last 50
training episodes, NaN/inf in any value logged since the previous hour) and bl_runs/health_alert.log (NaN; Q > 133 for
RLPD/WSRL; steps/s -30 %; disk > 85 %); at every k x 1x: q_depth_check.py (Q(s,pi), Q(s,a_data) on all pool states by
start depth, > 133 fraction, Spearman vs MC) for RLPD / WSRL and z_check.py (|z| of online observations: RLPD / WSRL
resume-state buffer, DreamerV3 replay) -> bl_runs/qcheck/. Review: no blocker; 8 should-fix applied (pipefail /
header check so failed checks retry, empty bins, per-seed training log, atomic state file, Q alert not on DreamerV3,
NaN scan over all new rows, WSRL online-step count, memory of the buffer read). No change to RLPD's data/observations.
First measurements (before 1x): RLPD s0 @184,320: no state > 133 in any bin; Q(s,pi) p50 per bin -105 / -98 / -44 / 7 /
23 / 7 vs MC p50 -56 / -55 / -52 / -43 / -40 / -37 (starts >= -28 mm already above the data's return). WSRL s0
@92,160: no state > 133; Q(s,pi) p50 -22..-33 in all bins. DreamerV3 s0 replay (490,832 online rows; the 154,880 prefill
rows removed exactly): |z| > 10 in 0.026 % of entries, max 20.4 (rotation dims f18[9:12]); pool itself max 9.7. RLPD /
WSRL |z| from their 1x resume-state buffers (automatic at 1x). Report only; clipping needs the user's yes.
### 11.5 BC early-checkpoint diagnostic (35.6)
bl_runs/diag/bc_early_s0: identical BC config (run_bc.sh), 20,000 updates, checkpoints every 1,000 (no NaN). The fixed
BC s0 main run finished 1M updates with no NaN (rc 0). Dev evaluation (dev + dev_inj, seed 20261208, default flags,
deterministic) of early 1k..20k and main 10k / 50k / 100k / 500k / 1M on Trillium (alliance/eval_dev.sbatch, now also
reads controllers from a list file; jobs 1549197 early, 1549198 main, queued) so the container runs are not slowed.
The BC checkpoint rule for the table stays the user's decision.
| 12-12 ~21:55 Toronto | DreamerV3 s0 (container copy, 8 envs, HANDOFF 32 relaunch) locked 1x evaluation DONE (milestone_416448 counted = 414,720 real steps, realsteps.pkl checked; evals31/k1_dv3 main/c025/c015/jitter, 0 exceptions). Rows (new format) in bl_runs/results_long.csv -> agent_work/results_for_paper/results_long.csv. Macro %: main test 60.6 / test_inj 39.2 / unseen_f 56.9 / unseen_g 17.4; c025 53.1 / 25.4 / 22.2; c015 18.5 / 12.2 / 2.8; jitter 40.7 / 27.2. (Seed 0 only; container copy; final copy per seed by the HANDOFF 20 rule.) health.py: steps/s alert no longer fires for a run within 10,000 steps of its final step (RLPD logs up to 4,147,199; DV3 logs at intervals; re-review) (false alert after BC s0 finished) | agent | HANDOFF 26/33/35 |
| 12-13 ~00:30 Toronto | Locked-eval queue bl_runs/evalq36.sh started (one eval at a time, 4 workers, alongside training per the HANDOFF line 323 precedent; booked): WSRL s0 1x (checkpoint_414720) -> RLPD s0 1x (checkpoint_414720) -> DreamerV3 s0 2x (milestone_832896, realsteps.pkl = 829,440 = 2 x 414,720). Order = the user's priority (RLPD/WSRL 1x first); one at a time to stay near the CPU booking. DV3 s0 2x |z| (automatic): online |z|>10 0.018 %, max 21.9 (1x: 0.026 %, 20.4) | agent | HANDOFF 26/33/35 |
| 13-12 ~01:30 Toronto | HANDOFF 35.4/35.5 at WSRL s0 1x (automatic, bl_runs/qcheck/wsrl_s0_k1*.txt): Q(s,pi) on all 152,320 pool states: no state > 133 in any start-depth bin (p99 35..59); p50 -104 / -103 / -81 / -79 / -82 / -81 vs MC p50 -56 / -55 / -52 / -43 / -40 / -37, i.e. WSRL under-estimates the pool's return in every bin (no near-start over-estimation); Spearman(Q, MC) 0.02 overall. |z| of WSRL's online buffer (414,720 rows, all online; WSRL keeps no offline data online): |z| > 5 0.217 %, > 10 0.000 %, max 12.0. WSRL s0 1x locked eval running (evals31/k1_wsrl) | agent | HANDOFF 35 |
| 13-12 ~02:00 Toronto | WSRL s0 1x main suites done (0 exceptions): macro 3.5 / 1.3 / 8.3 / 0.4 % (test / test_inj / unseen_f / unseen_g); consistent with its training strict success (last 50 episodes 0.02-0.06). Rows appended (snapshot_path label corrected to the real milestones path; backup results_long.csv.bak_1301). RLPD s0 1x Q check (automatic): no state > 133 (p99 78-84); Q(s,pi) p50 per start bin -132 / -130 / -43 / +8 / +17 / 0 vs MC p50 -56 / -55 / -52 / -43 / -40 / -37: near-start bins (>= -28 mm) over-estimate the pool return by ~40-55, far bins under-estimate; Spearman 0.25. Same sign as at 184,320. Not a > 133 blow-up; reported; the filtered-pool ablation stays the user's decision after the 2x check (HANDOFF 35.4). RLPD online buffer |z|: > 5 0.278 %, > 10 0.002 %, max 10.3 | agent | HANDOFF 35 |
| 13-12 ~03:30 Toronto | WSRL s0 1x locked eval DONE (0 exceptions): stress macro c025 0.0 / 0.0 / 0.0; c015 0.0 / 0.0 / 0.0; jitter 1.4 / 0.4 %. Rows appended. RLPD s0 1x locked eval started automatically by evalq36 (descriptor written; evals31/k1_rlpd) | agent | HANDOFF 26 |
| 13-12 ~04:00 Toronto | BC s0, s1, s2 (HANDOFF 34 fixed code) all finished 1M updates, rc 0, no NaN. Queued evalq37.sh: after evalq36 ends, one locked eval of the three final checkpoints (HANDOFF 33 last-checkpoint rule; the table's BC checkpoint stays the user's decision per 35.6, the dev curve from Trillium will inform it) | agent | HANDOFF 33/34/35 |
| 13-12 ~05:00 Toronto | 1x locked evals of the container s0 runs DONE (DreamerV3, WSRL, RLPD; 0 exceptions; 36 rows in results_long.csv). RLPD s0 1x macro %: main 22.5 / 12.1 / 15.3 / 12.3; c025 10.0 / 5.8 / 5.6; c015 2.2 / 2.9 / 0.0; jitter 19.6 / 13.1. Queue continues: DreamerV3 s0 2x eval (evalq36), then BC s0-s2 final (evalq37). No WSRL s1 container copy exists under the HANDOFF 31/32 relaunch (s1/s2 of every method are in the cluster chains, still PENDING) | agent | HANDOFF 26 |
| 13-12 ~06:00 Toronto | DreamerV3 s0 2x main suites (0 exceptions): macro 31.7 / 17.4 / 15.3 / 9.8 %, i.e. lower than at 1x (60.6 / 39.2 / 56.9 / 17.4). Training strict success of the last 50 episodes also fell (0.42 at ~505k counted, 0.22 at ~611k). Reported as measured; under HANDOFF 33 the main table uses the last checkpoint of each budget, so no checkpoint picking. Stress conditions running | agent | HANDOFF 33 |
| 13-12 ~07:30 Toronto | DreamerV3 s0 2x locked eval DONE (0 exceptions): c025 9.2 / 4.9 / 0.0; c015 0.0 / 0.0 / 0.0; jitter 24.3 / 11.4 % (all below 1x). evalq36 finished; evalq37 (BC s0-s2 final, 3 controllers) started automatically, descriptors written | agent | HANDOFF 26/33 |
| 13-12 ~08:35 Toronto | BC s0/s1/s2 final (1M updates) main suites (0 exceptions), macro %: s0 10.8 / 3.5 / 4.2 / 0.4; s1 16.8 / 3.2 / 0.0 / 2.5; s2 14.4 / 4.3 / 2.8 / 3.6; 3-seed mean 14.0 / 3.7 / 2.3 / 2.2. Rows: budget_k and real_sim_steps empty (offline, no env steps; same as straight_push). Stress conditions running. Trillium BC dev jobs still PENDING (no start estimate) | agent | HANDOFF 33/35 |
| 13-12 ~10:40 Toronto | BC s0-s2 final locked eval DONE (0 exceptions); stress macro % s0/s1/s2: c025 test 3.9/9.3/8.2, test_inj 1.0/1.8/2.4, unseen_f 0/0/0; c015 test 1.7/6.0/2.2, test_inj 0.6/1.8/1.0, unseen_f 0/0/0; jitter test 13.3/18.5/16.4, test_inj 2.5/4.4/3.3. 84 rows in results_long.csv. HANDOFF 35.6 BC dev diagnostic moved to the container (bcdev35.sh: same 25 checkpoints, dev + dev_inj, seed 20261208, 4 workers nice 19, alongside training as every eval so far, training steps/s unchanged by earlier evals) because the Trillium jobs 1549197/8 stayed PENDING > 14 h with no start estimate; those two jobs cancelled (ours) to avoid duplicate output | agent | HANDOFF 35.6 |
| 13-12 ~11:20 Toronto | BC dev diagnostic run 1 failed at start-up: 25 controllers x 4 workers = 100 JAX policy processes hit the container's thread limit (LLVM "pthread_create failed", rc=1, no output; log kept as diag/bc35_dev/dev_failed_run1.log). Relaunched in 5 batches of 5 controllers (dev_b1..b5.json; same checkpoints, suites, seed); descriptors reused. Batch 1 running: 20 policy processes, 0 errors | agent | HANDOFF 35.6 |

## 12. HANDOFF 36 (2026-12-13): evaluation priority, force / fail-reason columns, traced failure diagnostic

- Rows: eval_to_rows.py adds force_p50_n / force_p90_n / force_max_n (recomputed from the per-episode rolls and checked
  against the evaluator's force_n) and fail_reasons (recounted exactly as the evaluator's summarize()). Rebuilt with
  baselines/rebuild_rows36.sh into new files (results_long_v36.csv, dreamin_reference_v36.csv); old files untouched.
- Eval queue (agent_work/evalq38.sh on the container): DV3 s0 k3/k4/k5 and WSRL s0 k2 main suite, then RLPD s0 k2 when its
  checkpoint exists, then stress; after the BC dev diagnostic (bcdev35.sh).
- Traced failure diagnostic (baselines/trace36.py + trace36_report.py; agent_work/trace36_run.sh): the locked evaluator
  with _run_blind_rollout copied and a per-step trace added (x, action, executed command, force, depth left, lateral,
  tilt). 20 evenly spaced test episodes per controller (--limit 20), seed 20261208, same flags as the locked main run.
  Check: on all 160 traced records strict and fail reason equal the locked files except one DV3 k2 episode
  (test_B_g15_e04: locked never_entered, traced ok); the other fields differ at the solver-noise level (repeat runs of the
  simulator are not bit-identical: straight push differs in 15/20 max-force values by <= 7.5 N with 0 strict flips;
  DV3 k1 one episode max force 2,154 N apart - the contact-force peak is a single-step spike). Output bl_runs/diag/trace36
  (report.txt, report_episodes.csv, deep.txt).

## 13. HANDOFF 37 (2026-12-13, third independent review): items that need no recipe change

1. DreamerV3 deterministic row (SUPPLEMENTARY, labelled as such): the HANDOFF 31 `.pred()` mode (policy_dv3.py
   args["deterministic"]=true, tanh(mean)) for DV3 s0 k1 and k2, main suite, out bl_runs/evals31/det_dv3_k12
   (agent_work/evalq39.sh). The main-table DreamerV3 rows stay the official sampled-action evaluation.
2. Primary CI is now macro_ci95_cluster (bootstrap of the MACRO: seed 20261208, 2000 draws, percentile, grasp clusters
   resampled within each port, then the equal-weight mean; on unseen suites each shape is one cluster and the interval
   equals the evaluator's, asserted). The evaluator's cluster CI of the pooled rate is kept as micro_ci95_cluster.
   With 2-4 grasp clusters per port the test / test_inj macro CI is narrow; say so in the caption.
3. New per-row diagnostic columns (report only): succ_err_lt1 ... succ_err_4_5 (camera lateral-error bins, checked
   against the evaluator's by_err_bin), err_bin_n, tilt_end_med_all / tilt_end_med_succ, force p50/p90/max,
   fail_reasons. Files: results_long_v37.csv, dreamin_reference_v37.csv (35/36 files untouched).
4. DreamerV3 training success is reported per quarter-budget window of real steps (baselines/dv3_train_success.py over
   the 8 env*/sim_server.log), not as "last 50 episodes". Output bl_runs/diag/dv3_train_success_quarters.txt.
5. Paper notes (disclose):
   a. DreamIn's world model is trained on simulator ground truth (19-D input: true pose x, face_rel, u_now, cond incl. the
      port one-hot; cont_wm.py header) and its critic on the 32-D privileged state (pack_priv_32). The baselines learn
      from the 23-D observation only. This is part of DreamIn's method (training-time privileged information in
      simulation) and is stated as such.
   b. DreamIn's reported ckpt_r17 learned from the pool + 391,680 online steps (round 17's data only reaches wm_r18) and
      its online bank is capped at 220,000 transitions; it is charged the full 414,720. Both act against DreamIn.
   c. The offline pool (DreamIn's scripted collector, data_v2/v2_train_states.npz, used by every offline-data baseline)
      drifts to -z in the true port frame (+z = gravity-up projected, wm/sim/geometry.py port_axes): mean end lateral
      (y, z) = (-1.68, -7.63) mm from starts (0.02, -0.08); 1,119 of 1,280 trajectories end with z < 0; 55 % of rows
      have z < -3 mm. RLPD's failures park near the pool's end region. Cause: see item 6.
   d. The "evaluate the last checkpoint of each budget k" rule is HANDOFF 33 (not DESIGN.md); DESIGN rows cite HANDOFF 33.
6. Read-only pool drift diagnostic (baselines/pool_drift37.py, output bl_runs/diag/pool_drift37.txt). Finding: the
   drift is gravity sag that the collector's command scheme never corrects, not a sign or frame bug. Evidence:
   - The commanded lateral lead points UP the whole time (mean cmd - hand z = +0.53 mm per step) while the hand moves
     DOWN (mean realised dz = -0.063 mm per step); every port drifts alike (end z -7.3 to -8.8 mm).
   - 97 % of the total z drift happens in steps where the plug is blocked axially (commanded forward, moved < 0.15 mm):
     67 % in blocked steps where the u_cap lead limit binds, 30 % in blocked steps below the cap. Moving steps: ~0.
   - Mechanism in v2_collect_offline_wm.py: each step the command is rebuilt from the measured hand pose
     (cmd_exec = x + lead, lead scaled to |lead| <= u_cap in 6-D). Under a sustained axial push the axial lead takes
     ~half of the capped norm, the remaining lateral lead cannot hold the hand against gravity plus the contact
     friction, and since the next command starts from the sagged hand, the sag ratchets and is never undone.
   - Drift grows steadily over the trajectory: mean z -0.8 / -2.7 / -5.9 / -7.6 mm at t = 10 / 30 / 60 / 119.
   The pool is not changed (DreamIn's data; same pool for every method).

## 14. HANDOFF 38 (2026-12-13, user decision "Finish evals, back up, stop"): container wind-down

| Time (Toronto) | Decision / event | Who | Ref |
|---|---|---|---|
| 13-12 ~13:35 | Training stopped (SIGTERM to our process groups only: DV3 s0, RLPD s0, WSRL s0 + their env servers and wandb-core; hourly health loop stopped). Final steps: DV3 s0 2,326,176 counted (2,319,360 real, 5.59x), RLPD s0 835,200 (2.01x), WSRL s0 1,009,920 (2.44x). All evaluated snapshots existed before the stop (DV3 k1-k5 milestones = exactly k x 414,720 real steps by realsteps.pkl; RLPD/WSRL checkpoint_414720 / _829440) | agent | HANDOFF 38.1 |
| 13-12 ~13:40 | evalq38's shell stopped (its running DV3 k3-k5 + WSRL k2 main eval continued to the end); RLPD k2 main started in parallel (evalq40, 4 workers); stress conditions for k3-k5 / k2 skipped (HANDOFF 38: main suite only). RLPD k2 Q-by-depth and |z| checks run once (health_once38.sh = health_loop.sh with one pass) | agent | HANDOFF 38.2 |
| 13-12 ~15:45 | All main evals done (0 exceptions). results_long_v38.csv (112 rows) built with rebuild_rows38.sh. DreamerV3 deterministic rows labelled SUPPLEMENTARY (method dreamerv3_det) | agent | HANDOFF 38.2, 37.1 |
| 13-12 ~13:44-16:00 | Backup to rs2 /mnt/storage3/qingxin/dreamin_v2_container_backup_2026-12-13 (pull over ssh, 3.3 MB/s): bl_runs without dv3_s0/replay (1.9 GB) and the RLPD/WSRL resume states (~0.36 GB); top-level JOBS.md + dreamin_reference*.csv; bi2_v31 code (no git on the container; the history is the git bundle of the rs2 repo); DreamIn v2 (/root/autodl-tmp/blind_insertion_v2, all weights). Every file verified by size + sha256 against the container (MANIFEST_*, VERIFY_*). Then the container is powered off with /usr/bin/shutdown (not released) | agent | HANDOFF 38.3-38.4 |

## 15. HANDOFF 39 (2026-12-13 ~17:35 Toronto, user decision): cluster baseline jobs cancelled

Using the existing logged-in connections only (no new Duo login). A job was cancelled only if (a) its name starts with
bl_, (b) its batch script is /project/{def,rrg}-cglee/qingxin/bi2/baselines/alliance/*.sbatch (our submit scripts), and
(c) its working directory is /scratch/qingxin/bl_runs/slurm. All were PENDING (none had started). Cancelled with scancel by
explicit id: Trillium (rrg-cglee) 78 jobs, ids 1546217 1546344 (first/last; RLPD / WSRL / TD-MPC2 / DreamerV3 chains, s0-s2);
Fir (def-cglee_gpu) 130 jobs, ids 10218852 10219016 (first/last; the same chains + the TD-MPC2 speed test bl_tdmpc2_speed). Full id lists
and the before / after squeue output: docs_baselines/cancel39/. Kept untouched: Fir 10188136 and 10188137 (wm320v2,
not ours for this task). After: Trillium queue empty; Fir queue holds only the two wm320v2 jobs. No cluster files deleted.
