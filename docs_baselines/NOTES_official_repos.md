# Working notes: official repos (survey 2026-12-10, Toronto)
Commits: dreamerv3 e01491f; tdmpc2 332f19e; rlpd c90fd4b; wsrl ad4dc12 (cloned on rs2: agent_work/official).

## RLPD (train_finetuning.py)
- README default (locomotion): --config=configs/rlpd_config.py --utd_ratio=20 --start_training 5000 (+max_steps). batch 256, offline_ratio 0.5,
  num_qs 10, num_min_qs 2, critic LN, hidden (256,256), discount 0.99, tau 0.005, backup_entropy True, target_entropy=-act_dim/2.
- gym <0.24 API (reset->obs, step->4-tuple, env.seed). TimeLimit from registration max_episode_steps (ours 240).
  mask = 1 if (not done or 'TimeLimit.truncated' in info). info['episode'] from RecordEpisodeStatistics.
- Dataset(dict(observations, actions(clip 1-1e-5), rewards, masks=1, dones(bool, episode end), next_observations)).
- Bug: FLAGS.log_dir undefined (line 93) -> must add flag. d4rl/dmcgym imports unconditional -> drop. wandb always -> WANDB_MODE=disabled.
- Checkpoint: --checkpoint_model, flax.training.checkpoints (try/except silent!). eval_actions(obs) deterministic.
- Pretty much no vectorisation: 1 env sequential.

## TD-MPC2 (tdmpc2/train.py, hydra)
- model_size ??? (literal fields = 5M). batch 256, buffer_size 1M, horizon 3, mpc, iters 6, 512 samples, compile true.
- discount heuristic from episode_length: ep 240 -> frac 48 -> gamma 47/48 = 0.979 (official, keep).
- seed_steps = max(1000, 5*ep_len) = 1200 for ep 240; then seed_steps pretrain updates; UTD 1.
- env: gym-style 4-tuple, reset() no args, max_episode_steps; info 'terminated' must be False (episodic false).
- buffer capacity = min(buffer_size, steps) -> with steps=414720 the prefilled pool would be overwritten => change needed (capacity = buffer_size).
- prefill: buffer.load(td[N_eps, T+1]) with NaN action/reward at t=0, before any add.
- wandb off -> nothing saved; must call agent.save ourselves. act(obs, t0, eval_mode).
- deps: torch>=2.5, tensordict 0.8.3/torchrl 0.8.1 with torch 2.7.1 (we have torch 2.14 -> need matching versions or separate env).

## WSRL (finetune.py, two runs: calql pretrain --use_redq, then wsrl finetune --resume_path)
- WSRL finetune scripts: --agent sac --utd 4 --batch_size 1024 --warmup_steps 5000, offline_data_ratio 0 (no retention).
- locomotion family (dense): config locomotion_cql / locomotion_wsrl: 256x2, kernel_scale_final 1e-2, cql_alpha 5,
  num_offline_steps 250_000, reward_scale 1, bias 0. README: locomotion uses CQL (not Cal-QL) because MC returns are hard.
- Cal-QL MC returns: calc_return_to_go from 0 at timeout (no bootstrap); timeout rows skipped (119/120 kept).
  Our rewards are mostly negative -> truncated MC return is NOT a lower bound. Raise with user.
- sac cfg: discount .99, backup_entropy False, target_entropy 0, ens 10 subsample 2 LN.
- gym 0.23.1; TruncationWrapper; get_env_type / _determine_whether_sparse_reward hard-coded names; get_normalized_score in eval.
- deps: flax 0.7.5, orbax 0.3.5, distrax 0.1.2, chex 0.1.82, optax 0.1.5, jax 0.4.20 (README). d4rl/mj_envs imports -> drop.
- wandb: --debug disables. checkpoints every 100k + at num_offline_steps; sample_actions(obs, argmax=True).

## DreamerV3 (dreamerv3/main.py, configs dmc_proprio = size1m + train_ratio 1024)
- run.envs 16, run.debug True (in-process sequential) -> set False for parallel (exec only); batch 16 x len 64, replay_context 1
  -> seq length 65; replay 5e6, online queue True; jax.prealloc True; horizon 333 contdisc; imag 15.
- Register suite in main.py ctor dict: 'blind': 'module:Class'; ctor(task, **config.env.blind).
- embodied.Env: obs_space incl reward,is_first,is_last,is_terminal + 'state'(23); act_space action(6,-1,1)+reset.
  time limit: is_last True, is_terminal False.
- Replay keys required: obs + action + consec + stepid + dyn/deter (512,) + dyn/stoch (32,4) bfloat16.
  zero latents == dyn.initial; replay.update() refreshes latents after training -> prefill with zeros is faithful.
- Prefill: after cp.load_or_save() in embodied/run/train.py: replay.add(step, worker=f'off{i}') 121 rows/ep;
  action at row t = a_t, zeros on last row; avoid online queue during prefill (replay.online False temporarily / clear queue).
- updates = train_ratio/(16*64) = 1 per env step; prefill adds no updates; training gate len(replay)>=1024 passes immediately.
- policy always samples (mode ignored). Eval: decide mean vs sample (evaluator uses noise=False for all controllers).
- run.from_checkpoint_regex bug; jax profiler default on (traces 100-120 updates).
