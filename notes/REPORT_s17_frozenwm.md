# REPORT Section 17-Y(b): policies trained inside a FROZEN world model — RUNNING

Question: is the world model good enough that other learners, trained only inside it, also work in the
measured-parameter sim? (HANDOFF 17-Y b; priority (iv) of 17-AA.)

## Set-up
- WMs (frozen): final WM ensemble (`wm_r40.pt`) of `stopmargin_s0` (variant A) and of the baseline `cont_mse_s0`.
- Imagination exactly as in that run's training: TrainStandoffSampler over the 32 train grasps, 5 mm disc goal error,
  reward, H = 240, obs [x_g, W_obs]; imagined stop rule of the run (A: limits 14.7 N - 2.12 N, the run's final
  margin, fixed; baseline: 14.7 N / 1.91 N m).
- Budget = the imagined steps the run's own PPO consumed over 40 rounds (48 iterations x 1,024 episodes per round,
  episodes end early on success / stop): A s0 and the baseline, see `frozenwm.run_budget_steps`.
- P1 = our PPO + GRU (same code, `--mode cont_mse_frozen_gru`), seeds 1 and 2, 40 rounds. Launched 05:28 Toronto.
- P2 = sb3-contrib RecurrentPPO, P3 = SB3 SAC: not run tonight. Measured: RecurrentPPO needs ~200 s per 131k-step
  update, so the equal budget (~1.3-1.7 k updates) would take 75-100 h (DECISIONS 65).
- Evaluation: final checkpoint r39 on the four locked suites (measured-parameter sim) and 4,096 episodes in the frozen
  WM (deterministic actions); reference = the run's co-trained policy.

## Results
(filled when the runs finish; ~404 s per round with four runs sharing GPU 0, so ~10:00 Toronto)

| WM | policy | imagined success | sim success (test / unseen_f / unseen_g) | gap | sim force stop | sim time-out |
|---|---|---|---|---|---|---|
| A s0 | co-trained (dev-selected r34) | | 100.0 / 93.1 / 97.5 | | 0.0 / 1.4 / 0.4 | 0.0 / 5.6 / 2.2 |
| A s0 | P1 seed 1 | running | | | | |
| A s0 | P1 seed 2 | running | | | | |
| baseline | co-trained (dev-selected r24) | | 89.4 / 86.1 / 88.8 | | 8.9 / 12.5 / 7.6 | 1.7 / 1.4 / 3.6 |
| baseline | P1 seed 1 | running | | | | |
| baseline | P1 seed 2 | running | | | | |
