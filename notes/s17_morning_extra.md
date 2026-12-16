**Which bars pass (measured-parameter sim, locked suites, headline budget N_r <= 414,720):**
- Variant A (stop margin), seeds 0, 1 and 2: **bar 1 PASS, bar 2 PASS** on every seed (force stops <= 1.4 % on
  test / unseen_f / unseen_g; success 90.3-100 %), at 230,107-378,018 real online steps.
- Baseline (no stop margin): bar 1 FAIL (force stops 7.6-12.5 %), bar 2 PASS.
- Bar 3 (sample efficiency vs warm-started online PPO, same inputs / outputs / network / reward): see below; the
  ratio is printed, pass/fail is the user's call.

**Bar 3, PPO comparison (filled as the PPO runs progress):**
- At <= 414,720 real online steps: PPO seed 0 (dev-selected at 406,651 steps) test 13.3 %, unseen_f 15.3 %,
  unseen_g 9.8 %; seed 2 (316,114 steps) 6.7 / 5.6 / 11.2 %; almost all failures are time-outs (85-93 %). Ours at <= 414,720: A s0 100 % test (378,018 steps), A s1 99.4 % (325,557), A s2 99.4 % (230,107),
  baseline 89.4 % (190,167).
- Sample efficiency on the dev-selection metric (dev + dev_inj pooled 4-port macro success, same episodes for
  both): best value among checkpoints within each budget of real online steps (`results_piper_s17/bar3.md`, curve
  points there; updated 06:53 Toronto, PPO s1 / s2 still running):

| run | best dev macro, <= 100,000 steps | best dev macro, <= 200,000 steps | best dev macro, <= 414,720 steps | max steps | best overall |
|---|---|---|---|---|---|
| baseline | 0.485 | 0.840 | 0.840 | 279,305 | 0.840 |
| stopmargin_s0 | 0.417 | 0.692 | 0.906 | 411,676 | 0.906 |
| stopmargin_s1 | 0.423 | 0.840 | 0.881 | 376,958 | 0.881 |
| stopmargin_s2 | 0.617 | 0.900 | 0.919 | 341,470 | 0.919 |
| ppo_warm_s0 | 0.048 | 0.067 | 0.108 | 2,061,381 | 0.521 |
| ppo_warm_s1 | 0.067 | 0.085 | 0.102 | 397,901 | 0.102 |
| ppo_warm_s2 | 0.033 | 0.090 | 0.100 | 817,750 | 0.192 |

- baseline: best dev macro 0.840 at 190,167 real steps; PPO steps to reach it: ppo_warm_s0: not reached by 2,061,381 steps (ratio > 10.8x); ppo_warm_s1: not reached by 397,901 steps (ratio > 2.1x); ppo_warm_s2: not reached by 817,750 steps (ratio > 4.3x)
- stopmargin_s0: best dev macro 0.906 at 378,018 real steps; PPO steps to reach it: ppo_warm_s0: not reached by 2,061,381 steps (ratio > 5.5x); ppo_warm_s1: not reached by 397,901 steps (ratio > 1.1x); ppo_warm_s2: not reached by 817,750 steps (ratio > 2.2x)
- stopmargin_s1: best dev macro 0.881 at 325,557 real steps; PPO steps to reach it: ppo_warm_s0: not reached by 2,061,381 steps (ratio > 6.3x); ppo_warm_s1: not reached by 397,901 steps (ratio > 1.2x); ppo_warm_s2: not reached by 817,750 steps (ratio > 2.5x)
- stopmargin_s2: best dev macro 0.919 at 230,107 real steps; PPO steps to reach it: ppo_warm_s0: not reached by 2,061,381 steps (ratio > 9.0x); ppo_warm_s1: not reached by 397,901 steps (ratio > 1.7x); ppo_warm_s2: not reached by 817,750 steps (ratio > 3.6x)

- Ratio (PPO steps to reach our dev level / our steps), printed, no pass/fail: PPO seed 0 ran the full 2,073,600
  steps and did not reach any of our four runs' levels (its best 0.521, still rising): ratio > 5.5x (A s0) to
  > 10.8x (baseline); > 9.0x for the best run A s2 (0.919 at 230,107 steps).

## Changes made overnight (HANDOFF 17-AB)
None. Under 17-AB the reward, the model's inputs / outputs and the agent's rules could be changed to reach the 17-Z
bars, but the existing variant A (stop margin, approved in 17-T) already passes bars 1 and 2 on seeds 0, 1 and 2, so no
change was made and nothing was tried and switched off. Operational fixes (no effect on the method) are in
`notes/DECISIONS_auto.md` rows 62-66.
