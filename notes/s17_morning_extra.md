**Which bars pass (measured-parameter sim, locked suites, headline budget N_r <= 414,720):**
- Variant A (stop margin), seeds 0, 1 and 2: **bar 1 PASS, bar 2 PASS** on every seed (force stops <= 1.4 % on
  test / unseen_f / unseen_g; success 90.3-100 %), at 230,107-378,018 real online steps.
- Baseline (no stop margin): bar 1 FAIL (force stops 7.6-12.5 %), bar 2 PASS.
- Bar 3 (sample efficiency vs warm-started online PPO, same inputs / outputs / network / reward): see below; the
  ratio is printed, pass/fail is the user's call.

**Bar 3, PPO comparison (filled as the PPO runs progress):**
- At <= 414,720 real online steps (four locked suites, dev-selected): PPO seed 0 (406,651 steps) test 13.3 %,
  unseen_f 15.3 %, unseen_g 9.8 %; seed 1 (357,095) 16.7 / 19.4 / 10.1 %; seed 2 (316,114) 6.7 / 5.6 / 11.2 %;
  almost all failures are time-outs (78-93 %). Ours: A s0 100 / 93.1 / 97.5 % (378,018 steps), A s1 99.4 / 93.1 /
  96.4 % (325,557), A s2 99.4 / 90.3 / 90.6 % (230,107), baseline 89.4 / 86.1 / 88.8 % (190,167).
- Sample efficiency on the dev-selection metric (dev + dev_inj pooled 4-port macro success, same episodes for
  both): best value among checkpoints within each budget of real online steps (`results_piper_s17/bar3.md`, curve
  points there; updated 09:23 Toronto, PPO s1 at 1.26M steps still running):

| run | best dev macro, <= 100,000 steps | best dev macro, <= 200,000 steps | best dev macro, <= 414,720 steps | max steps | best overall |
|---|---|---|---|---|---|
| baseline | 0.485 | 0.840 | 0.840 | 279,305 | 0.840 |
| stopmargin_s0 | 0.417 | 0.692 | 0.906 | 411,676 | 0.906 |
| stopmargin_s1 | 0.423 | 0.840 | 0.881 | 376,958 | 0.881 |
| stopmargin_s2 | 0.617 | 0.900 | 0.919 | 341,470 | 0.919 |
| ppo_warm_s0 | 0.048 | 0.067 | 0.108 | 2,061,381 | 0.521 |
| ppo_warm_s1 | 0.067 | 0.085 | 0.102 | 829,128 | 0.181 |
| ppo_warm_s2 | 0.033 | 0.090 | 0.100 | 2,067,973 | 0.454 |

- PPO seed 0 at the end of its budget (dev-selected r0106, 2,030,390 steps): test 60.0 %, unseen_f 59.7 %, unseen_g
  64.9 %, test_inj 44.4 %; force stops 0.0 / 1.4 / 2.2 %, time-outs 40 / 39 / 33 %. PPO seed 2 at the end
  (r0105, 2,067,973 steps): 50.6 / 50.0 / 48.5 %, test_inj 32.8 %; force stops 2.2 / 1.4 / 1.1 %.
- Ratio (PPO steps to reach our dev level / our steps), printed, no pass/fail: PPO seeds 0 and 2 ran the full
  2,073,600 steps and did not reach any of our four runs' levels (best 0.521 and 0.454, still rising): ratio > 5.5x (A s0) to
  > 10.8x (baseline); > 9.0x for the best run A s2 (0.919 at 230,107 steps).

**Frozen-WM test (17-Y b, priority iv):** P1 (our PPO + GRU trained only inside the frozen final WM of A s0 and of
the baseline, seeds 1 and 2) running, round 38 of 40 at 09:53, done ~10:30-11:00; P2 / P3 not run (RecurrentPPO
would need 75-100 h for the equal budget, DECISIONS 65). `notes/REPORT_s17_frozenwm.md`.

## Changes made overnight (HANDOFF 17-AB)
None. Under 17-AB the reward, the model's inputs / outputs and the agent's rules could be changed to reach the 17-Z
bars, but the existing variant A (stop margin, approved in 17-T) already passes bars 1 and 2 on seeds 0, 1 and 2, so no
change was made and nothing was tried and switched off. Operational fixes (no effect on the method) are in
`notes/DECISIONS_auto.md` rows 62-66.
