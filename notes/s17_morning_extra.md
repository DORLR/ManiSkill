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
- Steps PPO needs to reach our dev success: PPO runs to 2,073,600 real steps or until its dev pooled macro >= ours
  (best headline: A s2, 0.919). Pending.

## Changes made overnight (HANDOFF 17-AB)
None. Under 17-AB the reward, the model's inputs / outputs and the agent's rules could be changed to reach the 17-Z
bars, but the existing variant A (stop margin, approved in 17-T) already passes bars 1 and 2 on seeds 0, 1 and 2, so no
change was made and nothing was tried and switched off. Operational fixes (no effect on the method) are in
`notes/DECISIONS_auto.md` rows 62-66.
