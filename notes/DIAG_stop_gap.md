# DIAG — why the WM under-predicts cell stops on the policy's own trajectories (2026-12-15, 15:10 Toronto)

This is a measurement only. No training logic was changed and no training was started.
- **Script:** `dreamin/scripts/piper_diag_stop_gap.py`.
- **Output:** `results_piper_s14/diag_stop_gap/diag_stop_gap.json`, plus the raw episodes in `rollout_eps.npy`.

## Conclusion (3 lines)
1. **The main cause is B: an error that only shows on the policy's own states, and the ensemble does not flag it.**
   - At real stop steps the WM under-predicts |F| by 1.8 N (median 1.9 N), against 0.5 N on the scripted pool. On
     ordinary contact steps the error is only 0.17 N.
   - Even the most pessimistic member is still 1.2 N low.
   - The member spread grows only from 0.31 N on ordinary contact steps to 0.43 N on stop steps.
   - The result: 0 of 17 real stops are caught by the ensemble mean and 1 of 17 by the TS1 member, using the
     5-reading test.
2. **A (hidden stiffness k_ep) is real but small.**
   - The residual rises with k_ep, from −0.07 N at k 3–4 to +0.41 N at k 5–6 N/mm (correlation +0.24).
   - Stops do come from stiffer cells (mean k_ep 5.1 vs 4.6 N/mm).
   - Delay has no effect (correlation −0.01).
   - So A accounts for about 0.4 of the 1.8 N gap.
3. **There is also a structural ceiling.**
   - Even the TRUE end-of-step wrench, put through the same 5-reading test, catches only 65 % of the real stops. The
     other 35 % are peaks inside the step.
   - **Verdict: both, mainly B**, with A and the ceiling each adding a smaller part.

## Setup
- **Policy:** Cont s0, Section 14.1 with 5 readings, `ckpt_r17.pt`. The stochastic log_std comes from `train_state.pt`.
- **Rollouts:** 96 sim episodes on the 32 train grasps. They use the online-collection sampler,
  `collect_online_real_round` (unchanged), with round index 18, an unused seed stream. Alternate episodes are
  stochastic, as in training.
  - Outcome: 47 successes, 17 force stops, 32 time-outs; 13,784 steps.
  - k_ep and the delay are logged by wrapping `sample_episode_spec`.
- **WM:** `wm_r17.pt` (the one used in round 17's imagination) and `wm_r8.pt`.
  - Each of the 5 members gets the same inputs as in imagination: true history, cmd, W_obs_t and pin.
  - TS1 means one random member per row. "Max member" is the member with the largest |F̂|.
- **Comparison data:** the held-out check pool `data/piper_check_s13_press16.npz`, which has scripted presses and 505
  stop steps. It does not store the delay.
- **Step definitions:**
  - Stop step: the step on which the cell force stop fired.
  - Pre-stop: the step before it.
  - Contact: true |F| ≥ 1 N.
- **Residual:** |F_true| − |F̂|, in N. A positive value means the WM predicts too low.
- **Hit rates:**
  - "hit 5r" is the fraction of real stop steps where the 5-reading test (Ŵ + b_ep + n_k, any one of 5) crosses the
    limits.
  - "noise-free" is the fraction where Ŵ itself crosses.

## Table (WM r17; WM r8 in brackets)

| data | predictor | resid stop, mean / median | resid pre-stop | resid contact | stop hit, noise-free | stop hit, 5 readings |
|---|---|---|---|---|---|---|
| policy rollouts (17 stops) | member mean | 1.79 / 1.90 (2.29 / 2.18) | 1.22 (1.87) | 0.17 (0.27) | 0.00 (0.00) | 0.00 (0.00) |
| | TS1 member | 1.57 / 1.81 (2.18 / 2.07) | 1.23 (1.91) | 0.17 (0.26) | 0.00 (0.00) | 0.06 (0.00) |
| | max member | 1.16 / 1.46 (1.62 / 1.84) | 0.67 (1.15) | −0.25 (−0.32) | 0.00 (0.00) | 0.06 (0.12) |
| | true end-of-step W (ceiling) | 0 | 0 | 0 | 0.59 | 0.65 |
| check pool (505 stops) | member mean | 0.55 / 0.49 (0.57 / 0.51) | 0.16 (0.26) | 0.09 (0.14) | 0.38 (0.35) | 0.56 (0.52) |
| | TS1 member | 0.56 / 0.52 (0.59 / 0.60) | 0.15 (0.23) | 0.09 (0.13) | 0.38 (0.37) | 0.52 (0.49) |
| | max member | −0.04 / −0.15 (−0.16 / −0.19) | −0.42 (−0.46) | −0.40 (−0.42) | 0.65 (0.65) | 0.74 (0.73) |
| | true end-of-step W (ceiling) | 0 | 0 | 0 | 0.65 | 0.86 |

**Context: mean true |F|.**
- Policy rollouts: 15.3 N at stop steps, 14.1 N at pre-stop steps, 9.2 N on contact steps.
- Check pool: 14.9 N, 14.0 N and 6.6 N.
- The policy therefore spends its contact time much closer to the 14.7 N limit.

**False stops**, i.e. the 5-reading test fires on a contact step that was not a stop: below 0.1 % on the rollouts,
about 0.6 % on the pool (1.6 % for the max member).

## Hidden parameters (WM r17; mean-member residual)

| | policy rollouts | check pool |
|---|---|---|
| corr(residual, k_ep), contact steps | +0.24 (r8: +0.23) | +0.40 |
| corr(residual, k_ep), stop steps | +0.02 (n = 17) | +0.25 |
| corr(residual, delay), contact steps | −0.01 | (delay not stored) |
| corr(residual, delay), stop steps | +0.17 (n = 17) | (delay not stored) |
| residual on contact steps, k_ep 3–4 / 4–5 / 5–6 N/mm | −0.07 / +0.15 / +0.41 | −0.21 / +0.17 / +0.44 |
| mean k_ep at stop steps vs all contact steps | 5.10 vs 4.56 | 4.58 vs 4.34 |
| member spread of \|F̂\| (std): stop / pre-stop / other contact | 0.43 / 0.37 / 0.31 | 0.43 / 0.42 / 0.35 |

## Reading
- **The k_ep effect is the expected signature of A, but it is the same size on the pool and on the rollouts**
  (about ±0.4 N across the k_ep range). It cannot explain why the stop-step error is 3× larger on the policy's own
  trajectories (1.8 N vs 0.55 N) at similar true forces (15.3 N vs 14.9 N).
- **The extra ~1.3 N is specific to the policy's states.** These are the steps where force rises past the limit,
  after long contact at ~14 N. All members agree on the wrong, too-low value. That is the profile of B: the policy
  sits in regions where the WM is optimistic, and the disagreement-based uncertainty does not show it.
- **WM r8 → r17:** the online data reduced the stop-step error from 2.3 to 1.8 N, but not enough to cross the limit.
- **Limits of this measurement:**
  - There are only 17 stop steps in the rollouts.
  - The pool has no delay values, so the delay correlation exists for the rollouts only.
