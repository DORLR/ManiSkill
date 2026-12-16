# TASK — diagnose the time-out failures (from Qingxin, 2026-12-15 17:35 Toronto)

Measurement only. Do not change training logic, do not start new training, do not touch the running Section 15
runs (keep watching them as before). Use at most 4 CPU threads; GPU 0 only if a WM forward pass needs it.

## Why
In `notes/DIAG_stop_gap.md` the final Cont policy (ckpt_r17, 96 episodes) ended 47 success / 17 force stops /
32 time-outs. Time-outs are two thirds of all failures and have never been looked at. Section 15 only targets
the force stops.

## Data
Start from the saved episodes `results_piper_s14/diag_stop_gap/rollout_eps.npy`. Only if a field you need is
missing, re-roll the same 96 episodes (same sampler, same seed stream, ckpt_r17) with the extra logging, and say
that you did.

## Questions (answer each with numbers; compare the 32 time-outs against the 47 successes)
1. **Where do they end?** Final lateral offset from the hole axis (mm), final depth (mm), final tilt (deg).
   Sort every time-out into one class and give the counts:
   (a) never in contact, (b) on the board face, outside the hole mouth, (c) in the hole mouth but not seated
   (partly inserted / wedged), (d) almost seated (just short of the depth criterion).
2. **What is the policy doing while it runs out of time?** Step of first contact; share of steps in contact;
   net progress (lateral and depth) over the last 100 steps; commanded step size relative to the action limit;
   axial and lateral force level relative to the 14.7 N stop. Stuck in place, oscillating, or moving slowly in
   the right direction?
3. **Which conditions predict a time-out?** Tables over bins of: initial goal-estimate error, initial lateral
   offset, k_ep, delay, pitch/tilt at start, grasp id. Report success / stop / time-out rate per bin.
4. **Is the time limit itself binding?** Steps-to-success distribution of the 47 successes (median, p90, max
   vs the limit). How many time-outs were still making clear progress at the end (say how you define it)?
5. **Does the world model see it?** From states inside the time-out episodes (for example every 20th step
   after first contact), does imagination with the r17 WM + policy reach success far more often than the real
   episodes did? Also the WM one-step dx error on stuck steps: does it predict motion where the sim shows none?

## Output
- `notes/DIAG_timeouts.md`: conclusion first in three lines, plain words, every metric defined, limits of the
  evidence stated (n = 32).
- Script `dreamin/scripts/piper_diag_timeouts.py`, results under `results_piper_s14/diag_timeouts/`.
- End with a short list of candidate causes ranked by evidence. Do NOT implement any fix; Qingxin decides.
