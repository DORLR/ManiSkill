# DIAG — why the final Cont policy times out (2026-12-15, ~18:30 Toronto)

This is a measurement only. No training logic was changed and no training was started. The Section 15 runs were not
touched.
- **Script:** `dreamin/scripts/piper_diag_timeouts.py`.
- **Outputs:** `results_piper_s14/diag_timeouts/`:
  - `diag_timeouts.json` (all numbers);
  - `diag_timeouts_part1.json`;
  - `reroll_eps.npy` (the episodes).
- **CPU:** 3 sim workers + 1 main process, in a 4-core scope.

## Conclusion (3 lines)
1. **Every time-out (30 of 30) ends the same way: the plug presses on the board face next to the hole.**
   - It is 3–7 mm beside the hole axis (median 5.9 mm), at about 10 N axial force.
   - It moves back and forth along the face for the whole episode without finding the mouth.
   - None was partly inserted, almost seated, or out of contact.
2. **The main predictor is the lateral error of the goal estimate.** Time-outs rise from 7 % when it is 1–2 mm to 52 %
   when it is 4–5 mm. Stiffness, delay and tilt show no clear trend.
3. **Neither the time limit nor the world model is the cause.**
   - Successes need a median of 76 steps (p90 150) out of 240.
   - Only 1 of the 30 time-outs was still closing in at the end.
   - Imagination started from time-out states also fails (5 % success, 92 % time-out). The policy's search pattern is
     the weak point, not a WM illusion.

## Data and its limits
- **Re-roll instead of reuse.** The saved episodes from DIAG_stop_gap lack the true plug pose, the goal-estimate
  error, the start pose and the grasp id. I therefore re-rolled the same 96 episodes, with the extra logging, using:
  - the same sampler (`collect_online_real_round`), round index 18 and seed 0;
  - `ckpt_r17` with the final `log_std` and `grasp_stats`.
- **The re-roll is not bit-identical to the first run:** 48 successes, 18 force stops and 30 time-outs, against 47 / 17
  / 32. The sim is not bit-reproducible across worker processes. Everything below uses the re-roll.
- **n is small:** 30 time-outs and 48 successes. Bin rates rest on 14–38 episodes per bin, so a difference below about
  ±0.2 is noise.
- **Two kinds of episode:** half the episodes use the stochastic policy (as in training) and half are deterministic.

## Definitions
- **Pose of the plug:** the TRUE plug pose against the seated pose (`PiperInsertion.truth`). It has three parts:
  - depth left (mm; equal to the pin length L when the pin tips touch the face);
  - lateral offset from the hole axis (mm);
  - tilt (deg).
- **Success:** depth left < 1.25 mm, lateral < 2 mm and tilt < 4°.
- **Contact:** noise-free |F| ≥ 1 N.
- **Forces:** F_ax = −Fz (axial) and F_lat = |(Fx, Fy)| (lateral), from the noise-free end-of-step wrench.
- **Step size:** the executed translation per step divided by the 0.9 mm limit.
- **Last 100 steps:**
  - path = the summed length of the encoder translation per step;
  - net = the straight-line displacement;
  - straightness = net / path.
- **Axial flips:** sign changes of the executed axial command within the last 100 steps.
- **Progressing at the end:** the distance to the seated pose, √(depth_left² + lateral²), shrank by ≥ 1 mm over the last
  40 steps.
- **Time-out classes**, from the final pose:
  - (a) never in contact;
  - (b) depth left > L − 0.5 mm, i.e. the pin tips are not past the face;
  - (d) depth left ≤ 2.25 mm;
  - (c) everything else.

## Q1 — where do they end?

| | time-outs (30) | successes (48) |
|---|---|---|
| final depth left, median [p10, p90] | 16.1 mm [14.1, 20.1], i.e. the pin length | 1.0 mm |
| deepest point reached over the whole episode, median | 16.1 mm (= the pin length) | 1.0 mm |
| final lateral offset, median [p10, p90] | 5.9 mm [3.0, 7.4] | 0.49 mm |
| smallest lateral offset over the episode, median | 2.5 mm | 0.15 mm |
| final tilt, median [p10, p90] | 2.2° [1.3, 6.3] | 1.6° |

**Classes:** (a) never in contact: 0; (b) on the face outside the mouth: **30**; (c) in the mouth but not seated: 0;
(d) almost seated: 0.

The final depth left equals the pin length (14 / 16 / 18 / 20 mm) to within 0.1–0.9 mm in every case. The pins never
entered the hole.

## Q2 — what is the policy doing while it runs out of time?

| median (mean) | time-outs | successes |
|---|---|---|
| step of first contact | 19.5 | 18.5 |
| share of steps in contact (from first contact on) | 1.00 | 0.73 |
| depth change over the last 100 steps | 0.0 mm | −27.7 mm (approach and insertion) |
| lateral change over the last 100 steps, median [p10, p90] | +0.15 mm [−1.1, +1.7] | −2.5 mm |
| path / net over the last 100 steps | 57 mm / 1.1 mm | 57 mm / 28 mm |
| straightness | 0.03 | 0.51 |
| axial command sign flips per 100 steps | 47 | 15 |
| executed step size / 0.9 mm limit (last 100 steps) | 0.47 (0.43) | 0.83 |
| mean F_ax (last 100 steps) | 9.8 N (0.67 of the 14.7 N stop) | 3.4 N |
| max F_ax (last 100 steps) | 12.2 N (0.83 of the stop) | 12.0 N |
| mean / max F_lat (last 100 steps) | 0.5 / 1.1 N | 0.6 / 4.0 N |

**Reading:** the policy is not stuck in place.
- It moves about 0.5 mm per step, but in a near-random back-and-forth: 47 axial reversals per 100 steps and a net
  displacement of 1 mm per 57 mm of path.
- It keeps pressing at about 10 N axially, two thirds of the stop limit.
- It does not drift toward the hole: the median lateral change is +0.15 mm, i.e. slightly away from it.
- So the behaviour is an **oscillating, pressing local search that does not cover the area where the hole is**.

## Q3 — which conditions predict a time-out? (rates per bin: success / force stop / time-out)

| bin | n | success | force stop | time-out |
|---|---|---|---|---|
| **goal-estimate lateral error \|eps_y,z\| 0–1 mm** | 2 | 1.00 | 0.00 | 0.00 |
| 1–2 mm | 14 | 0.79 | 0.14 | **0.07** |
| 2–3 mm | 21 | 0.62 | 0.29 | 0.10 |
| 3–4 mm | 30 | 0.47 | 0.13 | 0.40 |
| 4–5 mm | 29 | 0.28 | 0.21 | **0.52** |
| goal-estimate axial error 0–1 / 1–2 mm | 58 / 38 | 0.45 / 0.58 | 0.19 / 0.18 | 0.36 / 0.24 |
| true lateral offset at the start: 0–2 / 2–3 / 3–4 / 4–5 / ≥ 5 mm | 14 / 22 / 29 / 16 / 15 | 0.71 / 0.68 / 0.38 / 0.44 / 0.33 | 0.07 / 0.14 / 0.21 / 0.25 / 0.27 | 0.21 / 0.18 / 0.41 / 0.31 / 0.40 |
| k_ep 3–4 / 4–5 / 5–6 N/mm | 29 / 29 / 38 | 0.55 / 0.45 / 0.50 | 0.10 / 0.17 / 0.26 | 0.34 / 0.38 / 0.24 |
| delay 0–10 / 10–20 / 20–30 / 30–40 ms | 23 / 34 / 21 / 18 | 0.39 / 0.56 / 0.48 / 0.56 | 0.26 / 0.21 / 0.05 / 0.22 | 0.35 / 0.24 / 0.48 / 0.22 |
| grasp pitch jitter \|Δpitch\| 0–0.5 / 0.5–1 / 1–1.5 / 1.5–2° | 24 / 26 / 16 / 30 | 0.58 / 0.42 / 0.44 / 0.53 | 0.17 / 0.15 / 0.25 / 0.20 | 0.25 / 0.42 / 0.31 / 0.27 |
| true tilt at the start 0–1 / 1–2 / 2–3° | 35 / 37 / 24 | 0.46 / 0.65 / 0.33 | 0.17 / 0.16 / 0.25 | 0.37 / 0.19 / 0.42 |
| policy: deterministic / stochastic | 48 / 48 | 0.54 / 0.46 | 0.08 / 0.29 | 0.38 / 0.25 |

**Grasp id** (1–5 episodes per grasp, so this is only indicative): gid 4 timed out 3 of 3, gid 0 3 of 5, and gid 209 2
of 2. Grasps of every port appear among the time-outs.

**Reading:**
- **Only the goal-estimate lateral error has a clear, monotone effect.** For time-outs at the end, the policy's own
  belief places the plug a median 3.3 mm from its believed goal, i.e. it searches around that point. The real hole sits
  a median 4.0 mm (the eps error) away from it.
- **Stiffness k_ep:** raises force stops (0.10 → 0.26) but not time-outs.
- **Delay, grasp pitch and start tilt:** no monotone trend at this n.
- **Deterministic episodes time out more often** (0.38 vs 0.25). Exploration noise sometimes breaks the oscillation, at
  the cost of more force stops (0.29 vs 0.08).

## Q4 — is the time limit binding?
- **Steps to success (48 successes):** median 76, p90 150, max 237, against the limit of 240. Only 3 of 48 needed 200
  steps or more.
- **Time-outs still progressing at the end** (≥ 1 mm closer to the seated pose over the last 40 steps): **1 of 30**.
  - Median change over the last 40 steps: +0.1 mm (p10 −0.5, p90 +0.8).
- **Verdict:** a longer limit would rescue at most a few episodes.

## Q5 — does the world model see it?
**Imagination from real states.**
- **Setup:**
  - Start states: every 20th step after first contact inside each real episode.
  - Model: r17 WM + r17 policy, with the policy's GRU state warmed on the real observations up to that step.
  - Sensor: the first imagined reading is the real one, with the episode's own sensor noise and offset.
  - Rollouts: 32 imagined continuations per start, horizon = the real remaining steps, Cont TS1 with min_p 0.15, as in
    training.

| start states from | starts | imagined success, mean (median) | imagined force stop | imagined time-out | real outcome |
|---|---|---|---|---|---|
| time-out episodes | 334 | **0.05** (0.00) | 0.03 | **0.92** | 0 % success |
| success episodes | 194 | 0.54 (0.56) | 0.02 | 0.44 | 100 % success |

- **Imagined success from time-out states drops with the step:** 0.14 for starts at steps 0–39, 0.09 at 40–79, 0.05 at
  80–119, 0.03 at 120–159 and 0.00 from step 160 on.
- **Reading:** the WM does **not** promise success where the sim times out. Imagination reproduces the stall, so PPO saw
  these time-outs in imagination too and still found no better search.

**One-step dx error (member mean) on stuck steps.**
- **Definition:** a stuck step is a contact step where the true translation is < 0.05 mm while the executed command is
  ≥ 0.3 mm.
- **They are rare:** 1.2 % of contact steps in time-outs (80 steps), 0.8 % in successes.
- **On those steps** the WM predicts a median 0.22 mm of motion where the sim shows none; 88 % of them get a predicted
  motion ≥ 0.1 mm.
- **On moving contact steps** the translation RMSE is 0.45 mm (time-outs) and 0.48 mm (successes).
- **Reading:** the WM over-predicts motion on stuck steps, but those steps are too rare to explain the time-outs. The
  plug is sliding, not stuck.

## Candidate causes, ranked by evidence (no fix implemented; Qingxin decides)
1. **The contact search does not reach the hole when the goal estimate is off by 3–5 mm laterally (strong).**
   - Time-outs: 7 % at 1–2 mm against 52 % at 4–5 mm.
   - All 30 time-outs end on the face 3–7 mm beside the hole.
   - The policy searches around its believed goal, a median 3.3 mm from it, and the hole is a median 4 mm away.
2. **The search is an oscillation instead of a systematic sweep (strong, descriptive).**
   - 47 axial reversals per 100 steps, straightness 0.03, no net lateral drift toward the hole.
3. **Pressing at about 10 N during the search (medium).**
   - The mean F_ax is 9.8 N in time-outs against 3.4 N in successes.
   - The executed step is only 0.47 of the limit, against 0.83.
   - Pressing likely slows lateral sliding and keeps the plug near the stop limit. This is correlational and not tested.
4. **Time limit (weak):** only 1 of 30 time-outs was still progressing, and successes take a median 76 steps.
5. **WM error (weak):** imagination reproduces the time-outs (5 % imagined success), and stuck steps are about 1 % of
   contact steps.
6. **Stiffness, delay, grasp pitch, start tilt (no evidence at n = 96).**
