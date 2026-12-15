# Section 9.5 smoke (2026-12-15, Toronto ~01:30)

Data: fresh pools under the Section 9 rules (code cc9f52e+): training pool 32 grasps x 8 trajectories (seed 990301,
30,720 rows; 0 force stops, 36 successes), check pool 32 x 4 (seed 990401, 15,360 rows, never trained on).
Training smoke: Cont and Cat (min-p 0.03), seed 0, 2 rounds x 96 online episodes, production settings. Exit 0 both.
Raw numbers: results_piper/smoke_s95/.

## Gate 1 — WM force rule agreement (pass line 0.8, +-2 steps; R = recall, P = precision)

| data | WM | R1 R / P | R2 R / P | R2 exact R / P |
|---|---|---|---|---|
| collector check pool | Cont wm_r0 | 0.99 / 0.94 | 0.91 / 0.94 | 0.78 / 0.80 |
| collector check pool | Cont wm_r2 | 0.98 / 0.95 | 0.87 / 0.94 | 0.72 / 0.80 |
| collector check pool | Cat wm_r0 | 0.99 / 0.94 | 0.92 / 0.94 | 0.78 / 0.83 |
| collector check pool | Cat wm_r2 | 0.98 / 0.95 | 0.89 / 0.95 | 0.72 / 0.81 |
| policy's own episodes, round 0 | Cont wm_r0 | 1.00 / **0.77** | 0.91 / **0.51** | 0.73 / 0.24 |
| policy's own episodes, round 1 | Cont wm_r1 | 1.00 / 0.98 | 0.82 / 0.92 | 0.68 / 0.58 |
| policy's own episodes, round 0 | Cat wm_r0 | 1.00 / **0.70** | 0.88 / **0.43** | 0.70 / 0.19 |
| policy's own episodes, round 1 | Cat wm_r1 | 0.99 / 0.97 | **0.75** / 0.90 | 0.62 / 0.59 |

Ceiling with a PERFECT force predictor (true noise-free force + the same Bota noise) on the round-0 policy episodes:
R1 0.99 / 0.99, R2 0.88 / 0.97 (+-2). Noise alone caps R2 recall near 0.88.

Root cause of the round-0 miss (diagnostic: round-0 Cont policy rolled on 90 dev scenes, 21,600 steps, wm_r0):
1,052 false R2 firings, all on the face plate (none in the hole, none while retreating); true force there 1-3 N
(median 1.7 N) while the WM predicts ~3.9 N. These are states the scripted pool rarely has: the policy keeps pushing
on the face with R1 active (axial-only, small axial lead ~0.2 mm, lateral offset ~3.7 mm). On the collector pool the
same WM is unbiased (contact bias -0.35 N) and passes. After one online round (the WM trained on those states)
precision is 0.92-0.98: the miss is offline-WM distribution shift that the Dyna online update corrects. Cat round-1
R2 recall 0.75 is the remaining failure (ceiling 0.88).

## Gate 2 — force-stop rate ~ 0

| | Cont r0 | Cont r1 | Cat r0 | Cat r1 |
|---|---|---|---|---|
| imagination | 0 | 0 | 0 | 0 |
| sim online (96 eps) | 1.0 % | 0 | 2.1 % | 2.1 % |
| of which lateral > 14.7 N | all | — | all | all |

All sim force stops are LATERAL (axial never > 11.7 N). Imagination cannot produce them: the WM predicts axial force
only and 9.2 stops imagination on the axial force. R1 also acts on the axial force only, so a lateral push while the
axial reading is < 1 N is not stopped by any rule.

## Reported (no gate)
- Critic explained variance v_ev: -0.0002 .. 0.0012 (rounds 0-1; no successes yet, returns nearly constant).
- True-pose vs encoder-pose strict mismatch: 0 / 0 / 0 (no episode reached the seat in 2 rounds).
- GPU 0: our processes ~2.5 GB each.
