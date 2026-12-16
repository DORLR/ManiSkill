# REPORT Section 17 — training in the dead-zone sim (Section 15 Cont, seed 0) — RUNNING

Status: launched 20:46 Toronto (2026-12-15), `dreamin/scripts/s17_pipeline.sh` (tmux `qingxin-s17`).

## 0. Setup (HANDOFF 17-L)
- **Sim.** `PIPER_SIM17=1` with the best fit of `REPORT_s17_prepare.md`:
  - θ_j ~ U[0.7, 0.9] × the cell floor;
  - delay U[10, 30] ms;
  - reading = true joint (37/58 acceptance rows).
- **Algorithm.** Exactly Section 15 Cont: old reward, PPO 48, newest-round WM slice, no peak output. Seed 0, 24 rounds.
  The only change against the 72.8 % run is the sim.
- **Pool.** The same collector, seed (20261214) and press-16 settings as `data/piper_train_states_s13_press16.npz`,
  now in the new sim: `data/piper_train_states_s17_press16.npz`.
- **Locked suites.** The same seeds. With the switch on, each episode keeps its hole, goal-estimate error, start and
  grasp; only the stiffness k_ep and the sim seed draws shift.

## 1. Scripted-controller check (new pool vs old pool)
(pending: `results_piper_s17/pool_check.json`)

## 2. The Section 15 r17 policy in the new sim (no retraining)
(pending; old-sim reference: test 72.8 %, test_inj 50.6 %, unseen_f 54.2 %, unseen_g 67.4 %)

## 3. Online rounds
(pending)

## 4. Dev selection and final evaluation in the new sim
(pending)
