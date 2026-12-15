# Tuning-level decisions taken without asking (HANDOFF Section 8)

Each entry: date (Toronto), decision, numbers that support it, files.
Decisions Qingxin made herself are in STATUS_dreamin_piper.md and HANDOFF 7/7.4/7.7 and are not repeated here.

| # | when | decision | evidence | files |
|---|---|---|---|---|
| 1 | 12-14 | Rule 2 overrides the ACTION (cmd increment) with (-0.9,0,...) literally | spec wording "overrides the action" | contact_rules.py |
| 2 | 12-14 | z_touch also resets on a voluntary back-off to z_touch-1.5 | same depth criterion as the end of a retreat | contact_rules.py |
| 3 | 12-14 | sim F_t = Bota axial reading (noisy) at the last 100 Hz tick of the step | what a 20 Hz loop on the robot reads | piper_episode.py, insertion.py |
| 4 | 12-14 | sim force stop: any 100 Hz tick with |F_ax| or |F_lat| > 14.7 N | Ramy's cell yaml has both axial and lateral 14.7 N hard stops | insertion.py |
| 5 | 12-14 | grasp jitter drawn per episode (v2: per job) | cheap here; same distribution | train_cam_dyna.py, collector |
| 6 | 12-15 | eval hole offset per episode (sample_hole_offset(ep_seed)), as v2 eval | v2 robot.reset(ep_seed) | piper_eval.py |
| 7 | 12-15 | (SUPERSEDED by #11) *_inj suites = same episodes as base + area-uniform 0..5 mm lateral offset added to eps (v2 semantics: injection on top of the error); base eps quadrant (i+i//4)%4 to decorrelate | no perception in sim | piper_eval.py |
| 8 | 12-15 | collector mode mix search/hole_entry/free_air/rot = 35/30/20/15 % of trajectories; privileged hole targeting in hole_entry (as v2) | WM has no free-space law, needs free and contact data | piper_collect_offline.py |
| 9 | 12-15 | critic keeps fr = x0 + pin (port length recoverable) | WM input face_rel is kept explicitly by the handoff; fr is the main value feature | train_cam_dyna.py |
| 10 | 12-15 | restore v2's 7th training run cat_ar_mp15_s0 and v2's dev candidate rounds (s0: 3..17 odd; s1/s2: 7,11,13,15,17) | referee R16: v2_run_stage1/2.sh; rule 0.10 forbids shrinking; +1/6 compute | piper_pipeline.sh |
| 11 | 12-15 | #7 revised: *_inj suites are independent scenes (ep_seed from [seed,code,i,1]) as in v2, not the base episodes | referee R15: v2_eval_cadfree.py:757-760 | piper_eval.py |
| 12 | 12-15 | a step with both strict-held-10 and a force stop counts as force-stop failure (no bonus) | HANDOFF 1.2 force > 14.7 N terminates as failure | piper_episode.py, train_cam_dyna.py |
| 13 | 12-15 | critic observation input = the policy's 6-D x_g (privileged 25-D unchanged) | 9.7 "critic unchanged" read as privileged part unchanged; x_g adds nothing beyond the privileged input | train_cam_dyna.py, gru_policy.py |
| 14 | 12-15 | straight_push baseline steers on x_g only (axial 0.9, lateral -0.5*xg capped 0.3 mm, rot capped 0.025); the v2 one used cmd-x, no longer observed | 9.7 | closed_loop_spiral.py |
| 15 | 12-15 | WM force loss weight 1 (Cont: force MSE + mean dx MSE; Cat: CE + force MSE), force normalised by its std | reviewer ablation on the S9 pool: held-out dx not worse (Cont val NLL 0.397 -> 0.364, Cat 5.27 -> 4.35) | cat_wm.py, cont_wm.py |
| 16 | 12-15 | imagined force stop on the signed predicted axial force F > 14.7 N (sim: any tick |F_ax| or |F_lat|) | 9.2 wording; lateral stops cannot occur in imagination (reported in smoke) | train_cam_dyna.py |
| -- | 12-15 | (process) HANDOFF 9.8.3: design-conformance and reporting questions are decided here from now on | Qingxin 12-15 | — |
| -- | 12-15 | NOTE: rows 1-16 were taken under the Section 9 rule design; those about rules, F_hat, R1/R2 or the signed axial stop (#16) are superseded by HANDOFF Section 10 | Section 10 | — |
| 17 | 12-15 | WM force output clamped at 0 before the imagination reward term, the 14.7 N stop test and the force telemetry (WM loss unchanged) | Section 10: |F| is a magnitude; a negative output would pay an exploitable reward bonus | train_cam_dyna.py |
| 18 | 12-15 | collector without rules (10.4): scripted touch = press target per touch (25 % back off at 1 N, else press to U[2,8] N), slow press U[0.1,0.4] mm/step once \|F\| >= 1 N, back-off 0.5-2 mm until \|F\| < 1 N; approach lateral/rot noise no longer zeroed in contact; same pool size and mode mix, no primitive dropped; npz `f_ax` (pre-step reading) dropped (= previous row's f_ax_next, unused) | 10.4 "primitives may still press, back off and shift as scripted motions" | piper_collect_offline.py |
| 19 | 12-15 | W frame = Ramy's tool point (URDF `tool`) in tool axes, as braid's force_sensor publishes it; torque from contact points about that point | 12.1 "tool (sensor) frame"; the robot's W is the tool-point wrench and the cell's torque stop acts on it | cell.py |
| 20 | 12-15 | sigma_M = 0.038 m x sigma_F (ratio of Ramy's still-tare spreads 0.0053 N m / 0.139 N); torque offset U[-0.026, 0.026] N m (same records' free-air per-move medians 0.021-0.026 N m, counterpart of the 0.41 N force offset) | 12.1: take from Ramy's records when present | cell.py |
| 21 | 12-15 | imagination force stop stays |W_hat[:3]| > 14.7 N (Section 10 "as before"); torque stop |W_hat[3:]| > 1.91 N m; WM wrench loss = MSE on W / w_scale (per channel std of the offline pool) | 12.1 | train_cam_dyna.py, WMs |
