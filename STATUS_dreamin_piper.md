# STATUS: DreamIn v2 on PiPER (sim-to-real)

Times in Toronto time. Handoff: `HANDOFF_dreamin_piper.md`.

## 2026-12-14 20:15 — Step 1 (setup) started
- Host robotics-server-2 (user `ramy` account). GPU0: Ramy VLLM 14.4 GB + sunshine 0.5 GB; GPU1: our wm320_v2 (pid 3909961) + others. RAM 250 GB (177 avail). /mnt/storage3 93 GB free.
- Bundle branch refs are `refs/remotes/origin/<name>`; cloned into `third_party/ms_<branch>` via `git fetch` (automate-autodl ab26708, dreamin-v2-baselines 180f0cb, dreamin-v2 ef46421).

## 2026-12-14 ~21:10 — Step 1 done (env), Step 2 started
- Env `envs/wmins_piper` built (recipe in `env_recipe/`): py3.11, torch 2.8.0+cu128 (CUDA OK on GPU0), sapien 3.0.0b1, mani_skill from `third_party/ms_automate-autodl` (editable), plus `xacro`, `pin` 4.1.0 (numpy pinned back to 1.26.4). `paf` untouched.
- Code maps (read-only studies): `notes/code_map_env.md` (done), `notes/code_map_learning.md` (in progress).
- Env facts: Franka sim = pd_joint_pos (k 1e3, d 1e2), 100 Hz physics / 20 Hz control, plug welded (0-DoF) to panda_hand, rigid contacts, kinematic board; insertion is horizontal (world ~(0.991,0.134,0)) into a vertical board at z≈0.10; Franka base at x=-0.615 ⇒ ~0.67 m to the board, beyond PiPER reach ⇒ new layout needed (Handoff 1.2 asks to report it).
- Re-derived Ramy press numbers (laptop scripts `rev_data/split.py`, `ramp.py`, re-run on the snapshot): pooled force vs travel of the sent joint target past touch: k 3.95 N/mm, R² 0.84 (matches Handoff). Free-air lag cmd→FK 94–124 ms horizontal (29–34 ms vertical axis!), stick-slip: joints jump 1.3–2.0 mrad after |err| ≈ 1.5 mrad.
- **Open physics issue (to report at the validation gate):** in the presses most of the travel past touch shows up in the *encoders* (FK keeps advancing ~1.5–2.3 mm into the rigid table at 8–11 N; F/FK-travel ≈ 4.3 N/mm), and once the target stops the encoder error goes to ~0 even under 10 N (servo integral action). The encoder-visible lead (target − FK) grows only ~0.05–0.17 mm/N. So the force is mainly behind the encoders, not ∝ the lead u = cmd − x. Consequences: (i) the Handoff's "max force ≈ k·u_cap ≤ 12 N" may not hold; (ii) the imagination rule F̂ = k·u_ax·1[d≥0] may under-predict (force tracks command travel past the face = u_ax + FK penetration). Will quantify with the sim replica before raising with Qingxin.

## 2026-12-14 ~23:30 — Step 2 (PiPER sim + validation gate) done; waiting for Qingxin on the delay range
- `piper_sim/`: URDF built from Ramy's xacro (bota limits, real offsets; `build_urdf.py`), plain-sapien PhysX cell (`cell.py`):
  BRAID Arm.send interpolation, transport delay, joint drive, deadband on the *reported reading* (stick-slip), hidden 6-DoF
  compliance chain under gripper_base, contact force + Bota noise, bounded IK (scipy least_squares).
- Gate: `notes/gate_report.md`. Nominal sim (delay 10 ms, θ 1.3 mrad, k_b 5 N/mm) matches presses (R² 0.86 vs 0.84, k 4.3 vs 3.95,
  peak 8.63 vs 8.63 N), free-air lag (120 vs ~100 ms), jumps, rest error (0.50/0.67/0.83 vs 0.51/0.73/1.20 mm).
- **Far off:** Handoff delay U[45,125] ms → sim lag 150-250 ms vs real 95-125 ms. Proposal U[0,40] ms. Asked Qingxin.
- Layout: insertion 45° below horizontal, goal (0.48, 0, 0.12) m, ≥ 29.9° joint margin (horizontal/vertical infeasible with the Bota j5 limit).
- Per-step actual motion at the 0.9 mm limit: 0.63 mm/step (u_cap 2 mm, Handoff delays) / 0.90 (fitted delays); 240 steps suffice.
- Decisions taken without asking (reported): reward keeps −0.0025|r_pred| with the per-round A_lin/B_lin anchor used only
  for that term (the existing nogate path); critic drops cond(6) and pin (pin = port identity), keeps fr; WM still gets
  face_rel (decided in Handoff 1.4).
- 2026-12-14 ~23:40 **Qingxin decided: transport delay U[0, 40] ms** (replaces U[45,125]). `piper_sim/cell.py: DELAY_RANGE`.
- 2026-12-14 ~23:58 Handoff Section 5 (launch authorisation) read: after clean review + smoke, launch full pipeline
  without waiting; defaults terminal_bonus=remaining, retreat_penalty=0, WM input unchanged; STOP and ask if WM error
  with last-3 commands < 0.7x without. Report only important things.
- Step 3 in progress: `piper_sim/insertion.py` (PiPER insertion episode: board at layout, ports A-D via
  WMInsertion-v2 ports.py, hole offsets from v2 `sample_hole_offset(episode_seed)`, grasp jitter, box start,
  k_ep -> hidden k_b via servo stiffness along the axis (k_s 36-67 N/mm), force stop 14.7 N axial or lateral per
  100 Hz tick); `dreamin/blindins/contact_rules.py` (rules numpy + torch). Step 17 ms, reset 0.04 s.
- 2026-12-15 ~00:20 Handoff Section 6 applied: integrator + 3 parallel sub-agents on disjoint files
  (B: dreamin/scripts/train_cam_dyna.py port — imagination rules/F_hat/termination/terminal bonus, critic 25-D,
  PiPER worker; D: dreamin/scripts/piper_collect_offline.py — touch/retreat/shift collector with force logs;
  E: piper_eval.py, piper_unseen.py, tests/test_contact_rules.py, piper_wm_cmdhist_check.py). Contract:
  notes/INTERFACES_step3.md. Integrator-owned shared modules committed (52ed05f).
  Interpretation choices to report: rule 2 overrides the ACTION (cmd increment) with -0.9 axial (literal), so
  retreat motion starts after the lead unwinds; z_touch also resets on voluntary back-off to z_touch-1.5;
  sim F_t = Bota axial (noisy) at last 100 Hz tick; force stop = any tick |F_ax| or |F_lat| > 14.7 N (Ramy's cell
  has both axial and lateral 14.7 N hard stops); with 0.9 mm/step approach, force jumps 0 -> ~3.8 N in one step so
  rule 2 usually fires without rule 1 first.
- 2026-12-15 ~01:35 Section 7 / 7.4 decisions applied (Qingxin):
  * rules (sim = imagination = real): entered = (x_ax - z_touch >= 2) OR x_g,ax >= -6 mm; touch registers only after
    2 consecutive readings >= 1 N (single >= 3 N registers at once; fixes Bota-noise false touches seen 6/36 trajs).
  * imagination F_hat = k*max(0, c_ax - z_block)*[not entered]; z_block = 0 if pins aligned (per-pin, 0.5 mm, judged
    when tips cross the face and latched while past it) else -L. Imagined 14.7 N stop uses k*max(0, c_ax - z_block)
    without the entered factor.
  * Sub-agent first-pass results (before 7.4): collector smoke §7 FAILED overall (F_hat false fires inside hole) but
    passed outside the hole (+-2 steps: rule2 R 0.98 / P 0.96, rule1 1.00 / 0.97). Eval straight push dev 4 eps:
    rule2 R/P exact 0.59/0.75, +-2 1.00/0.99. Trainer port 1-round smoke OK both modes (needs cat_wm gate-0 fix).
  * Residual risk: latch decided on reading-based x at the face crossing (reading lateral error 0.5-0.7 mm vs 0.5 mm
    clearance) - the acceptance check will tell.
  Sub-agents B/D/E updating to the new interfaces; then multi-agent review.
- 2026-12-15 ~02:00 F_hat alignment tolerance 0.8 mm (Qingxin; HANDOFF 7.7), imagination formula only.
  Selected on smoke5 (36 trajs): 0.5 -> rule2 R/P(+-2) 0.96/0.63 FAIL; 0.8 -> rule2 0.88/0.97, rule1 0.90/0.99.
  Condition (7.7): re-check on FRESH data (new collector episodes + the policy's own trajectories), both rules
  R and P >= 0.8 within +-2 steps, else stop and ask. Unit tests 18/18 (contact rules), 6/6 (trainer).
- 2026-12-15 ~02:40 HANDOFF Section 8 read: no more questions on tuning-level choices (logged in
  notes/DECISIONS_auto.md); finish review loop, write notes/CHANGES_after_review.md, print CHANGE REPORT READY,
  then smoke + launch. Review round 1 running (4 reviewers: spec, v2 fidelity, physics, parity/leaks).
- 2026-12-15 ~03:10 Review round 1 done (spec 0B/0M/5m; v2-fidelity 0B/1M/4m; physics 0B/1M/9m; parity 0B/3M/5m).
  Majors: critic still sees pin (fr - x0); force-stop ends with value 0 and no penalty (incentive to trip it);
  terminal bonus "remaining" is time-dependent while critic has no time input; strict-held success stop uses true pose
  (no real-robot counterpart); sim lag along the 45-deg axis 15-55 ms slower than real. Referee running.
- 2026-12-15 ~03:30 Referee round 1: 45 merged items -> 10 fix-now, 4 for Qingxin, 30 accept/document, 1 rejected.
  Qingxin's answers (all recommended options):
  * critic identity: KEEP fr (critic can infer pin = fr - x0); stated honestly (earlier "critic drops pin" was wrong).
  * terminal bonus "remaining": unchanged; smoke reports critic explained variance, ask again if clearly poor.
  * no force-stop penalty: unchanged; SMOKE GATE: imagined / sim-online / eval force-stop rate ~ 0, else stop and ask.
  * sim lag along 45-deg axis 15-55 ms slower than real: keep U[0,40] ms, record (conservative direction).
  Fix-now items being applied by a sub-agent (incl. restoring v2's cat_ar_mp15_s0 run and v2 dev candidate rounds,
  independent *_inj scenes as v2, success not counted on a force-stop step, resume checks of reward/rule constants).
- 2026-12-15 ~04:30 Review loop CLEAN (round 3: 0 blocker / 0 major). notes/CHANGES_after_review.md written.
  Smoke so far: fresh collector pool (32 grasps x 8 trajs, seed 990001, 30,720 rows): 7.7 check PASS on collector data
  (+-2 steps rule2 R/P 0.89/0.87, rule1 0.91/0.94; exact 0.47/0.57, 0.65/0.77); 0 force stops, 0 reset fails;
  f_stop_hat > 14.7 on 214 rows though sim never stopped (watch imagined force-fail rate).
- 2026-12-15 ~05:40 Smoke (old design) results, then HOLD and Section 9 (simplified design) from Qingxin:
  * cmd-history WM check (30,720 fresh rows): error ratio with/without last 3 cmds 0.84 (Cont) / 0.83 (Cat) >= 0.7 -> WM input unchanged.
  * fresh collector data 7.7: PASS (+-2: rule2 0.89/0.87, rule1 0.91/0.94).
  * training smoke 2 rounds each (Cont, Cat): exit 0, 96/96 episodes; GPU0 peak total 40 GB (incl. Ramy ~15-20 GB;
    ours ~2.5 GB/run); imagined force-stop ~0; sim online force-stop Cont 1.0%/0%, Cat 4.2%/4.2%; critic v_ev ~0.000
    in both rounds; trainer's F vs F_hat rule2 recall +-2 0.66/0.79 (Cont), 0.80/0.80 (Cat) -> below 0.8.
    Diagnosis: misses come from the arm lag (F_hat follows the command instantly, real force lingers 1-2 steps after
    a retreat); the alignment tolerance does not change recall.
  * Qingxin: HOLD, then HANDOFF Section 9 (two rules, absorbing terminal reward, WM force output; delete F_hat etc.).
- 2026-12-15 ~06:35 Sections 9 + 9.7 (Qingxin): implementing. Done by integrator: two-rule contact_rules.py, PiperEpisode
  (success = strict at end of step, no hold). Four sub-agents on disjoint files: WM force output (cat/cont_wm),
  policy obs x_g only + RewardCfg cleanup + eval, collector + force_agreement + 9.5 force check + rule tests + pipeline,
  trainer (imagination with WM force, absorbing terminal reward r_T/(1-gamma)). Then review loop, CHANGES update, smoke.
  Full launch stays suspended until the 9.5 gates pass.
- 2026-12-15 ~07:30 Section 9 + 9.7 integrated (commit 2cb3202; 30 tests pass; -6,238 / +2,058 lines). Deleted also:
  MLP and model-free lanes, unused v2 modules (dreamerv3, gen_policy, norender, wm_glue, v2 eval/collector/smoke/stage
  scripts; originals remain in third_party/ and git). Fresh new-rule pool 32 grasps x 8 trajs (seed 990101, 30,720 rows):
  0 force stops, 38 successes, 2.3 R2 fires/traj. 1-round integration run (tiny WM) OK end to end. Review round S9 running
  (spec+deletion, parity+leaks, v2 fidelity+WM force head).
- 2026-12-15 ~08:20 Review S9 (3 reviewers): 0 blocker; majors: offline WM data dropped the terminal (success/force-stop)
  step; success judged on true pose (sim) vs WM-predicted encoder pose (imagination). Qingxin: keep true pose for
  sim/eval and report the mismatch; on a force-stop step r_T excludes the strict +1. Out-of-sample WM force check
  (WM trained on s9_pool, checked on another-seed collector npz): Cont R1 0.97/0.95, R2 0.94/0.91 (+-2), Cat R1 0.97/0.95,
  R2 0.91/0.92; contact RMSE ~1.4 N. Fixes being applied (terminal transitions, last-tick reading for rules, padding in
  the force check, mismatch telemetry, dead v2 code).
- 2026-12-15 ~01:40 Toronto: 9.5 smoke done -> GATES NOT MET, stopped before launch (notes/smoke_s95_report.md).
  Collector-data force check PASSES (Cont/Cat, all +-2 >= 0.87). Policy's own episodes: round 0 R2 precision 0.51 (Cont)
  / 0.43 (Cat) = offline-WM over-prediction on face-pushing-with-R1 states (fixed after one online round: 0.92/0.90);
  Cat round 1 R2 recall 0.75 (noise ceiling 0.88). Sim force stops 1-2 % of online episodes, ALL lateral; imagination
  has no lateral force. Asked Qingxin.
- 2026-12-15 Toronto: Qingxin answered the 9.5 smoke questions with HANDOFF Section 10 (no hand-written rules; reward
  -0.02*|F|; WM force target |F|; only the cell's 14.7 N stop). Both pending questions void. Core done by integrator
  (action_limits.py replaces contact_rules.py; PiperEpisode without rules; sim |F|). Two sub-agents: (a) collector /
  eval / force_metrics / tests, (b) trainer / WM / core. Next: integrate, multi-agent review, smoke (10.5), launch.
- 2026-12-15 ~02:10 Toronto (OVERNIGHT MODE, Section 11): Section 10 implemented, 3 reviews CLEAN, CHANGE REPORT READY.
  2-round smoke: no crash/NaN, all episodes terminate; sim online force-stop Cont 95 % -> 25 %, Cat 100 % -> 83 %
  (> 10 % line of 11.2). Physics check: plug blocked on the face, encoder pose keeps advancing through the hidden
  compliance, |F| rises ~1.5 N/step under a 0.3 mm/step push and stops exactly at 14.7 N -> design consequence
  (blind policy, no rules, offline pool max ~11 N), not a bug. Extended smoke (rounds 2-7) running to see the trend.
- 2026-12-15 ~01:55 Toronto: Qingxin's Section 12 (policy obs = [x_g, F_obs]). Section 10 extended smoke stopped (own
  pids 2420924, 2425526). Last rounds: Cont force stop 3 % -> 19 %, success 0; Cat 17 %. Sim F_obs done by integrator;
  two sub-agents: trainer side, policy/eval side. Next: review, smoke >= 4 rounds, launch.
- 2026-12-15 ~02:05 Toronto (OVERNIGHT MODE for 12/12.1): Section 12 smoke stopped (own pids 2508542, 2513360);
  Section 12 reviews were CLEAN but are superseded by 12.1. Sim 6-axis wrench at Ramy's tool point + torque stop done by
  integrator (DECISIONS 19-21). Two sub-agents implementing trainer/WM and policy/eval/collector. Then review, smoke
  (>= 4 rounds, fresh pool), launch, MORNING_REPORT.md by 08:30.
- 2026-12-15 02:25 Toronto: 12.1 integrated (35a291e, 35 tests). Smoke pools (s121smoke train 30,720 / check 15,360):
  0 force / torque stops; contact |M| p50 0.026 N m (~ sensor noise). Full pool collecting (tmux qingxin-pool, 14
  workers, ETA ~02:55); 4-round smoke Cont + Cat starts automatically after it; short review running. Qingxin: results
  by 08:30 have priority; fix problems myself and log them.
- 2026-12-15 02:43 Toronto: 12.1 smoke OK (4 rounds; Cont success 0 -> 6 %, ff 49 % -> 0 %, v_ev 0.60; Cat success 1 -> 8 %,
  ff 46 % -> 3 %, v_ev 0.82; no torque stops, no crash/NaN). FULL PIPELINE LAUNCHED: tmux qingxin-launch, bash pid
  3114972, PAR=4 x 3 workers (DECISIONS 27), log runs_piper/logs/pipeline.log, status runs_piper/logs/pipeline_status.tsv.
- 2026-12-15 03:45: wave 1 at rounds 8-11. From round 5 all runs: sim force stops 40-75 %, imagination over-optimistic
  (img strict 0.7-0.85, ghost 0.96, one-step stop recall < 0.1); sim success rising (Cont 0.22-0.36). Kept running
  (DECISIONS 28). Extra data-mix run planned after wave 1 (DECISIONS 29; collector flag --press-f-max added).
- 2026-12-15 06:40 Toronto: MAIN PIPELINE DONE (PIPE_EXIT 0): training 02:43-05:29, dev sweep 05:29-06:16, final eval
  06:16-06:39. Locked test success: Cont s0/s1/s2 0.478/0.567/0.383, Cat mp03 s0/s1/s2 0.339/0.178/0.194, straight push 0.
  Failures are almost all axial 14.7 N force stops (test 41-78 %); no lateral or torque stops. One test_inj scene failed at
  setup (IK at seated pose) and counts as a failure for all. Report: notes/MORNING_REPORT.md. Extra press-16 run resumed
  06:39 at round 5 with 12 workers (tmux qingxin-extra2); its dev sweep + final eval follow automatically (ETA ~07:30).
- 2026-12-15 07:15 Toronto: extra press-16 run done (training 06:57, eval 07:12): test 0.517 (cont_mse_s0 on the normal
  pool: 0.478); force stops unchanged (~0.46-0.6), WM stop recall still ~0 -> data alone does not close the gap.
  ALL WORK DONE; nothing running from this session. Report final: notes/MORNING_REPORT.md.

## 2026-12-15 19:15 — Sections 15 / 16 / 18 (status refreshed)
- **Section 15:** Cont s0 final. Dev selection picked r17. Test **72.8 %**, test_inj 50.6 %, unseen_f 54.2 %, unseen_g
  67.4 %. The Section 14.2 ppo48 run scored 57.2 % on test. Cat runs stopped at 18:30 by Qingxin's decision (16-L):
  mp03 after r12, mp15 after r11. See `notes/REPORT_s15.md`.
- **Section 16 (16-R reward, d_in = L − 1 mm, 24 rounds):** Cont s0 and s1 running since 18:52 in `runs_piper_s16`.
  s2 starts when the first slot frees. See `notes/REPORT_s16.md`.
- **Section 18 (Section 13 peak output on the 16-R reward):** Cont s0 running since 19:14 in `runs_piper_s18`.
  Offline stop check: recall 0.77 / precision 0.79 (Section 13: 0.79 / 0.78). See `notes/REPORT_s18.md`.
- **Coordinator:** tmux `qingxin-slots` runs `dreamin/scripts/piper_slots_s16_s18.sh` (three 10-worker slots, then the
  dev sweeps and final evals). Logs: `runs_piper_s16/logs/`, `runs_piper_s18/logs/`.
- **Section 17 (sim arm dead zone + fitted delay):** pipeline running since 21:04 Toronto, tmux `qingxin-s17` (17-L + 17-P + 17-R, DECISIONS 56-57, `notes/REPORT_s17.md`).
- 2026-12-15 ~20:30 Section 17 PREPARE done (DECISIONS 53, `notes/REPORT_s17_prepare.md`): the fit passes 37/58 rows vs the
  current sim's 32/58. Ramps and reversals fail in both. Open question for Qingxin: drop the stick-slip reading? Nothing
  launched for Section 17.
- 2026-12-15 21:04 Toronto: Section 17 relaunched after 17-P and 17-Q.
  - The 20:46 run was stopped in pool collection.
  - Per-joint dead-zone refit: s = [0.3, 0.6, 0.8, 0.8, 0.8, 0.8], delay U[10, 30] ms; acceptance 40/58 (first fit 37, current 32).
  - Measured sensor noise.
  - Goal-estimate lateral error N(0, 1.5 mm) per axis, capped at 5 mm; the old 5 mm `test` suite runs as a secondary line.
  - Default-off switches are bit-identical; 56 tests pass. Commit efa50da.
  - Pipeline now collecting the pool. s16 s0 and s19 are still running.
- 2026-12-15 21:08 Toronto: 17-Q withdrawn (17-R).
  - Pipeline relaunched with the dead-zone sim only; the goal error is the 5 mm disc again.
  - The 21:04 run wrote no pool file.
  - The Gaussian law is kept behind a default-off switch, for one secondary final-evaluation line labelled
    calibration-chain lower bound.
- 2026-12-15 21:23 Toronto (17-S): Section 17 seeds go to 40 rounds.
  - s0 restarted at 40 rounds (tmux `qingxin-s17s0`).
  - s1 queued in `qingxin-s17s1`. It starts when Section 16 s0 or Section 19 finishes its final evaluation
    (32-thread cap).
  - Dev selection over all rounds, then final evaluation for both seeds.
- 2026-12-15 21:40 Toronto: Section 16 s0 final evaluation done on the old sim (reference only).
  - r23: test 55.6 %, test_inj 45.6 %, unseen_f 37.5 %, unseen_g 44.6 %.
  - Section 17 runs (all PIPER_SIM17=1, seed 0, 40 rounds): baseline (since 21:23); A stopmargin_s0 and
    B forcepen_s0 (since 21:40, 5 workers each).
  - Seed 1 postponed.
  - Reporting at three budgets (17-U); measured-parameter sim only from now on (17-V).
  - Section 19 is still training on the old sim.
- 2026-12-15 22:21 Toronto check.
  - S17 baseline at r7: 55 % success, 39 % force stops.
  - A stopmargin at r2: 42 % success, 0 % force stops, 58 % time-outs.
  - B forcepen at r3: 45 % success, 33 % force stops.
  - S19 at r18: 62 % success (old sim).
  - S16 s0 complete.
  - Round tables in REPORT_s16/s17/s19.
- 2026-12-15 23:05 Toronto (17-W).
  - stopmargin_s1 queued in tmux qingxin-s17A1; it starts when the Section 19 final evaluation is written.
  - The trainer now logs, for time-out episodes, the final true lateral offset and the axial force over the last
    100 steps (logging only).
  - REPORT_s17 round table has margin / torque-stop / time-out columns.
  - Section 19 training is done (r23); its dev sweep started 22:54.
- 2026-12-15 23:21 Toronto check.
  - Section 19 is done (old sim, the last old-sim line): r19, test 69.4 %, test_inj 58.3 %, unseen_f 70.8 %,
    unseen_g 59.4 %.
  - stopmargin_s1 started 23:18.
  - S17 baseline at r17: 65 % success, 32 % force stops.
  - A s0 at r10: 78 % success, 1 % force stops.
  - B s0 at r12: 73 % success, 26 % force stops.
- 2026-12-15 23:30 Toronto (17-X).
  - B forcepen_s0 stopped after r13; negative result in REPORT_s17 §6, logs kept.
  - A seeds 1 and 2 are running: s1 since 23:18 with 10 workers, s2 since 23:30 with 6 workers.
  - The baseline is the control, 10 workers; A s0 has 5.
  - Total 31 workers.
- 2026-12-16 00:21 Toronto check.
  - S17 baseline r25: 92 % success, 7 % force stops (it caught up from r19 on).
  - A s0 r18: 83 % success, 1 % force stops.
  - A s1 r6: 67 %, 0 % force stops.
  - A s2 r4: 65 %, 1 % force stops.
  - At about 190k real steps the baseline and A s0 are level (89 vs 85 %).
  - A's time-outs end 4–6 mm off the hole, pressing at about 8 N.
  - S16 / S19 done (old-sim reference).

## 2026-12-16 00:40 — 17-Z / 17-AA overnight plan (Qingxin offline until morning)
- 2026-12-16 01:00 Toronto.
  - Four 40-round S17 runs still training (measured sim): baseline r30, A s0 r22, A s1 r10, A s2 r8.
    Each chain does its own dev sweep, 3-budget selection and final evaluation when training ends.
  - Warm-started online PPO baseline (17-Z criterion 3) built (`dreamin/scripts/ppo_warm.py`, chain
    `s17_ppo_chain.sh`), smoke passed (~35-50 sim steps/s per worker). Queued in tmux (32-thread cap):
    ppo_warm_s0 (10 workers) after the baseline's eval chain, s1 (5) after A s0's chain, s2 (10) after ppo_warm_s0.
  - Frozen-WM test code (17-Y b) written; smoke running; lowest priority (17-AA).
  - Morning table at the top of `notes/REPORT_s17.md` (regenerated by `s17_morning.py --write`).
- 2026-12-16 01:22 Toronto check.
  - S17 baseline r33: 86 % success, 14 % force stops; A s0 r25: 97 %, 0 % force stops, 3 % time-outs;
    A s1 r13: 94 %, 2 %; A s2 r11: 90 %, 0 %, 10 % time-outs (online episodes, train grasps).
  - Diagnostic (not a selection): A s0 ckpt_r22 on unseen_f 86.1 % success, 1.4 % force stops, 12.5 % time-outs;
    unseen_g running.
  - PPO baseline review fixes committed (8b492e2); waiters armed. S16 / S19 final (unchanged).
  - REPORT_s17 §4 round tables and the morning table refreshed.
- 2026-12-16 01:22 Toronto: diagnostic A s0 ckpt_r22 (not dev-selected) on unseen_g 91.7 % success, 0.4 % force
  stops, 8.0 % time-outs; unseen_f 86.1 / 1.4 / 12.5. Bars 1 and 2 hold on both unseen suites for this checkpoint
  (test not evaluated). Remaining failure = time-outs (never entered), mostly at 3-5 mm goal error, ending 6-7 mm off
  the hole after 100-170 mm of sliding. Breakdown: results_piper_s17/diag/A_s0_r22_breakdown.md. No overnight
  change (17-AB) is started while the selected checkpoints may already pass; decided after the finals.
- 2026-12-16 01:53 Toronto check.
  - Baseline r37 (88 % success, 11 % force stops); A s0 r29 (85 %, 10 %); A s1 r17 (92 %, 3 %); A s2 r15 (95 %, 0 %).
  - A s0: the stop margin fell to 0-0.8 N from r26 on (the WM's force error at the few sim stop steps came out
    <= 0, clipped to 0), and force stops came back (12.5 %, 10.4 % at r28-r29). Mechanism property, not a bug;
    the run is a reference and is not touched. Dev selection over all rounds decides.
  - RecurrentPPO measured: ~213 s per 131k-step update; the equal frozen-WM budget is not reachable (DECISIONS 65).
- 2026-12-16 02:23 Toronto check.
  - Baseline training done 02:01 (40 rounds, r39: 85 % success, 14 % force stops online). The old launcher stopped at
    its dev_select as intended (empty marker file); the baseline eval chain (tmux qingxin-s17base, 10 workers)
    started the dev sweep over 40 rounds at 02:02, then 3-budget selection, final eval, calibchain line.
  - A s0 r34 (99 %, 1 % force stops; margin 0.06-1.3 N at r30-r34, next 2.7 N; force stops 10 % -> 1 %); A s1 r22 (97 %, 0 %); A s2 r20 (99 %, 0 %).
  - ppo_warm_s0 starts when the baseline chain writes "done" (~03:00).
- 2026-12-16 02:53 Toronto check.
  - Baseline eval chain done 02:44: headline r24 (190,167 real steps): test 89.4 %, unseen_f 86.1 %, unseen_g
    88.8 %, test_inj 76.1 %; force stops 8.9 / 12.5 / 7.6 % -> bar 1 FAIL, bar 2 PASS (REPORT_s17 §5.1).
  - ppo_warm_s0 started 02:45 (10 workers): 58,925 real steps after 3 updates, 1-3 % success so far.
  - A s0 training done 02:51 (r39: 100 % online); its dev sweep runs (5 workers). A s1 r28, A s2 r25.
- 2026-12-16 03:23 Toronto check.
  - ppo_warm_s0 chunk 1 done 03:12 (427,460 real steps, 20 updates; online success 15 %, 1-6 % force stops, ~80 %
    time-outs); dev sweep of its checkpoints <= 414,720 running, then final eval at 414,720.
  - A s0 dev sweep running (since 02:51, 5 workers). A s1 r35 (98 %), A s2 r32 (99 %): both end training ~04:00.
- 2026-12-16 03:53 Toronto check.
  - All four 40-round runs finished training (A s1 03:36, A s2 03:49); dev sweeps running for A s0 (since 02:51,
    5 workers), A s1 (10), A s2 (6).
  - ppo_warm_s0 at <= 414,720 real steps (dev-selected r0019, 406,651 steps): test 13.3 %, unseen_f 15.3 %, unseen_g
    9.8 %, test_inj 11.7 %; force stops 0-0.7 %, time-outs 85-90 %. Ours (baseline) at 190,167 steps: 89.4 % test.
    Chunk 2 training (to 829,440) running.
- 2026-12-16 04:23 Toronto check.
  - A s0 / s1 / s2 dev sweeps in their second suite (dev_inj); all eval processes busy (CPU matches workers).
    A s0 is slowest (5 workers, dev suite took 38 min).
  - ppo_warm_s0 chunk 2 done 04:09 (836,906 real steps; online success 29 %); dev sweep of chunk 2 running.
  - Orphan-looking multiprocessing processes on the host belong to Ramy (openpi, VLLM); not ours, untouched.
- 2026-12-16 04:55 Toronto check.
  - A s0 final (r34, 378,018 steps): test 100 %, unseen_f 93.1 %, unseen_g 97.5 %; force stops 0 / 1.4 / 0.4 % ->
    bars 1 and 2 PASS. A s1 final (r31, 325,557 steps): 99.4 / 93.1 / 96.4 %; force stops 0 / 0 / 0.7 % -> PASS.
  - A s2 dev sweep running. ppo_warm_s0 chunk 3 (1.19M steps); ppo_warm_s1 started 04:45 (5 workers, A s0's slot);
    ppo_warm_s2 started 04:52 (10 workers, A s1's freed slot; DECISIONS 66).
  - No overnight change (17-AB) needed: "Changes made overnight: none" written under the morning table.
- 2026-12-16 05:25 Toronto check.
  - A s2 final (r23, 230,107 steps): test 99.4 %, unseen_f 90.3 %, unseen_g 90.6 %; force stops 0 / 0 / 0.4 % ->
    bars 1 and 2 PASS. All three A seeds pass.
  - PPO: s0 1.31M steps (dev pooled macro 0.196 vs ours 0.919, continues), s1 337k, s2 chunk 1 done (dev sweep).
  - Frozen-WM test (priority iv) on A s2's freed slot: P1 smoke (2 rounds, A s0 final WM, fixed margin 2.12 N) running.
- 2026-12-16 05:30 Toronto: frozen-WM test P1 launched (4 runs: A s0 / baseline final WM x seeds 1, 2; 40 rounds;
  ~140 s per round alone, slower with 4 sharing GPU 0); eval of each after training. 29 / 32 threads.
- 2026-12-16 05:53 Toronto check.
  - PPO: s0 1.67M steps (dev 0.196 vs ours 0.919); s1 chunk 1 done (dev sweep); s2 at <= 414,720 (r0015, 316,114
    steps): test 6.7 %, unseen_f 5.6 %, unseen_g 11.2 %.
  - Frozen-WM P1: 4 runs at round 2, ~404 s per round with four sharing GPU 0 -> done ~10:00; skeleton
    notes/REPORT_s17_frozenwm.md.
- 2026-12-16 06:24 Toronto check.
  - Correction: the baseline's 40 rounds = 279,305 real steps (REPORT_s17 §5.1 said 190,167, which is its selected
    r24); fixed.
  - PPO: s0 in its last chunk (1.92M steps; best dev 0.358 vs ours 0.919); s1 final at 414,720 running; s2 838k.
  - Bar-3 script `s17_bar3.py` (dev macro vs real steps; table at 100k / 200k / 414,720; step ratio): PPO has not
    reached any of our dev levels so far (ratio lower bounds 4.4-8.7x from seed 0 at 1.65M steps).
  - Frozen-WM P1: 4 runs at round 6 (imagined success 97-99 %).
- 2026-12-16 06:53 Toronto check.
  - ppo_warm_s0 reached 2,073,600 steps: best dev 0.521 (r0106, 2.06M) vs ours 0.840-0.919 at 190-378k -> PPO
    steps / ours > 5.5-10.8x (lower bounds; not reached). Its final evaluation (end) running.
  - ppo_warm_s1 at 414,720 (r0017): test 16.7 %, unseen_f 19.4 %, unseen_g 10.1 %; chunk 2 running. s2 1.02M.
  - Frozen-WM P1: round 11 of 40.
- 2026-12-16 07:23 Toronto check.
  - ppo_warm_s0 done 07:00: end (r0106, 2,030,390 steps) test 60.0 %, unseen_f 59.7 %, unseen_g 64.9 %.
  - ppo_warm_s1 849k steps (dev chunk 2), s2 1.26M (dev chunk 3).
  - Frozen-WM P1 round 15 of 40 (~7.5 min per round now) -> ~10:30-11:00. P2 / P3 not started (DECISIONS 68).
- 2026-12-16 07:53 Toronto: morning table final for the 08:00 deadline (top of notes/REPORT_s17.md).
  - Bars 1 and 2 PASS for all three variant-A seeds; baseline passes bar 2 only.
  - Bar 3: PPO seed 0 (full 2,073,600 steps) best dev 0.521 vs ours 0.84-0.92 at 190-378k steps -> ratio > 5.5-10.8x;
    PPO s1 (850k) and s2 (1.66M) still running, rows marked running.
  - No overnight change (17-AB) made. Frozen-WM P1 at round 20 of 40.
- 2026-12-16 08:23 Toronto check: PPO s1 1.07M steps (best dev 0.181), s2 1.79M (0.294; last chunk); frozen-WM P1
  round 24 of 40. Nothing broken. Bar-3 table refreshed.
- 2026-12-16 08:53 Toronto check: PPO s2 reached 2,073,600 steps (last dev sweep + end eval running); PPO s1 1.26M
  (dev chunk 3); frozen-WM P1 round 29 of 40 (~10:15 done). Nothing broken.
- 2026-12-16 09:23 Toronto check: PPO s2 done 09:09 (end r0105, 2.07M steps: test 50.6 %, unseen_f 50.0 %, unseen_g
  48.5 %; best dev 0.454 < ours). PPO s1 1.26M (dev chunk 3). Frozen-WM P1 round 33 of 40.
- 2026-12-16 09:53 Toronto check: PPO s1 1.54M steps (chunk 4; best dev 0.215); frozen-WM P1 rounds 37-38 of 40,
  then imagined + four-suite evaluation (1 worker each, ~45 min) -> results ~11:00. Nothing broken.
