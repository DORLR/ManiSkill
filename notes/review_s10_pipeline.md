# Review S10 — pipeline / collector / eval / force metrics (HEAD fe8fb39, 2026-12-15)

Scope: dreamin/scripts/piper_pipeline.sh, piper_collect_offline.py, piper_eval.py, piper_wm_force_check.py,
dreamin/blindins/force_metrics.py, against HANDOFF Sections 0, 5, 10, 11, INTERFACES_step3 "SECTION 10 CONTRACT",
DECISIONS_auto #18. No code edited; nothing committed; the pipeline was not run.

**Verdict: CLEAN (0 blocker, 0 major).** Only minor and nit items remain.

## What was checked (and how)

| Check | Result |
|---|---|
| Flags passed by the pipeline vs `--help` of every called script (collector, train_cam_dyna, piper_eval, v2_select_dev) | all flags exist, no removed flag used (`--trajs-per-grasp --steps-per-traj --jitter-blocks --workers --seed`; `--states --mode --seed --rounds --online-eps-per-round --wm-members --out --workers --resume --min-p`; `--suites --seed --workers --out --ctrl --allow-test`; `--dev-json --out`) |
| `pool_done` keys vs collector meta | ran the `pool_done` assertion on a real collector meta (smoke run, sizes patched to full): accepted; on the unpatched smoke meta: rejected. Every key it reads (`complete, total_rows, smoke_limit_grasps, rules, force_stop, contact, trajs_per_grasp, steps_per_traj, n_train_grasps, seed`) is written by the collector, `rule_counts` / `r2_fires_per_traj` are not |
| Collector paths | `--out $DATA/piper_train_states.npz` -> meta `piper_train_states_meta.json` = `${STATES%.npz}_meta.json`; npz and meta written atomically, meta last |
| Resume / idempotence | collect: done = meta complete (pre-check refuses a smoke / rule-era meta). train: done = `ckpt_r17.pt` (written before `train_state.pt`); `--resume` only when `train_state.pt` exists; trainer refuses resume on protocol / mode / seed / horizon / min_p / `limit_consts` (TRANS_STEP_MAX_MM, F_STOP_N, w_f) mismatch. dev_sweep / dev_select / final_eval: done = json `complete: true`. flock prevents two instances. `runs_piper/` and `data/` do not exist yet -> no stale done-files today |
| Bash job control | tested in bash 5.2.21: the `jobs -rp` throttle holds PAR, `wait -n` + later `wait $pid` does not give a false failure, a failing job sets FAIL=1; `bash -n` passes |
| Dev selection | piper_eval plan sizes: dev 90 / dev_inj 90 (v2_select_dev requires 90, 4 ports), test 180, test_inj 180, unseen_f 72, unseen_g 276. Controller names `<variant>@<tag>`; final `--ctrl var=spec` from `selected_dev.json` |
| Eval smoke | `piper_eval.py --suites dev dev_inj --ctrl straight_push@fixed=straight_push --limit 8`: runs, writes complete json; straight push = 100 % axial force stop (expected without rules) |
| Eval success / force-stop logic | success = `PiperEpisode.success` (strict true pose at end of step and not force stop); force stop = sim `stop` (any tick |F_ax| or |F_lat| > 14.7 N); ax/lat split uses the same tick maxima as the sim's stop, so every stop is labelled; timeout = neither; loop bounded by `--steps` (240) |
| force_metrics math | hand cases: stop_agreement exact / ±tol, dilation does not cross padding (valid mask) or rows; contact_rmse (rmse 1.5811, bias 0.5 on [0,2,3] vs [1,1,5]); sliding_mm counts only pairs with both poses in contact; merges sum counts. Alignment in collector / eval: poses x_0..x_T with |F| = [0, f_mag_next...] -> pose k+1 pairs with f_mag_next[k] (correct) |
| WM force check alignment | history = `padded_wm_history` (same as imagination), cond width 0 as in the trainer, prediction for row t = |F| at end of step t = `f_mag_next[t]`; sim stop on the last row of `fail_force` trajectories |
| Collector without rules | small run (4 grasps x 8 trajs, 3,840 rows, 24 s): 0 force stops, 0 reset failures, max |F| 9.5 N, max tick force 10.2 N, contact rows 11 %, 4 successes (hole_entry), rows exact. Instrumented 40 trajectories (all modes): 2-6 touches per contact trajectory, longest single phase 42 steps (approach), free_air 0 contacts, no runaway force, all trajectories end (step limit, success or stop). No unbounded recursion in `Script.action` (each re-entry moves to a phase that does not recurse back) |
| Unit tests | `pytest tests -k "force or collect or eval or metric"`: 18 passed |
| Resources (Section 0) | pipeline exports OMP/MKL/OPENBLAS/NUMEXPR=1, CUDA_VISIBLE_DEVICES=0; header documents one scope MemoryMax=48G, MemorySwapMax=0, CPUQuota=1600 %, nice 19. Process counts: collect 1+14, training 3 x (1+4) = 15, eval 1+14 -> ≤ 16 threads at OMP=1. Eval loads checkpoints on CPU. Disk: 75 GB free on /mnt/storage3; expected output ~4-5 GB (19 WM bundles x 7 runs of a 5 x 512 x 4 ensemble + actor ckpts + pool ~15 MB) |

## Findings

### Minor

1. **piper_pipeline.sh:45 — a retried step overwrites its own log.** `"$@" > "$LOGS/$name.log"` truncates, so after a
   crash + pipeline restart (Section 11.4: "restart the affected run") the traceback of the failed attempt is lost
   (status tsv keeps only `FAIL(rc)`). Failure: morning report cannot show the root cause of a crashed training run.
   Fix suggestion: `>>` or rotate (`$name.log.1`) before starting.
2. **piper_pipeline.sh:66-71 — no protection against stale checkpoints in `runs_piper/<name>/`.** Done = mere
   existence of `ckpt_r17.pt`; a smoke or debug run written to the same `runs_piper/<name>` dir (e.g. by a
   `--rounds 18` test) would make the full run SKIP, and dev sweep would evaluate it. Today `runs_piper/` does not
   exist, so this is only a hazard for whoever runs smoke tests before launch: keep smoke outputs out of `runs_piper/`.
3. **piper_pipeline.sh:85 — one failed training run stops the whole pipeline after the remaining runs finish**, with
   no retry. Acceptable under Section 11.4 (fix + restart by the agent; restart resumes from `train_state.pt`), but the
   watcher must check `pipeline_status.tsv` for `FAIL`, not only the pipeline pid.

### Nit

4. piper_pipeline.sh:59-60 / piper_eval.py:471 / piper_collect_offline.py:533 — 14 worker processes start at once
   (Section 0 asks for processes ~1 min apart). Same as earlier accepted runs; memory is far below the cap.
5. piper_pipeline.sh — no `df` check before writing (Section 0.5); estimated ~5 GB against 75 GB free, so fine tonight.
6. piper_wm_force_check.py:89 — `--min-p` default 0.15 while the main Cat runs use 0.03. No effect on the force output
   (Cat = member mean for any min_p, Cont = TS1 for any min_p < 1), only on the json label.
7. force_metrics.stop_agreement — every predicted step with |F| > 14.7 N counts in `n_pred` (no reduction to the first
   crossing), so a WM that predicts > 14.7 N for several consecutive steps before a true stop gets precision < 1 even
   though imagination would stop at the first. Report-only metric; document in the morning report when quoting it.
8. piper_collect_offline.py:173-174, 262 — when k_ep x u_cap is below the touch's press target (e.g. k 3 N/mm,
   u_cap 1.25 mm -> ~3.8 N < 8 N target) the press never reaches the target and the approach presses statically until
   the trajectory ends. Bounded (observed ≤ 42 steps in one phase), no force risk; just less diverse contact rows.
9. piper_eval.py:252 / collector:386 — sliding is measured on the encoder pose x (what the robot reports), not the true
   plug pose; under contact the hidden compliance makes these differ. Matches the contract text ("lateral travel of
   x"); mention when reporting.
