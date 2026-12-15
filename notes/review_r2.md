# Review r2 (independent re-review of fix commit 6a1665a)

Reviewer r2, 2026-12-14 (Toronto). Code at HEAD 6a1665a. Read-only. Checks I ran (8 GB / nice 19 scope, each under 1 min, scratch dir
`/mnt/storage3/qingxin/tmp/claude-1000/s/416167843052/scratchpad/r2/`):
- `build_piper_plan` at the new HEAD compared with the pre-fix version (4f68bc2) for dev / test / unseen_f / unseen_g: JSON-identical
  (90 / 180 / 72 / 276 episodes). dev_inj / test_inj vs their base suite: 0 shared ep_seed, 0 shared hole offset, 0 shared eps,
  0 shared spec seeds; all 4 ports present; ep_ids unique (`plan_cmp.py`).
- `torch.save` / `torch.load(weights_only=True)` round trip of the new resume keys: `terminal_bonus` (str), `retreat_penalty` (float),
  `rule_consts` (dict of float, STRICT_HOLD_STEPS stored as 10.0) all compare equal to the values the resume check builds (`r17.py`).
- A fake 45-controller dev_sweep JSON built with the exact names of `piper_pipeline.sh:80-93`, run through `v2_select_dev.py` and
  the pipeline's own `selected_dev.json` parser: 7 variants (straight_push, cont_mse_s0/1/2, cat_ar_s0/1/2); `cat_ar_s0` pools
  mp03 and mp15; the parser prints `--ctrl <var>=<ckpt path>` pairs that `piper_eval.py:535-537` accepts (`fake.py`).
- bash 5.2.21: the `wait -n` / `jobs -rp` / final `wait $pid` pattern of `piper_pipeline.sh:68-74` keeps <= PAR jobs running and still
  reports the exit status of jobs that `wait -n` had already reaped (no false FAIL, real failures caught) (`w.sh`, `w2.sh`).
- `bash -n piper_pipeline.sh` OK; `pytest dreamin/tests` 26 passed (incl. the two new R1 tests).

## Class (a) fixes: verdict

| id | verdict |
|---|---|
| R1 | OK. `piper_episode.py:79-81` sets fail_force first, success excludes it; `done` (:95) unchanged. Every consumer (`piper_eval.py:324-339`, `train_cam_dyna.py:975`, `:991`, collector `:400-405`) now sees mutually exclusive flags. Imagination `train_cam_dyna.py:594` `succ_t = succ_t & ~fail_t` precedes the bonus (:597), `done_t` (:599) and `succ_any` (:612); `fail_any` (:613) still correct. Tests cover both paths. |
| R2 | OK (text only, both places). |
| R4 | OK. Default now `REPO_ROOT / data/...` = collector's default path. (See R2-1: the shared path makes a smoke pool land on the production path.) |
| R8 | OK (`cell.py:3-4`, `:48`). |
| R15 | OK. Matches v2 `v2_eval_cadfree.py:757-760` (ep_seed / cam_seed from `[seed, code, i, 1/2]`), hole redrawn from the new ep_seed as v2's `robot.reset(ep_seed)`, base suites byte-identical, grasp groups kept. Only a stale metadata string left (R2-3). |
| R16 | OK. Jobs and candidate sets equal `v2_run_stage1.sh:66-81` (s0: odd 3..17; `cat_ar_s0@mp03_rNN` / `@mp15_rNN`) and `v2_run_stage2.sh:158-163` (s1/s2: 7, 11, 13, 15, 17). `_round_num("mp15_r05")` = 5; exact ties resolve to mp03 by tag order, as v2. |
| R17 | OK. Stored on every `train_state.pt` (:2341-2343) and checked on resume (:1740-1743); types consistent after load (checked). A fresh run never enters the check (`train_state.pt` absent -> no `--resume` in the launcher, and `state_path.is_file()` guard). A pre-fix `train_state.pt` would now be refused, but no `runs_piper/` exists yet. |
| R22 | OK for the two places named by the referee; other stale "19D / cond(6)" docstrings remain (R2-4). |
| R34 | OK (`per_step.py:13`, `:56`; gate_report table (d) has the U[0,40] rows, and the :45 sentence is fixed with the diagonal / vertical table). |
| R42 | OK. No other consumer of the old keys (grep over `dreamin/`, `piper_sim/`). |

## Findings

| id | severity | file:line (quote) | problem | failure scenario | minimal fix |
|---|---|---|---|---|---|
| R2-1 | major | `piper_pipeline.sh:48` `run_step collect "${STATES%.npz}_meta.json"` with `is_done` (:28-31) checking only `complete is True`; `piper_collect_offline.py:669` `"complete": True,` is written for every run, including smoke runs (`smoke_limit_grasps`, small `--trajs-per-grasp`) | The collect step's done-check accepts any finished pool, whatever its size. Since R4 the collector default `--out` (`data/piper_train_states.npz` against REPO_ROOT) is exactly the pipeline's `$STATES`. | The next step (HANDOFF 8.4 smoke, "a few collector episodes") run with the default `--out` and e.g. `--trajs-per-grasp 2` leaves a complete meta at `$STATES`. The launch then skips collection and trains all 7 runs on a 7,680-row pool without any error (rule 0.10, silent shrink). With `--limit-grasps < 32` the trainer fails later (`train_cam_dyna.py:1565` "missing"), which costs a launch cycle. | In `piper_pipeline.sh` use a collect-specific done-check: `complete is True and total_rows == 153600 and smoke_limit_grasps == 0 and trajs_per_grasp == 40 and steps_per_traj == 120 and seed == 20261214` (all are already in the meta). Optionally write smoke pools to another path. |
| R2-2 | major | `train_cam_dyna.py:817-829` (`ppo_update` returns `pi_loss, v_loss, kl, ent, clip_frac, std_mean, kl_stop, actor_updated`); grep for "explained" / variance in the file: none | HANDOFF 8.1-2 makes "report the critic's explained variance in the smoke run; ask if clearly poor" the gate for keeping the time-dependent terminal bonus. The trainer computes `ret` and `val_old` (:744) but never logs explained variance, and `metrics.jsonl` has no field from which it can be rebuilt. | The smoke run cannot report the number Qingxin asked for, so the 8.1-2 gate cannot be checked before the launch (or someone adds it ad hoc after the smoke run and has to repeat the smoke run). | In the `torch.no_grad()` block after :744: `m = alive > 0.5; ev = 1 - torch.var(ret[m] - val_old[m]) / torch.var(ret[m]).clamp(min=1e-8)`; return `"v_ev": round(float(ev), 4)` and log it in the per-iteration `up_info` / round print next to `img_fail_force`. |
| R2-3 | minor | `piper_eval.py:545` `"inject_semantics": "added_to_eps_lateral_same_episodes",` | Stale after R15: the inj episodes are now independent scenes. | Anyone reading `dev_sweep.json` / `final_eval.json` metadata gets the old (wrong) description of the protocol. | `"inject_semantics": "added_to_eps_lateral_independent_scenes_v2"`. |
| R2-4 | minor | `cat_wm.py:1` "Unified Pure-Markov 19D ...", `:4`, `:412` "`[x(6), face_rel(1), u_now(6), cond(6)]`"; `cont_wm.py:1`, `:4` "IDENTICAL 19D ... cond(6)" | R22 fixed only `train_cam_dyna.py:4-7` and `cat_wm.py:800`; the WM module docstrings still describe the v2 19-D input with cond. Cosmetic (the code is 13-D, `CAT_WM_BASE_DIM = 13`, comment at `cat_wm.py:52-54` is right). | Misleads a reader of the change report / code about the WM input. | Replace "19D" with "13D" and drop "cond(6)" in those docstrings (or say "extra_dim slot, 0 in training"). |
| R2-5 | note | `train_cam_dyna.py:121-124` `_RULE_CONSTS = {... "F_HAT_ALIGN_TOL_MM", ..., "F_RETREAT_N"}` | The resume guard covers the named module constants only; literals inside `contact_rules.py` (retreat clear `z_touch - 1.5` at :76, the 2 mm "entered" advance) are not covered. | Only matters if someone edits those literals mid-run; no current risk. | Optional: make them named constants and add them to `_RULE_CONSTS`. |
| R2-6 | note | `piper_pipeline.sh:5-7` (scope only in a comment); `:21-23` `TRAIN_WORKERS=4`, `PAR=3`, `EVAL_WORKERS=14` | Caps: 3 x (1 + 4) = 15 training processes, collector 14 + 1, eval 14 + 1, all with 1 BLAS thread: within <= 16 CPU; GPU 0 only (`CUDA_VISIBLE_DEVICES=0`); job starts >= 60 s apart (:71). But (a) the script does not check that it runs inside the 48 G / CPUQuota scope, (b) each step's process pool starts its 4-14 workers at once (same as v2), (c) GPU-0 memory of 3 concurrent trainings is not yet measured against the 60 GB limit. | Launching it without the `systemd-run` wrapper silently removes the RAM cap; (c) unknown until measured. | Optional guard at the top: `grep -q '\.scope$' /proc/self/cgroup \|\| { echo "run inside systemd-run --scope"; exit 1; }`. Measure peak GPU-0 memory per training in the smoke run (x3 must stay <= 60 GB minus nothing else of ours). |
| R2-7 | note | `piper_eval.py:550-551, 610` (`.partial.json` is written per suite but never read back) | The dev sweep (45 controllers x 180 episodes) and the final eval restart from zero after a crash. | Cost only (hours), results unaffected. | None needed; optionally reuse finished suites from the partial file. |

## Class (b) / (c) consistency

- 8.1-1 (critic keeps fr): code unchanged (`PRIV_DIM = 25`), STATUS:71 and CHANGES:45 state it honestly. Not contradicted.
- 8.1-2 (bonus "remaining"): launcher passes `--terminal-bonus remaining` (:60), resume guard stores it. Reporting part not
  implemented: R2-2.
- 8.1-3 (no force-stop penalty; smoke gate on force-stop rates): no penalty term in the code; the three rates are logged
  (imagination `img_fail_force` :2146, sim online `fail_force_rate` :1261, eval `force_fail_rate` `piper_eval.py:485`). Not contradicted.
- 8.1-4 (delay U[0,40]): `cell.py:61` `DELAY_RANGE = (0.0, 0.040)`; default `delay_s` 0.020 inside the range; gate_report documents
  the 15-55 ms axis lag. Not contradicted.
- Class (c) items R5-R45: spot-checked the ones touching changed code (R6 rounds 18 via launcher, R9 flag spelling, R18 ACT_SCALE assert,
  R20 strict := success, R41 offline last row): none is contradicted by 6a1665a.

## Counts

blocker 0, major 2 (R2-1, R2-2), minor 2, note 3.
