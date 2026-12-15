# Review S9 round 2: re-check of the fixes in cc9f52e (and 5e45c9e)

Diff reviewed: `git diff 2cb3202 HEAD -- dreamin piper_sim`. Spec: HANDOFF Sections 9, 9.7 and 9.8.

## Verdict

No blockers and no majors. 1 minor, 2 nits. All six fixes are correct and complete.

## Findings

| id | severity | file:line | problem | fix |
|----|----------|-----------|---------|-----|
| R2-1 | minor | dreamin/blindins/cat_wm.py:927-937 (`seg_ok` over rows t0-3..t0) vs dreamin/scripts/train_cam_dyna.py:771 (`ws[t0-3:t0+2]`) | The offline extractor used to require the workspace mask on row t0+1 (the 5-row span). It now checks rows t0-3..t0 only, so offline transitions whose x_next leaves the workspace box are kept. The online worker still requires `ws` on x[t0+1]. The two sources therefore filter differently. Affected rows are rare: fell-off-table or lateral > 16 mm. | Pass `mask & workspace_mask_np(x + dx, pin, ...)` to the offline callers. Alternatively, drop the `t0+1` term online. Either way, offline and online then apply the same rule. |
| R2-2 | nit | piper_sim/insertion.py:266-270 | The last reading no longer makes an extra `bota()` draw, so the cell RNG stream has changed. Pools collected before cc9f52e have a different `f_ax_next`. This includes the scratch s9_pool, made 2026-12-14 23:28. No production pool exists under `data/`. | Re-collect any pool meant for final runs with HEAD. |
| R2-3 | nit | piper_sim/layout.py:57, piper_sim/validation/{replay.py:13, trace_load.py:6, metrics.py:7, per_step.py:13} | pyflakes reports 5 warnings: unused locals and imports. All of them predate the change and are in files cc9f52e did not touch. | Optional cleanup. |

## Checks per item

1. **Offline terminal transitions: OK.**
   - `extract_1step_transitions(x, xc, dx, ...)` takes `dx[t0]` from the stored npz column. In the collector (piper_collect_offline.py:362) that column is `x_next - x`.
   - It requires rows t0-3..t0 to be consecutive. `bad_cs[t0] - bad_cs[t0-3] == 0` covers `step_ok[t0-3..t0-1]`, which includes `mask[t0]`.
   - All 4 callers in train_cam_dyna, plus the callers in cat_wm gate0, piper_wm_cmdhist_check and test_wm_force, were updated. No other callers exist.
   - On s9_pool: `max|x[t+1]-x[t]-dx[t]| = 3.5e-6`. The extracted count equals `sum(len-3)` = 29853, which includes the 286 last rows. Masking one middle row drops exactly 4 windows.
   - `f` is `f_true_ax_next[t0]`, the same row as dx.
   - The online worker uses `range(3, T_ep)` with `x_traj[t0+1]`, so it also keeps the terminal step. The only difference is the mask, see R2-1.
2. **insertion.py: OK.** `f_ax` and `f_lat` now come from `f_last`, the last of the 5 tick readings. That is the same noisy sample that went into `fmax_ax` / `fmax_lat` and therefore into the stop test.
3. **Imagination terminal reward: OK.**
   - On a force stop: `r_t = reward - bonus * strict_t`, then `* 1/(1-gamma)` on `done`.
   - Success is unchanged, because `fail_t` is False there.
   - Truncation bootstrap is unchanged.
   - Non-terminal steps are unaffected, because `fail_t` implies `done_t` for alive envs. Frozen envs are masked by `alive`.
   - test_trainer_piper `test_force_stop_terminates_as_failure` asserts `(r_v2 - bonus)/(1-gamma)`, and `_expected_rew` applies the same rule.
4. **padded_wm_history: OK.** It is used by `wm_force_rule_check` and `piper_wm_force_check.history_all_rows`. I matched it step by step against imagination, where `hist_x = hist_xc = x0`, `cmd_0 = x0`, and the histories shift with `xn` / `cmd_new`:
   - t=0: hx = 4 x x0, hxc = 3 x x0
   - t=1: hx = [x0, x0, x0, x1], hxc = [x0, x0, xc0]
   - t >= 3: the true window

   I also ran `piper_wm_force_check` end to end on s9_pool with the new wm_r0.pt. Exit 0, PASS.
5. **strict_true_vs_enc: OK.** It uses `core.strict_pose(x_next, pin)`, the same function and the same arguments as imagination's `strict_pose(xn_new, pin)`. Success still comes from the true pose. The counts flow into the piper_eval summary and the online round log.
6. **Dead-code removal: OK.**
   - grep for every removed name across `dreamin/`, `piper_sim/` and the pipeline `.sh` finds only a comment ("masks real steps"). No stale CLI flags remain in `piper_pipeline.sh`.
   - The new `--critic-warmup-rounds` default of 0 is the same as the old `-1` (auto) when no init policy is loaded.
   - `explore_random=True` and `set_stats` are unchanged for the default path.
   - pyflakes is clean on `dreamin/blindins`, `dreamin/scripts` and `dreamin/tests`. The remaining warnings are pre-existing (R2-3).

## Runs

- `pytest dreamin/tests`: 30 passed (52.7 s).
- Integration run, 1 round of `cat_ar_gru` with min-p 0.03, out `/mnt/storage3/qingxin/tmp/claude-1000/s/416167843052/scratchpad/rr_s9/cat`: exit 0 in 90 s.
  - metrics.jsonl has `wm_force_rules` (R1 recall_tol 0.993, R2 recall_tol 0.918).
  - It has `force_stop_ax_rate` and `force_stop_lat_rate` (both 0.0) and `fail_force_rate`.
  - It has `strict_true_vs_enc` (all 0, since no episode got near the seat in round 0) and `v_ev` = -0.0002.
- `piper_wm_force_check.py` on s9_pool with that `wm_r0.pt`: exit 0, PASS (R1 / R2 +-2 recall and precision >= 0.95).
