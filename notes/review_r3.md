# Review r3 (independent re-review of fix commit 8207be3)

Reviewer r3, 2026-12-14. Code at HEAD 8207be3. Read-only except this file. Checks (8 GB / nice 19 scope, GPU 0, each < 1 min,
scratch `/mnt/storage3/qingxin/tmp/claude-1000/s/416167843052/scratchpad/r3/`):
- `bash -n piper_pipeline.sh` OK. `pool_done` / `is_done` and the pre-check block (`piper_pipeline.sh:28-37`, `:53-55`) extracted
  verbatim under `set -euo pipefail` and run on fake metas (`t.sh`): full pool -> no exit, collect SKIP(done); smoke
  (`trajs_per_grasp` 2, 7,680 rows) -> exit 1 with the "[PIPE] ... not the full 153,600-row pool; move it away first" message;
  `--limit-grasps 4` meta -> exit 1; `complete: false` -> exit 1; corrupt JSON -> exit 1; no meta -> collect runs. The failing
  `pool_done` sits in an `if` condition, so `set -e` does not fire there. Meta keys/types match the collector
  (`piper_collect_offline.py:669-685`, all `int(...)`); collector writes the npz before the meta (`:787-797`).
- v_ev: formula checked against numpy (`1 - var(r - v, ddof=1) / var(r, ddof=1)` on masked steps, CUDA float32): equal (`ev.py`).
  Real `ppo_update` called on CUDA with a tiny MLP policy/critic, early-terminated envs (alive/done masks), actor update and
  actor-frozen warmup: returns `v_ev` as a float, `json.dumps` OK (NaN case serialises as `NaN`) (`pu.py`).
- `pytest dreamin/tests`: 26 passed. `py_compile` of the 4 edited .py files OK. `inject_semantics` has no reader.

## Round-2 findings: verdict

| id | verdict |
|---|---|
| R2-1 (major) | FIXED. A full pool passes; any other complete/incomplete/corrupt meta at `$STATES` stops the launch before training with a clear message; missing meta -> collection. |
| R2-2 (major) | FIXED. `train_cam_dyna.py:749-751` computes `1 - Var(ret - V_old)/Var(ret)` on alive steps inside `no_grad`, on the batch device, before the update (standard pre-update EV against the GAE(lambda) returns the critic is fit to); returned at `:832`; reaches `metrics.jsonl` via `rec_log["ppo_last"]` (`:2311`) -> read as `ppo_last.v_ev`. |
| R2-3 (minor) | FIXED (`piper_eval.py:545`). |
| R2-4 (minor) | PARTLY: module docstrings fixed; two "19D" left (R3-1). |

## Findings

| id | severity | file:line | problem | fix |
|---|---|---|---|---|
| R3-1 | minor | `cat_wm.py:50` "# Pure-Markov 19D input features per transition", `cat_wm.py:412` "Pack exact Pure-Markov 19D feature vector" | R2-4 left two "19D" labels; next line / same line now says 13. Cosmetic. | "13D" in both. |
| R3-2 | note | `train_cam_dyna.py:2311`, `:2369-2380` | Only the last PPO update of a round is logged (`ppo_last.v_ev`); in Dyna modes it is the EV on the last imagined batch, in MF warmup the 4th refresh pass. Not in the per-round stdout line. Enough for the 8.1-2 smoke report, but a reader must know where to look. | Optional: add `v_ev={ppo_logs[-1]['v_ev']}` to the round print; say "ppo_last.v_ev in metrics.jsonl (imagined batch)" in the smoke report. |
| R3-3 | note | `piper_pipeline.sh:53-55` | Message says "$STATES exists" although the test is on the meta, and goes to stdout only (not `pipeline_status.tsv`). A genuine full pool collected with `--limit-grasps 32` (meta `smoke_limit_grasps: 32`) is also refused. Both harmless (fails safe, clear enough). | Optional: name the meta file in the message and append a `collect\tREFUSED` line to `$STATUS`. |
| R3-4 | note | `piper_collect_offline.py:787-797` with `piper_pipeline.sh:53-56` | If a smoke collection to the default path crashed between the npz replace and the meta replace while a full meta was present, the full meta would sit next to a smoke npz and the launch would skip collection. Very narrow window; needs a smoke run on the production path after the full pool. | None needed; optionally check `total_rows` against the npz row count in the trainer. |

## Counts

blocker 0, major 0, minor 1, note 3. CLEAN.
