# Review S12 — pipeline launch readiness (HEAD c99dda7, 2026-12-15)

Scope: dreamin/scripts/piper_pipeline.sh and every script it calls (piper_collect_offline.py, train_cam_dyna.py,
piper_eval.py, v2_select_dev.py) after the Section 12 change (policy obs [x_g, F_obs], f_scale). Spec: HANDOFF 0, 5,
10, 11, 12; previous review notes/review_s10_pipeline.md. No code edited, nothing committed, the pipeline was not run.
All test runs below wrote only to the scratchpad
(/mnt/storage3/qingxin/tmp/claude-1000/s/416167843052/scratchpad/s12), each inside
`systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 nice -n 19 env OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0`.

**Verdict: CLEAN (0 blocker, 0 major).** piper_pipeline.sh is unchanged since the S10 review (222c7dc..c99dda7 does
not touch it); the Section 12 changes in the called scripts are compatible with it end to end.

## What was checked (and how)

| Check | Result |
|---|---|
| Flags vs current `--help` | collector `--out --trajs-per-grasp --steps-per-traj --jitter-blocks --workers --seed`; trainer `--states --mode --seed --rounds --online-eps-per-round --wm-members --out --workers --resume --min-p` (modes `cont_mse_gru`, `cat_ar_gru` in MODES); eval `--suites --seed --workers --out --ctrl --allow-test`; select `--dev-json --out`. All exist; no Section 12 flag added or removed. `bash -n` OK |
| Collector with Section 12 (`f_obs_next` row key, `PiperEpisode.f_obs`) | tiny real runs (2 grasps x 4 trajs; all 32 grasps x 2 trajs x 40 steps = 2,560 rows): exit 0, npz has `f_obs_next` (free-air values 0.2-1.0 N = noise), meta written |
| `pool_done` | on the real collector meta: REJECT (smoke); same meta with sizes patched to full: ACCEPT. Every key it reads is still written (lines 614-654), no rule-era key |
| Trainer ckpt -> piper_eval (built as the trainer saves it) | (a) `deploy_ck` dict built with the trainer's own module (`set_stats(xg, f_scale)`, `_check_policy_obs_dim`, `_atomic_torch_save`) -> `ckpt_r3.pt`; (b) REAL trainer runs on the 2,560-row pool: `cont_mse_gru` 2 rounds, `cat_ar_gru --min-p 0.03` 1 round -> `ckpt_r0.pt`, `ckpt_r1.pt` (input dim 7, `policy.f_scale` = 1.0854 = `wm_force_scale_n` in config.json). `piper_eval.py --suites dev dev_inj --limit 2` with `--ctrl cont_mse_s0@r01=...ckpt_r1.pt`, `cat_ar_s0@mp03_r00=...`, `cat_ar_s0@mp03_r03=...ckpt_r3.pt` and `straight_push@fixed`: loads (parent + spawn workers), runs, json `complete: true`, `obs: "x_g+f_obs"`. Eval obs = `np.r_[ep.x + eps, ep.f_obs]` raw N, policy divides dim 6 by its f_scale buffer -> same as training worker (`np.append(ep.x + eps, ep.f_obs)`) and imagination (`imagined_f_obs`, raw N). Imagination sigma U[0.1, 0.4] = cell `bota_sigma` U(0.1, 0.4) |
| Resume after Section 12 | `--resume --rounds 3` on the 2-round real run: `[RESUME] ... from round 2/3`, round 2 OK (obs_consts + input-dim guard pass, f_scale buffer restored with the policy state_dict, `stats_initialized` set so stats are not recomputed) |
| v2_select_dev vs eval json | reads `protocol, complete, limit, diag_only, suites{dev,dev_inj}.episodes[].group / .roll[name].strict, error_summary.total, controllers`; all still written by piper_eval (`strict` kept next to `success`; only the top-level `obs` label changed, which select does not read). Ran select on the real eval json with episodes replicated to 90/90 and limit set 0: selects per variant, output parsed by the pipeline's FINAL_CTRL heredoc -> `--ctrl cat_ar_s0=<ckpt>` / `--ctrl straight_push=straight_push`. Unpatched `--limit 2` json refused (SMOKE GUARD) |
| Checkpoint names | trainer writes `ckpt_r{r_idx}.pt`, r_idx 0..rounds-1, unpadded (seen on disk: ckpt_r0.pt, ckpt_r1.pt). Pipeline: done-file `ckpt_r17.pt` (LAST = 18 - 1), sweep paths `ckpt_r$r.pt` unpadded, zero-padded only in tags (`@r07`, `@mp03_r07`, `@mp15_r07`), which `_round_num` parses. 45 controllers: straight_push + 8 x 3 (seed 0) + 5 x 4 (seeds 1/2) |
| Unit tests | `pytest tests`: 30 passed (50 s) |
| State on disk | `runs_piper/`, `data/` do not exist -> no stale done-file, no stale train_state.pt, no rule-era pool. `results_piper/` only holds `smoke_s95/` (pipeline writes other names) |
| Resources (Section 0) | pipeline exports OMP/MKL/OPENBLAS/NUMEXPR=1, CUDA_VISIBLE_DEVICES=0; process counts collect 1+14, training 3 x (1+4), eval 1+14 -> <= 16 at 1 thread each; header documents the single 48G / swap 0 / CPUQuota 1600% / nice 19 scope. GPU 0 now 19.4 GB used of 98 GB; Section 10 smoke measured ~2.5 GB per run -> 3 runs well under 60 GB. RAM 139 GB available |

## Findings

### Minor

1. **piper_pipeline.sh (whole file) — the caps are documented, not enforced.** The script does not check that it runs
   inside a MemoryMax scope with nice 19; if launched as plain `bash piper_pipeline.sh` (or in tmux without the
   `systemd-run` prefix) nothing stops it. Failure: Section 0 cap silently not applied. Launch with exactly the
   header line, e.g. `systemd-run --user --scope -p MemoryMax=48G -p MemorySwapMax=0 -p CPUQuota=1600% nice -n 19 bash
   dreamin/scripts/piper_pipeline.sh` inside tmux `qingxin-*`, and confirm with `systemctl --user status` / `ps -o ni`.
2. **piper_pipeline.sh:68 + train_cam_dyna.py:1416-1436 — the Section 12 smoke (>= 4 rounds) must not write into
   `runs_piper/<name>` or `data/piper_train_states.npz`.** Resume checks protocol / mode / seed / horizon / min_p /
   limit_consts / obs_consts, but not `--states`, `--online-eps-per-round`, `--wm-members` or WM width. A smoke run
   left in e.g. `runs_piper/cont_mse_s0/` would be `--resume`d by the pipeline and silently continued at full scale
   from smoke weights (and a smoke pool meta at the pool path makes the pipeline exit 1 at line 57, which is safe
   but stops the launch). Today neither path exists; keep smoke outputs elsewhere (same as S10 minor 2).
3. **piper_pipeline.sh:85-86 — one failed training run ends the pipeline after the other runs finish** (no retry).
   Unchanged from S10 minor 3; the watcher must check `runs_piper/logs/pipeline_status.tsv` for `FAIL`, not only the
   pid, and restart (resume works, verified above).

### Nit

4. train_cam_dyna.py:1768 (deploy ckpt) — Cont runs store `min_p: 0.15` (argparse default) since the pipeline passes
   no `--min-p` for Cont. Label only (Cont ignores min_p < 1); consistent across resume.
5. v2_select_dev.py:47 — a controller missing from `roll` (episode exception, `roll: {}`) counts as failure silently.
   piper_eval allows up to max(2, 5 %) exceptions per suite before aborting, so at most 4 of 90 dev episodes could be
   scored as failures for every controller equally. Pre-existing, symmetric across candidates; mention if
   `n_exceptions > 0` in dev_sweep.json.
6. Earlier S10 minor 1 (log truncation) is fixed: run_step appends (`>>`, line 46) with an `=== attempt` header.
