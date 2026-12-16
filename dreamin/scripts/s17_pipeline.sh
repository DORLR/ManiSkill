#!/bin/bash
# HANDOFF 17-L + 17-P (Qingxin 2026-12-15 20:40 / 21:00): the full pipeline in the dead-zone sim (PIPER_SIM17=1:
# per-joint theta_j ~ U[s_j +- 0.1] x cell floor with s = [0.3, 0.6, 0.8, 0.8, 0.8, 0.8], delay U[10,30] ms, reading =
# true joint, 17-P sensor noise; piper_sim/cell.py), Section 15 Cont algorithm exactly (old
# reward, PPO 48, newest-round WM slice, NO peak output), seed 0, from scratch:
#   1 pool (same collector / seed / press-16 settings as data/piper_train_states_s13_press16.npz)
#   2 scripted-controller check vs the old pool (stop on collapse)
#   3 the finished Section 15 r17 policy on the locked suites in the new sim (no retraining)
#   4 offline WM 18k + 24 online rounds -> dev selection -> final eval, all in the new sim
# HANDOFF 17-Q: goal-estimate lateral error ~ N(0, 1.5^2) per axis capped at 5 mm (PIPER_EPS17=1) in pool, online,
# imagination, dev selection and the main evaluation; the old area-uniform 5 mm `test` suite runs as a secondary
# "wide error" line (--eps-law disk) for the new policy and for the Section 15 r17 policy.
# PIPER_SIM17 / PIPER_EPS17 are exported in THIS script only (every process here is Section 17).
set -u
R=/mnt/storage3/qingxin/dreamin_piper; PY=$R/envs/wmins_piper/bin/python
POOL=$R/data/piper_train_states_s17_press16.npz; OLD=$R/data/piper_train_states_s13_press16_meta.json
RUNS=$R/runs_piper_s17; RES=$R/results_piper_s17; LOGS=$RUNS/logs; STATUS=$LOGS/pipeline_status.tsv
ROUNDS=24; LAST=$((ROUNDS - 1)); SEED_EVAL=20261208; W=10
mkdir -p "$LOGS" "$RES"; cd "$R/dreamin" || exit 1
export PIPER_SIM17=1 PIPER_EPS17=1 PYTHONPATH="$R:$R/dreamin" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
step() {
    local name="$1" done_f="$2" log="$3"; shift 3
    if [[ -s "$done_f" ]]; then echo -e "$(date +%F_%T)\t$name\tSKIP(done)" >> "$STATUS"; return 0; fi
    echo -e "$(date +%F_%T)\t$name\tSTART" >> "$STATUS"; local t0=$SECONDS
    if "$@" >> "$log" 2>&1; then echo -e "$(date +%F_%T)\t$name\tOK\t$((SECONDS - t0))s" >> "$STATUS"
    else local rc=$?; echo -e "$(date +%F_%T)\t$name\tFAIL($rc)\t$((SECONDS - t0))s" >> "$STATUS"; return "$rc"; fi
}
"$PY" -c "from piper_sim.cell import SIM17, DELAY_RANGE_S17, READING_STICK_S17, BOTA_SIGMA_F_RANGE_S17; from blindins.core import BOTA_SIGMA_F_RANGE; assert SIM17 and DELAY_RANGE_S17 == (0.010, 0.030) and READING_STICK_S17 is False and BOTA_SIGMA_F_RANGE == BOTA_SIGMA_F_RANGE_S17 == (0.04, 0.34); from blindins.core import EPS_LAT_LAW; assert EPS_LAT_LAW == 'gauss'" || { echo "sim switch not active" >> "$LOGS/pipeline.log"; exit 1; }

step collect_pool "${POOL%.npz}_meta.json" "$LOGS/collect.log" nice -n 19 "$PY" scripts/piper_collect_offline.py \
    --out "$POOL" --press-f-max 16 --seed 20261214 --workers $W || exit 1
"$PY" - "$OLD" "${POOL%.npz}_meta.json" "$RES/pool_check.json" <<'PYEOF' >> "$LOGS/pipeline.log" 2>&1 || { echo -e "$(date +%F_%T)\tpool_check\tCOLLAPSE (stop and report)" >> "$STATUS"; exit 3; }
import json, sys
old, new = (json.load(open(p)) for p in sys.argv[1:3])
assert new.get("complete") and new.get("total_rows") == old["total_rows"], "pool incomplete"
rows = {}
for name, f in (("success trajs", lambda d: d["success"]["trajs"]),
                ("success hole_entry", lambda d: d["success"]["by_mode"]["hole_entry"]),
                ("force-stop trajs", lambda d: d["force_stop"]["trajs"]),
                ("contact rows", lambda d: d["contact"]["contact_rows"]),
                ("rows tip inside hole", lambda d: d["rows_tip_inside_hole"]),
                ("ik fails", lambda d: d["ik_fails_total"])):
    rows[name] = [f(old), f(new)]
for b, v in old["coverage"]["face_rel_bins"].items():
    rows[f"face_rel {b}"] = [v, new["coverage"]["face_rel_bins"].get(b, 0)]
# collapse = success, contact or any face_rel coverage bin below half of the old pool
bad = [k for k in ("success trajs", "success hole_entry", "contact rows", "rows tip inside hole") + tuple(
    k for k in rows if k.startswith("face_rel")) if rows[k][1] < 0.5 * rows[k][0]]
json.dump({"rows_old_new": rows, "collapse": bad}, open(sys.argv[3], "w"), indent=1)
print("pool check", rows, "collapse:", bad)
sys.exit(1 if bad else 0)
PYEOF
echo -e "$(date +%F_%T)\tpool_check\tOK" >> "$STATUS"

SUITES=(--suites test test_inj unseen_f unseen_g)
step s15_r17_newsim "$RES/s15_r17_newsim_eval.json" "$LOGS/s15_r17_newsim.log" nice -n 19 "$PY" scripts/piper_eval.py \
    --allow-test --seed $SEED_EVAL "${SUITES[@]}" --workers $W --out "$RES/s15_r17_newsim_eval.json" \
    --ctrl "cont_mse_s0_s15@r17=$R/runs_piper_s15/cont_mse_s0/ckpt_r17.pt" --ctrl "straight_push@fixed=straight_push"
step s15_r17_newsim_wide "$RES/s15_r17_newsim_wide_test.json" "$LOGS/s15_r17_newsim_wide.log" nice -n 19 "$PY" \
    scripts/piper_eval.py --allow-test --seed $SEED_EVAL --suites test --eps-law disk --workers $W \
    --out "$RES/s15_r17_newsim_wide_test.json" \
    --ctrl "cont_mse_s0_s15@r17=$R/runs_piper_s15/cont_mse_s0/ckpt_r17.pt" --ctrl "straight_push@fixed=straight_push"

resume=(); [[ -f "$RUNS/cont_mse_s0/train_state.pt" ]] && resume=(--resume)
step train_cont_mse_s0 "$RUNS/cont_mse_s0/ckpt_r$LAST.pt" "$LOGS/train_cont_mse_s0.log" nice -n 19 "$PY" \
    scripts/train_cam_dyna.py --states "$POOL" --mode cont_mse_gru --seed 0 --rounds $ROUNDS --online-eps-per-round 96 \
    --wm-members 5 --wm-steps-r0 18000 --out "$RUNS/cont_mse_s0" --workers $W "${resume[@]}" || exit 1
C=(--ctrl "straight_push@fixed=straight_push")
for r in 3 5 7 9 11 13 15 17 19 21 23; do C+=(--ctrl "cont_mse_s0@r$(printf %02d $r)=$RUNS/cont_mse_s0/ckpt_r$r.pt"); done
step dev_sweep "$RES/dev_sweep.json" "$LOGS/dev_sweep.log" nice -n 19 "$PY" scripts/piper_eval.py \
    --suites dev dev_inj --seed $SEED_EVAL --workers $W --out "$RES/dev_sweep.json" "${C[@]}" || exit 1
step dev_select "$RES/selected_dev.json" "$LOGS/dev_select.log" "$PY" scripts/v2_select_dev.py \
    --dev-json "$RES/dev_sweep.json" --out "$RES/selected_dev.json" || exit 1
mapfile -t F < <("$PY" -c "import json;d=json.load(open('$RES/selected_dev.json'));[print('--ctrl\n'+k+'='+v['spec']) for k,v in sorted(d['selected'].items())]")
step final_eval "$RES/final_eval.json" "$LOGS/final_eval.log" nice -n 19 "$PY" scripts/piper_eval.py \
    --allow-test --seed $SEED_EVAL "${SUITES[@]}" --workers $W --out "$RES/final_eval.json" "${F[@]}" || exit 1
step final_eval_wide "$RES/final_eval_wide_test.json" "$LOGS/final_eval_wide.log" nice -n 19 "$PY" scripts/piper_eval.py \
    --allow-test --seed $SEED_EVAL --suites test --eps-law disk --workers $W --out "$RES/final_eval_wide_test.json" \
    "${F[@]}" || exit 1
echo "[S17] done $(date +%F_%T)" >> "$LOGS/pipeline.log"
