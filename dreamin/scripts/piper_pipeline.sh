#!/usr/bin/env bash
# DreamIn-PiPER full pipeline (HANDOFF 1.4/1.5/5/10): offline pool -> Cont + Cat x 3 seeds x 18 rounds -> dev sweep ->
# dev selection -> final eval on the v2 suites. Port of v2_collect_and_stage1.sh / v2_run_stage1.sh / v2_run_stage2.sh
# (main Cont / Cat runs only: cont_mse_s{0,1,2}, cat_ar_mp03_s{0,1,2}, plus v2 stage 1's cat_ar_mp15_s0).
# Resource caps (HANDOFF Section 0): run this whole script inside ONE scope:
#   systemd-run --user --scope -p MemoryMax=48G -p MemorySwapMax=0 -p CPUQuota=1600% nice -n 19 bash piper_pipeline.sh
# GPU 0 only. Resumable: every step is skipped when its done-file exists.
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0
R=/mnt/storage3/qingxin/dreamin_piper
PY="$R/envs/wmins_piper/bin/python"
export PYTHONPATH="$R:$R/dreamin"
cd "$R/dreamin"
DATA="$R/data"; RUNS="${RUNS_DIR:-$R/runs_piper}"; RES="${RES_DIR:-$R/results_piper}"; LOGS="$RUNS/logs"   # HANDOFF 13 rerun: RUNS_DIR/RES_DIR/STATES_NAME
mkdir -p "$DATA" "$RUNS" "$RES" "$LOGS"
STATUS="$LOGS/pipeline_status.tsv"
STATES="$DATA/${STATES_NAME:-piper_train_states.npz}"
SEED_EVAL=20261208
ROUNDS=18; LAST=$((ROUNDS - 1))
TRAIN_WORKERS="${TRAIN_WORKERS:-4}"   # per training run; 3 concurrent runs -> 3 + 12 processes
PAR="${PAR:-3}"                       # concurrent training runs
EVAL_WORKERS="${EVAL_WORKERS:-14}"

exec 9>"$LOGS/.pipeline.lock"
flock -n 9 || { echo "[PIPE] another pipeline instance is running"; exit 1; }

is_done() {
    local f="$1"
    [[ -s "$f" ]] || return 1
    if [[ "$f" == *.json ]]; then "$PY" -c 'import json,sys; assert json.load(open(sys.argv[1])).get("complete") is True' "$f" 2>/dev/null || return 1; fi
}
pool_done() {  # the full offline pool without rules (HANDOFF 10) with the 6-axis wrench (HANDOFF 12.1) only: a smoke
               # collection, a rule-era pool (no "rules": "none" / "contact" block, or rule counts in its meta) or a
               # pre-12.1 pool without w_true_next ("wrench": "tool_point_6axis") at the same path must not count
    "$PY" -c 'import json,sys; m=json.load(open(sys.argv[1]))
assert m.get("complete") is True and m.get("total_rows") == 153600 and m.get("smoke_limit_grasps") == 0
assert m.get("rules") == "none" and "force_stop" in m and "contact" in m and "rule_counts" not in m and "r2_fires_per_traj" not in m
assert m.get("wrench") == "tool_point_6axis" and "torque_gt_1p91" in m["force_stop"]
assert m.get("f_peak") == "per_step_noise_free_stop_quantity" and m.get("w_obs_input") is True
assert m.get("trajs_per_grasp") == 40 and m.get("steps_per_traj") == 120 and m.get("n_train_grasps") == 32 and m.get("seed") == 20261214' "$1" 2>/dev/null
}
run_step() {  # run_step <name> <done-file> <cmd...>
    local name="$1" done_f="$2"; shift 2
    if is_done "$done_f"; then echo -e "$(date +%F_%T)\t$name\tSKIP(done)" >> "$STATUS"; return 0; fi
    echo -e "$(date +%F_%T)\t$name\tSTART" >> "$STATUS"
    local t0=$SECONDS
    echo "=== attempt $(date +%F_%T)" >> "$LOGS/$name.log"
    if "$@" >> "$LOGS/$name.log" 2>&1 9>&-; then
        echo -e "$(date +%F_%T)\t$name\tOK\t$((SECONDS - t0))s" >> "$STATUS"
    else
        local rc=$?
        echo -e "$(date +%F_%T)\t$name\tFAIL($rc)\t$((SECONDS - t0))s" >> "$STATUS"
        return "$rc"
    fi
}

# 1. offline pool: 32 train grasps x 40 trajectories x 120 steps = 153,600 rows (HANDOFF 1.4/1.5)
if [[ -e "${STATES%.npz}_meta.json" ]] && ! pool_done "${STATES%.npz}_meta.json"; then
    echo "[PIPE] $STATES exists but is not the full 153,600-row 12.1 (6-axis wrench) pool; move it away first"; exit 1
fi
run_step collect "${STATES%.npz}_meta.json" \
    "$PY" scripts/piper_collect_offline.py --out "$STATES" --trajs-per-grasp 40 --steps-per-traj 120 \
    --jitter-blocks 4 --workers 14 --seed 20261214

# 2. training: Cont and Cat (min-p 0.03 as v2 cat_ar_mp03), seeds 0, 1, 2, plus Cat min-p 0.15 seed 0 (v2 stage 1
#    cat_ar_mp15_s0), 18 rounds x 96 online episodes, E=5
train() {  # train <name> <mode> <seed> [extra...]
    local name="$1" mode="$2" seed="$3"; shift 3
    local resume=()
    [[ -f "$RUNS/$name/train_state.pt" ]] && resume=(--resume)
    run_step "train_$name" "$RUNS/$name/ckpt_r$LAST.pt" \
        "$PY" scripts/train_cam_dyna.py --states "$STATES" --mode "$mode" --seed "$seed" --rounds "$ROUNDS" \
        --online-eps-per-round 96 --wm-members 5 --wm-steps-r0 "${WM_STEPS_R0:-6000}" \
        --out "$RUNS/$name" --workers "$TRAIN_WORKERS" "${resume[@]}" "$@"
}
JOBS=("cont_mse_s0 cont_mse_gru 0" "cat_ar_mp03_s0 cat_ar_gru 0 --min-p 0.03" "cat_ar_mp15_s0 cat_ar_gru 0 --min-p 0.15"
      "cont_mse_s1 cont_mse_gru 1" "cat_ar_mp03_s1 cat_ar_gru 1 --min-p 0.03"
      "cont_mse_s2 cont_mse_gru 2" "cat_ar_mp03_s2 cat_ar_gru 2 --min-p 0.03")
SEED0_ONLY="${SEED0_ONLY:-0}"   # HANDOFF 13 rerun (Qingxin 12-15): 1 = seed 0 only: cont_mse_s0, cat_ar_mp03_s0, cat_ar_mp15_s0
[[ "$SEED0_ONLY" == 1 ]] && JOBS=("cont_mse_s0 cont_mse_gru 0" "cat_ar_mp03_s0 cat_ar_gru 0 --min-p 0.03" "cat_ar_mp15_s0 cat_ar_gru 0 --min-p 0.15")
FAIL=0
pids=()
for j in "${JOBS[@]}"; do
    # shellcheck disable=SC2086
    ( train $j ) & pids+=($!)
    sleep 60   # start processes ~1 min apart (HANDOFF Section 0)
    while (( $(jobs -rp | wc -l) >= PAR )); do wait -n || FAIL=1; done
done
for p in "${pids[@]}"; do wait "$p" || FAIL=1; done
[[ $FAIL -eq 0 ]] || { echo "[PIPE] a training run failed; see $STATUS"; exit 1; }

# 3. dev sweep and selection per variant (v2_select_dev.py groups by the name before "@"). Candidate sets as v2:
#    seed 0 = v2 stage 1 (odd rounds 3..17; cat_ar_s0 pools min-p 0.03 and 0.15), seeds 1/2 = v2 stage 2
#    (rounds 7, 11, 13, 15, 17)
CTRL=(--ctrl "straight_push@fixed=straight_push")
for r in 3 5 7 9 11 13 15 17; do
    rr=$(printf %02d "$r")
    CTRL+=(--ctrl "cont_mse_s0@r$rr=$RUNS/cont_mse_s0/ckpt_r$r.pt")
    CTRL+=(--ctrl "cat_ar_s0@mp03_r$rr=$RUNS/cat_ar_mp03_s0/ckpt_r$r.pt")
    CTRL+=(--ctrl "cat_ar_s0@mp15_r$rr=$RUNS/cat_ar_mp15_s0/ckpt_r$r.pt")
done
[[ "$SEED0_ONLY" == 1 ]] || for r in 7 11 13 15 17; do
    rr=$(printf %02d "$r")
    for s in 1 2; do
        CTRL+=(--ctrl "cat_ar_s$s@r$rr=$RUNS/cat_ar_mp03_s$s/ckpt_r$r.pt")
        CTRL+=(--ctrl "cont_mse_s$s@r$rr=$RUNS/cont_mse_s$s/ckpt_r$r.pt")
    done
done
run_step dev_sweep "$RES/dev_sweep.json" "$PY" scripts/piper_eval.py --suites dev dev_inj --seed "$SEED_EVAL" \
    --workers "$EVAL_WORKERS" --out "$RES/dev_sweep.json" "${CTRL[@]}"
run_step dev_select "$RES/selected_dev.json" "$PY" scripts/v2_select_dev.py --dev-json "$RES/dev_sweep.json" \
    --out "$RES/selected_dev.json"

# 4. final locked evaluation of the selected checkpoints on test / test_inj / unseen_f / unseen_g
mapfile -t FINAL_CTRL < <("$PY" - "$RES/selected_dev.json" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
assert d.get("complete") is True and d.get("selection_split") == "dev"
for var, s in sorted(d["selected"].items()):
    print("--ctrl"); print(f"{var}={s['spec']}")
EOF
)
[[ ${#FINAL_CTRL[@]} -gt 0 ]] || { echo "[PIPE] no selected controllers"; exit 1; }
run_step final_eval "$RES/final_eval.json" "$PY" scripts/piper_eval.py --allow-test --seed "$SEED_EVAL" \
    --suites test test_inj unseen_f unseen_g --workers "$EVAL_WORKERS" --out "$RES/final_eval.json" "${FINAL_CTRL[@]}"
echo "[PIPE] done"
