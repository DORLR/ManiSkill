#!/bin/bash
# HANDOFF 18: Cont seed 0 with the Section 13 per-step peak output restored (PIPER_WM_PEAK=1, set per command only so
# it never reaches the Section 16 runs started from the same coordinator), on top of the 16-R reward (insert_pose,
# tips_1mm) and the Section 15 settings; otherwise identical to runs_piper_s16/cont_mse_s0 (24 rounds, 96 episodes,
# 18k offline WM steps, press-16 pool, 10 sim workers). Usage: s18_train_eval.sh train|eval
set -u
R=/mnt/storage3/qingxin/dreamin_piper; PY=$R/envs/wmins_piper/bin/python
STATES=$R/data/piper_train_states_s13_press16.npz
RUNS=$R/runs_piper_s18; RES=$R/results_piper_s18; LOGS=$RUNS/logs; STATUS=$LOGS/pipeline_status.tsv
ROUNDS=24; LAST=$((ROUNDS - 1)); SEED_EVAL=20261208
mkdir -p "$LOGS" "$RES"; cd "$R/dreamin" || exit 1
export PYTHONPATH="$R:$R/dreamin" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
step() {
    local name="$1" done_f="$2" log="$3"; shift 3
    if [[ -s "$done_f" ]]; then echo -e "$(date +%F_%T)\t$name\tSKIP(done)" >> "$STATUS"; return 0; fi
    echo -e "$(date +%F_%T)\t$name\tSTART" >> "$STATUS"; local t0=$SECONDS
    if "$@" >> "$log" 2>&1; then echo -e "$(date +%F_%T)\t$name\tOK\t$((SECONDS - t0))s" >> "$STATUS"
    else local rc=$?; echo -e "$(date +%F_%T)\t$name\tFAIL($rc)\t$((SECONDS - t0))s" >> "$STATUS"; return "$rc"; fi
}
case "${1:-}" in
train)
    resume=(); [[ -f "$RUNS/cont_mse_s0/train_state.pt" ]] && resume=(--resume)
    step train_cont_mse_s0 "$RUNS/cont_mse_s0/ckpt_r$LAST.pt" "$LOGS/train_cont_mse_s0.log" \
        env PIPER_WM_PEAK=1 nice -n 19 "$PY" scripts/train_cam_dyna.py --states "$STATES" --mode cont_mse_gru --seed 0 \
        --rounds "$ROUNDS" --online-eps-per-round 96 --wm-members 5 --wm-steps-r0 18000 \
        --reward insert_pose --entry-depth tips_1mm --out "$RUNS/cont_mse_s0" --workers 10 "${resume[@]}" ;;
eval)   # the policy checkpoints are evaluated in the sim (no WM is loaded), so no switch is needed here
    C=(--ctrl "straight_push@fixed=straight_push")
    for r in 3 5 7 9 11 13 15 17 19 21 23; do
        C+=(--ctrl "cont_mse_s0@r$(printf %02d $r)=$RUNS/cont_mse_s0/ckpt_r$r.pt"); done
    step dev_sweep "$RES/dev_sweep.json" "$LOGS/dev_sweep.log" nice -n 19 "$PY" scripts/piper_eval.py \
        --suites dev dev_inj --seed $SEED_EVAL --workers 10 --out "$RES/dev_sweep.json" "${C[@]}" || exit 1
    step dev_select "$RES/selected_dev.json" "$LOGS/dev_select.log" "$PY" scripts/v2_select_dev.py \
        --dev-json "$RES/dev_sweep.json" --out "$RES/selected_dev.json" || exit 1
    mapfile -t F < <("$PY" -c "import json;d=json.load(open('$RES/selected_dev.json'));[print('--ctrl\n'+k+'='+v['spec']) for k,v in sorted(d['selected'].items())]")
    step final_eval "$RES/final_eval.json" "$LOGS/final_eval.log" nice -n 19 "$PY" scripts/piper_eval.py \
        --allow-test --seed $SEED_EVAL --suites test test_inj unseen_f unseen_g --workers 10 \
        --out "$RES/final_eval.json" "${F[@]}" ;;
*) echo "usage: $0 train|eval"; exit 2 ;;
esac
