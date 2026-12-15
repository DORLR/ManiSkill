#!/bin/bash
# HANDOFF 16-L launch (Qingxin 2026-12-15 18:50): Cont with the 16-R reward (insert_pose, d_in = L - 1 mm) on the
# CURRENT sim, from scratch, seeds 0, 1, 2 -> runs_piper_s16/cont_mse_s{0,1,2}; everything else as Section 15 Cont
# (PPO 48 default, newest-round WM slice, pool piper_train_states_s13_press16.npz, 18k offline WM steps, 96 episodes
# per round). 24 rounds (16-L item 4: nothing in the trainer depends on the total, so rounds 0-17 are identical to an
# 18-round run). Thread plan (32 cap): Section 15 Cont's own dev sweep / selection / final eval (10 workers) runs
# alongside seeds 0 and 1 (10 workers each); seed 2 starts when the Section 15 evaluation has finished; then the
# Section 16 dev sweep (odd rounds 3..23 per seed + straight_push), selection (per seed, v2_select_dev) and final eval.
set -u
R=/mnt/storage3/qingxin/dreamin_piper
PY=$R/envs/wmins_piper/bin/python
STATES=$R/data/piper_train_states_s13_press16.npz
RUNS=$R/runs_piper_s16; RES=$R/results_piper_s16; LOGS=$RUNS/logs; STATUS=$LOGS/pipeline_status.tsv
R15=$R/runs_piper_s15; RES15=$R/results_piper_s15
ROUNDS=24; LAST=$((ROUNDS - 1)); SEED_EVAL=20261208
mkdir -p "$LOGS" "$RES" "$RES15"
cd "$R/dreamin" || exit 1
export PYTHONPATH="$R:$R/dreamin" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

step() {  # step <status-file> <name> <done-file> <log> <cmd...>
    local st="$1" name="$2" done_f="$3" log="$4"; shift 4
    if [[ -s "$done_f" ]]; then echo -e "$(date +%F_%T)\t$name\tSKIP(done)" >> "$st"; return 0; fi
    echo -e "$(date +%F_%T)\t$name\tSTART" >> "$st"
    local t0=$SECONDS
    if "$@" >> "$log" 2>&1; then echo -e "$(date +%F_%T)\t$name\tOK\t$((SECONDS - t0))s" >> "$st"
    else local rc=$?; echo -e "$(date +%F_%T)\t$name\tFAIL($rc)\t$((SECONDS - t0))s" >> "$st"; return "$rc"; fi
}

train() {  # train <seed> <workers>
    local s="$1" w="$2" resume=()
    [[ -f "$RUNS/cont_mse_s$s/train_state.pt" ]] && resume=(--resume)
    step "$STATUS" "train_cont_mse_s$s" "$RUNS/cont_mse_s$s/ckpt_r$LAST.pt" "$LOGS/train_cont_mse_s$s.log" \
        nice -n 19 "$PY" scripts/train_cam_dyna.py --states "$STATES" --mode cont_mse_gru --seed "$s" \
        --rounds "$ROUNDS" --online-eps-per-round 96 --wm-members 5 --wm-steps-r0 18000 \
        --reward insert_pose --entry-depth tips_1mm --out "$RUNS/cont_mse_s$s" --workers "$w" "${resume[@]}"
}

s15_eval() {  # Section 15 Cont s0 (the pipeline stopped after the Cat runs were stopped by the user's decision)
    local st="$R15/logs/pipeline_status.tsv" C=(--ctrl "straight_push@fixed=straight_push")
    for r in 3 5 7 9 11 13 15 17; do C+=(--ctrl "cont_mse_s0@r$(printf %02d $r)=$R15/cont_mse_s0/ckpt_r$r.pt"); done
    step "$st" dev_sweep_cont_only "$RES15/dev_sweep.json" "$R15/logs/dev_sweep.log" nice -n 19 "$PY" scripts/piper_eval.py \
        --suites dev dev_inj --seed $SEED_EVAL --workers 10 --out "$RES15/dev_sweep.json" "${C[@]}" || return 1
    step "$st" dev_select "$RES15/selected_dev.json" "$R15/logs/dev_select.log" "$PY" scripts/v2_select_dev.py \
        --dev-json "$RES15/dev_sweep.json" --out "$RES15/selected_dev.json" || return 1
    local F=()
    mapfile -t F < <("$PY" -c "import json;d=json.load(open('$RES15/selected_dev.json'));[print('--ctrl\n'+k+'='+v['spec']) for k,v in sorted(d['selected'].items())]")
    step "$st" final_eval "$RES15/final_eval.json" "$R15/logs/final_eval.log" nice -n 19 "$PY" scripts/piper_eval.py \
        --allow-test --seed $SEED_EVAL --suites test test_inj unseen_f unseen_g --workers 10 \
        --out "$RES15/final_eval.json" "${F[@]}"
}

( s15_eval; echo "s15 eval exit $?" >> "$LOGS/pipeline.log" ) & P15=$!
( train 0 10 ) & P0=$!
sleep 60
( train 1 10 ) & P1=$!
wait $P15
( train 2 10 ) & P2=$!
FAIL=0
for p in $P0 $P1 $P2; do wait "$p" || FAIL=1; done
[[ $FAIL -eq 0 ]] || { echo "[PIPE16] a training run failed; see $STATUS" >> "$LOGS/pipeline.log"; exit 1; }

C=(--ctrl "straight_push@fixed=straight_push")
for s in 0 1 2; do for r in 3 5 7 9 11 13 15 17 19 21 23; do
    C+=(--ctrl "cont_mse_s$s@r$(printf %02d $r)=$RUNS/cont_mse_s$s/ckpt_r$r.pt"); done; done
step "$STATUS" dev_sweep "$RES/dev_sweep.json" "$LOGS/dev_sweep.log" nice -n 19 "$PY" scripts/piper_eval.py \
    --suites dev dev_inj --seed $SEED_EVAL --workers 30 --out "$RES/dev_sweep.json" "${C[@]}" || exit 1
step "$STATUS" dev_select "$RES/selected_dev.json" "$LOGS/dev_select.log" "$PY" scripts/v2_select_dev.py \
    --dev-json "$RES/dev_sweep.json" --out "$RES/selected_dev.json" || exit 1
mapfile -t F < <("$PY" -c "import json;d=json.load(open('$RES/selected_dev.json'));[print('--ctrl\n'+k+'='+v['spec']) for k,v in sorted(d['selected'].items())]")
step "$STATUS" final_eval "$RES/final_eval.json" "$LOGS/final_eval.log" nice -n 19 "$PY" scripts/piper_eval.py \
    --allow-test --seed $SEED_EVAL --suites test test_inj unseen_f unseen_g --workers 30 \
    --out "$RES/final_eval.json" "${F[@]}" || exit 1
echo "[PIPE16] done $(date +%F_%T)" >> "$LOGS/pipeline.log"
