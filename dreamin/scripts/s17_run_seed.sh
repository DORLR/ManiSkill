#!/bin/bash
# HANDOFF 17-T / 17-U / 17-V: one Section 17 run in the measured-parameter sim (PIPER_SIM17=1; 5 mm disc goal error),
# Section 15 Cont algorithm, seed 0, 40 rounds, shared pool data/piper_train_states_s17_press16.npz; then a dev sweep
# over ALL rounds, dev selection at three budgets (s17_budgets.py: 18 rounds / N_r <= 414,720 real steps = headline /
# 40 rounds), final evaluation of the selected checkpoints on the four suites, and the one 17-R secondary line
# (calibration-chain error only, lower bound, not a pose-estimate accuracy) for the headline checkpoint.
# s17_run_seed.sh = s17_run.sh + SEED (env, default 0) + MODE wait_s19 (HANDOFF 17-W: stopmargin_s1 starts when the
# Section 19 final evaluation is written). s17_run.sh itself stays unchanged (three running chains read it).
# Usage: [SEED=n] s17_run_seed.sh NAME RUN_DIR MODE WORKERS [trainer flags ...]
#   MODE train      : train now
#   MODE wait_s16   : train once results_piper_s16/final_eval.json exists (32-thread cap)
#   MODE wait_s19   : train once results_piper_s19/final_eval.json exists (32-thread cap)
#   MODE posttrain  : do not train; wait until RUN_DIR/ckpt_r39.pt exists and STATUS_TRAIN (env) shows train OK
set -u
NAME=$1; OUT=$2; MODE=$3; W=$4; shift 4; TFLAGS=("$@"); SEED=${SEED:-0}
R=/mnt/storage3/qingxin/dreamin_piper; PY=$R/envs/wmins_piper/bin/python
POOL=$R/data/piper_train_states_s17_press16.npz
RES=$R/results_piper_s17/$NAME; LOGS=$R/runs_piper_s17/logs_$NAME; STATUS=$LOGS/status.tsv
ROUNDS=40; LAST=$((ROUNDS - 1)); SEED_EVAL=20261208
mkdir -p "$LOGS" "$RES"; cd "$R/dreamin" || exit 1
export PIPER_SIM17=1 PYTHONPATH="$R:$R/dreamin" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
step() {
    local name="$1" done_f="$2" log="$3"; shift 3
    if [[ -s "$done_f" ]]; then echo -e "$(date +%F_%T)\t$name\tSKIP(done)" >> "$STATUS"; return 0; fi
    echo -e "$(date +%F_%T)\t$name\tSTART" >> "$STATUS"; local t0=$SECONDS
    if "$@" >> "$log" 2>&1; then echo -e "$(date +%F_%T)\t$name\tOK\t$((SECONDS - t0))s" >> "$STATUS"
    else local rc=$?; echo -e "$(date +%F_%T)\t$name\tFAIL($rc)\t$((SECONDS - t0))s" >> "$STATUS"; return "$rc"; fi
}
"$PY" -c "from piper_sim.cell import SIM17, DELAY_RANGE_S17, READING_STICK_S17, BOTA_SIGMA_F_RANGE_S17; from blindins.core import BOTA_SIGMA_F_RANGE, EPS_LAT_LAW; assert SIM17 and DELAY_RANGE_S17 == (0.010, 0.030) and READING_STICK_S17 is False and BOTA_SIGMA_F_RANGE == BOTA_SIGMA_F_RANGE_S17 == (0.04, 0.34) and EPS_LAT_LAW == 'disk'" || { echo "sim switch not active" >> "$STATUS"; exit 1; }
case "$MODE" in
  posttrain)
    echo -e "$(date +%F_%T)\twait_train\tSTART" >> "$STATUS"
    until [[ -s "$OUT/ckpt_r$LAST.pt" ]] && grep -qP '^\S+\ttrain\tOK' "$STATUS_TRAIN"; do sleep 120; done
    echo -e "$(date +%F_%T)\twait_train\tOK" >> "$STATUS" ;;
  wait_s16|wait_s19|train)
    if [[ "$MODE" != train && ! -f "$OUT/train_state.pt" ]]; then
        echo -e "$(date +%F_%T)\twait_slot\tSTART" >> "$STATUS"
        until [[ -s $R/results_piper_${MODE#wait_}/final_eval.json ]]; do sleep 120; done
        echo -e "$(date +%F_%T)\twait_slot\tOK" >> "$STATUS"
    fi
    resume=(); [[ -f "$OUT/train_state.pt" ]] && resume=(--resume)
    step train "$OUT/ckpt_r$LAST.pt" "$LOGS/train.log" nice -n 19 "$PY" scripts/train_cam_dyna.py --states "$POOL" \
        --mode cont_mse_gru --seed $SEED --rounds $ROUNDS --online-eps-per-round 96 --wm-members 5 --wm-steps-r0 18000 \
        --out "$OUT" --workers $W "${TFLAGS[@]}" "${resume[@]}" || exit 1 ;;
  *) echo "bad mode $MODE" >> "$STATUS"; exit 2 ;;
esac
C=(--ctrl "straight_push@fixed=straight_push")
for r in $(seq 0 $LAST); do C+=(--ctrl "$NAME@r$(printf %02d $r)=$OUT/ckpt_r$r.pt"); done
step dev_sweep "$RES/dev_sweep.json" "$LOGS/dev_sweep.log" nice -n 19 "$PY" scripts/piper_eval.py \
    --suites dev dev_inj --seed $SEED_EVAL --workers $W --out "$RES/dev_sweep.json" "${C[@]}" || exit 1
step budgets "$RES/final_ctrls.txt" "$LOGS/budgets.log" "$PY" scripts/s17_budgets.py --run-dir "$OUT" \
    --dev-json "$RES/dev_sweep.json" --var "$NAME" --out-dir "$RES" || exit 1
mapfile -t F < "$RES/final_ctrls.txt"
step final_eval "$RES/final_eval.json" "$LOGS/final_eval.log" nice -n 19 "$PY" scripts/piper_eval.py \
    --allow-test --seed $SEED_EVAL --suites test test_inj unseen_f unseen_g --workers $W --out "$RES/final_eval.json" \
    "${F[@]}" || exit 1
H=$("$PY" -c "import json;s=json.load(open('$RES/selected_data.json'))['selected']['$NAME'];print('$NAME@'+s['tag']+'='+s['spec'])")
# secondary line (17-R): calibration-chain error only (lower bound, not a pose-estimate accuracy); never the headline
step final_eval_calibchain "$RES/final_eval_calibchain_test.json" "$LOGS/final_eval_calibchain.log" nice -n 19 "$PY" \
    scripts/piper_eval.py --allow-test --seed $SEED_EVAL --suites test --eps-law gauss --workers $W \
    --out "$RES/final_eval_calibchain_test.json" --ctrl "$H" || exit 1
echo -e "$(date +%F_%T)\tdone" >> "$STATUS"
