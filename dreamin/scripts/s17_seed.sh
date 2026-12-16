#!/bin/bash
# HANDOFF 17-S (Qingxin 2026-12-15 21:25): one Section 17 seed in the dead-zone sim (PIPER_SIM17=1; 17-P parameters;
# goal error = the 5 mm disc), Section 15 Cont algorithm exactly, 40 online rounds, from scratch on the shared pool
# data/piper_train_states_s17_press16.npz (made by s17_pipeline.sh). Then dev selection over ALL rounds (r00..r39),
# final evaluation on the four suites, and the one secondary calibration-chain line (17-R).
# Usage: s17_seed.sh SEED [WAIT]   WAIT=1: hold until Section 16 s0 or Section 19 has finished its final evaluation
# (32-thread cap: our PiPER runs use 10 workers each).
set -u
SEED=$1; WAIT=${2:-0}
R=/mnt/storage3/qingxin/dreamin_piper; PY=$R/envs/wmins_piper/bin/python
POOL=$R/data/piper_train_states_s17_press16.npz
RUNS=$R/runs_piper_s17; RES=$R/results_piper_s17/seed$SEED; LOGS=$RUNS/logs_s$SEED; STATUS=$LOGS/status.tsv
ROUNDS=40; LAST=$((ROUNDS - 1)); SEED_EVAL=20261208; W=10; OUT=$RUNS/cont_mse_s$SEED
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
[[ -s "${POOL%.npz}_meta.json" ]] || { echo "pool missing" >> "$STATUS"; exit 1; }
if [[ "$WAIT" == 1 && ! -f "$OUT/train_state.pt" ]]; then
    echo -e "$(date +%F_%T)\twait_slot\tSTART" >> "$STATUS"
    until [[ -s $R/results_piper_s16/final_eval.json || -s $R/results_piper_s19/final_eval.json ]]; do sleep 120; done
    echo -e "$(date +%F_%T)\twait_slot\tOK" >> "$STATUS"
fi
resume=(); [[ -f "$OUT/train_state.pt" ]] && resume=(--resume)
step train "$OUT/ckpt_r$LAST.pt" "$LOGS/train.log" nice -n 19 "$PY" scripts/train_cam_dyna.py --states "$POOL" \
    --mode cont_mse_gru --seed $SEED --rounds $ROUNDS --online-eps-per-round 96 --wm-members 5 --wm-steps-r0 18000 \
    --out "$OUT" --workers $W "${resume[@]}" || exit 1
C=(--ctrl "straight_push@fixed=straight_push")
for r in $(seq 0 $LAST); do C+=(--ctrl "cont_mse_s$SEED@r$(printf %02d $r)=$OUT/ckpt_r$r.pt"); done
step dev_sweep "$RES/dev_sweep.json" "$LOGS/dev_sweep.log" nice -n 19 "$PY" scripts/piper_eval.py \
    --suites dev dev_inj --seed $SEED_EVAL --workers $W --out "$RES/dev_sweep.json" "${C[@]}" || exit 1
step dev_select "$RES/selected_dev.json" "$LOGS/dev_select.log" "$PY" scripts/v2_select_dev.py \
    --dev-json "$RES/dev_sweep.json" --out "$RES/selected_dev.json" || exit 1
mapfile -t F < <("$PY" -c "import json;d=json.load(open('$RES/selected_dev.json'));[print('--ctrl\n'+k+'='+v['spec']) for k,v in sorted(d['selected'].items())]")
step final_eval "$RES/final_eval.json" "$LOGS/final_eval.log" nice -n 19 "$PY" scripts/piper_eval.py \
    --allow-test --seed $SEED_EVAL --suites test test_inj unseen_f unseen_g --workers $W --out "$RES/final_eval.json" \
    "${F[@]}" || exit 1
# secondary line (17-R): calibration-chain error only (lower bound, not a pose-estimate accuracy); never the headline
step final_eval_calibchain "$RES/final_eval_calibchain_test.json" "$LOGS/final_eval_calibchain.log" nice -n 19 "$PY" \
    scripts/piper_eval.py --allow-test --seed $SEED_EVAL --suites test --eps-law gauss --workers $W \
    --out "$RES/final_eval_calibchain_test.json" "${F[@]}" || exit 1
echo -e "$(date +%F_%T)\tdone" >> "$STATUS"
