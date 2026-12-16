#!/bin/bash
# HANDOFF 17-Y(b) P1: our PPO+GRU trained from scratch inside a Section 17 run's FROZEN final WM (40 rounds = the
# run's own imagined-step budget), the run's own imagined-stop rule (A: fixed final margin), then evaluation of the
# final checkpoint on the four locked suites (measured-parameter sim) and in the frozen WM (imagined outcomes).
# Usage: s17_frozenwm_p1.sh SRC_RUN SEED [--stop-margin --stop-margin-fixed F M]
set -u
SRC=$1; SEED=$2; shift 2; FL=("$@")
R=/mnt/storage3/qingxin/dreamin_piper; PY=$R/envs/wmins_piper/bin/python
NAME=frozenwm_${SRC}_p1_s$SEED; OUT=$R/runs_piper_s17/$NAME; RES=$R/results_piper_s17/frozenwm; LOG=$R/runs_piper_s17/logs_$NAME
mkdir -p "$RES" "$LOG"; cd "$R/dreamin" || exit 1
export PIPER_SIM17=1 PYTHONPATH="$R:$R/dreamin" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
st() { echo -e "$(date +%F_%T)\t$1" >> "$LOG/status.tsv"; }
resume=(); [[ -f "$OUT/train_state.pt" ]] && resume=(--resume)
if [[ ! -s "$OUT/ckpt_r39.pt" ]]; then
  st "train START"
  nice -n 19 "$PY" scripts/train_cam_dyna.py --states "$R/data/piper_train_states_s17_press16.npz" \
    --mode cont_mse_frozen_gru --init-wm "$R/runs_piper_s17/$SRC/wm_r40.pt" "${FL[@]}" --seed "$SEED" --rounds 40 \
    --online-eps-per-round 96 --wm-members 5 --out "$OUT" --workers 1 "${resume[@]}" >> "$LOG/train.log" 2>&1 \
    || { st "train FAIL"; exit 1; }
  st "train OK"
fi
CK=$OUT/ckpt_r39.pt
st "img_eval START"
nice -n 19 "$PY" scripts/frozenwm_img_eval.py --run-dir "$R/runs_piper_s17/$SRC" --episodes 4096 \
  --ctrl "$NAME@r39=$CK" --ctrl "${SRC}_cotrained@final=$($PY -c "
import sys;sys.path[:0]=['$R/dreamin','$R'];from blindins.frozenwm import final_ckpt;from pathlib import Path;print(final_ckpt(Path('$R/runs_piper_s17/$SRC')))")" \
  --out "$RES/img_$NAME.json" >> "$LOG/img_eval.log" 2>&1 && st "img_eval OK" || st "img_eval FAIL"
st "sim_eval START"
nice -n 19 "$PY" scripts/piper_eval.py --allow-test --seed 20261208 --suites test test_inj unseen_f unseen_g \
  --workers 1 --out "$RES/sim_$NAME.json" --ctrl "$NAME@r39=$CK" >> "$LOG/sim_eval.log" 2>&1 && st "sim_eval OK" || st "sim_eval FAIL"
st done
