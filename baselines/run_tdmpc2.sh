#!/bin/bash
# Official TD-MPC2 (332f19e) on the DreamIn v2 task. Usage: run_tdmpc2.sh SEED RUNDIR
# steps=10x-1: the loop runs steps+1 env steps -> 10 x 414,720 real steps; snapshots every 414,720 (k=1..10). model_size=5 (README default).
set -eu
SEED=$1; RUNDIR=$(realpath -m "$2")
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
mkdir -p "$RUNDIR"; cd "$RUNDIR"
export PYTHONPATH=$ROOT OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIND_SIM_LOG=$RUNDIR/sim_server.log
exec "$PY_TDMPC2" -u $ROOT/ext/tdmpc2/tdmpc2/train.py \
  task=blind-insert model_size=5 steps=$(( 10 * ONE_X - 1 )) milestone_every=$ONE_X seed=$SEED exp_name=dreamin_s$SEED \
  prefill=$POOL \
  enable_wandb=false save_video=false "${@:3}"
