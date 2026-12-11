#!/bin/bash
# Official TD-MPC2 (332f19e) on the DreamIn v2 task. Usage: run_tdmpc2.sh SEED RUNDIR
# steps=414719: the loop runs steps+1 env steps -> 414,720 real simulator steps. model_size=5 (README default).
set -eu
SEED=$1; RUNDIR=$(realpath -m "$2")
ROOT=/root/autodl-tmp/blind_insertion_v2
mkdir -p "$RUNDIR"; cd "$RUNDIR"
export PYTHONPATH=$ROOT OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIND_SIM_LOG=$RUNDIR/sim_server.log
exec /root/autodl-tmp/envs/tdmpc2/bin/python -u $ROOT/ext/tdmpc2/tdmpc2/train.py \
  task=blind-insert model_size=5 steps=414719 seed=$SEED exp_name=dreamin_s$SEED \
  prefill=/root/autodl-tmp/bl_runs/pool/pool_conv_C_s20261210.npz \
  enable_wandb=false save_video=false "${@:3}"
