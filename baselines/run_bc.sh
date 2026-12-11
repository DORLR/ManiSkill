#!/bin/bash
# BC = WSRL's BCAgent with its defaults, on the 98 pool trajectories ending in strict success, 1M steps
# (WSRL's default num_offline_steps), no online data. Usage: run_bc.sh SEED RUNDIR
# Checkpoints every 10,000 updates (saving only; Q3 rule: the last checkpoint with all-finite parameters is evaluated).
# WSRL keeps the newest 30; a NaN is caught by the official evaluation within 20,000 updates, so the last finite one stays.
set -eu
SEED=$1; RUNDIR=$(realpath -m "$2")
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
# never mix two runs in one directory (snapshots of an earlier run would be overwritten or refused hours later)
if [[ -d "$RUNDIR" && -n "$(ls -A "$RUNDIR" 2>/dev/null)" ]]; then echo "$RUNDIR is not empty: use a new run directory"; exit 1; fi
mkdir -p "$RUNDIR"; cd $ROOT/ext/wsrl
export PYTHONPATH=$ROOT:$ROOT/ext/wsrl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 WANDB_MODE=disabled \
  XLA_PYTHON_CLIENT_PREALLOCATE=false BLIND_SIM_LOG=$RUNDIR/sim_server.log
exec "$PY_WSRL" -u finetune.py --agent bc --config experiments/configs/train_config.py:blind_bc \
  --env BlindInsertion-v0 --pool_path $POOL --pool_only_strict_end \
  --reward_scale 1.0 --reward_bias 0.0 --num_offline_steps 1000000 --num_online_steps 0 --save_interval 10000 \
  --seed $SEED --save_dir $RUNDIR --debug "${@:3}"
