#!/bin/bash
# Official RLPD (c90fd4b), README locomotion flags. Usage: run_rlpd.sh SEED RUNDIR
# max_steps=10x-1: the loop runs max_steps+1 env steps -> 10 x 414,720 real steps; snapshots every 414,720 (k=1..10).
set -eu
SEED=$1; RUNDIR=$(realpath -m "$2")
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
mkdir -p "$RUNDIR"; cd $ROOT/ext/rlpd
export PYTHONPATH=$ROOT:$ROOT/ext/rlpd OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 WANDB_MODE=disabled \
  XLA_PYTHON_CLIENT_PREALLOCATE=false BLIND_SIM_LOG=$RUNDIR/sim_server.log
exec "$PY_RLPD" -u train_finetuning.py \
  --env_name=BlindInsertion-v0 --pool_path=$POOL \
  --config=configs/rlpd_config.py --utd_ratio=20 --start_training=5000 --max_steps=$(( 10 * ONE_X - 1 )) --milestone_every=$ONE_X \
  --seed=$SEED --log_dir=$RUNDIR --checkpoint_model=True --tqdm=False "${@:3}"
