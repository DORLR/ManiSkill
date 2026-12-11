#!/bin/bash
# Official RLPD (c90fd4b), README locomotion flags. Usage: run_rlpd.sh SEED RUNDIR
# max_steps=414719: the loop runs max_steps+1 env steps -> 414,720 real simulator steps.
set -eu
SEED=$1; RUNDIR=$(realpath -m "$2")
ROOT=/root/autodl-tmp/blind_insertion_v2
mkdir -p "$RUNDIR"; cd $ROOT/ext/rlpd
export PYTHONPATH=$ROOT:$ROOT/ext/rlpd OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 WANDB_MODE=disabled \
  XLA_PYTHON_CLIENT_PREALLOCATE=false BLIND_SIM_LOG=$RUNDIR/sim_server.log
exec /root/autodl-tmp/envs/rlpd/bin/python -u train_finetuning.py \
  --env_name=BlindInsertion-v0 --pool_path=/root/autodl-tmp/bl_runs/pool/pool_conv_C_s20261210.npz \
  --config=configs/rlpd_config.py --utd_ratio=20 --start_training=5000 --max_steps=414719 \
  --seed=$SEED --log_dir=$RUNDIR --checkpoint_model=True --tqdm=False "${@:3}"
