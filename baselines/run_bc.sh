#!/bin/bash
# BC = WSRL's BCAgent with its defaults, on the 98 pool trajectories ending in strict success, 1M steps
# (WSRL's default num_offline_steps), no online data. Usage: run_bc.sh SEED RUNDIR
set -eu
SEED=$1; RUNDIR=$(realpath -m "$2")
ROOT=/root/autodl-tmp/blind_insertion_v2
mkdir -p "$RUNDIR"; cd $ROOT/ext/wsrl
export PYTHONPATH=$ROOT:$ROOT/ext/wsrl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 WANDB_MODE=disabled \
  XLA_PYTHON_CLIENT_PREALLOCATE=false BLIND_SIM_LOG=$RUNDIR/sim_server.log
exec /root/autodl-tmp/envs/wsrl/bin/python -u finetune.py --agent bc --config experiments/configs/train_config.py:blind_bc \
  --env BlindInsertion-v0 --pool_path /root/autodl-tmp/bl_runs/pool/pool_conv_C_s20261210.npz --pool_only_strict_end \
  --reward_scale 1.0 --reward_bias 0.0 --num_offline_steps 1000000 --num_online_steps 0 \
  --seed $SEED --save_dir $RUNDIR --debug "${@:3}"
