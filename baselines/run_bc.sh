#!/bin/bash
# BC = WSRL's BCAgent, actor with tanh_squash_distribution=True (HANDOFF 31 P4: WSRL's own SAC actor setting,
# experiments/configs/sac_config.py; config blind_bc), on the 98 pool trajectories ending in strict success, 1M steps
# (WSRL's default num_offline_steps), no online data. Usage: run_bc.sh SEED RUNDIR
# Checkpoints every 10,000 updates, all kept (--keep_checkpoints 1000; WSRL's default keeps 30): the reported checkpoint
# is chosen with DreamIn's dev rule over the saved checkpoints (HANDOFF 31 P4/P7).
set -eu
SEED=$1; RUNDIR=$(realpath -m "$2")
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
# never mix two runs in one directory (snapshots of an earlier run would be overwritten or refused hours later)
if [[ -d "$RUNDIR" && -n "$(ls -A "$RUNDIR" 2>/dev/null)" ]]; then echo "$RUNDIR is not empty: use a new run directory"; exit 1; fi
mkdir -p "$RUNDIR"; bl_record_norm "$RUNDIR"; cd $ROOT/ext/wsrl
export PYTHONPATH=$ROOT:$ROOT/ext/wsrl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 WANDB_MODE=offline WANDB_SILENT=true WANDB_CONSOLE=off WANDB__DISABLE_STATS=true \
  XLA_PYTHON_CLIENT_PREALLOCATE=false BLIND_SIM_LOG=$RUNDIR/sim_server.log BL_WANDB_MODE=offline BL_WANDB_DIR=$RUNDIR/wandb
mkdir -p $RUNDIR/wandb  # P6: offline wandb run files
exec "$PY_WSRL" -u finetune.py --agent bc --config experiments/configs/train_config.py:blind_bc \
  --env BlindInsertion-v0 --pool_path $POOL --pool_only_strict_end \
  --reward_scale 1.0 --reward_bias 0.0 --num_offline_steps 1000000 --num_online_steps 0 --save_interval 10000 --keep_checkpoints 1000 \
  --seed $SEED --save_dir $RUNDIR --debug "${@:3}"
