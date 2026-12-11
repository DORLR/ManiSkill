#!/bin/bash
# Official WSRL (ad4dc12). Usage: run_wsrl.sh SEED RUNDIR
# Stage 1: Cal-QL pre-training (--use_redq, config locomotion_cql, 250k offline steps, reward scale 1 / bias 0).
# Stage 2: WSRL fine-tuning (SAC, locomotion_wsrl, utd 4, batch 1024, warmup 5000, no offline data retention),
#          414,720 online env steps (loop step counter starts at the resumed 250,000).
set -eu
SEED=$1; RUNDIR=$(realpath -m "$2")
ROOT=/root/autodl-tmp/blind_insertion_v2
POOL=/root/autodl-tmp/bl_runs/pool/pool_conv_C_s20261210.npz
PY=/root/autodl-tmp/envs/wsrl/bin/python
mkdir -p "$RUNDIR"; cd $ROOT/ext/wsrl
export PYTHONPATH=$ROOT:$ROOT/ext/wsrl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 WANDB_MODE=disabled \
  XLA_PYTHON_CLIENT_PREALLOCATE=false BLIND_SIM_LOG=$RUNDIR/sim_server.log
if ! ls -d "$RUNDIR"/pretrain/wsrl/*/checkpoint_250000 >/dev/null 2>&1; then
  $PY -u finetune.py --agent calql --config experiments/configs/train_config.py:locomotion_cql --use_redq \
    --env BlindInsertion-v0 --pool_path $POOL --reward_scale 1.0 --reward_bias 0.0 \
    --num_offline_steps 250000 --num_online_steps 0 --seed $SEED --save_dir $RUNDIR/pretrain --debug
fi
CK=$(ls -d "$RUNDIR"/pretrain/wsrl/*/checkpoint_250000 | head -1)
echo "resume from $CK"
exec $PY -u finetune.py --agent sac --config experiments/configs/train_config.py:locomotion_wsrl \
  --env BlindInsertion-v0 --pool_path $POOL --reward_scale 1.0 --reward_bias 0.0 \
  --num_offline_steps 250000 --num_online_steps 414720 --utd 4 --batch_size 1024 --warmup_steps 5000 \
  --resume_path $CK --seed $SEED --save_dir $RUNDIR/finetune --debug "${@:3}"
