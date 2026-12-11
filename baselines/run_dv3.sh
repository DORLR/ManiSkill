#!/bin/bash
# Official DreamerV3 (e01491f) on the DreamIn v2 task. Usage: run_dv3.sh SEED LOGDIR STEPS ENVS [extra flags...]
# STEPS: DreamerV3 counts the reset observation of every episode as a step (241 per 240-step episode):
#        1728 episodes x 241 = 416448 gives the same 414,720 real simulator steps as DreamIn.
set -u
SEED=$1; LOGDIR=$(realpath -m "$2"); STEPS=$3; ENVS=$4; shift 4
ROOT=/root/autodl-tmp/blind_insertion_v2
# the step counter advances in chunks of ENVS*ceil(10/ENVS) and all envs reset together: require exact division
CH=$(( ENVS * ( (10 + ENVS - 1) / ENVS ) ))
if (( STEPS % CH != 0 || 1728 % ENVS != 0 )) && [[ "$STEPS" == 416448 ]]; then echo "ENVS=$ENVS does not divide the budget"; exit 1; fi
export PYTHONPATH=$ROOT
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
cd $ROOT/ext/dreamerv3
exec /root/miniconda3/envs/dv3/bin/python -u dreamerv3/main.py \
  --configs dmc_proprio --task blind_insert --seed "$SEED" --logdir "$LOGDIR" \
  --run.steps "$STEPS" --run.envs "$ENVS" --run.debug False --jax.prealloc False \
  --run.prefill /root/autodl-tmp/bl_runs/pool/pool_conv_C_s20261210.npz \
  --logger.outputs jsonl "$@"
