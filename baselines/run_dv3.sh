#!/bin/bash
# Official DreamerV3 (e01491f) on the DreamIn v2 task. Usage: run_dv3.sh SEED LOGDIR ENVS [STEPS] [extra flags...]
# DreamerV3 counts the reset observation of every episode as a step (241 per 240-step episode):
#   1x = 1728 episodes x 241 = 416,448 counted steps = 414,720 real simulator steps (DreamIn's budget).
# STEPS defaults to 10x = 4,164,480; agent-only snapshots at every k x 1x, k = 1..10 (run.milestones).
# HANDOFF 32: also agent-only snapshots every 23,136 counted (23,040 real) steps (one DreamIn round) up to 1x (18 dev-selection candidates).
set -eu
SEED=$1; LOGDIR=$(realpath -m "$2"); ENVS=$3; shift 3
ONE=416448
STEPS=$(( 10 * ONE ))
if [[ $# -gt 0 && "$1" =~ ^[0-9]+$ ]]; then STEPS=$1; shift; fi
# HANDOFF 32: also k x ONE/18 (= 96 episodes = one DreamIn round = 23,040 real steps), k = 1..17, within the first 1x
MILESTONES=${BL_DV3_MILESTONES:-$(for k in $(seq 1 17); do echo -n "$(( k * ONE / 18 )),"; done; for k in 1 2 3 4 5 6 7 8 9 10; do echo -n "$(( k * ONE )),"; done)}  # override only for smoke tests
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
# the counter advances in chunks of ENVS*ceil(10/ENVS) and all envs reset together: every milestone must be hit exactly
CH=$(( ENVS * ( (10 + ENVS - 1) / ENVS ) ))
if (( ONE % CH != 0 || (ONE / 18) % CH != 0 || 96 % ENVS != 0 || 1728 % ENVS != 0 )); then echo "ENVS=$ENVS does not divide the 1x budget"; exit 1; fi
export PYTHONPATH=$ROOT
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# a non-empty logdir without the tag predates HANDOFF 31 P1 (raw replay): never resume it with standardised inputs
if [[ -n "$(ls -A "$LOGDIR" 2>/dev/null)" && ! -f "$LOGDIR/obs_norm_sha256" ]]; then echo "$LOGDIR predates obs_norm (HANDOFF 31 P1)"; exit 1; fi
bl_record_norm "$LOGDIR"
cd $ROOT/ext/dreamerv3
exec "$PY_DV3" -u dreamerv3/main.py \
  --configs dmc_proprio --task blind_insert --seed "$SEED" --logdir "$LOGDIR" \
  --run.steps "$STEPS" --run.envs "$ENVS" --run.debug False --jax.prealloc False \
  --run.prefill $POOL --run.milestones "$MILESTONES" \
  --logger.outputs jsonl "$@"
