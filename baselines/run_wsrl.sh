#!/bin/bash
# Official WSRL (ad4dc12). Usage: run_wsrl.sh SEED RUNDIR
# Stage 1: Cal-QL pre-training (--use_redq, config locomotion_cql, 250k offline steps, reward scale 1 / bias 0).
# Stage 2: WSRL fine-tuning (SAC, locomotion_wsrl, utd 4, batch 1024, warmup 5000, no offline data retention),
#          10 x 414,720 online env steps (loop counter starts at the resumed 250,000); snapshots every 414,720.
# BL_STOP_K=k: stop after k x 414,720 online steps (a full resume state is saved at every snapshot).
# BL_RESUME_EVERY=n: also save a resume state every n steps (multiple of 240; for wall-time-limited clusters).
# BL_RESUME=1: continue stage 2 in RUNDIR from its newest resume state (same command otherwise).
set -eu
SEED=$1; RUNDIR=$(realpath -m "$2")
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
PY=$PY_WSRL
OFF=${WSRL_OFFLINE_STEPS:-250000}  # official 250k; override only for smoke tests
mkdir -p "$RUNDIR"; cd $ROOT/ext/wsrl
export PYTHONPATH=$ROOT:$ROOT/ext/wsrl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 WANDB_MODE=disabled \
  XLA_PYTHON_CLIENT_PREALLOCATE=false BLIND_SIM_LOG=$RUNDIR/sim_server.log
if ! ls -d "$RUNDIR"/pretrain/wsrl/*/checkpoint_$OFF >/dev/null 2>&1; then
  $PY -u finetune.py --agent calql --config experiments/configs/train_config.py:locomotion_cql --use_redq \
    --env BlindInsertion-v0 --pool_path $POOL --reward_scale 1.0 --reward_bias 0.0 \
    --num_offline_steps $OFF --num_online_steps 0 --seed $SEED --save_dir "$RUNDIR/pretrain" --debug ${WSRL_PRETRAIN_EXTRA:-}
fi
N_CK=$(ls -d "$RUNDIR"/pretrain/wsrl/*/checkpoint_$OFF | wc -l)
[[ "$N_CK" == 1 ]] || { echo "expected exactly one pre-training checkpoint, found $N_CK"; exit 1; }
EXTRA=()
if [[ "${BL_RESUME:-0}" == 1 ]]; then
  ls -d "$RUNDIR"/finetune/resume/state_* >/dev/null 2>&1 || { echo "BL_RESUME=1 but no resume state in $RUNDIR/finetune"; exit 1; }
  EXTRA+=(--resume_run)
elif [[ -d "$RUNDIR/finetune" ]]; then echo "$RUNDIR/finetune exists: use a new run directory (or BL_RESUME=1)"; exit 1; fi
[[ -n "${BL_RESUME_EVERY:-}" ]] && EXTRA+=(--resume_every $BL_RESUME_EVERY)
[[ -n "${BL_STOP_K:-}" ]] && EXTRA+=(--stop_at $(( BL_STOP_K * ONE_X )))
CK=$(ls -d "$RUNDIR"/pretrain/wsrl/*/checkpoint_$OFF | head -1)
[[ -n "$CK" ]] || { echo "no pre-training checkpoint"; exit 1; }
echo "resume from $CK"
exec $PY -u finetune.py --agent sac --config experiments/configs/train_config.py:locomotion_wsrl \
  --env BlindInsertion-v0 --pool_path $POOL --reward_scale 1.0 --reward_bias 0.0 \
  --num_offline_steps $OFF --num_online_steps $(( 10 * ONE_X )) --milestone_every $ONE_X --utd 4 --batch_size 1024 --warmup_steps 5000 \
  --resume_path $CK --seed $SEED --save_dir $RUNDIR/finetune --debug "${EXTRA[@]}" "${@:3}"
