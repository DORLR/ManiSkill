#!/bin/bash
# Official RLPD (c90fd4b), README Adroit command (HANDOFF 31 P2: backup_entropy False, 3x256; the locomotion setting
# "always results in worse performance", paper Fig. 8). Usage: run_rlpd.sh SEED RUNDIR
# max_steps=10x-1: the loop runs max_steps+1 env steps -> 10 x 414,720 real steps; snapshots every 414,720 (k=1..10).
# HANDOFF 32: also agent-only snapshots every 23,040 env steps (one DreamIn round) up to 1x (18 dev-selection candidates).
# BL_STOP_K=k: stop after k x 414,720 steps (a full resume state is saved at every snapshot).
# BL_RESUME_EVERY=n: also save a resume state every n steps (multiple of 240; for wall-time-limited clusters).
# BL_RESUME=1: continue the run in RUNDIR from its newest resume state (same command otherwise).
set -eu
SEED=$1; RUNDIR=$(realpath -m "$2")
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
# never mix two runs in one directory (snapshots of an earlier run would be overwritten or refused hours later)
EXTRA=()
if [[ "${BL_RESUME:-0}" == 1 ]]; then
  ls -d "$RUNDIR"/*/resume/state_* >/dev/null 2>&1 || { echo "BL_RESUME=1 but no resume state in $RUNDIR"; exit 1; }
  EXTRA+=(--resume=True)
elif [[ -d "$RUNDIR" && -n "$(ls -A "$RUNDIR" 2>/dev/null)" ]]; then echo "$RUNDIR is not empty: use a new run directory"; exit 1; fi
[[ -n "${BL_RESUME_EVERY:-}" ]] && EXTRA+=(--resume_every=$BL_RESUME_EVERY)
[[ -n "${BL_STOP_K:-}" ]] && EXTRA+=(--stop_at=$(( BL_STOP_K * ONE_X )))
mkdir -p "$RUNDIR"; bl_record_norm "$RUNDIR"; cd $ROOT/ext/rlpd
export PYTHONPATH=$ROOT:$ROOT/ext/rlpd OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 WANDB_MODE=offline WANDB_DIR=$RUNDIR WANDB_SILENT=true WANDB_CONSOLE=off WANDB__DISABLE_STATS=true \
  XLA_PYTHON_CLIENT_PREALLOCATE=false BLIND_SIM_LOG=$RUNDIR/sim_server.log  # P6: wandb offline files in RUNDIR/wandb
exec "$PY_RLPD" -u train_finetuning.py \
  --env_name=BlindInsertion-v0 --pool_path=$POOL \
  --config=configs/rlpd_config.py --config.backup_entropy=False --config.hidden_dims="(256, 256, 256)" --utd_ratio=20 --start_training=5000 --max_steps=$(( 10 * ONE_X - 1 )) --milestone_every=$ONE_X --snapshot_every=$SNAP --snapshot_until=$ONE_X \
  --seed=$SEED --log_dir=$RUNDIR --checkpoint_model=True --tqdm=False "${EXTRA[@]}" "${@:3}"
