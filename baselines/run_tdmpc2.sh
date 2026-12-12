#!/bin/bash
# Official TD-MPC2 (332f19e) on the DreamIn v2 task. Usage: run_tdmpc2.sh SEED RUNDIR
# steps=10x-1: the loop runs steps+1 env steps -> 10 x 414,720 real steps; snapshots every 414,720 (k=1..10). model_size=5 (README default).
# HANDOFF 32: also agent-only snapshots every 23,040 env steps (one DreamIn round) up to 1x (18 dev-selection candidates).
# HANDOFF 31 P5: buffer_size=4,319,360 (official knob) = 1280 pool episodes x 121 rows + 17,280 online episodes x 241 rows,
# so the pool is never evicted (as for DreamerV3 and RLPD). P6: wandb in offline mode (files under the work dir).
# BL_STOP_K=k: stop after k x 414,720 steps (a full resume state is saved at every snapshot).
# BL_RESUME_EVERY=n: also save a resume state every n steps (multiple of 240; for wall-time-limited clusters).
# BL_RESUME=1: continue the run in RUNDIR from its newest resume state (same command otherwise).
# All outputs (models/, resume/, eval.csv) go to RUNDIR/logs/blind-insert/SEED/dreamin_sSEED: TD-MPC2 derives its work
# dir from the launch directory (always RUNDIR), so a resumed run writes into the same model dir. Hydra's own
# metadata goes to a new RUNDIR/outputs/<date>/<time> per launch (nothing reads it).
set -eu
SEED=$1; RUNDIR=$(realpath -m "$2")
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
# never mix two runs in one directory (snapshots of an earlier run would be overwritten or refused hours later)
EXTRA=()
if [[ "${BL_RESUME:-0}" == 1 ]]; then
  ls -d "$RUNDIR"/logs/blind-insert/"$SEED"/dreamin_s"$SEED"/resume/state_* >/dev/null 2>&1 \
    || { echo "BL_RESUME=1 but no resume state in $RUNDIR"; exit 1; }
  EXTRA+=(resume=true)
elif [[ -d "$RUNDIR" && -n "$(ls -A "$RUNDIR" 2>/dev/null)" ]]; then echo "$RUNDIR is not empty: use a new run directory"; exit 1; fi
[[ -n "${BL_RESUME_EVERY:-}" ]] && EXTRA+=(resume_every=$BL_RESUME_EVERY)
[[ -n "${BL_STOP_K:-}" ]] && EXTRA+=(stop_at=$(( BL_STOP_K * ONE_X )))
mkdir -p "$RUNDIR"; bl_record_norm "$RUNDIR"; cd "$RUNDIR"
export PYTHONPATH=$ROOT OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIND_SIM_LOG=$RUNDIR/sim_server.log WANDB_MODE=offline WANDB_SILENT=true WANDB_CONSOLE=off WANDB__DISABLE_STATS=true
exec "$PY_TDMPC2" -u $ROOT/ext/tdmpc2/tdmpc2/train.py \
  task=blind-insert model_size=5 steps=$(( 10 * ONE_X - 1 )) milestone_every=$ONE_X snapshot_every=$SNAP snapshot_until=$ONE_X seed=$SEED exp_name=dreamin_s$SEED \
  prefill=$POOL buffer_size=4319360 \
  enable_wandb=true wandb_project=dreamin_v2_baselines wandb_entity=offline save_video=false "${EXTRA[@]}" "${@:3}"
