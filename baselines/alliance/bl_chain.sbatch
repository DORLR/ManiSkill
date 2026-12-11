#!/bin/bash
#SBATCH --time=24:00:00
#SBATCH --job-name=bl_chain
#SBATCH --output=/scratch/%u/bl_runs/slurm/%x-%j.out
# RLPD / WSRL / TD-MPC2 on an Alliance cluster (Trillium or Fir) as a chain of 24 h jobs using the resume states.
#   sbatch $BL_SBATCH_OPTS --export=ALL bl_chain.sbatch rlpd|wsrl SEED [NAME]
# BL_SBATCH_OPTS (account, GPU, CPUs, memory) is exported and reused for the successor job. BL_STOP_K and
# BL_RESUME_EVERY (default 48,000 steps = 200 episodes) are passed to the launcher. Each job first queues its
# successor (afterany); a job that finds RUNDIR/DONE exits at once; an error (not the planned stop) writes
# RUNDIR/FAILED and ends the chain. A job that ends before the first resume state moves its partial
# directory aside (never deletes) and the next job starts fresh.
set -eu
ALG=$1; SEED=$2; NAME=${3:-${ALG}_s$SEED}
[[ ${BL_CHAIN:-1} == 0 || -n "${BL_SBATCH_OPTS:-}" ]] || { echo "BL_SBATCH_OPTS must be set (and exported) for the successor jobs"; exit 1; }
export BL_SBATCH_OPTS=${BL_SBATCH_OPTS:-}
if [[ -d /project/rrg-cglee/qingxin/bi2 ]]; then source /project/rrg-cglee/qingxin/bi2/baselines/alliance/env_trillium.sh
else source /project/def-cglee/qingxin/bi2/baselines/alliance/env_fir.sh; fi
export BL_RESUME_EVERY=${BL_RESUME_EVERY:-48000}
RUNDIR=$BL_RUNS/$NAME
if [[ -f $RUNDIR/DONE ]]; then echo "$RUNDIR/DONE exists: nothing to do"; exit 0; fi
if [[ -f $RUNDIR/FAILED ]]; then echo "$RUNDIR/FAILED exists: fix and remove it first"; exit 1; fi
case $ALG in
  rlpd) STATES="$RUNDIR/*/resume/state_*"; PARTIAL=$RUNDIR ;;
  wsrl) STATES="$RUNDIR/finetune/resume/state_*"; PARTIAL=$RUNDIR/finetune ;;  # keep the Cal-QL pre-training
  tdmpc2) STATES="$RUNDIR/logs/blind-insert/$SEED/dreamin_s$SEED/resume/state_*"; PARTIAL=$RUNDIR ;;
  *) echo "unknown $ALG"; exit 1 ;;
esac
newest() { ls -d $STATES 2>/dev/null | sed 's/.*state_//' | sort -n | tail -n 1; }
if compgen -G "$STATES" > /dev/null; then RES=1
else
  RES=0
  if [[ -e $PARTIAL && -n "$(ls -A $PARTIAL 2>/dev/null)" ]]; then mv $PARTIAL $PARTIAL.partial_$SLURM_JOB_ID; fi
fi
mkdir -p $RUNDIR
NEXT=none
if [[ ${BL_CHAIN:-1} == 1 ]]; then
  for try in 1 2 3; do
    NEXT=$(sbatch --parsable $BL_SBATCH_OPTS --export=ALL --dependency=afterany:$SLURM_JOB_ID \
      $BL_ROOT/baselines/alliance/bl_chain.sbatch $ALG $SEED $NAME) && break
    NEXT=none; sleep 60
  done
fi
echo "job $SLURM_JOB_ID on $(hostname) $(date): $ALG seed $SEED resume=$RES successor=$NEXT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
BEFORE=$(newest); TO=${BL_TIMEOUT:-$(( 23 * 3600 + 40 * 60 ))}; T0=$(date +%s)
set +e
BL_RESUME=$RES timeout -s INT --kill-after=600 $TO \
  $BL_ROOT/baselines/run_$ALG.sh $SEED $RUNDIR ${BL_EXTRA_ARGS:-} >> $RUNDIR.log 2>&1
rc=$?
set -e
EL=$(( $(date +%s) - T0 )); AFTER=$(newest)
echo "run_$ALG rc=$rc after ${EL}s, newest resume state ${BEFORE:-none} -> ${AFTER:-none} $(date)"
if [[ $rc == 0 ]]; then
  touch $RUNDIR/DONE; [[ $NEXT == none ]] || scancel $NEXT
elif [[ ( $rc == 124 || $rc == 137 ) && $EL -ge $TO ]]; then
  if [[ "${AFTER:-none}" == "${BEFORE:-none}" ]]; then  # a whole job without a new state: do not loop
    echo "no progress in job $SLURM_JOB_ID (rc=$rc)" > $RUNDIR/FAILED; [[ $NEXT == none ]] || scancel $NEXT; exit 1
  fi
else
  echo "rc=$rc job $SLURM_JOB_ID" > $RUNDIR/FAILED; [[ $NEXT == none ]] || scancel $NEXT; exit $rc
fi
