#!/bin/bash
#SBATCH --account=rrg-cglee
#SBATCH --gpus-per-node=1
#SBATCH --time=24:00:00
#SBATCH --job-name=bl_dv3
#SBATCH --output=/scratch/%u/bl_runs/slurm/%x-%j.out
# Official DreamerV3, 10x, 16 envs, as a chain of 24 h jobs (official checkpoint/resume from LOGDIR, saved every
# 15 min). Usage: sbatch dv3_chain.sbatch SEED [LOGDIR_NAME]. Each job first queues its successor (afterany); a job
# that finds LOGDIR/DONE exits at once; an error (not the planned timeout) writes LOGDIR/FAILED and ends the chain.
# Smoke/testing: DV3_CHAIN=0 (no successor), DV3_TIMEOUT=seconds, DV3_EXTRA='STEPS', BL_DV3_MILESTONES=a,b. The run stops itself 20 min before the wall time (SIGINT).
set -eu
SEED=$1; NAME=${2:-dv3_s$SEED}
if [[ -d /project/rrg-cglee/qingxin/bi2 ]]; then source /project/rrg-cglee/qingxin/bi2/baselines/alliance/env_trillium.sh
else source /project/def-cglee/qingxin/bi2/baselines/alliance/env_fir.sh; fi  # Fir: pass --account=def-cglee etc. on the command line
LOGDIR=$BL_RUNS/$NAME
if [[ -f $LOGDIR/DONE ]]; then echo "$LOGDIR/DONE exists: nothing to do"; exit 0; fi
if [[ -f $LOGDIR/FAILED ]]; then echo "$LOGDIR/FAILED exists: fix and remove it first"; exit 1; fi
mkdir -p $LOGDIR
NEXT=none
if [[ ${DV3_CHAIN:-1} == 1 ]]; then
  for try in 1 2 3; do
    NEXT=$(sbatch --parsable --export=ALL --dependency=afterany:$SLURM_JOB_ID $BL_ROOT/baselines/alliance/dv3_chain.sbatch $SEED $NAME) && break
    NEXT=none; sleep 60
  done
fi
echo "job $SLURM_JOB_ID on $(hostname) $(date); successor $NEXT"; nvidia-smi --query-gpu=name --format=csv,noheader || true
BEFORE=$(cat $LOGDIR/ckpt/latest 2>/dev/null || echo none); TO=${DV3_TIMEOUT:-$(( 23 * 3600 + 40 * 60 ))}; T0=$(date +%s)
set +e
timeout -s INT --kill-after=600 $TO $BL_ROOT/baselines/run_dv3.sh $SEED $LOGDIR 16 ${DV3_EXTRA:-}
rc=$?
set -e
EL=$(( $(date +%s) - T0 )); AFTER=$(cat $LOGDIR/ckpt/latest 2>/dev/null || echo none)
echo "run_dv3 rc=$rc after ${EL}s, checkpoint $BEFORE -> $AFTER $(date)"
if [[ $rc == 0 ]]; then
  touch $LOGDIR/DONE; [[ $NEXT == none ]] || scancel $NEXT
elif [[ ( $rc == 124 || $rc == 137 ) && $EL -ge $TO ]]; then
  if [[ "$AFTER" == "$BEFORE" ]]; then
    echo "no progress in job $SLURM_JOB_ID (rc=$rc)" > $LOGDIR/FAILED; [[ $NEXT == none ]] || scancel $NEXT; exit 1
  fi
else  # not the planned stop: do not loop on an error
  echo "rc=$rc job $SLURM_JOB_ID" > $LOGDIR/FAILED; [[ $NEXT == none ]] || scancel $NEXT; exit $rc
fi
