#!/bin/bash
#SBATCH --account=rrg-cglee
#SBATCH --partition=compute_s4h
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
source /project/rrg-cglee/qingxin/bi2/baselines/alliance/env_trillium.sh
LOGDIR=$BL_RUNS/$NAME
if [[ -f $LOGDIR/DONE ]]; then echo "$LOGDIR/DONE exists: nothing to do"; exit 0; fi
if [[ -f $LOGDIR/FAILED ]]; then echo "$LOGDIR/FAILED exists: fix and remove it first"; exit 1; fi
mkdir -p $LOGDIR
NEXT=none
if [[ ${DV3_CHAIN:-1} == 1 ]]; then
  NEXT=$(sbatch --parsable --dependency=afterany:$SLURM_JOB_ID $BL_ROOT/baselines/alliance/dv3_chain.sbatch $SEED $NAME)
fi
echo "job $SLURM_JOB_ID on $(hostname) $(date); successor $NEXT"; nvidia-smi --query-gpu=name --format=csv,noheader
set +e
timeout -s INT --kill-after=600 ${DV3_TIMEOUT:-$(( 23 * 3600 + 40 * 60 ))} $BL_ROOT/baselines/run_dv3.sh $SEED $LOGDIR 16 ${DV3_EXTRA:-}
rc=$?
set -e
echo "run_dv3 rc=$rc $(date)"
if [[ $rc == 0 ]]; then
  touch $LOGDIR/DONE; [[ $NEXT == none ]] || scancel $NEXT
elif [[ $rc != 124 ]]; then  # not the planned stop: do not loop on an error
  echo "rc=$rc job $SLURM_JOB_ID" > $LOGDIR/FAILED; [[ $NEXT == none ]] || scancel $NEXT; exit $rc
fi
