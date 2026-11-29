#!/bin/bash
# Submit one job of the Trillium learner chain (trillium_learner.sh; 2026-11-29: training moves to Trillium, the
# collection stays on rs2). Run on a Trillium login node (ssh trillium-gpu); Trillium refuses it from a compute job
# (smoke 2026-11-29), so the chain is queued by trillium_queue.sh, which calls this script (a job's own try is harmless):
#   bash <launcher dir>/trillium_submit.sh <run name> <pool name> [extra sbatch options, e.g. --dependency=afterany:123]
# <launcher dir> = the folder of this script and trillium_learner.sh / trillium_lib.py on Trillium (a copy of this
# tree's scripts/automate, e.g. $SCRATCH/automate/launcher/<commit>); the job gets it as its third argument (Slurm runs
# a copy of the batch script, so the script cannot find its own folder).
# Resources (whole node): partition compute_full_node, 1 node, 4 GPUs (H100 80 GB), 96 CPUs, 24 h, account rrg-cglee;
# --signal=B:USR1@900 (15 min before the time limit Slurm sends USR1 to the batch shell, which forwards it to the
# python ranks: train_wm320's GracefulStopper saves last.pt at the next step and every rank stops). Output:
# $SCRATCH/automate/slurm/am_learn_<run>_<job id>.out. Prints sbatch's output ("Submitted batch job <id>").
# --no-requeue: a failed node never restarts a job behind the chain's back (the chain's own successor resumes).
# Guard (unless a dependency option is given: --dependency=X, --dependency X, -d X, -dX, i.e. a chain job submitting its
# successor): refused when a job named am_learn_<run> is PENDING, CONFIGURING, RUNNING or COMPLETING, or <run>/alive is younger than
# 3 min and not stamped "ended" (a manual submission right after a job); a failing or missing squeue (TL_SQUEUE,
# default /opt/slurm/bin/squeue) refuses (never submits blind). To end the chain: write <run>/STOP (only STOP ends it; scancel of a running job does not, its
# successor is queued with afterany), then scancel the pending job.
# TL_SBATCH (default /opt/slurm/bin/sbatch) and TL_GPUS (default --gpus-per-node=4) override defaults for tests or
# another GPU request syntax; they act in the submitting shell only (jobs run with --export=NONE).
set -u
[ $# -ge 2 ] || { echo "usage: bash trillium_submit.sh <run name> <pool name> [sbatch options...]"; exit 2; }
RUN_NAME=$1; POOL_NAME=$2; shift 2
[[ "$RUN_NAME" =~ ^[A-Za-z0-9_.-]+$ ]] && [[ "$POOL_NAME" =~ ^[A-Za-z0-9_.-]+$ ]] ||
  { echo "refused: run / pool names must be [A-Za-z0-9_.-]+"; exit 2; }
HERE=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)
BASE=${TL_BASE:-$SCRATCH/automate}
mkdir -p "$BASE/slurm" || exit 1
dep=""
for a in "$@"; do case "$a" in --dependency|--dependency=*|-d|-d?*) dep=1 ;; esac; done
SQUEUE=${TL_SQUEUE:-/opt/slurm/bin/squeue}
if [ -z "$dep" ]; then                                  # header: the guard of a first / manual submission
  [ -x "$SQUEUE" ] || { echo "refused: squeue $SQUEUE is not executable: not submitting blind"; exit 3; }
  q=$(timeout -k 5 60 "$SQUEUE" -h -u "${USER:-$(id -un)}" -n "am_learn_$RUN_NAME" -t PENDING,CONFIGURING,RUNNING,COMPLETING -o %i 2>&1) ||
    { echo "refused: squeue failed ($q): not submitting blind"; exit 3; }
  q=$(echo "$q" | grep -E '^[0-9]+$' | tr '\n' ' ')
  [ -z "$q" ] || { echo "refused: a job am_learn_$RUN_NAME is already pending, configuring, running or completing ($q)"; exit 3; }
  al=$BASE/runs/$RUN_NAME/alive
  if [ -f "$al" ] && ! grep -q ' ended' "$al" && [ $(( $(date +%s) - $(stat -c %Y "$al") )) -lt 180 ]; then
    echo "refused: $al is younger than 3 min ($(cat "$al"))"; exit 3
  fi
fi
SB=${TL_SBATCH:-/opt/slurm/bin/sbatch}
exec "$SB" --export=NONE --get-user-env --account=rrg-cglee --partition=compute_full_node --nodes=1 --ntasks=1 \
  --cpus-per-task=96 ${TL_GPUS:---gpus-per-node=4} --time=24:00:00 --signal=B:USR1@900 --no-requeue \
  --job-name="am_learn_$RUN_NAME" --output="$BASE/slurm/am_learn_${RUN_NAME}_%j.out" "$@" \
  "$HERE/trillium_learner.sh" "$RUN_NAME" "$POOL_NAME" "$HERE"
