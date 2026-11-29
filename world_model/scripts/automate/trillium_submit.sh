#!/bin/bash
# Submit one job of the Trillium learner chain (trillium_learner.sh; 2026-11-29: training moves to Trillium, the
# collection stays on rs2). Run on a Trillium login node (ssh trillium-gpu), or from inside a chain job (its successor):
#   bash <launcher dir>/trillium_submit.sh <run name> <pool name> [extra sbatch options, e.g. --dependency=afterany:123]
# <launcher dir> = the folder of this script and trillium_learner.sh / trillium_lib.py on Trillium (a copy of this
# tree's scripts/automate, e.g. $SCRATCH/automate/launcher/<commit>); the job gets it as its third argument (Slurm runs
# a copy of the batch script, so the script cannot find its own folder).
# Resources (whole node): partition compute_full_node, 1 node, 4 GPUs (H100 80 GB), 96 CPUs, 24 h, account rrg-cglee;
# --signal=B:USR1@900 (15 min before the time limit Slurm sends USR1 to the batch shell, which forwards it to the
# python ranks: train_wm320's GracefulStopper saves last.pt at the next step and every rank stops). Output:
# $SCRATCH/automate/slurm/am_learn_<run>_<job id>.out. Prints sbatch's output ("Submitted batch job <id>").
# TL_SBATCH (default /opt/slurm/bin/sbatch) and TL_GPUS (default --gpus-per-node=4) can be overridden (tests; another
# GPU request syntax).
set -u
[ $# -ge 2 ] || { echo "usage: bash trillium_submit.sh <run name> <pool name> [sbatch options...]"; exit 2; }
RUN_NAME=$1; POOL_NAME=$2; shift 2
[[ "$RUN_NAME" =~ ^[A-Za-z0-9_.-]+$ ]] && [[ "$POOL_NAME" =~ ^[A-Za-z0-9_.-]+$ ]] ||
  { echo "refused: run / pool names must be [A-Za-z0-9_.-]+"; exit 2; }
HERE=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)
BASE=${TL_BASE:-$SCRATCH/automate}
mkdir -p "$BASE/slurm" || exit 1
SB=${TL_SBATCH:-/opt/slurm/bin/sbatch}
exec "$SB" --export=NONE --get-user-env --account=rrg-cglee --partition=compute_full_node --nodes=1 --ntasks=1 \
  --cpus-per-task=96 ${TL_GPUS:---gpus-per-node=4} --time=24:00:00 --signal=B:USR1@900 \
  --job-name="am_learn_$RUN_NAME" --output="$BASE/slurm/am_learn_${RUN_NAME}_%j.out" "$@" \
  "$HERE/trillium_learner.sh" "$RUN_NAME" "$POOL_NAME" "$HERE"
