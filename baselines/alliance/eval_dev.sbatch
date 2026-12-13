#!/bin/bash
#SBATCH --account=rrg-cglee
#SBATCH --gpus-per-node=1
#SBATCH --time=08:00:00
#SBATCH --job-name=bl_evaldev
#SBATCH --output=/scratch/%u/bl_runs/slurm/%x-%j.out
# Dev-split evaluation (dev + dev_inj, seed 20261208, default flags as DreamIn's v2_run_stage1.sh) of controllers on
# one Trillium GPU job (1 H100 + 24 cores); used for diagnostics / dev selection only (no test suites).
#   sbatch eval_dev.sbatch TAG name=spec [name=spec ...] | @LISTFILE (one name=spec per line)
#   output: $BL_RUNS/evals/dev_TAG.json (never overwritten)
set -eu
TAG=$1; shift
source /project/rrg-cglee/qingxin/bi2/baselines/alliance/env_trillium.sh
cd $BL_ROOT
OUT=$BL_RUNS/evals; mkdir -p $OUT; o=$OUT/dev_$TAG.json
[[ -e $o ]] && { echo "exists, skipped: $o"; exit 0; }
CT=()
for c in "$@"; do
  if [[ $c == @* ]]; then while read -r l; do [[ -n $l ]] && CT+=(--ctrl "$l"); done < "${c#@}"; else CT+=(--ctrl "$c"); fi
done
echo "${#CT[@]} args: ${CT[*]}"
nvidia-smi --query-gpu=name --format=csv,noheader || true
$BLIND_SIM_PY scripts/v2_eval_cadfree.py --seed 20261208 --workers 24 --vk-icd $BL_ROOT/egl_nvidia_icd.json \
  "${CT[@]}" --suites dev dev_inj --out $o
