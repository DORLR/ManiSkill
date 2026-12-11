#!/bin/bash
#SBATCH --account=rrg-cglee
#SBATCH --gpus-per-node=1
#SBATCH --time=12:00:00
#SBATCH --job-name=bl_eval
#SBATCH --output=/scratch/%u/bl_runs/slurm/%x-%j.out
# Locked evaluation (HANDOFF) of controllers on one Trillium job (1 H100 + 24 cores).
#   sbatch eval_locked.sbatch TAG main|stress name=spec [name=spec ...]
# main:   --suites test test_inj unseen_f unseen_g
# stress: --clearance-mm 0.25 and 0.15 (test test_inj unseen_f), --grasp-pitch-jitter-deg 5 --grasp-pos-jitter-mm 3
#         (test test_inj). All with --allow-test --seed 20261208. Outputs are never overwritten.
set -eu
TAG=$1; MODE=$2; shift 2
source /project/rrg-cglee/qingxin/bi2/baselines/alliance/env_trillium.sh
cd $BL_ROOT
OUT=$BL_RUNS/evals; mkdir -p $OUT
CT=(); for c in "$@"; do CT+=(--ctrl "$c"); done
run() { local o=$OUT/${TAG}_$1.json; shift
  [[ -e $o ]] && { echo "exists, skipped: $o"; return 0; }
  $BLIND_SIM_PY scripts/v2_eval_cadfree.py --allow-test --seed 20261208 --workers 24 --vk-icd $BL_ROOT/egl_nvidia_icd.json \
    "${CT[@]}" --out $o "$@"; }
nvidia-smi --query-gpu=name --format=csv,noheader || true
if [[ $MODE == main ]]; then
  run main --suites test test_inj unseen_f unseen_g
else
  run c025 --suites test test_inj unseen_f --clearance-mm 0.25
  run c015 --suites test test_inj unseen_f --clearance-mm 0.15
  run jitter --suites test test_inj --grasp-pitch-jitter-deg 5 --grasp-pos-jitter-mm 3
fi
