#!/bin/bash
#SBATCH --account=rrg-cglee
#SBATCH --gpus-per-node=1
#SBATCH --time=01:00:00
#SBATCH --job-name=bl_eval_equiv
#SBATCH --output=/scratch/%u/bl_runs/slurm/%x-%j.out
# Per-episode equivalence of the locked evaluator on Trillium vs the AutoDL container (same command, dev subset).
set -eu
source /project/rrg-cglee/qingxin/bi2/baselines/alliance/env_trillium.sh
cd $BL_ROOT
nvidia-smi --query-gpu=name --format=csv,noheader || true
$BLIND_SIM_PY scripts/v2_eval_cadfree.py --suites dev dev_inj --limit 12 --workers 12 --seed 20261208 \
  --vk-icd $BL_ROOT/egl_nvidia_icd.json \
  --ctrl straight=straight_push --ctrl dreamin=runs_v2_cadfree/cat_ar_mp03_s1/ckpt_r17.pt \
  --out $BL_RUNS/eval_equiv_$SLURM_JOB_ID.json
