#!/bin/bash
#SBATCH --account=def-cglee
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --job-name=bl_eval_equiv
#SBATCH --output=%x-%j.out
# Per-episode equivalence of the locked evaluator on Fir vs the AutoDL container (same command, dev suite subset).
set -eu
source /project/def-cglee/qingxin/bi2/baselines/alliance/env_fir.sh
cd $BL_ROOT
OUT=/project/def-cglee/qingxin/bl_runs/eval_equiv_$SLURM_JOB_ID.json
$BLIND_SIM_PY scripts/v2_eval_cadfree.py --suites dev dev_inj --limit 12 --workers 6 --seed 20261208 \
  --ctrl straight=straight_push --ctrl dreamin=runs_v2_cadfree/cat_ar_mp03_s1/ckpt_r17.pt --out $OUT
