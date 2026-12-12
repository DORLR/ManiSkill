#!/bin/bash
#SBATCH --account=def-cglee
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --job-name=bl_tdmpc2_speed
#SBATCH --output=%x-%j.out
# TD-MPC2 speed on one H100 (official settings, 8,640 env steps = steps=8639) to decide whether 10x fits Fir's 7-day limit.
set -eu
source /project/def-cglee/qingxin/bi2/baselines/alliance/env_fir.sh
OUT=/project/def-cglee/qingxin/bl_runs/speed_tdmpc2_$SLURM_JOB_ID
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$BL_ROOT/baselines/run_tdmpc2.sh 0 $OUT steps=8639 milestone_every=2880
