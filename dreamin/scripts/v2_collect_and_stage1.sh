#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd /root/autodl-tmp/blind_insertion_v2
PY="/root/miniconda3/envs/wmins/bin/python"
echo "[CHAIN] $(date +%F_%T) Starting 100% fresh v2 offline physics collection (24 workers)..."
"$PY" scripts/v2_collect_offline_wm.py --workers 24 --out data_v2/v2_train_states.npz > logs_v2/collect_v2_offline.log 2>&1
echo "[CHAIN] $(date +%F_%T) Collection DONE; launching Stage 1..."
bash scripts/v2_run_stage1.sh > logs_v2/stage1_master.log 2>&1
echo "[CHAIN] $(date +%F_%T) Stage 1 DONE."
