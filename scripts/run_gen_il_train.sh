#!/usr/bin/env bash
# Pure-GPU Offline Generative IL Training: 3-Seed Diffusion Policy (DM) + 3-Seed Flow Matching Policy (FM)
# Zero Vulkan workers, zero PhysX, zero online steps; strictly 72 successful offline train trajectories (22,580 transitions).
set -euo pipefail

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

ROOT="/root/autodl-tmp/blind_insertion"
PY="/root/miniconda3/envs/wmins/bin/python"
cd "$ROOT"
mkdir -p logs runs results

exec 9>logs/.gen_il_train.lock
if ! flock -n 9; then
    echo "[GEN-IL-TRAIN] ERROR: Another run_gen_il_train.sh instance is already running."
    exit 1
fi

trap '' HUP
STATUS_FILE="logs/gen_il_train_status.tsv"
if [ ! -f "$STATUS_FILE" ]; then
    printf "timestamp\tstep\tstatus\texit_code\telapsed_s\n" > "$STATUS_FILE"
fi

record_status() {
    printf "%s\t%s\t%s\t%s\t%s\n" "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$1" "$2" "$3" "$4" >> "$STATUS_FILE"
}

check_gen_complete() {
    local rdir="$1" expected_method="$2" expected_seed="$3"
    [ -s "${rdir}/config.json" ] && [ -s "${rdir}/metrics.jsonl" ] && [ -s "${rdir}/run_summary.json" ] || return 1
    local r
    for r in {0..17}; do
        [ -s "${rdir}/ckpt_r${r}.pt" ] || return 1
    done
    "$PY" - "$rdir" "$expected_method" "$expected_seed" << 'PY'
import json, sys
from pathlib import Path
rdir = Path(sys.argv[1])
exp_method = sys.argv[2]
exp_seed = int(sys.argv[3])
try:
    cfg = json.loads((rdir / "config.json").read_text(encoding="utf-8"))
    assert cfg.get("method") == exp_method
    assert int(cfg.get("seed", -1)) == exp_seed
    assert int(cfg.get("rounds", -1)) == 18
    assert int(cfg.get("n_train_trajs", -1)) == 72
    assert int(cfg.get("n_train_transitions", -1)) == 22580
    rows = [json.loads(l) for l in (rdir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rounds = [int(x.get("round", -1)) for x in rows if x.get("stage") == "round"]
    assert rounds == list(range(18)), f"Expected 0..17, got {rounds}"
except Exception:
    sys.exit(1)
PY
}

echo "================================================================"
echo "[GEN-IL-TRAIN] Started at $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
echo "================================================================"

for method in dm fm; do
    if [ "$method" = "dm" ]; then
        INF_STEPS=16
    else
        # 8 midpoint RK2 steps = 16 NFEs (exact compute parity with 16-step DDIM)
        INF_STEPS=8
    fi
    for s in 0 1 2; do
        rdir="runs/il_${method}_s${s}"
        step="train_il_${method}_s${s}"
        if check_gen_complete "$rdir" "$method" "$s"; then
            echo "[GEN-IL-TRAIN] SKIP already complete: ${rdir}"
            record_status "$step" "SKIP_VALID" 0 0
            continue
        fi
        t0=$(date +%s)
        echo "[STEP START] ${step} @ $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
        set +e
        env PYTHONUNBUFFERED=1 "$PY" scripts/train_gen_il.py \
            --method "$method" \
            --states data/merged_train_states.npz \
            --cam-bank data/cam_eps_bank.npz \
            --split data/split.json \
            --out "$rdir" \
            --seed "$s" \
            --rounds 18 \
            --steps-per-round 500 \
            --batch-size 256 \
            --lr 3e-4 \
            --weight-decay 1e-4 \
            --ema-decay 0.995 \
            --chunk-horizon 8 \
            --n-action-steps 4 \
            --cond-dim 256 \
            --noise-steps 100 \
            --inference-steps "$INF_STEPS" \
            --emp-cam-prob 0.50
        rc=$?
        set -e
        dt=$(( $(date +%s) - t0 ))
        if [ "$rc" -eq 0 ] && check_gen_complete "$rdir" "$method" "$s"; then
            echo "[STEP PASS ] ${step} (${dt}s)"
            record_status "$step" "PASS" 0 "$dt"
        else
            echo "[STEP FAIL ] ${step} (rc=${rc}, ${dt}s)"
            record_status "$step" "FAIL" "${rc:-1}" "$dt"
            exit 1
        fi
    done
done

echo "[GEN-IL-TRAIN] ALL 6 RUNS COMPLETE @ $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
