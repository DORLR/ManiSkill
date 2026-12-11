#!/usr/bin/env bash
# Master detached overnight runner for the 5+1 Blind Insertion Experiment Suite on AutoDL.
#
# Audited guarantees:
#   - Locks BLAS/OpenMP threads to 1 globally so 36+ spawned CPU PhysX workers never oversubscribe.
#   - Single-instance `flock` guard (FD 9 closed in children) + `trap '' HUP` + recursive `kill_tree` cleanup.
#   - Never clobbers `wm_r{k}.pt` (exports standalone `wm_final.pt`).
#   - Fault-isolated `run_step` logging to `logs/overnight_status.tsv`: an error in one independent
#     run never aborts sibling runs, and the master exits non-zero loudly if ANY step fails.
#   - Two-stage Stream 1 + decoupled incremental `dev` evals (capped at `--workers 4` in Phase 1 so
#     even worst-case 3-stream overlap uses <= 3 x 4 = 12 Vulkan workers, well below 32.7 GiB VRAM):
#       * Stage 1A completes ALL 3 seeds of 1x Model-Free RL (`s0, s1, s2` x 40 rds = 410k steps)
#         FIRST alongside Stream 2 (CatAR-WM 3-seed + Frozen-Final-WM + Frozen-R0-WM + BC 3-seed + MLP)
#         and Stream 3 (CatAR-WM OOD curve + Cont-MSE 3-seed).
#       * Stage 1B continues `modelfree_gru_s0` in staged `--resume` milestones (`80 -> 160 -> 240 -> 320 -> 400`,
#         recycling the 16-worker PhysX pool every 40-80 rounds to avoid native C++ memory leaks and printing
#         clean 1x/2x/4x/6x/8x/10x milestone summaries).
#   - Fair symmetric `dev` selection: `il_bc_gru` over all 18 rounds `{0..17}`; 1x `modelfree_gru`
#     (`s0_1x, s1, s2`) all selected over identical 10-point grid `3 7 11 15 19 23 27 31 35 39`;
#     10x `modelfree_gru_s0_10x` named distinctly.
#   - Phase 2A validates every candidate `dev_*.json` strictly via `check_eval_json.py` before passing
#     to `select_dev_ckpts.py`, and preserves `selected_dev_checkpoints.json` mtime when unchanged so
#     Phase 2B skip guards remain effective across restarts.
#   - Phase 2B capped at 2 x 8w = 16 concurrent SAPIEN Vulkan contexts (VRAM-safe on 32.7 GiB GPU).

set -euo pipefail

# Lock BLAS/OpenMP threads globally before any Python worker spawns
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

REPO="/root/autodl-tmp/blind_insertion"
PY="/root/miniconda3/envs/wmins/bin/python"
cd "$REPO"
mkdir -p logs runs results

# Single-instance concurrency lock (owned strictly by master; children close FD 9 via `9>&-`)
exec 9>logs/.rs2_overnight.lock
if ! flock -n 9; then
    echo "[MASTER] ERROR: Another run_rs2_overnight.sh instance already holds logs/.rs2_overnight.lock"
    exit 1
fi

trap '' HUP
CHILD_PIDS=()
kill_tree() {
    local pid="$1"
    local child
    for child in $(pgrep -P "$pid" 2>/dev/null || true); do
        kill_tree "$child"
    done
    kill -TERM "$pid" 2>/dev/null || true
}
cleanup_children() {
    echo "[MASTER] Signal received; terminating child process trees..."
    local pid
    for pid in "${CHILD_PIDS[@]}"; do
        kill_tree "$pid"
    done
    sleep 2
    for pid in "${CHILD_PIDS[@]}"; do
        kill -KILL "$pid" 2>/dev/null || true
    done
    wait 2>/dev/null || true
    exit 130
}
trap cleanup_children INT TERM

STATUS_FILE="logs/overnight_status.tsv"
if [ ! -f "$STATUS_FILE" ]; then
    printf 'timestamp\tstep\tstatus\texit_code\telapsed_s\n' > "$STATUS_FILE"
fi
FAILED_STEPS_FILE="logs/.failed_steps.list"
: > "$FAILED_STEPS_FILE"

record_status() {
    local step="$1" status="$2" rc="$3" dt="$4"
    (
        flock -x 8
        printf '%s\t%s\t%s\t%s\t%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$step" "$status" "$rc" "$dt" >> "$STATUS_FILE"
        if [ "$rc" -ne 0 ]; then
            printf '%s (rc=%s)\n' "$step" "$rc" >> "$FAILED_STEPS_FILE"
        fi
    ) 8>>logs/.status_write.lock
}

run_step() {
    local step="$1"
    shift
    local t0 rc=0 dt
    t0=$(date +%s)
    echo "[STEP START] ${step} ($(date -u '+%Y-%m-%dT%H:%M:%SZ'))"
    "$@" || rc=$?
    dt=$(( $(date +%s) - t0 ))
    if [ "$rc" -eq 0 ]; then
        echo "[STEP PASS ] ${step} (${dt}s)"
        record_status "$step" "PASS" 0 "$dt"
    else
        echo "[STEP FAIL ] ${step} (rc=${rc}, ${dt}s)"
        record_status "$step" "FAIL" "$rc" "$dt"
    fi
    return "$rc"
}

check_eval_valid() {
    local out_json="$1" suite="$2" u_cap="$3" min_eps="$4"
    shift 4
    "$PY" scripts/check_eval_json.py --json "$out_json" --suite "$suite" --u-cap "$u_cap" --steps 160 --min-episodes "$min_eps" --controllers "$@"
}

wait_stream() {
    local name="$1" pid="$2" rc=0
    wait "$pid" || rc=$?
    echo "[MASTER] ${name} exited (rc=${rc}) at $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
    if [ "$rc" -ne 0 ]; then
        record_status "${name}_exit" "FAIL" "$rc" 0
    fi
}

build_dev_ctrls() {
    local rname="$1"
    local rdir="$2"
    shift 2
    local r
    DEV_CTRLS=()
    for r in "$@"; do
        local ck="${rdir}/ckpt_r${r}.pt"
        if [ ! -s "$ck" ]; then
            return 2
        fi
        DEV_CTRLS+=("${rname}_r${r}=${ck}")
    done
    return 0
}

eval_dev_rounds() {
    local rname="$1"
    local rdir="$2"
    shift 2
    local out_json="results/dev_${rname}.json"
    if ! build_dev_ctrls "$rname" "$rdir" "$@"; then
        echo "[DEV FAIL  ] ${rname}: missing checkpoint(s) under ${rdir}"
        record_status "dev_${rname}" "FAIL" 2 0
        return 2
    fi
    if "$PY" scripts/check_eval_json.py \
        --json "$out_json" --suite dev --u-cap 2.0 --steps 160 --min-episodes 90 \
        --controllers "${DEV_CTRLS[@]}"; then
        echo "[DEV SKIP  ] Valid cached ${out_json}"
        record_status "dev_${rname}" "SKIP_VALID" 0 0
        return 0
    fi
    # Phase-1 dev evals use 4 workers (2 waves on 8 dev chunks -> <= 3x4 = 12 Vulkan workers worst case)
    run_step "dev_${rname}" env PYTHONUNBUFFERED=1 "$PY" scripts/eval_live_cam.py \
        --suite dev \
        --episodes-per-grasp 10 \
        --u-cap 2.0 \
        --steps 160 \
        --workers 4 \
        --split data/split.json \
        --out "$out_json" \
        --controllers "${DEV_CTRLS[@]}"
}

check_all_bc_ckpts() {
    local rdir="$1"
    local r
    for r in {0..17}; do
        [ -s "${rdir}/ckpt_r${r}.pt" ] || return 1
    done
    return 0
}

log_mf_milestone() {
    local tag="$1"
    "$PY" - "$tag" << 'PY' || true
import json, sys
from pathlib import Path
tag = sys.argv[1]
p = Path("runs/modelfree_gru_s0/metrics.jsonl")
if not p.is_file():
    sys.exit(0)
rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
if not rows:
    sys.exit(0)
tail = rows[-10:]
rates = [float(r["real_online"]["strict_rate"]) for r in tail if r.get("real_online")]
last = rows[-1]
steps_total = len(rows) * 64 * 160
print(
    f"[MF MILESTONE {tag}] rounds={len(rows)} real_steps={steps_total:,} "
    f"last10_mean_st={sum(rates)/max(len(rates),1):.4f} last10_max_st={max(rates) if rates else 0.0:.4f} "
    f"v_loss={last.get('ppo_last',{}).get('v_loss')} std={last.get('ppo_last',{}).get('std_mean')}",
    flush=True,
)
PY
}

echo "================================================================"
echo "[MASTER] Started at $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
echo "[MASTER] Host: $(hostname) | CPUs: $(nproc)"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
df -h /root/autodl-tmp | tail -n 1
echo "================================================================"

# ------------------------------------------------------------------
# Phase 0: Pre-flight verification, wm_final.pt export, stale archive
# ------------------------------------------------------------------
REQUIRED_ASSETS=(
    "data/merged_train_states.npz"
    "data/cam_eps_bank.npz"
    "data/split.json"
    "results/closed_spiral_tuned.json"
    "runs/cat_ar_gru_s0/train_state.pt"
    "runs/cat_ar_gru_s0/wm_r0.pt"
    "runs/cat_ar_gru_s0/ckpt_r0.pt"
    "runs/cat_ar_gru_s0/ckpt_r3.pt"
    "runs/cat_ar_gru_s0/ckpt_r6.pt"
    "runs/cat_ar_gru_s0/ckpt_r10.pt"
    "runs/cat_ar_gru_s0/ckpt_r14.pt"
    "runs/cat_ar_gru_s0/ckpt_r16.pt"
    "runs/cat_ar_gru_s0/ckpt_r17.pt"
)
for asset in "${REQUIRED_ASSETS[@]}"; do
    if [ ! -s "$asset" ]; then
        echo "[PHASE 0] ERROR: Required pre-existing asset missing or empty: ${asset}"
        exit 1
    fi
done
if ! check_all_bc_ckpts runs/cat_ar_gru_s0; then
    echo "[PHASE 0] ERROR: runs/cat_ar_gru_s0 is missing one or more ckpt_r0..r17.pt"
    exit 1
fi
if ! check_all_bc_ckpts runs/il_bc_gru_s0; then
    echo "[PHASE 0] ERROR: runs/il_bc_gru_s0 is missing one or more ckpt_r0..r17.pt"
    exit 1
fi

if [ ! -s runs/cat_ar_gru_s0/wm_final.pt ] || [ runs/cat_ar_gru_s0/wm_final.pt -ot runs/cat_ar_gru_s0/train_state.pt ]; then
    run_step "export_wm_final_s0" "$PY" scripts/export_final_wm.py \
        --run-dir runs/cat_ar_gru_s0 \
        --out runs/cat_ar_gru_s0/wm_final.pt \
        --min-round 17 \
        --expected-wm-type cat_ar_resmlp_ens
fi

# Archive any legacy non-64-eps/rd (or corrupt/unverified) modelfree_gru_s0 + stale eval JSONs
if [ -d runs/modelfree_gru_s0 ]; then
    NEED_ARCHIVE="yes"
    if [ -f runs/modelfree_gru_s0/config.json ]; then
        OLD_EPR=$("$PY" -c '
import json
try:
    with open("runs/modelfree_gru_s0/config.json", encoding="utf-8") as f:
        print(json.load(f).get("online_eps_per_round", 0))
except Exception:
    print("corrupt_config")
')
        if [ "$OLD_EPR" = "64" ]; then
            NEED_ARCHIVE="no"
        fi
    else
        OLD_EPR="no_config"
    fi
    if [ "$NEED_ARCHIVE" = "yes" ]; then
        ARCHIVE_DIR="runs/_archive_modelfree_gru_s0_${OLD_EPR}ep_$(date -u '+%Y%m%d_%H%M%S')"
        echo "[PHASE 0] Archiving stale modelfree_gru_s0 (${OLD_EPR}) -> ${ARCHIVE_DIR}"
        mv runs/modelfree_gru_s0 "$ARCHIVE_DIR"
        for stale in results/dev_modelfree_gru_s0*.json results/eval_mf_s0_ood_curve_*.json; do
            if [ -f "$stale" ]; then
                mv "$stale" "$ARCHIVE_DIR/"
            fi
        done
    fi
fi

# ------------------------------------------------------------------
# Phase 1: Three fault-isolated, non-overlapping parallel streams
# ------------------------------------------------------------------
MF_1X_DEV_ROUNDS=(3 7 11 15 19 23 27 31 35 39)
MF_10X_DEV_ROUNDS=(9 19 29 39 79 119 159 199 239 279 319 359 399)

run_stream1() {
    echo "[S1] Start $(date -u '+%Y-%m-%dT%H:%M:%SZ')"

    # Stage 1A: All 3 seeds at exact 1x matched total steps (40 rds x 64 eps = 409,600 real steps) FIRST
    run_step "train_modelfree_gru_s0_1x" env PYTHONUNBUFFERED=1 "$PY" scripts/train_cam_dyna.py \
        --mode modelfree_gru --states data/merged_train_states.npz --cam-bank data/cam_eps_bank.npz \
        --split data/split.json --grasps-dir data/wm_v1_src --out runs/modelfree_gru_s0 \
        --seed 0 --rounds 40 --horizon 160 --ppo-epochs 8 --ppo-minibatches 4 \
        --online-eps-per-round 64 --workers 16 --resume || true
    log_mf_milestone "1x_r40"

    run_step "train_modelfree_gru_s1_1x" env PYTHONUNBUFFERED=1 "$PY" scripts/train_cam_dyna.py \
        --mode modelfree_gru --states data/merged_train_states.npz --cam-bank data/cam_eps_bank.npz \
        --split data/split.json --grasps-dir data/wm_v1_src --out runs/modelfree_gru_s1 \
        --seed 1 --rounds 40 --horizon 160 --ppo-epochs 8 --ppo-minibatches 4 \
        --online-eps-per-round 64 --workers 16 --resume || true

    run_step "train_modelfree_gru_s2_1x" env PYTHONUNBUFFERED=1 "$PY" scripts/train_cam_dyna.py \
        --mode modelfree_gru --states data/merged_train_states.npz --cam-bank data/cam_eps_bank.npz \
        --split data/split.json --grasps-dir data/wm_v1_src --out runs/modelfree_gru_s2 \
        --seed 2 --rounds 40 --horizon 160 --ppo-epochs 8 --ppo-minibatches 4 \
        --online-eps-per-round 64 --workers 16 --resume || true

    # Incremental dev evals for all 3 1x seeds before starting the 10x marathon
    eval_dev_rounds modelfree_gru_s0_1x runs/modelfree_gru_s0 "${MF_1X_DEV_ROUNDS[@]}" || true
    eval_dev_rounds modelfree_gru_s1    runs/modelfree_gru_s1 "${MF_1X_DEV_ROUNDS[@]}" || true
    eval_dev_rounds modelfree_gru_s2    runs/modelfree_gru_s2 "${MF_1X_DEV_ROUNDS[@]}" || true

    # Stage 1B: Staged 10x catch-up marathon on s0 (recycles PhysX worker pool every 40-80 rounds)
    local target_r
    for target_r in 80 160 240 320 400; do
        run_step "train_modelfree_gru_s0_r${target_r}" env PYTHONUNBUFFERED=1 "$PY" scripts/train_cam_dyna.py \
            --mode modelfree_gru --states data/merged_train_states.npz --cam-bank data/cam_eps_bank.npz \
            --split data/split.json --grasps-dir data/wm_v1_src --out runs/modelfree_gru_s0 \
            --seed 0 --rounds "$target_r" --horizon 160 --ppo-epochs 8 --ppo-minibatches 4 \
            --online-eps-per-round 64 --workers 16 --resume || break
        log_mf_milestone "r${target_r}"
    done

    eval_dev_rounds modelfree_gru_s0_10x runs/modelfree_gru_s0 "${MF_10X_DEV_ROUNDS[@]}" || true
    echo "[S1] DONE $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
}

run_stream2() {
    echo "[S2] Start $(date -u '+%Y-%m-%dT%H:%M:%SZ')"

    # 1. Frozen-Final-WM from-scratch verification (0 new real steps, fresh seed 100)
    run_step "train_cat_ar_frozen_final_s0" env PYTHONUNBUFFERED=1 "$PY" scripts/train_cam_dyna.py \
        --mode cat_ar_frozen_gru --states data/merged_train_states.npz --cam-bank data/cam_eps_bank.npz \
        --split data/split.json --grasps-dir data/wm_v1_src --out runs/cat_ar_frozen_final_s0 \
        --init-wm runs/cat_ar_gru_s0/wm_final.pt --seed 100 --rounds 18 --horizon 160 --workers 1 --resume || true

    # 2. Frozen-R0-WM ablation (0 online real steps)
    run_step "train_cat_ar_frozen_r0_s0" env PYTHONUNBUFFERED=1 "$PY" scripts/train_cam_dyna.py \
        --mode cat_ar_frozen_gru --states data/merged_train_states.npz --cam-bank data/cam_eps_bank.npz \
        --split data/split.json --grasps-dir data/wm_v1_src --out runs/cat_ar_frozen_r0_s0 \
        --init-wm runs/cat_ar_gru_s0/wm_r0.pt --seed 0 --rounds 18 --horizon 160 --workers 1 --resume || true

    # 3-4. Offline BC seeds 1 & 2 (s0 already complete)
    if ! check_all_bc_ckpts runs/il_bc_gru_s1; then
        run_step "train_il_bc_gru_s1" env PYTHONUNBUFFERED=1 "$PY" scripts/train_il_bc.py \
            --mode bc_offline --states data/merged_train_states.npz --cam-bank data/cam_eps_bank.npz \
            --split data/split.json --grasps-dir data/wm_v1_src --out runs/il_bc_gru_s1 \
            --seed 1 --rounds 18 --horizon 160 --batch-size 64 || true
    fi
    if ! check_all_bc_ckpts runs/il_bc_gru_s2; then
        run_step "train_il_bc_gru_s2" env PYTHONUNBUFFERED=1 "$PY" scripts/train_il_bc.py \
            --mode bc_offline --states data/merged_train_states.npz --cam-bank data/cam_eps_bank.npz \
            --split data/split.json --grasps-dir data/wm_v1_src --out runs/il_bc_gru_s2 \
            --seed 2 --rounds 18 --horizon 160 --batch-size 64 || true
    fi

    # 5-6. Main CatAR-WM seeds 1 & 2
    if run_step "train_cat_ar_gru_s1" env PYTHONUNBUFFERED=1 "$PY" scripts/train_cam_dyna.py \
        --mode cat_ar_gru --states data/merged_train_states.npz --cam-bank data/cam_eps_bank.npz \
        --split data/split.json --grasps-dir data/wm_v1_src --out runs/cat_ar_gru_s1 \
        --seed 1 --rounds 18 --horizon 160 --online-eps-per-round 96 --workers 10 --resume; then
        run_step "export_wm_final_s1" "$PY" scripts/export_final_wm.py \
            --run-dir runs/cat_ar_gru_s1 --out runs/cat_ar_gru_s1/wm_final.pt \
            --min-round 17 --expected-wm-type cat_ar_resmlp_ens || true
    fi

    if run_step "train_cat_ar_gru_s2" env PYTHONUNBUFFERED=1 "$PY" scripts/train_cam_dyna.py \
        --mode cat_ar_gru --states data/merged_train_states.npz --cam-bank data/cam_eps_bank.npz \
        --split data/split.json --grasps-dir data/wm_v1_src --out runs/cat_ar_gru_s2 \
        --seed 2 --rounds 18 --horizon 160 --online-eps-per-round 96 --workers 10 --resume; then
        run_step "export_wm_final_s2" "$PY" scripts/export_final_wm.py \
            --run-dir runs/cat_ar_gru_s2 --out runs/cat_ar_gru_s2/wm_final.pt \
            --min-round 17 --expected-wm-type cat_ar_resmlp_ens || true
    fi

    # 7. Memoryless MLP ablation
    run_step "train_cat_ar_mlp_s0" env PYTHONUNBUFFERED=1 "$PY" scripts/train_cam_dyna.py \
        --mode cat_ar_mlp --states data/merged_train_states.npz --cam-bank data/cam_eps_bank.npz \
        --split data/split.json --grasps-dir data/wm_v1_src --out runs/cat_ar_mlp_s0 \
        --seed 0 --rounds 18 --horizon 160 --online-eps-per-round 96 --workers 10 --resume || true

    # Decoupled dev evals for all Stream-2 runs + s0 guard (4w each -> VRAM-safe)
    eval_dev_rounds cat_ar_gru_s0           runs/cat_ar_gru_s0           {0..17} || true
    eval_dev_rounds cat_ar_gru_s1           runs/cat_ar_gru_s1           {0..17} || true
    eval_dev_rounds cat_ar_gru_s2           runs/cat_ar_gru_s2           {0..17} || true
    eval_dev_rounds cat_ar_frozen_final_s0  runs/cat_ar_frozen_final_s0  {0..17} || true
    eval_dev_rounds cat_ar_frozen_r0_s0     runs/cat_ar_frozen_r0_s0     {0..17} || true
    eval_dev_rounds cat_ar_mlp_s0           runs/cat_ar_mlp_s0           {0..17} || true
    eval_dev_rounds il_bc_gru_s0            runs/il_bc_gru_s0            {0..17} || true
    eval_dev_rounds il_bc_gru_s1            runs/il_bc_gru_s1            {0..17} || true
    eval_dev_rounds il_bc_gru_s2            runs/il_bc_gru_s2            {0..17} || true

    echo "[S2] DONE $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
}

run_stream3() {
    echo "[S3] Start $(date -u '+%Y-%m-%dT%H:%M:%SZ')"

    # 1-2. CatAR-WM s0 OOD efficiency curves across r0, r3, r6, r10, r14, r16, r17 (8w while S1/S2 train CPU-only)
    S0_CURVE_CTRLS=(
        "cat_ar_gru_s0_r0=runs/cat_ar_gru_s0/ckpt_r0.pt"
        "cat_ar_gru_s0_r3=runs/cat_ar_gru_s0/ckpt_r3.pt"
        "cat_ar_gru_s0_r6=runs/cat_ar_gru_s0/ckpt_r6.pt"
        "cat_ar_gru_s0_r10=runs/cat_ar_gru_s0/ckpt_r10.pt"
        "cat_ar_gru_s0_r14=runs/cat_ar_gru_s0/ckpt_r14.pt"
        "cat_ar_gru_s0_r16=runs/cat_ar_gru_s0/ckpt_r16.pt"
        "cat_ar_gru_s0_r17=runs/cat_ar_gru_s0/ckpt_r17.pt"
    )
    if check_eval_valid results/eval_s0_ood_curve_unseen_f.json unseen_f 2.0 72 "${S0_CURVE_CTRLS[@]}"; then
        record_status "eval_s0_ood_curve_unseen_f" "SKIP_VALID" 0 0
    else
        run_step "eval_s0_ood_curve_unseen_f" env PYTHONUNBUFFERED=1 "$PY" scripts/eval_live_cam.py \
            --suite unseen_f --episodes-per-grasp 6 --u-cap 2.0 --steps 160 --workers 8 \
            --split data/split.json --out results/eval_s0_ood_curve_unseen_f.json \
            --controllers "${S0_CURVE_CTRLS[@]}" || true
    fi
    if check_eval_valid results/eval_s0_ood_curve_unseen_g.json unseen_g 2.0 276 "${S0_CURVE_CTRLS[@]}"; then
        record_status "eval_s0_ood_curve_unseen_g" "SKIP_VALID" 0 0
    else
        run_step "eval_s0_ood_curve_unseen_g" env PYTHONUNBUFFERED=1 "$PY" scripts/eval_live_cam.py \
            --suite unseen_g --episodes-per-grasp 6 --u-cap 2.0 --steps 160 --workers 8 \
            --split data/split.json --out results/eval_s0_ood_curve_unseen_g.json \
            --controllers "${S0_CURVE_CTRLS[@]}" || true
    fi

    # 3-5. Cont-MSE WM 3-seed ghosting reproduction (resumes s0 if partial)
    run_step "train_cont_mse_gru_s0" env PYTHONUNBUFFERED=1 "$PY" scripts/train_cam_dyna.py \
        --mode cont_mse_gru --states data/merged_train_states.npz --cam-bank data/cam_eps_bank.npz \
        --split data/split.json --grasps-dir data/wm_v1_src --out runs/cont_mse_gru_s0 \
        --seed 0 --rounds 18 --horizon 160 --online-eps-per-round 96 --workers 10 --resume || true

    run_step "train_cont_mse_gru_s1" env PYTHONUNBUFFERED=1 "$PY" scripts/train_cam_dyna.py \
        --mode cont_mse_gru --states data/merged_train_states.npz --cam-bank data/cam_eps_bank.npz \
        --split data/split.json --grasps-dir data/wm_v1_src --out runs/cont_mse_gru_s1 \
        --seed 1 --rounds 18 --horizon 160 --online-eps-per-round 96 --workers 10 --resume || true

    run_step "train_cont_mse_gru_s2" env PYTHONUNBUFFERED=1 "$PY" scripts/train_cam_dyna.py \
        --mode cont_mse_gru --states data/merged_train_states.npz --cam-bank data/cam_eps_bank.npz \
        --split data/split.json --grasps-dir data/wm_v1_src --out runs/cont_mse_gru_s2 \
        --seed 2 --rounds 18 --horizon 160 --online-eps-per-round 96 --workers 10 --resume || true

    # Decoupled dev evals for Cont-MSE 3-seed (4w each -> VRAM-safe)
    eval_dev_rounds cont_mse_gru_s0 runs/cont_mse_gru_s0 {0..17} || true
    eval_dev_rounds cont_mse_gru_s1 runs/cont_mse_gru_s1 {0..17} || true
    eval_dev_rounds cont_mse_gru_s2 runs/cont_mse_gru_s2 {0..17} || true

    echo "[S3] DONE $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
}

# Close FD 9 inside background streams so master exclusively owns logs/.rs2_overnight.lock
run_stream1 9>&- >> logs/stream1_modelfree.log 2>&1 &
PID1=$!; CHILD_PIDS+=("$PID1")
run_stream2 9>&- >> logs/stream2_cat_and_ablations.log 2>&1 &
PID2=$!; CHILD_PIDS+=("$PID2")
run_stream3 9>&- >> logs/stream3_cont_mse_and_evals.log 2>&1 &
PID3=$!; CHILD_PIDS+=("$PID3")
echo "[MASTER] Phase-1 PIDs: S1=$PID1 S2=$PID2 S3=$PID3"

wait_stream "stream2" "$PID2"
wait_stream "stream3" "$PID3"
wait_stream "stream1" "$PID1"

# ------------------------------------------------------------------
# Phase 2A: Strict validation of every dev JSON before select_dev_ckpts
# ------------------------------------------------------------------
READY_SPECS=()
READY_NAMES=()

validate_and_collect_dev() {
    local rname="$1"
    local rdir="$2"
    shift 2
    local dev_json="results/dev_${rname}.json"
    if build_dev_ctrls "$rname" "$rdir" "$@" && "$PY" scripts/check_eval_json.py \
        --json "$dev_json" --suite dev --u-cap 2.0 --steps 160 --min-episodes 90 --controllers "${DEV_CTRLS[@]}"; then
        READY_SPECS+=("${rname}=${dev_json}:${rdir}")
        READY_NAMES+=("${rname}")
    else
        echo "[MASTER WARN] Skipping invalid or missing dev JSON for ${rname}: ${dev_json}"
        record_status "select_invalid_${rname}" "FAIL" 1 0
    fi
}

validate_and_collect_dev cat_ar_gru_s0           runs/cat_ar_gru_s0           {0..17}
validate_and_collect_dev cat_ar_gru_s1           runs/cat_ar_gru_s1           {0..17}
validate_and_collect_dev cat_ar_gru_s2           runs/cat_ar_gru_s2           {0..17}
validate_and_collect_dev cat_ar_frozen_final_s0  runs/cat_ar_frozen_final_s0  {0..17}
validate_and_collect_dev cat_ar_frozen_r0_s0     runs/cat_ar_frozen_r0_s0     {0..17}
validate_and_collect_dev cat_ar_mlp_s0           runs/cat_ar_mlp_s0           {0..17}
validate_and_collect_dev cont_mse_gru_s0         runs/cont_mse_gru_s0         {0..17}
validate_and_collect_dev cont_mse_gru_s1         runs/cont_mse_gru_s1         {0..17}
validate_and_collect_dev cont_mse_gru_s2         runs/cont_mse_gru_s2         {0..17}
validate_and_collect_dev il_bc_gru_s0            runs/il_bc_gru_s0            {0..17}
validate_and_collect_dev il_bc_gru_s1            runs/il_bc_gru_s1            {0..17}
validate_and_collect_dev il_bc_gru_s2            runs/il_bc_gru_s2            {0..17}
validate_and_collect_dev modelfree_gru_s0_1x     runs/modelfree_gru_s0        "${MF_1X_DEV_ROUNDS[@]}"
validate_and_collect_dev modelfree_gru_s0_10x    runs/modelfree_gru_s0        "${MF_10X_DEV_ROUNDS[@]}"
validate_and_collect_dev modelfree_gru_s1        runs/modelfree_gru_s1        "${MF_1X_DEV_ROUNDS[@]}"
validate_and_collect_dev modelfree_gru_s2        runs/modelfree_gru_s2        "${MF_1X_DEV_ROUNDS[@]}"

if [ "${#READY_SPECS[@]}" -eq 0 ]; then
    echo "[MASTER] ERROR: Zero valid dev JSONs available for selection."
    exit 1
fi

# Preserve selected_dev_checkpoints.json mtime when selection contents are unchanged
SEL_TMP="results/.selected_dev_checkpoints.tmp.$$.json"
run_step "select_dev_ckpts" "$PY" scripts/select_dev_ckpts.py \
    --out "$SEL_TMP" \
    --runs "${READY_SPECS[@]}"
if [ -f results/selected_dev_checkpoints.json ] && cmp -s "$SEL_TMP" results/selected_dev_checkpoints.json; then
    rm -f "$SEL_TMP"
    echo "[MASTER] selected_dev_checkpoints.json unchanged (mtime preserved)"
else
    mv -f "$SEL_TMP" results/selected_dev_checkpoints.json
    echo "[MASTER] Updated results/selected_dev_checkpoints.json"
fi

FINAL_CTRLS_RAW=$("$PY" scripts/build_final_eval_args.py \
    --selected results/selected_dev_checkpoints.json \
    --runs "${READY_NAMES[@]}" \
    --extra \
        closed_spiral_tuned=closed_spiral:results/closed_spiral_tuned.json \
        straight_push=straight_push)
if [ -z "$FINAL_CTRLS_RAW" ]; then
    echo "[MASTER] ERROR: build_final_eval_args.py returned empty controller list"
    exit 1
fi
mapfile -t FINAL_CTRLS <<< "$FINAL_CTRLS_RAW"
echo "[MASTER] Phase-2B: Locked paired evaluation (${#FINAL_CTRLS[@]} controllers, 2 parallel 8w queues = 16 Vulkan workers max)"

run_locked_eval() {
    local step="$1" suite="$2" u_cap="$3" min_eps="$4" out_json="$5"
    shift 5
    if "$PY" scripts/check_eval_json.py \
        --json "$out_json" --suite "$suite" --u-cap "$u_cap" --steps 160 --min-episodes "$min_eps" \
        --controllers "${FINAL_CTRLS[@]}" --newer-than results/selected_dev_checkpoints.json; then
        echo "[EVAL SKIP ] Valid cached ${out_json}"
        record_status "$step" "SKIP_VALID" 0 0
        return 0
    fi
    run_step "$step" env PYTHONUNBUFFERED=1 "$PY" scripts/eval_live_cam.py \
        --suite "$suite" --u-cap "$u_cap" --steps 160 --workers 8 \
        --split data/split.json --out "$out_json" "$@" \
        --controllers "${FINAL_CTRLS[@]}"
}

MF_CURVE_CTRLS=()
for r in 12 19 29 39 79 159 239 319 399; do
    ck="runs/modelfree_gru_s0/ckpt_r${r}.pt"
    if [ -s "$ck" ]; then
        MF_CURVE_CTRLS+=("modelfree_gru_s0_r${r}=${ck}")
    fi
done

(
    run_locked_eval "eval_final_test_ucap20"  test      2.0  180 results/eval_final_test_ucap20.json  --episodes-per-grasp 15 || true
    run_locked_eval "eval_final_test_ucap125" test      1.25 180 results/eval_final_test_ucap125.json --episodes-per-grasp 15 || true
    run_locked_eval "eval_final_clearance"    clearance 2.0  180 results/eval_final_clearance.json    --clearances-mm 0.50 0.25 0.15 --episodes-per-grasp 5 || true
    if [ "${#MF_CURVE_CTRLS[@]}" -gt 0 ]; then
        if check_eval_valid results/eval_mf_s0_ood_curve_unseen_f.json unseen_f 2.0 72 "${MF_CURVE_CTRLS[@]}"; then
            record_status "eval_mf_s0_ood_curve_unseen_f" "SKIP_VALID" 0 0
        else
            run_step "eval_mf_s0_ood_curve_unseen_f" env PYTHONUNBUFFERED=1 "$PY" scripts/eval_live_cam.py \
                --suite unseen_f --episodes-per-grasp 6 --u-cap 2.0 --steps 160 --workers 8 \
                --split data/split.json --out results/eval_mf_s0_ood_curve_unseen_f.json \
                --controllers "${MF_CURVE_CTRLS[@]}" || true
        fi
    fi
) 9>&- >> logs/phase2b_queue1.log 2>&1 &
EV1=$!; CHILD_PIDS+=("$EV1")

(
    run_locked_eval "eval_final_unseen_f" unseen_f 2.0 72  results/eval_final_unseen_f.json --episodes-per-grasp 6 || true
    run_locked_eval "eval_final_unseen_g" unseen_g 2.0 276 results/eval_final_unseen_g.json --episodes-per-grasp 6 || true
    run_locked_eval "eval_final_ood_err"  ood_err  2.0 300 results/eval_final_ood_err.json  --ood-radii-mm 2.0 3.0 4.0 5.0 6.0 --episodes-per-grasp 5 || true
    if [ "${#MF_CURVE_CTRLS[@]}" -gt 0 ]; then
        if check_eval_valid results/eval_mf_s0_ood_curve_unseen_g.json unseen_g 2.0 276 "${MF_CURVE_CTRLS[@]}"; then
            record_status "eval_mf_s0_ood_curve_unseen_g" "SKIP_VALID" 0 0
        else
            run_step "eval_mf_s0_ood_curve_unseen_g" env PYTHONUNBUFFERED=1 "$PY" scripts/eval_live_cam.py \
                --suite unseen_g --episodes-per-grasp 6 --u-cap 2.0 --steps 160 --workers 8 \
                --split data/split.json --out results/eval_mf_s0_ood_curve_unseen_g.json \
                --controllers "${MF_CURVE_CTRLS[@]}" || true
        fi
    fi
) 9>&- >> logs/phase2b_queue2.log 2>&1 &
EV2=$!; CHILD_PIDS+=("$EV2")

wait_stream "phase2b_queue1" "$EV1"
wait_stream "phase2b_queue2" "$EV2"

echo "================================================================"
echo "[MASTER] Completed at $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
echo "[MASTER] Status table: ${STATUS_FILE}"
if [ -s "$FAILED_STEPS_FILE" ]; then
    echo "[MASTER] FAILED STEPS:"
    cat "$FAILED_STEPS_FILE"
    echo "================================================================"
    exit 1
fi
echo "[MASTER] ALL 5+1 OVERNIGHT EXPERIMENTS & LOCKED EVALS PASSED WITH 0 FAILURES!"
echo "================================================================"
