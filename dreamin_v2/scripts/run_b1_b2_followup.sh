#!/usr/bin/env bash
# B1 (Dense Model-Free PPO Crossover Eval) + B2 (3-Seed Privileged-Teacher Online DAgger)
# Clean, fault-isolated, VRAM-capped (<=16 Vulkan workers), zero clobbering of existing eval_final_*.json.
set -euo pipefail

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

ROOT="/root/autodl-tmp/blind_insertion"
PY="/root/miniconda3/envs/wmins/bin/python"
cd "$ROOT"
mkdir -p logs results runs

# Prevent concurrent duplicate launches
exec 9>logs/.b1_b2_followup.lock
if ! flock -n 9; then
    echo "[B1B2] ERROR: Another run_b1_b2_followup.sh instance is already running."
    exit 1
fi

# Prevent accidental overlap with run_rs2_overnight.sh (would breach 16-Vulkan-worker VRAM cap)
if [ -f logs/.rs2_overnight.lock ]; then
    exec 7<logs/.rs2_overnight.lock
    if ! flock -n 7; then
        echo "[B1B2] ERROR: run_rs2_overnight.sh is currently active (logs/.rs2_overnight.lock held)."
        exec 7<&-
        exit 1
    fi
    exec 7<&-
fi

trap '' HUP
CHILD_PIDS=()
SEL_TMP=""

collect_tree() {
    local p="$1"
    local c
    for c in $(pgrep -P "$p" 2>/dev/null || true); do
        collect_tree "$c"
    done
    printf '%s\n' "$p"
}

cleanup_children() {
    trap - INT TERM
    echo "[B1B2] Signal received; terminating child trees: ${CHILD_PIDS[*]:-none}"
    local all_pids=() pid d
    for pid in "${CHILD_PIDS[@]}"; do
        while IFS= read -r d; do
            [ -n "$d" ] && all_pids+=("$d")
        done < <(collect_tree "$pid")
    done
    if [ "${#all_pids[@]}" -gt 0 ]; then
        kill -TERM "${all_pids[@]}" 2>/dev/null || true
        sleep 2
        # Re-snapshot any newly spawned children before final SIGKILL
        for pid in "${CHILD_PIDS[@]}"; do
            while IFS= read -r d; do
                [ -n "$d" ] && all_pids+=("$d")
            done < <(collect_tree "$pid")
        done
        kill -KILL "${all_pids[@]}" 2>/dev/null || true
    fi
    if [ -n "${SEL_TMP:-}" ]; then
        rm -f "$SEL_TMP"
    fi
    wait 2>/dev/null || true
    exit 130
}
trap cleanup_children INT TERM

STATUS_FILE="logs/b1_b2_status.tsv"
FAILED_STEPS_FILE="logs/.b1_b2_failed_steps.txt"
: > "$FAILED_STEPS_FILE"
if [ ! -f "$STATUS_FILE" ]; then
    printf "timestamp\tstep\tstatus\texit_code\telapsed_s\n" > "$STATUS_FILE"
fi

record_status() {
    local step="$1" st="$2" rc="$3" dt="$4"
    (
        flock -x 8
        printf "%s\t%s\t%s\t%s\t%s\n" "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$step" "$st" "$rc" "$dt" >> "$STATUS_FILE"
        if [ "$st" = "FAIL" ] || [ "$rc" -ne 0 ]; then
            printf "%s\t%s\n" "$step" "$rc" >> "$FAILED_STEPS_FILE"
        fi
    ) 8>>logs/.b1_b2_status_write.lock
}

run_step() {
    local name="$1"
    shift
    local t0 dt rc
    t0=$(date +%s)
    echo "[STEP START] ${name} @ $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
    set +e
    "$@"
    rc=$?
    set -e
    dt=$(( $(date +%s) - t0 ))
    if [ "$rc" -eq 0 ]; then
        echo "[STEP PASS ] ${name} (${dt}s)"
        record_status "$name" "PASS" 0 "$dt"
    else
        echo "[STEP FAIL ] ${name} (rc=${rc}, ${dt}s)"
        record_status "$name" "FAIL" "$rc" "$dt"
    fi
    return "$rc"
}

wait_stream() {
    local name="$1" pid="$2" rc=0
    set +e
    wait "$pid"
    rc=$?
    set -e
    if [ "$rc" -ne 0 ]; then
        echo "[B1B2 WARN] Stream ${name} (pid=${pid}) exited rc=${rc}"
        record_status "stream_${name}" "FAIL" "$rc" 0
    fi
}

check_eval_valid() {
    local out_json="$1" suite="$2" u_cap="$3" min_eps="$4"
    shift 4
    "$PY" scripts/check_eval_json.py \
        --json "$out_json" --suite "$suite" --u-cap "$u_cap" --steps 160 \
        --min-episodes "$min_eps" --controllers "$@"
}

check_dagger_complete() {
    local rdir="$1" expected_seed="$2"
    [ -s "${rdir}/config.json" ] && [ -s "${rdir}/metrics.jsonl" ] || return 1
    local r
    for r in {0..25}; do
        [ -s "${rdir}/ckpt_r${r}.pt" ] || return 1
    done
    "$PY" - "$rdir" "$expected_seed" << 'PY'
import json, math, sys
from pathlib import Path
rdir = Path(sys.argv[1])
exp_seed = int(sys.argv[2])
try:
    cfg = json.loads((rdir / "config.json").read_text(encoding="utf-8"))
    assert cfg.get("mode") == "dagger_online"
    assert int(cfg.get("seed", -1)) == exp_seed
    assert int(cfg.get("rounds", -1)) == 26
    assert int(cfg.get("horizon", -1)) == 160
    assert int(cfg.get("gru_hidden", -1)) == 192
    assert int(cfg.get("online_eps_per_round", -1)) == 96
    assert math.isclose(float(cfg.get("beta_decay", -1.0)), 0.75, rel_tol=0.0, abs_tol=1e-6)
    assert math.isclose(float(cfg.get("emp_cam_prob", -1.0)), 0.50, rel_tol=0.0, abs_tol=1e-6)
    rows = [json.loads(l) for l in (rdir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rounds = [int(x.get("round", -1)) for x in rows if x.get("stage") == "round"]
    assert rounds == list(range(26)), f"Expected rounds 0..25, got {rounds}"
except Exception:
    sys.exit(1)
PY
}

echo "================================================================"
echo "[B1B2] Started at $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
echo "[B1B2] Host: $(hostname) | CPUs: $(nproc)"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
df -h /root/autodl-tmp | tail -n 1
echo "================================================================"

# ------------------------------------------------------------------
# Phase 0: Strict Pre-Flight Verification
# ------------------------------------------------------------------
for req in \
    "data/merged_train_states.npz" \
    "data/cam_eps_bank.npz" \
    "data/split.json" \
    "results/selected_dev_checkpoints.json" \
    "runs/modelfree_gru_s0/config.json"; do
    if [ ! -s "$req" ]; then
        echo "[B1B2] ERROR: Missing required preflight asset: ${req}"
        exit 1
    fi
done
if [ ! -d "data/wm_v1_src" ]; then
    echo "[B1B2] ERROR: Missing grasps directory data/wm_v1_src"
    exit 1
fi

"$PY" - << 'PY'
import json, sys
with open("runs/modelfree_gru_s0/config.json", encoding="utf-8") as fh:
    cfg = json.load(fh)
epr = cfg.get("online_eps_per_round")
if int(epr if epr is not None else -1) != 64:
    print(f"[B1B2] ERROR: modelfree_gru_s0 online_eps_per_round={epr} != 64")
    sys.exit(1)
PY

CAT_S0_ANCHOR=$("$PY" scripts/build_final_eval_args.py \
    --selected results/selected_dev_checkpoints.json \
    --runs cat_ar_gru_s0)
if [ -z "$CAT_S0_ANCHOR" ]; then
    echo "[B1B2] ERROR: Failed to resolve cat_ar_gru_s0 anchor from results/selected_dev_checkpoints.json"
    exit 1
fi
echo "[B1B2] Verified anchor: ${CAT_S0_ANCHOR}"

# ------------------------------------------------------------------
# Stream A (GPU Vulkan 8w): B1 Dense Model-Free PPO s0 Crossover Eval
# Prepends cat_ar_gru_s0 anchor + includes r79 for exact cross-run parity & paired McNemar
# ------------------------------------------------------------------
B1_CTRLS=("${CAT_S0_ANCHOR}")
for r in 43 47 51 55 59 63 67 71 75 79 119 199; do
    ck="${ROOT}/runs/modelfree_gru_s0/ckpt_r${r}.pt"
    if [ ! -s "$ck" ]; then
        echo "[B1B2] ERROR: Missing checkpoint $ck"
        exit 1
    fi
    B1_CTRLS+=("modelfree_gru_s0_r${r}=${ck}")
done

run_stream_b1() {
    echo "[B1] Start $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
    if check_eval_valid results/eval_mf_s0_ood_dense_unseen_f.json unseen_f 2.0 72 "${B1_CTRLS[@]}"; then
        echo "[B1 SKIP] Valid cached results/eval_mf_s0_ood_dense_unseen_f.json"
        record_status "eval_mf_s0_ood_dense_unseen_f" "SKIP_VALID" 0 0
    else
        run_step "eval_mf_s0_ood_dense_unseen_f" env PYTHONUNBUFFERED=1 "$PY" scripts/eval_live_cam.py \
            --suite unseen_f --episodes-per-grasp 6 --u-cap 2.0 --steps 160 --workers 8 \
            --split data/split.json --out results/eval_mf_s0_ood_dense_unseen_f.json \
            --controllers "${B1_CTRLS[@]}" || true
    fi

    if check_eval_valid results/eval_mf_s0_ood_dense_unseen_g.json unseen_g 2.0 276 "${B1_CTRLS[@]}"; then
        echo "[B1 SKIP] Valid cached results/eval_mf_s0_ood_dense_unseen_g.json"
        record_status "eval_mf_s0_ood_dense_unseen_g" "SKIP_VALID" 0 0
    else
        run_step "eval_mf_s0_ood_dense_unseen_g" env PYTHONUNBUFFERED=1 "$PY" scripts/eval_live_cam.py \
            --suite unseen_g --episodes-per-grasp 6 --u-cap 2.0 --steps 160 --workers 8 \
            --split data/split.json --out results/eval_mf_s0_ood_dense_unseen_g.json \
            --controllers "${B1_CTRLS[@]}" || true
    fi
    echo "[B1] DONE $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
}

# ------------------------------------------------------------------
# Stream B (CPU-only PhysX 16w, 0 Vulkan): B2 3-Seed Online DAgger
# 0 offline steps; 26 rounds x 96 eps x 160 steps = 399,360 real steps (~CatAR-WM 393k total)
# ------------------------------------------------------------------
run_stream_b2_train() {
    echo "[B2-TRAIN] Start $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
    local s
    for s in 0 1 2; do
        local rdir="runs/il_dagger_gru_s${s}"
        if check_dagger_complete "$rdir" "$s"; then
            echo "[B2-TRAIN] SKIP already complete & verified ${rdir}"
            record_status "train_il_dagger_gru_s${s}" "SKIP_VALID" 0 0
            continue
        fi
        # Archive any partial/incompatible prior directory before clean Round-0 start
        if [ -d "$rdir" ]; then
            local arc="runs/_archive_il_dagger_gru_s${s}_partial_$(date -u '+%Y%m%d_%H%M%S')"
            echo "[B2-TRAIN] Archiving incomplete/mismatched ${rdir} -> ${arc}"
            mv "$rdir" "$arc"
        fi
        run_step "train_il_dagger_gru_s${s}" env PYTHONUNBUFFERED=1 "$PY" scripts/train_il_bc.py \
            --mode dagger_online \
            --cam-bank data/cam_eps_bank.npz \
            --split data/split.json \
            --grasps-dir data/wm_v1_src \
            --out "$rdir" \
            --seed "$s" \
            --rounds 26 \
            --horizon 160 \
            --gru-hidden 192 \
            --batch-size 64 \
            --lr 1e-3 \
            --dagger-steps-per-round 200 \
            --online-eps-per-round 96 \
            --beta-decay 0.75 \
            --emp-cam-prob 0.50 \
            --workers 16 || true
    done
    echo "[B2-TRAIN] DONE $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
}

run_stream_b1 9>&- >> logs/b1_dense_mf.log 2>&1 &
PID_B1=$!; CHILD_PIDS+=("$PID_B1")

run_stream_b2_train 9>&- >> logs/b2_dagger_train.log 2>&1 &
PID_B2=$!; CHILD_PIDS+=("$PID_B2")

echo "[B1B2] Phase-1 PIDs: B1=$PID_B1 B2_TRAIN=$PID_B2"
wait_stream "b1_dense_mf" "$PID_B1"
wait_stream "b2_dagger_train" "$PID_B2"
CHILD_PIDS=()

# ------------------------------------------------------------------
# Phase 2: Dev Evaluation (r0..r25, tracked bg with FD 9 closed) + Selection + All 6 Paired Suites
# ------------------------------------------------------------------
READY_DAGGER_SPECS=()
READY_DAGGER_NAMES=()

for s in 0 1 2; do
    rname="il_dagger_gru_s${s}"
    rdir="runs/${rname}"
    if ! check_dagger_complete "$rdir" "$s"; then
        echo "[B1B2 WARN] Incomplete ${rdir}; skipping dev eval"
        record_status "dev_${rname}" "FAIL" 2 0
        continue
    fi
    DEV_CTRLS=()
    for r in {0..25}; do
        DEV_CTRLS+=("${rname}_r${r}=${ROOT}/${rdir}/ckpt_r${r}.pt")
    done
    out_dev="results/dev_${rname}.json"
    if check_eval_valid "$out_dev" dev 2.0 90 "${DEV_CTRLS[@]}"; then
        echo "[DEV SKIP] Valid cached ${out_dev}"
        record_status "dev_${rname}" "SKIP_VALID" 0 0
    else
        (
            run_step "dev_${rname}" env PYTHONUNBUFFERED=1 "$PY" scripts/eval_live_cam.py \
                --suite dev --episodes-per-grasp 10 --u-cap 2.0 --steps 160 --workers 8 \
                --split data/split.json --out "$out_dev" --controllers "${DEV_CTRLS[@]}"
        ) 9>&- &
        PID_DEV=$!; CHILD_PIDS=("$PID_DEV")
        wait_stream "dev_${rname}" "$PID_DEV"
        CHILD_PIDS=()
    fi
    if check_eval_valid "$out_dev" dev 2.0 90 "${DEV_CTRLS[@]}"; then
        READY_DAGGER_SPECS+=("${rname}=${out_dev}:${rdir}")
        READY_DAGGER_NAMES+=("${rname}")
    else
        echo "[B1B2 WARN] Invalid or missing dev JSON for ${rname}: ${out_dev}"
        record_status "dev_invalid_${rname}" "FAIL" 1 0
    fi
done

if [ "${#READY_DAGGER_SPECS[@]}" -eq 0 ]; then
    echo "[B1B2] ERROR: Zero valid DAgger dev JSONs available."
    exit 1
fi

SEL_DAG="results/selected_dagger_checkpoints.json"
SEL_TMP="results/.selected_dagger_checkpoints.tmp.$$.json"
run_step "select_dagger_dev_ckpts" "$PY" scripts/select_dev_ckpts.py \
    --out "$SEL_TMP" --runs "${READY_DAGGER_SPECS[@]}"
if [ -f "$SEL_DAG" ] && cmp -s "$SEL_TMP" "$SEL_DAG"; then
    rm -f "$SEL_TMP"
    echo "[B1B2] ${SEL_DAG} unchanged (mtime preserved)"
else
    mv -f "$SEL_TMP" "$SEL_DAG"
    echo "[B1B2] Updated ${SEL_DAG}"
fi
SEL_TMP=""

DAG_CTRLS_RAW=$("$PY" scripts/build_final_eval_args.py \
    --selected "$SEL_DAG" \
    --runs "${READY_DAGGER_NAMES[@]}")
if [ -z "$DAG_CTRLS_RAW" ]; then
    echo "[B1B2] ERROR: build_final_eval_args.py returned empty controller list"
    exit 1
fi
mapfile -t DAG_CTRLS <<< "$DAG_CTRLS_RAW"
# Prepend cat_ar_gru_s0 anchor (resolved from selected_dev_checkpoints.json) for paired parity & exact McNemar
DAG_EVAL_CTRLS=("${CAT_S0_ANCHOR}" "${DAG_CTRLS[@]}")
echo "[B1B2] Phase-2B: Paired DAgger evaluation (${#DAG_EVAL_CTRLS[@]} controllers, 2x8w=16 Vulkan max)"

run_dag_eval() {
    local step="$1" suite="$2" u_cap="$3" min_eps="$4" out_json="$5"
    shift 5
    if "$PY" scripts/check_eval_json.py \
        --json "$out_json" --suite "$suite" --u-cap "$u_cap" --steps 160 --min-episodes "$min_eps" \
        --controllers "${DAG_EVAL_CTRLS[@]}" --newer-than "$SEL_DAG"; then
        echo "[EVAL SKIP] Valid cached ${out_json}"
        record_status "$step" "SKIP_VALID" 0 0
        return 0
    fi
    run_step "$step" env PYTHONUNBUFFERED=1 "$PY" scripts/eval_live_cam.py \
        --suite "$suite" --u-cap "$u_cap" --steps 160 --workers 8 \
        --split data/split.json --out "$out_json" "$@" \
        --controllers "${DAG_EVAL_CTRLS[@]}"
}

(
    run_dag_eval "eval_dagger_test_ucap20"  test      2.0  180 results/eval_dagger_test_ucap20.json  --episodes-per-grasp 15 || true
    run_dag_eval "eval_dagger_test_ucap125" test      1.25 180 results/eval_dagger_test_ucap125.json --episodes-per-grasp 15 || true
    run_dag_eval "eval_dagger_clearance"    clearance 2.0  180 results/eval_dagger_clearance.json    --clearances-mm 0.50 0.25 0.15 --episodes-per-grasp 5 || true
) 9>&- >> logs/b2_eval_q1.log 2>&1 &
EQ1=$!; CHILD_PIDS+=("$EQ1")

(
    run_dag_eval "eval_dagger_unseen_f" unseen_f 2.0 72  results/eval_dagger_unseen_f.json --episodes-per-grasp 6 || true
    run_dag_eval "eval_dagger_unseen_g" unseen_g 2.0 276 results/eval_dagger_unseen_g.json --episodes-per-grasp 6 || true
    run_dag_eval "eval_dagger_ood_err"  ood_err  2.0 300 results/eval_dagger_ood_err.json  --ood-radii-mm 2.0 3.0 4.0 5.0 6.0 --episodes-per-grasp 5 || true
) 9>&- >> logs/b2_eval_q2.log 2>&1 &
EQ2=$!; CHILD_PIDS+=("$EQ2")

wait_stream "b2_eval_q1" "$EQ1"
wait_stream "b2_eval_q2" "$EQ2"
CHILD_PIDS=()

# ------------------------------------------------------------------
# Phase 3: Automated Cross-Run Paired Anchor Parity Verification
# ------------------------------------------------------------------
run_step "verify_anchor_parity" "$PY" - << 'PY' || true
import json, sys
from pathlib import Path

pairs = [
    ("results/eval_mf_s0_ood_dense_unseen_f.json", "results/eval_final_unseen_f.json", "cat_ar_gru_s0"),
    ("results/eval_mf_s0_ood_dense_unseen_g.json", "results/eval_final_unseen_g.json", "cat_ar_gru_s0"),
    ("results/eval_mf_s0_ood_dense_unseen_f.json", "results/eval_mf_s0_ood_curve_unseen_f.json", "modelfree_gru_s0_r79"),
    ("results/eval_mf_s0_ood_dense_unseen_g.json", "results/eval_mf_s0_ood_curve_unseen_g.json", "modelfree_gru_s0_r79"),
    ("results/eval_dagger_test_ucap20.json",       "results/eval_final_test_ucap20.json", "cat_ar_gru_s0"),
    ("results/eval_dagger_test_ucap125.json",      "results/eval_final_test_ucap125.json", "cat_ar_gru_s0"),
    ("results/eval_dagger_clearance.json",         "results/eval_final_clearance.json", "cat_ar_gru_s0"),
    ("results/eval_dagger_unseen_f.json",          "results/eval_final_unseen_f.json", "cat_ar_gru_s0"),
    ("results/eval_dagger_unseen_g.json",          "results/eval_final_unseen_g.json", "cat_ar_gru_s0"),
    ("results/eval_dagger_ood_err.json",           "results/eval_final_ood_err.json", "cat_ar_gru_s0"),
]

ok_all = True
for new_p, ref_p, anchor in pairs:
    np_p, rp_p = Path(new_p), Path(ref_p)
    if not np_p.is_file() or not rp_p.is_file():
        print(f"[PARITY FAIL] Missing {new_p} or {ref_p}")
        ok_all = False
        continue
    nd = json.loads(np_p.read_text(encoding="utf-8"))
    rd = json.loads(rp_p.read_text(encoding="utf-8"))
    ne = nd.get("episodes", {}).get(anchor)
    re = rd.get("episodes", {}).get(anchor)
    if not isinstance(ne, list) or not isinstance(re, list):
        print(f"[PARITY FAIL] Missing anchor {anchor!r} in {np_p.name} or {rp_p.name}")
        ok_all = False
        continue
    n_id_diff = sum(1 for a, b in zip(ne, re) if a["ep_id"] != b["ep_id"])
    n_st_diff = sum(1 for a, b in zip(ne, re) if bool(a["strict_success"]) != bool(b["strict_success"]))
    cam_match = nd.get("cam_stage_counts") == rd.get("cam_stage_counts")
    print(f"[PARITY] {np_p.name:40s} vs {rp_p.name:36s} ({anchor}): id_diff={n_id_diff} strict_diff={n_st_diff} cam_match={cam_match}")
    if len(ne) != len(re) or n_id_diff != 0 or n_st_diff != 0 or not cam_match:
        ok_all = False

if not ok_all:
    sys.exit(1)
print("[PARITY] ALL 10 CROSS-RUN ANCHOR CHECKS BIT-IDENTICAL!")
PY

echo "================================================================"
echo "[B1B2] Completed at $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
if [ -s "$FAILED_STEPS_FILE" ]; then
    echo "[B1B2] FAILED STEPS:"
    cat "$FAILED_STEPS_FILE"
    exit 1
fi
echo "[B1B2] ALL B1 + B2 FOLLOW-UP STEPS PASSED WITH 0 FAILURES!"
echo "================================================================"
