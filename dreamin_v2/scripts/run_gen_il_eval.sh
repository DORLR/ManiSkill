#!/usr/bin/env bash
# DM (Diffusion Policy) + FM (Flow Matching Policy) Evaluation Suite:
# Phase 0: Lock coordination (waits atomically on training & B1/B2 locks -> zero VRAM/Vulkan race) + preflight
# Phase 1: Locked `dev` checkpoint sweep (90 eps, stride-2 grid r1..r17, u_cap=2.0 mm, zero `test` access)
# Phase 2: Locked `dev` checkpoint selection (`selected_gen_il_checkpoints.json`, atomic mtime-preserving update)
# Phase 3: All 6 paired live-camera final suites (`eval_gen_il_*.json`, 8 Vulkan workers, `cat_ar_gru_s0` anchor) + post-validation
# Phase 4: Automated 6-suite cross-run bit-identical anchor parity verification vs `eval_final_*.json`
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
exec 9>logs/.gen_il_eval.lock
if ! flock -n 9; then
    echo "[GEN-IL-EVAL] ERROR: Another run_gen_il_eval.sh instance is already running."
    exit 1
fi

# Prevent overlap with run_rs2_overnight.sh
if [ -f logs/.rs2_overnight.lock ]; then
    exec 7<logs/.rs2_overnight.lock
    if ! flock -n 7; then
        echo "[GEN-IL-EVAL] ERROR: run_rs2_overnight.sh is currently active."
        exec 7<&-
        exit 1
    fi
    exec 7<&-
fi

trap '' HUP
CHILD_PIDS=()
SEL_TMP=""

collect_tree() {
    local p="$1" c
    for c in $(pgrep -P "$p" 2>/dev/null || true); do
        collect_tree "$c"
    done
    printf '%s\n' "$p"
}

cleanup_children() {
    trap - INT TERM
    echo "[GEN-IL-EVAL] Signal received; terminating child trees: ${CHILD_PIDS[*]:-none}"
    local all_pids=() pid d
    for pid in "${CHILD_PIDS[@]}"; do
        while IFS= read -r d; do
            [ -n "$d" ] && all_pids+=("$d")
        done < <(collect_tree "$pid")
    done
    if [ "${#all_pids[@]}" -gt 0 ]; then
        kill -TERM "${all_pids[@]}" 2>/dev/null || true
        sleep 2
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

wait_for_lock_release() {
    local lock_file="$1" label="$2"
    if [ -f "$lock_file" ]; then
        echo "[GEN-IL-EVAL] Waiting atomically for ${label} (${lock_file}) to finish..."
        flock -s "$lock_file" true 9>&- &
        local wpid=$!
        CHILD_PIDS=("$wpid")
        wait "$wpid"
        CHILD_PIDS=()
        echo "[GEN-IL-EVAL] ${label} lock released @ $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
    fi
}

STATUS_FILE="logs/gen_il_eval_status.tsv"
FAILED_STEPS_FILE="logs/.gen_il_eval_failed_steps.txt"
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
    ) 8>>logs/.gen_il_eval_status_write.lock
}

wait_stream() {
    local name="$1" pid="$2" rc=0
    set +e
    wait "$pid"
    rc=$?
    set -e
    if [ "$rc" -ne 0 ]; then
        echo "[GEN-IL-EVAL WARN] Stream ${name} (pid=${pid}) exited rc=${rc}"
        record_status "stream_${name}" "FAIL" "$rc" 0
    fi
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

check_eval_valid() {
    local out_json="$1" suite="$2" u_cap="$3" min_eps="$4"
    shift 4
    "$PY" scripts/check_eval_json.py \
        --json "$out_json" --suite "$suite" --u-cap "$u_cap" --steps 160 \
        --min-episodes "$min_eps" --controllers "$@"
}

check_gen_complete() {
    local rdir="$1" expected_method="$2" expected_seed="$3"
    [ -s "${rdir}/config.json" ] && [ -s "${rdir}/metrics.jsonl" ] && [ -s "${rdir}/run_summary.json" ] || return 1
    local r
    for r in {0..17}; do
        [ -s "${rdir}/ckpt_r${r}.pt" ] || return 1
    done
    "$PY" - "$rdir" "$expected_method" "$expected_seed" << 'PY'
import json, math, sys
from pathlib import Path
rdir = Path(sys.argv[1])
exp_method = sys.argv[2]
exp_seed = int(sys.argv[3])
exp_inf = 16 if exp_method == "dm" else 8
try:
    cfg = json.loads((rdir / "config.json").read_text(encoding="utf-8"))
    assert cfg.get("method") == exp_method
    assert int(cfg.get("seed", -1)) == exp_seed
    assert int(cfg.get("rounds", -1)) == 18
    assert int(cfg.get("steps_per_round", -1)) == 500
    assert int(cfg.get("chunk_horizon", -1)) == 8
    assert int(cfg.get("n_action_steps", -1)) == 4
    assert int(cfg.get("cond_dim", -1)) == 256
    assert int(cfg.get("noise_steps", -1)) == 100
    assert int(cfg.get("inference_steps", -1)) == exp_inf
    assert math.isclose(float(cfg.get("emp_cam_prob", -1.0)), 0.50, rel_tol=0.0, abs_tol=1e-6)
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
echo "[GEN-IL-EVAL] Started at $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
df -h /root/autodl-tmp | tail -n 1
echo "================================================================"

# Phase 0: Atomic Lock Coordination (zero TOCTOU VRAM/Vulkan OOM race with DM/FM training or B1/B2)
wait_for_lock_release "logs/.gen_il_train.lock" "run_gen_il_train.sh"
wait_for_lock_release "logs/.b1_b2_followup.lock" "run_b1_b2_followup.sh"

# Re-check run_rs2_overnight.sh lock after waiting (guards against launches started during wait)
if [ -f logs/.rs2_overnight.lock ]; then
    exec 7<logs/.rs2_overnight.lock
    if ! flock -n 7; then
        echo "[GEN-IL-EVAL] ERROR: run_rs2_overnight.sh became active while waiting."
        exec 7<&-
        exit 1
    fi
    exec 7<&-
fi

# Defense-in-depth: ensure zero stray eval_live_cam.py processes remain before installing & allocating GPU+Vulkan
if pgrep -f "scripts/eval_live_cam\.py" >/dev/null 2>&1; then
    echo "[GEN-IL-EVAL] ERROR: Unexpected stray scripts/eval_live_cam.py process is still active."
    exit 1
fi

# Atomically install Round-2 audited DM/FM-capable eval_live_cam.py strictly AFTER B1+B2 exited
if [ -s "scripts/eval_live_cam_gen_staged.py" ]; then
    mv -f scripts/eval_live_cam_gen_staged.py scripts/eval_live_cam.py
    echo "[GEN-IL-EVAL] Atomically installed staged DM/FM-capable scripts/eval_live_cam.py"
fi
"$PY" -m py_compile scripts/eval_live_cam.py blindins/gen_policy.py

for req in \
    "data/split.json" \
    "results/selected_dev_checkpoints.json" \
    "results/eval_final_unseen_f.json" \
    "results/eval_final_unseen_g.json" \
    "results/eval_final_test_ucap20.json" \
    "results/eval_final_test_ucap125.json" \
    "results/eval_final_clearance.json" \
    "results/eval_final_ood_err.json"; do
    if [ ! -s "$req" ]; then
        echo "[GEN-IL-EVAL] ERROR: Missing preflight asset: ${req}"
        exit 1
    fi
done

CAT_S0_ANCHOR=$("$PY" scripts/build_final_eval_args.py \
    --selected results/selected_dev_checkpoints.json \
    --runs cat_ar_gru_s0)
if [ -z "$CAT_S0_ANCHOR" ]; then
    echo "[GEN-IL-EVAL] ERROR: Failed to resolve cat_ar_gru_s0 anchor"
    exit 1
fi
echo "[GEN-IL-EVAL] Verified anchor: ${CAT_S0_ANCHOR}"

# Phase 1: Locked `dev` evaluation (uniform stride-2 grid r1,3,5,7,9,11,13,15,17 covering early-to-final cosine schedule)
DEV_ROUNDS=(1 3 5 7 9 11 13 15 17)
READY_SPECS=()
READY_NAMES=()

for method in dm fm; do
    for s in 0 1 2; do
        rname="il_${method}_s${s}"
        rdir="runs/${rname}"
        if ! check_gen_complete "$rdir" "$method" "$s"; then
            echo "[GEN-IL-EVAL WARN] Incomplete or mismatched ${rdir}; skipping dev eval"
            record_status "dev_${rname}" "FAIL" 2 0
            continue
        fi
        DEV_CTRLS=()
        for r in "${DEV_ROUNDS[@]}"; do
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
            READY_SPECS+=("${rname}=${out_dev}:${rdir}")
            READY_NAMES+=("${rname}")
        else
            echo "[GEN-IL-EVAL WARN] Invalid or missing dev JSON for ${rname}: ${out_dev}"
            record_status "dev_invalid_${rname}" "FAIL" 1 0
        fi
    done
done

if [ "${#READY_SPECS[@]}" -eq 0 ]; then
    echo "[GEN-IL-EVAL] ERROR: Zero valid DM/FM dev JSONs available."
    exit 1
fi

# Phase 2: Locked `dev` checkpoint selection (zero `test` access)
SEL_GEN="results/selected_gen_il_checkpoints.json"
SEL_TMP="results/.selected_gen_il_checkpoints.tmp.$$.json"
run_step "select_gen_il_dev_ckpts" "$PY" scripts/select_dev_ckpts.py \
    --out "$SEL_TMP" --runs "${READY_SPECS[@]}"
if [ -f "$SEL_GEN" ] && cmp -s "$SEL_TMP" "$SEL_GEN"; then
    rm -f "$SEL_TMP"
    echo "[GEN-IL-EVAL] ${SEL_GEN} unchanged (mtime preserved)"
else
    mv -f "$SEL_TMP" "$SEL_GEN"
    echo "[GEN-IL-EVAL] Updated ${SEL_GEN}"
fi
SEL_TMP=""

GEN_CTRLS_RAW=$("$PY" scripts/build_final_eval_args.py \
    --selected "$SEL_GEN" \
    --runs "${READY_NAMES[@]}")
if [ -z "$GEN_CTRLS_RAW" ]; then
    echo "[GEN-IL-EVAL] ERROR: build_final_eval_args.py returned empty controller list"
    exit 1
fi
mapfile -t GEN_CTRLS <<< "$GEN_CTRLS_RAW"
GEN_EVAL_CTRLS=("${CAT_S0_ANCHOR}" "${GEN_CTRLS[@]}")
echo "[GEN-IL-EVAL] Phase 3: Paired 6-suite eval (${#GEN_EVAL_CTRLS[@]} controllers, 8 Vulkan workers)"

run_gen_eval() {
    local step="$1" suite="$2" u_cap="$3" min_eps="$4" out_json="$5"
    shift 5
    if "$PY" scripts/check_eval_json.py \
        --json "$out_json" --suite "$suite" --u-cap "$u_cap" --steps 160 --min-episodes "$min_eps" \
        --controllers "${GEN_EVAL_CTRLS[@]}" --newer-than "$SEL_GEN"; then
        echo "[EVAL SKIP] Valid cached ${out_json}"
        record_status "$step" "SKIP_VALID" 0 0
        return 0
    fi
    (
        run_step "$step" env PYTHONUNBUFFERED=1 "$PY" scripts/eval_live_cam.py \
            --suite "$suite" --u-cap "$u_cap" --steps 160 --workers 8 \
            --split data/split.json --out "$out_json" "$@" \
            --controllers "${GEN_EVAL_CTRLS[@]}"
    ) 9>&- &
    PID_EV=$!; CHILD_PIDS=("$PID_EV")
    wait_stream "$step" "$PID_EV"
    CHILD_PIDS=()
    if ! "$PY" scripts/check_eval_json.py \
        --json "$out_json" --suite "$suite" --u-cap "$u_cap" --steps 160 --min-episodes "$min_eps" \
        --controllers "${GEN_EVAL_CTRLS[@]}" --newer-than "$SEL_GEN"; then
        echo "[GEN-IL-EVAL WARN] Post-validation failed for ${out_json}"
        record_status "${step}_invalid" "FAIL" 1 0
    fi
}

run_gen_eval "eval_gen_il_unseen_f"     unseen_f  2.0  72  results/eval_gen_il_unseen_f.json     --episodes-per-grasp 6
run_gen_eval "eval_gen_il_test_ucap20"  test      2.0  180 results/eval_gen_il_test_ucap20.json  --episodes-per-grasp 15
run_gen_eval "eval_gen_il_test_ucap125" test      1.25 180 results/eval_gen_il_test_ucap125.json --episodes-per-grasp 15
run_gen_eval "eval_gen_il_clearance"    clearance 2.0  180 results/eval_gen_il_clearance.json    --clearances-mm 0.50 0.25 0.15 --episodes-per-grasp 5
run_gen_eval "eval_gen_il_unseen_g"     unseen_g  2.0  276 results/eval_gen_il_unseen_g.json     --episodes-per-grasp 6
run_gen_eval "eval_gen_il_ood_err"      ood_err   2.0  300 results/eval_gen_il_ood_err.json      --ood-radii-mm 2.0 3.0 4.0 5.0 6.0 --episodes-per-grasp 5

# Phase 4: Automated 6-Suite Cross-Run Paired Anchor Parity Verification
run_step "verify_gen_il_anchor_parity" "$PY" - << 'PY' || true
import json, sys
from pathlib import Path

pairs = [
    ("results/eval_gen_il_unseen_f.json",     "results/eval_final_unseen_f.json",     "cat_ar_gru_s0"),
    ("results/eval_gen_il_unseen_g.json",     "results/eval_final_unseen_g.json",     "cat_ar_gru_s0"),
    ("results/eval_gen_il_test_ucap20.json",  "results/eval_final_test_ucap20.json",  "cat_ar_gru_s0"),
    ("results/eval_gen_il_test_ucap125.json", "results/eval_final_test_ucap125.json", "cat_ar_gru_s0"),
    ("results/eval_gen_il_clearance.json",    "results/eval_final_clearance.json",    "cat_ar_gru_s0"),
    ("results/eval_gen_il_ood_err.json",      "results/eval_final_ood_err.json",      "cat_ar_gru_s0"),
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
    print(f"[PARITY] {np_p.name:36s} vs {rp_p.name:34s} ({anchor}): id_diff={n_id_diff} strict_diff={n_st_diff} cam_match={cam_match}")
    if len(ne) == 0 or len(ne) != len(re) or n_id_diff != 0 or n_st_diff != 0 or not cam_match:
        ok_all = False

if not ok_all:
    sys.exit(1)
print("[PARITY] ALL 6 GEN-IL CROSS-RUN ANCHOR CHECKS BIT-IDENTICAL!")
PY

echo "================================================================"
echo "[GEN-IL-EVAL] Completed at $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
if [ -s "$FAILED_STEPS_FILE" ]; then
    echo "[GEN-IL-EVAL] FAILED STEPS:"
    cat "$FAILED_STEPS_FILE"
    exit 1
fi
echo "[GEN-IL-EVAL] ALL DM + FM EVALUATION STEPS PASSED WITH 0 FAILURES!"
echo "================================================================"
