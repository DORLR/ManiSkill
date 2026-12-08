#!/usr/bin/env bash
# DreamIn v2 Stage 2B: Fair High-UTD Model-Free Recurrent PPO Baseline (v1-parity update density).
#
# Motivation:
#   In Stage 2, `modelfree_s0/s1/s2` inherited DreamIn's WM defaults (--online-eps-per-round 96,
#   --ppo-epochs 4 -> 23,040 steps/update, 694 grad updates per 1M steps), 4.5x fewer gradient
#   updates per real step than v1's tuned MF-PPO (10,240 steps/update, ppo_epochs=8 -> 3,125/1M).
#   This standalone script runs a fair, high-UTD MF-PPO baseline (--online-eps-per-round 48 = 11,520
#   steps/round, --ppo-epochs 8, --ppo-minibatches 4 -> 2,778 grad updates per 1M real steps):
#     - 1x parity (3 seeds: s0, s1, s2): 48 rounds = 552,960 steps (1.01x DreamIn's 545,280 steps).
#     - Crossover curve (s0): continued via --resume to 480 rounds = 5,529,600 steps (10.14x DreamIn)
#       evaluating 1x / 2x / 4x / 6x / 8x / 10x checkpoints on identical locked v2 suites (--seed 20261208).
#
# Safety:
#   Waits until all 5 Stage 2 locked JSONs reach complete=True and no Stage 2 eval process is alive,
#   so it never competes with Stage 2's active Vulkan workers or GPU VRAM.
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

REPO="${REPO:-/root/autodl-tmp/blind_insertion_v2}"
PY="${PY:-/root/miniconda3/envs/wmins/bin/python}"
cd "$REPO"
mkdir -p logs_v2 runs_v2_cadfree results_v2_cadfree
RUNS=runs_v2_cadfree
RES=results_v2_cadfree
STATUS=logs_v2/mf_strong_status.tsv

exec 8>logs_v2/.mf_strong.lock
if ! flock -n 8; then echo "[MF_STRONG] another mf_strong instance is running"; exit 1; fi
trap '' HUP
CHILD_PIDS=()
collect_tree() { local p="$1" c; for c in $(pgrep -P "$p" 2>/dev/null || true); do collect_tree "$c"; done; echo "$p"; }
cleanup() {
    local targets=() p t
    for p in "${CHILD_PIDS[@]}"; do
        while IFS= read -r t; do [[ -n "$t" ]] && targets+=("$t"); done < <(collect_tree "$p")
    done
    for t in "${targets[@]}"; do kill -TERM "$t" 2>/dev/null || true; done
    sleep 2
    for t in "${targets[@]}"; do kill -KILL "$t" 2>/dev/null || true; done
    exit 130
}
trap cleanup INT TERM

is_done() {
    local done_f="$1"
    [[ -s "$done_f" ]] || return 1
    if [[ "$done_f" == *.json ]]; then
        "$PY" -c 'import json, sys; d = json.load(open(sys.argv[1])); assert d.get("complete") is True' "$done_f" 2>/dev/null || return 1
    fi
    return 0
}

stage2_all_complete() {
    local f
    for f in final_eval_s2_main.json final_eval_s2_abl.json stress_clearance_025.json \
             stress_clearance_015.json stress_jitter_5deg_3mm.json; do
        is_done "$RES/$f" || return 1
    done
    return 0
}

has_live_stage2() {
    ps -u "$(id -u)" -ww -o stat=,comm=,args= | awk '
        $1 !~ /^Z/ && $2 ~ /^(bash|sh|python)/ &&
        (index($0, "v2_run_" "stage2.sh") > 0 || index($0, "v2_eval_" "cadfree.py") > 0 || index($0, "run_jitter_" "lane4.sh") > 0) {
            found = 1
        }
        END { exit(found ? 0 : 1) }
    '
}

# Wait cleanly until Stage 2 finishes all 5 JSONs and releases GPU/CPU resources
waited=0
while ! stage2_all_complete || has_live_stage2; do
    if [[ $waited -eq 0 ]]; then
        echo -e "$(date +%F_%T)\twait_stage2_done\tWAIT" >> "$STATUS"
        waited=1
    fi
    sleep 60 &
    CHILD_PIDS=($!)
    wait "$!"
    CHILD_PIDS=()
done
if [[ $waited -eq 1 ]]; then
    echo -e "$(date +%F_%T)\twait_stage2_done\tOK" >> "$STATUS"
fi

# Preflight: ensure v2 protocol assets and native v2 metadata guards pass
[[ -f "$RES/T_hp_nominal.json" ]] || { echo "[MF_STRONG] missing $RES/T_hp_nominal.json"; exit 1; }
[[ -s "data_v2/v2_train_states.npz" ]] || { echo "[MF_STRONG] missing data_v2/v2_train_states.npz"; exit 1; }
"$PY" -c 'import json; d = json.load(open("data_v2/v2_train_states_meta.json")); assert d.get("complete") is True and d.get("zero_v1_rows") is True and d.get("protocol") == "dreamin_v2_cadfree"' \
    || { echo "[MF_STRONG] invalid data_v2/v2_train_states_meta.json"; exit 1; }

run_step() {  # run_step <status_name> <log_name> <done-file> <cmd...>
    local name="$1" log_name="$2" done_f="$3"; shift 3
    if is_done "$done_f"; then echo -e "$(date +%F_%T)\t$name\tSKIP(done)" >> "$STATUS"; return 0; fi
    echo -e "$(date +%F_%T)\t$name\tSTART" >> "$STATUS"
    local t0=$SECONDS rc=0 pid=""
    "$@" >> "logs_v2/$log_name.log" 2>&1 8>&- &
    pid=$!
    CHILD_PIDS+=("$pid")
    if wait "$pid"; then
        rc=0
    else
        rc=$?
    fi
    # Remove completed pid from CHILD_PIDS (safe under set -eu)
    local next=() p
    for p in ${CHILD_PIDS[@]+"${CHILD_PIDS[@]}"}; do
        if [[ "$p" != "$pid" ]]; then next+=("$p"); fi
    done
    CHILD_PIDS=(${next[@]+"${next[@]}"})
    if [[ $rc -eq 0 ]]; then
        echo -e "$(date +%F_%T)\t$name\tOK\t$((SECONDS - t0))s" >> "$STATUS"
        return 0
    else
        echo -e "$(date +%F_%T)\t$name\tFAIL($rc)\t$((SECONDS - t0))s" >> "$STATUS"
        return "$rc"
    fi
}

wait_wave() {
    local label="$1" fail=0 p
    for p in "${CHILD_PIDS[@]}"; do wait "$p" || fail=1; done
    CHILD_PIDS=()
    if [[ $fail -ne 0 ]]; then echo "[MF_STRONG] $label failed; see $STATUS"; exit 1; fi
}

train_mf_strong() {  # train_mf_strong <name> <seed> <rounds> <workers>
    local name="$1" seed="$2" rounds="$3" workers="$4"
    local last=$((rounds - 1))
    local resume=()
    [[ -f "$RUNS/$name/train_state.pt" ]] && resume=(--resume)
    run_step "train_${name}_r${rounds}" "train_${name}" "$RUNS/$name/ckpt_r$last.pt" \
        "$PY" scripts/train_cam_dyna.py \
        --states data_v2/v2_train_states.npz \
        --mode modelfree_gru \
        --seed "$seed" \
        --rounds "$rounds" \
        --online-eps-per-round 48 \
        --ppo-epochs 8 \
        --ppo-minibatches 4 \
        --out "$RUNS/$name" \
        --workers "$workers" \
        "${resume[@]}"
}

# ==============================================================================
# Wave MF-1: 1x parity (48 rounds = 552,960 steps = 1.01x DreamIn), 3 seeds (3x8=24 CPUs)
# ==============================================================================
( train_mf_strong mf_strong_s0 0 48 8 ) & CHILD_PIDS+=($!)
( train_mf_strong mf_strong_s1 1 48 8 ) & CHILD_PIDS+=($!)
( train_mf_strong mf_strong_s2 2 48 8 ) & CHILD_PIDS+=($!)
wait_wave "MF1_1x_3seeds"

# ==============================================================================
# Wave MF-2: Long-horizon crossover on mf_strong_s0 up to 5.53M steps (10.14x DreamIn)
# Recycled CPU PhysX worker pools every ~72-96 rounds via --resume.
# ==============================================================================
for stage_rounds in 120 200 288 384 480; do
    train_mf_strong mf_strong_s0 0 "$stage_rounds" 24
done

# ==============================================================================
# Wave MF-3A: Dev sweep (dev + dev_inj) & exact 4-port macro selection
# ==============================================================================
CTRL_DEV=()
REQ_CKPTS=()
for s in 0 1 2; do
    for r in 35 39 43 47; do
        rr=$(printf %02d "$r")
        ck="$RUNS/mf_strong_s${s}/ckpt_r${r}.pt"
        REQ_CKPTS+=("$ck")
        CTRL_DEV+=(--ctrl "mf_strong_1x_s${s}@r${rr}=$ck")
    done
done
for r in 87 91 95; do
    rr=$(printf %03d "$r")
    ck="$RUNS/mf_strong_s0/ckpt_r${r}.pt"
    REQ_CKPTS+=("$ck")
    CTRL_DEV+=(--ctrl "mf_strong_2x_s0@r${rr}=$ck")
done
for r in 175 183 191; do
    rr=$(printf %03d "$r")
    ck="$RUNS/mf_strong_s0/ckpt_r${r}.pt"
    REQ_CKPTS+=("$ck")
    CTRL_DEV+=(--ctrl "mf_strong_4x_s0@r${rr}=$ck")
done
for r in 271 279 287; do
    rr=$(printf %03d "$r")
    ck="$RUNS/mf_strong_s0/ckpt_r${r}.pt"
    REQ_CKPTS+=("$ck")
    CTRL_DEV+=(--ctrl "mf_strong_6x_s0@r${rr}=$ck")
done
for r in 367 375 383; do
    rr=$(printf %03d "$r")
    ck="$RUNS/mf_strong_s0/ckpt_r${r}.pt"
    REQ_CKPTS+=("$ck")
    CTRL_DEV+=(--ctrl "mf_strong_8x_s0@r${rr}=$ck")
done
for r in 463 471 479; do
    rr=$(printf %03d "$r")
    ck="$RUNS/mf_strong_s0/ckpt_r${r}.pt"
    REQ_CKPTS+=("$ck")
    CTRL_DEV+=(--ctrl "mf_strong_10x_s0@r${rr}=$ck")
done

for ck in "${REQ_CKPTS[@]}"; do
    [[ -s "$ck" ]] || { echo "[MF_STRONG] missing checkpoint before dev sweep: $ck" >&2; exit 1; }
done

run_step dev_sweep_mf_strong dev_sweep_mf_strong "$RES/dev_sweep_mf_strong.json" \
    "$PY" scripts/v2_eval_cadfree.py --suites dev dev_inj --seed 20261208 --workers 18 \
    --out "$RES/dev_sweep_mf_strong.json" "${CTRL_DEV[@]}"

run_step dev_select_mf_strong dev_select_mf_strong "$RES/selected_mf_strong.json" \
    "$PY" scripts/v2_select_dev.py --dev-json "$RES/dev_sweep_mf_strong.json" --out "$RES/selected_mf_strong.json"

# ==============================================================================
# Wave MF-3B: Locked 4-suite eval + 3 stress tests (paired seed 20261208, 24w)
# ==============================================================================
PY_ALL="$("$PY" - "$RES/selected_mf_strong.json" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
assert d.get("complete") is True and d.get("selection_split") == "dev"
for k in sorted(d["selected"]):
    print("--ctrl"); print(f"{k}={d['selected'][k]['spec']}")
PYEOF
)"
[[ -n "$PY_ALL" ]] || { echo "[MF_STRONG] failed to parse selected_mf_strong.json"; exit 1; }
mapfile -t FINAL_ALL <<< "$PY_ALL"

PY_STRESS="$("$PY" - "$RES/selected_mf_strong.json" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
assert d.get("complete") is True and d.get("selection_split") == "dev"
s = d["selected"]
for k in ("mf_strong_1x_s0", "mf_strong_4x_s0", "mf_strong_10x_s0"):
    print("--ctrl"); print(f"{k}={s[k]['spec']}")
PYEOF
)"
[[ -n "$PY_STRESS" ]] || { echo "[MF_STRONG] failed to parse stress controllers"; exit 1; }
mapfile -t FINAL_STRESS <<< "$PY_STRESS"

run_step final_eval_mf_strong final_eval_mf_strong "$RES/final_eval_mf_strong.json" \
    "$PY" scripts/v2_eval_cadfree.py --allow-test --seed 20261208 \
    --suites test test_inj unseen_f unseen_g --workers 24 \
    --out "$RES/final_eval_mf_strong.json" "${FINAL_ALL[@]}"

run_step stress_mf_strong_025 stress_mf_strong_025 "$RES/stress_mf_strong_025.json" \
    "$PY" scripts/v2_eval_cadfree.py --allow-test --seed 20261208 --clearance-mm 0.25 \
    --suites test test_inj unseen_f --workers 24 \
    --out "$RES/stress_mf_strong_025.json" "${FINAL_STRESS[@]}"

run_step stress_mf_strong_015 stress_mf_strong_015 "$RES/stress_mf_strong_015.json" \
    "$PY" scripts/v2_eval_cadfree.py --allow-test --seed 20261208 --clearance-mm 0.15 \
    --suites test test_inj unseen_f --workers 24 \
    --out "$RES/stress_mf_strong_015.json" "${FINAL_STRESS[@]}"

run_step stress_mf_strong_jitter stress_mf_strong_jitter "$RES/stress_mf_strong_jitter.json" \
    "$PY" scripts/v2_eval_cadfree.py --allow-test --seed 20261208 \
    --grasp-pitch-jitter-deg 5.0 --grasp-pos-jitter-mm 3.0 \
    --suites test test_inj --workers 24 \
    --out "$RES/stress_mf_strong_jitter.json" "${FINAL_STRESS[@]}"

echo "[MF_STRONG] ALL WAVES COMPLETE!"
