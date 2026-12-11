#!/usr/bin/env bash
# 12-core copy of v2_run_dreamerv3.sh for the AutoDL container weste:51516 (2026-12-10).
# Differences from v2_run_dreamerv3.sh, nothing else changed:
#   1. Worker counts are read at the start of each step from $WCFG (files train_workers / eval_workers,
#      default 6) instead of the fixed 24 / 16 of the 128-core container, so they can be raised when the
#      CPU frees up. Worker count changes only speed (each episode carries its own seed).
#   2. The start-up wait no longer blocks on any live v2_eval_cadfree.py process (a separate force-trace
#      analysis runs beside it); it still requires all prior Stage 2 / 2B result files to be complete.
#   3. Its own lock file, so it cannot run twice.
# DreamIn v2 Stage 2C: Fair Zero-Offline DreamerV3 (Hafner et al., Nature 2025) External MBRL Baseline.
#
# Waits cleanly until BOTH Stage 2 (5 JSONs) AND Stage 2B (mf_strong, 4 JSONs) reach complete=True
# and all prior AutoDL training/eval jobs exit, so zero GPU/CPU contention occurs.
#
# Protocol parity:
#   - High-replay dmc_proprio regime: --batch-size 64 --batch-length 64 --train-ratio 256 (compiled RSSM).
#   - 1x parity (3 seeds: s0, s1, s2): 48 rounds x 48 eps x 240 steps = 552,960 steps (1.01x DreamIn).
#   - 2x extension (s0 via --resume): 96 rounds = 1,105,920 steps (2.03x DreamIn).
#   - Symmetric 5-candidate dev selection grid per variant on {dev, dev_inj} (4-port equal-weight macro).
#   - Locked 4-suite eval (final_eval_dreamerv3.json) + 3 stress tests (paired --seed 20261208).
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

REPO="${REPO:-/root/autodl-tmp/blind_insertion_v2}"
PY="${PY:-/root/miniconda3/envs/wmins/bin/python}"
cd "$REPO"
mkdir -p logs_v2 runs_v2_cadfree results_v2_cadfree
RUNS=runs_v2_cadfree
RES=results_v2_cadfree
STATUS=logs_v2/dreamerv3_status.tsv
WCFG="${WCFG:-/root/autodl-tmp/force_trace/workers}"
tw() { cat "$WCFG/train_workers" 2>/dev/null || echo 6; }
ew() { cat "$WCFG/eval_workers" 2>/dev/null || echo 6; }

exec 7>logs_v2/.dreamerv3_12c.lock
if ! flock -n 7; then echo "[DREAMERV3] another dreamerv3 instance is running"; exit 1; fi
trap '' HUP
CHILD_PIDS=()
collect_tree() { local p="$1" c; for c in $(pgrep -P "$p" 2>/dev/null || true); do collect_tree "$c"; done; echo "$p"; }
cleanup() {
    set +e
    local targets=() p t
    for p in ${CHILD_PIDS[@]+"${CHILD_PIDS[@]}"}; do
        while IFS= read -r t; do [[ -n "$t" ]] && targets+=("$t"); done < <(collect_tree "$p")
    done
    for t in ${targets[@]+"${targets[@]}"}; do kill -TERM "$t" 2>/dev/null || true; done
    sleep 2
    for t in ${targets[@]+"${targets[@]}"}; do kill -KILL "$t" 2>/dev/null || true; done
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

prior_stages_complete() {
    local f
    for f in final_eval_s2_main.json final_eval_s2_abl.json stress_clearance_025.json \
             stress_clearance_015.json stress_jitter_5deg_3mm.json \
             final_eval_mf_strong.json stress_mf_strong_025.json \
             stress_mf_strong_015.json stress_mf_strong_jitter.json; do
        is_done "$RES/$f" || return 1
    done
    return 0
}

has_live_prior() {
    ps -u "$(id -u)" -ww -o stat=,comm=,args= | awk '
        $1 !~ /^Z/ && $2 ~ /^(bash|sh|python)/ &&
        (index($0, "v2_run_" "stage2.sh") > 0 || index($0, "v2_run_" "mf_strong.sh") > 0 || index($0, "run_jitter_" "lane4.sh") > 0 || index($0, "train_cam_" "dyna.py") > 0 || index($0, "v2_eval_" "cadfree.py") > 0) {
            found = 1
        }
        END { exit(found ? 0 : 1) }
    '
}

# Wait cleanly until Stage 2 + Stage 2B MF-Strong finish completely
waited=0
while ! prior_stages_complete; do
    if [[ $waited -eq 0 ]]; then
        echo -e "$(date +%F_%T)\twait_prior_done\tWAIT" >> "$STATUS"
        waited=1
    fi
    sleep 60 7>&- &
    CHILD_PIDS=($!)
    wait "$!"
    CHILD_PIDS=()
done
if [[ $waited -eq 1 ]]; then
    echo -e "$(date +%F_%T)\twait_prior_done\tOK" >> "$STATUS"
fi

# Preflight
[[ -f "$RES/T_hp_nominal.json" ]] || { echo "[DREAMERV3] missing $RES/T_hp_nominal.json"; exit 1; }
[[ -s "data/split.json" ]] || { echo "[DREAMERV3] missing data/split.json"; exit 1; }

run_step() {  # run_step <status_name> <log_name> <done-file> <cmd...>
    local name="$1" log_name="$2" done_f="$3"; shift 3
    if is_done "$done_f"; then echo -e "$(date +%F_%T)\t$name\tSKIP(done)" >> "$STATUS"; return 0; fi
    echo -e "$(date +%F_%T)\t$name\tSTART" >> "$STATUS"
    local t0=$SECONDS rc=0 pid=""
    "$@" >> "logs_v2/$log_name.log" 2>&1 7>&- &
    pid=$!
    CHILD_PIDS+=("$pid")
    if wait "$pid"; then
        rc=0
    else
        rc=$?
    fi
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

train_dv3() {  # train_dv3 <name> <seed> <rounds> <workers>
    local name="$1" seed="$2" rounds="$3" workers="$4"
    local last=$((rounds - 1))
    local resume=()
    [[ -f "$RUNS/$name/train_state.pt" ]] && resume=(--resume)
    run_step "train_${name}_r${rounds}" "train_${name}" "$RUNS/$name/ckpt_r$last.pt" \
        "$PY" scripts/v2_train_dreamerv3.py \
        --seed "$seed" \
        --rounds "$rounds" \
        --online-eps-per-round 48 \
        --horizon 240 \
        --batch-size 64 \
        --batch-length 64 \
        --train-ratio 256 \
        --pretrain-steps 100 \
        --grasp-stats-decay 0.95 \
        --out "$RUNS/$name" \
        --workers "$workers" \
        ${resume[@]+"${resume[@]}"}
}

# ==============================================================================
# Wave DV3-1 (sequential at 24w to saturate 16-core cap with zero GPU contention):
#   1x parity (48 rounds = 552,960 steps = 1.01x DreamIn), 3 seeds (s0, s1, s2)
# ==============================================================================
train_dv3 dreamerv3_s0 0 48 "$(tw)"
train_dv3 dreamerv3_s1 1 48 "$(tw)"
train_dv3 dreamerv3_s2 2 48 "$(tw)"

# ==============================================================================
# Wave DV3-2: 2x budget extension on dreamerv3_s0 (96 rounds = 1,105,920 steps)
# ==============================================================================
train_dv3 dreamerv3_s0 0 96 "$(tw)"

# ==============================================================================
# Wave DV3-3A: Symmetric 5-candidate dev sweep & exact 4-port macro selection
# ==============================================================================
CTRL_DEV=()
REQ_CKPTS=()
for s in 0 1 2; do
    for r in 31 35 39 43 47; do
        rr=$(printf %02d "$r")
        ck="$RUNS/dreamerv3_s${s}/ckpt_r${r}.pt"
        REQ_CKPTS+=("$ck")
        CTRL_DEV+=(--ctrl "dreamerv3_1x_s${s}@r${rr}=$ck")
    done
done
for r in 79 83 87 91 95; do
    rr=$(printf %02d "$r")
    ck="$RUNS/dreamerv3_s0/ckpt_r${r}.pt"
    REQ_CKPTS+=("$ck")
    CTRL_DEV+=(--ctrl "dreamerv3_2x_s0@r${rr}=$ck")
done

for ck in "${REQ_CKPTS[@]}"; do
    [[ -s "$ck" ]] || { echo "[DREAMERV3] missing checkpoint before dev sweep: $ck" >&2; exit 1; }
done

run_step dev_sweep_dreamerv3 dev_sweep_dreamerv3 "$RES/dev_sweep_dreamerv3.json" \
    "$PY" scripts/v2_eval_cadfree.py --suites dev dev_inj --seed 20261208 --workers "$(ew)" \
    --out "$RES/dev_sweep_dreamerv3.json" "${CTRL_DEV[@]}"

run_step dev_select_dreamerv3 dev_select_dreamerv3 "$RES/selected_dreamerv3.json" \
    "$PY" scripts/v2_select_dev.py --dev-json "$RES/dev_sweep_dreamerv3.json" --out "$RES/selected_dreamerv3.json"

# ==============================================================================
# Wave DV3-3B: Locked 4-suite eval + 3 stress tests (paired --seed 20261208, 24w)
# ==============================================================================
PY_ALL="$("$PY" - "$RES/selected_dreamerv3.json" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
assert d.get("complete") is True and d.get("selection_split") == "dev"
for k in sorted(d["selected"]):
    print("--ctrl"); print(f"{k}={d['selected'][k]['spec']}")
PYEOF
)"
[[ -n "$PY_ALL" ]] || { echo "[DREAMERV3] failed to parse selected_dreamerv3.json"; exit 1; }
mapfile -t FINAL_ALL <<< "$PY_ALL"

PY_STRESS="$("$PY" - "$RES/selected_dreamerv3.json" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
assert d.get("complete") is True and d.get("selection_split") == "dev"
s = d["selected"]
for k in ("dreamerv3_1x_s0", "dreamerv3_2x_s0"):
    print("--ctrl"); print(f"{k}={s[k]['spec']}")
PYEOF
)"
[[ -n "$PY_STRESS" ]] || { echo "[DREAMERV3] failed to parse stress controllers"; exit 1; }
mapfile -t FINAL_STRESS <<< "$PY_STRESS"

run_step final_eval_dreamerv3 final_eval_dreamerv3 "$RES/final_eval_dreamerv3.json" \
    "$PY" scripts/v2_eval_cadfree.py --allow-test --seed 20261208 \
    --suites test test_inj unseen_f unseen_g --workers "$(ew)" \
    --out "$RES/final_eval_dreamerv3.json" "${FINAL_ALL[@]}"

run_step stress_dreamerv3_025 stress_dreamerv3_025 "$RES/stress_dreamerv3_025.json" \
    "$PY" scripts/v2_eval_cadfree.py --allow-test --seed 20261208 --clearance-mm 0.25 \
    --suites test test_inj unseen_f --workers "$(ew)" \
    --out "$RES/stress_dreamerv3_025.json" "${FINAL_STRESS[@]}"

run_step stress_dreamerv3_015 stress_dreamerv3_015 "$RES/stress_dreamerv3_015.json" \
    "$PY" scripts/v2_eval_cadfree.py --allow-test --seed 20261208 --clearance-mm 0.15 \
    --suites test test_inj unseen_f --workers "$(ew)" \
    --out "$RES/stress_dreamerv3_015.json" "${FINAL_STRESS[@]}"

run_step stress_dreamerv3_jitter stress_dreamerv3_jitter "$RES/stress_dreamerv3_jitter.json" \
    "$PY" scripts/v2_eval_cadfree.py --allow-test --seed 20261208 \
    --grasp-pitch-jitter-deg 5.0 --grasp-pos-jitter-mm 3.0 \
    --suites test test_inj --workers "$(ew)" \
    --out "$RES/stress_dreamerv3_jitter.json" "${FINAL_STRESS[@]}"

echo "[DREAMERV3] ALL WAVES COMPLETE!"
