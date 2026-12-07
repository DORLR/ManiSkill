#!/usr/bin/env bash
# DreamIn v2 Stage 1 (seed 0 only) orchestrator: train -> dev sweep -> dev selection -> locked final eval.
# Prerequisites (run manually first, results checked by a human): results_v2_cadfree/T_hp_nominal.json,
# smoke test, dev-only perception check.
# Outputs only under runs_v2_cadfree/ results_v2_cadfree/ logs_v2/ (v1 runs/ results/ are never touched).
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

REPO="${REPO:-/root/autodl-tmp/blind_insertion_v2}"
PY="${PY:-/root/miniconda3/envs/wmins/bin/python}"
cd "$REPO"
mkdir -p logs_v2 runs_v2_cadfree results_v2_cadfree
RUNS=runs_v2_cadfree
RES=results_v2_cadfree
STATUS=logs_v2/stage1_status.tsv

exec 9>logs_v2/.stage1.lock
if ! flock -n 9; then echo "[MASTER] another stage1 instance is running"; exit 1; fi
trap '' HUP
CHILD_PIDS=()
kill_tree() { local p="$1" c; for c in $(pgrep -P "$p" 2>/dev/null || true); do kill_tree "$c"; done; kill -TERM "$p" 2>/dev/null || true; }
cleanup() { for p in "${CHILD_PIDS[@]}"; do kill_tree "$p"; done; exit 130; }
trap cleanup INT TERM

[[ -f "$RES/T_hp_nominal.json" ]] || { echo "[MASTER] missing $RES/T_hp_nominal.json (run v2_calib_grasp.py first)"; exit 1; }
[[ -s "data_v2/v2_train_states.npz" ]] || { echo "[MASTER] missing data_v2/v2_train_states.npz (run v2_collect_offline_wm.py first)"; exit 1; }
"$PY" -c 'import json; d = json.load(open("data_v2/v2_train_states_meta.json")); assert d.get("complete") is True and d.get("zero_v1_rows") is True and d.get("protocol") == "dreamin_v2_cadfree"' \
    || { echo "[MASTER] invalid or incomplete data_v2/v2_train_states_meta.json"; exit 1; }

is_done() {
    local done_f="$1"
    [[ -s "$done_f" ]] || return 1
    if [[ "$done_f" == *.json ]]; then
        "$PY" -c 'import json, sys; d = json.load(open(sys.argv[1])); assert d.get("complete") is True' "$done_f" 2>/dev/null || return 1
    fi
    return 0
}

FAIL=0
run_step() {  # run_step <name> <done-file> <cmd...>
    local name="$1" done_f="$2"; shift 2
    if is_done "$done_f"; then echo -e "$(date +%F_%T)\t$name\tSKIP(done)" >> "$STATUS"; return 0; fi
    echo -e "$(date +%F_%T)\t$name\tSTART" >> "$STATUS"
    local t0=$SECONDS rc=0
    if "$@" > "logs_v2/$name.log" 2>&1 9>&-; then
        echo -e "$(date +%F_%T)\t$name\tOK\t$((SECONDS - t0))s" >> "$STATUS"
    else
        rc=$?
        echo -e "$(date +%F_%T)\t$name\tFAIL($rc)\t$((SECONDS - t0))s" >> "$STATUS"
        return "$rc"
    fi
}

ROUNDS=18
LAST=$((ROUNDS - 1))
train() {  # train <name> <mode> <extra...>
    local name="$1" mode="$2"; shift 2
    local resume=()
    [[ -f "$RUNS/$name/train_state.pt" ]] && resume=(--resume)
    run_step "train_$name" "$RUNS/$name/ckpt_r$LAST.pt" \
        "$PY" scripts/train_cam_dyna.py --states data_v2/v2_train_states.npz --mode "$mode" --seed 0 --rounds "$ROUNDS" --out "$RUNS/$name" --workers 10 "${resume[@]}" "$@"
}

# ---------------- Phase B: training (3 WM variants) + spiral tuning, in parallel ----------------
( train cont_mse_s0 cont_mse_gru ) & CHILD_PIDS+=($!)
( train cat_ar_mp03_s0 cat_ar_gru --min-p 0.03 ) & CHILD_PIDS+=($!)
( train cat_ar_mp15_s0 cat_ar_gru --min-p 0.15 ) & CHILD_PIDS+=($!)
( run_step tune_spiral "$RES/closed_spiral_v2_tuned.json" "$PY" scripts/tune_closed_spiral.py --workers 10 ) & CHILD_PIDS+=($!)
for p in "${CHILD_PIDS[@]}"; do wait "$p" || FAIL=1; done
CHILD_PIDS=()
if [[ $FAIL -ne 0 ]]; then echo "[MASTER] Phase B failed; see $STATUS"; exit 1; fi

# ---------------- Phase C: 0-CAD live dev sweep (dev + dev_inj only) ----------------
CTRL=(--ctrl "straight_push@fixed=straight_push")
for k in 0 1 2; do CTRL+=(--ctrl "spiral_v2@k$k=closed_spiral_v2:$RES/closed_spiral_v2_tuned.json:$k"); done
for v in cont_mse_s0 cat_ar_mp03_s0 cat_ar_mp15_s0; do
    for r in 3 5 7 9 11 13 15 17; do
        [[ -f "$RUNS/$v/ckpt_r$r.pt" ]] || { echo "[MASTER] missing $RUNS/$v/ckpt_r$r.pt"; exit 1; }
        CTRL+=(--ctrl "$v@r$(printf %02d $r)=$RUNS/$v/ckpt_r$r.pt")
    done
done
run_step dev_sweep "$RES/dev_sweep.json" "$PY" scripts/v2_eval_cadfree.py --suites dev dev_inj --seed 20261208 --workers 12 --out "$RES/dev_sweep.json" "${CTRL[@]}"
run_step dev_select "$RES/selected_v2_dev.json" "$PY" scripts/v2_select_dev.py --dev-json "$RES/dev_sweep.json" --out "$RES/selected_v2_dev.json"

# ---------------- Phase D: locked final evaluation (fresh pre-registered v2 seed 20261208) ----------------
mapfile -t FINAL_CTRL < <("$PY" - "$RES/selected_v2_dev.json" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
assert d.get("complete") is True and d.get("selection_split") == "dev"
for var, s in sorted(d["selected"].items()):
    print("--ctrl"); print(f"{var}={s['spec']}")
EOF
)
[[ ${#FINAL_CTRL[@]} -gt 0 ]] || { echo "[MASTER] failed to parse selected controllers from $RES/selected_v2_dev.json"; exit 1; }
run_step final_eval "$RES/final_eval.json" "$PY" scripts/v2_eval_cadfree.py --allow-test --seed 20261208 \
    --suites test test_inj unseen_f unseen_g --workers 12 --out "$RES/final_eval.json" "${FINAL_CTRL[@]}"
echo "[MASTER] Stage 1 complete"
