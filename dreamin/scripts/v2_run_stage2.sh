#!/usr/bin/env bash
# DreamIn v2 Stage 2 Master Orchestrator (100% native v2, zero v1 data, zero spiral, IL = BC + DM only).
# Primary metric for all dev selections: 4-port equal-weight macro strict success (exact Fraction).
#
# Wave 1A: Collect 100% native v2 blind-search demos (v2_il_demos.npz) + 4 frozen-WM transfer runs + R0-frozen ablation.
# Wave 1B: Train 3-seed BC and 3-seed Diffusion Policy (DM) on v2_il_demos.npz.
# Wave 2A: Train cat_ar_mp03_s1, cont_mse_s1, modelfree_s0 (108 rounds = 2.49M steps: 1x/2x/3x/4.6x crossover).
# Wave 2B: Train cat_ar_mp03_s2, cont_mse_s2, modelfree_s1 & modelfree_s2 (24 rounds = 553K steps = 1x parity).
# Wave 2C: Train architectural ablations: cat_ar_mlp_s0 (no-GRU) + cat_ar_nogate_s0 (free-space gate OFF).
# Wave 3A: Main dev sweep & 4-port macro selection (selected_s2_main.json).
# Wave 3B/3C (parallel <=36 Vulkan workers): Lane 1 final_eval_s2_main (14w) || Lane 2 abl dev->select->final_eval_s2_abl (12w) || Lane 3 clearance stress 0.25->0.15 (10w).
# Wave 3D (final sentinel, 36w): stress_jitter_5deg_3mm (+-5 deg, +-3 mm) runs last after Wave 3 parallel barrier.
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

REPO="${REPO:-/root/autodl-tmp/blind_insertion_v2}"
PY="${PY:-/root/miniconda3/envs/wmins/bin/python}"
cd "$REPO"
mkdir -p logs_v2 runs_v2_cadfree results_v2_cadfree data_v2
RUNS=runs_v2_cadfree
RES=results_v2_cadfree
STATUS=logs_v2/stage2_status.tsv

exec 9>logs_v2/.stage2.lock
if ! flock -n 9; then echo "[STAGE2] another stage2 instance is running"; exit 1; fi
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

# Preflight: require Stage 1 seed-0 WMs + native v2 offline dataset + T_hp calibration
[[ -f "$RES/T_hp_nominal.json" ]] || { echo "[STAGE2] missing $RES/T_hp_nominal.json"; exit 1; }
[[ -s "data_v2/v2_train_states.npz" ]] || { echo "[STAGE2] missing data_v2/v2_train_states.npz"; exit 1; }
"$PY" -c 'import json; d = json.load(open("data_v2/v2_train_states_meta.json")); assert d.get("complete") is True and d.get("zero_v1_rows") is True and d.get("protocol") == "dreamin_v2_cadfree"' \
    || { echo "[STAGE2] invalid data_v2/v2_train_states_meta.json"; exit 1; }
for req in "$RUNS/cat_ar_mp03_s0/ckpt_r17.pt" "$RUNS/cat_ar_mp03_s0/wm_r18.pt" "$RUNS/cat_ar_mp03_s0/wm_r0.pt" \
           "$RUNS/cont_mse_s0/ckpt_r17.pt" "$RUNS/cont_mse_s0/wm_r18.pt" "$RES/selected_v2_dev.json"; do
    [[ -s "$req" ]] || { echo "[STAGE2] missing Stage 1 prerequisite: $req"; exit 1; }
done

is_done() {
    local done_f="$1"
    [[ -s "$done_f" ]] || return 1
    if [[ "$done_f" == *.json ]]; then
        "$PY" -c 'import json, sys; d = json.load(open(sys.argv[1])); assert d.get("complete") is True' "$done_f" 2>/dev/null || return 1
    fi
    return 0
}

run_step() {  # run_step <name> <done-file> <cmd...>
    local name="$1" done_f="$2"; shift 2
    if is_done "$done_f"; then echo -e "$(date +%F_%T)\t$name\tSKIP(done)" >> "$STATUS"; return 0; fi
    echo -e "$(date +%F_%T)\t$name\tSTART" >> "$STATUS"
    local t0=$SECONDS rc=0
    if "$@" >> "logs_v2/$name.log" 2>&1 9>&-; then
        echo -e "$(date +%F_%T)\t$name\tOK\t$((SECONDS - t0))s" >> "$STATUS"
    else
        rc=$?
        echo -e "$(date +%F_%T)\t$name\tFAIL($rc)\t$((SECONDS - t0))s" >> "$STATUS"
        return "$rc"
    fi
}

wait_wave() {
    local label="$1" fail=0 p
    for p in "${CHILD_PIDS[@]}"; do wait "$p" || fail=1; done
    CHILD_PIDS=()
    if [[ $fail -ne 0 ]]; then echo "[STAGE2] $label failed; see $STATUS"; exit 1; fi
}

train_dyna() {  # train_dyna <name> <mode> <seed> <rounds> <workers> [extra...]
    local name="$1" mode="$2" seed="$3" rounds="$4" workers="$5"; shift 5
    local last=$((rounds - 1))
    local resume=()
    [[ -f "$RUNS/$name/train_state.pt" ]] && resume=(--resume)
    run_step "train_$name" "$RUNS/$name/ckpt_r$last.pt" \
        "$PY" scripts/train_cam_dyna.py --states data_v2/v2_train_states.npz --mode "$mode" \
        --seed "$seed" --rounds "$rounds" --out "$RUNS/$name" --workers "$workers" "${resume[@]}" "$@"
}

# ==============================================================================
# Wave 1A: Collect v2 blind demos (24 CPUs) + Frozen-WM transfers & R0 ablation (GPU-only)
# ==============================================================================
( run_step collect_il_demos data_v2/v2_il_demos_meta.json \
    "$PY" scripts/v2_collect_il_demos.py \
    --teacher "$RUNS/cat_ar_mp03_s0/ckpt_r17.pt" \
    --teacher "$RUNS/cont_mse_s0/ckpt_r17.pt" \
    --eps-per-entry 75 --jitter-blocks 5 --workers 24 --seed 20261209 --out data_v2/v2_il_demos.npz ) & CHILD_PIDS+=($!)
( train_dyna cat_ar_xfer_gru_s1 cat_ar_frozen_gru 101 18 1 --min-p 0.03 --init-wm "$RUNS/cat_ar_mp03_s0/wm_r18.pt" ) & CHILD_PIDS+=($!)
( train_dyna cont_mse_xfer_gru_s1 cont_mse_frozen_gru 101 18 1 --init-wm "$RUNS/cont_mse_s0/wm_r18.pt" ) & CHILD_PIDS+=($!)
wait_wave "Wave1A_batch1"

( train_dyna cat_ar_xfer_mlp_s1 cat_ar_frozen_mlp 101 18 1 --min-p 0.03 --init-wm "$RUNS/cat_ar_mp03_s0/wm_r18.pt" ) & CHILD_PIDS+=($!)
( train_dyna cont_mse_xfer_mlp_s1 cont_mse_frozen_mlp 101 18 1 --init-wm "$RUNS/cont_mse_s0/wm_r18.pt" ) & CHILD_PIDS+=($!)
( train_dyna cat_ar_r0frozen_gru_s0 cat_ar_frozen_gru 0 18 1 --min-p 0.03 --init-wm "$RUNS/cat_ar_mp03_s0/wm_r0.pt" ) & CHILD_PIDS+=($!)
wait_wave "Wave1A_batch2"

# ==============================================================================
# Wave 1B: Offline IL baselines — BC & Diffusion Policy (DM) ONLY, 3 seeds each
# ==============================================================================
for s in 0 1 2; do
    ( run_step "train_il_bc_s$s" "$RUNS/il_bc_s$s/ckpt_r17.pt" \
        "$PY" scripts/v2_train_il.py --method bc --demos data_v2/v2_il_demos.npz --seed "$s" --rounds 18 --out "$RUNS/il_bc_s$s" ) & CHILD_PIDS+=($!)
done
wait_wave "Wave1B_BC"

for s in 0 1 2; do
    ( run_step "train_il_dm_s$s" "$RUNS/il_dm_s$s/ckpt_r17.pt" \
        "$PY" scripts/v2_train_il.py --method dm --demos data_v2/v2_il_demos.npz --seed "$s" --rounds 18 --out "$RUNS/il_dm_s$s" ) & CHILD_PIDS+=($!)
done
wait_wave "Wave1B_DM"

# ==============================================================================
# Wave 2A: 3-seed WMs (seed 1) + Model-Free PPO long crossover (108 rounds = 2.49M steps)
# Staged --resume milestones (24->54->84->108) recycle the native PhysX pool every 24-30 rounds
# and cap simultaneous CPU PhysX workers at 10 + 10 + 16 = 36 (<= proven AutoDL RAM budget).
# ==============================================================================
( train_dyna cat_ar_mp03_s1 cat_ar_gru 1 18 10 --min-p 0.03 ) & CHILD_PIDS+=($!)
( train_dyna cont_mse_s1 cont_mse_gru 1 18 10 ) & CHILD_PIDS+=($!)
(
    for r_tgt in 24 54 84 108; do
        train_dyna modelfree_s0 modelfree_gru 0 "$r_tgt" 16
    done
) & CHILD_PIDS+=($!)
wait_wave "Wave2A"

# ==============================================================================
# Wave 2B: 3-seed WMs (seed 2) + Model-Free PPO 1x parity (seeds 1 & 2, 24 rounds = 553K steps)
# Total simultaneous PhysX workers = 8 + 8 + 8 + 8 = 32 (divides 32 train entries evenly; RAM-safe).
# ==============================================================================
( train_dyna cat_ar_mp03_s2 cat_ar_gru 2 18 8 --min-p 0.03 ) & CHILD_PIDS+=($!)
( train_dyna cont_mse_s2 cont_mse_gru 2 18 8 ) & CHILD_PIDS+=($!)
( train_dyna modelfree_s1 modelfree_gru 1 24 8 ) & CHILD_PIDS+=($!)
( train_dyna modelfree_s2 modelfree_gru 2 24 8 ) & CHILD_PIDS+=($!)
wait_wave "Wave2B"

# ==============================================================================
# Wave 2C: Architectural ablations (No-GRU MLP Dyna + Free-Space Gate OFF Dyna)
# ==============================================================================
( train_dyna cat_ar_mlp_s0 cat_ar_mlp 0 18 10 --min-p 0.03 ) & CHILD_PIDS+=($!)
( train_dyna cat_ar_nogate_s0 cat_ar_gru 0 18 10 --min-p 0.03 --no-free-gate ) & CHILD_PIDS+=($!)
wait_wave "Wave2C"

# ==============================================================================
# Wave 3A: Dev sweeps (dev + dev_inj) & 4-port equal-weight macro selection
# ==============================================================================
CTRL_MAIN=()
for r in 7 11 13 15 17; do
    rr=$(printf %02d "$r")
    CTRL_MAIN+=(--ctrl "cat_ar_s1@r$rr=$RUNS/cat_ar_mp03_s1/ckpt_r$r.pt")
    CTRL_MAIN+=(--ctrl "cat_ar_s2@r$rr=$RUNS/cat_ar_mp03_s2/ckpt_r$r.pt")
    CTRL_MAIN+=(--ctrl "cont_mse_s1@r$rr=$RUNS/cont_mse_s1/ckpt_r$r.pt")
    CTRL_MAIN+=(--ctrl "cont_mse_s2@r$rr=$RUNS/cont_mse_s2/ckpt_r$r.pt")
done
for r in 15 17 19 21 23; do
    rr=$(printf %02d "$r")
    CTRL_MAIN+=(--ctrl "modelfree_1x_s0@r$rr=$RUNS/modelfree_s0/ckpt_r$r.pt")
    CTRL_MAIN+=(--ctrl "modelfree_1x_s1@r$rr=$RUNS/modelfree_s1/ckpt_r$r.pt")
    CTRL_MAIN+=(--ctrl "modelfree_1x_s2@r$rr=$RUNS/modelfree_s2/ckpt_r$r.pt")
done
for r in 47 71 89 99 107; do
    rr=$(printf %03d "$r")
    CTRL_MAIN+=(--ctrl "modelfree_25m_s0@r$rr=$RUNS/modelfree_s0/ckpt_r$r.pt")
done
for s in 0 1 2; do
    for r in 7 11 15 17; do
        rr=$(printf %02d "$r")
        CTRL_MAIN+=(--ctrl "il_bc_s${s}@r$rr=$RUNS/il_bc_s$s/ckpt_r$r.pt")
        CTRL_MAIN+=(--ctrl "il_dm_s${s}@r$rr=$RUNS/il_dm_s$s/ckpt_r$r.pt")
    done
done

run_step dev_sweep_s2_main "$RES/dev_sweep_s2_main.json" \
    "$PY" scripts/v2_eval_cadfree.py --suites dev dev_inj --seed 20261208 --workers 18 \
    --out "$RES/dev_sweep_s2_main.json" "${CTRL_MAIN[@]}"
run_step dev_select_s2_main "$RES/selected_s2_main.json" \
    "$PY" scripts/v2_select_dev.py --dev-json "$RES/dev_sweep_s2_main.json" --out "$RES/selected_s2_main.json"

CTRL_ABL=()
for var in cat_ar_xfer_gru_s1 cat_ar_xfer_mlp_s1 cont_mse_xfer_gru_s1 cont_mse_xfer_mlp_s1 \
           cat_ar_r0frozen_gru_s0 cat_ar_mlp_s0 cat_ar_nogate_s0; do
    for r in 7 11 13 15 17; do
        rr=$(printf %02d "$r")
        CTRL_ABL+=(--ctrl "${var}@r$rr=$RUNS/$var/ckpt_r$r.pt")
    done
done

# ==============================================================================
# Wave 3 Parallel: Run independent locked evaluations concurrently across 3 lanes
# Peak <= 36 Vulkan workers (36 * 820 MiB worst-case = 29.5 GiB < 32.0 GiB VRAM):
#   Lane 1: final_eval_s2_main (14w) — depends only on selected_s2_main.json
#   Lane 2: dev_sweep_s2_abl (12w) -> dev_select_s2_abl -> final_eval_s2_abl (12w)
#   Lane 3: stress_clearance_025 (10w) -> stress_clearance_015 (10w)
# Final barrier (Wave 3D): stress_jitter_5deg_3mm (36w) runs last so its complete=True
# remains the strict completion sentinel for all Stage 2 deliverables.
# ==============================================================================
PY_MAIN="$("$PY" - "$RES/selected_v2_dev.json" "$RES/selected_s2_main.json" <<'EOF'
import json, sys
s1 = json.load(open(sys.argv[1]))
s2 = json.load(open(sys.argv[2]))
assert s1.get("complete") is True and s1.get("selection_split") == "dev"
assert s2.get("complete") is True and s2.get("selection_split") == "dev"
merged = {}
for k, v in s1["selected"].items():
    merged[k] = v["spec"]
for k, v in s2["selected"].items():
    assert k not in merged, f"duplicate key {k}"
    merged[k] = v["spec"]
for k in sorted(merged):
    print("--ctrl"); print(f"{k}={merged[k]}")
EOF
)"
[[ -n "$PY_MAIN" ]] || { echo "[STAGE2] failed to parse main controllers"; exit 1; }
mapfile -t FINAL_MAIN <<< "$PY_MAIN"

PY_STRESS="$("$PY" - "$RES/selected_v2_dev.json" "$RES/selected_s2_main.json" <<'EOF'
import json, sys
d1 = json.load(open(sys.argv[1]))
d2 = json.load(open(sys.argv[2]))
assert d1.get("complete") is True and d1.get("selection_split") == "dev"
assert d2.get("complete") is True and d2.get("selection_split") == "dev"
s1 = d1["selected"]
s2 = d2["selected"]
keep = [
    ("cat_ar_s0", s1["cat_ar_s0"]["spec"]),
    ("cat_ar_s1", s2["cat_ar_s1"]["spec"]),
    ("cat_ar_s2", s2["cat_ar_s2"]["spec"]),
    ("cont_mse_s0", s1["cont_mse_s0"]["spec"]),
    ("cont_mse_s1", s2["cont_mse_s1"]["spec"]),
    ("cont_mse_s2", s2["cont_mse_s2"]["spec"]),
    ("modelfree_1x_s0", s2["modelfree_1x_s0"]["spec"]),
    ("modelfree_25m_s0", s2["modelfree_25m_s0"]["spec"]),
    ("il_bc_s0", s2["il_bc_s0"]["spec"]),
    ("il_dm_s0", s2["il_dm_s0"]["spec"]),
    ("straight_push", s1["straight_push"]["spec"]),
]
for k, sp in keep:
    print("--ctrl"); print(f"{k}={sp}")
EOF
)"
[[ -n "$PY_STRESS" ]] || { echo "[STAGE2] failed to parse stress controllers"; exit 1; }
mapfile -t FINAL_STRESS <<< "$PY_STRESS"

has_live_abl_dev() {
    ps -u "$(id -u)" -ww -o stat=,args= | awk -v out="$RES/dev_sweep_s2_abl.json" '
        $1 !~ /^Z/ && index($0, "scripts/v2_eval_cadfree.py") > 0 {
            for (i = 2; i < NF; i++) if ($i == "--out" && $(i + 1) == out) found = 1
        }
        END { exit(found ? 0 : 1) }
    '
}

# Lane 1 (14w): Main locked 4-suite test eval (test, test_inj, unseen_f, unseen_g)
(
    run_step final_eval_s2_main "$RES/final_eval_s2_main.json" \
        "$PY" scripts/v2_eval_cadfree.py --allow-test --seed 20261208 \
        --suites test test_inj unseen_f unseen_g --workers 14 \
        --out "$RES/final_eval_s2_main.json" "${FINAL_MAIN[@]}"
) & CHILD_PIDS+=($!)

# Lane 2 (12w): Ablation dev sweep (adopt live in-flight run if present) -> select -> locked test eval
(
    adopted=0
    while ! is_done "$RES/dev_sweep_s2_abl.json" && has_live_abl_dev; do
        if [[ $adopted -eq 0 ]]; then
            echo -e "$(date +%F_%T)\tdev_sweep_s2_abl\tADOPT_WAIT" >> "$STATUS"
            adopted=1
        fi
        sleep 5
    done
    if [[ $adopted -eq 1 ]] && is_done "$RES/dev_sweep_s2_abl.json"; then
        echo -e "$(date +%F_%T)\tdev_sweep_s2_abl\tOK(adopted)" >> "$STATUS"
    else
        run_step dev_sweep_s2_abl "$RES/dev_sweep_s2_abl.json" \
            "$PY" scripts/v2_eval_cadfree.py --suites dev dev_inj --seed 20261208 --workers 12 \
            --out "$RES/dev_sweep_s2_abl.json" "${CTRL_ABL[@]}"
    fi
    run_step dev_select_s2_abl "$RES/selected_s2_abl.json" \
        "$PY" scripts/v2_select_dev.py --dev-json "$RES/dev_sweep_s2_abl.json" --out "$RES/selected_s2_abl.json"

    if ! PY_ABL="$("$PY" - "$RES/selected_v2_dev.json" "$RES/selected_s2_abl.json" <<'EOF'
import json, sys
s1 = json.load(open(sys.argv[1]))
s2 = json.load(open(sys.argv[2]))
assert s1.get("complete") is True and s1.get("selection_split") == "dev"
assert s2.get("complete") is True and s2.get("selection_split") == "dev"
merged = {k: s1["selected"][k]["spec"] for k in ("cat_ar_s0", "cont_mse_s0", "straight_push")}
for k, v in s2["selected"].items():
    assert k not in merged, f"duplicate key {k}"
    merged[k] = v["spec"]
for k in sorted(merged):
    print("--ctrl"); print(f"{k}={merged[k]}")
EOF
)"; then
        echo -e "$(date +%F_%T)\tparse_abl_controllers\tFAIL(1)" >> "$STATUS"
        echo "[STAGE2] failed to parse abl controllers" >&2
        exit 1
    fi
    [[ -n "$PY_ABL" ]] || { echo -e "$(date +%F_%T)\tparse_abl_controllers\tFAIL(empty)" >> "$STATUS"; exit 1; }
    mapfile -t FINAL_ABL <<< "$PY_ABL"

    run_step final_eval_s2_abl "$RES/final_eval_s2_abl.json" \
        "$PY" scripts/v2_eval_cadfree.py --allow-test --seed 20261208 \
        --suites test test_inj unseen_f unseen_g --workers 12 \
        --out "$RES/final_eval_s2_abl.json" "${FINAL_ABL[@]}"
) & CHILD_PIDS+=($!)

# Lane 3 (10w): Tight-clearance stress tests (0.25 mm -> 0.15 mm)
(
    run_step stress_clearance_025 "$RES/stress_clearance_025.json" \
        "$PY" scripts/v2_eval_cadfree.py --allow-test --seed 20261208 --clearance-mm 0.25 \
        --suites test test_inj unseen_f --workers 10 \
        --out "$RES/stress_clearance_025.json" "${FINAL_STRESS[@]}"

    run_step stress_clearance_015 "$RES/stress_clearance_015.json" \
        "$PY" scripts/v2_eval_cadfree.py --allow-test --seed 20261208 --clearance-mm 0.15 \
        --suites test test_inj unseen_f --workers 10 \
        --out "$RES/stress_clearance_015.json" "${FINAL_STRESS[@]}"
) & CHILD_PIDS+=($!)

wait_wave "Wave3_parallel"

# ==============================================================================
# Wave 3D (36w): Final stress test (large uncalibrated grasp jitter +-5deg/+-3mm)
# Runs after all 3 parallel lanes so stress_jitter_5deg_3mm.json complete=True
# remains the strict final sentinel across all Stage 2 deliverables.
# ==============================================================================
run_step stress_jitter_5deg_3mm "$RES/stress_jitter_5deg_3mm.json" \
    "$PY" scripts/v2_eval_cadfree.py --allow-test --seed 20261208 \
    --grasp-pitch-jitter-deg 5.0 --grasp-pos-jitter-mm 3.0 \
    --suites test test_inj --workers 36 \
    --out "$RES/stress_jitter_5deg_3mm.json" "${FINAL_STRESS[@]}"

echo "[STAGE2] ALL WAVES COMPLETE!"
