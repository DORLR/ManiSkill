#!/bin/bash
# HANDOFF 17-Z criterion 3: warm-started model-free online PPO baseline ppo_warm_s$SEED, measured-parameter sim.
# Trains in chunks of 414,720 real online steps (scripts/ppo_warm.py --resume), up to 2,073,600 (5 chunks). After each
# chunk: dev sweep (dev + dev_inj, same seed and suites as our runs) of the chunk's checkpoints (every 41,472 steps;
# chunk 1 also the BC checkpoint); merged dev JSON; selection with the unchanged v2_select_dev.py over all checkpoints
# so far (= the dev-selection rule of our runs). After chunk 1: final evaluation of the selection at <= 414,720 steps
# (final_b414720.json). Stop early once the best dev pooled_macro so far >= ours (best headline `selected_data.json`
# of our finished Section 17 runs). At the end: final evaluation of the selection over all checkpoints (final_end.json).
# Usage: SEED=n s17_ppo_chain.sh WORKERS
set -u
W=$1; SEED=${SEED:-0}; NAME=ppo_warm_s$SEED
R=/mnt/storage3/qingxin/dreamin_piper; PY=$R/envs/wmins_piper/bin/python
OUT=$R/runs_piper_s17/$NAME; RES=$R/results_piper_s17/$NAME; LOGS=$R/runs_piper_s17/logs_$NAME; STATUS=$LOGS/status.tsv
CHUNK=414720; MAXCH=5; SEED_EVAL=20261208
mkdir -p "$OUT" "$RES" "$LOGS"; cd "$R/dreamin" || exit 1
export PIPER_SIM17=1 PYTHONPATH="$R:$R/dreamin" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PY" -c "from piper_sim.cell import SIM17; from blindins.core import EPS_LAT_LAW; assert SIM17 and EPS_LAT_LAW == 'disk'" \
    || { echo -e "$(date +%F_%T)\tsim switch not active" >> "$STATUS"; exit 1; }
step() {
    local name="$1" done_f="$2" log="$3"; shift 3
    if [[ -s "$done_f" ]]; then echo -e "$(date +%F_%T)\t$name\tSKIP(done)" >> "$STATUS"; return 0; fi
    echo -e "$(date +%F_%T)\t$name\tSTART" >> "$STATUS"; local t0=$SECONDS
    if "$@" >> "$log" 2>&1; then echo -e "$(date +%F_%T)\t$name\tOK\t$((SECONDS - t0))s" >> "$STATUS"
    else local rc=$?; echo -e "$(date +%F_%T)\t$name\tFAIL($rc)\t$((SECONDS - t0))s" >> "$STATUS"; return "$rc"; fi
}
ckpts_upto() {   # name=spec lines of ckpts with lo < steps <= hi
    "$PY" - "$OUT" "$1" "$2" "$NAME" <<'P'
import sys, torch
from pathlib import Path
out, lo, hi, name = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
if lo < 0:
    print(f"{name}@bc={out / 'ckpt_bc.pt'}")
for p in sorted(out.glob("ckpt_u*.pt")):
    s = int(torch.load(p, map_location="cpu", weights_only=False)["steps"])
    if max(lo, 0) < s <= hi or (lo < 0 and s == 0 and p.stem != "ckpt_u0000"):
        print(f"{name}@r{p.stem[6:]}={p}")   # tag rNNNN: v2_select_dev tie-break "later wins" as for ours
P
}
final() {   # $1 tag, $2 selected json
    local H; H=$("$PY" -c "import json;s=json.load(open('$2'))['selected']['$NAME'];print('$NAME@'+s['tag']+'='+s['spec'])")
    step "final_$1" "$RES/final_$1.json" "$LOGS/final_$1.log" nice -n 19 "$PY" scripts/piper_eval.py --allow-test \
        --seed $SEED_EVAL --suites test test_inj unseen_f unseen_g --workers $W --out "$RES/final_$1.json" --ctrl "$H" || return 1
    "$PY" - "$RES/final_$1.json" "$H" <<'P'
import json, sys, torch
p, h = sys.argv[1], sys.argv[2]
d = json.load(open(p)); d["ppo_steps"] = int(torch.load(h.split("=", 1)[1], map_location="cpu", weights_only=False)["steps"])
json.dump(d, open(p, "w"))
P
}
lo=-1
for c in $(seq 1 $MAXCH); do
    hi=$((c * CHUNK))
    resume=(); [[ -f "$OUT/train_state.pt" ]] && resume=(--resume)
    step "train_c$c" "$OUT/chunk$c.done" "$LOGS/train.log" bash -c "nice -n 19 '$PY' scripts/ppo_warm.py --seed $SEED --out '$OUT' --workers $W --budget-steps $hi ${resume[*]} && touch '$OUT/chunk$c.done'" || exit 1
    mapfile -t L < <(ckpts_upto $lo $hi)
    C=(); for x in "${L[@]}"; do C+=(--ctrl "$x"); done
    if (( ${#C[@]} )); then
        step "dev_c$c" "$RES/dev_c$c.json" "$LOGS/dev.log" nice -n 19 "$PY" scripts/piper_eval.py --suites dev dev_inj \
            --seed $SEED_EVAL --workers $W --out "$RES/dev_c$c.json" "${C[@]}" || exit 1
    fi
    "$PY" scripts/s17_ppo_dev.py --res "$RES" --name "$NAME" --upto $c --out "$RES/dev_upto_c$c.json" >> "$LOGS/dev.log" 2>&1 || exit 1
    "$PY" scripts/v2_select_dev.py --dev-json "$RES/dev_upto_c$c.json" --out "$RES/selected_c$c.json" >> "$LOGS/dev.log" 2>&1 || exit 1
    [[ $c == 1 ]] && { final b414720 "$RES/selected_c1.json" || exit 1; }
    lo=$hi; last=$c
    if "$PY" scripts/s17_ppo_dev.py --res "$RES" --name "$NAME" --check-ours "$RES/selected_c$c.json" >> "$LOGS/dev.log" 2>&1; then
        echo -e "$(date +%F_%T)\tdev_passes_ours\tc$c" >> "$STATUS"; break
    fi
    STEPS=$("$PY" -c "import torch;print(torch.load('$OUT/train_state.pt',map_location='cpu',weights_only=False)['steps'])")
    (( STEPS >= MAXCH * CHUNK )) && break
done
final end "$RES/selected_c$last.json" || exit 1
echo -e "$(date +%F_%T)\tdone" >> "$STATUS"
