#!/bin/bash
# TD-MPC2 resume equivalence test (needs the GPU). Same scheme as test_resume.sh: run A goes straight to 2m steps,
# keeping its resume states at m and 2m; run B starts from a copy of A's state at m and resumes to 2m: B's state at 2m
# (model + target Qs, both optimizers, RunningScale, replay buffer incl. pool rows and indices, RNGs, simulator
# state, counters) must equal A's bit for bit. Runs C* check stop_at, "already at stop_at", resume to the end, an
# empty-loop resume at the end, and the launcher's refusals.
# Small sizes: m = 480 (2 episodes), seed_steps=240 (updates start at step 240), eval_freq=300 (an evaluation is
# pending at the m state), buffer_size=155000 (the 154,880-row pool + online episodes wrap the storage).
# GPU determinism: BL_TORCH_DETERMINISTIC=1 (torch.use_deterministic_algorithms, warn_only) and
# CUBLAS_WORKSPACE_CONFIG=:4096:8 by default. If states differ, the max abs difference of every differing entry is
# printed. Extra args are passed to train.py, e.g. compile=false to separate torch.compile/CUDA-graph effects.
# Usage: test_resume_tdmpc2.sh OUTDIR [hydra overrides...]
set -eu
OUT=$(realpath -m "$1"); B=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$B/paths.sh"
export CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG:-:4096:8} BL_TORCH_DETERMINISTIC=${BL_TORCH_DETERMINISTIC:-1}
M=480; N=960
O=(steps=$((N - 1)) milestone_every=$M seed_steps=240 eval_freq=300 eval_episodes=1 buffer_size=155000 "${@:2}")
P=logs/blind-insert/0/dreamin_s0
RUN="$B/run_tdmpc2.sh"
mkdir -p "$(dirname "$OUT")"
BL_RESUME_KEEP_ALL=1 "$RUN" 0 "$OUT/A" "${O[@]}" > "$OUT.A.log" 2>&1
RA=$OUT/A/$P/resume; ls -d "$RA/state_$M" "$RA/state_$N" > /dev/null
mkdir -p "$OUT/B/$P/resume"; cp -r "$RA/state_$M" "$OUT/B/$P/resume/"
BL_RESUME=1 "$RUN" 0 "$OUT/B" "${O[@]}" > "$OUT.B.log" 2>&1
grep -q "RESUMED at env step $M" "$OUT.B.log"
ls -d "$OUT"/{A,B}/$P/models/milestone_$N.pt "$OUT"/{A,B}/$P/models/final.pt > /dev/null
# C: stop_at -> state at m, no final model; resume with stop_at=m again -> exits at once; resume -> end; resume again
# at the end -> empty loop + final save
"$RUN" 0 "$OUT/C" "${O[@]}" stop_at=$M > "$OUT.C1.log" 2>&1
grep -q "STOPPED at env_steps=$M" "$OUT.C1.log"; ls -d "$OUT/C/$P/resume/state_$M" > /dev/null
[[ ! -e "$OUT/C/$P/models/final.pt" ]] || { echo "final.pt written at stop_at"; exit 1; }
BL_RESUME=1 "$RUN" 0 "$OUT/C" "${O[@]}" stop_at=$M > "$OUT.C2.log" 2>&1
grep -q "state already at stop_at" "$OUT.C2.log"
BL_RESUME=1 "$RUN" 0 "$OUT/C" "${O[@]}" > "$OUT.C3.log" 2>&1
ls -d "$OUT/C/$P/resume/state_$N" "$OUT/C/$P/models/milestone_$N.pt" "$OUT/C/$P/models/final.pt" > /dev/null
BL_RESUME=1 "$RUN" 0 "$OUT/C" "${O[@]}" > "$OUT.C4.log" 2>&1
grep -q "RESUMED at env step $N" "$OUT.C4.log"; grep -q "Training completed successfully" "$OUT.C4.log"
# launcher refusals: a non-empty RUNDIR without BL_RESUME, BL_RESUME=1 without a state, changed settings
if "$RUN" 0 "$OUT/C" "${O[@]}" > "$OUT.R1.log" 2>&1; then echo "non-empty RUNDIR accepted"; exit 1; fi
grep -q "is not empty" "$OUT.R1.log"
if BL_RESUME=1 "$RUN" 0 "$OUT/E" "${O[@]}" > "$OUT.R2.log" 2>&1; then echo "BL_RESUME=1 without state accepted"; exit 1; fi
grep -q "no resume state" "$OUT.R2.log"
if BL_RESUME=1 "$RUN" 0 "$OUT/C" "${O[@]}" eval_freq=600 > "$OUT.R3.log" 2>&1; then echo "changed settings accepted"; exit 1; fi
grep -q "AssertionError" "$OUT.R3.log" && grep -q "eval_freq" "$OUT.R3.log"
"$PY_TDMPC2" - "$RA/state_$N" "$OUT/B/$P/resume/state_$N" <<'PY'
import io, pickle, sys
import numpy as np
import torch
a, b = sys.argv[1:3]

def flat(x, p=""):
    if isinstance(x, dict):
        it = x.items()
    elif isinstance(x, (list, tuple)) and not isinstance(x, torch.Size):
        it = enumerate(x)
    else:
        return {p: x}
    out = {}
    for k, v in it:
        out.update(flat(v, f"{p}/{k}"))
    return out

def diff(x, y):
    """None if bit-identical, else a description (max abs difference for float arrays)."""
    if isinstance(x, torch.Tensor):
        x, y = x.detach().cpu().numpy(), y.detach().cpu().numpy()
    if isinstance(x, np.ndarray):
        if x.shape != y.shape or x.dtype != y.dtype:
            return f"shape/dtype {x.shape} {x.dtype} vs {y.shape} {y.dtype}"
        if np.ascontiguousarray(x).tobytes() == np.ascontiguousarray(y).tobytes():
            return None
        if x.dtype.kind == "f":
            nx, ny = np.isnan(x), np.isnan(y)
            if (nx != ny).any():
                return f"NaN pattern differs ({int((nx != ny).sum())} entries)"
            d = np.abs(x[~nx].astype(np.float64) - y[~ny].astype(np.float64))
            return f"max abs diff {d.max():.3e} ({int((d > 0).sum())}/{d.size} entries)"
        return f"{int((x != y).sum())}/{x.size} entries differ"
    return None if pickle.dumps(x) == pickle.dumps(y) else f"{x!r} vs {y!r}"[:300]

bad = []
za, zb = np.load(f"{a}/arrays.npz"), np.load(f"{b}/arrays.npz")
if sorted(za.files) != sorted(zb.files):
    bad.append(("arrays keys", f"{sorted(za.files)} vs {sorted(zb.files)}"))
for k in sorted(set(za.files) & set(zb.files)):
    d = diff(za[k], zb[k])
    if d:
        bad.append((f"arrays/{k}", d))
ma, mb = (pickle.load(open(f"{d}/meta.pkl", "rb")) for d in (a, b))
for d_ in (ma, mb):
    d_.pop("elapsed_time")  # wall time
    d_["agent"] = torch.load(io.BytesIO(d_["agent"]), map_location="cpu", weights_only=False)
fa, fb = flat(ma), flat(mb)
if sorted(fa) != sorted(fb):
    bad.append(("meta keys", f"{sorted(set(fa) ^ set(fb))}"))
for k in sorted(set(fa) & set(fb)):
    d = diff(fa[k], fb[k])
    if d:
        bad.append((f"meta{k}", d))
for k, d in bad:
    print("DIFF", k, d)
print(f"arrays: {len(za.files)}, meta leaves: {len(fa)}; differing: {len(bad)}")
es = ma.get("env_state")
print("env_state stats A:", es.get("stats") if isinstance(es, dict) else type(es))
sys.exit(1 if bad else 0)
PY
echo "RESUME TEST tdmpc2: PASS"
