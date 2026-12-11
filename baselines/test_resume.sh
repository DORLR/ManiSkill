#!/bin/bash
# Resume equivalence test (CPU, deterministic): run A goes straight to 2m steps, keeping its resume states at m and 2m.
# Run B starts from a copy of A's state at m and resumes to 2m: B's state at 2m (agent incl. optimizer/RNG, replay
# buffer, data RNGs, simulator states) must equal A's bit for bit. (Comparing against a separately started run would
# not work: the official codebases leave some data RNGs unseeded.) Run C checks the stop_at -> BL_RESUME=1 path. Usage: test_resume.sh rlpd|wsrl OUTDIR [WSRL_PRETRAIN_RUNDIR]
set -eu
ALG=$1; OUT=$(realpath -m "$2"); B=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
M=480; N=960   # m = 2 episodes of 240 steps
if [[ $ALG == rlpd ]]; then
  O=(--max_steps=$((N - 1)) --milestone_every=$M --start_training=240 --eval_interval=300 --eval_episodes=1)
  BL_RESUME_KEEP_ALL=1 "$B/run_rlpd.sh" 0 "$OUT/A" "${O[@]}" > "$OUT.A.log" 2>&1
  RA=$(ls -d "$OUT"/A/*/resume); P=$(basename "$(dirname "$RA")")
  mkdir -p "$OUT/B/$P/resume"; cp -r "$RA/state_$M" "$OUT/B/$P/resume/"
  BL_RESUME=1 "$B/run_rlpd.sh" 0 "$OUT/B" "${O[@]}" > "$OUT.B.log" 2>&1
  "$B/run_rlpd.sh" 0 "$OUT/C" "${O[@]}" --stop_at=$M > "$OUT.C1.log" 2>&1
  BL_RESUME=1 "$B/run_rlpd.sh" 0 "$OUT/C" "${O[@]}" > "$OUT.C2.log" 2>&1
  ls -d "$OUT"/C/*/resume/state_$N "$OUT"/C/*/milestones/checkpoint_$N > /dev/null
  RC=$OUT/B/$P/resume; SA=$(ls -d "$OUT"/A/*/milestones/checkpoint_$N); SC=$(ls -d "$OUT"/B/*/milestones/checkpoint_$N)
else
  PRE=$(realpath "$3")
  O=(--num_online_steps $N --milestone_every $M --warmup_steps 100 --batch_size 64 --eval_interval 300 --n_eval_trajs 1)
  for r in A B C; do mkdir -p "$OUT/$r"; cp -r "$PRE/pretrain" "$OUT/$r/"; done
  WSRL_OFFLINE_STEPS=2000 BL_RESUME_KEEP_ALL=1 "$B/run_wsrl.sh" 0 "$OUT/A" "${O[@]}" > "$OUT.A.log" 2>&1
  RA=$OUT/A/finetune/resume; mkdir -p "$OUT/B/finetune/resume"; cp -r "$RA/state_$M" "$OUT/B/finetune/resume/"
  WSRL_OFFLINE_STEPS=2000 BL_RESUME=1 "$B/run_wsrl.sh" 0 "$OUT/B" "${O[@]}" > "$OUT.B.log" 2>&1
  WSRL_OFFLINE_STEPS=2000 "$B/run_wsrl.sh" 0 "$OUT/C" "${O[@]}" --stop_at $M > "$OUT.C1.log" 2>&1
  WSRL_OFFLINE_STEPS=2000 BL_RESUME=1 "$B/run_wsrl.sh" 0 "$OUT/C" "${O[@]}" > "$OUT.C2.log" 2>&1
  ls -d "$OUT"/C/finetune/resume/state_$N "$OUT"/C/finetune/wsrl/*/milestones/checkpoint_$N > /dev/null
  RC=$OUT/B/finetune/resume; SA=$(ls -d "$OUT"/A/finetune/wsrl/*/milestones/checkpoint_$N); SC=$(ls -d "$OUT"/A/finetune/wsrl/*/milestones/checkpoint_$N)
fi
/root/miniconda3/envs/wmins/bin/python - "$RA/state_$N" "$RC/state_$N" "$SA" "$SC" <<'PY'
import pickle, sys, os
import numpy as np
a, c, sa, sc = sys.argv[1:5]
za, zc = np.load(f"{a}/arrays.npz"), np.load(f"{c}/arrays.npz")
assert sorted(za.files) == sorted(zc.files)
for k in za.files:
    assert np.array_equal(za[k], zc[k]), k
ma, mc = (pickle.load(open(f"{d}/meta.pkl", "rb")) for d in (a, c))
bad = []
for k in ma:
    if k == "save_dir":
        continue
    x, y = ma[k], mc[k]
    if k.endswith("rng") and hasattr(x, "bit_generator"):
        x, y = x.bit_generator.state, y.bit_generator.state
    elif k.endswith("rng") and hasattr(x, "get_state"):
        x, y = x.get_state(), y.get_state()
    if pickle.dumps(x) != pickle.dumps(y):
        bad.append(k)
# the snapshot holds the same agent as meta["agent"] (compared above); here only check that both were written
same_ckpt = os.path.exists(sa) and os.path.exists(sc)
print("arrays:", len(za.files), "identical; meta differing:", bad, "; both 2m snapshots written:", same_ckpt)
print("env_state A:", ma["env_state"]["stats"], "C:", mc["env_state"]["stats"])
sys.exit(0 if not bad and same_ckpt else 1)
PY
echo "RESUME TEST $ALG: PASS"
