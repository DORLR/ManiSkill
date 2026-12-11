#!/bin/bash
# Control for test_resume_tdmpc2.sh: resume twice (B2, B3) from the SAME saved state at m and compare their states at
# 2m. Differences here are GPU nondeterminism of the run itself, not resume errors.
# Usage: test_tdmpc2_determinism.sh OUTDIR_OF_RESUME_TEST [hydra overrides...]
set -eu
OUT=$(realpath -m "$1"); B=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$B/paths.sh"
export CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG:-:4096:8} BL_TORCH_DETERMINISTIC=${BL_TORCH_DETERMINISTIC:-1}
M=480; N=960
O=(steps=$((N - 1)) milestone_every=$M seed_steps=240 eval_freq=300 eval_episodes=1 buffer_size=155000 "${@:2}")
P=logs/blind-insert/0/dreamin_s0
for r in B2 B3; do
  [[ -e "$OUT/$r" ]] && { echo "$OUT/$r exists"; exit 1; }
  mkdir -p "$OUT/$r/$P/resume"; cp -r "$OUT/A/$P/resume/state_$M" "$OUT/$r/$P/resume/"
  BL_RESUME=1 "$B/run_tdmpc2.sh" 0 "$OUT/$r" "${O[@]}" > "$OUT.$r.log" 2>&1
done
"$PY_TDMPC2" "$B/compare_tdmpc2_states.py" "$OUT/B2/$P/resume/state_$N" "$OUT/B3/$P/resume/state_$N"
