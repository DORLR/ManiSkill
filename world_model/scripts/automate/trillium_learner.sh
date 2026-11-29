#!/bin/bash
# One job of the AutoMate learner chain on Trillium (2026-11-29: the user moved training to Trillium, 4 x H100; the
# collection stays on rs2, online_automate_remote.sh). Submitted by trillium_submit.sh (never run it by hand):
#   trillium_learner.sh <run name> <pool name> <launcher dir>
# Paths: run dir $SCRATCH/automate/runs/<run> (train_wm320 --out; log.jsonl, last.pt, DONE.json), online pool
# $SCRATCH/automate/pools/<pool> (--online; rs2 uploads complete rounds there), launcher dir = this script's folder
# on Trillium (trillium_lib.py, trillium_submit.sh).
# 1. Chain: when the run dir has DONE.json or STOP the job ends at once and submits nothing (trillium_lib.py chain).
#    Otherwise it first submits its successor (trillium_submit.sh --dependency=afterany:<this job>), unless a job of
#    the same name (am_learn_<run>) is already pending, so the chain survives this job's end in any way (time limit,
#    crash, a watchdog kill); a failed submission is an ALERT line and the job still runs.
# 2. Code: the learner's code is b313334 (the rs2 learner's, $PROJECT/automate/code/b313334/world_model), frozen at the
#    first start into <run>/code (read-only; <run>/code.sha256 = collect_lib.sh cl_code_hash's scheme). It must equal
#    TL_EXPECT_CODE (default 78bb7c35..., the tree hash of b313334's world_model measured on rs2 and on Trillium on
#    2026-11-29). A later job refuses (ALERT, exit 1) if the frozen copy changed. The job runs from the frozen copy.
# 3. Learner: torchrun --standalone --nproc_per_node 4 train_wm320.py with the rs2 learner's arguments except the batch
#    split (--wm-batch 20 --bc-batch 40 --accum 2: 4 x 20 x 2 = 160 windows, 320 imitation samples per step, the
#    same as 1 GPU x 16 x 10) and --device cuda, plus --resume (a fresh run dir starts at step 0) and --online <pool>.
#    Environment as $SCRATCH/automate/speed_trillium.sh (measured 0.779 steps/s) plus the NCCL 2.27.7 LD_PRELOAD
#    (the bundled 2.26.2 hangs in group.cc:83 under DDP), WM_DEDICATED_GPUS=1 (no QX_GPU_GB cap on a whole node),
#    HF / TORCH caches copied to $SCRATCH (HF needs a writable cache; $PROJECT is read-only on compute nodes),
#    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 (no internet on compute nodes).
# 4. Stop signal: Slurm sends USR1 to this batch shell 900 s before the time limit (--signal=B:USR1@900). torchrun's
#    agent does not handle USR1 (it would die), so the trap here sends USR1 to each python rank (the children of the
#    torchrun process); train_wm320's GracefulStopper (SIGTERM / SIGUSR1) all-reduces the flag, saves last.pt on rank 0
#    and every rank ends cleanly. The successor resumes from last.pt.
# 5. Heartbeat: <run>/alive (written atomically every 60 s): "job <id> step <newest logged step> time <ISO time>".
#    rs2 counts the learner as running while it is younger than 15 min.
# 6. Hang watchdog (every TL_WD_PERIOD s, default 300; trillium_lib.py watchdog_step): log.jsonl not grown for 25 min
#    AND the 4 GPUs' mean power below 200 W at 3 consecutive checks -> ALERT, the torchrun process group gets SIGTERM
#    (SIGKILL 60 s later), the job ends and the chain resumes from last.pt. The hang is appended to <run>/hangs.log;
#    3 hangs within 24 h write <run>/STOP (the chain ends; remove it after checking the cause).
# Logs: <run>/logs/train_<job>.log (torchrun), <run>/logs/job_<job>.log (this script), <run>/ALERT.
# TL_SOURCE_ONLY=1: define the functions only (tests).
set -u
TL_EXPECT_CODE=${TL_EXPECT_CODE:-78bb7c35dd81770ecc7f3951bdeda28e0421b0d0351093a048a50b13d1381111}
TL_WD_PERIOD=${TL_WD_PERIOD:-300}
TL_KILL_GRACE=${TL_KILL_GRACE:-60}
TL_PROJECT=${TL_PROJECT:-/project/rrg-cglee/qingxin/automate}
TL_CODE_SRC=${TL_CODE_SRC:-$TL_PROJECT/code/b313334/world_model}
TL_NCCL=${TL_NCCL:-/cvmfs/soft.computecanada.ca/easybuild/software/2023/x86-64-v3/CUDA/gcccore/cuda12.6/nccl/2.27.7/lib/libnccl.so.2}
RUN_NAME=${1:-}; POOL_NAME=${2:-}; HERE=${3:-}
BASE=${TL_BASE:-${SCRATCH:-/nonexistent}/automate}
RUN=$BASE/runs/$RUN_NAME
POOL=$BASE/pools/$POOL_NAME
JOB=${SLURM_JOB_ID:-nojob}
PY=${TL_PY:-python3}

tl_log() { echo "$(date '+%F %T') job $JOB: $*" >> "$RUN/logs/job_$JOB.log"; }
tl_alert() { echo "$(date '+%F %T') job $JOB: $*" | tee -a "$RUN/ALERT" >> "$RUN/logs/job_$JOB.log"; }

tl_hash() {   # <dir> -> sha256 of the tree (collect_lib.sh cl_code_hash's scheme)
  ( set -o pipefail
    cd "$1" && find . -type f ! -name '*.pyc' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -c1-64 )
}

tl_freeze() {   # header 2: <run>/code frozen from TL_CODE_SRC once, then only checked
  local h
  if [ -d "$RUN/code" ]; then
    [ -f "$RUN/code.sha256" ] || { tl_alert "refused: $RUN/code exists without code.sha256"; return 1; }
    h=$(tl_hash "$RUN/code") || { tl_alert "refused: cannot hash $RUN/code"; return 1; }
    [ "$h" = "$(cat "$RUN/code.sha256")" ] || { tl_alert "refused: $RUN/code changed since it was frozen ($h)"; return 1; }
    return 0
  fi
  rm -rf "$RUN/code.tmp"
  rsync -a --exclude __pycache__ --exclude '*.pyc' --exclude .git "$TL_CODE_SRC/" "$RUN/code.tmp/" ||
    { tl_alert "refused: copying $TL_CODE_SRC failed"; return 1; }
  h=$(tl_hash "$RUN/code.tmp") || { tl_alert "refused: cannot hash the copy"; return 1; }
  [ "$h" = "$TL_EXPECT_CODE" ] ||
    { tl_alert "refused: $TL_CODE_SRC has tree hash $h, the learner must run b313334 ($TL_EXPECT_CODE)"; rm -rf "$RUN/code.tmp"; return 1; }
  mv "$RUN/code.tmp" "$RUN/code" && chmod -R a-w "$RUN/code" && echo "$h" > "$RUN/code.sha256" ||
    { tl_alert "refused: freezing $RUN/code failed"; return 1; }
  tl_log "froze $TL_CODE_SRC -> $RUN/code (sha256 $h)"
}

tl_chain() {   # -> "stop <why>" or "continue" (trillium_lib.py chain)
  "$PY" -I "$HERE/trillium_lib.py" chain "$RUN"
}

tl_submit_next() {   # header 1
  local pend out
  pend=$(squeue -h -u "${USER:-$(id -un)}" -n "am_learn_$RUN_NAME" -t PENDING -o %i 2>/dev/null | grep -vx "$JOB" | grep -c .)
  if [ "${pend:-0}" -gt 0 ]; then tl_log "successor: a job am_learn_$RUN_NAME is already pending ($pend)"; return 0; fi
  if out=$(bash "$HERE/trillium_submit.sh" "$RUN_NAME" "$POOL_NAME" --dependency="afterany:$JOB" 2>&1); then
    tl_log "successor submitted: $out"
  else
    tl_alert "could not submit the successor (the chain ends after this job unless one is submitted by hand): $out"
  fi
}

tl_heartbeat() {   # header 5: <run>/alive every 60 s while the job runs
  local s
  while true; do
    s=$("$PY" -I "$HERE/trillium_lib.py" last-step "$RUN/log.jsonl" 2>/dev/null || echo "?")
    echo "job $JOB step $s time $(date -Is)" > "$RUN/alive.tmp" && mv -f "$RUN/alive.tmp" "$RUN/alive"
    sleep 60
  done
}

tl_powers() {   # the GPUs' power draw [W], one number per GPU
  nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | grep -E '^[0-9.]+$'
}

tl_watchdog() {   # <torchrun pid = its process group> (header 6)
  local tr=$1 st=$RUN/logs/watchdog_$JOB.json act why size mt now
  rm -f "$st"
  while kill -0 "$tr" 2>/dev/null; do
    sleep "$TL_WD_PERIOD"
    kill -0 "$tr" 2>/dev/null || break
    now=$(date +%s); size=$(stat -c %s "$RUN/log.jsonl" 2>/dev/null || echo 0); mt=$(stat -c %Y "$RUN/log.jsonl" 2>/dev/null || echo 0)
    read -r act why < <("$PY" -I "$HERE/trillium_lib.py" watchdog "$st" "$now" "$size" "$mt" $(tl_powers))
    tl_log "watchdog: $act $why"
    [ "$act" = kill ] || continue
    tl_alert "hang: $why; killing the torchrun process group $tr (the chain resumes from last.pt)"
    if [ "$("$PY" -I "$HERE/trillium_lib.py" hang "$RUN/hangs.log" "$now")" = stop ]; then
      echo "$(date '+%F %T') job $JOB: 3 hangs within 24 h (hangs.log); the chain stops" >> "$RUN/STOP"
      tl_alert "3 hangs within 24 h: STOP written, the chain ends"
    fi
    kill -TERM -- "-$tr" 2>/dev/null
    sleep "$TL_KILL_GRACE"
    kill -KILL -- "-$tr" 2>/dev/null
    break
  done
}

tl_forward_usr1() {   # header 4: USR1 to the python ranks (children of torchrun), never to torchrun itself
  local p n=0
  for p in $(ps -o pid= --ppid "$TR" 2>/dev/null); do kill -USR1 "$p" 2>/dev/null && n=$(( n + 1 )); done
  tl_log "USR1 (time limit in 15 min) forwarded to $n rank(s) of torchrun $TR"
}

[ -n "${TL_SOURCE_ONLY:-}" ] && return 0 2>/dev/null

# ------------------------------------------------------------------------------------------------------------ main
[ -n "$RUN_NAME" ] && [ -n "$POOL_NAME" ] && [ -n "$HERE" ] && [ -f "$HERE/trillium_lib.py" ] ||
  { echo "usage: trillium_learner.sh <run name> <pool name> <launcher dir> (submitted by trillium_submit.sh)"; exit 2; }
mkdir -p "$RUN/logs" "$POOL" || exit 1
module load python/3.11.5 >/dev/null 2>&1
# shellcheck disable=SC1091
source "$TL_PROJECT/env/bin/activate" || { tl_alert "cannot activate $TL_PROJECT/env"; exit 1; }
PY=python
read -r act why < <(tl_chain)
if [ "$act" = stop ]; then tl_log "the chain ends: $why"; exit 0; fi
tl_freeze || exit 1
tl_submit_next
mkdir -p "$BASE/cache" && rsync -a "$TL_PROJECT/cache/" "$BASE/cache/" || tl_alert "copying the caches failed"
export PYTHONPATH=$RUN/code/src TDMPC2_DIR=$TL_PROJECT/code/tdmpc2_orig/tdmpc2
export HF_HOME=$BASE/cache/hf TORCH_HOME=$BASE/cache/torch HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 WM_DEDICATED_GPUS=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export LD_PRELOAD=$TL_NCCL NCCL_DEBUG=WARN
[ -f "$TL_NCCL" ] || { tl_alert "refused: $TL_NCCL missing (NCCL 2.27.7; the bundled 2.26.2 hangs under DDP)"; exit 1; }
ARGS=(--data "$TL_PROJECT/data/automate_v1_prod" --out "$RUN" --stem standard --encoder segformer_b1 --imagenet
      --token-dim 128 --offset-weight 1.0 --shift-px 4 --shaping 0.3 --steps 100000 --wm-batch 20 --bc-batch 40
      --accum 2 --save-every 500 --lr 3e-4 --enc-lr-scale 0.3 --td-warmup 5000 --bc-weight 1.0
      --gamma 0.9666666666666667 --workers-wm 8 --workers-bc 8 --eval-every 5000 --eval-windows 1024
      --keep-every 5000 --seed 0 --device cuda --resume --online "$POOL")
cd "$RUN/code" || exit 1
tl_log "start: $(nvidia-smi -L 2>/dev/null | tr '\n' ' ')"
tl_heartbeat & HB=$!
setsid torchrun --standalone --nproc_per_node 4 scripts/train/train_wm320.py "${ARGS[@]}" \
  >> "$RUN/logs/train_$JOB.log" 2>&1 &
TR=$!
trap tl_forward_usr1 USR1
tl_watchdog "$TR" & WD=$!
rc=0
while kill -0 "$TR" 2>/dev/null; do wait "$TR"; rc=$?; done     # a trapped USR1 interrupts wait: wait again
kill "$WD" "$HB" 2>/dev/null
tl_log "torchrun ended (exit $rc); $(tail -c 300 "$RUN/log.jsonl" 2>/dev/null | tail -1)"
[ "$rc" = 0 ] || tl_alert "torchrun exit $rc (the chain resumes from last.pt; logs/train_$JOB.log)"
exit 0
