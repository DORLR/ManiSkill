#!/bin/bash
# One job of the AutoMate learner chain on Trillium (2026-11-29: the user moved training to Trillium, 4 x H100; the
# collection stays on rs2, online_automate_remote.sh). Submitted by trillium_submit.sh (never run it by hand):
#   trillium_learner.sh <run name> <pool name> <launcher dir>
# Paths: run dir $SCRATCH/automate/runs/<run> (train_wm320 --out; log.jsonl, last.pt, step<N>.pt, DONE.json), online
# pool $SCRATCH/automate/pools/<pool> (--online; rs2 streams the rounds into it), launcher dir = this script's folder
# on Trillium (trillium_lib.py, trillium_submit.sh, args_reference.json). The run starts fresh at step 0 (U5).
# Order of a job (every check before the successor is submitted, so a broken setup cannot spin the chain):
#   1. the venv; the chain check (trillium_lib.py chain; an error of the check itself ends the job, fail closed):
#      DONE.json or STOP in the run dir -> exit 0, nothing submitted. ONLY <run>/STOP ends the chain: scancel of a
#      running job does not (its successor is queued with afterany); to end it write STOP, then scancel the pending
#      job of the same name.
#   2. the run-dir guard: another RUNNING job named am_learn_<run>, or <run>/alive younger than 3 min naming another job
#      id -> exit 0 (nothing submitted). A failing squeue is an ALERT and the job ends without submitting.
#   3. code: b313334 (the rs2 learner's) frozen once into <run>/code; <run>/code.sha256 (read-only) must equal
#      TL_EXPECT_CODE (78bb7c35..., measured on rs2 and Trillium 2026-11-29) and the frozen tree in every job;
#      TDMPC2_DIR's tree must equal TL_EXPECT_TDMPC2 (1ea3e07c..., rs2's /mnt/storage2/qingxin/code/tdmpc2_orig/tdmpc2
#      and Trillium's copy, measured 2026-11-29); the NCCL 2.27.7 library must exist. Versions logged: python
#      packages (torch, numpy, scipy, transformers, sklearn, tensordict: tensordict comes from the venv) and the
#      runtime NCCL version (ncclGetVersion through ctypes on the preloaded library).
#   4. the successor: trillium_submit.sh --dependency=afterany:<this job>, unless one is pending (squeue; a failing
#      squeue: no submission, ALERT).
#   5. the learner: torchrun --standalone --nproc_per_node 4 train_wm320.py with the rs2 learner's arguments except the
#      batch split (--wm-batch 20 --bc-batch 40 --accum 2: 4 x 20 x 2 = 160 windows, 320 imitation samples per step,
#      as 1 GPU x 16 x 10) and --device cuda, plus --resume (a fresh run dir starts at step 0) and --online <pool>.
#      --keep-every 5000 is the running rs2 learner's own value (its start record), kept on purpose (U4).
#      Environment as $SCRATCH/automate/speed_trillium.sh (measured 0.779 steps/s); LD_PRELOAD (NCCL 2.27.7: the
#      bundled 2.26.2 hangs in group.cc:83 under DDP) only on the torchrun command; WM_DEDICATED_GPUS=1 (no QX_GPU_GB
#      cap on a whole node); HF / TORCH caches copied to $SCRATCH (HF needs a writable cache; $PROJECT is read-only
#      on compute nodes); HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 (no internet on compute nodes).
#   6. stop signal: Slurm sends USR1 to this batch shell 900 s before the time limit (--signal=B:USR1@900); torchrun's
#      agent does not handle USR1 (it would die), so the trap here sends USR1 to each python rank (the children of
#      torchrun); train_wm320's GracefulStopper (SIGTERM / SIGUSR1) all-reduces the flag, saves last.pt on rank 0 and
#      every rank ends cleanly. The successor resumes from last.pt.
#   7. heartbeat <run>/alive every 60 s (atomic): "job <id> step <newest logged step> time <ISO time>" (rs2 counts the
#      learner as running while it is younger than 15 min). It also logs once: the startup time (job start to this
#      job's start / resume record, +-60 s), the step-500 validation's seconds, and the args gate: the first start
#      record's args against args_reference.json (the rs2 learner's start record, written at deployment by
#      trillium_lib.py start-args); only data, out, online, wm_batch, bc_batch, accum, device, resume may differ; any
#      other difference is an ALERT.
#   8. hang watchdog every TL_WD_PERIOD s (default 300; trillium_lib.py watchdog_step): log.jsonl not grown for 25 min
#      AND the mean GPU power below 200 W at 3 consecutive checks -> ALERT, SIGTERM then (TL_KILL_GRACE s, default 60)
#      SIGKILL to torchrun's process group and to each rank's own process group (the ranks start in new sessions);
#      the hang is appended to <run>/hangs.log; 3 hangs within 24 h write <run>/STOP. nvidia-smi runs under
#      `timeout 30`; 3 consecutive unreadable power checks give an ALERT.
#   9. at the end: <run>/jobs.log gets {"job", "start_step", "end_step", "rc", "killed"}; trillium_lib.py chain-after
#      writes STOP after a non-zero exit that was not a watchdog kill, or after two consecutive jobs without progress.
# Logs: <run>/logs/train_<job>.log (torchrun), <run>/logs/job_<job>.log (this script), <run>/ALERT.
# TL_* variables override defaults for tests only: Slurm jobs run with --export=NONE (trillium_submit.sh), so a TL_*
# value of the submitting shell never reaches a job. TL_SOURCE_ONLY=1: define the functions only (tests).
set -u
TL_EXPECT_CODE=${TL_EXPECT_CODE:-78bb7c35dd81770ecc7f3951bdeda28e0421b0d0351093a048a50b13d1381111}
TL_EXPECT_TDMPC2=${TL_EXPECT_TDMPC2:-1ea3e07c4b1d0d9af72cb4f2fa9016d9305c6959af1d857be545bd6136f64953}
TL_WD_PERIOD=${TL_WD_PERIOD:-300}
TL_KILL_GRACE=${TL_KILL_GRACE:-60}
TL_PROJECT=${TL_PROJECT:-/project/rrg-cglee/qingxin/automate}
TL_CODE_SRC=${TL_CODE_SRC:-$TL_PROJECT/code/b313334/world_model}
TL_TDMPC2=${TL_TDMPC2:-$TL_PROJECT/code/tdmpc2_orig/tdmpc2}
TL_NCCL=${TL_NCCL:-/cvmfs/soft.computecanada.ca/easybuild/software/2023/x86-64-v3/CUDA/gcccore/cuda12.6/nccl/2.27.7/lib/libnccl.so.2}
RUN_NAME=${1:-}; POOL_NAME=${2:-}; HERE=${3:-}
BASE=${TL_BASE:-${SCRATCH:-/nonexistent}/automate}
RUN=$BASE/runs/$RUN_NAME
POOL=$BASE/pools/$POOL_NAME
JOB=${SLURM_JOB_ID:-nojob}
PY=${TL_PY:-python3}
T0=$(date +%s)

tl_log() { echo "$(date '+%F %T') job $JOB: $*" >> "$RUN/logs/job_$JOB.log"; }
tl_alert() { echo "$(date '+%F %T') job $JOB: $*" | tee -a "$RUN/ALERT" >> "$RUN/logs/job_$JOB.log"; }

tl_hash() {   # <dir> -> sha256 of the tree (collect_lib.sh cl_code_hash's scheme)
  ( set -o pipefail
    cd "$1" && find . -type f ! -name '*.pyc' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -c1-64 )
}

tl_freeze() {   # header 3: <run>/code frozen from TL_CODE_SRC once; every job checks it against TL_EXPECT_CODE
  local h
  if [ ! -d "$RUN/code" ]; then
    rm -rf "$RUN/code.tmp"
    rsync -a --exclude __pycache__ --exclude '*.pyc' --exclude .git "$TL_CODE_SRC/" "$RUN/code.tmp/" ||
      { tl_alert "refused: copying $TL_CODE_SRC failed"; return 1; }
    h=$(tl_hash "$RUN/code.tmp") || { tl_alert "refused: cannot hash the copy"; return 1; }
    [ "$h" = "$TL_EXPECT_CODE" ] ||
      { tl_alert "refused: $TL_CODE_SRC has tree hash $h, the learner must run b313334 ($TL_EXPECT_CODE)"; rm -rf "$RUN/code.tmp"; return 1; }
    mv "$RUN/code.tmp" "$RUN/code" && chmod -R a-w "$RUN/code" && rm -f "$RUN/code.sha256" &&
      echo "$h" > "$RUN/code.sha256" && chmod a-w "$RUN/code.sha256" || { tl_alert "refused: freezing $RUN/code failed"; return 1; }
    tl_log "froze $TL_CODE_SRC -> $RUN/code (sha256 $h)"
  fi
  [ -f "$RUN/code.sha256" ] || { tl_alert "refused: $RUN/code exists without code.sha256"; return 1; }
  [ "$(cat "$RUN/code.sha256")" = "$TL_EXPECT_CODE" ] ||
    { tl_alert "refused: $RUN/code.sha256 is not b313334's ($TL_EXPECT_CODE)"; return 1; }
  h=$(tl_hash "$RUN/code") || { tl_alert "refused: cannot hash $RUN/code"; return 1; }
  [ "$h" = "$TL_EXPECT_CODE" ] || { tl_alert "refused: $RUN/code changed since it was frozen ($h)"; return 1; }
}

tl_check_tdmpc2() {   # header 3
  local h
  h=$(tl_hash "$TL_TDMPC2") || { tl_alert "refused: cannot hash TDMPC2_DIR $TL_TDMPC2"; return 1; }
  [ "$h" = "$TL_EXPECT_TDMPC2" ] || { tl_alert "refused: TDMPC2_DIR $TL_TDMPC2 has tree hash $h, rs2's is $TL_EXPECT_TDMPC2"; return 1; }
}

tl_chain() {   # header 1 -> "stop <why>" / "continue"; non-zero when the check itself fails
  "$PY" -I "$HERE/trillium_lib.py" chain "$RUN"
}

tl_guard() {   # header 2 -> 0: go on; 1: another job holds the run dir (exit quietly); 2: squeue failed (ALERT, exit)
  local run a aj
  run=$(squeue -h -u "${USER:-$(id -un)}" -n "am_learn_$RUN_NAME" -t RUNNING -o %i 2>&1) ||
    { tl_alert "squeue failed ($run): no successor submitted, the job ends"; return 2; }
  run=$(echo "$run" | grep -vx "$JOB" | grep -E '^[0-9]+$' | tr '\n' ' ')
  if [ -n "$run" ]; then tl_log "another job of am_learn_$RUN_NAME runs ($run): this job ends"; return 1; fi
  if [ -f "$RUN/alive" ]; then
    a=$(( $(date +%s) - $(stat -c %Y "$RUN/alive") )); aj=$(awk '{print $2}' "$RUN/alive")
    if [ "$a" -lt 180 ] && [ "$aj" != "$JOB" ]; then
      tl_log "<run>/alive is $a s old and names job $aj: another job holds the run dir, this job ends"; return 1
    fi
  fi
  return 0
}

tl_submit_next() {   # header 4
  local pend out
  pend=$(squeue -h -u "${USER:-$(id -un)}" -n "am_learn_$RUN_NAME" -t PENDING -o %i 2>&1) ||
    { tl_alert "squeue failed ($pend): no successor submitted (the chain ends after this job unless one is submitted by hand)"; return 1; }
  pend=$(echo "$pend" | grep -vx "$JOB" | grep -cE '^[0-9]+$')
  if [ "${pend:-0}" -gt 0 ]; then tl_log "successor: a job am_learn_$RUN_NAME is already pending ($pend)"; return 0; fi
  if out=$(bash "$HERE/trillium_submit.sh" "$RUN_NAME" "$POOL_NAME" --dependency="afterany:$JOB" 2>&1); then
    tl_log "successor submitted: $out"
  else
    tl_alert "could not submit the successor (the chain ends after this job unless one is submitted by hand): $out"
  fi
}

tl_versions() {   # header 3: package versions and the runtime NCCL version
  "$PY" - "$TL_NCCL" <<'EOF' 2>&1
import ctypes, importlib, sys
v = []
for m in ("torch", "numpy", "scipy", "transformers", "sklearn", "tensordict"):
    try:
        mod = importlib.import_module(m)
        v.append(f"{m} {getattr(mod, '__version__', '?')} ({getattr(mod, '__file__', '?')})")
    except Exception as exc:
        v.append(f"{m} unavailable: {exc}")
try:
    n = ctypes.c_int()
    ctypes.CDLL(sys.argv[1]).ncclGetVersion(ctypes.byref(n))
    v.append(f"NCCL runtime {n.value} ({sys.argv[1]})")
except Exception as exc:
    v.append(f"NCCL runtime unreadable: {exc}")
print("; ".join(v))
EOF
}

tl_step() { "$PY" -I "$HERE/trillium_lib.py" last-step "$RUN/log.jsonl" 2>/dev/null || echo 0; }

tl_heartbeat() {   # header 7
  local s n0 n v rc gated=0 started=0 val=0
  n0=$(grep -cE '"event": "(start|resume)"' "$RUN/log.jsonl" 2>/dev/null); n0=${n0:-0}
  [ -e "$RUN/args_gate.done" ] && gated=1
  while true; do
    s=$(tl_step)
    echo "job $JOB step $s time $(date -Is)" > "$RUN/alive.tmp" && mv -f "$RUN/alive.tmp" "$RUN/alive"
    if [ $started = 0 ]; then
      n=$(grep -cE '"event": "(start|resume)"' "$RUN/log.jsonl" 2>/dev/null)
      if [ "${n:-0}" -gt "$n0" ]; then started=1; tl_log "startup: $(( $(date +%s) - T0 )) s from the job start to its start / resume record (+-60 s)"; fi
    fi
    if [ $val = 0 ]; then
      v=$("$PY" -I "$HERE/trillium_lib.py" val500 "$RUN/log.jsonl" 2>/dev/null)
      [ -n "$v" ] && [ "$v" != none ] && { val=1; tl_log "the step-500 validation took $v s"; }
    fi
    if [ $gated = 0 ] && [ -f "$HERE/args_reference.json" ]; then
      v=$("$PY" -I "$HERE/trillium_lib.py" args-gate "$RUN/log.jsonl" "$HERE/args_reference.json" 2>&1); rc=$?
      if [ $rc = 0 ]; then gated=1; echo "OK" > "$RUN/args_gate.done"; tl_log "args gate: the start record matches the rs2 learner's"
      elif [ $rc = 1 ]; then gated=1; echo "$v" > "$RUN/args_gate.done"; tl_alert "args gate: the start record differs from the rs2 learner's: $v"
      fi
    fi
    sleep "${TL_HB_PERIOD:-60}"
  done
}

tl_powers() {   # the GPUs' power draw [W], one number per GPU (nothing when unreadable)
  timeout 30 nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | grep -E '^[0-9.]+$'
}

tl_kill_groups() {   # <signal> <torchrun pid> <rank process groups...>
  local sig=$1 tr=$2 g; shift 2
  kill "-$sig" -- "-$tr" 2>/dev/null
  for g in "$@"; do kill "-$sig" -- "-$g" 2>/dev/null; done
}

tl_watchdog() {   # <torchrun pid = its process group> (header 8)
  local tr=$1 st=$RUN/logs/watchdog_$JOB.json act why size mt now pw bad=0 groups p
  rm -f "$st"
  while kill -0 "$tr" 2>/dev/null; do
    sleep "$TL_WD_PERIOD"
    kill -0 "$tr" 2>/dev/null || break
    now=$(date +%s); size=$(stat -c %s "$RUN/log.jsonl" 2>/dev/null || echo 0); mt=$(stat -c %Y "$RUN/log.jsonl" 2>/dev/null || echo 0)
    pw=$(tl_powers | tr '\n' ' ')
    if [ -z "$pw" ]; then
      bad=$(( bad + 1 ))
      [ $bad = 3 ] && tl_alert "watchdog: GPU power unreadable at 3 consecutive checks (nvidia-smi); hangs are not detected meanwhile"
    else bad=0; fi
    # shellcheck disable=SC2086
    read -r act why < <("$PY" -I "$HERE/trillium_lib.py" watchdog "$st" "$now" "$size" "$mt" $pw)
    tl_log "watchdog: $act $why"
    [ "$act" = kill ] || continue
    groups=$(for p in $(ps -o pid= --ppid "$tr" 2>/dev/null); do ps -o pgid= -p "$p" 2>/dev/null; done | tr -d ' ' |
             sort -u | grep -vx "$tr" | tr '\n' ' ')
    tl_alert "hang: $why; killing torchrun's process group $tr and the ranks' groups ${groups:-none} (the chain resumes from last.pt)"
    echo 1 > "$RUN/logs/killed_$JOB"
    if [ "$("$PY" -I "$HERE/trillium_lib.py" hang "$RUN/hangs.log" "$now")" = stop ]; then
      echo "$(date '+%F %T') job $JOB: 3 hangs within 24 h (hangs.log); the chain stops" >> "$RUN/STOP"
      tl_alert "3 hangs within 24 h: STOP written, the chain ends"
    fi
    # shellcheck disable=SC2086
    tl_kill_groups TERM "$tr" $groups
    sleep "$TL_KILL_GRACE"
    # shellcheck disable=SC2086
    tl_kill_groups KILL "$tr" $groups
    break
  done
}

tl_forward_usr1() {   # header 6: USR1 to the python ranks (children of torchrun), never to torchrun itself
  local p n=0
  for p in $(ps -o pid= --ppid "$TR" 2>/dev/null); do kill -USR1 "$p" 2>/dev/null && n=$(( n + 1 )); done
  tl_log "USR1 (time limit in 15 min) forwarded to $n rank(s) of torchrun $TR"
}

tl_finish() {   # <rc> <start step> (header 9): jobs.log, then the chain-spin guard
  local rc=$1 s0=$2 s1 killed=false why act out
  s1=$(tl_step)
  [ -e "$RUN/logs/killed_$JOB" ] && killed=true
  printf '{"job": "%s", "start_step": %s, "end_step": %s, "rc": %s, "killed": %s, "time": "%s"}\n' \
    "$JOB" "$s0" "$s1" "$rc" "$killed" "$(date -Is)" >> "$RUN/jobs.log"
  if ! out=$("$PY" -I "$HERE/trillium_lib.py" chain-after "$RUN/jobs.log" 2>&1); then
    echo "$(date '+%F %T') job $JOB: the chain-spin check failed ($out)" >> "$RUN/STOP"
    tl_alert "the chain-spin check failed ($out): STOP written (fail closed)"; return
  fi
  read -r act why <<< "$out"
  if [ "$act" = stop ]; then
    echo "$(date '+%F %T') job $JOB: $why" >> "$RUN/STOP"
    tl_alert "chain-spin guard: $why; STOP written, the chain ends (remove STOP after checking the cause)"
  fi
}

[ -n "${TL_SOURCE_ONLY:-}" ] && return 0 2>/dev/null

# ------------------------------------------------------------------------------------------------------------ main
[ -n "$RUN_NAME" ] && [ -n "$POOL_NAME" ] && [ -n "$HERE" ] && [ -f "$HERE/trillium_lib.py" ] ||
  { echo "usage: trillium_learner.sh <run name> <pool name> <launcher dir> (submitted by trillium_submit.sh)"; exit 2; }
mkdir -p "$RUN/logs" "$POOL" || exit 1
module load python/3.11.5 >/dev/null 2>&1
# shellcheck disable=SC1091
source "$TL_PROJECT/env/bin/activate" || { tl_alert "cannot activate $TL_PROJECT/env: no successor"; exit 1; }
PY=python
chain=$(tl_chain) || { tl_alert "the chain check failed ($chain): no successor (fail closed)"; exit 1; }
read -r act why <<< "$chain"
if [ "$act" = stop ]; then tl_log "the chain ends: $why"; exit 0; fi
tl_guard; g=$?
[ $g = 0 ] || exit 0
tl_freeze || exit 1
tl_check_tdmpc2 || exit 1
[ -f "$TL_NCCL" ] || { tl_alert "refused: $TL_NCCL missing (NCCL 2.27.7; the bundled 2.26.2 hangs under DDP)"; exit 1; }
tl_log "versions: $(tl_versions)"
tl_submit_next
mkdir -p "$BASE/cache" && rsync -a "$TL_PROJECT/cache/" "$BASE/cache/" || tl_alert "copying the caches failed"
export PYTHONPATH=$RUN/code/src TDMPC2_DIR=$TL_TDMPC2
export HF_HOME=$BASE/cache/hf TORCH_HOME=$BASE/cache/torch HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 WM_DEDICATED_GPUS=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
ARGS=(--data "$TL_PROJECT/data/automate_v1_prod" --out "$RUN" --stem standard --encoder segformer_b1 --imagenet
      --token-dim 128 --offset-weight 1.0 --shift-px 4 --shaping 0.3 --steps 100000 --wm-batch 20 --bc-batch 40
      --accum 2 --save-every 500 --lr 3e-4 --enc-lr-scale 0.3 --td-warmup 5000 --bc-weight 1.0
      --gamma 0.9666666666666667 --workers-wm 8 --workers-bc 8 --eval-every 5000 --eval-windows 1024
      --keep-every 5000 --seed 0 --device cuda --resume --online "$POOL")
cd "$RUN/code" || exit 1
S0=$(tl_step)
tl_log "start at step $S0: $(timeout 30 nvidia-smi -L 2>/dev/null | tr '\n' ' ')"
tl_heartbeat & HB=$!
LD_PRELOAD=$TL_NCCL NCCL_DEBUG=WARN setsid torchrun --standalone --nproc_per_node 4 scripts/train/train_wm320.py \
  "${ARGS[@]}" >> "$RUN/logs/train_$JOB.log" 2>&1 &
TR=$!
trap tl_forward_usr1 USR1
tl_watchdog "$TR" & WD=$!
wait "$TR"; rc=$?
while [ $rc -gt 128 ] && kill -0 "$TR" 2>/dev/null; do wait "$TR"; rc=$?; done   # a trapped USR1 interrupts wait
kill "$WD" "$HB" 2>/dev/null
tl_log "torchrun ended (exit $rc); $(tail -c 300 "$RUN/log.jsonl" 2>/dev/null | tail -1)"
[ "$rc" = 0 ] || tl_alert "torchrun exit $rc (logs/train_$JOB.log)"
tl_finish "$rc" "$S0"
exit 0
