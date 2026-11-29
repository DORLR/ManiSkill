#!/bin/bash
# One job of the AutoMate learner chain on Trillium (2026-11-29: the user moved training to Trillium, 4 x H100; the
# collection stays on rs2, online_automate_remote.sh). Submitted by trillium_submit.sh (never run it by hand):
#   trillium_learner.sh <run name> <pool name> <launcher dir>
# Paths: run dir $SCRATCH/automate/runs/<run> (train_wm320 --out; log.jsonl, last.pt, step<N>.pt, DONE.json), online
# pool $SCRATCH/automate/pools/<pool> (--online; rs2 streams the rounds into it), launcher dir = this script's folder
# on Trillium (trillium_lib.py, trillium_submit.sh, args_reference.json). The run starts fresh at step 0 (U5).
# Order of a job (every check before the successor is submitted, so a broken setup cannot spin the chain; every exit
# of a guard or check is an ALERT line):
#   1. the venv; the chain check (trillium_lib.py chain; an error of the check itself ends the job, fail closed):
#      DONE.json or STOP in the run dir -> exit 0, nothing submitted. ONLY <run>/STOP ends the chain: scancel of a
#      running job does not (its successor is queued with afterany); to end it write STOP, then scancel the pending
#      job of the same name.
#   2. the run-dir guard (squeue only: TL_SQUEUE, default /opt/slurm/bin/squeue, must be executable): another job
#      named am_learn_<run> in CONFIGURING / RUNNING / COMPLETING -> exit 0, nothing submitted; <run>/alive counts
#      only while the job it names is itself CONFIGURING / RUNNING / COMPLETING (squeue -j), so the chain's own successor, started by afterany right
#      after its predecessor wrote alive, is never blocked (the predecessor also stamps alive "ended" at its end).
#      Every squeue call is tried 3 times, TL_SQ_SLEEP (10 s) apart; "Invalid job id" (squeue -j of a job Slurm has
#      already purged, exit 1) means not running. A squeue still failing after 3 tries ends the job without submitting.
#   3. code: b313334 (the rs2 learner's) frozen once into <run>/code; <run>/code.sha256 (read-only) must equal
#      TL_EXPECT_CODE (78bb7c35..., measured on rs2 and Trillium 2026-11-29) and the frozen tree in every job;
#      TDMPC2_DIR's tree must equal TL_EXPECT_TDMPC2 (1ea3e07c..., rs2's /mnt/storage2/qingxin/code/tdmpc2_orig/tdmpc2
#      and Trillium's copy, measured 2026-11-29); the NCCL 2.27.7 library must exist and <launcher>/args_reference.json
#      must parse with the keys args, split, windows_per_step, imitation_samples_per_step (trillium_lib.py check-ref).
#      Versions logged: python packages (torch, numpy, scipy, transformers, sklearn, tensordict: tensordict
#      comes from the venv), the NCCL library's ncclGetVersion and torch.cuda.nccl.version() under the same LD_PRELOAD
#      as the ranks (what a rank loads).
#   4. the successor: the chain is queued from a login node by trillium_queue.sh (Trillium refuses sbatch for
#      compute_full_node from a compute job, smoke 2026-11-29). When no pending job of the same name depends on
#      afterany:<this job> (squeue -o "%i %E"), the job still tries trillium_submit.sh --dependency=afterany:<this
#      job> (harmless, under `timeout -k 5 120`); if that fails, squeue is asked again: a successor now pending is one log line, none is the
#      ALERT "chain ends after this job: run trillium_queue.sh on a login node" (rs2 mirrors it). A failing squeue: no
#      submission, ALERT.
#   5. the learner: torchrun --standalone --nproc_per_node 4 train_wm320.py with the rs2 learner's arguments except the
#      batch split (--wm-batch 20 --bc-batch 40 --accum 2: 4 x 20 x 2 = 160 windows, 320 imitation samples per step,
#      as 1 GPU x 16 x 10) and --device cuda, plus --resume (a fresh run dir starts at step 0) and --online <pool>.
#      --keep-every 5000 is the running rs2 learner's own value (its start record), kept on purpose (U4).
#      Online mixing (train_wm320 of b313334, --online-frac 0.5): each micro-batch holds wo = round(0.5 x wm_batch)
#      online windows, 10 here against 8 on rs2; per optimiser step both make 80 of 160 windows (4 x 2 x 10 and
#      1 x 10 x 8). The mixing threshold differs accordingly: the online data are mixed in once the pool has
#      >= --online-min 100 trajectories AND >= wo windows, i.e. >= 10 windows here, >= 8 on rs2.
#      Environment as $SCRATCH/automate/speed_trillium.sh (measured 0.779 steps/s); LD_PRELOAD (NCCL 2.27.7: the
#      bundled 2.26.2 hangs in group.cc:83 under DDP) only on the torchrun command; WM_DEDICATED_GPUS=1 (no QX_GPU_GB
#      cap on a whole node); HF / TORCH caches copied to $SCRATCH (HF needs a writable cache; $PROJECT is read-only
#      on compute nodes); HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 (no internet on compute nodes).
#   6. stop signal: Slurm sends USR1 to this batch shell 900 s before the time limit (--signal=B:USR1@900); torchrun's
#      agent does not handle USR1 (it would die), so the trap here sends USR1 to each python rank (the children of
#      torchrun); train_wm320's GracefulStopper (SIGTERM / SIGUSR1) all-reduces the flag, saves last.pt on rank 0 and
#      every rank ends cleanly; `wait` is repeated while it returns > 128 and torchrun lives. The successor resumes.
#   7. heartbeat <run>/alive every 60 s (atomic): "job <id> step <newest logged step> time <ISO time>" ("ended" added
#      at the job's end); rs2 counts the learner as running while it is younger than 15 min. It also:
#      - logs the startup time (job start to its first data or training record) and the step-500 validation's
#        seconds (once per run: <run>/val500.logged); either above 15 min is an ALERT;
#      - runs the args gate once per run (trillium_lib.py args-gate against args_reference.json = the rs2 learner's
#        start record, trillium_lib.py start-ref at deployment): only data, out, online, wm_batch, bc_batch, accum,
#        device, resume may differ, the split identity (provenance.split) must be equal, and the step must hold 160
#        windows and 320 imitation samples. Passed: <run>/args_gate.done ("OK"; later jobs skip the gate). A
#        difference: ALERT, <run>/STOP, torchrun and its ranks killed (nothing marked done: a resubmitted job gates
#        again). A crash of the gate itself is an ALERT ("crash") and the gate runs again at the next beat.
#   8. hang watchdog every TL_WD_PERIOD s (default 300; trillium_lib.py watchdog_step): log.jsonl not grown for 25 min
#      AND the mean GPU power below 200 W at 3 consecutive checks -> ALERT, SIGTERM then (TL_KILL_GRACE s, default 60)
#      SIGKILL to torchrun's process group and to each rank's own process group (the ranks start in new sessions);
#      the hang is appended to <run>/hangs.log; 3 hangs within 24 h write <run>/STOP. nvidia-smi runs under
#      `timeout -k 5 30`; 3 consecutive unreadable power checks, and a failing check, are ALERT lines.
#   Pre-queued jobs and a broken setup: trillium_queue.sh queues N jobs ahead, and each of them runs these checks.
#   A failure from the venv on (venv, chain check, code, TDMPC2, NCCL, args_reference.json, cd) is an ALERT and is
#   recorded in jobs.log as a job with exit 1 and no step progress (tl_fail_early), so the chain-spin guard (9) writes
#   STOP at once and the remaining queued jobs end at step 1 without using GPUs. Guard exits (2) are not recorded: a
#   job blocked by another running job, or by squeue failing 3 times, ends with its ALERT, and with squeue broken
#   each queued job can raise that ALERT in turn.
#   9. at the end: alive stamped "ended"; <run>/jobs.log gets {"job", "start_step", "end_step", "rc", "killed"};
#      trillium_lib.py chain-after writes STOP (the user's decision S4): a non-zero exit (not a watchdog kill) without
#      step progress, two consecutive non-zero exits, or two consecutive jobs without step progress; an unreadable last
#      line of jobs.log or a failing check also write STOP (fail closed).
# Logs: <run>/logs/train_<job>.log (torchrun), <run>/logs/job_<job>.log (this script), <run>/ALERT.
# TL_* variables override defaults for tests only: Slurm jobs run with --export=NONE (trillium_submit.sh), so a TL_*
# value of the submitting shell never reaches a job. TL_SOURCE_ONLY=1: define the functions only (tests).
set -u
TL_EXPECT_CODE=${TL_EXPECT_CODE:-78bb7c35dd81770ecc7f3951bdeda28e0421b0d0351093a048a50b13d1381111}
TL_EXPECT_TDMPC2=${TL_EXPECT_TDMPC2:-1ea3e07c4b1d0d9af72cb4f2fa9016d9305c6959af1d857be545bd6136f64953}
TL_WD_PERIOD=${TL_WD_PERIOD:-300}
TL_HB_PERIOD=${TL_HB_PERIOD:-60}
TL_KILL_GRACE=${TL_KILL_GRACE:-60}
TL_SLOW_S=${TL_SLOW_S:-900}
TL_SQ_SLEEP=${TL_SQ_SLEEP:-10}
TL_PROJECT=${TL_PROJECT:-/project/rrg-cglee/qingxin/automate}
TL_CODE_SRC=${TL_CODE_SRC:-$TL_PROJECT/code/b313334/world_model}
TL_TDMPC2=${TL_TDMPC2:-$TL_PROJECT/code/tdmpc2_orig/tdmpc2}
TL_NCCL=${TL_NCCL:-/cvmfs/soft.computecanada.ca/easybuild/software/2023/x86-64-v3/CUDA/gcccore/cuda12.6/nccl/2.27.7/lib/libnccl.so.2}
SQUEUE=${TL_SQUEUE:-/opt/slurm/bin/squeue}
RUN_NAME=${1:-}; POOL_NAME=${2:-}; HERE=${3:-}
BASE=${TL_BASE:-${SCRATCH:-/nonexistent}/automate}
RUN=$BASE/runs/$RUN_NAME
POOL=$BASE/pools/$POOL_NAME
JOB=${SLURM_JOB_ID:-nojob}
ME=${USER:-$(id -un)}
PY=${TL_PY:-python3}
T0=$(date +%s)

tl_log() { echo "$(date '+%F %T') job $JOB: $*" >> "$RUN/logs/job_$JOB.log"; }
tl_alert() { echo "$(date '+%F %T') job $JOB: $*" | tee -a "$RUN/ALERT" >> "$RUN/logs/job_$JOB.log"; }
tl_stop() { echo "$(date '+%F %T') job $JOB: $*" >> "$RUN/STOP"; tl_alert "STOP written: $*"; }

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

tl_sq() {   # header 2: squeue under a time limit, 3 tries TL_SQ_SLEEP apart; "Invalid job id" (-j of a purged job)
            # = no rows; its output, 0 or the last exit code
  local out rc i
  for i in 1 2 3; do
    out=$(timeout -k 5 60 "$SQUEUE" "$@" 2>&1); rc=$?
    [ $rc = 0 ] && { echo "$out"; return 0; }
    echo "$out" | grep -qi 'invalid job id' && return 0
    [ $i -lt 3 ] && sleep "$TL_SQ_SLEEP"
  done
  echo "$out"
  return $rc
}

tl_guard() {   # header 2 -> 0: go on; 1: another job holds the run dir; 2: squeue unusable (each with an ALERT)
  local q others aj a
  [ -x "$SQUEUE" ] || { tl_alert "guard: squeue $SQUEUE is not executable: the job ends, nothing submitted"; return 2; }
  q=$(tl_sq -h -u "$ME" -n "am_learn_$RUN_NAME" -t CONFIGURING,RUNNING,COMPLETING -o %i) ||
    { tl_alert "guard: squeue failed ($q): the job ends, nothing submitted"; return 2; }
  others=$(echo "$q" | grep -E '^[0-9]+$' | grep -vx "$JOB" | tr '\n' ' ')
  if [ -n "$others" ]; then tl_alert "guard: another job of am_learn_$RUN_NAME is running ($others): this job ends, nothing submitted"; return 1; fi
  if [ -f "$RUN/alive" ] && ! grep -q ' ended' "$RUN/alive"; then
    aj=$(awk '{print $2}' "$RUN/alive"); a=$(( $(date +%s) - $(stat -c %Y "$RUN/alive") ))
    if [ "$a" -lt 180 ] && [ "$aj" != "$JOB" ] && [[ "$aj" =~ ^[0-9]+$ ]]; then
      q=$(tl_sq -h -j "$aj" -t CONFIGURING,RUNNING,COMPLETING -o %i) || { tl_alert "guard: squeue -j $aj failed ($q): the job ends, nothing submitted"; return 2; }
      if echo "$q" | grep -qx "$aj"; then
        tl_alert "guard: <run>/alive ($a s old) names job $aj, which is still running: this job ends, nothing submitted"; return 1
      fi
    fi
  fi
  return 0
}

tl_submit_next() {   # header 4
  local q n out
  q=$(tl_sq -h -u "$ME" -n "am_learn_$RUN_NAME" -t PENDING -o "%i %E") ||
    { tl_alert "squeue failed ($q): no successor submitted (the chain ends after this job unless one is submitted by hand)"; return 1; }
  n=$(echo "$q" | grep -E '^[0-9]+ ' | grep -c "afterany:$JOB\b")
  if [ "${n:-0}" -gt 0 ]; then tl_log "successor: a pending job of am_learn_$RUN_NAME already depends on afterany:$JOB"; return 0; fi
  if out=$(timeout -k 5 120 bash "$HERE/trillium_submit.sh" "$RUN_NAME" "$POOL_NAME" --dependency="afterany:$JOB" 2>&1); then
    tl_log "successor submitted: $out"; return 0
  fi
  # Trillium refuses sbatch for compute_full_node from a compute job (smoke 2026-11-29): the chain is queued from a
  # login node (trillium_queue.sh); only a missing successor is an ALERT
  if q=$(tl_sq -h -u "$ME" -n "am_learn_$RUN_NAME" -t PENDING -o "%i %E") &&
     [ "$(echo "$q" | grep -E '^[0-9]+ ' | grep -c "afterany:$JOB\b")" -gt 0 ]; then
    tl_log "successor: submitting from the job failed ($(echo "$out" | tail -1)); a pending job already depends on afterany:$JOB"
  else
    tl_alert "chain ends after this job: run trillium_queue.sh on a login node (no pending job depends on afterany:$JOB; submitting from the job: $(echo "$out" | tail -1))"
  fi
}

tl_versions() {   # header 3: package versions, the NCCL library's version, torch's NCCL under the ranks' LD_PRELOAD
  timeout -k 5 300 "$PY" -I - "$TL_NCCL" <<'EOF' 2>&1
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
    v.append(f"NCCL library {n.value} ({sys.argv[1]})")
except Exception as exc:
    v.append(f"NCCL library unreadable: {exc}")
print("; ".join(v))
EOF
  echo "; torch.cuda.nccl.version() under LD_PRELOAD: $(LD_PRELOAD=$TL_NCCL timeout -k 5 300 "$PY" -I -c \
    'import torch; print(torch.cuda.nccl.version())' 2>&1 | tail -1)"
}

tl_step() { "$PY" -I "$HERE/trillium_lib.py" last-step "$RUN/log.jsonl" 2>/dev/null || echo 0; }

tl_rank_groups() {   # <torchrun pid> -> the ranks' own process groups (other than torchrun's)
  local p
  for p in $(ps -o pid= --ppid "$1" 2>/dev/null); do ps -o pgid= -p "$p" 2>/dev/null; done | tr -d ' ' | sort -u | grep -vx "$1" | tr '\n' ' '
}

tl_kill_groups() {   # <signal> <torchrun pid> <rank process groups...>
  local sig=$1 tr=$2 g; shift 2
  kill "-$sig" -- "-$tr" 2>/dev/null
  for g in "$@"; do kill "-$sig" -- "-$g" 2>/dev/null; done
}

tl_kill_all() {   # <torchrun pid>: TERM, then after TL_KILL_GRACE KILL, to torchrun's group and the ranks' groups
  local tr=$1 groups
  groups=$(tl_rank_groups "$tr")
  # shellcheck disable=SC2086
  tl_kill_groups TERM "$tr" $groups
  sleep "$TL_KILL_GRACE"
  # shellcheck disable=SC2086
  tl_kill_groups KILL "$tr" $groups
}

tl_heartbeat() {   # [<log.jsonl lines before torchrun started>] (header 7)
  local s n0=${1:-} v rc gated=0 started=0 slow=0 val=0 tr
  [[ "$n0" =~ ^[0-9]+$ ]] || n0=$(cat "$RUN/log.jsonl" 2>/dev/null | wc -l)
  [ -e "$RUN/args_gate.done" ] && gated=1
  [ -e "$RUN/val500.logged" ] && val=1
  while true; do
    s=$(tl_step)
    echo "job $JOB step $s time $(date -Is)" > "$RUN/alive.tmp" && mv -f "$RUN/alive.tmp" "$RUN/alive"
    if [ $started = 0 ]; then
      if tail -n +"$(( n0 + 1 ))" "$RUN/log.jsonl" 2>/dev/null | grep -qE '"event": "data"|"it_per_s"'; then
        started=1; v=$(( $(date +%s) - T0 ))
        tl_log "startup: $v s from the job start to its first data / training record (+-$TL_HB_PERIOD s)"
        [ "$v" -gt "$TL_SLOW_S" ] && tl_alert "slow startup: $v s to the first data / training record"
      elif [ $slow = 0 ] && [ $(( $(date +%s) - T0 )) -gt "$TL_SLOW_S" ]; then
        slow=1; tl_alert "slow startup: no data / training record $TL_SLOW_S s after the job start"
      fi
    fi
    if [ $val = 0 ]; then
      v=$("$PY" -I "$HERE/trillium_lib.py" val500 "$RUN/log.jsonl" 2>/dev/null)
      if [ -n "$v" ] && [ "$v" != none ]; then
        val=1; echo "$v" > "$RUN/val500.logged"; tl_log "the step-500 validation took $v s"
        awk -v v="$v" -v m="$TL_SLOW_S" 'BEGIN { exit !(v > m) }' && tl_alert "slow validation: the step-500 validation took $v s"
      fi
    fi
    if [ $gated = 0 ]; then
      v=$("$PY" -I "$HERE/trillium_lib.py" args-gate "$RUN/log.jsonl" "$HERE/args_reference.json" 2>&1); rc=$?
      case $rc in
        0) gated=1; echo "OK" > "$RUN/args_gate.done"; tl_log "args gate: the start record matches the rs2 learner's" ;;
        3) ;;                                                     # no start record yet
        4) gated=1
           tl_stop "args gate: the start record differs from the rs2 learner's: $v"
           tr=$(cat "$RUN/logs/torchrun_$JOB.pid" 2>/dev/null)
           if [[ "$tr" =~ ^[0-9]+$ ]]; then tl_alert "args gate: killing torchrun $tr and its ranks"; tl_kill_all "$tr"; fi ;;
        *) tl_alert "args gate crash (exit $rc): $(echo "$v" | tail -3 | tr '\n' ' ')" ;;
      esac
    fi
    sleep "$TL_HB_PERIOD"
  done
}

tl_powers() {   # the GPUs' power draw [W], one number per GPU (nothing when unreadable)
  timeout -k 5 30 nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | grep -E '^[0-9.]+$'
}

tl_watchdog() {   # <torchrun pid = its process group> (header 8)
  local tr=$1 st=$RUN/logs/watchdog_$JOB.json act why out size mt now pw bad=0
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
    if ! out=$("$PY" -I "$HERE/trillium_lib.py" watchdog "$st" "$now" "$size" "$mt" $pw 2>&1); then
      tl_alert "watchdog: the check failed ($(echo "$out" | tail -1))"; continue
    fi
    read -r act why <<< "$out"
    tl_log "watchdog: $act $why"
    [ "$act" = kill ] || continue
    tl_alert "hang: $why; killing torchrun's process group $tr and the ranks' groups (the chain resumes from last.pt)"
    echo 1 > "$RUN/logs/killed_$JOB"
    if [ "$("$PY" -I "$HERE/trillium_lib.py" hang "$RUN/hangs.log" "$now")" = stop ]; then
      tl_stop "3 hangs within 24 h (hangs.log); the chain stops"
    fi
    tl_kill_all "$tr"
    break
  done
}

tl_forward_usr1() {   # header 6: USR1 to the python ranks (children of torchrun), never to torchrun itself
  local p n=0
  for p in $(ps -o pid= --ppid "$TR" 2>/dev/null); do kill -USR1 "$p" 2>/dev/null && n=$(( n + 1 )); done
  tl_log "USR1 (time limit in 15 min) forwarded to $n rank(s) of torchrun $TR"
}

tl_wait() {   # <torchrun pid> -> its exit code (header 6: a trapped signal interrupts wait with a code > 128)
  local rc
  wait "$1"; rc=$?
  while [ $rc -gt 128 ] && kill -0 "$1" 2>/dev/null; do wait "$1"; rc=$?; done
  return $rc
}

tl_finish() {   # <rc> <start step> (header 9): alive stamped "ended", jobs.log, the chain-spin guard
  local rc=$1 s0=$2 s1 killed=false why act out
  s1=$(tl_step)
  echo "job $JOB step $s1 time $(date -Is) ended" > "$RUN/alive.tmp" && mv -f "$RUN/alive.tmp" "$RUN/alive"
  [ -e "$RUN/logs/killed_$JOB" ] && killed=true
  printf '{"job": "%s", "start_step": %s, "end_step": %s, "rc": %s, "killed": %s, "time": "%s"}\n' \
    "$JOB" "$s0" "$s1" "$rc" "$killed" "$(date -Is)" >> "$RUN/jobs.log"
  if ! out=$("$PY" -I "$HERE/trillium_lib.py" chain-after "$RUN/jobs.log" 2>&1); then
    tl_stop "the chain-spin check failed ($out): fail closed"; return
  fi
  read -r act why <<< "$out"
  [ "$act" = stop ] && tl_stop "chain-spin guard: $why (remove STOP after checking the cause)"
}

tl_fail_early() {   # header 9: a failure before torchrun is a job record (non-zero exit, no step progress): the
                    # chain-spin guard writes STOP, so a broken setup does not use up the queued jobs
  tl_finish 1 "$(tl_step)"
  exit 1
}

[ -n "${TL_SOURCE_ONLY:-}" ] && return 0 2>/dev/null

# ------------------------------------------------------------------------------------------------------------ main
[ -n "$RUN_NAME" ] && [ -n "$POOL_NAME" ] && [ -n "$HERE" ] && [ -f "$HERE/trillium_lib.py" ] ||
  { echo "usage: trillium_learner.sh <run name> <pool name> <launcher dir> (submitted by trillium_submit.sh)"; exit 2; }
mkdir -p "$RUN/logs" "$POOL" || exit 1
module load python/3.11.5 >/dev/null 2>&1
# shellcheck disable=SC1091
source "$TL_PROJECT/env/bin/activate" || { tl_alert "cannot activate $TL_PROJECT/env"; tl_fail_early; }
PY=${TL_PY:-python}
chain=$(tl_chain) || { tl_alert "the chain check failed ($chain) (fail closed)"; tl_fail_early; }
read -r act why <<< "$chain"
if [ "$act" = stop ]; then tl_log "the chain ends: $why"; exit 0; fi
tl_guard; g=$?
[ $g = 0 ] || exit 0
tl_freeze || tl_fail_early
tl_check_tdmpc2 || tl_fail_early
[ -f "$TL_NCCL" ] || { tl_alert "refused: $TL_NCCL missing (NCCL 2.27.7; the bundled 2.26.2 hangs under DDP)"; tl_fail_early; }
ref=$("$PY" -I "$HERE/trillium_lib.py" check-ref "$HERE/args_reference.json" 2>&1) ||
  { tl_alert "refused: $HERE/args_reference.json unusable (the args gate's reference, header 7): $(echo "$ref" | tail -2 | tr '\n' ' ')"; tl_fail_early; }
tl_log "versions: $(tl_versions | tr '\n' ' ')"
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
cd "$RUN/code" || { tl_alert "cannot enter $RUN/code"; tl_fail_early; }
S0=$(tl_step)
N0=$(cat "$RUN/log.jsonl" 2>/dev/null | wc -l)                 # the startup time counts this job's records only
tl_log "start at step $S0: $(timeout -k 5 30 nvidia-smi -L 2>/dev/null | tr '\n' ' ')"
LD_PRELOAD=$TL_NCCL NCCL_DEBUG=WARN setsid "${TL_TORCHRUN:-torchrun}" --standalone --nproc_per_node 4 \
  scripts/train/train_wm320.py "${ARGS[@]}" >> "$RUN/logs/train_$JOB.log" 2>&1 &
TR=$!
echo "$TR" > "$RUN/logs/torchrun_$JOB.pid"
tl_heartbeat "$N0" & HB=$!                                    # after the pid file: the args gate can stop torchrun
trap tl_forward_usr1 USR1
tl_watchdog "$TR" & WD=$!
tl_wait "$TR"; rc=$?
kill "$WD" "$HB" 2>/dev/null
tl_log "torchrun ended (exit $rc); $(tail -c 300 "$RUN/log.jsonl" 2>/dev/null | tail -1)"
[ "$rc" = 0 ] || tl_alert "torchrun exit $rc (logs/train_$JOB.log)"
tl_finish "$rc" "$S0"
exit 0
