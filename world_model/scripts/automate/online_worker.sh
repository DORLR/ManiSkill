#!/bin/bash
# One AutoMate online / test worker with restarts (the loop of collect_worker.sh for run_wm320_attempts.py automate
# worker), started by online_job.sh from a frozen code copy:
#   bash <code>/scripts/automate/online_worker.sh <code> <switches.env> <job dir> <index> <count> <MemoryMax> <CPUQuota> <GPU GB>
# <code> is a frozen copy (collect_lib.sh cl_freeze_code: <code>/../code.sha256 holds its hash). Every start goes
# through caps.sh qx_run (start lock, 90 s between GPU starts, our caps, QX_GPU_GB = <GPU GB>) on the GPU QX_WORKER_GPU
# (0 or 1, default 1; caps.sh header "Placement", 2026-11-29): each start is `qx_run --gpu <it>` (CUDA_VISIBLE_DEVICES),
# and for 0 the worker runs with WM_KIT_GPU=0 WM_FORBIDDEN_GPU=1 (wm.sim_automate config.PLACEMENTS: Kit renders on GPU
# 0, GPU 1 is its forbidden GPU). A GPU-0 worker needs the live watcher to run this code's qx_watch.py (the
# placement-aware rules; an older watcher would stop it as a GPU-0 violation and STOP the job):
#   - each start is `qx_run --gpu 0 --watch-hash <its qx_watch.py sha256>` (qx/<unit>.watch: collect_lib.sh
#     cl_watch_ensure refuses to start another watcher while this unit is active) and happens only while the live
#     watcher's code.sha256 equals it (otherwise one ALERT line and a check every 60 s);
#   - while it runs, collect_lib.sh cl_watch_guard checks every 10 s (an empty or unreadable code.sha256 is unknown);
#     after two consecutive mismatching readings, or when watch.alive is missing or older than 300 s at two
#     consecutive checks (the watcher died), it stops this worker's own scope (the worker releases its claim on
#     SIGTERM, exit 5 / 143), WITHOUT the job's STOP: after "watcher code mismatch" the loop ends with an ALERT; after
#     "watcher not alive" an ALERT line and the loop goes back to its pre-start checks (cl_watch_ensure starts a
#     watcher from this tree if none runs, and a start needs a fresh watch.alive), so it heals itself;
#   - the rule while GPU-0 workers are active: restart the watcher only from the code tree whose qx_watch.py matches
#     the qx/<unit>.watch hashes of the active GPU-0 units (cl_watch_ensure refuses any other), and never start a
#     launcher frozen before d8b8c3e (it would start its own, older watcher, which may act first and STOP the job).
# QX_WORKER_GPU=0 is refused on the AutoDL backend (no such placement there).
# Each start runs as scope qingxin-collect-online-<job name>-w<index>-<k>-<time> (kind "collect": the watcher
# qx_watch.py treats it as a collection worker: heartbeat <job>/heartbeat, hang kill of the whole scope, shed under
# memory pressure or GPU-1 overuse). Environment: cl_isaac_env, every inherited WM_* unset and the frozen switches
# sourced (cl_clean_env), then WM_AUTOMATE_ASSETS = job.json assets (the collection's frozen <collection>/inputs/assets,
# checked by prepare; the worker refuses another), PYTHONPATH = only <code>/src, HF / torch caches offline (cl_train_env: the agent's encoder
# weights). Each start has its own log <job>/logs/w<index>_<k>_<unix time>.log and unit file. After an exit
# (run_wm320_automate.py worker; the codes of wm.sim_automate.collect), as collect_worker.sh:
#   99 caps refused        wait 60-120 s, try again (not counted); ALERT after REFUSED_ALERT_S, then every REFUSED_REPEAT_S
#   0 + "WORKER DONE"      loop ends (no grasp left)
#   3 refused              loop ends + ALERT (job.json, the checks, or a start_success stop: <job>/STOP)
#   7 forbidden GPU        a context on this worker's forbidden GPU (GPU 0, or GPU 1 for a GPU-0 worker): <job>/STOP
#                          is written, loop ends + ALERT; the same when qx_watch.py stopped this start for its
#                          forbidden GPU (QX_RUN_DIR/gpu0/<unit>, the marker folder of either GPU)
#   shed by the watcher    (QX_RUN_DIR/shed/<unit>, any exit code) wait SHED_WAIT_S, try again; more than SHED_MAX
#                          within 24 h end the loop + ALERT
#   5 / 130 / 143 stopped  loop ends; ALERT unless <job>/STOP exists
#   6 scene build failed   wait 120 s x n (n consecutive, at most 6), try again (not counted)
#   killed after a hang    (qx_watch.py left heartbeat/<pid>_<start>.hung) with a claim held: wait 30-90 s, try again
#                          (the grasp counts the death); without a claim: counted as a crash
#   anything else (crash, also 8: nvidia-smi unreadable at the GPU check) wait 30-90 s, try again; more than 5
#                          crashes in the last hour end the loop + ALERT
# Before every start: <job>/STOP ends the loop; a changed frozen code tree ends it + ALERT; the watcher must run
# (cl_watch_ensure), otherwise one ALERT line, wait 60 s and check again. Why the loop ended: <job>/logs/w<index>.end.
set -u
CODE=$1; SW=$2; JOB=$3; I=$4; N=$5; MEM=$6; CPU=$7; GPU=$8
WGPU=${QX_WORKER_GPU:-1}
SHED_WAIT_S=600
SHED_MAX=6
REFUSED_ALERT_S=1800
REFUSED_REPEAT_S=7200
source "$CODE/scripts/automate/caps.sh"
source "$CODE/scripts/automate/collect_lib.sh"
LOGS=$JOB/logs
mkdir -p "$LOGS"
NAME=online-$(basename "$(dirname "$JOB")")-$(basename "$JOB")

end_loop() {   # end_loop <reason> <alert 0/1>
  echo "$(date '+%F %T') worker $I loop ended: $1" >> "$LOGS/launcher.log"
  [ "$2" = 1 ] && echo "$(date '+%F %T') worker $I loop ended: $1" >> "$LOGS/ALERT"
  echo "$(date '+%F %T') $1" > "$LOGS/w$I.end"
  exit 0
}

stop_run() {   # <reason>: <job>/STOP for every worker of the job, then end this loop with an ALERT
  echo "$(date '+%F %T') worker $I: $1" >> "$JOB/STOP"
  end_loop "$1; STOP written (every worker of this job stops, no restart)" 1
}

[[ "$WGPU" =~ ^[01]$ ]] || end_loop "QX_WORKER_GPU='$WGPU' must be 0 or 1" 1
[ -n "${QX_AUTODL:-}" ] && [ "$WGPU" = 0 ] && end_loop "QX_WORKER_GPU=0: the GPU-0 placement exists on rs2 only" 1
WANT_WATCH=$(sha256sum < "$CODE/scripts/automate/qx_watch.py" | cut -c1-64)
cl_isaac_env
cl_clean_env "$SW" >> "$LOGS/launcher.log" 2>&1 || end_loop "$SW missing or malformed" 1
if [ "$WGPU" = 0 ]; then export WM_KIT_GPU=0 WM_FORBIDDEN_GPU=1; fi   # placement "gpu0" (config.PLACEMENTS)
ASSETS=$("$CL_PY" -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["assets"])' "$JOB/job.json" 2>> "$LOGS/launcher.log") &&
  [ -d "$ASSETS" ] || end_loop "$JOB/job.json names no existing asset folder (assets)" 1
export WM_AUTOMATE_ASSETS=$ASSETS
cl_train_env "$CODE"
export QX_REGISTRY=$LOGS/workers.jsonl
export OMP_NUM_THREADS=$(( ${CPU%\%} / 100 > 0 ? ${CPU%\%} / 100 : 1 ))
printf '{"time": "%s", "event": "loop start", "index": %s, "job": "%s", "loop_pid": %s, "gpu": %s}\n' \
  "$(date '+%F %T')" "$I" "$JOB" "$$" "$WGPU" >> "$LOGS/workers.jsonl"

crashes=(); sheds=(); nbuild=0; k=0; walert=0; wcode=0; refused_since=0; refused_alert=0
while true; do
  [ -e "$JOB/STOP" ] && end_loop "STOP file" 0
  h=$(cl_code_hash "$CODE") || end_loop "cannot hash the frozen code $CODE" 1
  [ "$h" = "$(cat "$CODE/../code.sha256")" ] || end_loop "the frozen code $CODE changed (sha256 $h)" 1
  if ! cl_watch_ensure "$JOB" "$CODE" >> "$LOGS/launcher.log" 2>&1; then
    if [ $walert -eq 0 ]; then
      echo "$(date '+%F %T') worker $I: the watcher qx_watch.py is not running (or watch.alive is stale); not starting" \
           "until it is" | tee -a "$LOGS/ALERT" >> "$LOGS/launcher.log"
      walert=1
    fi
    sleep 60; continue
  fi
  walert=0
  # the same 300 s as cl_watch_guard; cl_watch_ensure above already required <= 180 s (cl_watch_ok) for any start
  if [ "$WGPU" = 0 ] && { [ "$(cat "$QX_RUN_DIR/watch/code.sha256" 2>/dev/null)" != "$WANT_WATCH" ] ||
                          [ $(( $(date +%s) - $(stat -c %Y "$QX_RUN_DIR/watch.alive" 2>/dev/null || echo 0) )) -gt 300 ]; }; then
    if [ $wcode -eq 0 ]; then
      echo "$(date '+%F %T') worker $I: GPU-0 placement but the live watcher runs another qx_watch.py than $CODE's" \
           "(it would stop a GPU-0 worker) or is not alive (watch.alive missing or older than 300 s); not starting until this one" \
           "runs" | tee -a "$LOGS/ALERT" >> "$LOGS/launcher.log"
      wcode=1
    fi
    sleep 60; continue
  fi
  wcode=0
  kn=$((k + 1))
  log=$LOGS/w${I}_${kn}_$(date +%s).log
  ufile=$LOGS/w${I}_${kn}.unit
  rm -f "$ufile"
  { date; free -g | head -2; env -u CUDA_VISIBLE_DEVICES nvidia-smi --query-gpu=index,uuid,memory.used,memory.total,utilization.gpu --format=csv,noheader; } > "$log"
  mm=$LOGS/w${I}_${kn}.watch_mismatch
  rm -f "$mm"
  wopt=(); [ "$WGPU" = 0 ] && wopt=(--watch-hash "$WANT_WATCH")
  QX_UNIT_FILE=$ufile qx_run --gpu "$WGPU" "${wopt[@]}" collect "$NAME-w${I}-$kn" "$MEM" "$CPU" "$GPU" \
    "$CL_PY" -u "$CODE/scripts/online/run_wm320_attempts.py" automate worker --job "$JOB" --index "$I" --count "$N" >> "$log" 2>&1 &
  qpid=$!
  mpid=""
  if [ "$WGPU" = 0 ]; then                       # header: the live watcher must stay this code's while the start runs
    cl_watch_guard "$qpid" "$ufile" "$WANT_WATCH" "$mm" 10 &
    mpid=$!
  fi
  wait "$qpid"; code=$?
  if [ -n "$mpid" ]; then kill "$mpid" 2>/dev/null; wait "$mpid" 2>/dev/null; fi
  if [ $code -eq 99 ]; then
    why=$(grep -m1 '^refused' "$log" 2>/dev/null | head -c 300)
    rm -f "$log" "$ufile"
    now=$(date +%s)
    [ $refused_since -eq 0 ] && refused_since=$now
    echo "$(date '+%F %T') worker $I: start refused by the caps (${why:-no reason printed}); refused for" \
         "$(( now - refused_since )) s" >> "$LOGS/launcher.log"
    if [ $(( now - refused_since )) -ge $REFUSED_ALERT_S ] &&
       { [ $refused_alert -eq 0 ] || [ $(( now - refused_alert )) -ge $REFUSED_REPEAT_S ]; }; then
      echo "$(date '+%F %T') worker $I: every start refused by the caps for $(( now - refused_since )) s (last:" \
           "${why:-no reason printed}); the loop keeps waiting" >> "$LOGS/ALERT"
      refused_alert=$now
    fi
    sleep $(( 60 + RANDOM % 60 )); continue
  fi
  refused_since=0; refused_alert=0
  k=$kn
  echo "exit $code $(date)" >> "$log"
  unit=$(cat "$ufile" 2>/dev/null)
  read -r _ _ wpid _ wstart _ < <(grep -m1 '^WORKER PID ' "$log"; echo)
  hung=0
  [ -n "${wpid:-}" ] && [ -e "$JOB/heartbeat/${wpid}_${wstart}.hung" ] && hung=1
  gpu0=0; shed=0
  [ -n "$unit" ] && [ -e "$QX_RUN_DIR/gpu0/$unit.scope" ] && gpu0=1
  [ -n "$unit" ] && [ -e "$QX_RUN_DIR/shed/$unit.scope" ] && shed=1
  case $code in
    0) grep -q '^WORKER DONE' "$log" && end_loop "done (WORKER DONE)" 0 ;;
    3) end_loop "refused (exit 3: job.json, the checks or a start_success stop), log $log" 1 ;;
    7) stop_run "forbidden-GPU context (exit 7, GPU $(( 1 - WGPU )) for this worker on GPU $WGPU, unit ${unit:-?}), log $log" ;;
  esac
  [ $gpu0 -eq 1 ] && stop_run "stopped by qx_watch.py for its forbidden GPU $(( 1 - WGPU )) (exit $code, unit $unit: $(head -c 300 "$QX_RUN_DIR/gpu0/$unit.scope")), log $log"
  # N2: a stop by cl_watch_guard ("watcher code mismatch" / "watcher not alive") is a clean SIGTERM stop (exit 5 / 143),
  # checked after exit 7 and the watcher's own forbidden-GPU stop
  case $code in
    5|143)
      if [ -e "$mm" ]; then
        why=$(cut -d' ' -f3- "$mm")
        case "$why" in
          "watcher not alive"*)                     # round 4, A: back to the pre-start checks, the loop heals itself
            echo "$(date '+%F %T') worker $I: $why; this start was stopped by its loop (exit $code), no job STOP;" \
                 "waiting for a live watcher of this code, log $log" | tee -a "$LOGS/ALERT" >> "$LOGS/launcher.log"
            rm -f "$mm"
            continue ;;
          *) end_loop "$why; this start was stopped by its loop (exit $code), no job STOP, log $log" 1 ;;
        esac
      fi ;;
  esac
  if [ $shed -eq 1 ]; then
    why=$(head -c 300 "$QX_RUN_DIR/shed/$unit.scope" 2>/dev/null); rm -f "$QX_RUN_DIR/shed/$unit.scope"
    now=$(date +%s); recent=()
    for t in "${sheds[@]}"; do [ $(( now - t )) -lt 86400 ] && recent+=("$t"); done
    sheds=("${recent[@]}" "$now")
    [ ${#sheds[@]} -gt $SHED_MAX ] && end_loop "shed by qx_watch.py ${#sheds[@]} times within 24 h (last: $why), log $log" 1
    echo "$(date '+%F %T') worker $I: shed by qx_watch.py ($why; ${#sheds[@]} in 24 h), retry in $SHED_WAIT_S s" >> "$LOGS/launcher.log"
    sleep $SHED_WAIT_S; continue
  fi
  case $code in
    5|130|143)
      [ -e "$JOB/STOP" ] && end_loop "stopped (STOP file)" 0
      end_loop "stopped by a signal (exit $code), log $log" 1 ;;
    6) nbuild=$((nbuild + 1)); s=$(( 120 * (nbuild < 6 ? nbuild : 6) ))
       echo "$(date '+%F %T') worker $I: scene build failed ($nbuild in a row), retry in $s s" >> "$LOGS/launcher.log"
       sleep $s; continue ;;
  esac
  [ -e "$JOB/STOP" ] && end_loop "stopped (STOP file; exit $code$([ $hung -eq 1 ] && echo ', killed after a hang')), log $log" 0
  nbuild=0
  what="crash (exit $code"
  if [ $hung -eq 1 ]; then
    hk=$("$CL_PY" -I -c "
import json, sys
try:
    h = json.load(open(sys.argv[1]))
except (OSError, ValueError):
    print('pre unreadable'); sys.exit()
s = str(h.get('stage') or '?')
pre = not h.get('claim') or s.split(' ')[0] in ('start', 'launch', 'agent', 'done')
print('pre' if pre else 'held', s.replace(' ', '_'))" "$JOB/heartbeat/${wpid}_${wstart}.hung" 2>/dev/null)
    read -r hkind hstage <<< "${hk:-pre unreadable}"
    if [ "$hkind" = held ]; then
      echo "$(date '+%F %T') worker $I: killed after a hang with a claim held (pid $wpid, stage $hstage), restarting" >> "$LOGS/launcher.log"
      sleep $(( 30 + RANDOM % 60 )); continue
    fi
    what="hang before a claim (stage $hstage), killed by qx_watch.py (exit $code"
  fi
  now=$(date +%s); recent=()
  for t in "${crashes[@]}"; do [ $(( now - t )) -lt 3600 ] && recent+=("$t"); done
  crashes=("${recent[@]}" "$now")
  [ "$code" = 8 ] && what="GPU check could not read nvidia-smi (exit 8, counted as a crash"
  [ ${#crashes[@]} -gt 5 ] && end_loop "restart rate cap: ${#crashes[@]} crashes within one hour (last: $what), log $log)" 1
  echo "$(date '+%F %T') worker $I: $what, ${#crashes[@]} in the last hour), restarting" >> "$LOGS/launcher.log"
  sleep $(( 30 + RANDOM % 60 ))
done
