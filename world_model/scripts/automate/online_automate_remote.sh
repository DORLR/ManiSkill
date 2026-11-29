#!/bin/bash
# Online rounds on rs2 for the learner on Trillium (2026-11-29: the user moved training to Trillium, 4 x H100, and
# keeps the collection on rs2). The rs2 side of trillium_learner.sh; online_automate.sh's rounds with the learner
# remote:
#   bash online_automate_remote.sh <run name> <pool name> <local pool> <grasps collection> <workers> <torch MiB> \
#        <MemoryMax> <CPUQuota> <GPU GB> <last round> [starts=3]
# <run name> / <pool name>: the Trillium learner's (trillium_submit.sh): run dir $TRI_BASE/runs/<run>, pool
# $TRI_BASE/pools/<pool> (TRI_BASE default /scratch/qingxin/automate, the absolute path the learner was given).
# <local pool>: the rs2 pool the rounds collect into (r<R>/, logs/online.log, STOP, the learner mirror learner/).
# Trillium is reached only through the datamover connection (rsync, stat, cat, mkdir, mv; no job control):
#   TRI_SSH (default "ssh -F /mnt/storage3/qingxin/keys/trillium_ssh_config", a persistent ControlMaster with MFA
#   done), TRI_HOST (default tri-dm).
# 1. Code: this tree is frozen to <local pool>/code (collect_lib.sh cl_freeze_code; a restart keeps it). The learner's
#    code is b313334: the learner reference LEARNER_REF (default /mnt/storage3/qingxin/automate/code/
#    automate-autodl_b313334/world_model) must have the tree hash of the Trillium run's <run>/code.sha256, and the
#    round code may differ from it only in online_automate.sh's ROUND_CODE_ALLOW (round_code_check.py, the same rule
#    as online_automate.sh header 1).
# 2. Learner state (every 5 min while a round waits): <run>/log.jsonl and DONE.json are mirrored to <local
#    pool>/learner/ (rsync); the learner counts as running while <run>/alive is younger than 15 min (a queue gap
#    between chained jobs is normal: the rounds wait; after 6 h without a running learner an ALERT line, then every
#    6 h). DONE.json on Trillium ends the rounds (exit 0).
# 3. Schedule (the user's rule, trillium_lib.py): s_R = 5500 + 5000 (R - 1). Round R starts when the learner reads
#    <pool> (its newest start / resume record has --online <pool>), has logged step >= s_R and, for R > 1, has read
#    round R-1 (a data record lists r<R-1>, as online_automate.sh). Then <run>/last.pt is pulled to
#    <local pool>/r<R>/model.pt (rsync to model.pt.tmp, loaded with torch: its step must be >= s_R, else the round
#    waits for the next save) and r<R>/model.json records its step, sha256 and the time.
# 4. Collection: online_job.sh --mode collect --split train --pool <local pool> --round R --min-step s_R on physical
#    GPU 1 (QX_WORKER_GPU=1, the default placement), <workers> x the given resources, ATT_EXTRA as online_automate.sh.
# 5. Upload (after the round's DONE): r<R>'s manifest.json, DONE, model.json, job.json and traj/ are copied with rsync
#    to <pool>/r<R>.part on Trillium, every manifest entry's file is checked there, and a remote `mv r<R>.part r<R>`
#    publishes the round at once. The learner's online_entries (train_wm320, b313334) reads only folders named r<digits>
#    (r<R>.part is skipped) and uses a folder as a complete round only with DONE and manifest.json; a published r<R>
#    is never half-copied (mv within one file system is atomic). A round already on Trillium (r<R>/DONE and
#    manifest.json) is not uploaded again; an r<R> without them is refused (check by hand).
#    Difference from online_automate.sh: the learner reads a round only once it is complete (on rs2 it also read the
#    finished grasps of the round being collected).
# 6. Then the two selection tests (act_done, wm), the pairing check and the stop rule of online_automate.sh (two
#    rounds without a better "wm" strict success end the rounds); rounds_lib.sh holds those functions.
# Log: <local pool>/logs/online.log. Stop: date > <local pool>/STOP (checked between steps) and <job>/STOP.
set -u
[ $# -ge 10 ] || { echo "usage: bash online_automate_remote.sh <run> <pool> <local pool> <grasps> <workers> <torch MiB> <MemoryMax> <CPUQuota> <GPU GB> <last round> [starts]"; exit 1; }
RUN_NAME=$1; POOL_NAME=$2; P=$(readlink -m "$3"); GR=$(readlink -f "$4")
workers=$5; tmib=$6; MEM=$7; CPU=$8; GPU=$9; r1=${10}; starts=${11:-3}
TRI_BASE=${TRI_BASE:-/scratch/qingxin/automate}
TRI_SSH=${TRI_SSH:-ssh -F /mnt/storage3/qingxin/keys/trillium_ssh_config}
TRI_HOST=${TRI_HOST:-tri-dm}
LEARNER_REF=${LEARNER_REF:-/mnt/storage3/qingxin/automate/code/automate-autodl_b313334/world_model}
POLL_S=${POLL_S:-300}
DOWN_ALERT_S=${DOWN_ALERT_S:-21600}
RRUN=$TRI_BASE/runs/$RUN_NAME
RPOOL=$TRI_BASE/pools/$POOL_NAME
att_extra=(${ATT_EXTRA:-}); act_extra=(${ACT_EXTRA:-})
LIVE=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.." && pwd)
source "$LIVE/scripts/automate/caps.sh"
source "$LIVE/scripts/automate/collect_lib.sh"
source "$LIVE/scripts/automate/rounds_lib.sh"
LIB=$LIVE/scripts/automate/trillium_lib.py
export QX_WORKER_GPU=1                                     # header 4: the default placement

rcmd() { $TRI_SSH "$TRI_HOST" "$@"; }                      # a command on the datamover
rsync_tri() { rsync -a -e "$TRI_SSH" "$@"; }              # rsync with the datamover connection

remote_alive_age() {   # -> seconds since <run>/alive was written, or "none"
  rcmd "f=$RRUN/alive; if [ -f \$f ]; then echo \$(( \$(date +%s) - \$(stat -c %Y \$f) )); else echo none; fi" 2>/dev/null
}

mirror_learner() {   # header 2: log.jsonl (+ DONE.json when present) to $P/learner; 0 on success
  mkdir -p "$P/learner"
  rsync_tri "$TRI_HOST:$RRUN/log.jsonl" "$P/learner/log.jsonl" 2>/dev/null || return 1
  if rcmd "test -f $RRUN/DONE.json" 2>/dev/null; then rsync_tri "$TRI_HOST:$RRUN/DONE.json" "$P/learner/DONE.json"; fi
  return 0
}

model_step() {   # <checkpoint> -> its "step" (torch), or nothing
  "$CL_PY" -c 'import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
print(int(ck["step"]))' "$1" 2>/dev/null
}

pull_model() {   # <R> <round dir> -> 0 when <round dir>/model.pt (step >= s_R) and model.json are in place
  local R=$1 D=$2 tgt st sha
  tgt=$("$CL_PY" -I "$LIB" target "$R")
  rsync_tri "$TRI_HOST:$RRUN/last.pt" "$D/model.pt.tmp" || { olog "round $R: pulling last.pt failed"; return 1; }
  st=$(model_step "$D/model.pt.tmp")
  if [ -z "$st" ] || [ "$st" -lt "$tgt" ]; then
    olog "round $R: the pulled last.pt is at step ${st:-unreadable} < $tgt; waiting for the next save"; rm -f "$D/model.pt.tmp"; return 1
  fi
  sha=$(sha256sum < "$D/model.pt.tmp" | cut -c1-64)
  mv "$D/model.pt.tmp" "$D/model.pt" || return 1
  printf '{"round": %s, "step": %s, "target_step": %s, "sha256": "%s", "source": "%s", "pulled": "%s"}\n' \
    "$R" "$st" "$tgt" "$sha" "$TRI_HOST:$RRUN/last.pt" "$(date '+%F %T')" > "$D/model.json"
  olog "round $R: model.pt = the learner's last.pt at step $st (target $tgt), sha256 $sha"
}

check_learner_code() {   # header 1: the Trillium run's frozen code is b313334 (LEARNER_REF's tree hash)
  local rh lh
  rh=$(rcmd "cat $RRUN/code.sha256" 2>/dev/null) || return 2       # not frozen yet: the learner has not started
  lh=$(cl_code_hash "$LEARNER_REF") || { olog "refused: cannot hash $LEARNER_REF"; exit 1; }
  [ "$rh" = "$lh" ] || { olog "refused: the Trillium learner's code $RRUN/code (sha256 $rh) is not $LEARNER_REF ($lh)"; exit 1; }
  return 0
}

wait_learner_remote() {   # <R> (header 2, 3)
  local R=$1 D=$P/r$1 down_since=0 alerted=0 n=0 age ok step seen run code_ok=""
  while true; do
    [ -e "$P/STOP" ] && { olog "$P/STOP: rounds end before round $R"; exit 0; }
    if ! mirror_learner; then
      [ $(( n % 12 )) = 0 ] && olog "round $R: the learner's log.jsonl could not be read from $TRI_HOST:$RRUN (not started yet?)"
    else
      [ -e "$P/learner/DONE.json" ] && { olog "the learner is finished (DONE.json); rounds end before round $R"; exit 0; }
      if [ -z "$code_ok" ]; then check_learner_code && code_ok=1; fi
    fi
    age=$(remote_alive_age); run=""
    [[ "$age" =~ ^[0-9]+$ ]] && [ "$age" -lt 900 ] && run=1
    if [ -n "$run" ]; then down_since=0; alerted=0
    else
      [ "$down_since" = 0 ] && down_since=$(date +%s)
      if [ $(( $(date +%s) - down_since )) -ge $(( DOWN_ALERT_S * (alerted + 1) )) ]; then
        echo "$(date '+%F %T') round $R: the Trillium learner has not been running for $(( ($(date +%s) - down_since) / 3600 )) h (alive age ${age:-?})" | tee -a "$P/logs/ALERT" >> "$LOG"
        alerted=$(( alerted + 1 ))
      fi
    fi
    read -r ok step seen < <("$CL_PY" -I "$LIB" learner-state "$P/learner/log.jsonl" "$RPOOL" "r$(( R - 1 ))")
    if [ -n "$run" ] && [ -n "$code_ok" ] && "$CL_PY" -I "$LIB" ready "$R" "$ok" "$step" "$seen"; then
      pull_model "$R" "$D" && return 0
    fi
    if [ $(( n % 12 )) = 0 ]; then
      olog "round $R waits for the learner (running: ${run:-no}, alive age ${age:-?} s, reads $RPOOL: $ok, step $step," \
           "target $("$CL_PY" -I "$LIB" target "$R"), round $(( R - 1 )) read at step $seen, code checked: ${code_ok:-no})"
    fi
    n=$(( n + 1 ))
    sleep "$POLL_S"
  done
}

upload_round() {   # <R> (header 5): 0 when <pool>/r<R> on Trillium is complete
  local R=$1 D=$P/r$1 rr=$RPOOL/r$1 miss
  [ -e "$D/DONE" ] && [ -f "$D/manifest.json" ] || { olog "round $R: no DONE / manifest.json, nothing to upload"; return 1; }
  if rcmd "test -e $rr/DONE && test -f $rr/manifest.json"; then return 0; fi
  if rcmd "test -e $rr"; then olog "refused: $TRI_HOST:$rr exists without DONE / manifest.json (check by hand)"; return 1; fi
  rcmd "mkdir -p $RPOOL" || return 1
  rsync_tri --include='/manifest.json' --include='/DONE' --include='/model.json' --include='/job.json' \
    --include='/traj/***' --exclude='*' "$D/" "$TRI_HOST:$rr.part/" || { olog "round $R: upload to $rr.part failed"; return 1; }
  miss=$("$CL_PY" -I -c 'import json, sys
r = sys.argv[2]
for e in json.load(open(sys.argv[1]))["entries"]:
    p = e["path"]
    print(r + ".part/" + p[len(r) + 1:] if p.startswith(r + "/") else "BAD:" + p)' "$D/manifest.json" "r$R" |
    rcmd "cd $RPOOL && while read -r f; do [ -f \"\$f\" ] || echo \"\$f\"; done")
  [ -z "$miss" ] || { olog "round $R: files missing in $rr.part after the upload: $(echo "$miss" | head -5 | tr '\n' ' ')"; return 1; }
  rcmd "test -e $rr.part/DONE && test -f $rr.part/manifest.json && test ! -e $rr && mv $rr.part $rr" ||
    { olog "round $R: publishing $rr.part -> $rr failed"; return 1; }
  olog "round $R uploaded to $TRI_HOST:$rr"
}

[ -n "${TRA_SOURCE_ONLY:-}" ] && return 0 2>/dev/null

# ------------------------------------------------------------------------------------------------------------ main
for v in "$workers" "$tmib" "$GPU" "$r1" "$starts"; do [[ "$v" =~ ^[0-9]+$ ]] || { echo "not a whole number: $v"; exit 1; }; done
[[ "$RUN_NAME" =~ ^[A-Za-z0-9_.-]+$ ]] && [[ "$POOL_NAME" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "refused: run / pool names"; exit 1; }
[ "$r1" -ge 1 ] && [ "$workers" -ge 1 ] || { echo "need at least one round and one worker"; exit 1; }
[ $(( GPU * 1000000000 )) -ge $(( tmib * 1048576 + 1000000000 )) ] ||
  { echo "refused: GPU GB $GPU < torch MiB $tmib + 1 GB (CUDA context), before Kit's own GPU memory"; exit 1; }
[ -f "$GR/plan.json" ] || { echo "refused: $GR has no plan.json"; exit 1; }
SW=$GR/inputs/switches.env
[ -f "$SW" ] || { echo "refused: $SW missing (the collection's frozen switches)"; exit 1; }
[ -d "$LEARNER_REF/src/wm" ] || { echo "refused: the learner reference $LEARNER_REF is not a world_model tree"; exit 1; }
cl_static_budget "$workers" "$MEM" "$CPU" "$GPU" 1 || exit 1
mkdir -p "$P/logs"
LOG=$P/logs/online.log
olog() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
cl_freeze_code "$LIVE" "$P" | tee -a "$LOG"; [ ${PIPESTATUS[0]} -eq 0 ] || exit 1
CODE=$P/code
ROUND_CODE_ALLOW=$(sed -n "/<<'ALLOW'$/,/^ALLOW$/p" "$LIVE/scripts/automate/online_automate.sh" | sed '1d;$d')
ok=$("$CL_PY" -I "$LIVE/scripts/automate/round_code_check.py" "$CODE" "$LEARNER_REF" <<< "$ROUND_CODE_ALLOW" 2>&1); rc=$?
olog "code identity of $CODE against the learner reference $LEARNER_REF: $(echo "$ok" | tr '\n' ';')"
[ $rc -eq 0 ] || { olog "refused: the round code differs from the learner's beyond ROUND_CODE_ALLOW"; exit 1; }
olog "remote rounds: learner $TRI_HOST:$RRUN, pool $TRI_HOST:$RPOOL, local pool $P, workers on GPU 1; round code $CODE (sha256 $(cat "$P/code.sha256"))"
job() {   # <job dir> <prepare args...> (online_automate.sh)
  bash "$CODE/scripts/automate/online_job.sh" "$CODE" "$SW" "$1" "$workers" "$MEM" "$CPU" "$GPU" "${@:2}"
}
best=-1; worse=0
for R in $(seq 1 "$r1"); do
  D=$P/r$R
  [ -e "$P/STOP" ] && { olog "$P/STOP: rounds end before round $R"; exit 0; }
  tgt=$("$CL_PY" -I "$LIB" target "$R")
  if [ ! -e "$D/DONE" ]; then
    mkdir -p "$D"
    [ -e "$D/model.pt" ] || wait_learner_remote "$R"
    olog "round $R collects with $D/model.pt (step $(model_step "$D/model.pt"), target $tgt; $workers workers x $MEM / $CPU / $GPU GB on GPU 1; extra options: ${ATT_EXTRA:-none})"
    job "$D" --grasps "$GR" --ckpt "$D/model.pt" --mode collect --split train --pool "$P" --round "$R" --starts "$starts" \
      --torch-mib "$tmib" --max-retries 0 --min-step "$tgt" "${att_extra[@]}" >> "$LOG" 2>&1
    rc=$?
    stop_on_start_success "$rc" "round $R collection"
    [ -e "$D/DONE" ] || { olog "round $R has no DONE (job exit $rc); rounds stop"; exit 1; }
  fi
  until upload_round "$R"; do
    [ -e "$P/STOP" ] && { olog "$P/STOP: rounds end in round $R (not uploaded)"; exit 0; }
    olog "round $R: upload retried in $POLL_S s"; sleep "$POLL_S"
  done
  for m in act_done wm; do
    O=$D/select_$m
    [ -e "$O/summary.json" ] && continue
    [ -e "$P/STOP" ] && { olog "$P/STOP: rounds end in round $R"; exit 0; }
    if [ "$m" = wm ]; then extra=("${att_extra[@]}"); else mapfile -t extra < <(act_done_options); fi
    job "$O" --grasps "$GR" --ckpt "$D/model.pt" --mode "$m" --split select --out "$O" --starts 4 \
      --torch-mib "$tmib" --max-retries 0 --min-step "$tgt" "${extra[@]}" >> "$LOG" 2>&1
    rc=$?
    stop_on_start_success "$rc" "round $R select test $m"
    [ "$rc" -eq 0 ] || olog "round $R select test $m: job exit $rc"
  done
  if [ -f "$D/select_act_done/job.json" ] && [ -f "$D/select_wm/job.json" ]; then
    why=$(paired "$D/select_act_done/job.json" "$D/select_wm/job.json" 2>&1) ||
      { olog "round $R: ${why:-the select tests are not paired}; rounds stop"; exit 1; }
  fi
  s=$(success_of "$D/select_wm/summary.json")
  olog "round $R done; select success, strict criterion (the stop rule's): with the world model ${s:-unknown}, action head alone (act_done) $(success_of "$D/select_act_done/summary.json"); AutoMate's own (loose) rule: $(success_of "$D/select_wm/summary.json" success) / $(success_of "$D/select_act_done/summary.json" success)"
  [ -n "$s" ] || { olog "round $R: no strict success figure in $D/select_wm/summary.json (missing strict_success); the stop rule skips this round"; continue; }
  if "$CL_PY" -I -c "import sys; sys.exit(0 if float(sys.argv[1]) > float(sys.argv[2]) else 1)" "$s" "$best"; then best=$s; worse=0
  else worse=$(( worse + 1 )); fi
  if [ "$worse" -ge 2 ]; then olog "two rounds without improvement; rounds end after round $R"; break; fi
done
exit 0
