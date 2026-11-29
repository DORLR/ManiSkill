#!/bin/bash
# Online rounds on rs2 for the learner on Trillium (2026-11-29: the user moved training to Trillium, 4 x H100, and
# keeps the collection on rs2). The rs2 side of trillium_learner.sh; online_automate.sh's rounds with the learner
# remote:
#   bash online_automate_remote.sh <run name> <pool name> <local pool> <grasps collection> <workers> <torch MiB> \
#        <MemoryMax> <CPUQuota> <GPU GB> <last round> [starts=3]
# <run name> / <pool name>: the Trillium learner's (trillium_submit.sh): run dir <scratch>/automate/runs/<run>, pool
# <scratch>/automate/pools/<pool>, <scratch> = $SCRATCH on Trillium, read once through the datamover (TRI_BASE
# overrides <scratch>/automate, tests). <local pool>: the rs2 pool the rounds collect into (r<R>/, logs/online.log,
# logs/remote.err, STOP, the learner mirror learner/<run>/). One instance per local pool (flock <local pool>/.lock).
# Trillium is reached only through the datamover (rsync, stat, cat, ls, mkdir, cp, mv, test; no job control; these
# were checked on tri-dm 2026-11-29). TRI_SSH (default: ssh -F /mnt/storage3/qingxin/keys/trillium_ssh_config with
# BatchMode=yes, ControlMaster=no, ConnectTimeout=30, ServerAliveInterval=15, ServerAliveCountMax=4: the persistent
# master of the config's ControlPath is reused, a dead master fails at once and never prompts for MFA), TRI_HOST
# (default tri-dm). Every remote call runs under `timeout` (TRI_CMD_TIMEOUT 120 s; TRI_XFER_TIMEOUT 3600 s for rsync,
# which also has --timeout=300 and --partial-dir=.rsync-partial); its stderr goes to logs/remote.err; TRI_FAIL_ALERT
# (6) consecutive transport failures (exit 124 / 255 / rsync 12, 30, 35) give the ALERT "datamover unreachable".
# 1. Code: this tree is frozen to <local pool>/code (collect_lib.sh cl_freeze_code; a restart keeps it). Before any
#    round: the round code may differ from the learner reference LEARNER_REF (default rs2's b313334 copy) only in
#    online_automate.sh's ROUND_CODE_ALLOW (round_code_check.py); the Trillium run's <run>/code.sha256 must be
#    LEARNER_REF's tree hash (waits until the learner has frozen it); the args of the Trillium learner's first start
#    record may differ from the rs2 learner's (RS2_LEARNER_LOG, its start record) only in data, out, online,
#    wm_batch, bc_batch, accum, device, resume (trillium_lib.py args-gate; another difference refuses, ALERT).
# 2. Learner state (every POLL_S, 300 s, while a round waits): <run>/log.jsonl (and DONE.json, removed here when it is
#    gone there) mirrored to <local pool>/learner/<run>/; DONE.json ends the rounds. A start record whose --online is
#    not <pool> is an ALERT (with its value). The learner counts as running while <run>/alive is younger than 15 min;
#    6 h without a running learner is an ALERT (then every 6 h), but nothing waits for it: a round starts as soon as a
#    checkpoint passes the gate (item 3; a queue gap between chained jobs must not idle rs2).
# 3. Round model gate (the user's rule U1, trillium_lib.py): need_R = max(s_R, read_{R-1} + 1000), s_R = 5500 +
#    5000 (R-1), read_{R-1} = the learner step of the first data record listing r<R-1>; R = 1: need 5500 and the
#    learner started with --online <pool>. Candidates: last.pt once the log reached need_R, then the kept
#    step<N>.pt with N >= need_R; each is pulled to r<R>/model.pt.tmp (kept between polls: rsync sends only the
#    difference), its own step read with torch.load(mmap=True), and accepted only when step >= need_R: then
#    model.pt and model.json ({round, step, need, read_prev, source, sha256, pulled}). The collection and the tests
#    run with --min-step need_R (prepare refuses a model below it).
# 4. Collection: online_job.sh --mode collect --split train on physical GPU 1 (QX_WORKER_GPU must be unset or 1),
#    <workers> x the given resources (U3: 5 x 11G / 400% / 5 GB for round 1), ATT_EXTRA as online_automate.sh.
# 5. Streaming upload (U2, as on ManiSkill the learner sees a round while it is collected): every STREAM_S (120 s)
#    during the collection, and once more after it, the round's finished grasps (trillium_lib.py finished: the result
#    files train_wm320._finished_grasps of b313334 reads, results/*/*.json without "error") go up in this order:
#    (a) their trajectory files (rsync --files-from), (b) a remote check that every one exists, which must answer the
#    sentinel "OK" (fail closed), (c) only then the result JSONs. When the round is DONE: the same pass, a check of
#    every manifest entry ("OK"), then manifest.json, then DONE; finally the remote manifest's sha256 must equal the
#    local one. Every remote file is written by rsync to a temporary name in its own folder and renamed into place
#    (a partial transfer stays in .rsync-partial/; neither name matches results/*/*.json or a trajectory path), so the
#    learner's online_entries (b313334: a round folder r<digits> without DONE + manifest is read through
#    results/*/*.json, each entry only if its file exists) never reads a grasp whose trajectory files are missing, and
#    reads the round as complete only with DONE and manifest.json, both written after all its files. A remote r<R>
#    whose DONE + manifest.json exist with another manifest sha256 is refused (ALERT). Upload failures are ALERT lines.
# 6. Kept checkpoints: every poll copies new <run>/step<N>.pt to <project>/automate/runs/<run>/ on Trillium ($PROJECT
#    read once through the datamover; compute nodes cannot write $PROJECT, the datamover can), cp to a temp name + mv.
# 7. Then the two selection tests (act_done, wm), the pairing check and the stop rule: the block below is a verbatim
#    copy of online_automate.sh's (tested), with min_step = need_R.
# Log: <local pool>/logs/online.log (+ remote.err, ALERT). Stop: date > <local pool>/STOP (checked between steps).
set -u
[ $# -ge 10 ] || { echo "usage: bash online_automate_remote.sh <run> <pool> <local pool> <grasps> <workers> <torch MiB> <MemoryMax> <CPUQuota> <GPU GB> <last round> [starts]"; exit 1; }
RUN_NAME=$1; POOL_NAME=$2; P=$(readlink -m "$3"); GR=$(readlink -f "$4")
workers=$5; tmib=$6; MEM=$7; CPU=$8; GPU=$9; r1=${10}; starts=${11:-3}
TRI_SSH=${TRI_SSH:-ssh -F /mnt/storage3/qingxin/keys/trillium_ssh_config -o BatchMode=yes -o ControlMaster=no -o ConnectTimeout=30 -o ServerAliveInterval=15 -o ServerAliveCountMax=4}
TRI_HOST=${TRI_HOST:-tri-dm}
TRI_CMD_TIMEOUT=${TRI_CMD_TIMEOUT:-120}
TRI_XFER_TIMEOUT=${TRI_XFER_TIMEOUT:-3600}
TRI_FAIL_ALERT=${TRI_FAIL_ALERT:-6}
LEARNER_REF=${LEARNER_REF:-/mnt/storage3/qingxin/automate/code/automate-autodl_b313334/world_model}
RS2_LEARNER_LOG=${RS2_LEARNER_LOG:-/mnt/storage3/qingxin/automate/train/wm320_segformer_b1_s0_rs2_b313334_online/log.jsonl}
POLL_S=${POLL_S:-300}
STREAM_S=${STREAM_S:-120}
DOWN_ALERT_S=${DOWN_ALERT_S:-21600}
att_extra=(${ATT_EXTRA:-}); act_extra=(${ACT_EXTRA:-})
LIVE=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.." && pwd)
source "$LIVE/scripts/automate/caps.sh"
source "$LIVE/scripts/automate/collect_lib.sh"
source "$LIVE/scripts/automate/rounds_lib.sh"
LIB=$LIVE/scripts/automate/trillium_lib.py
MIR=$P/learner/$RUN_NAME
RERR=$P/logs/remote.err
remote_paths() {   # RRUN / RPOOL / PRUN from TRI_BASE and TRI_PROJ (set once)
  RRUN=$TRI_BASE/runs/$RUN_NAME; RPOOL=$TRI_BASE/pools/$POOL_NAME; PRUN=${TRI_PROJ:-}/automate/runs/$RUN_NAME
}
TRI_BASE=${TRI_BASE:-}; TRI_PROJ=${TRI_PROJ:-}
remote_paths

ralert() { echo "[$(date '+%F %T')] $*" | tee -a "$P/logs/ALERT" >> "$P/logs/online.log"; }

tri_note() {   # <exit code> <what>: counts consecutive transport failures in logs/remote.fails (subshell-safe)
  local rc=$1 what=$2 n
  case $rc in
    124|255|12|30|35)
      n=$(( $(cat "$P/logs/remote.fails" 2>/dev/null || echo 0) + 1 )); echo $n > "$P/logs/remote.fails"
      if [ $(( n % TRI_FAIL_ALERT )) = 0 ]; then
        ralert "datamover unreachable: $n consecutive failures ($what, exit $rc; last error: $(tail -1 "$RERR" 2>/dev/null | cut -c1-300))"
      fi ;;
    *) echo 0 > "$P/logs/remote.fails" ;;
  esac
}

rcall() {   # <timeout s> <what> <command...>: stderr to remote.err, transport failures counted; returns the exit code
  local t=$1 what=$2 rc e=$RERR.$BASHPID; shift 2
  timeout "$t" "$@" 2> "$e"; rc=$?
  [ -s "$e" ] && sed "s/^/$(date '+%F %T') $what (exit $rc): /" "$e" >> "$RERR"
  rm -f "$e"
  tri_note $rc "$what"
  return $rc
}
rcmd() { rcall "$TRI_CMD_TIMEOUT" "ssh" $TRI_SSH "$TRI_HOST" "$@"; }
rsync_tri() { rcall "$TRI_XFER_TIMEOUT" "rsync" rsync -a --timeout=300 --partial-dir=.rsync-partial -e "$TRI_SSH" "$@"; }

resolve_remote() {   # $SCRATCH / $PROJECT on Trillium, once (header)
  local s p
  if [ -z "$TRI_BASE" ]; then
    s=$(rcmd 'printf %s "$SCRATCH"') && [[ "$s" == /* ]] || return 1
    TRI_BASE=$s/automate
  fi
  if [ -z "$TRI_PROJ" ]; then
    p=$(rcmd 'printf %s "$PROJECT"') && [[ "$p" == /* ]] || return 1
    TRI_PROJ=$p
  fi
  remote_paths
}

remote_alive_age() {   # -> seconds since <run>/alive was written, or "none"
  rcmd "f=$RRUN/alive; if [ -f \$f ]; then echo \$(( \$(date +%s) - \$(stat -c %Y \$f) )); else echo none; fi"
}

mirror_learner() {   # header 2: 0 when the mirror is current (DONE.json present there iff on Trillium)
  local r
  mkdir -p "$MIR"
  rsync_tri "$TRI_HOST:$RRUN/log.jsonl" "$MIR/log.jsonl" || return 1
  rcmd "test -f $RRUN/DONE.json"; r=$?
  case $r in
    0) rsync_tri "$TRI_HOST:$RRUN/DONE.json" "$MIR/DONE.json" || return 1 ;;
    1) rm -f "$MIR/DONE.json" ;;
    *) return 1 ;;
  esac
}

model_step() {   # <checkpoint> -> its "step" (torch.load with mmap: the file is not read into memory), or nothing
  "$CL_PY" -c 'import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False, mmap=True)
print(int(ck["step"]))' "$1" 2>/dev/null
}

archive_checkpoints() {   # header 6
  [ -n "$TRI_PROJ" ] || return 0
  local out
  out=$(rcmd "mkdir -p $PRUN && for f in $RRUN/step*.pt; do [ -f \"\$f\" ] || continue; b=\$(basename \"\$f\"); \
[ -e $PRUN/\$b ] || { cp \"\$f\" $PRUN/.\$b.tmp && mv $PRUN/.\$b.tmp $PRUN/\$b && echo \$b; }; done") ||
    { olog "archiving the kept checkpoints to $PRUN failed (exit $?; remote.err)"; return 1; }
  [ -z "$out" ] || olog "archived to $TRI_HOST:$PRUN: $(echo "$out" | tr '\n' ' ')"
}

kept_steps() {   # the N of <run>/step<N>.pt
  rcmd "ls $RRUN" 2>/dev/null | sed -n 's/^step\([0-9][0-9]*\)\.pt$/\1/p' | tr '\n' ' '
}

online_mismatch() {   # header 2: the newest start / resume record's --online when it is not <pool>, else nothing
  "$CL_PY" -I -c 'import json, posixpath, sys
seen, on = False, None
for ln in open(sys.argv[1], errors="ignore"):
    try:
        r = json.loads(ln)
    except ValueError:
        continue
    if isinstance(r, dict) and r.get("event") in ("start", "resume"):
        seen, on = True, (r.get("args") or {}).get("online")
if seen and (not on or posixpath.normpath(on) != posixpath.normpath(sys.argv[2])):
    print(on if on else "<none>")' "$MIR/log.jsonl" "$RPOOL" 2>/dev/null
}

try_pull() {   # <R> <need> <checkpoint name> <read_prev> -> 0 when r<R>/model.pt (step >= need) is in place
  local R=$1 need=$2 c=$3 seen=$4 D=$P/r$1 st sha
  rsync_tri "$TRI_HOST:$RRUN/$c" "$D/model.pt.tmp" || { olog "round $R: pulling $c failed (remote.err)"; return 1; }
  st=$(model_step "$D/model.pt.tmp")
  if [ -z "$st" ] || [ "$st" -lt "$need" ]; then
    olog "round $R: $c is at step ${st:-unreadable} < need $need; kept as model.pt.tmp, waiting"; return 1
  fi
  sha=$(sha256sum < "$D/model.pt.tmp" | cut -c1-64)
  mv "$D/model.pt.tmp" "$D/model.pt" || return 1
  printf '{"round": %s, "step": %s, "need": %s, "read_prev": %s, "source": "%s", "sha256": "%s", "pulled": "%s"}\n' \
    "$R" "$st" "$need" "$seen" "$TRI_HOST:$RRUN/$c" "$sha" "$(date '+%F %T')" > "$D/model.json"
  olog "round $R: model.pt = the learner's $c at step $st (need $need), sha256 $sha"
}

wait_round() {   # <R> (header 2, 3)
  local R=$1 down_since=0 alerted=0 n=0 age ok step seen need c mm said_mm=""
  while true; do
    [ -e "$P/STOP" ] && { olog "$P/STOP: rounds end before round $R"; exit 0; }
    archive_checkpoints
    if mirror_learner; then
      [ -e "$MIR/DONE.json" ] && { olog "the learner is finished (DONE.json); rounds end before round $R"; exit 0; }
      mm=$(online_mismatch)
      if [ -n "$mm" ] && [ -z "$said_mm" ]; then
        ralert "the learner $RRUN reads --online $mm, not this pool $RPOOL: no round starts"; said_mm=1
      fi
      read -r ok step seen < <("$CL_PY" -I "$LIB" learner-state "$MIR/log.jsonl" "$RPOOL" "r$(( R - 1 ))")
      need=$("$CL_PY" -I "$LIB" need "$R" "$ok" "$seen")
      if [ "$need" != none ]; then
        for c in $("$CL_PY" -I "$LIB" pick "$need" "$step" $(kept_steps)); do
          try_pull "$R" "$need" "$c" "$seen" && return 0
        done
      fi
    fi
    age=$(remote_alive_age 2>/dev/null)
    if [[ "$age" =~ ^[0-9]+$ ]] && [ "$age" -lt 900 ]; then down_since=0; alerted=0
    else
      [ "$down_since" = 0 ] && down_since=$(date +%s)
      if [ $(( $(date +%s) - down_since )) -ge $(( DOWN_ALERT_S * (alerted + 1) )) ]; then
        ralert "round $R: the Trillium learner has not been running for $(( ($(date +%s) - down_since) / 3600 )) h (alive age ${age:-?})"
        alerted=$(( alerted + 1 ))
      fi
    fi
    if [ $(( n % 12 )) = 0 ]; then
      olog "round $R waits (learner alive age ${age:-?} s, reads $RPOOL: ${ok:-?}, step ${step:-?}, need ${need:-?}," \
           "round $(( R - 1 )) read at step ${seen:-?})"
    fi
    n=$(( n + 1 ))
    sleep "$POLL_S"
  done
}

verify_remote() {   # <list file of pool-relative paths> -> 0 only when the remote side answers exactly "OK" (fail closed)
  local out
  out=$(rcmd "cd $RPOOL && m=0; while read -r f; do [ -f \"\$f\" ] || { echo \"MISSING \$f\"; m=1; }; done; [ \$m = 0 ] && echo OK" < "$1") || return 1
  [ "$out" = OK ] || { olog "remote check of $(wc -l < "$1") files: $(echo "$out" | head -3 | tr '\n' ' ')"; return 1; }
}

upload_traj() {   # <R> (header 5 a, b): the finished grasps' trajectory files, then the remote check
  local R=$1 L=$P/logs/upload_r$1
  ( set -o pipefail; "$CL_PY" -I "$LIB" finished "$P" "r$R" > "$L.list" ) || { olog "round $R: listing finished grasps failed"; return 1; }
  sed -n 's/^traj //p' "$L.list" > "$L.traj"; sed -n 's/^json //p' "$L.list" > "$L.json"
  [ -s "$L.json" ] || return 0
  rcmd "mkdir -p $RPOOL" || return 1
  if [ -s "$L.traj" ]; then
    rsync_tri --files-from="$L.traj" "$P/" "$TRI_HOST:$RPOOL/" || { olog "round $R: trajectory upload failed (remote.err)"; return 1; }
    verify_remote "$L.traj" || { olog "round $R: trajectory files missing on Trillium after the upload"; return 1; }
  fi
}

upload_results() {   # <R> (header 5 c): the result JSONs, only after upload_traj passed
  local L=$P/logs/upload_r$1
  [ -s "$L.json" ] || return 0
  rsync_tri --files-from="$L.json" "$P/" "$TRI_HOST:$RPOOL/" || { olog "round $1: result upload failed (remote.err)"; return 1; }
}

upload_pass() { upload_traj "$1" && upload_results "$1"; }

publish_round() {   # <R> (header 5): 0 when <pool>/r<R> on Trillium is complete and equals the local round
  local R=$1 D=$P/r$1 rr=$RPOOL/r$1 L=$P/logs/upload_r$1 lsha rs st
  [ -e "$D/DONE" ] && [ -f "$D/manifest.json" ] || { olog "round $R: no DONE / manifest.json, nothing to publish"; return 1; }
  lsha=$(sha256sum < "$D/manifest.json" | cut -c1-64)
  rcmd "test -e $rr/DONE && test -f $rr/manifest.json"; st=$?
  if [ $st = 0 ]; then
    rs=$(rcmd "sha256sum < $rr/manifest.json" | cut -c1-64) || return 1
    [ "$rs" = "$lsha" ] && return 0
    ralert "refused: $TRI_HOST:$rr has DONE and a manifest.json of another round (sha256 $rs, local $lsha): check by hand"; return 2
  elif [ $st != 1 ]; then return 1; fi
  upload_pass "$R" || return 1
  "$CL_PY" -I -c 'import json, sys
for e in json.load(open(sys.argv[1]))["entries"]:
    print(e["path"])' "$D/manifest.json" > "$L.manifest" || return 1
  if [ -s "$L.manifest" ]; then verify_remote "$L.manifest" || { olog "round $R: manifest entries missing on Trillium"; return 1; }; fi
  rsync_tri "$D/manifest.json" "$TRI_HOST:$rr/manifest.json" || return 1
  rsync_tri "$D/DONE" "$TRI_HOST:$rr/DONE" || return 1
  rs=$(rcmd "sha256sum < $rr/manifest.json" | cut -c1-64) || return 1
  [ "$rs" = "$lsha" ] || { ralert "round $R: the manifest.json on Trillium (sha256 $rs) is not the local one ($lsha)"; return 2; }
  olog "round $R published on $TRI_HOST:$rr (manifest sha256 $lsha)"
}

stream_round() {   # <R> (header 5): upload passes while the round is collected
  local R=$1 fails=0
  while [ ! -e "$P/r$R/DONE" ]; do
    if upload_pass "$R"; then fails=0; else
      fails=$(( fails + 1 ))
      [ $(( fails % 3 )) = 0 ] && ralert "round $R: $fails streaming uploads in a row failed (logs/online.log, remote.err)"
    fi
    sleep "$STREAM_S"
  done
}

[ -n "${TRA_SOURCE_ONLY:-}" ] && return 0 2>/dev/null

# ------------------------------------------------------------------------------------------------------------ main
for v in "$workers" "$tmib" "$GPU" "$r1" "$starts"; do [[ "$v" =~ ^[0-9]+$ ]] || { echo "not a whole number: $v"; exit 1; }; done
[[ "$RUN_NAME" =~ ^[A-Za-z0-9_.-]+$ ]] && [[ "$POOL_NAME" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "refused: run / pool names"; exit 1; }
[ "$r1" -ge 1 ] && [ "$workers" -ge 1 ] || { echo "need at least one round and one worker"; exit 1; }
[ -z "${QX_WORKER_GPU:-}" ] || [ "$QX_WORKER_GPU" = 1 ] ||
  { echo "refused: QX_WORKER_GPU=$QX_WORKER_GPU: the remote rounds collect on GPU 1 only"; exit 1; }
export QX_WORKER_GPU=1
[ $(( GPU * 1000000000 )) -ge $(( tmib * 1048576 + 1000000000 )) ] ||
  { echo "refused: GPU GB $GPU < torch MiB $tmib + 1 GB (CUDA context), before Kit's own GPU memory"; exit 1; }
[ -f "$GR/plan.json" ] || { echo "refused: $GR has no plan.json"; exit 1; }
SW=$GR/inputs/switches.env
[ -f "$SW" ] || { echo "refused: $SW missing (the collection's frozen switches)"; exit 1; }
[ -d "$LEARNER_REF/src/wm" ] || { echo "refused: the learner reference $LEARNER_REF is not a world_model tree"; exit 1; }
[ -f "$RS2_LEARNER_LOG" ] || { echo "refused: the rs2 learner's log $RS2_LEARNER_LOG is missing (args gate)"; exit 1; }
cl_static_budget "$workers" "$MEM" "$CPU" "$GPU" 1 || exit 1
mkdir -p "$P/logs"
exec {LK}>>"$P/.lock"
flock -n "$LK" || { echo "refused: another online_automate_remote.sh runs on $P ($P/.lock)"; exit 1; }
LOG=$P/logs/online.log
olog() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
cl_freeze_code "$LIVE" "$P" | tee -a "$LOG"; [ ${PIPESTATUS[0]} -eq 0 ] || exit 1
CODE=$P/code
ROUND_CODE_ALLOW=$(sed -n "/<<'ALLOW'$/,/^ALLOW$/p" "$LIVE/scripts/automate/online_automate.sh" | sed '1d;$d')
ok=$("$CL_PY" -I "$LIVE/scripts/automate/round_code_check.py" "$CODE" "$LEARNER_REF" <<< "$ROUND_CODE_ALLOW" 2>&1); rc=$?
olog "code identity of $CODE against the learner reference $LEARNER_REF: $(echo "$ok" | tr '\n' ';')"
[ $rc -eq 0 ] || { olog "refused: the round code differs from the learner's beyond ROUND_CODE_ALLOW"; exit 1; }
until resolve_remote; do olog "Trillium's \$SCRATCH / \$PROJECT unreadable through $TRI_HOST (remote.err); retry in $POLL_S s"; sleep "$POLL_S"; done
olog "remote rounds: learner $TRI_HOST:$RRUN, pool $TRI_HOST:$RPOOL, kept checkpoints archived to $PRUN, local pool $P, workers on GPU 1; round code $CODE (sha256 $(cat "$P/code.sha256"))"
lh=$(cl_code_hash "$LEARNER_REF") || { olog "refused: cannot hash $LEARNER_REF"; exit 1; }
until rh=$(rcmd "cat $RRUN/code.sha256" 2>/dev/null) && [ -n "$rh" ]; do
  [ -e "$P/STOP" ] && { olog "$P/STOP: rounds end before the start"; exit 0; }
  olog "waiting for the Trillium learner to freeze its code ($RRUN/code.sha256)"; sleep "$POLL_S"
done
[ "$rh" = "$lh" ] || { ralert "refused: the Trillium learner's code $RRUN/code (sha256 $rh) is not $LEARNER_REF ($lh)"; exit 1; }
"$CL_PY" -I "$LIB" start-args "$RS2_LEARNER_LOG" > "$P/logs/rs2_learner_args.json" || { olog "refused: no start record in $RS2_LEARNER_LOG"; exit 1; }
while true; do
  [ -e "$P/STOP" ] && { olog "$P/STOP: rounds end before the start"; exit 0; }
  if mirror_learner; then
    g=$("$CL_PY" -I "$LIB" args-gate "$MIR/log.jsonl" "$P/logs/rs2_learner_args.json"); rc=$?
    [ $rc = 0 ] && { olog "args gate: the Trillium learner's start record matches the rs2 learner's"; break; }
    [ $rc = 1 ] && { ralert "refused: args gate: the Trillium learner's start record differs from the rs2 learner's: $g"; exit 1; }
  fi
  olog "waiting for the Trillium learner's first start record (args gate)"; sleep "$POLL_S"
done
job() {   # <job dir> <prepare args...> (online_automate.sh)
  bash "$CODE/scripts/automate/online_job.sh" "$CODE" "$SW" "$1" "$workers" "$MEM" "$CPU" "$GPU" "${@:2}"
}
best=-1; worse=0
for R in $(seq 1 "$r1"); do
  D=$P/r$R
  [ -e "$P/STOP" ] && { olog "$P/STOP: rounds end before round $R"; exit 0; }
  if [ ! -e "$D/DONE" ]; then
    mkdir -p "$D"
    [ -e "$D/model.pt" ] || wait_round "$R"
    min_step=$("$CL_PY" -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["need"])' "$D/model.json") ||
      { olog "round $R: $D/model.json unreadable"; exit 1; }
    olog "round $R collects with $D/model.pt (model.json: $(cat "$D/model.json")); $workers workers x $MEM / $CPU / $GPU GB on GPU 1; extra options: ${ATT_EXTRA:-none}"
    stream_round "$R" & SPID=$!
    job "$D" --grasps "$GR" --ckpt "$D/model.pt" --mode collect --split train --pool "$P" --round "$R" --starts "$starts" \
      --torch-mib "$tmib" --max-retries 0 --min-step "$min_step" "${att_extra[@]}" >> "$LOG" 2>&1
    rc=$?
    kill "$SPID" 2>/dev/null; wait "$SPID" 2>/dev/null
    stop_on_start_success "$rc" "round $R collection"
    [ -e "$D/DONE" ] || { olog "round $R has no DONE (job exit $rc); rounds stop"; exit 1; }
  fi
  min_step=$("$CL_PY" -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["need"])' "$D/model.json") ||
    { olog "round $R: $D/model.json unreadable"; exit 1; }
  n=0
  until publish_round "$R"; do
    [ $? = 2 ] && exit 1
    n=$(( n + 1 )); [ $(( n % 3 )) = 0 ] && ralert "round $R: publishing on Trillium failed $n times (logs/online.log, remote.err)"
    [ -e "$P/STOP" ] && { olog "$P/STOP: rounds end in round $R (not published)"; exit 0; }
    sleep "$POLL_S"
  done
  # ---- the selection tests and the stop rule: verbatim online_automate.sh (test_trillium_remote.py checks it) ----
  for m in act_done wm; do
    O=$D/select_$m
    [ -e "$O/summary.json" ] && continue
    [ -e "$P/STOP" ] && { olog "$P/STOP: rounds end in round $R"; exit 0; }
    if [ "$m" = wm ]; then extra=("${att_extra[@]}"); else mapfile -t extra < <(act_done_options); fi
    job "$O" --grasps "$GR" --ckpt "$D/model.pt" --mode "$m" --split select --out "$O" --starts 4 \
      --torch-mib "$tmib" --max-retries 0 --min-step "$min_step" "${extra[@]}" >> "$LOG" 2>&1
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
