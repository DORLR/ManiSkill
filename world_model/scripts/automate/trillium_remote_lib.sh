#!/bin/bash
# The rs2 side's link to Trillium (sourced by online_automate_remote.sh and trillium_archive.sh, 2026-11-29): the
# datamover calls, their failure count and ALERT, $SCRATCH / $PROJECT, the Trillium ALERT / STOP mirror and the
# checkpoint archive. The caller sets P (local pool), RUN_NAME, POOL_NAME, LOG (its own log), RERR (its stderr file of
# remote calls) and RFAILS (its consecutive-failure counter), and defines olog.
# Trillium is reached only through the datamover. Commands run there, each verified read-only on tri-dm through rs2
# on 2026-11-29: printf, echo, test, cat, ls, stat, date, sha256sum, basename, cd, mkdir -p, cp, mv, rsync, for and
# while loops, $(( )) arithmetic, variable expansion ($SCRATCH, $PROJECT). TRI_SSH (default: ssh -F
# /mnt/storage3/qingxin/keys/trillium_ssh_config with BatchMode=yes, ControlMaster=no, ConnectTimeout=30,
# ServerAliveInterval=15, ServerAliveCountMax=4: the persistent master of the config's ControlPath is reused, a dead
# master fails at once and never prompts for MFA), TRI_HOST (default tri-dm). Every remote call runs under
# `timeout -k 5` (TRI_CMD_TIMEOUT 120 s; TRI_XFER_TIMEOUT 3600 s for transfers: rsync, which also has --timeout=300
# and --partial-dir=.rsync-partial, and the archive copy on the datamover) with stdin from /dev/null (only the remote
# file check reads a list from stdin); its stderr goes to RERR; TRI_FAIL_ALERT (>= 1, default 6) consecutive failures
# (transport: exit 124 / 137 / 255 / rsync 12, 30, 35; and empty or malformed answers, each counted once) give the
# ALERT "datamover unreachable". Every captured remote answer is checked before use (never parsed through a pipe).
TRI_SSH=${TRI_SSH:-ssh -F /mnt/storage3/qingxin/keys/trillium_ssh_config -o BatchMode=yes -o ControlMaster=no -o ConnectTimeout=30 -o ServerAliveInterval=15 -o ServerAliveCountMax=4}
TRI_HOST=${TRI_HOST:-tri-dm}
TRI_CMD_TIMEOUT=${TRI_CMD_TIMEOUT:-120}
TRI_XFER_TIMEOUT=${TRI_XFER_TIMEOUT:-3600}
TRI_FAIL_ALERT=${TRI_FAIL_ALERT:-6}
[[ "$TRI_FAIL_ALERT" =~ ^[1-9][0-9]*$ ]] || TRI_FAIL_ALERT=6
TRI_LEARNER_PROJECT=${TRI_LEARNER_PROJECT:-/project/rrg-cglee/qingxin/automate}
TRI_BASE=${TRI_BASE:-}; TRI_PROJ=${TRI_PROJ:-}
MIR=$P/learner/$RUN_NAME

remote_paths() {   # RRUN / RPOOL / PRUN from TRI_BASE and TRI_PROJ (set once)
  RRUN=$TRI_BASE/runs/$RUN_NAME; RPOOL=$TRI_BASE/pools/$POOL_NAME; PRUN=${TRI_PROJ:-}/automate/runs/$RUN_NAME
}
remote_paths

ralert() { echo "[$(date '+%F %T')] $*" | tee -a "$P/logs/ALERT" >> "$LOG"; }

tri_fail() {   # <what> <detail>: one more consecutive failure (RFAILS, written atomically); ALERT every TRI_FAIL_ALERT
  local n
  n=$(( $(cat "$RFAILS" 2>/dev/null || echo 0) + 1 ))
  echo "$n" > "$RFAILS.tmp.$BASHPID" && mv -f "$RFAILS.tmp.$BASHPID" "$RFAILS"
  [ $(( n % TRI_FAIL_ALERT )) = 0 ] &&
    ralert "datamover unreachable: $n consecutive failures ($1: $2; last error: $(tail -1 "$RERR" 2>/dev/null | cut -c1-300))"
  return 0
}
tri_ok() { echo 0 > "$RFAILS.tmp.$BASHPID" && mv -f "$RFAILS.tmp.$BASHPID" "$RFAILS"; }

rcall() {   # <timeout s> <what> <command...>: stderr to RERR, transport failures counted; the exit code
  local t=$1 what=$2 rc e=$RERR.$BASHPID; shift 2
  if [ "$BASHPID" != "$$" ]; then                             # in a subshell, e.g. out=$(rcmd ...): it drops its copies of
    [ -n "${LK:-}" ] && exec {LK}>&-                          # the caller's lock fds, so a killed caller's subshells
    [ -n "${lk:-}" ] && exec {lk}>&-                          # never keep its lock while they wait for ssh / rsync
  fi
  if [ -n "${LK:-}" ]; then                                   # the caller's lock fd is never inherited by ssh / rsync
    timeout -k 5 "$t" "$@" 2> "$e" {LK}>&-; rc=$?
  else
    timeout -k 5 "$t" "$@" 2> "$e"; rc=$?
  fi
  [ -s "$e" ] && sed "s/^/$(date '+%F %T') $what (exit $rc): /" "$e" >> "$RERR"
  rm -f "$e"
  case $rc in 124|137|255|12|30|35) tri_fail "$what" "exit $rc" ;; *) tri_ok ;; esac
  return $rc
}
rcmd() { rcall "$TRI_CMD_TIMEOUT" "ssh" $TRI_SSH "$TRI_HOST" "$@" < /dev/null; }
rcmd_in() { rcall "$TRI_CMD_TIMEOUT" "ssh" $TRI_SSH "$TRI_HOST" "$@"; }        # reads stdin (the remote file check)
rcmd_xfer() { rcall "$TRI_XFER_TIMEOUT" "ssh" $TRI_SSH "$TRI_HOST" "$@" < /dev/null; }   # a copy on the datamover
rsync_tri() { rcall "$TRI_XFER_TIMEOUT" "rsync" rsync -a --timeout=300 --partial-dir=.rsync-partial -e "$TRI_SSH" "$@" < /dev/null; }

is_sha() { [[ "${1:-}" =~ ^[0-9a-f]{64}$ ]]; }

remote_sha() {   # <remote file> -> its sha256 (64 hex digits) or non-zero (a failure, never another file's answer)
  local out
  out=$(rcmd "sha256sum < $1") || return 1
  out=${out:0:64}
  is_sha "$out" || { tri_fail "sha256sum $1" "malformed answer"; return 1; }
  echo "$out"
}

resolve_remote() {   # $SCRATCH / $PROJECT on Trillium, once; a failed call is counted by rcall, a bad answer here
  local s p
  if [ -z "$TRI_BASE" ]; then
    s=$(rcmd 'printf %s "$SCRATCH"') || return 1
    [[ "$s" == /* ]] || { tri_fail "\$SCRATCH" "answer '$s'"; return 1; }
    TRI_BASE=$s/automate
  fi
  if [ -z "$TRI_PROJ" ]; then
    p=$(rcmd 'printf %s "$PROJECT"') || return 1
    [[ "$p" == /* ]] || { tri_fail "\$PROJECT" "answer '$p'"; return 1; }
    TRI_PROJ=$p
  fi
  remote_paths
}

mirror_alerts() {   # the learner's ALERT / STOP on Trillium -> ALERT here (both callers, under a lock). A file is
                    # read again when its "inode size mtime" there differs from <mirror>/.<f>.seen (missing or empty:
                    # never seen); a pure append (same inode, larger, the earlier copy a prefix) reports the new lines,
                    # any other change (rewritten, replaced, shrunk) reports the whole file again
  local f r sig ino sz mt old oino osz off lk
  mkdir -p "$MIR"
  exec {lk}>>"$MIR/.alerts.lock"
  flock -w 600 "$lk" || { exec {lk}>&-; return 1; }
  for f in ALERT STOP; do
    rcmd "test -f $RRUN/$f"; r=$?
    [ $r = 0 ] || continue
    sig=$(rcmd "stat -c '%i %s %Y' $RRUN/$f") || continue
    [[ "$sig" =~ ^[0-9]+\ [0-9]+\ [0-9]+$ ]] || { tri_fail "stat $f" "malformed answer '$sig'"; continue; }
    old=$(cat "$MIR/.$f.seen" 2>/dev/null)
    [ "$sig" = "$old" ] && continue
    read -r ino sz mt <<< "$sig"
    read -r oino osz _ <<< "${old:-x 0 0}"
    rsync_tri "$TRI_HOST:$RRUN/$f" "$MIR/$f.new" || continue
    off=0
    if [ "$ino" = "$oino" ] && [[ "$osz" =~ ^[0-9]+$ ]] && [ "$osz" -gt 0 ] && [ -f "$MIR/$f" ] &&
       [ "$(stat -c %s "$MIR/$f")" = "$osz" ] && [ "$(stat -c %s "$MIR/$f.new")" -gt "$osz" ] &&
       cmp -s -n "$osz" "$MIR/$f" "$MIR/$f.new"; then
      off=$osz
    fi
    while read -r ln; do [ -n "$ln" ] && ralert "Trillium $f: $ln"; done < <(tail -c +"$(( off + 1 ))" "$MIR/$f.new")
    mv -f "$MIR/$f.new" "$MIR/$f"
    echo "$ino $(stat -c '%s %Y' "$MIR/$f")" > "$MIR/.$f.seen"
  done
  exec {lk}>&-
  return 0
}

archive_checkpoints() {   # <run>/step<N>.pt -> $PROJECT/automate/runs/<run>/ by rsync on the datamover (temp + rename;
                          # a file whose size or mtime changed is copied again), under the transfer timeout
  local out
  [ -n "$TRI_PROJ" ] || return 1
  out=$(rcmd_xfer "mkdir -p $PRUN && if ls $RRUN/step*.pt >/dev/null 2>&1; then rsync -a --out-format=%n $RRUN/step*.pt $PRUN/; fi") ||
    { olog "archiving the kept checkpoints to $PRUN failed ($RERR)"; return 1; }
  [ -z "$out" ] || olog "archived to $TRI_HOST:$PRUN: $(echo "$out" | tr '\n' ' ')"
}
