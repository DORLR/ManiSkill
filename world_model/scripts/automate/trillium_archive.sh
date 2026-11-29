#!/bin/bash
# Kept-checkpoint archive of a Trillium learner run, on rs2 (2026-11-29, round-3 review): its own small process, apart
# from the rounds (online_automate_remote.sh), so neither <local pool>/STOP nor the end of the rounds stops it.
#   bash trillium_archive.sh <run name> <local pool>
# Start it inside a capped scope with stdin from /dev/null (it refuses to run outside a qingxin-* scope unless
# TRA_UNCAPPED=1, tests only):
#   bash -c 'source <tree>/scripts/automate/caps.sh; qx_run prep archive-tri-<run> 1G 50% 0 \
#            bash <tree>/scripts/automate/trillium_archive.sh <run name> <local pool>' < /dev/null
# Every POLL_S (300 s): the learner's ALERT / STOP on Trillium -> new lines into <local pool>/logs/ALERT (shared with
# the rounds, each line once: trillium_remote_lib.sh mirror_alerts), then <scratch>/automate/runs/<run>/step<N>.pt ->
# $PROJECT/automate/runs/<run>/ by rsync on the datamover (temp + rename; a changed file is copied again; under
# TRI_XFER_TIMEOUT). Compute nodes cannot write $PROJECT; the datamover can. $PROJECT/automate must be the learner's
# project folder (TRI_LEARNER_PROJECT). A learner STOP does not end it (STOP may be removed and the chain resubmitted).
# Ends: when the learner's run dir has DONE.json (after one more archive pass), or on its own stop file
# <local pool>/archive.STOP (checked every second). Restart: the same command (one instance per local pool and run:
# flock <local pool>/.archive.lock; the rounds ALERT at their start when nobody holds it).
# The lock fd is held by this shell only: ssh / rsync (trillium_remote_lib.sh rcall) and sleep run with it closed,
# so children of a killed archiver never keep the lock.
# Detached start (closing the ssh session must not end it):
#   tmux -L qingxin new-session -d -s archive_<run> "bash -c 'source <tree>/scripts/automate/caps.sh; qx_run prep \
#        archive-tri-<run> 1G 50% 0 bash <tree>/scripts/automate/trillium_archive.sh <run> <local pool>' < /dev/null > <out> 2>&1"
# Log: <local pool>/logs/archive.log (+ archive.err for remote stderr, archive.fails, ALERT).
set -u
[ $# -eq 2 ] || { echo "usage: bash trillium_archive.sh <run name> <local pool>"; exit 1; }
RUN_NAME=$1; POOL_NAME=-; P=$(readlink -m "$2")
[[ "$RUN_NAME" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "refused: run name"; exit 1; }
POLL_S=${POLL_S:-300}
HERE=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)
LOG=$P/logs/archive.log; RERR=$P/logs/archive.err; RFAILS=$P/logs/archive.fails
source "$HERE/trillium_remote_lib.sh"
olog() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
grep -q 'qingxin-' /proc/self/cgroup || [ "${TRA_UNCAPPED:-}" = 1 ] ||
  { echo "refused: not inside a qingxin-* scope; start it with caps.sh qx_run (header)"; exit 1; }
mkdir -p "$P/logs" || exit 1
exec {LK}>>"$P/.archive.lock"
flock -n "$LK" || { echo "refused: another trillium_archive.sh runs for $P ($P/.archive.lock)"; exit 1; }
STOPF=$P/archive.STOP
pause() { local t=0; while [ $t -lt "$POLL_S" ] && [ ! -e "$STOPF" ]; do sleep 1 {LK}>&-; t=$(( t + 1 )); done; }
olog "archiver start: run $RUN_NAME, local pool $P (stop file $STOPF)"
until resolve_remote; do
  [ -e "$STOPF" ] && { olog "$STOPF: the archiver ends"; exit 0; }
  olog "Trillium's \$SCRATCH / \$PROJECT unreadable through $TRI_HOST ($RERR)"; pause
done
[ "$TRI_PROJ/automate" = "$TRI_LEARNER_PROJECT" ] ||
  { ralert "archiver refused: Trillium's \$PROJECT/automate is $TRI_PROJ/automate, the learner's project folder is $TRI_LEARNER_PROJECT"; exit 1; }
olog "archiving $TRI_HOST:$RRUN/step*.pt to $PRUN"
while [ ! -e "$STOPF" ]; do
  mirror_alerts
  archive_checkpoints
  rcmd "test -f $RRUN/DONE.json"; r=$?
  if [ $r = 0 ]; then
    mirror_alerts
    archive_checkpoints && { olog "the learner has DONE.json: the archiver ends"; exit 0; }
  fi
  pause
done
olog "$STOPF: the archiver ends"
exit 0
