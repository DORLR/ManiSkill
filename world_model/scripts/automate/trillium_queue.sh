#!/bin/bash
# Keep the Trillium learner chain N jobs long (2026-11-29, smoke finding: Trillium refuses sbatch for
# compute_full_node from a compute job, "use a login node instead", so a job cannot submit its own successor). Run on
# a Trillium login node (ssh trillium-gpu):
#   bash <launcher dir>/trillium_queue.sh <run name> <pool name> <N> [extra sbatch options]
# Counts the jobs named am_learn_<run> that are PENDING, CONFIGURING or RUNNING and submits only the missing ones up to N in total,
# each with --dependency=afterany:<the newest job of the chain> (trillium_submit.sh, the same resources), so they run
# one after another and each resumes from last.pt. With no job of the chain at all, the first one is submitted
# without a dependency through trillium_submit.sh's guard (refused while <run>/alive is younger than 3 min and not
# stamped "ended"); a job still COMPLETING counts as the newest (the next one depends on it) but not towards N.
# Refused (exit 3, nothing submitted): <run>/STOP or <run>/DONE.json exists; squeue (TL_SQUEUE, default
# /opt/slurm/bin/squeue) not executable or failing (3 tries); another trillium_queue.sh of the same run at work
# (flock -n <run>/.queue.lock, so two runs never both submit). Prints the resulting chain ("<id> <state> <dependency>").
# A submission failing midway stops the script (exit 1) after printing the chain as it is.
# TL_BASE (default $SCRATCH/automate) and TL_SQUEUE / TL_SBATCH override defaults for tests.
set -u
[ $# -ge 3 ] || { echo "usage: bash trillium_queue.sh <run name> <pool name> <N> [sbatch options...]"; exit 2; }
RUN_NAME=$1; POOL_NAME=$2; N=$3; shift 3
[[ "$RUN_NAME" =~ ^[A-Za-z0-9_.-]+$ ]] && [[ "$POOL_NAME" =~ ^[A-Za-z0-9_.-]+$ ]] ||
  { echo "refused: run / pool names must be [A-Za-z0-9_.-]+"; exit 2; }
[[ "$N" =~ ^[1-9][0-9]*$ ]] || { echo "refused: N must be a whole number >= 1"; exit 2; }
HERE=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)
BASE=${TL_BASE:-${SCRATCH:-/nonexistent}/automate}
RUN=$BASE/runs/$RUN_NAME
SQUEUE=${TL_SQUEUE:-/opt/slurm/bin/squeue}
SLEEP=${TL_SQ_SLEEP:-10}
ME=${USER:-$(id -un)}
for f in STOP DONE.json; do
  [ -e "$RUN/$f" ] && { echo "refused: $RUN/$f exists ($(head -c 300 "$RUN/$f")): nothing submitted"; exit 3; }
done
[ -x "$SQUEUE" ] || { echo "refused: squeue $SQUEUE is not executable: nothing submitted"; exit 3; }
mkdir -p "$RUN" || exit 3
exec {QL}>>"$RUN/.queue.lock"
flock -n "$QL" || { echo "refused: another trillium_queue.sh of $RUN_NAME is at work ($RUN/.queue.lock): nothing submitted"; exit 3; }

chain() {   # -> "<id> <state> <dependency>" of am_learn_<run> jobs, oldest first; non-zero when squeue fails 3 times
  local out i
  for i in 1 2 3; do
    if out=$(timeout -k 5 60 "$SQUEUE" -h -u "$ME" -n "am_learn_$RUN_NAME" -t PENDING,CONFIGURING,RUNNING,COMPLETING -o "%i %T %E" 2>&1); then
      echo "$out" | grep -E '^[0-9]+ ' | sort -n
      return 0
    fi
    [ $i -lt 3 ] && sleep "$SLEEP"
  done
  echo "$out" >&2
  return 1
}

show() { echo "chain of am_learn_$RUN_NAME (id state dependency):"; chain | sed 's/^/  /'; }

c=$(chain) || { echo "refused: squeue failed: nothing submitted"; exit 3; }
have=$(echo "$c" | awk '$2 == "RUNNING" || $2 == "PENDING" || $2 == "CONFIGURING"' | grep -c .)
newest=$(echo "$c" | awk 'NF {id = $1} END {print id}')
echo "am_learn_$RUN_NAME: $have pending, configuring or running, newest ${newest:-none}; wanted $N"
while [ "$have" -lt "$N" ]; do
  if [ -z "$newest" ]; then
    out=$(bash "$HERE/trillium_submit.sh" "$RUN_NAME" "$POOL_NAME" "$@" 2>&1)
  else
    out=$(bash "$HERE/trillium_submit.sh" "$RUN_NAME" "$POOL_NAME" "$@" --dependency="afterany:$newest" 2>&1)
  fi
  id=$(echo "$out" | sed -n 's/^Submitted batch job \([0-9][0-9]*\).*/\1/p' | tail -1)
  if [ -z "$id" ]; then
    echo "submission failed: $out"
    show
    exit 1
  fi
  echo "submitted $id${newest:+ (afterany:$newest)}"
  newest=$id; have=$(( have + 1 ))
done
show
exit 0
