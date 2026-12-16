#!/bin/bash
# HANDOFF 17-Z / 17-AA: start a job when a slot of our own frees (32-thread cap): wait until STATUS_FILE has a line
# whose 2nd field is "done" (or the 2nd field given), then run the command.
# Usage: s17_overnight_wait.sh STATUS_FILE TAG -- command ...
F=$1; TAG=$2; shift 3
until [[ -f "$F" ]] && awk -F'\t' -v t="$TAG" '$2==t{f=1} END{exit !f}' "$F"; do sleep 120; done
echo "$(date +%F_%T) slot free ($F $TAG): $*"
exec "$@"
