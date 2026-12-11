#!/bin/bash
# Container (HANDOFF section 20): when a run started with BL_STOP_K stops cleanly ("STOPPED" in its log), continue it
# in place on the same machine with BL_RESUME=1 (no stop) up to 10x.  Usage: continue_after_stop.sh ALG SEED RUNDIR PID
set -eu
ALG=$1; SEED=$2; RUNDIR=$(realpath -m "$3"); PID=$4
B=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
while kill -0 $PID 2>/dev/null; do sleep 60; done
if ! grep -q "STOPPED at" "$RUNDIR.log"; then echo "$(date) $ALG s$SEED: pid $PID ended without STOPPED; not continuing"; exit 1; fi
echo "$(date) $ALG s$SEED stopped at 2x; continuing with BL_RESUME=1"
BL_RESUME=1 exec "$B/run_$ALG.sh" $SEED "$RUNDIR" >> "$RUNDIR.log" 2>&1
