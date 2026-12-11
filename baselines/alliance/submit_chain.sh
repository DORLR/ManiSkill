#!/bin/bash
# Trillium does not allow sbatch from compute jobs: submit the whole chain from the login node.
# Usage: submit_chain.sh N JOBNAME SCRIPT ARGS...   (extra sbatch options in $BL_SBATCH_OPTS; env exported)
# Job k+1 depends on job k (afterany); each job exits at once if its run is DONE, and refuses to run if FAILED.
set -eu
N=$1; NAME=$2; SCRIPT=$3; shift 3
export BL_CHAIN=0 DV3_CHAIN=0
prev=""
for k in $(seq 1 $N); do
  dep=${prev:+--dependency=afterany:$prev}
  prev=$(sbatch --parsable ${BL_SBATCH_OPTS:-} --export=ALL -J $NAME $dep $SCRIPT "$@" 2>/dev/null)
  echo -n "$prev "
done
echo
