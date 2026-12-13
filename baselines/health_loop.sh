#!/bin/bash
# HANDOFF 35.4 / 35.5: hourly read-only monitor of the container baseline runs, nice 19 (started with setsid; the
# container has no tmux). Each hour: health.py -> bl_runs/health.log (+ health_alert.log); and for every k x 1x
# milestone not yet analysed: q_depth_check.py on RLPD / WSRL snapshots, z_check.py on the RLPD / WSRL resume-state
# buffer (online data) and on the DreamerV3 replay -> bl_runs/qcheck/<run>_k<k>[_z].txt.
# A result is kept only when its header line is present (failed checks are retried next hour). Requires
# BL_RESUME_EVERY unset for the runs (else state_<k x 1x> may be replaced before the loop sees it).
# The DreamerV3 |z| check reads the replay as it is when the loop first sees milestone k (not exactly at k).
# usage: health_loop.sh [MAIN_RUNS_DIR]
set -u -o pipefail
B=/root/autodl-tmp/bl_runs; R=/root/autodl-tmp/bi2_v31; M=${1:-$B/main31}; ONE=414720; DV3ONE=416448
PYW=/root/autodl-tmp/envs/wsrl/bin/python; PYR=/root/autodl-tmp/envs/rlpd/bin/python; PYD=/root/miniconda3/envs/dv3/bin/python
export PYTHONPATH=$R BL_OBS_NORM=$R/baselines/obs_norm_o23.json CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu OMP_NUM_THREADS=2 \
  MKL_NUM_THREADS=2 XLA_FLAGS=--xla_cpu_multi_thread_eigen=false
Q=$B/qcheck; mkdir -p $Q
RLPD_ARGS='"config_overrides": {"backup_entropy": false, "hidden_dims": [256, 256, 256]}'
while true; do
  nice -n 19 ionice -c3 $PYW $R/baselines/health.py $M $B > /dev/null 2>> $B/health_errors.log
  for k in 1 2 3 4 5 6 7 8 9 10; do
    s=$((k * ONE))
    for run in $M/rlpd_s[0-9]; do [[ -d $run ]] || continue; n=$(basename $run)
      ms=$(ls -d $run/*/milestones 2>/dev/null | head -1)
      if [[ -n "$ms" && -d $ms/checkpoint_$s && ! -e $Q/${n}_k$k.txt ]]; then
        nice -n 19 ionice -c3 $PYR $R/baselines/q_depth_check.py rlpd "{\"repo\": \"$R/ext/rlpd\", \"ckpt_dir\": \"$ms\", \"step\": $s, $RLPD_ARGS}" ${n}@k$k \
          2>&1 | grep -v -i warn > $Q/${n}_k$k.txt.tmp && grep -q '^=== ' $Q/${n}_k$k.txt.tmp && mv $Q/${n}_k$k.txt.tmp $Q/${n}_k$k.txt; fi
      st=$(ls -d $run/*/resume/state_$s 2>/dev/null | head -1)
      if [[ -n "$st" && ! -e $Q/${n}_k${k}_z.txt ]]; then
        nice -n 19 ionice -c3 $PYW $R/baselines/z_check.py npz $st/arrays.npz buf/observations > $Q/${n}_k${k}_z.txt.tmp 2>&1 && grep -q '^== online' $Q/${n}_k${k}_z.txt.tmp && mv $Q/${n}_k${k}_z.txt.tmp $Q/${n}_k${k}_z.txt; fi
    done
    for run in $M/wsrl_s[0-9]; do [[ -d $run ]] || continue; n=$(basename $run)
      ck=$(ls -d $run/finetune/wsrl/*/milestones/checkpoint_$s 2>/dev/null | head -1)
      if [[ -n "$ck" && ! -e $Q/${n}_k$k.txt ]]; then
        nice -n 19 ionice -c3 $PYW $R/baselines/q_depth_check.py wsrl "{\"repo\": \"$R/ext/wsrl\", \"ckpt\": \"$ck\", \"agent\": \"sac\", \"config\": \"locomotion_wsrl\"}" ${n}@k$k \
          2>&1 | grep -v -i warn > $Q/${n}_k$k.txt.tmp && grep -q '^=== ' $Q/${n}_k$k.txt.tmp && mv $Q/${n}_k$k.txt.tmp $Q/${n}_k$k.txt; fi
      st=$run/finetune/resume/state_$s
      if [[ -d $st && ! -e $Q/${n}_k${k}_z.txt ]]; then
        nice -n 19 ionice -c3 $PYW $R/baselines/z_check.py npz $st/arrays.npz buf/observations > $Q/${n}_k${k}_z.txt.tmp 2>&1 && grep -q '^== online' $Q/${n}_k${k}_z.txt.tmp && mv $Q/${n}_k${k}_z.txt.tmp $Q/${n}_k${k}_z.txt; fi
    done
    for run in $M/dv3_s[0-9]; do [[ -d $run ]] || continue; n=$(basename $run)
      if [[ -d $run/milestone_$((k * DV3ONE)) && ! -e $Q/${n}_k${k}_z.txt ]]; then
        nice -n 19 ionice -c3 $PYD $R/baselines/z_check.py dv3 $run/replay > $Q/${n}_k${k}_z.txt.tmp 2>&1 && grep -q '^== online' $Q/${n}_k${k}_z.txt.tmp && mv $Q/${n}_k${k}_z.txt.tmp $Q/${n}_k${k}_z.txt; fi
    done
  done
  sleep 3600
done
