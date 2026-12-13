#!/bin/bash
# HANDOFF 37.1 SUPPLEMENTARY DreamerV3 deterministic row (policy .pred(), HANDOFF 31 design): DV3 s0 k1 and k2, main
# suite (one run, 2 controllers), after the trace diagnostic ends (keeps the container's process count low).
set -u
R=/root/autodl-tmp/bi2_v31; M=/root/autodl-tmp/bl_runs/main31; Q=/root/autodl-tmp/bl_runs/evals31
P=/root/miniconda3/envs/wmins/bin/python; cd $R; export BL_OBS_NORM=$R/baselines/obs_norm_o23.json
while pgrep -f "bash trace36_run.sh" > /dev/null; do sleep 120; done
O=$Q/det_dv3_k12; mkdir -p $O; C=""
for k in 1 2; do c=$((k*416448)); [[ -e $M/dv3_s0/milestone_$c ]] || { echo "missing milestone_$c"; exit 1; }
  [[ -e $O/dv3det_s0_k$k.pt ]] || $P baselines/make_ext_ckpt.py --out $O/dv3det_s0_k$k.pt --method dreamerv3_det --python /root/miniconda3/envs/dv3/bin/python \
    --module baselines.policy_dv3 --obs-mode o23 --run-dir $M/dv3_s0 \
    --args "{\"repo\": \"$R/ext/dreamerv3\", \"logdir\": \"$M/dv3_s0\", \"ckpt\": \"$M/dv3_s0/milestone_$c\", \"deterministic\": true}" >> $O/desc.log 2>&1 || exit 1
  C="$C dv3det_s0_k$k=$O/dv3det_s0_k$k.pt"; done
ONLY_MAIN=1 bash /root/autodl-tmp/bl_runs/evalk.sh $O 4 $C
echo "queue done $(date +%m-%d_%H:%M)"
