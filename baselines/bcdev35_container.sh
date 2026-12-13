#!/bin/bash
# HANDOFF 35.6 BC dev diagnostic on the container (Trillium jobs 1549197/8 pending > 14 h without a start estimate):
# dev + dev_inj (seed 20261208, default flags, deterministic policy) of bc_early_s0 1k..20k and main bc_s0 10k/50k/100k/500k/1M.
set -u
R=/root/autodl-tmp/bi2_v31; E=/root/autodl-tmp/envs; P=/root/miniconda3/envs/wmins/bin/python; B=/root/autodl-tmp/bl_runs
O=$B/diag/bc35_dev; mkdir -p $O/desc; cd $R; export BL_OBS_NORM=$R/baselines/obs_norm_o23.json
mk() { [[ -e $O/desc/$1.pt ]] || $P baselines/make_ext_ckpt.py --out $O/desc/$1.pt --method bc --python $E/wsrl/bin/python --module baselines.policy_wsrl --obs-mode stack8 --run-dir $2 \
  --args "{\"repo\": \"$R/ext/wsrl\", \"ckpt\": \"$3\", \"agent\": \"bc\", \"config\": \"blind_bc\"}" >> $O/desc.log 2>&1; [[ -e $O/desc/$1.pt ]] || exit 1; C="$C --ctrl $1=$O/desc/$1.pt"; }
C=""
for k in $(seq 1 20); do mk bc_early_s0_u${k}k $B/diag/bc_early_s0 $(ls -d $B/diag/bc_early_s0/wsrl/*/checkpoint_$((k*1000))); done
for c in 10000 50000 100000 500000 1000000; do mk bc_s0_u$((c/1000))k $B/main31/bc_s0 $(ls -d $B/main31/bc_s0/wsrl/*/checkpoint_$c); done
# 25 controllers x 4 workers = 100 policy processes hit the container's thread limit (LLVM pthread_create failed,
# run 1 rc=1, nothing written); run in 5 batches of 5 controllers (the 1x evals used 1-3 controllers per run).
set -- $C; A=("$@"); n=0
for i in 0 10 20 30 40; do n=$((n+1)); [[ -e $O/dev_b$n.json ]] && { echo "b$n exists, skip"; continue; }
  nice -n 19 $P scripts/v2_eval_cadfree.py --suites dev dev_inj --seed 20261208 --workers 4 "${A[@]:$i:10}" --out $O/dev_b$n.json > $O/dev_b$n.log 2>&1
  echo "b$n rc=$? $(date +%m-%d_%H:%M)"; done
