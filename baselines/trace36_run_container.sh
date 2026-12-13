#!/bin/bash
# HANDOFF 36.3 failure diagnostic: 20 evenly spaced test episodes (--limit 20), traced, locked evaluator settings.
set -u
R=/root/autodl-tmp/bi2_v31; OLD=/root/autodl-tmp/blind_insertion_v2; V=/root/autodl-tmp/bl_runs/evals31; P=/root/miniconda3/envs/wmins/bin/python
O=/root/autodl-tmp/bl_runs/diag/trace36; mkdir -p $O; export BL_OBS_NORM=$R/baselines/obs_norm_o23.json PYTHONDONTWRITEBYTECODE=1
BC=$(ls $V/final_bc/bc_s0_final.pt)
[[ -e $O/baselines.json ]] || PYTHONPATH=$R nice -n 19 $P $R/baselines/trace36.py $R --allow-test --suites test --seed 20261208 --limit 20 --workers 2 \
  --ctrl straight_push=straight_push --ctrl rlpd_s0_k1=$V/k1_rlpd/rlpd_s0_k1.pt --ctrl wsrl_s0_k1=$V/k1_wsrl/wsrl_s0_k1.pt \
  --ctrl dv3_s0_k1=$V/k1_dv3/dv3_s0_k1.pt --ctrl dv3_s0_k2=$V/k2_dv3/dv3_s0_k2.pt --ctrl bc_s0_final=$BC --out $O/baselines.json > $O/baselines.log 2>&1
echo "baselines rc=$? $(date +%m-%d_%H:%M)"
# DreamIn-Cont s0 (dev-selected r17) from DreamIn's own code root (its rollout function is byte-identical to bi2_v31's)
[[ -e $O/dreamin.json ]] || PYTHONPATH=$OLD nice -n 19 $P $R/baselines/trace36.py $OLD --allow-test --suites test --seed 20261208 --limit 20 --workers 2 \
  --ctrl straight_push=straight_push --ctrl cont_mse_s0=$OLD/runs_v2_cadfree/cont_mse_s0/ckpt_r17.pt --out $O/dreamin.json > $O/dreamin.log 2>&1
echo "dreamin rc=$? $(date +%m-%d_%H:%M)"
$P $R/baselines/trace36_report.py $O/report $O/baselines.json $O/dreamin.json > $O/report.txt 2>&1; echo "report rc=$?"
