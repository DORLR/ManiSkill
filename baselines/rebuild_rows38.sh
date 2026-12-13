#!/bin/bash
# HANDOFF 38.2: results_long_v38.csv = every row of rebuild_rows36.sh (HANDOFF 37 eval_to_rows columns) + the main-suite
# rows evaluated after training stopped: DreamerV3 s0 k3/k4/k5 (sampled, official), WSRL s0 k2, RLPD s0 k2, and the
# SUPPLEMENTARY DreamerV3 deterministic (.pred) k1/k2 rows (method dreamerv3_det). Real steps: DV3 realsteps.pkl of each
# milestone (k x 414,720 exactly); WSRL / RLPD checkpoint step.
set -eu
OUT=$1; B=/root/autodl-tmp/bl_runs; P=/root/miniconda3/envs/wmins/bin/python; V=$B/evals31; M=main31
ETR=${ETR:-/root/autodl-tmp/bi2_v31/baselines/eval_to_rows.py} bash $(dirname $0)/rebuild_rows36.sh $OUT
E="$P ${ETR:-/root/autodl-tmp/bi2_v31/baselines/eval_to_rows.py} $OUT"
WS2=bl_runs/$(cd $B; ls -d $M/wsrl_s0/finetune/wsrl/*/milestones/checkpoint_829440)
RL2=bl_runs/$(cd $B; ls -d $M/rlpd_s0/*/milestones)/checkpoint_829440
D=bl_runs/main31/dv3_s0
$E $V/k345_dv3_k2_wsrl/main.json --machine container_autodl --condition main \
  --map dv3_s0_k3=dreamerv3,0,3,1244160,$D/milestone_1249344 --map dv3_s0_k4=dreamerv3,0,4,1658880,$D/milestone_1665792 \
  --map dv3_s0_k5=dreamerv3,0,5,2073600,$D/milestone_2082240 --map wsrl_s0_k2=wsrl,0,2,829440,$WS2
$E $V/k2_rlpd/main.json --machine container_autodl --condition main --map rlpd_s0_k2=rlpd,0,2,829440,$RL2
$E $V/det_dv3_k12/main.json --machine container_autodl --condition main \
  --map dv3det_s0_k1=dreamerv3_det,0,1,414720,$D/milestone_416448 --map dv3det_s0_k2=dreamerv3_det,0,2,829440,$D/milestone_832896
