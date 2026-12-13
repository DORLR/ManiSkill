#!/bin/bash
# HANDOFF 36.2: rebuild every baseline row so far into a NEW file with the force / fail-reason columns (the 35-format
# results_long.csv is kept unchanged). Same eval files and maps as the rows appended one by one before.
set -eu
OUT=$1; B=/root/autodl-tmp/bl_runs; P=/root/miniconda3/envs/wmins/bin/python
E="$P ${ETR:-/root/autodl-tmp/bi2_v31/baselines/eval_to_rows.py} $OUT"; V=$B/evals31; M=main31
WS1=bl_runs/$(cd $B; ls -d $M/wsrl_s0/finetune/wsrl/*/milestones/checkpoint_414720)
RL1=bl_runs/$(cd $B; ls -d $M/rlpd_s0/*/milestones)/checkpoint_414720
BC=""; for s in 0 1 2; do BC="$BC --map bc_s${s}_final=bc,$s,,,bl_runs/$(cd $B; ls -d $M/bc_s$s/wsrl/*/checkpoint_1000000)"; done
for c in main c025 c015 jitter; do
  $E $V/k1_dv3/$c.json --machine container_autodl --condition $c --map dv3_s0_k1=dreamerv3,0,1,414720,bl_runs/main31/dv3_s0/milestone_416448
  $E $V/k1_wsrl/$c.json --machine container_autodl --condition $c --map wsrl_s0_k1=wsrl,0,1,414720,$WS1
  $E $V/k1_rlpd/$c.json --machine container_autodl --condition $c --map rlpd_s0_k1=rlpd,0,1,414720,$RL1
  $E $V/k2_dv3/$c.json --machine container_autodl --condition $c --map dv3_s0_k2=dreamerv3,0,2,829440,bl_runs/main31/dv3_s0/milestone_832896
  $E $V/final_bc/$c.json --machine container_autodl --condition $c $BC
done
