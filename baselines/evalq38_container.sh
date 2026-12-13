#!/bin/bash
# HANDOFF 36.1 priority queue (after the BC dev diagnostic): main suite first for DV3 s0 k3/k4/k5 + WSRL s0 k2 (one
# evaluator run, 4 controllers), then RLPD s0 k2 main when its checkpoint exists; stress conditions afterwards.
set -u
R=/root/autodl-tmp/bi2_v31; M=/root/autodl-tmp/bl_runs/main31; E=/root/autodl-tmp/envs; Q=/root/autodl-tmp/bl_runs/evals31
P=/root/miniconda3/envs/wmins/bin/python; cd $R; export BL_OBS_NORM=$R/baselines/obs_norm_o23.json
EK=/root/autodl-tmp/bl_runs/evalk.sh
while pgrep -f "bash bcdev35.sh" > /dev/null; do sleep 120; done
A=$Q/k345_dv3_k2_wsrl; mkdir -p $A; CA=""
for k in 3 4 5; do c=$((k*416448)); [[ -e $A/dv3_s0_k$k.pt ]] || $P baselines/make_ext_ckpt.py --out $A/dv3_s0_k$k.pt --method dreamerv3 --python /root/miniconda3/envs/dv3/bin/python \
  --module baselines.policy_dv3 --obs-mode o23 --run-dir $M/dv3_s0 --args "{\"repo\": \"$R/ext/dreamerv3\", \"logdir\": \"$M/dv3_s0\", \"ckpt\": \"$M/dv3_s0/milestone_$c\"}" >> $A/desc.log 2>&1
  CA="$CA dv3_s0_k$k=$A/dv3_s0_k$k.pt"; done
WS=$(ls -d $M/wsrl_s0/finetune/wsrl/*/milestones/checkpoint_829440)
[[ -e $A/wsrl_s0_k2.pt ]] || $P baselines/make_ext_ckpt.py --out $A/wsrl_s0_k2.pt --method wsrl --python $E/wsrl/bin/python --module baselines.policy_wsrl --obs-mode stack8 --run-dir $M/wsrl_s0 \
  --args "{\"repo\": \"$R/ext/wsrl\", \"ckpt\": \"$WS\", \"agent\": \"sac\", \"config\": \"locomotion_wsrl\"}" >> $A/desc.log 2>&1
CA="$CA wsrl_s0_k2=$A/wsrl_s0_k2.pt"
for f in dv3_s0_k3 dv3_s0_k4 dv3_s0_k5 wsrl_s0_k2; do [[ -e $A/$f.pt ]] || { echo "missing $f"; exit 1; }; done
ONLY_MAIN=1 bash $EK $A 4 $CA
B=$Q/k2_rlpd; mkdir -p $B
until compgen -G "$M/rlpd_s0/*/milestones/checkpoint_829440" > /dev/null; do sleep 120; done; sleep 120; RL=$(ls -d $M/rlpd_s0/*/milestones)
[[ -e $B/rlpd_s0_k2.pt ]] || $P baselines/make_ext_ckpt.py --out $B/rlpd_s0_k2.pt --method rlpd --python $E/rlpd/bin/python --module baselines.policy_rlpd --obs-mode stack8 --run-dir $M/rlpd_s0 \
  --args "{\"repo\": \"$R/ext/rlpd\", \"ckpt_dir\": \"$RL\", \"step\": 829440, \"config_overrides\": {\"backup_entropy\": false, \"hidden_dims\": [256, 256, 256]}}" >> $B/desc.log 2>&1 || exit 1
ONLY_MAIN=1 bash $EK $B 4 rlpd_s0_k2=$B/rlpd_s0_k2.pt
bash $EK $A 4 $CA
bash $EK $B 4 rlpd_s0_k2=$B/rlpd_s0_k2.pt
echo "queue done $(date +%m-%d_%H:%M)"
