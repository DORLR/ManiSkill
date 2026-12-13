#!/bin/bash
# Eval queue (one locked evaluation at a time, 4 workers, alongside training per the HANDOFF line 323 precedent):
# WSRL s0 1x -> RLPD s0 1x -> DreamerV3 s0 2x. Each waits for its checkpoint, then 120 s more so it is fully written.
set -u
R=/root/autodl-tmp/bi2_v31; M=/root/autodl-tmp/bl_runs/main31; E=/root/autodl-tmp/envs; Q=/root/autodl-tmp/bl_runs/evals31
P=/root/miniconda3/envs/wmins/bin/python; cd $R; export BL_OBS_NORM=$R/baselines/obs_norm_o23.json
waitfor() { until compgen -G "$1" > /dev/null; do sleep 120; done; sleep 120; }
# WSRL s0 1x
waitfor "$M/wsrl_s0/finetune/wsrl/*/milestones/checkpoint_414720"; WS=$(ls -d $M/wsrl_s0/finetune/wsrl/*/milestones/checkpoint_414720)
mkdir -p $Q/k1_wsrl; $P baselines/make_ext_ckpt.py --out $Q/k1_wsrl/wsrl_s0_k1.pt --method wsrl --python $E/wsrl/bin/python --module baselines.policy_wsrl --obs-mode stack8 --run-dir $M/wsrl_s0 \
  --args "{\"repo\": \"$R/ext/wsrl\", \"ckpt\": \"$WS\", \"agent\": \"sac\", \"config\": \"locomotion_wsrl\"}" > $Q/k1_wsrl/desc.log 2>&1 && \
  bash /root/autodl-tmp/bl_runs/evalk.sh $Q/k1_wsrl 4 wsrl_s0_k1=$Q/k1_wsrl/wsrl_s0_k1.pt > $Q/k1_wsrl/run.out 2>&1
# RLPD s0 1x
waitfor "$M/rlpd_s0/*/milestones/checkpoint_414720"; RL=$(ls -d $M/rlpd_s0/*/milestones)
mkdir -p $Q/k1_rlpd; $P baselines/make_ext_ckpt.py --out $Q/k1_rlpd/rlpd_s0_k1.pt --method rlpd --python $E/rlpd/bin/python --module baselines.policy_rlpd --obs-mode stack8 --run-dir $M/rlpd_s0 \
  --args "{\"repo\": \"$R/ext/rlpd\", \"ckpt_dir\": \"$RL\", \"step\": 414720, \"config_overrides\": {\"backup_entropy\": false, \"hidden_dims\": [256, 256, 256]}}" > $Q/k1_rlpd/desc.log 2>&1 && \
  bash /root/autodl-tmp/bl_runs/evalk.sh $Q/k1_rlpd 4 rlpd_s0_k1=$Q/k1_rlpd/rlpd_s0_k1.pt > $Q/k1_rlpd/run.out 2>&1
# DreamerV3 s0 2x (milestone_832896 counted = 2 x 414,720 real)
mkdir -p $Q/k2_dv3; $P baselines/make_ext_ckpt.py --out $Q/k2_dv3/dv3_s0_k2.pt --method dreamerv3 --python /root/miniconda3/envs/dv3/bin/python --module baselines.policy_dv3 --obs-mode o23 --run-dir $M/dv3_s0 \
  --args "{\"repo\": \"$R/ext/dreamerv3\", \"logdir\": \"$M/dv3_s0\", \"ckpt\": \"$M/dv3_s0/milestone_832896\"}" > $Q/k2_dv3/desc.log 2>&1 && \
  bash /root/autodl-tmp/bl_runs/evalk.sh $Q/k2_dv3 4 dv3_s0_k2=$Q/k2_dv3/dv3_s0_k2.pt > $Q/k2_dv3/run.out 2>&1
echo "queue done $(date +%m-%d_%H:%M)"
