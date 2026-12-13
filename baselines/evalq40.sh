#!/bin/bash
# HANDOFF 38.2: RLPD s0 k2 (829,440) main suite, 4 workers, in parallel with the running DV3 k3-k5 + WSRL k2 main eval
# (evalq38's shell was stopped after training ended; its running main eval continues; stress runs skipped per HANDOFF 38).
set -u
R=/root/autodl-tmp/bi2_v31; M=/root/autodl-tmp/bl_runs/main31; E=/root/autodl-tmp/envs; Q=/root/autodl-tmp/bl_runs/evals31
P=/root/miniconda3/envs/wmins/bin/python; cd $R; export BL_OBS_NORM=$R/baselines/obs_norm_o23.json
B=$Q/k2_rlpd; mkdir -p $B; RL=$(ls -d $M/rlpd_s0/*/milestones); [[ -d $RL/checkpoint_829440 ]] || { echo "no ckpt"; exit 1; }
[[ -e $B/rlpd_s0_k2.pt ]] || $P baselines/make_ext_ckpt.py --out $B/rlpd_s0_k2.pt --method rlpd --python $E/rlpd/bin/python --module baselines.policy_rlpd --obs-mode stack8 --run-dir $M/rlpd_s0 \
  --args "{\"repo\": \"$R/ext/rlpd\", \"ckpt_dir\": \"$RL\", \"step\": 829440, \"config_overrides\": {\"backup_entropy\": false, \"hidden_dims\": [256, 256, 256]}}" >> $B/desc.log 2>&1 || exit 1
ONLY_MAIN=1 bash /root/autodl-tmp/bl_runs/evalk.sh $B 4 rlpd_s0_k2=$B/rlpd_s0_k2.pt
echo "queue done $(date +%m-%d_%H:%M)"
