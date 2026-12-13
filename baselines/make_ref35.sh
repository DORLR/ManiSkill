#!/bin/bash
# HANDOFF 35.1: rebuild DreamIn's reference rows with the paper's primary metric (new file; the old one is kept).
set -eu
OUT=${1:-/root/autodl-tmp/dreamin_reference_v35.csv}
R=/root/autodl-tmp/blind_insertion_v2/results_v2_cadfree; P=/root/miniconda3/envs/wmins/bin/python; E="$P ${ETR:-/root/autodl-tmp/bi2_v31/baselines/eval_to_rows.py} $OUT"
ON=414720
D=""; for s in 0 1 2; do D="$D --map cont_mse_s$s=dreamin_cont,$s,1,$ON,runs_v2_cadfree/cont_mse_s$s/ckpt_r17.pt --map cat_ar_s$s=dreamin_cat,$s,1,$ON,runs_v2_cadfree/cat_ar_mp03_s$s/ckpt_r17.pt"; done
D="$D --map straight_push=straight_push,,,,straight_push"
for c in "main final_eval_s2_main.json" "c025 stress_clearance_025.json" "c015 stress_clearance_015.json" "jitter stress_jitter_5deg_3mm.json"; do set -- $c
  $E $R/$2 --machine container_autodl --condition $1 --allow-exceptions $D; done
M=""; for k in 1 2 4 6 8 10; do r=$((48*k-1)); M="$M --map mf_strong_${k}x_s0=mf_strong_ppo,0,$k,,runs_v2_cadfree/mf_strong_s0/ckpt_r$r.pt"; done
for s in 1 2; do M="$M --map mf_strong_1x_s$s=mf_strong_ppo,$s,1,,runs_v2_cadfree/mf_strong_s$s/ckpt_r47.pt"; done
$E $R/final_eval_mf_strong.json --machine container_autodl --condition main --allow-exceptions $M
S=""; for k in 1 4 10; do r=$((48*k-1)); S="$S --map mf_strong_${k}x_s0=mf_strong_ppo,0,$k,,runs_v2_cadfree/mf_strong_s0/ckpt_r$r.pt"; done
for c in "c025 stress_mf_strong_025.json" "c015 stress_mf_strong_015.json" "jitter stress_mf_strong_jitter.json"; do set -- $c
  $E $R/$2 --machine container_autodl --condition $1 --allow-exceptions $S; done
