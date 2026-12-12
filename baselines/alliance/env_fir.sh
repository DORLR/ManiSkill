# Sourced by Alliance (Fir) job scripts: modules + the path variables read by baselines/paths.sh.
type module >/dev/null 2>&1 || source /etc/profile
set +u; module load StdEnv/2023 >/dev/null 2>&1; set -u
P=/project/def-cglee/qingxin
export BL_ROOT=$P/bi2 BL_POOL=$P/bi2/bl_runs/pool/pool_conv_C_s20261210_std.npz
export BL_PY_DV3=$P/envs/dv3/bin/python BL_PY_TDMPC2=$P/envs/tdmpc2/bin/python BL_PY_RLPD=$P/envs/rlpd/bin/python \
  BL_PY_WSRL=$P/envs/wsrl/bin/python BLIND_SIM_PY=$P/envs/wmins/bin/python
export BL_RUNS=/scratch/$USER/bl_runs PYTHONDONTWRITEBYTECODE=1
