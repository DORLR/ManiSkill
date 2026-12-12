# Sourced by the run_*.sh launchers. Every machine-specific path can be overridden by an environment variable,
# so the same code runs on the AutoDL container and on other clusters (e.g. Alliance Fir).
#   BL_ROOT     repository root (default: the parent of this file's directory)
#   BL_POOL     converted offline pool .npz
#   BL_PY_DV3 / BL_PY_TDMPC2 / BL_PY_RLPD / BL_PY_WSRL   python of each baseline env
#   BLIND_SIM_PY  python of the simulator env (read by blind_env_client.py)
_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${BL_ROOT:-$(cd "$_here/.." && pwd)}"
POOL="${BL_POOL:-/root/autodl-tmp/bl_runs/pool/pool_conv_C_s20261210_std.npz}"  # HANDOFF 31 P1: standardised pool
PY_DV3="${BL_PY_DV3:-/root/miniconda3/envs/dv3/bin/python}"
PY_TDMPC2="${BL_PY_TDMPC2:-/root/autodl-tmp/envs/tdmpc2/bin/python}"
PY_RLPD="${BL_PY_RLPD:-/root/autodl-tmp/envs/rlpd/bin/python}"
PY_WSRL="${BL_PY_WSRL:-/root/autodl-tmp/envs/wsrl/bin/python}"
export BLIND_SIM_PY="${BLIND_SIM_PY:-/root/miniconda3/envs/wmins/bin/python}"
[[ -x "$BLIND_SIM_PY" ]] || { echo "BLIND_SIM_PY=$BLIND_SIM_PY is not executable"; exit 1; }
# HANDOFF 31 P1: every env server standardises its observations with these constants; pool loaders check the match
export BL_OBS_NORM="${BL_OBS_NORM-$ROOT/baselines/obs_norm_o23.json}"
# bl_record_norm DIR: write DIR/obs_norm_sha256 (the constants' sha256, or "raw"); make_ext_ckpt.py reads it, so an
# evaluation descriptor always matches the inputs its policy was trained on. A resumed run must keep the same value.
bl_record_norm() {
  local v=raw
  [[ -n "$BL_OBS_NORM" ]] && v=$(sed -n 's/.*"sha256": *"\([0-9a-f]\{64\}\)".*/\1/p' "$BL_OBS_NORM")
  [[ -n "$v" ]] || { echo "no sha256 in $BL_OBS_NORM"; exit 1; }
  mkdir -p "$1"
  if [[ -f "$1/obs_norm_sha256" ]]; then [[ "$(cat "$1/obs_norm_sha256")" == "$v" ]] || { echo "$1 was trained with obs_norm $(cat "$1/obs_norm_sha256"), now $v"; exit 1; }
  else echo "$v" > "$1/obs_norm_sha256"; fi
}
ONE_X=414720  # DreamIn's real-simulator budget (18 rounds x 96 episodes x 240 steps)
SNAP=$(( ONE_X / 18 ))  # HANDOFF 32: one DreamIn round = 23,040 env steps; agent snapshots every SNAP up to 1x
for _f in "$POOL"; do [[ -f "$_f" ]] || { echo "missing $_f (set BL_POOL)"; exit 1; }; done
# AutoDL container (50 GB data disk): deflate resume states by default (see resume_util.py); clusters keep them raw
if [[ -d /root/autodl-tmp ]]; then export BL_RESUME_COMPRESS="${BL_RESUME_COMPRESS:-1}"; fi
