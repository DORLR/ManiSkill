#!/bin/bash
# Build the baseline Python envs on an Alliance cluster (Fir / Trillium): python module + venv, same package
# versions as the AutoDL container (wmins/dv3 from the container's pip freeze; tdmpc2/rlpd/wsrl as install_envs.sh).
# Alliance pip refuses manylinux wheels: during pip only, a patched _manylinux.py (always compatible) is put on
# PYTHONPATH and the Alliance wheelhouse config is disabled (PyPI index).
# Usage: install_envs_alliance.sh ENVS_DIR REPO_ROOT [which ...]   (which: wmins dv3 tdmpc2 rlpd wsrl; default all)
set -u
E=$1; ROOT=$2; shift 2
WHICH=${*:-wmins dv3 tdmpc2 rlpd wsrl}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
mkdir -p "$E/pipfix"
cat > "$E/pipfix/_manylinux.py" <<'PY'
manylinux1_compatible = True
manylinux2010_compatible = True
manylinux2014_compatible = True
def manylinux_compatible(*_, **__):
    return True
PY
module load StdEnv/2023 2>/dev/null
mkvenv() {  # name python_version
  module load python/$2
  [ -x "$E/$1/bin/python" ] || python -m venv "$E/$1"
  module unload python
}
PIP() {  # env args...
  local env=$1; shift
  PYTHONPATH="$E/pipfix" PIP_CONFIG_FILE=/dev/null "$E/$env/bin/pip" install --index-url https://pypi.org/simple "$@"
}
for w in $WHICH; do
  echo "=== $w $(date +%T)"
  case $w in
    wmins|dv3)
      mkvenv $w 3.10
      PIP $w --upgrade pip
      grep -v "^-e \|^mani_skill" "$HERE/${w}_freeze.txt" > "$E/${w}_req.txt"
      PIP $w -r "$E/${w}_req.txt" && PIP $w --no-deps -e "$ROOT/third_party/ManiSkill"
      ;;
    tdmpc2)
      mkvenv tdmpc2 3.11
      PIP tdmpc2 --upgrade pip
      PIP tdmpc2 torch==2.7.1 --extra-index-url https://download.pytorch.org/whl/cu128 && \
      PIP tdmpc2 tensordict==0.8.3 torchrl==0.8.1 hydra-core==1.3.2 omegaconf==2.3.0 gymnasium==0.29.1 numpy==1.24.4 \
          termcolor pandas tqdm imageio wandb==0.18.7 hydra-submitit-launcher
      ;;
    rlpd)
      mkvenv rlpd 3.10
      PIP rlpd --upgrade pip
      PIP rlpd "jax[cuda12]==0.4.33" "flax==0.8.5" "optax==0.2.3" "tensorflow-probability==0.24.0" ml_collections \
          "gym==0.23.1" "numpy<2" absl-py tqdm wandb "orbax-checkpoint==0.6.4" "chex==0.1.86" "ml_dtypes==0.5.4"
      ;;
    wsrl)
      mkvenv wsrl 3.10
      PIP wsrl --upgrade pip
      PIP wsrl "jax[cuda12_pip]==0.4.20" -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html && \
      PIP wsrl "numpy==1.26.4" "distrax==0.1.2" "chex==0.1.82" "optax==0.1.5" "flax==0.7.5" "orbax-checkpoint==0.3.5" \
          "scipy==1.11.2" "gym==0.23.1" ml_collections absl-py tqdm wandb "tensorflow-probability==0.22.1"
      ;;
  esac
  echo "$w rc=$? $(date +%T)"
done
