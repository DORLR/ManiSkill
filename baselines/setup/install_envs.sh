#!/bin/bash
# Separate envs per official codebase on the data disk (root overlay has only ~11 GB free).
# Pins follow each repo's own requirements where they work with the RTX 4080 SUPER / driver (CUDA 13 capable).
set -x
E=/root/autodl-tmp/envs
# temp files and pip cache on the data disk (the root overlay has only a few GB free)
export TMPDIR=/root/autodl-tmp/tmp_pip PIP_CACHE_DIR=/root/autodl-tmp/pip_cache
mkdir -p $TMPDIR $PIP_CACHE_DIR
mkdir -p $E
C=/root/miniconda3/bin/conda
PIPI="-i http://mirrors.aliyun.com/pypi/simple --trusted-host mirrors.aliyun.com --extra-index-url https://pypi.org/simple"
echo "start $(date +%T)"

# ---- TD-MPC2: docker/environment.yaml pins (python 3.11, torch 2.7.1, tensordict 0.8.3, torchrl 0.8.1, hydra 1.3.2, gymnasium 0.29.1, numpy 1.24.4)
[ -x $E/tdmpc2/bin/python ] || $C create -y -p $E/tdmpc2 python=3.11 pip > /dev/null && \
$E/tdmpc2/bin/pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128 && \
$E/tdmpc2/bin/pip install $PIPI tensordict==0.8.3 torchrl==0.8.1 hydra-core==1.3.2 omegaconf==2.3.0 \
   gymnasium==0.29.1 numpy==1.24.4 termcolor pandas tqdm imageio wandb==0.18.7 hydra-submitit-launcher
echo "tdmpc2 rc=$? $(date +%T)"
$E/tdmpc2/bin/python -c "import torch, tensordict, torchrl; print(torch.__version__, torch.cuda.is_available(), tensordict.__version__, torchrl.__version__)"

# ---- RLPD: requirements.txt lower bounds; jax 0.4.33 (cuda12) as in the DreamerV3 env
[ -x $E/rlpd/bin/python ] || $C create -y -p $E/rlpd python=3.10 pip > /dev/null && \
$E/rlpd/bin/pip install $PIPI "jax[cuda12]==0.4.33" "flax==0.8.5" "optax==0.2.3" "tensorflow-probability==0.24.0" ml_collections \
   "gym==0.23.1" "numpy<2" absl-py tqdm wandb "orbax-checkpoint==0.6.4" "chex==0.1.86" "ml_dtypes==0.5.4"
echo "rlpd rc=$? $(date +%T)"
$E/rlpd/bin/python -c "import jax, flax, optax, tensorflow_probability as tfp, gym; print(jax.__version__, jax.devices(), flax.__version__, optax.__version__, tfp.__version__, gym.__version__)"

# ---- WSRL: requirements.txt pins (flax 0.7.5, orbax 0.3.5, distrax 0.1.2, chex 0.1.82, optax 0.1.5, numpy 1.26.4, gym 0.23.1);
#      jax: README says 0.4.20 (cuda11) -> use 0.4.20 with cuda12 wheels if available, else record the change.
[ -x $E/wsrl/bin/python ] || $C create -y -p $E/wsrl python=3.10 pip > /dev/null && \
$E/wsrl/bin/pip install $PIPI "jax[cuda12_pip]==0.4.20" -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html && \
$E/wsrl/bin/pip install $PIPI "numpy==1.26.4" "distrax==0.1.2" "chex==0.1.82" "optax==0.1.5" "flax==0.7.5" "orbax-checkpoint==0.3.5" \
   "scipy==1.11.2" "gym==0.23.1" ml_collections absl-py tqdm wandb "tensorflow-probability==0.22.1"
echo "wsrl rc=$? $(date +%T)"
$E/wsrl/bin/python -c "import jax, flax, optax, distrax, chex, gym; print(jax.__version__, jax.devices(), flax.__version__, optax.__version__, distrax.__version__, chex.__version__)"
echo "done $(date +%T)"
