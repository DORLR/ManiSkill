#!/bin/bash
# Container installs of the JAX baselines, fast path (2026-12-11): a Chinese pip mirror ONLY (Tsinghua) (no pypi.org fallback,
# which ran at ~100 kB/s), and RLPD reuses the dv3 env's jax 0.4.33 + CUDA wheels through a venv with
# --system-site-packages (same jax version as pinned before; nothing large is downloaded again). PyTorch untouched.
set -x
E=/root/autodl-tmp/envs
export TMPDIR=/root/autodl-tmp/tmp_pip PIP_CACHE_DIR=/root/autodl-tmp/pip_cache
mkdir -p $TMPDIR $PIP_CACHE_DIR
MIRROR="-i https://pypi.tuna.tsinghua.edu.cn/simple"  # aliyun answered 403 on 12-11
echo "start $(date +%T)"

# ---- RLPD: venv on top of dv3 (jax 0.4.33 cuda12, numpy 1.26.4, chex 0.1.90, optax 0.2.5 come from dv3)
rm -rf $E/rlpd
/root/miniconda3/envs/dv3/bin/python -m venv --system-site-packages $E/rlpd && \
$E/rlpd/bin/pip install $MIRROR "flax==0.8.5" "tensorflow-probability==0.24.0" ml_collections "gym==0.23.1" \
   "orbax-checkpoint==0.6.4" absl-py tqdm wandb
RC=$?
# RLPD reads tensorflow_probability.substrates.jax as an attribute; without TensorFlow that needs an explicit import:
cat > $E/rlpd/lib/python3.10/site-packages/sitecustomize.py <<'PY'
try:
    import tensorflow_probability.substrates.jax  # noqa: F401  (env-level fix, see install_envs_container2.sh)
except Exception:
    pass
PY
echo "rlpd rc=$RC $(date +%T)"
$E/rlpd/bin/python -c "import jax, flax, optax, tensorflow_probability as tfp, gym; print(jax.__version__, jax.devices(), flax.__version__, optax.__version__, tfp.__version__, gym.__version__)"

# ---- WSRL: official jax 0.4.20 (cudnn 8.9 build) in its own conda env; pip packages from the mirror, the jaxlib
#      cuda wheel from Google's release page through AutoDL's network accelerator (only for that download).
[ -x $E/wsrl/bin/python ] || /root/miniconda3/bin/conda create -y -p $E/wsrl python=3.10 pip > /dev/null
$E/wsrl/bin/pip install $MIRROR "jax==0.4.20" "nvidia-cudnn-cu12==8.9.7.29" "nvidia-cublas-cu12" "nvidia-cuda-cupti-cu12" \
   "nvidia-cuda-nvcc-cu12" "nvidia-cuda-runtime-cu12" "nvidia-cufft-cu12" "nvidia-cusolver-cu12" "nvidia-cusparse-cu12" \
   "nvidia-nccl-cu12" "nvidia-nvjitlink-cu12" && \
( source /etc/network_turbo >/dev/null; $E/wsrl/bin/pip download --no-deps -d $E/wheels "jaxlib==0.4.20+cuda12.cudnn89" \
   -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html ) && \
$E/wsrl/bin/pip install --no-deps $E/wheels/jaxlib-0.4.20+cuda12.cudnn89-*.whl && \
$E/wsrl/bin/pip install $MIRROR "numpy==1.26.4" "distrax==0.1.2" "chex==0.1.82" "optax==0.1.5" "flax==0.7.5" \
   "orbax-checkpoint==0.3.5" "scipy==1.11.2" "gym==0.23.1" ml_collections absl-py tqdm wandb "tensorflow-probability==0.22.1" \
   "ml_dtypes<0.3" "jax==0.4.20"
$E/wsrl/bin/pip install $MIRROR overrides "einops>=0.6.1" "imageio>=2.31.1" "moviepy>=1.0.3,<2"  # rest of requirements.txt
echo "wsrl rc=$? $(date +%T)"
$E/wsrl/bin/python -c "import jax, flax, optax, distrax, chex, gym; print(jax.__version__, jax.devices(), flax.__version__, optax.__version__, distrax.__version__, chex.__version__)"
echo "done $(date +%T)"
