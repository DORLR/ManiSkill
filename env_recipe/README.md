# Env `envs/wmins_piper` (recipe)
Copy of the container `wmins`/rs2 `paf` package set (paf itself untouched; its freeze was read only).
1. `mamba create -p envs/wmins_piper python=3.11`
2. `pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128`
3. `pip install -r req_base.txt` (paf freeze minus torch/nvidia/triton/editables), then `pip install setuptools==69.5.1` (sapien needs pkg_resources)
4. `pip install --no-deps -e third_party/ms_automate-autodl -e third_party/ms_automate-autodl/world_model`
Full result: `wmins_piper_freeze.txt`. sapien 3.0.0b1, torch 2.8.0+cu128 (CUDA OK on GPU 0).
