"""Evaluation policy for official TD-MPC2 runs (tdmpc2 env, torch, on the GPU: the official code is cuda-only).

Builds the config exactly as train.py does (config.yaml + the same overrides + parse_cfg; hydra's
get_original_cwd is only used there to name the log dir, so it is replaced by os.getcwd), sets the env-derived
fields the way envs.make_env does (obs_shape, action_dim, episode_length=240, seed_steps), loads models/final.pt,
and acts like TD-MPC2's own evaluation: agent.act(obs, t0=(first step), eval_mode=True) (MPPI planning).
compile is turned off for inference (execution setting; same weights and planner).
args: {"repo": ".../ext/tdmpc2/tdmpc2", "ckpt": ".../models/final.pt", "overrides": {"model_size": 5, ...}}
"""
from __future__ import annotations

import os
import sys

import numpy as np


class _Pol:
    def __init__(self, args):
        repo = args["repo"]
        sys.path.insert(0, repo)
        os.environ.setdefault("TORCHDYNAMO_INLINE_INBUILT_NN_MODULES", "1")
        import hydra.utils
        import torch
        from omegaconf import OmegaConf

        hydra.utils.get_original_cwd = os.getcwd
        from common.parser import parse_cfg
        from tdmpc2 import TDMPC2

        cfg = OmegaConf.load(os.path.join(repo, "config.yaml"))
        for k, v in dict(args["overrides"]).items():
            cfg[k] = v
        cfg.compile = False
        cfg = parse_cfg(cfg)
        cfg.obs_shape = {cfg.get("obs", "state"): (184,)}
        cfg.action_dim = 6
        cfg.episode_length = 240
        cfg.seed_steps = max(1000, 5 * cfg.episode_length)
        self.torch = torch
        self.agent = TDMPC2(cfg)
        self.agent.load(args["ckpt"])
        self.t = 0

    def reset(self, seed: int) -> None:
        self.t = 0
        self.torch.manual_seed(int(seed))

    def act(self, obs: np.ndarray) -> np.ndarray:
        o = self.torch.from_numpy(obs.astype(np.float32))
        a = self.agent.act(o, t0=(self.t == 0), eval_mode=True)
        self.t += 1
        return a.detach().cpu().numpy().astype(np.float64)


def load(args):
    return _Pol(args)
