"""Evaluation policy for official RLPD runs (runs in the rlpd env, JAX on CPU): the deterministic actor
`agent.eval_actions` that RLPD's own evaluate() uses. The agent is rebuilt from configs/rlpd_config.py (the config
used for training, no overrides) and restored with flax.training.checkpoints as train_finetuning.py saved it.
args: {"repo": ".../ext/rlpd", "ckpt_dir": ".../checkpoints", "step": optional int}
"""
from __future__ import annotations

import importlib.util
import sys

import numpy as np


class _Pol:
    def __init__(self, args):
        sys.path.insert(0, args["repo"])
        import gym
        from flax.training import checkpoints
        from rlpd.agents import SACLearner

        spec = importlib.util.spec_from_file_location("rlpd_cfg", f"{args['repo']}/configs/rlpd_config.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        kwargs = dict(mod.get_config())
        kwargs.pop("model_cls")
        obs_space = gym.spaces.Box(-np.inf, np.inf, (184,), np.float32)
        act_space = gym.spaces.Box(-1.0, 1.0, (6,), np.float32)
        agent = SACLearner.create(0, obs_space, act_space, **kwargs)
        self.agent = checkpoints.restore_checkpoint(args["ckpt_dir"], target=agent, step=args.get("step"))
        if self.agent is agent:
            raise RuntimeError(f"no checkpoint restored from {args['ckpt_dir']}")

    def reset(self, seed: int) -> None:
        pass

    def act(self, obs: np.ndarray) -> np.ndarray:
        return np.asarray(self.agent.eval_actions(obs.astype(np.float32)), np.float64)


def load(args):
    return _Pol(args)
