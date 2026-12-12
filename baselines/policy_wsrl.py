"""Evaluation policy for official WSRL runs (wsrl env, JAX on CPU).

Rebuilds the agent named by args agent/config (online SAC: experiments/configs/train_config.py:locomotion_wsrl, the
training config, no overrides), restores the final online checkpoint with flax.training.checkpoints (as finetune.py saved it), and acts
like WSRL's evaluation: `agent.sample_actions(obs, argmax=True)` (deterministic_eval default True), clipped to
+-clip_action (0.99999). The training env wraps the shared env with RescaleAction(-0.99999, 0.99999) for the
'locomotion'-type handling, so the env action is a / 0.99999; we return that.
Also used for BC (WSRL's BCAgent, config blind_bc): args agent="bc", config="blind_bc".
args: {"repo": ".../ext/wsrl", "ckpt": ".../checkpoint_<step>", "clip_action": 0.99999,
       "agent": "sac" | "bc", "config": "locomotion_wsrl" | "blind_bc"}   (agent and config required, HANDOFF 34 C:
       a BC descriptor without them would otherwise silently load as the SAC agent)
"""
from __future__ import annotations

import sys

import numpy as np


class _Pol:
    def __init__(self, args):
        sys.path.insert(0, args["repo"])
        import jax
        from flax.training import checkpoints

        from experiments.configs.train_config import get_config
        from wsrl.agents import agents

        cfg = get_config(args["config"])  # HANDOFF 34 C: required, no default
        obs = np.zeros((1, 184), np.float32)
        act = np.zeros((1, 6), np.float32)
        agent = agents[args["agent"]].create(rng=jax.random.PRNGKey(0), observations=obs, actions=act, encoder_def=None,
                                     **cfg.agent_kwargs)
        self.agent = checkpoints.restore_checkpoint(args["ckpt"], target=agent)
        if self.agent is agent:
            raise RuntimeError(f"no checkpoint restored from {args['ckpt']}")
        from baselines.policy_rlpd import check_full_restore

        check_full_restore(self.agent, args["ckpt"])
        self.clip = float(args.get("clip_action", 0.99999))

    def reset(self, seed: int) -> None:
        pass

    def act(self, obs: np.ndarray) -> np.ndarray:
        a = np.asarray(self.agent.sample_actions(obs.astype(np.float32), argmax=True), np.float64)
        a = np.clip(a, -self.clip, self.clip)
        # gym.wrappers.RescaleAction(env, -clip, clip) maps [-clip, clip] linearly onto the env's [-1, 1]
        return a / self.clip


def load(args):
    return _Pol(args)
