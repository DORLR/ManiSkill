"""Evaluation policy for official RLPD runs (runs in the rlpd env, JAX on CPU): the deterministic actor
`agent.eval_actions` that RLPD's own evaluate() uses. The agent is rebuilt from configs/rlpd_config.py with the
SAME --config.* overrides as training (args["config_overrides"], required; HANDOFF 31 P2: backup_entropy False,
hidden_dims (256, 256, 256)) and restored with flax.training.checkpoints as train_finetuning.py saved it; a restore
that does not use every checkpoint leaf is refused (check_full_restore).
args: {"repo": ".../ext/rlpd", "ckpt_dir": ".../checkpoints", "step": optional int,
       "config_overrides": {"backup_entropy": false, "hidden_dims": [256, 256, 256]}}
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
        if "config_overrides" not in args:
            raise KeyError("args['config_overrides'] is required: the --config.* overrides used for training (HANDOFF 31 P2)")
        ov = dict(args["config_overrides"])
        if "hidden_dims" in ov:
            ov["hidden_dims"] = tuple(int(h) for h in ov["hidden_dims"])
        unknown = set(ov) - set(kwargs)
        if unknown:
            raise KeyError(f"unknown config overrides {unknown}")
        kwargs.update(ov)
        obs_space = gym.spaces.Box(-np.inf, np.inf, (184,), np.float32)
        act_space = gym.spaces.Box(-1.0, 1.0, (6,), np.float32)
        agent = SACLearner.create(0, obs_space, act_space, **kwargs)
        self.agent = checkpoints.restore_checkpoint(args["ckpt_dir"], target=agent, step=args.get("step"))
        if self.agent is agent:
            raise RuntimeError(f"no checkpoint restored from {args['ckpt_dir']}")
        check_full_restore(self.agent, args["ckpt_dir"], args.get("step"))

    def reset(self, seed: int) -> None:
        pass

    def act(self, obs: np.ndarray) -> np.ndarray:
        return np.asarray(self.agent.eval_actions(obs.astype(np.float32)), np.float64)


def check_full_restore(restored, ckpt_dir, step=None) -> None:
    """Refuse a partial restore: flax restores into a target whose keys are a SUBSET of the checkpoint's without an
    error (e.g. a 2-layer target from a 3-layer checkpoint). The restored tree must have exactly the checkpoint's
    leaves (paths and shapes)."""
    from flax import serialization, traverse_util
    from flax.training import checkpoints

    import os

    path = ckpt_dir
    if step is not None or not os.path.basename(os.path.normpath(ckpt_dir)).startswith("checkpoint_"):
        path = os.path.join(ckpt_dir, f"checkpoint_{step}") if step is not None else checkpoints.latest_checkpoint(ckpt_dir)
    if os.path.isdir(path) and os.path.exists(os.path.join(path, "_METADATA")):
        # orbax checkpoint (RLPD env): the stored tree's metadata gives every leaf path and shape without restoring
        import orbax.checkpoint as ocp

        raw = ocp.PyTreeCheckpointer().metadata(path)
        raw = getattr(raw, "tree", raw)
    else:  # legacy flax msgpack checkpoint (WSRL env)
        raw = checkpoints.restore_checkpoint(ckpt_dir, target=None, step=step)

    def leaves(tree):
        flat = traverse_util.flatten_dict(tree, keep_empty_nodes=False) if isinstance(tree, dict) else {}
        return {"/".join(map(str, k)): tuple(getattr(v, "shape", None) or np.shape(v)) for k, v in flat.items()}

    # network parameters only (optimizer states hold empty nodes that serialise differently)
    a = {k: v for k, v in leaves(serialization.to_state_dict(restored)).items() if "params" in k.split("/")}
    b = {k: v for k, v in leaves(raw).items() if "params" in k.split("/")}
    if not a:
        raise RuntimeError(f"no network parameters found in {ckpt_dir}")
    if a != b:
        diff = sorted(set(a.items()) ^ set(b.items()))[:6]
        raise RuntimeError(f"checkpoint {ckpt_dir} does not match the rebuilt agent (first differences: {diff})")


def load(args):
    return _Pol(args)
