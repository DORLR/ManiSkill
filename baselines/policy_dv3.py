"""Evaluation policy for the official DreamerV3 run (runs in the dv3 env, JAX on CPU).

Builds the agent exactly as dreamerv3/main.py:make_agent does (same config.yaml saved in the run's logdir), with
the observation/action spaces of baselines.dv3_blind_env.BlindDV3 written out (so no simulator is started), and
loads the final checkpoint the way embodied/run/eval_only.py does. Actions come from the official `agent.policy`,
which always samples from the policy distribution (the official code has no deterministic mode); the official
eval script evaluates the same way. That is the PRIMARY number.
SUPPLEMENTARY (HANDOFF 31, clearly labelled): args["deterministic"] = true replaces the policy's sample by its
`.pred()` (for the bounded_normal actor: tanh(mean)), i.e. dreamerv3.agent.sample is patched before the agent is
built; everything else (world-model filtering, checkpoint) is identical.
args: {"repo": ".../ext/dreamerv3", "logdir": run dir, "ckpt": checkpoint dir (default <logdir>/ckpt),
       "deterministic": optional bool (default false)}
"""
from __future__ import annotations

import sys

import numpy as np


class _Pol:
    def __init__(self, args):
        sys.path.insert(0, args["repo"])
        import elements
        import ruamel.yaml as yaml  # noqa: F401
        from dreamerv3.agent import Agent

        self.deterministic = bool(args.get("deterministic", False))
        if self.deterministic:
            import jax

            import dreamerv3.agent as _agent_mod

            _agent_mod.sample = lambda xs: jax.tree.map(lambda x: x.pred(), xs)
            print("DreamerV3 SUPPLEMENTARY deterministic actions: policy .pred() (tanh(mean))", file=sys.stderr, flush=True)

        config = elements.Config.load(f"{args['logdir']}/config.yaml")
        config = config.update({"jax.platform": "cpu", "jax.prealloc": False})
        obs_space = {
            "state": elements.Space(np.float32, (23,)),
            "reward": elements.Space(np.float32),
            "is_first": elements.Space(bool),
            "is_last": elements.Space(bool),
            "is_terminal": elements.Space(bool),
        }
        act_space = {"action": elements.Space(np.float32, (6,), -1.0, 1.0)}
        self.agent = Agent(obs_space, act_space, elements.Config(
            **config.agent, logdir=config.logdir, seed=config.seed, jax=config.jax, batch_size=config.batch_size,
            batch_length=config.batch_length, replay_context=config.replay_context,
            report_length=config.report_length, replica=config.replica, replicas=config.replicas))
        cp = elements.Checkpoint()
        cp.agent = self.agent
        ckpt = args.get("ckpt") or f"{args['logdir']}/ckpt"
        latest = elements.Path(ckpt) / "latest"
        if latest.exists():  # a checkpoint directory (as written by train.py): load the newest checkpoint in it
            ckpt = str(elements.Path(ckpt) / latest.read_text().strip())
        print(f"loading DreamerV3 checkpoint {ckpt}", file=sys.stderr, flush=True)
        cp.load(ckpt, keys=["agent"])
        self.carry = None
        self.first = True

    def reset(self, seed: int) -> None:
        self.carry = self.agent.init_policy(1)
        self.first = True
        # The official policy draws its sampling key from a per-call counter (embodied/jax/agent.py, n_actions).
        # Set it from the evaluator's per-episode seed so an episode's actions do not depend on how many episodes
        # this worker ran before (sampling itself is unchanged).
        with self.agent.n_actions.lock:
            self.agent.n_actions.value = (int(seed) & 0x7FFFFFFF) * 1000

    def act(self, obs: np.ndarray) -> np.ndarray:
        o = {
            "state": obs.astype(np.float32)[None],
            "reward": np.zeros((1,), np.float32),
            "is_first": np.array([self.first]),
            "is_last": np.array([False]),
            "is_terminal": np.array([False]),
        }
        self.first = False
        self.carry, acts, _outs = self.agent.policy(self.carry, o, mode="eval")
        return np.asarray(acts["action"][0], np.float64)


def load(args):
    return _Pol(args)
