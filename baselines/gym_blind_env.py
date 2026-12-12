"""Old-gym (0.23) adapter of the shared DreamIn v2 env for RLPD and WSRL (memoryless MLPs -> obs 'stack8', 184).

Registered as `BlindInsertion-v0` with max_episode_steps=240: the env itself never returns done; gym's TimeLimit
ends the episode after 240 steps and marks it `TimeLimit.truncated=True` (a time limit, not a terminal), which is
how both codebases detect truncation. The simulator process is started lazily at the first reset, with the seed
given by env.seed() (both codebases seed their envs).
"""
from __future__ import annotations

import os

import gym
import numpy as np
from gym import spaces

from baselines.blind_env_client import HORIZON, BlindEnvClient

OBS_DIM = 184


class BlindGymEnv(gym.Env):
    metadata = {"render.modes": []}

    def __init__(self, log_path: str | None = None, seed: int | None = None):
        # WSRL passes the seed to the constructor (gym.make(name, seed=seed)); RLPD calls env.seed(seed).
        self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (6,), np.float32)
        self._seed = int(seed or 0)
        self._client = None
        self._log_path = log_path
        self.last_strict = None
        self._pre_reset_state = None  # simulator state just before the latest reset (resume support)
        self._steps_since_reset = None
        self._episode_over = False

    def seed(self, seed=None):
        if self._client is not None:
            raise RuntimeError("seed() after the simulator started")
        self._seed = int(seed or 0)
        return [self._seed]

    def _ensure_client(self):
        if self._client is None:
            log = self._log_path
            if log is None and os.environ.get("BLIND_SIM_LOG"):
                log = f"{os.environ['BLIND_SIM_LOG']}.seed{self._seed}"  # train and eval envs have different seeds
            self._client = BlindEnvClient(seed=self._seed, obs_mode="stack8", log_path=log)
            assert self._client.obs_dim == OBS_DIM

    def reset(self):
        self._ensure_client()
        self._pre_reset_state = self._client.get_state()
        self._steps_since_reset = 0
        self._episode_over = False
        return self._client.reset()

    def resume_state(self):
        """Simulator state for resuming, valid at an episode boundary: right after a reset (then the state before
        that reset is returned, and the caller resets again after restoring) or right after an episode ended
        (the current state; the next reset continues from it). None if the env never started."""
        if self._client is None:
            return None
        if self._steps_since_reset == 0:
            return self._pre_reset_state
        if self._episode_over:
            return self._client.get_state()
        raise RuntimeError(f"resume_state() needs an episode boundary ({self._steps_since_reset} steps since reset)")

    def load_resume_state(self, st) -> None:
        """Restore resume_state() output; the caller then calls reset() (through its wrappers)."""
        if st is None:
            return
        self._ensure_client()
        self._client.set_state(st)

    def step(self, action):
        obs, r, done, info = self._client.step(action)
        self._steps_since_reset += 1
        if done:
            self._episode_over = True
            self.last_strict = bool(info["strict"])
            info["is_success"] = self.last_strict
        # the time limit is applied by gym's TimeLimit wrapper (max_episode_steps=HORIZON)
        return obs, float(r), False, info

    def sim_stats(self) -> dict:
        return self._client.stats() if self._client is not None else {}

    def close(self):
        if self._client is not None:
            self._client.close()
            self._client = None


def register() -> None:
    if "BlindInsertion-v0" not in gym.envs.registry.env_specs:
        gym.register(id="BlindInsertion-v0", entry_point="baselines.gym_blind_env:BlindGymEnv", max_episode_steps=HORIZON)


def pool_d4rl_dict(path: str, only_strict_end: bool = False, drop_timeouts: bool = False) -> dict:
    """The converted pool in D4RL layout (+ timeouts), obs = stack8.
    only_strict_end: keep only the trajectories whose final state is a strict success (BC data, 98 of 1280).
    drop_timeouts: drop the last (time-limit) transition of every trajectory, as d4rl.qlearning_dataset
    (terminate_on_end=False) does for D4RL data in the official RLPD / WSRL loaders (119 of 120 kept)."""
    from baselines.obs_norm import check_pool  # HANDOFF 31 P1: pool and env must use the same input standardisation

    check_pool(path)
    z = np.load(path)
    st, act, rew = z["stack8"], z["act"], z["rew"]
    if only_strict_end:
        keep = z["strict_end"].astype(bool)
        st, act, rew = st[keep], act[keep], rew[keep]
    N, T = act.shape[:2]
    timeouts = np.zeros((N, T), bool)
    timeouts[:, -1] = True
    if drop_timeouts:
        st, act, rew = st[:, :-1], act[:, :-1], rew[:, :-1]  # frames 0..T-1, transitions 0..T-2
        T = T - 1
        timeouts = np.zeros((N, T), bool)
        timeouts[:, -1] = True
    return {
        "observations": st[:, :-1].reshape(N * T, -1).astype(np.float32),
        "next_observations": st[:, 1:].reshape(N * T, -1).astype(np.float32),
        "actions": act.reshape(N * T, -1).astype(np.float32),
        "rewards": rew.reshape(N * T).astype(np.float32),
        "terminals": np.zeros(N * T, np.float32),
        "timeouts": timeouts.reshape(N * T),
    }
