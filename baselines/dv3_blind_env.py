"""DreamerV3 `embodied.Env` adapter around the shared DreamIn v2 env (obs = o23 per step, recurrent agent).

Fixed 240-step episodes end by time limit: is_last=True, is_terminal=False. `log/strict` (1 on the last step of a
strictly successful episode) is a log key: DreamerV3 removes `log/` keys before the agent and the replay.

Resume: DreamerV3 restarts its envs with the same seeds (hash of run seed and env index) when a run continues from
its checkpoint, which would replay the task sequence (grasps, placement errors) of the first job. The seed is
therefore salted with the number of episodes this env index already finished (counted in its own sim_server.log,
which is appended to): unchanged for a fresh run, a new independent sequence after every restart.
"""
from __future__ import annotations

import os

import elements
import embodied
import numpy as np

from baselines.blind_env_client import BlindEnvClient


def _episodes_logged(path: str) -> int:
    if not os.path.exists(path):
        return 0
    with open(path, "rb") as f:
        return sum(1 for line in f if line.startswith(b'{"time"') and b'"ep_strict"' in line)


class BlindDV3(embodied.Env):
    def __init__(self, task, seed=0, logdir=None):
        assert task == "insert", task
        log_path = None
        seed = int(seed)
        if logdir is not None:
            os.makedirs(str(logdir), exist_ok=True)
            log_path = os.path.join(str(logdir), "sim_server.log")
            n_prev = _episodes_logged(log_path)
            if n_prev:
                seed = hash((seed, n_prev)) % (2 ** 32 - 1)
                print(f"BlindDV3 {logdir}: {n_prev} earlier episodes -> sim seed {seed}", flush=True)
        self._env = BlindEnvClient(seed=seed, obs_mode="o23", log_path=log_path)
        self._done = True

    @property
    def obs_space(self):
        return {
            "state": elements.Space(np.float32, (self._env.obs_dim,)),
            "reward": elements.Space(np.float32),
            "is_first": elements.Space(bool),
            "is_last": elements.Space(bool),
            "is_terminal": elements.Space(bool),
            "log/strict": elements.Space(np.float32),
        }

    @property
    def act_space(self):
        return {
            "action": elements.Space(np.float32, (6,), -1.0, 1.0),
            "reset": elements.Space(bool),
        }

    def step(self, action):
        if action["reset"] or self._done:
            self._done = False
            obs = self._env.reset()
            return self._obs(obs, 0.0, is_first=True)
        obs, rew, done, info = self._env.step(action["action"])
        self._done = bool(done)
        strict = float(info.get("strict", False)) if done else 0.0
        return self._obs(obs, rew, is_last=self._done, strict=strict)

    def _obs(self, obs, rew, is_first=False, is_last=False, strict=0.0):
        return {
            "state": np.asarray(obs, np.float32),
            "reward": np.float32(rew),
            "is_first": is_first,
            "is_last": is_last,
            "is_terminal": False,
            "log/strict": np.float32(strict),
        }

    def close(self):
        self._env.close()
