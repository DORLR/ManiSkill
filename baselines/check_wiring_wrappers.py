"""Wiring check A/C, step 1 (runs in the rlpd or the wsrl python): push the converted pool actions of the strict-success
trajectories through the EXACT gym wrapper stack each codebase puts around BlindInsertion-v0 and record the action that
reaches the base env. Usage: python check_wiring_wrappers.py rlpd|wsrl POOL.npz OUT.npz
"""
import sys

import gym
import numpy as np
from gym import spaces

alg, pool_path, out = sys.argv[1:4]


class Rec(gym.Env):
    observation_space = spaces.Box(-np.inf, np.inf, (184,), np.float32)
    action_space = spaces.Box(-1.0, 1.0, (6,), np.float32)

    def __init__(self):
        self.got = None

    def reset(self, **kw):
        return np.zeros(184, np.float32)

    def step(self, a):
        self.got = np.array(a, dtype=np.float64)
        return np.zeros(184, np.float32), 0.0, False, {}

    def seed(self, seed=None):
        return [seed]


p = np.load(pool_path)
idx = np.nonzero(p["strict_end"])[0]
acts = p["act"][idx]  # (n, 120, 6), what the replay buffers / datasets hold
base = Rec()
if alg == "rlpd":
    sys.path.insert(0, sys.argv[4] if len(sys.argv) > 4 else ".")
    from rlpd.wrappers import wrap_gym
    env = wrap_gym(base, rescale_actions=True)
    pol = acts  # RLPD stores pool actions unchanged; the policy acts in [-1, 1]
else:
    clip = 0.99999
    env = gym.wrappers.ClipAction(gym.wrappers.RescaleAction(base, -clip, clip))  # make_gym_env, type "blind"
    pol = np.clip(acts, -clip, clip)  # finetune.py clips dataset actions to +-clip_action
env.reset()
got = np.zeros_like(acts, dtype=np.float64)
for i in range(acts.shape[0]):
    for t in range(acts.shape[1]):
        env.step(pol[i, t].astype(np.float32))
        got[i, t] = base.got
print(alg, "trajs", len(idx), "max |env action - pool action|", float(np.abs(got - acts).max()))
np.savez(out, idx=idx, env_act=got)
