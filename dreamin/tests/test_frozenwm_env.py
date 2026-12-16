"""HANDOFF 17-Y: the frozen-WM VecEnv step equals the trainer's imagined rollout step."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_trainer_piper as ttp  # noqa: E402  (stubs: _StubWM, _StubSampler, _PushPolicy, _ConstCritic)

from blindins.core import RewardCfg  # noqa: E402
from blindins.wm_vec_env import FrozenWMVecEnv, imagined_eval  # noqa: E402

CPU = torch.device("cpu")


def _env(wm, gaps, H, margin=None):
    return FrozenWMVecEnv(wm, ttp._StubSampler(gaps), len(gaps), H, RewardCfg(), 0.15, CPU,
                          np.zeros(6), np.ones(6), np.ones(6), ttp.ACT_SCALE, stop_margin=margin)


@pytest.mark.parametrize("mode,gaps,margin", [
    ("hole", [-6.0, -2.0, -0.5, 0.5, 2.0, -9.0, -3.0, 1.0], None),
    ("stuck", [-2.0] * 8, None),
    ("stuck", [-2.0] * 8, (4.0, 0.0)),
])
def test_env_step_equals_imagined_rollout(mode, gaps, margin):
    H = 30
    kw = {} if mode == "hole" else {"k": 8.0}
    torch.manual_seed(0)
    ib = ttp.tcd.collect_imagined_rollout(ttp._StubWM(mode, **kw), ttp._PushPolicy(), ttp._ConstCritic(),
                                          torch.zeros(6), ttp._StubSampler(gaps), B=len(gaps), H=H,
                                          rew_cfg=RewardCfg(), min_p=0.15, device=CPU, log_std_max=-30.0,
                                          stop_margin=margin)
    env = _env(ttp._StubWM(mode, **kw), gaps, H, margin)
    u = torch.tanh(ttp._PushPolicy().pre).expand(len(gaps), 6)
    alive = ib["alive"].numpy() > 0.5
    ended = np.zeros(len(gaps), bool)
    for t in range(H):
        _, r, term, trunc, code = env.step_t(u)
        m = alive[t]
        assert np.allclose(r.numpy()[m], ib["rew"][t].numpy()[m], atol=1e-5), (t, r, ib["rew"][t])
        assert np.array_equal(term.numpy()[m], ib["done"][t].numpy()[m] > 0.5), t
        ended |= term.numpy() & m
        if t == H - 1:   # rollout time-outs are truncations in the env
            assert np.array_equal(trunc.numpy(), ~ended)
    # outcome rates agree with the rollout's
    if mode == "stuck" and margin is None:
        assert float(ib["strict_rate"]) == 0.0


def test_env_obs_normalisation_and_vecenv_api():
    gaps = [-2.0] * 4
    env = FrozenWMVecEnv(ttp._StubWM("stuck"), ttp._StubSampler(gaps), 4, 5, RewardCfg(), 0.15, CPU,
                         np.full(6, 1.0), np.full(6, 2.0), np.full(6, 4.0), ttp.ACT_SCALE)
    o = env._obs()
    xg = env.s["hx"][:, -1] + env.s["eps"]
    assert torch.allclose(o[:, :6], (xg - 1.0) / 2.0) and torch.allclose(o[:, 6:], env.s["w_obs"] / 4.0)
    assert env.observation_space.shape == (12,) and env.action_space.shape == (6,)


def test_imagined_eval_counts_outcomes():
    # stuck plant, weak push: every episode times out at H
    class _S(ttp._StubSampler):
        def sample(self, B, randomize_u_cap=True, fixed_u_cap=2.0, grasp_probs=None):
            self.gaps = [-2.0] * B
            return super().sample(B, randomize_u_cap, fixed_u_cap, grasp_probs)
    env = FrozenWMVecEnv(ttp._StubWM("stuck"), _S([-2.0] * 8), 8, 6, RewardCfg(), 0.15, CPU,
                         np.zeros(6), np.ones(6), np.ones(6), ttp.ACT_SCALE)
    res = imagined_eval(env, lambda o, f: torch.zeros((8, 6)), 16)
    assert res["timeout"] == 1.0 and res["episodes"] >= 16 and res["mean_len"] == 6.0
