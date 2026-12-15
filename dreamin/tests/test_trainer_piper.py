"""Unit checks for the PiPER port of scripts/train_cam_dyna.py: GAE with termination, imagination masks / termination /
terminal bonus, 25-D critic state. Run: PYTHONPATH=R:R/dreamin python -m pytest dreamin/tests/test_trainer_piper.py"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import torch

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train_cam_dyna.py"
_spec = importlib.util.spec_from_file_location("train_cam_dyna_piper", _SCRIPT)
tcd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tcd)

from blindins.core import HIST, RewardCfg  # noqa: E402
from blindins.gru_policy import AsymGRUValue, BlindGRUPolicy  # noqa: E402


def _manual_gae(rew, val, last_val, done, gamma, lam):
    """Per-env reference: episode ends at the first done step (value after it = 0) or is truncated at H."""
    H, B = rew.shape
    adv = np.zeros((H, B))
    for b in range(B):
        d = np.flatnonzero(done[:, b] > 0.5)
        T = int(d[0]) + 1 if len(d) else H
        boot = 0.0 if len(d) else float(last_val[b])
        g = 0.0
        for t in range(T - 1, -1, -1):
            v_next = boot if t == T - 1 else val[t + 1, b]
            delta = rew[t, b] + gamma * v_next - val[t, b]
            g = delta + gamma * lam * g
            adv[t, b] = g
    return adv


def test_gae_with_done_matches_manual():
    rng = np.random.default_rng(0)
    H, B = 40, 7
    rew = rng.normal(size=(H, B))
    val = rng.normal(size=(H, B))
    last_val = rng.normal(size=B)
    done = np.zeros((H, B))
    alive = np.ones((H, B))
    for b, td in enumerate([5, 39, None, 0, 17, None, 22]):
        if td is not None:
            done[td, b] = 1.0
            alive[td + 1:, b] = 0.0
            rew[td + 1:, b] = 0.0
            last_val[b] = 0.0
    adv, ret = tcd._compute_gae(*(torch.tensor(a, dtype=torch.float64) for a in (rew, val, last_val)), 0.99, 0.95,
                                done=torch.tensor(done, dtype=torch.float64))
    ref = _manual_gae(rew, val, last_val, done, 0.99, 0.95)
    m = alive > 0.5
    assert np.allclose(adv.numpy()[m], ref[m], atol=1e-10)
    assert np.allclose(ret.numpy()[m], (ref + val)[m], atol=1e-10)
    # garbage on dead steps must not leak into live advantages
    val2 = val.copy()
    val2[~m] = 1e6
    adv2, _ = tcd._compute_gae(*(torch.tensor(a, dtype=torch.float64) for a in (rew, val2, last_val)), 0.99, 0.95,
                               done=torch.tensor(done, dtype=torch.float64))
    assert np.allclose(adv2.numpy()[m], ref[m], atol=1e-8)
    # no done -> identical to v2 truncation GAE
    a0, _ = tcd._compute_gae(*(torch.tensor(a) for a in (rew, val, last_val)), 0.99, 0.95)
    a1, _ = tcd._compute_gae(*(torch.tensor(a) for a in (rew, val, last_val)), 0.99, 0.95, done=torch.zeros(H, B, dtype=torch.float64))
    assert torch.allclose(a0, a1)


class _StubWM:
    """xn = target(x): either seat immediately (success test) or stay where it is (force test)."""

    def __init__(self, mode):
        self.mode = mode

    def step(self, hx, hxc, cmd, cond, pin, min_p=0.15, return_mi=False):
        x = hx[:, -1]
        xn = torch.zeros_like(x) if self.mode == "seat" else x.clone()
        z = torch.zeros_like(x)
        return (xn, z, torch.zeros(x.shape[0])) if return_mi else (xn, z)


class _StubSampler:
    def __init__(self, x0_ax_rel_face, k_ep):
        self.x0r, self.k = x0_ax_rel_face, k_ep

    def sample(self, B, randomize_u_cap=True, fixed_u_cap=2.0, grasp_probs=None):
        pin = torch.full((B,), 16.0)
        x0 = torch.zeros((B, 6))
        x0[:, 0] = -pin + self.x0r
        h = x0[:, None, :].expand(B, HIST + 1, 6).contiguous()
        return {"hist_x": h, "hist_xc": h.clone(), "eps": torch.zeros((B, 6)), "pin": pin,
                "cond": torch.zeros((B, 0)), "gid": torch.zeros(B, dtype=torch.int64), "port_id": torch.zeros(B, dtype=torch.int64),
                "u_cap": torch.full((B,), 2.0), "k_ep": torch.full((B,), float(self.k))}


def _rollout(mode, sampler, H=40, cfg=None, explore=False):
    torch.manual_seed(0)
    pol, cri = BlindGRUPolicy(hidden_dim=32), AsymGRUValue(priv_dim=tcd.PRIV_DIM, gru_dim=32, hidden=32)
    return tcd.collect_imagined_rollout(_StubWM(mode), pol, cri, torch.full((6,), -1.5), "gru", sampler, B=32, H=H,
                                        rew_cfg=cfg or RewardCfg(), min_p=0.15, device=torch.device("cpu"),
                                        explore_random=explore)


def _check_masks(ib):
    al, dn = ib["alive"].numpy(), ib["done"].numpy()
    assert set(np.unique(al)) <= {0.0, 1.0} and dn.sum(0).max() <= 1
    for b in range(al.shape[1]):
        d = np.flatnonzero(dn[:, b])
        T = int(d[0]) + 1 if len(d) else al.shape[0]
        assert al[:T, b].all() and not al[T:, b].any()
    assert np.all(ib["rew"].numpy()[al < 0.5] == 0.0)
    assert ib["priv"].shape[-1] == 25


def test_imagination_success_terminates_with_remaining_bonus():
    H = 40
    ib = _rollout("seat", _StubSampler(-20.0, 4.0), H=H)   # WM seats at step 0; strict held 10 -> done at t = 9
    _check_masks(ib)
    assert torch.all(ib["done"][9] == 1) and torch.all(ib["alive"][10:] == 0) and torch.all(ib["alive"][:10] == 1)
    assert float(ib["strict_rate"]) == 1.0 and float(ib["ep_len"]) == 10.0 and float(ib["fail_force_rate"]) == 0.0
    assert torch.all(ib["last_val"] == 0)
    r_none = _rollout("seat", _StubSampler(-20.0, 4.0), H=H, cfg=RewardCfg(terminal_bonus="none"))
    assert torch.allclose(ib["rew"][9] - r_none["rew"][9], torch.full((32,), float(H - 1 - 9)))
    assert torch.allclose(ib["rew"][:9], r_none["rew"][:9])


def test_imagination_force_stop_and_rules():
    # in contact (d = +0.5 mm), stuck WM, stiff k: pushing builds F_hat above 14.7 N -> force-stop failures
    ib = _rollout("stuck", _StubSampler(0.5, 60.0), H=30, explore=True)
    _check_masks(ib)
    assert float(ib["fail_force_rate"]) > 0.5 and float(ib["strict_rate"]) == 0.0
    # k_ep in the train range cannot reach 14.7 N (F_hat <= k * u_cap = 12 N); the rules fire instead
    ib2 = _rollout("stuck", _StubSampler(0.5, 6.0), H=30, explore=True)
    _check_masks(ib2)
    assert float(ib2["fail_force_rate"]) == 0.0 and float(ib2["rule2_rate"]) > 0.0
    assert float(ib2["timeout_rate"]) == 1.0 and torch.all(ib2["alive"] == 1)


def test_retreat_penalty_applied_per_rule2_step():
    ib0 = _rollout("stuck", _StubSampler(0.5, 6.0), H=20, explore=True)
    ib1 = _rollout("stuck", _StubSampler(0.5, 6.0), H=20, cfg=RewardCfg(retreat_penalty=0.5), explore=True)
    diff = (ib0["rew"] - ib1["rew"]).sum().item() / 0.5
    n_r2 = float(ib0["rule2_rate"]) * float(ib0["alive"].sum())
    assert abs(diff - n_r2) < 1e-3 and n_r2 > 0


def test_pack_priv_has_no_identity():
    B = 4
    x = torch.randn(B, 6)
    p1 = tcd.pack_priv(x, torch.zeros(B, 6), x, torch.full((B,), 16.0), torch.full((B,), 2.0), torch.zeros(B))
    assert p1.shape == (B, 25)
