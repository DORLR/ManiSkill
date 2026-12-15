"""Unit checks for the PiPER port of scripts/train_cam_dyna.py: GAE with termination, imagination masks / termination /
terminal bonus, 25-D critic state. Run: PYTHONPATH=R:R/dreamin python -m pytest dreamin/tests/test_trainer_piper.py"""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train_cam_dyna.py"
_spec = importlib.util.spec_from_file_location("train_cam_dyna_piper", _SCRIPT)
tcd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tcd)

from blindins.core import HIST, RewardCfg  # noqa: E402
from blindins.gru_policy import AsymGRUValue, BlindGRUPolicy  # noqa: E402
from blindins.piper_episode import PiperEpisode  # noqa: E402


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
    """'seat': perfect axial tracking xn[0] = min(cmd[0], 0), lateral / rotation 0 (reaches and holds the seat);
    'stuck': x never moves (force test);
    'track': axial follows cmd but is blocked at the face (x_ax <= -L) unless the pins are aligned (|y|, |z| <= 0.5 mm,
    rotation 0), then at the bottom (x_ax <= 0); lateral / rotation stay at their start values."""

    def __init__(self, mode):
        self.mode = mode

    def step(self, hx, hxc, cmd, cond, pin, min_p=0.15, return_mi=False):
        x = hx[:, -1]
        if self.mode == "seat":
            xn = torch.zeros_like(x)
            xn[:, 0] = cmd[:, 0].clamp(max=0.0)
        elif self.mode == "track":
            xn = x.clone()
            aligned = (x[:, 1:3].abs() <= 0.5).all(dim=-1)
            block = torch.where(aligned, torch.zeros_like(pin), -pin)
            xn[:, 0] = torch.minimum(cmd[:, 0], block)
        else:
            xn = x.clone()
        z = torch.zeros_like(x)
        return (xn, z, torch.zeros(x.shape[0])) if return_mi else (xn, z)


class _StubSampler:
    def __init__(self, x0_ax_rel_face, k_ep, lat_mm=0.0):
        self.x0r, self.k, self.lat = x0_ax_rel_face, k_ep, lat_mm

    def sample(self, B, randomize_u_cap=True, fixed_u_cap=2.0, grasp_probs=None):
        pin = torch.full((B,), 16.0)
        x0 = torch.zeros((B, 6))
        x0[:, 0] = -pin + self.x0r
        x0[:, 1] = self.lat
        pins = torch.zeros((B, 4, 2))
        pins[:, 1, 0] = 2.5  # two-pin layout (mm), padded to 4
        mask = torch.zeros((B, 4), dtype=torch.bool)
        mask[:, :2] = True
        h = x0[:, None, :].expand(B, HIST + 1, 6).contiguous()
        return {"hist_x": h, "hist_xc": h.clone(), "eps": torch.zeros((B, 6)), "pin": pin,
                "cond": torch.zeros((B, 0)), "gid": torch.zeros(B, dtype=torch.int64), "port_id": torch.zeros(B, dtype=torch.int64),
                "u_cap": torch.full((B,), 2.0), "k_ep": torch.full((B,), float(self.k)),
                "pins_yz_mm": pins, "pin_mask": mask}


def _rollout(mode, sampler, H=40, cfg=None, explore=False, push_policy=False):
    torch.manual_seed(0)
    pol, cri = BlindGRUPolicy(hidden_dim=32), AsymGRUValue(priv_dim=tcd.PRIV_DIM, gru_dim=32, hidden=32)
    log_std = torch.full((6,), -1.5)
    if push_policy:  # deterministic-ish straight axial push: tanh(pre) = [0.9, 0, ...], std 0.04
        last = pol.act_head[-1]
        with torch.no_grad():
            last.weight.zero_()
            last.bias.zero_()
            last.bias[0] = float(np.arctanh(0.9))
        log_std = torch.full((6,), -10.0)
    return tcd.collect_imagined_rollout(_StubWM(mode), pol, cri, log_std, "gru", sampler, B=32, H=H,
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
    H = 80
    # k_ep = 0 -> F_hat = 0 (no rules, no force stop); start 1 mm before the seat, axial pushes seat it
    ib = _rollout("seat", _StubSampler(16.0 - 1.0, 0.0), H=H, explore=True)
    _check_masks(ib)
    assert float(ib["strict_rate"]) > 0.9 and float(ib["fail_force_rate"]) == 0.0
    dn = ib["done"].numpy()
    t_done = dn.argmax(0)
    assert np.all(t_done >= 9)  # strict must be held 10 consecutive steps
    done_any = dn.sum(0) > 0
    assert torch.all(ib["last_val"][torch.from_numpy(done_any)] == 0)
    r_none = _rollout("seat", _StubSampler(16.0 - 1.0, 0.0), H=H, cfg=RewardCfg(terminal_bonus="none"), explore=True)
    diff = (ib["rew"] - r_none["rew"]).numpy()
    for b in np.flatnonzero(done_any):
        exp = np.zeros(H)
        exp[t_done[b]] = H - 1 - t_done[b]
        assert np.allclose(diff[:, b], exp, atol=1e-4)


def test_imagination_force_stop_and_rules():
    # cmd 3 mm past the face, stuck WM, stiff k: F_hat = k (c_ax + L) > 14.7 N after the step -> force stop at t = 0
    ib = _rollout("stuck", _StubSampler(3.0, 60.0), H=30, explore=True)
    _check_masks(ib)
    assert float(ib["fail_force_rate"]) == 1.0 and torch.all(ib["done"][0] == 1) and float(ib["strict_rate"]) == 0.0
    # k = 6: F_hat_0 = 18 N -> rule 2 retreat (cmd -0.9) -> 12.6 N after the step, then decreasing: no stop
    ib2 = _rollout("stuck", _StubSampler(3.0, 6.0), H=30, explore=True)
    _check_masks(ib2)
    assert float(ib2["fail_force_rate"]) == 0.0 and float(ib2["rule2_rate"]) > 0.0
    assert float(ib2["timeout_rate"]) == 1.0 and torch.all(ib2["alive"] == 1)


def test_retreat_penalty_applied_per_rule2_step():
    ib0 = _rollout("stuck", _StubSampler(3.0, 6.0), H=20, explore=True)
    ib1 = _rollout("stuck", _StubSampler(3.0, 6.0), H=20, cfg=RewardCfg(retreat_penalty=0.5), explore=True)
    diff = (ib0["rew"] - ib1["rew"]).sum().item() / 0.5
    n_r2 = float(ib0["rule2_rate"]) * float(ib0["alive"].sum())
    assert abs(diff - n_r2) < 1e-3 and n_r2 > 0


def test_pack_priv_has_no_identity():
    B = 4
    x = torch.randn(B, 6)
    p1 = tcd.pack_priv(x, torch.zeros(B, 6), x, torch.full((B,), 16.0), torch.full((B,), 2.0), torch.zeros(B))
    assert p1.shape == (B, 25)


def test_aligned_straight_push_seats_misaligned_gets_rule2():
    # aligned (0.2 mm lateral): tips pass the face, block = bottom, near-seat entered -> no rule 2, success
    ib = _rollout("track", _StubSampler(-10.0, 4.0, lat_mm=0.2), H=80, push_policy=True)
    _check_masks(ib)
    assert float(ib["rule2_rate"]) == 0.0 and float(ib["strict_rate"]) == 1.0 and float(ib["fail_force_rate"]) == 0.0
    # misaligned (1.0 mm lateral): blocked at the face, F_hat = k (c_ax + L) >= 3 N -> rule 2 retreats, no success
    ib2 = _rollout("track", _StubSampler(-10.0, 4.0, lat_mm=1.0), H=80, push_policy=True)
    _check_masks(ib2)
    assert float(ib2["rule2_rate"]) > 0.0 and float(ib2["strict_rate"]) == 0.0


class _StubSim:
    """Minimal PiperInsertion stand-in for PiperEpisode.step: free air, strict pose true on every step, force stop on
    the steps listed in `stop_steps` (1-based)."""

    def __init__(self, stop_steps=()):
        self.stop_steps, self.n = set(stop_steps), 0
        self.pin_mm = 16.0
        self.port = SimpleNamespace(pins=[SimpleNamespace(center_yz_m=(0.0, 0.0))])

    def reset(self, spec):
        return np.zeros(6)

    def force_port(self, noisy=True):
        return np.zeros(3)

    def command(self, cmd):
        return True

    def hold(self):
        pass

    def advance(self):
        self.n += 1
        stop = self.n in self.stop_steps
        f = 20.0 if stop else 0.0
        return {"stop": stop, "f_ax": f, "f_true_ax": f, "fmax_ax": f, "fmax_lat": 0.0, "f_true_max": f}

    def observe(self):
        return np.zeros(6)

    def truth(self):
        return {"strict": True, "depth_left_mm": 0.0, "lateral_mm": 0.0, "angle_deg": 0.0}


def _episode(stop_steps):
    ep = PiperEpisode(_StubSim(stop_steps), SimpleNamespace(eps=np.zeros(6), u_cap=2.0, k_ep_n_per_mm=4.0))
    while not ep.done:
        ep.step(np.zeros(6))
    return ep


def test_episode_force_stop_on_completing_step_is_failure():
    ep = _episode(())
    assert ep.t == 10 and ep.success and not ep.fail_force          # strict held 10 steps -> success
    ep = _episode((10,))                                           # held = 9 after step 9, force stop on step 10
    assert ep.t == 10 and ep.held == 10 and ep.fail_force and not ep.success
    assert ep.log[-2]["held"] == 9 and ep.log[-1]["success"] is False and ep.log[-1]["fail_force"] is True


def test_imagination_force_stop_on_completing_step_no_bonus():
    """Seated from t = 0 (strict from the first step, success at t = 9). Forcing the force stop at t = 9 only must
    give a failure: done at t = 9, no success, no terminal bonus."""
    H = 40
    sampler = _StubSampler(16.0, 0.0)   # x0 at the seat; k_ep = 0 -> F_hat = 0 (no rules, no natural stop)
    base = _rollout("seat", sampler, H=H, push_policy=True)
    base_none = _rollout("seat", sampler, H=H, push_policy=True, cfg=RewardCfg(terminal_bonus="none"))
    _check_masks(base)
    assert float(base["strict_rate"]) == 1.0 and torch.all(base["done"][9] == 1)
    assert np.allclose((base["rew"] - base_none["rew"]).numpy()[9], H - 1 - 9, atol=1e-4)  # bonus paid
    orig, calls = tcd.f_stop_t, {"n": 0}

    def _stop_at_9(cmd, pin, k, al):
        f = torch.full((cmd.shape[0],), 100.0 if calls["n"] == 9 else 0.0)
        calls["n"] += 1
        return f

    tcd.f_stop_t = _stop_at_9
    try:
        ib = _rollout("seat", sampler, H=H, push_policy=True)
        calls["n"] = 0
        ib_none = _rollout("seat", sampler, H=H, push_policy=True, cfg=RewardCfg(terminal_bonus="none"))
    finally:
        tcd.f_stop_t = orig
    _check_masks(ib)
    assert calls["n"] == H and torch.all(ib["done"][9] == 1) and torch.all(ib["alive"][10:] == 0)
    assert float(ib["strict_rate"]) == 0.0 and float(ib["fail_force_rate"]) == 1.0
    assert torch.allclose(ib["rew"], ib_none["rew"])                # no terminal bonus on succ & fail
