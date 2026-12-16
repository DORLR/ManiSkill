"""Unit checks for scripts/train_cam_dyna.py under HANDOFF 9.7 / 10 / 12.1 / 14 / 14.1 (no contact rules): GAE with
termination, imagination with the WM wrench output W_hat (6) (reward r_t(v2) - w_f |W_hat[:3]|_t; cell stops on the
imagined READING W_read = W_hat + b_ep + n (HANDOFF 14.1): |F_ax| = |-Fz| or |F_lat| = |(Fx, Fy)| > 14.7 N, or
|M| > 1.91 N m -> failure, the same W_read becomes the next W_obs and WM cond, success at the end of a step, terminal reward r_T / (1 - gamma) incl. the force
term, no strict +1 on a stop, frozen finished envs, truncation bootstrap), 12-D policy observation [x_g, W_obs] with
the 12.1 imagined reading (per episode sigma_F ~ U[0.1, 0.4], sigma_M = 0.038 sigma_F, offset b_ep; W_obs_0 = b_ep +
n, W_obs_t+1 = W_hat + b_ep + n), 6-D x_g + 25-D critic state, the 10.5 / 12.1 telemetry, PPO update, guards.
Run: PYTHONPATH=R:R/dreamin python -m pytest dreamin/tests/test_trainer_piper.py"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train_cam_dyna.py"
_spec = importlib.util.spec_from_file_location("train_cam_dyna_piper", _SCRIPT)
tcd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tcd)

from blindins.action_limits import F_STOP_N, limit_action_t  # noqa: E402
from blindins.core import (  # noqa: E402
    ACT_SCALE, BOX, HIST, TICKS_PER_STEP, WM_EXTRA_DIM, WM_F_DIM, WM_PEAK, RewardCfg, apply_cmd_limits,
    imagined_peak_stop, reading_stops, reward, strict_pose,
)
from piper_sim.cell import (  # noqa: E402
    BOTA_OFFSET_F_N, BOTA_OFFSET_M_NM, BOTA_SIGMA_M_PER_F, TORQUE_STOP_NM,
)
from blindins.gru_policy import AsymGRUValue, BlindGRUPolicy  # noqa: E402

PIN = 16.0
CPU = torch.device("cpu")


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
    a1, _ = tcd._compute_gae(*(torch.tensor(a) for a in (rew, val, last_val)), 0.99, 0.95,
                             done=torch.zeros(H, B, dtype=torch.float64))
    assert torch.allclose(a0, a1)


# ------------------------------------------------------------------------------------------------ imagination stubs
class _StubWM(nn.Module):
    """Axial-only toy plant with a wrench output W (6, noise-free, tool frame; pressing gives Fz = -F). Lateral /
    rotation stay at their start values.
    'hole': the plug follows the command axially; it is blocked at the face (x_ax <= -L) unless aligned
            (|y|, |z| <= 0.5 mm), then at the bottom (x_ax <= 0). F = k * (cmd_ax - x_ax), the spring between the
            command and the blocked plug.
    'stuck': the plug never moves; F = k * max(0, cmd_ax - x_ax).
    W = (0, 0, -F, 0, 0, 0); w_const (6,): if given, the wrench output is this constant instead.
    WM extra input (Qingxin 12-15): cond (B, 6) = W_obs_t, recorded in cond_in.
    Records the state and command of every call (all envs, alive or not); f_out = |W[:3]|, w_out = W."""

    def __init__(self, mode, k=4.0, w_const=None, p_const=None):
        super().__init__()
        self.mode, self.k = mode, float(k)
        self.p_const = p_const   # HANDOFF 18 (PIPER_WM_PEAK=1): peak output p (default |W[:3]|)
        self.w_const = None if w_const is None else torch.as_tensor(w_const, dtype=torch.float32)
        self.x_in, self.cmd_in, self.x_out, self.f_out, self.w_out = [], [], [], [], []
        self.cond_in = []

    def step(self, hx, hxc, cmd, cond, pin, min_p=0.15, return_mi=False, return_force=False):
        assert hx.shape[1:] == (4, 6) and hxc.shape[1:] == (3, 6)
        assert WM_F_DIM == (7 if WM_PEAK else 6) and WM_EXTRA_DIM == 6 and cond.shape == (hx.shape[0], 6) and bool(torch.isfinite(cond).all())
        self.cond_in.append(cond.clone())
        x = hx[:, -1]
        xn = x.clone()
        if self.mode == "hole":
            aligned = (x[:, 1:3].abs() <= 0.5).all(dim=-1)
            block = torch.where(aligned, torch.zeros_like(pin), -pin)
            xn[:, 0] = torch.minimum(cmd[:, 0], block)
        f = self.k * (cmd[:, 0] - xn[:, 0]).clamp(min=0.0)
        w = torch.zeros((x.shape[0], 6))
        w[:, 2] = -f
        if self.w_const is not None:
            w = self.w_const.expand(x.shape[0], 6).clone()
        self.x_in.append(x.clone())
        self.cmd_in.append(cmd.clone())
        self.x_out.append(xn.clone())
        f_mag = torch.linalg.norm(w[:, :3], dim=-1)
        self.w_out.append(w.clone())
        self.f_out.append(f_mag)
        out = [xn, torch.zeros_like(x)]
        if return_mi:
            out.append(torch.zeros(x.shape[0]))
        if return_force:
            if WM_PEAK:   # HANDOFF 18: [W, p]
                p = f_mag if self.p_const is None else torch.full_like(f_mag, float(self.p_const))
                out.append(torch.cat([w, p[:, None]], dim=1))
            else:
                out.append(w)  # (B, 6) = W (HANDOFF 14.1: no peak output)
        return tuple(out)

    def predict_force(self, hx, hxc, cmd, cond, pin):
        """Ensemble-mean wrench (HANDOFF 15 residual log): the same W as `step` plus `mean_bias` on Fz (records nothing)."""
        x = hx[:, -1]
        xn = x.clone()
        if self.mode == "hole":
            aligned = (x[:, 1:3].abs() <= 0.5).all(dim=-1)
            xn[:, 0] = torch.minimum(cmd[:, 0], torch.where(aligned, torch.zeros_like(pin), -pin))
        w = torch.zeros((x.shape[0], 6))
        w[:, 2] = -self.k * (cmd[:, 0] - xn[:, 0]).clamp(min=0.0)
        if self.w_const is not None:
            w = self.w_const.expand(x.shape[0], 6).clone()
        w[:, 2] += float(getattr(self, "mean_bias", 0.0))
        return w


class _StubSampler:
    """Start x0_ax = -L + gap (gap per env, mm; negative = before the face), lateral y = lat; eps = 0."""

    def __init__(self, gaps, lat_mm=0.0, x0=None):
        self.gaps, self.lat, self.x0 = list(gaps), lat_mm, x0

    def sample(self, B, randomize_u_cap=True, fixed_u_cap=2.0, grasp_probs=None):
        assert B == len(self.gaps)
        pin = torch.full((B,), PIN)
        if self.x0 is not None:
            x0 = self.x0.clone()
        else:
            x0 = torch.zeros((B, 6))
            x0[:, 0] = -pin + torch.tensor(self.gaps, dtype=torch.float32)
            x0[:, 1] = self.lat
        h = x0[:, None, :].expand(B, HIST + 1, 6).contiguous()
        return {"hist_x": h, "hist_xc": h.clone(), "eps": torch.zeros((B, 6)), "pin": pin,
                "cond": torch.zeros((B, 6)), "gid": torch.zeros(B, dtype=torch.int64),
                "port_id": torch.zeros(B, dtype=torch.int64), "u_cap": torch.full((B,), 2.0)}


class _PushPolicy(nn.Module):
    """Stand-in for BlindGRUPolicy's stepping API: constant axial push tanh(pre) = (0.9, 0, ...); records the 12-D obs."""

    def __init__(self, ax=0.9):
        super().__init__()
        self.register_buffer("act_scale", torch.tensor(ACT_SCALE, dtype=torch.float32))
        self.pre = torch.zeros(6)
        self.pre[0] = float(np.arctanh(ax))
        self.obs = []

    def reset(self, batch_size=1):
        pass

    def step_blind(self, obs):
        assert obs.ndim == 2 and obs.shape[1] == tcd.POLICY_OBS_DIM == 12
        self.obs.append(obs.clone())
        return self.pre.expand(obs.shape[0], 6).clone(), obs


class _ConstCritic(nn.Module):
    """Stand-in for AsymGRUValue's stepping API: V = 1 everywhere (checks the 6-D x_g and the 25-D state)."""

    def step_value(self, obs, s_priv, h_v):
        assert obs.shape[1] == tcd.OBS_DIM == 6 and s_priv.shape[1] == tcd.PRIV_DIM == 25
        return torch.ones(obs.shape[0]), h_v


def _rollout(wm, sampler, H=40, cfg=None, policy=None):
    torch.manual_seed(0)
    return tcd.collect_imagined_rollout(wm, policy or _PushPolicy(), _ConstCritic(), torch.full((6,), -10.0), sampler,
                                        B=len(sampler.gaps), H=H, rew_cfg=cfg or RewardCfg(), min_p=0.15, device=CPU)


def _check_masks(ib):
    al, dn = ib["alive"].numpy(), ib["done"].numpy()
    assert set(np.unique(al)) <= {0.0, 1.0} and dn.sum(0).max() <= 1
    for b in range(al.shape[1]):
        d = np.flatnonzero(dn[:, b])
        T = int(d[0]) + 1 if len(d) else al.shape[0]
        assert al[:T, b].all() and not al[T:, b].any()
    assert np.all(ib["rew"].numpy()[al < 0.5] == 0.0)
    assert ib["obs"].shape[-1] == 12 and ib["priv"].shape[-1] == 25
    assert bool(torch.isfinite(ib["obs"]).all())
    done_any = torch.from_numpy(dn.sum(0) > 0)
    assert torch.all(ib["last_val"][done_any] == 0) and torch.all(ib["last_val"][~done_any] == 1)


def _zero_sensor(B, device):
    """Noise-free imagined sensor (sigma_F = 0, b_ep = 0): the imagined reading is exactly W_hat."""
    return torch.zeros((B, 6), device=device), torch.zeros((B, 6), device=device)


def _expected_rew(wm, ib, cfg):
    """Per-step reward from the stub's outputs: v2 reward - w_f * |W[:3]|, minus the strict +1 on a cell stop (force
    or torque), x 1 / (1 - gamma) on the done step, minus stop_pen / (1 - gamma) on a stop's done step (HANDOFF 14),
    0 after it. The stop is `reading_stops` on the noise-free W_hat (exact with `_zero_sensor`; with the real sensor
    model only valid when W_hat is far from the limits, as in the tests that use it)."""
    H, B = ib["rew"].shape
    pin = torch.full((B,), PIN)
    w = torch.stack([wm.w_out[t] for t in range(H)])
    f = torch.linalg.norm(w[..., :3], dim=-1)
    r = torch.stack([reward(wm.x_out[t], torch.zeros(B, 6), pin, cfg) for t in range(H)]) - cfg.w_f * f
    fs, ts = reading_stops(w, F_STOP_N, TORQUE_STOP_NM)
    if WM_PEAK and getattr(wm, "p_const", None) is not None:   # HANDOFF 18: force stop on the (noise-free) peak
        fs = torch.full_like(fs, float(wm.p_const) > F_STOP_N)
    stop = fs | ts
    strict = torch.stack([strict_pose(wm.x_out[t], pin) for t in range(H)])
    r = torch.where(stop, r - cfg.bonus * strict.float(), r)
    r = torch.where(ib["done"] > 0.5, r / (1.0 - cfg.gamma), r)
    # HANDOFF 14: a cell stop's terminal pays an extra -stop_pen / (1 - gamma)
    r = torch.where((ib["done"] > 0.5) & stop, r - cfg.stop_pen / (1.0 - cfg.gamma), r)
    return r * ib["alive"]


def test_rewardcfg_force_weight():
    assert RewardCfg().w_f == 0.02


def test_free_push_seats_with_terminal_reward():
    cfg = RewardCfg()
    wm = _StubWM("hole", k=4.0)
    ib = _rollout(wm, _StubSampler([-10.0, -6.0, -3.0], lat_mm=0.2), H=80, cfg=cfg)
    _check_masks(ib)
    assert float(ib["strict_rate"]) == 1.0 and float(ib["fail_force_rate"]) == 0.0
    assert float(ib["timeout_rate"]) == 0.0
    dn = ib["done"].numpy()
    t_done = dn.argmax(0)
    for b, t in enumerate(t_done):  # success on the first step whose end pose is strict (depth < 1.25 mm), no hold
        depth = -wm.x_out[t][b, 0].item()
        assert depth < 1.25 and -wm.x_out[t - 1][b, 0].item() >= 1.25
    assert len(set(t_done.tolist())) == 3  # envs end at different steps
    assert torch.allclose(ib["rew"], _expected_rew(wm, ib, cfg), atol=1e-5)
    # free push: |F| = 0 until the end, so only the terminal step can carry a force term; it is included
    for b, t in enumerate(t_done):
        f_t = float(wm.f_out[t][b])
        r_v2 = float(reward(wm.x_out[t][b:b + 1], torch.zeros(1, 6), torch.full((1,), PIN), cfg)[0])
        assert abs(float(ib["rew"][t, b]) - (r_v2 - cfg.w_f * f_t) / (1.0 - cfg.gamma)) < 1e-4
    # policy observation [x_g, W_obs]: x_g = x + eps (eps = 0 here) at the start of each step; PPO stores what the
    # policy saw
    pol = _PushPolicy()
    wm2 = _StubWM("hole", k=4.0)
    ib2 = _rollout(wm2, _StubSampler([-10.0, -6.0, -3.0], lat_mm=0.2), H=80, cfg=cfg, policy=pol)
    assert torch.allclose(ib2["obs"][0, :, :6], wm2.x_in[0]) and torch.allclose(ib2["obs"][5, :, :6], wm2.x_in[5])
    assert torch.equal(torch.stack(pol.obs), ib2["obs"])


def test_finished_envs_are_frozen():
    wm = _StubWM("hole", k=4.0)
    ib = _rollout(wm, _StubSampler([-10.0, -3.0], lat_mm=0.2), H=40)
    t1 = int(ib["done"][:, 1].argmax())
    assert ib["done"][:, 0].argmax() > t1
    x_end = wm.x_out[t1][1]
    for t in range(t1 + 1, 40):  # the finished env's state and command stop changing; its obs too
        assert torch.equal(wm.x_in[t][1], x_end)
        assert torch.equal(ib["priv"][t][1, 12:18], ib["priv"][t1 + 1][1, 12:18])  # frozen cmd (pack_priv)
        assert torch.equal(ib["obs"][min(t, 39)][1], ib["obs"][t1 + 1][1])
    assert torch.all(ib["rew"][t1 + 1:, 1] == 0)


def test_face_push_pays_force_cost_each_step_no_rules():
    cfg = RewardCfg()
    wm = _StubWM("hole", k=4.0)
    H = 40
    ib = _rollout(wm, _StubSampler([-2.0], lat_mm=1.0), H=H, cfg=cfg)  # misaligned: blocked at the face
    _check_masks(ib)
    # F <= k * lead cap = 8 N < 14.7: no stop, truncation at H bootstraps
    assert float(ib["strict_rate"]) == 0.0 and float(ib["fail_force_rate"]) == 0.0 and float(ib["timeout_rate"]) == 1.0
    assert float(ib["last_val"][0]) == 1.0
    f = np.array([float(v[0]) for v in wm.f_out])
    assert f.max() > 3.0 and f.max() <= 8.0 + 1e-5
    # no rules: the command is the sampled policy action after the 0.9 mm limit and the cmd limits at every step
    act_scale = torch.tensor(ACT_SCALE, dtype=torch.float32)
    box = torch.tensor(BOX, dtype=torch.float32)
    c_prev = wm.x_in[0]
    for t in range(H):
        a_exec = limit_action_t(ib["act_u"][t] * act_scale)
        c_exp = apply_cmd_limits(c_prev, a_exec, wm.x_in[t], torch.zeros(1, 6), box, u_cap=torch.full((1,), 2.0))
        assert torch.allclose(wm.cmd_in[t], c_exp, atol=1e-5)
        c_prev = wm.cmd_in[t]
    assert float(ib["act_u"][:, 0, 0].min()) > 0.5  # always pushing: no retreat
    # each step pays r(v2) - 0.02 |F|_t
    r_v2 = np.array([float(reward(wm.x_out[t], torch.zeros(1, 6), torch.full((1,), PIN), cfg)[0]) for t in range(H)])
    assert np.allclose(ib["rew"][:, 0].numpy(), r_v2 - 0.02 * f, atol=1e-5)
    assert torch.allclose(ib["rew"], _expected_rew(wm, ib, cfg), atol=1e-5)
    assert abs(float(ib["f_contact_mean"]) - f[f >= 1.0].mean()) < 1e-4
    # the force cost is on the magnitude of the whole force part |W[:3]| (any direction, any sign); torque costs nothing
    wc = [3.0, -4.0, 0.0, 0.5, -0.5, 1.0]
    wmn = _StubWM("stuck", w_const=wc)
    ibn = _rollout(wmn, _StubSampler([-30.0]), H=3, cfg=cfg)
    r_v2n = torch.stack([reward(wmn.x_out[t], torch.zeros(1, 6), torch.full((1,), PIN), cfg) for t in range(3)])
    assert torch.allclose(ibn["rew"], r_v2n - 0.02 * 5.0, atol=1e-6) and float(ibn["timeout_rate"]) == 1.0


def test_hard_push_force_stop_is_failure_without_bonus(monkeypatch):
    cfg = RewardCfg()
    # stiff and stuck at the face: the first push gives |F|_1 = 30 * ~0.8 > 14.7 N -> force stop on step 0
    wm = _StubWM("stuck", k=30.0)
    ib = _rollout(wm, _StubSampler([0.0, 0.0]), H=30, cfg=cfg)
    _check_masks(ib)
    assert float(wm.f_out[0][0]) > F_STOP_N
    assert float(ib["fail_force_rate"]) == 1.0 and float(ib["strict_rate"]) == 0.0
    assert float(ib["force_stop_rate"]) == 1.0 and float(ib["torque_stop_rate"]) == 0.0
    assert torch.all(ib["done"][0] == 1) and torch.all(ib["alive"][1:] == 0)
    assert torch.allclose(ib["rew"], _expected_rew(wm, ib, cfg), atol=1e-5)  # r_T / (1 - gamma) also on failure
    # strict pose and force stop on the same step -> failure; r_T without the +1, force term included, / (1 - gamma)
    x0 = torch.zeros((2, 6))
    wm2 = _StubWM("stuck", k=30.0)
    ib2 = _rollout(wm2, _StubSampler([0.0, 0.0], x0=x0), H=30, cfg=cfg)
    assert float(ib2["fail_force_rate"]) == 1.0 and float(ib2["strict_rate"]) == 0.0
    assert torch.all(ib2["done"][0] == 1)
    assert bool(strict_pose(wm2.x_out[0], torch.full((2,), PIN)).all())
    r_v2 = reward(wm2.x_out[0], torch.zeros(2, 6), torch.full((2,), PIN), cfg)
    assert torch.allclose(ib2["rew"][0], (r_v2 - cfg.bonus - cfg.w_f * wm2.f_out[0] - cfg.stop_pen) / (1.0 - cfg.gamma), atol=1e-5)
    assert torch.allclose(ib2["rew"], _expected_rew(wm2, ib2, cfg), atol=1e-5)
    # with the real per-episode sensor model (sigma_F <= 0.4 N, |offset| <= 0.41 N) a wrench far below / above 14.7 N
    # never / always stops
    for pc, stop in ((11.5, False), (17.8, True)):
        ib4 = _rollout(_StubWM("stuck", w_const=[0, 0, -pc, 0, 0, 0]), _StubSampler([-30.0] * 256), H=5, cfg=cfg)
        assert float(ib4["force_stop_rate"]) == float(stop) == float(ib4["fail_force_rate"]), pc
    # without sensor noise the limits are exactly on W_hat: axial |F_ax| = |Fz| and lateral |(Fx, Fy)| separately,
    # 14.69 N never stops, 14.71 N always; |F| > 14.7 N split over axial + lateral below both limits does not stop
    monkeypatch.setattr(tcd, "sample_wrench_sensor", _zero_sensor)
    for wc, stop in (([0, 0, -14.69, 0, 0, 0], False), ([0, 0, -14.71, 0, 0, 0], True),
                     ([0, 0, 14.71, 0, 0, 0], True),
                     ([14.69 * 0.6, -14.69 * 0.8, 0, 0, 0, 0], False), ([14.71 * 0.6, 14.71 * 0.8, 0, 0, 0, 0], True),
                     ([14.71 * 0.6, 0, -14.71 * 0.8, 0, 0, 0], False)):
        ib3 = _rollout(_StubWM("stuck", w_const=wc), _StubSampler([-30.0] * 64), H=5, cfg=cfg)
        assert float(ib3["fail_force_rate"]) == float(stop) == float(ib3["force_stop_rate"]), wc
        assert float(ib3["timeout_rate"]) == float(not stop) and float(ib3["torque_stop_rate"]) == 0.0
        if stop:
            assert torch.all(ib3["done"][0] == 1)


def test_reading_stops():
    """core.reading_stops (HANDOFF 14.1): F_ax = -Fz, F_lat = |(Fx, Fy)|, force stop |F_ax| > f_thr or F_lat > f_thr;
    torque stop |M| > m_thr (norm); strict >."""
    f, m = float(F_STOP_N), float(TORQUE_STOP_NM)
    w = torch.tensor([
        [0, 0, -14.71, 0, 0, 0],                # axial (pressing) over
        [0, 0, 14.71, 0, 0, 0],                 # axial pulling over (|F_ax|)
        [0, 0, -f, 0, 0, 0],                    # exactly at the limit: no stop (strict >)
        [0, 0, -14.69, 0, 0, 0],
        [14.71 * 0.6, 14.71 * 0.8, 0, 0, 0, 0],  # lateral norm over, each component below
        [14.69 * 0.6, -14.69 * 0.8, 0, 0, 0, 0],
        [12.0, 0, -12.0, 0, 0, 0],              # |F| = 17 N but axial and lateral each below: no stop
        [0, 0, 0, 1.2, 1.2, 1.2],               # |M| = 2.08 > 1.91 with each component below
        [0, 0, 0, 1.1, 1.1, 1.1],               # |M| = 1.905
        [0, 0, 0, 0, 0, m],                     # exactly at the limit
        [20.0, 0, -20.0, 2.0, 0, 0],            # both
    ], dtype=torch.float64)
    fs, ts = reading_stops(w, f, m)
    assert fs.dtype == torch.bool and fs.shape == ts.shape == (len(w),)
    assert fs.tolist() == [True, True, False, False, True, False, False, False, False, False, True]
    assert ts.tolist() == [False, False, False, False, False, False, False, True, False, False, True]
    # batch dims (..., 6)
    fs3, ts3 = reading_stops(w.reshape(1, len(w), 6).expand(3, len(w), 6), f, m)
    assert fs3.shape == (3, len(w)) and torch.equal(fs3[2], fs) and torch.equal(ts3[1], ts)


def _const_sensor(b):
    """Imagined sensor with sigma_F = 0 and a fixed offset b (6,): the reading is W_hat + b exactly."""
    b = torch.as_tensor(b, dtype=torch.float32)
    return lambda B, device: (torch.zeros((B, 6), device=device), b.expand(B, 6).clone().to(device))


def test_imagined_stop_on_reading_with_offset(monkeypatch):
    """HANDOFF 14.1: the imagined stop tests the reading W_hat + b_ep + n, not the noise-free W_hat. A noise-free
    |Fz| = 14.6 N (below 14.7) stops with an axial offset b[2] = -0.2 N (reading -14.8 N) and does not with +0.2 N
    (reading -14.4 N). The reward's force term stays on the noise-free |W_hat[:3]| = 14.6 N."""
    cfg = RewardCfg()
    wc = [0, 0, -14.6, 0, 0, 0]
    for bz, stop in ((-0.2, True), (0.2, False)):
        monkeypatch.setattr(tcd, "sample_wrench_sensor", _const_sensor([0, 0, bz, 0, 0, 0]))
        wm = _StubWM("stuck", w_const=wc)
        ib = _rollout(wm, _StubSampler([-30.0] * 8), H=6, cfg=cfg)
        _check_masks(ib)
        assert float(ib["force_stop_rate"]) == float(stop) == float(ib["fail_force_rate"]), bz
        assert float(ib["timeout_rate"]) == float(not stop) and float(ib["torque_stop_rate"]) == 0.0
        f_term = cfg.w_f * 14.6
        r_v2 = reward(wm.x_out[0], torch.zeros(8, 6), torch.full((8,), PIN), cfg)
        if stop:
            assert torch.all(ib["done"][0] == 1) and torch.all(ib["alive"][1:] == 0)
            want = (r_v2 - f_term) / (1.0 - cfg.gamma) - cfg.stop_pen / (1.0 - cfg.gamma)
        else:
            want = r_v2 - f_term
        assert torch.allclose(ib["rew"][0], want, atol=1e-4), bz
    # the same on a lateral reading: |(Fx, Fy)| = 14.6 N, offset along it +0.2 N -> stop, -0.2 N -> none
    for bx, stop in ((0.2, True), (-0.2, False)):
        monkeypatch.setattr(tcd, "sample_wrench_sensor", _const_sensor([bx, 0, 0, 0, 0, 0]))
        ib = _rollout(_StubWM("stuck", w_const=[14.6, 0, 0, 0, 0, 0]), _StubSampler([-30.0] * 4), H=4, cfg=cfg)
        assert float(ib["force_stop_rate"]) == float(stop), bx


def test_stop_reading_is_next_w_obs_and_cond():
    """HANDOFF 14.1 + 5 readings per step: the LAST of the 5 readings the stop tests is the tensor that becomes the next
    policy W_obs and the next WM cond. Real sensor model, W_hat right at the limit (|Fz| = 14.7 N) so that about half
    of the readings cross it: for every env alive at step t, stop_t == reading_stops(W_obs_t+1), and W_obs_t+1 equals
    the WM cond at t + 1."""
    B, H = 512, 10
    pol = _PushPolicy()
    wm = _StubWM("stuck", w_const=[0, 0, -float(F_STOP_N), 0, 0, 0])
    ib = _rollout(wm, _StubSampler([-30.0] * B), H=H, policy=pol)
    _check_masks(ib)
    obs_w = ib["obs"][..., 6:]                                   # (H, B, 6) W_obs_t seen by the policy
    cond = torch.stack(wm.cond_in)                               # (H, B, 6) WM cond at step t
    assert torch.equal(cond, obs_w)
    alive, done = ib["alive"] > 0.5, ib["done"] > 0.5
    n_checked = 0
    for t in range(H - 1):
        fs, ts = reading_stops(obs_w[t + 1], F_STOP_N, TORQUE_STOP_NM)  # the reading made at the end of step t
        a = alive[t]
        # 5 readings per step (Qingxin 12-15): the last reading is the next W_obs; if IT crosses, the step stopped
        # (the other 4 readings can stop the step too, so done >= stop(last reading))
        assert bool((done[t][a] | ~(fs | ts)[a]).all()), t
        # dead envs keep their frozen reading (the one that stopped them)
        assert torch.equal(obs_w[t + 1][~alive[t]], obs_w[t][~alive[t]])
        n_checked += int(a.sum())
    s_rate = float(ib["force_stop_rate"])
    assert 0.3 < s_rate < 1.0 and n_checked > B and float(ib["torque_stop_rate"]) == 0.0
    # any-of-5 readings at the limit (per-episode offset b_z +-0.41 N shifts each env): most envs stop on step 0
    assert float((done[0] & alive[0]).float().mean()) > 0.65
    # the noise-free W_hat sits exactly at the limit: a stop test on W_hat alone would never stop
    assert not bool(reading_stops(torch.stack(wm.w_out), F_STOP_N, TORQUE_STOP_NM)[0].any())


def test_torque_stop_is_failure_without_bonus(monkeypatch):
    """HANDOFF 12.1 / 14.1: the cell's torque stop |M_read| > 1.91 N m on the imagined reading -> failure, r_T without
    the +1."""
    cfg = RewardCfg()
    m = TORQUE_STOP_NM
    assert m == 1.91
    # real sensor model (|torque offset| <= 0.026 N m, sigma_M <= 0.0152 N m): far below / above never / always stops
    for tz, stop in ((m - 0.3, False), (m + 0.3, True)):
        ib0 = _rollout(_StubWM("stuck", w_const=[0, 0, -2.0, 0, 0, tz]), _StubSampler([-30.0] * 64), H=5, cfg=cfg)
        assert float(ib0["torque_stop_rate"]) == float(stop) and float(ib0["force_stop_rate"]) == 0.0, tz
    # exact limit on the noise-free reading
    monkeypatch.setattr(tcd, "sample_wrench_sensor", _zero_sensor)
    for wc, stop in (([0, 0, -2.0, 0, 0, m - 0.01], False), ([0, 0, -2.0, 0, 0, m + 0.01], True),
                     ([0, 0, 0, (m - 0.01) * 0.6, (m - 0.01) * 0.8, 0], False),
                     ([0, 0, 0, (m + 0.01) * 0.6, 0, -(m + 0.01) * 0.8], True)):
        wm = _StubWM("stuck", w_const=wc)
        ib = _rollout(wm, _StubSampler([-30.0] * 8), H=5, cfg=cfg)
        _check_masks(ib)
        assert float(ib["torque_stop_rate"]) == float(stop) == float(ib["fail_force_rate"]), wc
        assert float(ib["force_stop_rate"]) == 0.0 and float(ib["strict_rate"]) == 0.0
        assert torch.allclose(ib["rew"], _expected_rew(wm, ib, cfg), atol=1e-5)
    # strict pose + torque stop on the same step -> failure, no +1, force term included, / (1 - gamma)
    wm2 = _StubWM("stuck", w_const=[0, 0, -3.0, 0, 2.0, 0])
    ib2 = _rollout(wm2, _StubSampler([0.0, 0.0], x0=torch.zeros((2, 6))), H=10, cfg=cfg)
    assert float(ib2["fail_force_rate"]) == 1.0 and float(ib2["torque_stop_rate"]) == 1.0
    assert float(ib2["strict_rate"]) == 0.0 and torch.all(ib2["done"][0] == 1)
    r_v2 = reward(wm2.x_out[0], torch.zeros(2, 6), torch.full((2,), PIN), cfg)
    assert torch.allclose(ib2["rew"][0], (r_v2 - cfg.bonus - cfg.w_f * 3.0 - cfg.stop_pen) / (1.0 - cfg.gamma), atol=1e-5)
    # _wrench_stops itself
    w = torch.tensor([[0, 0, -14.8, 0, 0, 0], [0, 0, 0, 0, 0, 1.92], [10, 10, 0, 1, 1, 1], [0.0] * 6])
    fs, ts, fm = tcd._wrench_stops(w)
    assert fs.tolist() == [True, False, False, False] and ts.tolist() == [False, True, False, False]
    assert torch.allclose(fm, torch.tensor([14.8, 0.0, 200 ** 0.5, 0.0]))


def test_imagined_w_obs_law_reaches_policy():
    """HANDOFF 12.1: W_obs_0 = b_ep + n (free air), W_obs_t+1 = W_hat_t + b_ep + n_t, n_t ~ N(0, diag(sigma_F^2 I3,
    sigma_M^2 I3)) per step, sigma_F ~ U[0.1, 0.4] and b_ep (force U[-0.41, 0.41] N, torque U[-0.026, 0.026] N m)
    fixed per imagined episode, sigma_M = 0.038 sigma_F; the policy gets exactly ib["obs"] (12-D)."""
    B, H = 1024, 60
    wc = torch.tensor([1.0, -2.0, -6.0, 0.1, -0.2, 0.05])
    pol = _PushPolicy()
    ib = _rollout(_StubWM("stuck", w_const=wc), _StubSampler([-30.0] * B), H=H, policy=pol)
    assert float(ib["timeout_rate"]) == 1.0
    assert torch.equal(torch.stack(pol.obs), ib["obs"])
    wo = ib["obs"][..., 6:]                       # (H, B, 6)
    r = wo[1:] - wc                               # = b_ep + n_t for t >= 1
    r0 = wo[0]                                    # = b_ep + n_0 (free air, W_hat = 0)
    b_hat = r.mean(dim=0)                         # per-episode offset estimate
    sd = r.std(dim=0)                             # per-episode noise std per channel
    # offsets: per channel within the ranges (+ estimation error), spread over the range, fixed through the episode
    assert float(b_hat[:, :3].abs().max()) < BOTA_OFFSET_F_N + 0.2
    assert float(b_hat[:, 3:].abs().max()) < BOTA_OFFSET_M_NM + 0.01
    assert abs(float(b_hat[:, :3].std()) - BOTA_OFFSET_F_N / 3 ** 0.5) < 0.03
    assert abs(float(b_hat[:, 3:].std()) - BOTA_OFFSET_M_NM / 3 ** 0.5) < 0.003
    assert float((r0 - b_hat).abs()[:, :3].max()) < 6 * 0.4 + 0.2  # the reset reading has the same offset
    assert float((r0[:, :3] - b_hat[:, :3]).mean(dim=0).abs().max()) < 0.05
    # noise: per-episode sigma_F common to the 3 force channels, in [0.1, 0.4]; torque std = 0.038 sigma_F
    sf = sd[:, :3].mean(dim=1)
    assert 0.07 < float(sf.min()) and float(sf.max()) < 0.5
    assert float(torch.quantile(sf, 0.1)) < 0.16 and float(torch.quantile(sf, 0.9)) > 0.34
    ratio = sd[:, 3:].mean(dim=1) / sf
    assert abs(float(ratio.median()) - BOTA_SIGMA_M_PER_F) < 0.003
    # independent episodes: different offsets
    assert float(b_hat[:, 2].std()) > 0.1
    # W_obs follows the WM wrench of the previous step (face push on a stub spring: Fz = -F)
    wm = _StubWM("hole", k=4.0)
    ib = _rollout(wm, _StubSampler([-2.0] * 64, lat_mm=1.0), H=20)
    w_hat = torch.stack(wm.w_out[:19])  # (19, 64, 6)
    d = ib["obs"][1:, :, 6:] - w_hat
    assert float(d[..., :3].abs().max()) < BOTA_OFFSET_F_N + 6 * 0.4 and float(w_hat[..., 2].min()) < -3.0
    assert float(d[..., 3:].abs().max()) < BOTA_OFFSET_M_NM + 6 * 0.4 * BOTA_SIGMA_M_PER_F


def test_imagination_feeds_imagined_reading_as_wm_cond(monkeypatch):
    """Qingxin 12-15: the WM extra input in imagination is W_obs_t, the same imagined reading the policy sees at the
    start of step t: W_obs_0 = b_ep + n (free air), W_obs_t = W_hat_(t-1) + b_ep + n_(t-1); the sampler's cond is not
    used."""
    # real sensor model: cond == the policy's W_obs (obs[..., 6:]) at every step, all envs (alive or frozen)
    pol = _PushPolicy()
    wm = _StubWM("hole", k=4.0)
    ib = _rollout(wm, _StubSampler([-2.0] * 16 + [-10.0] * 16, lat_mm=1.0), H=20, policy=pol)
    cond = torch.stack(wm.cond_in)                                   # (H, B, 6)
    assert cond.shape == (20, 32, 6) and torch.equal(cond, ib["obs"][..., 6:])
    assert float(cond[0].abs().min()) > 0.0                          # W_obs_0 = b_ep + n, not the zero placeholder
    d = cond[1:] - torch.stack(wm.w_out[:19])                        # = b_ep + n_t
    assert float(d[..., :3].abs().max()) < BOTA_OFFSET_F_N + 6 * 0.4 and float(cond[1:, :, 2].min()) < -3.0
    # known sensor (sigma = 0, offset b): cond_0 = b exactly, cond_t = W_hat_(t-1) + b exactly
    b = torch.tensor([0.1, -0.2, 0.3, 0.01, -0.02, 0.005])
    monkeypatch.setattr(tcd, "sample_wrench_sensor",
                        lambda B, device: (torch.zeros((B, 6), device=device), b.expand(B, 6).clone().to(device)))
    wm2 = _StubWM("hole", k=4.0)
    _rollout(wm2, _StubSampler([-2.0] * 4, lat_mm=1.0), H=10)
    assert torch.equal(wm2.cond_in[0], b.expand(4, 6))
    for t in range(1, 10):
        torch.testing.assert_close(wm2.cond_in[t], wm2.w_out[t - 1] + b, atol=1e-6, rtol=0)
    assert float(torch.stack(wm2.w_out[:9])[..., 2].min()) < -3.0    # the reading follows a real contact force


def test_obs_consts_match_cell():
    oc = tcd._OBS_CONSTS
    assert oc["policy_obs_dim"] == 12 and oc["w_dim"] == 6 and oc["sigma_f_range"] == [0.1, 0.4]
    assert oc["sigma_m_per_f"] == BOTA_SIGMA_M_PER_F and oc["offset_f_n"] == BOTA_OFFSET_F_N
    assert oc["offset_m_nm"] == BOTA_OFFSET_M_NM
    assert tcd._LIMIT_CONSTS["TORQUE_STOP_NM"] == TORQUE_STOP_NM and tcd._LIMIT_CONSTS["F_STOP_N"] == F_STOP_N


def test_policy_checkpoint_guard():
    """Deploy / resume guard: GRU input dim 12 and a valid per-channel w_scale (6,) finite > 0."""
    pol = BlindGRUPolicy(obs_dim=tcd.POLICY_OBS_DIM, hidden_dim=32)
    ws = torch.tensor([0.3, 0.3, 2.0, 0.01, 0.03, 0.0095])
    pol.set_stats(torch.randn(64, 6), w_scale=ws)
    sd = pol.state_dict()
    tcd._check_policy_obs_dim(sd, "test")
    assert torch.allclose(sd["w_scale"], ws)
    bads = []
    b = dict(sd)
    b["in_proj.0.weight"] = sd["in_proj.0.weight"][:, :7]
    bads.append(b)
    bads.append({k: v for k, v in sd.items() if k != "w_scale"})
    for bv in (torch.zeros(6), torch.full((6,), float("inf")), torch.ones(()), torch.ones(7),
               torch.tensor([1.0, 1, 1, 1, 1, -1])):
        bads.append({**sd, "w_scale": bv})
    for b in bads:
        try:
            tcd._check_policy_obs_dim(b, "test")
            raise AssertionError("guard accepted a bad policy state_dict")
        except ValueError:
            pass


def test_pack_priv_has_no_identity():
    B = 4
    x = torch.randn(B, 6)
    p1 = tcd.pack_priv(x, torch.zeros(B, 6), x, torch.full((B,), PIN), torch.full((B,), 2.0), torch.zeros(B))
    assert p1.shape == (B, 25)


def test_ppo_update_on_imagined_batch_with_real_networks():
    """Real BlindGRUPolicy on [x_g, W_obs] / AsymGRUValue on x_g: rollout, stats over alive steps, PPO update."""
    torch.manual_seed(0)
    pol = BlindGRUPolicy(obs_dim=tcd.POLICY_OBS_DIM, hidden_dim=32)
    cri = AsymGRUValue(priv_dim=tcd.PRIV_DIM, gru_dim=32, hidden=32)
    log_std = nn.Parameter(torch.full((6,), tcd.LOG_STD_INIT))
    sampler = _StubSampler([-10.0, -6.0, -3.0, -1.0] * 4, lat_mm=0.2)
    ib = tcd.collect_imagined_rollout(_StubWM("hole"), pol, cri, log_std, sampler, B=16, H=24, rew_cfg=RewardCfg(),
                                      min_p=0.15, device=CPU, explore_random=True)
    m = ib["alive"].reshape(-1) > 0.5
    xg_flat = ib["obs"].reshape(-1, tcd.POLICY_OBS_DIM)[m][:, :tcd.OBS_DIM]
    pol.set_stats(xg_flat, w_scale=torch.tensor([0.33, 0.33, 0.33, 0.018, 0.018, 0.018]))
    cri.set_stats(xg_flat, ib["priv"].reshape(-1, tcd.PRIV_DIM)[m])
    ib = tcd.collect_imagined_rollout(_StubWM("hole"), pol, cri, log_std, sampler, B=16, H=24, rew_cfg=RewardCfg(),
                                      min_p=0.15, device=CPU)
    _check_ppo = tcd.ppo_update(pol, cri, log_std, torch.optim.Adam(list(pol.parameters()) + [log_std], lr=1e-4),
                                torch.optim.Adam(cri.parameters(), lr=1e-4), ib, RewardCfg(), ppo_epochs=1,
                                minibatches=2)
    assert np.isfinite(_check_ppo["v_ev"]) and _check_ppo["actor_updated"]


def test_force_telemetry_history_rmse_and_stop_agreement():
    """10.5 / 12.1 / 14.1 telemetry: WM history built as in imagination (start-pose padding); a perfect wrench
    prediction gives per-channel RMSE 0 on contact steps and stop recall / precision 1 against the episode's stop step
    (stop on the reading W_hat + episode offset + noise, as imagination; `wm_stop_noisefree` = the same test on
    W_hat); sliding and mean contact |F| from the sim."""
    T = 12
    x = np.zeros((T + 1, 6), np.float32)
    x[:, 0] = -PIN
    xc = x[:T].copy()
    xc[:, 0] += np.linspace(0.0, 4.0, T, dtype=np.float32)  # command pushes into a stuck plug, last |F| = 16 N
    f = 4.0 * (xc[:, 0] - x[:T, 0])
    w = np.zeros((T, 6), np.float32)
    w[:, 2] = -f
    x_slide = x.copy()
    x_slide[1:, 1] = 0.1 * np.arange(T)  # lateral travel of 0.1 mm per step
    sens0 = {"bota_sigma": 0.0, "bota_offset": np.zeros(6, np.float32)}  # noise-free sensor: reading = W_hat
    w_obs0 = np.random.default_rng(3).normal(0.0, 0.3, (T, 6)).astype(np.float32)  # reading at the start of each step
    w_obs1 = w_obs0 + 1.0
    tel = [{"x": x, "xc": xc, "w_true_next": w, "w_obs": w_obs0, "fail_force": True,
            "pin": PIN, **sens0},
           {"x": x_slide, "xc": xc, "w_true_next": w, "w_obs": w_obs1, "fail_force": True,
            "pin": PIN, **sens0}]
    wm = _StubWM("stuck", k=4.0)
    out = tcd.force_telemetry(wm, tel, 0.15, CPU, chunk=7)
    assert out["n_steps"] == 2 * T and max(out["wm_w_rmse_contact"]) < 1e-5 and out["wm_f_rmse_contact_n"] < 1e-5
    assert len(out["wm_w_rmse_contact"]) == 6
    assert out["wm_p_resid_mean_member"] is None  # HANDOFF 14.1 default: no peak metrics (18 only with the switch)
    st = out["wm_stop"]
    assert st["n_true"] == 2 and st["recall_exact"] == 1.0 and st["precision_exact"] == 1.0
    assert out["wm_stop_noisefree"] == st
    assert out["wm_pred_force_stop_steps"] == 2 and out["wm_pred_torque_stop_steps"] == 0
    # HANDOFF 14.1: the predicted stop uses each episode's own sensor model; an axial offset b[2] = -0.4 N lifts the
    # reading of the step before the last (|Fz| = 14.55 N) over 14.7 N, the noise-free diagnostic does not see it
    assert F_STOP_N - 0.4 < f[-2] < F_STOP_N
    off = np.zeros(6, np.float32)
    off[2] = -0.4
    tel_o = [{**tel[0], "bota_offset": off}]
    out_o = tcd.force_telemetry(_StubWM("stuck", k=4.0), tel_o, 0.15, CPU)
    assert out_o["wm_pred_force_stop_steps"] == 2 and out_o["wm_stop"]["precision_exact"] == 0.5
    assert out_o["wm_stop"]["recall_exact"] == 1.0 and out_o["wm_stop_noisefree"]["precision_exact"] == 1.0
    # the opposite offset b[2] = +0.4 N lowers the readings: only the last step (16 - 0.4 = 15.6 N) still stops
    off[2] = 0.4
    out_o2 = tcd.force_telemetry(_StubWM("stuck", k=4.0), [{**tel[0], "bota_offset": off}], 0.15, CPU)
    assert out_o2["wm_pred_force_stop_steps"] == 1 and out_o2["wm_stop"]["precision_exact"] == 1.0
    c = f >= 1.0
    assert abs(out["sim_f_contact_mean_n"] - f[c].mean()) < 1e-3 and out["n_contact_steps"] == 2 * int(c.sum())
    n_pairs = int((c[1:] & c[:-1]).sum())
    assert abs(out["sim_sliding_mm_per_ep"] - 0.5 * 0.1 * n_pairs) < 1e-4
    hx = torch.cat(wm.x_in)  # the stub saw x[t] as the last history frame
    assert torch.allclose(hx[:T, 0], torch.full((T,), -PIN))
    # the WM cond is each episode's own W_obs_t (the reading at the start of step t), in step order (chunk = 7)
    assert torch.equal(torch.cat(wm.cond_in), torch.as_tensor(np.concatenate([w_obs0, w_obs1])))
    # torque: a constant predicted torque above 1.91 N m flags a stop on every step; the sim stopped on the last one
    wc = np.array([0, 0, -3.0, 0, 2.0, 0], np.float32)
    tel_t = [{"x": x, "xc": xc, "w_true_next": np.tile(wc, (T, 1)),
              "w_obs": w_obs0,
              "fail_force": True, "pin": PIN, "bota_sigma": 0.25, "bota_offset": np.full(6, 0.01, np.float32)}]
    out_t = tcd.force_telemetry(_StubWM("stuck", w_const=wc), tel_t, 0.15, CPU)
    assert out_t["wm_pred_torque_stop_steps"] == T and out_t["wm_stop"]["recall_exact"] == 1.0
    assert out_t["wm_stop"]["precision_exact"] == round(1.0 / T, 4) and max(out_t["wm_w_rmse_contact"]) < 1e-6
    # per-channel error: bias on Mx only
    out_b = tcd.force_telemetry(_StubWM("stuck", w_const=wc + np.array([0, 0, 0, 0.1, 0, 0], np.float32)), tel_t, 0.15,
                                CPU)
    assert np.allclose(out_b["wm_w_rmse_contact"], [0, 0, 0, 0.1, 0, 0], atol=1e-4)
    assert np.allclose(out_b["wm_w_bias_contact"], [0, 0, 0, 0.1, 0, 0], atol=1e-4)


def test_force_telemetry_absf_residual_section15():
    """HANDOFF 15 log: |F_true| - |F_hat| with the ensemble MEAN (`predict_force`) on contact steps (true |F| >= 1 N)
    and on the step of a cell FORCE stop (last step, only for episodes with stop_force)."""
    T = 12
    x = np.zeros((T + 1, 6), np.float32)
    x[:, 0] = -PIN
    xc = x[:T].copy()
    xc[:, 0] += np.linspace(0.0, 4.0, T, dtype=np.float32)
    f = 4.0 * (xc[:, 0] - x[:T, 0])
    w = np.zeros((T, 6), np.float32)
    w[:, 2] = -f
    base = {"x": x, "xc": xc, "w_true_next": w, "w_obs": np.zeros((T, 6), np.float32), "fail_force": True, "pin": PIN,
            "bota_sigma": 0.0, "bota_offset": np.zeros(6, np.float32)}
    tel = [{**base, "stop_force": True}, {**base, "stop_force": False}]   # the second: a torque stop, not counted
    wm = _StubWM("stuck", k=4.0)
    r0 = tcd.force_telemetry(wm, tel, 0.15, CPU)["wm_absf_resid_mean_member"]
    c = f >= 1.0
    assert r0["contact"]["n"] == 2 * int(c.sum()) and abs(r0["contact"]["mean"]) < 1e-5
    assert r0["stop"]["n"] == 1 and abs(r0["stop"]["mean"]) < 1e-5
    # mean-member Fz bias +0.5 N (Fz < 0 in contact -> |F_hat| = |F| - 0.5): residual +0.5 N on contact and stop
    wm.mean_bias = 0.5
    r1 = tcd.force_telemetry(wm, tel, 0.15, CPU)["wm_absf_resid_mean_member"]
    assert abs(r1["stop"]["mean"] - 0.5) < 1e-4 and abs(r1["stop"]["median"] - 0.5) < 1e-4
    assert abs(r1["contact"]["mean"] - 0.5) < 1e-4
    # no force stop in the round: stop stats empty
    r2 = tcd.force_telemetry(wm, [tel[1]], 0.15, CPU)["wm_absf_resid_mean_member"]
    assert r2["stop"] == {"n": 0, "mean": None, "median": None}


def test_stop_terminal_penalty_section14():
    """HANDOFF 14: a cell-stop terminal pays r_T/(1-gamma) - 1/(1-gamma); success / timeout terminals do not."""
    cfg = RewardCfg()
    assert cfg.stop_pen == 1.0 and abs(cfg.stop_pen / (1.0 - cfg.gamma) - 100.0) < 1e-6
    wm = _StubWM("stuck", w_const=[0, 0, -30.0, 0, 0, 0])   # |Fz| = 30 N -> force stop on the first step for every env
    ib = _rollout(wm, _StubSampler([-10.0, -6.0, -3.0], lat_mm=0.2), H=20, cfg=cfg)
    assert torch.all(ib["done"][0] > 0.5)
    pin = torch.full((ib["rew"].shape[1],), PIN)
    r_v2 = reward(wm.x_out[0], torch.zeros_like(wm.x_out[0]), pin, cfg) - cfg.w_f * torch.linalg.norm(wm.w_out[0][:, :3], dim=-1)
    strict = strict_pose(wm.x_out[0], pin).float()
    want = (r_v2 - cfg.bonus * strict) / (1.0 - cfg.gamma) - 1.0 / (1.0 - cfg.gamma)
    assert torch.allclose(ib["rew"][0], want, atol=1e-4)


def _old_reward(x, r_pred, pin, cfg):
    """The pre-16 reward, written out (HANDOFF 16: the switch off must reproduce it bit for bit)."""
    return (-cfg.w_p * torch.linalg.norm(x[..., :3], dim=-1) - cfg.w_r * torch.linalg.norm(x[..., 3:], dim=-1)
            + cfg.bonus * strict_pose(x, pin).float() - cfg.w_c * torch.linalg.norm(r_pred, dim=-1))



def test_reward_insert_pose_section16R():
    """HANDOFF 16-R: r = -w_e e_in - w_d d - w_r tilt + bonus [success] - w_c |r_pred|, e_in = sqrt(max(d - d_in,
    0)^2 + lat^2), d = -x[0]; d_in = L - 1 (tips_1mm) or L / 2 (half); default off = the old reward bit-identical."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn((4096, 6), generator=g) * torch.tensor([10.0, 4.0, 4.0, 0.5, 0.5, 0.5]) - torch.tensor([8.0, 0, 0, 0, 0, 0])
    x[:, 0] = x[:, 0].clamp(max=0.0)                          # physical range: d = -x[0] >= 0
    x[:64, :3] = -torch.rand((64, 3), generator=g) * 0.5       # some strict successes
    rp = torch.randn((4096, 6), generator=g) * 0.3
    pin = torch.full((4096,), PIN)
    off = RewardCfg()
    assert off.insert_pose is False
    assert torch.equal(reward(x, rp, pin, off), _old_reward(x, rp, pin, off))
    for ed_name, d_in in (("tips_1mm", PIN - 1.0), ("half", PIN / 2.0)):
        on = RewardCfg(insert_pose=True, entry_depth=ed_name)
        r = reward(x, rp, pin, on)
        d = -x[:, 0]
        e_in = torch.sqrt((d - d_in).clamp(min=0.0) ** 2 + x[:, 1] ** 2 + x[:, 2] ** 2)
        exp = (-0.05 * e_in - 0.05 * d - on.w_r * torch.linalg.norm(x[:, 3:], dim=-1)
               + on.bonus * strict_pose(x, pin).float() - on.w_c * torch.linalg.norm(rp, dim=-1))
        assert torch.allclose(r, exp, atol=1e-5), ed_name
    with pytest.raises(ValueError):
        reward(x, rp, pin, RewardCfg(insert_pose=True, entry_depth="bogus"))


def test_reward_insert_pose_face_check_section16R():
    """HANDOFF 16-R check on the face (L = 16, lat = 4, no tilt): old reward -0.82 and sideways 1 mm gains ~0.01;
    new reward -1.01 and sideways 1 mm gains ~0.05."""
    def r(cfg, lat):
        x = torch.tensor([[-PIN, lat, 0.0, 0.0, 0.0, 0.0]])
        return float(reward(x, torch.zeros(1, 6), torch.tensor([PIN]), cfg)[0])
    old, new = RewardCfg(), RewardCfg(insert_pose=True)
    assert PIN == 16.0
    assert abs(r(old, 4.0) - (-0.82)) < 0.005
    assert 0.009 < r(old, 3.0) - r(old, 4.0) < 0.013
    assert abs(r(new, 4.0) - (-1.01)) < 0.005
    assert abs((r(new, 3.0) - r(new, 4.0)) - 0.05) < 0.005


def test_imagination_uses_insert_pose_reward_section16R():
    """HANDOFF 16-R: imagination pays the configured reward (same terminal / stop rules)."""
    cfg = RewardCfg(insert_pose=True)
    wm = _StubWM("hole", k=0.5)
    ib = _rollout(wm, _StubSampler([-3.0, -3.0, -3.0, -3.0], lat_mm=0.0), H=12, cfg=cfg)
    _check_masks(ib)
    assert torch.allclose(ib["rew"], _expected_rew(wm, ib, cfg), atol=1e-5)
    wm2 = _StubWM("hole", k=0.5)
    ib2 = _rollout(wm2, _StubSampler([-3.0, -3.0], lat_mm=1.5), H=12, cfg=cfg)
    assert torch.allclose(ib2["rew"], _expected_rew(wm2, ib2, cfg), atol=1e-5)
    wm3 = _StubWM("hole", k=0.5)
    ib3 = _rollout(wm3, _StubSampler([-3.0, -3.0], lat_mm=1.5), H=12, cfg=RewardCfg())
    assert not torch.allclose(ib3["rew"], ib2["rew"])


# ---------------- HANDOFF 18: the Section 13 peak output, restored behind PIPER_WM_PEAK=1 ----------------
def test_imagined_peak_stop():
    """core.imagined_peak_stop (Section 13 test, restored): max over 5 ticks of p_hat + n_k > thr,
    n_k = -b_ep[:, 2] + N(0, sigma_F^2)."""
    torch.manual_seed(0)
    thr = float(F_STOP_N)
    assert TICKS_PER_STEP == 5
    B = 4096
    p = torch.rand(B) * 30.0
    p[:4] = torch.tensor([thr - 1e-3, thr + 1e-3, thr, 0.0])
    z6 = torch.zeros((B, 6))
    out = imagined_peak_stop(p, z6, z6, thr)
    assert out.dtype == torch.bool and out.shape == (B,)
    assert torch.equal(out, p > thr)
    b = torch.zeros((2, 6))
    b[:, 2] = -0.4
    b[:, 0] = 5.0
    b[:, 3:] = -1.0
    assert imagined_peak_stop(torch.tensor([14.5, 14.2]), torch.zeros((2, 6)), b, thr).tolist() == [True, False]
    b[:, 2] = 0.4
    assert imagined_peak_stop(torch.tensor([14.9, 15.2]), torch.zeros((2, 6)), b, thr).tolist() == [False, True]
    n = 200_000
    s = 0.3
    sig = torch.full((n, 6), s)
    sig[:, 3:] = s * BOTA_SIGMA_M_PER_F
    pb = torch.full((n,), thr - 0.2)
    zb = torch.zeros((n, 6))
    r5 = float(imagined_peak_stop(pb, sig, zb, thr).float().mean())
    r1 = float(imagined_peak_stop(pb, sig, zb, thr, ticks=1).float().mean())
    q1 = 0.5 * (1.0 - float(torch.erf(torch.tensor(0.2 / s / 2 ** 0.5))))
    assert abs(r1 - q1) < 0.006, (r1, q1)
    assert abs(r5 - (1.0 - (1.0 - q1) ** 5)) < 0.006, (r5, q1)
    assert r5 > r1 + 0.3


@pytest.mark.skipif(not WM_PEAK, reason="runs in the PIPER_WM_PEAK=1 subprocess (test_peak_mode_subprocess)")
def test_imagined_force_stop_uses_peak_not_end_wrench():
    """HANDOFF 18 (= 13): the imagined force stop tests p_hat = f_hat[:, 6], not the end-of-step W (which only sets
    the reward); torque stays on the imagined reading."""
    for cfg in (RewardCfg(), RewardCfg(insert_pose=True)):
        wm = _StubWM("stuck", w_const=[0, 0, -30.0, 0, 0, 0], p_const=2.0)
        ib = _rollout(wm, _StubSampler([-30.0] * 32), H=6, cfg=cfg)
        _check_masks(ib)
        assert float(ib["force_stop_rate"]) == 0.0 and float(ib["fail_force_rate"]) == 0.0
        assert float(ib["timeout_rate"]) == 1.0
        assert torch.allclose(ib["rew"], _expected_rew(wm, ib, cfg), atol=1e-5)
        wm2 = _StubWM("stuck", w_const=[0, 0, -2.0, 0, 0, 0], p_const=30.0)
        ib2 = _rollout(wm2, _StubSampler([-30.0] * 32), H=6, cfg=cfg)
        _check_masks(ib2)
        assert float(ib2["force_stop_rate"]) == 1.0 and float(ib2["fail_force_rate"]) == 1.0
        assert float(ib2["torque_stop_rate"]) == 0.0 and torch.all(ib2["done"][0] == 1)
        assert torch.allclose(ib2["rew"], _expected_rew(wm2, ib2, cfg), atol=1e-5)
        # torque still stops on the imagined reading, with a small peak
        m = TORQUE_STOP_NM
        wm3 = _StubWM("stuck", w_const=[0, 0, -2.0, 0, 0, m + 0.3], p_const=2.0)
        ib3 = _rollout(wm3, _StubSampler([-30.0] * 32), H=6, cfg=cfg)
        assert float(ib3["torque_stop_rate"]) == 1.0 and float(ib3["force_stop_rate"]) == 0.0


@pytest.mark.skipif(not WM_PEAK, reason="runs in the PIPER_WM_PEAK=1 subprocess (test_peak_mode_subprocess)")
def test_peak_mode_core_dims():
    from blindins.core import W_SCALE_FLOOR, wm_force_target
    assert WM_F_DIM == 7 and W_SCALE_FLOOR.shape == (7,) and float(W_SCALE_FLOOR[6]) == 0.25
    w = np.arange(12, dtype=np.float32).reshape(2, 6)
    t = wm_force_target(w, np.array([3.0, 4.0]))
    assert t.shape == (2, 7) and np.array_equal(t[:, :6], w) and t[:, 6].tolist() == [3.0, 4.0]
    with pytest.raises(ValueError):
        wm_force_target(w)


def test_peak_mode_subprocess():
    """Runs the PIPER_WM_PEAK=1 tests above in a fresh interpreter (the switch is read at import)."""
    import os
    import subprocess
    import sys
    if WM_PEAK:
        pytest.skip("already in peak mode")
    env = dict(os.environ, PIPER_WM_PEAK="1")
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__,
                        "-k", "uses_peak_not_end_wrench or peak_mode_core_dims or imagined_peak_stop"],
                       env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
    assert "3 passed" in r.stdout, r.stdout[-1500:]


# ------------------------------------------------------------------------------------------------ HANDOFF 17-T
def _rollout_17t(wm, gaps, H=6, **kw):
    torch.manual_seed(0)
    return tcd.collect_imagined_rollout(wm, _PushPolicy(), _ConstCritic(), torch.full((6,), -10.0),
                                        _StubSampler(gaps), B=len(gaps), H=H, rew_cfg=RewardCfg(), min_p=0.15,
                                        device=CPU, **kw)


@pytest.mark.skipif(WM_PEAK, reason="end-of-step wrench stop (the peak law has its own tests)")
def test_17t_stop_margin_lowers_imagined_limits():
    B = 64
    w12 = [0.0, 0.0, -12.0, 0.0, 0.0, 0.0]
    # off (None) and a zero margin are the same rollout as before
    a = _rollout_17t(_StubWM("stuck", w_const=w12), [-2.0] * B)
    b = _rollout_17t(_StubWM("stuck", w_const=w12), [-2.0] * B, stop_margin=(0.0, 0.0))
    assert all(torch.equal(a[k], b[k]) for k in ("rew", "alive", "done", "obs"))
    assert float(a["force_stop_rate"]) == 0.0          # 12 N + offset + noise stays below 14.7 N
    c = _rollout_17t(_StubWM("stuck", w_const=w12), [-2.0] * B, stop_margin=(4.0, 0.0))
    assert float(c["force_stop_rate"]) == 1.0          # limit 10.7 N
    assert float(c["done"][0].mean()) == 1.0            # on the first step
    # torque: |M| = 1.8 N m < 1.91 N m; with a 0.5 N m margin every episode stops
    wm_m = [0.0, 0.0, -1.0, 1.8, 0.0, 0.0]
    d = _rollout_17t(_StubWM("stuck", w_const=wm_m), [-2.0] * B)
    e = _rollout_17t(_StubWM("stuck", w_const=wm_m), [-2.0] * B, stop_margin=(0.0, 0.5))
    assert float(d["torque_stop_rate"]) == 0.0 and float(e["torque_stop_rate"]) == 1.0


def test_17t_force_pen_ramp():
    for f, pen in ((9.0, 0.0), (10.0, 0.0), (12.35, 0.5), (13.5, 3.5 / 4.7)):
        w = [0.0, 0.0, -f, 0.0, 0.0, 0.0]
        a = _rollout_17t(_StubWM("stuck", w_const=w), [-2.0] * 8, H=4)
        b = _rollout_17t(_StubWM("stuck", w_const=w), [-2.0] * 8, H=4, force_pen=True)
        assert torch.equal(a["alive"], b["alive"]) and float(a["alive"].min()) == 1.0   # no stop, no success
        assert torch.allclose(b["rew"] - a["rew"], torch.full_like(a["rew"], -pen), atol=1e-5), (f, pen)
    # default off: identical to the pre-17-T reward (the other reward tests use force_pen=False implicitly)
    assert tcd.FPEN_SAFE_N == 10.0 and tcd.FPEN_W == 1.0


def test_17t_clip_margins_and_pool_residuals():
    cap_m = 4.0 * tcd.TORQUE_STOP_NM / F_STOP_N
    assert tcd._clip_margins(1.2, 0.1, (0.0, 0.0)) == (1.2, 0.1)
    assert tcd._clip_margins(-0.5, 9.0, (0.0, 0.0)) == (0.0, pytest.approx(cap_m))
    assert tcd._clip_margins(7.0, None, (0.3, 0.2)) == (4.0, 0.2)
    assert tcd._clip_margins(None, None, (0.3, 0.2)) == (0.3, 0.2)
    # pool: traj 0 ends in a force stop (last row fmax 15 N, true |F| 14 N); traj 1 crosses 15 N on a middle row only
    T = 5
    traj = np.repeat([0, 1], T)
    t = np.tile(np.arange(T), 2)
    fmax = np.zeros(2 * T, np.float32)
    fmax[T - 1] = 15.0
    fmax[T + 2] = 15.0
    wt = np.zeros((2 * T, 6), np.float32)
    wt[:, 2] = -14.0
    z = {"traj": traj, "t": t, "fmax_ax": fmax, "fmax_lat": np.zeros_like(fmax),
         "fail_torque": np.zeros(2 * T, bool), "x": np.zeros((2 * T, 6), np.float32),
         "xc": np.zeros((2 * T, 6), np.float32), "w_obs": np.zeros((2 * T, 6), np.float32),
         "pin_mm": np.full(2 * T, PIN, np.float32), "w_true_next": wt}
    wm = _StubWM("stuck", w_const=[0.0, 0.0, -10.5, 0.0, 0.0, 0.0])
    res = tcd.pool_stop_residuals(wm, z, np.ones(2 * T, bool), CPU)
    assert res["force"]["n"] == 1 and abs(res["force"]["mean"] - 3.5) < 1e-4
    assert res["torque"] == {"n": 0, "mean": None}
    res2 = tcd.pool_stop_residuals(wm, z, traj == 1, CPU)
    assert res2["force"]["n"] == 0
