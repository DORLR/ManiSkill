"""Unit checks for scripts/train_cam_dyna.py under the simplified design (HANDOFF 9, 9.7): GAE with termination,
imagination with the WM force output (R1 / R2, force stop, success at the end of a step, terminal reward
r_T / (1 - gamma), no strict +1 on a force stop, frozen finished envs, truncation bootstrap), 6-D x_g observation, 25-D critic state.
Run: PYTHONPATH=R:R/dreamin python -m pytest dreamin/tests/test_trainer_piper.py"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train_cam_dyna.py"
_spec = importlib.util.spec_from_file_location("train_cam_dyna_piper", _SCRIPT)
tcd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tcd)

from blindins.contact_rules import F_STOP_N, RETREAT_CLEAR_MM, RETREAT_STEP_MM  # noqa: E402
from blindins.core import ACT_SCALE, HIST, RewardCfg, reward, strict_pose  # noqa: E402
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
    """Axial-only toy plant with a force output (noise-free, N). Lateral / rotation stay at their start values.
    'hole': the plug follows the command axially; it is blocked at the face (x_ax <= -L) unless aligned
            (|y|, |z| <= 0.5 mm), then at the bottom (x_ax <= 0). F = k * (cmd_ax - x_ax), the spring between the
            command and the blocked plug.
    'stuck': the plug never moves; F = k * max(0, cmd_ax - x_ax).
    f_const: if given, the force output is this constant instead.
    Records the state and command of every call (all envs, alive or not)."""

    def __init__(self, mode, k=4.0, f_const=None):
        super().__init__()
        self.mode, self.k, self.f_const = mode, float(k), f_const
        self.x_in, self.cmd_in, self.x_out, self.f_out = [], [], [], []

    def step(self, hx, hxc, cmd, cond, pin, min_p=0.15, return_mi=False, return_force=False):
        assert hx.shape[1:] == (4, 6) and hxc.shape[1:] == (3, 6) and cond.shape[1] == 0
        x = hx[:, -1]
        xn = x.clone()
        if self.mode == "hole":
            aligned = (x[:, 1:3].abs() <= 0.5).all(dim=-1)
            block = torch.where(aligned, torch.zeros_like(pin), -pin)
            xn[:, 0] = torch.minimum(cmd[:, 0], block)
        f = self.k * (cmd[:, 0] - xn[:, 0]).clamp(min=0.0)
        if self.f_const is not None:
            f = torch.full_like(f, float(self.f_const))
        self.x_in.append(x.clone())
        self.cmd_in.append(cmd.clone())
        self.x_out.append(xn.clone())
        self.f_out.append(f.clone())
        out = [xn, torch.zeros_like(x)]
        if return_mi:
            out.append(torch.zeros(x.shape[0]))
        if return_force:
            out.append(f)
        return tuple(out)


class _StubSampler:
    """Start x0_ax = -L + gap (gap per env, mm; negative = before the face), lateral y = lat; eps = 0."""

    def __init__(self, gaps, lat_mm=0.0, sigma=0.0, x0=None):
        self.gaps, self.lat, self.sigma, self.x0 = list(gaps), lat_mm, sigma, x0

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
                "cond": torch.zeros((B, 0)), "gid": torch.zeros(B, dtype=torch.int64),
                "port_id": torch.zeros(B, dtype=torch.int64), "u_cap": torch.full((B,), 2.0),
                "bota_sigma": torch.full((B,), float(self.sigma))}


class _PushPolicy(nn.Module):
    """Stand-in for BlindGRUPolicy's stepping API: constant axial push tanh(pre) = (0.9, 0, ...); checks obs = x_g."""

    def __init__(self, ax=0.9):
        super().__init__()
        self.register_buffer("act_scale", torch.tensor(ACT_SCALE, dtype=torch.float32))
        self.pre = torch.zeros(6)
        self.pre[0] = float(np.arctanh(ax))
        self.obs = []

    def reset(self, batch_size=1):
        pass

    def step_blind(self, obs):
        assert obs.ndim == 2 and obs.shape[1] == tcd.OBS_DIM
        self.obs.append(obs.clone())
        return self.pre.expand(obs.shape[0], 6).clone(), obs


class _ConstCritic(nn.Module):
    """Stand-in for AsymGRUValue's stepping API: V = 1 everywhere (checks the 6-D obs and the 25-D state)."""

    def step_value(self, obs, s_priv, h_v):
        assert obs.shape[1] == tcd.OBS_DIM and s_priv.shape[1] == tcd.PRIV_DIM == 25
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
    assert ib["obs"].shape[-1] == 6 and ib["priv"].shape[-1] == 25
    done_any = torch.from_numpy(dn.sum(0) > 0)
    assert torch.all(ib["last_val"][done_any] == 0) and torch.all(ib["last_val"][~done_any] == 1)


def _expected_rew(wm, ib, cfg):
    """Per-step reward from the stub's outputs (sigma = 0): v2 reward, minus the strict +1 on a force stop,
    x 1 / (1 - gamma) on the done step, 0 after it."""
    H, B = ib["rew"].shape
    pin = torch.full((B,), PIN)
    r = torch.stack([reward(wm.x_out[t], torch.zeros(B, 6), pin, cfg) for t in range(H)])
    stop = torch.stack([wm.f_out[t] > F_STOP_N for t in range(H)])
    strict = torch.stack([strict_pose(wm.x_out[t], pin) for t in range(H)])
    r = torch.where(stop, r - cfg.bonus * strict.float(), r)
    r = torch.where(ib["done"] > 0.5, r / (1.0 - cfg.gamma), r)
    return r * ib["alive"]


def test_aligned_straight_push_seats_with_terminal_reward():
    cfg = RewardCfg()
    wm = _StubWM("hole", k=4.0)
    ib = _rollout(wm, _StubSampler([-10.0, -6.0, -3.0], lat_mm=0.2, sigma=0.0), H=80, cfg=cfg)
    _check_masks(ib)
    assert float(ib["strict_rate"]) == 1.0 and float(ib["fail_force_rate"]) == 0.0
    assert float(ib["rule2_rate"]) == 0.0 and float(ib["timeout_rate"]) == 0.0
    dn = ib["done"].numpy()
    t_done = dn.argmax(0)
    for b, t in enumerate(t_done):  # success on the first step whose end pose is strict (depth < 1.25 mm), no hold
        depth = -wm.x_out[t][b, 0].item()
        assert depth < 1.25 and -wm.x_out[t - 1][b, 0].item() >= 1.25
    assert len(set(t_done.tolist())) == 3  # envs end at different steps
    assert torch.allclose(ib["rew"], _expected_rew(wm, ib, cfg), atol=1e-5)
    # policy observation = x_g = x + eps (eps = 0 here) at the start of each step
    pol = _PushPolicy()
    wm2 = _StubWM("hole", k=4.0)
    ib2 = _rollout(wm2, _StubSampler([-10.0, -6.0, -3.0], lat_mm=0.2), H=80, cfg=cfg, policy=pol)
    assert torch.allclose(ib2["obs"][0], wm2.x_in[0]) and torch.allclose(ib2["obs"][5], wm2.x_in[5])


def test_finished_envs_are_frozen():
    wm = _StubWM("hole", k=4.0)
    ib = _rollout(wm, _StubSampler([-10.0, -3.0], lat_mm=0.2), H=40)
    t1 = int(ib["done"][:, 1].argmax())
    assert ib["done"][:, 0].argmax() > t1
    x_end = wm.x_out[t1][1]
    for t in range(t1 + 1, 40):  # the finished env's state stops changing; its obs too
        assert torch.equal(wm.x_in[t][1], x_end)
        assert torch.equal(ib["obs"][min(t, 39)][1], ib["obs"][t1 + 1][1])
    assert torch.all(ib["rew"][t1 + 1:, 1] == 0)


def test_face_push_triggers_r2_retreat_and_resumes_after_clear():
    wm = _StubWM("hole", k=4.0)
    ib = _rollout(wm, _StubSampler([-2.0], lat_mm=1.0), H=40)  # misaligned: blocked at the face
    _check_masks(ib)
    assert float(ib["strict_rate"]) == 0.0 and float(ib["fail_force_rate"]) == 0.0 and float(ib["rule2_rate"]) > 0
    x_ax = np.array([float(x[0, 0]) for x in wm.x_in])
    c_ax = np.array([float(c[0, 0]) for c in wm.cmd_in])
    f = np.array([float(v[0]) for v in wm.f_out])
    c_prev = np.concatenate([[x_ax[0]], c_ax[:-1]])
    d_cmd = c_ax - c_prev
    retreat = np.isclose(d_cmd, -RETREAT_STEP_MM, atol=1e-5)
    t_fire = int(np.flatnonzero(retreat)[0])
    assert f[t_fire - 1] >= 3.0 and np.all(f[: t_fire - 1] < 3.0)  # R2 fires on the reading F_t >= 3 N
    x_fire = x_ax[t_fire]
    t_res = t_fire + int(np.flatnonzero(x_ax[t_fire:] <= x_fire - RETREAT_CLEAR_MM + 1e-6)[0])
    assert np.all(retreat[t_fire:t_res])                          # -0.9 mm per step until 1.5 mm behind
    assert d_cmd[t_res] > 0.5                                     # then the policy resumes (push)
    for t in range(t_fire, t_res):                                # retreat: lateral / rotation command unchanged
        assert torch.allclose(wm.cmd_in[t][0, 1:], (wm.cmd_in[t - 1][0, 1:] if t > 0 else wm.x_in[0][0, 1:]))
    # the cycle repeats: R2 fires again after resuming (no new trigger while retreating)
    assert retreat[t_res:].any()
    assert float(ib["r2_fire_per_ep"]) >= 2


def test_force_stop_terminates_as_failure():
    cfg = RewardCfg()
    # stiff and stuck at the face: the first push gives F_1 = 30 * ~0.81 > 14.7 N -> force stop on step 0
    wm = _StubWM("stuck", k=30.0)
    ib = _rollout(wm, _StubSampler([0.0, 0.0]), H=30, cfg=cfg)
    _check_masks(ib)
    assert float(wm.f_out[0][0]) > F_STOP_N
    assert float(ib["fail_force_rate"]) == 1.0 and float(ib["strict_rate"]) == 0.0
    assert torch.all(ib["done"][0] == 1) and torch.all(ib["alive"][1:] == 0)
    assert torch.allclose(ib["rew"], _expected_rew(wm, ib, cfg), atol=1e-5)  # r_T / (1 - gamma) also on failure
    # strict pose and force stop on the same step -> failure
    x0 = torch.zeros((2, 6))
    wm2 = _StubWM("stuck", k=30.0)
    ib2 = _rollout(wm2, _StubSampler([0.0, 0.0], x0=x0), H=30, cfg=cfg)
    assert float(ib2["fail_force_rate"]) == 1.0 and float(ib2["strict_rate"]) == 0.0
    assert torch.all(ib2["done"][0] == 1)
    # the force-stop step pays r_T without the strict +1 term, / (1 - gamma)
    assert bool(strict_pose(wm2.x_out[0], torch.full((2,), PIN)).all())
    r_v2 = reward(wm2.x_out[0], torch.zeros(2, 6), torch.full((2,), PIN), cfg)
    assert torch.allclose(ib2["rew"][0], (r_v2 - cfg.bonus) / (1.0 - cfg.gamma), atol=1e-5)
    assert torch.allclose(ib2["rew"], _expected_rew(wm2, ib2, cfg), atol=1e-5)
    # soft: F stays <= k * u_cap = 4 * 2 = 8 N -> R2 retreats, no stop, truncation at H bootstraps
    ib3 = _rollout(_StubWM("stuck", k=4.0), _StubSampler([0.0, 0.0]), H=30, cfg=cfg)
    _check_masks(ib3)
    assert float(ib3["fail_force_rate"]) == 0.0 and float(ib3["timeout_rate"]) == 1.0 and float(ib3["rule2_rate"]) > 0


def test_force_reading_noise():
    # free air (F = 0) with sigma 0.4 N: readings are pure noise, R1 fires at P(N(0, 0.4) >= 1) ~ 0.6 %, never a stop
    wm = _StubWM("hole", k=4.0)
    ib = _rollout(wm, _StubSampler([-30.0] * 256, sigma=0.4), H=20)
    r1 = float(ib["rule1_rate"])
    assert 0.0 < r1 < 0.03 and float(ib["rule2_rate"]) == 0.0 and float(ib["fail_force_rate"]) == 0.0
    # the episode's sd is added to the WM force: F_wm = 14.0 N, sigma 0.4 -> P(stop) = P(N(0,1) > 1.75) ~ 4 %
    ib2 = _rollout(_StubWM("stuck", f_const=14.0), _StubSampler([-30.0] * 4000, sigma=0.4), H=1)
    assert 0.025 < float(ib2["fail_force_rate"]) < 0.06
    ib3 = _rollout(_StubWM("stuck", f_const=14.0), _StubSampler([-30.0] * 500, sigma=0.0), H=1)
    assert float(ib3["fail_force_rate"]) == 0.0


def test_pack_priv_has_no_identity():
    B = 4
    x = torch.randn(B, 6)
    p1 = tcd.pack_priv(x, torch.zeros(B, 6), x, torch.full((B,), PIN), torch.full((B,), 2.0), torch.zeros(B))
    assert p1.shape == (B, 25)


def test_ppo_update_on_imagined_batch_with_real_networks():
    """Real BlindGRUPolicy / AsymGRUValue on 6-D x_g: rollout, normalisation stats over alive steps, PPO update."""
    torch.manual_seed(0)
    pol = BlindGRUPolicy(hidden_dim=32)
    cri = AsymGRUValue(priv_dim=tcd.PRIV_DIM, gru_dim=32, hidden=32)
    log_std = nn.Parameter(torch.full((6,), tcd.LOG_STD_INIT))
    sampler = _StubSampler([-10.0, -6.0, -3.0, -1.0] * 4, lat_mm=0.2, sigma=0.2)
    ib = tcd.collect_imagined_rollout(_StubWM("hole"), pol, cri, log_std, sampler, B=16, H=24, rew_cfg=RewardCfg(),
                                      min_p=0.15, device=CPU, explore_random=True)
    m = ib["alive"].reshape(-1) > 0.5
    obs_flat = ib["obs"].reshape(-1, tcd.OBS_DIM)[m]
    pol.set_stats(obs_flat)
    cri.set_stats(obs_flat, ib["priv"].reshape(-1, tcd.PRIV_DIM)[m])
    ib = tcd.collect_imagined_rollout(_StubWM("hole"), pol, cri, log_std, sampler, B=16, H=24, rew_cfg=RewardCfg(),
                                      min_p=0.15, device=CPU)
    _check_ppo = tcd.ppo_update(pol, cri, log_std, torch.optim.Adam(list(pol.parameters()) + [log_std], lr=1e-4),
                                torch.optim.Adam(cri.parameters(), lr=1e-4), ib, RewardCfg(), ppo_epochs=1,
                                minibatches=2)
    assert np.isfinite(_check_ppo["v_ev"]) and _check_ppo["actor_updated"]


def test_wm_force_rule_check_history_and_agreement():
    """9.5 check: WM history built as in imagination (start-pose padding), noise-free readings -> perfect agreement."""
    T = 12
    x = np.zeros((T + 1, 6), np.float32)
    x[:, 0] = -PIN
    xc = x[:T].copy()
    xc[:, 0] += np.linspace(0.0, 2.0, T, dtype=np.float32)  # command pushes into a stuck plug
    f_read = 4.0 * (xc[:, 0] - x[:T, 0])
    tel = [{"x": x, "xc": xc, "f_read_next": f_read, "f_true_next": f_read, "pin": PIN, "bota_sigma": 0.0}] * 3
    wm = _StubWM("stuck", k=4.0)
    out = tcd.wm_force_rule_check(wm, tel, 0.15, CPU, seed=0, chunk=7)
    assert out["n_steps"] == 3 * T and out["f_mae_vs_true_n"] < 1e-5
    for r in ("R1", "R2"):
        assert out[r]["n_true"] > 0 and out[r]["recall_exact"] == 1.0 and out[r]["precision_exact"] == 1.0
    hx = torch.cat(wm.x_in)  # the stub saw x[t] as the last history frame
    assert torch.allclose(hx[:T, 0], torch.full((T,), -PIN))
