"""Unit checks for scripts/train_cam_dyna.py under HANDOFF 9.7 / 10 (no contact rules): GAE with termination,
imagination with the WM |F| output (reward r_t(v2) - w_f |F|_t, force stop at predicted |F| > 14.7 N, success at the
end of a step, terminal reward r_T / (1 - gamma) incl. the force term, no strict +1 on a force stop, frozen finished
envs, truncation bootstrap), 7-D policy observation [x_g, F_obs] with the HANDOFF 12 imagined force reading (sigma_ep
~ U[0.1, 0.4] per episode, F_obs_0 = |n|, F_obs_t+1 = |F_hat e_ax + n|), 6-D x_g + 25-D critic state, the 10.5 force
telemetry, PPO update, checkpoint guard.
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

from blindins.action_limits import F_STOP_N, limit_action_t  # noqa: E402
from blindins.core import ACT_SCALE, BOX, HIST, RewardCfg, apply_cmd_limits, reward, strict_pose  # noqa: E402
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
    """Axial-only toy plant with a |F| output (noise-free, N). Lateral / rotation stay at their start values.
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
                "cond": torch.zeros((B, 0)), "gid": torch.zeros(B, dtype=torch.int64),
                "port_id": torch.zeros(B, dtype=torch.int64), "u_cap": torch.full((B,), 2.0)}


class _PushPolicy(nn.Module):
    """Stand-in for BlindGRUPolicy's stepping API: constant axial push tanh(pre) = (0.9, 0, ...); records the 7-D obs."""

    def __init__(self, ax=0.9):
        super().__init__()
        self.register_buffer("act_scale", torch.tensor(ACT_SCALE, dtype=torch.float32))
        self.pre = torch.zeros(6)
        self.pre[0] = float(np.arctanh(ax))
        self.obs = []

    def reset(self, batch_size=1):
        pass

    def step_blind(self, obs):
        assert obs.ndim == 2 and obs.shape[1] == tcd.POLICY_OBS_DIM == 7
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
    assert ib["obs"].shape[-1] == 7 and ib["priv"].shape[-1] == 25
    assert bool(torch.isfinite(ib["obs"]).all()) and bool((ib["obs"][..., 6] >= 0).all())
    done_any = torch.from_numpy(dn.sum(0) > 0)
    assert torch.all(ib["last_val"][done_any] == 0) and torch.all(ib["last_val"][~done_any] == 1)


def _expected_rew(wm, ib, cfg):
    """Per-step reward from the stub's outputs: v2 reward - w_f * |F| (clamped at 0), minus the strict +1 on a force
    stop, x 1 / (1 - gamma) on the done step, 0 after it."""
    H, B = ib["rew"].shape
    pin = torch.full((B,), PIN)
    f = torch.stack([wm.f_out[t].clamp(min=0.0) for t in range(H)])
    r = torch.stack([reward(wm.x_out[t], torch.zeros(B, 6), pin, cfg) for t in range(H)]) - cfg.w_f * f
    stop = f > F_STOP_N
    strict = torch.stack([strict_pose(wm.x_out[t], pin) for t in range(H)])
    r = torch.where(stop, r - cfg.bonus * strict.float(), r)
    r = torch.where(ib["done"] > 0.5, r / (1.0 - cfg.gamma), r)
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
    # policy observation [x_g, F_obs]: x_g = x + eps (eps = 0 here) at the start of each step; PPO stores what the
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
    # a negative regression output is no contact: |F| = 0, no bonus
    wmn = _StubWM("stuck", f_const=-5.0)
    ibn = _rollout(wmn, _StubSampler([-30.0]), H=3, cfg=cfg)
    r_v2n = torch.stack([reward(wmn.x_out[t], torch.zeros(1, 6), torch.full((1,), PIN), cfg) for t in range(3)])
    assert torch.allclose(ibn["rew"], r_v2n, atol=1e-6)


def test_hard_push_force_stop_is_failure_without_bonus():
    cfg = RewardCfg()
    # stiff and stuck at the face: the first push gives |F|_1 = 30 * ~0.8 > 14.7 N -> force stop on step 0
    wm = _StubWM("stuck", k=30.0)
    ib = _rollout(wm, _StubSampler([0.0, 0.0]), H=30, cfg=cfg)
    _check_masks(ib)
    assert float(wm.f_out[0][0]) > F_STOP_N
    assert float(ib["fail_force_rate"]) == 1.0 and float(ib["strict_rate"]) == 0.0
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
    assert torch.allclose(ib2["rew"][0], (r_v2 - cfg.bonus - cfg.w_f * wm2.f_out[0]) / (1.0 - cfg.gamma), atol=1e-5)
    assert torch.allclose(ib2["rew"], _expected_rew(wm2, ib2, cfg), atol=1e-5)
    # the threshold is on the noise-free prediction: 14.69 N never stops, 14.71 N always stops
    ib3 = _rollout(_StubWM("stuck", f_const=14.69), _StubSampler([-30.0] * 64), H=5, cfg=cfg)
    assert float(ib3["fail_force_rate"]) == 0.0 and float(ib3["timeout_rate"]) == 1.0
    ib4 = _rollout(_StubWM("stuck", f_const=14.71), _StubSampler([-30.0] * 64), H=5, cfg=cfg)
    assert float(ib4["fail_force_rate"]) == 1.0 and torch.all(ib4["done"][0] == 1)


def test_imagined_f_obs_law_reaches_policy():
    """HANDOFF 12: F_obs_0 = |n| (free air), F_obs_t+1 = |F_hat_t e_ax + n|, n ~ N(0, sigma_ep^2 I3), sigma_ep ~
    U[0.1, 0.4] fixed per imagined episode; F_hat = the clamped WM |F| of the step; the policy gets exactly ib["obs"]."""
    B, H = 2048, 30
    # F_hat = 0: Maxwell mean E|n| = sigma sqrt(8 / pi), E sigma = 0.25 -> 0.399 N; a negative output is no contact
    for f_c in (0.0, -5.0):
        ib = _rollout(_StubWM("stuck", f_const=f_c), _StubSampler([-30.0] * B), H=H)
        fo = ib["obs"][..., 6]
        assert bool((fo > 0).all())
        assert abs(float(fo[0].mean()) - 0.25 * np.sqrt(8.0 / np.pi)) < 0.02, float(fo[0].mean())  # reset reading
        assert abs(float(fo[1:].mean()) - 0.25 * np.sqrt(8.0 / np.pi)) < 0.01, float(fo[1:].mean())
    # large F_hat: F_obs ~ F_hat + n_ax; per-episode std = sigma_ep in [0.1, 0.4], fixed within the episode
    f_c = 10.0
    pol = _PushPolicy()
    ib = _rollout(_StubWM("stuck", f_const=f_c), _StubSampler([-30.0] * 512), H=60, policy=pol)
    fo = ib["obs"][1:, :, 6]
    assert float(ib["timeout_rate"]) == 1.0
    assert abs(float(fo.mean()) - f_c) < 0.02 and float((fo - f_c).abs().max()) < 6 * 0.4
    sd = fo.std(dim=0)
    assert 0.05 < float(sd.min()) and float(sd.max()) < 0.6
    assert float(torch.quantile(sd, 0.1)) < 0.2 and float(torch.quantile(sd, 0.9)) > 0.3
    assert torch.equal(torch.stack(pol.obs), ib["obs"])  # the policy gets the 7-D obs that PPO stores
    # F_obs_t+1 follows the WM force of step t (face push on a stub spring)
    wm = _StubWM("hole", k=4.0)
    ib = _rollout(wm, _StubSampler([-2.0] * 64, lat_mm=1.0), H=20)
    f_hat = torch.stack(wm.f_out[:19])  # (19, 64)
    assert float((ib["obs"][1:, :, 6] - f_hat).abs().max()) < 6 * 0.4
    assert float(f_hat.max()) > 3.0


def test_policy_checkpoint_guard():
    """Deploy / resume guard: GRU input dim 7 and a valid f_scale buffer."""
    pol = BlindGRUPolicy(obs_dim=tcd.POLICY_OBS_DIM, hidden_dim=32)
    pol.set_stats(torch.randn(64, 6), f_scale=2.5)
    sd = pol.state_dict()
    tcd._check_policy_obs_dim(sd, "test")
    assert abs(float(sd["f_scale"]) - 2.5) < 1e-6
    bad = dict(sd)
    bad["in_proj.0.weight"] = sd["in_proj.0.weight"][:, :6]
    for b in (bad, {k: v for k, v in sd.items() if k != "f_scale"}):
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
    """Real BlindGRUPolicy on [x_g, F_obs] / AsymGRUValue on x_g: rollout, stats over alive steps, PPO update."""
    torch.manual_seed(0)
    pol = BlindGRUPolicy(obs_dim=tcd.POLICY_OBS_DIM, hidden_dim=32)
    cri = AsymGRUValue(priv_dim=tcd.PRIV_DIM, gru_dim=32, hidden=32)
    log_std = nn.Parameter(torch.full((6,), tcd.LOG_STD_INIT))
    sampler = _StubSampler([-10.0, -6.0, -3.0, -1.0] * 4, lat_mm=0.2)
    ib = tcd.collect_imagined_rollout(_StubWM("hole"), pol, cri, log_std, sampler, B=16, H=24, rew_cfg=RewardCfg(),
                                      min_p=0.15, device=CPU, explore_random=True)
    m = ib["alive"].reshape(-1) > 0.5
    xg_flat = ib["obs"].reshape(-1, tcd.POLICY_OBS_DIM)[m][:, :tcd.OBS_DIM]
    pol.set_stats(xg_flat, f_scale=4.0)
    cri.set_stats(xg_flat, ib["priv"].reshape(-1, tcd.PRIV_DIM)[m])
    ib = tcd.collect_imagined_rollout(_StubWM("hole"), pol, cri, log_std, sampler, B=16, H=24, rew_cfg=RewardCfg(),
                                      min_p=0.15, device=CPU)
    _check_ppo = tcd.ppo_update(pol, cri, log_std, torch.optim.Adam(list(pol.parameters()) + [log_std], lr=1e-4),
                                torch.optim.Adam(cri.parameters(), lr=1e-4), ib, RewardCfg(), ppo_epochs=1,
                                minibatches=2)
    assert np.isfinite(_check_ppo["v_ev"]) and _check_ppo["actor_updated"]


def test_force_telemetry_history_rmse_and_stop_agreement():
    """10.5 telemetry: WM history built as in imagination (start-pose padding); a perfect |F| prediction gives RMSE 0
    and stop recall / precision 1 against the episode's fail_force step; sliding and mean contact |F| from the sim."""
    T = 12
    x = np.zeros((T + 1, 6), np.float32)
    x[:, 0] = -PIN
    xc = x[:T].copy()
    xc[:, 0] += np.linspace(0.0, 4.0, T, dtype=np.float32)  # command pushes into a stuck plug, last |F| = 16 N
    f = 4.0 * (xc[:, 0] - x[:T, 0])
    x_slide = x.copy()
    x_slide[1:, 1] = 0.1 * np.arange(T)  # lateral travel of 0.1 mm per step
    tel = [{"x": x, "xc": xc, "f_mag_next": f, "fail_force": True, "pin": PIN},
           {"x": x_slide, "xc": xc, "f_mag_next": f, "fail_force": True, "pin": PIN}]
    wm = _StubWM("stuck", k=4.0)
    out = tcd.force_telemetry(wm, tel, 0.15, CPU, chunk=7)
    assert out["n_steps"] == 2 * T and out["wm_f_rmse_contact_n"] < 1e-5
    st = out["wm_stop"]
    assert st["n_true"] == 2 and st["recall_exact"] == 1.0 and st["precision_exact"] == 1.0
    c = f >= 1.0
    assert abs(out["sim_f_contact_mean_n"] - f[c].mean()) < 1e-3 and out["n_contact_steps"] == 2 * int(c.sum())
    n_pairs = int((c[1:] & c[:-1]).sum())
    assert abs(out["sim_sliding_mm_per_ep"] - 0.5 * 0.1 * n_pairs) < 1e-4
    hx = torch.cat(wm.x_in)  # the stub saw x[t] as the last history frame
    assert torch.allclose(hx[:T, 0], torch.full((T,), -PIN))
