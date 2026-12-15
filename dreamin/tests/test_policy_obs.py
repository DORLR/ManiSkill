"""Policy observation [x_g, W_obs] (HANDOFF 12.1): 12-D GRU policy (W_obs normalised per channel by w_scale (6,),
w_scale in the state_dict), 6-D critic, straight push on obs[:, :6], eval checkpoint guard (rejects 6-D / 7-D / 23-D
inputs and a missing / scalar / non-positive w_scale), and an end-to-end `piper_eval.py --limit 2` run on dev with a
12-D GRU checkpoint and straight_push.

    PYTHONPATH=R:R/dreamin python dreamin/tests/test_policy_obs.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

_R = Path(__file__).resolve().parents[2]
for _p in (str(_R), str(_R / "dreamin")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch

from blindins.closed_loop_spiral import StraightPushController
from blindins.core import ACT_SCALE
from blindins.gru_policy import POLICY_OBS_DIM, W_DIM, XG_DIM, AsymGRUValue, BlindGRUPolicy

EVAL = _R / "dreamin" / "scripts" / "piper_eval.py"


def _raises(fn, exc=ValueError) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


def _xg(n: int) -> torch.Tensor:
    return torch.randn(n, 6) * torch.tensor([8.0, 2.0, 2.0, 0.3, 0.3, 0.3]) + torch.tensor([-20.0, 0, 0, 0, 0, 0])


W_SCALE = torch.tensor([1.5, 1.2, 4.0, 0.05, 0.06, 0.02])          # per-channel wrench scale (N, N m)


def _obs(n: int) -> torch.Tensor:
    return torch.cat([_xg(n), torch.randn(n, 6) * W_SCALE], dim=1)


def test_policy_forward_and_state():
    assert (XG_DIM, W_DIM, POLICY_OBS_DIM) == (6, 6, 12)
    torch.manual_seed(0)
    pi = BlindGRUPolicy(obs_dim=12, hidden_dim=192)
    assert pi.obs_dim == 12 and pi.in_proj[0].weight.shape == (128, 12)
    for d in (6, 7, 13):
        assert _raises(lambda: BlindGRUPolicy(obs_dim=d))
    B = 5
    X = _xg(64)
    pi.set_stats(X, W_SCALE)
    assert torch.allclose(pi.mu, X.mean(0)) and torch.allclose(pi.sd, X.std(0)) and torch.equal(pi.w_scale, W_SCALE)
    pi.set_stats(X, W_SCALE.tolist())                                  # list / numpy accepted
    assert torch.allclose(pi.w_scale, W_SCALE)
    assert _raises(lambda: pi.set_stats(torch.randn(64, 12), W_SCALE))  # stats are over x_g (6) only
    assert _raises(lambda: pi.set_stats(torch.randn(64, 23), W_SCALE))
    assert _raises(lambda: pi.set_stats(X[:15], W_SCALE))               # N >= 16
    bads = [4.0, torch.ones(5), torch.ones(7), torch.ones(1, 6)]
    for i, v in enumerate((0.0, -1.0, float("nan"), float("inf"))):
        w = W_SCALE.clone()
        w[i] = v
        bads.append(w)
    for bad in bads:
        assert _raises(lambda: pi.set_stats(X, bad)), bad
    assert torch.allclose(pi.w_scale, W_SCALE)                         # a rejected call leaves the buffers unchanged

    pi.reset(B)
    obs = _obs(B)
    a, h = pi.act(obs, noise=False)
    assert a.shape == (B, 6) and h.shape == (B, 192)
    assert bool((a.abs() <= torch.tensor(ACT_SCALE) + 1e-6).all())
    h1 = h.clone()
    a2, h2 = pi.act(obs, noise=False)
    assert not torch.allclose(h1, h2)              # the GRU state advances
    pi.reset(B)
    a3, h3 = pi.act(obs, noise=False)
    assert torch.allclose(a3, a) and torch.allclose(h3, h1)   # reset restarts from zero state
    pi.reset(B)
    pre, hs = pi.step_blind(obs)
    assert pre.shape == (B, 6) and torch.allclose(hs, h1) and torch.allclose(torch.tanh(pre) * pi.act_scale, a)
    an, _ = pi.act(obs, noise=True)
    assert an.shape == (B, 6)
    for d in (6, 7, 18, 23, 144):                   # x_g-only, [x_g, F_obs] and older observation designs are rejected
        assert _raises(lambda: pi.act(torch.randn(B, d), noise=False))
        assert _raises(lambda: pi.forward_seq(torch.randn(3, B, d)))

    # every wrench channel is an input: changing it changes the action
    pi.reset(B)
    pre0, _ = pi.step_blind(obs)
    for c in range(6):
        obs_f = obs.clone()
        obs_f[:, 6 + c] += 3.0 * W_SCALE[c]
        pi.reset(B)
        pre1, _ = pi.step_blind(obs_f)
        assert not torch.allclose(pre0, pre1), c

    # forward_seq == step-by-step act
    H = 7
    seq = torch.stack([_obs(B) for _ in range(H)])
    pi.reset(B)
    pres = []
    for t in range(H):
        pi.act(seq[t], noise=False)
        pres.append(pi.last_pre)
    assert torch.allclose(torch.stack(pres), pi.forward_seq(seq), atol=1e-5)
    assert pi.forward_seq(torch.empty(0, B, 12)).shape == (0, B, 6)


def test_policy_normalisation():
    torch.manual_seed(2)
    pi = BlindGRUPolicy(hidden_dim=32)
    X = _xg(100)
    pi.set_stats(X, W_SCALE)
    obs = _obs(4)
    xn = pi._norm(obs)
    assert xn.shape == (4, 12)
    assert torch.allclose(xn[:, :6], (obs[:, :6] - X.mean(0)) / X.std(0), atol=1e-6)
    assert torch.allclose(xn[:, 6:], obs[:, 6:] / W_SCALE, atol=1e-6)  # dims 6..11 = W_obs / w_scale per channel
    # (H, B, 12) sequences use the same per-channel normalisation
    seq = torch.stack([obs, obs])
    assert torch.allclose(pi._norm(seq)[1], xn)
    # scaling one channel of W_obs and of w_scale together leaves the policy output unchanged; the others matter
    pi.reset(4)
    p0, _ = pi.step_blind(obs)
    k = torch.tensor([1.0, 3.0, 0.5, 2.0, 10.0, 0.25])
    pi.w_scale.mul_(k)
    pi.reset(4)
    p1, _ = pi.step_blind(torch.cat([obs[:, :6], obs[:, 6:] * k], dim=1))
    assert torch.allclose(p0, p1, atol=1e-5)
    pi.reset(4)
    p2, _ = pi.step_blind(obs)                                         # same raw W, different scale -> differs
    assert not torch.allclose(p0, p2, atol=1e-4)


def test_policy_state_dict_round_trip():
    torch.manual_seed(3)
    pi = BlindGRUPolicy(hidden_dim=48)
    pi.set_stats(_xg(64), W_SCALE)
    sd = pi.state_dict()
    assert "w_scale" in sd and sd["w_scale"].shape == (6,) and torch.equal(sd["w_scale"], W_SCALE)
    assert "f_scale" not in sd
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "pi.pt"
        torch.save({"policy": sd}, p)
        sd2 = torch.load(p, map_location="cpu", weights_only=True)["policy"]
    pj = BlindGRUPolicy(obs_dim=12, hidden_dim=48)
    pj.load_state_dict(sd2, strict=True)
    assert torch.equal(pj.w_scale, W_SCALE)
    assert torch.equal(pj.mu, pi.mu) and torch.equal(pj.sd, pi.sd)
    seq = torch.stack([_obs(3) for _ in range(5)])
    assert torch.allclose(pi.forward_seq(seq), pj.forward_seq(seq))
    sd_old = {k: v for k, v in sd.items() if k != "w_scale"}             # checkpoint without w_scale
    assert _raises(lambda: BlindGRUPolicy(hidden_dim=48).load_state_dict(sd_old, strict=True), RuntimeError)
    sd_f = {**sd_old, "f_scale": torch.tensor(3.7)}                      # Section 12 (|F|) checkpoint
    assert _raises(lambda: BlindGRUPolicy(hidden_dim=48).load_state_dict(sd_f, strict=True), RuntimeError)


def test_critic_obs_6d():
    torch.manual_seed(1)
    cr = AsymGRUValue(priv_dim=25, gru_dim=32, hidden=32)
    cr.set_stats(torch.randn(40, 6), torch.randn(40, 25))
    H, B = 6, 3
    xs, ps = torch.randn(H, B, 6), torch.randn(H, B, 25)
    h, vs = None, []
    for t in range(H):
        v, h = cr.step_value(xs[t], ps[t], h)
        vs.append(v)
    assert torch.allclose(torch.stack(vs), cr.forward_seq(xs, ps), atol=1e-5)
    assert _raises(lambda: cr.step_value(torch.randn(B, 23), ps[0], None))


def test_straight_push():
    sp = StraightPushController()
    sp.reset(2)
    obs = torch.tensor([[-30.0, 1.0, -0.2, 0.1, -0.01, 0.0, 0.1, -0.2, 0.3, 0.0, 0.01, 0.0],
                        [-5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 1.0, -9.0, 0.3, -0.2, 0.05]])
    a, h = sp.act(obs)
    assert h is None and a.shape == (2, 6)
    assert torch.allclose(a[:, 0], torch.full((2,), float(ACT_SCALE[0])))
    assert a[0, 1] < 0 and a[0, 2] > 0 and a[0, 3] < 0 and a[0, 4] > 0
    assert bool((a[1, 1:] == 0).all())
    obs_f = obs.clone()
    obs_f[:, 6:] = torch.randn(2, 6) * 10.0                            # W_obs is ignored by the scripted baseline
    assert torch.equal(sp.act(obs_f)[0], a)
    assert _raises(lambda: sp.act(torch.randn(2, 6)))
    assert _raises(lambda: sp.act(torch.randn(2, 7)))
    assert _raises(lambda: sp.act(torch.randn(2, 144)))


def _save_ckpt(path: Path, policy: BlindGRUPolicy) -> None:
    torch.save({"protocol": "dreamin_piper_v1", "policy_type": "gru", "gru_hidden": policy.hidden_dim,
                "policy": policy.state_dict()}, path)


def _ckpt_guard(tmp: Path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("piper_eval", EVAL)
    pe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pe)
    torch.manual_seed(4)
    pol = BlindGRUPolicy(obs_dim=12, hidden_dim=192)
    pol.set_stats(_xg(64), W_SCALE)
    good = tmp / "good.pt"
    _save_ckpt(good, pol)
    name, ctrl = pe.load_controller(f"g={good}", tmp)
    assert name == "g" and isinstance(ctrl, BlindGRUPolicy) and torch.equal(ctrl.w_scale, W_SCALE)
    assert ctrl.in_proj[0].weight.shape[1] == 12
    for d in (6, 7, 23):                                               # x_g-only (9.7), [x_g, F_obs] (12), o23
        old = tmp / f"old{d}.pt"
        sd = BlindGRUPolicy().state_dict()
        sd["in_proj.0.weight"] = torch.zeros(128, d)
        torch.save({"protocol": "dreamin_piper_v1", "policy_type": "gru", "policy": sd}, old)
        assert _raises(lambda: pe.load_controller(f"o={old}", tmp))
    for tag, ws in (("missing", None), ("scalar", torch.tensor(3.0)), ("zero", torch.zeros(6)),
                    ("neg", -W_SCALE), ("nan", torch.full((6,), float("nan"))), ("short", torch.ones(5))):
        bad = tmp / f"wscale_{tag}.pt"
        sd = BlindGRUPolicy().state_dict()
        if ws is None:
            del sd["w_scale"]
        else:
            sd["w_scale"] = ws
        torch.save({"protocol": "dreamin_piper_v1", "policy_type": "gru", "policy": sd}, bad)
        assert _raises(lambda: pe.load_controller(f"n={bad}", tmp)), tag
    return good


def _eval_end_to_end(tmp: Path, ckpt: Path):
    out = tmp / "eval.json"
    cmd = [sys.executable, str(EVAL), "--suites", "dev", "--limit", "2", "--workers", "2",
           "--ctrl", f"rnd={ckpt}", "--ctrl", "sp=straight_push", "--out", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=540)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    d = json.loads(out.read_text())
    s = d["suites"]["dev"]
    assert d["obs"] == "x_g+w_obs"
    assert d["complete"] and s["error_summary"]["total"] == 2 and s["error_summary"]["n_exceptions"] == 0
    for c in ("rnd", "sp"):
        cs = s["controllers"][c]
        for k in ("micro", "force_fail_rate", "force_fail_ax_rate", "force_fail_lat_rate", "torque_fail_rate",
                  "max_torque_nm",
                  "mean_f_mag_per_contact_step", "sliding_mm_per_episode", "micro_ci95_cluster", "by_eps_lat_bin"):
            assert k in cs, (c, k)
        for ep in s["episodes"]:
            roll = ep["roll"][c]
            assert roll["strict"] == roll["success"] and 1 <= roll["steps"] <= 240
            assert roll["fail_force"] >= (roll["fail_force_ax"] or roll["fail_force_lat"] or roll["fail_torque"])
            assert roll["fail_force"] <= (roll["fail_force_ax"] or roll["fail_force_lat"] or roll["fail_torque"])
            assert roll["max_torque_nm"] >= 0.0
            assert roll["sliding_mm"] >= 0.0 and roll["contact_f"]["n"] <= roll["steps"]
    print(r.stdout[-1500:])


def test_ckpt_guard_and_eval_end_to_end(tmp_path):
    _eval_end_to_end(tmp_path, _ckpt_guard(tmp_path))


if __name__ == "__main__":
    test_policy_forward_and_state()
    test_policy_normalisation()
    test_policy_state_dict_round_trip()
    test_critic_obs_6d()
    test_straight_push()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        ck = _ckpt_guard(tmp)
        _eval_end_to_end(tmp, ck)
    print("test_policy_obs: all passed")
