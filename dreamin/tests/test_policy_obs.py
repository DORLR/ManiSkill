"""Policy observation [x_g, F_obs] (HANDOFF 12): 7-D GRU policy (F_obs normalised by f_scale, f_scale in the
state_dict), 6-D critic, straight push on obs[:, :6], eval checkpoint guard (rejects 6-D / 23-D inputs and missing
f_scale), and an end-to-end `piper_eval.py --limit 2` run on dev with a 7-D GRU checkpoint and straight_push.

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
from blindins.gru_policy import POLICY_OBS_DIM, XG_DIM, AsymGRUValue, BlindGRUPolicy

EVAL = _R / "dreamin" / "scripts" / "piper_eval.py"


def _raises(fn, exc=ValueError) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


def _xg(n: int) -> torch.Tensor:
    return torch.randn(n, 6) * torch.tensor([8.0, 2.0, 2.0, 0.3, 0.3, 0.3]) + torch.tensor([-20.0, 0, 0, 0, 0, 0])


def _obs(n: int) -> torch.Tensor:
    return torch.cat([_xg(n), 6.0 * torch.rand(n, 1)], dim=1)


def test_policy_forward_and_state():
    assert (XG_DIM, POLICY_OBS_DIM) == (6, 7)
    torch.manual_seed(0)
    pi = BlindGRUPolicy(obs_dim=7, hidden_dim=192)
    assert pi.obs_dim == 7 and pi.in_proj[0].weight.shape == (128, 7)
    assert _raises(lambda: BlindGRUPolicy(obs_dim=6))
    B = 5
    X = _xg(64)
    pi.set_stats(X, 4.0)
    assert torch.allclose(pi.mu, X.mean(0)) and torch.allclose(pi.sd, X.std(0)) and float(pi.f_scale) == 4.0
    assert _raises(lambda: pi.set_stats(torch.randn(64, 7), 4.0))      # stats are over x_g (6) only
    assert _raises(lambda: pi.set_stats(torch.randn(64, 23), 4.0))
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        assert _raises(lambda: pi.set_stats(X, bad))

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
    for d in (6, 18, 23, 144):                      # x_g-only and older observation designs are rejected
        assert _raises(lambda: pi.act(torch.randn(B, d), noise=False))
        assert _raises(lambda: pi.forward_seq(torch.randn(3, B, d)))

    # F_obs is an input: changing it changes the action
    pi.reset(B)
    pre0, _ = pi.step_blind(obs)
    obs_f = obs.clone()
    obs_f[:, 6] += 5.0
    pi.reset(B)
    pre1, _ = pi.step_blind(obs_f)
    assert not torch.allclose(pre0, pre1)

    # forward_seq == step-by-step act
    H = 7
    seq = torch.stack([_obs(B) for _ in range(H)])
    pi.reset(B)
    pres = []
    for t in range(H):
        pi.act(seq[t], noise=False)
        pres.append(pi.last_pre)
    assert torch.allclose(torch.stack(pres), pi.forward_seq(seq), atol=1e-5)
    assert pi.forward_seq(torch.empty(0, B, 7)).shape == (0, B, 6)


def test_policy_normalisation():
    torch.manual_seed(2)
    pi = BlindGRUPolicy(hidden_dim=32)
    X = _xg(100)
    pi.set_stats(X, 2.5)
    obs = _obs(4)
    xn = pi._norm(obs)
    assert xn.shape == (4, 7)
    assert torch.allclose(xn[:, :6], (obs[:, :6] - X.mean(0)) / X.std(0), atol=1e-6)
    assert torch.allclose(xn[:, 6], obs[:, 6] / 2.5, atol=1e-7)      # dim 6 = F_obs / f_scale (no centring)
    # scaling F_obs and f_scale together leaves the policy output unchanged
    pi.reset(4)
    p0, _ = pi.step_blind(obs)
    pi.f_scale.fill_(5.0)
    obs2 = obs.clone()
    obs2[:, 6] *= 2.0
    pi.reset(4)
    p1, _ = pi.step_blind(obs2)
    assert torch.allclose(p0, p1, atol=1e-6)


def test_policy_state_dict_round_trip():
    torch.manual_seed(3)
    pi = BlindGRUPolicy(hidden_dim=48)
    pi.set_stats(_xg(64), 3.7)
    sd = pi.state_dict()
    assert "f_scale" in sd and sd["f_scale"].shape == () and abs(float(sd["f_scale"]) - 3.7) < 1e-6
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "pi.pt"
        torch.save({"policy": sd}, p)
        sd2 = torch.load(p, map_location="cpu", weights_only=True)["policy"]
    pj = BlindGRUPolicy(obs_dim=7, hidden_dim=48)
    pj.load_state_dict(sd2, strict=True)
    assert abs(float(pj.f_scale) - 3.7) < 1e-6
    assert torch.equal(pj.mu, pi.mu) and torch.equal(pj.sd, pi.sd)
    seq = torch.stack([_obs(3) for _ in range(5)])
    assert torch.allclose(pi.forward_seq(seq), pj.forward_seq(seq))
    sd_old = {k: v for k, v in sd.items() if k != "f_scale"}             # checkpoint without f_scale
    assert _raises(lambda: BlindGRUPolicy(hidden_dim=48).load_state_dict(sd_old, strict=True), RuntimeError)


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
    obs = torch.tensor([[-30.0, 1.0, -0.2, 0.1, -0.01, 0.0, 0.2], [-5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.0]])
    a, h = sp.act(obs)
    assert h is None and a.shape == (2, 6)
    assert torch.allclose(a[:, 0], torch.full((2,), float(ACT_SCALE[0])))
    assert a[0, 1] < 0 and a[0, 2] > 0 and a[0, 3] < 0 and a[0, 4] > 0
    assert bool((a[1, 1:] == 0).all())
    obs_f = obs.clone()
    obs_f[:, 6] = torch.tensor([12.0, 0.0])                            # F_obs is ignored by the scripted baseline
    assert torch.equal(sp.act(obs_f)[0], a)
    assert _raises(lambda: sp.act(torch.randn(2, 6)))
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
    pol = BlindGRUPolicy(obs_dim=7, hidden_dim=192)
    pol.set_stats(_xg(64), 3.0)
    good = tmp / "good.pt"
    _save_ckpt(good, pol)
    name, ctrl = pe.load_controller(f"g={good}", tmp)
    assert name == "g" and isinstance(ctrl, BlindGRUPolicy) and float(ctrl.f_scale) == 3.0
    assert ctrl.in_proj[0].weight.shape[1] == 7
    for d in (6, 23):                                                  # x_g-only (9.7) and o23 policies
        old = tmp / f"old{d}.pt"
        sd = BlindGRUPolicy().state_dict()
        sd["in_proj.0.weight"] = torch.zeros(128, d)
        torch.save({"protocol": "dreamin_piper_v1", "policy_type": "gru", "policy": sd}, old)
        assert _raises(lambda: pe.load_controller(f"o={old}", tmp))
    nof = tmp / "no_fscale.pt"
    sd = BlindGRUPolicy().state_dict()
    del sd["f_scale"]
    torch.save({"protocol": "dreamin_piper_v1", "policy_type": "gru", "policy": sd}, nof)
    assert _raises(lambda: pe.load_controller(f"n={nof}", tmp))
    return good


def _eval_end_to_end(tmp: Path, ckpt: Path):
    out = tmp / "eval.json"
    cmd = [sys.executable, str(EVAL), "--suites", "dev", "--limit", "2", "--workers", "2",
           "--ctrl", f"rnd={ckpt}", "--ctrl", "sp=straight_push", "--out", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=540)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    d = json.loads(out.read_text())
    s = d["suites"]["dev"]
    assert d["obs"] == "x_g+f_obs"
    assert d["complete"] and s["error_summary"]["total"] == 2 and s["error_summary"]["n_exceptions"] == 0
    for c in ("rnd", "sp"):
        cs = s["controllers"][c]
        for k in ("micro", "force_fail_rate", "force_fail_ax_rate", "force_fail_lat_rate",
                  "mean_f_mag_per_contact_step", "sliding_mm_per_episode", "micro_ci95_cluster", "by_eps_lat_bin"):
            assert k in cs, (c, k)
        for ep in s["episodes"]:
            roll = ep["roll"][c]
            assert roll["strict"] == roll["success"] and 1 <= roll["steps"] <= 240
            assert roll["fail_force"] >= (roll["fail_force_ax"] or roll["fail_force_lat"])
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
