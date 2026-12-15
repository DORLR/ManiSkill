"""Policy observation x_g (HANDOFF 9.7): GRU policy / critic shapes, straight push, eval checkpoint guard, and an
end-to-end `piper_eval.py --limit 2` run on dev with a random-init GRU checkpoint and straight_push.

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
from blindins.core import ACT_SCALE, OBS_DIM
from blindins.gru_policy import AsymGRUValue, BlindGRUPolicy

EVAL = _R / "dreamin" / "scripts" / "piper_eval.py"


def _raises(fn, exc=ValueError) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


def test_policy_forward_and_state():
    assert OBS_DIM == 6
    torch.manual_seed(0)
    pi = BlindGRUPolicy(hidden_dim=192)
    B = 5
    X = torch.randn(64, 6) * torch.tensor([8.0, 2.0, 2.0, 0.3, 0.3, 0.3]) + torch.tensor([-20.0, 0, 0, 0, 0, 0])
    pi.set_stats(X)
    assert torch.allclose(pi.mu, X.mean(0)) and torch.allclose(pi.sd, X.std(0))
    assert _raises(lambda: pi.set_stats(torch.randn(64, 23)))

    pi.reset(B)
    xg = torch.randn(B, 6)
    a, h = pi.act(xg, noise=False)
    assert a.shape == (B, 6) and h.shape == (B, 192)
    assert bool((a.abs() <= torch.tensor(ACT_SCALE) + 1e-6).all())
    h1 = h.clone()
    a2, h2 = pi.act(xg, noise=False)
    assert not torch.allclose(h1, h2)              # the GRU state advances
    pi.reset(B)
    a3, h3 = pi.act(xg, noise=False)
    assert torch.allclose(a3, a) and torch.allclose(h3, h1)   # reset restarts from zero state
    pi.reset(B)
    pre, hs = pi.step_blind(xg)
    assert pre.shape == (B, 6) and torch.allclose(hs, h1) and torch.allclose(torch.tanh(pre) * pi.act_scale, a)
    an, _ = pi.act(xg, noise=True)
    assert an.shape == (B, 6)
    assert _raises(lambda: pi.act(torch.randn(B, 18), noise=False))
    assert _raises(lambda: pi.act(torch.randn(B, 144), noise=False))

    # forward_seq == step-by-step act
    H = 7
    seq = torch.randn(H, B, 6)
    pi.reset(B)
    pres = []
    for t in range(H):
        pi.act(seq[t], noise=False)
        pres.append(pi.last_pre)
    assert torch.allclose(torch.stack(pres), pi.forward_seq(seq), atol=1e-5)
    assert pi.forward_seq(torch.empty(0, B, 6)).shape == (0, B, 6)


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
    xg = torch.tensor([[-30.0, 1.0, -0.2, 0.1, -0.01, 0.0], [-5.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    a, h = sp.act(xg)
    assert h is None and a.shape == (2, 6)
    assert torch.allclose(a[:, 0], torch.full((2,), float(ACT_SCALE[0])))
    assert a[0, 1] < 0 and a[0, 2] > 0 and a[0, 3] < 0 and a[0, 4] > 0
    assert bool((a[1, 1:] == 0).all())
    assert _raises(lambda: sp.act(torch.randn(2, 144)))


def _save_ckpt(path: Path, policy: BlindGRUPolicy) -> None:
    torch.save({"protocol": "dreamin_piper_v1", "policy_type": "gru", "gru_hidden": policy.hidden_dim,
                "policy": policy.state_dict()}, path)


def _ckpt_guard(tmp: Path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("piper_eval", EVAL)
    pe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pe)
    good = tmp / "good.pt"
    _save_ckpt(good, BlindGRUPolicy())
    name, ctrl = pe.load_controller(f"g={good}", tmp)
    assert name == "g" and isinstance(ctrl, BlindGRUPolicy)
    old = tmp / "old.pt"
    sd = BlindGRUPolicy().state_dict()
    sd["in_proj.0.weight"] = torch.zeros(128, 23)       # old o23 policy
    torch.save({"protocol": "dreamin_piper_v1", "policy_type": "gru", "policy": sd}, old)
    assert _raises(lambda: pe.load_controller(f"o={old}", tmp))
    return good


def _eval_end_to_end(tmp: Path, ckpt: Path):
    out = tmp / "eval.json"
    cmd = [sys.executable, str(EVAL), "--suites", "dev", "--limit", "2", "--workers", "2",
           "--ctrl", f"rnd={ckpt}", "--ctrl", "sp=straight_push", "--out", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=540)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    d = json.loads(out.read_text())
    s = d["suites"]["dev"]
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
    test_critic_obs_6d()
    test_straight_push()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        ck = _ckpt_guard(tmp)
        _eval_end_to_end(tmp, ck)
    print("test_policy_obs: all passed")
