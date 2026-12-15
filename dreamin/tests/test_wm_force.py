"""WM force output |F| (Handoff 9.3, 10.3: noise-free contact force magnitude, npz key `f_mag_next`).
Plain asserts; run as a script or with pytest:

    PYTHONPATH=R:R/dreamin python dreamin/tests/test_wm_force.py

Synthetic trajectories with dx = 0.5 * (cmd - x) and the force target f = 3 * max(0, x_ax + 16) N.
1. `extract_1step_transitions` returns f = f_mag_next[t] on the same rows as dx.
2. Small Cont and Cat ensembles learn the force (RMSE well below the target std) and dx at the same time.
3. TransitionBank carries f through push / sample / state_dict_cpu round trip.
4. Bundle round trip keeps the force scale and output; a bundle without force scale is rejected.
5. step(..., return_force=True): shape (B,), last element, same member choice as dx (Cont TS1 member / mean;
   Cat member mean = predict_force).
6. Gate-0 diagnostics (cat_wm.run_gate0_diagnostics) still run on the force-aware models with a [x_g, F_obs] policy;
   the policy gets F_obs = |F_hat e_ax + n| from the WM force (HANDOFF 12).
"""
from __future__ import annotations

import sys
from pathlib import Path

_R = Path(__file__).resolve().parents[2]
for _p in (str(_R), str(_R / "dreamin")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

from blindins.cat_wm import CatARWorldModelEnsemble, TransitionBank, build_symlog_bins, extract_1step_transitions
from blindins.cont_wm import ContMSEWorldModelEnsemble

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PIN = 15.0


def _force(x_ax: np.ndarray) -> np.ndarray:
    return 3.0 * np.maximum(0.0, x_ax + 16.0)


def _make_data(n_traj: int = 300, T: int = 24, seed: int = 0):
    """Flat offline-npz-like rows; x[t+1] = x[t] + 0.5 * (xc[t] - x[t]); f_mag_next[t] = 3 max(0, x_ax[t] + 16)."""
    rng = np.random.default_rng(seed)
    lead_sd = np.array([0.8, 0.5, 0.5, 0.05, 0.05, 0.05])
    xs, xcs, dxs = [], [], []
    for _ in range(n_traj):
        x = np.zeros((T, 6))
        xc = np.zeros((T, 6))
        x[0, 0] = rng.uniform(-21.0, -13.0)
        x[0, 1:3] = rng.uniform(-3.0, 3.0, 2)
        dx = np.zeros((T, 6))
        for t in range(T):
            xc[t] = x[t] + rng.normal(0.0, 1.0, 6) * lead_sd
            xc[t, 0] = x[t, 0] + rng.uniform(-0.8, 1.0)
            dx[t] = 0.5 * (xc[t] - x[t])  # stored for every row, also the last one (no x[T])
            if t + 1 < T:
                x[t + 1] = x[t] + dx[t]
        xs.append(x)
        xcs.append(xc)
        dxs.append(dx)
    x = np.concatenate(xs).astype(np.float32)
    xc = np.concatenate(xcs).astype(np.float32)
    traj = np.repeat(np.arange(n_traj), T)
    t_arr = np.tile(np.arange(T), n_traj)
    return {
        "x": x, "xc": xc, "dx": np.concatenate(dxs).astype(np.float32), "traj": traj, "t": t_arr,
        "pin_mm": np.full(len(x), PIN, np.float32),
        "f_mag_next": _force(x[:, 0]).astype(np.float32),
    }


def _extract(z):
    cond = np.zeros((len(z["x"]), 0), np.float32)
    mask = np.ones(len(z["x"]), bool)
    return extract_1step_transitions(z["x"], z["xc"], z["dx"], z["pin_mm"], cond, z["traj"], z["t"], mask, z["f_mag_next"])


def _tensors(tr):
    return [torch.as_tensor(a, device=DEV) for a in tr]


def _build(kind: str, tr, seed: int = 0):
    hx, hxc, cmd, cond, pin, dx, f = tr
    kw = dict(A_lin=np.zeros((6, 6)), B_lin=np.zeros((6, 6)), n_members=3, width=96, depth=2, head_hidden=64, seed=seed)
    if kind == "cont":
        wm = ContMSEWorldModelEnsemble(dx_sd=dx.std(axis=0) + 1e-3, **kw)
    else:
        bins, s, a = build_symlog_bins(dx, n_bins=51, pos_floor=1.0, rot_floor=0.08)
        wm = CatARWorldModelEnsemble(bins=bins, symlog_s=s, symlog_alpha=a, **kw)
    wm = wm.to(DEV)
    t = _tensors(tr)
    wm.set_input_stats(t[0], t[1], t[2], t[3], t[4])
    wm.set_force_stats(float(f.std()))
    return wm


def _train(wm, bank: TransitionBank, steps: int = 1500, batch: int = 256):
    opt = torch.optim.Adam(wm.parameters(), lr=1e-3)
    wm.train()
    for _ in range(steps):
        mb = [bank.sample(batch) for _m in range(wm.n_members)]
        loss, info = wm.loss_member_batches(mb, noise_pos=0.0, noise_rot=0.0, z_loss_coef=0.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    wm.eval()
    return info


def _bank(tr) -> TransitionBank:
    bank = TransitionBank(cap=len(tr[0]) + 10, cond_dim=0, device=DEV)
    bank.push_np(*tr, round_id=0)
    return bank


# ----------------------------------------------------------------------------------------------- tests
def test_extract_returns_force_rows():
    z = _make_data(n_traj=20, T=10)
    tr = _extract(z)
    assert len(tr) == 7
    hx, _hxc, _cmd, _cond, _pin, dx, f = tr
    assert f.shape == (len(hx),) and f.dtype == np.float32
    np.testing.assert_allclose(f, _force(hx[:, -1, 0]), atol=1e-5)
    np.testing.assert_allclose(dx, 0.5 * (_cmd - hx[:, -1]), atol=1e-5)
    # every row t >= 3 is a transition, including the last row of each trajectory
    assert len(hx) == 20 * (10 - 3)
    # empty extraction keeps the 7-tuple
    short = {k: v[:3] for k, v in z.items()}  # 3 rows < history of 4
    assert len(_extract(short)) == 7 and _extract(short)[6].shape == (0,)


def test_bank_round_trip():
    tr = _extract(_make_data(n_traj=30, T=10, seed=1))
    bank = _bank(tr)
    hx, *_rest, f = bank.sample(512)
    assert f.shape == (512,)
    torch.testing.assert_close(f, torch.as_tensor(_force(hx[:, -1, 0].cpu().numpy()), device=DEV), atol=1e-4, rtol=0)
    sd = bank.state_dict_cpu()
    assert "f" in sd and sd["f"].shape == (bank.size,)
    bank2 = TransitionBank(cap=bank.cap, cond_dim=0, device=DEV)
    bank2.load_state_dict_cpu(sd)
    assert bank2.size == bank.size and bank2.ptr == bank.ptr
    torch.testing.assert_close(bank2.f[: bank.size], bank.f[: bank.size])
    torch.testing.assert_close(bank2.dx[: bank.size], bank.dx[: bank.size])
    bad = dict(sd)
    bad["f"] = sd["f"][:-1]
    try:
        bank2.load_state_dict_cpu(bad)
        raise AssertionError("bad f shape accepted")
    except ValueError:
        pass
    # ring overflow keeps hx/f aligned
    small = TransitionBank(cap=50, cond_dim=0, device=DEV)
    small.push_np(*tr, round_id=0)
    torch.testing.assert_close(small.f, torch.as_tensor(_force(small.hx[:, -1, 0].cpu().numpy()), device=DEV), atol=1e-4, rtol=0)


def _check_learning(kind: str):
    torch.manual_seed(0)
    tr = _extract(_make_data(seed=2))
    va = _tensors(_extract(_make_data(n_traj=60, seed=3)))
    wm = _build(kind, tr)
    try:
        wm.loss_member_batches([_bank(tr).sample(8)] * 2)
        raise AssertionError("wrong member count accepted")
    except ValueError:
        pass
    info = _train(wm, _bank(tr))
    assert "f_mse" in info
    hx, hxc, cmd, cond, pin, dx, f = va
    f_sd = float(f.std())
    f_pred = wm.predict_force(hx, hxc, cmd, cond, pin)
    rmse_f = float((f_pred - f).pow(2).mean().sqrt())
    x_next, _r = wm.step(hx, hxc, cmd, cond, pin, min_p=1.0)
    dx_pred = x_next - hx[:, -1]
    rmse_dx = (dx_pred - dx)[:, :3].pow(2).mean(dim=0).sqrt()
    sd_dx = dx[:, :3].std(dim=0)
    print(f"[{kind}] f_mse(train)={info['f_mse']:.4f}  force RMSE={rmse_f:.3f} N (target std {f_sd:.3f} N)  "
          f"dx RMSE/std={[round(float(v), 3) for v in rmse_dx / sd_dx]}")
    assert rmse_f < 0.15 * f_sd, (rmse_f, f_sd)
    assert bool((rmse_dx < 0.25 * sd_dx).all()), (rmse_dx, sd_dx)
    return wm, va


def _check_step_and_bundle(kind: str, wm, va):
    hx, hxc, cmd, cond, pin, _dx, _f = va
    B = 64
    hx, hxc, cmd, cond, pin = hx[:B], hxc[:B], cmd[:B], cond[:B], pin[:B]
    f_mean = wm.predict_force(hx, hxc, cmd, cond, pin)
    assert f_mean.shape == (B,)
    out = wm.step(hx, hxc, cmd, cond, pin, min_p=1.0, return_mi=True, return_force=True)
    assert len(out) == 4 and out[3].shape == (B,) and out[2].shape == (B,)
    torch.testing.assert_close(out[3], f_mean, atol=1e-4, rtol=1e-5)
    assert len(wm.step(hx, hxc, cmd, cond, pin, min_p=1.0)) == 2
    out0 = wm.step(hx[:0], hxc[:0], cmd[:0], cond[:0], pin[:0], return_mi=True, return_force=True)
    assert len(out0) == 4 and out0[3].shape == (0,)

    torch.manual_seed(5)
    x_next, _r, f_next = wm.step(hx, hxc, cmd, cond, pin, min_p=0.15, return_force=True)
    if kind == "cont":
        # TS1: dx and force come from the same member
        feat = wm._norm_feat(hx, hxc, cmd, cond, pin)
        with torch.no_grad():
            per = torch.stack([m.forward_norm(feat) for m in wm.members], dim=0)  # (E, B, 7)
        dx_m = per[..., :6] * wm.dx_sd
        f_m = per[..., 6] * wm.f_scale
        m_dx = (dx_m - (x_next - hx[:, -1])[None]).abs().amax(dim=-1).argmin(dim=0)
        ar = torch.arange(B, device=DEV)
        assert float((dx_m[m_dx, ar] - (x_next - hx[:, -1])).abs().max()) < 1e-4
        torch.testing.assert_close(f_next, f_m[m_dx, ar], atol=1e-4, rtol=1e-5)
        assert int(m_dx.unique().numel()) > 1, "TS1 should pick different members"
    else:
        torch.testing.assert_close(f_next, f_mean, atol=1e-4, rtol=1e-5)

    bundle = wm.state_dict_bundle()
    assert float(bundle["state_dict"]["f_scale"]) > 0.0
    cls = type(wm)
    wm2 = cls.from_bundle(bundle, device=DEV)
    torch.testing.assert_close(wm2.predict_force(hx, hxc, cmd, cond, pin), f_mean)
    bad = {**bundle, "state_dict": {**bundle["state_dict"], "f_scale": torch.zeros(())}}
    try:
        cls.from_bundle(bad, device=DEV)
        raise AssertionError("bundle without force scale accepted")
    except ValueError:
        pass
    bad2 = {**bundle, "state_dict": {k: v for k, v in bundle["state_dict"].items() if k != "f_scale"}}
    try:
        cls.from_bundle(bad2, device=DEV)
        raise AssertionError("bundle missing f_scale accepted")
    except ValueError:
        pass


def _check_gate0(wm, kind: str):
    """The Gate-0 diagnostics still run with the 7-tuple extraction and a [x_g, F_obs] policy (HANDOFF 12)."""
    import torch.nn as nn

    from blindins.cat_wm import run_gate0_diagnostics
    from blindins.core import ACT_SCALE
    from blindins.gru_policy import POLICY_OBS_DIM, BlindGRUPolicy

    class _Rec(nn.Module):
        """Records the observations; pushes axially."""

        def __init__(self):
            super().__init__()
            self.act_scale = torch.tensor(ACT_SCALE)
            self.obs = []

        def act(self, obs, noise=True):
            self.obs.append(obs.clone())
            a = torch.zeros((obs.shape[0], 6), device=obs.device)
            a[:, 0] = 0.9
            return a, None

    z = _make_data(n_traj=80, T=40, seed=7)
    z["traj"] = z["traj"].astype(np.int64)
    z["grasp"] = (z["traj"] % 4).astype(np.int64)
    is_test = z["grasp"] == 3
    val_mask = (~is_test) & (z["traj"] % 8 == 1)
    cond = np.zeros((len(z["x"]), 0), np.float32)
    B = 8
    i0 = np.flatnonzero((~is_test) & (z["t"] == 0))[:B]
    hx0 = torch.as_tensor(z["x"][i0], device=DEV)[:, None].expand(B, 9, 6).clone()
    eval_start = {
        "hist_x": hx0, "hist_xc": hx0.clone(), "eps": torch.zeros((B, 6), device=DEV),
        "pin": torch.full((B,), PIN, device=DEV), "cond": torch.zeros((B, 0), device=DEV),
        "grasp": torch.as_tensor(z["grasp"][i0], device=DEV),
    }
    actor = BlindGRUPolicy(obs_dim=POLICY_OBS_DIM, hidden_dim=192).to(DEV)
    actor.set_stats(torch.randn(64, 6, device=DEV), f_scale=float(wm.f_scale))
    rec = _Rec()
    rep = run_gate0_diagnostics(wm, z, is_test, cond, val_mask, eval_start, {"actor": actor, "rec": rec},
                                DEV, roll_horizon=6)
    assert rep["open_loop"] and "actor" in rep["policies"] and "n_drop" in rep["val_dropin_canary"], (kind, rep.keys())
    obs = torch.stack(rec.obs)  # (6, B, 7)
    assert obs.shape == (6, B, POLICY_OBS_DIM) and bool(torch.isfinite(obs).all()) and bool((obs[..., 6] > 0).all())
    assert torch.allclose(obs[0, :, :6], hx0[:, -1])  # x_g = x + eps (eps = 0)
    assert float(obs[0, :, 6].max()) < 6 * 0.4  # F_obs_0: free-air reading |n|


def test_unset_force_scale_rejected():
    tr = _extract(_make_data(n_traj=30, T=10, seed=4))
    for kind in ("cont", "cat"):
        wm = _build(kind, tr)
        wm.f_scale.zero_()
        try:
            wm.loss_member_batches([_bank(tr).sample(8)] * wm.n_members)
            raise AssertionError("loss without force scale accepted")
        except RuntimeError:
            pass
        try:
            wm.set_force_stats(0.0)
            raise AssertionError("zero force std accepted")
        except ValueError:
            pass


def test_cont_force():
    wm, va = _check_learning("cont")
    _check_step_and_bundle("cont", wm, va)
    _check_gate0(wm, "cont")


def test_cat_force():
    wm, va = _check_learning("cat")
    _check_step_and_bundle("cat", wm, va)
    _check_gate0(wm, "cat")


if __name__ == "__main__":
    for fn in (test_extract_returns_force_rows, test_bank_round_trip, test_unset_force_scale_rejected,
               test_cont_force, test_cat_force):
        fn()
        print(f"ok {fn.__name__}")
    print("ALL OK")
