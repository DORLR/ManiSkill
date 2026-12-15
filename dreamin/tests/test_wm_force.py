"""WM wrench output (HANDOFF 12.1: noise-free 6-axis Bota wrench W at the end of the step, npz key `w_true_next`;
per-channel scales w_scale / w_obs_scale in the bundle, DECISIONS 25). Plain asserts; run as a script or with pytest:

    PYTHONPATH=R:R/dreamin python dreamin/tests/test_wm_force.py

Synthetic trajectories with dx = 0.5 * (cmd - x) and the wrench target W = c * (0.2 y, 0.2 z, -1, 0.01 z, -0.01 y, 0),
c = 3 * max(0, x_ax + 16) N (Mz identically 0: its scale comes from the noise floor).
1. `extract_1step_transitions` returns f = w_true_next[t] (N, 6) on the same rows as dx.
2. `wrench_scales`: w_scale = max(std W_true, floor), w_obs_scale = std W_obs.
3. Small Cont and Cat ensembles learn the wrench (per-channel RMSE well below the scale) and dx at the same time.
4. TransitionBank carries f (N, 6) through push / sample / state_dict_cpu round trip.
5. Bundle round trip keeps both scales and the output; a bundle without / with an invalid scale is rejected.
6. step(..., return_force=True): shape (B, 6), last element, same member choice as dx (Cont TS1 member / mean;
   Cat member mean = predict_force).
8. WM extra input (Qingxin 12-15): cond = W_obs_t (6), the noisy reading at the start of the step (npz key `w_obs`);
   WMs are built with extra_dim = WM_EXTRA_DIM = 6 and banks with cond_dim = 6. HANDOFF 14.1: no peak output, the
   WM force target is W (6) only (`wm_force_target`).
7. Gate-0 diagnostics (cat_wm.run_gate0_diagnostics) run with a 12-D [x_g, W_obs] policy; W_obs = W_hat + b_ep + n.
"""
from __future__ import annotations

import sys
from pathlib import Path

_R = Path(__file__).resolve().parents[2]
for _p in (str(_R), str(_R / "dreamin")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pytest
import torch

from blindins.cat_wm import CatARWorldModelEnsemble, TransitionBank, build_symlog_bins, extract_1step_transitions
from blindins.cont_wm import ContMSEWorldModelEnsemble
from blindins.core import W_SCALE_FLOOR, WM_EXTRA_DIM, WM_F_DIM, wm_force_target, wrench_scales

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PIN = 15.0


def _force(x: np.ndarray) -> np.ndarray:
    """(N, 6) synthetic noise-free wrench of poses x (N, 6)."""
    c = 3.0 * np.maximum(0.0, x[:, 0] + 16.0)
    y, z = x[:, 1], x[:, 2]
    return np.stack([0.2 * y * c, 0.2 * z * c, -c, 0.01 * z * c, -0.01 * y * c, 0.0 * c], axis=-1)


def _make_data(n_traj: int = 300, T: int = 24, seed: int = 0):
    """Flat offline-npz-like rows; x[t+1] = x[t] + 0.5 * (xc[t] - x[t]); w_true_next[t] = _force(x[t])."""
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
        "w_true_next": _force(x).astype(np.float32),
        "w_obs_next": (_force(x) + rng.normal(0.0, 1.0, (len(x), 6)) * np.r_[[0.25] * 3, [0.0095] * 3]).astype(np.float32),
        # reading at the start of each row's step (WM extra input): noisy W at x[t] (synthetic stand-in)
        "w_obs": (_force(x) + rng.normal(0.0, 1.0, (len(x), 6)) * np.r_[[0.25] * 3, [0.0095] * 3]).astype(np.float32),
    }


def _extract(z):
    cond = z["w_obs"]  # WM extra input W_obs_t
    mask = np.ones(len(z["x"]), bool)
    return extract_1step_transitions(z["x"], z["xc"], z["dx"], z["pin_mm"], cond, z["traj"], z["t"], mask,
                                     wm_force_target(z["w_true_next"]))


def _tensors(tr):
    return [torch.as_tensor(a, device=DEV) for a in tr]


def _build(kind: str, tr, seed: int = 0, w_obs=None):
    hx, hxc, cmd, cond, pin, dx, f = tr
    kw = dict(A_lin=np.zeros((6, 6)), B_lin=np.zeros((6, 6)), n_members=3, width=96, depth=2, head_hidden=64, seed=seed,
              extra_dim=WM_EXTRA_DIM)
    if kind == "cont":
        wm = ContMSEWorldModelEnsemble(dx_sd=dx.std(axis=0) + 1e-3, **kw)
    else:
        bins, s, a = build_symlog_bins(dx, n_bins=51, pos_floor=1.0, rot_floor=0.08)
        wm = CatARWorldModelEnsemble(bins=bins, symlog_s=s, symlog_alpha=a, **kw)
    wm = wm.to(DEV)
    t = _tensors(tr)
    wm.set_input_stats(t[0], t[1], t[2], t[3], t[4])
    wm.set_force_stats(*wrench_scales(f, f + np.random.default_rng(seed).normal(0.0, 0.3, f.shape) if w_obs is None else w_obs))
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
    bank = TransitionBank(cap=len(tr[0]) + 10, cond_dim=WM_EXTRA_DIM, device=DEV)
    bank.push_np(*tr, round_id=0)
    return bank


# ----------------------------------------------------------------------------------------------- tests
def test_extract_returns_force_rows():
    z = _make_data(n_traj=20, T=10)
    tr = _extract(z)
    assert len(tr) == 7
    hx, _hxc, _cmd, _cond, _pin, dx, f = tr
    assert WM_F_DIM == 6 and f.shape == (len(hx), 6) and f.dtype == np.float32
    assert WM_EXTRA_DIM == 6 and _cond.shape == (len(hx), 6)
    rows = np.flatnonzero(z["t"] >= 3)  # the transitions, in row order
    np.testing.assert_array_equal(_cond, z["w_obs"][rows])  # cond = W_obs_t of the same row
    np.testing.assert_allclose(f, _force(hx[:, -1]), atol=1e-4)
    np.testing.assert_allclose(dx, 0.5 * (_cmd - hx[:, -1]), atol=1e-5)
    # every row t >= 3 is a transition, including the last row of each trajectory
    assert len(hx) == 20 * (10 - 3)
    # empty extraction keeps the 7-tuple
    short = {k: v[:3] for k, v in z.items()}  # 3 rows < history of 4
    assert len(_extract(short)) == 7 and _extract(short)[6].shape == (0, 6)
    # a (N,) |F| target (Section 10) and a 7-D [W, p] target (Section 13, dropped in 14.1) are rejected
    cond = z["w_obs"]
    for bad in (np.linalg.norm(z["w_true_next"][:, :3], axis=-1), np.c_[z["w_true_next"], np.zeros(len(z["x"]))]):
        try:
            extract_1step_transitions(z["x"], z["xc"], z["dx"], z["pin_mm"], cond, z["traj"], z["t"],
                                      np.ones(len(z["x"]), bool), bad)
            raise AssertionError(f"force target of shape {bad.shape} accepted")
        except ValueError:
            pass


def test_wm_force_target():
    """HANDOFF 14.1: wm_force_target = W_true (N, 6) float32; a peak argument is ignored (no peak output)."""
    rng = np.random.default_rng(11)
    w = rng.normal(size=(17, 6))
    t = wm_force_target(w)
    assert t.shape == (17, 6) and t.dtype == np.float32
    np.testing.assert_array_equal(t, w.astype(np.float32))
    np.testing.assert_array_equal(wm_force_target(w, rng.uniform(0.0, 20.0, 17)), t)
    assert wm_force_target(np.zeros((0, 6))).shape == (0, 6)


def test_wrench_scales():
    z = _make_data(n_traj=40, T=12, seed=9)
    w_scale, w_obs_scale = wrench_scales(z["w_true_next"], z["w_obs_next"])
    assert w_scale.shape == w_obs_scale.shape == (6,) and w_scale.dtype == np.float32
    np.testing.assert_allclose(w_scale, np.maximum(z["w_true_next"].std(axis=0), W_SCALE_FLOOR), rtol=1e-5)
    np.testing.assert_allclose(w_obs_scale, z["w_obs_next"].std(axis=0), rtol=1e-4)
    np.testing.assert_allclose(W_SCALE_FLOOR, [0.25] * 3 + [0.0095] * 3, rtol=1e-6)
    assert w_scale[5] == W_SCALE_FLOOR[5]  # Mz = 0 everywhere: the floor
    try:
        wrench_scales(z["w_true_next"], np.zeros_like(z["w_obs_next"]))
        raise AssertionError("zero W_obs std accepted")
    except ValueError:
        pass


def test_bank_round_trip():
    tr = _extract(_make_data(n_traj=30, T=10, seed=1))
    bank = _bank(tr)
    hx, *_rest, f = bank.sample(512)
    assert f.shape == (512, 6)
    torch.testing.assert_close(f, torch.as_tensor(_force(hx[:, -1].cpu().numpy()), device=DEV, dtype=torch.float32),
                               atol=1e-3, rtol=0)
    sd = bank.state_dict_cpu()
    assert "f" in sd and sd["f"].shape == (bank.size, 6)
    bank2 = TransitionBank(cap=bank.cap, cond_dim=WM_EXTRA_DIM, device=DEV)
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
    small = TransitionBank(cap=50, cond_dim=WM_EXTRA_DIM, device=DEV)
    small.push_np(*tr, round_id=0)
    torch.testing.assert_close(small.f, torch.as_tensor(_force(small.hx[:, -1].cpu().numpy()), device=DEV,
                                                        dtype=torch.float32), atol=1e-3, rtol=0)
    try:
        small.push_np(*tr[:6], tr[6][:, 0], round_id=1)
        raise AssertionError("(N,) f accepted by the bank")
    except ValueError:
        pass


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
    f_pred = wm.predict_force(hx, hxc, cmd, cond, pin)
    assert f_pred.shape == f.shape == (len(hx), 6)
    rmse_w = (f_pred - f).pow(2).mean(dim=0).sqrt()
    x_next, _r = wm.step(hx, hxc, cmd, cond, pin, min_p=1.0)
    dx_pred = x_next - hx[:, -1]
    rmse_dx = (dx_pred - dx)[:, :3].pow(2).mean(dim=0).sqrt()
    sd_dx = dx[:, :3].std(dim=0)
    print(f"[{kind}] f_mse(train)={info['f_mse']:.4f}  wrench RMSE / w_scale="
          f"{[round(float(v), 3) for v in rmse_w / wm.w_scale]}  dx RMSE/std={[round(float(v), 3) for v in rmse_dx / sd_dx]}")
    assert bool((rmse_w < 0.15 * wm.w_scale).all()), (rmse_w, wm.w_scale)
    assert float(rmse_w[2]) < 0.15 * float(f[:, 2].std())  # Fz (the large channel) against its own spread
    assert bool((rmse_dx < 0.25 * sd_dx).all()), (rmse_dx, sd_dx)
    return wm, va


def _check_step_and_bundle(kind: str, wm, va):
    hx, hxc, cmd, cond, pin, _dx, _f = va
    B = 64
    hx, hxc, cmd, cond, pin = hx[:B], hxc[:B], cmd[:B], cond[:B], pin[:B]
    f_mean = wm.predict_force(hx, hxc, cmd, cond, pin)
    assert f_mean.shape == (B, 6)
    out = wm.step(hx, hxc, cmd, cond, pin, min_p=1.0, return_mi=True, return_force=True)
    assert len(out) == 4 and out[3].shape == (B, 6) and out[2].shape == (B,)
    torch.testing.assert_close(out[3], f_mean, atol=1e-4, rtol=1e-5)
    assert len(wm.step(hx, hxc, cmd, cond, pin, min_p=1.0)) == 2
    out0 = wm.step(hx[:0], hxc[:0], cmd[:0], cond[:0], pin[:0], return_mi=True, return_force=True)
    assert len(out0) == 4 and out0[3].shape == (0, 6)

    torch.manual_seed(5)
    x_next, _r, f_next = wm.step(hx, hxc, cmd, cond, pin, min_p=0.15, return_force=True)
    if kind == "cont":
        # TS1: dx and force come from the same member
        feat = wm._norm_feat(hx, hxc, cmd, cond, pin)
        with torch.no_grad():
            per = torch.stack([m.forward_norm(feat) for m in wm.members], dim=0)  # (E, B, 12)
        dx_m = per[..., :6] * wm.dx_sd
        f_m = per[..., 6:] * wm.w_scale
        m_dx = (dx_m - (x_next - hx[:, -1])[None]).abs().amax(dim=-1).argmin(dim=0)
        ar = torch.arange(B, device=DEV)
        assert float((dx_m[m_dx, ar] - (x_next - hx[:, -1])).abs().max()) < 1e-4
        torch.testing.assert_close(f_next, f_m[m_dx, ar], atol=1e-4, rtol=1e-5)
        assert int(m_dx.unique().numel()) > 1, "TS1 should pick different members"
    else:
        torch.testing.assert_close(f_next, f_mean, atol=1e-4, rtol=1e-5)

    bundle = wm.state_dict_bundle()
    sd = bundle["state_dict"]
    assert sd["w_scale"].shape == sd["w_obs_scale"].shape == (6,)
    assert bool((sd["w_scale"] > 0).all()) and bool((sd["w_obs_scale"] > 0).all())
    cls = type(wm)
    wm2 = cls.from_bundle(bundle, device=DEV)
    torch.testing.assert_close(wm2.predict_force(hx, hxc, cmd, cond, pin), f_mean)
    torch.testing.assert_close(wm2.w_obs_scale.cpu(), sd["w_obs_scale"])
    for key in ("w_scale", "w_obs_scale"):
        bad_vals = (torch.zeros(6), torch.full((6,), float("nan")), torch.ones(()), torch.ones(7))
        for bv in bad_vals:
            bad = {**bundle, "state_dict": {**sd, key: bv}}
            try:
                cls.from_bundle(bad, device=DEV)
                raise AssertionError(f"bundle with invalid {key}={bv} accepted")
            except ValueError:
                pass
        bad2 = {**bundle, "state_dict": {k: v for k, v in sd.items() if k != key}}
        try:
            cls.from_bundle(bad2, device=DEV)
            raise AssertionError(f"bundle missing {key} accepted")
        except ValueError:
            pass
    assert "f_scale" not in sd


def _check_gate0(wm, kind: str):
    """The Gate-0 diagnostics run with the 7-tuple extraction and a [x_g, W_obs] policy (HANDOFF 12.1)."""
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
    cond = z["w_obs"]
    B = 8
    i0 = np.flatnonzero((~is_test) & (z["t"] == 0))[:B]
    hx0 = torch.as_tensor(z["x"][i0], device=DEV)[:, None].expand(B, 9, 6).clone()
    eval_start = {
        "hist_x": hx0, "hist_xc": hx0.clone(), "eps": torch.zeros((B, 6), device=DEV),
        "pin": torch.full((B,), PIN, device=DEV), "cond": torch.zeros((B, WM_EXTRA_DIM), device=DEV),
        "grasp": torch.as_tensor(z["grasp"][i0], device=DEV),
    }
    actor = BlindGRUPolicy(obs_dim=POLICY_OBS_DIM, hidden_dim=192).to(DEV)
    actor.set_stats(torch.randn(64, 6, device=DEV), w_scale=wm.w_obs_scale.cpu())
    rec = _Rec()
    rep = run_gate0_diagnostics(wm, z, is_test, cond, val_mask, eval_start, {"actor": actor, "rec": rec},
                                DEV, roll_horizon=6)
    assert rep["open_loop"] and "actor" in rep["policies"] and "n_drop" in rep["val_dropin_canary"], (kind, rep.keys())
    obs = torch.stack(rec.obs)  # (6, B, 12)
    assert POLICY_OBS_DIM == 12 and obs.shape == (6, B, 12) and bool(torch.isfinite(obs).all())
    assert torch.allclose(obs[0, :, :6], hx0[:, -1])  # x_g = x + eps (eps = 0)
    # W_obs_0 = b_ep + n (free air): force channels within offset 0.41 + 6 sigma, torque within 0.026 + 6 * 0.038 * 0.4
    w0 = obs[0, :, 6:]
    assert float(w0[:, :3].abs().max()) < 0.41 + 6 * 0.4 and float(w0[:, 3:].abs().max()) < 0.026 + 6 * 0.0152
    assert float(w0.abs().min()) > 0.0


def test_unset_force_scale_rejected():
    tr = _extract(_make_data(n_traj=30, T=10, seed=4))
    for kind in ("cont", "cat"):
        wm = _build(kind, tr)
        for key in ("w_scale", "w_obs_scale"):
            wm = _build(kind, tr)
            getattr(wm, key).zero_()
            try:
                wm.loss_member_batches([_bank(tr).sample(8)] * wm.n_members)
                raise AssertionError(f"loss without {key} accepted")
            except RuntimeError:
                pass
        for bad in ((np.zeros(6), np.ones(6)), (np.ones(6), np.zeros(6)), (np.ones(5), np.ones(6)), (1.0, np.ones(6)),
                    (np.ones(6), np.full(6, np.inf))):
            try:
                wm.set_force_stats(*bad)
                raise AssertionError(f"invalid wrench scales accepted: {bad}")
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
    for fn in (test_extract_returns_force_rows, test_wm_force_target, test_wrench_scales, test_bank_round_trip, test_unset_force_scale_rejected,
               test_cont_force, test_cat_force):
        fn()
        print(f"ok {fn.__name__}")
    print("ALL OK")


def test_wm_online_batch_newest_round_section15():
    """HANDOFF 15: online WM batch = 0.40 offline + 0.25 face_strata + 0.25 NEWEST-round uniform + rest online uniform;
    `newest_round` sampling draws only rows of that round; a missing newest round is an error (no fallback)."""
    import scripts.train_cam_dyna as tcd
    n = 300
    g = np.random.default_rng(0)
    hx = g.normal(size=(n, 4, 6)).astype(np.float32); hxc = g.normal(size=(n, 3, 6)).astype(np.float32)
    cmd = g.normal(size=(n, 6)).astype(np.float32); cond = g.normal(size=(n, WM_EXTRA_DIM)).astype(np.float32)
    pin = np.full(n, 20.0, np.float32); dx = g.normal(size=(n, 6)).astype(np.float32)
    f = g.normal(size=(n, WM_F_DIM)).astype(np.float32)
    bank = TransitionBank(cap=1000, cond_dim=WM_EXTRA_DIM, device=DEV)
    for r in (1, 2, 3):
        sl = slice((r - 1) * 100, r * 100)
        fr = f[sl].copy(); fr[:, 0] = float(r)          # tag rows by round in f[:, 0]
        bank.push_np(hx[sl], hxc[sl], cmd[sl], cond[sl], pin[sl], dx[sl], fr, round_id=r)
    idx = bank.round_indices(3)
    assert idx.numel() == 100
    out = bank.sample(512, mode="newest_round", newest_idx=idx)
    assert torch.all(out[-1][:, 0] == 3.0)
    with pytest.raises(ValueError):
        bank.sample(8, mode="newest_round", newest_idx=bank.round_indices(9))

    calls = []
    orig = TransitionBank.sample

    def spy(self, B, mode="uniform", newest_idx=None):
        calls.append((self is bank, mode, int(B), None if newest_idx is None else int(newest_idx.numel())))
        return orig(self, B, mode=mode, newest_idx=newest_idx)

    class _WM(torch.nn.Module):
        n_members = 2

        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def loss_member_batches(self, mb, **k):
            assert len(mb) == 2 and all(b[0].shape[0] == 100 for b in mb)
            return (self.p ** 2).sum(), {"ce": 0.0, "f_mse": 0.0}

    base = TransitionBank(cap=200, cond_dim=WM_EXTRA_DIM, device=DEV)
    base.push_np(hx[:100], hxc[:100], cmd[:100], cond[:100], pin[:100], dx[:100], f[:100], round_id=0)
    TransitionBank.sample = spy
    try:
        info = tcd.train_wm_steps(_WM(), base, bank, n_steps=1, batch_size=100, lr=1e-3, weight_decay=0.0,
                                  noise_pos=0.0, noise_rot=0.0, z_loss_coef=0.0, is_cat=False, newest_round=3)
        with pytest.raises(ValueError):
            tcd.train_wm_steps(_WM(), base, bank, n_steps=1, batch_size=100, lr=1e-3, weight_decay=0.0, noise_pos=0.0,
                               noise_rot=0.0, z_loss_coef=0.0, is_cat=False, newest_round=None)
    finally:
        TransitionBank.sample = orig
    assert [c[1] for c in calls[:8]] == ["quad_balance", "face_strata", "newest_round", "uniform"] * 2
    assert [c[2] for c in calls[:4]] == [40, 25, 25, 10] and calls[2][3] == 100
    assert not any(c[1] == "epistemic" for c in calls)
    assert info["newest_rows"] == 100 and info["online_rows"] == 300 and info["newest_round"] == 3
