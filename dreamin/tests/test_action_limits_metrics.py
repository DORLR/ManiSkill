"""Action-limit and force-metric tests (HANDOFF 10.1 / 10.5). Plain asserts; run as a script or with pytest:

    PYTHONPATH=R:R/dreamin python dreamin/tests/test_action_limits_metrics.py

1. `action_limits`: numpy vs torch parity of `limit_action_np` / `limit_action_t` (float64 and float32) and the limit
   behaviour (3-D translation norm <= 0.9 mm, direction kept, rotation untouched, small actions unchanged);
   `apply_cmd_limits_np` vs `core.apply_cmd_limits` (box clip, 6-D lead cap); constants.
2. `force_metrics`: stop agreement (exact / +-tol matching, sequence boundaries, mask, threshold strictly >, merge,
   empty denominators; boolean predicted stops for any cell stop, HANDOFF 12.1), contact RMSE / bias and merge,
   per-channel wrench RMSE on contact steps and merge (12.1), mean contact force and merge, sliding.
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

from blindins import action_limits as al
from blindins import force_metrics as fm
from blindins.core import BOX, apply_cmd_limits

DT = torch.float64


def _raises(fn, exc=ValueError) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


# ----------------------------------------------------------------------------------------------- 1. action limits
def test_constants():
    assert al.TRANS_STEP_MAX_MM == 0.9 and al.F_STOP_N == 14.7
    assert fm.CONTACT_F_N == 1.0


def test_limit_action_parity_and_behaviour():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1.0, (5000, 6)) * rng.uniform(0, 2.5, (5000, 1))
    a[:10, :3] = 0.0                                                   # zero translation: no division blow-up
    a_n = np.stack([al.limit_action_np(r) for r in a])
    a_t = al.limit_action_t(torch.as_tensor(a, dtype=DT)).numpy()
    assert np.allclose(a_t, a_n, atol=1e-12)
    a_t32 = al.limit_action_t(torch.as_tensor(a, dtype=torch.float32)).numpy()
    assert np.allclose(a_t32, a_n, atol=1e-5)
    assert np.all(np.linalg.norm(a_n[:, :3], axis=1) <= al.TRANS_STEP_MAX_MM + 1e-12)
    assert np.array_equal(a_n[:, 3:], a[:, 3:])                      # rotation untouched by the norm limit
    small = np.linalg.norm(a[:, :3], axis=1) <= al.TRANS_STEP_MAX_MM
    assert np.array_equal(a_n[small], a[small])                       # below the limit: unchanged
    big = ~small
    assert big.sum() > 100
    assert np.allclose(np.linalg.norm(a_n[big, :3], axis=1), al.TRANS_STEP_MAX_MM)   # scaled exactly to the limit
    cos = np.sum(a_n[big, :3] * a[big, :3], 1) / (np.linalg.norm(a_n[big, :3], axis=1) * np.linalg.norm(a[big, :3], axis=1))
    assert np.allclose(cos, 1.0)                                       # direction kept
    # batch shapes (B, H, 6) in torch, input not modified in numpy
    a3 = torch.as_tensor(a[:60].reshape(5, 12, 6), dtype=DT)
    assert np.allclose(al.limit_action_t(a3).numpy().reshape(60, 6), a_n[:60], atol=1e-12)
    r = a[11].copy()
    al.limit_action_np(r)
    assert np.array_equal(r, a[11])
    # hand values: (1.2, 0, 0) -> (0.9, 0, 0); (0.3, 0.4, 0) unchanged
    assert np.allclose(al.limit_action_np(np.array([1.2, 0, 0, 0.05, 0, 0])), [0.9, 0, 0, 0.05, 0, 0])
    assert np.allclose(al.limit_action_np(np.array([0.3, 0.4, 0, 0, 0, 0])), [0.3, 0.4, 0, 0, 0, 0])


def test_cmd_limits_parity():
    rng = np.random.default_rng(3)
    N = 4000
    box = BOX.astype(np.float64)
    eps = np.concatenate([rng.uniform(-1.5, 1.5, (N, 1)), rng.uniform(-5, 5, (N, 2)), rng.uniform(-0.75, 0.75, (N, 3))], 1)
    x = rng.normal(0, 1, (N, 6)) * np.array([30, 10, 10, 2, 2, 2])
    cmd = x + rng.normal(0, 1.5, (N, 6))
    a = rng.normal(0, 1, (N, 6)) * np.array([0.9, 0.9, 0.9, 0.08, 0.08, 0.08])
    x[:50, 1] = 20.0                                                   # outside the box -> clip active
    u_cap = rng.uniform(1.25, 2.0, N)
    tt = lambda v: torch.as_tensor(v, dtype=DT)  # noqa: E731
    for uc in (2.0, u_cap):
        ref = apply_cmd_limits(tt(cmd), tt(a), tt(x), tt(eps), tt(box), tt(uc) if isinstance(uc, np.ndarray) else uc).numpy()
        got = np.stack([al.apply_cmd_limits_np(cmd[i], a[i], x[i], eps[i], box,
                                                float(uc[i]) if isinstance(uc, np.ndarray) else uc) for i in range(N)])
        assert np.allclose(ref, got, atol=1e-9), np.abs(ref - got).max()
        assert np.all(np.linalg.norm(got - x, axis=1) <= uc + 1e-9)


# ----------------------------------------------------------------------------------------------- 2. force metrics
def test_stop_agreement_exact_and_tol():
    T = 12
    stop = np.zeros(T, bool)
    stop[8] = True
    f = np.zeros(T)
    r = fm.stop_agreement(stop, f)
    assert (r["n_true"], r["n_pred"], r["recall_exact"], r["precision_exact"]) == (1, 0, 0.0, None)
    f[8] = 20.0                                                        # exact hit
    r = fm.stop_agreement(stop, f)
    assert r["recall_exact"] == r["precision_exact"] == r["recall_tol"] == r["precision_tol"] == 1.0
    f[8] = 0.0
    f[6] = 15.0                                                        # 2 steps early: tol hit, not exact
    r = fm.stop_agreement(stop, f, tol=2)
    assert (r["recall_exact"], r["precision_exact"], r["recall_tol"], r["precision_tol"]) == (0.0, 0.0, 1.0, 1.0)
    r1 = fm.stop_agreement(stop, f, tol=1)
    assert r1["recall_tol"] == 0.0 and r1["precision_tol"] == 0.0
    f[1] = 30.0                                                        # false alarm far away
    r = fm.stop_agreement(stop, f, tol=2)
    assert r["n_pred"] == 2 and r["precision_tol"] == 0.5 and r["recall_tol"] == 1.0
    g = np.zeros(T)
    g[8] = al.F_STOP_N                                                 # stop is strictly > 14.7
    assert fm.stop_agreement(stop, g)["n_pred"] == 0
    g[8] = al.F_STOP_N + 1e-6
    assert fm.stop_agreement(stop, g)["n_pred"] == 1
    assert fm.stop_agreement(stop, g, thr=20.0)["n_pred"] == 0
    assert fm.stop_agreement(np.zeros(T, bool), np.zeros(T))["recall_tol"] is None


def test_stop_agreement_rows_mask_merge():
    # (B, T): a predicted stop in row 0 must not match a true stop in row 1 at the same / near index
    st = np.zeros((2, 6), bool)
    st[1, 3] = True
    fp = np.zeros((2, 6))
    fp[0, 3] = 20.0
    r = fm.stop_agreement(st, fp)
    assert r["recall_tol"] == 0.0 and r["precision_tol"] == 0.0
    # tolerance does not reach into padded steps
    st2 = np.zeros((1, 6), bool)
    st2[0, 3] = True
    fp2 = np.zeros((1, 6))
    fp2[0, 5] = 20.0
    valid = np.array([[True, True, True, True, False, False]])
    r = fm.stop_agreement(st2, fp2, valid=valid)
    assert r["n_pred"] == 0 and r["recall_tol"] == 0.0
    assert _raises(lambda: fm.stop_agreement(st2, np.zeros((1, 5))))
    assert _raises(lambda: fm.stop_agreement(st2, fp2, valid=np.ones((1, 5), bool)))
    # merge = concatenation of independent sequences
    rng = np.random.default_rng(0)
    items, S, F = [], [], []
    for _ in range(20):
        T = int(rng.integers(5, 30))
        s = np.zeros(T, bool)
        if rng.random() < 0.5:
            s[-1] = True
        f = rng.uniform(0, 18, T)
        items.append(fm.stop_agreement(s, f))
        S.append(s)
        F.append(f)
    m = fm.merge_stop_agreement(items)
    T = max(len(s) for s in S)
    v = np.zeros((len(S), T), bool)
    sp, fp3 = np.zeros((len(S), T), bool), np.zeros((len(S), T))
    for i, (s, f) in enumerate(zip(S, F)):
        v[i, :len(s)], sp[i, :len(s)], fp3[i, :len(s)] = True, s, f
    assert m == fm.stop_agreement(sp, fp3, valid=v)
    assert _raises(lambda: fm.merge_stop_agreement([]))
    assert _raises(lambda: fm.merge_stop_agreement([items[0], fm.stop_agreement(S[0], F[0], tol=1)]))


def test_contact_rmse_and_merge():
    ft = np.array([0.0, 0.5, 1.0, 3.0, 5.0])
    fp = np.array([2.0, 0.5, 2.0, 2.0, 5.0])
    r = fm.contact_rmse(ft, fp)
    assert r["n"] == 3 and np.isclose(r["rmse"], np.sqrt(2.0 / 3.0), atol=1e-4) and np.isclose(r["bias"], 0.0)
    a = fm.contact_rmse(ft, fp, min_f=0.0)
    assert a["n"] == 5 and np.isclose(a["rmse"], np.sqrt(6.0 / 5.0), atol=1e-4) and np.isclose(a["bias"], 0.4)
    assert fm.contact_rmse(np.zeros(3), np.ones(3))["rmse"] is None
    m = fm.merge_contact_rmse([fm.contact_rmse(ft[:2], fp[:2]), fm.contact_rmse(ft[2:], fp[2:])])
    assert m["n"] == r["n"] and np.isclose(m["rmse"], r["rmse"]) and np.isclose(m["bias"], r["bias"])
    assert _raises(lambda: fm.merge_contact_rmse([r, a]))
    assert _raises(lambda: fm.contact_rmse(ft, fp[:3]))


def test_stop_agreement_bool_prediction():
    """Any cell stop (force or torque): a boolean predicted stop gives the same matching as a thresholded value."""
    T = 12
    stop = np.zeros(T, bool)
    stop[[3, 9]] = True
    tq = np.zeros(T)
    tq[[4, 9]] = 2.5                                                   # e.g. predicted |M| vs 1.91 N m
    r_val = fm.stop_agreement(stop, tq, thr=1.91)
    r_bool = fm.stop_agreement(stop, stop_pred=tq > 1.91)
    for k in ("n_true", "n_pred", "hit_true_exact", "hit_true_tol", "hit_pred_tol", "recall_tol", "precision_exact"):
        assert r_val[k] == r_bool[k], k
    assert r_bool["thr"] is None and r_bool["recall_exact"] == 0.5 and r_bool["recall_tol"] == 1.0
    # union of a force and a torque prediction vs the any-stop truth
    f_hat = np.zeros(T)
    f_hat[3] = 20.0
    any_pred = (f_hat > 14.7) | (tq > 1.91)
    r = fm.stop_agreement(stop, stop_pred=any_pred, tol=0)
    assert r["n_pred"] == 3 and r["hit_true_exact"] == 2 and r["recall_exact"] == 1.0 and r["precision_exact"] == 0.6667
    m = fm.merge_stop_agreement([fm.stop_agreement(stop[:6], stop_pred=any_pred[:6]),
                                 fm.stop_agreement(stop[6:], stop_pred=any_pred[6:])])
    assert m["thr"] is None and m["n_true"] == 2 and m["n_pred"] == 3
    assert _raises(lambda: fm.merge_stop_agreement([r_bool, r_val]))  # bool and thresholded results do not mix
    assert _raises(lambda: fm.stop_agreement(stop))                    # neither prediction
    assert _raises(lambda: fm.stop_agreement(stop, tq, stop_pred=any_pred))   # both
    assert _raises(lambda: fm.stop_agreement(stop, stop_pred=any_pred[:5]))


def test_wrench_contact_rmse_and_merge():
    rng = np.random.default_rng(0)
    wt = np.zeros((6, 6))
    wt[:, 2] = [0.0, -0.5, -2.0, -5.0, -1.0, 0.0]                      # |F| >= 1 N on rows 2, 3, 4
    wt[:, 3:] = rng.normal(0, 0.1, (6, 3))
    e = np.zeros((6, 6))
    e[:, 0] = 1.0                                                      # Fx error 1 N everywhere
    e[:, 4] = [9, 9, 0.1, -0.1, 0.1, 9]                                # My error 0.1 N m on contact rows only
    wp = wt + e
    r = fm.wrench_contact_rmse(wt, wp)
    assert r["n"] == 3 and r["channels"] == ["Fx", "Fy", "Fz", "Mx", "My", "Mz"]
    assert np.allclose(r["rmse"], [1, 0, 0, 0, 0.1, 0]) and np.allclose(r["bias"], [1, 0, 0, 0, 0.1 / 3, 0], atol=1e-5)
    a = fm.wrench_contact_rmse(wt, wp, min_f=0.0)
    assert a["n"] == 6 and a["rmse"][4] > 5
    assert fm.wrench_contact_rmse(np.zeros((3, 6)), np.ones((3, 6)))["rmse"] is None
    # (T, B, 6) input and exact merge
    m = fm.merge_wrench_contact_rmse([fm.wrench_contact_rmse(wt[:3], wp[:3]), fm.wrench_contact_rmse(wt[3:], wp[3:])])
    assert m["n"] == 3 and np.allclose(m["rmse"], r["rmse"]) and np.allclose(m["bias"], r["bias"])
    r3 = fm.wrench_contact_rmse(wt.reshape(3, 2, 6), wp.reshape(3, 2, 6))
    assert r3["rmse"] == r["rmse"]
    assert _raises(lambda: fm.merge_wrench_contact_rmse([r, a]))
    assert _raises(lambda: fm.merge_wrench_contact_rmse([]))
    assert _raises(lambda: fm.wrench_contact_rmse(wt, wp[:, :3]))
    assert _raises(lambda: fm.wrench_contact_rmse(wt[:, :3], wp[:, :3]))


def test_mean_contact_force_and_merge():
    f = np.array([0.0, 0.99, 1.0, 3.0, 8.0])
    r = fm.mean_contact_force(f)
    assert r["n"] == 3 and np.isclose(r["mean"], 4.0)
    assert fm.mean_contact_force(np.zeros(4))["mean"] is None
    m = fm.merge_mean_contact_force([fm.mean_contact_force(f[:3]), fm.mean_contact_force(f[3:]),
                                     fm.mean_contact_force(np.zeros(0))])
    assert m["n"] == 3 and np.isclose(m["mean"], 4.0)
    assert _raises(lambda: fm.merge_mean_contact_force([r, fm.mean_contact_force(f, min_f=2.0)]))


def test_sliding():
    x = np.zeros((5, 6))
    x[:, 0] = np.arange(5) * 10.0                                      # axial motion never counts
    x[:, 1] = [0.0, 1.0, 2.0, 2.0, 2.0]
    x[:, 2] = [0.0, 0.0, 0.0, 3.0, 4.0]
    f = np.array([0.0, 2.0, 2.0, 2.0, 0.5])
    # pairs in contact at both ends: (1,2): 1 mm, (2,3): 3 mm; (0,1) and (3,4) have a free end
    assert np.isclose(fm.sliding_mm(x, f), 4.0)
    assert np.isclose(fm.sliding_mm(x, np.full(5, 5.0)), 1 + 1 + 3 + 1)
    assert fm.sliding_mm(x, np.zeros(5)) == 0.0
    assert fm.sliding_mm(x[:1], f[:1]) == 0.0
    assert np.isclose(fm.sliding_mm(x, f, min_f=3.0), 0.0)
    assert _raises(lambda: fm.sliding_mm(x, f[:4]))


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"test_action_limits_metrics: {len(tests)} passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
