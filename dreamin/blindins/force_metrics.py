"""Force metrics for the Section 10 / 12.1 smoke report (HANDOFF 10.5, 12.1; replaces force_agreement.py). No rules.

  stop_agreement(stop_true, f_pred)   a true cell stop (sim: the episode's `fail_force` step = any stop; or only the
                                      force / torque stop) vs a predicted stop, per step: either predicted value >
                                      thr (`f_pred`, e.g. |F_hat| vs 14.7 N or |M_hat| vs 1.91 N m) or a boolean
                                      predicted stop (`stop_pred=`, e.g. the imagination's force-or-torque stop).
                                      recall = share of true stops the prediction also flags (exact step / within
                                      +-tol steps of the same sequence), precision = share of predicted stops that
                                      match a true stop (same matching). Counts merge with `merge_stop_agreement`.
  contact_rmse(f_true, f_pred)        RMSE and bias of a |F| prediction on contact steps (f_true >= min_f).
  wrench_contact_rmse(w_true, w_pred) per-channel (Fx, Fy, Fz, Mx, My, Mz) RMSE and bias of a wrench prediction on
                                      contact steps (|w_true[:3]| >= min_f), HANDOFF 12.1.
  mean_contact_force(f_mag)           mean |F| over contact steps (|F| >= min_f).
  sliding_mm(x, f_mag)                lateral (y, z) travel of x between consecutive poses that are both in contact.

The count-based results carry their sums so that per-sequence results merge exactly (`merge_contact_rmse`,
`merge_wrench_contact_rmse`, `merge_mean_contact_force`). Rates / means are None when their denominator is 0.
"""
from __future__ import annotations

import math

import numpy as np

from blindins.action_limits import F_STOP_N

CONTACT_F_N = 1.0
_STOP_COUNTS = ("n_true", "n_pred", "hit_true_exact", "hit_pred_exact", "hit_true_tol", "hit_pred_tol")


def _rate(num: float, den: float):
    return round(float(num) / float(den), 4) if den else None


def _dilate(b: np.ndarray, valid: np.ndarray, w: int) -> np.ndarray:
    """(B, T) bool: b OR-ed over +-w steps along T, only between valid steps of the same row."""
    out = b.copy()
    for k in range(1, w + 1):
        out[:, k:] |= b[:, :-k] & valid[:, k:]
        out[:, :-k] |= b[:, k:] & valid[:, :-k]
    return out & valid


# ------------------------------------------------------------------------------------------------ stop agreement
def stop_agreement(stop_true, f_pred=None, thr: float = F_STOP_N, tol: int = 2, valid=None, stop_pred=None) -> dict:
    """stop_true: (T,) / (B, T) bool, the true stop step(s) (any cell stop or one kind); prediction: EITHER f_pred
    (same shape, predicted value, stop where f_pred > thr) OR stop_pred (same shape, bool predicted stop; recorded
    with thr = None). valid: optional bool mask for padded steps. Returns counts and recall / precision (exact,
    +-tol)."""
    if (f_pred is None) == (stop_pred is None):
        raise ValueError("stop_agreement: give exactly one of f_pred / stop_pred")
    st = np.atleast_2d(np.asarray(stop_true, bool))
    if stop_pred is None:
        fp = np.atleast_2d(np.asarray(f_pred, np.float64))
        thr_out = float(thr)
    else:
        fp = np.atleast_2d(np.asarray(stop_pred, bool))
        thr_out = None
    if st.shape != fp.shape:
        raise ValueError(f"shape mismatch: stop_true {st.shape} vs prediction {fp.shape}")
    v = np.ones(st.shape, bool) if valid is None else np.atleast_2d(np.asarray(valid, bool))
    if v.shape != st.shape:
        raise ValueError(f"valid mask shape {v.shape} != {st.shape}")
    a = st & v
    b = (fp if thr_out is None else fp > thr_out) & v
    ad, bd = _dilate(a, v, int(tol)), _dilate(b, v, int(tol))
    c = {"thr": thr_out, "tol": int(tol), "n_true": int(a.sum()), "n_pred": int(b.sum()),
         "hit_true_exact": int((a & b).sum()), "hit_pred_exact": int((a & b).sum()),
         "hit_true_tol": int((a & bd).sum()), "hit_pred_tol": int((b & ad).sum())}
    return _stop_rates(c)


def _stop_rates(c: dict) -> dict:
    out = {"thr": None if c["thr"] is None else float(c["thr"]), "tol": int(c["tol"]), **{k: int(c[k]) for k in _STOP_COUNTS}}
    out["recall_exact"] = _rate(out["hit_true_exact"], out["n_true"])
    out["precision_exact"] = _rate(out["hit_pred_exact"], out["n_pred"])
    out["recall_tol"] = _rate(out["hit_true_tol"], out["n_true"])
    out["precision_tol"] = _rate(out["hit_pred_tol"], out["n_pred"])
    return out


def merge_stop_agreement(items: list[dict]) -> dict:
    """Sum the counts of several stop_agreement results (same thr / tol) and recompute the rates."""
    if not items:
        raise ValueError("merge_stop_agreement: empty list")
    keys = {(None if d["thr"] is None else float(d["thr"]), int(d["tol"])) for d in items}
    if len(keys) != 1:
        raise ValueError(f"merge_stop_agreement: mixed (thr, tol) {keys}")
    thr, tol = keys.pop()
    return _stop_rates({"thr": thr, "tol": tol, **{k: sum(int(d[k]) for d in items) for k in _STOP_COUNTS}})


# ------------------------------------------------------------------------------------------------ |F| error
def contact_rmse(f_true, f_pred, min_f: float = CONTACT_F_N) -> dict:
    """RMSE / bias (pred - true) of the |F| prediction on steps with f_true >= min_f (min_f <= 0: all steps)."""
    ft = np.asarray(f_true, np.float64).ravel()
    fp = np.asarray(f_pred, np.float64).ravel()
    if ft.shape != fp.shape:
        raise ValueError(f"shape mismatch: f_true {ft.shape} vs f_pred {fp.shape}")
    sel = ft >= float(min_f) if min_f > 0 else np.ones(ft.shape, bool)
    e = fp[sel] - ft[sel]
    return _rmse_out(float(min_f), int(sel.sum()), float(np.sum(e * e)), float(np.sum(e)))


def _rmse_out(min_f: float, n: int, sse: float, sum_err: float) -> dict:
    return {"min_f": min_f, "n": n, "sse": sse, "sum_err": sum_err,
            "rmse": round(math.sqrt(sse / n), 4) if n else None, "bias": round(sum_err / n, 4) if n else None}


def merge_contact_rmse(items: list[dict]) -> dict:
    if not items:
        raise ValueError("merge_contact_rmse: empty list")
    mins = {float(d["min_f"]) for d in items}
    if len(mins) != 1:
        raise ValueError(f"merge_contact_rmse: mixed min_f {mins}")
    return _rmse_out(mins.pop(), sum(int(d["n"]) for d in items), sum(float(d["sse"]) for d in items),
                     sum(float(d["sum_err"]) for d in items))


# ------------------------------------------------------------------------------------------------ wrench error
W_CHANNELS = ("Fx", "Fy", "Fz", "Mx", "My", "Mz")


def wrench_contact_rmse(w_true, w_pred, min_f: float = CONTACT_F_N) -> dict:
    """w_true / w_pred: (..., 6) noise-free wrench (Fx, Fy, Fz in N, Mx, My, Mz in N m) and its prediction. Per-channel
    RMSE / bias (pred - true) on contact steps |w_true[:3]| >= min_f (min_f <= 0: all steps)."""
    wt = np.asarray(w_true, np.float64)
    wp = np.asarray(w_pred, np.float64)
    if wt.shape != wp.shape or wt.ndim < 1 or wt.shape[-1] != 6:
        raise ValueError(f"wrench_contact_rmse: w_true {wt.shape} vs w_pred {wp.shape} (need (..., 6))")
    wt, wp = wt.reshape(-1, 6), wp.reshape(-1, 6)
    sel = np.linalg.norm(wt[:, :3], axis=1) >= float(min_f) if min_f > 0 else np.ones(len(wt), bool)
    e = wp[sel] - wt[sel]
    return _wrench_out(float(min_f), int(sel.sum()), (e * e).sum(0).tolist(), e.sum(0).tolist())


def _wrench_out(min_f: float, n: int, sse: list, sum_err: list) -> dict:
    sse = [float(v) for v in sse]
    sum_err = [float(v) for v in sum_err]
    return {"min_f": min_f, "n": n, "channels": list(W_CHANNELS), "sse": sse, "sum_err": sum_err,
            "rmse": [round(math.sqrt(v / n), 5) for v in sse] if n else None,
            "bias": [round(v / n, 5) for v in sum_err] if n else None}


def merge_wrench_contact_rmse(items: list[dict]) -> dict:
    if not items:
        raise ValueError("merge_wrench_contact_rmse: empty list")
    mins = {float(d["min_f"]) for d in items}
    if len(mins) != 1:
        raise ValueError(f"merge_wrench_contact_rmse: mixed min_f {mins}")
    return _wrench_out(mins.pop(), sum(int(d["n"]) for d in items),
                       np.sum([d["sse"] for d in items], axis=0).tolist(),
                       np.sum([d["sum_err"] for d in items], axis=0).tolist())


# ------------------------------------------------------------------------------------------------ contact force
def mean_contact_force(f_mag, min_f: float = CONTACT_F_N) -> dict:
    """Mean |F| over steps with |F| >= min_f: {"min_f", "n", "sum", "mean"}."""
    f = np.asarray(f_mag, np.float64).ravel()
    sel = f >= float(min_f)
    return _mean_out(float(min_f), int(sel.sum()), float(f[sel].sum()))


def _mean_out(min_f: float, n: int, s: float) -> dict:
    return {"min_f": min_f, "n": n, "sum": s, "mean": round(s / n, 4) if n else None}


def merge_mean_contact_force(items: list[dict]) -> dict:
    if not items:
        raise ValueError("merge_mean_contact_force: empty list")
    mins = {float(d["min_f"]) for d in items}
    if len(mins) != 1:
        raise ValueError(f"merge_mean_contact_force: mixed min_f {mins}")
    return _mean_out(mins.pop(), sum(int(d["n"]) for d in items), sum(float(d["sum"]) for d in items))


# ------------------------------------------------------------------------------------------------ sliding
def sliding_mm(x, f_mag, min_f: float = CONTACT_F_N) -> float:
    """x: (T, 6) poses of ONE sequence (x frame, mm; lateral = columns 1, 2), f_mag: (T,) |F| at those poses.
    Lateral travel sum_k |x[k+1, 1:3] - x[k, 1:3]| over consecutive pairs with |F| >= min_f at both poses."""
    x = np.asarray(x, np.float64)
    f = np.asarray(f_mag, np.float64).ravel()
    if x.ndim != 2 or x.shape[0] != f.shape[0] or x.shape[1] < 3:
        raise ValueError(f"sliding_mm: x {x.shape} / f_mag {f.shape}")
    if len(f) < 2:
        return 0.0
    c = f >= float(min_f)
    both = c[1:] & c[:-1]
    d = np.linalg.norm(np.diff(x[:, 1:3], axis=0), axis=1)
    return float(d[both].sum())
