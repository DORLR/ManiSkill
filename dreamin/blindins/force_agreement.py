"""Rule-firing agreement between the true force reading and a predicted (WM + Bota noise) force (HANDOFF 9.5).

For each rule (R1: F >= F_R1_N, R2: F >= F_R2_N; thresholds from contact_rules) and each step, "fires" means the force
alone crosses the threshold (the retreat state is not applied, so both sides are judged on the same steps).
  recall    = share of true fires that the prediction also fires (exact step, or within +-tol steps of the same sequence)
  precision = share of predicted fires that the true reading also fires (same matching)
Counts are summed with `merge_agreement`; `agreement_rates` turns summed counts into rates (None if no fires).
"""
from __future__ import annotations

import numpy as np

from blindins.contact_rules import F_R1_N, F_R2_N

RULES = (("R1", F_R1_N), ("R2", F_R2_N))
_COUNTS = ("n_true", "n_pred", "hit_true_exact", "hit_pred_exact", "hit_true_tol", "hit_pred_tol")


def _dilate(b: np.ndarray, valid: np.ndarray, w: int) -> np.ndarray:
    """(B, T) bool: b OR-ed over +-w steps along T, only between valid steps of the same row."""
    out = b.copy()
    for k in range(1, w + 1):
        out[:, k:] |= b[:, :-k] & valid[:, k:]
        out[:, :-k] |= b[:, k:] & valid[:, :-k]
    return out & valid


def rule_fire_agreement(f_true_reading, f_pred_noisy, tol: int = 2, valid=None) -> dict:
    """f_true_reading, f_pred_noisy: (T,) one sequence or (B, T) sequences, axial force in N, aligned step by step.
    valid: optional (B, T) / (T,) bool mask for padded steps. Returns {"tol", "R1": {...}, "R2": {...}} with counts
    and rates (recall/precision exact and within +-tol)."""
    ft = np.atleast_2d(np.asarray(f_true_reading, np.float64))
    fp = np.atleast_2d(np.asarray(f_pred_noisy, np.float64))
    if ft.shape != fp.shape:
        raise ValueError(f"shape mismatch: true {ft.shape} vs pred {fp.shape}")
    v = np.ones(ft.shape, bool) if valid is None else np.atleast_2d(np.asarray(valid, bool))
    if v.shape != ft.shape:
        raise ValueError(f"valid mask shape {v.shape} != {ft.shape}")
    tot: dict = {"tol": int(tol)}
    for name, thr in RULES:
        a = (ft >= thr) & v
        b = (fp >= thr) & v
        ad, bd = _dilate(a, v, int(tol)), _dilate(b, v, int(tol))
        tot[name] = {"n_true": int(a.sum()), "n_pred": int(b.sum()),
                     "hit_true_exact": int((a & b).sum()), "hit_pred_exact": int((a & b).sum()),
                     "hit_true_tol": int((a & bd).sum()), "hit_pred_tol": int((b & ad).sum())}
    return agreement_rates(tot)


def merge_agreement(items: list[dict]) -> dict:
    """Sum the counts of several rule_fire_agreement results (same tol) and recompute the rates."""
    if not items:
        raise ValueError("merge_agreement: empty list")
    tols = {int(d["tol"]) for d in items}
    if len(tols) != 1:
        raise ValueError(f"merge_agreement: mixed tol {tols}")
    tot: dict = {"tol": tols.pop()}
    for name, _thr in RULES:
        tot[name] = {k: int(sum(d[name][k] for d in items)) for k in _COUNTS}
    return agreement_rates(tot)


def agreement_rates(tot: dict) -> dict:
    """Add recall/precision (exact and +-tol) to summed counts; None when the denominator is 0."""
    r = lambda num, den: round(num / den, 4) if den else None  # noqa: E731
    out: dict = {"tol": int(tot["tol"])}
    for name, _thr in RULES:
        c = {k: int(tot[name][k]) for k in _COUNTS}
        c["recall_exact"] = r(c["hit_true_exact"], c["n_true"])
        c["precision_exact"] = r(c["hit_pred_exact"], c["n_pred"])
        c["recall_tol"] = r(c["hit_true_tol"], c["n_true"])
        c["precision_tol"] = r(c["hit_pred_tol"], c["n_pred"])
        out[name] = c
    return out
