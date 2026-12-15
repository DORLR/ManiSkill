"""Metrics applied identically to the real and the sim trace (logic follows the laptop scripts
inputs/my_analysis_scripts/rev_data/{split,lag2,stick}.py, with FK from the same URDF via pinocchio)."""
from __future__ import annotations

import numpy as np

from piper_sim.validation.replay import zoh, FINGERTIP_M

INTERP_S = 0.05


def r2fit(X, y):
    A = np.c_[X, np.ones(len(y))]
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    return 1 - np.var(y - A @ c) / np.var(y), c


def touch_index(F):
    i1 = np.flatnonzero(F > 1.4)
    if not len(i1):
        return None
    i0 = i1[0]
    while i0 > 0 and F[i0] > 0.5:
        i0 -= 1
    return i0


def press_series(S, t0, t1, fkp):
    """Per js sample from touch onset to t1-0.3: force, FK travel past touch, lead (FK - delayed sent target)."""
    cs = S["cs"][(S["cs"][:, 0] >= t0) & (S["cs"][:, 0] <= t1)]
    j = S["js"][(S["js"][:, 1] >= t0) & (S["js"][:, 1] <= t1 - 0.3)]
    jc = S["jc"][(S["jc"][:, 0] >= t0 - 0.2) & (S["jc"][:, 0] <= t1)]
    zf = np.array([fkp(r[2:8])[2] for r in j])
    tj = j[:, 1]
    zj = np.array([fkp(r[2:8])[2] for r in jc])
    F = zoh(tj, cs[:, 0], cs[:, 1])
    i0 = touch_index(F)
    if i0 is None:
        return None
    ztg = zoh(tj - INTERP_S, jc[:, 0], zj)
    s = slice(i0, None)
    return dict(F=F[s], fk=(zf[i0] - zf[s]) * 1e3, u=(zf[s] - ztg[s]) * 1e3, t=tj[s] - tj[i0],
                z_touch=zf[i0], t_touch=tj[i0])


def press_fit(P):
    F, fk, u = P["F"], P["fk"], P["u"]
    out = {}
    for nm, X in [("tgt", (fk + u)[:, None]), ("fk", fk[:, None]), ("u", u[:, None])]:
        r2, c = r2fit(X, F)
        out[nm] = (float(r2), float(c[0]))
    r2, c = r2fit(np.c_[fk, u], F)
    out["both"] = (float(r2), float(c[0]), float(c[1]))
    out["Fmax"] = float(F.max())
    out["n"] = int(len(F))
    return out


def lag_fit(S, t0, t1, way, fkp, taus=np.arange(-0.05, 0.30, 0.005)):
    """Delay (s) that best maps the joint-command stream (FK, projected on the move direction) onto encoder FK."""
    jc = S["jc"][(S["jc"][:, 0] >= t0) & (S["jc"][:, 0] <= t1)]
    j = S["js"][(S["js"][:, 1] >= t0) & (S["js"][:, 1] <= t1)]
    sf = np.array([fkp(r[2:8]) for r in j]) @ way
    tf = j[:, 1]
    sjc = np.array([fkp(r[2:8]) for r in jc]) @ way
    adv = np.flatnonzero(np.diff(sjc) > 1e-6)
    ta, tb = jc[adv[0], 0], jc[adv[-1], 0]
    sel = (tf > ta + 2) & (tf < tb - 1)
    e = [np.sqrt(np.mean((sf[sel] - np.interp(tf[sel] - tau, jc[:, 0], sjc)) ** 2)) for tau in taus]
    k = int(np.argmin(e))
    return float(taus[k]), float(e[k] * 1e3)


def stick_stats(S, t0, t1):
    """Per joint: fraction of js samples with no change, median jump (mrad), median |err| before a jump (mrad)."""
    jc = S["jc"][(S["jc"][:, 0] >= t0) & (S["jc"][:, 0] <= t1)]
    j = S["js"][(S["js"][:, 1] >= t0 + 2) & (S["js"][:, 1] <= t1 - 2)]
    out = {}
    for i in range(6):
        q = j[:, 2 + i]
        if np.ptp(q) < 0.01:
            continue
        dq = np.diff(q) * 1e3
        tgt = np.interp(j[:, 1] - INTERP_S, jc[:, 0], jc[:, 2 + i])
        err = (tgt - q) * 1e3
        nz = np.flatnonzero(np.abs(dq) > 0.02)
        out[i] = (float(np.mean(np.abs(dq) <= 0.02)),
                  float(np.median(np.abs(dq[nz]))) if len(nz) else np.nan,
                  float(np.median(np.abs(err[nz]))) if len(nz) else np.nan)
    return out


def rest_errors(S, fkp, t0, t1, min_hold=0.6, settle=0.4):
    """Tool-position distance |FK(last joint command) - FK(encoders)| (mm) at the end of each hold in [t0, t1]
    (a hold: no new joint command for >= min_hold s; sample the last js reading before the next command)."""
    jc = S["jc"][(S["jc"][:, 0] >= t0) & (S["jc"][:, 0] <= t1)]
    js = S["js"]
    out = []
    # consecutive identical commands count as one hold
    change = np.r_[True, np.any(np.abs(np.diff(jc[:, 2:8], axis=0)) > 1e-9, axis=1)]
    idx = np.flatnonzero(change)
    for a, b in zip(idx, np.r_[idx[1:], len(jc)]):
        t_last = jc[b - 1, 0] if b - 1 >= a else jc[a, 0]
        t_next = jc[b, 0] if b < len(jc) else t1
        if t_next - jc[a, 0] < min_hold or t_next - t_last < 0:
            continue
        w = js[(js[:, 1] >= jc[a, 0] + settle) & (js[:, 1] < t_next)]
        if not len(w):
            continue
        q = w[-1, 2:8]
        out.append(float(np.linalg.norm(fkp(jc[a, 2:8]) - fkp(q)) * 1e3))
    return out
