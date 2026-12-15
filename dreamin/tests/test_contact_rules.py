"""Contact-rule parity and scenario tests (Handoff 1.2 / 1.3). Plain asserts; run as a script or with pytest:

    PYTHONPATH=R:R/dreamin python dreamin/tests/test_contact_rules.py

1. numpy vs torch parity, step by step, on closed-loop toy force/position sequences that exercise touch, forced
   retreat, retreat clearing, entering, voluntary back-off and re-touch: `apply_rules_np` / `apply_rules_t`
   (executed action, flags, rule state), `entered_np` / `entered_t` (pre-update state), `limit_action_np` / `limit_action_t`, `f_hat_np` / `f_hat_t`, `f_stop_np` / `f_stop_t`, `hole_latch_np` / `hole_latch_t` (+ `aligned`),
   `apply_cmd_limits_np` / `core.apply_cmd_limits` (scalar and per-row u_cap).
2. Hand-written scenarios for every rule of Handoff 1.3 / 7.4 (two-reading touch, near-seat entered, alignment latch,
   F_hat / F_stop) and the 0.9 mm per-step limit of Handoff 1.2.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

_R = Path(__file__).resolve().parents[2]
for _p in (str(_R), str(_R / "dreamin")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

from blindins import contact_rules as cr
from blindins.core import BOX, apply_cmd_limits

DT = torch.float64


# ----------------------------------------------------------------------------------------------- helpers
XG_FAR = -30.0     # x_g axial far from the seat (near-seat entered off)


def _np_step(a, f, x, st, xg=XG_FAR):
    return cr.apply_rules_np(np.asarray(a, float), float(f), float(x), st, float(xg))


def _toy_sequences(B: int, T: int, seed: int):
    """Closed-loop toy (driven by the numpy rules): face at x = 0, stiffness k, a hole for some rows (no force once
    past the face by > 0.3 mm when the row has a hole and |lat| < 0.5), random policy actions with drift toward +x,
    random voluntary back-offs, random force noise and spikes. Returns per-step (a_raw, f, x) arrays and the numpy
    outputs (a_exec, flags, z_touch, retreating)."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-6.0, -1.0, B)
    lat = rng.uniform(-1.5, 1.5, B)
    k = rng.uniform(3.0, 6.0, B)
    has_hole = rng.random(B) < 0.5
    xg_off = rng.uniform(-9.0, -4.0, B)          # x_g = x + off: near-seat (x_g >= -6) entered occurs in the toy
    sts = [cr.RuleStateNP() for _ in range(B)]
    A = np.zeros((T, B, 6)); F = np.zeros((T, B)); X = np.zeros((T, B))
    AE = np.zeros((T, B, 6)); FL = np.zeros((T, B, 4), bool); Z = np.zeros((T, B)); RT = np.zeros((T, B), bool)
    EN = np.zeros((T, B), bool); XG = np.zeros((T, B)); PD = np.zeros((T, B))
    lead = np.zeros(B)
    for t in range(T):
        a = rng.normal(0.0, 0.6, (B, 6))
        a[:, 0] += 0.4
        back = rng.random(B) < 0.06
        a[back, 0] = -rng.uniform(0.5, 2.0, back.sum())          # voluntary back-off bursts
        a[:, 3:] = rng.uniform(-0.1, 0.1, (B, 3))
        pen = x + lead
        in_hole = has_hole & (np.abs(lat) < 0.5) & (x > 0.3)
        f = np.where((pen > 0) & ~in_hole, k * pen, 0.0) + rng.normal(0.0, 0.25, B)
        spike = rng.random(B) < 0.02
        f[spike] += rng.uniform(1.0, 6.0, spike.sum())
        # exact threshold values now and then
        ex = rng.random(B) < 0.03
        f[ex] = rng.choice([cr.F_TOUCH_N, cr.F_RETREAT_N], ex.sum())
        A[t], F[t], X[t] = a, f, x
        XG[t] = x + xg_off
        for b in range(B):
            EN[t, b] = cr.entered_np(float(x[b]), sts[b], float(XG[t, b]))   # rule state BEFORE the update (F_hat)
            ae, fl = _np_step(cr.limit_action_np(a[b]), f[b], x[b], sts[b], XG[t, b])
            PD[t, b] = sts[b].pend
            AE[t, b] = ae
            FL[t, b] = [fl["touch_set"], fl["entered"], fl["rule1"], fl["rule2"]]
            Z[t, b] = sts[b].z_touch
            RT[t, b] = sts[b].retreating
        # toy plant: x follows the executed axial command with a 1-step lag, lateral drifts with the action
        lead = 0.5 * np.clip(AE[t, :, 0], -0.9, 0.9)
        x = x + 0.7 * AE[t, :, 0] + rng.normal(0.0, 0.02, B)
        lat = np.clip(lat + 0.3 * AE[t, :, 1], -3, 3)
        x = np.where(in_hole, np.minimum(x, 5.0), np.minimum(x, 0.5 + 0.05 * k))   # blocked by the face unless in hole
    return A, F, X, AE, FL, Z, RT, EN, XG, PD


# ----------------------------------------------------------------------------------------------- 1. parity
def test_rules_parity_closed_loop():
    B, T = 64, 300
    A, F, X, AE, FL, Z, RT, EN, XG, PD = _toy_sequences(B, T, seed=7)
    st = cr.init_rule_state_t(B, "cpu")
    st["z_touch"] = st["z_touch"].to(DT)
    st["pend"] = st["pend"].to(DT)
    counts = np.zeros(4, int)
    n_pre_entered = n_near = 0
    for t in range(T):
        xg_t = torch.as_tensor(XG[t], dtype=DT)
        en_t = cr.entered_t(torch.as_tensor(X[t], dtype=DT), st, xg_t).numpy()
        assert np.array_equal(en_t, EN[t]), f"entered helper mismatch at t={t}"
        n_pre_entered += int(en_t.sum())
        a_lim = cr.limit_action_t(torch.as_tensor(A[t], dtype=DT))
        a_ex, fl = cr.apply_rules_t(a_lim, torch.as_tensor(F[t], dtype=DT), torch.as_tensor(X[t], dtype=DT), st, xg_t)
        assert np.allclose(a_ex.numpy(), AE[t], atol=1e-12, rtol=0), f"a_exec mismatch at t={t}"
        fl_t = np.stack([fl["touch_set"].numpy(), fl["entered"].numpy(), fl["rule1"].numpy(), fl["rule2"].numpy()], -1)
        assert np.array_equal(fl_t, FL[t]), f"flag mismatch at t={t}: {np.argwhere(fl_t != FL[t])[:5]}"
        z = st["z_touch"].numpy()
        assert np.array_equal(np.isnan(z), np.isnan(Z[t])) and np.allclose(np.nan_to_num(z), np.nan_to_num(Z[t])), t
        assert np.array_equal(st["retreating"].numpy(), RT[t]), t
        pd = st["pend"].numpy()
        assert np.array_equal(np.isnan(pd), np.isnan(PD[t])) and np.allclose(np.nan_to_num(pd), np.nan_to_num(PD[t])), t
        n_near += int(((XG[t] >= cr.NEAR_SEAT_XG_MM) & (F[t] >= cr.F_TOUCH_N)).sum())
        counts += FL[t].sum(0)
    # the toy really exercised every branch, incl. re-touch after clearing
    touch, entered, r1, r2 = counts
    assert touch > B and entered > 0 and r1 > 0 and r2 > 0 and n_pre_entered > 0 and n_near > 0, counts
    print(f"  parity rules: {B}x{T} steps, touch_set={touch} entered={entered} rule1={r1} rule2={r2} "
          f"entered_helper(pre)={n_pre_entered} near_seat_force_steps={n_near}")


def test_rules_parity_float32():
    """Imagination runs in float32: same toy, inputs cast to float32 in both backends."""
    B, T = 64, 300
    A, F, X, *_rest = _toy_sequences(B, T, seed=11)
    XG = _rest[-2]
    A, F, X, XG = A.astype(np.float32), F.astype(np.float32), X.astype(np.float32), XG.astype(np.float32)
    sts = [cr.RuleStateNP() for _ in range(B)]
    st = cr.init_rule_state_t(B, "cpu")
    mism = 0
    for t in range(T):
        a_ex, fl = cr.apply_rules_t(cr.limit_action_t(torch.as_tensor(A[t])), torch.as_tensor(F[t]), torch.as_tensor(X[t]),
                                    st, torch.as_tensor(XG[t]))
        for b in range(B):
            ae, flb = _np_step(cr.limit_action_np(A[t, b]), F[t, b], X[t, b], sts[b], XG[t, b])
            ok = np.allclose(a_ex[b].numpy(), ae, atol=1e-5) and bool(fl["rule2"][b]) == flb["rule2"] \
                and bool(fl["rule1"][b]) == flb["rule1"] and bool(fl["entered"][b]) == flb["entered"]
            mism += int(not ok)
    assert mism == 0, f"float32 parity mismatches: {mism}"
    print(f"  parity rules float32: 0 mismatches in {B * T} steps")


def test_limit_action_parity():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1.0, (5000, 6)) * rng.uniform(0, 2.5, (5000, 1))
    a[:10, :3] = 0.0
    a_t = cr.limit_action_t(torch.as_tensor(a, dtype=DT)).numpy()
    a_n = np.stack([cr.limit_action_np(r) for r in a])
    assert np.allclose(a_t, a_n, atol=1e-12)
    assert np.all(np.linalg.norm(a_n[:, :3], axis=1) <= cr.TRANS_STEP_MAX_MM + 1e-12)
    assert np.array_equal(a_n[:, 3:], a[:, 3:])                      # rotation untouched by the norm limit
    small = np.linalg.norm(a[:, :3], axis=1) <= cr.TRANS_STEP_MAX_MM
    assert np.array_equal(a_n[small], a[small])                       # below the limit: unchanged
    big = ~small
    cos = np.sum(a_n[big, :3] * a[big, :3], 1) / (np.linalg.norm(a_n[big, :3], axis=1) * np.linalg.norm(a[big, :3], axis=1))
    assert np.allclose(cos, 1.0)                                       # direction kept
    print(f"  parity limit_action: 5000 rows ({big.sum()} scaled)")


def test_f_hat_parity():
    rng = np.random.default_rng(2)
    N = 5000
    x = rng.normal(0, 1, (N, 6)); x[:, 0] = rng.uniform(-25, 2, N)
    cmd = x + rng.normal(0, 1.0, (N, 6))
    pin = rng.choice([14.0, 16.0, 18.0, 20.0], N)
    k = rng.uniform(3, 6, N)
    cmd[:20, 0] = -pin[:20]                                            # c_ax + L = 0 exactly
    cmd[20:40, 0] = 0.0                                                # c_ax = 0 exactly (seat bottom)
    ent = rng.random(N) < 0.3
    al = rng.random(N) < 0.4
    tt = lambda v, d=DT: torch.as_tensor(v, dtype=d)  # noqa: E731
    ft = cr.f_hat_t(tt(x), tt(cmd), tt(pin), tt(k), torch.as_tensor(ent), torch.as_tensor(al)).numpy()
    fn = np.array([cr.f_hat_np(x[i], cmd[i], pin[i], k[i], bool(ent[i]), bool(al[i])) for i in range(N)])
    assert np.allclose(ft, fn, atol=1e-12)
    assert np.all(fn[ent] == 0.0) and np.all(fn >= 0.0) and (fn[~ent] > 0).sum() > 100
    st_t = cr.f_stop_t(tt(cmd), tt(pin), tt(k), torch.as_tensor(al)).numpy()
    st_n = np.array([cr.f_stop_np(cmd[i], pin[i], k[i], bool(al[i])) for i in range(N)])
    assert np.allclose(st_t, st_n, atol=1e-12)
    assert np.allclose(fn[~ent], st_n[~ent], atol=0)                  # f_hat = f_stop * 1[not entered]
    print("  parity f_hat / f_stop: 5000 rows")


def test_hole_latch_parity():
    """hole_latch / aligned numpy vs torch on random crossing trajectories with 1-4 pins (padded to 4, masked)."""
    rng = np.random.default_rng(4)
    B, T, P = 128, 80, 4
    pin = rng.choice([14.0, 16.0, 18.0, 20.0], B)
    npins = rng.integers(1, P + 1, B)
    pins = rng.uniform(-9, 9, (B, P, 2)); pins[..., 1] = rng.uniform(-6, 6, (B, P))
    mask = np.arange(P)[None, :] < npins[:, None]
    pins[~mask] = 0.0
    x = np.zeros((B, 6))
    x[:, 0] = -pin - rng.uniform(0.5, 3.0, B)
    x[:, 1:3] = rng.uniform(-0.8, 0.8, (B, 2))
    x[:, 3:] = rng.uniform(-0.15, 0.15, (B, 3))
    latch_n = np.zeros(B, bool); past_n = x[:, 0] > -pin
    latch_t = torch.zeros(B, dtype=torch.bool); past_t = torch.as_tensor(past_n.copy())
    tt = lambda v: torch.as_tensor(v, dtype=DT)  # noqa: E731
    n_cross = n_al = n_lat = 0
    for t in range(T):
        x[:, 0] += rng.normal(0.15, 0.4, B)                  # wander across the face plane
        x[:, 1:3] += rng.normal(0, 0.12, (B, 2))
        x[:, 3:] += rng.normal(0, 0.01, (B, 3))
        out_n = [cr.hole_latch_np(latch_n[b], past_n[b], x[b], pins[b, :npins[b]], pin[b]) for b in range(B)]
        al_n = np.array([cr.aligned_np(x[b], pins[b, :npins[b]], pin[b]) for b in range(B)])
        lt, pt, bt = cr.hole_latch_t(latch_t, past_t, tt(x), tt(pins), torch.as_tensor(mask), tt(pin))
        assert np.array_equal(cr.aligned_t(tt(x), tt(pins), torch.as_tensor(mask), tt(pin)).numpy(), al_n), t
        ln = np.array([o[0] for o in out_n]); pn = np.array([o[1] for o in out_n]); bn = np.array([o[2] for o in out_n])
        assert np.array_equal(lt.numpy(), ln) and np.array_equal(pt.numpy(), pn) and np.array_equal(bt.numpy(), bn), t
        n_cross += int((pn & ~past_n).sum()); n_lat += int((ln & ~al_n).sum()); n_al += int(al_n.sum())
        latch_n, past_n, latch_t, past_t = ln, pn, lt, pt
    assert n_cross > 50 and n_al > 50 and n_lat > 0, (n_cross, n_al, n_lat)
    print(f"  parity hole_latch: {B}x{T} steps, crossings={n_cross} aligned_now={n_al} latched-while-misaligned={n_lat}")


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
    tt = lambda v: torch.as_tensor(v, dtype=DT)
    for uc in (2.0, u_cap):
        ref = apply_cmd_limits(tt(cmd), tt(a), tt(x), tt(eps), tt(box), tt(uc) if isinstance(uc, np.ndarray) else uc).numpy()
        got = np.stack([cr.apply_cmd_limits_np(cmd[i], a[i], x[i], eps[i], box,
                                                float(uc[i]) if isinstance(uc, np.ndarray) else uc) for i in range(N)])
        assert np.allclose(ref, got, atol=1e-9), np.abs(ref - got).max()
    print("  parity apply_cmd_limits: 4000 rows x {scalar, per-row} u_cap")


# ----------------------------------------------------------------------------------------------- 2. scenarios
A_FULL = np.array([0.5, 0.4, -0.3, 0.05, -0.05, 0.02])
NAN = float("nan")


def _touch2(st, x0, x1, f=1.2):
    """Register a touch with two consecutive >= 1 N readings (z_touch = x0)."""
    _np_step(A_FULL, f, x0, st)
    _, fl = _np_step(A_FULL, f, x1, st)
    assert fl["touch_set"] and st.z_touch == x0
    return fl


def test_two_reading_touch():
    st = cr.RuleStateNP()
    a, fl = _np_step(A_FULL, 1.2, 0.0, st)                    # single 1.2 N reading: no touch, but rule 1 acts
    assert not fl["touch_set"] and math.isnan(st.z_touch) and st.pend == 0.0 and fl["rule1"]
    a, fl = _np_step(A_FULL, 0.4, 0.1, st)                    # next reading low: pending touch dropped
    assert not fl["touch_set"] and math.isnan(st.z_touch) and math.isnan(st.pend) and np.array_equal(a, A_FULL)
    a, fl = _np_step(A_FULL, 1.2, 0.3, st)                    # two consecutive >= 1 N readings ...
    assert not fl["touch_set"] and math.isnan(st.z_touch)
    a, fl = _np_step(A_FULL, 1.6, 0.5, st)                    # ... set z_touch at the FIRST position
    assert fl["touch_set"] and st.z_touch == 0.3 and fl["rule1"] and not fl["rule2"]
    a, fl = _np_step(A_FULL, 1.6, 0.6, st)                    # already set: unchanged
    assert not fl["touch_set"] and st.z_touch == 0.3


def test_single_strong_reading_touch():
    st = cr.RuleStateNP()
    a, fl = _np_step(A_FULL, 3.5, 0.0, st)                    # single 3.5 N reading: z_touch at once + retreat
    assert fl["touch_set"] and st.z_touch == 0.0 and fl["rule2"] and a[0] == -0.9 and np.all(a[1:] == 0)
    st = cr.RuleStateNP()
    _np_step(A_FULL, 1.1, -0.4, st)                           # pending 1 N reading, then 3.5 N: two readings win
    a, fl = _np_step(A_FULL, 3.5, 0.0, st)
    assert fl["touch_set"] and st.z_touch == -0.4 and fl["rule2"]


def test_rule1_no_sliding():
    st = cr.RuleStateNP()
    a, fl = _np_step(A_FULL, 0.99, -1.0, st)                  # below 1 N: untouched
    assert np.array_equal(a, A_FULL) and not fl["rule1"] and math.isnan(st.z_touch)
    a, fl = _np_step(A_FULL, 1.0, -1.0, st)                   # exactly 1 N: axial only (touch pending)
    assert fl["rule1"] and not fl["rule2"] and a[0] == A_FULL[0] and np.all(a[1:] == 0.0)
    a, fl = _np_step(A_FULL, 2.5, -0.5, st)                   # 2nd reading: touch at -1.0, still axial only
    assert fl["touch_set"] and fl["rule1"] and st.z_touch == -1.0 and np.all(a[1:] == 0.0)
    a, fl = _np_step(A_FULL, 0.2, -0.5, st)                   # force gone: policy action passes (z still set)
    assert np.array_equal(a, A_FULL) and not fl["rule1"] and st.z_touch == -1.0


def test_rule2_forced_retreat_and_clear():
    st = cr.RuleStateNP()
    _touch2(st, 0.0, 0.0)                                     # touch at z = 0
    a, fl = _np_step(A_FULL, 3.0, 0.8, st)                    # exactly 3 N, advance 0.8 < 2: retreat
    assert fl["rule2"] and not fl["rule1"] and st.retreating
    assert np.array_equal(a, np.array([-cr.RETREAT_STEP_MM, 0, 0, 0, 0, 0]))
    for x in (0.0, -0.9, -1.49):                              # force gone, still above z - 1.5: keep retreating
        a, fl = _np_step(A_FULL, 0.0, x, st)
        assert fl["rule2"] and a[0] == -0.9 and np.all(a[1:] == 0)
    a, fl = _np_step(A_FULL, 0.0, -1.5, st)                   # x <= z - 1.5 (equality): cleared, policy resumes
    assert not fl["rule2"] and not st.retreating and math.isnan(st.z_touch) and np.array_equal(a, A_FULL)
    _touch2(st, 0.3, 0.35, f=1.1)                             # new approach: new z_touch at the new contact


def test_entered_releases_rules():
    st = cr.RuleStateNP()
    _touch2(st, 0.0, 0.0)                                     # touch at z = 0
    a, fl = _np_step(A_FULL, 2.0, 1.99, st)                   # advance 1.99 < 2: rule 1
    assert fl["rule1"] and not fl["entered"]
    a, fl = _np_step(A_FULL, 2.0, 2.0, st)                    # advance exactly 2: entered -> full action
    assert fl["entered"] and not fl["rule1"] and not fl["rule2"] and np.array_equal(a, A_FULL)
    a, fl = _np_step(A_FULL, 8.0, 3.0, st)                    # entered: even >= 3 N does not force a retreat
    assert fl["entered"] and not fl["rule2"] and np.array_equal(a, A_FULL)
    a, fl = _np_step(A_FULL, 2.0, 1.0, st)                    # backed out to advance 1 (< 2): not entered any more
    assert not fl["entered"] and fl["rule1"]


def test_near_seat_entered():
    """HANDOFF 7.4: x_g axial >= -6 mm counts as entered -> no rule fires there, whatever the force."""
    st = cr.RuleStateNP()
    a, fl = _np_step(A_FULL, 8.0, 0.0, st, xg=-6.0)           # exactly -6: entered
    assert fl["entered"] and not fl["rule1"] and not fl["rule2"] and np.array_equal(a, A_FULL)
    a, fl = _np_step(A_FULL, 2.0, 0.1, st, xg=-2.0)
    assert fl["entered"] and not fl["rule1"] and np.array_equal(a, A_FULL)
    assert cr.entered_np(0.1, st, -6.0) and not cr.entered_np(0.1, cr.RuleStateNP(), -6.01)
    st = cr.RuleStateNP()
    a, fl = _np_step(A_FULL, 8.0, 0.0, st, xg=-6.01)          # just in front of the near-seat zone: retreat
    assert not fl["entered"] and fl["rule2"] and a[0] == -0.9


def test_voluntary_backoff_resets_touch():
    st = cr.RuleStateNP()
    _touch2(st, -0.2, -0.15, f=1.5)                           # touch at z = -0.2
    a, fl = _np_step(A_FULL, 0.0, -1.0, st)                   # policy backs off a bit: z kept
    assert st.z_touch == -0.2 and not fl["rule2"]
    a, fl = _np_step(A_FULL, 0.0, -1.7, st)                   # back-off to z - 1.5: approach over, z reset
    assert math.isnan(st.z_touch) and not st.retreating and np.array_equal(a, A_FULL)
    _touch2(st, 0.4, 0.45, f=1.0)                             # next approach touches deeper: new reference


def test_order_limit_then_rules():
    """PiperEpisode / imagination order: 0.9 mm norm limit first, then the rules (retreat step is exactly -0.9)."""
    st = cr.RuleStateNP()
    a_big = np.array([2.0, 2.0, 1.0, 0.2, 0.0, 0.0])
    a_lim = cr.limit_action_np(a_big)
    assert abs(np.linalg.norm(a_lim[:3]) - 0.9) < 1e-12 and a_lim[3] == 0.2   # rot: per-axis clip is the policy's
    a, fl = cr.apply_rules_np(a_lim, 1.5, 0.0, st, XG_FAR)
    assert fl["rule1"] and a[0] == a_lim[0] and np.all(a[1:] == 0)
    a, fl = cr.apply_rules_np(a_lim, 3.5, 0.1, st, XG_FAR)
    assert fl["rule2"] and a[0] == -0.9 and np.linalg.norm(a[:3]) <= cr.TRANS_STEP_MAX_MM


def test_f_hat_definition():
    """Section 7.4: F_hat = k * max(0, c_ax - z_block) * 1[not entered], z_block = -L (face) or 0 (aligned)."""
    x = np.array([-15.0, 0, 0, 0, 0, 0]); cmd = x.copy(); cmd[0] = -13.5
    assert cr.f_hat_np(x, cmd, 16.0, 4.0, False, False) == 4.0 * 2.5   # 2.5 mm past the face
    assert cr.f_hat_np(x, cmd, 13.5, 4.0, False, False) == 0.0         # command at the face
    assert cr.f_hat_np(x, cmd, 12.0, 4.0, False, False) == 0.0         # short of the face: 0, never negative
    assert cr.f_hat_np(x, cmd, 16.0, 4.0, True, False) == 0.0          # entered: 0
    assert cr.f_hat_np(x, cmd, 16.0, 4.0, False, True) == 0.0          # aligned: blocks only at the bottom (c=0)
    c2 = x.copy(); c2[0] = 1.5
    assert cr.f_hat_np(x, c2, 16.0, 4.0, False, True) == 6.0
    assert cr.f_stop_np(c2, 16.0, 4.0, True) == 6.0                    # stop force: no entered factor
    assert cr.f_hat_np(x, c2, 16.0, 4.0, True, True) == 0.0 and cr.f_stop_np(cmd, 16.0, 4.0, False) == 10.0


def test_hole_latch_scenario():
    """Answer A: alignment judged at the face crossing, kept while past, reset when the tips go back in front."""
    pins, L = np.array([[0.0, 0.0]]), 16.0
    X = lambda ax, y: np.array([ax, y, 0.0, 0.0, 0.0, 0.0])  # noqa: E731
    latch, past, bb = cr.hole_latch_np(False, False, X(-16.5, 0.3), pins, L)
    assert not past and not latch and bb                               # in front, currently aligned
    latch, past, bb = cr.hole_latch_np(latch, past, X(-15.8, 0.3), pins, L)
    assert past and latch and bb                                       # crossing while aligned -> latched
    for y in (0.9, 1.2, 2.0):                                            # lateral reading grows while past: kept
        latch, past, bb = cr.hole_latch_np(latch, past, X(-15.0, y), pins, L)
        assert past and latch and bb and not cr.aligned_np(X(-15.0, y), pins, L)
    latch, past, bb = cr.hole_latch_np(latch, past, X(-16.2, 1.0), pins, L)
    assert not past and not latch and not bb                           # back in front: current alignment (off)
    latch, past, bb = cr.hole_latch_np(latch, past, X(-15.9, 1.0), pins, L)
    assert past and not latch and not bb                               # crossed misaligned: face blocks
    latch, past, bb = cr.hole_latch_np(latch, past, X(-15.5, 0.0), pins, L)
    assert past and not latch and not bb                               # becoming aligned while past: still face
    # tilt about z moves a pin tip laterally: lever = pin length
    assert cr.aligned_np(np.array([-20.0, 0, 0, 0, 0, 0.4]), np.array([[5.0, 0.0]]), L)
    assert not cr.aligned_np(np.array([-20.0, 0, 0, 0, 0, 1.0]), np.array([[5.0, 0.0]]), L)


def test_entered_helper():
    st = cr.RuleStateNP()
    assert not cr.entered_np(5.0, st, XG_FAR)                  # no touch yet
    _touch2(st, 0.0, 0.0)
    assert not cr.entered_np(1.99, st, XG_FAR) and cr.entered_np(2.0, st, XG_FAR)
    stt = cr.init_rule_state_t(4, "cpu")
    stt["z_touch"] = torch.tensor([float("nan"), 0.0, 0.0, float("nan")])
    got = cr.entered_t(torch.tensor([5.0, 1.99, 2.0, 0.0]), stt, torch.tensor([-30.0, -30.0, -30.0, -6.0])).tolist()
    assert got == [False, False, True, True]


def test_constants():
    assert (cr.F_TOUCH_N, cr.F_RETREAT_N, cr.ENTER_MM, cr.RETREAT_CLEAR_MM, cr.RETREAT_STEP_MM) == (1.0, 3.0, 2.0, 1.5, 0.9)
    assert cr.TRANS_STEP_MAX_MM == 0.9 and cr.F_STOP_N == 14.7 and cr.STRICT_HOLD_STEPS == 10


def main() -> int:
    tests = [(k, v) for k, v in globals().items() if k.startswith("test_") and callable(v)]
    fails = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except AssertionError as e:
            fails += 1
            print(f"FAIL {name}: {e}")
    print(f"{len(tests) - fails}/{len(tests)} passed")
    return int(fails > 0)


if __name__ == "__main__":
    sys.exit(main())
