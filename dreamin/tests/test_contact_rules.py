"""Contact-rule parity and scenario tests (Handoff 1.2 / 1.3). Plain asserts; run as a script or with pytest:

    PYTHONPATH=R:R/dreamin python dreamin/tests/test_contact_rules.py

1. numpy vs torch parity, step by step, on closed-loop toy force/position sequences that exercise touch, forced
   retreat, retreat clearing, entering, voluntary back-off and re-touch: `apply_rules_np` / `apply_rules_t`
   (executed action, flags, rule state), `entered_np` / `entered_t` (pre-update state), `limit_action_np` / `limit_action_t`, `f_hat_np` / `f_hat_t`,
   `apply_cmd_limits_np` / `core.apply_cmd_limits` (scalar and per-row u_cap).
2. Hand-written scenarios for every rule of Handoff 1.3 and the 0.9 mm per-step limit of Handoff 1.2.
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
def _np_step(a, f, x, st):
    return cr.apply_rules_np(np.asarray(a, float), float(f), float(x), st)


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
    sts = [cr.RuleStateNP() for _ in range(B)]
    A = np.zeros((T, B, 6)); F = np.zeros((T, B)); X = np.zeros((T, B))
    AE = np.zeros((T, B, 6)); FL = np.zeros((T, B, 4), bool); Z = np.zeros((T, B)); RT = np.zeros((T, B), bool)
    EN = np.zeros((T, B), bool)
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
        for b in range(B):
            EN[t, b] = cr.entered_np(float(x[b]), sts[b])          # rule state BEFORE this step's update (F_hat)
            ae, fl = _np_step(cr.limit_action_np(a[b]), f[b], x[b], sts[b])
            AE[t, b] = ae
            FL[t, b] = [fl["touch_set"], fl["entered"], fl["rule1"], fl["rule2"]]
            Z[t, b] = sts[b].z_touch
            RT[t, b] = sts[b].retreating
        # toy plant: x follows the executed axial command with a 1-step lag, lateral drifts with the action
        lead = 0.5 * np.clip(AE[t, :, 0], -0.9, 0.9)
        x = x + 0.7 * AE[t, :, 0] + rng.normal(0.0, 0.02, B)
        lat = np.clip(lat + 0.3 * AE[t, :, 1], -3, 3)
        x = np.where(in_hole, np.minimum(x, 5.0), np.minimum(x, 0.5 + 0.05 * k))   # blocked by the face unless in hole
    return A, F, X, AE, FL, Z, RT, EN


# ----------------------------------------------------------------------------------------------- 1. parity
def test_rules_parity_closed_loop():
    B, T = 64, 300
    A, F, X, AE, FL, Z, RT, EN = _toy_sequences(B, T, seed=7)
    st = cr.init_rule_state_t(B, "cpu")
    st["z_touch"] = st["z_touch"].to(DT)
    counts = np.zeros(4, int)
    n_pre_entered = 0
    for t in range(T):
        en_t = cr.entered_t(torch.as_tensor(X[t], dtype=DT), st).numpy()
        assert np.array_equal(en_t, EN[t]), f"entered helper mismatch at t={t}"
        n_pre_entered += int(en_t.sum())
        a_lim = cr.limit_action_t(torch.as_tensor(A[t], dtype=DT))
        a_ex, fl = cr.apply_rules_t(a_lim, torch.as_tensor(F[t], dtype=DT), torch.as_tensor(X[t], dtype=DT), st)
        assert np.allclose(a_ex.numpy(), AE[t], atol=1e-12, rtol=0), f"a_exec mismatch at t={t}"
        fl_t = np.stack([fl["touch_set"].numpy(), fl["entered"].numpy(), fl["rule1"].numpy(), fl["rule2"].numpy()], -1)
        assert np.array_equal(fl_t, FL[t]), f"flag mismatch at t={t}: {np.argwhere(fl_t != FL[t])[:5]}"
        z = st["z_touch"].numpy()
        assert np.array_equal(np.isnan(z), np.isnan(Z[t])) and np.allclose(np.nan_to_num(z), np.nan_to_num(Z[t])), t
        assert np.array_equal(st["retreating"].numpy(), RT[t]), t
        counts += FL[t].sum(0)
    # the toy really exercised every branch, incl. re-touch after clearing
    touch, entered, r1, r2 = counts
    assert touch > B and entered > 0 and r1 > 0 and r2 > 0 and n_pre_entered > 0, counts
    print(f"  parity rules: {B}x{T} steps, touch_set={touch} entered={entered} rule1={r1} rule2={r2} "
          f"entered_helper(pre)={n_pre_entered}")


def test_rules_parity_float32():
    """Imagination runs in float32: same toy, inputs cast to float32 in both backends."""
    B, T = 64, 300
    A, F, X, *_ = _toy_sequences(B, T, seed=11)
    A, F, X = A.astype(np.float32), F.astype(np.float32), X.astype(np.float32)
    sts = [cr.RuleStateNP() for _ in range(B)]
    st = cr.init_rule_state_t(B, "cpu")
    mism = 0
    for t in range(T):
        a_ex, fl = cr.apply_rules_t(cr.limit_action_t(torch.as_tensor(A[t])), torch.as_tensor(F[t]), torch.as_tensor(X[t]), st)
        for b in range(B):
            ae, flb = _np_step(cr.limit_action_np(A[t, b]), F[t, b], X[t, b], sts[b])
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
    ent = rng.random(N) < 0.3
    ft = cr.f_hat_t(torch.as_tensor(x, dtype=DT), torch.as_tensor(cmd, dtype=DT), torch.as_tensor(pin, dtype=DT),
                    torch.as_tensor(k, dtype=DT), torch.as_tensor(ent)).numpy()
    fn = np.array([cr.f_hat_np(x[i], cmd[i], pin[i], k[i], bool(ent[i])) for i in range(N)])
    assert np.allclose(ft, fn, atol=1e-12)
    assert np.all(fn[ent] == 0.0) and np.all(fn >= 0.0) and (fn[~ent] > 0).sum() > 100
    print("  parity f_hat: 5000 rows")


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


def test_rule1_no_sliding():
    st = cr.RuleStateNP()
    a, fl = _np_step(A_FULL, 0.99, -1.0, st)                  # below 1 N: untouched
    assert np.array_equal(a, A_FULL) and not fl["rule1"] and math.isnan(st.z_touch)
    a, fl = _np_step(A_FULL, 1.0, -1.0, st)                   # exactly 1 N: touch, axial only
    assert fl["touch_set"] and fl["rule1"] and not fl["rule2"] and st.z_touch == -1.0
    assert a[0] == A_FULL[0] and np.all(a[1:] == 0.0)
    a, fl = _np_step(A_FULL, 2.5, -0.5, st)                   # still touching, not entered: axial only, z kept
    assert fl["rule1"] and not fl["touch_set"] and st.z_touch == -1.0 and np.all(a[1:] == 0.0)
    a, fl = _np_step(A_FULL, 0.2, -0.5, st)                   # force gone: policy action passes (z still set)
    assert np.array_equal(a, A_FULL) and not fl["rule1"] and st.z_touch == -1.0


def test_rule2_forced_retreat_and_clear():
    st = cr.RuleStateNP()
    _np_step(A_FULL, 1.2, 0.0, st)                            # touch at z = 0
    a, fl = _np_step(A_FULL, 3.0, 0.8, st)                    # exactly 3 N, advance 0.8 < 2: retreat
    assert fl["rule2"] and not fl["rule1"] and st.retreating
    assert np.array_equal(a, np.array([-cr.RETREAT_STEP_MM, 0, 0, 0, 0, 0]))
    for x in (0.0, -0.9, -1.49):                              # force gone, still above z - 1.5: keep retreating
        a, fl = _np_step(A_FULL, 0.0, x, st)
        assert fl["rule2"] and a[0] == -0.9 and np.all(a[1:] == 0)
    a, fl = _np_step(A_FULL, 0.0, -1.5, st)                   # x <= z - 1.5 (equality): cleared, policy resumes
    assert not fl["rule2"] and not st.retreating and math.isnan(st.z_touch) and np.array_equal(a, A_FULL)
    a, fl = _np_step(A_FULL, 1.1, 0.3, st)                    # new approach: new z_touch at the new contact
    assert fl["touch_set"] and st.z_touch == 0.3 and fl["rule1"]


def test_rule2_retreat_from_first_touch():
    st = cr.RuleStateNP()
    a, fl = _np_step(A_FULL, 5.0, 0.0, st)                    # first reading already >= 3 N: touch + retreat same step
    assert fl["touch_set"] and fl["rule2"] and a[0] == -0.9 and st.z_touch == 0.0


def test_entered_releases_rules():
    st = cr.RuleStateNP()
    _np_step(A_FULL, 1.0, 0.0, st)                            # touch at z = 0
    a, fl = _np_step(A_FULL, 2.0, 1.99, st)                   # advance 1.99 < 2: rule 1
    assert fl["rule1"] and not fl["entered"]
    a, fl = _np_step(A_FULL, 2.0, 2.0, st)                    # advance exactly 2: entered -> full action
    assert fl["entered"] and not fl["rule1"] and not fl["rule2"] and np.array_equal(a, A_FULL)
    a, fl = _np_step(A_FULL, 8.0, 3.0, st)                    # entered: even >= 3 N does not force a retreat
    assert fl["entered"] and not fl["rule2"] and np.array_equal(a, A_FULL)
    a, fl = _np_step(A_FULL, 2.0, 1.0, st)                    # backed out to advance 1 (< 2): not entered any more
    assert not fl["entered"] and fl["rule1"]


def test_voluntary_backoff_resets_touch():
    st = cr.RuleStateNP()
    _np_step(A_FULL, 1.5, -0.2, st)                           # touch at z = -0.2
    a, fl = _np_step(A_FULL, 0.0, -1.0, st)                   # policy backs off a bit: z kept
    assert st.z_touch == -0.2 and not fl["rule2"]
    a, fl = _np_step(A_FULL, 0.0, -1.7, st)                   # back-off to z - 1.5: approach over, z reset
    assert math.isnan(st.z_touch) and not st.retreating and np.array_equal(a, A_FULL)
    a, fl = _np_step(A_FULL, 1.0, 0.4, st)                    # next approach touches deeper: new reference
    assert fl["touch_set"] and st.z_touch == 0.4


def test_order_limit_then_rules():
    """PiperEpisode / imagination order: 0.9 mm norm limit first, then the rules (retreat step is exactly -0.9)."""
    st = cr.RuleStateNP()
    a_big = np.array([2.0, 2.0, 1.0, 0.2, 0.0, 0.0])
    a_lim = cr.limit_action_np(a_big)
    assert abs(np.linalg.norm(a_lim[:3]) - 0.9) < 1e-12 and a_lim[3] == 0.2   # rot: per-axis clip is the policy's
    a, fl = cr.apply_rules_np(a_lim, 1.5, 0.0, st)
    assert fl["rule1"] and a[0] == a_lim[0] and np.all(a[1:] == 0)
    a, fl = cr.apply_rules_np(a_lim, 3.5, 0.1, st)
    assert fl["rule2"] and a[0] == -0.9 and np.linalg.norm(a[:3]) <= cr.TRANS_STEP_MAX_MM


def test_f_hat_definition():
    """Handoff Section 7: F_hat = k_ep * max(0, c_ax + L) * 1[not entered] (command travel past the face)."""
    x = np.array([-15.0, 0, 0, 0, 0, 0]); cmd = x.copy(); cmd[0] = -13.5
    assert cr.f_hat_np(x, cmd, 16.0, 4.0, False) == 4.0 * 2.5  # c_ax + L = 2.5 mm past the face
    assert cr.f_hat_np(x, cmd, 13.5, 4.0, False) == 0.0        # command exactly at the face
    assert cr.f_hat_np(x, cmd, 12.0, 4.0, False) == 0.0        # command short of the face: 0, never negative
    assert cr.f_hat_np(x, cmd, 16.0, 4.0, True) == 0.0         # entered: no face force
    x2 = np.array([-20.0, 0, 0, 0, 0, 0])                      # x itself does not enter the formula
    assert cr.f_hat_np(x2, cmd, 16.0, 4.0, False) == 4.0 * 2.5


def test_entered_helper():
    st = cr.RuleStateNP()
    assert not cr.entered_np(5.0, st)                          # no touch yet
    _np_step(A_FULL, 1.0, 0.0, st)
    assert not cr.entered_np(1.99, st) and cr.entered_np(2.0, st)
    stt = cr.init_rule_state_t(3, "cpu")
    stt["z_touch"] = torch.tensor([float("nan"), 0.0, 0.0])
    assert cr.entered_t(torch.tensor([5.0, 1.99, 2.0]), stt).tolist() == [False, False, True]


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
