"""Contact-rule and force-agreement tests (HANDOFF 9.1 / 9.5). Plain asserts; run as a script or with pytest:

    PYTHONPATH=R:R/dreamin python dreamin/tests/test_contact_rules.py

1. numpy vs torch parity, step by step, on a random closed-loop toy (face, holes, noise, spikes) that exercises R1,
   R2 retreats, retreat end and re-trigger after the retreat: `apply_rules_np` / `apply_rules_t` (executed action,
   flags, rule state), float64 and float32; `limit_action_np` / `limit_action_t`; `apply_cmd_limits_np` /
   `core.apply_cmd_limits`.
2. Hand-written scenarios: R1 only when not retreating, no new R2 while retreating, retreat end at 1.5 mm, re-trigger,
   thresholds, order limit -> rules.
3. `force_agreement`: exact / +-tol matching, sequence boundaries, merge, empty denominators.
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

from blindins import contact_rules as cr
from blindins.core import BOX, apply_cmd_limits
from blindins.force_agreement import agreement_rates, merge_agreement, rule_fire_agreement

DT = torch.float64


# ----------------------------------------------------------------------------------------------- toy
def _toy_sequences(B: int, T: int, seed: int):
    """Closed-loop toy driven by the numpy rules: face at x = 0 with stiffness k, a hole for half the rows (no force
    once past the face when |lat| < 0.5), random policy actions drifting toward +x, force noise, spikes and exact
    threshold values. Returns the per-step inputs (A, F, X) and the numpy outputs (AE, FL, RT, XE)."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-6.0, -1.0, B)
    lat = rng.uniform(-1.5, 1.5, B)
    k = rng.uniform(3.0, 6.0, B)
    has_hole = rng.random(B) < 0.5
    sts = [cr.RuleStateNP() for _ in range(B)]
    A = np.zeros((T, B, 6)); F = np.zeros((T, B)); X = np.zeros((T, B))
    AE = np.zeros((T, B, 6)); FL = np.zeros((T, B, 3), bool); RT = np.zeros((T, B), bool); XE = np.zeros((T, B))
    for t in range(T):
        a = rng.normal(0.0, 0.6, (B, 6))
        a[:, 0] += 0.4
        a[:, 3:] = rng.uniform(-0.1, 0.1, (B, 3))
        in_hole = has_hole & (np.abs(lat) < 0.5)
        f = np.where((x > 0) & ~in_hole, k * x, 0.0) + rng.normal(0.0, 0.25, B)
        spike = rng.random(B) < 0.02
        f[spike] += rng.uniform(1.0, 6.0, spike.sum())
        ex = rng.random(B) < 0.03
        f[ex] = rng.choice([cr.F_R1_N, cr.F_R2_N], ex.sum())
        A[t], F[t], X[t] = a, f, x
        for b in range(B):
            ae, fl = cr.apply_rules_np(cr.limit_action_np(a[b]), float(f[b]), float(x[b]), sts[b])
            AE[t, b] = ae
            FL[t, b] = [fl["rule1"], fl["rule2"], fl["r2_fire"]]
            RT[t, b], XE[t, b] = sts[b].retreating, sts[b].x_end
        x = x + 0.8 * AE[t, :, 0] + rng.normal(0.0, 0.02, B)
        lat = np.clip(lat + 0.3 * AE[t, :, 1], -3, 3)
        x = np.where(in_hole, np.minimum(x, 8.0), np.minimum(x, 0.4 + 0.08 * k))   # blocked by the face unless in hole
    return A, F, X, AE, FL, RT, XE


# ----------------------------------------------------------------------------------------------- 1. parity
def test_rules_parity_closed_loop():
    B, T = 64, 300
    A, F, X, AE, FL, RT, XE = _toy_sequences(B, T, seed=7)
    st = cr.init_rule_state_t(B, "cpu")
    st["x_end"] = st["x_end"].to(DT)
    for t in range(T):
        a_ex, fl = cr.apply_rules_t(cr.limit_action_t(torch.as_tensor(A[t], dtype=DT)), torch.as_tensor(F[t], dtype=DT),
                                    torch.as_tensor(X[t], dtype=DT), st)
        assert np.allclose(a_ex.numpy(), AE[t], atol=1e-12, rtol=0), f"a_exec mismatch at t={t}"
        fl_t = np.stack([fl["rule1"].numpy(), fl["rule2"].numpy(), fl["r2_fire"].numpy()], -1)
        assert np.array_equal(fl_t, FL[t]), f"flag mismatch at t={t}: {np.argwhere(fl_t != FL[t])[:5]}"
        assert np.array_equal(st["retreating"].numpy(), RT[t]), t
        xe = st["x_end"].numpy()
        assert np.array_equal(np.isnan(xe), np.isnan(XE[t])) and np.allclose(np.nan_to_num(xe), np.nan_to_num(XE[t])), t
    r1, r2, fire = FL[..., 0], FL[..., 1], FL[..., 2]
    ends = RT[:-1] & ~RT[1:] & ~fire[1:]                       # retreat over, no immediate re-fire
    refire_after_end = (RT[:-1] & fire[1:]).sum()              # retreat cleared and re-triggered on the same step
    fires_per_row = fire.sum(0)
    assert not (r1 & r2).any()                                 # R1 only when not retreating
    assert not (fire[1:] & RT[:-1] & (X[1:] > XE[:-1])).any()  # no new R2 while still retreating
    assert r1.sum() > 0 and fire.sum() > B and ends.sum() > 0 and (fires_per_row >= 2).sum() > 0, \
        (r1.sum(), fire.sum(), ends.sum(), fires_per_row.max())
    print(f"  parity rules: {B}x{T} steps, rule1={int(r1.sum())} rule2={int(r2.sum())} r2_fire={int(fire.sum())} "
          f"retreat_ends={int(ends.sum())} refire_on_end={int(refire_after_end)} rows_refired={int((fires_per_row >= 2).sum())}")


def test_rules_parity_float32():
    """Imagination runs in float32: same toy, inputs cast to float32 in both backends."""
    B, T = 64, 300
    A, F, X, *_ = _toy_sequences(B, T, seed=11)
    A, F, X = A.astype(np.float32), F.astype(np.float32), X.astype(np.float32)
    sts = [cr.RuleStateNP() for _ in range(B)]
    st = cr.init_rule_state_t(B, "cpu")
    mism = 0
    for t in range(T):
        a_ex, fl = cr.apply_rules_t(cr.limit_action_t(torch.as_tensor(A[t])), torch.as_tensor(F[t]),
                                    torch.as_tensor(X[t]), st)
        for b in range(B):
            ae, flb = cr.apply_rules_np(cr.limit_action_np(A[t, b]), float(F[t, b]), float(X[t, b]), sts[b])
            ok = np.allclose(a_ex[b].numpy(), ae, atol=1e-5) and all(bool(fl[k][b]) == flb[k] for k in flb)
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
        got = np.stack([cr.apply_cmd_limits_np(cmd[i], a[i], x[i], eps[i], box,
                                                float(uc[i]) if isinstance(uc, np.ndarray) else uc) for i in range(N)])
        assert np.allclose(ref, got, atol=1e-9), np.abs(ref - got).max()
        lead = got - x
        assert np.all(np.linalg.norm(lead, axis=1) <= (uc if np.isscalar(uc) else uc) + 1e-9)
    print("  parity apply_cmd_limits: 4000 rows x {scalar, per-row} u_cap")


# ----------------------------------------------------------------------------------------------- 2. scenarios
A_FULL = np.array([0.5, 0.4, -0.3, 0.05, -0.05, 0.02])
RETREAT = np.array([-cr.RETREAT_STEP_MM, 0, 0, 0, 0, 0])


def _step(st, f, x, a=A_FULL):
    return cr.apply_rules_np(a, f, x, st)


def test_free_and_rule1():
    st = cr.RuleStateNP()
    a, fl = _step(st, 0.999, -3.0)
    assert np.array_equal(a, A_FULL) and fl == {"rule1": False, "rule2": False, "r2_fire": False}
    a, fl = _step(st, cr.F_R1_N, -3.0)                                 # exactly 1 N -> R1
    assert np.array_equal(a, np.r_[A_FULL[0], np.zeros(5)]) and fl["rule1"] and not fl["rule2"]
    a, fl = _step(st, 2.99, -3.0)
    assert fl["rule1"] and not fl["r2_fire"] and not st.retreating


def test_rule2_retreat_end_and_retrigger():
    st = cr.RuleStateNP()
    a, fl = _step(st, cr.F_R2_N, 1.0)                                  # exactly 3 N -> R2 fires
    assert fl == {"rule1": False, "rule2": True, "r2_fire": True} and np.array_equal(a, RETREAT)
    assert st.retreating and st.x_end == 1.0 - cr.RETREAT_CLEAR_MM
    # while retreating: no new R2 trigger (x_end unchanged), no R1, actions overridden, whatever the force
    for x, f in ((0.5, 10.0), (0.0, 1.5), (-0.4, 0.0), (-0.49, 5.0)):
        a, fl = _step(st, f, x)
        assert fl == {"rule1": False, "rule2": True, "r2_fire": False} and np.array_equal(a, RETREAT), (x, f, fl)
        assert st.x_end == -0.5
    # 1.5 mm behind the R2 position: the policy resumes (R1 applies again if F >= 1 N)
    a, fl = _step(st, 1.2, -0.5)
    assert not st.retreating and fl == {"rule1": True, "rule2": False, "r2_fire": False}
    assert np.array_equal(a, np.r_[A_FULL[0], np.zeros(5)])
    a, fl = _step(st, 0.2, -0.3)
    assert np.array_equal(a, A_FULL) and not any(fl.values())
    # re-trigger after the retreat, with a new end position
    a, fl = _step(st, 4.0, 0.7)
    assert fl["r2_fire"] and st.x_end == 0.7 - cr.RETREAT_CLEAR_MM
    # retreat end and a new trigger on the same step: the new R2 fires at once
    a, fl = _step(st, 3.5, -0.9)
    assert fl["r2_fire"] and st.retreating and st.x_end == -0.9 - cr.RETREAT_CLEAR_MM and np.array_equal(a, RETREAT)


def test_rules_torch_scenario():
    """The same scenario batched in torch (each row one step of the numpy sequence above is covered by the parity
    test; here: retreat end and re-trigger on the same step, and no re-trigger while retreating)."""
    st = cr.init_rule_state_t(3, "cpu")
    st["x_end"] = st["x_end"].to(DT)
    a = torch.as_tensor(np.tile(A_FULL, (3, 1)), dtype=DT)
    _, fl = cr.apply_rules_t(a, torch.tensor([3.0, 1.0, 0.5], dtype=DT), torch.tensor([1.0, 1.0, 1.0], dtype=DT), st)
    assert fl["r2_fire"].tolist() == [True, False, False] and fl["rule1"].tolist() == [False, True, False]
    _, fl = cr.apply_rules_t(a, torch.tensor([9.0, 0.0, 0.0], dtype=DT), torch.tensor([0.0, 1.0, 1.0], dtype=DT), st)
    assert fl["r2_fire"].tolist() == [False, False, False] and fl["rule2"].tolist() == [True, False, False]
    a_ex, fl = cr.apply_rules_t(a, torch.tensor([3.0, 0.0, 0.0], dtype=DT), torch.tensor([-0.5, 1.0, 1.0], dtype=DT), st)
    assert fl["r2_fire"].tolist() == [True, False, False] and float(st["x_end"][0]) == -2.0
    assert torch.equal(a_ex[0], torch.as_tensor(RETREAT, dtype=DT)) and torch.equal(a_ex[1], a[1])


def test_order_limit_then_rules():
    a = np.array([0.8, 0.8, 0.0, 0.05, 0.0, 0.0])
    a_lim = cr.limit_action_np(a)
    assert np.isclose(np.linalg.norm(a_lim[:3]), cr.TRANS_STEP_MAX_MM)
    a_ex, fl = cr.apply_rules_np(a_lim, 1.5, -2.0, cr.RuleStateNP())
    assert fl["rule1"] and np.isclose(a_ex[0], 0.8 * cr.TRANS_STEP_MAX_MM / np.hypot(0.8, 0.8)) and not a_ex[1:].any()


def test_constants():
    assert (cr.F_R1_N, cr.F_R2_N, cr.RETREAT_CLEAR_MM, cr.RETREAT_STEP_MM) == (1.0, 3.0, 1.5, 0.9)
    assert cr.TRANS_STEP_MAX_MM == 0.9 and cr.F_STOP_N == 14.7


# ----------------------------------------------------------------------------------------------- 3. force agreement
def test_agreement_exact_and_tol():
    f_true = np.array([0, 0, 1.2, 0, 0, 0, 3.5, 0, 0, 0, 0, 0], float)
    d = rule_fire_agreement(f_true, f_true.copy(), tol=2)
    for r in ("R1", "R2"):
        assert d[r]["recall_exact"] == d[r]["precision_exact"] == d[r]["recall_tol"] == d[r]["precision_tol"] == 1.0
    assert (d["R1"]["n_true"], d["R2"]["n_true"]) == (2, 1)            # R1 counts every step >= 1 N (also the 3.5 N one)
    shift1 = np.roll(f_true, 1)
    d = rule_fire_agreement(f_true, shift1, tol=2)
    assert d["R1"]["recall_exact"] == 0.0 and d["R1"]["recall_tol"] == 1.0 and d["R2"]["precision_tol"] == 1.0
    shift3 = np.roll(f_true, 3)
    d = rule_fire_agreement(f_true, shift3, tol=2)
    assert d["R2"]["recall_tol"] == 0.0 and d["R2"]["precision_tol"] == 0.0
    # thresholds inclusive, just below does not fire
    d = rule_fire_agreement([1.0, 3.0], [0.999, 2.999], tol=0)
    assert d["R1"]["n_true"] == 2 and d["R1"]["n_pred"] == 1 and d["R2"]["n_pred"] == 0 and d["R2"]["precision_exact"] is None
    # extra predicted fire far away lowers precision only
    fp = f_true.copy(); fp[10] = 2.0
    d = rule_fire_agreement(f_true, fp, tol=2)
    assert d["R1"]["recall_tol"] == 1.0 and abs(d["R1"]["precision_tol"] - 2 / 3) < 1e-3


def test_agreement_rows_and_mask():
    """+-tol matching never crosses sequences (rows) or invalid (padded) steps."""
    ft = np.zeros((2, 6)); fp = np.zeros((2, 6))
    ft[0, 5] = 4.0; fp[1, 0] = 4.0                     # adjacent in a flattened view, different rows
    d = rule_fire_agreement(ft, fp, tol=2)
    assert d["R2"]["hit_true_tol"] == 0 and d["R2"]["hit_pred_tol"] == 0
    ft = np.zeros((1, 6)); fp = np.zeros((1, 6))
    ft[0, 1] = 4.0; fp[0, 2] = 4.0; fp[0, 4] = 4.0
    valid = np.array([[True, True, False, True, True, True]])
    d = rule_fire_agreement(ft, fp, tol=2, valid=valid)
    assert d["R2"]["n_pred"] == 1 and d["R2"]["hit_true_tol"] == 0   # step 2 is padding; step 4 is 3 steps away


def test_agreement_merge():
    rng = np.random.default_rng(5)
    parts, fts, fps = [], [], []
    for _ in range(5):
        ft = np.clip(rng.normal(0.5, 2.0, 40), 0, None)
        fp = ft + rng.normal(0, 0.5, 40)
        parts.append(rule_fire_agreement(ft, fp, tol=2)); fts.append(ft); fps.append(fp)
    m = merge_agreement(parts)
    ref = rule_fire_agreement(np.stack(fts), np.stack(fps), tol=2)
    assert m == ref, (m, ref)
    assert agreement_rates({"tol": 2, **{r: {k: v for k, v in m[r].items() if not k.startswith(("recall", "precision"))}
                                         for r in ("R1", "R2")}}) == m
    try:
        merge_agreement([parts[0], rule_fire_agreement(fts[0], fps[0], tol=1)])
        raise AssertionError("mixed tol accepted")
    except ValueError:
        pass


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
