"""DreamIn v2 Stage 1 post-hoc statistical analyzer (4-port equal-weight macro primary).

Reads a completed, full-denominator (`limit == 0`, `complete == True`) `v2_eval_cadfree.py` JSON
(`dev_sweep.json` or `final_eval.json`) and computes:
  1. Primary metric:
     - 4-port suites (`dev`, `dev_inj`, `test`, `test_inj`): **4-port equal-weight macro strict success**
       (compute each port A/B/C/D strict success rate first, then average the 4 ports equally), with
       port-stratified episode bootstrap 95% CI.
     - Unseen shape suites (`unseen_f`, `unseen_g`): **shape-equal-weight macro strict success** with
       shape-clustered bootstrap 95% CI (resampling shapes with replacement).
  2. Secondary metrics: micro strict success (with Wilson 95% CI), per-port A/B/C/D rates, full error-bin
     breakdown (`<1`, `1-2`, `2-3`, `3-4`, `4-5`, `>=5 mm (beyond_train)`, `no_estimate`), aggregate in-range
     (`<5 mm`) vs OOD (`>=5 mm`) strict rates, plug-relative-to-hole quadrant & `+z` vs `-z` hemisphere rates
     (to audit any vertical bias), contact-force percentiles (`p50`, `p90`, `max`), and `unseen_g`/`unseen_f`
     split by `pin_bbox_center_offset < 5 mm` vs `>= 5 mm` (with explicit `unknown_all_perc_fail` accounting).
  3. Paired hypothesis tests (with Holm-Bonferroni correction within each suite) & paired bootstrap 95% CIs:
     - On 4-port suites: port-weighted paired sign-flip permutation test directly on the primary 4-port
       equal-weight macro estimand (`primary_perm_p_raw` / `primary_perm_p_holm`) PLUS exact two-sided
       episode McNemar test clearly labelled for the micro estimand (`micro_mcnemar_p_raw` / `micro_mcnemar_p_holm`).
     - On unseen shape suites: shape-clustered paired sign-flip permutation test on shape-mean differences
       (`exact` enumeration when discordant shapes <= 16, Monte-Carlo otherwise) so within-shape correlation
       across the 6 episodes per shape is respected (`primary_perm_p_raw` / `primary_perm_p_holm`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

PORTS = ("A", "B", "C", "D")
ERR_BINS = (
    ("<1mm", 0.0, 1.0),
    ("1-2mm", 1.0, 2.0),
    ("2-3mm", 2.0, 3.0),
    ("3-4mm", 3.0, 4.0),
    ("4-5mm", 4.0, 5.0),
    (">=5mm(beyond_train)", 5.0, float("inf")),
)


def _wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    den = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / den
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def _exact_mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value via log-space binomial probabilities (overflow-safe)."""
    m = b + c
    if m == 0:
        return 1.0
    k_min = min(b, c)
    log2 = math.log(2.0)
    lg_m1 = math.lgamma(m + 1)
    tail = 0.0
    for i in range(k_min + 1):
        tail += math.exp(lg_m1 - math.lgamma(i + 1) - math.lgamma(m - i + 1) - m * log2)
    return float(min(1.0, 2.0 * tail))


def _sign_flip_perm_p(weights: np.ndarray, seed: int, n_perm: int = 20000) -> tuple[float, str]:
    """Two-sided paired sign-flip permutation p-value for weighted sum `sum(s_i * w_i)`.

    Filters out zero entries (`w_i == 0`, invariant to sign flip). Uses exact enumeration when the number
    of non-zero paired units `m <= 16` (`2^m <= 65536`), and Monte-Carlo `(1 + hits) / (1 + n_perm)` otherwise.
    """
    nz = weights[np.abs(weights) > 1e-12].astype(np.float64)
    m = int(nz.size)
    if m == 0:
        return 1.0, "exact_trivial"
    obs = abs(float(nz.sum()))
    tol = 1e-12 * max(1.0, float(np.abs(nz).sum()))
    if m <= 16:
        bits = np.arange(1 << m, dtype=np.uint32)[:, None]
        signs = np.where(((bits >> np.arange(m, dtype=np.uint32)[None, :]) & 1) == 1, 1.0, -1.0)
        stats = np.abs(signs @ nz)
        return float(np.mean(stats >= obs - tol)), f"exact_2^{m}"
    rng = np.random.default_rng(int(seed))
    hits = 0
    chunk = 4000
    done = 0
    while done < int(n_perm):
        bs = min(chunk, int(n_perm) - done)
        signs = rng.choice((-1.0, 1.0), size=(bs, m))
        stats = np.abs(signs @ nz)
        hits += int(np.sum(stats >= obs - tol))
        done += bs
    return float((hits + 1) / (int(n_perm) + 1)), f"mc_{int(n_perm)}"


def _holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        val = max(val, prev)
        adj[idx] = val
        prev = val
    return adj


def _is_four_port(recs: list[dict]) -> bool:
    return set(str(r["group"]) for r in recs) == set(PORTS)


def _port_stratified_macro_boot(
    recs: list[dict],
    ok_a: np.ndarray,
    ok_b: np.ndarray | None,
    seed: int,
    n_boot: int,
) -> tuple[float, list[float]]:
    """Port-stratified episode bootstrap for 4-port equal-weight macro rate (or paired diff ok_a - ok_b)."""
    rng = np.random.default_rng(int(seed))
    point = 0.0
    boot_sum = np.zeros(int(n_boot), dtype=np.float64)
    for p in PORTS:
        mask = np.array([str(r["group"]) == p for r in recs], dtype=bool)
        va = ok_a[mask].astype(np.float64)
        vb = ok_b[mask].astype(np.float64) if ok_b is not None else None
        n_g = len(va)
        if n_g == 0:
            raise ValueError(f"Empty port {p} in port-stratified bootstrap")
        diff_g = va - vb if vb is not None else va
        point += float(diff_g.mean())
        idx = rng.integers(0, n_g, size=(int(n_boot), n_g))
        boot_sum += diff_g[idx].mean(axis=1)
    k = float(len(PORTS))
    point /= k
    boot = boot_sum / k
    ci = [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)]
    return round(point, 4), ci


def _shape_cluster_boot(
    recs: list[dict],
    ok_a: np.ndarray,
    ok_b: np.ndarray | None,
    seed: int,
    n_boot: int,
) -> tuple[float, list[float] | None]:
    """Shape-clustered bootstrap for shape-equal-weight macro rate (or paired diff ok_a - ok_b)."""
    shapes = sorted({str(r["port"]) for r in recs})
    if not shapes:
        return 0.0, None
    vals = []
    for sh in shapes:
        m = np.array([str(r["port"]) == sh for r in recs], dtype=bool)
        va = ok_a[m].astype(np.float64)
        if ok_b is not None:
            vb = ok_b[m].astype(np.float64)
            vals.append(float((va - vb).mean()))
        else:
            vals.append(float(va.mean()))
    arr = np.asarray(vals, dtype=np.float64)
    point = round(float(arr.mean()), 4)
    if len(shapes) < 2:
        return point, None
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, len(shapes), size=(int(n_boot), len(shapes)))
    boot = arr[idx].mean(axis=1)
    ci = [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)]
    return point, ci


def _rate_rec(sub: list[bool]) -> dict:
    n = len(sub)
    k = int(sum(sub))
    return {
        "k": k,
        "n": n,
        "rate": round(k / n, 4) if n else None,
        "ci95_wilson": _wilson(k, n),
    }


def _quadrant_label(eps_y: float, eps_z: float) -> str:
    # eps = H_true - H_cam, so plug start relative to hole is (-eps_y, -eps_z)
    py, pz = -float(eps_y), -float(eps_z)
    sy = "+y" if py >= 0.0 else "-y"
    sz = "+z" if pz >= 0.0 else "-z"
    return f"({sy},{sz})"


def analyze_suite(
    suite: str,
    sdata: dict,
    ctrl_names: list[str],
    seed: int,
    n_boot: int,
    n_perm: int,
    pairs: list[tuple[str, str]] | None,
) -> dict:
    recs = sdata["episodes"]
    if not recs:
        raise ValueError(f"Suite {suite!r} has zero episodes")
    four_port = _is_four_port(recs)
    is_unseen = suite in ("unseen_f", "unseen_g")

    ok_map = {
        c: np.array([bool(r["roll"].get(c, {}).get("strict", False)) for r in recs], dtype=bool)
        for c in ctrl_names
    }

    ctrl_out = {}
    for ci_idx, c in enumerate(ctrl_names):
        ok = ok_map[c]
        if four_port:
            prim_val, prim_ci = _port_stratified_macro_boot(recs, ok, None, seed + 31 * ci_idx, n_boot)
            prim_kind = "4_port_equal_weight_macro"
            ci_kind = "port_stratified_episode_bootstrap_95"
        else:
            prim_val, prim_ci = _shape_cluster_boot(recs, ok, None, seed + 31 * ci_idx, n_boot)
            prim_kind = "shape_equal_weight_macro"
            ci_kind = "shape_clustered_bootstrap_95"

        by_port = {}
        if four_port:
            for p in PORTS:
                sub = [bool(o) for o, r in zip(ok, recs) if str(r["group"]) == p]
                by_port[p] = _rate_rec(sub)

        # Error bins + in-range (<5mm) vs OOD (>=5mm)
        by_bin = {}
        for b, lo, hi in ERR_BINS:
            sub = [bool(o) for o, r in zip(ok, recs) if r["err"] is not None and lo <= float(r["err"]["lat_err_mm"]) < hi]
            by_bin[b] = _rate_rec(sub)
        sub_noest = [bool(o) for o, r in zip(ok, recs) if r["err"] is None]
        by_bin["no_estimate(perception_fail)"] = _rate_rec(sub_noest)

        in_range_sub = [bool(o) for o, r in zip(ok, recs) if r["err"] is not None and float(r["err"]["lat_err_mm"]) < 5.0]
        ood_sub = [bool(o) for o, r in zip(ok, recs) if r["err"] is not None and float(r["err"]["lat_err_mm"]) >= 5.0]
        in_range_macro = None
        if four_port:
            p_rates = []
            for p in PORTS:
                ps = [bool(o) for o, r in zip(ok, recs) if str(r["group"]) == p and r["err"] is not None and float(r["err"]["lat_err_mm"]) < 5.0]
                if ps:
                    p_rates.append(sum(ps) / len(ps))
            if len(p_rates) == 4:
                in_range_macro = round(float(sum(p_rates) / 4.0), 4)

        # Quadrant & +z vs -z hemisphere (plug relative to hole = -eps_true[1:3])
        quad_buckets: dict[str, list[bool]] = {"(+y,+z)": [], "(-y,+z)": [], "(-y,-z)": [], "(+y,-z)": []}
        hemi_z: dict[str, list[bool]] = {"+z": [], "-z": []}
        for o, r in zip(ok, recs):
            if r["err"] is None or "eps_true" not in r["err"]:
                continue
            ey, ez = float(r["err"]["eps_true"][1]), float(r["err"]["eps_true"][2])
            quad_buckets[_quadrant_label(ey, ez)].append(bool(o))
            hemi_z["+z" if (-ez) >= 0.0 else "-z"].append(bool(o))

        # Unseen shape split by pin_bbox_center_offset < 5mm vs >= 5mm (full denominator with unknown bucket)
        pin_off_split = None
        if is_unseen:
            shape_off: dict[str, float] = {}
            for r in recs:
                if r["err"] is not None and "pin_bbox_center_mm" in r["err"]:
                    shape_off[str(r["port"])] = float(math.hypot(*r["err"]["pin_bbox_center_mm"]))
            lt5_recs, lt5_ok = [], []
            ge5_recs, ge5_ok = [], []
            unk_recs, unk_ok = [], []
            for o, r in zip(ok, recs):
                sh = str(r["port"])
                if sh not in shape_off:
                    unk_recs.append(r)
                    unk_ok.append(bool(o))
                elif shape_off[sh] < 5.0:
                    lt5_recs.append(r)
                    lt5_ok.append(bool(o))
                else:
                    ge5_recs.append(r)
                    ge5_ok.append(bool(o))
            lt5_sh = {str(r["port"]) for r in lt5_recs}
            ge5_sh = {str(r["port"]) for r in ge5_recs}
            unk_sh = {str(r["port"]) for r in unk_recs}
            lt5_rate, lt5_ci = (
                _shape_cluster_boot(lt5_recs, np.asarray(lt5_ok, dtype=bool), None, seed + 101 + ci_idx, n_boot)
                if lt5_recs
                else (None, None)
            )
            ge5_rate, ge5_ci = (
                _shape_cluster_boot(ge5_recs, np.asarray(ge5_ok, dtype=bool), None, seed + 211 + ci_idx, n_boot)
                if ge5_recs
                else (None, None)
            )
            pin_off_split = {
                "pin_off_lt_5mm": {
                    "n_shapes": len(lt5_sh),
                    "n_episodes": len(lt5_recs),
                    "k_strict": int(sum(lt5_ok)),
                    "shape_macro": lt5_rate,
                    "ci95_shape_cluster": lt5_ci,
                },
                "pin_off_ge_5mm": {
                    "n_shapes": len(ge5_sh),
                    "n_episodes": len(ge5_recs),
                    "k_strict": int(sum(ge5_ok)),
                    "shape_macro": ge5_rate,
                    "ci95_shape_cluster": ge5_ci,
                },
                "unknown_all_perc_fail": {
                    "n_shapes": len(unk_sh),
                    "n_episodes": len(unk_recs),
                    "k_strict": int(sum(unk_ok)),
                },
            }

        cs_orig = sdata["controllers"][c]
        ctrl_out[c] = {
            "primary_metric_kind": prim_kind,
            "primary_rate": prim_val,
            "primary_ci95_kind": ci_kind,
            "primary_ci95": prim_ci,
            "micro": _rate_rec(ok.tolist()),
            "by_port": by_port if four_port else None,
            "in_range_lt_5mm": {**_rate_rec(in_range_sub), "4_port_macro": in_range_macro},
            "ood_ge_5mm": _rate_rec(ood_sub),
            "by_err_bin": by_bin,
            "by_plug_rel_hole_quadrant": {q: _rate_rec(v) for q, v in quad_buckets.items()},
            "by_plug_rel_hole_z_hemi": {hz: _rate_rec(v) for hz, v in hemi_z.items()},
            "pin_bbox_offset_split": pin_off_split,
            "force_n": cs_orig.get("force_n") or {},
            "ik_fails_mean": cs_orig.get("ik_fails_mean"),
            "box_clips_mean": cs_orig.get("box_clips_mean"),
            "fail_reasons": cs_orig.get("fail_reasons"),
        }

    # Paired comparisons
    pair_list: list[tuple[str, str]]
    if pairs is not None:
        unknown = sorted({nm for pair in pairs for nm in pair if nm not in ok_map})
        if unknown:
            raise ValueError(f"Unknown controller(s) in --pair: {unknown}; available={ctrl_names}")
        pair_list = list(pairs)
    elif len(ctrl_names) <= 6:
        pair_list = [(ctrl_names[i], ctrl_names[j]) for i in range(len(ctrl_names)) for j in range(i + 1, len(ctrl_names))]
    else:
        pair_list = []

    raw_prim_ps: list[float] = []
    raw_micro_ps: list[float] = []
    pair_rows: list[dict] = []
    port_counts = {p: sum(1 for r in recs if str(r["group"]) == p) for p in PORTS} if four_port else {}
    shapes_sorted = sorted({str(r["port"]) for r in recs}) if not four_port else []

    for p_idx, (ca, cb) in enumerate(pair_list):
        oa, ob = ok_map[ca], ok_map[cb]
        b_cnt = int(np.sum(oa & (~ob)))
        c_cnt = int(np.sum((~oa) & ob))
        micro_diff = round(float(oa.mean() - ob.mean()), 4)
        if four_port:
            diff_val, diff_ci = _port_stratified_macro_boot(recs, oa, ob, seed + 503 + 17 * p_idx, n_boot)
            ep_weights = np.array(
                [(int(a) - int(b)) / (4.0 * port_counts[str(r["group"])]) for a, b, r in zip(oa, ob, recs)],
                dtype=np.float64,
            )
            p_prim, p_method = _sign_flip_perm_p(ep_weights, seed + 701 + 29 * p_idx, n_perm)
            p_micro = _exact_mcnemar_p(b_cnt, c_cnt)
            raw_micro_ps.append(p_micro)
            test_kind = f"port_weighted_sign_flip({p_method})"
        else:
            diff_val, diff_ci = _shape_cluster_boot(recs, oa, ob, seed + 503 + 17 * p_idx, n_boot)
            sh_diffs = np.array(
                [
                    float((oa[np.array([str(r["port"]) == sh for r in recs], dtype=bool)].astype(np.float64)
                           - ob[np.array([str(r["port"]) == sh for r in recs], dtype=bool)].astype(np.float64)).mean())
                    for sh in shapes_sorted
                ],
                dtype=np.float64,
            )
            p_prim, p_method = _sign_flip_perm_p(sh_diffs, seed + 701 + 29 * p_idx, n_perm)
            p_micro = None
            test_kind = f"shape_clustered_sign_flip({p_method})"

        raw_prim_ps.append(p_prim)
        pair_rows.append({
            "a": ca,
            "b": cb,
            "primary_diff_a_minus_b": diff_val,
            "primary_diff_ci95": diff_ci,
            "primary_test_kind": test_kind,
            "primary_perm_p_raw": round(p_prim, 6),
            "micro_diff_a_minus_b": micro_diff,
            "discordant_a1_b0": b_cnt,
            "discordant_a0_b1": c_cnt,
            "micro_mcnemar_p_raw": round(p_micro, 6) if p_micro is not None else None,
        })

    adj_prim_ps = _holm_bonferroni(raw_prim_ps)
    adj_micro_ps = _holm_bonferroni(raw_micro_ps) if four_port else []
    for i, row in enumerate(pair_rows):
        row["primary_perm_p_holm"] = round(adj_prim_ps[i], 6)
        row["micro_mcnemar_p_holm"] = round(adj_micro_ps[i], 6) if four_port else None

    return {
        "n_episodes": len(recs),
        "is_four_port": four_port,
        "error_summary": sdata["error_summary"],
        "controllers": ctrl_out,
        "paired_comparisons": pair_rows,
    }


def _fmt_pct(v: float | None) -> str:
    return "  n/a" if v is None else f"{v * 100:5.1f}%"


def _fmt_ci(ci: list[float] | None) -> str:
    return "[n/a]" if ci is None else f"[{ci[0] * 100:.1f}%, {ci[1] * 100:.1f}%]"


def _fmt_num(v) -> str:
    return "n/a" if v is None else f"{v}"


def main() -> None:
    ap = argparse.ArgumentParser(description="DreamIn v2 Stage 1 statistical analyzer")
    ap.add_argument("--eval-json", required=True, help="Completed full-denominator v2_eval_cadfree.py JSON")
    ap.add_argument("--out", default=None, help="Optional output JSON path")
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--n-perm", type=int, default=20000)
    ap.add_argument("--pair", action="append", default=[], help="Optional explicit A:B pair for paired tests")
    args = ap.parse_args()

    if int(args.n_boot) < 1 or int(args.n_perm) < 1:
        raise ValueError("--n-boot and --n-perm must be >= 1")

    d = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))
    if d.get("protocol") != "dreamin_v2_cadfree":
        raise ValueError(f"Expected protocol=dreamin_v2_cadfree, got {d.get('protocol')!r}")
    if d.get("complete") is not True:
        raise ValueError("INCOMPLETE GUARD: eval JSON does not have complete=True")
    if int(d.get("limit", 0)) != 0:
        raise ValueError(f"SMOKE GUARD: refusing --limit={d.get('limit')} eval JSON")
    if bool(d.get("diag_only", False)):
        raise ValueError("DIAG GUARD: eval JSON is diag_only=True")

    ctrl_names = [s.split("=", 1)[0].strip() for s in d["controllers"]]
    if not ctrl_names:
        raise ValueError("EMPTY GUARD: eval JSON has zero controllers")
    pairs = None
    if args.pair:
        pairs = []
        for item in args.pair:
            if ":" not in item:
                raise ValueError(f"--pair must be A:B, got {item!r}")
            a, b = (x.strip() for x in item.split(":", 1))
            pairs.append((a, b))

    report = {
        "protocol": "dreamin_v2_cadfree_analysis",
        "complete": True,
        "source": str(args.eval_json),
        "primary_metric_4port": "4_port_equal_weight_macro",
        "primary_metric_unseen": "shape_equal_weight_macro",
        "n_boot": int(args.n_boot),
        "n_perm": int(args.n_perm),
        "seed": int(args.seed),
        "suites": {},
    }

    for s_idx, (suite, sdata) in enumerate(d["suites"].items()):
        res = analyze_suite(
            suite, sdata, ctrl_names, int(args.seed) + 1009 * s_idx, int(args.n_boot), int(args.n_perm), pairs
        )
        report["suites"][suite] = res

        print(f"\n================ {suite} (n={res['n_episodes']}, 4port={res['is_four_port']}) ================")
        for c in ctrl_names:
            co = res["controllers"][c]
            port_s = ""
            if co["by_port"]:
                port_s = " | ports=" + " ".join(f"{p}:{_fmt_pct(co['by_port'][p]['rate']).strip()}" for p in PORTS)
            lt5 = co["in_range_lt_5mm"]
            ge5 = co["ood_ge_5mm"]
            hz = co["by_plug_rel_hole_z_hemi"]
            fn = co.get("force_n") or {}
            print(
                f"  {c:22s} PRIMARY={_fmt_pct(co['primary_rate'])} {_fmt_ci(co['primary_ci95']):17s} "
                f"micro={_fmt_pct(co['micro']['rate'])} ({co['micro']['k']}/{co['micro']['n']}){port_s}"
            )
            print(
                f"    <5mm={_fmt_pct(lt5['rate'])} ({lt5['k']}/{lt5['n']}, 4p_mac={_fmt_pct(lt5['4_port_macro']).strip()}) | "
                f">=5mm={_fmt_pct(ge5['rate'])} ({ge5['k']}/{ge5['n']}) | "
                f"+z={_fmt_pct(hz['+z']['rate'])}({hz['+z']['n']}) vs -z={_fmt_pct(hz['-z']['rate'])}({hz['-z']['n']}) | "
                f"F_p50/p90/max={_fmt_num(fn.get('p50'))}/{_fmt_num(fn.get('p90'))}/{_fmt_num(fn.get('max'))}N"
            )
            if co["pin_bbox_offset_split"] is not None:
                ps = co["pin_bbox_offset_split"]
                a5, b5, u5 = ps["pin_off_lt_5mm"], ps["pin_off_ge_5mm"], ps["unknown_all_perc_fail"]
                unk_s = f" | unk_all_perc_fail=({u5['n_shapes']}sh,{u5['n_episodes']}ep)" if u5["n_shapes"] > 0 else ""
                print(
                    f"    pin_off<5mm ({a5['n_shapes']}sh,{a5['n_episodes']}ep)={_fmt_pct(a5['shape_macro'])} {_fmt_ci(a5['ci95_shape_cluster'])} | "
                    f"pin_off>=5mm ({b5['n_shapes']}sh,{b5['n_episodes']}ep)={_fmt_pct(b5['shape_macro'])} {_fmt_ci(b5['ci95_shape_cluster'])}{unk_s}"
                )
        if res["paired_comparisons"]:
            print("  Paired comparisons (primary sign-flip + Holm-Bonferroni within suite):")
            for pr in res["paired_comparisons"]:
                mc_s = (
                    f" | micro_mcnemar p_raw={pr['micro_mcnemar_p_raw']:.4g} p_holm={pr['micro_mcnemar_p_holm']:.4g}"
                    if pr["micro_mcnemar_p_raw"] is not None
                    else ""
                )
                print(
                    f"    {pr['a']} vs {pr['b']}: d_primary={pr['primary_diff_a_minus_b']*100:+.1f}pp "
                    f"{_fmt_ci(pr['primary_diff_ci95'])} | {pr['primary_test_kind']} "
                    f"p_raw={pr['primary_perm_p_raw']:.4g} p_holm={pr['primary_perm_p_holm']:.4g}{mc_s}"
                )

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_p.with_name(f"{out_p.stem}.{os.getpid()}.tmp{out_p.suffix}")
        try:
            tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
            os.replace(tmp, out_p)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
        print(f"\n[DONE] wrote {out_p}")


if __name__ == "__main__":
    main()
