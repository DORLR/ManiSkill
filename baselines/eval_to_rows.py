"""Turn locked-evaluator JSON files into rows of results_long.csv / dreamin_reference.csv (results_for_paper/README.md).

  python eval_to_rows.py OUT.csv FILE.json --machine M --condition main|c025|c015|jitter \
      --map 'ctrl_name=method,seed,budget_k,real_sim_steps,snapshot_path' ... [--allow-exceptions]

HANDOFF 35.2. Primary metric = the paper's: macro_success = the evaluator's macro_by_group (each port's rate first,
equal weight; on unseen_f / unseen_g each shape is one group, equal weight). Primary CI (ci95_cluster_lo/hi) = the
evaluator's clustered bootstrap CI (micro_ci95_cluster: grasp clusters on dev/test, shape clusters on unseen, resampled
without regard to port), as the user specified. Note: it is computed for the pooled rate; on unseen suites (equal group
sizes) pooled = macro, on test / test_inj (ports of 45/60/45/30 episodes) the two differ slightly.
A warning is printed when the macro lies outside that interval. Secondary: macro_ci95_withinport_lo/hi = bootstrap of
the macro with grasp clusters resampled within each port (test / test_inj only; empty on unseen suites, where it would
equal the primary CI); with only 2-4 grasps per port it is too narrow (anti-conservative) and is never the headline CI.
micro_success = strict / total with Wilson CI (micro_ci95_wilson). Paper caption: "cluster-bootstrap 95 % CI of the
pooled rate".
Guards: the file must match DreamIn's locked command for its condition (same evaluator settings as DreamIn's own result
file for that condition, same suites, same episodes per suite, limit 0, complete); n_exceptions must be 0 unless
--allow-exceptions, which is accepted only for files inside DreamIn's result directory (REF_DIR; the count is written in
every row). The episode list (ep_id) must equal DreamIn's file. Rows are keyed on (method, seed, budget_k, condition,
suite, snapshot_path): an identical existing row is skipped, a different one is an error (never overwritten); and
(method, seed, budget_k, condition, suite) must stay unique in the file (dev-selected rows use their own method name).
"""
import argparse, csv, json, os

import numpy as np

REF_DIR = "/root/autodl-tmp/blind_insertion_v2/results_v2_cadfree"
REF_FILE = {"main": "final_eval_s2_main.json", "c025": "stress_clearance_025.json", "c015": "stress_clearance_015.json",
            "jitter": "stress_jitter_5deg_3mm.json"}
SUITES = {"main": ["test", "test_inj", "unseen_f", "unseen_g"], "c025": ["test", "test_inj", "unseen_f"],
          "c015": ["test", "test_inj", "unseen_f"], "jitter": ["test", "test_inj"]}
# evaluator settings that must equal DreamIn's file for the same condition
SETTINGS = ["protocol", "seed", "steps", "u_cap_mm", "limit", "inject_radius_mm", "rot_lever_mm", "clearance_mm",
            "grasp_pitch_jitter_deg", "grasp_pos_jitter_mm", "hover", "act_scale", "box", "diag_only"]
FIELDS = ["method", "seed", "budget_k", "real_sim_steps", "condition", "suite", "n_episodes",
          "macro_success", "ci95_cluster_lo", "ci95_cluster_hi", "macro_ci95_withinport_lo", "macro_ci95_withinport_hi", "by_group",
          "micro_success", "micro_ci95_wilson_lo", "micro_ci95_wilson_hi",
          "n_exceptions", "eval_machine", "snapshot_path", "eval_file"]
KEY = ["method", "seed", "budget_k", "condition", "suite", "snapshot_path"]
UKEY = ["method", "seed", "budget_k", "condition", "suite"]


def macro_cluster_ci(eps, ctrl, seed=20261208, n_boot=2000):
    """Within-port clustered percentile bootstrap 95 % CI of the macro (secondary; see module docstring)."""
    by = {}
    for e in eps:
        g, c = str(e["group"]), str(e.get("cluster_id", e["group"]))
        s, n = by.setdefault(g, {}).get(c, (0, 0))
        by[g][c] = (s + int(bool(e["roll"].get(ctrl, {}).get("strict", False))), n + 1)  # as the evaluator
    groups = sorted(by)
    rng = np.random.default_rng(int(seed))
    if all(len(by[g]) == 1 for g in groups):  # unseen suites: each group (shape) is one cluster -> not defined here
        return None
    else:
        boot = np.zeros(n_boot)
        for g in groups:
            keys = sorted(by[g])
            s = np.array([by[g][k][0] for k in keys], float); n = np.array([by[g][k][1] for k in keys], float)
            idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
            boot += s[idx].sum(1) / n[idx].sum(1)
        boot /= len(groups)
    return [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("file")
    ap.add_argument("--machine", required=True); ap.add_argument("--condition", required=True, choices=sorted(REF_FILE))
    ap.add_argument("--map", action="append", required=True)
    ap.add_argument("--allow-exceptions", action="store_true", help="DreamIn's own reference files only")
    a = ap.parse_args()
    if a.allow_exceptions and os.path.dirname(os.path.realpath(a.file)) != os.path.realpath(REF_DIR):
        raise SystemExit("--allow-exceptions is only for DreamIn's own result files in " + REF_DIR)
    d = json.load(open(a.file))
    ref = json.load(open(os.path.join(REF_DIR, REF_FILE[a.condition])))
    assert d["complete"] is True, f"{a.file}: not complete"
    for k in SETTINGS:
        assert d.get(k) == ref.get(k), f"{a.file}: {k}={d.get(k)!r} differs from DreamIn's {REF_FILE[a.condition]} ({ref.get(k)!r})"
    assert os.path.basename(d["t_hp_file"]) == os.path.basename(ref["t_hp_file"]), f"{a.file}: t_hp_file {d['t_hp_file']}"
    assert d["seed"] == 20261208 and d["limit"] == 0
    assert sorted(d["suites"]) == sorted(SUITES[a.condition]), f"{a.file}: suites {sorted(d['suites'])}"
    for suite in SUITES[a.condition]:
        n_ref = len(ref["suites"][suite]["episodes"]); n = len(d["suites"][suite]["episodes"])
        assert n == n_ref, f"{a.file}: {suite} has {n} episodes, DreamIn's file {n_ref}"
        g_ref = sorted({e["group"] for e in ref["suites"][suite]["episodes"]}); g = sorted({e["group"] for e in d["suites"][suite]["episodes"]})
        assert g == g_ref, f"{a.file}: {suite} groups differ from DreamIn's"
        ids, ids_ref = [e["ep_id"] for e in d["suites"][suite]["episodes"]], [e["ep_id"] for e in ref["suites"][suite]["episodes"]]
        assert sorted(ids) == sorted(ids_ref), f"{a.file}: {suite} episode ids differ from DreamIn's"

    rows = []
    for m in a.map:
        name, spec = m.split("=", 1)
        method, seed, k, steps, snap = spec.split(",", 4)
        for suite in SUITES[a.condition]:
            s = d["suites"][suite]
            n_exc = int(s["error_summary"]["n_exceptions"])
            if n_exc and not a.allow_exceptions:
                raise SystemExit(f"{a.file}: {suite} has {n_exc} evaluator exceptions (refused; rerun the evaluation)")
            c = s["controllers"][name]
            assert c["total"] == len(s["episodes"])
            mci = macro_cluster_ci(s["episodes"], name)
            ccl = c["micro_ci95_cluster"] or [None, None]
            if ccl[0] is not None and not (ccl[0] <= c["macro_by_group"] <= ccl[1]):
                print(f"WARNING {name} {suite}: macro {c['macro_by_group']} outside the cluster CI {ccl} of the pooled rate")
            rows.append(dict(method=method, seed=seed, budget_k=k, real_sim_steps=steps, condition=a.condition, suite=suite,
                             n_episodes=c["total"], macro_success=c["macro_by_group"],
                             ci95_cluster_lo=ccl[0], ci95_cluster_hi=ccl[1],
                             macro_ci95_withinport_lo=mci[0] if mci else None, macro_ci95_withinport_hi=mci[1] if mci else None,
                             by_group=json.dumps(c["by_group"], sort_keys=True, separators=(",", ":")),
                             micro_success=round(c["strict"] / c["total"], 4),
                             micro_ci95_wilson_lo=c["micro_ci95_wilson"][0], micro_ci95_wilson_hi=c["micro_ci95_wilson"][1],
                             n_exceptions=n_exc, eval_machine=a.machine, snapshot_path=snap, eval_file=os.path.basename(a.file)))

    old = []
    if os.path.exists(a.out) and os.path.getsize(a.out) > 0:
        with open(a.out, newline="") as f:
            r = csv.DictReader(f)
            assert r.fieldnames == FIELDS, f"{a.out}: header {r.fieldnames} != {FIELDS}"
            old = list(r)
    have = {tuple(o[x] for x in KEY): o for o in old}
    uniq = {tuple(o[x] for x in UKEY): o["snapshot_path"] for o in old}
    new = []
    for row in rows:
        srow = {x: "" if row[x] is None else str(row[x]) for x in FIELDS}
        key = tuple(srow[x] for x in KEY)
        if key in have:
            if have[key] != srow:
                raise SystemExit(f"{a.out}: a row for {key} already exists with different values (numbers, eval file or "
                                 f"machine); not overwritten")
            continue
        u = tuple(srow[x] for x in UKEY)
        if u in uniq and uniq[u] != srow["snapshot_path"]:
            raise SystemExit(f"{a.out}: {u} already has snapshot {uniq[u]}, not {srow['snapshot_path']}")
        have[key] = srow; uniq[u] = srow["snapshot_path"]; new.append(srow)
    write_header = not os.path.exists(a.out) or os.path.getsize(a.out) == 0
    with open(a.out, "a", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if write_header:
            w.writeheader()
        w.writerows(new)
    print(f"{a.out}: +{len(new)} rows ({len(rows) - len(new)} identical rows skipped)")


if __name__ == "__main__":
    main()
