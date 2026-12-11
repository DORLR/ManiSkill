"""Turn locked-evaluator JSON files into rows of results_long.csv (results_for_paper/README.md).

  python eval_to_rows.py OUT.csv --machine M --condition main|c025|c015|jitter FILE.json \
      --map 'ctrl_name=method,seed,budget_k,real_sim_steps,snapshot_path' ...
Only controllers named in --map are written; appends to OUT.csv (header written if the file is new).
strict_success = strict / total; ci95 = the evaluator's Wilson interval (micro_ci95_wilson).
"""
import argparse, csv, json, os

FIELDS = ["method", "seed", "budget_k", "real_sim_steps", "condition", "suite", "n_episodes", "strict_success",
          "ci95_lo", "ci95_hi", "eval_machine", "snapshot_path", "eval_file"]

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("file")
ap.add_argument("--machine", required=True); ap.add_argument("--condition", required=True)
ap.add_argument("--map", action="append", required=True)
a = ap.parse_args()
d = json.load(open(a.file))
assert d["complete"] and d["seed"] == 20261208 and d["limit"] == 0, a.file
new = not os.path.exists(a.out)
with open(a.out, "a", newline="") as f:
    w = csv.DictWriter(f, FIELDS)
    if new:
        w.writeheader()
    for m in a.map:
        name, spec = m.split("=", 1)
        method, seed, k, steps, snap = spec.split(",", 4)
        for suite, s in d["suites"].items():
            c = s["controllers"][name]
            lo, hi = c["micro_ci95_wilson"]
            w.writerow(dict(method=method, seed=seed, budget_k=k, real_sim_steps=steps, condition=a.condition, suite=suite,
                            n_episodes=c["total"], strict_success=round(c["strict"] / c["total"], 4), ci95_lo=lo, ci95_hi=hi,
                            eval_machine=a.machine, snapshot_path=snap, eval_file=os.path.basename(a.file)))
