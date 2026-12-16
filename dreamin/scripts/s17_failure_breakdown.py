"""HANDOFF 17-Z item 4 / 17-AB: failure breakdown of one controller on the unseen suites (and test).
Per suite: outcome counts; outcome by goal-error bin (|eps_lat|); by board face / grasp group; stop step of force
stops (median, p10-p90); for time-outs: final lateral distance, final depth left, max axial force; for successes: max
axial force. Markdown to stdout.
Usage: s17_failure_breakdown.py EVAL.json CTRL_NAME [suite ...]"""
from __future__ import annotations

import json
import sys
from collections import defaultdict

import numpy as np

BINS = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5.01)]


def outcome(r):
    if r["success"]:
        return "success"
    if r["fail_force"]:
        return "torque_stop" if (r["fail_torque"] and not (r["fail_force_ax"] or r["fail_force_lat"])) else "force_stop"
    return "timeout"


def q(v):
    if not v:
        return "–"
    v = np.asarray(v, float)
    return f"{np.median(v):.2f} [{np.percentile(v, 10):.2f}, {np.percentile(v, 90):.2f}] (n={len(v)})"


def main():
    path, name = sys.argv[1], sys.argv[2]
    suites = sys.argv[3:] or ["unseen_f", "unseen_g", "test"]
    d = json.load(open(path))
    print(f"### Failure breakdown: `{name}` ({path})\n")
    for su in suites:
        if su not in d["suites"]:
            continue
        eps = [e for e in d["suites"][su]["episodes"] if name in e["roll"]]
        rows = [(e, e["roll"][name]) for e in eps]
        n = len(rows)
        oc = defaultdict(int)
        for _, r in rows:
            oc[outcome(r)] += 1
        print(f"**{su}** (n={n}): " + ", ".join(f"{k} {100 * v / n:.1f} %" for k, v in sorted(oc.items())) + "\n")
        print("| goal-error bin | n | success % | force stop % | time-out % |\n|---|---|---|---|---|")
        for lo, hi in BINS:
            sub = [outcome(r) for e, r in rows if lo <= e["eps_lat_mm"] < hi]
            if sub:
                m = len(sub)
                print(f"| {lo}-{int(hi)} mm | {m} | {100 * sub.count('success') / m:.0f} | "
                      f"{100 * (sub.count('force_stop') + sub.count('torque_stop')) / m:.0f} | {100 * sub.count('timeout') / m:.0f} |")
        print("\n| group | n | success % | force stop % | time-out % |\n|---|---|---|---|---|")
        g = defaultdict(list)
        for e, r in rows:
            g[e["group"]].append(outcome(r))
        for k in sorted(g):
            sub = g[k]
            m = len(sub)
            print(f"| {k} | {m} | {100 * sub.count('success') / m:.0f} | "
                  f"{100 * (sub.count('force_stop') + sub.count('torque_stop')) / m:.0f} | {100 * sub.count('timeout') / m:.0f} |")
        fs = [r for _, r in rows if outcome(r) in ("force_stop", "torque_stop")]
        to = [r for _, r in rows if outcome(r) == "timeout"]
        sc = [r for _, r in rows if outcome(r) == "success"]
        print(f"\n- force stops: stop step {q([r['steps'] for r in fs])}; depth left at stop "
              f"{q([r['depth_end_mm'] for r in fs])} mm; lateral at stop {q([r['lat_end_mm'] for r in fs])} mm")
        print(f"- time-outs: final lateral {q([r['lat_end_mm'] for r in to])} mm; final depth left "
              f"{q([r['depth_end_mm'] for r in to])} mm; max axial force {q([r['max_f_ax_n'] for r in to])} N; "
              f"sliding {q([r['sliding_mm'] for r in to])} mm")
        print(f"- successes: steps {q([r['steps'] for r in sc])}; max axial force {q([r['max_f_ax_n'] for r in sc])} N\n")


if __name__ == "__main__":
    main()
