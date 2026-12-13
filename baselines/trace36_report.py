"""HANDOFF 36.3: summarise trace36.py outputs per controller and per episode (diagnostic only).

usage: python baselines/trace36_report.py OUT_PREFIX TRACE_JSON [TRACE_JSON ...]
writes OUT_PREFIX_episodes.csv (one row per controller x episode) and prints a per-controller table.
Definitions (all from the per-step trace; axial = x[0] in mm, 0 = goal depth, negative = outside):
  inserted_mm      = pin length - min(true depth_left) over the episode (deepest point reached)
  lat_at_deepest / ang_at_deepest = true lateral (mm) / angle (deg) error at that step
  first_contact    = first step with contact force > 1 N (None if never)
  max_force        = max contact force (N)
  a_ax_mean        = mean commanded axial step a[0] (mm/step) over the episode; _pre / _post = before / after contact
  back_off_frac    = fraction of post-contact steps with a[0] < 0
  exec_ratio       = sum(executed command change[0]) / sum(a[0]) before first contact (box clip, u_cap, IK fallback)
  move_ratio       = sum(state change dx[0]) / sum(executed command change[0]) before first contact
  sign_agree       = before first contact, fraction of steps with |a[0]| > 0.05 where sign(dx[0]) == sign(a[0])
"""
import csv
import json
import sys

import numpy as np


def ep_stats(r):
    t = r["trace"]
    a = np.array(t["a"]); dc = np.array(t["dcmd_exec"]); dx = np.array(t["dx"]); f = np.array(t["force"])
    dl = np.array(t["depth_left_mm"]); lat = np.array(t["lat_mm"]); ang = np.array(t["ang_deg"])
    L = r.get("pin_length_mm", 16.0)
    i = int(np.argmin(dl))
    fc = np.nonzero(f > 1.0)[0]
    c0 = int(fc[0]) if len(fc) else None
    pre = a[:c0, 0] if c0 is not None else a[:, 0]
    post = a[c0:, 0] if c0 is not None else np.array([])
    k = c0 if c0 is not None else len(a)  # wiring checks on free motion only (before the first contact)
    m = np.abs(a[:k, 0]) > 0.05
    return dict(
        reason=r["reason"], strict=r["strict"], inserted_mm=round(L - float(dl[i]), 2), deepest_step=i,
        lat_at_deepest=round(float(lat[i]), 2), ang_at_deepest=round(float(ang[i]), 2),
        lat_start=round(float(lat[0]), 2), first_contact=c0, max_force=round(float(f.max()), 1),
        a_ax_mean=round(float(a[:, 0].mean()), 3), a_ax_pre=round(float(pre.mean()), 3) if len(pre) else None,
        a_ax_post=round(float(post.mean()), 3) if len(post) else None,
        back_off_frac=round(float((post < 0).mean()), 2) if len(post) else None,
        a_lat_rms=round(float(np.sqrt((a[:, 1:3] ** 2).sum(1).mean())), 3),
        exec_ratio=round(float(dc[:k, 0].sum() / a[:k, 0].sum()), 3) if abs(a[:k, 0].sum()) > 1e-6 else None,
        move_ratio=round(float(dx[:k, 0].sum() / dc[:k, 0].sum()), 3) if abs(dc[:k, 0].sum()) > 1e-6 else None,
        sign_agree=round(float((np.sign(dx[:k][m, 0]) == np.sign(a[:k][m, 0])).mean()), 3) if m.any() else None,
        ik_fails=int(sum(t["ik_fail"])),
    )


def main():
    out = sys.argv[1]
    rows = []
    for fn in sys.argv[2:]:
        d = json.load(open(fn))
        for suite, s in d["suites"].items():
            for e in s["episodes"]:
                for c, r in e["roll"].items():
                    if "trace" in r:
                        rows.append(dict(file=fn.split("/")[-1], suite=suite, ep_id=e["ep_id"], ctrl=c, **ep_stats(r)))
    keys = list(rows[0])
    with open(out + "_episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    print("ctrl | n | strict | reasons | inserted_mm p50 | lat@deepest p50 | ang@deepest p50 | first_contact p50 (never) | "
          "max_force p50 | a_ax pre / post p50 | back_off p50 | exec_ratio p50 | move_ratio p50 | sign_agree min")
    med = lambda v: None if not [x for x in v if x is not None] else round(float(np.median([x for x in v if x is not None])), 2)
    for c in dict.fromkeys(r["ctrl"] for r in rows):
        R = [r for r in rows if r["ctrl"] == c]
        reasons = {}
        for r in R:
            reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
        sa = [r["sign_agree"] for r in R if r["sign_agree"] is not None]
        print(f"{c} | {len(R)} | {sum(r['strict'] for r in R)} | {reasons} | {med([r['inserted_mm'] for r in R])} | "
              f"{med([r['lat_at_deepest'] for r in R])} | {med([r['ang_at_deepest'] for r in R])} | "
              f"{med([r['first_contact'] for r in R])} ({sum(r['first_contact'] is None for r in R)}) | "
              f"{med([r['max_force'] for r in R])} | {med([r['a_ax_pre'] for r in R])} / {med([r['a_ax_post'] for r in R])} | "
              f"{med([r['back_off_frac'] for r in R])} | {med([r['exec_ratio'] for r in R])} | {med([r['move_ratio'] for r in R])} | "
              f"{min(sa) if sa else None}")


if __name__ == "__main__":
    main()
