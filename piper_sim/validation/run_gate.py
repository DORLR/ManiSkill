"""Validation gate: sim replicas of Ramy's press, free-motion and rest records; real vs sim table.

Usage: python -m piper_sim.validation.run_gate [--delay 0.085] [--k 4440] [--out notes/gate.json]
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from piper_sim.cell import CellParams
from piper_sim.validation import metrics as M
from piper_sim.validation.replay import SESSIONS, load, make_cell, replay, FINGERTIP_M


def fk_fn(cell):
    return lambda q: np.asarray(cell.fk_tool(np.asarray(q, float)).p)


def tip_z(cell, q):
    pose = cell.fk_tool(np.asarray(q, float))
    return float((pose * __import__("sapien").Pose([FINGERTIP_M, 0, 0])).p[2])


def presses(cell, params, seed=0):
    rows = []
    fkp = fk_fn(cell)
    for name in ("table_force_check", "contact_stiffness"):
        S, moves = load(SESSIONS[name])
        for m in [m for m in moves if m["ri"] == "move_compliant"]:
            t0, t1 = m["t0"], m["t1"]
            Pr = M.press_series(S, t0, t1, fkp)
            if Pr is None:
                continue
            # place the rigid table where the real fingertips touched
            js = S["js"]
            q_touch = js[np.searchsorted(js[:, 1], Pr["t_touch"]) , 2:8]
            zt = tip_z(cell, q_touch)
            sim = replay(cell, S, t0 - 0.5, t1, params, seed=seed, table_z=zt)
            Ps = M.press_series(sim, t0, t1, fkp)
            fr, fs = M.press_fit(Pr), (M.press_fit(Ps) if Ps is not None else None)
            rows.append(dict(session=name, until=m["p"]["until_force_n"], real=fr, sim=fs,
                             real_series=Pr, sim_series=Ps))
    return rows


def pooled(rows, key):
    out = {}
    for which in ("real_series", "sim_series"):
        P = [r[which] for r in rows if r[which] is not None]
        F = np.concatenate([p["F"] for p in P]); fk = np.concatenate([p["fk"] for p in P])
        u = np.concatenate([p["u"] for p in P])
        res = {}
        for nm, X in [("tgt", (fk + u)[:, None]), ("fk", fk[:, None]), ("u", u[:, None])]:
            r2, c = M.r2fit(X, F); res[nm] = (round(float(r2), 3), round(float(c[0]), 2))
        res["peakF_median"] = float(np.median([p["F"].max() for p in P]))
        out[which.split("_")[0]] = res
    return out


def free_motion(cell, params, seed=0):
    fkp = fk_fn(cell)
    S, moves = load(SESSIONS["free_motion"])
    rows = []
    for m in [m for m in moves if m["ri"] == "move_compliant"]:
        t0, t1 = m["t0"], m["t1"]
        by = np.array(m["p"]["by"]); way = by / np.linalg.norm(by)
        sim = replay(cell, S, t0 - 0.5, t1 + 1.0, params, seed=seed)
        rows.append(dict(by=by.tolist(), real_lag=M.lag_fit(S, t0, t1, way, fkp), sim_lag=M.lag_fit(sim, t0, t1, way, fkp),
                         real_stick=M.stick_stats(S, t0, t1), sim_stick=M.stick_stats(sim, t0, t1),
                         real_rest=M.rest_errors(S, fkp, t0 - 0.5, t1 + 1.0), sim_rest=M.rest_errors(sim, fkp, t0 - 0.5, t1 + 1.0)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delay", type=float, default=0.085)
    ap.add_argument("--k", type=float, default=4440.0)
    ap.add_argument("--theta", type=float, default=1.3e-3)
    ap.add_argument("--only", default="all")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    params = CellParams(delay_s=a.delay, k_axial=a.k, k_lateral=a.k, bota_sigma=0.25, stick_theta=[a.theta] * 6)
    cell = make_cell()
    result = {"params": params.__dict__}
    if a.only in ("all", "press"):
        rows = presses(cell, params)
        print("PRESS per move: until | real tgt(R2,k) fk(R2,k) Fmax | sim tgt(R2,k) fk(R2,k) Fmax")
        for r in rows:
            fr, fs = r["real"], r["sim"]
            print(f"  {r['until']:4.1f} | {fr['tgt'][0]:.2f} {fr['tgt'][1]:.2f}  {fr['fk'][0]:.2f} {fr['fk'][1]:.2f}  {fr['Fmax']:5.2f} | "
                  + (f"{fs['tgt'][0]:.2f} {fs['tgt'][1]:.2f}  {fs['fk'][0]:.2f} {fs['fk'][1]:.2f}  {fs['Fmax']:5.2f}" if fs else "no touch"))
        pl = pooled(rows, "")
        print("PRESS pooled", pl)
        result["press"] = [{k: v for k, v in r.items() if not k.endswith("series")} for r in rows]
        result["press_pooled"] = pl
    if a.only in ("all", "free"):
        rows = free_motion(cell, params)
        print("FREE: by | lag real/sim ms (rms mm)")
        for r in rows:
            print(f"  {r['by']} | {r['real_lag'][0]*1e3:4.0f} ({r['real_lag'][1]:.2f}) / {r['sim_lag'][0]*1e3:4.0f} ({r['sim_lag'][1]:.2f})")
        for w in ("real", "sim"):
            st = {}
            for r in rows:
                for j, v in r[w + "_stick"].items():
                    st.setdefault(j, []).append(v)
            print(f"STICK {w}: " + " | ".join(f"j{j+1} still {np.nanmedian([x[0] for x in v]):.2f} jump {np.nanmedian([x[1] for x in v]):.2f} err {np.nanmedian([x[2] for x in v]):.2f}" for j, v in sorted(st.items())))
            rest = np.concatenate([r[w + "_rest"] for r in rows]) if rows else np.array([])
            if len(rest):
                print(f"REST {w}: n {len(rest)} median {np.median(rest):.2f} p90 {np.percentile(rest, 90):.2f} max {rest.max():.2f} mm")
        result["free"] = rows
    if a.out:
        json.dump(result, open(a.out, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


if __name__ == "__main__":
    main()
