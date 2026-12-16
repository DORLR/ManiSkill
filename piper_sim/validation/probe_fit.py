"""HANDOFF 17: fit the sim arm (per-joint servo dead zone + transport delay) to the real probe traces of
2026-12-15 (data/real_probe_2026-12-15/runs/*), by open-loop replay of the REAL joint-command stream (jcmd) from the
recorded start joints, and compare real vs sim with one metric code on the joint readings of both.

* Real tool pose == FK of the joint readings (checked: 0.000 mm on every row), so the same observable is computed for
  both: FK(joint reading) at the real reading times (30 Hz arrival times).
* The sim reading is the cell's encoder model: the 12-14 stick-slip reading (--reading stick) or the true joint
  (--reading true); sampled zero-order-hold at those times.
* A command reaches the sim at the first 10 ms tick at or after its arrival time (0-10 ms, ~5 ms mean, on top of the
  fitted delay; in the env commands sit on tick boundaries).
* Delay here is the WHOLE command -> reading-arrival latency beyond the 50 ms interpolation (the sim has no readback
  latency), i.e. what the policy loop sees.
* Metric code: `steps` copies the probe's `analyse` (isolated steps: first motion, t90, travel) and adds the sideways
  travel; ramps / staircases are new and identical for real and sim.

Usage: probe_fit.py grid  |  probe_fit.py accept --delay LO HI --dz-scale LO HI [--seeds N]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from transforms3d.quaternions import quat2mat

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from piper_sim.cell import CellParams  # noqa: E402
from piper_sim.validation.replay import make_cell  # noqa: E402

RUNS = sorted(glob.glob(str(ROOT / "data/real_probe_2026-12-15/runs/run_*")))
PERIOD_S = 0.05
FLOOR_MRAD = np.array([2.62, 1.91, 1.84, 1.99, 2.49, 2.31])   # cell file dead-band floor (HANDOFF 17)
_CELL = None


def _cell():
    global _CELL
    if _CELL is None:
        _CELL = make_cell()
    return _CELL


def load_run(path):
    z = np.load(Path(path) / "data.npz")
    s = json.loads((Path(path) / "summary.json").read_text())
    return {"name": Path(path).name, "z": {k: z[k] for k in z.files}, "s": s}


# ------------------------------------------------------------------ observable
def progress(run, q_rows):
    """Per reading row: (along, sideways). along = mm along the move direction (or deg about the turn axis, world
    frame); sideways = mm of the tool point off the move line (translations) / mm of the tool point (turns)."""
    cell = _cell()
    s = run["s"]
    P, R = [], []
    for q in q_rows:
        pose = cell.fk_tool(q)
        P.append(pose.p)
        R.append(quat2mat(pose.q))
    P, R = np.array(P), np.array(R)
    p0, r0 = P[0], R[0]
    if s.get("unit") == "deg":
        w = quat2mat(np.asarray(s["start_quat_wxyz"])) @ np.asarray(s["turn_axis_tool"], float)
        along = []
        for Rk in R:
            Rr = Rk @ r0.T
            ang = np.arccos(np.clip((np.trace(Rr) - 1) / 2, -1, 1))
            v = np.array([Rr[2, 1] - Rr[1, 2], Rr[0, 2] - Rr[2, 0], Rr[1, 0] - Rr[0, 1]])
            ax = v / (np.linalg.norm(v) + 1e-15)
            along.append(np.degrees(ang) * float(ax @ w))
        side = np.linalg.norm(P - p0, axis=1) * 1e3
        return np.array(along), side
    d = np.asarray(s.get("move_dir") or s["retract_dir"], float)
    d = d / np.linalg.norm(d)
    rel = (P - p0) * 1e3
    along = rel @ d
    side = np.linalg.norm(rel - np.outer(along, d), axis=1)
    return along, side


# ------------------------------------------------------------------ metrics (same code for real and sim)
def steps(cmd, t, along, side, hold_ticks=20):
    """Copy of piper_latency_probe.analyse on (t, along) + sideways travel (final - base) of the step."""
    out = []
    change = np.flatnonzero(np.abs(np.diff(cmd[:, 3])) > 1e-9) + 1
    for n, k in enumerate(change):
        t0, prev, new = cmd[k, 0], cmd[k - 1, 3], cmd[k, 3]
        nxt = change[n + 1] if n + 1 < len(change) else len(cmd)
        if k - (change[n - 1] if n else 0) < hold_ticks - 1 or nxt - k < hold_ticks - 1:
            continue
        bm = (t > t0 - 0.4) & (t <= t0)
        am = (t > t0) & (t <= t0 + (hold_ticks - 1) * PERIOD_S)
        if bm.sum() < 3 or am.sum() < 5:
            continue
        base, noise = float(along[bm].mean()), float(along[bm].std())
        ta, pa = t[am] - t0, along[am]
        fin = ta > ta.max() - 0.3
        moved = float(pa[fin].mean()) - base
        thr = max(0.03, 4.0 * noise)
        sign = np.sign(new - prev)
        first = np.flatnonzero(sign * (pa - base) > thr)
        t90 = np.flatnonzero(sign * (pa - base) >= 0.9 * abs(moved)) if abs(moved) > thr else np.array([], int)
        out.append({"step": round(float(new - prev), 4), "delay_ms": float(ta[first[0]] * 1e3) if first.size else None,
                    "t90_ms": float(ta[t90[0]] * 1e3) if t90.size else None, "travel": moved,
                    "side_mm": float(side[am][fin].mean() - side[bm].mean())})
    return out


def plan_segments(args):
    """Rebuild the probe's plan (piper_latency_probe.build_plan) with segment index ranges."""
    ht = int(args["hold_ticks"])
    plan, segs = [0.0] * ht, []
    for size in args.get("sizes_mm", []):
        for _ in range(int(args.get("repeats", 1))):
            plan += [size] * ht + [0.0] * ht
    for seg in args.get("segments", []) or []:
        kind, *v = seg.split(":")
        a = len(plan)
        if kind == "ramp":
            step, n = float(v[0]), int(v[1])
            up = [step * (i + 1) for i in range(n)]
            plan += up + [up[-1]] * ht + up[-2::-1] + [0.0] * (ht + 1)
            segs.append({"kind": "ramp", "step": step, "n": n, "a": a, "top": a + n - 1, "hold_end": a + n + ht,
                         "b": len(plan)})
        else:
            step, n, ticks = float(v[0]), int(v[1]), int(v[2])
            plan += [step * (i + 1) for i in range(n) for _ in range(ticks)]
            top = len(plan)
            plan += [step * (n - 1 - i) for i in range(n) for _ in range(ticks)] + [0.0] * ht
            segs.append({"kind": "stair", "step": step, "n": n, "ticks": ticks, "a": a, "top": top, "b": len(plan)})
    return np.asarray(plan), segs


def ramps_stairs(run, t, along):
    s, cmd = run["s"], run["z"]["cmd"]
    if not s["args"].get("segments"):
        return []
    plan, segs = plan_segments(s["args"])
    if len(cmd) != len(plan) or not np.allclose(cmd[:, 3], plan, atol=1e-9):
        return [{"error": "plan mismatch"}]
    tc = cmd[:, 0]
    out = []
    for g in segs:
        ta = tc[g["a"]]
        bm = (t > ta - 0.4) & (t <= ta)
        base, noise = float(along[bm].mean()), float(along[bm].std())
        thr = max(0.03, 4.0 * noise)
        rel = along - base
        if g["kind"] == "ramp":
            top_c = plan[g["top"]]
            t_top, t_hold_end = tc[g["top"]], tc[g["hold_end"]]
            mv = (t >= ta) & (t <= t_hold_end)
            idx = np.flatnonzero(mv & (rel > thr))
            first_acc = None
            if idx.size:   # commanded offset already sent at the first motion
                kc = np.searchsorted(tc, t[idx[0]], side="right") - 1
                first_acc = float(plan[kc])
            hold = (t > t_hold_end - 0.3) & (t <= t_hold_end)
            rest = float(rel[hold].mean())
            lags = []
            for L in np.linspace(0.3, 0.7, 9) * top_c:
                kc = np.flatnonzero(plan[g["a"]:g["top"] + 1] >= L - 1e-9)
                km = np.flatnonzero(mv & (rel >= L))
                if kc.size and km.size:
                    lags.append(t[km[0]] - tc[g["a"] + kc[0]])
            out.append({"kind": "ramp", "speed": round(g["step"] / PERIOD_S, 3), "lag_ms": float(np.median(lags) * 1e3)
                        if lags else None, "first_after": first_acc, "rest_short": float(top_c - rest)})
        else:
            ends = []
            for i in range(g["n"]):
                te = tc[g["a"] + (i + 1) * g["ticks"] - 1] + PERIOD_S
                m = (t > te - 0.3) & (t <= te)
                ends.append(float(rel[m].mean()))
            ends = np.array(ends)
            cmds = g["step"] * np.arange(1, g["n"] + 1)
            d = np.diff(np.r_[0.0, ends])
            jump_thr = 0.3 * g["step"] + thr
            jumps = d[d > jump_thr]
            holds, run_len = [], 0
            for x in d:
                if x > jump_thr:
                    holds.append(run_len + 1)   # treads commanded until (incl.) the one that moved
                    run_len = 0
                else:
                    run_len += 1
            # reversal: back-commanded distance from the top before the first detectable backward motion
            top_t = tc[g["top"]]
            peak = float(rel[(t > top_t - 0.3) & (t <= top_t)].mean())
            back = (t > top_t) & (t <= tc[g["b"] - 1])
            ib = np.flatnonzero(back & (rel < peak - thr))
            rev = None
            if ib.size:
                kc = np.searchsorted(tc, t[ib[0]], side="right") - 1
                rev = float(cmds[-1] - plan[kc])
            out.append({"kind": "stair", "step": g["step"], "holds": holds, "jumps": jumps.tolist(),
                        "settled_err": (ends - cmds).tolist(), "reversal": rev})
    return out


def joint_threshold(run, t_rows, q_rows):
    """Per joint: |jcmd target - reading| (mrad) at the reading rows where the reading changes by > 0.5 mrad, with
    the target the latest jcmd sent >= 100 ms earlier (so the servo has received it)."""
    jc = run["z"]["jcmd"]
    out = {j: [] for j in range(6)}
    for i in range(1, len(t_rows)):
        k = np.searchsorted(jc[:, 0], t_rows[i] - 0.10, side="right") - 1
        if k < 0:
            continue
        for j in range(6):
            if abs(q_rows[i, j] - q_rows[i - 1, j]) > 5e-4:
                out[j].append(abs(jc[k, 2 + j] - q_rows[i - 1, j]) * 1e3)
    return out


def metrics(run, t_rows, q_rows):
    along, side = progress(run, q_rows)
    return {"steps": steps(run["z"]["cmd"], t_rows, along, side, int(run["s"]["args"]["hold_ticks"])),
            "segments": ramps_stairs(run, t_rows, along), "joint_thr": joint_threshold(run, t_rows, q_rows)}


# ------------------------------------------------------------------ sim replay
def replay(run, delay_s, dz_rad, seed=0, reading_stick=True):
    """Open-loop replay of the real jcmd stream from the real start joints; sim readings at the real reading rows."""
    cell = _cell()
    J, jc = run["z"]["joint"], run["z"]["jcmd"]
    t_a = jc[0, 0] - 0.3
    k0 = max(np.searchsorted(J[:, 0], t_a, side="right") - 1, 0)
    p = CellParams(delay_s=float(delay_s), dead_zone=None if dz_rad is None else list(dz_rad),
                   reading_stick=bool(reading_stick))
    cell.remove_bodies()
    cell.set_params(p, seed=seed)
    cell.reset_joints(J[k0, 2:8])
    t_end = J[-1, 0]
    T, Q = [], []
    k = 0
    while t_a + cell.t < t_end + 1e-9:
        tw = t_a + cell.t
        while k < len(jc) and jc[k, 0] <= tw + 1e-9:
            cell.send_command(jc[k, 2:8])
            k += 1
        cell.tick()
        T.append(t_a + cell.t)
        Q.append(cell.encoders())
    T, Q = np.array(T), np.array(Q)
    rows = J[:, 0][(J[:, 0] >= T[0])]
    idx = np.clip(np.searchsorted(T, rows, side="right") - 1, 0, len(T) - 1)
    return rows, Q[idx]


def real_metrics(run):
    J = run["z"]["joint"]
    t_a = run["z"]["jcmd"][0, 0] - 0.3
    m = J[:, 0] >= t_a + 0.01
    return metrics(run, J[m, 0], J[m, 2:8])


def sim_metrics(args):
    path, delay_s, dz, seed, stick = args
    run = load_run(path)
    t, q = replay(run, delay_s, dz, seed, stick)
    return metrics(run, t, q)


# ------------------------------------------------------------------ summary rows (HANDOFF 17 table)
def _vals(ms, key, sel):
    return [st[key] for m in ms for st in m["steps"] if sel(st) and st[key] is not None]


def summarize(by_run):
    """by_run: {run short name: [metrics, ...]} -> acceptance rows {row: values list}."""
    R = {}
    g = lambda n: by_run.get(n, [])  # noqa: E731
    up = lambda st: True  # noqa: E731
    R["0.5 mm step: travel (mm)"] = [abs(st["travel"]) for m in g("222049") for st in m["steps"]]
    zr = g("223905") + g("222240")
    R["0.9 mm -tool_z: first motion (ms)"] = _vals(zr, "delay_ms", up)
    R["0.9 mm -tool_z: moved share (of steps)"] = [float(st["delay_ms"] is not None) for m in zr for st in m["steps"]]
    R["0.9 mm -tool_z: travel (mm)"] = [abs(st["travel"]) for m in zr for st in m["steps"]]
    R["0.9 mm -tool_z: sideways (mm)"] = [abs(st["side_mm"]) for m in zr for st in m["steps"]]
    xr = g("224447")
    R["0.9 mm tool_x: first motion (ms)"] = _vals(xr, "delay_ms", lambda st: abs(abs(st["step"]) - 0.9) < 1e-6)
    R["0.9 mm tool_x: travel (mm)"] = [abs(st["travel"]) for m in xr for st in m["steps"] if abs(abs(st["step"]) - 0.9) < 1e-6]
    for ax, n in (("x", "225807"), ("y", "225847"), ("z", "225709")):
        rr = g(n)
        R[f"0.27 deg turn tool_{ax}: travel (deg)"] = [abs(st["travel"]) for m in rr for st in m["steps"]]
        if ax != "z":
            R[f"0.27 deg turn tool_{ax}: first motion (ms)"] = _vals(rr, "delay_ms", up)
            R[f"0.27 deg turn tool_{ax}: t90 (ms)"] = _vals(rr, "t90_ms", up)
    for n, lab in (("222832", "-tool_z"), ("224447", "tool_x"), ("225807", "turn tool_x"), ("225847", "turn tool_y"),
                   ("225709", "turn tool_z")):
        for m in g(n):
            for sg in m["segments"]:
                if sg.get("kind") == "ramp":
                    u = "deg" if lab.startswith("turn") else "mm"
                    sp = f"{sg['speed']:g}"
                    R.setdefault(f"ramp {sp} {u}/s {lab}: lag (ms)", []).append(sg["lag_ms"])
                    R.setdefault(f"ramp {sp} {u}/s {lab}: first motion after ({u})", []).append(sg["first_after"])
                    R.setdefault(f"ramp {sp} {u}/s {lab}: rest short ({u})", []).append(sg["rest_short"])
                elif sg.get("kind") == "stair":
                    u = "deg" if lab.startswith("turn") else "mm"
                    st = f"stair {sg['step']:g} {u} {lab}"
                    R.setdefault(f"{st}: treads held per jump", []).extend(sg["holds"])
                    R.setdefault(f"{st}: jump ({u})", []).extend(sg["jumps"])
                    R.setdefault(f"{st}: settled error ({u})", []).extend(sg["settled_err"])
                    R.setdefault(f"{st}: reversal back ({u})", []).append(sg["reversal"])
    jt = {}
    for ms in by_run.values():
        for m in ms:
            for j, v in m["joint_thr"].items():
                jt.setdefault(int(j), []).extend(v)
    for j in range(6):
        R[f"joint {j + 1}: |target - reading| at a reading move (mrad)"] = jt.get(j, [])
    return {k: [x for x in v if x is not None] for k, v in R.items()}


def _tol(row):
    if "treads" in row:
        return 1.0
    return 15.0 if "(ms)" in row else (0.03 if "(deg)" in row else 0.1)


def row_pass(real, sim, row):
    """Pass rule: sim median inside the real [min, max] +- tolerance (15 ms / 0.1 mm / 0.03 deg / 1 tread). With one
    real value (ramps, reversal) this is the value +- tolerance."""
    if not sim or not real:
        return None
    m = float(np.median(sim))
    return min(real) - _tol(row) <= m <= max(real) + _tol(row)


def table(res, cols):
    """Markdown acceptance table over EVERY scored row (joint-level rows are diagnostic, not scored)."""
    f = lambda v: "–" if not v else f"{np.median(v):.2f} [{min(v):.2f}, {max(v):.2f}]"  # noqa: E731
    lines = ["| row | real: median [min, max] | " + " | ".join(f"{c}: median [min, max] | pass" for c in cols) + " |",
             "|---|---|" + "---|---|" * len(cols)]
    score = {c: [0, 0] for c in cols}
    for row, rv in res["real"].items():
        if row.startswith("joint") or not rv:
            continue
        cells = []
        for c in cols:
            p = row_pass(rv, res[c].get(row, []), row)
            score[c][0] += bool(p)
            score[c][1] += 1
            cells.append(f"{f(res[c].get(row, []))} | {'yes' if p else '**NO**'}")
        lines.append(f"| {row} | {f(rv)} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("Rows passed: " + ", ".join(f"{c} {s[0]} / {s[1]}" for c, s in score.items()))
    return "\n".join(lines), score


def score(res_cfg, real):
    rows = [r for r, v in real.items() if v and not r.startswith("joint")]
    ps = [bool(row_pass(real[r], res_cfg.get(r, []), r)) for r in rows]
    return sum(ps), len(rows), [r for r, p in zip(rows, ps) if not p]


def coord_descent(real, ex, reading_stick, s0, d0, budget_s, log):
    """HANDOFF 17-P: per-joint scale s_j (theta_j = s_j x floor_j) and delay by coordinate descent on the acceptance
    score (one replay per run per config, seed 0, as the first grid). Ties keep the current value."""
    import time
    t0 = time.time()
    short = lambda p: Path(p).name[-7:-1]  # noqa: E731

    def evaluate(s, d):
        dz = (np.asarray(s) * FLOOR_MRAD * 1e-3).tolist()
        outs = list(ex.map(sim_metrics, [(p, d * 1e-3, dz, 0, reading_stick) for p in RUNS]))
        res = summarize({short(p): [m] for p, m in zip(RUNS, outs)})
        return score(res, real), res

    s, d = list(s0), float(d0)
    (best, n, fails), _ = evaluate(s, d)
    hist = [{"s": list(s), "d_ms": d, "score": best}]
    log(f"start s={s} d={d} score={best}/{n}")
    grid_s = [round(x, 2) for x in np.arange(0.3, 1.31, 0.1)]
    for sweep in range(4):
        improved = False
        for coord in list(range(6)) + ["d"]:
            vals = [0, 10, 20, 30, 40] if coord == "d" else grid_s
            for v in vals:
                if time.time() - t0 > budget_s:
                    log("time budget reached")
                    return s, d, best, n, fails, hist
                s2, d2 = list(s), d
                if coord == "d":
                    if v == d:
                        continue
                    d2 = float(v)
                else:
                    if abs(v - s[coord]) < 1e-9:
                        continue
                    s2[coord] = v
                (sc, _, fl), _ = evaluate(s2, d2)
                hist.append({"s": s2, "d_ms": d2, "score": sc})
                if sc > best:
                    s, d, best, fails, improved = s2, d2, sc, fl, True
                    log(f"sweep {sweep} {coord}={v}: score {sc}/{n}  s={s} d={d}")
        if not improved:
            break
    return s, d, best, n, fails, hist


def q(v, p):
    return float(np.percentile(v, p)) if len(v) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["real", "grid", "accept", "table", "cd"])
    ap.add_argument("--budget-s", type=float, default=1700.0, help="cd: time budget")
    ap.add_argument("--s0", type=float, nargs=6, default=[0.8] * 6, help="cd: start scales")
    ap.add_argument("--d0", type=float, default=20.0, help="cd: start delay (ms)")
    ap.add_argument("--dz-scales-j", type=float, nargs=12, default=None,
                    help="accept: per-joint scale ranges lo1 hi1 ... lo6 hi6 (theta_j = U[lo_j, hi_j] x floor_j)")
    ap.add_argument("--inputs", nargs="*", default=[], help="table: result json files (their configs become columns)")
    ap.add_argument("--delays-ms", type=float, nargs="*", default=[0, 20, 40, 60, 80, 100])
    ap.add_argument("--dz-scales", type=float, nargs="*", default=[0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ap.add_argument("--dz-abs", type=float, nargs="*", default=None,
                    help="grid: theta the same on every joint (mrad) instead of scale x floor")
    ap.add_argument("--delay", type=float, nargs=2, default=None, help="accept: delay range (s)")
    ap.add_argument("--dz-scale", type=float, nargs=2, default=None, help="accept: theta_j = U[lo, hi] x floor_j")
    ap.add_argument("--dz-range", type=float, nargs=2, default=None, help="accept: theta_j = U[lo, hi] mrad, every joint")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--reading", choices=["stick", "true"], default="stick",
                    help="sim reading: stick-slip model (12-14 gate) or the true joint position")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.mode == "table":
        res, cols = {}, []
        for fpath in a.inputs:
            d = json.loads(Path(fpath).read_text())
            res.setdefault("real", d["real"])
            for k, v in d.items():
                if k not in ("real", "params"):
                    name = f"{Path(fpath).stem}:{k}"
                    res[name] = v
                    cols.append(name)
        txt, score = table(res, cols)
        Path(a.out).write_text(txt + "\n")
        print(txt)
        return
    short = lambda p: Path(p).name[-7:-1]  # noqa: E731
    real = {short(p): [real_metrics(load_run(p))] for p in RUNS}
    res = {"real": summarize(real)}
    if a.mode == "cd":
        logf = open(str(a.out) + ".log", "w")

        def log(m):
            print(m, flush=True)
            logf.write(m + "\n")
            logf.flush()
        with ProcessPoolExecutor(max_workers=max(1, a.workers)) as ex:
            s, d, best, n, fails, hist = coord_descent(res["real"], ex, a.reading == "stick", a.s0, a.d0, a.budget_s, log)
        Path(a.out).write_text(json.dumps({"s": s, "d_ms": d, "score": best, "n_rows": n, "fails": fails,
                                           "history": hist, "params": vars(a)}, indent=1))
        log(f"best s={s} d={d} score={best}/{n}")
        return
    jobs, keys = [], []
    if a.mode == "grid":
        for d in a.delays_ms:
            for c in (a.dz_abs if a.dz_abs is not None else a.dz_scales):
                if a.dz_abs is not None:
                    dz, lab = (None if c == 0 else [c * 1e-3] * 6), f"d{d:g}_t{c:g}"
                else:
                    dz, lab = (None if c == 0 else (c * FLOOR_MRAD * 1e-3).tolist()), f"d{d:g}_c{c:g}"
                for p in RUNS:
                    jobs.append((p, d * 1e-3, dz, 0, a.reading == "stick"))
                    keys.append((lab, short(p)))
    elif a.mode == "accept":
        rng = np.random.default_rng(20261215)
        for p in RUNS:
            for s in range(a.seeds):
                d = rng.uniform(*a.delay)
                if a.dz_scales_j is not None:
                    lo, hi = np.asarray(a.dz_scales_j[0::2]), np.asarray(a.dz_scales_j[1::2])
                    dz = (rng.uniform(lo, hi) * FLOOR_MRAD * 1e-3).tolist()
                else:
                    dz = None
                dz = dz if dz is not None else ((rng.uniform(*a.dz_range, 6) * 1e-3).tolist() if a.dz_range is not None
                      else (rng.uniform(*a.dz_scale, 6) * FLOOR_MRAD * 1e-3).tolist())
                jobs.append((p, d, dz, s, a.reading == "stick"))
                keys.append(("accept", short(p)))
    with ProcessPoolExecutor(max_workers=max(1, a.workers)) as ex:
        outs = list(ex.map(sim_metrics, jobs))
    by = {}
    for (cfg, r), m in zip(keys, outs):
        by.setdefault(cfg, {}).setdefault(r, []).append(m)
    for cfg, br in by.items():
        res[cfg] = summarize(br)
    res["params"] = vars(a)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("saved", a.out)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
