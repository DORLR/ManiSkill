"""Pure decisions of the Trillium learner chain (trillium_learner.sh) and the rs2 remote rounds
(online_automate_remote.sh), 2026-11-29: the user moved training to Trillium (4 x H100) and keeps the collection on
rs2. Standard library only; every function here is tested on a CPU (tests/test_trillium_remote.py).

Round schedule (the user's rule, U1 of 2026-11-29): round R uses a checkpoint whose own ck["step"] satisfies
    ck_step >= need_R = max(s_R, read_{R-1} + 1000),   s_R = 5500 + 5000 (R - 1),
    read_{R-1} = the learner step of the first data record listing r<R-1> (its newest unbroken run of such records,
    as online_automate.sh learner_state); for R = 1: ck_step >= 5500 and the learner has started with --online <pool>.
    The gate is checked on the pulled checkpoint itself (its "step"); a live learner is not required (a queue gap
    must not idle rs2): last.pt, else a kept step<N>.pt, whichever satisfies it.

Hang watchdog (one check every period inside a learner job):
    a check is "low" when log.jsonl has not grown for >= HANG_IDLE_S (25 min) AND the mean power of the job's GPUs is
    below HANG_POWER_W (200 W); HANG_CHECKS (3) consecutive low checks -> "kill" (the job kills its torchrun process
    group, the chain resumes from last.pt). A hang is recorded; HANG_MAX (3) hangs within HANG_WINDOW_S (24 h) stop
    the chain (STOP).

CLI (used by the shell scripts):
    python trillium_lib.py learner-state <log.jsonl> <pool path as the learner was given it> [r<R-1>]
        -> "<ok> <step> <seen>" (as online_automate.sh learner_state; paths compared as normalised strings: the pool
           is a Trillium path, read on rs2 from a mirrored log)
    python trillium_lib.py target <R>                                 -> s_R
    python trillium_lib.py need <R> <ok> <seen>                       -> need_R, or "none"
    python trillium_lib.py ready <R> <ok> <step> <seen>               -> exit 0 when the learner logged step >= need_R
    python trillium_lib.py pick <need> <log step> [kept steps...]     -> checkpoints worth pulling, in order
    python trillium_lib.py start-args <log.jsonl>                     -> the first start record's args (json)
    python trillium_lib.py args-gate <log.jsonl> <reference json>     -> "OK" (exit 0) / "DIFF {...}" (exit 1) / exit 3
    python trillium_lib.py chain-after <jobs.log>                     -> "stop <why>" or "continue" (chain-spin guard)
    python trillium_lib.py val500 <log.jsonl>                         -> seconds of the step-500 validation, or "none"
    python trillium_lib.py finished <pool> r<R>                       -> "traj <path>" ... "json <path>" per finished grasp
    python trillium_lib.py last-step <log.jsonl>                      -> the newest logged step (0 if none)
    python trillium_lib.py watchdog <state.json> <now> <log size> <log mtime> <power W> ...
        -> updates state.json, prints "kill" or "ok" and the reason
    python trillium_lib.py hang <hangs.log> <now>                     -> appends a hang, prints "stop" or "continue"
    python trillium_lib.py chain <run dir>                            -> "stop <why>" or "continue"
"""

from __future__ import annotations

import json
import os
import posixpath
import sys
from pathlib import Path

ROUND1_STEP, ROUND_EVERY = 5500, 5000
HANG_IDLE_S, HANG_POWER_W, HANG_CHECKS = 25 * 60, 200.0, 3
HANG_MAX, HANG_WINDOW_S = 3, 24 * 3600
ALIVE_MAX_S = 15 * 60                    # rs2: the learner counts as running while <run>/alive is younger


def round_target(r: int) -> int:
    """s_R = 5500 + 5000 (R - 1)."""
    if r < 1:
        raise ValueError(f"round {r} < 1")
    return ROUND1_STEP + ROUND_EVERY * (r - 1)


def _norm(p: str | None) -> str:
    return posixpath.normpath(p) if p else ""


def learner_state(log_text: str, pool: str, prev_round: str = "") -> tuple[int, int, int]:
    """(ok, step, seen) of a learner log (online_automate.sh learner_state): ok = the newest start / resume record has
    --online <pool>; step = the largest logged step; seen = the step of the first data record listing prev_round in
    the newest unbroken run of records listing it (-1: not read)."""
    ok, step, seen = 0, 0, -1
    for line in log_text.splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if not isinstance(r, dict):
            continue
        ev = r.get("event")
        if ev in ("start", "resume"):
            on = (r.get("args") or {}).get("online")
            ok = int(bool(on) and _norm(on) == _norm(pool))
        if isinstance(r.get("step"), int):
            step = max(step, r["step"])
        if ev == "data" and prev_round:
            if prev_round in (r.get("online_rounds") or []):
                seen = r["step"] if seen < 0 else seen
            else:
                seen = -1
    return ok, step, seen


def need_step(r: int, ok: int, seen: int) -> int | None:
    """need_R of the module docstring, or None while the round cannot start (no --online <pool>; R > 1 and r<R-1>
    not read yet)."""
    if not ok:
        return None
    if r == 1:
        return round_target(1)
    if seen < 0:
        return None
    return max(round_target(r), seen + 1000)


def round_ready(r: int, ok: int, step: int, seen: int) -> bool:
    """The learner side of the schedule: need_R known and the learner has logged a step >= need_R (the pulled
    checkpoint's own step is checked after the pull)."""
    need = need_step(r, ok, seen)
    return need is not None and step >= need


def pick_checkpoints(need: int, log_step: int, kept: list[int]) -> list[str]:
    """The checkpoints of the run dir worth pulling for need_R, in order: last.pt when the log reached need_R (its
    step is checked after the pull), then the kept step<N>.pt with N >= need_R, newest first."""
    out = ["last.pt"] if log_step >= need else []
    return out + [f"step{n}.pt" for n in sorted((k for k in kept if k >= need), reverse=True)]


ARGS_MAY_DIFFER = ("data", "out", "online", "wm_batch", "bc_batch", "accum", "device", "resume")


def start_args(log_text: str) -> dict | None:
    """The args of the FIRST start record of a learner log (None when there is none)."""
    for line in log_text.splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if isinstance(r, dict) and r.get("event") == "start":
            return dict(r.get("args") or {})
    return None


def args_diff(a: dict, b: dict, may_differ=ARGS_MAY_DIFFER) -> dict:
    """{key: (a value, b value)} for every key whose values differ, except may_differ."""
    return {k: (a.get(k, "<missing>"), b.get(k, "<missing>")) for k in sorted(set(a) | set(b))
            if k not in may_differ and a.get(k, "<missing>") != b.get(k, "<missing>")}


def chain_after_job(records: list[dict]) -> tuple[str, str]:
    """Chain-spin guard (trillium_learner.sh, end of a job): records = jobs.log, one {"job", "start_step",
    "end_step", "rc", "killed"} per finished job, oldest first. ("stop", why) when the newest job ended with a
    non-zero exit that was not a watchdog kill, or the two newest jobs both made no step progress."""
    if not records:
        return "continue", ""
    last = records[-1]
    if int(last.get("rc", 0)) != 0 and not last.get("killed"):
        return "stop", f"job {last.get('job')} ended with exit {last.get('rc')} (not a watchdog kill)"
    flat = [r for r in records[-2:] if int(r.get("end_step", 0)) <= int(r.get("start_step", 0))]
    if len(records) >= 2 and len(flat) == 2:
        return "stop", f"jobs {records[-2].get('job')} and {last.get('job')} made no step progress"
    return "continue", ""


def val500_seconds(log_text: str) -> float | None:
    """Seconds of the step-500 validation: its val record's "minutes" minus the step-500 training record's."""
    tr = va = None
    for line in log_text.splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if isinstance(r, dict) and r.get("step") == 500 and isinstance(r.get("minutes"), (int, float)):
            if r.get("event") == "val":
                va = float(r["minutes"])
            elif "it_per_s" in r:
                tr = float(r["minutes"])
    return None if tr is None or va is None else round(60.0 * (va - tr), 1)


def finished_grasps(pool: Path, rname: str) -> list[tuple[str, list[str]]]:
    """The finished grasps of a local round as train_wm320._finished_grasps (b313334) reads them: every
    <pool>/<rname>/results/*/*.json that parses and has no "error" -> (its path relative to pool, the entries' paths)."""
    out = []
    for f in sorted((Path(pool) / rname).glob("results/*/*.json")):
        try:
            s = json.loads(f.read_text())
        except (ValueError, OSError):
            continue
        if not s.get("error"):
            out.append((f.relative_to(pool).as_posix(), [e["path"] for e in s.get("entries", [])]))
    return out


def watchdog_step(state: dict, now: float, log_size: int, log_mtime: float, powers: list[float],
                  idle_s: float = HANG_IDLE_S) -> tuple[dict, str, str]:
    """One watchdog check -> (new state, "kill" | "ok", reason). state: {"size", "grown_at", "low"}, empty at the job's
    start (the first check counts as growth). log.jsonl "grows" when its size changed since the last check (grown_at =
    the file's mtime, or the previous grown_at if later). No power reading (empty list) never
    counts as low."""
    st = dict(state)
    if "size" not in st:
        st["size"], st["grown_at"] = log_size, now
    elif log_size != st["size"]:
        st["size"], st["grown_at"] = log_size, max(float(st["grown_at"]), float(log_mtime))
    idle = now - float(st["grown_at"])
    mean_w = sum(powers) / len(powers) if powers else None
    low = idle >= idle_s and mean_w is not None and mean_w < HANG_POWER_W
    st["low"] = int(st.get("low", 0)) + 1 if low else 0
    why = (f"log.jsonl idle {idle:.0f} s, mean GPU power "
           f"{'unread' if mean_w is None else f'{mean_w:.1f}'} W, low checks {st['low']}")
    return st, ("kill" if st["low"] >= HANG_CHECKS else "ok"), why


def hang_policy(hang_times: list[float], now: float) -> bool:
    """True = stop the chain: HANG_MAX hangs (this one included in hang_times) within HANG_WINDOW_S."""
    return sum(1 for t in hang_times if now - t <= HANG_WINDOW_S) >= HANG_MAX


def chain_decision(run: Path) -> tuple[str, str]:
    """("stop", why) when the run is finished (DONE.json) or stopped (STOP), else ("continue", "")."""
    run = Path(run)
    if (run / "DONE.json").exists():
        return "stop", "DONE.json (the learner finished)"
    if (run / "STOP").exists():
        lines = (run / "STOP").read_text(errors="ignore").strip().splitlines()
        return "stop", "STOP" + (f": {lines[-1]}" if lines else "")
    return "continue", ""


def last_step(log_text: str) -> int:
    s = 0
    for line in log_text.splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if isinstance(r, dict) and isinstance(r.get("step"), int):
            s = max(s, r["step"])
    return s


def _read(p: str) -> str:
    try:
        return Path(p).read_text(errors="ignore")
    except OSError:
        return ""


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__, file=sys.stderr)
        return 2
    cmd, a = argv[0], argv[1:]
    if cmd == "learner-state":
        print(*learner_state(_read(a[0]), a[1], a[2] if len(a) > 2 else ""))
    elif cmd == "target":
        print(round_target(int(a[0])))
    elif cmd == "ready":
        return 0 if round_ready(int(a[0]), int(a[1]), int(a[2]), int(a[3])) else 1
    elif cmd == "need":                                       # need <R> <ok> <seen> -> need_R or "none"
        n = need_step(int(a[0]), int(a[1]), int(a[2]))
        print("none" if n is None else n)
    elif cmd == "pick":                                       # pick <need> <log step> [kept steps...]
        print(*pick_checkpoints(int(a[0]), int(a[1]), [int(x) for x in a[2:]]))
    elif cmd == "start-args":                                 # start-args <log.jsonl> -> json of the first start's args
        sa = start_args(_read(a[0]))
        if sa is None:
            return 1
        print(json.dumps(sa, sort_keys=True))
    elif cmd == "args-gate":                                  # args-gate <log.jsonl> <reference args json file>
        sa = start_args(_read(a[0]))
        if sa is None:
            print("no start record")
            return 3
        d = args_diff(sa, json.loads(_read(a[1])))
        print("OK" if not d else "DIFF " + json.dumps(d, sort_keys=True))
        return 0 if not d else 1
    elif cmd == "chain-after":                                # chain-after <jobs.log> -> "stop <why>" or "continue"
        recs = []
        for ln in _read(a[0]).splitlines():
            try:
                recs.append(json.loads(ln))
            except ValueError:
                pass
        print(*chain_after_job(recs))
    elif cmd == "val500":
        v = val500_seconds(_read(a[0]))
        print("none" if v is None else v)
    elif cmd == "finished":                                   # finished <pool> <r<R>> -> "json <p>" / "traj <p>" lines
        for js, paths in finished_grasps(Path(a[0]), a[1]):
            for p in paths:
                print("traj", p)
            print("json", js)
    elif cmd == "last-step":
        print(last_step(_read(a[0])))
    elif cmd == "watchdog":
        f = Path(a[0])
        try:
            st = json.loads(f.read_text())
        except (OSError, ValueError):
            st = {}
        # TL_HANG_IDLE_S: tests only (the shell kill path without waiting 25 min)
        st, act, why = watchdog_step(st, float(a[1]), int(a[2]), float(a[3]), [float(x) for x in a[4:]],
                                     float(os.environ.get("TL_HANG_IDLE_S", HANG_IDLE_S)))
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(st))
        os.replace(tmp, f)
        print(act, why)
    elif cmd == "hang":
        f, now = Path(a[0]), float(a[1])
        with open(f, "a") as fh:
            fh.write(f"{now:.0f}\n")
        times = [float(x) for x in _read(str(f)).split() if x.replace(".", "", 1).isdigit()]
        print("stop" if hang_policy(times, now) else "continue")
    elif cmd == "chain":
        act, why = chain_decision(Path(a[0]))
        print(act, why)
    else:
        print(f"unknown command {cmd}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
