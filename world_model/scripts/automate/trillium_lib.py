"""Pure decisions of the Trillium learner chain (trillium_learner.sh) and the rs2 remote rounds
(online_automate_remote.sh), 2026-11-29: the user moved training to Trillium (4 x H100) and keeps the collection on
rs2. Standard library only; every function here is tested on a CPU (tests/test_trillium_remote.py).

Round schedule (the user's rule):
    s_R = 5500 + 5000 (R - 1)
    round 1 starts when the learner reads the pool (its newest start / resume record has --online <pool>) and has
    logged step >= s_1 and its last.pt is at step >= s_1; round R > 1 needs in addition that the learner has read
    round R-1 (a data record of its newest unbroken run lists r<R-1>, as online_automate.sh learner_state).
    The round's model is the newest last.pt, accepted when its own step >= s_R.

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
    python trillium_lib.py ready <R> <ok> <step> <seen>               -> exit 0 when the round may start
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


def round_ready(r: int, ok: int, step: int, seen: int) -> bool:
    """The learner side of the schedule (module docstring); the model's own step is checked after the pull."""
    if not ok or step < round_target(r):
        return False
    return r == 1 or seen >= 0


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
