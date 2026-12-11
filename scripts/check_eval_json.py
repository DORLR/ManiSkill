"""Strict validator for cached `eval_live_cam.py` JSON outputs (prevents stale/corrupted skip-guard reuse).

Exits 0 iff the JSON exists, parses cleanly, matches the expected suite & u_cap, has
`zero_skip_full_denominator is True`, `noise_enabled is True`, `total_episodes > 0`,
contains EVERY required controller name with `total == total_episodes` and finite `micro_rate` /
`macro_rate` (and exact 4-port `A/B/C/D` `by_group` keys when `suite == "dev"`), and is >= mtime
of every `--newer-than` file AND every `.pt` / `closed_spiral:<json>` path embedded in `--controllers`.
Exits 1 otherwise (never raises unhandled tracebacks in bash conditionals).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

EXPECTED_DEV_PORTS = frozenset({"A", "B", "C", "D"})
CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = (
    CODE_ROOT.parent
    if (CODE_ROOT.name == "code" and not (CODE_ROOT / "data/split.json").exists() and (CODE_ROOT.parent / "data/split.json").exists())
    else CODE_ROOT
)


def _resolve(p_str: str) -> Path:
    p = Path(p_str)
    return p if p.is_absolute() else (ROOT / p)


def _is_finite_num(v: object) -> bool:
    return (not isinstance(v, bool)) and isinstance(v, (int, float)) and math.isfinite(float(v))


def _is_exact_int(v: object) -> bool:
    return (not isinstance(v, bool)) and isinstance(v, int)


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate cached eval_live_cam.py JSON completeness")
    ap.add_argument("--json", required=True, help="Path to eval JSON")
    ap.add_argument("--suite", required=True, help="Expected suite name")
    ap.add_argument("--u-cap", type=float, default=None, help="Optional expected u_cap_mm")
    ap.add_argument("--steps", type=int, default=160, help="Expected rollout horizon steps (default: 160)")
    ap.add_argument("--min-episodes", type=int, default=1, help="Minimum required total_episodes (default: 1)")
    ap.add_argument("--controllers", nargs="+", required=True, help="Exact required controller specs (`name=spec` or `name`)")
    ap.add_argument("--newer-than", nargs="*", default=[], help="Optional extra dependency files the JSON must be >= mtime of")
    args = ap.parse_args()

    jp = _resolve(args.json)
    if not jp.is_file() or jp.stat().st_size == 0:
        return 1
    j_mtime = jp.stat().st_mtime

    dep_paths: list[Path] = [_resolve(dep) for dep in args.newer_than]
    expected_names: list[str] = []
    for raw_c in args.controllers:
        if "=" in raw_c:
            cname, cspec = raw_c.split("=", 1)
            cname = cname.strip()
            cspec = cspec.strip()
            if cspec.endswith(".pt"):
                dep_paths.append(_resolve(cspec))
            elif cspec.startswith("closed_spiral:"):
                dep_paths.append(_resolve(cspec.split(":", 1)[1]))
        else:
            cname = raw_c.strip()
        if not cname:
            return 1
        expected_names.append(cname)

    for dp in dep_paths:
        if not dp.is_file() or j_mtime < dp.stat().st_mtime:
            return 1

    try:
        data = json.loads(jp.read_text(encoding="utf-8"))
    except Exception:
        return 1

    if not isinstance(data, dict):
        return 1
    if data.get("suite") != args.suite:
        return 1
    if data.get("zero_skip_full_denominator") is not True:
        return 1
    if data.get("noise_enabled") is not True:
        return 1
    if args.u_cap is not None:
        got_u = data.get("u_cap_mm")
        if (not _is_finite_num(got_u)) or (not math.isclose(float(got_u), float(args.u_cap), abs_tol=1e-4)):
            return 1

    got_steps = data.get("steps")
    if (not _is_exact_int(got_steps)) or int(got_steps) != int(args.steps):
        return 1

    tot = data.get("total_episodes")
    if (not _is_exact_int(tot)) or int(tot) < int(args.min_episodes):
        return 1

    summaries = data.get("summaries")
    episodes = data.get("episodes")
    if not isinstance(summaries, dict) or not isinstance(episodes, dict):
        return 1
    if list(summaries.keys()) != expected_names:
        return 1

    for name in expected_names:
        sm = summaries.get(name)
        ep_list = episodes.get(name)
        if not isinstance(sm, dict) or not isinstance(ep_list, list) or len(ep_list) != int(tot):
            return 1
        sm_tot = sm.get("total")
        if (not _is_exact_int(sm_tot)) or int(sm_tot) != int(tot):
            return 1
        if not _is_finite_num(sm.get("micro_rate")):
            return 1
        if not _is_finite_num(sm.get("macro_rate")):
            return 1
        if args.suite == "dev":
            bg = sm.get("by_group")
            if (not isinstance(bg, dict)) or set(bg.keys()) != EXPECTED_DEV_PORTS:
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
