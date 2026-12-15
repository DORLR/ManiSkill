"""DreamIn v2 dev selection: pick ONE checkpoint per variant from 0-CAD live `dev + dev_inj` sweep.

Primary selection metric (user-mandated):
  **4-port equal-weight macro strict success** — compute each port's (A, B, C, D) exact strict success rate
  directly from `episodes` using exact rational arithmetic (`fractions.Fraction`), average the 4 ports equally
  on `dev` and on `dev_inj`, then take the mean across `dev` and `dev_inj`.
Deterministic tie-break order (all exact rational / integer / lexicographic):
  1. `pooled_macro` (higher wins)
  2. `dev_inj_macro` (harder half, higher wins)
  3. `pooled_micro` (higher wins)
  4. `_round_num(tag)` (higher round `rNN` wins)
  5. `tag` lexicographic ascending (deterministic final tie-break across `min_p`, e.g. `mp03_r15` before `mp15_r15`)

Input: `v2_eval_cadfree.py` JSON evaluated ONLY on `{dev, dev_inj}` with controllers named `<variant>@<tag>`
(e.g. `cat_ar_s0@mp03_r07`, `cat_ar_s0@mp15_r11`, `cont_mse_s0@r09`, `straight_push@fixed`).
Guards: refuses incomplete, `--limit`-truncated, `--diag-only`, empty controllers, non-90/90, or non-`{dev, dev_inj}` files.
Output: `selected_v2_dev.json` with `complete = True`, `selection_split = "dev"`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from fractions import Fraction
from pathlib import Path

EXPECTED_DEV_EPISODES = 90
PORTS = ("A", "B", "C", "D")


def _round_num(tag: str) -> int:
    m = re.search(r"(?:^|_)r(\d+)$", tag)
    return int(m.group(1)) if m else -1


def _exact_suite_counts(recs: list[dict], ctrl_name: str) -> tuple[dict[str, Fraction], Fraction, int, int]:
    """Compute exact per-port Fraction rates and micro Fraction directly from episode records."""
    if len(recs) != EXPECTED_DEV_EPISODES:
        raise ValueError(f"EPISODE COUNT GUARD: got {len(recs)} episodes, expected {EXPECTED_DEV_EPISODES}")
    groups = {str(r["group"]) for r in recs}
    if groups != set(PORTS):
        raise ValueError(f"Expected exact 4-port groups {PORTS}, got {sorted(groups)}")
    by_port: dict[str, Fraction] = {}
    k_tot = 0
    for p in PORTS:
        sub = [bool(r["roll"].get(ctrl_name, {}).get("strict", False)) for r in recs if str(r["group"]) == p]
        if not sub:
            raise ValueError(f"Empty port {p}")
        kp = sum(sub)
        k_tot += kp
        by_port[p] = Fraction(kp, len(sub))
    macro = sum(by_port.values(), Fraction(0)) / Fraction(len(PORTS))
    return by_port, macro, k_tot, len(recs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-json", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    d = json.loads(Path(args.dev_json).read_text(encoding="utf-8"))
    if d.get("protocol") not in ("dreamin_v2_cadfree", "dreamin_piper_v1"):   # PiPER: scripts/piper_eval.py
        raise ValueError("not a v2 / PiPER eval json")
    if d.get("complete") is not True:
        raise ValueError("INCOMPLETE GUARD: dev eval JSON missing complete=True")
    if int(d.get("limit", 0)) != 0:
        raise ValueError(f"SMOKE GUARD: refusing --limit={d.get('limit')} dev JSON")
    if bool(d.get("diag_only", False)):
        raise ValueError("DIAG GUARD: refusing --diag-only JSON")
    if set(d["suites"]) != {"dev", "dev_inj"}:
        raise ValueError(f"LEAKAGE GUARD: selection json must contain exactly dev + dev_inj, got {sorted(d['suites'])}")

    dev_recs = d["suites"]["dev"]["episodes"]
    inj_recs = d["suites"]["dev_inj"]["episodes"]
    for sp, recs in (("dev", dev_recs), ("dev_inj", inj_recs)):
        tot = int(d["suites"][sp]["error_summary"]["total"])
        if tot != EXPECTED_DEV_EPISODES or len(recs) != EXPECTED_DEV_EPISODES:
            raise ValueError(
                f"EPISODE COUNT GUARD: {sp} has summary={tot}, episodes={len(recs)}, expected {EXPECTED_DEV_EPISODES}"
            )

    spec_by_name = {}
    for s in d["controllers"]:
        nm, spec = (x.strip() for x in s.split("=", 1))
        spec_by_name[nm] = spec
    if not spec_by_name:
        raise ValueError("EMPTY GUARD: dev eval JSON has zero controllers")

    table: dict[str, list] = {}
    for nm in spec_by_name:
        if "@" not in nm:
            raise ValueError(f"controller name {nm!r} must be <variant>@<tag>")
        var, tag = nm.split("@", 1)
        dev_bp, dev_macro, k_dev, n_dev = _exact_suite_counts(dev_recs, nm)
        inj_bp, inj_macro, k_inj, n_inj = _exact_suite_counts(inj_recs, nm)
        pooled_macro = (dev_macro + inj_macro) / Fraction(2)
        pooled_micro = Fraction(k_dev + k_inj, n_dev + n_inj)
        table.setdefault(var, []).append({
            "name": nm,
            "tag": tag,
            "spec": spec_by_name[nm],
            "_key": (pooled_macro, inj_macro, pooled_micro, _round_num(tag)),
            "pooled_macro": float(pooled_macro),
            "dev_macro": float(dev_macro),
            "dev_inj_macro": float(inj_macro),
            "pooled_micro": float(pooled_micro),
            "dev_micro": k_dev / n_dev,
            "dev_inj_micro": k_inj / n_inj,
            "dev_by_port": {p: round(float(dev_bp[p]), 4) for p in PORTS},
            "dev_inj_by_port": {p: round(float(inj_bp[p]), 4) for p in PORTS},
        })

    selected = {}
    for var, rows in table.items():
        # Sort ascending by tag first, then stable-sort descending by exact rational/int key
        # so exact 4-way ties deterministically pick lexicographically smaller tag (e.g. mp03 before mp15).
        rows.sort(key=lambda r: r["tag"])
        rows.sort(key=lambda r: r["_key"], reverse=True)
        best = rows[0]
        clean_rows = [
            {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "_key"}
            for r in rows
        ]
        selected[var] = {
            "name": var,
            "spec": best["spec"],
            "tag": best["tag"],
            "pooled_macro": round(best["pooled_macro"], 4),
            "dev_macro": round(best["dev_macro"], 4),
            "dev_inj_macro": round(best["dev_inj_macro"], 4),
            "pooled_micro": round(best["pooled_micro"], 4),
            "dev_by_port": best["dev_by_port"],
            "dev_inj_by_port": best["dev_inj_by_port"],
            "all": clean_rows,
        }
        print(
            f"{var:20s} -> {best['tag']:10s} macro={best['pooled_macro']:.4f} "
            f"(dev={best['dev_macro']:.4f}, inj={best['dev_inj_macro']:.4f}) micro={best['pooled_micro']:.4f}",
            flush=True,
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + f".{os.getpid()}.tmp")
    payload = {
        "complete": True,
        "selection_split": "dev",
        "primary_metric": "4_port_equal_weight_macro",
        "source": str(args.dev_json),
        "selected": selected,
    }
    try:
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, out)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    main()
