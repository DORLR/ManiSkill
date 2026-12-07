"""DreamIn v2 dev selection: pick one checkpoint / config per variant from the 0-CAD live dev sweep.

Input: the `v2_eval_cadfree.py` JSON evaluated ONLY on suites `dev` + `dev_inj` with controllers named
`<variant>@<tag>` (e.g. `cat_ar_mp03_s0@r07`, `spiral_v2@k0`, `straight_push@fixed`).
Guards: refuses incomplete, `--limit`-truncated, `--diag-only`, or non-90/90 episode files, and refuses any
suite other than `{dev, dev_inj}`.
Score per controller = pooled micro strict success across `dev` (90 eps) + `dev_inj` (90 eps) (full denominator).
Tie-break: more successes in `dev_inj` (harder half) -> higher 4-port pooled macro -> earlier rank for `k*`
(spiral tuner order) or later round for `r*` checkpoints.
Output: `selected_v2_dev.json` with `selection_split = "dev"` and the selected `name=spec` for final eval.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

EXPECTED_DEV_EPISODES = 90


def _tie_key(tag: str) -> tuple[int, int]:
    """Prefer higher round for `rNN` checkpoints, lower rank for `kN` spiral configs, else stable 0."""
    if len(tag) >= 2 and tag[0] == "r" and tag[1:].isdigit():
        return (1, int(tag[1:]))
    if len(tag) >= 2 and tag[0] == "k" and tag[1:].isdigit():
        return (1, -int(tag[1:]))
    return (0, 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-json", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    d = json.loads(Path(args.dev_json).read_text(encoding="utf-8"))
    if d.get("protocol") != "dreamin_v2_cadfree":
        raise ValueError("not a v2 eval json")
    if d.get("complete") is not True:
        raise ValueError("INCOMPLETE GUARD: dev eval JSON missing complete=True (possible mid-run crash)")
    if int(d.get("limit", 0)) != 0:
        raise ValueError(f"SMOKE GUARD: refusing --limit={d.get('limit')} dev JSON for checkpoint selection")
    if bool(d.get("diag_only", False)):
        raise ValueError("DIAG GUARD: refusing --diag-only JSON for checkpoint selection")
    if set(d["suites"]) != {"dev", "dev_inj"}:
        raise ValueError(f"LEAKAGE GUARD: selection json must contain exactly dev + dev_inj, got {sorted(d['suites'])}")
    for sp in ("dev", "dev_inj"):
        tot = int(d["suites"][sp]["error_summary"]["total"])
        if tot != EXPECTED_DEV_EPISODES:
            raise ValueError(f"EPISODE COUNT GUARD: {sp} has {tot} episodes, expected {EXPECTED_DEV_EPISODES}")

    spec_by_name = {}
    for s in d["controllers"]:
        nm, spec = (x.strip() for x in s.split("=", 1))
        spec_by_name[nm] = spec
    table: dict[str, list] = {}
    for nm in spec_by_name:
        if "@" not in nm:
            raise ValueError(f"controller name {nm!r} must be <variant>@<tag>")
        var, tag = nm.split("@", 1)
        c_dev = d["suites"]["dev"]["controllers"][nm]
        c_inj = d["suites"]["dev_inj"]["controllers"][nm]
        k_dev, n_dev = int(c_dev["strict"]), int(c_dev["total"])
        k_inj, n_inj = int(c_inj["strict"]), int(c_inj["total"])
        if n_dev != EXPECTED_DEV_EPISODES or n_inj != EXPECTED_DEV_EPISODES:
            raise ValueError(f"Controller {nm} counts ({n_dev}, {n_inj}) != ({EXPECTED_DEV_EPISODES}, {EXPECTED_DEV_EPISODES})")
        pooled_macro = 0.5 * (float(c_dev["macro_by_group"]) + float(c_inj["macro_by_group"]))
        table.setdefault(var, []).append({
            "name": nm,
            "tag": tag,
            "spec": spec_by_name[nm],
            "dev": k_dev / n_dev,
            "dev_inj": k_inj / n_inj,
            "pooled": (k_dev + k_inj) / (n_dev + n_inj),
            "pooled_macro": pooled_macro,
            "k_inj": k_inj,
        })
    selected = {}
    for var, rows in table.items():
        rows.sort(key=lambda r: (r["pooled"], r["k_inj"], r["pooled_macro"], _tie_key(r["tag"])), reverse=True)
        best = rows[0]
        selected[var] = {
            "name": var,
            "spec": best["spec"],
            "tag": best["tag"],
            "pooled": round(best["pooled"], 4),
            "pooled_macro": round(best["pooled_macro"], 4),
            "dev": round(best["dev"], 4),
            "dev_inj": round(best["dev_inj"], 4),
            "all": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows],
        }
        print(
            f"{var:24s} -> {best['tag']:8s} pooled={best['pooled']:.4f} "
            f"(macro={best['pooled_macro']:.4f}) dev={best['dev']:.4f} dev_inj={best['dev_inj']:.4f}",
            flush=True,
        )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + f".{os.getpid()}.tmp")
    payload = {"complete": True, "selection_split": "dev", "source": str(args.dev_json), "selected": selected}
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, out)


if __name__ == "__main__":
    main()
