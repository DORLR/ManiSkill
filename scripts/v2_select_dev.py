"""DreamIn v2 dev selection: pick one checkpoint / config per variant from the 0-CAD live dev sweep.

Input: the `v2_eval_cadfree.py` JSON evaluated ONLY on suites `dev` + `dev_inj` with controllers named
`<variant>@<tag>` (e.g. `cat_ar_mp03@r07`, `spiral_v2@k1`, `straight_push@fixed`).
Score per controller = micro strict success over the pooled dev + dev_inj episodes (full denominator).
Ties -> larger number of successes in `dev_inj` (harder half) -> later tag (lexicographic).
Output: `selected_v2_dev.json` with `selection_split = "dev"` and the selected `name=spec` for final eval.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-json", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    d = json.loads(Path(args.dev_json).read_text(encoding="utf-8"))
    if d.get("protocol") != "dreamin_v2_cadfree":
        raise ValueError("not a v2 eval json")
    if set(d["suites"]) != {"dev", "dev_inj"}:
        raise ValueError(f"LEAKAGE GUARD: selection json must contain exactly dev + dev_inj, got {sorted(d['suites'])}")
    spec_by_name = {}
    for s in d["controllers"]:
        nm, spec = (x.strip() for x in s.split("=", 1))
        spec_by_name[nm] = spec
    table: dict[str, list] = {}
    for nm in spec_by_name:
        if "@" not in nm:
            raise ValueError(f"controller name {nm!r} must be <variant>@<tag>")
        var, tag = nm.split("@", 1)
        k_dev = d["suites"]["dev"]["controllers"][nm]["strict"]
        n_dev = d["suites"]["dev"]["controllers"][nm]["total"]
        k_inj = d["suites"]["dev_inj"]["controllers"][nm]["strict"]
        n_inj = d["suites"]["dev_inj"]["controllers"][nm]["total"]
        table.setdefault(var, []).append({
            "name": nm, "tag": tag, "spec": spec_by_name[nm],
            "dev": k_dev / n_dev, "dev_inj": k_inj / n_inj, "pooled": (k_dev + k_inj) / (n_dev + n_inj), "k_inj": k_inj,
        })
    selected = {}
    for var, rows in table.items():
        rows.sort(key=lambda r: (r["pooled"], r["k_inj"], r["tag"]), reverse=True)
        best = rows[0]
        selected[var] = {"name": f"{var}", "spec": best["spec"], "tag": best["tag"], "pooled": round(best["pooled"], 4),
                         "dev": round(best["dev"], 4), "dev_inj": round(best["dev_inj"], 4),
                         "all": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows]}
        print(f"{var:24s} -> {best['tag']:8s} pooled={best['pooled']:.4f} dev={best['dev']:.4f} dev_inj={best['dev_inj']:.4f}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"selection_split": "dev", "source": str(args.dev_json), "selected": selected}, indent=2), encoding="utf-8")
    os.replace(tmp, out)


if __name__ == "__main__":
    main()
