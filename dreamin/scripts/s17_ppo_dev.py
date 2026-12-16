"""HANDOFF 17-Z: helpers of s17_ppo_chain.sh.
--upto c --out F : merge RES/dev_c1..c.json (same suites, seed and episode list; per-episode `roll` dicts united)
                   into one dev JSON for v2_select_dev.py.
--check-ours SEL : exit 0 iff the PPO selection's pooled_macro >= the best headline (selected_data.json) pooled_macro
                   among our finished Section 17 runs; exit 1 otherwise (also when no run of ours is finished)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[2]
OURS = ["baseline", "stopmargin_s0", "stopmargin_s1", "stopmargin_s2"]


def merge(res: Path, upto: int) -> dict:
    out = None
    for c in range(1, upto + 1):
        p = res / f"dev_c{c}.json"
        if not p.is_file():
            continue
        d = json.loads(p.read_text())
        if not d.get("complete"):
            raise ValueError(f"{p} incomplete")
        if out is None:
            out = d
            continue
        if d["seed"] != out["seed"] or set(d["suites"]) != set(out["suites"]):
            raise ValueError(f"{p}: seed / suites differ")
        out["controllers"] += d["controllers"]
        for su, sd in d["suites"].items():
            eo = out["suites"][su]["episodes"]
            if len(eo) != len(sd["episodes"]):
                raise ValueError(f"{p}: {su} episode count differs")
            for a, b in zip(eo, sd["episodes"]):
                if a.get("group") != b.get("group") or a.get("eps") != b.get("eps"):
                    raise ValueError(f"{p}: {su} episode lists differ")
                a["roll"].update(b["roll"])
            out["suites"][su]["controllers"].update(sd["controllers"])
    if out is None:
        raise ValueError("no dev chunk json")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--upto", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--check-ours", default="")
    a = ap.parse_args()
    if a.check_ours:
        mine = json.loads(Path(a.check_ours).read_text())["selected"][a.name]["pooled_macro"]
        ours = []
        for n in OURS:
            p = R / "results_piper_s17" / n / "selected_data.json"
            if p.is_file():
                ours.append((json.loads(p.read_text())["selected"][n]["pooled_macro"], n))
        if not ours:
            print(f"[17-Z] ppo dev {mine:.4f}; no finished run of ours yet")
            return 1
        best = max(ours)
        print(f"[17-Z] ppo dev pooled_macro {mine:.4f} vs ours {best[0]:.4f} ({best[1]})")
        return 0 if mine >= best[0] else 1
    Path(a.out).write_text(json.dumps(merge(Path(a.res), a.upto)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
