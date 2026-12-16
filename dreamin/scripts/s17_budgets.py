"""HANDOFF 17-U: Section 17 reporting / dev selection at three budgets per run.

N_r = cumulative real online steps over rounds 0..r = sum of (completed episodes x mean steps) from metrics.jsonl
(`real_online.ok` x `real_online.mean_steps`). Budgets: `r18` = rounds 0..17 (as Sections 14-15); `data` = rounds with
N_r <= 414,720 (headline); `all` = every round. For each budget the full dev sweep JSON (all rounds) is cut to the
controllers of the rounds inside the budget and passed to the unchanged `v2_select_dev.py`.

Usage: s17_budgets.py --run-dir RUNS/x --dev-json RES/dev_sweep.json --var NAME --out-dir RES
Writes OUT/rounds_steps.json, OUT/dev_<budget>.json, OUT/selected_<budget>.json, OUT/final_ctrls.txt (unique
--ctrl lines of the selected checkpoints)."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

DATA_BUDGET_STEPS = 414_720


def rounds_steps(run_dir: Path) -> list[dict]:
    rows, n_cum = [], 0.0
    for line in (run_dir / "metrics.jsonl").read_text().splitlines():
        rec = json.loads(line)
        if rec.get("stage") != "round":
            continue
        ro = rec["real_online"]
        n_r = float(ro["ok"]) * float(ro["mean_steps"])
        n_cum += n_r
        rows.append({"round": int(rec["round"]), "episodes": int(ro["ok"]), "mean_steps": float(ro["mean_steps"]),
                     "steps": round(n_r), "steps_cum": round(n_cum)})
    rows.sort(key=lambda r: r["round"])
    if [r["round"] for r in rows] != list(range(len(rows))):
        raise ValueError(f"{run_dir}: rounds not contiguous from 0")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--dev-json", required=True)
    ap.add_argument("--var", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    run_dir, out = Path(a.run_dir), Path(a.out_dir)
    rows = rounds_steps(run_dir)
    if len(rows) < 18:
        raise ValueError(f"{run_dir}: only {len(rows)} rounds (< 18)")
    budgets = {
        "r18": [r["round"] for r in rows if r["round"] <= 17],
        "data": [r["round"] for r in rows if r["steps_cum"] <= DATA_BUDGET_STEPS],
        "all": [r["round"] for r in rows],
    }
    (out / "rounds_steps.json").write_text(json.dumps({"rounds": rows, "data_budget_steps": DATA_BUDGET_STEPS,
                                                         "budgets": budgets}, indent=1))
    dev = json.loads(Path(a.dev_json).read_text())
    sel_dir = Path(__file__).resolve().parent
    ctrls = {}
    for b, rds in budgets.items():
        if not rds:
            raise ValueError(f"budget {b}: no round inside")
        keep = {f"{a.var}@r{r:02d}" for r in rds}
        d = dict(dev)
        d["controllers"] = [c for c in dev["controllers"] if c.split("=", 1)[0].strip() in keep]
        missing = keep - {c.split("=", 1)[0].strip() for c in d["controllers"]}
        if missing:
            raise ValueError(f"budget {b}: rounds missing from the dev sweep: {sorted(missing)}")
        p_dev, p_sel = out / f"dev_{b}.json", out / f"selected_{b}.json"
        p_dev.write_text(json.dumps(d))
        subprocess.run([sys.executable, str(sel_dir / "v2_select_dev.py"), "--dev-json", str(p_dev),
                        "--out", str(p_sel)], check=True)
        s = json.loads(p_sel.read_text())["selected"][a.var]
        ctrls[f"{a.var}@{s['tag']}"] = s["spec"]
        print(f"[17-U] {b}: rounds {rds[0]}..{rds[-1]} ({len(rds)}) -> {s['tag']} pooled_macro={s['pooled_macro']}")
    (out / "final_ctrls.txt").write_text("".join(f"--ctrl\n{k}={v}\n" for k, v in sorted(ctrls.items())))


if __name__ == "__main__":
    main()
