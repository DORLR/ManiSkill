"""HANDOFF 17-Z / 17-AA: the morning acceptance table (top of notes/REPORT_s17.md). Prints markdown.

One row per (run, budget) with a final evaluation; unfinished runs: "running, at round N (N_r steps)". Bars: 1 =
force stop < 3 % on test, unseen_f AND unseen_g; 2 = success > 70 % on unseen_f AND unseen_g. Then the PPO
comparison (criterion 3): success of ppo_warm_s* on the four suites at 414,720 real steps and at its end, the dev
success curve vs real steps of ours, and the step ratio (printed, no pass/fail)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[2]
RUNS = ["cont_mse_s0", "stopmargin_s0", "stopmargin_s1", "stopmargin_s2"]
NAMES = {"cont_mse_s0": "baseline", "stopmargin_s0": "stopmargin_s0", "stopmargin_s1": "stopmargin_s1",
         "stopmargin_s2": "stopmargin_s2"}
BUDGETS = [("data", "N_r <= 414,720 (headline)"), ("r18", "18 rounds"), ("all", "40 rounds")]
SUITES = ["test", "unseen_f", "unseen_g", "test_inj"]


def _rounds(run: Path):
    out = []
    p = run / "metrics.jsonl"
    if not p.is_file():
        return out
    cum = 0.0
    for line in p.read_text().splitlines():
        r = json.loads(line)
        if r.get("stage") == "round":
            cum += float(r["real_online"]["ok"]) * float(r["real_online"]["mean_steps"])
            out.append((int(r["round"]), cum))
    return out


def _pct(v):
    return "–" if v is None else f"{100 * v:.1f}"


def _row(label, steps, fe, key):
    s = {su: fe["suites"][su]["controllers"].get(key) for su in SUITES if su in fe["suites"]}
    g = lambda su, f: (s.get(su) or {}).get(f)
    fs = [g(su, "force_fail_rate") for su in ("test", "unseen_f", "unseen_g")]
    succ_u = [g("unseen_f", "micro"), g("unseen_g", "micro")]
    bar1 = "PASS" if all(v is not None and v < 0.03 for v in fs) else "FAIL"
    bar2 = "PASS" if all(v is not None and v > 0.70 for v in succ_u) else "FAIL"
    to = " / ".join(_pct(g(su, "timeout_rate")) for su in ("test", "unseen_f", "unseen_g"))
    return (f"| {label} | {steps} | {_pct(g('test', 'micro'))} | {_pct(g('unseen_f', 'micro'))} | "
            f"{_pct(g('unseen_g', 'micro'))} | {_pct(g('test_inj', 'micro'))} | "
            f"{' / '.join(_pct(v) for v in fs)} | {to} | {bar1} | {bar2} |")


def main():
    lines = ["| run (budget, ckpt) | real online steps | test % | unseen_f % | unseen_g % | test_inj % | "
             "force stop % (test / unseen_f / unseen_g) | time-out % (test / unseen_f / unseen_g) | "
             "bar 1 (<3 %) | bar 2 (>70 % both unseen) |", "|" + "---|" * 10]
    for run in RUNS:
        name = NAMES[run]
        res = R / "results_piper_s17" / name
        rds = _rounds(R / "runs_piper_s17" / run)
        fe_p = res / "final_eval.json"
        if not fe_p.is_file():
            n = rds[-1] if rds else (None, 0)
            st = "training done, dev selection / final evaluation running" if (R / "runs_piper_s17" / run /
                                                                                 "ckpt_r39.pt").is_file() else "running"
            lines.append(f"| {name} | {st}, at round {n[0]} ({n[1]:,.0f} real steps) | | | | | | | | |")
            continue
        fe = json.loads(fe_p.read_text())
        steps_by_round = dict(rds)
        for b, blabel in BUDGETS:
            sp = res / f"selected_{b}.json"
            if not sp.is_file():
                continue
            sel = json.loads(sp.read_text())["selected"][name]
            rnd = int(sel["tag"].lstrip("r"))
            lines.append(_row(f"{name} ({blabel}; r{rnd})", f"{steps_by_round.get(rnd, 0):,.0f}", fe,
                              f"{name}@{sel['tag']}"))
    # PPO warm baseline
    for s in range(3):
        d = R / "runs_piper_s17" / f"ppo_warm_s{s}"
        res = R / "results_piper_s17" / f"ppo_warm_s{s}"
        if not (d / "metrics.jsonl").is_file():
            lines.append(f"| ppo_warm_s{s} | not started | | | | | | | | |")
            continue
        recs = [json.loads(x) for x in (d / "metrics.jsonl").read_text().splitlines()]
        steps = max([r["steps"] for r in recs if r.get("stage") == "update"] or [0])
        done = False
        for tag in ("b414720", "end"):
            fp = res / f"final_{tag}.json"
            if fp.is_file():
                fe = json.loads(fp.read_text())
                key = next(iter(fe["suites"]["test"]["controllers"]))
                lines.append(_row(f"ppo_warm_s{s} ({tag}; {key.split('@')[-1]})", fe.get("ppo_steps", "?"), fe, key))
                done = done or tag == "end"
        if not done:
            lines.append(f"| ppo_warm_s{s} | running, at step {steps:,} | | | | | | | | |")
    txt = "\n".join(lines)
    if "--write" in sys.argv:
        rp = R / "notes" / "REPORT_s17.md"
        doc = rp.read_text()
        a, b = doc.index("<!-- MORNING-TABLE-START -->"), doc.index("<!-- MORNING-TABLE-END -->")
        extra = Path(sys.argv[sys.argv.index("--write") + 1]).read_text() if len(sys.argv) > sys.argv.index("--write") + 1 else ""
        doc = (doc[:a] + "<!-- MORNING-TABLE-START -->\n## Morning table (HANDOFF 17-Z): acceptance bars, measured-parameter "
               "sim, locked suites\n\n" + txt + "\n\n" + extra + "\n" + doc[b:])
        rp.write_text(doc)
    print(txt)


if __name__ == "__main__":
    sys.exit(main())
