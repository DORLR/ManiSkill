"""HANDOFF 17-Z criterion 3: sample efficiency, ours vs warm-started online PPO, at equal REAL online steps.
Metric = the dev-selection metric (dev + dev_inj pooled 4-port macro strict success, same seed / episodes for both).
Curve = per checkpoint (ours: ckpt_r, steps = N_r through that round; PPO: ckpt, steps it was trained on).
Table at 100k / 200k / 414,720 = best dev macro among checkpoints with steps <= the mark (= what dev selection would
pick under that budget). Ratio = (first PPO steps reaching our best macro at <= 414,720) / (our steps for it); if PPO
never reaches it, a lower bound "> max PPO steps / ours" is printed. No pass/fail. Markdown to stdout."""
from __future__ import annotations

import json
from pathlib import Path

import torch

R = Path(__file__).resolve().parents[2]
OURS = {"baseline": "cont_mse_s0", "stopmargin_s0": "stopmargin_s0", "stopmargin_s1": "stopmargin_s1",
        "stopmargin_s2": "stopmargin_s2"}
MARKS = [100_000, 200_000, 414_720]


def ours_curve(name, run):
    rs = json.loads((R / "results_piper_s17" / name / "rounds_steps.json").read_text())["rounds"]
    steps = {f"r{r['round']:02d}": r["steps_cum"] for r in rs}
    sel = json.loads((R / "results_piper_s17" / name / "selected_all.json").read_text())["selected"][name]["all"]
    return sorted((steps[x["tag"]], x["pooled_macro"]) for x in sel if x["tag"] in steps)


def ppo_curve(s):
    res = R / "results_piper_s17" / f"ppo_warm_s{s}"
    cs = sorted(res.glob("selected_c*.json"), key=lambda p: int(p.stem.split("_c")[1]))
    if not cs:
        return []
    rows = json.loads(cs[-1].read_text())["selected"][f"ppo_warm_s{s}"]["all"]
    out = []
    for x in rows:
        st = int(torch.load(x["spec"], map_location="cpu", weights_only=False).get("steps", 0))
        out.append((st, x["pooled_macro"]))
    return sorted(out)


def best_upto(curve, m):
    v = [p for s, p in curve if s <= m]
    return max(v) if v else None


def main():
    curves = {}
    for n, run in OURS.items():
        try:
            curves[n] = ours_curve(n, run)
        except FileNotFoundError:
            pass
    for s in range(3):
        c = ppo_curve(s)
        if c:
            curves[f"ppo_warm_s{s}"] = c
    print("| run | " + " | ".join(f"best dev macro, <= {m:,} steps" for m in MARKS) + " | max steps | best overall |")
    print("|---|" + "---|" * (len(MARKS) + 2))
    for n, c in curves.items():
        cells = [best_upto(c, m) for m in MARKS]
        print(f"| {n} | " + " | ".join("–" if v is None else f"{v:.3f}" for v in cells) +
              f" | {max(s for s, _ in c):,} | {max(p for _, p in c):.3f} |")
    print()
    for n in [k for k in curves if not k.startswith("ppo")]:
        c = curves[n]
        tgt = best_upto(c, 414_720)
        ours_steps = min(s for s, p in c if p >= tgt and s <= 414_720)
        parts = []
        for k in [k for k in curves if k.startswith("ppo")]:
            hit = [s for s, p in curves[k] if p >= tgt]
            mx = max(s for s, _ in curves[k])
            parts.append(f"{k}: {min(hit) / ours_steps:.1f}x" if hit else f"{k}: not reached by {mx:,} steps "
                         f"(ratio > {mx / ours_steps:.1f}x)")
        print(f"- {n}: best dev macro {tgt:.3f} at {ours_steps:,} real steps; PPO steps to reach it: " + "; ".join(parts))
    print("\nCurve points (steps, dev pooled macro):")
    for n, c in curves.items():
        print(f"- {n}: " + ", ".join(f"({s // 1000}k, {p:.2f})" for s, p in c))


if __name__ == "__main__":
    main()
