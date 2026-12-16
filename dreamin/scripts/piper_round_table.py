"""Per-round learning-curve table of PiPER runs (MORNING_REPORT): online success, sim force-stop (ax / lat) and
torque-stop rates, imagination force/torque-stop and strict rates, mean contact |F| (sim), sliding per episode,
WM one-step stop recall / precision (exact, +-2 steps; HANDOFF 13), critic explained variance. Usage: piper_round_table.py <runs_dir> [run ...]"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def rows(path: Path):
    for line in open(path):
        r = json.loads(line)
        if r.get("stage") != "round":
            continue
        ro, p = r["real_online"], r.get("ppo_last", {})
        ft = ro.get("force_tel", {}) or {}
        yield {
            "round": r["round"], "succ": ro.get("success_rate"), "ff": ro.get("force_stop_rate"),
            "ff_ax": ro.get("force_stop_ax_rate"), "ff_lat": ro.get("force_stop_lat_rate"),
            "tf": ro.get("torque_stop_rate"), "img_succ": p.get("img_strict_rate"),
            "img_ff": p.get("img_force_stop_rate"), "img_tf": p.get("img_torque_stop_rate"),
            "rec": (ft.get("wm_stop") or {}).get("recall_exact"), "pre": (ft.get("wm_stop") or {}).get("precision_exact"),
            "rec2": (ft.get("wm_stop") or {}).get("recall_tol"), "pre2": (ft.get("wm_stop") or {}).get("precision_tol"),
            "F": ft.get("sim_f_contact_mean_n"), "slide": ft.get("sim_sliding_mm_per_ep"), "v_ev": p.get("v_ev"),
            "kl": p.get("kl"), "std": p.get("std_mean"), "ghost": p.get("img_ghost_15"),
            "entry": ro.get("entry_stage_share"), "tout": ro.get("timeout_rate"),
            "res_ct": (ft.get("wm_absf_resid_mean_member") or {}).get("contact", {}).get("mean"),
            "res_st": (ft.get("wm_absf_resid_mean_member") or {}).get("stop", {}).get("mean"),
            "p_st": (ft.get("wm_p_resid_mean_member") or {}).get("stop", {}).get("mean"),   # HANDOFF 18
            "bins": ro.get("outcome_by_eps_lat"),                                            # HANDOFF 16-L
        }


def fmt(v, d=2):
    return "-" if v is None else f"{v:.{d}f}"


def main():
    root = Path(sys.argv[1])
    names = sys.argv[2:] or sorted(p.name for p in root.iterdir() if (p / "metrics.jsonl").is_file())
    for n in names:
        print(f"\n#### {n}\n")
        print("| round | success | force stop (ax/lat) | torque stop | img success | img force stop | img torque stop | "
              "stop recall/prec exact | stop recall/prec +-2 | mean contact F (N) | sliding mm/ep | critic EV | PPO KL | "
              "policy std | img ghost 1.5 mm | |F| resid contact | |F| resid stop | entry stage share | time-out | p resid stop |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in rows(root / n / "metrics.jsonl"):
            print(f"| {r['round']} | {fmt(r['succ'])} | {fmt(r['ff'])} ({fmt(r['ff_ax'])}/{fmt(r['ff_lat'])}) | "
                  f"{fmt(r['tf'])} | {fmt(r['img_succ'])} | {fmt(r['img_ff'])} | {fmt(r['img_tf'])} | {fmt(r['rec'])}/{fmt(r['pre'])} | {fmt(r['rec2'])}/{fmt(r['pre2'])} | {fmt(r['F'], 1)} | "
                  f"{fmt(r['slide'], 1)} | {fmt(r['v_ev'])} | {fmt(r['kl'], 4)} | {fmt(r['std'], 3)} | {fmt(r['ghost'])} | {fmt(r['res_ct'])} | {fmt(r['res_st'])} | {fmt(r['entry'])} | {fmt(r['tout'])} | {fmt(r['p_st'])} |")
        print("\nOutcome split per goal-estimate lateral error bin: n, success / force stop / time-out\n")
        print("| round | 0-2 mm | 2-3 mm | 3-4 mm | 4-5 mm |\n|---|---|---|---|---|")
        for r in rows(root / n / "metrics.jsonl"):
            b = r["bins"] or {}
            cell = lambda k: "-" if not b.get(k) or not b[k]["n"] else \
                f"{b[k]['n']}: {fmt(b[k]['success'])}/{fmt(b[k]['fail_force'])}/{fmt(b[k]['timeout'])}"
            print(f"| {r['round']} | {cell('0-2')} | {cell('2-3')} | {cell('3-4')} | {cell('4-5')} |")


if __name__ == "__main__":
    main()
