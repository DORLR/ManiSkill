"""HANDOFF 17-T / 17-U per-round table for Section 17 runs: N_r (cumulative real steps), success, force stop,
time-out, imagined force / torque stop rate, stop margin used (A), largest force in successes (p50 / p75 / p90,
share < 10 N); HANDOFF 17-W: sim torque stop rate and, for the time-out episodes, the final true lateral offset
(median [p10, p90]) and the true axial force over the last 100 steps (median of the episode mean / max). Usage: s17_round_table.py RUN_DIR [RUN_DIR ...]  -> markdown on stdout."""
import json
import sys
from pathlib import Path


def pct(v):
    return "–" if v is None else f"{100 * float(v):.0f}"


def main():
    for d in sys.argv[1:]:
        d = Path(d)
        print(f"\n**{d.name}**\n")
        print("| r | N_r | success % | force stop % | time-out % | img force stop % | img torque stop % | margin F / M | "
              "F_max succ p50 / p75 / p90 (N) | succ < 10 N % | sim torque stop % | time-out: lat end mm p50 [p10, p90] | "
              "time-out: F_ax last 100 mean / max (N) |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        n_cum = 0.0
        for line in (d / "metrics.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r.get("stage") != "round":
                continue
            ro, img = r["real_online"], r["img"]
            n_cum += float(ro["ok"]) * float(ro["mean_steps"])
            sm = r.get("stop_margin")
            fs = ro.get("f_max_success_n") or {}
            tt = ro.get("timeout_tel")
            if tt is None:
                tot_lat = tot_f = "(not logged)"
            elif not tt.get("n"):
                tot_lat = tot_f = "no time-out"
            else:
                tot_lat = "%.1f [%.1f, %.1f] (n %d)" % (*tt["lat_end_mm"], tt["n"])
                tot_f = "%.1f / %.1f" % (tt["f_ax_mean_last100_p50"], tt["f_ax_max_last100_p50"])
            smt = "–" if sm is None else "%.2f / %.2f" % (sm["used"][0], sm["used"][1])
            fm = (f"{fs['p50']:.1f} / {fs['p75']:.1f} / {fs['p90']:.1f}" if fs.get("n") else
                  ("no success" if fs else "(not logged)"))
            print(f"| {r['round']} | {n_cum:,.0f} | {pct(ro.get('success_rate'))} | {pct(ro.get('force_stop_rate'))} | "
                  f"{pct(ro.get('timeout_rate'))} | {pct(img.get('img_force_stop_rate'))} | "
                  f"{pct(img.get('img_torque_stop_rate'))} | "
                  f"{smt} | {fm} | "
                  f"{pct(fs.get('share_lt_10n')) if fs.get('n') else '–'} | {pct(ro.get('torque_stop_rate'))} | "
                  f"{tot_lat} | {tot_f} |")


if __name__ == "__main__":
    main()
