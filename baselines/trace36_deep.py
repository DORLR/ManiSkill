import json, numpy as np, sys
D = "/root/autodl-tmp/bl_runs/diag/trace36/"; V = "/root/autodl-tmp/bl_runs/evals31/"; REF = "/root/autodl-tmp/blind_insertion_v2/results_v2_cadfree/final_eval_s2_main.json"
B = json.load(open(D + "baselines.json"))["suites"]["test"]["episodes"]; Dm = json.load(open(D + "dreamin.json"))["suites"]["test"]["episodes"]
locked = {"rlpd_s0_k1": V + "k1_rlpd/main.json", "wsrl_s0_k1": V + "k1_wsrl/main.json", "dv3_s0_k1": V + "k1_dv3/main.json",
          "dv3_s0_k2": V + "k2_dv3/main.json", "bc_s0_final": V + "final_bc/main.json", "straight_push": REF, "cont_mse_s0": REF}
L = {c: {e["ep_id"]: e for e in json.load(open(f))["suites"]["test"]["episodes"]} for c, f in locked.items()}
mism = []
for eps in (B, Dm):
    for e in eps:
        for c, r in e["roll"].items():
            a = {k: v for k, v in r.items() if k not in ("trace", "pin_length_mm")}
            if a != L[c][e["ep_id"]]["roll"][c]: mism.append((c, e["ep_id"]))
sp = {e["ep_id"]: e["roll"]["straight_push"]["trace"]["x"] for e in B}; sp2 = {e["ep_id"]: e["roll"]["straight_push"]["trace"]["x"] for e in Dm}
print("traced == locked for all", sum(len(e["roll"]) for e in B + Dm), "records; mismatches:", mism, "| straight push identical in both roots:", sp == sp2)
for c in ["straight_push", "rlpd_s0_k1", "wsrl_s0_k1", "dv3_s0_k1", "dv3_s0_k2", "bc_s0_final", "cont_mse_s0"]:
    eps = Dm if c == "cont_mse_s0" else B
    for grp in ("fail", "ok"):
        R = [e["roll"][c] for e in eps if (e["roll"][c]["strict"]) == (grp == "ok")]
        if not R: continue
        st = []
        for r in R:
            t = r["trace"]; x = np.array(t["x"]); a = np.array(t["a"]); f = np.array(t["force"]); lat = np.array(t["lat_mm"]); ang = np.array(t["ang_deg"]); dl = np.array(t["depth_left_mm"])
            fc = np.nonzero(f > 1.0)[0]; c0 = int(fc[0]) if len(fc) else len(f) - 1
            st.append([lat[0], lat[c0], lat[-1], ang[c0], ang[-1], x[c0, 0], x[-1, 0], a[c0:, 0].mean() if c0 < len(a) else np.nan,
                       (a[c0:, 0] < 0).mean() if c0 < len(a) else np.nan, np.sqrt((a[c0:, 1:3] ** 2).sum(1)).mean() if c0 < len(a) else np.nan,
                       x[-1, 1], x[-1, 2], f[c0:].mean() if c0 < len(f) else 0, r["pin_length_mm"] - dl.min()])
        s = np.nanmedian(np.array(st, float), 0)
        print(f"{c:14s} {grp:4s} n={len(R):2d} lat start/contact/end {s[0]:.2f}/{s[1]:.2f}/{s[2]:.2f} mm | tilt contact/end {s[3]:.2f}/{s[4]:.2f} deg | "
              f"x_ax contact/end {s[5]:.1f}/{s[6]:.1f} | a_ax post {s[7]:.3f} backoff {s[8]:.2f} | a_lat post {s[9]:.3f} | end y,z {s[10]:.2f},{s[11]:.2f} | "
              f"mean F post {s[12]:.1f} | inserted {s[13]:.1f}")
print("--- traced vs locked: strict/reason flips per controller (other fields differ by solver-level noise) ---")
import collections
for c in locked:
    eps = Dm if c == "cont_mse_s0" else B
    fl = [(e["ep_id"], L[c][e["ep_id"]]["roll"][c]["reason"], e["roll"][c]["reason"]) for e in eps if e["roll"][c]["reason"] != L[c][e["ep_id"]]["roll"][c]["reason"]]
    df = [abs(e["roll"][c]["max_force_n"] - L[c][e["ep_id"]]["roll"][c]["max_force_n"]) for e in eps]
    print(c, "reason flips", len(fl), fl, "| max-force |diff| median/max", round(float(np.median(df)), 2), round(float(max(df)), 2))
