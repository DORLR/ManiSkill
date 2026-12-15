"""Small grid over the unmeasured realisation parameters (transport delay, reading threshold) vs the records."""
import sys, json
import numpy as np
from piper_sim.cell import CellParams
from piper_sim.validation import run_gate as G

cell = G.make_cell()
out = []
ks = [float(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [4440.0]
import itertools
for delay, th, k in itertools.product([float(x) for x in sys.argv[1].split(",")], [float(x) for x in sys.argv[2].split(",")], ks):
    if True:
        p = CellParams(delay_s=delay, stick_theta=[th * 1e-3] * 6, bota_sigma=0.25, k_axial=k, k_lateral=k)
        pr = G.presses(cell, p); pl = G.pooled(pr, "")
        fr = G.free_motion(cell, p)
        lag = lambda w, axis: np.median([r[w + "_lag"][0] * 1e3 for r in fr if (np.abs(np.array(r["by"])[2]) > 0) == axis])
        rest = np.concatenate([r["sim_rest"] for r in fr])
        st = {}
        for r in fr:
            for j, v in r["sim_stick"].items(): st.setdefault(j, []).append(v)
        still = [round(float(np.nanmedian([x[0] for x in st[j]])), 2) for j in sorted(st)]
        err = [round(float(np.nanmedian([x[2] for x in st[j]])), 2) for j in sorted(st)]
        row = dict(k_axial=k, delay_ms=delay * 1e3, theta_mrad=th, press_sim=pl["sim"], lag_h=lag("sim", False), lag_v=lag("sim", True),
                   rest=[round(float(np.median(rest)), 2), round(float(np.percentile(rest, 90)), 2), round(float(rest.max()), 2)],
                   still=still, err=err)
        print(json.dumps(row), flush=True)
        out.append(row)
print("REAL press", pl["real"], "lag_h", lag("real", False), "lag_v", lag("real", True))
