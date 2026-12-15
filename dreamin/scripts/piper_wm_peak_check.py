"""HANDOFF 13 offline check: does the WM's per-step peak output p_hat predict the cell force stop on held-out data?

For every row of a collector npz (true state history, padded per trajectory exactly as imagination), the WM bundle
predicts [W, p] with `step(..., min_p, return_force=True)` (same call and member choice as imagination). Truth = the
cell's force stop on that row (noisy any-tick component max: fmax_ax or fmax_lat > 14.7 N, npz rows). Predicted stop:
  - `imagined`: max_k (p_hat + n_k) > 14.7 N with the row's episode sensor model (bota_sigma, bota_offset_fz; same law
    as `core.imagined_peak_stop`), i.e. the imagination stop of HANDOFF 13;
  - `noisefree`: p_hat > 14.7 N;
  - `oracle_true_p`: the same noisy law applied to the TRUE p (upper bound: what a perfect p predictor reaches given
    the sensor noise).
Recall / precision exact and +-tol steps per trajectory (blindins.force_metrics.stop_agreement), merged. Plus p RMSE /
bias on contact rows and on high-force rows (true p >= 10 N). Usage:
  piper_wm_peak_check.py --wm <wm_rXX.pt> --npz <collector npz> [--out json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

CODE_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(CODE_ROOT.parent), str(CODE_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from blindins.action_limits import F_STOP_N  # noqa: E402
from blindins.core import W_DIM, imagined_peak_stop  # noqa: E402
from blindins.force_metrics import contact_rmse, merge_stop_agreement, stop_agreement  # noqa: E402
from scripts.piper_wm_force_check import history_all_rows, load_wm  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wm", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--min-p", type=float, default=0.15)
    ap.add_argument("--tol", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    wm, wm_type, extra_dim = load_wm(args.wm, dev)
    z = np.load(args.npz)
    for k in ("f_peak_next", "fmax_ax", "fmax_lat", "bota_sigma", "bota_offset_fz"):
        if k not in z.files:
            raise ValueError(f"{args.npz}: missing {k!r} (collect with the HANDOFF 13 collector)")
    x, xc, traj, t = z["x"], z["xc"], z["traj"], z["t"].astype(np.int64)
    pin = z["pin_mm"].astype(np.float32)
    hx, hxc = history_all_rows(x, xc, traj, t)
    out = []
    with torch.no_grad():
        for s in range(0, len(x), 8192):
            r = slice(s, s + 8192)
            T = lambda a: torch.as_tensor(np.asarray(a[r], np.float32), device=dev)  # noqa: E731
            cond = T(z["w_obs"]) if extra_dim else torch.zeros((len(x[r]), 0), device=dev)   # WM input W_obs_t
            res = wm.step(T(hx), T(hxc), T(xc), cond, T(pin),
                          min_p=args.min_p, return_force=True)
            out.append(res[-1].float().cpu())
    f_hat = torch.cat(out)
    p_hat = f_hat[:, W_DIM]
    sf = torch.as_tensor(z["bota_sigma"], dtype=torch.float32)
    sigma = sf[:, None].expand(-1, 6).clone()
    b = torch.zeros((len(x), 6))
    b[:, 2] = torch.as_tensor(z["bota_offset_fz"], dtype=torch.float32)
    p_true = torch.as_tensor(z["f_peak_next"], dtype=torch.float32)
    preds = {
        "imagined": imagined_peak_stop(p_hat, sigma, b, float(F_STOP_N)).numpy(),
        "noisefree": (p_hat > float(F_STOP_N)).numpy(),
        "oracle_true_p": imagined_peak_stop(p_true, sigma, b, float(F_STOP_N)).numpy(),
    }
    stop_true = (z["fmax_ax"] > F_STOP_N) | (z["fmax_lat"] > F_STOP_N)
    _ids, start, counts = np.unique(traj, return_index=True, return_counts=True)
    res = {"wm": args.wm, "wm_type": wm_type, "npz": args.npz, "rows": int(len(x)), "trajs": int(len(start)),
           "true_stop_rows": int(stop_true.sum()), "tol": args.tol}
    for name, sp in preds.items():
        items = [stop_agreement(stop_true[s:s + n], stop_pred=sp[s:s + n], tol=args.tol) for s, n in zip(start, counts)]
        res[f"stop_{name}"] = merge_stop_agreement(items)
    pt = z["f_peak_next"].astype(np.float64)
    ph = p_hat.numpy().astype(np.float64)
    res["p_contact"] = {k: v for k, v in contact_rmse(pt, ph).items() if k in ("n", "rmse", "bias")}
    res["p_high_ge10"] = {k: v for k, v in contact_rmse(pt, ph, min_f=10.0).items() if k in ("n", "rmse", "bias")}
    sel = stop_true
    res["p_on_stop_rows"] = {"true_p_mean": round(float(pt[sel].mean()), 3) if sel.any() else None,
                             "pred_p_mean": round(float(ph[sel].mean()), 3) if sel.any() else None}
    print(json.dumps(res, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
