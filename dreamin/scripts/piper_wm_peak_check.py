"""HANDOFF 13 / 14.1 offline check: does the WM predict the cell stop on held-out data? (14.1: imagined reading)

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
from blindins.core import W_DIM, WM_F_DIM, reading_stops  # noqa: E402
from piper_sim.cell import BOTA_SIGMA_M_PER_F, TORQUE_STOP_NM  # noqa: E402


def imagined_peak_stop_13(p_hat, sigma, b_ep, ticks: int = 5):
    """HANDOFF 13 law (kept here for comparison only): max_k (p_hat - b_z + sigma_F n_k) > 14.7 N."""
    p = p_hat.reshape(-1, 1)
    n = -b_ep[:, 2:3] + torch.randn((p.shape[0], ticks)) * sigma[:, 0:1]
    return ((p + n).amax(dim=-1) > float(F_STOP_N)).numpy()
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
    w_hat = f_hat[:, :W_DIM]
    sf = torch.as_tensor(z["bota_sigma"], dtype=torch.float32)
    sigma = torch.cat([sf[:, None].expand(-1, 3), (BOTA_SIGMA_M_PER_F * sf)[:, None].expand(-1, 3)], dim=1)
    b = torch.zeros((len(x), 6))   # the pool stores the Fz offset (the axial one); the lateral / torque offsets
    b[:, 2] = torch.as_tensor(z["bota_offset_fz"], dtype=torch.float32)  # (|b| <= 0.41 N / 0.026 N m) are left at 0
    w_true = torch.as_tensor(z["w_true_next"], dtype=torch.float32)
    thr = (float(F_STOP_N), float(TORQUE_STOP_NM))

    def _stop(w):
        fs, ts = reading_stops(w, *thr)
        return (fs | ts).numpy()

    preds = {   # HANDOFF 14.1: the imagined reading W_hat + b + n over the cell limits
        "imagined_reading": _stop(w_hat + b + torch.randn_like(w_hat) * sigma),
        "imagined_5_readings": np.logical_or.reduce([_stop(w_hat + b + torch.randn_like(w_hat) * sigma) for _ in range(5)]),
        "noisefree_w_hat": _stop(w_hat),
        "oracle_true_end_w_reading": _stop(w_true + b + torch.randn_like(w_true) * sigma),
    }
    if f_hat.shape[1] > W_DIM:   # HANDOFF 13 peak WM (7 outputs): the peak law, for comparison
        p_true = torch.as_tensor(z["f_peak_next"], dtype=torch.float32)
        preds["peak_imagined"] = imagined_peak_stop_13(f_hat[:, W_DIM], sigma, b)
        preds["oracle_true_p"] = imagined_peak_stop_13(p_true, sigma, b)
        preds["noisefree_p_hat"] = (f_hat[:, W_DIM] > float(F_STOP_N)).numpy()   # Section 13 'noisefree'
        # HANDOFF 18 law (the run's stop): peak force stop OR torque on any of the 5 imagined readings
        _t5 = np.logical_or.reduce([reading_stops(w_hat + b + torch.randn_like(w_hat) * sigma, *thr)[1].numpy()
                                    for _ in range(5)])
        preds["s18_peak_or_torque5"] = preds["peak_imagined"] | _t5
    stop_true = (z["fmax_ax"] > F_STOP_N) | (z["fmax_lat"] > F_STOP_N)
    _ids, start, counts = np.unique(traj, return_index=True, return_counts=True)
    res = {"wm": args.wm, "wm_type": wm_type, "npz": args.npz, "rows": int(len(x)), "trajs": int(len(start)),
           "true_stop_rows": int(stop_true.sum()), "tol": args.tol}
    for name, sp in preds.items():
        items = [stop_agreement(stop_true[s:s + n], stop_pred=sp[s:s + n], tol=args.tol) for s, n in zip(start, counts)]
        res[f"stop_{name}"] = merge_stop_agreement(items)
    pt = z["f_peak_next"].astype(np.float64)
    ph = (f_hat[:, W_DIM] if f_hat.shape[1] > W_DIM else torch.linalg.norm(w_hat[:, :3], dim=-1)).numpy().astype(np.float64)
    res["p_hat_source"] = "peak output" if f_hat.shape[1] > W_DIM else "|W_hat[:3]| (no peak output; vs true peak)"
    wt = z["w_true_next"].astype(np.float64)
    res["fz_contact"] = {k: v for k, v in contact_rmse(np.linalg.norm(wt[:, :3], axis=1), np.linalg.norm(w_hat[:, :3].numpy(), axis=1)).items() if k in ("n", "rmse", "bias")}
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
