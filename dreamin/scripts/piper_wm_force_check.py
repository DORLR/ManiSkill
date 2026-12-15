"""HANDOFF 10.5 / 12.1, collector part: one-step WM wrench prediction vs the sim on fresh collector data (report only).

For every row of every trajectory of a collector npz (history x[t-3..t], xc[t-3..t-1], command xc[t], i.e. the
true state history, padded before t = 0 with the start pose exactly as imagination: cat_wm.padded_wm_history), the WM
bundle predicts the noise-free wrench W (Fx, Fy, Fz, Mx, My, Mz, tool frame) at the end of step t with
`step(..., min_p, return_force=True)` (the same call and member choice as imagination: Cont TS1 member, Cat member
mean; no noise). Reported:
  - per-channel RMSE and bias against `w_true_next` on contact rows (|F| = |W_true[:3]| >= 1 N) and on all rows, plus
    the |F| RMSE (blindins.force_metrics.contact_rmse);
  - stop agreement: predicted cell stop (|W_hat[:3]| > 14.7 N or |W_hat[3:]| > 1.91 N m, as imagination) vs the sim's
    stop step (the last row of a trajectory whose episode ended by a cell stop, `<npz>_trajs.json` fail_force),
    recall / precision exact and +-tol steps, with the counts; the same split into force-only and torque-only
    predictions. No pass / fail.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

CODE_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(CODE_ROOT.parent), str(CODE_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from blindins.cat_wm import CatARWorldModelEnsemble, padded_wm_history  # noqa: E402
from blindins.cont_wm import ContMSEWorldModelEnsemble  # noqa: E402
from blindins.force_metrics import CONTACT_F_N, contact_rmse, stop_agreement, wrench_contact_rmse  # noqa: E402
from blindins.action_limits import F_STOP_N  # noqa: E402
from piper_sim.cell import TORQUE_STOP_NM  # noqa: E402

WM_CLASSES = {"cat_ar_resmlp_ens": CatARWorldModelEnsemble, "cont_mse_resmlp_ens": ContMSEWorldModelEnsemble}


def load_wm(path: str, device: torch.device):
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    cls = WM_CLASSES.get(bundle.get("wm_type"))
    if cls is None:
        raise ValueError(f"{path}: unknown wm_type {bundle.get('wm_type')!r}")
    wm = cls.from_bundle(bundle, device=device)
    wm.eval()
    return wm, bundle["wm_type"], int(bundle["cfg"]["extra_dim"])


def history_all_rows(x: np.ndarray, xc: np.ndarray, traj: np.ndarray, t: np.ndarray):
    """WM history (hx (N, 4, 6), hxc (N, 3, 6)) of every row, padded per trajectory with its start pose. Rows of a
    trajectory must be contiguous and t = 0, 1, 2, ... (collector npz)."""
    hx = np.zeros((len(x), 4, 6), np.float32)
    hxc = np.zeros((len(x), 3, 6), np.float32)
    _ids, start, counts = np.unique(traj, return_index=True, return_counts=True)
    for s, n in zip(start, counts):
        if not np.array_equal(t[s:s + n], np.arange(n)) or not np.all(traj[s:s + n] == traj[s]):
            raise ValueError(f"trajectory {traj[s]} rows are not contiguous with t = 0..{n - 1}")
        hx[s:s + n], hxc[s:s + n] = padded_wm_history(x[s:s + n], xc[s:s + n])
    return hx, hxc


@torch.no_grad()
def wm_force(wm, hx, hxc, cmd, pin, extra_dim, min_p, device, chunk=8192) -> np.ndarray:
    T = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)  # noqa: E731
    out = []
    for s in range(0, len(cmd), chunk):
        r = slice(s, s + chunk)
        res = wm.step(T(hx[r]), T(hxc[r]), T(cmd[r]), torch.zeros((len(cmd[r]), extra_dim), device=device), T(pin[r]),
                      min_p=min_p, return_force=True)
        out.append(res[-1].float().cpu().numpy())
    return np.concatenate(out).astype(np.float64).reshape(-1, 7)[:, :6]   # HANDOFF 13: [W, p] -> W


def to_sequences(traj: np.ndarray, *cols: np.ndarray):
    """Pad per-trajectory rows into (n_traj, T_max) arrays + valid mask (rows are grouped by trajectory)."""
    ids, start, counts = np.unique(traj, return_index=True, return_counts=True)
    order = np.argsort(start)
    start, counts = start[order], counts[order]
    valid = np.zeros((len(ids), int(counts.max())), bool)
    outs = [np.zeros(valid.shape) for _ in cols]
    for i, (s, n) in enumerate(zip(start, counts)):
        valid[i, :n] = True
        for o, c in zip(outs, cols):
            o[i, :n] = c[s:s + n]
    return valid, outs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--wm", required=True, help="WM bundle .pt (e.g. <run>/wm_r0.pt from train_cam_dyna.py)")
    ap.add_argument("--npz", required=True, help="fresh collector npz (piper_collect_offline.py)")
    ap.add_argument("--min-p", type=float, default=0.15,
                    help="as the training run (< 1: Cont TS1 member; Cat force is the member mean for any min_p)")
    ap.add_argument("--tol", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0, help="TS1 member draws")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    device = torch.device(args.device)
    t0 = time.time()

    wm, wm_type, extra_dim = load_wm(args.wm, device)
    z = np.load(args.npz, allow_pickle=False)
    if str(z["protocol"]) != "dreamin_piper_v1":
        raise ValueError(f"unexpected protocol {z['protocol']}")
    if "w_true_next" not in z.files:
        raise ValueError(f"{args.npz}: no w_true_next (pre-12.1 pool); re-collect (HANDOFF 12.1)")
    x, xc, pin = z["x"].astype(np.float32), z["xc"].astype(np.float32), z["pin_mm"].astype(np.float32)
    traj, t_arr = z["traj"].astype(np.int64), z["t"].astype(np.int64)
    w_true = z["w_true_next"].astype(np.float64).reshape(-1, 6)
    f_true = np.linalg.norm(w_true[:, :3], axis=-1)
    hx, hxc = history_all_rows(x, xc, traj, t_arr)

    # sim force stop per row: last row of a trajectory that ended by the cell's force stop
    infos = json.loads(Path(args.npz).with_name(f"{Path(args.npz).stem}_trajs.json").read_text(encoding="utf-8"))
    stop_true = np.zeros(len(traj), bool)
    stop_ax = stop_lat = 0
    n_torque_rows = int(np.asarray(z["fail_torque"], bool).sum()) if "fail_torque" in z.files else None
    for i in infos:
        if i["fail_force"]:
            rows = np.flatnonzero(traj == int(i["traj"]))
            if len(rows) != int(i["n"]):
                raise ValueError(f"trajectory {i['traj']}: {len(rows)} rows vs n={i['n']} in the trajs json")
            stop_true[rows[-1]] = True
            stop_ax += int(i["stop_axial"])
            stop_lat += int(i["stop_lateral"])

    torch.manual_seed(args.seed)
    w_wm = wm_force(wm, hx, hxc, xc, pin, extra_dim, float(args.min_p), device)
    f_wm = np.linalg.norm(w_wm[:, :3], axis=-1)
    fstop_pred = f_wm > F_STOP_N
    tstop_pred = np.linalg.norm(w_wm[:, 3:], axis=-1) > TORQUE_STOP_NM
    agr_by = {}
    for name, pred in (("any", fstop_pred | tstop_pred), ("force", fstop_pred), ("torque", tstop_pred)):
        valid, (s_stop, s_pred) = to_sequences(traj, stop_true.astype(np.float64), pred.astype(np.float64))
        agr_by[name] = stop_agreement(s_stop > 0.5, stop_pred=s_pred > 0.5, tol=args.tol, valid=valid)
    agr = agr_by["any"]
    rm_c = contact_rmse(f_true, f_wm, min_f=CONTACT_F_N)
    rm_a = contact_rmse(f_true, f_wm, min_f=0.0)
    w_rm = {"contact": wrench_contact_rmse(w_true, w_wm, min_f=CONTACT_F_N), "all": wrench_contact_rmse(w_true, w_wm, min_f=0.0)}
    res = {
        "wm": str(args.wm), "wm_type": wm_type, "npz": str(args.npz), "min_p": float(args.min_p), "seed": int(args.seed),
        "rows_checked": int(len(traj)),
        "trajs": int(valid.shape[0]),
        "sim_stops": {"trajs": int(stop_true.sum()), "axial": stop_ax, "lateral": stop_lat,
                      "torque_rows": n_torque_rows},
        "stop_agreement": agr,
        "stop_agreement_by_pred": agr_by,
        "w_rmse": w_rm,   # per channel Fx, Fy, Fz (N), Mx, My, Mz (N m)
        "f_mag_rmse_n": {"contact": rm_c, "all": rm_a},
        "pred_rows_force_stop": int(fstop_pred.sum()),
        "pred_rows_torque_stop": int(tstop_pred.sum()),
        "true_rows_f_gt_stop": int((f_true > F_STOP_N).sum()),
        "true_rows_m_gt_stop": int((np.linalg.norm(w_true[:, 3:], axis=-1) > TORQUE_STOP_NM).sum()),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[stop] sim stops={res['sim_stops']} predicted rows force / torque stop: {res['pred_rows_force_stop']} / "
          f"{res['pred_rows_torque_stop']} (true noise-free rows: {res['true_rows_f_gt_stop']} / "
          f"{res['true_rows_m_gt_stop']})")
    print(f"[stop] n_true={agr['n_true']} n_pred={agr['n_pred']} recall exact={agr['recall_exact']} "
          f"+-{args.tol}={agr['recall_tol']} | precision exact={agr['precision_exact']} +-{args.tol}={agr['precision_tol']}")
    print(f"[|F|] rmse contact={rm_c['rmse']} N (n={rm_c['n']}, bias {rm_c['bias']}) "
          f"all={rm_a['rmse']} N (n={rm_a['n']}, bias {rm_a['bias']})")
    print(f"[W] per-channel rmse contact={w_rm['contact']['rmse']} (n={w_rm['contact']['n']}, bias "
          f"{w_rm['contact']['bias']}) all={w_rm['all']['rmse']}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
