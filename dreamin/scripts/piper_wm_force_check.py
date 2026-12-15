"""HANDOFF 9.5 acceptance, collector part: one-step WM force vs the true Bota reading on fresh collector data.

For every row of every trajectory of a collector npz (history x[t-3..t], xc[t-3..t-1], command xc[t], i.e. the
true state history, padded before t = 0 with the start pose exactly as imagination: cat_wm.padded_wm_history), the WM
bundle predicts the axial force at the end of step t with
`step(..., min_p, return_force=True)` (the same member choice as imagination: Cont TS1 member, Cat member mean),
then Bota noise N(0, bota_sigma_row^2) is added (fixed seed). R1 (>= 1 N) and R2 (>= 3 N) firing from this noisy
prediction is compared with firing from the true reading `f_ax_next` (blindins.force_agreement: recall / precision,
exact step and +-tol steps within the trajectory). Also reported: force RMSE of the noise-free prediction against
`f_true_ax_next` on contact rows (true force >= 1 N) and on all rows.

PASS if recall and precision within +-tol are >= --pass-line for both rules (4 numbers). Exit code 1 on FAIL.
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
from blindins.contact_rules import F_R1_N  # noqa: E402
from blindins.cont_wm import ContMSEWorldModelEnsemble  # noqa: E402
from blindins.force_agreement import rule_fire_agreement  # noqa: E402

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
    return np.concatenate(out).astype(np.float64)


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


def rmse(a: np.ndarray, b: np.ndarray, sel: np.ndarray):
    return round(float(np.sqrt(np.mean((a[sel] - b[sel]) ** 2))), 4) if sel.any() else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--wm", required=True, help="WM bundle .pt (e.g. <run>/wm_r0.pt from train_cam_dyna.py)")
    ap.add_argument("--npz", required=True, help="fresh collector npz (piper_collect_offline.py)")
    ap.add_argument("--min-p", type=float, default=0.15,
                    help="as the training run (< 1: Cont TS1 member; Cat force is the member mean for any min_p)")
    ap.add_argument("--tol", type=int, default=2)
    ap.add_argument("--pass-line", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0, help="Bota noise and TS1 member draws")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    device = torch.device(args.device)
    t0 = time.time()

    wm, wm_type, extra_dim = load_wm(args.wm, device)
    z = np.load(args.npz, allow_pickle=False)
    if str(z["protocol"]) != "dreamin_piper_v1":
        raise ValueError(f"unexpected protocol {z['protocol']}")
    x, xc, pin = z["x"].astype(np.float32), z["xc"].astype(np.float32), z["pin_mm"].astype(np.float32)
    traj, t_arr = z["traj"].astype(np.int64), z["t"].astype(np.int64)
    f_read, f_true, sigma = (z[k].astype(np.float64) for k in ("f_ax_next", "f_true_ax_next", "bota_sigma"))
    hx, hxc = history_all_rows(x, xc, traj, t_arr)

    torch.manual_seed(args.seed)
    f_wm = wm_force(wm, hx, hxc, xc, pin, extra_dim, float(args.min_p), device)
    noise = np.random.default_rng(args.seed).standard_normal(len(x)) * sigma
    f_pred = f_wm + noise

    valid, (s_read, s_pred) = to_sequences(traj, f_read, f_pred)
    agr = rule_fire_agreement(s_read, s_pred, tol=args.tol, valid=valid)
    contact = f_true >= F_R1_N
    res = {
        "wm": str(args.wm), "wm_type": wm_type, "npz": str(args.npz), "min_p": float(args.min_p), "seed": int(args.seed),
        "rows_checked": int(len(traj)),
        "trajs": int(valid.shape[0]),
        "agreement_vs_f_ax_next": agr,
        "force_rmse_n": {
            "contact_rows": int(contact.sum()),
            "wm_vs_true_contact": rmse(f_wm, f_true, contact),
            "wm_vs_true_all": rmse(f_wm, f_true, np.ones(len(f_true), bool)),
            "wm_plus_noise_vs_reading_contact": rmse(f_pred, f_read, contact),
            "wm_bias_contact": round(float(np.mean(f_wm[contact] - f_true[contact])), 4) if contact.any() else None,
        },
    }
    gates = {f"{r}_{m}_tol": agr[r][f"{m}_tol"] for r in ("R1", "R2") for m in ("recall", "precision")}
    passed = all(v is not None and v >= args.pass_line for v in gates.values())
    res["gates"] = gates
    res["pass_line"] = float(args.pass_line)
    res["pass"] = bool(passed)
    res["elapsed_s"] = round(time.time() - t0, 1)
    for r in ("R1", "R2"):
        a = agr[r]
        print(f"[{r}] n_true={a['n_true']} n_pred={a['n_pred']} recall exact={a['recall_exact']} "
              f"+-{args.tol}={a['recall_tol']} | precision exact={a['precision_exact']} +-{args.tol}={a['precision_tol']}")
    print(f"[force] rmse contact={res['force_rmse_n']['wm_vs_true_contact']} N "
          f"(n={res['force_rmse_n']['contact_rows']}) all={res['force_rmse_n']['wm_vs_true_all']} N "
          f"bias contact={res['force_rmse_n']['wm_bias_contact']} N")
    print(("PASS" if passed else "FAIL") + f" (+-{args.tol} recall/precision >= {args.pass_line} for R1 and R2: {gates})")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
