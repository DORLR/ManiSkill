"""Handoff 2.3 / 5.2 measurement: does the one-step WM need the in-flight commands?

Trains, with identical settings, data, minibatches and seeds:
  (a) production input   extra_dim = 0   -> [x(6), face_rel(1), u_now(6)]
  (b) + command history  extra_dim = 18  -> extra = [cmd_{t-1} - x_t, cmd_{t-2} - x_t, cmd_{t-3} - x_t]
      (the last 3 EXECUTED commands from the transition's hxc window, relative to the current state, clamped like
      u_now with CAT_WM_U_FEAT_CAP)
for each requested head (Cont `ContMSEWorldModelEnsemble`, optionally Cat `CatARWorldModelEnsemble`), then reports the
deterministic one-step error (Cont: ensemble mean; Cat: min_p = 1 local-3-bin mode) on held-out TRAJECTORIES:
per-axis RMSE, mean translation error |dx_pred - dx|_2 (mm), overall / contact rows (face_rel >= -1 mm) / free rows,
and the ratio (b)/(a). Handoff 5.2: ratio < 0.7 is a large gap -> stop and ask Qingxin.

Both variants see exactly the same transitions (extract_1step_transitions needs t >= 3 in either case).
Training mirrors train_cam_dyna.train_wm_steps (AdamW wd 1e-4, cosine to 0.1 lr, grad clip 2, pose noise 0.01 /
0.001, quad-balanced TransitionBank sampling, independent per-member minibatches, Cat z-loss 1e-4) with fewer steps.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

CODE_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(CODE_ROOT.parent), str(CODE_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from blindins.cat_wm import (  # noqa: E402
    CAT_WM_U_FEAT_CAP,
    CatARWorldModelEnsemble,
    TransitionBank,
    build_symlog_bins,
    extract_1step_transitions,
    workspace_mask_np,
)
from blindins.cont_wm import ContMSEWorldModelEnsemble  # noqa: E402
from blindins.core import wm_force_target, wrench_scales  # noqa: E402

CONTACT_FR_MM = -1.0


def cmd_history_extra(hx: np.ndarray, hxc: np.ndarray) -> np.ndarray:
    """(M, 18): [xc[t-1] - x[t], xc[t-2] - x[t], xc[t-3] - x[t]] clamped to +-CAT_WM_U_FEAT_CAP."""
    x_t = hx[:, -1, :]
    cap = CAT_WM_U_FEAT_CAP.astype(np.float32)
    parts = [np.clip(hxc[:, j, :] - x_t, -cap, cap) for j in (2, 1, 0)]
    return np.concatenate(parts, axis=1).astype(np.float32)


def make_wm(head: str, extra_dim: int, dx_fit: np.ndarray, args, device):
    zeros = np.zeros((6, 6), np.float32)    # r_pred anchor is irrelevant for the one-step error
    if head == "cont":
        wm = ContMSEWorldModelEnsemble(dx_sd=np.maximum(dx_fit.std(0), 1e-3).astype(np.float32), A_lin=zeros, B_lin=zeros,
                                       n_members=args.members, width=args.width, depth=args.depth, seed=args.seed,
                                       use_free_space_gate=False, extra_dim=extra_dim)
    else:
        bins, s, al = build_symlog_bins(dx_fit, n_bins=args.bins, pos_floor=2.0, rot_floor=0.14)
        wm = CatARWorldModelEnsemble(bins=bins, symlog_s=s, symlog_alpha=al, A_lin=zeros, B_lin=zeros,
                                     n_members=args.members, width=args.width, depth=args.depth, seed=args.seed,
                                     use_free_space_gate=False, extra_dim=extra_dim)
    return wm.to(device)


def train(wm, bank: TransitionBank, args, is_cat: bool) -> float:
    wm.train()
    opt = torch.optim.AdamW(wm.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.steps), eta_min=args.lr * 0.1)
    losses = []
    for _ in range(args.steps):
        mb = [bank.sample(args.batch, mode="quad_balance") for _m in range(wm.n_members)]
        loss, info = wm.loss_member_batches(mb, noise_pos=0.01, noise_rot=0.001, z_loss_coef=1e-4 if is_cat else 0.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(wm.parameters(), 2.0)
        opt.step()
        sched.step()
        losses.append(float(info["ce"]))
    wm.eval()
    return float(np.mean(losses[-min(200, len(losses)):]))


@torch.no_grad()
def predict(wm, hx, hxc, cmd, cond, pin, chunk=8192) -> np.ndarray:
    out = []
    for s in range(0, hx.shape[0], chunk):
        sl = slice(s, s + chunk)
        x_next, _ = wm.step(hx[sl], hxc[sl], cmd[sl], cond[sl], pin[sl], min_p=1.0)
        out.append((x_next - hx[sl, -1]).cpu().numpy())
    return np.concatenate(out, 0)


def errors(pred: np.ndarray, tgt: np.ndarray, rows: np.ndarray) -> dict:
    if not rows.any():
        return {"n": 0}
    e = pred[rows] - tgt[rows]
    return {"n": int(rows.sum()),
            "rmse_axis": [round(float(v), 5) for v in np.sqrt((e ** 2).mean(0))],
            "mean_trans_err_mm": round(float(np.linalg.norm(e[:, :3], axis=1).mean()), 5),
            "rmse_trans_mm": round(float(np.sqrt((e[:, :3] ** 2).sum(1).mean())), 5),
            "mean_abs_dx_mm": round(float(np.linalg.norm(tgt[rows, :3], axis=1).mean()), 5)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--npz", required=True)
    ap.add_argument("--heads", default="cont", help="comma list of cont,cat")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--bins", type=int, default=101)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--min-fr-mm", type=float, default=-40.0, help="workspace mask (PiPER: no free-space gate -> -40)")
    ap.add_argument("--max-rows", type=int, default=0, help="optional cap on training transitions (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    heads = [h.strip() for h in args.heads.split(",") if h.strip()]
    if not heads or any(h not in ("cont", "cat") for h in heads):
        raise ValueError(f"--heads must be a comma list of cont,cat; got {args.heads!r}")
    device = torch.device(args.device)
    t0 = time.time()

    z = np.load(args.npz, allow_pickle=False)
    if "protocol" in z.files and str(z["protocol"]) != "dreamin_piper_v1":
        raise ValueError(f"unexpected protocol {z['protocol']}")
    x, xc, pin = z["x"].astype(np.float32), z["xc"].astype(np.float32), z["pin_mm"].astype(np.float32)
    dx_all = z["dx"].astype(np.float32)
    traj, t_arr = z["traj"].astype(np.int64), z["t"].astype(np.int64)
    ids = np.unique(traj)
    rng = np.random.default_rng(20261208)
    val_ids = rng.choice(ids, size=max(1, int(round(args.val_frac * len(ids)))), replace=False)
    is_val = np.isin(traj, val_ids)
    ws = workspace_mask_np(x, pin, min_fr_mm=args.min_fr_mm) & workspace_mask_np(x + dx_all, pin, min_fr_mm=args.min_fr_mm)
    cond0 = np.zeros((len(x), 0), np.float32)
    f_next = wm_force_target(z["w_true_next"], z["f_peak_next"])   # WM target [W, p] (HANDOFF 13)
    w_obs_next = z["w_obs_next"].astype(np.float32)
    fit = extract_1step_transitions(x, xc, dx_all, pin, cond0, traj, t_arr, (~is_val) & ws, f_next)
    val = extract_1step_transitions(x, xc, dx_all, pin, cond0, traj, t_arr, is_val & ws, f_next)
    if args.max_rows and len(fit[0]) > args.max_rows:
        sel = np.random.default_rng(1).choice(len(fit[0]), args.max_rows, replace=False)
        fit = tuple(a[sel] for a in fit)
    hx_f, hxc_f, cmd_f, _, pn_f, dx_f, f_f = fit
    hx_v, hxc_v, cmd_v, _, pn_v, dx_v, _f_v = val
    if len(hx_f) < 100 or len(hx_v) < 20:
        raise RuntimeError(f"too few transitions: fit={len(hx_f)} val={len(hx_v)}")
    fr_v = hx_v[:, -1, 0] + pn_v
    groups = {"all": np.ones(len(hx_v), bool), "contact": fr_v >= CONTACT_FR_MM, "free": fr_v < CONTACT_FR_MM}
    extra = {0: (np.zeros((len(hx_f), 0), np.float32), np.zeros((len(hx_v), 0), np.float32)),
             18: (cmd_history_extra(hx_f, hxc_f), cmd_history_extra(hx_v, hxc_v))}
    print(f"[data] {args.npz}: rows={len(x)} trajs={len(ids)} (val {len(val_ids)}) transitions fit={len(hx_f)} "
          f"val={len(hx_v)} (contact {int(groups['contact'].sum())}, free {int(groups['free'].sum())})", flush=True)

    T = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)  # noqa: E731
    res: dict = {"npz": str(args.npz), "args": vars(args), "n_fit": int(len(hx_f)), "n_val": int(len(hx_v)),
                 "n_val_contact": int(groups["contact"].sum()), "heads": {}}
    for head in heads:
        res["heads"][head] = {}
        for ed in (0, 18):
            ex_f, ex_v = extra[ed]
            bank = TransitionBank(cap=len(hx_f), cond_dim=ed, device=device)
            bank.push_np(hx_f, hxc_f, cmd_f, ex_f, pn_f, dx_f, f_f, round_id=0, build_quads=True)
            wm = make_wm(head, ed, dx_f, args, device)
            wm.set_force_stats(*wrench_scales(f_f, w_obs_next))  # the wrench head is trained too (as production)
            wm.set_input_stats(bank.hx[:bank.size], bank.hxc[:bank.size], bank.cmd[:bank.size],
                               bank.cond[:bank.size], bank.pin[:bank.size])
            torch.manual_seed(args.seed)          # identical minibatch / noise stream for (a) and (b)
            loss = train(wm, bank, args, head == "cat")
            pred = predict(wm, T(hx_v), T(hxc_v), T(cmd_v), T(ex_v), T(pn_v))
            r = {g: errors(pred, dx_v, m) for g, m in groups.items()}
            r["train_loss_tail"] = round(loss, 5)
            res["heads"][head][f"extra{ed}"] = r
            print(f"[{head} extra_dim={ed:2d}] loss_tail={loss:.4f} "
                  + " ".join(f"{g}: mean|e|={v.get('mean_trans_err_mm')} rmse={v.get('rmse_axis')}" for g, v in r.items()
                             if isinstance(v, dict)), flush=True)
            del wm, bank
            if device.type == "cuda":
                torch.cuda.empty_cache()
        a, b = res["heads"][head]["extra0"], res["heads"][head]["extra18"]
        ratio = {}
        for g in groups:
            if a[g].get("n", 0) and a[g]["mean_trans_err_mm"] > 0:
                ratio[g] = {"mean_trans_err": round(b[g]["mean_trans_err_mm"] / a[g]["mean_trans_err_mm"], 4),
                            "rmse_trans": round(b[g]["rmse_trans_mm"] / a[g]["rmse_trans_mm"], 4),
                            "rmse_axis": [round(bb / aa, 4) if aa > 0 else None for aa, bb in zip(a[g]["rmse_axis"], b[g]["rmse_axis"])]}
        res["heads"][head]["ratio_b_over_a"] = ratio
        large = any(v["mean_trans_err"] < 0.7 for v in ratio.values())
        res["heads"][head]["large_gap_lt_0p7"] = bool(large)
        print(f"[{head}] ratio (b)/(a): " + " ".join(f"{g}={v['mean_trans_err']}" for g, v in ratio.items())
              + ("  -> LARGE GAP (< 0.7): stop and ask (Handoff 5.2)" if large else "  -> no large gap"), flush=True)
    res["elapsed_s"] = round(time.time() - t0, 1)
    if device.type == "cuda":
        res["gpu_peak_mb"] = round(torch.cuda.max_memory_allocated(device) / 2**20, 1)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[done] {res['elapsed_s']}s gpu_peak_mb={res.get('gpu_peak_mb')}", flush=True)


if __name__ == "__main__":
    main()
