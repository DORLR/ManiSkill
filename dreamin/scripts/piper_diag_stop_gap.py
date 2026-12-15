"""Measurement only (notes/TASK_diag_stop_gap.md): why does the WM under-predict cell stops on the policy's own
trajectories? Rolls out a trained policy in the sim with the online-collection sampler (`collect_online_real_round`,
unchanged; the episode spec is captured by wrapping `sample_episode_spec` to log k_ep and the transport delay), then
scores the one-step WM wrench of EACH ensemble member (same call inputs as imagination: true history, cmd, W_obs_t,
pin). Also scores the offline check pool. Writes one JSON per (data, WM)."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

import scripts.train_cam_dyna as tcd
from blindins.core import reading_stops, tick_reading_stops
from scripts.train_cam_dyna import F_STOP_N, TORQUE_STOP_NM
from piper_sim.cell import BOTA_SIGMA_M_PER_F
from scripts.piper_wm_force_check import history_all_rows, load_wm


def _worker(job):
    import piper_sim.insertion as ins
    orig = ins.sample_episode_spec
    log = []

    def wrapped(rng, *a, **k):
        spec = orig(rng, *a, **k)
        log.append({"k_ep": float(spec.k_ep_n_per_mm), "delay_ms": 1000.0 * float(spec.params.delay_s)})
        return spec
    ins.sample_episode_spec = wrapped
    try:
        out = tcd._real_rollout_worker(job)
    finally:
        ins.sample_episode_spec = orig
    for ep, lg in zip(out.get("episodes", []), log):
        ep["diag"] = lg
    return out


class _CapPool:
    def __init__(self, pool):
        self.pool, self.raw = pool, []

    def imap_unordered(self, _fn, jobs):
        for res in self.pool.imap_unordered(_worker, jobs):
            self.raw.append(res)
            yield res


def rollout(args, device):
    train_list = tcd.load_split_grasps(args.split)["train"]
    assert len(train_list) == 32
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    st = torch.load(args.train_state, map_location="cpu", weights_only=False)
    pi = tcd.BlindGRUPolicy(obs_dim=tcd.POLICY_OBS_DIM, hidden_dim=int(ck["gru_hidden"]))
    pi.load_state_dict(ck["policy"], strict=True)
    log_std = st["log_std"].float()
    grasp_stats = {int(g): {"ok": float(v["ok"]), "strict": float(v["strict"])} for g, v in st["grasp_stats"].items()}
    with mp.get_context("spawn").Pool(int(args.workers)) as pool:
        cp = _CapPool(pool)
        res = tcd.collect_online_real_round(cp, train_list, tcd.DiskErrorSampler(device=device), pi, int(ck["gru_hidden"]),
                                            log_std, grasp_stats, int(args.round_idx), int(args.eps), 240, int(args.seed),
                                            min_fr_mm=-40.0, log_std_max=float(np.log(0.4)))
    eps = []
    for r in cp.raw:
        if "error" in r:
            raise RuntimeError(r["error"])
        for ep in r["episodes"]:
            if ep["ok"]:
                eps.append({**ep["tel"], **ep["diag"], "outcome": ep["outcome"], "stop_force": ep["stop_force"],
                            "stop_torque": ep["stop_torque"]})
    summ = {k: res.get(k) for k in ("strict_rate", "outcomes", "n_ok") if k in res}
    return eps, summ


def rows_from_eps(eps):
    """Flatten episodes to per-step rows (history as in imagination / force_telemetry)."""
    R = {k: [] for k in ("hx", "hxc", "cmd", "cond", "pin", "w_true", "sig", "off", "k_ep", "delay", "traj", "is_stop",
                         "is_pre")}
    for i, e in enumerate(eps):
        x, xc = np.asarray(e["x"], np.float32), np.asarray(e["xc"], np.float32)
        T = len(xc)
        if T == 0:
            continue
        hx, hxc = tcd.padded_wm_history(x, xc)
        R["hx"].append(hx); R["hxc"].append(hxc); R["cmd"].append(xc)
        R["cond"].append(np.asarray(e["w_obs"], np.float32)); R["pin"].append(np.full(T, e["pin"], np.float32))
        R["w_true"].append(np.asarray(e["w_true_next"], np.float32))
        s = float(e["bota_sigma"])
        R["sig"].append(np.tile(np.r_[[s] * 3, [BOTA_SIGMA_M_PER_F * s] * 3].astype(np.float32), (T, 1)))
        R["off"].append(np.tile(np.asarray(e["bota_offset"], np.float32)[:6], (T, 1)))
        R["k_ep"].append(np.full(T, e["k_ep"], np.float32)); R["delay"].append(np.full(T, e["delay_ms"], np.float32))
        R["traj"].append(np.full(T, i))
        stop = np.zeros(T, bool); pre = np.zeros(T, bool)
        if e["stop_force"]:            # cell FORCE stop on the last step
            stop[-1] = True
            if T >= 2:
                pre[-2] = True
        R["is_stop"].append(stop); R["is_pre"].append(pre)
    return {k: np.concatenate(v) for k, v in R.items()}


def rows_from_pool(path):
    z = np.load(path)
    hx, hxc = history_all_rows(z["x"], z["xc"], z["traj"], z["t"].astype(np.int64))
    st = (z["fmax_ax"] > F_STOP_N) | (z["fmax_lat"] > F_STOP_N)
    traj = z["traj"]
    is_stop = np.zeros(len(st), bool); is_pre = np.zeros(len(st), bool)
    _, s0, cnt = np.unique(traj, return_index=True, return_counts=True)
    for s, n in zip(s0, cnt):
        idx = np.nonzero(st[s:s + n])[0]
        if len(idx):
            j = s + idx[0]
            is_stop[j] = True
            if idx[0] >= 1:
                is_pre[j - 1] = True
    sf = z["bota_sigma"].astype(np.float32)
    sig = np.stack([sf, sf, sf] + [BOTA_SIGMA_M_PER_F * sf] * 3, 1)
    off = np.zeros((len(sf), 6), np.float32); off[:, 2] = z["bota_offset_fz"]
    return {"hx": hx, "hxc": hxc, "cmd": z["xc"].astype(np.float32), "cond": z["w_obs"].astype(np.float32),
            "pin": z["pin_mm"].astype(np.float32), "w_true": z["w_true_next"].astype(np.float32), "sig": sig, "off": off,
            "k_ep": z["k_ep"].astype(np.float32), "delay": np.full(len(sf), np.nan, np.float32), "traj": traj,
            "is_stop": is_stop, "is_pre": is_pre}


@torch.no_grad()
def member_forces(wm, R, device, chunk=8192):
    T = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=device)  # noqa: E731
    out = []
    for s in range(0, len(R["cmd"]), chunk):
        r = slice(s, s + chunk)
        feat = wm._norm_feat(T(R["hx"][r]), T(R["hxc"][r]), T(R["cmd"][r]), T(R["cond"][r]), T(R["pin"][r]))
        if hasattr(wm, "members") and hasattr(wm.members[0], "forward_norm"):
            p = torch.stack([m.forward_norm(feat)[:, 6:] for m in wm.members]) * wm.w_scale   # (E, B, 6)
        else:
            raise RuntimeError("member force API not found")
        out.append(p.cpu())
    return torch.cat(out, 1)  # (E, N, 6)


def stats(v):
    v = np.asarray(v, np.float64)
    return {"n": int(v.size), "mean": round(float(v.mean()), 3) if v.size else None,
            "median": round(float(np.median(v)), 3) if v.size else None}


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3 or np.std(a[m]) == 0 or np.std(b[m]) == 0:
        return None
    return round(float(np.corrcoef(a[m], b[m])[0, 1]), 3)


def analyse(R, Wm, seed=0):
    g = torch.Generator().manual_seed(seed)
    E, N, _ = Wm.shape
    wt = torch.as_tensor(R["w_true"]); sig = torch.as_tensor(R["sig"]); off = torch.as_tensor(R["off"])
    F_true = wt[:, :3].norm(dim=1).numpy()
    Fm = Wm[..., :3].norm(dim=-1)                       # (E, N) |F_hat| per member
    w_mean = Wm.mean(0)
    ts1 = torch.randint(0, E, (N,), generator=g)
    w_ts1 = Wm[ts1, torch.arange(N)]
    w_max = Wm[Fm.argmax(0), torch.arange(N)]           # member with the largest |F_hat|
    preds = {"mean": w_mean, "ts1": w_ts1, "max_member": w_max, "true_end_W": wt}
    contact = F_true >= 1.0
    sets = {"stop": R["is_stop"], "pre_stop": R["is_pre"], "contact": contact,
            "contact_nonstop": contact & ~R["is_stop"]}
    out = {"n_rows": int(N), "n_stop": int(R["is_stop"].sum())}
    resid = {}
    for name, w in preds.items():
        Fh = w[:, :3].norm(dim=1).numpy()
        resid[name] = F_true - Fh
        d = {f"resid_{s}": stats(resid[name][m]) for s, m in sets.items()}
        if R["is_stop"].any():
            torch.manual_seed(seed + 1)
            f1, _ = reading_stops(w, float(F_STOP_N), float(TORQUE_STOP_NM))         # noise-free W_hat crosses
            f5, _, _ = tick_reading_stops(w, sig, off, float(F_STOP_N), float(TORQUE_STOP_NM))
            m = R["is_stop"]
            d["stop_hit_noisefree"] = round(float(f1.numpy()[m].mean()), 3)
            d["stop_hit_5readings"] = round(float(f5.numpy()[m].mean()), 3)
            d["false_stop_5readings_contact_nonstop"] = round(float(f5.numpy()[sets["contact_nonstop"]].mean()), 4)
        out[name] = d
    r = resid["mean"]
    out["corr_resid_mean"] = {
        "contact": {"k_ep": corr(r[contact], R["k_ep"][contact]), "delay": corr(r[contact], R["delay"][contact])},
        "stop": {"k_ep": corr(r[R["is_stop"]], R["k_ep"][R["is_stop"]]),
                 "delay": corr(r[R["is_stop"]], R["delay"][R["is_stop"]])},
    }
    # residual by k_ep tercile on contact steps
    ke = R["k_ep"]
    out["resid_mean_by_kep_contact"] = {f"{lo:.0f}-{hi:.0f}": stats(r[contact & (ke >= lo) & (ke < hi)])
                                         for lo, hi in ((3, 4), (4, 5), (5, 6.01))}
    out["k_ep_stop_vs_contact"] = {"stop": stats(ke[R["is_stop"]]), "contact": stats(ke[contact])}
    spread = Fm.std(0, unbiased=False).numpy()
    out["member_spread_absF"] = {s: stats(spread[m]) for s, m in sets.items()}
    out["F_true"] = {s: stats(F_true[m]) for s, m in sets.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt-round", type=int, default=17)
    ap.add_argument("--wm-rounds", type=int, nargs="+", default=[17, 8])
    ap.add_argument("--pool", default="/mnt/storage3/qingxin/dreamin_piper/data/piper_check_s13_press16.npz")
    ap.add_argument("--split", default=None)
    ap.add_argument("--eps", type=int, default=96)
    ap.add_argument("--round-idx", type=int, default=18)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run = Path(args.run)
    args.ckpt = run / f"ckpt_r{args.ckpt_round}.pt"
    args.train_state = run / "train_state.pt"
    if args.split is None:
        args.split = json.load(open(run / "config.json")).get("split", "data_meta/split.json")
    args.split = tcd._resolve(args.split)
    device = torch.device("cuda")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    eps, summ = rollout(args, device)
    np.save(out / "rollout_eps.npy", np.array(eps, dtype=object), allow_pickle=True)
    oc = {k: sum(e["outcome"] == k for e in eps) for k in ("success", "fail_force", "timeout")}
    print("rollout", len(eps), oc, flush=True)
    Rr = rows_from_eps(eps)
    Rp = rows_from_pool(args.pool)
    res = {"rollout_outcomes": oc, "n_eps": len(eps), "ckpt": str(args.ckpt)}
    for wr in args.wm_rounds:
        wm, wtype, _ = load_wm(str(run / f"wm_r{wr}.pt"), device)
        for dname, R in (("policy_rollout", Rr), ("check_pool", Rp)):
            Wm = member_forces(wm, R, device)
            res[f"{dname}/wm_r{wr}"] = analyse(R, Wm)
            print(dname, wr, json.dumps({k: res[f"{dname}/wm_r{wr}"][k].get("stop_hit_5readings")
                                         for k in ("mean", "ts1", "max_member", "true_end_W")}), flush=True)
    json.dump(res, open(out / "diag_stop_gap.json", "w"), indent=1)


if __name__ == "__main__":
    main()
