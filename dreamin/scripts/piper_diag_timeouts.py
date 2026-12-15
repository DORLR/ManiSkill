"""Measurement only (notes/TASK_diag_timeouts.md): why do Cont r17 episodes time out?

Re-rolls the 96 episodes of `piper_diag_stop_gap.py` (same sampler `collect_online_real_round`, round index 18, the
final grasp_stats and log_std of train_state.pt, ckpt_r17) with extra logging (true plug pose per step, the action, the
episode spec: goal-estimate error eps, start pose, grasp pitch, k_ep, delay, u_cap, grasp id). Training code unchanged;
the logging wraps `sample_episode_spec` and `PiperEpisode` inside the worker processes.

Part 2 (GPU): from states inside time-out (and, as control, success) episodes, imagination with the r17 WM + the r17
policy (GRU state warmed on the real observation sequence; first imagined reading = the real reading; the episode's own
sensor sigma / offset), K replicates per start, horizon = the real remaining steps. Plus the WM one-step dx error on
stuck vs moving contact steps.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

import scripts.train_cam_dyna as tcd
from blindins.core import ACT_SCALE, RewardCfg
from blindins.gru_policy import AsymGRUValue, BlindGRUPolicy
from piper_sim.cell import BOTA_SIGMA_M_PER_F
from scripts.piper_wm_force_check import load_wm

STEPS = 240


# ----------------------------------------------------------------------------------------------- re-roll (workers)
def _worker(job):
    import blindins.piper_episode as pe
    import piper_sim.insertion as ins
    orig_spec, orig_init, orig_step = ins.sample_episode_spec, pe.PiperEpisode.__init__, pe.PiperEpisode.step
    specs, logs = [], []

    def spec_w(rng, *a, **k):
        s = orig_spec(rng, *a, **k)
        specs.append({"k_ep": float(s.k_ep_n_per_mm), "delay_ms": 1000.0 * float(s.params.delay_s),
                      "eps": np.asarray(s.eps, float).tolist(), "xg0": np.asarray(s.xg0, float).tolist(),
                      "grasp_dpitch_deg": float(s.grasp_dpitch_deg), "grasp_dpos_m": float(s.grasp_dpos_m),
                      "u_cap": float(s.u_cap)})
        return s

    def init_w(self, env, spec):
        orig_init(self, env, spec)
        tr = env.truth()
        logs.append({"truth0": [tr["depth_left_mm"], tr["lateral_mm"], tr["angle_deg"]], "steps": []})

    def step_w(self, a):
        rec = orig_step(self, a)
        logs[-1]["steps"].append([rec["depth_left_mm"], rec["lateral_mm"], rec["angle_deg"], *rec["a_policy"][:3],
                                  *rec["a_exec"][:3], rec["fmax_ax"], rec["fmax_lat"], float(rec["strict_true"])])
        return rec

    ins.sample_episode_spec, pe.PiperEpisode.__init__, pe.PiperEpisode.step = spec_w, init_w, step_w
    try:
        out = tcd._real_rollout_worker(job)
    finally:
        ins.sample_episode_spec, pe.PiperEpisode.__init__, pe.PiperEpisode.step = orig_spec, orig_init, orig_step
    li = 0
    for ep, sp in zip(out.get("episodes", []), specs):
        ep["spec"] = sp
        ep["gid"] = int(out["gid"])
        ep["grasp"] = str(out["grasp"])
        if ep["ok"]:
            ep["truth"] = logs[li]
            li += 1
    return out


class _CapPool:
    def __init__(self, pool):
        self.pool, self.raw = pool, []

    def imap_unordered(self, _fn, jobs):
        for res in self.pool.imap_unordered(_worker, jobs):
            self.raw.append(res)
            yield res


def reroll(run: Path, ckpt_round: int, workers: int, device):
    split = tcd._resolve(json.load(open(run / "config.json")).get("split", "data_meta/split.json"))
    train_list = tcd.load_split_grasps(split)["train"]
    ck = torch.load(run / f"ckpt_r{ckpt_round}.pt", map_location="cpu", weights_only=False)
    st = torch.load(run / "train_state.pt", map_location="cpu", weights_only=False)
    pi = BlindGRUPolicy(obs_dim=tcd.POLICY_OBS_DIM, hidden_dim=int(ck["gru_hidden"]))
    pi.load_state_dict(ck["policy"], strict=True)
    gs = {int(g): {"ok": float(v["ok"]), "strict": float(v["strict"])} for g, v in st["grasp_stats"].items()}
    with mp.get_context("spawn").Pool(int(workers)) as pool:
        cp = _CapPool(pool)
        tcd.collect_online_real_round(cp, train_list, tcd.DiskErrorSampler(device=device), pi, int(ck["gru_hidden"]),
                                      st["log_std"].float(), gs, 18, 96, STEPS, 0, min_fr_mm=-40.0,
                                      log_std_max=float(np.log(0.4)))
    eps = []
    for r in cp.raw:
        if "error" in r:
            raise RuntimeError(r["error"])
        for ep in r["episodes"]:
            if ep["ok"]:
                tr = ep["truth"]
                S = np.asarray(tr["steps"], np.float64)
                eps.append({**ep["tel"], **ep["spec"], "gid": ep["gid"], "grasp": ep["grasp"], "outcome": ep["outcome"],
                            "stochastic": ep["stochastic"], "stop_force": ep["stop_force"], "truth0": tr["truth0"],
                            "depth_left": S[:, 0], "lat_true": S[:, 1], "ang_true": S[:, 2], "a_pol": S[:, 3:6],
                            "a_exec": S[:, 6:9], "fmax_ax": S[:, 9], "fmax_lat": S[:, 10], "strict": S[:, 11]})
    return eps


# ----------------------------------------------------------------------------------------------- analysis
def q(v, p):
    v = np.asarray(v, float)
    return None if v.size == 0 else round(float(np.quantile(v, p)), 2)


def summ(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return {"n": int(v.size), "mean": None if not v.size else round(float(v.mean()), 3), "p10": q(v, 0.1),
            "median": q(v, 0.5), "p90": q(v, 0.9)}


def per_episode(e):
    T = len(e["xc"])
    wt = np.asarray(e["w_true_next"], float)
    f_ax = -wt[:, 2]
    f_lat = np.hypot(wt[:, 0], wt[:, 1])
    fmag = np.linalg.norm(wt[:, :3], axis=1)
    contact = fmag >= 1.0
    fc = int(np.argmax(contact)) if contact.any() else None
    dl, lat, ang = e["depth_left"], e["lat_true"], e["ang_true"]
    L = float(e["pin"])
    x = np.asarray(e["x"], float)
    k = min(100, T - 1)
    a_tr = np.linalg.norm(e["a_exec"], axis=1) / float(ACT_SCALE[0])   # executed translation step / 0.9 mm
    dx = np.diff(x[:, :3], axis=0)
    path = np.linalg.norm(dx[-k:], axis=1).sum()
    net = np.linalg.norm(x[-1, :3] - x[-1 - k, :3])
    dist = np.hypot(np.maximum(dl, 0.0), lat)                         # distance to the seated pose (depth, lateral)
    k40 = min(40, T - 1)
    rec = {
        "T": T, "outcome": e["outcome"], "gid": e["gid"], "pin": L,
        "end_depth_left": float(dl[-1]), "end_lat": float(lat[-1]), "end_ang": float(ang[-1]),
        "first_contact": fc, "contact_share": float(contact.mean()),
        "contact_share_after_fc": None if fc is None else float(contact[fc:].mean()),
        "d_depth_last100": float(dl[-1] - dl[-1 - k]), "d_lat_last100": float(lat[-1] - lat[-1 - k]),
        "path_last100_mm": float(path), "net_last100_mm": float(net),
        "straightness_last100": float(net / path) if path > 1e-9 else None,
        "step_frac_last100": float(a_tr[-k:].mean()),
        "f_ax_last100": float(f_ax[-k:].mean()), "f_lat_last100": float(f_lat[-k:].mean()),
        "f_ax_max_last100": float(np.abs(f_ax[-k:]).max()), "f_lat_max_last100": float(f_lat[-k:].max()),
        "d_dist_last40": float(dist[-1] - dist[-1 - k40]),
        "min_depth_left": float(dl.min()),
        # x-axis (insertion) command sign flips over the last 100 steps (oscillation)
        "ax_cmd_flips_last100": int((np.diff(np.sign(e["a_exec"][-k:, 0])) != 0).sum()),
        "eps_lat": float(np.linalg.norm(np.asarray(e["eps"])[1:3])), "eps_ax": float(abs(e["eps"][0])),
        "eps_rot": float(np.linalg.norm(np.asarray(e["eps"])[3:6])),
        "start_lat_true": float(e["truth0"][1]), "start_ang_true": float(e["truth0"][2]),
        "grasp_dpitch": float(abs(e["grasp_dpitch_deg"])), "k_ep": float(e["k_ep"]), "delay_ms": float(e["delay_ms"]),
        "stochastic": bool(e["stochastic"]),
    }
    if fc is None:
        cls = "a_never_contact"
    elif dl[-1] > L - 0.5:
        cls = "b_on_face_outside_mouth"
    elif dl[-1] <= 2.25:
        cls = "d_almost_seated"
    else:
        cls = "c_in_mouth_not_seated"
    rec["class"] = cls
    rec["strict_fail"] = {"depth": bool(abs(dl[-1]) >= 1.25), "lat": bool(lat[-1] >= 2.0), "ang": bool(ang[-1] >= 4.0)}
    return rec


def bin_table(recs, key, edges):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        rs = [r for r in recs if lo <= r[key] < hi]
        n = len(rs)
        c = {o: sum(r["outcome"] == o for r in rs) for o in ("success", "fail_force", "timeout")}
        out.append({"bin": f"[{lo:g}, {hi:g})", "n": n,
                    **{o: (round(v / n, 2) if n else None) for o, v in c.items()}})
    return out


# ----------------------------------------------------------------------------------------------- part 2: imagination
def imagination_from_states(eps, recs, run: Path, ckpt_round: int, device, every=20, K=32, seed=0):
    ck = torch.load(run / f"ckpt_r{ckpt_round}.pt", map_location="cpu", weights_only=False)
    st = torch.load(run / "train_state.pt", map_location="cpu", weights_only=False)
    wm, _, _ = load_wm(str(run / f"wm_r{ckpt_round}.pt"), device)
    pi = BlindGRUPolicy(obs_dim=tcd.POLICY_OBS_DIM, hidden_dim=int(ck["gru_hidden"])).to(device)
    pi.load_state_dict(ck["policy"], strict=True)
    pi.eval()
    critic = AsymGRUValue(priv_dim=tcd.PRIV_DIM, gru_dim=128, hidden=256).to(device)
    critic.load_state_dict(st["critic"], strict=True)
    log_std = st["log_std"].float().to(device)
    min_p = float(ck["min_p"])
    orig_sensor, orig_wobs, orig_reset = tcd.sample_wrench_sensor, tcd.imagined_w_obs, pi.reset
    rows = []
    torch.manual_seed(seed)
    try:
        for e, r in zip(eps, recs):
            if r["outcome"] not in ("timeout", "success") or r["first_contact"] is None:
                continue
            x = np.asarray(e["x"], np.float32)
            xc = np.asarray(e["xc"], np.float32)
            hx_all, hxc_all = tcd.padded_wm_history(x, xc)
            wobs = np.asarray(e["w_obs"], np.float32)
            epsv = np.asarray(e["eps"], np.float32)
            sf = float(e["bota_sigma"])
            sig = torch.tensor([sf] * 3 + [BOTA_SIGMA_M_PER_F * sf] * 3, dtype=torch.float32, device=device)
            off = torch.as_tensor(np.asarray(e["bota_offset"], np.float32)[:6], device=device)
            T = len(xc)
            for t in range(r["first_contact"], T, every):
                H = STEPS - t
                if H < 5:
                    continue
                # warm the GRU on the real observations of steps 0..t-1
                pi.reset(1)
                with torch.no_grad():
                    for k in range(t):
                        o = torch.as_tensor(np.r_[x[k] + epsv, wobs[k]][None], dtype=torch.float32, device=device)
                        pi.step_blind(o)
                h0 = pi._h.detach().clone() if pi._h is not None else torch.zeros((1, pi.hidden_dim), device=device)

                def reset_w(B, _h0=h0):
                    orig_reset(B)
                    pi._h = _h0.expand(B, -1).contiguous().clone()

                class _S:
                    def sample(self, B, randomize_u_cap=True):
                        return {"hist_x": torch.as_tensor(hx_all[t][None], device=device).expand(B, -1, -1).clone(),
                                "hist_xc": torch.as_tensor(hxc_all[t][None], device=device).expand(B, -1, -1).clone(),
                                "eps": torch.as_tensor(epsv[None], device=device).expand(B, -1).clone(),
                                "pin": torch.full((B,), float(e["pin"]), device=device),
                                "cond": torch.zeros((B, 6), device=device),
                                "u_cap": torch.full((B,), float(e["u_cap"]), device=device),
                                "gid": torch.full((B,), int(e["gid"]), dtype=torch.int64, device=device)}

                pi.reset = reset_w
                tcd.sample_wrench_sensor = lambda B, dev: (sig[None].expand(B, -1).clone(), off[None].expand(B, -1).clone())
                tcd.imagined_w_obs = lambda w, s, b, _t=t: torch.as_tensor(wobs[_t][None], device=device).expand(
                    w.shape[0], -1).clone()
                with torch.no_grad():
                    ib = tcd.collect_imagined_rollout(wm, pi, critic, log_std, _S(), B=K, H=H, rew_cfg=RewardCfg(),
                                                      min_p=min_p, device=device)
                rows.append({"ep_outcome": r["outcome"], "gid": r["gid"], "t": t, "H": H,
                             "img_success": float(ib["strict_rate"]), "img_force_stop": float(ib["force_stop_rate"]),
                             "img_timeout": float(ib["timeout_rate"])})
    finally:
        tcd.sample_wrench_sensor, tcd.imagined_w_obs = orig_sensor, orig_wobs
        pi.reset = orig_reset
    return rows


@torch.no_grad()
def wm_dx_on_stuck(eps, recs, run: Path, ckpt_round: int, device):
    """One-step WM dx (member mean) vs the sim on contact steps; stuck = |true dx_trans| < 0.05 mm while the
    executed translation command is >= 0.3 mm."""
    wm, _, _ = load_wm(str(run / f"wm_r{ckpt_round}.pt"), device)
    out = {}
    groups = {"timeout": [], "success": []}
    for e, r in zip(eps, recs):
        if r["outcome"] not in groups:
            continue
        x = np.asarray(e["x"], np.float32)
        xc = np.asarray(e["xc"], np.float32)
        hx, hxc = tcd.padded_wm_history(x, xc)
        groups[r["outcome"]].append((hx, hxc, xc, np.asarray(e["w_obs"], np.float32), float(e["pin"]),
                                     np.diff(x, axis=0), np.linalg.norm(np.asarray(e["w_true_next"])[:, :3], axis=1),
                                     np.linalg.norm(e["a_exec"], axis=1)))
    for g, items in groups.items():
        if not items:
            continue
        cat = [np.concatenate([it[i] for it in items]) for i in range(3)]
        cond = np.concatenate([it[3] for it in items])
        pin = np.concatenate([np.full(len(it[2]), it[4], np.float32) for it in items])
        dx_true = np.concatenate([it[5] for it in items])
        fmag = np.concatenate([it[6] for it in items])
        a_n = np.concatenate([it[7] for it in items])
        T = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)  # noqa: E731
        xn = wm.step(T(cat[0]), T(cat[1]), T(cat[2]), T(cond), T(pin), min_p=1.0)[0].cpu().numpy()
        dx_hat = xn - cat[0][:, -1]
        tr_true = np.linalg.norm(dx_true[:, :3], axis=1)
        tr_hat = np.linalg.norm(dx_hat[:, :3], axis=1)
        contact = fmag >= 1.0
        stuck = contact & (tr_true < 0.05) & (a_n >= 0.3)
        moving = contact & (tr_true >= 0.05)
        out[g] = {
            "n_contact": int(contact.sum()), "stuck_share_of_contact": round(float(stuck.sum() / max(1, contact.sum())), 3),
            "stuck": {"n": int(stuck.sum()), "true_mm": summ(tr_true[stuck]), "wm_mm": summ(tr_hat[stuck]),
                      "wm_ax_mm": summ(dx_hat[stuck, 0]), "true_ax_mm": summ(dx_true[stuck, 0]),
                      "wm_predicts_motion_ge_0.1mm": round(float((tr_hat[stuck] >= 0.1).mean()), 3) if stuck.any() else None},
            "moving": {"n": int(moving.sum()), "true_mm": summ(tr_true[moving]), "wm_mm": summ(tr_hat[moving]),
                       "rmse_trans_mm": round(float(np.sqrt(((dx_hat[moving, :3] - dx_true[moving, :3]) ** 2).sum(1).mean())), 4)
                       if moving.any() else None},
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt-round", type=int, default=17)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reuse", action="store_true", help="reuse the saved re-roll")
    args = ap.parse_args()
    run, out = Path(args.run), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    f = out / "reroll_eps.npy"
    if args.reuse and f.exists():
        eps = list(np.load(f, allow_pickle=True))
    else:
        eps = reroll(run, args.ckpt_round, args.workers, device)
        np.save(f, np.array(eps, dtype=object), allow_pickle=True)
    recs = [per_episode(e) for e in eps]
    res = {"n_eps": len(recs), "outcomes": {o: sum(r["outcome"] == o for r in recs) for o in ("success", "fail_force", "timeout")}}
    by = lambda o: [r for r in recs if r["outcome"] == o]  # noqa: E731
    TO, SU = by("timeout"), by("success")
    res["classes_timeout"] = {c: sum(r["class"] == c for r in TO) for c in
                              ("a_never_contact", "b_on_face_outside_mouth", "c_in_mouth_not_seated", "d_almost_seated")}
    res["d_failing_criteria"] = {k: sum(r["strict_fail"][k] for r in TO if r["class"] == "d_almost_seated")
                                 for k in ("depth", "lat", "ang")}
    keys = ["end_depth_left", "end_lat", "end_ang", "min_depth_left", "first_contact", "contact_share",
            "contact_share_after_fc", "d_depth_last100", "d_lat_last100", "path_last100_mm", "net_last100_mm",
            "straightness_last100", "step_frac_last100", "f_ax_last100", "f_lat_last100", "f_ax_max_last100",
            "f_lat_max_last100", "ax_cmd_flips_last100", "d_dist_last40"]
    res["compare"] = {k: {"timeout": summ([r[k] for r in TO if r[k] is not None]),
                          "success": summ([r[k] for r in SU if r[k] is not None])} for k in keys}
    res["per_class_timeout"] = {c: {k: summ([r[k] for r in TO if r["class"] == c and r[k] is not None]) for k in keys}
                                for c in res["classes_timeout"]}
    st_su = [r["T"] for r in SU]
    res["steps_to_success"] = {"median": q(st_su, 0.5), "p90": q(st_su, 0.9), "max": max(st_su) if st_su else None,
                               "limit": STEPS, "n_ge_200": sum(s >= 200 for s in st_su)}
    res["timeouts_progressing_last40"] = sum(r["d_dist_last40"] <= -1.0 for r in TO)   # >= 1 mm closer in 40 steps
    res["bins"] = {
        "eps_lat_mm": bin_table(recs, "eps_lat", [0, 1, 2, 3, 4, 5.01]),
        "eps_ax_mm": bin_table(recs, "eps_ax", [0, 1, 2, 3, 100]),
        "start_lat_true_mm": bin_table(recs, "start_lat_true", [0, 2, 3, 4, 5, 100]),
        "k_ep": bin_table(recs, "k_ep", [3, 4, 5, 6.01]),
        "delay_ms": bin_table(recs, "delay_ms", [0, 10, 20, 30, 40.01]),
        "grasp_abs_dpitch_deg": bin_table(recs, "grasp_dpitch", [0, 0.5, 1.0, 1.5, 2.01]),
        "start_tilt_true_deg": bin_table(recs, "start_ang_true", [0, 1, 2, 3, 100]),
        "stochastic": [{"bin": s, "n": len(rs), **{o: round(sum(r["outcome"] == o for r in rs) / len(rs), 2)
                                                   for o in ("success", "fail_force", "timeout")}}
                       for s, rs in (("deterministic", [r for r in recs if not r["stochastic"]]),
                                     ("stochastic", [r for r in recs if r["stochastic"]]))],
    }
    gid_tab = {}
    for r in recs:
        g = gid_tab.setdefault(r["gid"], {"n": 0, "success": 0, "fail_force": 0, "timeout": 0})
        g["n"] += 1
        g[r["outcome"]] += 1
    res["by_gid"] = gid_tab
    res["per_episode_timeouts"] = [{k: r[k] for k in ("gid", "class", "end_depth_left", "end_lat", "end_ang", "pin",
                                                      "first_contact", "d_dist_last40", "f_ax_last100", "stochastic")}
                                   for r in TO]
    json.dump(res, open(out / "diag_timeouts_part1.json", "w"), indent=1, default=float)
    print(json.dumps({k: res[k] for k in ("outcomes", "classes_timeout", "steps_to_success")}), flush=True)
    img = imagination_from_states(eps, recs, run, args.ckpt_round, device)
    dxs = wm_dx_on_stuck(eps, recs, run, args.ckpt_round, device)
    res["imagination_from_states"] = {
        g: {"n_starts": len(rs), "img_success": summ([x["img_success"] for x in rs]),
            "img_force_stop": summ([x["img_force_stop"] for x in rs]), "img_timeout": summ([x["img_timeout"] for x in rs])}
        for g, rs in (("timeout", [x for x in img if x["ep_outcome"] == "timeout"]),
                      ("success", [x for x in img if x["ep_outcome"] == "success"]))}
    res["imagination_rows"] = img
    res["wm_dx_stuck"] = dxs
    json.dump(res, open(out / "diag_timeouts.json", "w"), indent=1, default=float)
    print(json.dumps({"img": res["imagination_from_states"], "dx": dxs})[:3000], flush=True)


if __name__ == "__main__":
    main()
