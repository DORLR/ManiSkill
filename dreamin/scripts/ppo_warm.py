"""HANDOFF 17-Z criterion 3 baseline: warm-started MODEL-FREE online PPO in the measured-parameter sim.

Identical to our policy wherever a reviewer could call it unfair (everything below is imported from
`train_cam_dyna.py`, not re-implemented):
  - observation [x_g (6), W_obs (6)], action u (6) -> u x ACT_SCALE -> PiperEpisode.step (0.9 mm limit, cmd limits,
    IK), network `BlindGRUPolicy` (GRU 192, same heads, same normalisation), critic `AsymGRUValue` (same privileged
    state; the WM epistemic column `mi` is 0 because there is no WM), log_std init / bounds, Adam settings, and
    `ppo_update` with the same PPO hyperparameters (normalisation statistics of x_g from the pool, ours from an
    exploratory imagined batch: no WM here; W_obs scale identical) (epochs 4, minibatches 4, clip 0.2, target KL 0.03, gamma, lambda).
  - reward `core.reward` with the same terms; its contact-residual term uses the TRUE motion: r = dx - (A u + B v)
    with the same free-space anchor (A, B) fitted on the same pool rows as our WM's anchor; force cost w_f |F| on the
    TRUE noise-free wrench; the same terminal handling (r_T / (1 - gamma), stop: - strict bonus, - stop_pen / (1 -
    gamma)).
  - terminations = the sim cell itself: success (strict TRUE pose), cell force / torque stop (14.7 N / 1.91 N m on the
    5 noisy readings), 240 steps (truncation, bootstrapped like ours at H).
  - start distribution and goal error: `sample_episode_spec` per episode (same as our online episodes), eps from the
    same `DiskErrorSampler` (5 mm disc), u_cap ~ U[U_CAP_MIN, U_CAP_MAX], the 32 train grasps, uniform.
Warm start from the SAME offline pool (data/piper_train_states_s17_press16.npz): behaviour cloning of the pool's
command increments into the actor (masked MSE of tanh(pre) on u = clip(dcmd / ACT_SCALE, -1, 1), obs = [x + eps of
the trajectory, W_obs]), and a value fit of the critic on the pool's discounted returns (same reward). Then online
PPO, `--eps-per-update` sim episodes per update (all stochastic, on-policy). Real online steps are counted like ours
(sim steps of completed episodes). Checkpoints in the deploy format of our runs (`ckpt_uNNNN.pt`, with `steps`),
every `--ckpt-every-steps`. Logs `metrics.jsonl` per update.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "dreamin")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _tcd():
    if "train_cam_dyna" in sys.modules:
        return sys.modules["train_cam_dyna"]
    spec = importlib.util.spec_from_file_location("train_cam_dyna", Path(__file__).resolve().parent / "train_cam_dyna.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_cam_dyna"] = mod
    spec.loader.exec_module(mod)
    return mod


T = _tcd()
PROTOCOL = T.TRAIN_PROTOCOL


# ----------------------------------------------------------------------------------------------- sim worker
def _ppo_worker(job: tuple) -> dict:
    """Run on-policy PiPER sim episodes on ONE train grasp; per step: obs, u, logp, cmd before the step, x, cmd_exec,
    true noise-free wrench; per episode: outcome."""
    grasp_rec, ep_specs, policy_sd_cpu, hidden_dim, log_std_np, steps, log_std_max = job
    T._setup_worker()
    from blindins.piper_episode import PiperEpisode
    from piper_sim.insertion import sample_episode_spec
    torch.set_num_threads(1)
    pi = T.BlindGRUPolicy(obs_dim=T.POLICY_OBS_DIM, hidden_dim=int(hidden_dim))
    pi.load_state_dict(policy_sd_cpu, strict=True)
    pi.eval()
    act_scale = pi.act_scale.detach().cpu().numpy().astype(np.float64)
    std = np.exp(np.clip(np.asarray(log_std_np, np.float64), T.LOG_STD_MIN, float(log_std_max)))
    out = {"episodes": [], "errors": []}
    env = T._worker_env()
    for es in ep_specs:
        rng = np.random.default_rng(int(es["seed"]) & 0xFFFFFFFF)
        eps = np.asarray(es["eps"], np.float64)
        spec = sample_episode_spec(rng, str(grasp_rec["port"]), grasp_rec["hole_yz_m"], eps, float(es["u_cap"]))
        try:
            ep = PiperEpisode(env, spec)
        except RuntimeError as exc:
            out["errors"].append(f"reset: {exc}")
            continue
        n = int(steps)
        obs = np.zeros((n, 12), np.float32)
        xs = np.zeros((n + 1, 6), np.float32)
        cmd_prev = np.zeros((n, 6), np.float32)
        cmd_exec = np.zeros((n, 6), np.float32)
        u_all = np.zeros((n, 6), np.float32)
        logp = np.zeros((n,), np.float32)
        w_true = np.zeros((n, 6), np.float32)
        xs[0] = ep.x
        pi.reset(1)
        f_max = 0.0
        stop_f = stop_m = False
        t_end = 0
        for t in range(n):
            o = np.concatenate([ep.x + eps, ep.w_obs]).astype(np.float32)
            with torch.no_grad():
                pre, _ = pi.step_blind(torch.from_numpy(o[None, :]))
            mu = np.tanh(pre.numpy()[0].astype(np.float64))
            u = mu + std * rng.standard_normal(6)
            lp = float(np.sum(-0.5 * ((u - mu) / std) ** 2 - np.log(std) - 0.5 * math.log(2 * math.pi)))
            cmd_prev[t] = ep.cmd
            rec = ep.step(u * act_scale)
            obs[t], u_all[t], logp[t] = o, u, lp
            xs[t + 1] = rec["x_next"]
            cmd_exec[t] = rec["cmd_exec"]
            w_true[t] = rec["w_true_next"]
            f_max = max(f_max, abs(float(rec["fmax_ax"])), abs(float(rec["fmax_lat"])))
            t_end = t + 1
            if ep.fail_force:
                stop_f = bool(rec["fail_force_only"])
                stop_m = bool(rec["fail_torque"]) and not stop_f
            if ep.done:
                break
        outcome = "success" if ep.success else ("fail_force" if ep.fail_force else "timeout")
        out["episodes"].append({
            "T": t_end, "obs": obs[:t_end], "x": xs[: t_end + 1], "cmd_prev": cmd_prev[:t_end],
            "cmd_exec": cmd_exec[:t_end], "u": u_all[:t_end], "logp": logp[:t_end], "w_true": w_true[:t_end],
            "eps": eps.astype(np.float32), "pin": float(ep.pin_mm), "u_cap": float(es["u_cap"]),
            "success": bool(ep.success), "fail": bool(ep.fail_force), "stop_force": stop_f, "stop_torque": stop_m,
            "outcome": outcome, "f_max": f_max,
        })
    return out


# ----------------------------------------------------------------------------------------------- reward / batch
def _r_true(x: torch.Tensor, cmd_exec: torch.Tensor, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Contact residual of the TRUE motion: dx - (clip(cmd - x) A^T + clip(x - x_prev) B^T) (the WM's r_pred with the
    true dx). x (T+1, 6) one episode; history padded with x_0 like the WM history."""
    x_cur, x_nxt = x[:-1], x[1:]
    x_prev = torch.cat([x[:1], x[:-2]], dim=0) if x.shape[0] > 2 else x[:1].expand_as(x_cur)
    up = torch.as_tensor(np.asarray(T.U_PHYS, np.float32), device=x.device)
    vp = torch.as_tensor(np.asarray(T.V_PHYS, np.float32), device=x.device)
    u = torch.maximum(torch.minimum(cmd_exec - x_cur, up), -up)
    v = torch.maximum(torch.minimum(x_cur - x_prev, vp), -vp)
    return (x_nxt - x_cur) - (u @ A.T + v @ B.T)


def _step_rewards(x, cmd_exec, w_true, pin, succ_last: bool, fail_last: bool, A, B, rew_cfg) -> torch.Tensor:
    """Per-step reward of one episode with the imagination's terminal handling (done = last step if succ or fail)."""
    r_res = _r_true(x, cmd_exec, A, B)
    pin_t = torch.full((x.shape[0] - 1,), float(pin), device=x.device)
    r = T.reward(x[1:], r_res, pin_t, rew_cfg) - float(rew_cfg.w_f) * torch.linalg.norm(w_true[:, :3], dim=-1)
    term = 1.0 / (1.0 - float(rew_cfg.gamma))
    if succ_last or fail_last:
        r_last = r[-1]
        if fail_last:
            r_last = r_last - float(rew_cfg.bonus) * T.strict_pose(x[-1:], pin_t[-1:]).float()[0]
        r_last = r_last * term
        if fail_last:
            r_last = r_last - float(rew_cfg.stop_pen) * term
        r = torch.cat([r[:-1], r_last[None]])
    return r


def _priv(x_cur, eps, cmd_prev, pin, u_cap):
    n = x_cur.shape[0]
    return T.pack_priv(x_cur, eps.expand(n, 6), cmd_prev, torch.full((n,), float(pin), device=x_cur.device),
                       torch.full((n,), float(u_cap), device=x_cur.device), torch.zeros((n,), device=x_cur.device))


def build_batch(eps_list, critic, A, B, rew_cfg, H, device) -> dict:
    Bn = len(eps_list)
    z = lambda *s: torch.zeros(s, dtype=torch.float32, device=device)
    obs, priv, act_u, logp, rew = z(H, Bn, 12), z(H, Bn, T.PRIV_DIM), z(H, Bn, 6), z(H, Bn), z(H, Bn)
    alive, done = z(H, Bn), z(H, Bn)
    xg_end, priv_end = z(1, Bn, 6), z(1, Bn, T.PRIV_DIM)
    trunc = torch.zeros((Bn,), dtype=torch.bool, device=device)
    for b, e in enumerate(eps_list):
        n = int(e["T"])
        f = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
        x, ce, cp = f(e["x"]), f(e["cmd_exec"]), f(e["cmd_prev"])
        eps = f(e["eps"])
        obs[:n, b] = f(e["obs"])
        act_u[:n, b] = f(e["u"])
        logp[:n, b] = f(e["logp"])
        priv[:n, b] = _priv(x[:-1], eps, cp, e["pin"], e["u_cap"])
        rew[:n, b] = _step_rewards(x, ce, f(e["w_true"]), e["pin"], e["success"], e["fail"], A, B, rew_cfg)
        alive[:n, b] = 1.0
        if e["success"] or e["fail"]:
            done[n - 1, b] = 1.0
        else:
            trunc[b] = True
        if n < H:   # dead steps: repeat the last real input (masked out)
            obs[n:, b] = obs[n - 1, b]
            priv[n:, b] = priv[n - 1, b]
        xg_end[0, b] = x[-1] + eps
        priv_end[0, b] = _priv(x[-1:], eps, ce[-1:], e["pin"], e["u_cap"])[0]
    with torch.no_grad():
        v_all = critic.forward_seq(torch.cat([obs[..., :6], xg_end]), torch.cat([priv, priv_end]))
    # value at step t for t < H; bootstrap value after the last real step for truncated episodes (240 steps)
    val = v_all[:H]
    last_val = torch.where(trunc, v_all[H], torch.zeros_like(v_all[H]))
    return {"obs": obs, "priv": priv, "act_u": act_u, "logp": logp, "rew": rew, "val": val, "last_val": last_val,
            "alive": alive, "done": done}


# ----------------------------------------------------------------------------------------------- warm start
def load_pool(states: Path, trajs_json: Path, split_gids, device):
    with np.load(states, allow_pickle=False) as raw:
        z = {k: raw[k] for k in ("x", "xc", "dx", "traj", "t", "grasp", "pin_mm", "u_cap", "w_obs", "w_obs_next", "w_true_next",
                                 "strict_true", "fmax_ax", "fmax_lat", "fail_torque")}
    eps_by_traj = {int(r["traj"]): np.asarray(r["eps"], np.float32) for r in json.loads(trajs_json.read_text())}
    is_test = ~np.isin(np.asarray(z["grasp"], np.int64), list(split_gids["train"]))
    return z, eps_by_traj, is_test


def pool_sequences(z, eps_by_traj, rows_ok):
    """Per trajectory (train rows), in t order: x (T+1 incl. x + dx of the last row), xc, w_obs, w_true, pin, u_cap,
    eps, success / stop at the last row."""
    traj = np.asarray(z["traj"])
    order = np.lexsort((np.asarray(z["t"]), traj))
    order = order[rows_ok[order]]
    out = []
    starts = np.flatnonzero(np.r_[True, traj[order][1:] != traj[order][:-1]])
    ends = np.r_[starts[1:], len(order)]
    for s, e in zip(starts, ends):
        rows = order[s:e]
        tid = int(traj[rows[0]])
        last = rows[-1]
        x = np.concatenate([z["x"][rows], (z["x"][last] + z["dx"][last])[None]]).astype(np.float32)
        stop_f = max(abs(float(z["fmax_ax"][last])), abs(float(z["fmax_lat"][last]))) > float(T.F_STOP_N)
        stop = stop_f or bool(z["fail_torque"][last])
        out.append({"x": x, "xc": z["xc"][rows].astype(np.float32), "w_obs": z["w_obs"][rows].astype(np.float32),
                    "w_true": z["w_true_next"][rows].astype(np.float32), "pin": float(z["pin_mm"][rows[0]]),
                    "u_cap": float(z["u_cap"][rows[0]]), "eps": eps_by_traj[tid],
                    "success": bool(z["strict_true"][last]) and not stop, "fail": stop})
    return out


def _pad(seqs, key, H, D):
    out = np.zeros((H, len(seqs), D), np.float32)
    m = np.zeros((H, len(seqs)), np.float32)
    for b, s in enumerate(seqs):
        a = s[key]
        out[: len(a), b] = a
        m[: len(a), b] = 1.0
    return out, m


def warm_start(policy, critic, seqs, A, B, rew_cfg, device, bc_steps, v_steps, seed, log):
    rng = np.random.default_rng(seed)
    act_scale = policy.act_scale.detach().cpu().numpy()
    for s in seqs:
        cmd_prev = np.concatenate([s["x"][:1], s["xc"][:-1]])
        s["u"] = np.clip((s["xc"] - cmd_prev) / act_scale, -1.0, 1.0).astype(np.float32)
        s["obs"] = np.concatenate([s["x"][:-1] + s["eps"], s["w_obs"]], axis=1)
        s["cmd_prev"] = cmd_prev
    perm = rng.permutation(len(seqs))
    n_val = max(1, len(seqs) // 10)
    val_i, tr_i = perm[:n_val], perm[n_val:]
    Hmax = max(len(s["xc"]) for s in seqs)

    def batch(idx):
        ss = [seqs[i] for i in idx]
        o, m = _pad(ss, "obs", Hmax, 12)
        u, _ = _pad(ss, "u", Hmax, 6)
        return (torch.as_tensor(o, device=device), torch.as_tensor(u, device=device), torch.as_tensor(m, device=device))

    opt = torch.optim.Adam(policy.parameters(), lr=1e-3)
    policy.train()
    for it in range(int(bc_steps)):
        o, u, m = batch(rng.choice(tr_i, size=min(128, len(tr_i)), replace=False))
        loss = ((torch.tanh(policy.forward_seq(o)) - u) ** 2).mean(-1).mul(m).sum() / m.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        if (it + 1) % 500 == 0 or it == 0:
            with torch.no_grad():
                o, u, m = batch(val_i)
                vl = float((((torch.tanh(policy.forward_seq(o)) - u) ** 2).mean(-1) * m).sum() / m.sum())
            log({"stage": "bc", "it": it + 1, "train_mse": round(float(loss), 5), "val_mse": round(vl, 5)})
    # value fit on the pool's discounted returns (same reward; truncated pool trajectories end with return 0 after
    # the last row: no bootstrap is available before a critic exists)
    g = float(rew_cfg.gamma)
    for s in seqs:
        f = lambda a: torch.as_tensor(a, device=device)
        r = _step_rewards(f(s["x"]), f(s["xc"]), f(s["w_true"]), s["pin"], s["success"], s["fail"], A, B, rew_cfg)
        r_np = r.detach().cpu().numpy().astype(np.float64)
        ret = np.zeros_like(r_np)
        acc = 0.0
        for t in range(len(r_np) - 1, -1, -1):
            acc = r_np[t] + g * acc
            ret[t] = acc
        s["ret"] = ret.astype(np.float32)[:, None]
        s["priv"] = _priv(f(s["x"][:-1]), f(s["eps"]), f(s["cmd_prev"]), s["pin"], s["u_cap"]).cpu().numpy()
        s["xg"] = (s["x"][:-1] + s["eps"]).astype(np.float32)
    optv = torch.optim.Adam(critic.parameters(), lr=5e-4)
    critic.train()
    for it in range(int(v_steps)):
        idx = rng.choice(tr_i, size=min(128, len(tr_i)), replace=False)
        ss = [seqs[i] for i in idx]
        xg, m = _pad(ss, "xg", Hmax, 6)
        pv, _ = _pad(ss, "priv", Hmax, T.PRIV_DIM)
        rt, _ = _pad(ss, "ret", Hmax, 1)
        xg, pv, rt, m = (torch.as_tensor(a, device=device) for a in (xg, pv, rt, m))
        vp = critic.forward_seq(xg, pv)
        loss = (F.smooth_l1_loss(vp, rt[..., 0], beta=5.0, reduction="none") * m).sum() / m.sum()
        optv.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
        optv.step()
        if (it + 1) % 500 == 0 or it == 0:
            log({"stage": "value_fit", "it": it + 1, "loss": round(float(loss), 4)})


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default=str(ROOT / "data/piper_train_states_s17_press16.npz"))
    ap.add_argument("--split", default="data_meta/split.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--budget-steps", type=int, default=2_073_600)
    ap.add_argument("--eps-per-update", type=int, default=96)
    ap.add_argument("--ckpt-every-steps", type=int, default=41_472)
    ap.add_argument("--bc-steps", type=int, default=3000)
    ap.add_argument("--v-steps", type=int, default=2000)
    ap.add_argument("--horizon", type=int, default=240)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    mpath = out / "metrics.jsonl"

    def log(rec):
        with open(mpath, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec)[:300], flush=True)

    split_path = (ROOT / "dreamin" / a.split) if not Path(a.split).is_absolute() else Path(a.split)
    split_gids = T.load_locked_split(split_path)
    train_list = T.load_split_grasps(split_path)["train"]
    rew_cfg = T.RewardCfg()
    states = Path(a.states)
    z, eps_by_traj, is_test = load_pool(states, states.with_name(states.stem + "_trajs.json"), split_gids, device)
    # free-space anchor: the same rows and fit as train_cam_dyna (fit rows only)
    val_mask = T.make_train_val_mask(z["traj"], is_test, val_frac=0.10, seed=20261208)
    fr_all = z["x"][:, 0] + z["pin_mm"]
    finite = np.all(np.isfinite(z["x"]), -1) & np.all(np.isfinite(z["xc"]), -1) & np.isfinite(z["pin_mm"])
    free_fit = (~is_test) & (~val_mask) & (fr_all < -float(T.FREE_SPACE_GATE_MM)) & finite
    cond = z["w_obs"]
    f_tgt = T.wm_force_target(z["w_true_next"], None)
    hx_fs, _, cmd_fs, _, pn_fs, dx_fs, _ = T.extract_1step_transitions(
        z["x"], z["xc"], z["dx"], z["pin_mm"], cond, z["traj"], z["t"], free_fit, f=f_tgt)
    A_np, B_np = T.fit_free_space_anchor(hx_fs, cmd_fs, dx_fs, pin_mm=pn_fs)
    A = torch.as_tensor(A_np, dtype=torch.float32, device=device)
    B = torch.as_tensor(B_np, dtype=torch.float32, device=device)
    _, w_obs_scale = T.wrench_scales(z["w_true_next"][~is_test], z["w_obs_next"][~is_test])   # as the WM bundle

    policy = T.BlindGRUPolicy(obs_dim=T.POLICY_OBS_DIM, hidden_dim=192).to(device)
    critic = T.AsymGRUValue(priv_dim=T.PRIV_DIM, gru_dim=128, hidden=256).to(device)
    log_std_max = math.log(0.40)
    log_std = nn.Parameter(torch.full((6,), min(T.LOG_STD_INIT, log_std_max), dtype=torch.float32, device=device))
    opt_pi = torch.optim.Adam(list(policy.parameters()) + [log_std], lr=3e-4, eps=1e-5)
    opt_v = torch.optim.Adam(critic.parameters(), lr=5e-4, eps=1e-5)
    state_path = out / "train_state.pt"
    steps_used, upd, next_ck = 0, 0, int(a.ckpt_every_steps)
    if a.resume and state_path.is_file():
        ck = torch.load(state_path, map_location="cpu", weights_only=False)
        policy.load_state_dict(ck["policy"]); critic.load_state_dict(ck["critic"])
        with torch.no_grad():
            log_std.copy_(ck["log_std"].to(device))
        opt_pi.load_state_dict(ck["opt_pi"]); opt_v.load_state_dict(ck["opt_v"])
        steps_used, upd, next_ck = int(ck["steps"]), int(ck["update"]), int(ck["next_ck"])
        log({"stage": "resume", "steps": steps_used, "update": upd})
    else:
        mpath.unlink(missing_ok=True)
        seqs = pool_sequences(z, eps_by_traj, ~is_test)
        xg_flat = torch.as_tensor(np.concatenate([s["x"][:-1] + s["eps"] for s in seqs]), device=device)
        pv_flat = torch.cat([_priv(torch.as_tensor(s["x"][:-1], device=device), torch.as_tensor(s["eps"], device=device),
                                   torch.as_tensor(np.concatenate([s["x"][:1], s["xc"][:-1]]), device=device),
                                   s["pin"], s["u_cap"]) for s in seqs])
        policy.set_stats(xg_flat, w_scale=torch.as_tensor(w_obs_scale, dtype=torch.float32))
        critic.set_stats(xg_flat, pv_flat)
        log({"stage": "setup", "pool_trajs": len(seqs), "pool_rows": int((~is_test).sum()), "seed": a.seed,
             "eps_per_update": a.eps_per_update, "budget_steps": a.budget_steps,
             "w_obs_scale": [round(float(v), 5) for v in w_obs_scale]})
        warm_start(policy, critic, seqs, A, B, rew_cfg, device, a.bc_steps, a.v_steps, a.seed, log)
        torch.save({"protocol": PROTOCOL, "policy": {k: v.detach().cpu() for k, v in policy.state_dict().items()},
                    "policy_type": "gru", "gru_hidden": 192, "obs_dim": int(T.POLICY_OBS_DIM),
                    "w_scale": [float(v) for v in policy.w_scale.tolist()], "mode": "ppo_warm", "seed": a.seed,
                    "round": -1, "steps": 0}, out / "ckpt_bc.pt")

    pool = mp.get_context("spawn").Pool(int(a.workers))
    eps_sampler = T.DiskErrorSampler(device="cpu")
    t0 = time.time()
    try:
        while steps_used < int(a.budget_steps):
            if (out / "STOP").exists():   # HANDOFF 17-Z: the chain found dev success >= ours
                log({"stage": "stop_file", "steps": steps_used})
                break
            rng = np.random.default_rng([a.seed, upd, 17])
            per = a.eps_per_update // len(train_list)
            extra = a.eps_per_update - per * len(train_list)
            counts = [per + (1 if i < extra else 0) for i in rng.permutation(len(train_list))]
            sd_cpu = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
            ls_np = log_std.detach().cpu().numpy().astype(np.float64)
            jobs, k = [], 0
            for r, c in zip(train_list, counts):
                specs = []
                for _ in range(c):
                    specs.append({"seed": int(rng.integers(0, 1 << 30)),
                                  "eps": eps_sampler.sample_np(r["port_id"], rng, quad_id=(upd * 4 + k) % 4).tolist(),
                                  "u_cap": float(rng.uniform(T.U_CAP_MIN, T.U_CAP_MAX))})
                    k += 1
                if specs:
                    jobs.append((r, specs, sd_cpu, 192, ls_np, a.horizon, log_std_max))
            eps_list, errors = [], []
            for res in pool.imap_unordered(_ppo_worker, jobs):
                eps_list += res["episodes"]
                errors += res["errors"]
            if len(eps_list) < 2:   # every reset failed: nothing to learn from (review 2026-12-16)
                log({"stage": "empty_batch", "update": upd, "errors": errors[:5]})
                upd += 1
                continue
            n_steps = int(sum(e["T"] for e in eps_list))
            steps_before = steps_used
            steps_used += n_steps
            if steps_used >= next_ck or steps_used >= int(a.budget_steps):
                # checkpoint = the policy BEFORE learning from this batch; it was trained on steps_before <= the
                # multiple / budget real steps (like ours: ckpt_r counts the rounds it learned from)
                torch.save({"protocol": PROTOCOL, "policy": {k2: v.detach().cpu() for k2, v in policy.state_dict().items()},
                            "policy_type": "gru", "gru_hidden": 192, "obs_dim": int(T.POLICY_OBS_DIM),
                            "w_scale": [float(v) for v in policy.w_scale.tolist()], "mode": "ppo_warm",
                            "seed": a.seed, "round": upd, "steps": steps_before}, out / f"ckpt_u{upd:04d}.pt")
                while next_ck <= steps_used:
                    next_ck += int(a.ckpt_every_steps)
            batch = build_batch(eps_list, critic, A, B, rew_cfg, a.horizon, device)
            info = T.ppo_update(policy, critic, log_std, opt_pi, opt_v, batch, rew_cfg, ppo_epochs=4, minibatches=4,
                                target_kl=0.03, log_std_max=log_std_max)
            oc = [e["outcome"] for e in eps_list]
            n = max(1, len(oc))
            fs = [e["f_max"] for e in eps_list if e["success"]]
            rec = {"stage": "update", "update": upd, "steps": steps_used, "episodes": len(oc),
                   "success": round(oc.count("success") / n, 4),
                   "force_stop": round(sum(e["stop_force"] for e in eps_list) / n, 4),
                   "torque_stop": round(sum(e["stop_torque"] for e in eps_list) / n, 4),
                   "timeout": round(oc.count("timeout") / n, 4), "mean_len": round(n_steps / n, 2),
                   "f_max_succ_p50": round(float(np.median(fs)), 3) if fs else None, "n_errors": len(errors),
                   "ppo": {k2: (round(v, 5) if isinstance(v, float) else v) for k2, v in info.items()},
                   "elapsed_s": round(time.time() - t0, 1)}
            log(rec)
            upd += 1
            torch.save({"policy": policy.state_dict(), "critic": critic.state_dict(), "log_std": log_std.detach().cpu(),
                        "opt_pi": opt_pi.state_dict(), "opt_v": opt_v.state_dict(), "steps": steps_used,
                        "update": upd, "next_ck": next_ck}, state_path)
    finally:
        pool.close()
        pool.join()
    log({"stage": "done", "steps": steps_used, "updates": upd})


if __name__ == "__main__":
    main()
