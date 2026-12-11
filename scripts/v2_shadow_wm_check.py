#!/usr/bin/env python3
"""Shadow check of the world model on the policy's own real rollouts (analysis only).

Question: on the states a trained policy actually visits in the real simulator, does its world model (WM) let
the plug pass through the faceplate where real physics blocks it ("wall passing"), or block it where real
physics lets it in?

Method. Runs `scripts/v2_eval_cadfree.py` unchanged (same CLI, plan, perception and control loop). For each
controller named with `--shadow NAME=WM_PATH`, while the real closed-loop rollout runs, read-only hooks record
the real hand state and the executed command of every control step in the WM's own frame. After the rollout,
the WM is replayed open-loop from every real history with the real executed commands:

  WM frame (exactly as in the offline pool, scripts/v2_collect_offline_wm.py + blindins/v2_sim.setup_standoff_v2):
    T_hp0  = hand->plug transform right after robot.reset      H* = T_goal . T_hp0^-1      R = port_axes(T_goal x-axis)
    x_t    = relative_state(hand_t, H*, R) * [1000,1000,1000,17,17,17]   (mm; rotations as rotvec x 17 mm)
    c_t    = same map applied to the IK target hand pose of step t (if IK failed, c_t = x_t, as the evaluator does)
  L = true pin length (mm). Tip past the faceplate: f(x) = x[0] + L (> 0: tips beyond the faceplate).
  k-step replay from start t (3 <= t <= T-k; t >= 3 so the history is real, as in WM training):
    h = (x_{t-3..t}, c_{t-3..t-1});  for j = 0..k-1:
      u_j = c_{t+j} - x_{t+j}            (the push the policy really applied at step t+j, |u_j| <= u_cap)
      c^_j = x^_{t+j} + u_j              (same push applied to the WM's own state; x^_t = x_t, so c^_0 = c_t)
      x^_{t+j+1} = WM.step(h, c^_j, cond, L);  h <- shift (append x^_{t+j+1}, c^_j)
  compared with the real x_{t+k}. Replaying the push (not the absolute command) keeps the WM inputs inside the
  range it was trained on (imagination always commands within u_cap of the WM's own state). k = 1 is exact and is
  the primary number; k > 1 shows how errors compound. Two WM sampling settings: "ts" = training setting (min_p from the run config,
  one random ensemble member / mode sample per step, the same setting the policy was trained with), "mean" =
  min_p = 1 (ensemble mean for Cont, mode decode for Cat).

Events, per (start t, horizon k):
  wall_pass   : f(x_{t+k}) <= 0.5 mm  and  f(x^_{t+k}) > 1.0 mm   (real tips not in the hole, WM says > 1 mm in)
  false_block : f(x_{t+k}) >  1.0 mm  and  f(x^_{t+k}) <= 0.5 mm  (real tips > 1 mm in, WM says not in)
  zone of the start state: free f(x_t) < -4 (the WM's linear free-space law applies), near -4 <= f(x_t) <= 1,
  inside f(x_t) > 1.
Also, on the real states themselves, the flag used for imagined rollouts in training:
  real_ghost15 = any_t [ f(x_t) > 1  and  |x_t[1:3]| >= 1.5 ]

The policy never sees the WM here; control is exactly the stock evaluator. Hooks only read simulator state.
CLI: the stock evaluator CLI plus `--shadow NAME=CKPT` (NAME must also be a `--ctrl NAME=CKPT`). The WM is the one
the checkpoint's policy was trained in: round r's PPO runs in wm_r{r}.pt (train_cam_dyna.py saves wm_r{r+1} after
the round's WM update, then ckpt_r{r}); frozen-WM modes use wm_r0.pt. min_p is the checkpoint's own min_p.
Only suites with ports A-D (dev, dev_inj, test, test_inj): the WM condition is undefined for unseen shapes.

Self-checks abort the whole run (BaseException), and any error inside the shadow code is re-raised as such, so the
stock per-episode records can never be altered by it: one IK call and one physics command per step, state
continuity between steps, finite states, commands and predictions.
"""
from __future__ import annotations

import v2_eval_cadfree as ev  # noqa: E402  (thread limits + sys.path exactly as the stock evaluator)

import argparse  # noqa: E402
import contextlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402
from unittest import mock  # noqa: E402

from blindins.core import FREE_SPACE_GATE_MM as FREE_MM  # noqa: E402  (blindins is on sys.path after ev)

import numpy as np  # noqa: E402
import torch  # noqa: E402

ENV_KEY = "DREAMIN_SHADOW_SPEC"
K_LIST = (1, 4, 8, 16)
F_IN_MM = 1.0
F_OUT_MM = 0.5
HB = 3  # history back: hist_x = x[t-3..t], hist_xc = c[t-3..t-1] (blindins.cat_wm.extract_1step_transitions)

_ORIG_ROLLOUT = ev._run_blind_rollout
_ORIG_INIT = ev._init_worker
_S: dict = {"rec": None, "wm": {}, "gate": {}, "spec": None}


class ShadowCheckError(BaseException):
    """Self-check failure; BaseException so the stock worker's `except Exception` cannot hide it."""


@contextlib.contextmanager
def _as_check(where: str):
    """Re-raise any ordinary error in shadow code as ShadowCheckError (aborts the run; never a per-episode fail)."""
    try:
        yield
    except ShadowCheckError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ShadowCheckError(f"shadow {where} failed: {type(exc).__name__}: {exc}") from exc


def _init_worker(*args, **kwargs) -> None:
    _ORIG_INIT(*args, **kwargs)
    import blindins.cam_goal as cg
    from wm.env.robot import Robot

    orig_ik = cg.local_dls_ik

    def ik(robot, T_target, seed_q, *a, **k):
        sol = orig_ik(robot, T_target, seed_q, *a, **k)
        rec = _S["rec"]
        if rec is not None:
            with _as_check("ik hook"):
                rec["ik"].append((np.array(T_target, dtype=np.float64, copy=True), sol is None))
        return sol

    cg.local_dls_ik = ik

    orig_reset = Robot.reset

    def reset(self, seed, pitch_deg, grasp_pos_m):
        info = orig_reset(self, seed, pitch_deg, grasp_pos_m)
        with _as_check("reset hook"):
            T_hp0 = np.linalg.inv(self.hand_pose()) @ ev._sapien_pose_T(self.base.charger.pose)
            self._shadow_reset = {"T_hp0": T_hp0, "pitch_deg": float(pitch_deg), "grasp_pos_m": float(grasp_pos_m)}
        return info

    Robot.reset = reset
    _S["spec"] = json.loads(os.environ[ENV_KEY])


def _get_wm(name: str):
    if name not in _S["wm"]:
        from blindins.cat_wm import CatARWorldModelEnsemble
        from blindins.cont_wm import ContMSEWorldModelEnsemble

        spec = _S["spec"][name]
        b = torch.load(spec["wm"], map_location="cpu", weights_only=True)
        if b["wm_type"] != spec["wm_type"]:
            raise ShadowCheckError(f"{name}: WM type {b['wm_type']} != expected {spec['wm_type']} for mode {spec['mode']}")
        cls = {"cont_mse_resmlp_ens": ContMSEWorldModelEnsemble, "cat_ar_resmlp_ens": CatARWorldModelEnsemble}[b["wm_type"]]
        # CPU only: the model constructors fork the CUDA RNG when CUDA is visible, which would start CUDA in
        # every worker of this CPU-only evaluator.
        with mock.patch("torch.cuda.is_available", return_value=False), mock.patch("torch.cuda.device_count", return_value=0):
            _S["wm"][name] = cls.from_bundle(b, device="cpu")
        _S["gate"][name] = bool(b["cfg"].get("use_free_space_gate", True))
    return _S["wm"][name]


@torch.no_grad()
def _replay(wm, X: np.ndarray, C: np.ndarray, cond: np.ndarray, L: float, min_p: float, seed: int) -> dict:
    """Open-loop k-step WM replay from every real history t in [HB, T-1]; returns predictions at K_LIST."""
    T = C.shape[0]
    starts = np.arange(HB, T)
    B = len(starts)
    Xt = torch.from_numpy(X.astype(np.float32))
    Ct = torch.from_numpy(C.astype(np.float32))
    st = torch.from_numpy(starts)
    hx = torch.stack([Xt[st + d] for d in range(-HB, 1)], dim=1)        # (B, 4, 6) = x[t-3..t]
    hxc = torch.stack([Ct[st + d] for d in range(-HB, 0)], dim=1)       # (B, 3, 6) = c[t-3..t-1]
    cond_t = torch.from_numpy(np.broadcast_to(cond.astype(np.float32), (B, 6)).copy())
    pin_t = torch.full((B,), float(L), dtype=torch.float32)
    preds: dict[int, np.ndarray] = {}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed) & 0x7FFFFFFF)
        for j in range(max(K_LIST)):
            s = torch.clamp(st + j, max=T - 1)                          # beyond the episode: ignored below
            cmd = hx[:, -1] + (Ct[s] - Xt[s])                           # real push applied to the WM's own state
            xn, _ = wm.step(hx, hxc, cmd, cond_t, pin_t, min_p=float(min_p))
            live = (st + j) <= T - 1
            if not bool(torch.isfinite(xn[live]).all()):
                raise ShadowCheckError(f"non-finite WM prediction at replay step {j}")
            hx = torch.cat([hx[:, 1:], xn[:, None]], dim=1)
            hxc = torch.cat([hxc[:, 1:], cmd[:, None]], dim=1)
            if j + 1 in K_LIST:
                preds[j + 1] = xn.numpy().astype(np.float64)
    return {"starts": starts, "preds": preds}


def _score(X: np.ndarray, rp: dict, L: float) -> dict:
    T = X.shape[0] - 1
    f_real = X[:, 0] + L
    out = {}
    for k in K_LIST:
        ok = rp["starts"] + k <= T
        t0 = rp["starts"][ok]
        xr = X[t0 + k]
        xp = rp["preds"][k][ok]
        fr, fp = xr[:, 0] + L, xp[:, 0] + L
        f0 = f_real[t0]
        wall = (fr <= F_OUT_MM) & (fp > F_IN_MM)
        fblk = (fr > F_IN_MM) & (fp <= F_OUT_MM)
        e_ax = np.abs(fp - fr)
        e_lat = np.linalg.norm(xp[:, 1:3] - xr[:, 1:3], axis=1)
        # free: the WM's free-space linear law applies there (when the bundle's gate is on)
        zones = {"free": f0 < -FREE_MM, "near": (f0 >= -FREE_MM) & (f0 <= F_IN_MM), "inside": f0 > F_IN_MM}
        zrec = {}
        for zn, zm in zones.items():
            zrec[zn] = {
                "n": int(zm.sum()),
                "wall_pass": int((wall & zm).sum()),
                "false_block": int((fblk & zm).sum()),
                "ax_err_mean_mm": round(float(e_ax[zm].mean()), 4) if zm.any() else None,
                "lat_err_mean_mm": round(float(e_lat[zm].mean()), 4) if zm.any() else None,
            }
        first = None
        if wall.any():
            i = int(np.flatnonzero(wall)[0])
            first = {"t": int(t0[i]), "x_t": np.round(X[t0[i]], 3).tolist(), "x_real": np.round(xr[i], 3).tolist(),
                     "x_pred": np.round(xp[i], 3).tolist()}
        f_pred_aligned = [None] * (T + 1)
        for tt, v in zip(t0 + k, fp):
            f_pred_aligned[int(tt)] = round(float(v), 3)
        out[f"k{k}"] = {
            "n": int(ok.sum()), "wall_pass": int(wall.sum()), "false_block": int(fblk.sum()),
            "zones": zrec, "first_wall_pass": first, "f_pred": f_pred_aligned,
        }
    return out


def _shadow_rollout(robot, ctrl, ctrl_kind, H_star_cam, R_cam, steps, u_cap_mm, ep_rng_seed) -> dict:
    name = next((n for n, c, _k in ev._WCTX["controllers"] if c is ctrl), None)
    if name is None or name not in _S["spec"]:
        return _ORIG_ROLLOUT(robot, ctrl, ctrl_kind, H_star_cam, R_cam, steps, u_cap_mm, ep_rng_seed)
    rs = vars(robot).get("_shadow_reset")
    if rs is None:
        raise ShadowCheckError("robot.reset hook did not run")
    if "_command" in vars(robot) or _S["rec"] is not None:
        raise ShadowCheckError("shadow hooks already installed (nested rollout?)")
    with _as_check("pre-rollout"):
        ctx = _prepare(robot, rs)
    x_now = ctx["x_now"]
    rec = {"ik": [], "x_pre": [], "x_post": []}
    orig_command = robot._command

    def command(sol, n: int = 1) -> None:
        if n != 1:
            raise ShadowCheckError(f"expected one physics command per control step, got n={n}")
        with _as_check("command hook"):
            rec["x_pre"].append(x_now())
        orig_command(sol, n)              # stock call: its own exceptions stay ordinary
        with _as_check("command hook"):
            rec["x_post"].append(x_now())

    robot._command = command
    _S["rec"] = rec
    try:
        out = _ORIG_ROLLOUT(robot, ctrl, ctrl_kind, H_star_cam, R_cam, steps, u_cap_mm, ep_rng_seed)
    finally:
        _S["rec"] = None
        del robot._command
    with _as_check("post-rollout"):
        return _analyse(robot, out, rec, ctx, name, rs, ep_rng_seed, steps)


def _prepare(robot, rs) -> dict:
    from wm.sim.geometry import port_axes, relative_state

    base = robot.base
    T_goal = ev._sapien_pose_T(base.goal_pose)
    H_star = T_goal @ np.linalg.inv(rs["T_hp0"])
    R = port_axes(T_goal[:3, 0])
    scale = np.r_[np.full(3, 1000.0), np.full(3, float(ev.ROT_LEVER_MM))]

    def x_now() -> np.ndarray:
        return relative_state(robot.hand_pose(), H_star, R) * scale

    T_hp_start = np.linalg.inv(robot.hand_pose()) @ ev._sapien_pose_T(base.charger.pose)
    D = np.linalg.inv(rs["T_hp0"]) @ T_hp_start
    return {
        "H_star": H_star, "R": R, "scale": scale, "L": float(robot.port_spec.pin_length_m) * 1000.0,
        "x_now": x_now, "x0": x_now(),
        "slip_mm": float(np.linalg.norm(D[:3, 3]) * 1000.0), "slip_deg": ev._rot_deg(D[:3, :3]),
    }


def _analyse(robot, out, rec, ctx, name, rs, ep_rng_seed, steps) -> dict:
    from blindins.analysis_common import PORT_TO_ID
    from blindins.v2_sim import grasp_cond
    from wm.sim.geometry import relative_state

    base = robot.base
    x0, H_star, R, scale, L = ctx["x0"], ctx["H_star"], ctx["R"], ctx["scale"], ctx["L"]
    slip_mm, slip_deg = ctx["slip_mm"], ctx["slip_deg"]

    n = int(steps)
    if len(rec["ik"]) != n or len(rec["x_post"]) != n:
        raise ShadowCheckError(f"step count mismatch: ik={len(rec['ik'])} cmd={len(rec['x_post'])} steps={n}")
    X = np.vstack([x0[None]] + [v[None] for v in rec["x_post"]])
    Xpre = np.vstack(rec["x_pre"])
    if np.abs(Xpre - X[:-1]).max() > 1e-6:
        raise ShadowCheckError(f"state moved between control steps: {np.abs(Xpre - X[:-1]).max():.3g}")
    C = np.vstack([
        Xpre[t] if failed else relative_state(T_tgt, H_star, R) * scale
        for t, (T_tgt, failed) in enumerate(rec["ik"])
    ])
    if not (np.isfinite(X).all() and np.isfinite(C).all()):
        raise ShadowCheckError("non-finite state or command")

    spec = _S["spec"][name]
    wm = _get_wm(name)
    cond = grasp_cond(PORT_TO_ID[robot.port_type], rs["pitch_deg"], rs["grasp_pos_m"])
    seed = (int(ep_rng_seed) * 1000003 + sum(map(ord, name))) & 0x7FFFFFFF
    sh = {"wm": spec["wm"], "ckpt_round": spec["round"], "min_p_ts": spec["min_p"], "pin_length_mm": round(L, 3), "slip_mm": round(slip_mm, 4),
          "slip_deg": round(slip_deg, 4), "ik_fails": int(sum(f for _T, f in rec["ik"]))}
    for tag, mp_ in (("ts", float(spec["min_p"])), ("mean", 1.0)):
        sh[tag] = _score(X, _replay(wm, X, C, cond, L, mp_, seed), L)
    f_real = X[:, 0] + L
    lat_real = np.hypot(X[:, 1], X[:, 2])
    sh["real_ghost15"] = bool(((f_real > F_IN_MM) & (lat_real >= 1.5)).any())
    # End-of-episode consistency (diagnostic only). depth_no_slip = plug depth if the plug had not moved in the
    # hand since reset; its gap to the evaluator's depth is pure in-hand slip; -x[0] differs from depth_no_slip
    # by a tilt term (hand-to-plug lever under rotation).
    T_goal = ev._sapien_pose_T(base.goal_pose)
    rel0 = np.linalg.inv(T_goal) @ robot.hand_pose() @ rs["T_hp0"]
    depth_no_slip = -float(rel0[0, 3]) * 1000.0
    T_hp_end = np.linalg.inv(robot.hand_pose()) @ ev._sapien_pose_T(base.charger.pose)
    D_end = np.linalg.inv(rs["T_hp0"]) @ T_hp_end
    sh["end"] = {
        "depth_eval_mm": float(out["depth_end_mm"]),
        "depth_no_slip_mm": round(depth_no_slip, 4),
        "minus_x0_mm": round(float(-X[-1, 0]), 4),
        "slip_end_mm": round(float(np.linalg.norm(D_end[:3, 3]) * 1000.0), 4),
        "slip_end_deg": round(ev._rot_deg(D_end[:3, :3]), 4),
    }
    sh["free_space_gate"] = _S["gate"][name]
    sh["f_real"] = np.round(f_real, 3).tolist()
    sh["lat_real"] = np.round(lat_real, 3).tolist()
    out["shadow"] = sh
    return out


def _atomic_write_json_compact(obj: dict, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp{path.suffix}")
    try:
        tmp.write_text(json.dumps(obj, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


_FROZEN_MODES = ("cat_ar_frozen_gru", "cont_mse_frozen_gru", "cat_ar_frozen_mlp", "cont_mse_frozen_mlp")  # train_cam_dyna.py
_ALLOWED_SUITES = ("dev", "dev_inj", "test", "test_inj")


def _parse_shadow_args() -> None:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--shadow", action="append", default=[], help="NAME=CKPT (same NAME and CKPT as a --ctrl)")
    mine, rest = ap.parse_known_args(sys.argv[1:])
    if not mine.shadow:
        raise SystemExit("give at least one --shadow NAME=CKPT")
    ctrl: dict[str, str] = {}
    suites: list[str] = []
    for i, a in enumerate(rest):
        if a == "--ctrl" and i + 1 < len(rest):
            n_, p_ = (v.strip() for v in rest[i + 1].split("=", 1))
            ctrl[n_] = p_
        elif a == "--suites":
            for v in rest[i + 1:]:
                if v.startswith("--"):
                    break
                suites.append(v)
    bad = [x for x in suites if x not in _ALLOWED_SUITES]
    if not suites or bad:
        raise SystemExit(f"shadow check needs --suites from {_ALLOWED_SUITES} (ports A-D); got {suites}")
    spec = {}
    for item in mine.shadow:
        if "=" not in item:
            raise SystemExit(f"--shadow {item!r}: expected NAME=CKPT")
        nm, p = (v.strip() for v in item.split("=", 1))
        if nm in spec:
            raise SystemExit(f"--shadow {nm} given twice")
        if nm not in ctrl or Path(ctrl[nm]).resolve() != Path(p).resolve():
            raise SystemExit(f"--shadow {nm}={p}: needs a --ctrl {nm} with the same checkpoint")
        cp = Path(p).resolve()
        if not cp.is_file():
            raise SystemExit(f"--shadow {nm}: missing {cp}")
        ck = torch.load(cp, map_location="cpu", weights_only=True)
        mode, rnd, mp_ = str(ck["mode"]), int(ck["round"]), float(ck["min_p"])
        wp = cp.parent / ("wm_r0.pt" if mode in _FROZEN_MODES else f"wm_r{rnd}.pt")
        if not wp.is_file():
            raise SystemExit(f"--shadow {nm}: missing {wp}")
        cfg = json.loads((cp.parent / "config.json").read_text())
        if float(cfg["min_p"]) != mp_ or str(cfg["mode"]) != mode:
            raise SystemExit(f"--shadow {nm}: checkpoint min_p/mode {mp_}/{mode} != config {cfg['min_p']}/{cfg['mode']}")
        wm_type = "cat_ar_resmlp_ens" if mode.startswith("cat_ar") else "cont_mse_resmlp_ens"
        spec[nm] = {"ckpt": str(cp), "wm": str(wp), "min_p": mp_, "mode": mode, "round": rnd, "wm_type": wm_type}
    os.environ[ENV_KEY] = json.dumps(spec)
    sys.argv = [sys.argv[0]] + rest


ev._init_worker = _init_worker
ev._run_blind_rollout = _shadow_rollout
ev._atomic_write_json = _atomic_write_json_compact

if __name__ == "__main__":
    _parse_shadow_args()
    ev.main()
