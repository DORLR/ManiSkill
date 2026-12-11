"""Imitation Learning (IL) Baselines: Offline Filtered BC (`bc_offline`) & Online Privileged-Teacher DAgger (`dagger_online`).

Strict scientific & zero-leakage guarantees:
  1. Identical policy architecture to Dyna & Online RL: `BlindGRUPolicy(hidden_dim=192)` consuming ONLY
     strictly causal blind proprioceptive frames `(x_cam, cmd - x_cam, cmd - cmd_prev)` + 5D blind coverage.
  2. Strict split isolation: `train` (32 grasps ONLY) enforced via `load_locked_split` +
     `assert_test_split_integrity` + per-worker `allowed_train_gids` guard. ZERO `dev`/`test` access.
  3. Two non-strawman IL modes:
     - `bc_offline`: Full-episode BPTT Behavior Cloning from `t = 0` on ALL successful (`diagnosis`
       post-step strict) `train` trajectories in `data/merged_train_states.npz` (exact same offline
       dataset seen by Round-0 WM), with strictly causal `cmd_prev` indexing (zero lookahead!) and
       hover-anchored `eps[1:6] = -x[0, 1:6] + hover_jitter` (matching live `xg[0, 1:6] ~ 0` with zero
       goal-direction shortcut leakage!).
     - `dagger_online`: Episode-level Online DAgger (Ross et al., AISTATS 2011; Chen et al., CoRL 2019;
       de Haan et al., NeurIPS 2019) strictly on the 32 `train` grasps with the EXACT same real-sim
       episode budget (`rounds * online_eps_per_round`), fixed physical-unit `MF_OBS_MU`/`MF_OBS_SD`
       normalization (matching `modelfree_gru`), and start-error / `U_CAP` distribution as `train_cam_dyna.py`.
  4. Saves round checkpoints `ckpt_r{k}.pt` in the exact schema ingested by `scripts/eval_live_cam.py`
     and `scripts/select_dev_ckpts.py`, enabling identical `dev` round selection and paired locked `test` /
     OOD / clearance / unseen-shape evaluation.
"""
from __future__ import annotations

import argparse
import atexit
import json
import math
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

# Lock BLAS/OpenMP threads to 1 BEFORE importing NumPy/OpenCV/PyTorch so spawned workers never oversubscribe.
for _thr_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thr_var] = "1"

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

cv2.setNumThreads(1)

CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = (
    CODE_ROOT.parent
    if (CODE_ROOT.name == "code" and not (CODE_ROOT / "data/split.json").exists() and (CODE_ROOT.parent / "data/split.json").exists())
    else CODE_ROOT
)
sys.path.insert(0, str(CODE_ROOT))

from blindins.analysis_common import PORT_TO_ID, load_locked_split, parse_gid  # noqa: E402
from blindins.cam_goal import CameraErrorBank  # noqa: E402
from blindins.core import (  # noqa: E402
    BOX,
    HIST,
    assert_test_split_integrity,
    clone_state_dict,
)
from blindins.gru_policy import BlindGRUPolicy, GRU_IN_DIM, compute_blind_coverage_seq  # noqa: E402

MODES = ("bc_offline", "dagger_online")
U_CAP_MIN = 1.25
U_CAP_MAX = 2.00
UNIFORM_EPS_SCALE_MM = np.array([1.0, 2.2, 2.2, 0.55, 0.55, 0.55], dtype=np.float32)

# Exact same fixed physical-unit observation scale priors used by `modelfree_gru` in `train_cam_dyna.py`
MF_OBS_MU = [0.0] * GRU_IN_DIM
MF_OBS_SD = [
    8.0, 3.0, 3.0, 1.0, 1.0, 1.0,      # xg (6)
    1.0, 1.0, 1.0, 0.2, 0.2, 0.2,      # ug (6)
    0.5, 0.5, 0.5, 0.05, 0.05, 0.05,   # da (6)
    2.0, 2.0, 2.0, 2.0, 8.0,           # cov (5)
]

_WORKER_STATE = {"ready": False, "robot": None, "port": None}


def _resolve(p_str: str) -> Path:
    p = Path(p_str)
    return p if p.is_absolute() else (ROOT / p)


def _atomic_torch_save(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp{path.suffix}")
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_write_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp{path.suffix}")
    try:
        tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _append_jsonl(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj) + "\n")


def _close_worker_env() -> None:
    try:
        if _WORKER_STATE["robot"] is not None:
            _WORKER_STATE["robot"].env.close()
    except Exception:  # noqa: BLE001
        pass
    _WORKER_STATE["robot"], _WORKER_STATE["port"] = None, None


def _setup_worker() -> None:
    if _WORKER_STATE["ready"]:
        return
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    sys.path.insert(0, str(CODE_ROOT))
    sys.path.insert(0, str(ROOT / "third_party/ManiSkill/world_model/src"))
    from blindins import norender
    from blindins.wm_glue import state_only_robot

    norender.apply()
    state_only_robot()
    atexit.register(_close_worker_env)
    _WORKER_STATE["ready"] = True


def _load_train_grasps(split_path: Path, grasps_dir: Path) -> list[dict]:
    """Load strictly `train` (32 grasps) metadata with hard leakage verification."""
    split_gids = load_locked_split(split_path)
    raw = json.loads(split_path.read_text(encoding="utf-8"))
    train_list: list[dict] = []
    seen_gids: set[int] = set()
    for g in raw["splits"]["train"]:
        port = str(g["port"])
        grasp = str(g["grasp"])
        gid = parse_gid(port, grasp)
        if gid not in split_gids["train"]:
            raise ValueError(f"LEAKAGE VIOLATION: gid={gid} ({grasp}) not in train split")
        gp = grasps_dir / port / grasp / "grasp.json"
        if not gp.is_file():
            raise FileNotFoundError(f"Missing grasp.json: {gp}")
        gmeta = json.loads(gp.read_text(encoding="utf-8"))
        axis = np.asarray(gmeta.get("axis"), dtype=np.float64)
        if axis.shape != (3,) or (not np.all(np.isfinite(axis))) or float(np.linalg.norm(axis)) < 1e-9:
            raise ValueError(f"Invalid grasp axis in {gp}: {axis}")
        axis = axis / float(np.linalg.norm(axis))
        train_list.append({
            "port": port,
            "port_id": PORT_TO_ID[port],
            "grasp": grasp,
            "gid": gid,
            "episode_seed": int(g["episode_seed"]),
            "pitch_deg": float(g["pitch_deg"]),
            "grasp_pos_m": float(g["grasp_pos_m"]),
            "axis": axis.tolist(),
        })
        seen_gids.add(gid)
    if seen_gids != split_gids["train"]:
        raise ValueError(f"Train grasp mismatch: expected {len(split_gids['train'])}, got {len(seen_gids)}")
    return train_list


def _smoothstep(edge0: float, edge1: float, val: float) -> float:
    """Compact-support C^1 cubic smoothstep: 0.0 at/beyond `edge0`, 1.0 at/beyond `edge1` (supports edge0 > edge1)."""
    denom = float(edge1) - float(edge0)
    if abs(denom) < 1e-12:
        return 1.0 if float(val) >= float(edge1) else 0.0
    t = (float(val) - float(edge0)) / denom
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    return t * t * (3.0 - 2.0 * t)


def _privileged_teacher_action(
    x: np.ndarray,
    cmd: np.ndarray,
    v: np.ndarray,
    L_mm: float,
    u_cap: float,
    act_scale: np.ndarray,
) -> np.ndarray:
    """Smooth velocity-form PI privileged geometric teacher strictly on `train` grasps (`H*`-frame).

    Properties:
      - Integrates incremental setpoint updates directly on `u = cmd - x` with anti-windup, giving
        exact zero steady-state error under Panda PD gravity sag (`0.3-1.2 mm`) and multi-pin friction.
      - Uses compact-support `C^1` flat-top smoothstep gates (`w_err`, `w_ent`, `w = max(w_err, w_ent)`)
        so misaligned pre-entry states hold exact `-L_mm - 1.5 mm` standoff (`w = 0`), while aligned or
        validly entered plugs (`x[0] >= -L_mm + 1.3 mm`, `lat <= 0.85 mm`, `rot <= 0.85 mm`) target exact
        `x0_tgt = 0.0 mm` (`w = 1`) with zero premature faceplate push or in-hole retraction.
      - Uses `lead_cap = 0.95 * u_cap` with `w`-blended independent norm caps:
        lateral `(0.90 - 0.20 * w) * lead_cap`, rotational `0.35 * lead_cap`,
        combined lateral+rotational `(0.92 - 0.14 * w) * lead_cap`, and remaining axial lead
        `sqrt(max(0, lead_cap^2 - ||u_lr||^2))`.
    """
    x_f = np.asarray(x, dtype=np.float64)
    cmd_f = np.asarray(cmd, dtype=np.float64)
    v_f = np.asarray(v, dtype=np.float64)
    sc_f = np.asarray(act_scale, dtype=np.float64)
    if (
        x_f.shape != (6,)
        or cmd_f.shape != (6,)
        or v_f.shape != (6,)
        or sc_f.shape != (6,)
        or (not np.all(np.isfinite(x_f)))
        or (not np.all(np.isfinite(cmd_f)))
        or (not np.all(np.isfinite(v_f)))
        or (not np.all(np.isfinite(sc_f)))
        or np.any(sc_f <= 0.0)
        or (not math.isfinite(float(L_mm)))
        or float(L_mm) <= 0.0
        or (not math.isfinite(float(u_cap)))
        or float(u_cap) < 0.0
    ):
        raise ValueError(f"Invalid inputs to _privileged_teacher_action: L_mm={L_mm}, u_cap={u_cap}")

    lead_cap = 0.95 * float(u_cap)
    if lead_cap <= 0.0:
        return np.clip(x_f - cmd_f, -sc_f, sc_f)

    u_cur = cmd_f - x_f
    lat = float(np.linalg.norm(x_f[1:3]))
    rot = float(np.linalg.norm(x_f[3:6]))

    # Compact-support C^1 flat-top alignment & in-hole entry gate in [0, 1]
    w_err = _smoothstep(0.42, 0.12, lat) * _smoothstep(0.45, 0.12, rot)
    depth_prog = _smoothstep(-float(L_mm) + 0.3, -float(L_mm) + 1.3, float(x_f[0]))
    w_ent = depth_prog * _smoothstep(2.0, 0.85, lat) * _smoothstep(2.0, 0.85, rot)
    w = max(w_err, w_ent)

    # Incremental damped PI updates on lateral & rotational leads with w-blended anti-windup caps
    lat_cap = (0.90 - 0.20 * w) * lead_cap
    rot_cap = 0.35 * lead_cap
    lr_cap = (0.92 - 0.14 * w) * lead_cap

    du_lat = np.clip(-0.35 * x_f[1:3] - 0.30 * v_f[1:3], -sc_f[1:3], sc_f[1:3])
    du_rot = np.clip(-0.25 * x_f[3:6] - 0.20 * v_f[3:6], -sc_f[3:6], sc_f[3:6])
    u_lat = u_cur[1:3] + du_lat
    n_lat = float(np.linalg.norm(u_lat))
    if n_lat > lat_cap:
        u_lat = u_lat * (lat_cap / n_lat)
    u_rot = u_cur[3:6] + du_rot
    n_rot = float(np.linalg.norm(u_rot))
    if n_rot > rot_cap:
        u_rot = u_rot * (rot_cap / n_rot)

    u_lr = np.concatenate([u_lat, u_rot])
    n_lr = float(np.linalg.norm(u_lr))
    if n_lr > lr_cap:
        u_lr = u_lr * (lr_cap / n_lr)

    # Smooth axial target & integral-action lead within remaining radial budget
    x0_hover = -float(L_mm) - 1.5
    x0_tgt = (1.0 - w) * x0_hover
    rem_sq = max(0.0, (lead_cap ** 2) - float(np.dot(u_lr, u_lr)))
    ax_cap = math.sqrt(rem_sq)
    du_ax = float(np.clip(0.45 * (x0_tgt - float(x_f[0])) - 0.25 * float(v_f[0]), -sc_f[0], sc_f[0]))
    u_ax = float(np.clip(float(u_cur[0]) + du_ax, -ax_cap, ax_cap))

    u_des = np.empty(6, dtype=np.float64)
    u_des[0] = u_ax
    u_des[1:6] = u_lr
    a_raw = (x_f + u_des) - cmd_f
    return np.clip(a_raw, -sc_f, sc_f)


def _dagger_rollout_worker(job: tuple) -> dict:
    """Collect real ManiSkill episode-level DAgger rollouts strictly on ONE `train` grasp."""
    (
        grasp_rec,
        ep_specs,
        policy_sd_cpu,
        hidden_dim,
        beta,
        steps,
        allowed_train_gids,
    ) = job
    _setup_worker()
    from mani_skill.envs.tasks.tabletop.wminsertion_v2.ports import get_port_spec
    from wm.collect.explore import Explorer, offset_pose
    from wm.data.outcome import diagnosis
    from wm.data.recorder import _truth_rel
    from wm.env.expert import Expert
    from wm.env.robot import Robot
    from wm.sim.geometry import pose_from_state, port_axes, relative_state
    from blindins.cam_goal import local_dls_ik, robust_kinematic_move

    gid_meta = parse_gid(str(grasp_rec["port"]), str(grasp_rec["grasp"]))
    if gid_meta != int(grasp_rec["gid"]) or gid_meta not in allowed_train_gids:
        raise ValueError(f"LEAKAGE VIOLATION in DAgger worker: gid={gid_meta} ({grasp_rec['grasp']}) forbidden")

    pi = BlindGRUPolicy(hidden_dim=int(hidden_dim))
    pi.load_state_dict(policy_sd_cpu, strict=True)
    pi.eval()
    act_scale_np = pi.act_scale.detach().cpu().numpy().astype(np.float64)

    out = {
        "gid": gid_meta,
        "grasp": grasp_rec["grasp"],
        "episodes": [],
        "demos": [],
    }
    try:
        if _WORKER_STATE["port"] != grasp_rec["port"]:
            _close_worker_env()
            _WORKER_STATE["robot"], _WORKER_STATE["port"] = Robot(grasp_rec["port"]), grasp_rec["port"]
        robot = _WORKER_STATE["robot"]
        expert = Expert(robot)
        robot.reset(int(grasp_rec["episode_seed"]), float(grasp_rec["pitch_deg"]), float(grasp_rec["grasp_pos_m"]))
        if not (expert.to_safe_from_spawn() and expert.run("insert", lambda *a: None, seed_offset=0).get("completed")):
            out["error"] = f"{grasp_rec['grasp']}: reference insertion failed"
            return out
        H_star = robot.hand_pose()
        axis = np.asarray(grasp_rec["axis"], dtype=np.float64)
        R = port_axes(axis)
        L_mm = float(get_port_spec(grasp_rec["port"]).pin_length_m) * 1000.0
        scale = np.r_[np.full(3, 1000.0), np.full(3, L_mm)]
        ex = Explorer(robot, H_star, axis)
        if not ex.remember_standoff():
            out["error"] = f"{grasp_rec['grasp']}: standoff not reachable"
            return out
        st_standoff = clone_state_dict(robot.env.unwrapped.get_state_dict())

        for ep_spec in ep_specs:
            rng = np.random.default_rng(int(ep_spec["seed"]) & 0xFFFFFFFF)
            eps = np.asarray(ep_spec["eps"], dtype=np.float64)
            u_cap_ep = float(ep_spec["u_cap"])
            true_gap_mm = min(11.5, max(float(ep_spec["gap_mm"]) + float(eps[0]), 0.8))
            lat_m = (-eps[1:3] / 1000.0).tolist()
            rot_d = (-np.degrees(eps[3:] / L_mm)).tolist()

            robot.env.unwrapped.set_state_dict(clone_state_dict(st_standoff))
            robot.base.agent.controller.reset()
            stage = ex.place({
                "gap_m": true_gap_mm / 1000.0,
                "lateral_m": lat_m,
                "rotvec_deg": rot_d,
            })
            if stage != "ok":
                robot.env.unwrapped.set_state_dict(clone_state_dict(st_standoff))
                robot.base.agent.controller.reset()
                far_T = offset_pose(H_star, ex.F, -(ex.L + 0.015), lat_m, rot_d)
                near_T = offset_pose(H_star, ex.F, -(ex.L + true_gap_mm / 1000.0), lat_m, rot_d)
                if robust_kinematic_move(
                    robot, far_T, max_lin=0.0015, settle_steps=40, tol_m=0.0015, tol_deg=0.8, fk_trim_iters=2, allow_rrt=False
                ) and robust_kinematic_move(
                    robot, near_T, max_lin=0.0012, settle_steps=50, tol_m=0.0010, tol_deg=0.6, fk_trim_iters=3, allow_rrt=False
                ):
                    stage = "ok"
            if stage != "ok":
                out["episodes"].append({"ok": False, "strict": False, "teacher_ep": False})
                continue

            # Episode-level DAgger mixing: student episodes stay 100% pure student rollouts (zero mid-episode
            # teacher perturbations inside recurrent history); teacher episodes execute pure teacher trajectories.
            use_teacher_ep = float(rng.random()) < float(beta)

            x = relative_state(robot.hand_pose(), H_star, R) * scale
            cmd = x.copy()
            hist_x = [x.copy()] * (HIST + 1)
            hist_xc = [cmd.copy()] * (HIST + 1)
            pi.reset(1)

            f18_seq = np.zeros((steps, 18), dtype=np.float32)
            u_tgt_seq = np.zeros((steps, 6), dtype=np.float32)
            ik_fails = 0

            for t in range(steps):
                f18_cur = np.concatenate([
                    hist_x[-1] + eps,
                    hist_xc[-1] - hist_x[-1],
                    hist_xc[-1] - hist_xc[-2],
                ]).astype(np.float32)
                f18_seq[t] = f18_cur

                v_cur = hist_x[-1] - hist_x[-2]
                a_teach = _privileged_teacher_action(x, cmd, v_cur, L_mm, u_cap_ep, act_scale_np)
                u_tgt_seq[t] = np.clip(a_teach / act_scale_np, -1.0, 1.0).astype(np.float32)

                if use_teacher_ep:
                    a_exec = a_teach
                else:
                    with torch.no_grad():
                        pre_t, _ = pi.step_blind(torch.from_numpy(f18_cur[None, :]))
                        a_exec = np.tanh(pre_t.numpy()[0].astype(np.float64)) * act_scale_np

                new_cmd = np.clip(cmd + a_exec, -eps - BOX, -eps + BOX)
                lead = new_cmd - x
                nl = float(np.linalg.norm(lead))
                if nl > u_cap_ep:
                    lead *= u_cap_ep / nl
                cmd_cand = x + lead
                sol = local_dls_ik(robot, pose_from_state(cmd_cand / scale, H_star, R), robot.qpos())
                if sol is None:
                    ik_fails += 1
                    sol = np.array(robot.qpos(), dtype=np.float32, copy=True)
                    cmd_exec = x.copy()
                else:
                    cmd_exec = cmd_cand
                robot._command(sol, 1)
                x = relative_state(robot.hand_pose(), H_star, R) * scale
                cmd = cmd_exec
                hist_x.append(x.copy())
                hist_xc.append(cmd_exec.copy())

            d = diagnosis(_truth_rel(robot))
            strict = (
                abs(float(d["depth_left_m"]) * 1000.0) < 1.25
                and float(d["lateral_m"]) * 1000.0 < 2.0
                and float(d["angle_deg"]) < 4.0
            )
            out["episodes"].append({
                "ok": True,
                "strict": bool(strict),
                "teacher_ep": bool(use_teacher_ep),
                "ik_fails": int(ik_fails),
            })
            # Keep all student episodes (DAgger recovery supervision) and only successful teacher demonstrations
            if (not use_teacher_ep) or strict:
                out["demos"].append({"f18": f18_seq, "u_tgt": u_tgt_seq})
    except Exception:
        _close_worker_env()
        out["error"] = f"{grasp_rec['grasp']}: {traceback.format_exc()}"
    return out


def _extract_offline_successful_trajs(
    states_path: Path,
    split_path: Path,
    act_scale_np: np.ndarray,
) -> list[dict]:
    """Extract ALL strictly causal successful (`diagnosis` post-step strict) `train` trajectories."""
    act_sc = np.asarray(act_scale_np, dtype=np.float32)
    if act_sc.shape != (6,) or (not np.all(np.isfinite(act_sc))) or np.any(act_sc <= 0.0):
        raise ValueError(f"act_scale_np must be finite positive (6,), got {act_sc}")

    split_gids = load_locked_split(split_path)
    req_keys = ("x", "xc", "traj", "t", "grasp", "port", "pin_mm", "depth_left_mm", "lateral_mm", "angle_deg")
    with np.load(states_path, allow_pickle=False) as raw_z:
        z = {k: raw_z[k] for k in req_keys}
    is_test = ~np.isin(z["grasp"], list(split_gids["train"]))
    assert_test_split_integrity(z, is_test, split_gids=split_gids)

    x_all = np.asarray(z["x"], dtype=np.float32)
    xc_all = np.asarray(z["xc"], dtype=np.float32)
    traj_all = np.asarray(z["traj"], dtype=np.int64)
    t_all = np.asarray(z["t"], dtype=np.int64)
    grasp_all = np.asarray(z["grasp"], dtype=np.int64)
    port_all = np.asarray(z["port"], dtype=np.int64)
    pin_all = np.asarray(z["pin_mm"], dtype=np.float32)
    dep_all = np.asarray(z["depth_left_mm"], dtype=np.float32)
    lat_all = np.asarray(z["lateral_mm"], dtype=np.float32)
    ang_all = np.asarray(z["angle_deg"], dtype=np.float32)

    trajs: list[dict] = []
    skipped_short = 0
    skipped_noncontig = 0
    skipped_badvals = 0

    for tid in np.unique(traj_all[~is_test]):
        idx = np.nonzero((traj_all == tid) & (~is_test))[0]
        if len(idx) < 8:
            skipped_short += 1
            continue
        order = np.argsort(t_all[idx])
        idx = idx[order]
        ts = t_all[idx]
        if int(ts[0]) != 0 or not np.array_equal(np.diff(ts), np.ones(len(ts) - 1, dtype=np.int64)):
            skipped_noncontig += 1
            continue

        x = x_all[idx]
        xc = xc_all[idx]
        p_vals = pin_all[idx]
        if (
            not np.all(np.isfinite(x))
            or not np.all(np.isfinite(xc))
            or not np.all(np.isfinite(p_vals))
            or float(p_vals.min()) <= 0.0
            or np.any(port_all[idx] != port_all[idx[0]])
            or np.any(grasp_all[idx] != grasp_all[idx[0]])
        ):
            skipped_badvals += 1
            continue

        # Exact post-step terminal diagnosis check matching `eval_live_cam.py` & `_dagger_rollout_worker`
        dep_end = float(dep_all[idx[-1]])
        lat_end = float(lat_all[idx[-1]])
        ang_end = float(ang_all[idx[-1]])
        if not (abs(dep_end) < 1.25 and lat_end < 2.0 and ang_end < 4.0):
            continue

        T = len(x)
        # Strictly causal previous commands matching live `eval_live_cam.py`:
        # t=0: cmd_prev = x[0], cmd_prev2 = x[0] -> a_gt[0] = xc[0] - x[0]
        # t>=1: cmd_prev = xc[t-1], cmd_prev2 = x[0] if t==1 else xc[t-2] -> a_gt[t] = xc[t] - xc[t-1]
        cmd_prev = np.empty_like(xc)
        cmd_prev[0] = x[0]
        cmd_prev[1:] = xc[:-1]
        cmd_prev2 = np.empty_like(xc)
        cmd_prev2[0] = x[0]
        if T > 1:
            cmd_prev2[1] = x[0]
        if T > 2:
            cmd_prev2[2:] = xc[:-2]

        u_tgt = np.clip((xc - cmd_prev) / act_sc[None, :], -1.0, 1.0).astype(np.float32)
        trajs.append({
            "x": x,
            "cmd_prev": cmd_prev,
            "cmd_prev2": cmd_prev2,
            "u_tgt": u_tgt,
            "port_id": int(port_all[idx[0]]),
            "T": T,
        })

    if skipped_short or skipped_noncontig or skipped_badvals:
        print(
            f"[bc_offline] Trajectory filter stats: kept={len(trajs)} "
            f"skipped_short={skipped_short} skipped_noncontig={skipped_noncontig} skipped_badvals={skipped_badvals}",
            flush=True,
        )
    if not trajs:
        raise RuntimeError(
            f"No valid successful train trajectories found in {states_path} "
            f"(skipped_short={skipped_short}, skipped_noncontig={skipped_noncontig}, skipped_badvals={skipped_badvals})"
        )
    return trajs


def _sample_bc_anchored_eps(tr: dict, cam_bank: CameraErrorBank, rng: np.random.Generator) -> np.ndarray:
    """Anchor lateral/rotational `eps[1:6]` to `-x[0, 1:6]` + live hover jitter (ZERO `H*` shortcut leakage!).

    Matches live `eval_live_cam.py` (`xg[0, 1:6] ~ 0`, std 0.04 mm / 0.005 mm) while preserving axial
    standoff variation via `cam_bank` `eps[0]`.
    """
    eps = np.zeros(6, dtype=np.float32)
    eps[0] = float(cam_bank.sample_np(tr["port_id"], rng)[0])
    eps[1:3] = -tr["x"][0, 1:3] + rng.normal(0.0, 0.04, size=2).astype(np.float32)
    eps[3:6] = -tr["x"][0, 3:6] + rng.normal(0.0, 0.005, size=3).astype(np.float32)
    return eps


def _train_bc_offline(
    args: argparse.Namespace,
    policy: BlindGRUPolicy,
    cam_bank: CameraErrorBank,
    split_path: Path,
    states_path: Path,
    out_dir: Path,
    device: torch.device,
) -> None:
    """Train `BlindGRUPolicy` via Full-Episode Causal BPTT Behavior Cloning from `t = 0`."""
    act_scale_np = policy.act_scale.detach().cpu().numpy().astype(np.float32)
    trajs = _extract_offline_successful_trajs(states_path, split_path, act_scale_np)
    H_full = max(int(tr["T"]) for tr in trajs)
    print(f"[bc_offline] Extracted {len(trajs)} strictly causal successful train trajs (max_T={H_full})", flush=True)

    # Fit normalization stats strictly on hover-anchored full-episode blind observations (zero leakage)
    rng = np.random.default_rng((int(args.seed) * 1009 + 77) & 0xFFFFFFFF)
    stat_chunks = []
    for _ in range(4):
        for tr in trajs:
            eps = _sample_bc_anchored_eps(tr, cam_bank, rng)
            f18 = np.concatenate([
                tr["x"] + eps[None, :],
                tr["cmd_prev"] - tr["x"],
                tr["cmd_prev"] - tr["cmd_prev2"],
            ], axis=-1)
            f18_t = torch.from_numpy(f18[:, None, :]).to(device)
            cov_t = compute_blind_coverage_seq(f18_t)
            stat_chunks.append(torch.cat([f18_t, cov_t], dim=-1).reshape(-1, GRU_IN_DIM))
    policy.set_stats(torch.cat(stat_chunks, dim=0))

    opt = torch.optim.AdamW(policy.parameters(), lr=float(args.lr), weight_decay=1e-4)
    total_steps = int(args.rounds) * int(args.bc_steps_per_round)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=float(args.lr) * 0.05)

    metrics_path = out_dir / "metrics.jsonl"
    metrics_path.unlink(missing_ok=True)
    B = int(args.batch_size)
    t_all = time.time()

    for r_idx in range(int(args.rounds)):
        t_rd = time.time()
        policy.train()
        losses = []
        for _step in range(int(args.bc_steps_per_round)):
            sel = [trajs[int(rng.integers(0, len(trajs)))] for _ in range(B)]
            H_b = max(int(tr["T"]) for tr in sel)
            f18_b = np.zeros((H_b, B, 18), dtype=np.float32)
            u_b = np.zeros((H_b, B, 6), dtype=np.float32)
            mask_b = np.zeros((H_b, B), dtype=np.float32)
            for b_i, tr in enumerate(sel):
                T = int(tr["T"])
                eps = _sample_bc_anchored_eps(tr, cam_bank, rng)
                f18_b[:T, b_i] = np.concatenate([
                    tr["x"] + eps[None, :],
                    tr["cmd_prev"] - tr["x"],
                    tr["cmd_prev"] - tr["cmd_prev2"],
                ], axis=-1)
                u_b[:T, b_i] = tr["u_tgt"]
                mask_b[:T, b_i] = 1.0

            f18_t = torch.from_numpy(f18_b).to(device)
            u_t = torch.from_numpy(u_b).to(device)
            m_t = torch.from_numpy(mask_b).to(device)
            cov_t = compute_blind_coverage_seq(f18_t)
            x23_t = torch.cat([f18_t, cov_t], dim=-1)

            pre = policy.forward_seq(x23_t)
            mu = torch.tanh(pre)
            per_elem = F.smooth_l1_loss(mu, u_t, beta=0.1, reduction="none").mean(dim=-1)
            denom = m_t.sum().clamp(min=1.0)
            loss_bc = (per_elem * m_t).sum() / denom
            loss_reg = 1e-3 * ((pre ** 2).mean(dim=-1) * m_t).sum() / denom
            loss = loss_bc + loss_reg

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(float(loss_bc.detach().item()))

        policy.eval()
        mean_loss = round(float(np.mean(losses)), 5)
        _atomic_torch_save(
            {
                "policy": {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()},
                "policy_type": "gru",
                "gru_hidden": int(args.gru_hidden),
                "mode": "bc_offline",
                "seed": int(args.seed),
                "round": r_idx,
                "bc_loss": mean_loss,
            },
            out_dir / f"ckpt_r{r_idx}.pt",
        )
        _append_jsonl(
            {
                "stage": "round",
                "round": r_idx,
                "mode": "bc_offline",
                "seed": int(args.seed),
                "bc_loss": mean_loss,
                "elapsed_round_s": round(time.time() - t_rd, 2),
                "elapsed_total_s": round(time.time() - t_all, 2),
            },
            metrics_path,
        )
        print(f"[R{r_idx:02d}/{args.rounds - 1:02d}] mode=bc_offline s={args.seed} bc_loss={mean_loss:.5f} ({time.time() - t_rd:.1f}s)", flush=True)


def _train_dagger_online(
    args: argparse.Namespace,
    policy: BlindGRUPolicy,
    cam_bank: CameraErrorBank,
    train_list: list[dict],
    out_dir: Path,
    device: torch.device,
) -> None:
    """Train `BlindGRUPolicy` via Episode-Level Online Privileged-Teacher DAgger strictly on `train` 32 grasps."""
    train_gids = frozenset(r["gid"] for r in train_list)

    # Fixed physical-unit observation normalization matching `modelfree_gru` (zero Round-0 free-space mismatch!)
    with torch.no_grad():
        policy.mu.copy_(torch.tensor(MF_OBS_MU, dtype=torch.float32, device=device))
        policy.sd.copy_(torch.tensor(MF_OBS_SD, dtype=torch.float32, device=device))

    opt = torch.optim.AdamW(policy.parameters(), lr=float(args.lr), weight_decay=1e-4)

    metrics_path = out_dir / "metrics.jsonl"
    metrics_path.unlink(missing_ok=True)
    demo_buf_f18: list[np.ndarray] = []
    demo_buf_u: list[np.ndarray] = []
    max_buf = 3000

    n_workers = min(int(args.workers), len(train_list), int(args.online_eps_per_round))
    pool = mp.get_context("spawn").Pool(n_workers)
    t_all = time.time()
    completed_ok = False
    try:
        for r_idx in range(int(args.rounds)):
            t_rd = time.time()
            beta = 1.0 if r_idx == 0 else float(args.beta_decay) ** r_idx
            # Gentle per-round cosine LR schedule (1.0 -> 0.35 of base LR) so late rounds keep learning on new student data
            frac = float(r_idx) / float(max(int(args.rounds) - 1, 1))
            lr_r = float(args.lr) * (0.35 + 0.65 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            for pg in opt.param_groups:
                pg["lr"] = lr_r
            rng = np.random.default_rng((int(args.seed) * 10007 + r_idx * 7919 + 41) & 0xFFFFFFFF)

            n_g = len(train_list)
            base_n = int(args.online_eps_per_round) // n_g
            rem = int(args.online_eps_per_round) - base_n * n_g
            counts = {r["gid"]: base_n for r in train_list}
            if rem > 0:
                chosen = rng.choice(n_g, size=rem, replace=False)
                for idx_i in chosen:
                    counts[train_list[int(idx_i)]["gid"]] += 1

            policy_sd_cpu = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
            jobs = []
            ep_global = 0
            for r in train_list:
                n_ep = counts[r["gid"]]
                if n_ep <= 0:
                    continue
                ep_specs = []
                for _k in range(n_ep):
                    eps = cam_bank.sample_np(r["port_id"], rng, quad_id=(r_idx + ep_global) % 4)
                    ep_specs.append({
                        "seed": int(rng.integers(0, 1 << 30)),
                        "eps": eps.tolist(),
                        "u_cap": float(rng.uniform(U_CAP_MIN, U_CAP_MAX)),
                        "gap_mm": float(rng.uniform(2.0, 5.0)),
                    })
                    ep_global += 1
                jobs.append((
                    r,
                    ep_specs,
                    policy_sd_cpu,
                    int(args.gru_hidden),
                    beta,
                    int(args.horizon),
                    train_gids,
                ))

            raw_results = list(pool.imap_unordered(_dagger_rollout_worker, jobs))
            # Sort by gid so buffer ordering & minibatch RNG are 100% deterministic across worker timings
            raw_results.sort(key=lambda d: int(d["gid"]))

            attempted = ep_global
            ok_cnt = 0
            strict_cnt = 0
            stu_ok = 0
            stu_strict = 0
            tch_ok = 0
            tch_strict = 0
            ik_fails_sum = 0
            errors: list[str] = []
            for res in raw_results:
                if "error" in res:
                    errors.append(str(res["error"]))
                    continue
                for ep_r in res["episodes"]:
                    if ep_r["ok"]:
                        ok_cnt += 1
                        ik_fails_sum += int(ep_r.get("ik_fails", 0))
                        if ep_r["strict"]:
                            strict_cnt += 1
                        if ep_r["teacher_ep"]:
                            tch_ok += 1
                            if ep_r["strict"]:
                                tch_strict += 1
                        else:
                            stu_ok += 1
                            if ep_r["strict"]:
                                stu_strict += 1
                for dm in res["demos"]:
                    demo_buf_f18.append(dm["f18"])
                    demo_buf_u.append(dm["u_tgt"])

            if errors:
                print(f"[WARN R{r_idx:02d} dagger] worker_errors={len(errors)} sample={errors[0][:300]}", flush=True)
            min_ok_req = max(1, (attempted + 1) // 2)
            if ok_cnt < min_ok_req or len(demo_buf_f18) < 2:
                raise RuntimeError(
                    f"DAgger round {r_idx} degraded: ok={ok_cnt}/{attempted} (<{min_ok_req}), buf={len(demo_buf_f18)}, "
                    f"errors={len(errors)}, sample={errors[:2]}"
                )
            if len(demo_buf_f18) > max_buf:
                demo_buf_f18 = demo_buf_f18[-max_buf:]
                demo_buf_u = demo_buf_u[-max_buf:]

            policy.train()
            losses = []
            B = min(int(args.batch_size), len(demo_buf_f18))
            # Cap gradient steps relative to current buffer (~12 epochs max on early rounds) to avoid Round-0 memorization
            steps_r = min(
                int(args.dagger_steps_per_round),
                max(20, int(round(12.0 * float(len(demo_buf_f18)) / float(max(B, 1))))),
            )
            for _step in range(steps_r):
                sel = rng.integers(0, len(demo_buf_f18), size=B)
                f18_t = torch.from_numpy(np.stack([demo_buf_f18[i] for i in sel], axis=1)).to(device)
                u_t = torch.from_numpy(np.stack([demo_buf_u[i] for i in sel], axis=1)).to(device)
                cov_t = compute_blind_coverage_seq(f18_t)
                x23_t = torch.cat([f18_t, cov_t], dim=-1)

                pre = policy.forward_seq(x23_t)
                mu = torch.tanh(pre)
                loss_bc = F.smooth_l1_loss(mu, u_t, beta=0.1)
                loss_reg = 1e-3 * (pre ** 2).mean()
                loss = loss_bc + loss_reg

                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt.step()
                losses.append(float(loss_bc.detach().item()))

            policy.eval()
            mean_loss = round(float(np.mean(losses)), 5)
            roll_rate = round(float(strict_cnt) / float(ok_cnt), 4)
            stu_rate = round(float(stu_strict) / float(stu_ok), 4) if stu_ok > 0 else None
            tch_rate = round(float(tch_strict) / float(tch_ok), 4) if tch_ok > 0 else None
            ik_mean = round(float(ik_fails_sum) / float(ok_cnt), 3)
            _atomic_torch_save(
                {
                    "policy": {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()},
                    "policy_type": "gru",
                    "gru_hidden": int(args.gru_hidden),
                    "mode": "dagger_online",
                    "seed": int(args.seed),
                    "round": r_idx,
                    "beta": round(beta, 4),
                    "dagger_loss": mean_loss,
                    "train_rollout_strict": roll_rate,
                    "train_student_strict": stu_rate,
                    "train_teacher_strict": tch_rate,
                },
                out_dir / f"ckpt_r{r_idx}.pt",
            )
            _append_jsonl(
                {
                    "stage": "round",
                    "round": r_idx,
                    "mode": "dagger_online",
                    "seed": int(args.seed),
                    "beta": round(beta, 4),
                    "lr": round(lr_r, 6),
                    "grad_steps": steps_r,
                    "attempted": attempted,
                    "ok": ok_cnt,
                    "strict_rate": roll_rate,
                    "teacher_ok": tch_ok,
                    "teacher_strict_rate": tch_rate,
                    "student_ok": stu_ok,
                    "student_strict_rate": stu_rate,
                    "ik_fails_mean": ik_mean,
                    "n_errors": len(errors),
                    "errors": errors[:5],
                    "buffer_trajs": len(demo_buf_f18),
                    "dagger_loss": mean_loss,
                    "elapsed_round_s": round(time.time() - t_rd, 1),
                    "elapsed_total_s": round(time.time() - t_all, 1),
                },
                metrics_path,
            )
            print(
                f"[R{r_idx:02d}/{args.rounds - 1:02d}] mode=dagger_online s={args.seed} beta={beta:.3f} "
                f"roll_st={roll_rate:.4f} tch_st={tch_rate} stu_st={stu_rate} ok={ok_cnt}/{attempted} "
                f"ikf={ik_mean:.2f} err={len(errors)} buf={len(demo_buf_f18)} steps={steps_r} loss={mean_loss:.5f} ({time.time() - t_rd:.1f}s)",
                flush=True,
            )
        completed_ok = True
    finally:
        if completed_ok:
            pool.close()
        else:
            pool.terminate()
        pool.join()


def main() -> None:
    ap = argparse.ArgumentParser(description="Clean Imitation Learning Baselines (Offline BC & Online DAgger)")
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--states", default="data/merged_train_states.npz")
    ap.add_argument("--cam-bank", default="data/cam_eps_bank.npz")
    ap.add_argument("--split", default="data/split.json")
    ap.add_argument("--grasps-dir", default="data/wm_v1_src")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=18)
    ap.add_argument("--horizon", type=int, default=160)
    ap.add_argument("--gru-hidden", type=int, default=192)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bc-steps-per-round", type=int, default=200)
    ap.add_argument("--dagger-steps-per-round", type=int, default=200)
    ap.add_argument("--online-eps-per-round", type=int, default=96)
    ap.add_argument("--beta-decay", type=float, default=0.75)
    ap.add_argument("--emp-cam-prob", type=float, default=0.50)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    if args.rounds < 1 or args.horizon < 16 or args.batch_size < 2 or args.workers < 1:
        raise ValueError("Invalid rounds/horizon/batch-size/workers")
    if not (math.isfinite(float(args.lr)) and float(args.lr) > 0.0):
        raise ValueError(f"lr must be finite > 0, got {args.lr}")
    if args.bc_steps_per_round < 1 or args.dagger_steps_per_round < 1 or args.online_eps_per_round < 2:
        raise ValueError("bc-steps-per-round >= 1, dagger-steps-per-round >= 1, online-eps-per-round >= 2 required")
    if not (0.0 <= float(args.emp_cam_prob) <= 1.0):
        raise ValueError(f"emp-cam-prob must be in [0, 1], got {args.emp_cam_prob}")
    if not (0.0 <= float(args.beta_decay) <= 1.0):
        raise ValueError(f"beta-decay must be in [0, 1], got {args.beta_decay}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))
    np.random.seed(int(args.seed) & 0xFFFFFFFF)

    out_dir = _resolve(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    split_path = _resolve(args.split)
    states_path = _resolve(args.states)
    cam_bank_path = _resolve(args.cam_bank)
    grasps_dir = _resolve(args.grasps_dir)

    cam_bank = CameraErrorBank(
        cam_bank_path,
        device="cpu",
        empirical_prob=float(args.emp_cam_prob),
        uniform_scale_mm=UNIFORM_EPS_SCALE_MM,
        verify_split=True,
        split_path=split_path,
    )
    policy = BlindGRUPolicy(hidden_dim=int(args.gru_hidden)).to(device)
    _atomic_write_json(vars(args), out_dir / "config.json")

    if args.mode == "bc_offline":
        _train_bc_offline(args, policy, cam_bank, split_path, states_path, out_dir, device)
    else:
        train_list = _load_train_grasps(split_path, grasps_dir)
        _train_dagger_online(args, policy, cam_bank, train_list, out_dir, device)


if __name__ == "__main__":
    main()
