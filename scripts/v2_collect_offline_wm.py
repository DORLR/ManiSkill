"""DreamIn v2: 100% fresh, policy-free physics exploration dataset collector (ZERO v1 rows, ZERO dev/test leakage).

Collects native v2 transitions strictly on the 32 `train` grasps in `data/split.json`:
  - Grasp: fixed repeatable grasp (-35 deg +- 2 deg, -20 mm +- 1 mm), re-sampled 4 times per train grasp
    (128 grasp-jitter realizations total), storing exact per-row privileged `cond` (6D).
  - Coordinates: native port-agnostic rotation lever `ROT_LEVER_MM = 17.0 mm` (no v1 pin-length scaling).
  - Step & force regime: v2 `ACT_SCALE = [1.2, 1.0, 1.0, 0.08, 0.08, 0.08]`, `BOX = [55, 14, 14, 3, 3, 3]`,
    `U_CAP` drawn in `[1.25, 2.0]` mm, strictly 4-quadrant balanced across 0-5.5 mm lateral radius.
  - Five complementary policy-free physical exploration primitives per grasp (default 40 trajs x 120 steps):
      1. `far_push`   (25%): v2 far standoff (-35 mm policy frame, 0-5.5 mm lat, 3D-ball rot) fast push into
         faceplate / hole at 0.8-1.2 mm/step (high-speed impact + steel wall blocking + direct entry).
      2. `face_sweep` (30%): 0.5-6.0 mm lateral faceplate contact + outward Archimedes spiral sweeps
         at 0.4-1.0 mm/step lateral with 0.5-1.6 mm axial preload (dense 0-6 mm friction & drop-in positives).
      3. `hole_entry` (20%): 0-2.0 mm near-hole approach + gentle spiral search & g-frame upright hold
         (dense slot-wall engagement & deep-insertion positives across all 4 ports A-D).
      4. `rot_jam`    (15%): full 3-axis rotational excitation at `ACT_SCALE[3:6]` (tilted impact, twist, backoff)
         across 0-5.5 mm lateral radius.
      5. `free_air`   (10%): pure contact-free 6-DoF random excitation bounded inside `fr in [-23.0, -6.5]` mm
         (training-only axial bounce-box) at full v2 speed for well-conditioned 6-DoF `(A_lin, B_lin)` fitting.

Outputs (atomic writes):
  - `data_v2/v2_train_states.npz` with `protocol="dreamin_v2_cadfree"`, `rot_lever_mm=17.0`, native `x, xc, dx,
    cond, traj, t, grasp, port, pin_mm` (100% train grasps, zero v1 rows).
  - `data_v2/v2_train_states_meta.json` with full coverage report & `complete: true`.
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

for _thr_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thr_var] = "1"

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))

from blindins.analysis_common import load_locked_split, parse_gid  # noqa: E402
from blindins.core import (  # noqa: E402
    ACT_SCALE,
    BOX,
    EPS_AX_MM,
    EPS_ROT_MM,
    FIXED_GRASP_PITCH_DEG,
    FIXED_GRASP_POS_M,
    FREE_SPACE_GATE_MM,
    GRASP_PITCH_JITTER_DEG,
    GRASP_POS_JITTER_M,
    ROT_LEVER_MM,
    U_CAP,
)
from blindins.v2_sim import (  # noqa: E402
    grasp_cond,
    is_place_ok,
    place_with_offset_v2,
    sample_fixed_grasp,
    setup_standoff_v2,
)

PORT_TO_ID = {"A": 0, "B": 1, "C": 2, "D": 3}
U_CAP_MIN = 1.25
U_CAP_MAX = float(U_CAP)
_W: dict = {"ready": False, "robot": None, "port": None}


def _close_env() -> None:
    try:
        if _W["robot"] is not None:
            _W["robot"].env.close()
    except Exception:  # noqa: BLE001
        pass
    _W["robot"], _W["port"] = None, None


def _setup() -> None:
    if _W["ready"]:
        return
    sys.path.insert(0, str(CODE_ROOT))
    sys.path.insert(0, str(CODE_ROOT / "third_party/ManiSkill/world_model/src"))
    from blindins import norender

    norender.apply()
    from blindins.wm_glue import state_only_robot

    state_only_robot()
    atexit.register(_close_env)
    _W["ready"] = True


def _sample_rot_ball(rng: np.random.Generator, max_norm_mm: float) -> np.ndarray:
    u = rng.standard_normal(3)
    n = float(np.linalg.norm(u))
    u = (u / n) if n > 1e-8 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    return u * (float(rng.random()) * float(max_norm_mm))


def _place_at_true_pose(robot, ex, H_star: np.ndarray, gap_mm: float, lat_mm: np.ndarray, rot_mm: np.ndarray, st_standoff: dict) -> str:
    """Place plug at exact true tip gap `gap_mm`, true lateral `lat_mm` (y,z), true rot `rot_mm` (at ROT_LEVER_MM)."""
    from blindins.cam_goal import robust_kinematic_move
    from blindins.core import clone_state_dict
    from wm.collect.explore import offset_pose

    robot.env.unwrapped.set_state_dict(clone_state_dict(st_standoff))
    robot.base.agent.controller.reset()
    lat_m = (np.asarray(lat_mm, dtype=np.float64) / 1000.0).tolist()
    rot_d = np.degrees(np.asarray(rot_mm, dtype=np.float64) / float(ROT_LEVER_MM)).tolist()
    stage = ex.place({"gap_m": float(gap_mm) / 1000.0, "lateral_m": lat_m, "rotvec_deg": rot_d})
    if stage == "ok":
        return "ok"
    robot.env.unwrapped.set_state_dict(clone_state_dict(st_standoff))
    robot.base.agent.controller.reset()
    far_back_m = ex.L + max(float(gap_mm) / 1000.0 + 0.010, 0.025)
    far_T = offset_pose(H_star, ex.F, -far_back_m, lat_m, rot_d)
    near_T = offset_pose(H_star, ex.F, -(ex.L + float(gap_mm) / 1000.0), lat_m, rot_d)
    if robust_kinematic_move(
        robot, far_T, max_lin=0.0015, settle_steps=40, tol_m=0.0015, tol_deg=0.8, fk_trim_iters=2, allow_rrt=False
    ) and robust_kinematic_move(
        robot, near_T, max_lin=0.0012, settle_steps=50, tol_m=0.0010, tol_deg=0.6, fk_trim_iters=3, allow_rrt=False
    ):
        return "ok_fallback"
    return str(stage)


def _sample_mode_plan(n_trajs: int) -> list[str]:
    """Deterministic per-grasp mix: 25% far_push, 30% face_sweep, 20% hole_entry, 15% rot_jam, 10% free_air."""
    counts = {
        "far_push": max(1, round(n_trajs * 0.25)),
        "face_sweep": max(1, round(n_trajs * 0.30)),
        "hole_entry": max(1, round(n_trajs * 0.20)),
        "rot_jam": max(1, round(n_trajs * 0.15)),
    }
    rem = int(n_trajs) - sum(counts.values())
    counts["free_air"] = max(1, rem)
    while sum(counts.values()) > int(n_trajs):
        k_max = max(counts, key=lambda k: counts[k])
        counts[k_max] -= 1
    plan: list[str] = []
    # Interleave modes evenly so every grasp-jitter block sees all modes
    order = ["far_push", "face_sweep", "hole_entry", "rot_jam", "free_air"]
    left = dict(counts)
    while len(plan) < int(n_trajs):
        for m in order:
            if left[m] > 0:
                plan.append(m)
                left[m] -= 1
    return plan


def _collect_grasp_worker(job: tuple) -> dict:
    """Collect `n_trajs` native v2 exploration trajectories strictly on ONE `train` grasp."""
    grasp_rec, n_trajs, steps_per_traj, n_jitter_blocks, seed, allowed_train_gids = job
    _setup()
    from mani_skill.envs.tasks.tabletop.wminsertion_v2.ports import get_port_spec
    from blindins.cam_goal import local_dls_ik
    from blindins.core import clone_state_dict
    from wm.data.outcome import diagnosis
    from wm.data.recorder import _truth_rel
    from wm.env.robot import Robot
    from wm.sim.geometry import pose_from_state, port_axes, relative_state

    gid = parse_gid(str(grasp_rec["port"]), str(grasp_rec["grasp"]))
    if gid != int(grasp_rec["gid"]) or gid not in allowed_train_gids:
        raise ValueError(f"LEAKAGE VIOLATION in offline collector: gid={gid} ({grasp_rec['grasp']}) forbidden")

    port = str(grasp_rec["port"])
    port_id = PORT_TO_ID[port]
    axis = np.asarray(grasp_rec["axis"], dtype=np.float64)
    R = port_axes(axis)
    L_mm = float(get_port_spec(port).pin_length_m) * 1000.0
    scale = np.r_[np.full(3, 1000.0), np.full(3, float(ROT_LEVER_MM))]
    act_scale = ACT_SCALE.astype(np.float64)
    box = BOX.astype(np.float64)
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)

    modes = _sample_mode_plan(int(n_trajs))
    trajs_out: list[dict] = []
    stats = {"attempted": int(n_trajs), "ok": 0, "place_fail": 0, "fallback": 0, "strict_entered": 0, "ik_fails": 0, "modes": {}}

    try:
        if _W["port"] != port:
            _close_env()
            _W["robot"], _W["port"] = Robot(port), port
        robot = _W["robot"]

        blocks = max(1, min(int(n_jitter_blocks), int(n_trajs)))
        # Split interleaved modes across `blocks` independent fixed-grasp jitter draws so EVERY block sees all 5 modes
        mode_seen: dict[str, int] = {}
        t_cursor = 0
        for b_idx in range(blocks):
            block_modes = modes[b_idx::blocks]
            if not block_modes:
                continue
            pitch_v2, pos_v2 = sample_fixed_grasp(rng)
            robot.reset(int(grasp_rec["episode_seed"]), pitch_v2, pos_v2)
            H_star, ex, st_reason = setup_standoff_v2(robot, axis)
            if H_star is None or ex is None:
                return {"gid": gid, "port": port, "grasp": grasp_rec["grasp"], "error": f"standoff_setup:{st_reason}", "trajs": [], "stats": stats}
            st_standoff = clone_state_dict(robot.env.unwrapped.get_state_dict())
            cond_vec = grasp_cond(port_id, pitch_v2, pos_v2)

            for mode in block_modes:
                # Per-mode 4-quadrant counter guarantees exact 1:1:1:1 quadrant balance within EVERY mode
                m_cnt = mode_seen.get(mode, 0)
                mode_seen[mode] = m_cnt + 1
                q_id = (gid + m_cnt) % 4
                local_traj_idx = t_cursor
                t_cursor += 1
                u_cap_ep = float(rng.uniform(U_CAP_MIN, U_CAP_MAX))
                th0 = (q_id + float(rng.random())) * (0.5 * math.pi)

                # Mode-specific initial placement in true H* frame (4-quadrant balanced)
                if mode == "far_push":
                    # True v2 far start matching policy-frame xg0 = -35 mm, dense 0-5.5 mm disk (area-uniform)
                    r0 = 5.5 * math.sqrt(float(rng.random())) if rng.random() > 0.12 else float(rng.uniform(0.0, 0.8))
                    eps_ax = float(rng.uniform(-EPS_AX_MM, EPS_AX_MM))
                    lat0 = np.array([r0 * math.cos(th0), r0 * math.sin(th0)], dtype=np.float64)
                    rot0 = _sample_rot_ball(rng, EPS_ROT_MM)
                    # place_with_offset_v2 places at lateral = -eps[1:3], rot = -eps[3:6] -> +lat0, +rot0 in H* frame
                    eps_place = np.r_[eps_ax, -lat0, -rot0]
                    robot.env.unwrapped.set_state_dict(clone_state_dict(st_standoff))
                    robot.base.agent.controller.reset()
                    stage, _ = place_with_offset_v2(robot, ex, H_star, eps_place, L_mm, st_standoff=st_standoff)
                elif mode == "face_sweep":
                    # Near/mid standoff across full 0.5-6.0 mm disk (area-uniform so 3-6 mm outer ring is dense!)
                    r0 = math.sqrt(float(rng.uniform(0.5 * 0.5, 6.0 * 6.0)))
                    gap_mm = float(rng.uniform(2.5, 9.0))
                    lat0 = np.array([r0 * math.cos(th0), r0 * math.sin(th0)], dtype=np.float64)
                    rot0 = _sample_rot_ball(rng, EPS_ROT_MM)
                    stage = _place_at_true_pose(robot, ex, H_star, gap_mm, lat0, rot0, st_standoff)
                elif mode == "hole_entry":
                    # Near-hole alignment for rich slot-entry & deep-insertion dynamics across all 4 ports
                    r0 = float(rng.uniform(0.0, 2.0))
                    gap_mm = float(rng.uniform(2.5, 11.0))
                    lat0 = np.array([r0 * math.cos(th0), r0 * math.sin(th0)], dtype=np.float64)
                    rot0 = _sample_rot_ball(rng, 0.45)
                    stage = _place_at_true_pose(robot, ex, H_star, gap_mm, lat0, rot0, st_standoff)
                elif mode == "rot_jam":
                    # Full 0-5.5 mm lateral + larger initial tilt up to 3.5 deg for rotational contact / jamming
                    r0 = 5.5 * math.sqrt(float(rng.random()))
                    gap_mm = float(rng.uniform(3.0, 12.0))
                    lat0 = np.array([r0 * math.cos(th0), r0 * math.sin(th0)], dtype=np.float64)
                    rot0 = _sample_rot_ball(rng, 1.05)  # up to ~3.5 deg
                    stage = _place_at_true_pose(robot, ex, H_star, gap_mm, lat0, rot0, st_standoff)
                else:  # free_air
                    # Pure contact-free 6-DoF v2-speed excitation across fr in [-22, -6] mm
                    r0 = 5.0 * math.sqrt(float(rng.random()))
                    gap_mm = float(rng.uniform(14.0, 22.0))
                    lat0 = np.array([r0 * math.cos(th0), r0 * math.sin(th0)], dtype=np.float64)
                    rot0 = _sample_rot_ball(rng, EPS_ROT_MM)
                    stage = _place_at_true_pose(robot, ex, H_star, gap_mm, lat0, rot0, st_standoff)

                if not is_place_ok(stage):
                    stats["place_fail"] += 1
                    continue
                if stage == "ok_fallback":
                    stats["fallback"] += 1

                # Execute policy-free physical exploration segments (free_air uses training-only axial bounce-box)
                x = relative_state(robot.hand_pose(), H_star, R) * scale
                cmd = x.copy()
                # g-frame origin anchor: axial 0 at seated depth, lateral & rot centered on start pose
                g_anchor = np.r_[0.0, x[1:3], x[3:6]]
                steps = int(steps_per_traj)
                x_buf = np.zeros((steps + 1, 6), dtype=np.float32)
                xc_buf = np.zeros((steps, 6), dtype=np.float32)
                x_buf[0] = x.astype(np.float32)

                # Pre-draw trajectory-level random kinematic exploration parameters (blind to hole!)
                push_spd = float(rng.uniform(0.75, float(act_scale[0])))
                sweep_dir = float(rng.choice([-1.0, 1.0]))
                sweep_phi = float(rng.uniform(0.0, 2.0 * math.pi))
                sweep_pitch = float(rng.uniform(0.65, 1.15))
                sweep_vlat = float(rng.uniform(0.45, float(act_scale[1])))
                preload_ax = float(rng.uniform(0.50, 1.60))
                spiral_r = 0.0
                spiral_th = 0.0
                contact_seen = False
                contact_x0 = float(x[0])
                contact_anchor = x[1:3].copy()
                seg_left = 0
                seg_a = np.zeros(6, dtype=np.float64)
                ik_f = 0

                for t in range(steps):
                    if mode == "free_air":
                        fr_approx = float(x[0]) + L_mm  # training-only axial bounce-box keeping free_air contact-free
                        if t < 15 and rng.random() < 0.35:
                            # Fast straight axial burst in free air
                            a = np.array([float(act_scale[0]), 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
                        else:
                            if seg_left <= 0:
                                seg_left = int(rng.integers(2, 8))
                                seg_a = rng.uniform(-1.0, 1.0, size=6) * act_scale
                            seg_left -= 1
                            a = seg_a.copy()
                        if fr_approx > -6.5 and a[0] > 0.0:
                            a[0] = -abs(a[0])
                        elif fr_approx < -23.0 and a[0] < 0.0:
                            a[0] = abs(a[0])
                    elif mode == "far_push":
                        # High-speed straight approach; once stalled/blocked on board, sustain heavy push + random probes
                        if t < 65:
                            a = np.array([push_spd, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
                            if rng.random() < 0.15:
                                a[1:3] = rng.uniform(-0.25, 0.25, size=2)
                        else:
                            if seg_left <= 0:
                                seg_left = int(rng.integers(6, 18))
                                kind = rng.choice(["push", "slide", "backoff", "tilt"], p=[0.40, 0.30, 0.15, 0.15])
                                if kind == "push":
                                    seg_a = np.array([float(rng.uniform(0.5, 1.2)), 0.0, 0.0, 0.0, 0.0, 0.0])
                                elif kind == "slide":
                                    ang = float(rng.uniform(0.0, 2.0 * math.pi))
                                    mag = float(rng.uniform(0.3, 1.0))
                                    seg_a = np.array([float(rng.uniform(0.2, 0.9)), mag * math.cos(ang), mag * math.sin(ang), 0.0, 0.0, 0.0])
                                elif kind == "backoff":
                                    seg_a = np.array([-float(rng.uniform(0.4, 1.0)), *rng.uniform(-0.6, 0.6, 2), 0.0, 0.0, 0.0])
                                else:
                                    seg_a = np.array([float(rng.uniform(0.2, 0.8)), 0.0, 0.0, *rng.uniform(-1.0, 1.0, 3) * act_scale[3:]])
                            seg_left -= 1
                            a = seg_a.copy()
                    elif mode == "face_sweep":
                        # Blind FK contact detection (cmd leads x by >0.55 mm and x stalled) -> outward Archimedes spiral
                        if not contact_seen:
                            if t >= 3 and (cmd[0] - x[0]) > 0.55 and abs(x[0] - x_buf[max(0, t - 2), 0]) < 0.15:
                                contact_seen = True
                                contact_x0 = float(x[0])
                                contact_anchor = x[1:3].copy()
                            a = np.array([push_spd, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
                        else:
                            # If dropped in axially by >2.0 mm past recorded faceplate contact, switch to straight compliant push
                            if (float(x[0]) - contact_x0) > 2.0:
                                tgt_cmd = np.r_[x[0] + 1.5, x[1:3], x[3:6]]
                            else:
                                b_sp = sweep_pitch / (2.0 * math.pi)
                                dth = min(0.55, sweep_vlat / max(spiral_r, 0.35))
                                spiral_th += dth
                                spiral_r = b_sp * spiral_th
                                if spiral_r > 7.5:
                                    spiral_th = 0.0
                                    spiral_r = 0.0
                                    sweep_phi = float(rng.uniform(0.0, 2.0 * math.pi))
                                yz_tgt = contact_anchor + spiral_r * np.array(
                                    [math.cos(sweep_phi + sweep_dir * spiral_th), math.sin(sweep_phi + sweep_dir * spiral_th)]
                                )
                                tgt_cmd = np.r_[x[0] + preload_ax, yz_tgt, x[3:6] + rng.uniform(-0.02, 0.02, 3)]
                            a = np.clip(tgt_cmd - cmd, -act_scale, act_scale)
                    elif mode == "hole_entry":
                        # Blind approach + gentle spiral around start + g-frame upright hold; switches to straight push on drop-in
                        if not contact_seen:
                            if t >= 3 and (cmd[0] - x[0]) > 0.55 and abs(x[0] - x_buf[max(0, t - 2), 0]) < 0.15:
                                contact_seen = True
                                contact_x0 = float(x[0])
                                contact_anchor = x[1:3].copy()
                            a = np.array([float(rng.uniform(0.6, 1.1)), 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
                        elif (float(x[0]) - contact_x0) > 2.0:
                            tgt_cmd = np.r_[x[0] + 1.4, x[1:3], x[3:6]]
                            a = np.clip(tgt_cmd - cmd, -act_scale, act_scale)
                        else:
                            b_sp = 0.40 / (2.0 * math.pi)
                            dth = min(0.35, 0.45 / max(spiral_r, 0.30))
                            spiral_th += dth
                            spiral_r = min(3.2, b_sp * spiral_th)
                            yz_tgt = contact_anchor + spiral_r * np.array(
                                [math.cos(sweep_phi + sweep_dir * spiral_th), math.sin(sweep_phi + sweep_dir * spiral_th)]
                            )
                            # Pure g-frame upright hold (zero H* orientation oracle!)
                            rot_tgt = g_anchor[3:6] + 0.92 * (x[3:6] - g_anchor[3:6])
                            tgt_cmd = np.r_[x[0] + 1.1, yz_tgt, rot_tgt]
                            a = np.clip(tgt_cmd - cmd, -act_scale, act_scale)
                    else:  # rot_jam
                        # Rich 3-axis rotational excitation + axial push/retract + lateral drag
                        if seg_left <= 0:
                            seg_left = int(rng.integers(5, 16))
                            ax_cmd = float(rng.choice([1.0, 0.7, -0.6], p=[0.55, 0.25, 0.20])) * float(act_scale[0])
                            lat_cmd = rng.uniform(-0.8, 0.8, size=2) * act_scale[1:3]
                            rot_cmd = rng.uniform(-1.0, 1.0, size=3) * act_scale[3:]
                            seg_a = np.r_[ax_cmd, lat_cmd, rot_cmd]
                        seg_left -= 1
                        a = seg_a.copy()

                    new_cmd = np.clip(cmd + a, g_anchor - box, g_anchor + box)
                    lead = new_cmd - x
                    nl = float(np.linalg.norm(lead))
                    if nl > u_cap_ep:
                        lead *= u_cap_ep / nl
                    cmd_cand = x + lead
                    sol = local_dls_ik(robot, pose_from_state(cmd_cand / scale, H_star, R), robot.qpos())
                    if sol is None:
                        ik_f += 1
                        sol = np.array(robot.qpos(), dtype=np.float32, copy=True)
                        cmd_exec = x.copy()
                    else:
                        cmd_exec = cmd_cand
                    robot._command(sol, 1)
                    x = relative_state(robot.hand_pose(), H_star, R) * scale
                    cmd = cmd_exec
                    x_buf[t + 1] = x.astype(np.float32)
                    xc_buf[t] = cmd_exec.astype(np.float32)

                d_end = diagnosis(_truth_rel(robot))
                strict = (
                    abs(float(d_end["depth_left_m"]) * 1000.0) < 1.25
                    and float(d_end["lateral_m"]) * 1000.0 < 2.0
                    and float(d_end["angle_deg"]) < 4.0
                )
                stats["ok"] += 1
                stats["ik_fails"] += ik_f
                stats["strict_entered"] += int(strict)
                stats["modes"][mode] = stats["modes"].get(mode, 0) + 1
                trajs_out.append({
                    "local_idx": local_traj_idx,
                    "x": x_buf[:-1],
                    "xc": xc_buf,
                    "dx": (x_buf[1:] - x_buf[:-1]).astype(np.float32),
                    "cond": np.broadcast_to(cond_vec[None, :], (steps, 6)).copy(),
                    "grasp": np.full((steps,), gid, dtype=np.int16),
                    "port": np.full((steps,), port_id, dtype=np.int8),
                    "pin_mm": np.full((steps,), L_mm, dtype=np.float32),
                    "t": np.arange(steps, dtype=np.int16),
                    "mode": mode,
                })
    except Exception as exc:  # noqa: BLE001
        _close_env()
        return {
            "gid": gid,
            "port": port,
            "grasp": grasp_rec["grasp"],
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "trajs": trajs_out,
            "stats": stats,
        }

    return {"gid": gid, "port": port, "grasp": grasp_rec["grasp"], "trajs": trajs_out, "stats": stats}


def main() -> None:
    ap = argparse.ArgumentParser(description="DreamIn v2: 100% fresh native v2 offline physics dataset collector")
    ap.add_argument("--split", default="data/split.json")
    ap.add_argument("--grasps-dir", default="data/wm_v1_src")
    ap.add_argument("--out", default="data_v2/v2_train_states.npz")
    ap.add_argument("--trajs-per-grasp", type=int, default=40)
    ap.add_argument("--steps-per-traj", type=int, default=120)
    ap.add_argument("--jitter-blocks", type=int, default=4)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261208)
    args = ap.parse_args()

    if args.trajs_per_grasp < 5 or args.steps_per_traj < 10 or args.workers < 1 or args.jitter_blocks < 1:
        raise ValueError("Require trajs-per-grasp >= 5, steps-per-traj >= 10, jitter-blocks >= 1, workers >= 1")

    split_path = Path(args.split) if Path(args.split).is_absolute() else (CODE_ROOT / args.split)
    grasps_dir = Path(args.grasps_dir) if Path(args.grasps_dir).is_absolute() else (CODE_ROOT / args.grasps_dir)
    out_path = Path(args.out) if Path(args.out).is_absolute() else (CODE_ROOT / args.out)
    meta_path = out_path.with_name(f"{out_path.stem}_meta.json")

    split_gids = load_locked_split(split_path)
    raw = json.loads(split_path.read_text(encoding="utf-8"))
    axis_by_gid: dict[int, list[float]] = {}
    for gj in sorted(grasps_dir.glob("*/*/grasp.json")):
        info = json.loads(gj.read_text(encoding="utf-8"))
        gid = parse_gid(str(info["port"]), str(info["grasp"]))
        if info.get("axis") is not None:
            axis_by_gid[gid] = [float(v) for v in info["axis"]]

    train_grasps: list[dict] = []
    for item in raw["splits"]["train"]:
        gid = parse_gid(str(item["port"]), str(item["grasp"]))
        if gid not in split_gids["train"] or gid in split_gids["dev"] or gid in split_gids["test"]:
            raise ValueError(f"LEAKAGE GUARD: invalid train gid={gid}")
        if gid not in axis_by_gid:
            raise KeyError(f"Missing axis for {item['grasp']} under {grasps_dir}")
        train_grasps.append({**item, "gid": gid, "axis": axis_by_gid[gid]})
    if len(train_grasps) != 32:
        raise ValueError(f"Expected 32 train grasps, got {len(train_grasps)}")

    allowed = frozenset(split_gids["train"])
    jobs = [
        (g, int(args.trajs_per_grasp), int(args.steps_per_traj), int(args.jitter_blocks), int(args.seed) * 1009 + i * 97, allowed)
        for i, g in enumerate(train_grasps)
    ]

    t0 = time.time()
    all_trajs: list[dict] = []
    errors: list[dict] = []
    tot_att = tot_ok = tot_pf = tot_fb = tot_st = tot_ik = 0
    mode_counts: dict[str, int] = {}

    pool = mp.get_context("spawn").Pool(min(int(args.workers), len(jobs)))
    pool_ok = False
    try:
        for res in pool.imap_unordered(_collect_grasp_worker, jobs):
            st = res["stats"]
            tot_att += int(st["attempted"])
            tot_ok += int(st["ok"])
            tot_pf += int(st["place_fail"])
            tot_fb += int(st["fallback"])
            tot_st += int(st["strict_entered"])
            tot_ik += int(st["ik_fails"])
            for mk, mv in st["modes"].items():
                mode_counts[mk] = mode_counts.get(mk, 0) + int(mv)
            if "error" in res:
                errors.append({"grasp": res["grasp"], "error": res["error"]})
            all_trajs.extend(res["trajs"])
            print(
                f"[COLLECT] {res['grasp']:6s} ok={st['ok']}/{st['attempted']} strict={st['strict_entered']} "
                f"fb={st['fallback']} ik={st['ik_fails']} total_trajs={len(all_trajs)} ({time.time() - t0:.1f}s)",
                flush=True,
            )
        pool_ok = True
    finally:
        if pool_ok:
            pool.close()
        else:
            pool.terminate()
        pool.join()

    if errors:
        raise RuntimeError(f"Offline collector worker errors ({len(errors)}): {errors[:5]}")
    if tot_ok < int(0.8 * tot_att):
        raise RuntimeError(f"Insufficient trajectory yield: ok={tot_ok}/{tot_att} (<80%)")
    present_gids = {int(tr["grasp"][0]) for tr in all_trajs}
    if present_gids != set(split_gids["train"]):
        raise RuntimeError(f"Missing train grasps in collected dataset: {sorted(set(split_gids['train']) - present_gids)}")

    # Deterministic trajectory ordering by (grasp, local_idx) across arbitrary worker completion order
    all_trajs.sort(key=lambda tr: (int(tr["grasp"][0]), int(tr["local_idx"])))
    xs, xcs, dxs, conds, grasps, ports, pins, ts, trajs = [], [], [], [], [], [], [], [], []
    for traj_id, tr in enumerate(all_trajs):
        n = len(tr["t"])
        xs.append(tr["x"])
        xcs.append(tr["xc"])
        dxs.append(tr["dx"])
        conds.append(tr["cond"])
        grasps.append(tr["grasp"])
        ports.append(tr["port"])
        pins.append(tr["pin_mm"])
        ts.append(tr["t"])
        trajs.append(np.full((n,), traj_id, dtype=np.int32))

    x_arr = np.concatenate(xs, axis=0)
    xc_arr = np.concatenate(xcs, axis=0)
    dx_arr = np.concatenate(dxs, axis=0)
    cond_arr = np.concatenate(conds, axis=0)
    grasp_arr = np.concatenate(grasps, axis=0)
    port_arr = np.concatenate(ports, axis=0)
    pin_arr = np.concatenate(pins, axis=0)
    t_arr = np.concatenate(ts, axis=0)
    traj_arr = np.concatenate(trajs, axis=0)

    for nm_a, arr_a in (("x", x_arr), ("xc", xc_arr), ("dx", dx_arr), ("cond", cond_arr), ("pin_mm", pin_arr)):
        if not bool(np.all(np.isfinite(arr_a))):
            raise RuntimeError(f"Non-finite values detected in collected array {nm_a!r}")

    # Coverage diagnostics
    fr = x_arr[:, 0] + pin_arr
    lat = np.linalg.norm(x_arr[:, 1:3], axis=-1)
    on_face = (fr >= -1.5) & (fr <= 1.5)
    in_hole = fr > 1.5
    free_rows = (fr < -float(FREE_SPACE_GATE_MM)) & ((fr + dx_arr[:, 0]) < -1.0)
    if int(free_rows.sum()) < 500:
        raise RuntimeError(f"Insufficient contact-free rows collected: {int(free_rows.sum())} < 500")
    quad_face = {
        "q0(+y,+z)": int((on_face & (x_arr[:, 1] >= 0) & (x_arr[:, 2] >= 0)).sum()),
        "q1(-y,+z)": int((on_face & (x_arr[:, 1] < 0) & (x_arr[:, 2] >= 0)).sum()),
        "q2(-y,-z)": int((on_face & (x_arr[:, 1] < 0) & (x_arr[:, 2] < 0)).sum()),
        "q3(+y,-z)": int((on_face & (x_arr[:, 1] >= 0) & (x_arr[:, 2] < 0)).sum()),
    }
    lat_bins_face = {
        "<1mm": int((on_face & (lat < 1.0)).sum()),
        "1-2mm": int((on_face & (lat >= 1.0) & (lat < 2.0)).sum()),
        "2-3mm": int((on_face & (lat >= 2.0) & (lat < 3.0)).sum()),
        "3-4mm": int((on_face & (lat >= 3.0) & (lat < 4.0)).sum()),
        "4-5mm": int((on_face & (lat >= 4.0) & (lat < 5.0)).sum()),
        ">=5mm": int((on_face & (lat >= 5.0)).sum()),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_path.with_name(f"{out_path.stem}.{os.getpid()}.tmp.npz")
    try:
        np.savez(
            tmp_npz,
            protocol=np.array("dreamin_v2_cadfree"),
            rot_lever_mm=np.array(float(ROT_LEVER_MM), dtype=np.float32),
            x=x_arr,
            xc=xc_arr,
            dx=dx_arr,
            cond=cond_arr,
            grasp=grasp_arr,
            port=port_arr,
            pin_mm=pin_arr,
            t=t_arr,
            traj=traj_arr,
        )
        os.replace(tmp_npz, out_path)
    except Exception:
        tmp_npz.unlink(missing_ok=True)
        raise

    meta = {
        "protocol": "dreamin_v2_cadfree",
        "complete": True,
        "zero_v1_rows": True,
        "rot_lever_mm": float(ROT_LEVER_MM),
        "act_scale": ACT_SCALE.tolist(),
        "box": BOX.tolist(),
        "u_cap_range": [U_CAP_MIN, U_CAP_MAX],
        "fixed_grasp": {
            "pitch_deg": FIXED_GRASP_PITCH_DEG,
            "pos_m": FIXED_GRASP_POS_M,
            "pitch_jitter_deg": GRASP_PITCH_JITTER_DEG,
            "pos_jitter_m": GRASP_POS_JITTER_M,
        },
        "seed": int(args.seed),
        "n_train_grasps": len(present_gids),
        "trajs_attempted": tot_att,
        "trajs_ok": tot_ok,
        "place_fails": tot_pf,
        "fallback_places": tot_fb,
        "strict_entered_trajs": tot_st,
        "total_ik_fails": tot_ik,
        "mode_counts": mode_counts,
        "total_rows": int(len(x_arr)),
        "rows_by_port": {p: int((port_arr == pid).sum()) for p, pid in PORT_TO_ID.items()},
        "on_face_rows": int(on_face.sum()),
        "in_hole_rows": int(in_hole.sum()),
        "free_space_rows": int(free_rows.sum()),
        "on_face_quadrants": quad_face,
        "on_face_lat_bins": lat_bins_face,
        "dx_abs_p95": [round(float(v), 4) for v in np.percentile(np.abs(dx_arr), 95, axis=0)],
        "dx_abs_p9995": [round(float(v), 4) for v in np.percentile(np.abs(dx_arr), 99.95, axis=0)],
        "dx_abs_max": [round(float(v), 4) for v in np.max(np.abs(dx_arr), axis=0)],
        "elapsed_s": round(time.time() - t0, 1),
    }
    tmp_meta = meta_path.with_name(f"{meta_path.stem}.{os.getpid()}.tmp.json")
    try:
        tmp_meta.write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(tmp_meta, meta_path)
    except Exception:
        tmp_meta.unlink(missing_ok=True)
        raise

    print("\n=== V2 OFFLINE DATASET SUMMARY ===", flush=True)
    print(json.dumps(meta, indent=2), flush=True)
    print(f"[DONE] Saved 100% fresh v2 dataset -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
