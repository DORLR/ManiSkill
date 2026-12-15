"""DreamIn v2 0-CAD live evaluator (camera perception -> nominal grasp -> far hover -> paired blind rollouts).

Zero-CAD / zero-leakage contract (inherited from the audited `eval_cadfree_diag.py`, tightened for v2):
  1. Perception, hover placement and blind rollout never read `robot.port_spec` / `get_port_spec` / H*.
     (Port spec and ground-truth poses are read ONLY post-hoc, after every controller has finished.)
  2. Look-1 / Look-2 use generic constants (`NOMINAL_SOCKET_HALF_Z_M`, `NOMINAL_CLOSEUP_PIN_M`); the port is
     localized as the robust bbox center of clustered depth voids (no template, no pin layout).
  3. Grasp: fixed repeatable grasp (pitch -35 deg, -20 mm) + per-episode repeatability jitter; the controller
     side uses ONE constant nominal `T_hp` calibrated once on the train ports (`scripts/v2_calib_grasp.py`).
     No per-episode ground-truth grasp is used at runtime.
  4. Hover: constant pin envelope `L_HOVER_NOM_MM = 20` + `HOVER_GAP_MM = 15` (policy-frame start -35 mm),
     approach waypoint `APPROACH_GAP_MM = 25`.
  5. Blind rollout: rotation lever `ROT_LEVER_MM = 17`, v2 `BOX`, `U_CAP = 2 mm`, `V2_STEPS = 240`.
  6. `*_inj` suites add a deterministic area-uniform lateral offset (0..`--inject-radius-mm`, 4-quadrant
     stratified) to the perceived goal BEFORE hover, i.e. a controlled larger perception error.
  7. Full denominator: perception / placement failures count as failures for every controller; all
     controllers start from the same bit-identical PhysX snapshot (paired evaluation).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import Counter
from pathlib import Path

for _thr_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thr_var] = "1"

import cv2
import numpy as np
import torch

cv2.setNumThreads(1)
torch.set_num_threads(1)

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))

from blindins.core import (  # noqa: E402
    ACT_SCALE,
    APPROACH_GAP_MM,
    BOX,
    EPS_AX_MM,
    EPS_LAT_RADIUS_MM,
    EPS_ROT_MM,
    FIXED_GRASP_POS_M,
    GRASP_PITCH_JITTER_DEG,
    GRASP_POS_JITTER_M,
    HIST,
    HOVER_GAP_MM,
    L_HOVER_NOM_MM,
    ROT_LEVER_MM,
    U_CAP,
    V2_STEPS,
)
from blindins.v2_sim import sample_fixed_grasp  # noqa: E402

NOMINAL_SOCKET_HALF_Z_M = 0.050  # Generic board half-height (ZERO port_spec)
NOMINAL_CLOSEUP_PIN_M = 0.017    # Generic Look-2 standoff pin length (ZERO port_spec)
PORT_CLUSTER_SEED_SPAN_M = 0.036  # Generic single-port corner-to-corner span for CC seed grouping (ZERO port_spec)
PORT_CLUSTER_RADIUS_M = 0.026     # Generic single-port radius around cluster center (ZERO port_spec)

BASE_SUITES = ("dev", "test", "unseen_f", "unseen_g")
VALID_SUITES = BASE_SUITES + ("dev_inj", "test_inj")
EPISODES_PER_GRASP_BY_SUITE = {"dev": 10, "test": 15, "unseen_f": 6, "unseen_g": 6, "dev_inj": 10, "test_inj": 15}
SUITE_CODE = {"dev": 11, "test": 13, "unseen_f": 17, "unseen_g": 19, "dev_inj": 23, "test_inj": 29}

ERR_BINS = (
    ("<1mm", 0.0, 1.0),
    ("1-2mm", 1.0, 2.0),
    ("2-3mm", 2.0, 3.0),
    ("3-4mm", 3.0, 4.0),
    ("4-5mm", 4.0, 5.0),
    (">=5mm(beyond_train)", 5.0, float("inf")),
)

def _atomic_write_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp{path.suffix}")
    try:
        tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _sapien_pose_T(pose) -> np.ndarray:
    from wm.sim.geometry import pose_to_T

    p = pose.p.detach().cpu().numpy() if hasattr(pose.p, "detach") else np.asarray(pose.p)
    q = pose.q.detach().cpu().numpy() if hasattr(pose.q, "detach") else np.asarray(pose.q)
    return pose_to_T(
        np.asarray(p, dtype=np.float64).reshape(-1, 3)[0],
        np.asarray(q, dtype=np.float64).reshape(-1, 4)[0],
    )


def _ray_plane_intersect_yz_with_rays(
    rays_w: np.ndarray,
    cam_pos_w: np.ndarray,
    n_cam: np.ndarray,
    c0: np.ndarray,
    R_cam: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Intersect masked world rays with board plane `(c0, n_cam)` returning `(yz, valid_rays)`."""
    if not np.any(mask):
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)
    r = rays_w[mask]
    denom = r @ n_cam
    ok_r = denom > 0.15
    if not np.any(ok_r):
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)
    r, denom = r[ok_r], denom[ok_r]
    t = float((c0 - cam_pos_w) @ n_cam) / denom
    ok_t = t > 0.02
    if not np.any(ok_t):
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)
    r_ok = r[ok_t]
    p_hit = cam_pos_w[None, :] + t[ok_t, None] * r_ok
    yz = (p_hit - c0[None, :]) @ R_cam[:, 1:3]
    return yz, r_ok


def estimate_hole_center_cadfree(
    pts_w: np.ndarray,
    valid: np.ndarray,
    rays_w: np.ndarray,
    cam_pos_w: np.ndarray,
    n_cam: np.ndarray,
    c0: np.ndarray,
    R_cam: np.ndarray,
    noisy: bool = True,
) -> tuple[np.ndarray | None, dict]:
    """100% CAD-free, segmentation-free socket center estimation from spatially clustered depth voids."""
    signed_d = np.einsum("hwi,i->hw", pts_w - c0[None, None, :], n_cam)

    z_valid = pts_w[..., 2][valid]
    if len(z_valid) > 200:
        z_p1, z_p10 = float(np.percentile(z_valid, 1.0)), float(np.percentile(z_valid, 10.0))
        has_table = (z_p10 - z_p1) < 0.004
        z_floor = z_p1
    else:
        z_floor, has_table = -1e9, False

    d_board = float(np.linalg.norm(c0 - cam_pos_w))
    sigma_local = 0.00022 * ((max(d_board, 0.10) / 0.10) ** 2)
    front_tol = max(0.0011, 2.5 * sigma_local) if noisy else 0.00045
    void_thresh = max(0.0011, 2.5 * sigma_local) if noisy else 0.00050

    front_board = valid & (np.abs(signed_d) < front_tol)
    if has_table:
        front_board &= pts_w[..., 2] > (z_floor + 0.004)
    if int(front_board.sum()) < 200:
        return None, {"reason": "too_few_board_px"}

    fb_c = cv2.morphologyEx(
        front_board.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    fb_o = cv2.morphologyEx(fb_c, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0
    num_cc, labels_cc, stats_cc, _ = cv2.connectedComponentsWithStats(fb_o.astype(np.uint8))
    if num_cc <= 1:
        num_cc, labels_cc, stats_cc, _ = cv2.connectedComponentsWithStats(front_board.astype(np.uint8))
        if num_cc <= 1:
            return None, {"reason": "no_board_cc"}
    keep_ids = [cid for cid in range(1, num_cc) if int(stats_cc[cid, cv2.CC_STAT_AREA]) >= 2500]
    if not keep_ids:
        keep_ids = [1 + int(np.argmax(stats_cc[1:, cv2.CC_STAT_AREA]))]
    front_board_main = front_board & np.isin(labels_cc, keep_ids)
    if int(front_board_main.sum()) < 200:
        return None, {"reason": "too_few_board_px"}

    ys_px, xs_px = np.nonzero(front_board_main)
    hull = cv2.convexHull(np.stack([xs_px, ys_px], axis=1).astype(np.int32))
    board_interior = np.zeros(valid.shape, dtype=np.uint8)
    cv2.fillConvexPoly(board_interior, hull, 1)
    board_interior = cv2.erode(board_interior, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    board_deep_interior = cv2.erode(
        board_interior.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    ) > 0

    fg = valid & (signed_d < -0.004)
    fg_dil = cv2.dilate(fg.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    # 1-px touch boundary rejects dropped plug/pin dropout shadows directly attached to fg_dil
    fg_touch = cv2.dilate(fg_dil.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

    valid_through = board_interior & (~fg_dil) & valid & (signed_d > void_thresh)
    dark_cand = board_deep_interior & (~fg_dil) & (~valid)
    dark_cavity = np.zeros_like(dark_cand)
    if np.any(dark_cand):
        d_num, d_lab, d_stats, _ = cv2.connectedComponentsWithStats(dark_cand.astype(np.uint8), connectivity=8)
        d_keep = [
            cid
            for cid in range(1, d_num)
            if (14 <= int(d_stats[cid, cv2.CC_STAT_AREA]) <= 4000) and (not np.any((d_lab == cid) & fg_touch))
        ]
        if d_keep:
            dark_cavity = np.isin(d_lab, d_keep)
    void_raw = valid_through | dark_cavity

    if noisy and np.any(void_raw):
        v_num, v_lab, v_stats, _ = cv2.connectedComponentsWithStats(void_raw.astype(np.uint8), connectivity=8)
        v_keep = [cid for cid in range(1, v_num) if 4 <= int(v_stats[cid, cv2.CC_STAT_AREA]) <= 9000]
        if not v_keep:
            v_keep = [cid for cid in range(1, v_num) if 3 <= int(v_stats[cid, cv2.CC_STAT_AREA]) <= 9000]
        void_mask = np.isin(v_lab, v_keep) if v_keep else np.zeros_like(void_raw)
    else:
        void_mask = void_raw

    n_void_raw_px = int(void_mask.sum())
    if n_void_raw_px < 10:
        return None, {"n_void_px": n_void_raw_px, "reason": "too_few_void_px"}

    # CAD-free single-port spatial clustering: reject distant stray noise/shadow blobs on the board
    c_num, c_lab, _c_stats, _ = cv2.connectedComponentsWithStats(void_mask.astype(np.uint8), connectivity=8)
    cc_items: list[tuple[np.ndarray, int, np.ndarray, np.ndarray]] = []
    for cid in range(1, c_num):
        cc_yz, cc_rays = _ray_plane_intersect_yz_with_rays(rays_w, cam_pos_w, n_cam, c0, R_cam, c_lab == cid)
        if len(cc_yz) < 3:
            continue
        mu_c = np.median(cc_yz, axis=0)
        cc_items.append((mu_c, int(len(cc_yz)), cc_yz, cc_rays))

    if not cc_items:
        return None, {"n_void_px": n_void_raw_px, "reason": "ray_intersect_empty"}

    mus = np.stack([it[0] for it in cc_items], axis=0)
    weights = np.array([it[1] for it in cc_items], dtype=np.int64)
    dists = np.linalg.norm(mus[:, None, :] - mus[None, :, :], axis=-1)

    # Pass 1: find seed CC maximizing total pixel support within single-port corner-to-corner span
    seed_scores = (dists <= PORT_CLUSTER_SEED_SPAN_M) @ weights
    best_seed = max(range(len(cc_items)), key=lambda i: (int(seed_scores[i]), int(weights[i])))
    pass1_idx = [j for j in range(len(cc_items)) if dists[best_seed, j] <= PORT_CLUSTER_SEED_SPAN_M]
    center_ref = np.median(np.concatenate([cc_items[j][2] for j in pass1_idx], axis=0), axis=0)

    # Pass 2: keep all CCs within single-port radius of re-centered cluster peak
    kept_idx = [j for j in range(len(cc_items)) if float(np.linalg.norm(mus[j] - center_ref)) <= PORT_CLUSTER_RADIUS_M]
    if not kept_idx:
        kept_idx = pass1_idx

    void_yz = np.concatenate([cc_items[j][2] for j in kept_idx], axis=0)
    void_rays = np.concatenate([cc_items[j][3] for j in kept_idx], axis=0)
    n_void_px = int(len(void_yz))
    if n_void_px < 10:
        return None, {"n_void_px": n_void_px, "reason": "cluster_too_small"}

    # Pure CAD-free robust bounding-box center ([p2, p98]) and centroid of clustered hole voids
    y_lo, y_hi = float(np.percentile(void_yz[:, 0], 2.0)), float(np.percentile(void_yz[:, 0], 98.0))
    z_lo, z_hi = float(np.percentile(void_yz[:, 1], 2.0)), float(np.percentile(void_yz[:, 1], 98.0))
    y_est = 0.5 * (y_lo + y_hi)
    z_est = 0.5 * (z_lo + z_hi)
    y_mean = float(np.mean(void_yz[:, 0]))
    z_mean = float(np.mean(void_yz[:, 1]))

    # Purely geometric oblique ray-tunnel wall grazing compensation (zero CAD)
    r_med = np.median(void_rays, axis=0)
    r_norm = float(np.linalg.norm(r_med))
    if r_norm > 1e-9:
        r_med = r_med / r_norm
        rx = float(r_med @ n_cam)
        if rx > 0.25:
            ry = float(r_med @ R_cam[:, 1])
            rz = float(r_med @ R_cam[:, 2])
            dy_graze = 0.5 * void_thresh * float(np.clip(ry / rx, -1.5, 1.5))
            dz_graze = 0.5 * void_thresh * float(np.clip(rz / rx, -1.5, 1.5))
            y_est += dy_graze
            z_est += dz_graze
            y_mean += dy_graze
            z_mean += dz_graze

    p_hole_cam = c0 + R_cam[:, 1] * y_est + R_cam[:, 2] * z_est
    p_hole_centroid = c0 + R_cam[:, 1] * y_mean + R_cam[:, 2] * z_mean
    return p_hole_cam, {
        "n_void_px": n_void_px,
        "n_void_cc_kept": int(len(kept_idx)),
        "n_void_cc_rejected": int(len(cc_items) - len(kept_idx)),
        "void_span_yz_mm": [round((y_hi - y_lo) * 1000.0, 2), round((z_hi - z_lo) * 1000.0, 2)],
        "p_hole_centroid": p_hole_centroid,
    }


def run_cadfree_port_perception(
    robot,
    T_hp_fixed: np.ndarray,
    rng: np.random.Generator,
    noise_cfg,
) -> dict:
    """Two-stage autonomous CAD-free port perception + calibrated fixed grasp `T_hp_fixed`.

    ZERO `robot.port_spec`, ZERO `H*`, ZERO CAD templates anywhere.
    """
    from blindins.cam_goal import (
        CLOSEUP_STANDOFF_M,
        FIXED_OVERVIEW_TCP_POSES,
        _build_fixed_overview_tcp_pose,
        _plug_hand_mask,
        _port_axes_np,
        apply_d405_noise,
        backproject_depth,
        build_closeup_tcp_candidates,
        capture_full_d405_depth,
        estimate_board_coarse_from_overview,
        fit_board_plane_ransac,
        robust_kinematic_move,
        sample_episode_hand_eye_bias,
    )

    ep_bias = sample_episode_hand_eye_bias(rng, noise_cfg)

    # Step 1: Proprioceptive vertical lift off tabletop
    H0 = robot.hand_pose()
    T_lift = H0.copy()
    T_lift[2, 3] = max(float(H0[2, 3]) + 0.11, 0.17)
    lifted = robust_kinematic_move(
        robot, T_lift, max_lin=0.0025, settle_steps=40, tol_m=0.008, tol_deg=3.0, fk_trim_iters=0, allow_rrt=False
    )
    if not lifted and float(robot.hand_pose()[2, 3]) < 0.11:
        fwd_xy = np.cross(np.array([0.0, 0.0, 1.0], dtype=np.float64), H0[:3, 1])
        yaw_h0 = (
            math.degrees(math.atan2(float(fwd_xy[1]), float(fwd_xy[0])))
            if float(np.linalg.norm(fwd_xy[:2])) > 1e-6
            else 0.0
        )
        R_relax = _build_fixed_overview_tcp_pose((0.0, 0.0, 0.0), pitch_down_deg=45.0, yaw_deg=yaw_h0)[:3, :3]
        T_lift_rel = T_lift.copy()
        T_lift_rel[:3, :3] = R_relax
        robust_kinematic_move(
            robot, T_lift_rel, max_lin=0.0025, max_ang_deg=1.5, settle_steps=45, tol_m=0.010, tol_deg=4.0, fk_trim_iters=0, allow_rrt=False
        )
    if float(robot.hand_pose()[2, 3]) < 0.10:
        return {"ok": False, "stage": "lift_failed", "reason": "lift_failed"}

    ov_idx_used = -1
    for ov_idx, T_ov in enumerate(FIXED_OVERVIEW_TCP_POSES):
        if robust_kinematic_move(robot, T_ov, max_lin=0.0020, settle_steps=60, tol_m=0.0025, tol_deg=1.2, fk_trim_iters=1):
            ov_idx_used = ov_idx
            break
    if ov_idx_used < 0:
        return {"ok": False, "stage": "look1_move_failed", "reason": "look1_move_failed"}

    # Step 2: Look 1 coarse vertical board detection (constant socket_half_z_m, ZERO port_spec)
    raw_ov = capture_full_d405_depth(robot)
    rng_l1 = np.random.default_rng(int(rng.integers(1 << 30)))
    coarse = estimate_board_coarse_from_overview(
        raw_ov, rng_l1, noise_cfg=noise_cfg, hand_eye_bias=ep_bias, socket_half_z_m=NOMINAL_SOCKET_HALF_Z_M
    )
    if not coarse.get("ok"):
        return {"ok": False, "stage": "look1_ransac_failed", "reason": str(coarse.get("reason", "look1_failed"))}

    # Step 3: Move to nominal 3.5 cm close-up (constant pin_length_m, ZERO port_spec)
    p_board_coarse = coarse["p_board_coarse"]
    n_coarse = coarse["n_coarse"]
    closeup_cands = build_closeup_tcp_candidates(
        p_board_coarse, n_coarse, pin_length_m=NOMINAL_CLOSEUP_PIN_M, standoff_m=CLOSEUP_STANDOFF_M
    )
    cl_idx_used = -1
    for cl_idx, T_cl in enumerate(closeup_cands):
        if robust_kinematic_move(robot, T_cl, max_lin=0.0015, settle_steps=70, tol_m=0.0020, tol_deg=1.0, fk_trim_iters=2):
            cl_idx_used = cl_idx
            break
    if cl_idx_used < 0:
        return {"ok": False, "stage": "look2_move_failed", "reason": "look2_move_failed"}

    # Step 4: Look 2 鈥?100% CAD-free board RANSAC + clustered depth-void port bbox center
    raw_cl = capture_full_d405_depth(robot)
    rng_l2 = np.random.default_rng(int(rng.integers(1 << 30)))
    fr, _ninfo = apply_d405_noise(raw_cl, rng_l2, noise_cfg, hand_eye_bias=ep_bias)
    pts_w, valid, rays_w, cam_pos_w = backproject_depth(fr.depth_m, fr.K, fr.cam_T_world)
    if int(valid.sum()) < 200:
        return {"ok": False, "stage": "look2_solve_failed", "reason": "too_few_valid_px"}
    if len(fr.qpos) < 9:
        raise RuntimeError(f"Expected >= 9 joint angles (7 arm + 2 fingers), got {len(fr.qpos)}")

    pw_val = pts_w[valid]
    ph_val = (pw_val - fr.hand[:3, 3][None, :]) @ fr.hand[:3, :3]
    f_gap = float(min(fr.qpos[7], fr.qpos[8]))
    is_fg_hand = _plug_hand_mask(ph_val, f_gap, max_r_m=0.072) | (np.linalg.norm(ph_val, axis=1) < 0.052)
    board_pts = pw_val[(~is_fg_hand) & (pw_val[:, 2] > 0.020)]
    if len(board_pts) < 150:
        board_pts = pw_val[pw_val[:, 2] > 0.020]

    n_cam, c0, _inl_frac = fit_board_plane_ransac(board_pts, cam_pos_w, rng_l2, max_up=0.35)
    if n_cam is None or c0 is None:
        return {"ok": False, "stage": "look2_solve_failed", "reason": "board_ransac_failed"}
    R_cam = _port_axes_np(n_cam)

    p_hole_cam, hinfo = estimate_hole_center_cadfree(
        pts_w, valid, rays_w, cam_pos_w, n_cam, c0, R_cam, noisy=bool(noise_cfg.enabled)
    )
    if p_hole_cam is None:
        return {"ok": False, "stage": "look2_solve_failed", "reason": f"hole:{hinfo.get('reason', 'failed')}"}

    goal_cam = np.eye(4, dtype=np.float64)
    goal_cam[:3, :3] = R_cam
    goal_cam[:3, 3] = p_hole_cam
    H_star_cam = goal_cam @ np.linalg.inv(T_hp_fixed)

    return {
        "ok": True,
        "stage": "ok",
        "axis_cam": n_cam,
        "R_cam": R_cam,
        "p_hole_cam": p_hole_cam,
        "p_hole_centroid": hinfo["p_hole_centroid"],
        "H_star_cam": H_star_cam,
        "n_void_px": int(hinfo["n_void_px"]),
        "n_void_cc_rejected": int(hinfo["n_void_cc_rejected"]),
        "void_span_yz_mm": hinfo["void_span_yz_mm"],
    }



# ---------------------------------------------------------------------------------------------------------------
# Controllers
# ---------------------------------------------------------------------------------------------------------------
def _load_controllers(ctrl_specs: list[str], root: Path) -> list[tuple[str, object, str]]:
    from scripts.eval_live_cam import load_controller

    loaded = []
    for sp in ctrl_specs:
        name, target = (s.strip() for s in sp.split("=", 1))
        if target != "straight_push":
            tp = Path(target) if Path(target).is_absolute() else root / target
            target = str(tp.resolve())
            ck_meta = torch.load(target, map_location="cpu", weights_only=True)
            if ck_meta.get("protocol") != "dreamin_v2_cadfree":
                raise ValueError(
                    f"V1 DATA/CKPT GUARD: controller {name} ({target}) missing protocol='dreamin_v2_cadfree'"
                )
        _nm, ctrl, kind = load_controller(
            f"{name}={target}", torch.device("cpu"), allow_gen_cuda=False, allow_v2=True
        )
        if kind == "external":
            ctrl.start()  # baselines: start the policy process now so a broken checkpoint/env fails the run
        a_s = ctrl.act_scale
        a_np = a_s.detach().cpu().numpy() if isinstance(a_s, torch.Tensor) else np.asarray(a_s)
        if not np.allclose(a_np.astype(np.float64), ACT_SCALE.astype(np.float64), atol=1e-6):
            raise ValueError(f"Controller {name} act_scale {a_np.tolist()} != v2 ACT_SCALE {ACT_SCALE.tolist()} (v1 checkpoint?)")
        loaded.append((name, ctrl, kind))
    return loaded


# ---------------------------------------------------------------------------------------------------------------
# Blind rollout (ZERO port_spec, ZERO H*) + strictly post-hoc outcome
# ---------------------------------------------------------------------------------------------------------------
def _run_blind_rollout(robot, ctrl, ctrl_kind: str, H_star_cam: np.ndarray, R_cam: np.ndarray, steps: int, u_cap_mm: float, ep_rng_seed: int) -> dict:
    from blindins.cam_goal import local_dls_ik
    from wm.data.outcome import diagnosis
    from wm.data.recorder import _truth_rel
    from wm.sim.geometry import pose_from_state, relative_state

    scale = np.r_[np.full(3, 1000.0), np.full(3, float(ROT_LEVER_MM))]
    box = BOX.astype(np.float64)
    x_cam = relative_state(robot.hand_pose(), H_star_cam, R_cam) * scale
    x_start = x_cam.copy()
    cmd_cam = x_cam.copy()
    hist_x = [x_cam.copy()] * (HIST + 1)
    hist_xc = [cmd_cam.copy()] * (HIST + 1)
    if hasattr(ctrl, "reset"):
        if ctrl_kind in ("dm", "fm", "external"):
            ctrl.reset(1, seed=int(ep_rng_seed))
        else:
            ctrl.reset(1)

    ik_fails = 0
    box_clips = 0
    max_force_n = 0.0
    base = robot.base
    for _t in range(int(steps)):
        frames = [
            np.concatenate([hist_x[-HIST + k], hist_xc[-HIST + k] - hist_x[-HIST + k], hist_xc[-HIST + k] - hist_xc[-HIST + k - 1]])
            for k in range(HIST)
        ]
        obs_t = torch.from_numpy(np.concatenate(frames).astype(np.float32)[None, :])
        with torch.no_grad():
            a_t, _ = ctrl.act(obs_t, noise=False)
        a = a_t.detach().cpu().numpy()[0].astype(np.float64)
        raw_cmd = cmd_cam + a
        new_cmd = np.clip(raw_cmd, -box, box)
        if not np.array_equal(new_cmd, raw_cmd):
            box_clips += 1
        lead = new_cmd - x_cam
        nl = float(np.linalg.norm(lead))
        if nl > float(u_cap_mm):
            lead *= float(u_cap_mm) / nl
        cmd_cand = x_cam + lead
        sol = local_dls_ik(robot, pose_from_state(cmd_cand / scale, H_star_cam, R_cam), robot.qpos())
        if sol is None:
            ik_fails += 1
            sol = np.array(robot.qpos(), dtype=np.float32, copy=True)
            cmd_exec = x_cam.copy()
        else:
            cmd_exec = cmd_cand
        robot._command(sol, 1)
        x_cam = relative_state(robot.hand_pose(), H_star_cam, R_cam) * scale
        cmd_cam = cmd_exec
        hist_x.append(x_cam.copy())
        hist_xc.append(cmd_exec.copy())
        f_w = base.scene.get_pairwise_contact_forces(base.charger, base.receptacle)
        f_np = f_w.detach().cpu().numpy() if hasattr(f_w, "detach") else np.asarray(f_w)
        max_force_n = max(max_force_n, float(np.linalg.norm(np.asarray(f_np, dtype=np.float64).reshape(3))))

    # ---- post-hoc only (controller has finished) ----
    d = diagnosis(_truth_rel(robot))
    depth = float(d["depth_left_m"]) * 1000.0
    lat = float(d["lateral_m"]) * 1000.0
    ang = float(d["angle_deg"])
    strict = (abs(depth) < 1.25) and (lat < 2.0) and (ang < 4.0)
    L_true_mm = float(robot.port_spec.pin_length_m) * 1000.0
    if strict:
        reason = "ok"
    elif depth >= L_true_mm - 1.5:
        reason = "never_entered"
    elif abs(depth) < 1.25:
        reason = "full_depth_misaligned"
    else:
        reason = "jam_or_shallow"
    return {
        "strict": bool(strict),
        "reason": reason,
        "depth_end_mm": round(depth, 3),
        "lat_end_mm": round(lat, 3),
        "ang_end_deg": round(ang, 3),
        "ik_fails": int(ik_fails),
        "box_clips": int(box_clips),
        "max_force_n": round(max_force_n, 2),
        "xg_start": np.round(x_start, 3).tolist(),
    }


def _pin_bbox_center_mm(spec) -> list[float]:
    ys, zs = [], []
    for p in spec.pins:
        (cy, cz), (hy, hz) = p.center_yz_m, p.half_size_yz_m
        ys += [cy - hy, cy + hy]
        zs += [cz - hz, cz + hz]
    return [round(0.5 * (min(ys) + max(ys)) * 1000.0, 3), round(0.5 * (min(zs) + max(zs)) * 1000.0, 3)]


def _rot_deg(R: np.ndarray) -> float:
    return math.degrees(math.acos(float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))


def _posthoc_error(
    robot, est: dict, H_cam: np.ndarray, H_cam_nat: np.ndarray, T_hp_nom: np.ndarray, placed_ok: bool
) -> dict:
    """Strictly post-hoc goal error in the TRUE port frame, using the TRUE plug-in-hand transform at this state."""
    from wm.sim.geometry import relative_state

    T_goal = _sapien_pose_T(robot.base.goal_pose)
    R_true = T_goal[:3, :3]
    T_hp_true = np.linalg.inv(robot.hand_pose()) @ _sapien_pose_T(robot.base.charger.pose)
    H_true = T_goal @ np.linalg.inv(T_hp_true)
    scale = np.r_[np.full(3, 1000.0), np.full(3, float(ROT_LEVER_MM))]
    eps = relative_state(H_true, H_cam, R_true) * scale
    eps_nat = relative_state(H_true, H_cam_nat, R_true) * scale
    D_hp = np.linalg.inv(T_hp_nom) @ T_hp_true
    dp_bbox = (np.asarray(est["p_hole_cam"]) - T_goal[:3, 3]) @ R_true * 1000.0
    # Charger/pin-tip lateral error at H_cam (accounts for TCP-to-tip lever under rotation error)
    L_true_m = float(robot.port_spec.pin_length_m)
    T_rel_chg = np.linalg.inv(T_goal) @ (H_cam @ T_hp_true)
    p_tip_rel_mm = (T_rel_chg[:3, 3] + T_rel_chg[:3, 0] * L_true_m - np.array([L_true_m, 0.0, 0.0])) * 1000.0
    return {
        "placed_ok": bool(placed_ok),
        "lat_err_mm": round(float(math.hypot(eps[1], eps[2])), 3),
        "tip_lat_err_mm": round(float(math.hypot(p_tip_rel_mm[1], p_tip_rel_mm[2])), 3),
        "eps_true": np.round(eps, 3).tolist(),
        "nat_lat_err_mm": round(float(math.hypot(eps_nat[1], eps_nat[2])), 3),
        "ax_err_mm": round(float(abs(eps[0])), 3),
        "ang_err_deg": round(float(math.degrees(np.linalg.norm(eps[3:6]) / float(ROT_LEVER_MM))), 3),
        "grasp_cal_err_mm": round(float(np.linalg.norm(D_hp[:3, 3]) * 1000.0), 3),
        "grasp_cal_err_deg": round(_rot_deg(D_hp[:3, :3]), 3),
        "port_bbox_lat_mm": round(float(math.hypot(dp_bbox[1], dp_bbox[2])), 3),
        "pin_bbox_center_mm": _pin_bbox_center_mm(robot.port_spec),
        "pin_length_mm": round(L_true_m * 1000.0, 2),
    }


# ---------------------------------------------------------------------------------------------------------------
# Workers
# ---------------------------------------------------------------------------------------------------------------
_WCTX: dict = {}


def _init_worker(root_s: str, suite: str, ctrl_specs: list[str], T_hp_nom: list, steps: int, u_cap: float, clearance_mm: float | None, vk_icd: str | None, diag_only: bool) -> None:
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(root_s).resolve()
    sys.path.insert(0, str(root / "third_party/ManiSkill/world_model/src"))
    sys.path.insert(0, str(root))
    from blindins.cam_goal import D405NoiseCfg, configure_vulkan_icd

    configure_vulkan_icd(root, vk_icd)
    from blindins.unseen_shapes import register_unseen_4pin_shapes

    if suite == "unseen_f":
        register_unseen_4pin_shapes()
    elif suite == "unseen_g":
        register_unseen_4pin_shapes(n_4pin=0)
    _WCTX["controllers"] = [] if diag_only else _load_controllers(ctrl_specs, root)
    if any(k == "external" for _n, _c, k in _WCTX["controllers"]):  # baselines: close policy processes at worker exit
        import multiprocessing.util as _mpu

        _mpu.Finalize(None, lambda: [c.close() for _n, c, k in _WCTX["controllers"] if k == "external"], exitpriority=10)
    _WCTX["noise_cfg"] = D405NoiseCfg(enabled=True)
    _WCTX["T_hp_nom"] = np.asarray(T_hp_nom, dtype=np.float64)
    _WCTX["steps"] = int(steps)
    _WCTX["u_cap"] = float(u_cap)
    _WCTX["clearance_m"] = None if clearance_mm is None else float(clearance_mm) / 1000.0
    _WCTX["diag_only"] = bool(diag_only)


def _fail_rec(ep: dict, stage: str, reason: str, err: dict | None) -> dict:
    return {
        "ep_id": ep["ep_id"], "group": ep["group"], "port": ep["port"], "cluster_id": ep["cluster_id"],
        "stage": stage, "reason": reason, "inj_mm": ep["inj_mm"], "err": err, "roll": {},
    }


def _worker_job(job: tuple[str, list[dict]]) -> list[tuple[int, dict]]:
    from blindins.cam_goal import place_at_cam_preinsert
    from blindins.core import clone_state_dict
    from blindins.unseen_shapes import set_socket_clearance_m
    from wm.env.robot import Robot

    port, ep_list = job
    controllers = _WCTX["controllers"]
    T_hp_nom = _WCTX["T_hp_nom"]
    clearance_m = _WCTX["clearance_m"]
    out: list[tuple[int, dict]] = []
    robot = None
    try:
        robot = Robot(port)
        if clearance_m is not None:
            set_socket_clearance_m(robot, float(clearance_m))
        for ep in ep_list:
            p_idx = int(ep["plan_idx"])
            try:
                robot.reset(int(ep["ep_seed"]), float(ep["pitch_deg"]), float(ep["grasp_pos_m"]))
                if clearance_m is not None:
                    if (
                        abs(float(robot.base.port_spec.clearance_m) - float(clearance_m)) > 1e-9
                        or abs(float(robot.port_spec.clearance_m) - float(clearance_m)) > 1e-9
                    ):
                        raise RuntimeError(
                            f"Clearance drift after reset: expected {clearance_m}, "
                            f"got base={robot.base.port_spec.clearance_m}, robot={robot.port_spec.clearance_m}"
                        )
                rng_cam = np.random.default_rng(int(ep["cam_seed"]))
                est = run_cadfree_port_perception(robot, T_hp_nom, rng_cam, noise_cfg=_WCTX["noise_cfg"])
                if not est.get("ok"):
                    st = str(est.get("stage", "failed"))
                    out.append((p_idx, _fail_rec(ep, st, str(est.get("reason", st)), None)))
                    continue
                H_cam_nat = np.asarray(est["H_star_cam"], dtype=np.float64)
                R_cam = np.asarray(est["R_cam"], dtype=np.float64)
                axis_cam = np.asarray(est["axis_cam"], dtype=np.float64)
                H_cam = H_cam_nat.copy()
                dy_mm, dz_mm = ep["inj_yz_mm"]
                H_cam[:3, 3] += (R_cam[:, 1] * dy_mm + R_cam[:, 2] * dz_mm) / 1000.0

                ok_place, hover_err_mm = place_at_cam_preinsert(
                    robot, H_cam, axis_cam,
                    pin_length_m=L_HOVER_NOM_MM / 1000.0, hover_gap_m=HOVER_GAP_MM / 1000.0, approach_gap_m=APPROACH_GAP_MM / 1000.0,
                )
                if not ok_place:
                    err = _posthoc_error(robot, est, H_cam, H_cam_nat, T_hp_nom, placed_ok=False)
                    out.append((p_idx, _fail_rec(ep, "place_fail", "place_fail", err)))
                    continue

                snap = clone_state_dict(robot.env.unwrapped.get_state_dict())
                ep_rng_seed = ((int(ep["ep_seed"]) * 1000003) ^ (int(ep["cam_seed"]) * 9176)) & 0x7FFFFFFF
                roll: dict[str, dict] = {}
                for cname, ctrl, ckind in controllers:
                    robot.env.unwrapped.set_state_dict(clone_state_dict(snap))
                    robot.base.agent.controller.reset()
                    roll[cname] = _run_blind_rollout(robot, ctrl, ckind, H_cam, R_cam, _WCTX["steps"], _WCTX["u_cap"], ep_rng_seed)
                robot.env.unwrapped.set_state_dict(clone_state_dict(snap))
                err = _posthoc_error(robot, est, H_cam, H_cam_nat, T_hp_nom, placed_ok=True)
                err["hover_err_mm"] = round(float(hover_err_mm), 3)
                out.append((
                    p_idx,
                    {
                        "ep_id": ep["ep_id"], "group": ep["group"], "port": ep["port"], "cluster_id": ep["cluster_id"],
                        "stage": "ok", "reason": "ok", "inj_mm": ep["inj_mm"], "err": err, "roll": roll,
                    },
                ))
            except Exception as exc:  # noqa: BLE001
                if type(exc).__name__ == "ExternalPolicyError":  # baselines: a broken policy process aborts the run
                    raise
                out.append((p_idx, _fail_rec(ep, "exception", f"{type(exc).__name__}: {exc}", None)))
    finally:
        if robot is not None:
            in_exc = sys.exc_info()[0] is not None
            try:
                robot.env.close()
            except Exception as close_exc:  # noqa: BLE001
                if in_exc:
                    print(f"[WARN] robot.env.close() failed during unwind: {close_exc}", file=sys.stderr, flush=True)
                else:
                    raise
    return out


# ---------------------------------------------------------------------------------------------------------------
# Plan + summary
# ---------------------------------------------------------------------------------------------------------------
def build_v2_plan(
    suite: str,
    root: Path,
    seed: int,
    inject_radius_mm: float,
    grasp_pitch_jitter_deg: float = GRASP_PITCH_JITTER_DEG,
    grasp_pos_jitter_mm: float = GRASP_POS_JITTER_M * 1000.0,
) -> list[dict]:
    from mani_skill.envs.tasks.tabletop.wminsertion_v2 import ports
    from scripts.eval_live_cam import _build_episode_plan

    base = suite[:-4] if suite.endswith("_inj") else suite
    plan = _build_episode_plan(
        suite=base, split_path=root / "data/split.json", episodes_per_grasp=EPISODES_PER_GRASP_BY_SUITE[suite],
        clearances_mm=[0.50], ood_radii_mm=[], seed=int(seed),
    )
    # Physical housing & ManiSkill env validity check (plan-time only, NEVER passed to perception/control):
    # ensure fixed grasp stays strictly inside both housing window and env bounds ([-30, -10] mm, [-60, -20] deg).
    from blindins.core import FIXED_GRASP_PITCH_DEG

    p_lo = float(FIXED_GRASP_PITCH_DEG) - float(grasp_pitch_jitter_deg)
    p_hi = float(FIXED_GRASP_PITCH_DEG) + float(grasp_pitch_jitter_deg)
    if not (-60.0 <= p_lo and p_hi <= -20.0):
        raise ValueError(f"Fixed grasp pitch range [{p_lo:.2f}, {p_hi:.2f}] deg outside env range [-60, -20] deg")
    pos_jitter_m = float(grasp_pos_jitter_mm) / 1000.0
    g_lo = FIXED_GRASP_POS_M - pos_jitter_m
    g_hi = FIXED_GRASP_POS_M + pos_jitter_m
    if not (-0.030 <= g_lo and g_hi <= -0.010):
        raise ValueError(f"Fixed grasp pos range [{g_lo:.4f}, {g_hi:.4f}] m outside env range [-0.030, -0.010] m")
    for sh in sorted({ep["port"] for ep in plan}):
        hx_m = float(ports.get_port_spec(sh).housing_half_size_m[0])
        g_min_m = max(-2.0 * hx_m + 0.008, -0.032)
        g_max_m = -0.008
        if not (g_min_m <= g_lo and g_hi <= g_max_m):
            raise ValueError(f"Fixed grasp [{g_lo:.4f}, {g_hi:.4f}] outside housing window [{g_min_m:.4f}, {g_max_m:.4f}] for {sh}")
    code = SUITE_CODE[suite]
    for ep in plan:
        i = int(ep["plan_idx"])
        # Cluster key for clustered bootstrap CI: grasp ID on dev/test, shape ID on unseen_f/unseen_g
        ep["cluster_id"] = str(ep["port"] if base in ("unseen_f", "unseen_g") else ep["grasp"])
        if suite != base:
            # Independent scenes / camera noise from the natural suite (same grasp groups)
            ep["ep_id"] = ep["ep_id"].replace(base, suite, 1)
            ep["ep_seed"] = int(np.random.default_rng([int(seed), code, i, 1]).integers(1_000_000, 2_000_000_000))
            ep["cam_seed"] = int(np.random.default_rng([int(seed), code, i, 2]).integers(0, 2**32 - 1))
        ep["plan_grasp_ignored"] = [ep.pop("pitch_deg"), ep.pop("grasp_pos_m")]
        ep["pitch_deg"], ep["grasp_pos_m"] = sample_fixed_grasp(
            np.random.default_rng([int(seed), code, i, 3]),
            pitch_jitter_deg=float(grasp_pitch_jitter_deg),
            pos_jitter_m=pos_jitter_m,
        )
        if suite != base:
            rng_i = np.random.default_rng([int(seed), code, i, 4])
            r = float(inject_radius_mm) * math.sqrt(float(rng_i.random()))
            th = ((i % 4) + float(rng_i.random())) * 0.5 * math.pi
            ep["inj_yz_mm"] = [r * math.cos(th), r * math.sin(th)]
        else:
            ep["inj_yz_mm"] = [0.0, 0.0]
        ep["inj_mm"] = round(float(math.hypot(*ep["inj_yz_mm"])), 3)
    return plan


def _wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def _cluster_bootstrap_ci(ok: list[bool], clusters: list[str], seed: int = 20261208, n_boot: int = 2000) -> list[float] | None:
    """Clustered percentile bootstrap 95% CI (resamples grasp/shape clusters with replacement)."""
    by_c: dict[str, tuple[int, int]] = {}
    for o, c in zip(ok, clusters):
        s, n = by_c.get(c, (0, 0))
        by_c[c] = (s + int(o), n + 1)
    if len(by_c) < 2:
        return None
    keys = sorted(by_c)
    s_arr = np.array([by_c[k][0] for k in keys], dtype=np.float64)
    n_arr = np.array([by_c[k][1] for k in keys], dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, len(keys), size=(int(n_boot), len(keys)))
    rates = s_arr[idx].sum(axis=1) / np.maximum(n_arr[idx].sum(axis=1), 1.0)
    return [round(float(np.percentile(rates, 2.5)), 4), round(float(np.percentile(rates, 97.5)), 4)]


def _pct(v: list[float]) -> dict:
    if not v:
        return {"n": 0}
    a = np.asarray(v, dtype=np.float64)
    return {"n": int(a.size), "p50": round(float(np.median(a)), 2), "p90": round(float(np.percentile(a, 90)), 2), "max": round(float(a.max()), 2), "mean": round(float(a.mean()), 2)}


def summarize(recs: list[dict], ctrl_names: list[str]) -> dict:
    errs = [r["err"] for r in recs if r["err"] is not None]
    n_unbinned = len(recs) - len(errs)
    n_place_fail = sum(1 for e in errs if not e.get("placed_ok", True))
    n_exceptions = sum(1 for r in recs if r["stage"] == "exception")
    pin_off = [math.hypot(*e["pin_bbox_center_mm"]) for e in errs]
    rot_train_max_deg = math.degrees(float(EPS_ROT_MM) / float(ROT_LEVER_MM))
    bins_counts = {b: sum(1 for e in errs if lo <= e["lat_err_mm"] < hi) for b, lo, hi in ERR_BINS}
    bins_counts["no_estimate(perception_fail)"] = n_unbinned
    err_summary = {
        "total": len(recs),
        "n_binned": len(errs),
        "n_unbinned_perc_fail": n_unbinned,
        "n_place_fail": n_place_fail,
        "n_exceptions": n_exceptions,
        "stages": dict(Counter(r["stage"] for r in recs)),
        "lat_err_mm": _pct([e["lat_err_mm"] for e in errs]),
        "tip_lat_err_mm": _pct([e["tip_lat_err_mm"] for e in errs if "tip_lat_err_mm" in e]),
        "nat_lat_err_mm": _pct([e["nat_lat_err_mm"] for e in errs]),
        "ax_err_mm": _pct([e["ax_err_mm"] for e in errs]),
        "ang_err_deg": _pct([e["ang_err_deg"] for e in errs]),
        "grasp_cal_err_mm": _pct([e["grasp_cal_err_mm"] for e in errs]),
        "grasp_cal_err_deg": _pct([e["grasp_cal_err_deg"] for e in errs]),
        "pin_bbox_center_offset_mm": _pct(pin_off),
        "hover_err_mm": _pct([e["hover_err_mm"] for e in errs if "hover_err_mm" in e]),
        "lat_err_bins": bins_counts,
        "out_of_train_range": {
            "lat_ge_5mm": sum(1 for e in errs if e["lat_err_mm"] >= float(EPS_LAT_RADIUS_MM)),
            "ax_gt_train": sum(1 for e in errs if e["ax_err_mm"] > float(EPS_AX_MM)),
            "ang_gt_train": sum(1 for e in errs if e["ang_err_deg"] > rot_train_max_deg),
            "any_out_of_range": sum(
                1 for e in errs
                if (e["lat_err_mm"] >= float(EPS_LAT_RADIUS_MM))
                or (e["ax_err_mm"] > float(EPS_AX_MM))
                or (e["ang_err_deg"] > rot_train_max_deg)
            ),
            "train_bounds": {"lat_mm": float(EPS_LAT_RADIUS_MM), "ax_mm": float(EPS_AX_MM), "ang_deg": round(rot_train_max_deg, 2)},
        },
    }
    ctrls = {}
    groups = sorted({r["group"] for r in recs})
    clusters = [str(r.get("cluster_id", r["group"])) for r in recs]
    for c in ctrl_names:
        ok = [bool(r["roll"].get(c, {}).get("strict", False)) for r in recs]
        n, k = len(recs), int(sum(ok))
        g_rates = [float(np.mean([o for o, r in zip(ok, recs) if r["group"] == g])) for g in groups]
        rolls = [r["roll"][c] for r in recs if c in r["roll"]]
        by_bin = {}
        for b, lo, hi in ERR_BINS:
            sub = [o for o, r in zip(ok, recs) if r["err"] is not None and lo <= r["err"]["lat_err_mm"] < hi]
            by_bin[b] = {
                "n": len(sub),
                "rate": round(float(np.mean(sub)), 4) if sub else None,
                "ci95": _wilson(int(sum(sub)), len(sub)),
            }
        by_bin["no_estimate(perception_fail)"] = {
            "n": n_unbinned,
            "rate": 0.0 if n_unbinned > 0 else None,
            "ci95": _wilson(0, n_unbinned),
        }
        ctrls[c] = {
            "total": n,
            "strict": k,
            "micro": round(k / n, 4) if n else 0.0,
            "micro_ci95_wilson": _wilson(k, n),
            "micro_ci95_cluster": _cluster_bootstrap_ci(ok, clusters),
            "macro_by_group": round(float(np.mean(g_rates)), 4) if g_rates else 0.0,
            "by_group": {g: round(r_, 4) for g, r_ in zip(groups, g_rates)},
            "by_err_bin": by_bin,
            "fail_reasons": dict(Counter((r["roll"][c]["reason"] if c in r["roll"] else r["reason"]) for r, o in zip(recs, ok) if not o)),
            "force_n": _pct([x["max_force_n"] for x in rolls]),
            "ik_fails_mean": round(float(np.mean([x["ik_fails"] for x in rolls])), 2) if rolls else None,
            "box_clips_mean": round(float(np.mean([x["box_clips"] for x in rolls])), 2) if rolls else None,
        }
    return {"error_summary": err_summary, "controllers": ctrls}


def main() -> None:
    ap = argparse.ArgumentParser(description="DreamIn v2 0-CAD live evaluation")
    ap.add_argument("--repo-root", default=str(CODE_ROOT))
    ap.add_argument("--suites", nargs="+", choices=VALID_SUITES, required=True)
    ap.add_argument("--ctrl", action="append", default=[], help="name=spec; spec in {straight_push, <ckpt.pt>}")
    ap.add_argument("--t-hp", default="results_v2_cadfree/T_hp_nominal.json")
    ap.add_argument("--inject-radius-mm", type=float, default=5.0)
    ap.add_argument("--clearance-mm", type=float, default=None, help="Optional socket clearance override in mm (e.g. 0.25 or 0.15 for tight-clearance stress test)")
    ap.add_argument("--grasp-pitch-jitter-deg", type=float, default=float(GRASP_PITCH_JITTER_DEG))
    ap.add_argument("--grasp-pos-jitter-mm", type=float, default=float(GRASP_POS_JITTER_M * 1000.0))
    ap.add_argument("--steps", type=int, default=V2_STEPS)
    ap.add_argument("--u-cap", type=float, default=U_CAP)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--vk-icd", default=None)
    ap.add_argument("--limit", type=int, default=0, help="evenly spaced subset of N episodes per suite (smoke only)")
    ap.add_argument("--diag-only", action="store_true", help="perception + hover only, no controllers")
    ap.add_argument("--allow-test", action="store_true", help="required for test / unseen suites (final locked eval only)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.steps < 1 or args.workers < 1 or not (math.isfinite(args.u_cap) and args.u_cap > 0):
        raise ValueError("steps >= 1, workers >= 1, finite u_cap > 0 required")
    if not (math.isfinite(args.inject_radius_mm) and args.inject_radius_mm >= 0):
        raise ValueError("--inject-radius-mm must be finite >= 0")
    if args.clearance_mm is not None and not (math.isfinite(float(args.clearance_mm)) and 0.05 <= float(args.clearance_mm) <= 2.0):
        raise ValueError(f"--clearance-mm must be in [0.05, 2.0], got {args.clearance_mm}")
    if not (math.isfinite(args.grasp_pitch_jitter_deg) and args.grasp_pitch_jitter_deg >= 0):
        raise ValueError("--grasp-pitch-jitter-deg must be finite >= 0")
    if not (math.isfinite(args.grasp_pos_jitter_mm) and args.grasp_pos_jitter_mm >= 0):
        raise ValueError("--grasp-pos-jitter-mm must be finite >= 0")
    if args.diag_only and args.ctrl:
        raise ValueError("--diag-only cannot be combined with --ctrl")
    if not args.diag_only and not args.ctrl:
        raise ValueError("--ctrl required unless --diag-only")
    if any(s not in ("dev", "dev_inj") for s in args.suites) and not args.allow_test:
        raise ValueError("LEAKAGE GUARD: test/unseen suites ALWAYS require --allow-test (including --diag-only)")
    names = [s.split("=", 1)[0].strip() for s in args.ctrl]
    if len(set(names)) != len(names) or any("=" not in s for s in args.ctrl):
        raise ValueError(f"--ctrl must be unique name=spec entries, got {args.ctrl}")

    root = Path(args.repo_root).resolve()
    sys.path.insert(0, str(root / "third_party/ManiSkill/world_model/src"))
    sys.path.insert(0, str(root))
    from blindins.cam_goal import configure_vulkan_icd

    configure_vulkan_icd(root, args.vk_icd)
    thp_p = Path(args.t_hp) if Path(args.t_hp).is_absolute() else root / args.t_hp
    thp = json.loads(thp_p.read_text(encoding="utf-8"))
    if thp.get("protocol") != "dreamin_v2_cadfree_fixed_grasp":
        raise ValueError(f"{thp_p} is not a v2 grasp calibration file")
    T_hp_nom = np.asarray(thp["T_hp"], dtype=np.float64)
    if T_hp_nom.shape != (4, 4) or not np.all(np.isfinite(T_hp_nom)):
        raise ValueError("Invalid T_hp in calibration file")

    all_out = {
        "protocol": "dreamin_v2_cadfree",
        "complete": False,
        "seed": int(args.seed), "steps": int(args.steps), "u_cap_mm": float(args.u_cap),
        "limit": int(args.limit),
        "inject_radius_mm": float(args.inject_radius_mm), "rot_lever_mm": float(ROT_LEVER_MM),
        "clearance_mm": None if args.clearance_mm is None else float(args.clearance_mm),
        "grasp_pitch_jitter_deg": float(args.grasp_pitch_jitter_deg),
        "grasp_pos_jitter_mm": float(args.grasp_pos_jitter_mm),
        "hover": {"L_nom_mm": L_HOVER_NOM_MM, "gap_mm": HOVER_GAP_MM, "approach_gap_mm": APPROACH_GAP_MM},
        "act_scale": ACT_SCALE.tolist(), "box": BOX.tolist(), "t_hp_file": str(thp_p),
        "controllers": args.ctrl, "diag_only": bool(args.diag_only), "suites": {},
    }
    out_p = Path(args.out) if Path(args.out).is_absolute() else root / args.out
    partial_p = out_p.with_suffix(".partial.json")
    t_all = time.time()
    for suite in args.suites:
        t0 = time.time()
        plan = build_v2_plan(
            suite, root, args.seed, args.inject_radius_mm,
            grasp_pitch_jitter_deg=float(args.grasp_pitch_jitter_deg),
            grasp_pos_jitter_mm=float(args.grasp_pos_jitter_mm),
        )
        if args.limit and args.limit < len(plan):
            idx = np.unique(np.linspace(0, len(plan) - 1, int(args.limit)).round().astype(int))
            plan = [plan[i] for i in idx]
            for j, ep in enumerate(plan):
                ep["plan_idx"] = j
        grouped: dict[str, list[dict]] = {}
        for ep in plan:
            grouped.setdefault(ep["port"], []).append(ep)
        chunk = min(5, EPISODES_PER_GRASP_BY_SUITE[suite])
        jobs = [(p, eps[o:o + chunk]) for p, eps in grouped.items() for o in range(0, len(eps), chunk)]
        merged: list[tuple[int, dict]] = []
        ex = concurrent.futures.ProcessPoolExecutor(
            max_workers=min(int(args.workers), len(jobs)), mp_context=mp.get_context("spawn"), initializer=_init_worker,
            initargs=(str(root), suite, args.ctrl, T_hp_nom.tolist(), int(args.steps), float(args.u_cap), args.clearance_mm, args.vk_icd, bool(args.diag_only)),
        )
        try:
            futs = [ex.submit(_worker_job, j) for j in jobs]
            for fut in concurrent.futures.as_completed(futs):
                merged.extend(fut.result())
        except BaseException:
            ex.shutdown(wait=True, cancel_futures=True)
            raise
        else:
            ex.shutdown(wait=True)
        merged.sort(key=lambda kv: kv[0])
        if [kv[0] for kv in merged] != list(range(len(plan))):
            raise RuntimeError(f"Episode index mismatch on {suite}: {len(merged)} vs {len(plan)}")
        recs = [r for _, r in merged]
        if [r["ep_id"] for r in recs] != [ep["ep_id"] for ep in plan]:
            raise RuntimeError(f"ep_id alignment mismatch on {suite}")
        for r, ep in zip(recs, plan):
            r["grasp"] = [round(ep["pitch_deg"], 4), round(ep["grasp_pos_m"], 6)]
        summ = summarize(recs, names)
        n_exc = int(summ["error_summary"]["n_exceptions"])
        if n_exc > max(2, int(0.05 * len(plan))) or (len(plan) > 0 and n_exc >= len(plan)):
            raise RuntimeError(
                f"Systematic episode exceptions on {suite}: {n_exc}/{len(plan)} "
                f"(sample={[r['reason'] for r in recs if r['stage'] == 'exception'][:3]})"
            )
        summ["elapsed_s"] = round(time.time() - t0, 1)
        summ["episodes"] = recs
        all_out["suites"][suite] = summ
        es = summ["error_summary"]
        print(
            f"\n=== {suite} n={len(plan)} stages={es['stages']} {summ['elapsed_s']}s ===\n"
            f"  lat_err={es['lat_err_mm']} tip_lat={es['tip_lat_err_mm']} bins={es['lat_err_bins']}\n"
            f"  nat={es['nat_lat_err_mm']} grasp_cal_mm={es['grasp_cal_err_mm']} out_of_range={es['out_of_train_range']}",
            flush=True,
        )
        for c in names:
            cs = summ["controllers"][c]
            print(
                f"  {c:28s} {cs['micro'] * 100:5.1f}% clCI={cs['micro_ci95_cluster']} f50={cs['force_n'].get('p50')} "
                f"ik={cs['ik_fails_mean']} clip={cs['box_clips_mean']} "
                f"bins={ {b: v['rate'] for b, v in cs['by_err_bin'].items() if v['n'] > 0} }",
                flush=True,
            )
        _atomic_write_json(all_out, partial_p)  # incremental checkpoint; never marks final out_p complete
    all_out["complete"] = True
    all_out["total_elapsed_s"] = round(time.time() - t_all, 1)
    _atomic_write_json(all_out, out_p)
    partial_p.unlink(missing_ok=True)
    print(f"\n[DONE] {out_p} in {all_out['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
