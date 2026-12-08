"""DreamIn v2 shared simulation helpers (training / spiral tuning / smoke tests).

Single source for:
  - `DiskErrorSampler`: training offset distribution (area-uniform lateral disk of radius
    `EPS_LAT_RADIUS_MM`, 4-quadrant balanced; uniform axial `+-EPS_AX_MM`; isotropic 3D rotation
    vector with uniform magnitude in `[0, EPS_ROT_MM]` at `ROT_LEVER_MM`, i.e., `<= ~2.53 deg` total tilt).
  - Fixed repeatable grasp + small jitter (`sample_fixed_grasp`), and its WM condition vector.
  - Far-standoff offset placement in the true H* frame matching the 0-CAD live hover geometry
    (policy-frame start `xg0[0] = XG0_AXIAL_MM = -35 mm`, true tip gap `35 - L + eps[0]` in `[13.5, 22.5] mm`).
"""
from __future__ import annotations

import math
import operator

import numpy as np
import torch

from blindins.core import (
    EPS_AX_MM,
    EPS_LAT_RADIUS_MM,
    EPS_ROT_MM,
    FIXED_GRASP_PITCH_DEG,
    FIXED_GRASP_POS_M,
    GRASP_PITCH_JITTER_DEG,
    GRASP_POS_JITTER_M,
    ROT_LEVER_MM,
    XG0_AXIAL_MM,
)

V2_TRUE_GAP_MIN_MM = 5.0   # Safety floor for the true tip gap of a placed start (never starts in contact)
V2_TRUE_GAP_MAX_MM = 30.0  # Safety ceiling (well inside BOX[0] and the free-space reach of the arm)


class DiskErrorSampler:
    """Training-time offset sampler `eps` (H* relative to the policy frame g), all units mm.

    eps[0]   ~ U(-EPS_AX_MM, EPS_AX_MM)
    eps[1:3] ~ area-uniform disk of radius EPS_LAT_RADIUS_MM with balanced quadrant assignment
    eps[3:6] ~ isotropic 3D direction on S^2 with magnitude U(0, EPS_ROT_MM) (rotvec x ROT_LEVER_MM)
    """

    def __init__(
        self,
        device: torch.device | str = "cpu",
        lat_radius_mm: float = EPS_LAT_RADIUS_MM,
        ax_mm: float = EPS_AX_MM,
        rot_mm: float = EPS_ROT_MM,
    ):
        for name, v in (("lat_radius_mm", lat_radius_mm), ("ax_mm", ax_mm), ("rot_mm", rot_mm)):
            if not (math.isfinite(float(v)) and float(v) >= 0.0):
                raise ValueError(f"{name} must be finite >= 0, got {v}")
        self.device = torch.device(device)
        self.lat_radius_mm = float(lat_radius_mm)
        self.ax_mm = float(ax_mm)
        self.rot_mm = float(rot_mm)

    def describe(self) -> dict:
        return {
            "kind": "area_uniform_lateral_disk_4quad",
            "lat_radius_mm": self.lat_radius_mm,
            "ax_half_range_mm": self.ax_mm,
            "rot_kind": "uniform_radius_sphere_3d",
            "rot_max_norm_mm_at_lever": self.rot_mm,
            "rot_max_deg_at_lever": round(math.degrees(self.rot_mm / float(ROT_LEVER_MM)), 2),
            "rot_lever_mm": float(ROT_LEVER_MM),
        }

    def sample_torch(self, port_assign: torch.Tensor, quad_assign: torch.Tensor | None = None) -> torch.Tensor:
        """Return `(B, 6)` float32 eps. `port_assign` only sets the batch size (distribution is port-agnostic)."""
        if port_assign.ndim != 1:
            raise ValueError(f"port_assign must be 1D, got shape={tuple(port_assign.shape)}")
        B = int(port_assign.shape[0])
        if B == 0:
            return torch.empty((0, 6), dtype=torch.float32, device=self.device)
        if quad_assign is not None:
            if quad_assign.ndim != 1 or int(quad_assign.shape[0]) != B or quad_assign.is_floating_point():
                raise ValueError("quad_assign must be a 1D integer tensor of length B")
            q = torch.remainder(quad_assign.to(self.device), 4).to(torch.float32)
        else:
            q0 = int(torch.randint(0, 4, (), device=self.device).item())
            q = torch.remainder(torch.randperm(B, device=self.device) + q0, 4).to(torch.float32)
        r = self.lat_radius_mm * torch.sqrt(torch.rand((B,), device=self.device))
        th = (q + torch.rand((B,), device=self.device)) * (0.5 * math.pi)
        # Isotropic 3D rotation vector with uniform magnitude in [0, rot_mm] (never exceeds 4 deg strict limit)
        u_dir = torch.randn((B, 3), device=self.device)
        u_norm = torch.linalg.norm(u_dir, dim=-1, keepdim=True)
        fallback = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32, device=self.device)
        u_unit = torch.where(u_norm > 1e-8, u_dir / u_norm.clamp(min=1e-8), fallback)
        r_rot = torch.rand((B, 1), device=self.device) * self.rot_mm
        out = torch.empty((B, 6), dtype=torch.float32, device=self.device)
        out[:, 0] = (torch.rand((B,), device=self.device) * 2.0 - 1.0) * self.ax_mm
        out[:, 1] = r * torch.cos(th)
        out[:, 2] = r * torch.sin(th)
        out[:, 3:] = u_unit * r_rot
        return out

    def sample_np(self, port_id: int, rng: np.random.Generator, quad_id: int | None = None) -> np.ndarray:
        """Return one `(6,)` float64 eps for real PhysX collection workers (port-agnostic distribution)."""
        if isinstance(port_id, bool):
            raise ValueError("port_id must be an integer, not bool")
        operator.index(port_id)
        if quad_id is None:
            q = int(rng.integers(0, 4))
        else:
            if isinstance(quad_id, bool):
                raise ValueError("quad_id must be an integer, not bool")
            q = operator.index(quad_id) % 4
        r = self.lat_radius_mm * math.sqrt(float(rng.random()))
        th = (q + float(rng.random())) * (0.5 * math.pi)
        u_dir = rng.standard_normal(3)
        u_norm = float(np.linalg.norm(u_dir))
        u_unit = (u_dir / u_norm) if u_norm > 1e-8 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        r_rot = float(rng.random()) * self.rot_mm
        eps = np.empty(6, dtype=np.float64)
        eps[0] = float(rng.uniform(-1.0, 1.0)) * self.ax_mm
        eps[1] = r * math.cos(th)
        eps[2] = r * math.sin(th)
        eps[3:] = u_unit * r_rot
        return eps


def sample_fixed_grasp(
    rng: np.random.Generator,
    pitch_jitter_deg: float = GRASP_PITCH_JITTER_DEG,
    pos_jitter_m: float = GRASP_POS_JITTER_M,
) -> tuple[float, float]:
    """Fixed repeatable grasp `(pitch_deg, grasp_pos_m)` plus uniform calibration jitter."""
    pitch = FIXED_GRASP_PITCH_DEG + float(rng.uniform(-1.0, 1.0)) * float(pitch_jitter_deg)
    pos = FIXED_GRASP_POS_M + float(rng.uniform(-1.0, 1.0)) * float(pos_jitter_m)
    return float(pitch), float(pos)


def grasp_cond(port_id: int, pitch_deg: float, grasp_pos_m: float) -> np.ndarray:
    """WM condition vector (training-only privileged): port one-hot (4) + grasp_pos*100 + pitch/45 (same as v1)."""
    pid = operator.index(port_id)
    if not (0 <= pid < 4):
        raise ValueError(f"port_id must be in [0, 3], got {pid}")
    cond = np.zeros(6, dtype=np.float32)
    cond[pid] = 1.0
    cond[4] = float(grasp_pos_m) * 100.0
    cond[5] = float(pitch_deg) / 45.0
    return cond


def v2_true_gap_mm(L_mm: float, eps_ax_mm: float) -> float:
    """True tip gap of the policy-frame start `xg0[0] = XG0_AXIAL_MM` under axial offset eps[0]."""
    gap = (-float(XG0_AXIAL_MM) - float(L_mm)) + float(eps_ax_mm)
    if not (math.isfinite(gap) and V2_TRUE_GAP_MIN_MM <= gap <= V2_TRUE_GAP_MAX_MM):
        raise ValueError(
            f"v2_true_gap_mm out of safe free-space bounds [{V2_TRUE_GAP_MIN_MM}, {V2_TRUE_GAP_MAX_MM}] mm: "
            f"L_mm={L_mm}, eps_ax_mm={eps_ax_mm} -> gap={gap}"
        )
    return float(gap)


def is_place_ok(stage: str) -> bool:
    """True when `place_with_offset_v2` reached the requested standoff (primary or kinematic fallback)."""
    return stage in ("ok", "ok_fallback")


def _sapien_pose_T(pose) -> np.ndarray:
    from wm.sim.geometry import pose_to_T

    p = pose.p.detach().cpu().numpy() if hasattr(pose.p, "detach") else np.asarray(pose.p)
    q = pose.q.detach().cpu().numpy() if hasattr(pose.q, "detach") else np.asarray(pose.q)
    return pose_to_T(np.asarray(p, dtype=np.float64).reshape(-1, 3)[0], np.asarray(q, dtype=np.float64).reshape(-1, 4)[0])


def setup_standoff_v2(robot, axis: np.ndarray) -> tuple[np.ndarray | None, object | None, str]:
    """TRAINING / TUNING ONLY (NEVER called in deployment/eval): compute exact analytic `H*` and move to standoff.

    Must be called immediately after `robot.reset(seed, pitch_deg, grasp_pos_m)` before any contact:
      1. Computes exact zero-slip `H_star = T_goal @ inv(T_hp0)` from the fresh reset (matches `Expert` to
         0.15-0.36 mm / <0.03 deg without Expert's 800-step timeout failures on the fixed grasp).
      2. Lifts vertically off the tabletop in free air, then moves via corridor-verified `place_at_cam_preinsert`
         to the aligned `Explorer` standoff and records `ex.q_back = robot.qpos().copy()` directly.
    Returns `(H_star, ex, "ok")` on success or `(None, None, reason)` on failure.
    """
    from blindins.cam_goal import _build_fixed_overview_tcp_pose, place_at_cam_preinsert, robust_kinematic_move
    from wm.collect.explore import BACK_GAP_M, Explorer

    axis_arr = np.asarray(axis, dtype=np.float64)
    T_hp0 = np.linalg.inv(robot.hand_pose()) @ _sapien_pose_T(robot.base.charger.pose)
    T_goal = _sapien_pose_T(robot.base.goal_pose)
    H_star = T_goal @ np.linalg.inv(T_hp0)

    # Free-air vertical lift off tabletop (identical to live 0-CAD eval lift)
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
        T_rel = T_lift.copy()
        T_rel[:3, :3] = _build_fixed_overview_tcp_pose((0.0, 0.0, 0.0), pitch_down_deg=45.0, yaw_deg=yaw_h0)[:3, :3]
        robust_kinematic_move(
            robot, T_rel, max_lin=0.0025, max_ang_deg=1.5, settle_steps=45, tol_m=0.010, tol_deg=4.0, fk_trim_iters=0, allow_rrt=False
        )
    if float(robot.hand_pose()[2, 3]) < 0.10:
        return None, None, "lift_fail"

    L_m = float(robot.port_spec.pin_length_m)
    ok_p, _ = place_at_cam_preinsert(
        robot, H_star, axis_arr, pin_length_m=L_m, hover_gap_m=float(BACK_GAP_M), approach_gap_m=float(BACK_GAP_M) + 0.015
    )
    if not ok_p:
        return None, None, "standoff_move_fail"
    # We are already settled on the corridor-verified aligned standoff pose (`H_star - axis*(L + BACK_GAP_M)`).
    # Record `ex.q_back` directly rather than calling `ex.remember_standoff()`'s redundant `robot.move_to(out)`.
    ex = Explorer(robot, H_star, axis_arr)
    ex.q_back = robot.qpos().copy()
    return H_star, ex, "ok"


def place_with_offset_v2(
    robot, ex, H_star: np.ndarray, eps: np.ndarray, L_mm: float, st_standoff: dict | None = None
) -> tuple[str, float]:
    """Place the held plug at the v2 far standoff with lateral/rotational offset `-eps` in the true H* frame.

    Returns `(stage, true_gap_mm)`:
      - `"ok"` when `Explorer.place` succeeds directly;
      - `"ok_fallback"` when the two-waypoint free-air kinematic fallback succeeds (callers may track fallback rate);
      - any other string on placement failure.
    """
    from blindins.cam_goal import robust_kinematic_move
    from blindins.core import clone_state_dict
    from wm.collect.explore import offset_pose

    eps = np.asarray(eps, dtype=np.float64)
    if eps.shape != (6,) or not np.all(np.isfinite(eps)):
        raise ValueError(f"eps must be finite (6,), got {eps}")
    true_gap_mm = v2_true_gap_mm(L_mm, eps[0])
    lat_m = (-eps[1:3] / 1000.0).tolist()
    rot_d = (-np.degrees(eps[3:] / float(ROT_LEVER_MM))).tolist()
    stage = ex.place({"gap_m": true_gap_mm / 1000.0, "lateral_m": lat_m, "rotvec_deg": rot_d})
    if stage == "ok":
        return stage, true_gap_mm
    if st_standoff is not None:
        robot.env.unwrapped.set_state_dict(clone_state_dict(st_standoff))
        robot.base.agent.controller.reset()
    far_back_m = ex.L + max(true_gap_mm / 1000.0 + 0.010, 0.030)
    far_T = offset_pose(H_star, ex.F, -far_back_m, lat_m, rot_d)
    near_T = offset_pose(H_star, ex.F, -(ex.L + true_gap_mm / 1000.0), lat_m, rot_d)
    if robust_kinematic_move(
        robot, far_T, max_lin=0.0015, settle_steps=40, tol_m=0.0015, tol_deg=0.8, fk_trim_iters=2, allow_rrt=False
    ) and robust_kinematic_move(
        robot, near_T, max_lin=0.0012, settle_steps=50, tol_m=0.0010, tol_deg=0.6, fk_trim_iters=3, allow_rrt=False
    ):
        return "ok_fallback", true_gap_mm
    return str(stage), true_gap_mm
