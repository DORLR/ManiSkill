"""PiPER connector-insertion episode in the PiPER cell sim (Handoff 1.2).

Frames (same conventions as DreamIn v2, `wm.sim.geometry`):
  plug frame   origin at the pin roots, +x toward the pin tips (WMInsertion-v2 ports.py).
  goal         plug pose when seated = board * T(0, dy, dz) * Rz(pi) (WMInsertion-v2 env.py:585-590).
  hand         gripper_base * T_GB_PLUG_NOM: the NOMINAL plug frame the robot knows from FK (no grasp jitter).
  H*           hand pose that seats the ACTUAL (jittered) plug: goal * inv(inv(T_nom) * T_act).
  R            port axes: e_x = goal x (insertion direction), e_z = world up made orthogonal (geometry.port_axes).
  x (6)        relative_state(hand, H*, R) * [1000]*3 + [ROT_LEVER_MM]*3, mm and lever-mm.

The observed state is x from the joint READINGS (deadbanded encoders) through FK, as on the real robot; the hidden
compliance deflection is not in it. The success check uses the TRUE plug pose (truth, as v2's diagnosis(_truth_rel)).

Layout (notes/gate_report.md): insertion axis pitched 45 deg below horizontal, plug y horizontal, nominal goal
(hole offset 0) at (0.48, 0.0, 0.12) m in the robot root frame.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict

import numpy as np
import sapien
from scipy.spatial.transform import Rotation as Rot
from transforms3d.quaternions import mat2quat

from piper_sim.cell import TORQUE_STOP_NM, CellParams, PiperCell, ServoConfig, sample_params
from piper_sim.layout import T_GB_PLUG, tilt_rotation

GOAL_P_NOM = np.array([0.48, 0.0, 0.12])
GOAL_PITCH_DOWN_DEG = 45.0
R_GOAL = tilt_rotation(GOAL_PITCH_DOWN_DEG)          # plug frame axes at seat (columns), root frame
Q_NOM = np.array([0.02, 1.61, -1.05, 0.0, 0.30, 0.0])  # IK seed near the seated pose (layout search)
T_GB_PLUG_NOM = T_GB_PLUG                              # nominal grasp: plug x = gb z, pin roots 140 mm out
GRIP_CENTER_PLUG = np.array([-0.010, 0.0, 0.0])        # pitch jitter pivot: finger pads, 10 mm behind the pin roots
SCALE = np.array([1000.0, 1000.0, 1000.0, 17.0, 17.0, 17.0])
SIM_STEPS_PER_ACTION = 5                               # 100 Hz physics, 20 Hz policy
STRICT_DEPTH_MM, STRICT_LAT_MM, STRICT_DEG = 1.25, 2.0, 4.0
FORCE_STOP_N = 14.7


def _T(pose: sapien.Pose) -> np.ndarray:
    return pose.to_transformation_matrix()


def _pose(T: np.ndarray) -> sapien.Pose:
    return sapien.Pose(T[:3, 3], mat2quat(T[:3, :3]))


def port_axes(axis: np.ndarray) -> np.ndarray:
    ex = axis / np.linalg.norm(axis)
    up = np.array([0.0, 0.0, 1.0])
    ez = up - np.dot(up, ex) * ex
    ez /= np.linalg.norm(ez)
    return np.stack([ex, np.cross(ez, ex), ez], axis=1)


def relative_state(H, H_ref, R):
    t = R.T @ (H[:3, 3] - H_ref[:3, 3])
    r = Rot.from_matrix(R.T @ H[:3, :3] @ H_ref[:3, :3].T @ R).as_rotvec()
    return np.concatenate([t, r])


def pose_from_state(q, H_ref, R):
    T = np.eye(4)
    T[:3, 3] = H_ref[:3, 3] + R @ q[:3]
    T[:3, :3] = R @ Rot.from_rotvec(q[3:]).as_matrix() @ R.T @ H_ref[:3, :3]
    return T


_EXTRA_SPECS: dict = {}


def register_port_spec(name: str, spec) -> None:
    """Register an extra connector shape (unseen eval suites). `spec` must offer pin_length_m, pin_boxes,
    housing_box, housing_half_size_m, and work with ports.partition_socket (a WMInsertion-v2 PortSpec-like)."""
    _EXTRA_SPECS[str(name)] = spec


def port_spec(name: str):
    """A-D from WMInsertion-v2 ports.py; extra shapes registered with register_port_spec."""
    from mani_skill.envs.tasks.tabletop.wminsertion_v2 import ports
    if name in ports.PORT_SPECS:
        return ports.PORT_SPECS[name]
    if name in _EXTRA_SPECS:
        return _EXTRA_SPECS[name]
    raise KeyError(f"unknown port {name!r}; register unseen shapes first")


def grasp_transform(dpitch_deg: float, dpos_m: float) -> sapien.Pose:
    """Actual gripper_base -> plug: nominal grasp, the plug shifted dpos_m along its x and pitched dpitch_deg about
    its y axis through the finger-pad centre."""
    c = GRIP_CENTER_PLUG
    Tj = np.eye(4)
    Tj[:3, :3] = Rot.from_euler("y", math.radians(dpitch_deg)).as_matrix()
    Tj[:3, 3] = c - Tj[:3, :3] @ c + np.array([dpos_m, 0.0, 0.0])
    return _pose(_T(T_GB_PLUG_NOM) @ Tj)


@dataclass
class EpisodeSpec:
    port: str
    hole_yz_m: tuple                       # board-local hole offset (dy, dz), from the grasp's episode_seed
    grasp_dpitch_deg: float = 0.0          # U[-2, 2]
    grasp_dpos_m: float = 0.0              # U[-1, 1] mm
    eps: np.ndarray = field(default_factory=lambda: np.zeros(6))   # H* relative to g (mm, lever-mm)
    xg0: np.ndarray = field(default_factory=lambda: np.array([-30.0, 0, 0, 0, 0, 0]))
    u_cap: float = 2.0
    params: CellParams = field(default_factory=CellParams)
    k_ep_n_per_mm: float = 4.5            # target series axial stiffness at the tool, U[3, 6]
    seed: int = 0

    def as_dict(self):
        d = asdict(self)
        d["eps"] = np.asarray(self.eps, float).tolist()
        d["xg0"] = np.asarray(self.xg0, float).tolist()
        return d


class PiperInsertion:
    """One worker's PiPER cell(s): one articulation per port shape (tool boxes differ), the board rebuilt per episode."""

    def __init__(self, servo: ServoConfig | None = None):
        self.servo = servo or ServoConfig()
        self.cells: dict[str, PiperCell] = {}
        self.cell: PiperCell | None = None

    def _cell_for(self, port: str) -> PiperCell:
        if port not in self.cells:
            spec = port_spec(port)
            boxes = [(b.center_m, b.half_size_m) for b in spec.pin_boxes] + [(spec.housing_box.center_m, spec.housing_box.half_size_m)]
            servo = ServoConfig(**{**asdict(self.servo), "finger_width_m": float(min(spec.housing_half_size_m[1], 0.035))})
            self.cells[port] = PiperCell(boxes, T_GB_PLUG_NOM, servo=servo, finger_collision=True)
            self.cells[port]._gb_pin_idx = [l.name for l in self.cells[port].robot.links].index("gripper_base")
        return self.cells[port]

    # ------------------------------------------------------------------ kinematics on the hand frame
    def fk_hand(self, q) -> np.ndarray:
        c = self.cell
        c.pin.compute_forward_kinematics(c._full_q(q))
        return _T(c.pin.get_link_pose(c._gb_pin_idx)) @ self._T_nom

    def ik_hand(self, T_hand: np.ndarray, q_init, max_nfev: int = 60):
        """Joint-limit-bounded IK on the hand (nominal plug) frame. Residual: position (m), rotvec x 0.1 m."""
        from scipy.optimize import least_squares
        lo, hi = self.cell.joint_limits()
        Rt = Rot.from_matrix(T_hand[:3, :3])
        pt = T_hand[:3, 3]

        def res(q):
            T = self.fk_hand(q)
            return np.r_[T[:3, 3] - pt, (Rt.inv() * Rot.from_matrix(T[:3, :3])).as_rotvec() * 0.1]
        q0 = np.clip(np.asarray(q_init, float), lo + 1e-6, hi - 1e-6)
        r = least_squares(res, q0, bounds=(lo, hi), xtol=1e-12, ftol=1e-14, gtol=1e-14, max_nfev=max_nfev, diff_step=1e-4)
        err = float(np.linalg.norm(r.fun))
        return np.asarray(r.x, float), err < 2e-6, err

    def servo_axial_stiffness(self, q, axis) -> float:
        """Cartesian stiffness of the joint servos along `axis` at the hand point: 1 / (n^T J K^-1 J^T n)."""
        eps = 1e-6
        p0 = self.fk_hand(q)[:3, 3]
        J = np.zeros((3, 6))
        for i in range(6):
            dq = np.zeros(6)
            dq[i] = eps
            J[:, i] = (self.fk_hand(q + dq)[:3, 3] - p0) / eps
        C = J @ np.diag(1.0 / np.asarray(self.cell.servo.drive_stiffness)) @ J.T
        n = axis / np.linalg.norm(axis)
        return float(1.0 / (n @ C @ n))

    # ------------------------------------------------------------------ episode
    def reset(self, spec: EpisodeSpec) -> np.ndarray:
        """Build the episode and place the arm at rest at x0 = xg0 - eps. Returns x0 measured from the readings."""
        from mani_skill.envs.tasks.tabletop.wminsertion_v2 import ports
        self.spec = spec
        self.cell = c = self._cell_for(spec.port)
        self.port = port_spec(spec.port)
        self.pin_mm = 1000.0 * self.port.pin_length_m
        self._T_nom = _T(T_GB_PLUG_NOM)
        T_act = grasp_transform(spec.grasp_dpitch_deg, spec.grasp_dpos_m)
        c.joints["c_px_joint"].set_pose_in_parent(T_act * sapien.Pose(q=[1.0, 0, 0, 0]))
        # board: nominal hole (0, 0) seats at GOAL_P_NOM with axes R_GOAL; goal = board * T(0, dy, dz) * Rz(pi)
        T_rz = np.diag([-1.0, -1.0, 1.0, 1.0])
        T_goal_nom = np.eye(4)
        T_goal_nom[:3, :3], T_goal_nom[:3, 3] = R_GOAL, GOAL_P_NOM
        T_board = T_goal_nom @ np.linalg.inv(T_rz)
        dy, dz = spec.hole_yz_m
        T_off = np.eye(4)
        T_off[:3, 3] = [0.0, dy, dz]
        self.T_goal = T_board @ T_off @ T_rz
        c.remove_bodies()
        boxes = [(b.center_m, b.half_size_m) for b in ports.partition_socket(self.port, (dy, dz))]
        c.add_box_body(boxes, _pose(T_board), name="board", kinematic=True)
        self.T_hand_to_plug = np.linalg.inv(self._T_nom) @ _T(T_act)
        self.H_star = self.T_goal @ np.linalg.inv(self.T_hand_to_plug)
        self.R = port_axes(self.T_goal[:3, 0])
        # stiffness: hidden chain k_b in series with the visible servo stiffness k_s along the axis -> k_ep
        q_star, ok, err = self.ik_hand(self.H_star, Q_NOM, max_nfev=300)
        if not ok:
            raise RuntimeError(f"IK failed at the seated pose (residual {err:.2e})")
        k_s = self.servo_axial_stiffness(q_star, self.T_goal[:3, 0])
        k_ep = spec.k_ep_n_per_mm * 1000.0
        if k_s <= k_ep * 1.05:
            raise RuntimeError(f"servo stiffness {k_s / 1000:.1f} N/mm along the axis cannot give k_ep {spec.k_ep_n_per_mm} N/mm")
        params = CellParams(**{**asdict(spec.params), "k_axial": 1.0 / (1.0 / k_ep - 1.0 / k_s)})
        self.k_s = k_s
        c.set_params(params, seed=spec.seed)
        # start pose
        x0 = np.asarray(spec.xg0, float) - np.asarray(spec.eps, float)
        T0 = pose_from_state(x0 / SCALE, self.H_star, self.R)
        q0, ok, err = self.ik_hand(T0, q_star, max_nfev=300)
        if not ok:
            raise RuntimeError(f"IK failed at the start pose (residual {err:.2e})")
        c.reset_joints(q0)
        self.q_cmd = q0.copy()
        self.n_ik_fail = 0
        return self.observe()

    def observe(self) -> np.ndarray:
        """x from the joint readings (what the real robot reports)."""
        return relative_state(self.fk_hand(self.cell.encoders()), self.H_star, self.R) * SCALE

    def true_x(self) -> np.ndarray:
        """x of the actual hand (incl. the hidden compliance); for logs only."""
        T_plug = _T(self.cell.true_tool_pose())
        return relative_state(T_plug @ np.linalg.inv(self.T_hand_to_plug), self.H_star, self.R) * SCALE

    def truth(self) -> dict:
        """Actual plug pose relative to the goal (v2 diagnosis): depth_left, lateral, angle."""
        rel = np.linalg.inv(self.T_goal) @ _T(self.cell.true_tool_pose())
        depth_mm = -1000.0 * rel[0, 3]
        lat_mm = 1000.0 * math.hypot(rel[1, 3], rel[2, 3])
        ang = math.degrees(np.linalg.norm(Rot.from_matrix(rel[:3, :3]).as_rotvec()))
        strict = abs(depth_mm) < STRICT_DEPTH_MM and lat_mm < STRICT_LAT_MM and ang < STRICT_DEG
        return {"depth_left_mm": depth_mm, "lateral_mm": lat_mm, "angle_deg": ang, "strict": bool(strict)}

    def wrench(self, noisy: bool = True) -> np.ndarray:
        """6-axis Bota wrench at the tool point in tool axes (HANDOFF 12.1): the policy's sensor input W_obs (noisy:
        + per-episode offset + per-tick noise) or the noise-free W_true (WM target)."""
        return self.cell.wrench_tool(noisy=noisy)

    def force_port_from(self, w: np.ndarray) -> np.ndarray:
        """Force part of a tool-frame wrench in port axes. Sign: +x = force pushing the plug back out of the board,
        so F_ax >= 0 while pressing."""
        return -(self.R.T @ (self.cell.tool_rotation() @ np.asarray(w[:3], float)))

    def force_port(self, noisy: bool = True) -> np.ndarray:
        return self.force_port_from(self.wrench(noisy=noisy))

    def command(self, cmd_x: np.ndarray) -> bool:
        """Send the commanded pose (x frame) as one 20 Hz joint target. False (and hold) when IK fails."""
        T = pose_from_state(np.asarray(cmd_x, float) / SCALE, self.H_star, self.R)
        q, ok, err = self.ik_hand(T, self.q_cmd)
        lo, hi = self.cell.joint_limits()
        if not ok or np.max(np.abs(q - self.q_cmd)) > 0.25:
            self.n_ik_fail += 1
            return False
        self.q_cmd = q
        self.cell.send_command(q)
        return True

    def hold(self):
        """IK failure: re-send the current reading (the robot holds where it is)."""
        self.q_cmd = self.cell.encoders()
        self.cell.send_command(self.q_cmd)

    def advance(self) -> dict:
        """Run one 50 ms policy period (5 physics ticks). One noisy Bota wrench reading per tick (tool point, tool
        axes); the cell's stops on that reading: |F_ax| or |F_lat| (port axes) > 14.7 N, |torque| > 1.91 N m.
        Returns the tick maxima, the last tick's reading W_obs and the noise-free W_true at the last tick."""
        fmax_ax, fmax_lat, tmax = 0.0, 0.0, 0.0
        f_true_max = 0.0
        f_peak = 0.0     # HANDOFF 13: max over ticks of max(|F_ax|, |F_lat|) of the noise-free force (what the stop tests)
        for _ in range(SIM_STEPS_PER_ACTION):
            self.cell.tick()
            f_clean = self.force_port_from(self.wrench(noisy=False))
            f_peak = max(f_peak, abs(float(f_clean[0])), float(np.hypot(f_clean[1], f_clean[2])))
            w_last = self.wrench(noisy=True)
            f_last = self.force_port_from(w_last)
            fmax_ax = max(fmax_ax, abs(float(f_last[0])))
            fmax_lat = max(fmax_lat, float(np.hypot(f_last[1], f_last[2])))
            tmax = max(tmax, float(np.linalg.norm(w_last[3:])))
            f_true_max = max(f_true_max, float(np.linalg.norm(self.cell.last_force)))
        w_true = self.wrench(noisy=False)
        stop_force = bool(fmax_ax > FORCE_STOP_N or fmax_lat > FORCE_STOP_N)
        stop_torque = bool(tmax > TORQUE_STOP_NM)
        return {"f_ax": float(f_last[0]), "f_lat": float(np.hypot(f_last[1], f_last[2])),
                "f_true_ax": float(self.force_port_from(w_true)[0]),
                "f_true_mag": float(np.linalg.norm(w_true[:3])),     # noise-free |F| at the last tick (reward)
                "w_obs": w_last.copy(), "w_true": w_true.copy(),
                "fmax_ax": fmax_ax, "fmax_lat": fmax_lat, "tmax": tmax, "f_true_max": f_true_max,
                "f_peak": f_peak,
                "stop_force": stop_force, "stop_torque": stop_torque, "stop": stop_force or stop_torque}


def sample_episode_spec(rng: np.random.Generator, port: str, hole_yz_m, eps: np.ndarray, u_cap: float,
                        xg0: np.ndarray | None = None, seed: int | None = None) -> EpisodeSpec:
    """Handoff 1.1/1.2 per-episode randomisation: start box, grasp jitter, cell parameters, k_ep."""
    if xg0 is None:
        xg0 = np.array([rng.uniform(-35.0, -25.0), rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0), 0.0, 0.0, 0.0])
    return EpisodeSpec(
        port=port, hole_yz_m=tuple(float(v) for v in hole_yz_m),
        grasp_dpitch_deg=float(rng.uniform(-2.0, 2.0)), grasp_dpos_m=float(rng.uniform(-0.001, 0.001)),
        eps=np.asarray(eps, float), xg0=np.asarray(xg0, float), u_cap=float(u_cap),
        params=sample_params(rng), k_ep_n_per_mm=float(rng.uniform(3.0, 6.0)),
        seed=int(rng.integers(0, 2**31 - 1) if seed is None else seed),
    )
