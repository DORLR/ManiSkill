"""PiPER cell physics: arm + Bota stack + gripper holding a tool body, PhysX (sapien 3.0.0b1, CPU).

Realisation of Handoff 1.1 (engineering choices; validated by sim replicas of Ramy's recordings, see
piper_sim/validation/run_gate.py and notes/gate_report.md):

* Command path, per 10 ms control tick (BRAID `Arm.send`, braid/agents/embodiment/arms/arm.py:252-268):
  a joint target arrives at 20 Hz; each tick sends start + share * (target - start), share =
  min((due - stamp) / interval, 1), start = the previous command's target, interval = 50 ms.
* Transport delay: the servo receives the sent stream delayed by `delay_s` (linear interpolation of the sent
  stream at t - delay; exact for the piecewise-linear stream, so physics can stay at 100 Hz).
* Servo: the PhysX joint drive tracks the received target r (visible servo compliance from its stiffness).
* Reported joint positions ("stick-slip"): the reading holds until the joint is theta (~1.5 mrad) away, then
  jumps J ~ U[1.3, 2.0] mrad toward it (free-motion records: readings stand still, then jump 1.3-2.0 mrad after
  |err| ~1.5 mrad). Placed on the reading, not on the motion, because in the presses the force follows the sent
  target (R^2 0.84) better than the reading (0.60), and falls from 8.5 to 3.7 N while the reading stays frozen
  when the target backs off 0.3 mm (table_force_check, until 5 N) - impossible if the joint itself were stuck.
* Compliance behind the encoders: the tool body hangs on a 6-DoF spring chain (3 prismatic + 3 revolute joint
  drives) under gripper_base. Its axial stiffness is the episode's k (U[3, 6] N/mm); the encoders do not see
  this deflection (Ramy's presses: FK keeps advancing 1.5-2.3 mm into a rigid table at 8-11 N).
* Gravity is off on all bodies (the arm firmware holds its own weight; a constant payload sag is removed by the
  one-time teach calibration on the real cell).
* Force: contact impulse / dt on the tool-side bodies (gripper, fingers, camera box, tool) from everything else
  over the last physics step, as the Bota between flange and gripper would read it, plus Gaussian noise.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
import os

import numpy as np
import sapien
import sapien.physx as physx

URDF = Path(__file__).resolve().parent / "assets" / "piper_cell_sim.urdf"
ARM_JOINTS = [f"joint{i}" for i in range(1, 7)]
TOOL_SIDE_LINKS = {"gripper_base", "link7", "link8", "wrist_camera", "bota_upper_adapter"}
CHAIN = [("c_px", "prismatic", 0), ("c_py", "prismatic", 1), ("c_pz", "prismatic", 2),
         ("c_rx", "revolute", 0), ("c_ry", "revolute", 1), ("c_rz", "revolute", 2)]
TOOL_LINK = "wm_tool"
# Joint frame rotations taking the joint's x axis onto the tool frame's x/y/z axis.
_AXIS_Q = [np.array([1.0, 0, 0, 0]), np.array([np.sqrt(0.5), 0, 0, np.sqrt(0.5)]),
           np.array([np.sqrt(0.5), 0, -np.sqrt(0.5), 0])]


@dataclass
class CellParams:
    """Per-episode physical parameters (Handoff 1.1 ranges)."""
    delay_s: float = 0.020               # transport delay on top of the 50 ms interpolation; episodes draw U[0, 40] ms (DELAY_RANGE)
    k_axial: float = 4440.0              # N/m behind the encoders along tool x, U[3, 6] N/mm
    k_lateral: float = 4440.0            # N/m along tool y, z (no real data; same range, independent draw)
    k_rot: float = 60.0                  # N m/rad about tool axes (no real data; log-U[20, 200])
    stick_theta: list = field(default_factory=lambda: [1.5e-3] * 6)   # rad
    # per-joint jump centre (rad): medians of the free-motion records (rev_data/stick.py: 1.52, 1.33, 1.47, 1.88,
    # 1.83, 2.00 mrad); each jump ~ U[centre - 0.15, centre + 0.15] mrad
    stick_jump: list = field(default_factory=lambda: [1.52e-3, 1.33e-3, 1.47e-3, 1.88e-3, 1.83e-3, 2.00e-3])
    stick_jump_halfwidth: float = 0.15e-3
    bota_sigma: float = 0.25             # N, U[0.1, 0.4]
    # HANDOFF 12.1: per-episode constant sensor offset (tool frame). Force U[-0.41, 0.41] N per axis (Ramy's measured
    # offsets); torque U[-0.026, 0.026] N m per axis = the torque counterpart in the same records (piper_cell_bota.yaml
    # tare comment: streamed free-air per-move medians 0.344-0.413 N and 0.0211-0.0258 N m).
    bota_offset: list = field(default_factory=lambda: [0.0] * 6)
    # HANDOFF 17: per-joint servo dead zone (rad). None = off (the cell before Section 17, bit-identical). When set,
    # joint j HOLDS while |received target_j - q_j| < dead_zone[j] and MOVES TO ITS TARGET once the error exceeds it
    # (tracks the target until within DZ_ARRIVE x dead_zone[j], then holds there).
    dead_zone: list | None = None
    # HANDOFF 17 fit variant: False -> the reported reading is the true joint position (no stick-slip on the reading;
    # the dead zone above then makes the hold-and-jump). True (default) = the reading model fitted at the 12-14 gate.
    reading_stick: bool = True
    # HANDOFF 17-P: per-episode torque noise std (Mx, My, Mz) in N m, drawn on its own. None = BOTA_SIGMA_M_PER_F x
    # bota_sigma on every axis (the cell before 17-P).
    bota_sigma_m: list | None = None


# HANDOFF 12.1 sensor model of the 6-axis Bota wrench at the tool point (Ramy's cell reports the wrench there, in
# the tool link's axes: braid force_sensor._at_tool). Torque noise sigma_M = BOTA_SIGMA_M_PER_F * sigma_F: ratio of the
# 75 still-tare spreads in piper_cell_bota.yaml (p50 0.0053 N m / 0.139 N = 0.038 m).
BOTA_SIGMA_M_PER_F = 0.038           # m
BOTA_OFFSET_F_N = 0.41
BOTA_OFFSET_M_NM = 0.026
TORQUE_STOP_NM = 1.91                # cell torque_hard_stop_nm (piper_cell_bota.yaml), |torque| at the tool point
WRENCH_LINK = "tool"                 # Ramy's tool point (rigid, upstream of the hidden compliance chain)

DELAY_RANGE_HANDOFF = (0.045, 0.125)   # Handoff 1.1 original (superseded)
DELAY_RANGE = (0.0, 0.040)              # Qingxin 2026-12-14: U[0,40] ms after the replica fit (notes/gate_report.md)


# HANDOFF 17 sim arm (prepare only; fitted by piper_sim/validation/probe_fit.py on data/real_probe_2026-12-15).
# Switched on by PIPER_SIM17=1 in the environment (read at import; spawned workers inherit it): episodes then draw the
# delay from DELAY_RANGE_S17 and a per-joint dead zone theta_j ~ U[DEAD_ZONE_RANGE_S17[0][j], [1][j]]. Off (default):
# the cell and every random draw are exactly as before.
SIM17 = os.environ.get("PIPER_SIM17", "0") == "1"
DZ_ARRIVE = 0.1   # "arrived at the target" = within 0.1 x theta (implementation tolerance, not fitted)
# First fit (notes/REPORT_s17_prepare.md): theta_j = U[0.7, 0.9] x the cell file floor
# [2.62, 1.91, 1.84, 1.99, 2.49, 2.31] mrad, delay U[10, 30] ms, reading = the true joint. READING_STICK_S17 = False
# drops the 12-14 stick-slip reading: an OPEN DESIGN QUESTION for Qingxin (set it True to keep the old reading).
_FLOOR_RAD = np.array([2.62, 1.91, 1.84, 1.99, 2.49, 2.31]) * 1e-3
DELAY_RANGE_S17 = (0.010, 0.030)
# HANDOFF 17-P per-joint refit (coordinate descent on the 58-row score; results_piper_s17/cd_perjoint.json): best
# s = [0.3, 0.6, 0.8, 0.8, 0.8, 0.8], delay 20 ms; sim range per joint = best s_j +- 0.1 (acceptance 40/58).
_DZ_S_LO = np.array([0.2, 0.5, 0.7, 0.7, 0.7, 0.7])
_DZ_S_HI = np.array([0.4, 0.7, 0.9, 0.9, 0.9, 0.9])
DEAD_ZONE_RANGE_S17 = ((_DZ_S_LO * _FLOOR_RAD).tolist(), (_DZ_S_HI * _FLOOR_RAD).tolist())
READING_STICK_S17 = False
# HANDOFF 17-P sensor noise from the real cell (2026-12-15; measured range widened by 25 % of its width per side):
# sigma_F ~ U[0.04, 0.34] N; torque sigma about tool x, y ~ U[0.012, 0.019] N m (one draw, both axes) and about tool z
# ~ U[0.0016, 0.0021] N m, drawn on their own. Offsets unchanged. Same law in blindins.core.sample_wrench_sensor.
BOTA_SIGMA_F_RANGE_S17 = (0.04, 0.34)
BOTA_SIGMA_MXY_RANGE_S17 = (0.012, 0.019)
BOTA_SIGMA_MZ_RANGE_S17 = (0.0016, 0.0021)


def sample_params(rng: np.random.Generator, delay_range=None, dead_zone_range=None) -> CellParams:
    """Per-episode draw. delay_range None -> DELAY_RANGE (DELAY_RANGE_S17 with PIPER_SIM17=1); dead_zone_range None
    -> off (DEAD_ZONE_RANGE_S17 with PIPER_SIM17=1). The dead-zone draw comes last; with the switch off nothing changes (with it on, later draws of the
    caller, e.g. sample_episode_spec k_ep, shift)."""
    if delay_range is None:
        delay_range = DELAY_RANGE_S17 if SIM17 else DELAY_RANGE
    if dead_zone_range is None and SIM17:
        dead_zone_range = DEAD_ZONE_RANGE_S17
    p = CellParams(
        delay_s=float(rng.uniform(*delay_range)),
        k_axial=float(rng.uniform(3000.0, 6000.0)),
        k_lateral=float(rng.uniform(3000.0, 6000.0)),
        k_rot=float(np.exp(rng.uniform(np.log(20.0), np.log(200.0)))),
        stick_theta=list(rng.uniform(1.2e-3, 1.5e-3, 6)),
        bota_sigma=float(rng.uniform(*(BOTA_SIGMA_F_RANGE_S17 if SIM17 else (0.1, 0.4)))),
        bota_offset=list(np.r_[rng.uniform(-BOTA_OFFSET_F_N, BOTA_OFFSET_F_N, 3),
                               rng.uniform(-BOTA_OFFSET_M_NM, BOTA_OFFSET_M_NM, 3)]),
    )
    if dead_zone_range is not None:
        p.dead_zone = list(rng.uniform(np.asarray(dead_zone_range[0], float), np.asarray(dead_zone_range[1], float)))
    if SIM17:
        p.reading_stick = READING_STICK_S17
        mxy = float(rng.uniform(*BOTA_SIGMA_MXY_RANGE_S17))
        p.bota_sigma_m = [mxy, mxy, float(rng.uniform(*BOTA_SIGMA_MZ_RANGE_S17))]
    return p


@dataclass
class ServoConfig:
    """Joint drive of the motor set-point (visible servo stiffness) and integration settings."""
    sim_hz: int = 100
    interp_s: float = 0.05               # BRAID Arm.send interpolation interval (20 Hz stream)
    drive_stiffness: tuple = (6000.0, 6000.0, 6000.0, 1600.0, 1600.0, 800.0)   # N m/rad
    drive_damping: tuple = (85.0, 85.0, 85.0, 17.0, 17.0, 8.5)
    drive_force_limit: float = 200.0
    chain_link_mass: float = 0.02
    chain_damping_ratio: float = 0.7
    finger_width_m: float = 0.035        # each finger joint (0..0.035)
    solver_position_iterations: int = 64


class PiperCell:
    """One PiPER articulation with a tool body on a compliant chain, plus static/kinematic scene bodies."""

    def __init__(self, tool_boxes, T_gb_tool: sapien.Pose, servo: ServoConfig | None = None,
                 tool_density: float = 1200.0, finger_collision: bool = True):
        """tool_boxes: list of (center_xyz, half_size_xyz) in the tool frame.
        T_gb_tool: tool frame in gripper_base frame (grasp)."""
        self.servo = servo or ServoConfig()
        self.dt = 1.0 / self.servo.sim_hz
        self.system = physx.PhysxCpuSystem()
        self.scene = sapien.Scene([self.system])
        self.system.timestep = self.dt
        loader = self.scene.create_urdf_loader()
        loader.fix_root_link = True
        loader.disable_self_collisions = True
        builders, _, _ = loader.parse(str(URDF))
        b = builders[0]
        b.disable_self_collisions = True
        parent = next(lb for lb in b.link_builders if lb.name == "gripper_base")
        for i, (name, jtype, axis) in enumerate(CHAIN):
            lb = b.create_link_builder(parent)
            lb.set_name(name)
            lb.set_joint_name(name + "_joint")
            lim = [[-0.02, 0.02]] if jtype == "prismatic" else [[-0.5, 0.5]]
            pose_parent = (T_gb_tool if i == 0 else sapien.Pose()) * sapien.Pose(q=_AXIS_Q[axis])
            lb.set_joint_properties(jtype, lim, pose_parent, sapien.Pose(q=_AXIS_Q[axis]))
            m = self.servo.chain_link_mass
            lb.set_mass_and_inertia(m, sapien.Pose(), [m * 1e-4] * 3)
            parent = lb
        tool = b.create_link_builder(parent)
        tool.set_name(TOOL_LINK)
        tool.set_joint_name(TOOL_LINK + "_fixed")
        tool.set_joint_properties("fixed", [], sapien.Pose(), sapien.Pose())
        mat = physx.PhysxMaterial(0.3, 0.3, 0.0)
        for c, h in tool_boxes:
            tool.add_box_collision(sapien.Pose(list(c)), list(h), material=mat, density=tool_density)
        self.robot = b.build()
        self.robot.name = "piper"
        self.robot.set_solver_position_iterations(self.servo.solver_position_iterations)
        for link in self.robot.links:
            link.disable_gravity = True
        if not finger_collision:
            for link in self.robot.links:
                if link.name in ("link7", "link8"):
                    for shape in link.collision_shapes:
                        shape.set_collision_groups([0, 0, 0, 0])
        self.joints = {j.name: j for j in self.robot.active_joints}
        self.arm_idx = np.array([self._qidx(n) for n in ARM_JOINTS])
        self.chain_idx = np.array([self._qidx(n + "_joint") for n, _, _ in CHAIN])
        self.finger_idx = np.array([self._qidx("joint7"), self._qidx("joint8")])
        self.links = {l.name: l for l in self.robot.links}
        self.tool_link = self.links[TOOL_LINK]
        self.tool_side = set(TOOL_SIDE_LINKS) | {TOOL_LINK} | {c[0] for c in CHAIN}
        self.robot_links = {l.name for l in self.robot.links}
        self.pin = self.robot.create_pinocchio_model()
        self._tool_pin_idx = [l.name for l in self.robot.links].index(TOOL_LINK)
        self.T_gb_tool = T_gb_tool
        self.statics = []
        self.params = CellParams()
        self.rng = np.random.default_rng(0)
        for k, n in enumerate(ARM_JOINTS):
            self.joints[n].set_drive_properties(self.servo.drive_stiffness[k], self.servo.drive_damping[k],
                                                self.servo.drive_force_limit, "force")
        for n in ("joint7", "joint8"):
            self.joints[n].set_drive_properties(2000.0, 50.0, 50.0, "force")
        self.joints["joint7"].set_drive_target(self.servo.finger_width_m)
        self.joints["joint8"].set_drive_target(-self.servo.finger_width_m)

    # ---------------------------------------------------------------- setup
    def _qidx(self, name):
        return [j.name for j in self.robot.active_joints].index(name)

    def add_box_body(self, boxes, pose: sapien.Pose, name="board", kinematic=True, friction=0.3):
        """boxes: (center, half) in the body frame. Rigid (kinematic) body."""
        b = self.scene.create_actor_builder()
        mat = physx.PhysxMaterial(friction, friction, 0.0)
        for c, h in boxes:
            b.add_box_collision(sapien.Pose(list(c)), list(h), material=mat)
        ent = b.build_kinematic(name=name) if kinematic else b.build_static(name=name)
        ent.set_pose(pose)
        self.statics.append(ent)
        return ent

    def remove_bodies(self):
        for e in self.statics:
            self.scene.remove_entity(e)
        self.statics = []

    def set_params(self, params: CellParams, seed: int | None = None):
        self.params = params
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        kx, kl, kr = params.k_axial, params.k_lateral, params.k_rot
        m = self.servo.chain_link_mass
        for (name, jtype, axis), k in zip(CHAIN, [kx, kl, kl, kr, kr, kr]):
            # damping ratio on the chain against the tool-side mass scale (prismatic) / inertia (revolute)
            meff = m * 4 if jtype == "prismatic" else 1e-4
            c = 2.0 * self.servo.chain_damping_ratio * np.sqrt(k * meff)
            self.joints[name + "_joint"].set_drive_properties(k, c, 1e4, "force")
            self.joints[name + "_joint"].set_drive_target(0.0)

    # ---------------------------------------------------------------- state
    def reset_joints(self, q_arm):
        """Place the arm at rest at q_arm: encoders, motor set-points and the command stream all at q_arm."""
        q = np.zeros(self.robot.dof)
        q[self.arm_idx] = q_arm
        q[self.finger_idx] = [self.servo.finger_width_m, -self.servo.finger_width_m]
        self.robot.set_qpos(q)
        self.robot.set_qvel(np.zeros(self.robot.dof))
        self.t = 0.0
        self.cmd_target = np.array(q_arm, float)
        self.cmd_start = np.array(q_arm, float)
        self.cmd_stamp = -1.0
        self.hist_t = [self.t - 1.0, self.t]
        self.hist_s = [np.array(q_arm, float), np.array(q_arm, float)]
        self.motor = np.array(q_arm, float)
        self.reading = np.array(q_arm, float)
        self.servo_ref = np.array(q_arm, float)
        self.dz_held = np.ones(6, bool)              # HANDOFF 17 dead zone: at rest every joint holds at q_arm
        self.dz_hold = np.array(q_arm, float)
        for k, n in enumerate(ARM_JOINTS):
            self.joints[n].set_drive_target(self.motor[k])
        self.last_force = np.zeros(3)
        self.last_torque = np.zeros(3)
        self.last_force_tool_contacts = 0

    def true_joints(self):
        return np.array(self.robot.qpos[self.arm_idx], float)

    def encoders(self):
        """What the arm reports (BRAID read_joints): the deadbanded reading."""
        return self.reading.copy()

    # ---------------------------------------------------------------- kinematics
    def _full_q(self, q_arm):
        q = np.zeros(self.robot.dof)
        q[self.arm_idx] = q_arm
        q[self.finger_idx] = [self.servo.finger_width_m, -self.servo.finger_width_m]
        return q

    def fk_tool(self, q_arm) -> sapien.Pose:
        """Nominal tool pose (compliance chain at rest) from arm joint angles, in the robot root frame."""
        self.pin.compute_forward_kinematics(self._full_q(q_arm))
        return self.pin.get_link_pose(self._tool_pin_idx)

    def true_tool_pose(self) -> sapien.Pose:
        """Actual tool pose (incl. the hidden compliance deflection), root frame."""
        return self.robot.root_pose.inv() * self.tool_link.entity_pose

    def ik_tool(self, pose: sapien.Pose, q_init):
        mask = np.zeros(self.robot.dof, int)
        mask[self.arm_idx] = 1
        q, ok, err = self.pin.compute_inverse_kinematics(self._tool_pin_idx, pose, initial_qpos=self._full_q(q_init),
                                                         active_qmask=mask, eps=1e-7, max_iterations=200,
                                                         dt=0.5, damp=1e-6)
        qa = np.array(q[self.arm_idx], float)
        lo = np.array([self.joints[n].limits[0][0] for n in ARM_JOINTS])
        hi = np.array([self.joints[n].limits[0][1] for n in ARM_JOINTS])
        inside = bool(np.all(qa >= lo - 1e-9) and np.all(qa <= hi + 1e-9))
        return qa, bool(ok) and inside, float(np.linalg.norm(err))

    def ik_bounded(self, pose: sapien.Pose, q_init, lever_m: float = 0.1, tol: float = 1e-7):
        """Joint-limit-bounded IK (scipy least_squares, trust-region reflective) on the nominal tool pose.
        Residual: position (m) and rotation vector x lever_m. Returns (q, ok, residual_norm)."""
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation as Rot
        lo, hi = self.joint_limits()
        Rt = Rot.from_quat(np.r_[pose.q[1:], pose.q[0]])
        pt = np.asarray(pose.p)

        def res(q):
            P = self.fk_tool(q)
            dr = (Rt.inv() * Rot.from_quat(np.r_[P.q[1:], P.q[0]])).as_rotvec()
            return np.r_[np.asarray(P.p) - pt, dr * lever_m]
        q0 = np.clip(np.asarray(q_init, float), lo + 1e-6, hi - 1e-6)
        r = least_squares(res, q0, bounds=(lo, hi), xtol=1e-10, ftol=1e-12, gtol=1e-12, max_nfev=300, diff_step=1e-4)
        err = float(np.linalg.norm(r.fun))
        return np.asarray(r.x, float), err < tol * 10 + 1e-6, err

    def joint_limits(self):
        lo = np.array([self.joints[n].limits[0][0] for n in ARM_JOINTS])
        hi = np.array([self.joints[n].limits[0][1] for n in ARM_JOINTS])
        return lo, hi

    # ---------------------------------------------------------------- command / stepping
    def send_command(self, q_target):
        """A new 20 Hz joint target (BRAID Arm.send semantics: interpolate from the previous target)."""
        self.cmd_start = self.cmd_target.copy()
        self.cmd_target = np.array(q_target, float)
        interval = self.servo.interp_s if self.cmd_stamp >= 0 else 1.0 / self.servo.sim_hz
        self.cmd_interval = max(interval, self.dt)
        self.cmd_stamp = self.t

    def _sent_now(self, due):
        if self.cmd_stamp < 0:
            return self.cmd_target.copy()
        share = min((due - self.cmd_stamp) / self.cmd_interval, 1.0)
        return self.cmd_start + share * (self.cmd_target - self.cmd_start)

    def _received(self, t):
        ht = self.hist_t
        if t <= ht[0]:
            return self.hist_s[0].copy()
        i = int(np.searchsorted(ht, t, side="right")) - 1
        if i >= len(ht) - 1:
            return self.hist_s[-1].copy()
        w = (t - ht[i]) / (ht[i + 1] - ht[i])
        return (1 - w) * self.hist_s[i] + w * self.hist_s[i + 1]

    def tick(self):
        """One control tick == one physics step (sim_hz)."""
        due = self.t + self.dt
        self.hist_t.append(due)
        self.hist_s.append(self._sent_now(due))
        cut = due - 0.5
        while len(self.hist_t) > 2 and self.hist_t[1] < cut:
            self.hist_t.pop(0)
            self.hist_s.pop(0)
        r = self._received(self.t - self.params.delay_s)
        self.servo_ref = r
        m = r
        dz = getattr(self.params, "dead_zone", None)
        if dz is not None:
            # HANDOFF 17: joint j holds while |r_j - q_j| < theta_j and moves to its target once the error exceeds
            # theta_j: a held joint is released when |r - q| >= theta; a moving joint tracks r until it has arrived
            # (|r - q| < DZ_ARRIVE x theta), then holds there (drive target latched at q).
            q = self.true_joints()
            th = np.asarray(dz, float)
            e = np.abs(r - q)
            release = self.dz_held & (e >= th)
            arrive = ~self.dz_held & (e < DZ_ARRIVE * th)
            self.dz_hold[arrive] = q[arrive]
            self.dz_held = (self.dz_held & ~release) | arrive
            m = np.where(self.dz_held, self.dz_hold, r)
        self.motor = m
        for k, n in enumerate(ARM_JOINTS):
            self.joints[n].set_drive_target(m[k])
        self.scene.step()
        self.t = due
        self._update_reading()
        self._read_force()

    def _update_reading(self):
        """Reported joint positions: a reading holds until the joint is theta (~1.5 mrad) away from it, then jumps
        J ~ U[1.3, 2.0] mrad toward it (one jump per J of distance)."""
        q = self.true_joints()
        if not getattr(self.params, "reading_stick", True):
            self.reading = q.copy()
            return
        e = q - self.reading
        th = np.asarray(self.params.stick_theta)
        jc = np.asarray(self.params.stick_jump)
        hw = self.params.stick_jump_halfwidth
        for k in range(6):
            if abs(e[k]) >= th[k]:
                n = 1 + int((abs(e[k]) - th[k]) // jc[k])
                self.reading[k] += np.sign(e[k]) * sum(self.rng.uniform(jc[k] - hw, jc[k] + hw) for _ in range(n))

    def _read_force(self):
        f = np.zeros(3)
        tau = np.zeros(3)                                   # about the tool point, world axes
        o = np.asarray(self.links[WRENCH_LINK].entity_pose.p, float)
        n = 0
        for c in self.system.get_contacts():
            b0, b1 = c.bodies
            n0, n1 = b0.entity.name, b1.entity.name
            s0, s1 = n0 in self.tool_side, n1 in self.tool_side
            if s0 == s1 or (n0 in self.robot_links and n1 in self.robot_links):
                continue
            # impulse acts on bodies[0] as +imp (sapien convention), on bodies[1] as -imp
            for p in c.points:
                fp = (np.asarray(p.impulse, float) if s0 else -np.asarray(p.impulse, float)) / self.dt
                f += fp
                tau += np.cross(np.asarray(p.position, float) - o, fp)
            n += 1
        self.last_force = f
        self.last_torque = tau
        self.last_force_tool_contacts = n

    def wrench_tool(self, noisy: bool = True) -> np.ndarray:
        """6-axis wrench (Fx, Fy, Fz, Mx, My, Mz) on the tool side at the tool point, in the tool link's axes
        (HANDOFF 12.1). noisy: + per-episode offset + per-tick N(0, diag(sigma_F^2 I3, sigma_M^2 I3))."""
        Rt = self.links[WRENCH_LINK].entity_pose.to_transformation_matrix()[:3, :3]
        w = np.r_[Rt.T @ self.last_force, Rt.T @ self.last_torque]
        if noisy:
            sf = self.params.bota_sigma
            sm = getattr(self.params, "bota_sigma_m", None)
            sm = [sf * BOTA_SIGMA_M_PER_F] * 3 if sm is None else list(sm)
            w = w + np.asarray(self.params.bota_offset, float) + self.rng.normal(0.0, 1.0, 6) * np.r_[[sf] * 3, sm]
        return w

    def tool_rotation(self) -> np.ndarray:
        return self.links[WRENCH_LINK].entity_pose.to_transformation_matrix()[:3, :3]

    def bota(self):
        """Force on the tool side (world frame) as the Bota reads it: last physics step + noise."""
        return self.last_force + self.rng.normal(0.0, self.params.bota_sigma, 3)

    def chain_deflection(self):
        return np.array(self.robot.qpos[self.chain_idx], float)

    def params_dict(self):
        return asdict(self.params)
