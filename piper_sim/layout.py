"""Board layout search: the PiPER (base at the origin of the robot root) must reach every start pose and every
inserted pose with the tool horizontal, within the URDF + Bota cable limits (Handoff 1.2).

Insertion axis = world +x (tool frame x), board face at x = face_x, hole-region centre at height z_c, y = y_c.
Usage: python -m piper_sim.layout
"""
from __future__ import annotations

import itertools

import numpy as np
import sapien
from transforms3d.euler import euler2quat

from piper_sim.cell import PiperCell

GRIP_Z_M = 0.140      # tool (plug pin-root) origin along gripper_base z: fingertips (0.136) 4 mm behind it
T_GB_PLUG = sapien.Pose([0, 0, GRIP_Z_M], euler2quat(0, -np.pi / 2, 0))   # plug x = gb z, plug y = gb y


def plug_rotation(direction, roll_deg):
    """Plug frame: x = insertion direction ('fwd' = world +x, 'down' = world -z), rolled about x by roll_deg."""
    from transforms3d.euler import euler2mat
    base = np.eye(3) if direction == "fwd" else np.array([[0, 1, 0], [0, 0, 1], [-1, 0, 0]], float).T
    if direction == "down":
        base = np.column_stack([[0, 0, -1], [0, 1, 0], [1, 0, 0]]).astype(float)
    return base @ euler2mat(np.radians(roll_deg), 0, 0)


def test_poses_general(goal_p, R0):
    """Pin-root poses at the corners of an episode, for a goal at goal_p with plug rotation R0 (goal frame axes)."""
    from transforms3d.euler import euler2mat
    from transforms3d.quaternions import mat2quat
    out = []
    for dy, dz in itertools.product((-0.022, 0, 0.022), (-0.022, 0, 0.022)):
        for ax in (0.0, -(0.035 + 0.0015 + 0.002)):
            for rot in ((0, 0, 0), (0.06, 0, 0), (0, 0.06, 0), (0, 0, 0.06), (0, -0.06, 0), (0, 0, -0.06)):
                p = np.asarray(goal_p) + R0 @ np.array([ax, dy, dz])
                out.append(sapien.Pose(p, mat2quat(R0 @ euler2mat(*rot))))
    return out


def test_poses(face_x, y_c, z_c, pin_max=0.020):
    """Plug pin-root poses (root frame) at the corners of what an episode can ask for."""
    out = []
    for dy, dz in itertools.product((-0.022, 0, 0.022), (-0.022, 0, 0.022)):     # hole offset +-20 mm + 2 mm box
        for ax in (0.0, -(0.035 + 0.0015 + 0.002)):            # inserted (pin roots at the face) / farthest start
            # inserted: pin roots at face; start: x_g0 in [-35,-25] mm relative to the goal (+eps 1.5 mm)
            for rot in ((0, 0, 0), (0.06, 0, 0), (0, 0.06, 0), (0, 0, 0.06), (0, -0.06, 0), (0, 0, -0.06)):
                q = euler2quat(*rot)
                out.append(sapien.Pose([face_x + ax, y_c + dy, z_c + dz], q))
    return out


def evaluate(cell, face_x, y_c, z_c, seeds):
    lo, hi = cell.joint_limits()
    margins, ok_all = [], True
    q_prev = None
    for pose in test_poses(face_x, y_c, z_c):
        best = None
        for s in ([q_prev] if q_prev is not None else []) + seeds:
            q, ok, err = cell.ik_bounded(pose, np.asarray(s))
            if ok and err < 1e-5:
                m = float(np.min(np.minimum(q - lo, hi - q)))
                if best is None or m > best[0]:
                    best = (m, q)
        if best is None:
            return None
        margins.append(best[0])
        q_prev = best[1]
    return float(np.min(margins)), q_prev


def evaluate_general(cell, goal_p, R0, seeds):
    lo, hi = cell.joint_limits()
    margins, q_prev = [], None
    for pose in test_poses_general(goal_p, R0):
        best = None
        for s_ in ([q_prev] if q_prev is not None else []) + seeds:
            q, ok, err = cell.ik_bounded(pose, np.asarray(s_))
            if err < 1e-5:
                m = float(np.min(np.minimum(q - lo, hi - q)))
                if best is None or m > best[0]:
                    best = (m, q)
                if m > 0.15:
                    break
        if best is None:
            return None
        margins.append(best[0])
        q_prev = best[1]
    return float(np.min(margins)), q_prev


def main_general():
    from transforms3d.quaternions import quat2mat
    cell = PiperCell([((0.0, 0, 0), (0.005, 0.005, 0.005))], T_GB_PLUG)
    rng = np.random.default_rng(0)
    lo, hi = cell.joint_limits()
    samples = []
    for _ in range(200000):
        q = rng.uniform(lo, hi)
        P = cell.fk_tool(q)
        samples.append((np.asarray(P.p), quat2mat(P.q), q))
    rows = []
    for direction, roll in itertools.product(("down", "fwd"), (0, 90, 180, -90)):
        R0 = plug_rotation(direction, roll)
        pool = [(p, q) for p, R, q in samples if np.trace(R0.T @ R) > 1 + 2 * np.cos(0.2)]
        grid = (itertools.product(np.arange(0.16, 0.50, 0.04), (-0.12, 0.0, 0.12), (0.03, 0.08, 0.13))
                if direction == "down" else itertools.product(np.arange(0.30, 0.72, 0.04), (-0.12, 0.0, 0.12), np.arange(0.14, 0.42, 0.04)))
        for x, y, z in grid:
            c = np.array([x, y, z])
            seeds = [q for p, q in sorted(pool, key=lambda pq: np.linalg.norm(pq[0] - c))[:6]]
            if not seeds:
                continue
            r = evaluate_general(cell, c, R0, seeds)
            if r is not None:
                rows.append((r[0], direction, roll, x, y, z, r[1]))
                print(f"{direction} roll {roll:4d} goal ({x:.2f},{y:.2f},{z:.2f}) min joint margin {np.degrees(r[0]):5.1f} deg q {np.round(r[1], 2)}", flush=True)
    rows.sort(key=lambda r: -r[0])
    print("BEST")
    for r in rows[:8]:
        print(r)


def main():
    cell = PiperCell([((0.0, 0, 0), (0.005, 0.005, 0.005))], T_GB_PLUG)
    rng = np.random.default_rng(0)
    lo, hi = cell.joint_limits()
    from transforms3d.quaternions import quat2mat
    pool = []
    for _ in range(120000):
        q = rng.uniform(lo, hi)
        P = cell.fk_tool(q)
        if quat2mat(P.q)[:, 0] @ np.array([1.0, 0, 0]) > 0.98:
            pool.append((np.asarray(P.p), q))
    print("horizontal-tool seed pool", len(pool), flush=True)
    rows = []
    for face_x, z_c in itertools.product(np.arange(0.30, 0.72, 0.04), np.arange(0.14, 0.42, 0.04)):
        c = np.array([face_x, 0.0, z_c])
        seeds = [q for p, q in sorted(pool, key=lambda pq: np.linalg.norm(pq[0] - c))[:6]]
        r = evaluate(cell, face_x, 0.0, z_c, seeds)
        if r is not None:
            rows.append((r[0], face_x, z_c, r[1]))
            print(f"face_x {face_x:.2f} z_c {z_c:.2f} min joint margin {np.degrees(r[0]):5.1f} deg  q {np.round(r[1], 2)}", flush=True)
    rows.sort(key=lambda r: -r[0])
    print("BEST", rows[:3])




def tilt_rotation(pitch_down_deg, yaw_deg=0.0, roll_deg=0.0):
    """Plug frame: x = insertion direction pitched pitch_down_deg below horizontal (yawed by yaw_deg about world z),
    rolled by roll_deg about x; roll 0 keeps plug y horizontal."""
    from transforms3d.euler import euler2mat
    return euler2mat(0, 0, np.radians(yaw_deg)) @ euler2mat(0, np.radians(pitch_down_deg), 0) @ euler2mat(np.radians(roll_deg), 0, 0)


def main_tilt(pitches=(15, 30, 45, 60), rolls=(0,)):
    from transforms3d.quaternions import mat2quat
    cell = PiperCell([((0.0, 0, 0), (0.005, 0.005, 0.005))], T_GB_PLUG)
    seeds0 = [np.array([0, 1.4, -1.0, 0, 0.5, 0]), np.array([0, 1.8, -1.5, 0, 0.3, 0]), np.array([0, 1.0, -0.6, 0, 0.8, 0]),
              np.array([0, 2.2, -1.8, 0, 0.2, 0]), np.array([0, 1.6, -1.2, 0, 0.9, 0])]
    rows = []
    for pitch, roll in itertools.product(pitches, rolls):
        R0 = tilt_rotation(pitch, 0, roll)
        for x, y, z in itertools.product(np.arange(0.20, 0.62, 0.04), (0.0, -0.10), np.arange(0.04, 0.34, 0.04)):
            best = None
            for s0 in seeds0:
                q, ok, e = cell.ik_bounded(sapien.Pose([x, y, z], mat2quat(R0)), s0)
                if e < 1e-5:
                    best = q
                    break
            if best is None:
                continue
            r = evaluate_general(cell, np.array([x, y, z]), R0, [best] + seeds0[:2])
            if r is not None:
                rows.append((round(np.degrees(r[0]), 1), pitch, roll, round(x, 2), y, round(z, 2), np.round(best, 2)))
                print(rows[-1], flush=True)
    rows.sort(key=lambda r: -r[0])
    print("BEST")
    for r in rows[:10]:
        print(r)


if __name__ == "__main__":
    import sys
    main_general() if "general" in sys.argv else (main_tilt() if "tilt" in sys.argv else main())
