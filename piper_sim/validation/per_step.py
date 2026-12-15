"""Gate item (d): actual per-step tool motion (from the reported joint readings) when the policy commands the
per-step translation limit (0.9 mm, 3-D norm) every step, with and without the lead cap u_cap (DreamIn
`apply_cmd_limits`: lead = cmd - x capped at u_cap), at the chosen layout, free space.

Usage: python -m piper_sim.validation.per_step
"""
from __future__ import annotations

import numpy as np
import sapien
from transforms3d.quaternions import mat2quat

from piper_sim.cell import DELAY_RANGE, PiperCell, sample_params, CellParams
from piper_sim.layout import T_GB_PLUG, tilt_rotation

GOAL_P = np.array([0.48, 0.0, 0.12])
PITCH_DEG = 45.0


def run(params, direction, u_cap, steps=60, seed=0):
    R0 = tilt_rotation(PITCH_DEG)
    cell = PiperCell([((0.0, 0, 0), (0.005, 0.005, 0.005))], T_GB_PLUG)
    cell.set_params(params, seed=seed)
    start = GOAL_P - R0[:, 0] * 0.03
    q0, _, err = cell.ik_bounded(sapien.Pose(start, mat2quat(R0)), np.array([0.02, 1.61, -1.05, 0, 0.30, 0]))
    assert err < 1e-5
    cell.reset_joints(q0)
    d_world = R0 @ np.asarray(direction, float)
    x = np.asarray(cell.fk_tool(cell.encoders()).p, float)
    cmd = x.copy()
    q_prev = q0
    xs, ts = [x.copy()], [np.asarray(cell.true_tool_pose().p, float)]
    for _ in range(steps):
        cmd = cmd + 0.0009 * d_world
        lead = cmd - x
        n = np.linalg.norm(lead)
        if u_cap is not None and n > u_cap:
            cmd = x + lead * (u_cap / n)
        q, _, err = cell.ik_bounded(sapien.Pose(cmd, mat2quat(R0)), q_prev)
        q_prev = q
        cell.send_command(q)
        for _ in range(5):
            cell.tick()
        x = np.asarray(cell.fk_tool(cell.encoders()).p, float)
        xs.append(x.copy())
        ts.append(np.asarray(cell.true_tool_pose().p, float))
    xs, ts = np.array(xs), np.array(ts)
    step_read = np.diff(xs, axis=0) @ d_world * 1e3
    step_true = np.diff(ts, axis=0) @ d_world * 1e3
    return step_read[20:], step_true[20:]


def main():
    rng = np.random.default_rng(0)
    print("per-step actual motion (mm/step) along the commanded direction, steps 20-60, free space")
    for delay_range in ((0.045, 0.125), (0.0, 0.02), DELAY_RANGE):
      print(f"-- transport delay U[{delay_range[0]*1e3:.0f}, {delay_range[1]*1e3:.0f}] ms")
      for name, d in (("axial", (1, 0, 0)), ("lateral", (0, 1, 0))):
        for u_cap in (None, 2.0e-3, 1.25e-3):
            R, T = [], []
            for i in range(8):
                p = sample_params(rng, delay_range)
                r, t = run(p, d, u_cap, seed=i)
                R.append(r); T.append(t)
            R, T = np.concatenate(R), np.concatenate(T)
            print(f"{name:8s} u_cap {('none' if u_cap is None else f'{u_cap*1e3:.2f} mm'):8s} | reading: median {np.median(R):.3f} "
                  f"p10 {np.percentile(R,10):.3f} p90 {np.percentile(R,90):.3f} zero-steps {np.mean(np.abs(R)<0.05):.2f} | "
                  f"true: median {np.median(T):.3f} p10 {np.percentile(T,10):.3f} p90 {np.percentile(T,90):.3f}")


if __name__ == "__main__":
    main()
