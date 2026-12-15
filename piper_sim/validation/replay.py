"""Sim replicas of Ramy's 2026-12-13 PiPER recordings (Handoff Section 4 step 2, validation gate).

The sim is driven open-loop by the *recorded* 20 Hz joint-command stream of each move, starting from the
recorded encoder state; the same analysis code then runs on the real trace and on the sim trace.
"""
from __future__ import annotations

import numpy as np
import sapien
from transforms3d.euler import euler2quat

from piper_sim.cell import PiperCell, CellParams, ServoConfig
from piper_sim.validation.trace_load import load

REC = "/mnt/storage3/qingxin/dreamin_piper/inputs/ramy_rs5_snapshot_2026-12-14/braid_records/"
SESSIONS = {
    "table_force_check": REC + "table_force_check_20261213/session_2026-12-13_05-55-12/trace.jsonl",
    "contact_stiffness": REC + "contact_stiffness_20261213/session_2026-12-13_07-03-29/trace.jsonl",
    "free_motion": REC + "free_motion_bota_20261213/session_2026-12-13_05-43-03/trace.jsonl",
}
# BRAID tool point = gripper_base + 0.12 m along its z (piper_gripper.xacro tool_joint); our tool frame x = that z.
T_GB_TOOL = sapien.Pose([0, 0, 0.12], euler2quat(0, -np.pi / 2, 0))
FINGERTIP_M = 0.016          # closed fingertips 16 mm past the tool point (piper_cell.yaml gripper.fingertips_m)
PROBE = [((FINGERTIP_M - 0.005, 0, 0), (0.005, 0.013, 0.004))]   # closed jaw tips: 26 x 8 mm pad face


def make_cell(servo: ServoConfig | None = None) -> PiperCell:
    return PiperCell(PROBE, T_GB_TOOL, servo=servo, finger_collision=False)


def zoh(t, ts, v):
    i = np.clip(np.searchsorted(ts, t, side="right") - 1, 0, len(ts) - 1)
    return v[i]


def replay(cell: PiperCell, S, t_a, t_b, params: CellParams, seed=0, table_z=None, js_times=None):
    """Replay the recorded joint commands in [t_a, t_b]. Returns a sim trace dict in the loader's format."""
    jc = S["jc"]
    js = S["js"]
    cell.remove_bodies()
    if table_z is not None:
        xy = cell.fk_tool(js[max(np.searchsorted(js[:, 1], t_a) - 1, 0), 2:8]).p[:2]
        cell.add_box_body([((0, 0, -0.01), (0.05, 0.05, 0.01))], sapien.Pose([xy[0], xy[1], table_z]), name="table")
    cell.set_params(params, seed=seed)
    k0 = np.searchsorted(js[:, 1], t_a, side="right") - 1
    q0 = js[max(k0, 0), 2:8]
    cell.reset_joints(q0)
    prev = jc[jc[:, 0] <= t_a]
    # A trajectory (follow_trajectory, not on this topic) may have run since the last streamed command: then the
    # arm holds where it reads, which reset_joints already set.
    if len(prev) and t_a - prev[-1, 0] < 0.2:
        cell.cmd_target = prev[-1, 2:8].copy()
        cell.cmd_start = cell.cmd_target.copy()
        cell.cmd_stamp = prev[-1, 0] - t_a
        cell.cmd_interval = 0.05
        cell.hist_s = [cell.cmd_target.copy(), cell.cmd_target.copy()]
    sel = jc[(jc[:, 0] > t_a) & (jc[:, 0] <= t_b)]
    k = 0
    T, Q, Rr, F = [], [], [], []
    n = int(np.ceil((t_b - t_a) / cell.dt))
    for _ in range(n):
        tw = t_a + cell.t
        while k < len(sel) and sel[k, 0] <= tw + 1e-9:
            cell.send_command(sel[k, 2:8])
            k += 1
        cell.tick()
        T.append(t_a + cell.t)
        Q.append(cell.encoders())
        Rr.append(cell.servo_ref.copy())
        F.append(cell.bota())
    T, Q, Rr, F = map(np.array, (T, Q, Rr, F))
    jt = js_times if js_times is not None else js[(js[:, 1] >= t_a) & (js[:, 1] <= t_b), 1]
    jt = jt[(jt >= T[0]) & (jt <= T[-1])]
    qs = zoh(jt, T, Q)
    rs = zoh(jt, T, Rr)
    sim = {"jc": np.c_[sel[:, 0], sel[:, 1], sel[:, 2:8]] if len(sel) else np.zeros((0, 8)),
           "js": np.c_[jt, jt, qs, rs],
           "cs": np.c_[T, F[:, 2], np.hypot(F[:, 0], F[:, 1])],
           "ticks": {"t": T, "q": Q, "r": Rr, "F": F}}
    return sim
