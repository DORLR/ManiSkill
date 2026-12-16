"""HANDOFF 17 contact check: press the closed jaw tips into a table under the probe pose (delay 30 ms) with and
without the dead zone (theta = 0.5 x floor, reading = true joint); |F| mean / ripple over the last second.
(Adapted from the Section 17 reviewer's check.)"""
import sys, numpy as np, sapien
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from piper_sim.cell import CellParams
from piper_sim.validation.replay import make_cell
from transforms3d.quaternions import quat2mat
cell = make_cell()
Q0 = np.array([0.0, 1.395, -1.1035, 0.0003, 0.906, 0.0])
P = cell.fk_tool(Q0); R = quat2mat(P.q); tip = np.asarray(P.p) + R[:, 0] * 0.016
print("tool x axis", R[:, 0], "tip", tip)
floor = np.array([2.62, 1.91, 1.84, 1.99, 2.49, 2.31]) * 1e-3
for dz in (None, (0.5 * floor).tolist()):
    for depth_mm in (0.5, 1.0, 2.0):
        cell.remove_bodies()
        cell.add_box_body([((0, 0, -0.01), (0.05, 0.05, 0.01))], sapien.Pose([tip[0], tip[1], tip[2] - 0.0002]), name="table")
        cell.set_params(CellParams(delay_s=0.03, dead_zone=dz, reading_stick=False), seed=0)
        cell.reset_joints(Q0)
        Fz = []
        q = Q0.copy()
        for k in range(60):
            d = min(k + 1, 10) / 10 * depth_mm * 1e-3
            tgt = sapien.Pose(np.asarray(P.p) + R[:, 0] * d, P.q)
            q, ok, err = cell.ik_tool(tgt, q)
            cell.send_command(q)
            for _ in range(5):
                cell.tick(); Fz.append(np.linalg.norm(cell.last_force))
        Fz = np.array(Fz[-100:])
        print("dz" if dz else "off", depth_mm, "mm  |F| mean %.2f min %.2f max %.2f std %.3f" % (Fz.mean(), Fz.min(), Fz.max(), Fz.std()),
              " joint err mrad", np.round((q - cell.true_joints()) * 1e3, 2))
