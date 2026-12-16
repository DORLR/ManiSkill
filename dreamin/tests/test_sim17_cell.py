"""HANDOFF 17: per-joint servo dead zone in the PiPER cell (default off = unchanged)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "dreamin")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from piper_sim.cell import SIM17, CellParams, sample_params  # noqa: E402
from piper_sim.validation.replay import make_cell  # noqa: E402

Q0 = np.array([0.0, 1.395, -1.1035, 0.0003, 0.906, 0.0])


def _run(params, target_delta, ticks=60):
    cell = make_cell()
    cell.set_params(params, seed=0)
    cell.reset_joints(Q0)
    cell.send_command(Q0 + target_delta)
    for _ in range(ticks):
        cell.tick()
    return cell.true_joints() - Q0, cell.encoders() - Q0


def test_sample_params_default_draws_unchanged():
    assert not SIM17
    a = sample_params(np.random.default_rng(3))
    rng = np.random.default_rng(3)   # the draw order before Section 17
    ref = [rng.uniform(0.0, 0.040), rng.uniform(3000.0, 6000.0), rng.uniform(3000.0, 6000.0)]
    assert [a.delay_s, a.k_axial, a.k_lateral] == ref
    assert a.dead_zone is None and a.reading_stick is True


def test_dead_zone_holds_and_moves():
    th = 1.5e-3
    d_small = np.array([0, 1.0e-3, 0, 0, 0, 0])
    q, _ = _run(CellParams(delay_s=0.0, dead_zone=[th] * 6, reading_stick=False), d_small)
    assert abs(q[1]) < 1e-5                       # target inside the zone: the joint holds
    q, _ = _run(CellParams(delay_s=0.0), d_small)
    assert abs(q[1] - 1.0e-3) < 1e-4              # no dead zone: it follows
    d_big = np.array([0, 3.0e-3, 0, 0, 0, 0])
    q, r = _run(CellParams(delay_s=0.0, dead_zone=[th] * 6, reading_stick=False), d_big)
    assert abs(q[1] - 3.0e-3) < 0.1 * th + 1e-4   # exceeds theta: moves to its target (HANDOFF 17)
    assert np.array_equal(r, q)                    # reading_stick False: reading = true joint


def test_zero_dead_zone_equals_off():
    d = np.array([0, 2.0e-3, -1.0e-3, 0, 1.5e-3, 0])
    q1, r1 = _run(CellParams(delay_s=0.01), d)
    q2, r2 = _run(CellParams(delay_s=0.01, dead_zone=[0.0] * 6), d)
    assert np.allclose(q1, q2, atol=1e-12) and np.array_equal(r1, r2)


def test_sim17_switch_draws():
    code = ("import numpy as np; from piper_sim.cell import sample_params, SIM17, _FLOOR_RAD;"
            "p = sample_params(np.random.default_rng(0)); assert SIM17;"
            "assert 0.010 <= p.delay_s <= 0.030 and p.reading_stick is False;"
            "z = np.asarray(p.dead_zone) / _FLOOR_RAD; lo = np.array([0.2, 0.5, 0.7, 0.7, 0.7, 0.7]);"
            "assert ((z >= lo - 1e-9) & (z <= lo + 0.2 + 1e-9)).all(), z")
    env = dict(os.environ, PIPER_SIM17="1", PYTHONPATH=f"{ROOT}:{ROOT / 'dreamin'}")
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]


def test_sim17p_noise_law_cell_equals_imagination():
    """HANDOFF 17-P: with PIPER_SIM17=1 the cell (sample_params + wrench noise) and imagination
    (core.sample_wrench_sensor) draw the same sensor-noise law: sigma_F ~ U[0.04, 0.34] N, torque sigma x = y ~
    U[0.012, 0.019] N m, z ~ U[0.0016, 0.0021] N m, offsets unchanged."""
    code = r'''
import numpy as np, torch
from piper_sim.cell import sample_params, CellParams, BOTA_OFFSET_F_N, BOTA_OFFSET_M_NM
from blindins.core import sample_wrench_sensor, W_SCALE_FLOOR, BOTA_SIGMA_F_RANGE
rng = np.random.default_rng(0)
P = [sample_params(rng) for _ in range(4000)]
sf = np.array([p.bota_sigma for p in P]); sm = np.array([p.bota_sigma_m for p in P])
assert BOTA_SIGMA_F_RANGE == (0.04, 0.34)
assert 0.04 <= sf.min() and sf.max() <= 0.34 and sf.min() < 0.05 and sf.max() > 0.33
assert np.all(sm[:, 0] == sm[:, 1]) and 0.012 <= sm[:, 0].min() and sm[:, 0].max() <= 0.019
assert 0.0016 <= sm[:, 2].min() and sm[:, 2].max() <= 0.0021
assert abs(np.corrcoef(sf, sm[:, 0])[0, 1]) < 0.06          # drawn on its own
sig, b = sample_wrench_sensor(20000, "cpu"); sig = sig.numpy(); b = b.numpy()
for c, (lo, hi) in enumerate([(0.04, 0.34)] * 3 + [(0.012, 0.019)] * 2 + [(0.0016, 0.0021)]):
    assert lo - 1e-6 <= sig[:, c].min() and sig[:, c].max() <= hi + 1e-6, c
    assert abs(sig[:, c].mean() - 0.5 * (lo + hi)) < 0.01 * (hi - lo) + 1e-6, c
    # the cell's draw has the same mean (sample means of the two laws agree)
    cell_c = sf if c < 3 else sm[:, c - 3]
    assert abs(cell_c.mean() - sig[:, c].mean()) < 0.03 * (hi - lo), c
assert np.all(sig[:, 3] == sig[:, 4]) and abs(np.corrcoef(sig[:, 0], sig[:, 3])[0, 1]) < 0.05
assert np.abs(b[:, :3]).max() <= BOTA_OFFSET_F_N and np.abs(b[:, 3:]).max() <= BOTA_OFFSET_M_NM
assert np.allclose(W_SCALE_FLOOR, [0.19] * 3 + [0.0155, 0.0155, 0.00185])
# the cell's noisy wrench uses bota_sigma_m: empirical std per channel at rest
from piper_sim.validation.replay import make_cell
cell = make_cell(); p = CellParams(bota_sigma=0.2, bota_sigma_m=[0.015, 0.015, 0.0018], bota_offset=[0.0] * 6)
cell.set_params(p, seed=1); cell.reset_joints(np.array([0.0, 1.395, -1.1035, 0.0003, 0.906, 0.0]))
W = np.array([cell.wrench_tool() for _ in range(4000)]); s = W.std(0)
assert np.allclose(s, [0.2] * 3 + [0.015, 0.015, 0.0018], rtol=0.06), s
print("OK")
'''
    env = dict(os.environ, PIPER_SIM17="1", PYTHONPATH=f"{ROOT}:{ROOT / 'dreamin'}")
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and "OK" in r.stdout, r.stderr[-3000:]
