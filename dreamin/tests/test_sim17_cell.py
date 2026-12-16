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
            "z = np.asarray(p.dead_zone) / _FLOOR_RAD; assert ((z >= 0.7) & (z <= 0.9)).all(), z")
    env = dict(os.environ, PIPER_SIM17="1", PYTHONPATH=f"{ROOT}:{ROOT / 'dreamin'}")
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
