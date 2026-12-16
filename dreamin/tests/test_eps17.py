"""HANDOFF 17-Q: goal-estimate lateral error law (default off = area-uniform 5 mm disk, bit-identical)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "dreamin")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from blindins.core import EPS17, EPS_LAT_LAW  # noqa: E402
from blindins.v2_sim import DiskErrorSampler  # noqa: E402


def _reference_disk_np(rng, q, lat=5.0, ax=1.5, rot=0.75):
    """The pre-17-Q sample_np, inlined (draw order: r, th, u_dir, r_rot, ax)."""
    import math
    r = lat * math.sqrt(float(rng.random()))
    th = (q + float(rng.random())) * (0.5 * math.pi)
    u = rng.standard_normal(3)
    u = u / np.linalg.norm(u)
    r_rot = float(rng.random()) * rot
    e = np.empty(6)
    e[0] = float(rng.uniform(-1.0, 1.0)) * ax
    e[1], e[2] = r * math.cos(th), r * math.sin(th)
    e[3:] = u * r_rot
    return e


def test_default_is_disk_and_bit_identical():
    assert not EPS17 and EPS_LAT_LAW == "disk"
    s = DiskErrorSampler()
    assert s.describe()["kind"] == "area_uniform_lateral_disk_4quad"
    for i in range(50):
        a = s.sample_np(0, np.random.default_rng([7, i]), quad_id=i % 4)
        b = _reference_disk_np(np.random.default_rng([7, i]), i % 4, s.lat_radius_mm, s.ax_mm, s.rot_mm)
        assert np.array_equal(a, b)
    torch.manual_seed(3)
    t1 = s.sample_torch(torch.zeros(64, dtype=torch.long))
    assert float(torch.linalg.norm(t1[:, 1:3], dim=-1).max()) <= 5.0


def test_gauss_law():
    s = DiskErrorSampler(lat_law="gauss")
    E = np.array([s.sample_np(0, np.random.default_rng([11, i]), quad_id=i % 4) for i in range(20000)])
    lat = E[:, 1:3]
    r = np.linalg.norm(lat, axis=1)
    assert r.max() <= 5.0
    # capped normal: P(r > 3) = (e^-2 - e^-5.56) / (1 - e^-5.56) = 13.2 %
    assert abs(float((r > 3.0).mean()) - 0.132) < 0.012
    assert abs(float(lat.std(axis=0).mean()) - 1.5) < 0.06
    for q, (sy, sz) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        sel = lat[q::4]
        assert np.all(np.sign(sel[:, 0]) * sy >= 0) and np.all(np.sign(sel[:, 1]) * sz >= 0)
    assert np.all(np.abs(E[:, 0]) <= 1.5) and np.all(np.linalg.norm(E[:, 3:], axis=1) <= 0.75 + 1e-9)
    torch.manual_seed(0)
    t = s.sample_torch(torch.zeros(20000, dtype=torch.long))
    rt = torch.linalg.norm(t[:, 1:3], dim=-1)
    assert float(rt.max()) <= 5.0 and abs(float((rt > 3.0).float().mean()) - 0.132) < 0.012
    assert s.describe()["kind"] == "gauss_lateral_capped_4quad"


def test_switch_sets_default():
    code = ("from blindins.v2_sim import DiskErrorSampler; from blindins.core import EPS_LAT_LAW;"
            "assert EPS_LAT_LAW == 'gauss' and DiskErrorSampler().lat_law == 'gauss';"
            "assert DiskErrorSampler(lat_law='disk').lat_law == 'disk'; print('OK')")
    env = dict(os.environ, PIPER_EPS17="1", PYTHONPATH=f"{ROOT}:{ROOT / 'dreamin'}")
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and "OK" in r.stdout, r.stderr[-2000:]
