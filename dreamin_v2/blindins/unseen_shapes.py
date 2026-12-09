"""Runtime registration of unseen multi-pin shapes (`G00..G49` + 4-pin `F00..F11`) & socket clearance control.

Zero ManiSkill source files are modified:
  1. `G00..G49`: procedural 1-3 pin unseen shapes from `wm.sim.ports_ext` (`GEN_SEED = 20261105`, 46 buildable excluding upstream `UNBUILDABLE` `G19, G42, G45, G49`).
  2. `F00..F11`: 12 procedural **4-pin** unseen shapes drawn from the exact same `ports_ext` dimensional and
     inter-aperture wall-margin constraints (`n = 4`, `GEN_4PIN_SEED = 20261505`) PLUS a minimum PhysX collision
     tile half-size guard (`>= 0.40 mm` -> `>= 0.80 mm` full tile width, preventing micrometer PhysX sliver tiles).
  3. `set_socket_clearance_m(robot, clearance_m)`: overrides `robot.base.port_spec.clearance_m` (e.g. `0.50 mm`,
     `0.25 mm`, `0.15 mm` per side) before `robot.reset(...)` while preserving Port A's exact 5-box collision
     partition topology across all clearances (zero seam-topology confound).
"""
from __future__ import annotations

import copy
import math
from types import MappingProxyType

import numpy as np

N_UNSEEN_4PIN = 12
GEN_4PIN_SEED = 20261505
MIN_TILE_HALF_SIZE_M = 0.00040  # >= 0.80 mm full collision box thickness (prevents float32 PhysX sliver spikes)

_REGISTERED_4PIN_SEED: int | None = None
_REGISTERED_4PIN_COUNT: int = 0
_PORT_A_PARTITION_PATCHED: bool = False


def _ensure_port_a_partition_topology_preserved() -> None:
    """Keep Port A on `_native_a_partition` across all clearances (eliminates 5-box vs 13-box seam confound)."""
    global _PORT_A_PARTITION_PATCHED
    if _PORT_A_PARTITION_PATCHED:
        return
    from mani_skill.envs.tasks.tabletop.wminsertion_v2 import ports

    orig_partition = ports.partition_socket

    def _patched_partition_socket(spec, offset_yz_m=(0.0, 0.0)):
        if getattr(spec, "port_type", None) == "A":
            offset = ports._dimensions(offset_yz_m, 2, "hole offset")
            ports.socket_holes(spec, offset)  # Exact boundary & non-overlap validation
            return ports._native_a_partition(spec, offset)
        return orig_partition(spec, offset_yz_m)

    ports.partition_socket = _patched_partition_socket
    from mani_skill.envs.tasks.tabletop.wminsertion_v2 import env as wenv

    wenv.partition_socket = _patched_partition_socket
    _PORT_A_PARTITION_PATCHED = True


def _sample_4pin_spec_kwargs(rng: np.random.Generator) -> dict:
    """Exact dimensional & wall-separation distribution of `wm.sim.ports_ext._sample_spec_kwargs` with `n = 4`."""
    while True:
        pins = []
        for _ in range(4):
            a = float(rng.uniform(0.0006, 0.006))
            b = float(rng.uniform(0.0006, 0.0035))
            if rng.random() < 0.5:
                a, b = b, a
            pins.append(((float(rng.uniform(-0.009, 0.009)), float(rng.uniform(-0.006, 0.006))), (a, b)))
        ok = True
        for i in range(4):
            (yi, zi), (ai, bi) = pins[i]
            for j in range(i):
                (yj, zj), (aj, bj) = pins[j]
                if abs(yi - yj) < ai + aj + 2 * 0.0005 + 0.0015 and abs(zi - zj) < bi + bj + 2 * 0.0005 + 0.0015:
                    ok = False
                    break
            if not ok:
                break
        if not ok:
            continue
        ext_y = max(abs(y) + a for (y, _), (a, _) in pins) + 0.0025
        ext_z = max(abs(z) + b for (_, z), (_, b) in pins) + 0.0025
        hy = max(ext_y, float(rng.uniform(0.015, 0.022)))
        hz = max(ext_z, float(rng.uniform(0.012, 0.015)))
        if hy > 0.022 or hz > 0.015:
            continue
        return {
            "housing_half_size_m": (float(rng.uniform(0.020, 0.030)), hy, hz),
            "socket_half_size_m": (0.010, 0.055, 0.050),
            "pin_half_length_m": float(rng.uniform(0.007, 0.010)),
            "pins": [{"center_yz_m": c, "half_size_yz_m": s} for c, s in pins],
        }


def _passes_board_and_sliver_checks(spec, ports_mod) -> bool:
    for dy in (-0.02, 0.0, 0.02):
        for dz in (-0.02, 0.0, 0.02):
            try:
                boxes = ports_mod.partition_socket(spec, (dy, dz))
            except ValueError:
                return False
            if min(min(b.half_size_m) for b in boxes) < MIN_TILE_HALF_SIZE_M:
                return False
    return True


def register_unseen_4pin_shapes(n_4pin: int = N_UNSEEN_4PIN, seed: int = GEN_4PIN_SEED) -> list[str]:
    """Register `F00..F{n_4pin-1}` 4-pin unseen shapes into ManiSkill at runtime (seed-consistent & extensible)."""
    global _REGISTERED_4PIN_SEED, _REGISTERED_4PIN_COUNT
    n_req = int(n_4pin)
    seed_i = int(seed)
    if n_req < 0:
        raise ValueError(f"n_4pin must be >= 0, got {n_4pin}")

    from mani_skill.agents.registration import register_agent
    from mani_skill.envs.tasks.tabletop.wminsertion_v2 import env as wenv
    from mani_skill.envs.tasks.tabletop.wminsertion_v2 import ports, robot
    from wm.sim import ports_ext

    ports_ext.register_generated()
    _ensure_port_a_partition_topology_preserved()

    if _REGISTERED_4PIN_SEED is not None and _REGISTERED_4PIN_SEED != seed_i:
        raise ValueError(
            f"register_unseen_4pin_shapes already initialized with seed={_REGISTERED_4PIN_SEED}, got conflicting seed={seed_i}"
        )
    if n_req <= _REGISTERED_4PIN_COUNT:
        return [f"F{i:02d}" for i in range(n_req)]

    rng = np.random.default_rng(seed_i)
    specs_kw: dict[str, dict] = {}
    while len(specs_kw) < n_req:
        kw = _sample_4pin_spec_kwargs(rng)
        tmp_spec = ports.PortSpec(
            "B",
            kw["housing_half_size_m"],
            kw["socket_half_size_m"],
            kw["pin_half_length_m"],
            tuple(ports.PinSpec(p["center_yz_m"], p["half_size_yz_m"]) for p in kw["pins"]),
        )
        if _passes_board_and_sliver_checks(tmp_spec, ports):
            nm = f"F{len(specs_kw):02d}"
            specs_kw[nm] = kw

    new_names = [f"F{i:02d}" for i in range(_REGISTERED_4PIN_COUNT, n_req)]
    ports.PORT_TYPES = tuple(ports.PORT_TYPES) + tuple(nm for nm in new_names if nm not in ports.PORT_TYPES)
    table = dict(ports.PORT_SPECS)
    for nm in new_names:
        kw = specs_kw[nm]
        table[nm] = ports.PortSpec(
            nm,
            kw["housing_half_size_m"],
            kw["socket_half_size_m"],
            kw["pin_half_length_m"],
            tuple(ports.PinSpec(p["center_yz_m"], p["half_size_yz_m"]) for p in kw["pins"]),
        )
        ports.partition_socket(table[nm], (0.02, 0.02))
    ports.PORT_SPECS = MappingProxyType(table)

    for nm in new_names:
        if nm in robot.ROBOT_UID_BY_PORT:
            continue
        uid = f"{robot.ROBOT_UID}_port_{nm.lower()}"
        cls = type(
            f"PandaWristCamFixedCharger{nm}",
            (robot.PandaWristCamFixedCharger,),
            {"uid": uid, "port_spec": table[nm]},
        )
        register_agent()(cls)
        robot.ROBOT_UID_BY_PORT[nm] = uid
        if uid not in wenv.WMInsertionChargerEnvV2.SUPPORTED_ROBOTS:
            wenv.WMInsertionChargerEnvV2.SUPPORTED_ROBOTS.append(uid)

    _REGISTERED_4PIN_SEED = seed_i
    _REGISTERED_4PIN_COUNT = n_req
    return [f"F{i:02d}" for i in range(n_req)]


UNBUILDABLE_UNSEEN_G = frozenset({"G19", "G42", "G45", "G49"})


def list_valid_unseen_shapes(include_4pin: bool = True) -> list[str]:
    """Return all buildable unseen shape IDs (`G00..G49` excluding upstream UNBUILDABLE + optional `F00..F11` 4-pin)."""
    from mani_skill.envs.tasks.tabletop.wminsertion_v2 import ports
    from wm.sim import ports_ext

    try:
        from wm.collect.plan import UNBUILDABLE as _UPSTREAM_UNBUILDABLE
        unbuildable = set(_UPSTREAM_UNBUILDABLE) | set(UNBUILDABLE_UNSEEN_G)
    except ImportError:
        unbuildable = set(UNBUILDABLE_UNSEEN_G)

    ports_ext.register_generated()
    _ensure_port_a_partition_topology_preserved()
    f_names = register_unseen_4pin_shapes() if include_4pin else []
    candidates = [f"G{i:02d}" for i in range(50) if f"G{i:02d}" not in unbuildable] + list(f_names)
    valid: list[str] = []
    for nm in candidates:
        if nm not in ports.PORT_SPECS:
            continue
        sp = ports.PORT_SPECS[nm]
        ok = True
        for dy in (-0.02, 0.0, 0.02):
            for dz in (-0.02, 0.0, 0.02):
                try:
                    ports.partition_socket(sp, (dy, dz))
                except ValueError:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            valid.append(nm)
    return valid


def set_socket_clearance_m(robot, clearance_m: float) -> None:
    """Set single-side socket aperture clearance (in metres, e.g. 0.0005, 0.00025, 0.00015) BEFORE `robot.reset`.

    Invalidates `robot.base._episode_record` so callers must call `robot.reset(...)` before stepping/imaging,
    guaranteeing the physical PhysX receptacle and `robot.port_spec.clearance_m` are 100% synchronized.
    """
    c = float(clearance_m)
    if isinstance(clearance_m, bool) or not (math.isfinite(c) and 0.00005 <= c <= 0.0020):
        raise ValueError(f"clearance_m must lie in [0.05 mm, 2.0 mm], got {clearance_m!r}")
    from mani_skill.envs.tasks.tabletop.wminsertion_v2 import ports

    _ensure_port_a_partition_topology_preserved()
    orig = ports.get_port_spec(robot.port_type)
    spec_mod = copy.copy(orig)
    object.__setattr__(spec_mod, "clearance_m", c)
    for dy in (-0.02, 0.02):
        for dz in (-0.02, 0.02):
            ports.partition_socket(spec_mod, (dy, dz))
    robot.base.port_spec = spec_mod
    robot.port_spec = spec_mod
    robot.base._episode_record = None
