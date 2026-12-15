"""Unseen connector shapes for the PiPER eval suites `unseen_g` / `unseen_f`, identical to DreamIn v2.

v2 (`blindins/unseen_shapes.py` + `wm.sim.ports_ext`) registered the shapes into ManiSkill by extending
`ports.PORT_TYPES` / `PORT_SPECS` and creating one Panda robot subclass per shape. The PiPER sim needs none of the
ManiSkill robot machinery, only PortSpec objects for `piper_sim.insertion.register_port_spec`. This module therefore
re-uses v2's GENERATORS verbatim (same functions, same seeds -> bit-identical shapes):

  G00..G49  `wm.sim.ports_ext.generated_specs(50, GEN_SEED=20261105)` (prefix of v2's 150-shape table), minus
            the upstream UNBUILDABLE {G19, G42, G45, G49}, minus any shape whose board partition fails at the
            9 hole offsets {-20, 0, 20} mm^2 (v2 `list_valid_unseen_shapes`): 46 shapes.
  F00..F11  `blindins.unseen_shapes._sample_4pin_spec_kwargs` with `GEN_4PIN_SEED=20261505`, accepted by v2's
            `_passes_board_and_sliver_checks` (tmp spec typed "B"): 12 shapes.

`PortSpec.__post_init__` rejects port types outside A-D. v2 bypassed it by extending `ports.PORT_TYPES` before
constructing the spec; here the extension is temporary (restored right after construction), so the ManiSkill module
state is left exactly as imported.

The episode plan (`build_unseen_plan`) reproduces v2 `eval_live_cam._build_episode_plan` for unseen suites draw by
draw (same rng, same `sample_grasp` consumption), so every shape gets v2's 6 episode seeds; the hole offset of an
episode is WMInsertion-v2's `geometry.sample_hole_offset(ep_seed)`, exactly what v2's `robot.reset(ep_seed)` used.
The v2 grasp (pitch/pos) drawn there was already ignored by v2 (`plan_grasp_ignored`) and is ignored here too.
"""
from __future__ import annotations

import contextlib

import numpy as np

N_UNSEEN_G = 50
UNBUILDABLE_UNSEEN_G = frozenset({"G19", "G42", "G45", "G49"})   # = wm.collect.plan.UNBUILDABLE (v2)
VALIDITY_OFFSETS_M = (-0.02, 0.0, 0.02)

_SPEC_CACHE: dict[str, object] = {}


@contextlib.contextmanager
def _port_types_extended(names):
    from mani_skill.envs.tasks.tabletop.wminsertion_v2 import ports
    old = ports.PORT_TYPES
    ports.PORT_TYPES = tuple(old) + tuple(n for n in names if n not in old)
    try:
        yield ports
    finally:
        ports.PORT_TYPES = old


def _make_spec(name: str, kw: dict):
    with _port_types_extended([name]) as ports:
        return ports.PortSpec(
            name, kw["housing_half_size_m"], kw["socket_half_size_m"], kw["pin_half_length_m"],
            tuple(ports.PinSpec(p["center_yz_m"], p["half_size_yz_m"]) for p in kw["pins"]),
        )


def _valid_partition(spec) -> bool:
    from mani_skill.envs.tasks.tabletop.wminsertion_v2 import ports
    for dy in VALIDITY_OFFSETS_M:
        for dz in VALIDITY_OFFSETS_M:
            try:
                ports.partition_socket(spec, (dy, dz))
            except ValueError:
                return False
    return True


def unseen_g_specs() -> dict:
    """{name: PortSpec} for the buildable G shapes (v2 order)."""
    from wm.sim import ports_ext
    kws = ports_ext.generated_specs(N_UNSEEN_G, ports_ext.GEN_SEED)
    out = {}
    for nm, kw in kws.items():
        if nm in UNBUILDABLE_UNSEEN_G:
            continue
        sp = _SPEC_CACHE.get(nm) or _make_spec(nm, kw)
        if _valid_partition(sp):   # includes v2 register_generated's (0.02, 0.02) check
            _SPEC_CACHE[nm] = sp
            out[nm] = sp
    return out


def unseen_f_specs(n_4pin: int | None = None, seed: int | None = None) -> dict:
    """{name: PortSpec} for the 4-pin F shapes, same rejection loop as v2 `register_unseen_4pin_shapes`."""
    from mani_skill.envs.tasks.tabletop.wminsertion_v2 import ports
    from blindins.unseen_shapes import (
        GEN_4PIN_SEED, N_UNSEEN_4PIN, _passes_board_and_sliver_checks, _sample_4pin_spec_kwargs,
    )
    n_req = N_UNSEEN_4PIN if n_4pin is None else int(n_4pin)
    rng = np.random.default_rng(GEN_4PIN_SEED if seed is None else int(seed))
    kws: dict[str, dict] = {}
    while len(kws) < n_req:
        kw = _sample_4pin_spec_kwargs(rng)
        tmp = ports.PortSpec("B", kw["housing_half_size_m"], kw["socket_half_size_m"], kw["pin_half_length_m"],
                             tuple(ports.PinSpec(p["center_yz_m"], p["half_size_yz_m"]) for p in kw["pins"]))
        if _passes_board_and_sliver_checks(tmp, ports):
            kws[f"F{len(kws):02d}"] = kw
    out = {}
    for nm, kw in kws.items():
        sp = _SPEC_CACHE.get(nm) or _make_spec(nm, kw)
        ports.partition_socket(sp, (0.02, 0.02))
        if _valid_partition(sp):
            _SPEC_CACHE[nm] = sp
            out[nm] = sp
    return out


def unseen_specs(suite: str) -> dict:
    if suite == "unseen_g":
        return unseen_g_specs()
    if suite == "unseen_f":
        return unseen_f_specs()
    raise ValueError(f"not an unseen suite: {suite!r}")


def register_unseen(suite: str) -> list[str]:
    """Register the suite's shapes with piper_sim.insertion.register_port_spec; returns the shape names (v2 order)."""
    from piper_sim.insertion import register_port_spec
    specs = unseen_specs(suite)
    for nm, sp in specs.items():
        register_port_spec(nm, sp)
    return list(specs)


def build_unseen_plan(suite: str, seed: int, episodes_per_shape: int = 6) -> list[dict]:
    """v2 `_build_episode_plan` for unseen suites, draw by draw. Each entry: ep_id, group, port, grasp, cluster_id,
    ep_seed, cam_seed, hole_yz_m (from ep_seed), plan_idx."""
    from mani_skill.envs.tasks.tabletop.wminsertion_v2 import geometry
    from wm.env.sampling import CONDITIONS, sample_grasp

    cond_names = list(CONDITIONS)
    shapes = list(unseen_specs(suite))
    if not shapes:
        raise RuntimeError(f"no valid shapes for {suite}")
    rng = np.random.default_rng((int(seed) + (111 if suite == "unseen_g" else 222)) & 0xFFFFFFFF)
    plan = []
    for s_idx, sh in enumerate(shapes):
        for k in range(int(episodes_per_shape)):
            ep_seed = int(rng.integers(1_000_000, 900_000_000))
            cond_name = cond_names[(s_idx + k) % len(cond_names)]
            sample_grasp(rng, cond_name)    # consumed exactly as v2 (the v2 grasp itself was ignored)
            plan.append({
                "ep_id": f"{suite}_{sh}_e{k:02d}", "group": sh, "port": sh, "grasp": f"{sh}_e{k:02d}",
                "cluster_id": sh, "ep_seed": ep_seed,
                "cam_seed": (int(seed) * 2027 + s_idx * 97 + k * 31) & 0xFFFFFFFF,
                "hole_yz_m": tuple(float(v) for v in geometry.sample_hole_offset(ep_seed)),
            })
    for i, ep in enumerate(plan):
        ep["plan_idx"] = i
    return plan
