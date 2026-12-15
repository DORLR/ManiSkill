"""PiPER "grasps" = the v2 split items (port, episode_seed); the hole offset of each comes from the same
WMInsertion-v2 sampler as in v2 (`geometry.sample_hole_offset(episode_seed)`, U(+-20 mm)^2), so train / dev / test
keep v2's identities. The grasp pose itself is the fixed PiPER nominal grasp + per-episode jitter
(piper_sim.insertion.sample_episode_spec); split.json pitch/pos are ignored as in v2 (`plan_grasp_ignored`)."""
from __future__ import annotations

import json
from pathlib import Path

from blindins.analysis_common import PORT_TO_ID, parse_gid

DEFAULT_SPLIT = Path(__file__).resolve().parents[1] / "data_meta" / "split.json"


def load_split_grasps(split_path: str | Path = DEFAULT_SPLIT) -> dict[str, list[dict]]:
    """Return {"train": [...32], "dev": [...9], "test": [...12]}; each record: grasp, port, port_id, gid, split,
    episode_seed, hole_yz_m (tuple, metres)."""
    from mani_skill.envs.tasks.tabletop.wminsertion_v2 import geometry

    raw = json.loads(Path(split_path).read_text(encoding="utf-8"))
    out: dict[str, list[dict]] = {}
    for sp in ("train", "dev", "test"):
        recs = []
        for item in raw["splits"][sp]:
            gid = parse_gid(str(item["port"]), str(item["grasp"]))
            if gid != int(item["gid"]):
                raise ValueError(f"gid mismatch in {split_path}: {gid} != {item['gid']}")
            recs.append({
                "grasp": str(item["grasp"]), "port": str(item["port"]), "port_id": PORT_TO_ID[str(item["port"])],
                "gid": gid, "split": sp, "episode_seed": int(item["episode_seed"]),
                "hole_yz_m": tuple(float(v) for v in geometry.sample_hole_offset(int(item["episode_seed"]))),
            })
        recs.sort(key=lambda r: (r["port"], r["grasp"]))
        out[sp] = recs
    if [len(out[s]) for s in ("train", "dev", "test")] != [32, 9, 12]:
        raise RuntimeError("split.json must hold 32 / 9 / 12 grasps")
    ids = [set(r["gid"] for r in out[s]) for s in out]
    if ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]:
        raise RuntimeError("split overlap")
    return out
