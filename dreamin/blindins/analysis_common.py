"""Grasp ids and the locked split loader (`data/split.json`)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PORT_TO_ID: dict[str, int] = {"A": 0, "B": 1, "C": 2, "D": 3}


def parse_gid(port: str, grasp: str) -> int:
    """Parse canonical integer grasp ID `100 * PORT_TO_ID[port] + idx` with strict validation."""
    if port not in PORT_TO_ID:
        raise ValueError(f"Unknown port {port!r}; expected one of {sorted(PORT_TO_ID)}")
    parts = str(grasp).split("_g")
    if len(parts) != 2 or parts[0] != port or not (parts[1].isascii() and parts[1].isdigit()):
        raise ValueError(f"Malformed grasp name {grasp!r} for port {port!r}")
    idx = int(parts[1])
    if not (0 <= idx < 100):
        raise ValueError(f"Grasp index {idx} out of range [0, 99] in {grasp!r}")
    return idx + 100 * PORT_TO_ID[port]


def load_locked_split(split_path: str | Path) -> dict[str, set[int]]:
    """Load `data/split.json` and return disjoint integer gid sets `{'train', 'dev', 'test'}`."""
    p = Path(split_path)
    if not p.is_file():
        raise FileNotFoundError(f"Split file not found: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    splits = raw.get("splits", {})
    out: dict[str, set[int]] = {}
    for k in ("train", "dev", "test"):
        if k not in splits or not splits[k]:
            raise ValueError(f"Missing or empty split {k!r} in {p}")
        gids: set[int] = set()
        for item in splits[k]:
            gid = int(item["gid"])
            if "port" in item and "grasp" in item:
                expected_gid = parse_gid(str(item["port"]), str(item["grasp"]))
                if gid != expected_gid:
                    raise ValueError(
                        f"Split {k!r} gid mismatch for {item['grasp']}: gid={gid} != expected {expected_gid}"
                    )
            gids.add(gid)
        if len(gids) != len(splits[k]):
            raise ValueError(f"Duplicate gid inside split {k!r} in {p}")
        out[k] = gids
    if not (out["train"].isdisjoint(out["dev"]) and out["train"].isdisjoint(out["test"]) and out["dev"].isdisjoint(out["test"])):
        raise ValueError(f"Overlapping splits detected in {p}!")
    if len(out["train"]) != 32 or len(out["dev"]) != 9 or len(out["test"]) != 12:
        raise ValueError(
            f"Unexpected split counts in {p}: train={len(out['train'])}, dev={len(out['dev'])}, test={len(out['test'])}"
        )
    return out


def assert_strictly_train_grasps(grasp_arr: np.ndarray, is_heldout: np.ndarray, split_gids: dict[str, set[int]]) -> None:
    """Hard-abort if any `dev` or `test` grasp has `is_heldout == False`, or if training set is empty."""
    if not (isinstance(grasp_arr, np.ndarray) and grasp_arr.ndim == 1 and np.issubdtype(grasp_arr.dtype, np.integer)):
        raise ValueError(
            f"grasp_arr must be a 1D integer ndarray, got shape={getattr(grasp_arr, 'shape', None)} dtype={getattr(grasp_arr, 'dtype', None)}"
        )
    if not (isinstance(is_heldout, np.ndarray) and is_heldout.ndim == 1 and is_heldout.dtype == np.bool_):
        raise ValueError("is_heldout must be a 1D bool array")
    if len(is_heldout) != len(grasp_arr):
        raise ValueError(f"Length mismatch: is_heldout={len(is_heldout)} vs grasp_arr={len(grasp_arr)}")
    active_gids = set(np.unique(grasp_arr[~is_heldout]).tolist())
    if not active_gids:
        raise ValueError("Empty training grasp set: all rows were marked held-out!")
    forbidden = split_gids["dev"] | split_gids["test"]
    leaked = active_gids & forbidden
    if leaked:
        raise ValueError(f"LEAKAGE VIOLATION: held-out dev/test grasps entered training set: {sorted(leaked)}")
    unknown = active_gids - split_gids["train"]
    if unknown:
        raise ValueError(f"LEAKAGE VIOLATION: non-train grasps entered training set: {sorted(unknown)}")
