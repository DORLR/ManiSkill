"""Shared free-space masks, linear free-space law, and locked split loader (`data/split.json`)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ENTERED_MM = 0.3


def _prev(a: np.ndarray, traj: np.ndarray, t: np.ndarray, fill: bool) -> np.ndarray:
    n = len(a)
    if n == 0:
        return np.empty(0, dtype=np.asarray(a).dtype)
    t64 = np.asarray(t, dtype=np.int64)
    out = np.r_[fill, a[:-1]]
    discont = np.r_[True, (traj[1:] != traj[:-1]) | (t64[1:] != t64[:-1] + 1)]
    out[discont] = fill
    return out


def masks(z: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    phase, traj, t = z["phase"], z["traj"], z["t"]
    contact = phase > 0
    entered = z["depth_left_mm"] < z["pin_mm"] - ENTERED_MM
    contact_prev = _prev(contact, traj, t, False)
    entered_prev = _prev(entered, traj, t, False)
    free_both = (~contact) & (~contact_prev) & (~entered) & (~entered_prev)
    return {
        "contact": contact,
        "contact_any": contact | contact_prev,
        "entered": entered,
        "free_both": free_both,
    }


def fit_law(X: np.ndarray, Y: np.ndarray, ridge: float, bias: bool = False):
    """dx ~ A u + B v (+ c if bias); X = [u, v] (n, 12), Y = dx (n, 6) -> A, B (6, 6), c (6,)."""
    X64 = np.asarray(X, dtype=np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)
    if X64.ndim != 2 or X64.shape[1] != 12 or len(X64) < 2:
        raise ValueError(f"fit_law expects X of shape (n>=2, 12), got {X64.shape}")
    if Y64.ndim != 2 or Y64.shape != (len(X64), 6):
        raise ValueError(f"fit_law expects Y of shape ({len(X64)}, 6), got {Y64.shape}")
    if bias:
        X64 = np.hstack([X64, np.ones((len(X64), 1), dtype=np.float64)])
    R = float(ridge) * np.eye(X64.shape[1], dtype=np.float64)
    if bias:
        R[-1, -1] = 1e-12
    Wm = np.linalg.solve(X64.T @ X64 + R, X64.T @ Y64)
    c = Wm[12] if bias else np.zeros(Y64.shape[1], dtype=np.float64)
    return Wm[:6].T, Wm[6:12].T, c


def free_law(u: np.ndarray, v: np.ndarray, dx: np.ndarray, fit_mask: np.ndarray, bias: bool = False):
    m = np.asarray(fit_mask, dtype=bool)
    return fit_law(np.hstack([u, v])[m], dx[m], ridge=1e-6, bias=bias)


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
