"""Fixed per-dimension input standardisation shared by ALL five baselines (HANDOFF 31, P1).

DreamIn's deployed policy z-scores every input (blindins/gru_policy.py: set_stats / _norm, floor sd < 1e-2 -> 1).
The baselines receive the same kind of input: o23' = (o23 - mu) / sd per dimension, with mu / sd = the per-dimension
mean / std (torch-style, ddof=1) of the converted offline pool's o23 frames (all 1280 x 121 frames), sd < 1e-2 -> 1.
stack8 is 8 normalised o23 frames (the constants tiled over the frames).

Applied in exactly three places, all through `normalize_o23`:
  * the online env (baselines/blind_env_core.BlindInsertionCore._obs) when BL_OBS_NORM points at the constants file;
  * the pool (baselines/convert_pool.py --normalize_from RAW --out STD): a new pool file whose meta records the constants' sha256;
  * the evaluator (baselines/ext_controller.py) for descriptors carrying ext["obs_norm"] = that sha256.
Every consumer checks the sha256, so normalised and raw data can never be mixed silently.

Constants file: baselines/obs_norm_o23.json (made once by `python -m baselines.obs_norm --make POOL`).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

O23_DIM = 23
SD_FLOOR = 1e-2  # DreamIn's rule (gru_policy.set_stats, train_cam_dyna critic stats)
DEFAULT_FILE = Path(__file__).resolve().parent / "obs_norm_o23.json"

_CACHE: dict[str, tuple[np.ndarray, np.ndarray, str]] = {}


def _sha(mu: np.ndarray, sd: np.ndarray) -> str:
    return hashlib.sha256(np.concatenate([mu, sd]).astype("<f8").tobytes()).hexdigest()


def load(path: str | os.PathLike | None = None) -> tuple[np.ndarray, np.ndarray, str]:
    """(mu, sd, sha256) from the constants file; the stored sha256 must match the numbers."""
    p = str(Path(path) if path else DEFAULT_FILE)
    if p not in _CACHE:
        d = json.loads(Path(p).read_text())
        mu = np.asarray(d["mu"], np.float64)
        sd = np.asarray(d["sd"], np.float64)
        if mu.shape != (O23_DIM,) or sd.shape != (O23_DIM,) or not (sd > 0).all():
            raise ValueError(f"bad obs-norm constants in {p}")
        sha = _sha(mu, sd)
        if sha != d["sha256"]:
            raise ValueError(f"obs-norm constants in {p} do not match their sha256")
        _CACHE[p] = (mu, sd, sha)
    return _CACHE[p]


def env_constants() -> tuple[np.ndarray, np.ndarray, str] | None:
    """Constants named by BL_OBS_NORM (set by baselines/paths.sh), or None when the variable is unset/empty."""
    p = os.environ.get("BL_OBS_NORM", "")
    return load(p) if p else None


def normalize_o23(o23: np.ndarray, consts: tuple[np.ndarray, np.ndarray, str]) -> np.ndarray:
    """(..., 23) float -> (..., 23) float32, computed in float64 (identical in env, pool and evaluator)."""
    mu, sd, _ = consts
    o = np.asarray(o23, np.float64)
    if o.shape[-1] != O23_DIM:
        raise ValueError(o.shape)
    return ((o - mu) / sd).astype(np.float32)


def normalize_stack8(st: np.ndarray, consts) -> np.ndarray:
    """(..., 8*23) raw stack8 -> normalised stack8 (each 23-number frame normalised)."""
    s = np.asarray(st)
    return normalize_o23(s.reshape(s.shape[:-1] + (-1, O23_DIM)), consts).reshape(s.shape)


def pool_sha(path: str | os.PathLike) -> str | None:
    """The obs-norm sha256 recorded in a converted pool's meta (None for a raw pool)."""
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
    return meta.get("obs_norm_sha256")


def check_pool(path: str | os.PathLike) -> None:
    """Refuse a pool whose normalisation differs from the env's (BL_OBS_NORM): both raw or both the same constants."""
    c = env_constants()
    want = c[2] if c else None
    got = pool_sha(path)
    if got != want:
        raise ValueError(f"pool {path} obs_norm_sha256={got} but env BL_OBS_NORM gives {want}: refusing to mix "
                         "normalised and raw observations (HANDOFF 31 P1)")


def make(pool_path: str, out: str) -> None:
    with np.load(pool_path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        if meta.get("obs_norm_sha256"):
            raise ValueError("pool is already normalised")
        o23 = z["o23"].astype(np.float64).reshape(-1, O23_DIM)
    mu = o23.mean(0)
    sd = o23.std(0, ddof=1)
    floored = sd < SD_FLOOR
    sd = np.where(floored, 1.0, sd)
    sha = _sha(mu, sd)
    d = {"mu": mu.tolist(), "sd": sd.tolist(), "sha256": sha, "floored_dims": np.nonzero(floored)[0].tolist(),
         "n_frames": int(o23.shape[0]), "source_pool": os.path.basename(pool_path),
         "source_pool_sha256": hashlib.sha256(Path(pool_path).read_bytes()).hexdigest(),
         "rule": "per-dim mean / std (ddof=1) over all pool o23 frames; sd < 1e-2 -> 1 (DreamIn gru_policy.set_stats)"}
    if Path(out).exists():
        raise FileExistsError(out)
    Path(out).write_text(json.dumps(d, indent=1))
    print(json.dumps(d, indent=1))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--make", required=True, help="raw converted pool .npz")
    ap.add_argument("--out", default=str(DEFAULT_FILE))
    a = ap.parse_args()
    make(a.make, a.out)
