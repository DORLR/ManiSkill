"""Resume states for the borrowed baseline codebases (DreamIn v2 baselines).

A resume state is one directory <root>/state_<step>/ holding
  arrays.npz   numpy arrays (replay buffer contents up to its size); uncompressed by default, zip-deflated when
               BL_RESUME_COMPRESS=1 (container disk budget: stack8 observations deflate ~8x; storage only, the
               arrays read back are identical, and every array is read back and compared before the state is used)
  meta.pkl     everything else (agent bytes, RNG objects/states, counters, simulator states)
It is written to a temporary directory first and renamed, so a crash never leaves a half-written state; older
states are deleted only after the new one is complete. Only the newest state is kept (BL_RESUME_KEEP_ALL=1 keeps
all; used by the resume equivalence test).
"""
from __future__ import annotations

import os
import pickle
import shutil
from pathlib import Path

import numpy as np


def _same_bytes(x: np.ndarray, y: np.ndarray, chunk: int = 64 << 20) -> bool:
    bx = np.ascontiguousarray(x).reshape(-1).view(np.uint8)
    by = np.ascontiguousarray(y).reshape(-1).view(np.uint8)
    if bx.size != by.size:
        return False
    return all(np.array_equal(bx[i:i + chunk], by[i:i + chunk]) for i in range(0, bx.size, chunk))


def save_state(root: str, step: int, arrays: dict, meta: dict) -> str:
    root_p = Path(root)
    root_p.mkdir(parents=True, exist_ok=True)
    final = root_p / f"state_{int(step)}"
    if final.exists():
        raise FileExistsError(final)
    for stale in root_p.glob(".tmp_state_*"):  # left by a process killed while saving (one writer per directory)
        shutil.rmtree(stale, ignore_errors=True)
    tmp = root_p / f".tmp_state_{int(step)}_{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    with open(tmp / "arrays.npz", "wb") as f:
        (np.savez_compressed if os.environ.get("BL_RESUME_COMPRESS") == "1" else np.savez)(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    with np.load(tmp / "arrays.npz", allow_pickle=False) as z:  # verify before older states are deleted
        if sorted(z.files) != sorted(arrays):
            raise IOError(f"{tmp}: arrays.npz keys differ")
        for k, v in arrays.items():  # bitwise: NaN rows (TD-MPC2 reset rows) must compare equal to themselves
            r, a = z[k], np.asarray(v)  # one decoded copy per key; compared in 64 MiB slices (small temporaries)
            if r.dtype != a.dtype or r.shape != a.shape or not _same_bytes(r, a):
                raise IOError(f"{tmp}: arrays.npz entry {k} does not read back identically")
            del r
    with open(tmp / "meta.pkl", "wb") as f:
        pickle.dump(dict(meta, step=int(step)), f, pickle.HIGHEST_PROTOCOL)
        f.flush()
        os.fsync(f.fileno())
    os.rename(tmp, final)
    dfd = os.open(root_p, os.O_RDONLY)  # make the rename durable before older states are deleted
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)
    if os.environ.get("BL_RESUME_KEEP_ALL") == "1":
        return str(final)
    for old in root_p.glob("state_*"):
        if old != final:
            shutil.rmtree(old)
    return str(final)


def load_latest(root: str):
    """-> (step, arrays, meta); arrays is an open NpzFile read one key at a time (keeps the RAM peak low):
    close it after use. Raises if there is no state."""
    states = sorted(Path(root).glob("state_*"), key=lambda p: int(p.name.split("_")[1]))
    if not states:
        raise FileNotFoundError(f"no resume state in {root}")
    d = states[-1]
    with open(d / "meta.pkl", "rb") as f:
        meta = pickle.load(f)
    arrays = np.load(d / "arrays.npz")
    assert int(d.name.split("_")[1]) == meta["step"]
    return meta["step"], arrays, meta


def rng_state(g):
    """Plain-data state of a numpy Generator (incl. gym's subclass, which does not unpickle) or RandomState."""
    if hasattr(g, "bit_generator"):
        return {"kind": "generator", "state": g.bit_generator.state}
    return {"kind": "randomstate", "state": g.get_state()}


def set_rng_state(g, st) -> None:
    """Restore rng_state() output into an existing generator object of the same kind."""
    if st["kind"] == "generator":
        g.bit_generator.state = st["state"]
    else:
        g.set_state(st["state"])


def buffer_arrays(dataset_dict: dict, size: int, prefix: str = "buf/") -> dict:
    out = {}
    for k, v in dataset_dict.items():
        if isinstance(v, dict):
            out.update(buffer_arrays(v, size, f"{prefix}{k}/"))
        else:
            out[prefix + k] = v[:size]
    return out


def fill_buffer(dataset_dict: dict, arrays: dict, size: int, prefix: str = "buf/") -> None:
    for k, v in dataset_dict.items():
        if isinstance(v, dict):
            fill_buffer(v, arrays, size, f"{prefix}{k}/")
        else:
            a = arrays[prefix + k]
            assert a.shape == (size, *v.shape[1:]) and a.dtype == v.dtype, (k, a.shape, a.dtype, v.shape, v.dtype)
            v[:size] = a
