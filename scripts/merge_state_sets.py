"""Merge multiple flat state `.npz` files with strict `train`-only enforcement on supplemental sets.

Guarantees:
  1. First input (`inputs[0]`) is the base dataset (e.g. `data/contact_v0_states.npz`) which contains
     all 53 grasps (`train`, `dev`, `test`) for downstream masked evaluation/bookkeeping.
  2. Every supplemental input (`inputs[1:]`, e.g. Stage-2 train-only blind search) is hard-verified to
     contain ONLY `train` grasps (`set(grasp) <= split['train']`); any `dev` or `test` grasp
     inside a supplemental file immediately raises `ValueError("LEAKAGE VIOLATION ...")`.
  3. Trajectory IDs `traj` in each appended dataset are shifted by the exact cumulative length of `files`
     so `files[traj[i]]` remains a 1-to-1 bijection across the entire merged dataset, exact column
     dtypes/trailing shapes match across all inputs so prefix rows `[:len(inputs[0])]` remain bit-for-bit
     identical, and duplicate inputs or duplicate trajectory paths are rejected.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = (
    CODE_ROOT.parent
    if (CODE_ROOT.name == "code" and not (CODE_ROOT / "data/split.json").exists() and (CODE_ROOT.parent / "data/split.json").exists())
    else CODE_ROOT
)
sys.path.insert(0, str(CODE_ROOT))

from blindins.analysis_common import load_locked_split  # noqa: E402

STATE_COLS: tuple[str, ...] = (
    "x",
    "xc",
    "u",
    "dx",
    "r",
    "v",
    "f_t1",
    "phase",
    "traj",
    "port",
    "grasp",
    "t",
    "depth_left_mm",
    "lateral_mm",
    "angle_deg",
    "pin_mm",
    "q7",
)
INT_COLS = frozenset({"phase", "traj", "port", "grasp", "t"})


def _resolve(p_str: str) -> Path:
    p = Path(p_str)
    return p if p.is_absolute() else (ROOT / p)


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge state .npz files with strict train-only check on supplemental inputs")
    ap.add_argument("--inputs", nargs="+", required=True, help="Ordered list of state .npz files (base first, supplements after)")
    ap.add_argument("--split", default="data/split.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if len(args.inputs) < 2:
        raise ValueError("--inputs requires at least 2 state .npz files to merge")

    split_gids = load_locked_split(_resolve(args.split))
    all_known_gids = split_gids["train"] | split_gids["dev"] | split_gids["test"]
    forbidden_supp = split_gids["dev"] | split_gids["test"]

    in_paths = [_resolve(s) for s in args.inputs]
    out_path = _resolve(args.out)
    if out_path.suffix != ".npz":
        raise ValueError(f"--out must end with .npz, got {out_path}")
    resolved_ins = [ip.resolve() for ip in in_paths]
    if len(set(resolved_ins)) != len(resolved_ins):
        raise ValueError(f"Duplicate input state files in --inputs: {[str(p) for p in in_paths]}")
    for ip in in_paths:
        if not ip.is_file():
            raise FileNotFoundError(f"Input state file not found: {ip}")
        if ip.resolve() == out_path.resolve():
            raise ValueError(f"Refusing to overwrite input state file in-place: {ip}")

    merged_cols: dict[str, list[np.ndarray]] = {k: [] for k in STATE_COLS}
    merged_files: list[str] = []
    seen_files: set[str] = set()
    ref_schema: dict[str, tuple[np.dtype, tuple[int, ...]]] = {}
    traj_offset = 0

    for idx_f, ip in enumerate(in_paths):
        with np.load(ip, allow_pickle=False) as z:
            for k in (*STATE_COLS, "files"):
                if k not in z:
                    raise KeyError(f"Missing key {k!r} in {ip}")
            files_arr = z["files"]
            if files_arr.ndim != 1:
                raise ValueError(f"'files' must be 1D array in {ip}, got shape={files_arr.shape}")
            files_cur = [str(x).replace("\\", "/") for x in files_arr.tolist()]
            if len(files_cur) == 0:
                raise ValueError(f"Empty 'files' array in {ip}")
            for fp in files_cur:
                if fp in seen_files:
                    raise ValueError(f"Duplicate trajectory path {fp!r} detected while merging {ip}")
                seen_files.add(fp)

            traj_raw = z["traj"]
            grasp_raw = z["grasp"]
            if not (traj_raw.ndim == 1 and np.issubdtype(traj_raw.dtype, np.integer)):
                raise ValueError(f"'traj' must be 1D integer array in {ip}, got {traj_raw.shape} {traj_raw.dtype}")
            if not (grasp_raw.ndim == 1 and np.issubdtype(grasp_raw.dtype, np.integer)):
                raise ValueError(f"'grasp' must be 1D integer array in {ip}, got {grasp_raw.shape} {grasp_raw.dtype}")
            n_rows = len(traj_raw)
            if n_rows == 0:
                raise ValueError(f"Empty state file: {ip}")

            g_set = set(np.unique(grasp_raw).tolist())
            unknown = g_set - all_known_gids
            if unknown:
                raise ValueError(f"Unknown grasp IDs {sorted(unknown)} in {ip}")
            if idx_f >= 1:
                leaked = g_set & forbidden_supp
                if leaked:
                    raise ValueError(
                        f"LEAKAGE VIOLATION: supplemental file {ip} contains held-out dev/test grasps: {sorted(leaked)}"
                    )

            traj_cur = traj_raw.astype(np.int32, copy=False)
            if int(traj_cur.min()) < 0 or int(traj_cur.max()) >= len(files_cur):
                raise ValueError(
                    f"Invalid traj indices [{int(traj_cur.min())}, {int(traj_cur.max())}] vs files={len(files_cur)} in {ip}"
                )

            for k in STATE_COLS:
                arr = z[k]
                if len(arr) != n_rows:
                    raise ValueError(f"Column {k!r} length {len(arr)} != {n_rows} in {ip}")
                if k in INT_COLS:
                    if arr.ndim != 1 or not np.issubdtype(arr.dtype, np.integer):
                        raise ValueError(f"Column {k!r} must be 1D integer in {ip}, got {arr.shape} {arr.dtype}")
                else:
                    if not np.issubdtype(arr.dtype, np.floating):
                        raise ValueError(f"Column {k!r} must be floating in {ip}, got {arr.dtype}")
                    if not bool(np.all(np.isfinite(arr))):
                        raise ValueError(f"Non-finite values in column {k!r} of {ip}")
                if k == "phase":
                    if int(arr.min()) < 0 or int(arr.max()) > 4:
                        raise ValueError(f"Out-of-range phase [{int(arr.min())}, {int(arr.max())}] in {ip}")

                col_schema = (arr.dtype, tuple(arr.shape[1:]))
                if idx_f == 0:
                    ref_schema[k] = col_schema
                elif col_schema != ref_schema[k]:
                    raise ValueError(
                        f"Schema mismatch on column {k!r} in {ip}: got {col_schema}, expected {ref_schema[k]} from {in_paths[0]}"
                    )

                if k == "traj":
                    merged_cols[k].append((arr.astype(np.int64) + traj_offset).astype(arr.dtype))
                else:
                    merged_cols[k].append(arr.copy())
            merged_files.extend(files_cur)
            traj_offset += len(files_cur)
            print(
                f"[{idx_f}] {ip.name}: rows={n_rows}, trajs={len(files_cur)}, grasps={len(g_set)} "
                f"(train_only={g_set.issubset(split_gids['train'])})",
                flush=True,
            )

    out_arrays = {k: np.concatenate(v, axis=0) for k, v in merged_cols.items()}
    out_arrays["files"] = np.asarray(merged_files)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f"{out_path.stem}.{os.getpid()}.tmp.npz")
    try:
        np.savez_compressed(tmp, **out_arrays)
        os.replace(tmp, out_path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    counts = np.bincount(out_arrays["phase"], minlength=5)
    print(
        f"Merged -> {out_path}: total_rows={len(out_arrays['traj'])}, total_trajs={len(merged_files)}, "
        f"phases={counts.tolist()}",
        flush=True,
    )


if __name__ == "__main__":
    main()
