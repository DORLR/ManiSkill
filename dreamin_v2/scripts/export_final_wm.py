"""Export a standalone final world-model bundle (`wm_final.pt`) from a completed `train_state.pt`.

Defaults to `<run-dir>/wm_final.pt` so it NEVER overwrites round-indexed `wm_r{k}.pt` snapshots
written by `train_cam_dyna.py` (`wm_r{r_idx + 1}.pt`). Validates `completed_round`, `wm_type`,
`cfg`, and finite tensor contents before writing atomically.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

VALID_WM_TYPES = frozenset({"cat_ar_resmlp_ens", "cont_mse_resmlp_ens"})


def _atomic_torch_save(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp{path.suffix}")
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def main() -> None:
    ap = argparse.ArgumentParser(description="Export verified final wm_bundle from train_state.pt")
    ap.add_argument("--run-dir", required=True, help="Run directory containing train_state.pt")
    ap.add_argument("--out", default="", help="Optional output path (defaults to <run-dir>/wm_final.pt)")
    ap.add_argument("--min-round", type=int, default=17, help="Minimum required completed_round (default: 17)")
    ap.add_argument("--expected-wm-type", default="", help="Optional required wm_type check")
    args = ap.parse_args()

    if int(args.min_round) < 0:
        raise ValueError(f"--min-round must be >= 0, got {args.min_round}")

    run_dir = Path(args.run_dir).resolve()
    state_p = run_dir / "train_state.pt"
    if not state_p.is_file():
        raise FileNotFoundError(f"train_state.pt not found: {state_p}")

    ck = torch.load(state_p, map_location="cpu", weights_only=True)
    if not isinstance(ck, dict):
        raise ValueError(f"Expected dict checkpoint in {state_p}, got {type(ck).__name__}")
    comp_r = ck.get("completed_round")
    if isinstance(comp_r, bool) or not isinstance(comp_r, int) or comp_r < int(args.min_round):
        raise ValueError(f"Incomplete run in {state_p}: completed_round={comp_r!r} < min_round={int(args.min_round)}")

    bundle = ck.get("wm_bundle")
    if not isinstance(bundle, dict) or not isinstance(bundle.get("state_dict"), dict):
        raise ValueError(f"Missing valid 'wm_bundle' in {state_p}")
    if not isinstance(bundle.get("cfg"), dict) or not bundle["cfg"]:
        raise ValueError(f"Missing valid 'cfg' dict inside wm_bundle in {state_p}")
    wm_type = str(bundle.get("wm_type", ""))
    if wm_type not in VALID_WM_TYPES:
        raise ValueError(f"Unexpected wm_type={wm_type!r} in {state_p}; expected one of {sorted(VALID_WM_TYPES)}")
    if args.expected_wm_type and wm_type != str(args.expected_wm_type):
        raise ValueError(f"wm_type mismatch: got {wm_type!r}, expected {args.expected_wm_type!r}")

    sd = bundle["state_dict"]
    if not sd:
        raise ValueError(f"Empty wm_bundle['state_dict'] in {state_p}")
    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            raise ValueError(f"Non-tensor entry {k!r} in wm_bundle['state_dict']")
        if v.is_floating_point() and not bool(torch.isfinite(v).all().item()):
            raise ValueError(f"Non-finite tensor {k!r} in wm_bundle['state_dict']")

    out_p = Path(args.out).resolve() if args.out else (run_dir / "wm_final.pt")
    _atomic_torch_save(bundle, out_p)
    print(f"[EXPORT WM] {state_p} (completed_round={comp_r}, wm_type={wm_type}) -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
