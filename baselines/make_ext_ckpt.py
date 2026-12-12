"""Write a small controller descriptor (.pt) so the locked evaluator can load an external baseline policy.

  python baselines/make_ext_ckpt.py --out X.pt --python /path/env/bin/python --module baselines.policy_rlpd \
      --obs-mode stack8 --run-dir RUNDIR --args '{"repo": ..., "ckpt_dir": ..., "config_overrides": {...}}' [--gpu]
Never overwrites an existing file.
"""
from __future__ import annotations

import argparse
import sys
import json
from pathlib import Path

import torch

ACT_SCALE = [1.2, 1.0, 1.0, 0.08, 0.08, 0.08]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--python", required=True)
    ap.add_argument("--module", required=True)
    ap.add_argument("--obs-mode", choices=["o23", "stack8"], required=True)
    ap.add_argument("--args", required=True, help="JSON passed to <module>.load()")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--method", required=True)
    ap.add_argument("--run-dir", default=None,
                    help="training run directory: its obs_norm_sha256 file (written by the launcher) decides whether the "
                         "evaluator standardises the inputs (HANDOFF 31 P1). Required for every learned policy.")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    json.loads(a.args)
    ck = {
        "protocol": "dreamin_v2_cadfree",
        "policy_type": "external",
        "method": a.method,
        "policy": {},
        "act_scale": ACT_SCALE,
        "ext": {"python": a.python, "module": a.module, "args_json": a.args, "obs_mode": a.obs_mode, "gpu": bool(a.gpu)},
    }
    if a.module == "baselines.policy_straight":
        if a.run_dir:  # straight push decodes the raw f18 from stack8: it must get raw inputs
            raise ValueError("straight push takes no --run-dir (raw inputs only)")
        ck["ext"]["obs_norm"] = "raw"  # HANDOFF 34 B: always explicit
    else:
        if not a.run_dir:
            raise ValueError("--run-dir is required for a learned policy")
        tag = (Path(a.run_dir) / "obs_norm_sha256").read_text().strip()
        if tag != "raw":
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            from baselines.obs_norm import load

            if tag != load()[2]:
                raise ValueError(f"run {a.run_dir} was trained with obs_norm {tag}, constants file has {load()[2]}")
            ck["ext"]["obs_norm"] = tag
            # HANDOFF 34 A: a mode name the pre-P1 code (old container root) rejects, so it can never feed raw inputs
            ck["ext"]["obs_mode"] = a.obs_mode + "_std"
        else:
            ck["ext"]["obs_norm"] = "raw"  # HANDOFF 34 B: always explicit
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, out)
    print(f"wrote {out}: {ck}")


if __name__ == "__main__":
    main()
