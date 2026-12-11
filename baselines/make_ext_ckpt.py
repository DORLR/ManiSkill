"""Write a small controller descriptor (.pt) so the locked evaluator can load an external baseline policy.

  python baselines/make_ext_ckpt.py --out X.pt --python /path/env/bin/python --module baselines.policy_rlpd \
      --obs-mode stack8 --args '{"repo": ..., "ckpt_dir": ...}' [--gpu]
Never overwrites an existing file.
"""
from __future__ import annotations

import argparse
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
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, out)
    print(f"wrote {out}: {ck}")


if __name__ == "__main__":
    main()
