"""Offline pre-launch check of the Trillium learner's arguments (2026-11-29, review S2): the ARGS array of
trillium_learner.sh, parsed by b313334's own train_wm320 argparse (the code the learner runs), against the rs2
learner's first start record, with the args gate of trillium_lib.py (gate_problems: the args may differ only in
data, out, online, wm_batch, bc_batch, accum, device, resume; the split identity must be equal; the step must hold
160 windows and 320 imitation samples, here 4 GPUs x wm_batch x accum and 4 x bc_batch x accum).

    python trillium_args_check.py <b313334 world_model> <rs2 learner log.jsonl> <fast copy manifest.json> [run] [pool]

The split identity of the Trillium start record is its fast copy's manifest "split" (train_wm320 provenance); the
Trillium copy is the rs2 fast copy (give rs2's manifest.json). Prints the parsed args, the gate's verdict; exit 0 when
it passes. CPU only; nothing is trained (parse_args is intercepted before main does any work).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shlex
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TL_PROJECT = "/project/rrg-cglee/qingxin/automate"
SCRATCH = "/scratch/qingxin/automate"
WORLD = 4                                                     # torchrun --nproc_per_node 4


class Parsed(Exception):
    pass


def learner_argv(script: Path, run: str, pool: str) -> list[str]:
    """trillium_learner.sh's ARGS=( ... ) with its variables as a job on Trillium sets them."""
    t = script.read_text()
    body = t[t.index("ARGS=(") + len("ARGS=("):]
    body = body[:body.index(")\n")]
    for k, v in (("$TL_PROJECT", TL_PROJECT), ("$RUN", f"{SCRATCH}/runs/{run}"), ("$POOL", f"{SCRATCH}/pools/{pool}")):
        body = body.replace(k, v)
    return shlex.split(body)


def parse_with(train_py: Path, argv: list[str]) -> dict:
    """vars() of the namespace b313334's train_wm320.main parses from argv (parse_args intercepted)."""
    sys.path.insert(0, str(train_py.parent))
    sys.path.insert(0, str(train_py.parents[2] / "src"))
    spec = importlib.util.spec_from_file_location("train_wm320_b313334", train_py)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    box = {}
    orig = argparse.ArgumentParser.parse_args

    def grab(self, args=None, namespace=None):
        box["ns"] = orig(self, args, namespace)
        raise Parsed

    argparse.ArgumentParser.parse_args = grab
    old = sys.argv
    try:
        sys.argv = ["train_wm320.py"] + argv
        m.main()
    except Parsed:
        pass
    finally:
        argparse.ArgumentParser.parse_args = orig
        sys.argv = old
    if "ns" not in box:
        raise SystemExit("train_wm320.main did not parse its arguments")
    return vars(box["ns"])


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__, file=sys.stderr)
        return 2
    wm, rs2_log, manifest = Path(argv[0]), Path(argv[1]), Path(argv[2])
    run = argv[3] if len(argv) > 3 else "am_tri_s0"
    pool = argv[4] if len(argv) > 4 else "am_tri_pool_s0"
    spec = importlib.util.spec_from_file_location("trillium_lib", HERE / "trillium_lib.py")
    TL = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(TL)
    args = parse_with(wm / "scripts" / "train" / "train_wm320.py", learner_argv(HERE / "trillium_learner.sh", run, pool))
    tri = {"args": args, "split": json.loads(manifest.read_text()).get("split"),
           "windows_per_step": WORLD * args["wm_batch"] * args["accum"],
           "imitation_samples_per_step": WORLD * args["bc_batch"] * args["accum"]}
    ref = TL.start_ref(rs2_log.read_text())
    if ref is None:
        raise SystemExit(f"no start record in {rs2_log}")
    probs = TL.gate_problems(tri, ref)
    print("trillium args:", json.dumps(args, sort_keys=True))
    print("allowed differences:", json.dumps({k: [args.get(k), ref["args"].get(k)] for k in TL.ARGS_MAY_DIFFER
                                              if args.get(k) != ref["args"].get(k)}, sort_keys=True))
    print("windows / imitation per step:", tri["windows_per_step"], tri["imitation_samples_per_step"],
          "| split:", json.dumps(tri["split"], sort_keys=True))
    print("GATE OK" if not probs else "GATE DIFF " + json.dumps(probs, sort_keys=True))
    return 0 if not probs else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
