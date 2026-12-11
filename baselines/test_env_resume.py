"""Simulator resume check: core A runs N episodes, saves get_state(), runs K more; a fresh core B restores the state
and runs the same K episodes with the same actions. The task sequence (grasp, placement error eps, u_cap) must be
identical; observations are compared too and reported (bit-exact equality is not guaranteed because the motion
planner's own RNGs are not part of the state; see BlindInsertionCore.set_state).

  python baselines/test_env_resume.py [--n 7] [--k 6] [--seed 3]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines.blind_env_core import BlindInsertionCore  # noqa: E402


def run_eps(core, k, act_rng):
    out = []
    for _ in range(k):
        o = core.reset()
        rec = {"gid": int(core.rec["gid"]), "eps": core.eps.copy(), "u_cap": core.u_cap, "obs": [o]}
        done = False
        while not done:
            o, r, done, info = core.step(act_rng.uniform(-0.3, 0.3, 6))
            rec["obs"].append(o)
        rec["obs"] = np.stack(rec["obs"])
        out.append(rec)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=7)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    A = BlindInsertionCore(seed=a.seed)
    run_eps(A, a.n, np.random.default_rng(0))
    st = A.get_state()
    ea = run_eps(A, a.k, np.random.default_rng(1))
    A.close()
    B = BlindInsertionCore(seed=a.seed + 1000)  # different seed: everything must come from the restored state
    B.set_state(st)
    eb = run_eps(B, a.k, np.random.default_rng(1))
    B.close()
    task_same = all(x["gid"] == y["gid"] and np.array_equal(x["eps"], y["eps"]) and x["u_cap"] == y["u_cap"]
                    for x, y in zip(ea, eb))
    obs_same = [bool(np.array_equal(x["obs"], y["obs"])) for x, y in zip(ea, eb)]
    obs_diff = [float(np.abs(x["obs"] - y["obs"]).max()) for x, y in zip(ea, eb)]
    print(f"state at episode {a.n}: setup_key={st['setup_key']} eps_on_setup={st['eps_on_setup']}")
    print("task sequence identical:", task_same)
    print("obs bit-identical per episode:", obs_same, "max abs diff:", [round(d, 6) for d in obs_diff])
    sys.exit(0 if task_same else 1)


if __name__ == "__main__":
    main()
