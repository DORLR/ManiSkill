"""Wiring check B: the evaluator's native StraightPushController run as an EXTERNAL policy, i.e. through the same
adapter as RLPD / WSRL / BC (ext_controller: o23 stack8 built from the evaluator's f18 history, policy process,
normalized action clipped to [-1, 1] and scaled by ACT_SCALE). The policy recovers the 8 f18 frames from the stack8
vector (first 18 numbers of each o23 frame) and returns the straight push command / ACT_SCALE.
Runs in the simulator python (needs blindins). args: {}
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from blindins.closed_loop_spiral import StraightPushController  # noqa: E402
from blindins.core import ACT_SCALE  # noqa: E402


class _Pol:
    def __init__(self, args):
        self.c = StraightPushController()

    def reset(self, seed: int) -> None:
        self.c.reset(1)

    def act(self, obs: np.ndarray) -> np.ndarray:
        f18 = np.asarray(obs, np.float32).reshape(8, 23)[:, :18].reshape(1, 144)
        a_mm, _ = self.c.act(torch.from_numpy(f18))
        return a_mm.numpy()[0].astype(np.float64) / ACT_SCALE.astype(np.float64)


def load(args):
    return _Pol(args)
