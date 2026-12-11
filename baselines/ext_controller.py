"""Evaluator-side controller for baselines whose policies live in another Python env (DreamerV3, TD-MPC2, RLPD,
WSRL, BC). Loaded by `scripts/eval_live_cam.load_controller` for checkpoints with policy_type == "external".

The evaluator hands `act()` the 8-frame f18 history (144 numbers, oldest first, x_0 repeated before the start).
Each call is one control step; we take the newest frame f18_t, update the running search record exactly as the
training env does (O23Tracker: cov5 of x+eps relative to its first value), and send either o23_t ('o23') or the
last 8 o23 frames ('stack8', frames before t=0 repeat o23_0) to the policy process. The returned normalized
action is clipped to [-1, 1] (as the training env does) and scaled by ACT_SCALE to mm.
"""
from __future__ import annotations

import os
import secrets
import subprocess
import tempfile
from collections import deque
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np
import torch

from blindins.core import ACT_SCALE, HIST

ROOT = Path(__file__).resolve().parents[1]
F18 = 18
STACK = HIST


class _Cov:
    """Same arithmetic as baselines.blind_env_core.O23Tracker (kept dependency-free of the simulator)."""

    def __init__(self, xg_init):
        self.xg_init = np.asarray(xg_init, dtype=np.float64).copy()
        self.cov = np.zeros(5, dtype=np.float64)

    def make(self, f18: np.ndarray) -> np.ndarray:
        xg = f18[:6].astype(np.float64)
        dx0 = float(xg[0] - self.xg_init[0])
        dy = float(xg[1] - self.xg_init[1])
        dz = float(xg[2] - self.xg_init[2])
        self.cov[0] = min(self.cov[0], dy)
        self.cov[1] = max(self.cov[1], dy)
        self.cov[2] = min(self.cov[2], dz)
        self.cov[3] = max(self.cov[3], dz)
        self.cov[4] = max(self.cov[4], dx0)
        return np.concatenate([f18.astype(np.float32), np.array(self.cov, dtype=np.float32)]).astype(np.float32)


class ExternalController:
    def __init__(self, ck: dict):
        ext = ck["ext"]
        self.python = str(ext["python"])
        self.module = str(ext["module"])
        self.args = str(ext["args_json"])
        self.obs_mode = str(ext["obs_mode"])
        self.gpu = bool(ext.get("gpu", False))
        if self.obs_mode not in ("o23", "stack8"):
            raise ValueError(self.obs_mode)
        self.act_scale = torch.tensor(np.asarray(ACT_SCALE, dtype=np.float32))
        self._conn = None
        self._proc = None
        self._t = 0
        self._cov = None
        self._frames = None

    def _start(self) -> None:
        tmp = tempfile.mkdtemp(prefix="extpol_")
        address = os.path.join(tmp, "sock")
        authkey = secrets.token_bytes(16)
        listener = Listener(address, family="AF_UNIX", authkey=authkey)
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env.update(JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
                   TF_CPP_MIN_LOG_LEVEL="2", WANDB_MODE="disabled")
        if not self.gpu:  # TD-MPC2's official code is cuda-only; every other policy runs on CPU
            env["CUDA_VISIBLE_DEVICES"] = ""
        self._proc = subprocess.Popen(
            [self.python, "-u", str(ROOT / "baselines" / "ext_policy_server.py"), address, authkey.hex(), self.module, self.args],
            cwd=str(ROOT), env=env, stdout=subprocess.DEVNULL, stderr=open(os.path.join(tmp, "server.log"), "ab"),
        )
        self._conn = listener.accept()
        listener.close()
        msg = self._conn.recv()
        if msg[0] != "ready":
            raise RuntimeError(f"external policy server failed:\n{msg[1]}")

    def _call(self, *msg):
        if self._conn is None:
            self._start()
        self._conn.send(msg)
        out = self._conn.recv()
        if out[0] == "err":
            raise RuntimeError(f"external policy error:\n{out[1]}")
        return out

    def reset(self, batch_size: int = 1, seed: int | None = None) -> None:
        if int(batch_size) != 1:
            raise ValueError("ExternalController supports batch 1")
        self._call("reset", int(seed) if seed is not None else 0)
        self._t = 0
        self._cov = None
        self._frames = None

    def act(self, obs: torch.Tensor, noise: bool = False):
        if noise:
            raise ValueError("evaluation only (noise=False)")
        o = obs.detach().cpu().numpy().astype(np.float32)
        if o.shape != (1, STACK * F18):
            raise ValueError(f"expected (1, {STACK * F18}), got {o.shape}")
        if self._frames is None and self._t != 0:
            raise RuntimeError("act() before reset()")
        f18 = o[0, -F18:]
        if self._t == 0:
            self._cov = _Cov(f18[:6])
        o23 = self._cov.make(f18)
        if self._t == 0:
            self._frames = deque([o23] * STACK, maxlen=STACK)
        else:
            self._frames.append(o23)
        self._t += 1
        x = o23 if self.obs_mode == "o23" else np.concatenate(list(self._frames)).astype(np.float32)
        a = np.clip(np.asarray(self._call("act", x.tobytes())[1], dtype=np.float64), -1.0, 1.0)
        a_mm = torch.from_numpy((a * ACT_SCALE.astype(np.float64))[None, :])
        return a_mm, None

    def eval(self):
        return self

    def to(self, *_a, **_k):
        return self

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.send(("close",))
                self._conn.recv()
            except Exception:  # noqa: BLE001
                pass
            self._conn = None
        if self._proc is not None:
            try:
                self._proc.wait(timeout=10)
            except Exception:  # noqa: BLE001
                self._proc.kill()
            self._proc = None

    def __del__(self):
        self.close()
