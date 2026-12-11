"""Client side of the shared DreamIn v2 environment. Needs only the standard library and numpy.

`BlindEnvClient(seed, obs_mode, log_path)` starts `blind_env_server.py` with the simulator python and exposes
reset()/step() with the old-gym 4-tuple. Framework adapters (gym / embodied) wrap this class.
"""
from __future__ import annotations

import atexit
import json
import os
import secrets
import subprocess
import tempfile
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SIM_PY = os.environ.get("BLIND_SIM_PY", "/root/miniconda3/envs/wmins/bin/python")
HORIZON = 240
ACT_DIM = 6


class BlindEnvClient:
    def __init__(self, seed: int, obs_mode: str = "stack8", log_path: str | None = None, **core_kw):
        self._tmp = tempfile.mkdtemp(prefix="blindenv_")
        address = os.path.join(self._tmp, "sock")
        authkey = secrets.token_bytes(16)
        listener = Listener(address, family="AF_UNIX", authkey=authkey)
        kw = dict(seed=int(seed), obs_mode=obs_mode, **core_kw)
        env = dict(os.environ)
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[k] = "1"
        env.pop("PYTHONPATH", None)
        env["JAX_PLATFORMS"] = "cpu"
        env["CUDA_VISIBLE_DEVICES"] = ""
        self._log = open(log_path, "ab") if log_path else subprocess.DEVNULL
        self._proc = subprocess.Popen(
            [SIM_PY, "-u", str(ROOT / "baselines" / "blind_env_server.py"), address, authkey.hex(), json.dumps(kw)],
            cwd=str(ROOT), env=env, stdout=self._log, stderr=subprocess.STDOUT,
        )
        self._conn = listener.accept()
        listener.close()
        msg = self._conn.recv()
        if msg[0] != "ready":
            raise RuntimeError(f"blind env server failed to start:\n{msg[1]}")
        self.obs_dim = int(msg[1])
        self.horizon = HORIZON
        self.act_dim = ACT_DIM
        self._closed = False
        atexit.register(self.close)

    def _call(self, *msg):
        self._conn.send(msg)
        out = self._conn.recv()
        if out[0] == "err":
            raise RuntimeError(f"blind env server error:\n{out[1]}")
        return out

    def _obs(self, b: bytes) -> np.ndarray:
        o = np.frombuffer(b, dtype=np.float32).copy()
        assert o.shape == (self.obs_dim,)
        return o

    def reset(self, spec: dict | None = None) -> np.ndarray:
        return self._obs(self._call("reset", spec)[1])

    def step(self, action):
        a = [float(v) for v in np.asarray(action, dtype=np.float64).reshape(ACT_DIM)]
        _, ob, r, done, info = self._call("step", a)
        return self._obs(ob), r, done, info

    def stats(self) -> dict:
        return self._call("stats")[1]

    def close(self) -> None:
        if getattr(self, "_closed", True):
            return
        self._closed = True
        try:
            self._call("close")
        except Exception:  # noqa: BLE001
            pass
        try:
            self._conn.close()
            self._proc.wait(timeout=30)
        except Exception:  # noqa: BLE001
            self._proc.kill()
        if self._log is not subprocess.DEVNULL:
            self._log.close()
