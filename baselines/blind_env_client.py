"""Client side of the shared DreamIn v2 environment. Needs only the standard library and numpy.

`BlindEnvClient(seed, obs_mode, log_path)` starts `blind_env_server.py` with the simulator python and exposes
reset()/step() with the old-gym 4-tuple. Framework adapters (gym / embodied) wrap this class.
Robustness: the server connects back before importing the simulator, start-up waits poll the process (no hang if it
dies), every receive has a timeout, a dead server raises a RuntimeError naming its log, and a client is bound to the
process that created it (a forked copy cannot talk to or close the parent's simulator).
"""
from __future__ import annotations

import json
import os
import secrets
import select
import shutil
import subprocess
import tempfile
import time
import weakref
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SIM_PY = os.environ.get("BLIND_SIM_PY", "/root/miniconda3/envs/wmins/bin/python")
HORIZON = 240
ACT_DIM = 6
START_TIMEOUT_S = float(os.environ.get("BLIND_START_TIMEOUT_S", "600"))
CALL_TIMEOUT_S = float(os.environ.get("BLIND_CALL_TIMEOUT_S", "600"))


def _tail(path: str | None, n: int = 4000) -> str:
    if not path or not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - n))
        return f.read().decode(errors="replace")


def spawn_and_accept(argv_tail: list[str], script: Path, python: str, env: dict, log_path: str, timeout_s: float):
    """Start `python script <socket> <authkey> *argv_tail`, wait (polling the process) for it to connect back.
    Returns (proc, conn, tmpdir, log_fh). Cleans everything up and raises on failure."""
    tmp = tempfile.mkdtemp(prefix="blk_", dir="/tmp")  # short path: AF_UNIX paths are limited to 107 bytes
    address = os.path.join(tmp, "s")
    authkey = secrets.token_bytes(16)
    listener = log_fh = proc = None
    try:
        listener = Listener(address, family="AF_UNIX", authkey=authkey)
        log_fh = open(log_path, "ab")
        proc = subprocess.Popen([python, "-u", str(script), address, authkey.hex(), *argv_tail],
                                cwd=str(ROOT), env=env, stdout=log_fh, stderr=subprocess.STDOUT)
        sock = listener._listener._socket  # noqa: SLF001 (wait for the connection without blocking forever)
        t0 = time.time()
        while True:
            r, _, _ = select.select([sock], [], [], 1.0)
            if r:
                break
            if proc.poll() is not None:
                raise RuntimeError(f"{script.name} exited with rc={proc.returncode} before connecting; log {log_path}:\n{_tail(log_path)}")
            if time.time() - t0 > timeout_s:
                raise TimeoutError(f"{script.name} did not connect within {timeout_s}s; log {log_path}")
        conn = listener.accept()
        return proc, conn, tmp, log_fh
    except BaseException:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
        if log_fh is not None:
            log_fh.close()
        raise
    finally:
        if listener is not None:
            listener.close()  # unlinks the socket; the connection (if any) stays open
        shutil.rmtree(tmp, ignore_errors=True)


def _finalize(proc, conn, log_fh, tmp):
    try:
        if conn is not None:
            conn.close()
    except Exception:  # noqa: BLE001
        pass
    if proc is not None:
        try:
            proc.wait(timeout=30)
        except Exception:  # noqa: BLE001
            proc.kill()
            proc.wait()
    try:
        log_fh.close()
    except Exception:  # noqa: BLE001
        pass
    shutil.rmtree(tmp, ignore_errors=True)


class BlindEnvClient:
    def __init__(self, seed: int, obs_mode: str = "stack8", log_path: str | None = None, **core_kw):
        self._pid = os.getpid()
        self._closed = True
        kw = dict(seed=int(seed), obs_mode=obs_mode, **core_kw)
        env = dict(os.environ)
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[k] = "1"
        env.pop("PYTHONPATH", None)
        env["JAX_PLATFORMS"] = "cpu"
        env["CUDA_VISIBLE_DEVICES"] = ""
        if log_path is None:
            log_path = os.path.join(tempfile.gettempdir(), f"blind_sim_{os.getpid()}_{secrets.token_hex(3)}.log")
        self.log_path = str(log_path)
        self._proc, self._conn, self._tmp, self._log = spawn_and_accept(
            [json.dumps(kw)], ROOT / "baselines" / "blind_env_server.py", SIM_PY, env, self.log_path, START_TIMEOUT_S)
        self._closed = False
        self._fin = weakref.finalize(self, _finalize, self._proc, self._conn, self._log, self._tmp)
        msg = self._recv(START_TIMEOUT_S)
        if msg[0] != "ready":
            self.close()
            raise RuntimeError(f"blind env server failed to start:\n{msg[1]}")
        self.obs_dim = int(msg[1])
        self.horizon = HORIZON
        self.act_dim = ACT_DIM

    def _dead(self, what: str) -> RuntimeError:
        try:
            rc = self._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            rc = None
        return RuntimeError(f"blind env server (pid {self._proc.pid}) {what} (rc={rc}); log {self.log_path}:\n{_tail(self.log_path)}")

    def _recv(self, timeout_s: float):
        try:
            if not self._conn.poll(timeout_s):
                self._proc.kill()
                raise self._dead(f"did not answer within {timeout_s}s; killed")
            return self._conn.recv()
        except (EOFError, OSError) as exc:
            raise self._dead(f"connection lost ({type(exc).__name__})") from exc

    def _call(self, *msg):
        if os.getpid() != self._pid:
            raise RuntimeError("BlindEnvClient used from a forked process; create the env in the process that uses it")
        if self._closed:
            raise RuntimeError("BlindEnvClient is closed")
        try:
            self._conn.send(msg)
        except (EOFError, OSError) as exc:
            raise self._dead(f"connection lost on send ({type(exc).__name__})") from exc
        out = self._recv(CALL_TIMEOUT_S)
        if out[0] == "err":
            raise RuntimeError(f"blind env server error:\n{out[1]}")
        return out

    def _obs(self, b: bytes) -> np.ndarray:
        o = np.frombuffer(b, dtype=np.float32).copy()
        if o.shape != (self.obs_dim,):
            raise RuntimeError(f"bad obs shape {o.shape}")
        return o

    def reset(self, spec: dict | None = None) -> np.ndarray:
        return self._obs(self._call("reset", spec)[1])

    def step(self, action):
        a = [float(v) for v in np.asarray(action, dtype=np.float64).reshape(ACT_DIM)]
        _, ob, r, done, info = self._call("step", a)
        return self._obs(ob), r, done, info

    def get_state(self) -> dict:
        return self._call("get_state")[1]

    def set_state(self, st: dict) -> None:
        self._call("set_state", st)

    def stats(self) -> dict:
        return self._call("stats")[1]

    def close(self) -> None:
        if self._closed or os.getpid() != self._pid:
            return
        self._closed = True
        try:
            self._conn.send(("close",))
            if self._conn.poll(30):
                self._conn.recv()
        except Exception:  # noqa: BLE001
            pass
        self._fin()
