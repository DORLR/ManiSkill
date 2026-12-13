"""Evaluator-side controller for baselines whose policies live in another Python env (DreamerV3, TD-MPC2, RLPD,
WSRL, BC). Loaded by `scripts/eval_live_cam.load_controller` for checkpoints with policy_type == "external".

The evaluator hands `act()` the 8-frame f18 history (144 numbers, oldest first, x_0 repeated before the start).
Each call is one control step; we take the newest frame f18_t, update the running search record exactly as the
training env does (O23Tracker: cov5 of x+eps relative to its first value), and send either o23_t ('o23') or the
last 8 o23 frames ('stack8', frames before t=0 repeat o23_0) to the policy process. ext["obs_norm"] is "raw" or the
sha256 of the standardisation constants (HANDOFF 31 P1); standardised descriptors carry obs_mode "o23_std" /
"stack8_std" (HANDOFF 34 A, so pre-P1 code refuses them) and their frames are standardised per frame. The returned normalized
action must be finite (else ExternalPolicyError, HANDOFF 35.2), is clipped to [-1, 1] (as the training env does) and
scaled by ACT_SCALE to mm.
"""
from __future__ import annotations

import os
import secrets
import shutil
import subprocess
import tempfile
from collections import deque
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


class ExternalPolicyError(RuntimeError):
    """The external policy process failed (start-up, crash, timeout or an exception inside the policy).
    The evaluator re-raises it instead of scoring the episode as a task failure."""


class ExternalController:
    def __init__(self, ck: dict):
        ext = ck["ext"]
        self.python = str(ext["python"])
        self.module = str(ext["module"])
        self.args = str(ext["args_json"])
        self.obs_mode = str(ext["obs_mode"])
        self.gpu = bool(ext.get("gpu", False))
        # HANDOFF 34 A/B: every descriptor states its input normalisation: ext["obs_norm"] = "raw" or the constants'
        # sha256 (HANDOFF 31 P1). Standardised descriptors use obs_mode "o23_std" / "stack8_std", which pre-P1 code
        # rejects; here the suffix must agree with obs_norm. Only straight push may omit the key (no learned inputs).
        norm = ext.get("obs_norm")
        if norm is None:
            if self.module != "baselines.policy_straight":
                raise ValueError(f"descriptor for {self.module} has no obs_norm key (use 'raw' or the constants sha256)")
            norm = "raw"
        std = self.obs_mode.endswith("_std")
        if std:
            self.obs_mode = self.obs_mode[: -len("_std")]
        if self.module == "baselines.policy_straight" and norm != "raw":  # decodes raw f18 from stack8
            raise ValueError("straight push takes raw inputs only")
        if std != (norm != "raw"):
            raise ValueError(f"obs_mode {ext['obs_mode']} does not match obs_norm {norm}")
        self.obs_norm = None
        if norm != "raw":
            from baselines import obs_norm as _on

            self.obs_norm = _on.load(os.environ.get("BL_OBS_NORM") or None)
            if self.obs_norm[2] != str(norm):
                raise ValueError(f"descriptor obs_norm {norm} != constants {self.obs_norm[2]}")
        if self.obs_mode not in ("o23", "stack8"):
            raise ValueError(self.obs_mode)
        self.act_scale = torch.tensor(np.asarray(ACT_SCALE, dtype=np.float32))
        self._conn = None
        self._proc = None
        self._t = 0
        self._cov = None
        self._frames = None
        self._reset_done = False
        self._start_error = None
        self._closed = False
        self._pid = os.getpid()
        self._log = None
        self.log_path = None

    def _start(self) -> None:
        from baselines.blind_env_client import spawn_and_accept

        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env.update(JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   TF_CPP_MIN_LOG_LEVEL="2", WANDB_MODE="disabled")
        env["XLA_FLAGS"] = (env.get("XLA_FLAGS", "") + " --xla_cpu_multi_thread_eigen=false").strip()
        if not self.gpu:  # TD-MPC2's official code is cuda-only; every other policy runs on CPU
            env["CUDA_VISIBLE_DEVICES"] = ""
        self.log_path = os.path.join(tempfile.gettempdir(), f"extpol_{os.getpid()}_{secrets.token_hex(3)}.log")
        try:
            self._proc, self._conn, tmp, self._log = spawn_and_accept(
                [self.module, self.args], ROOT / "baselines" / "ext_policy_server.py", self.python, env,
                self.log_path, 600.0)
            shutil.rmtree(tmp, ignore_errors=True)
            msg = self._recv(600.0)
            if msg[0] != "ready":
                raise ExternalPolicyError(f"external policy server failed:\n{msg[1]}")
        except BaseException as exc:
            self._start_error = exc
            self.close()
            raise

    def _dead(self, what: str) -> ExternalPolicyError:
        from baselines.blind_env_client import _tail

        try:
            rc = self._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            rc = None
        return ExternalPolicyError(f"external policy (pid {self._proc.pid}) {what} (rc={rc}); log {self.log_path}:\n{_tail(self.log_path)}")

    def _recv(self, timeout_s: float):
        try:
            if not self._conn.poll(timeout_s):
                self._proc.kill()
                raise self._dead(f"did not answer in {timeout_s}s; killed")
            return self._conn.recv()
        except (EOFError, OSError) as exc:
            raise self._dead(f"connection lost ({type(exc).__name__})") from exc

    def _call(self, *msg):
        if os.getpid() != self._pid:
            raise ExternalPolicyError("ExternalController used from a forked process")
        if self._closed:
            raise ExternalPolicyError("ExternalController is closed")
        if self._start_error is not None:
            raise ExternalPolicyError(f"external policy failed to start earlier: {self._start_error!r}")
        if self._conn is None:
            self._start()
        try:
            self._conn.send(msg)
        except (EOFError, OSError) as exc:
            raise self._dead(f"connection lost on send ({type(exc).__name__})") from exc
        out = self._recv(600.0)
        if out[0] == "err":
            raise ExternalPolicyError(f"external policy error:\n{out[1]}")
        return out

    def start(self) -> None:
        """Start the policy process now (fail fast at controller load time)."""
        if self._start_error is not None:
            raise ExternalPolicyError(f"external policy failed to start earlier: {self._start_error!r}")
        if self._conn is None:
            self._start()

    def reset(self, batch_size: int = 1, seed: int | None = None) -> None:
        if int(batch_size) != 1:
            raise ValueError("ExternalController supports batch 1")
        self._call("reset", int(seed) if seed is not None else 0)
        self._reset_done = True
        self._t = 0
        self._cov = None
        self._frames = None

    def act(self, obs: torch.Tensor, noise: bool = False):
        if noise:
            raise ValueError("evaluation only (noise=False)")
        o = obs.detach().cpu().numpy().astype(np.float32)
        if o.shape != (1, STACK * F18):
            raise ValueError(f"expected (1, {STACK * F18}), got {o.shape}")
        if not self._reset_done:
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
        if self.obs_norm is not None:
            from baselines.obs_norm import normalize_stack8

            x = normalize_stack8(x, self.obs_norm)
        a = np.asarray(self._call("act", x.tobytes())[1], dtype=np.float64)
        if a.shape != (6,) or not np.all(np.isfinite(a)):  # HANDOFF 35.2: never clip NaN/inf into the IK
            raise ExternalPolicyError(f"policy {self.module} returned a non-finite or malformed action {a!r} at t={self._t}")
        a = np.clip(a, -1.0, 1.0)
        a_mm = torch.from_numpy((a * ACT_SCALE.astype(np.float64))[None, :])
        return a_mm, None

    def eval(self):
        return self

    def to(self, *_a, **_k):
        return self

    def close(self) -> None:
        if os.getpid() != getattr(self, "_pid", None):
            return
        if self._start_error is None:
            self._closed = True
        if self._conn is not None:
            try:
                self._conn.send(("close",))
                if self._conn.poll(10):
                    self._conn.recv()
            except Exception:  # noqa: BLE001
                pass
            try:
                self._conn.close()
            except Exception:  # noqa: BLE001
                pass
            self._conn = None
        if self._proc is not None:
            try:
                self._proc.wait(timeout=10)
            except Exception:  # noqa: BLE001
                self._proc.kill()
                self._proc.wait()
            self._proc = None
        if self._log is not None:
            self._log.close()
            self._log = None

    def __del__(self):
        self.close()
