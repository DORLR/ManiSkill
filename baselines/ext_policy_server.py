"""Policy process for evaluation: runs a baseline's trained policy in that baseline's own Python env.

Started by baselines/ext_controller.py (evaluator side). Usage:
    python ext_policy_server.py <socket_path> <authkey_hex> <policy_module> <json args>
`policy_module` must define `load(args) -> policy` with `policy.reset(seed: int)` and
`policy.act(obs: np.ndarray float32) -> np.ndarray (6,) in [-1, 1]`. Only bytes / plain types cross the socket.
"""
from __future__ import annotations

import importlib
import json
import sys
import traceback
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    address, authkey_hex, module, args_json = sys.argv[1:5]
    conn = Client(address, family="AF_UNIX", authkey=bytes.fromhex(authkey_hex))
    try:
        pol = importlib.import_module(module).load(json.loads(args_json))
        conn.send(("ready",))
    except Exception:  # noqa: BLE001
        conn.send(("err", traceback.format_exc()))
        return
    while True:
        try:
            msg = conn.recv()
        except (EOFError, OSError):
            break
        try:
            if msg[0] == "reset":
                pol.reset(int(msg[1]))
                conn.send(("ok",))
            elif msg[0] == "act":
                obs = np.frombuffer(msg[1], dtype=np.float32).copy()
                a = np.asarray(pol.act(obs), dtype=np.float64).reshape(6)
                conn.send(("ok", [float(v) for v in a]))
            elif msg[0] == "close":
                conn.send(("ok",))
                break
            else:
                conn.send(("err", f"unknown {msg[0]!r}"))
        except (EOFError, OSError):
            break  # client gone
        except Exception:  # noqa: BLE001
            try:
                conn.send(("err", traceback.format_exc()))
            except (EOFError, OSError):
                break
    conn.close()


if __name__ == "__main__":
    main()
