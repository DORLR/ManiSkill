"""Simulator process: serves one BlindInsertionCore over a multiprocessing.connection socket.

Run with the simulator python (wmins). Only plain Python types / bytes cross the socket, so the client may run
in any Python env (numpy 1 or 2, jax or torch). Usage (started by blind_env_client.BlindEnvClient):
    python blind_env_server.py <socket_path> <authkey_hex> <json kwargs for BlindInsertionCore>
"""
from __future__ import annotations

import json
import sys
import traceback
from multiprocessing.connection import Client
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from baselines.blind_env_core import BlindInsertionCore  # noqa: E402


def main() -> None:
    address, authkey_hex, kw_json = sys.argv[1], sys.argv[2], sys.argv[3]
    conn = Client(address, family="AF_UNIX", authkey=bytes.fromhex(authkey_hex))
    try:
        core = BlindInsertionCore(**json.loads(kw_json))
        conn.send(("ready", int(core.obs_dim)))
    except Exception:  # noqa: BLE001
        conn.send(("err", traceback.format_exc()))
        return
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            break
        cmd = msg[0]
        try:
            if cmd == "reset":
                obs = core.reset(msg[1])
                conn.send(("ok", obs.tobytes()))
            elif cmd == "step":
                obs, r, done, info = core.step(msg[1])
                conn.send(("ok", obs.tobytes(), float(r), bool(done), info))
            elif cmd == "stats":
                conn.send(("ok", dict(core.stats)))
            elif cmd == "close":
                core.close()
                conn.send(("ok",))
                break
            else:
                conn.send(("err", f"unknown command {cmd!r}"))
        except Exception:  # noqa: BLE001
            conn.send(("err", traceback.format_exc()))
    conn.close()


if __name__ == "__main__":
    main()
