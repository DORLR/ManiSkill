"""Simulator process: serves one BlindInsertionCore over a multiprocessing.connection socket.

Run with the simulator python (wmins). Only plain Python types / bytes cross the socket, so the client may run
in any Python env (numpy 1 or 2, jax or torch). It connects back BEFORE importing the simulator so that import
errors reach the client as messages. Usage (started by blind_env_client.BlindEnvClient):
    python blind_env_server.py <socket_path> <authkey_hex> <json kwargs for BlindInsertionCore>
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from multiprocessing.connection import Client
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _send(conn, msg) -> bool:
    try:
        conn.send(msg)
        return True
    except (EOFError, OSError):
        return False


def main() -> None:
    address, authkey_hex, kw_json = sys.argv[1], sys.argv[2], sys.argv[3]
    conn = Client(address, family="AF_UNIX", authkey=bytes.fromhex(authkey_hex))
    try:
        from baselines.blind_env_core import BlindInsertionCore

        core = BlindInsertionCore(**json.loads(kw_json))
        _send(conn, ("ready", int(core.obs_dim)))
    except Exception:  # noqa: BLE001
        _send(conn, ("err", traceback.format_exc()))
        return
    while True:
        try:
            msg = conn.recv()
        except (EOFError, OSError):
            break
        cmd = msg[0]
        try:
            if cmd == "reset":
                obs = core.reset(msg[1])
                ok = _send(conn, ("ok", obs.tobytes()))
            elif cmd == "step":
                obs, r, done, info = core.step(msg[1])
                ok = _send(conn, ("ok", obs.tobytes(), float(r), bool(done), info))
                if done:  # one monitoring line per episode in the server log (not seen by the learner)
                    print(json.dumps({"time": round(time.time(), 1), "ep_strict": bool(info["strict"]),
                                      "gid": info["gid"], **core.stats}), flush=True)
            elif cmd == "get_state":
                ok = _send(conn, ("ok", core.get_state()))
            elif cmd == "set_state":
                core.set_state(msg[1])
                ok = _send(conn, ("ok",))
            elif cmd == "stats":
                ok = _send(conn, ("ok", dict(core.stats)))
            elif cmd == "close":
                core.close()
                _send(conn, ("ok",))
                break
            else:
                ok = _send(conn, ("err", f"unknown command {cmd!r}"))
        except Exception:  # noqa: BLE001
            ok = _send(conn, ("err", traceback.format_exc()))
        if not ok:
            break
    core.close()
    conn.close()


if __name__ == "__main__":
    main()
