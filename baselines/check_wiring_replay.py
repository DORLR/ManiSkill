"""Wiring check A (+ the observation half of C), step 2 (runs in the simulator python `wmins`).

For each strict-success pool trajectory: rebuild its grasp exactly (grasp id + pitch/pos jitter decoded from the pool's
`cond`), place the plug at the trajectory's recorded true start pose with the collector's own placement routine,
give the baseline env core the converted eps, then step the core with the env-level actions produced by the
codebase's wrapper stack (check_wiring_wrappers.py). Reports per trajectory: strict success at t=120 (the pool
length), max |core stack8 obs - converted pool stack8|, max |x - pool x|, and max |evaluator-path obs - core obs|
(the evaluator's f18 history -> baselines.ext_controller observation builder, no policy process).
u_cap per trajectory is not stored; it is set to the largest executed lead norm of the trajectory (if the trajectory
was ever capped this equals its u_cap; otherwise any larger value gives the same commands).
Usage: python check_wiring_replay.py POOL.npz STATES.npz WRAPPED.npz OUT.json [N]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from baselines.blind_env_core import STACK, BlindInsertionCore, O23Tracker  # noqa: E402
from baselines.ext_controller import ExternalController  # noqa: E402
from blindins.core import HIST  # noqa: E402
from scripts.v2_collect_offline_wm import _place_at_true_pose  # noqa: E402

pool_p, states_p, wrapped_p, out_p = sys.argv[1:5]
nmax = int(sys.argv[5]) if len(sys.argv) > 5 else 10**9
pool = np.load(pool_p)
src = np.load(ROOT / states_p if not Path(states_p).is_absolute() else states_p)
w = np.load(wrapped_p)
idx, env_act = w["idx"], w["env_act"]

core = BlindInsertionCore(seed=0, obs_mode="stack8")
gid2idx = {int(r["gid"]): i for i, r in enumerate(core.train_list)}
from wm.data.outcome import diagnosis  # noqa: E402
from wm.data.recorder import _truth_rel  # noqa: E402
from wm.sim.geometry import relative_state  # noqa: E402


class _Probe(ExternalController):
    """ext_controller's observation builder with the policy call replaced by a recorder."""

    def __init__(self):
        ext = {"python": "-", "module": "-", "args_json": "{}", "obs_mode": "stack8", "obs_norm": "raw"}
        if os.environ.get("BL_OBS_NORM"):  # HANDOFF 31 P1: check the standardised evaluator path
            from baselines.obs_norm import env_constants

            ext["obs_norm"] = env_constants()[2]
            ext["obs_mode"] = "stack8_std"  # HANDOFF 34 A
        super().__init__({"ext": ext})
        self._reset_done = True
        self.last = None

    def _call(self, *msg):
        self.last = np.frombuffer(msg[1], dtype=np.float32).copy()
        return ("ok", np.zeros(6))


rows = []
for j, (k, acts) in enumerate(zip(idx, env_act)):
    if j >= nmax:
        break
    tid = int(pool["traj_id"][k])
    r = np.nonzero(src["traj"] == tid)[0]
    r = r[np.argsort(src["t"][r])]
    x_src, xc_src, cond = src["x"][r].astype(np.float64), src["xc"][r].astype(np.float64), src["cond"][r[0]]
    gid, L_mm = int(src["grasp"][r[0]]), float(src["pin_mm"][r[0]])
    pitch, pos = float(cond[5]) * 45.0, float(cond[4]) / 100.0
    if not core._setup_grasp(gid2idx[gid], (pitch, pos)):
        rows.append({"traj": tid, "error": "setup"}); continue
    x0 = x_src[0]
    stage = _place_at_true_pose(core.robot, core.ex, core.H_star, -x0[0] - L_mm, x0[1:3], x0[3:6], core.st_standoff)
    if stage not in ("ok", "ok_fallback"):
        rows.append({"traj": tid, "error": f"place {stage}"}); continue
    # the core's reset() tail, with the pool's eps and the trajectory's u_cap
    eps = pool["eps"][k].astype(np.float64)
    lead = np.linalg.norm(xc_src - x_src, axis=1)
    core.eps, core.u_cap = eps, float(max(lead.max(), 1e-6))
    x = relative_state(core.robot.hand_pose(), core.H_star, core.R) * core.scale
    core.x, core.cmd = x, x.copy()
    core.hist_x, core.hist_xc = [x.copy()] * (HIST + 1), [x.copy()] * (HIST + 1)
    core.x_traj = np.zeros((core.horizon + 1, 6), np.float32); core.xc_traj = np.zeros((core.horizon, 6), np.float32)
    core.x_traj[0] = x.astype(np.float32)
    core.tracker = O23Tracker(x + eps)
    core.ik_fails, core._t = 0, 0
    o = core._o23()
    from collections import deque
    core.frames = deque([o] * STACK, maxlen=STACK)
    obs = [core._obs(o)]
    # evaluator path: x_cam = x + eps, cmd_cam = cmd + eps (the policy frame), f18 history as in v2_eval_cadfree
    probe = _Probe()
    hx, hc = [x + eps] * (HIST + 1), [x + eps] * (HIST + 1)
    d_eval = 0.0
    T = acts.shape[0]
    for t in range(T):
        frames = [np.concatenate([hx[-HIST + q], hc[-HIST + q] - hx[-HIST + q], hc[-HIST + q] - hc[-HIST + q - 1]]) for q in range(HIST)]
        probe.act(torch.from_numpy(np.concatenate(frames).astype(np.float32)[None, :]))
        d_eval = max(d_eval, float(np.abs(probe.last - obs[-1]).max()))
        o2, _r, _d, _i = core.step(acts[t])
        obs.append(o2)
        hx.append(core.x + eps); hc.append(core.cmd + eps)
    d = diagnosis(_truth_rel(core.robot))
    strict = abs(float(d["depth_left_m"]) * 1000) < 1.25 and float(d["lateral_m"]) * 1000 < 2.0 and float(d["angle_deg"]) < 4.0
    obs = np.stack(obs)
    rows.append({"traj": tid, "stage": stage, "strict": bool(strict),
                 "d_obs": float(np.abs(obs - pool["stack8"][k]).max()),
                 "d_obs_t0": float(np.abs(obs[0] - pool["stack8"][k][0]).max()),
                 "d_x": float(np.abs(core.x_traj[:T + 1] - np.vstack([x_src, x_src[-1:] + src["dx"][r[-1:]]])).max()),
                 "d_eval_obs": d_eval, "ik_fails": int(core.ik_fails)})
    print(json.dumps(rows[-1]), flush=True)
ok = [q for q in rows if "error" not in q]
summ = {"n": len(rows), "errors": len(rows) - len(ok), "strict": sum(q["strict"] for q in ok),
        "d_obs_max": max(q["d_obs"] for q in ok), "d_obs_median": float(np.median([q["d_obs"] for q in ok])),
        "d_obs_t0_max": max(q["d_obs_t0"] for q in ok), "d_x_median": float(np.median([q["d_x"] for q in ok])),
        "d_eval_obs_max": max(q["d_eval_obs"] for q in ok)}
print("SUMMARY", json.dumps(summ), flush=True)
Path(out_p).write_text(json.dumps({"summary": summ, "rows": rows}, indent=1))
