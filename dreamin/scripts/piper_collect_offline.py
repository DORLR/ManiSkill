"""DreamIn-PiPER: offline world-model pool collector (Handoff 1.5 / Section 10; replaces v2_collect_offline_wm.py).

Every trajectory is one PiPER-sim episode on a `train` grasp:
  - start from the Section 1.2 box (`sample_episode_spec`: x_g0, grasp jitter, cell parameters, k_ep), eps from
    `v2_sim.DiskErrorSampler` (4-quadrant balanced per mode and grasp as in v2), u_cap ~ U[1.25, 2.0] mm;
  - every scripted action goes through `PiperEpisode.step` (0.9 mm norm limit -> box / lead cap -> IK -> 5 physics
    ticks; no contact rules, HANDOFF 10.1), exactly as for the policy; the stored `xc` is the EXECUTED command;
  - the script is privileged: it reads the true |F| at the end of the last step (`f_mag_next`) and the true depth.
    Contact primitive: approach -> press (slower once |F| >= 1 N) up to a per-touch force target -> back off ->
    shift in free air -> touch again. The lateral / rotation part of the approach is NOT zeroed in contact (no rule),
    so the approach noise slides on the face. Scripted actions are clipped per axis to ACT_SCALE first.

Primitives (mode id in the npz `mode` column; mix as before Section 10):
  0 search     (35 %) approach at U[0.4, 0.9] mm/step with small lateral/rot noise in free air; once |F| >= 1 N press
                     at U[0.1, 0.4] mm/step until |F| >= the touch's target (25 % of touches: 1 N = light touch,
                     else U[PRESS_F_MIN, PRESS_F_MAX] N), back off U[0.5, 2.0] mm until |F| < 1 N, shift in free air
                     to a new offset in the 5.5 mm disk / 0.75 lever-mm ball around g, touch again.
  1 hole_entry (30 %) as search, but 60 % of shift targets are near the TRUE hole (privileged, as v2's hole_entry):
                     once the plug is inside (true depth), push to seat with a small preload (the strict pose ends the
                     episode); if it stalls or |F| reaches the touch target inside the hole, back off, withdraw partly
                     and push again, or withdraw to 1-3 mm in front of the face, shift, touch again.
  2 free_air   (20 %) contact-free 6-DoF excitation from the start box down to 0.8-2.5 mm in front of the face: random
                     segments, speeds and holds, direction reversals (free-space dynamics incl. delay / dead-band);
                     an accidental contact (|F| >= 1 N) is backed off.
  3 rot        (15 %) as search with rotation-rich shifts (ball 1.0 lever-mm around g, small lateral changes).
Any primitive that finds the hole pushes to seat / withdraws as hole_entry does.

Row count: per train grasp exactly trajs_per_grasp x steps_per_traj rows. A trajectory that ends early (force stop
14.7 N or torque stop 1.91 N m, or success = strict pose at the end of a step) is kept, and further trajectories are collected for that grasp-block
until its row quota is met (the last one is cut at the quota). The counts are reported in the meta json.

Output: `<out>.npz` per notes/INTERFACES_step3.md (Section 10 contract: no rule columns; Section 12.1 contract:
`w_true_next` (6) = noise-free tool-point wrench at the end of the step = WM force target, `w_obs_next` (6) = noisy
reading, `tmax` = max tick |M| of the noisy reading, `fail_torque` = the cell's torque stop on that step; `f_mag_next` =
|w_true_next[:3]|) and `<out>_meta.json` (`complete: true` only when finished, `rules: "none"`,
`wrench: "tool_point_6axis"`).
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

for _thr_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thr_var] = "1"

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]          # dreamin/
REPO_ROOT = CODE_ROOT.parent                              # R
for _p in (str(REPO_ROOT), str(CODE_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from blindins.action_limits import F_STOP_N  # noqa: E402
from blindins.core import ACT_SCALE, BOX, ROT_LEVER_MM, XG0_AX_RANGE_MM, XG0_LAT_HALF_MM  # noqa: E402
from blindins.force_metrics import CONTACT_F_N, mean_contact_force, sliding_mm  # noqa: E402

PROTOCOL = "dreamin_piper_v1"
U_CAP_MIN, U_CAP_MAX = 1.25, 2.0
MODES = ("search", "hole_entry", "free_air", "rot")
MODE_ID = {m: i for i, m in enumerate(MODES)}
MODE_FRAC = {"search": 0.35, "hole_entry": 0.30, "free_air": 0.20, "rot": 0.15}
SEARCH_LAT_R_MM = 5.5        # shift targets: area-uniform disk around g (eps disk 5 mm + margin)
SEARCH_ROT_MM = 0.75         # rotation ball around g for search shifts (= eps rot max)
ROT_MODE_ROT_MM = 1.0        # rotation ball around g for the rot primitive
NEAR_HOLE_P = 0.6            # hole_entry: share of shift targets near the true hole
NEAR_HOLE_LAT_MM = 1.0
NEAR_HOLE_ROT_MM = 0.3
LIGHT_TOUCH_P = 0.25         # share of touches backed off at first contact (|F| >= 1 N)
PRESS_F_MIN = 2.0                     # other touches: press until |F| >= U[PRESS_F_MIN, PRESS_F_MAX] N
PRESS_F_MAX = float(os.environ.get("DREAMIN_PRESS_F_MAX", "8.0"))   # set by --press-f-max (inherited by spawned workers)
PRESS_V_MIN, PRESS_V_MAX = 0.1, 0.4   # axial press speed once in contact (mm/step)
MAX_RESET_TRIES = 6

_W: dict = {"env": None}


# ------------------------------------------------------------------------------------------------ worker helpers
def _worker_init() -> None:
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[v] = "1"
    for p in (str(REPO_ROOT), str(CODE_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import torch

    torch.set_num_threads(1)


def _env():
    if _W["env"] is None:
        from piper_sim.insertion import PiperInsertion

        _W["env"] = PiperInsertion()
    return _W["env"]


def _disk(rng, r_max: float) -> np.ndarray:
    r = r_max * math.sqrt(float(rng.random()))
    th = float(rng.uniform(0.0, 2.0 * math.pi))
    return np.array([r * math.cos(th), r * math.sin(th)])


def _ball(rng, r_max: float) -> np.ndarray:
    u = rng.standard_normal(3)
    n = float(np.linalg.norm(u))
    u = u / n if n > 1e-8 else np.array([1.0, 0.0, 0.0])
    return u * float(rng.uniform(0.0, r_max))


def _clip_norm(v: np.ndarray, c: np.ndarray, r: float) -> np.ndarray:
    d = v - c
    n = float(np.linalg.norm(d))
    return v if n <= r else c + d * (r / n)


class Script:
    """Scripted (privileged) explorer. Works in the x frame (H* = 0); g = -eps. Returns per-step actions in mm /
    lever-mm, clipped per axis to ACT_SCALE; PiperEpisode.step applies the 0.9 mm norm limit (no rules). The force
    used for scripting is the true |F| at the end of the previous step (0 before the first step)."""

    def __init__(self, mode: str, ep, rng: np.random.Generator):
        self.mode, self.ep, self.rng = mode, ep, rng
        self.act = ACT_SCALE.astype(np.float64)
        self.pin = float(ep.pin_mm)
        self.g = -np.asarray(ep.eps, np.float64)
        self.reseats = 0
        self.push_x: list[float] = []
        self.f = 0.0
        self.press_f = PRESS_F_MAX
        self.press_f_max = PRESS_F_MAX
        tr = ep.env.truth()
        self.depth = float(tr["depth_left_mm"])
        self.depth0 = self.depth
        self.gap0 = self.depth - self.pin                     # true tip-to-face gap at the start
        self.phase = ""
        if mode == "free_air":
            self.gap_min = float(rng.uniform(0.8, 2.5))
            self.gap_max = min(self.gap0 + 3.0, 24.0)
            self.burst_gap = float(rng.uniform(self.gap_min + 1.0, max(self.gap_min + 2.0, self.gap0 - 1.0)))
            self.v_ax = float(rng.uniform(0.4, 0.9))
            self.seg_left, self.seg_a = 0, np.zeros(6)
            self.phase = "burst"
        else:
            # first approach: straight at the start lateral/rot (x0 = xg0 - eps), random speed
            self.tgt = ep.cmd[1:].copy()
            if mode == "hole_entry":
                self._new_target()
            self._start_approach()

    # -------------------------------------------------------------- targets / phase entries
    def _new_target(self) -> None:
        rng, g, cmd = self.rng, self.g, self.ep.cmd
        if self.mode == "hole_entry" and rng.random() < NEAR_HOLE_P:
            lat = _disk(rng, NEAR_HOLE_LAT_MM)
            rot = _ball(rng, NEAR_HOLE_ROT_MM)
        elif self.mode == "rot":
            lat = _clip_norm(cmd[1:3] + _disk(rng, 1.5), g[1:3], SEARCH_LAT_R_MM)
            rot = g[3:] + _ball(rng, ROT_MODE_ROT_MM)
        else:
            lat = g[1:3] + _disk(rng, SEARCH_LAT_R_MM)
            rot = g[3:] + _ball(rng, SEARCH_ROT_MM)
        self.tgt = np.r_[lat, rot]

    def _start_approach(self) -> None:
        self.phase = "approach"
        self.v_ax = float(self.rng.uniform(0.4, 0.9))
        self.press_v = float(self.rng.uniform(PRESS_V_MIN, PRESS_V_MAX))
        self.lat_noise = float(self.rng.uniform(0.0, 0.12))
        self.rot_noise = float(self.rng.uniform(0.0, 0.02))
        self.press_f = (CONTACT_F_N if self.rng.random() < LIGHT_TOUCH_P
                        else float(self.rng.uniform(PRESS_F_MIN, self.press_f_max)))

    def _start_backoff(self) -> None:
        """Axial back-off until |F| < 1 N and 0.5-2 mm behind the current pose; then shift (or, inside the hole,
        withdraw; free_air: resume)."""
        self.phase = "backoff"
        self.bo_v = float(self.rng.uniform(0.4, 0.9))
        self.bo_x_end = float(self.ep.x[0]) - float(self.rng.uniform(0.5, 2.0))

    def _start_shift(self) -> None:
        rng = self.rng
        self.phase = "shift"
        self._new_target()
        extra = float(rng.uniform(0.5, 2.5) if self.mode == "rot" else rng.uniform(0.0, 2.5))
        self.shift_ax = float(self.ep.cmd[0]) - extra
        self.shift_v = np.r_[float(rng.uniform(0.3, 0.9)), float(rng.uniform(0.25, 0.9)) * self.act[1:3],
                             float(rng.uniform(0.35, 1.0)) * self.act[3:]]
        self.settle = int(rng.integers(0, 3))

    def _start_push(self) -> None:
        self.phase = "push"
        self.push_v = float(self.rng.uniform(0.5, 0.9))       # free travel inside the hole
        self.preload = float(self.rng.uniform(0.3, 1.4))      # lead near the bottom (F ~ k * preload)
        self.push_x = []
        self.push_n = 0

    def _start_withdraw(self, partial_ok: bool = False) -> None:
        """Axial withdraw. Partial (50 %, at most 2 per insertion): 2-5 mm back inside the hole, then push again;
        full: out to 1-3 mm in front of the face, then shift and touch again."""
        self.phase = "withdraw"
        self.wd_v = float(self.rng.uniform(0.5, 0.9))
        self.wd_partial = bool(partial_ok and self.reseats < 2 and self.rng.random() < 0.5)
        if self.wd_partial:
            self.reseats += 1
            self.wd_depth = self.depth + float(self.rng.uniform(2.0, 5.0))
        else:
            self.reseats = 0
            self.wd_depth = self.pin + float(self.rng.uniform(1.0, 3.0))

    # -------------------------------------------------------------- one step
    def observe(self, rec: dict | None) -> None:
        if rec is not None:
            self.depth = float(rec["depth_left_mm"])
            self.f = float(rec["f_mag_next"])

    def action(self) -> np.ndarray:
        ep, rng, act = self.ep, self.rng, self.act
        x, cmd, f = ep.x, ep.cmd, self.f
        inside = self.depth < self.pin - 1.0                # privileged: tip > 1 mm inside the hole (true pose)
        touch = f >= CONTACT_F_N

        if self.mode == "free_air" and self.phase in ("burst", "free"):
            if touch and not inside:
                self._start_backoff()                       # accidental contact: back off
            else:
                return self._free_air_action()

        # ---- phase transitions
        if self.phase in ("approach", "push") and f >= self.press_f:
            self._start_backoff()                           # touch target reached (also inside the hole)
        if self.phase == "backoff" and not touch and float(x[0]) <= self.bo_x_end:
            if inside:
                self._start_withdraw(partial_ok=True)
            elif self.mode == "free_air":
                self.phase = "free"
                self.seg_left = 0
                return self._free_air_action()
            else:
                self._start_shift()
        if self.phase in ("approach", "shift") and inside:
            self._start_push()

        a = np.zeros(6)
        if self.phase == "backoff":
            a[0] = -self.bo_v
        elif self.phase == "shift":
            if touch:
                a[0] = -0.5                                   # accidental touch while shifting: back off axially
            else:
                d = np.r_[self.shift_ax, self.tgt] - cmd
                a = np.clip(d, -self.shift_v, self.shift_v)
                if np.all(np.abs(d[:3]) < 0.05) and np.all(np.abs(d[3:]) < 0.005):
                    if self.settle > 0:
                        self.settle -= 1
                    else:
                        self._start_approach()
                        return self.action()
        elif self.phase == "approach":
            a[0] = self.press_v if touch else self.v_ax       # press slowly once in contact
            a[1:] = np.clip(self.tgt - cmd[1:], -act[1:], act[1:])
            a[1:3] += rng.normal(0.0, self.lat_noise, 2)
            a[3:] += rng.normal(0.0, self.rot_noise, 3)
        elif self.phase == "push":
            self.push_n += 1
            self.push_x.append(float(x[0]))
            a[0] = self.push_v if self.depth > 3.0 else float(x[0]) + self.preload - float(cmd[0])
            stalled = len(self.push_x) >= 5 and (self.push_x[-1] - self.push_x[-5]) < 0.15
            if stalled or self.push_n > 40:                   # not seated (seating ends the episode): withdraw
                self._start_withdraw(partial_ok=True)
        if self.phase == "withdraw":
            a = np.zeros(6)
            a[0] = -self.wd_v
            if self.wd_partial and self.depth > self.wd_depth:
                self._start_push()
                return self.action()
            if not self.wd_partial and self.depth > self.wd_depth:
                if self.mode == "free_air":
                    self.phase = "free"
                    self.seg_left = 0
                    return self._free_air_action()
                self._start_shift()
                return self.action()
        return np.clip(a, -act, act)

    def _free_air_action(self) -> np.ndarray:
        ep, rng, act = self.ep, self.rng, self.act
        x, cmd = ep.x, ep.cmd
        gap = self.depth - self.pin
        if self.phase == "burst":
            if gap - (float(cmd[0]) - float(x[0])) > self.burst_gap:
                a = np.zeros(6)
                a[0] = self.v_ax
                a[1:3] = rng.normal(0.0, 0.1, 2)
                a[3:] = rng.normal(0.0, 0.015, 3)
                return self._free_air_bound(np.clip(a, -act, act), gap)
            self.phase = "free"
        if self.seg_left <= 0:
            self.seg_left = int(rng.integers(2, 9))
            u = rng.random()
            if u < 0.15:
                self.seg_a = np.zeros(6)                                  # hold: settling / dead-band
            elif u < 0.40 and np.any(self.seg_a):
                self.seg_a = -self.seg_a * float(rng.uniform(0.5, 1.0))  # direction reversal
            else:
                self.seg_a = rng.uniform(-1.0, 1.0, 6) * act * float(rng.uniform(0.2, 1.0))
        self.seg_left -= 1
        return self._free_air_bound(np.clip(self.seg_a.copy(), -act, act), gap)

    def _free_air_bound(self, a: np.ndarray, gap: float) -> np.ndarray:
        cmd, x, g = self.ep.cmd, self.ep.x, self.g
        gap_pred = gap - (float(cmd[0]) + a[0] - float(x[0]))
        if gap_pred < self.gap_min and a[0] > -0.2:
            a[0] = -max(abs(a[0]), 0.3)
            self.seg_a[0] = a[0]
        elif gap > self.gap_max and a[0] < 0.0:
            a[0] = abs(a[0])
            self.seg_a[0] = a[0]
        if np.linalg.norm(cmd[1:3] + a[1:3] - g[1:3]) > SEARCH_LAT_R_MM:
            a[1:3] = np.clip(0.3 * (g[1:3] - cmd[1:3]), -self.act[1:3], self.act[1:3])
            self.seg_a[1:3] = a[1:3]
        if np.linalg.norm(cmd[3:] + a[3:] - g[3:]) > ROT_MODE_ROT_MM:
            a[3:] = np.clip(0.3 * (g[3:] - cmd[3:]), -self.act[3:], self.act[3:])
            self.seg_a[3:] = a[3:]
        return a


# ------------------------------------------------------------------------------------------------ one job
ROW_KEYS_EP = ("pin_mm", "k_ep", "u_cap", "bota_sigma", "bota_offset_fz")   # + Fz offset (HANDOFF 13 stop check)          # per episode, repeated per row
ROW_KEYS_F32 = ("f_ax_next", "f_true_ax_next", "f_mag_next", "fmax_ax", "fmax_lat", "tmax", "f_peak_next")
ROW_KEYS_W = ("w_obs", "w_obs_next", "w_true_next")   # w_obs = reading at the start of the step (WM input, Qingxin 12-15); (n, 6) wrench Fx, Fy, Fz, Mx, My, Mz (HANDOFF 12.1)
ROW_KEYS_BOOL = ("strict_true", "fail_torque")


def _run_traj(env, grasp_rec: dict, mode: str, q_id: int, steps: int, rng, sampler) -> dict:
    import torch

    from blindins.piper_episode import PiperEpisode
    from piper_sim.insertion import sample_episode_spec

    reset_fail = 0
    while True:
        eps = sampler.sample_torch(torch.zeros(1, dtype=torch.long),
                                   quad_assign=torch.tensor([q_id], dtype=torch.long))[0].numpy().astype(np.float64)
        u_cap = float(rng.uniform(U_CAP_MIN, U_CAP_MAX))
        spec = sample_episode_spec(rng, grasp_rec["port"], grasp_rec["hole_yz_m"], eps, u_cap)
        try:
            ep = PiperEpisode(env, spec)
            break
        except RuntimeError:
            reset_fail += 1
            if reset_fail >= MAX_RESET_TRIES:
                raise
    sc = Script(mode, ep, rng)
    t0 = time.time()
    rec = None
    recs = []
    for _ in range(int(steps)):
        sc.observe(rec)
        a = sc.action()
        rec = ep.step(a)
        recs.append(rec)
        if ep.done:
            break
    n = len(recs)
    out = {
        "x": np.stack([r["x"] for r in recs]).astype(np.float32),
        "xc": np.stack([r["cmd_exec"] for r in recs]).astype(np.float32),
        "dx": np.stack([r["x_next"] - r["x"] for r in recs]).astype(np.float32),
        "t": np.arange(n, dtype=np.int16),
        "pin_mm": np.full(n, ep.pin_mm, np.float32),
        "k_ep": np.full(n, ep.k_ep, np.float32),
        "u_cap": np.full(n, ep.u_cap, np.float32),
        "bota_sigma": np.full(n, ep.bota_sigma, np.float32),
        "bota_offset_fz": np.full(n, float(ep.spec.params.bota_offset[2]), np.float32),
        "mode": np.full(n, MODE_ID[mode], np.int8),
    }
    for k in ROW_KEYS_F32:
        out[k] = np.array([r[k] for r in recs], np.float32)
    for k in ROW_KEYS_W:
        out[k] = np.stack([np.asarray(r[k], np.float64).reshape(6) for r in recs]).astype(np.float32)
    for k in ROW_KEYS_BOOL:
        out[k] = np.array([bool(r[k]) for r in recs], bool)
    # statistics only (privileged, not written to the npz): true depth left BEFORE step t (row t's state)
    dl = np.array([sc.depth0] + [r["depth_left_mm"] for r in recs[:-1]], np.float32)
    out["_depth_left"] = dl
    # sliding: lateral travel of x between consecutive poses both in contact (pose x_0 is free air: |F| = 0)
    poses = np.concatenate([out["x"][:1], out["x"] + out["dx"]], axis=0)
    f_at = np.r_[0.0, out["f_mag_next"].astype(np.float64)]
    out["_contact"] = mean_contact_force(out["f_mag_next"])
    out["info"] = {
        "mode": mode, "q_id": int(q_id), "n": n, "reset_fail": reset_fail, "ik_fails": int(ep.ik_fails),
        "fail_force": bool(ep.fail_force), "success": bool(ep.success), "early": n < int(steps) and ep.done,
        "eps": [round(float(v), 4) for v in eps], "xg0": [round(float(v), 4) for v in spec.xg0],
        "u_cap": u_cap, "k_ep": float(ep.k_ep), "gap0_mm": round(float(sc.gap0), 3),
        "bota_sigma": float(ep.bota_sigma), "strict_any": bool(out["strict_true"].any()),
        "sec": time.time() - t0, "end_phase": sc.phase, "fail_t": n - 1 if ep.fail_force else -1,
        "stop_axial": bool(ep.fail_force and recs[-1]["fmax_ax"] > F_STOP_N),
        "stop_lateral": bool(ep.fail_force and recs[-1]["fmax_lat"] > F_STOP_N),
        "stop_torque": bool(ep.fail_force and recs[-1]["fail_torque"]),
        "tmax": round(float(out["tmax"].max()), 5),
        "sliding_mm": round(sliding_mm(poses, f_at), 4),
        "contact_steps": int(out["_contact"]["n"]), "contact_f_sum": float(out["_contact"]["sum"]),
        "f_mag_max": round(float(out["f_mag_next"].max()), 4),
        "fmax_tick_max": round(float(max(out["fmax_ax"].max(), out["fmax_lat"].max())), 4),
    }
    del out["_contact"]
    return out


def _collect_job(job: dict) -> dict:
    """One (train grasp, block) job: run its planned trajectories, then top up until the block's row quota is met."""
    import torch

    from blindins.v2_sim import DiskErrorSampler

    g = job["grasp_rec"]
    try:
        if g["split"] != "train" or int(g["gid"]) not in job["allowed_gids"]:
            raise ValueError(f"LEAKAGE VIOLATION: gid={g['gid']} ({g['grasp']}) is not a train grasp")
        ss = np.random.SeedSequence([int(job["seed"]), int(g["gid"]), int(job["block"])])
        rng = np.random.default_rng(ss)
        torch.manual_seed(int(ss.generate_state(1)[0]))
        sampler = DiskErrorSampler("cpu")
        env = _env()
        steps, quota = int(job["steps"]), int(job["row_quota"])
        trajs, rows = [], 0
        plan = list(job["plan"])                      # [(mode, q_id), ...]
        n_topup, k = 0, 0
        while rows < quota:
            if k < len(plan):
                mode, q_id = plan[k]
            else:                                     # top-up: cycle the block's plan (same mode mix / quadrants)
                mode, q_id = plan[k % len(plan)]
                q_id = (q_id + k // len(plan)) % 4
                n_topup += 1
            tr = _run_traj(env, g, mode, q_id, min(steps, quota - rows), rng, sampler)
            tr["info"]["local_idx"] = k
            tr["info"]["topup"] = k >= len(plan)
            trajs.append(tr)
            rows += tr["info"]["n"]
            k += 1
        return {"gid": int(g["gid"]), "grasp": g["grasp"], "port": g["port"], "port_id": int(g["port_id"]),
                "block": int(job["block"]), "trajs": trajs, "n_topup": n_topup}
    except Exception as exc:  # noqa: BLE001
        return {"gid": int(g["gid"]), "grasp": g["grasp"], "block": int(job["block"]),
                "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc(), "trajs": []}


# ------------------------------------------------------------------------------------------------ planning
def mode_plan(n_trajs: int) -> list[str]:
    """Deterministic per-grasp mode mix (MODE_FRAC), interleaved so every block sees every mode."""
    counts = {m: max(1, round(n_trajs * MODE_FRAC[m])) for m in MODES[:-1]}
    counts[MODES[-1]] = max(1, int(n_trajs) - sum(counts.values()))
    while sum(counts.values()) > int(n_trajs):
        counts[max(counts, key=lambda m: counts[m])] -= 1
    plan, left = [], dict(counts)
    while len(plan) < int(n_trajs):
        for m in MODES:
            if left[m] > 0:
                plan.append(m)
                left[m] -= 1
    return plan


def build_jobs(train: list[dict], n_trajs: int, steps: int, blocks: int, seed: int, allowed: frozenset) -> list[dict]:
    jobs = []
    blocks = max(1, min(int(blocks), int(n_trajs)))
    for g in train:
        modes = mode_plan(n_trajs)
        seen: dict[str, int] = {}
        tagged = []
        for m in modes:                                 # v2: per-mode 4-quadrant counter, offset by gid
            c = seen.get(m, 0)
            seen[m] = c + 1
            tagged.append((m, (int(g["gid"]) + c) % 4))
        for b in range(blocks):
            plan = tagged[b::blocks]
            if plan:
                jobs.append({"grasp_rec": g, "block": b, "plan": plan, "steps": int(steps),
                             "row_quota": len(plan) * int(steps), "seed": int(seed), "allowed_gids": allowed})
    return jobs


# ------------------------------------------------------------------------------------------------ statistics
def _pct(a, qs=(50, 90, 99)) -> dict:
    a = np.asarray(a, np.float64)
    if a.size == 0:
        return {}
    d = {f"p{q}": round(float(np.percentile(a, q)), 4) for q in qs}
    d["max"] = round(float(a.max()), 4)
    d["mean"] = round(float(a.mean()), 4)
    return d


# ------------------------------------------------------------------------------------------------ main
def _resolve(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else (REPO_ROOT / q)


def main() -> None:
    global PRESS_F_MAX
    ap = argparse.ArgumentParser(description="DreamIn-PiPER offline WM pool collector (no rules, HANDOFF 10)")
    ap.add_argument("--split", default="dreamin/data_meta/split.json")
    ap.add_argument("--out", default="data/piper_train_states.npz")
    ap.add_argument("--trajs-per-grasp", type=int, default=40)
    ap.add_argument("--steps-per-traj", type=int, default=120)
    ap.add_argument("--jitter-blocks", type=int, default=4,
                    help="jobs per grasp (trajectories interleaved across blocks as v2); grasp jitter is per trajectory")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--press-f-max", type=float, default=PRESS_F_MAX,
                    help="upper end of the scripted press target U[2, max] N (> 14.7 lets presses reach the cell's stop)")
    ap.add_argument("--limit-grasps", type=int, default=0, help="smoke only: first N train grasps (by gid)")
    args = ap.parse_args()
    os.environ["DREAMIN_PRESS_F_MAX"] = str(float(args.press_f_max))
    PRESS_F_MAX = float(args.press_f_max)
    if args.trajs_per_grasp < 1 or args.steps_per_traj < 10 or args.workers < 1 or args.jitter_blocks < 1:
        raise ValueError("Require trajs-per-grasp >= 1, steps-per-traj >= 10, workers >= 1, jitter-blocks >= 1")

    from blindins.piper_grasps import load_split_grasps

    split_path, out_path = _resolve(args.split), _resolve(args.out)
    meta_path = out_path.with_name(f"{out_path.stem}_meta.json")
    sp = load_split_grasps(split_path)
    train = sorted(sp["train"], key=lambda r: r["gid"])
    other = {r["gid"] for r in sp["dev"]} | {r["gid"] for r in sp["test"]}
    allowed = frozenset(r["gid"] for r in train)
    if allowed & other or len(train) != 32:
        raise RuntimeError("LEAKAGE GUARD: train grasps overlap dev/test or are not 32")
    smoke = args.limit_grasps > 0
    if smoke:
        train = train[: int(args.limit_grasps)]
    jobs = build_jobs(train, args.trajs_per_grasp, args.steps_per_traj, args.jitter_blocks, args.seed, allowed)
    # long jobs first is pointless (all equal); interleave grasps so the pool's tail is short
    jobs.sort(key=lambda j: (j["block"], j["grasp_rec"]["gid"]))

    t0 = time.time()
    results, errors = [], []
    n_workers = min(int(args.workers), len(jobs))
    pool = mp.get_context("spawn").Pool(n_workers, initializer=_worker_init)
    pool_ok = False
    try:
        for res in pool.imap_unordered(_collect_job, jobs):
            if "error" in res:
                errors.append({"grasp": res["grasp"], "block": res["block"], "error": res["error"]})
                print(f"[ERROR] {res['grasp']} block {res['block']}: {res['error']}\n{res['traceback']}", flush=True)
                continue
            results.append(res)
            infos = [tr["info"] for tr in res["trajs"]]
            print(f"[COLLECT] {res['grasp']:6s} b{res['block']} trajs={len(infos)} rows={sum(i['n'] for i in infos)} "
                  f"topup={res['n_topup']} force_stop={sum(i['fail_force'] for i in infos)} "
                  f"(ax {sum(i['stop_axial'] for i in infos)} lat {sum(i['stop_lateral'] for i in infos)} "
                  f"torque {sum(i['stop_torque'] for i in infos)}) "
                  f"success_end={sum(i['success'] for i in infos)} ({time.time() - t0:.1f}s)", flush=True)
        pool_ok = True
    finally:
        if pool_ok:
            pool.close()
        else:
            pool.terminate()
        pool.join()
    if errors:
        raise RuntimeError(f"Collector worker errors ({len(errors)}): {errors[:5]}")

    # ---- assemble, deterministic order (grasp, block, local_idx)
    results.sort(key=lambda r: (r["gid"], r["block"]))
    cols: dict[str, list] = {k: [] for k in ("x", "xc", "dx", "t", *ROW_KEYS_EP, "mode", "traj", "grasp",
                                             "port", *ROW_KEYS_F32, *ROW_KEYS_W, *ROW_KEYS_BOOL,
                                             "_depth_left")}
    infos = []
    traj_id = 0
    for res in results:
        for tr in sorted(res["trajs"], key=lambda tr: tr["info"]["local_idx"]):
            n = tr["info"]["n"]
            for k in cols:
                if k == "traj":
                    cols[k].append(np.full(n, traj_id, np.int32))
                elif k == "grasp":
                    cols[k].append(np.full(n, res["gid"], np.int16))
                elif k == "port":
                    cols[k].append(np.full(n, res["port_id"], np.int8))
                else:
                    cols[k].append(tr[k])
            infos.append({**tr["info"], "traj": traj_id, "gid": res["gid"], "port": res["port"], "block": res["block"]})
            traj_id += 1
    arr = {k: np.concatenate(v, axis=0) for k, v in cols.items()}
    depth_left = arr.pop("_depth_left").astype(np.float64)
    N = int(arr["x"].shape[0])
    for k, v in arr.items():
        if v.dtype.kind == "f" and not np.all(np.isfinite(v)):
            raise RuntimeError(f"non-finite values in {k!r}")
    want_rows = len(train) * args.trajs_per_grasp * args.steps_per_traj
    rows_by_gid = {int(g): int((arr["grasp"] == g).sum()) for g in np.unique(arr["grasp"])}
    if N != want_rows or any(v != args.trajs_per_grasp * args.steps_per_traj for v in rows_by_gid.values()):
        raise RuntimeError(f"row count {N} != {want_rows} or per-grasp rows off: {rows_by_gid}")
    if set(rows_by_gid) != {int(r["gid"]) for r in train}:
        raise RuntimeError("missing train grasps in the collected pool")

    # ---- statistics
    x, dx, xc = arr["x"].astype(np.float64), arr["dx"].astype(np.float64), arr["xc"].astype(np.float64)
    pin = arr["pin_mm"].astype(np.float64)
    face_rel = x[:, 0] + pin
    same = np.r_[False, arr["traj"][1:] == arr["traj"][:-1]]
    f_prev = np.where(same, np.r_[0.0, arr["f_mag_next"][:-1].astype(np.float64)], 0.0)   # |F| at row t's state
    quiet = (f_prev < 0.5) & (arr["f_mag_next"] < 0.5) & (arr["fmax_ax"] < 1.0)
    free = quiet & (face_rel < -2.0) & (face_rel + dx[:, 0] < -2.0)
    lead_ax = xc[:, 0] - x[:, 0]
    adv = free & (lead_ax > 0.3)
    inside_rows = depth_left < pin - 0.5
    starts = np.flatnonzero(~same)                                   # rows are grouped by trajectory
    traj_fmax = np.maximum.reduceat(arr["fmax_ax"].astype(np.float64), starts)
    mode_rows = {m: int((arr["mode"] == MODE_ID[m]).sum()) for m in MODES}
    mode_trajs = {m: sum(1 for i in infos if i["mode"] == m) for m in MODES}
    n_trajs = len(infos)
    sec_traj = [i["sec"] for i in infos]
    elapsed = time.time() - t0
    rate = lambda b: round(float(np.mean(b)), 5)  # noqa: E731
    from piper_sim.cell import TORQUE_STOP_NM

    n_contact = int(sum(i["contact_steps"] for i in infos))
    w_true = arr["w_true_next"].astype(np.float64)
    contact = arr["f_mag_next"] >= CONTACT_F_N
    f_contact_sum = float(sum(i["contact_f_sum"] for i in infos))
    meta = {
        "protocol": PROTOCOL,
        "complete": True,
        "rules": "none",                      # HANDOFF 10: no contact rules (pipeline refuses rule-era pools)
        "wrench": "tool_point_6axis",         # HANDOFF 12.1: w_true_next / w_obs_next (pipeline refuses older pools)
        "f_peak": "per_step_noise_free_stop_quantity",
        "w_obs_input": True,                  # w_obs (reading at the start of each step) stored for the WM input   # HANDOFF 13: f_peak_next (pipeline refuses older pools)
        "smoke_limit_grasps": int(args.limit_grasps) if smoke else 0,
        "rot_lever_mm": float(ROT_LEVER_MM),
        "act_scale": ACT_SCALE.tolist(),
        "box": BOX.tolist(),
        "u_cap_range": [U_CAP_MIN, U_CAP_MAX],
        "xg0_box": {"axial_mm": list(XG0_AX_RANGE_MM), "lat_half_mm": XG0_LAT_HALF_MM},
        "eps_sampler": None,
        "mode_ids": MODE_ID,
        "mode_frac_planned": MODE_FRAC,
        "touch_script": {"light_touch_p": LIGHT_TOUCH_P, "press_f_n": [PRESS_F_MIN, PRESS_F_MAX],
                         "press_v_mm": [PRESS_V_MIN, PRESS_V_MAX], "force_source": "true |F| (f_mag_next)"},
        "seed": int(args.seed),
        "split": str(split_path),
        "trajs_per_grasp": int(args.trajs_per_grasp),
        "steps_per_traj": int(args.steps_per_traj),
        "jitter_blocks": int(args.jitter_blocks),
        "n_train_grasps": len(rows_by_gid),
        "total_rows": N,
        "n_trajs": n_trajs,
        "rows_by_mode": mode_rows,
        "trajs_by_mode": mode_trajs,
        "rows_by_grasp": {str(k): v for k, v in rows_by_gid.items()},
        "rows_by_port": {p: int((arr["port"] == i).sum()) for p, i in (("A", 0), ("B", 1), ("C", 2), ("D", 3))},
        "early_end": {
            "trajs_early": sum(1 for i in infos if i["early"]),
            "topup_trajs": sum(1 for i in infos if i["topup"]),
            "short_last_trajs": sum(1 for i in infos if (not i["early"]) and i["n"] < args.steps_per_traj),
        },
        "reset_failures": int(sum(i["reset_fail"] for i in infos)),
        "ik_fails_total": int(sum(i["ik_fails"] for i in infos)),
        "force_stop": {
            "trajs": sum(1 for i in infos if i["fail_force"]),
            "axial_gt_14p7": sum(1 for i in infos if i["stop_axial"]),
            "lateral_gt_14p7": sum(1 for i in infos if i["stop_lateral"]),
            "torque_gt_1p91": sum(1 for i in infos if i["stop_torque"]),
            "by_mode": {m: sum(1 for i in infos if i["fail_force"] and i["mode"] == m) for m in MODES},
            "axial_by_mode": {m: sum(1 for i in infos if i["stop_axial"] and i["mode"] == m) for m in MODES},
            "lateral_by_mode": {m: sum(1 for i in infos if i["stop_lateral"] and i["mode"] == m) for m in MODES},
            "torque_by_mode": {m: sum(1 for i in infos if i["stop_torque"] and i["mode"] == m) for m in MODES},
        },
        "contact": {
            "contact_f_n": CONTACT_F_N,
            "contact_rows": n_contact,
            "contact_row_rate": rate(arr["f_mag_next"] >= CONTACT_F_N),
            "mean_f_mag_per_contact_step": round(f_contact_sum / n_contact, 4) if n_contact else None,
            "f_mag_per_contact_step": _pct(arr["f_mag_next"][arr["f_mag_next"] >= CONTACT_F_N]),
            "sliding_mm_per_traj": _pct([i["sliding_mm"] for i in infos]),
            "sliding_mm_total": round(float(sum(i["sliding_mm"] for i in infos)), 3),
            "sliding_mm_per_contact_step": round(float(sum(i["sliding_mm"] for i in infos)) / n_contact, 5)
                                           if n_contact else None,
        },
        "success": {
            "trajs": sum(1 for i in infos if i["success"]),
            "by_mode": {m: sum(1 for i in infos if i["success"] and i["mode"] == m) for m in MODES},
            "trajs_with_strict_row": sum(1 for i in infos if i["strict_any"]),
        },
        "rows_tip_inside_hole": int(inside_rows.sum()),
        "force_stats": {
            "fmax_ax_per_traj": _pct(traj_fmax),
            "fmax_lat_per_traj": _pct(np.maximum.reduceat(arr["fmax_lat"].astype(np.float64), starts)),
            "fmax_tick_per_traj": _pct([i["fmax_tick_max"] for i in infos]),
            "f_mag_max_per_traj": _pct([i["f_mag_max"] for i in infos]),
            "fmax_ax_per_row_contact": _pct(arr["fmax_ax"][arr["f_mag_next"] >= CONTACT_F_N]),
            "fmax_lat_per_row_contact": _pct(arr["fmax_lat"][arr["f_mag_next"] >= CONTACT_F_N]),
            "trajs_fmax_gt_10n": int((traj_fmax > 10.0).sum()),
            "force_stop_n": F_STOP_N,
            "torque_stop_nm": TORQUE_STOP_NM,
        },
        "wrench_stats": {                     # noise-free tool-point wrench on contact rows (|F| >= 1 N)
            "channels": ["Fx", "Fy", "Fz", "Mx", "My", "Mz"],
            "w_true_std_contact": [round(float(v), 5) for v in w_true[contact].std(0)] if contact.any() else None,
            "w_true_std_all": [round(float(v), 5) for v in w_true.std(0)],
            "w_true_mean_contact": [round(float(v), 5) for v in w_true[contact].mean(0)] if contact.any() else None,
            "torque_mag_contact": _pct(np.linalg.norm(w_true[contact, 3:], axis=1)),
            "tmax_per_traj": _pct([i["tmax"] for i in infos]),
            "f_peak_contact": _pct(arr["f_peak_next"][contact]) if contact.any() else None,   # HANDOFF 13
            "f_peak_minus_fmag_contact": _pct((arr["f_peak_next"] - arr["f_mag_next"])[contact]) if contact.any() else None,
        },
        "motion": {
            "free_rows": int(free.sum()),
            "free_advancing_rows": int(adv.sum()),
            "median_abs_dx_ax_free": round(float(np.median(np.abs(dx[free, 0]))), 4) if free.any() else None,
            "median_abs_dx_ax_free_advancing": round(float(np.median(np.abs(dx[adv, 0]))), 4) if adv.any() else None,
            "p90_abs_dx_ax_free_advancing": round(float(np.percentile(np.abs(dx[adv, 0]), 90)), 4) if adv.any() else None,
            "median_trans_norm_dx_free": round(float(np.median(np.linalg.norm(dx[free, :3], axis=1))), 4) if free.any() else None,
            "dx_abs_p95": [round(float(v), 4) for v in np.percentile(np.abs(dx), 95, axis=0)],
            "dx_abs_max": [round(float(v), 4) for v in np.max(np.abs(dx), axis=0)],
            "xc_minus_x_abs_p95": [round(float(v), 4) for v in np.percentile(np.abs(xc - x), 95, axis=0)],
        },
        "coverage": {
            "face_rel_bins": {"<-10": int((face_rel < -10).sum()), "-10..-2": int(((face_rel >= -10) & (face_rel < -2)).sum()),
                              "-2..0": int(((face_rel >= -2) & (face_rel < 0)).sum()), ">=0": int((face_rel >= 0).sum())},
        },
        "timing": {
            "elapsed_s": round(elapsed, 1),
            "workers": n_workers,
            "sec_per_traj_mean": round(float(np.mean(sec_traj)), 3),
            "sec_per_step_mean": round(float(np.sum(sec_traj) / N), 5),
        },
    }
    from blindins.v2_sim import DiskErrorSampler

    meta["eps_sampler"] = DiskErrorSampler("cpu").describe()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_path.with_name(f"{out_path.stem}.{os.getpid()}.tmp.npz")
    try:
        np.savez(tmp_npz, protocol=np.array(PROTOCOL), rot_lever_mm=np.array(float(ROT_LEVER_MM), np.float32), **arr)
        os.replace(tmp_npz, out_path)
    except Exception:
        tmp_npz.unlink(missing_ok=True)
        raise
    traj_path = out_path.with_name(f"{out_path.stem}_trajs.json")
    traj_path.write_text(json.dumps(infos, allow_nan=False), encoding="utf-8")
    tmp_meta = meta_path.with_name(f"{meta_path.stem}.{os.getpid()}.tmp.json")
    try:
        tmp_meta.write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(tmp_meta, meta_path)
    except Exception:
        tmp_meta.unlink(missing_ok=True)
        raise
    print(json.dumps(meta, indent=2), flush=True)
    print(f"[DONE] {N} rows, {n_trajs} trajectories -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
