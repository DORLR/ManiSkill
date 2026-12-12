"""Step-wise DreamIn v2 environment shared by every learning baseline (DreamerV3, TD-MPC2, RLPD, WSRL).

The episode logic is a line-by-line copy of `_dv3_rollout_worker` in `scripts/v2_train_dreamerv3.py`
(which an earlier audit found identical to `_real_rollout_worker` in `scripts/train_cam_dyna.py`):
same `Robot`, `setup_standoff_v2`, standoff snapshot/restore, `place_with_offset_v2`, `DiskErrorSampler`
(quadrant cycling), `sample_fixed_grasp`, u_cap ~ U(1.25, 2.0), ACT_SCALE, BOX, `local_dls_ik` (failure -> hold),
o23 observation (`_make_o23`), per-step reward (`_compute_step_rewards`), 240 steps, strict success.

Differences from DreamIn's online collector (all documented in docs_baselines/DESIGN.md):
  * grasps are drawn uniformly from the 32 train grasps (DreamIn's 1/3 failure-weighted curriculum is DreamIn's own
    component), `eps_per_setup` (default 3) episodes per grasp/jitter draw from one standoff snapshot;
  * the free-space reward anchor (A_lin, B_lin) is DreamIn's initial anchor (wm_r0.pt), fixed;
  * a placement failure redraws eps/u_cap (counted in `stats`) instead of being recorded as a failed episode.

Must run inside the simulator env (`wmins`). Observation modes:
  'o23'    : o23_t (23 numbers)                   - recurrent DreamerV3
  'stack8' : [o23_{t-7}, ..., o23_t] (184 numbers), frames before t=0 repeat o23_0 (same convention as the
             evaluator, whose history repeats x_0 with zero command terms; o23 of such a frame equals o23_0).
Input standardisation (HANDOFF 31 P1): when BL_OBS_NORM names the constants file (baselines/paths.sh sets it), every
returned o23 frame is (o23 - mu) / sd (baselines/obs_norm.py); the internal frames, reward and state stay raw.
"""
from __future__ import annotations

import os
import sys
from collections import deque
from pathlib import Path

for _thr_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thr_var, "1")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blindins.analysis_common import parse_gid  # noqa: E402
from blindins.core import (  # noqa: E402
    ACT_SCALE,
    BOX,
    FREE_SPACE_GATE_MM,
    HIST,
    ROT_LEVER_MM,
    U_PHYS,
    V2_STEPS,
    V_PHYS,
    RewardCfg,
    clone_state_dict,
    reward,
)
from blindins.v2_sim import (  # noqa: E402
    DiskErrorSampler,
    is_place_ok,
    place_with_offset_v2,
    sample_fixed_grasp,
    setup_standoff_v2,
)
from scripts.train_cam_dyna import (  # noqa: E402
    U_CAP_MAX,
    U_CAP_MIN,
    _WORKER_STATE,
    _close_worker_env,
    _setup_worker,
    load_grasp_metadata,
)

O23_DIM = 23
STACK = HIST  # 8 = DreamIn's policy history window
DEFAULT_ANCHOR = "runs_v2_cadfree/cont_mse_s0/wm_r0.pt"


def load_fixed_anchor(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """DreamIn's initial free-space anchor, fitted from the offline pool (train_cam_dyna.py ~L1508)."""
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    ck = torch.load(p, map_location="cpu", weights_only=True)
    sd = ck["state_dict"]
    A = sd["A_lin"].detach().cpu().numpy().astype(np.float32)
    B = sd["B_lin"].detach().cpu().numpy().astype(np.float32)
    if A.shape != (6, 6) or B.shape != (6, 6) or not (np.all(np.isfinite(A)) and np.all(np.isfinite(B))):
        raise ValueError(f"bad anchor in {p}")
    return A, B


def step_reward(
    x_traj: np.ndarray, xc_traj: np.ndarray, t: int, L_mm: float, A_lin: np.ndarray, B_lin: np.ndarray, rew_cfg: RewardCfg
) -> float:
    """Loop body of `_compute_step_rewards` (scripts/v2_train_dreamerv3.py) for one t, use_anchor=True."""
    x_prev = x_traj[t].astype(np.float64)
    x_cur = x_traj[t + 1].astype(np.float64)
    cmd_exec = xc_traj[t].astype(np.float64)
    v_prev = np.zeros(6, dtype=np.float64) if t == 0 else (x_traj[t] - x_traj[t - 1]).astype(np.float64)
    if (x_prev[0] + L_mm) < -float(FREE_SPACE_GATE_MM):
        r_pred_np = np.zeros(6, dtype=np.float64)
    else:
        dx_step = x_cur - x_prev
        u_cl = np.clip(cmd_exec - x_prev, -U_PHYS, U_PHYS)
        v_cl = np.clip(v_prev, -V_PHYS, V_PHYS)
        f_lin = u_cl @ A_lin.T + v_cl @ B_lin.T
        r_pred_np = dx_step - f_lin
    return float(
        reward(
            torch.tensor(x_cur, dtype=torch.float32),
            torch.tensor(r_pred_np, dtype=torch.float32),
            torch.tensor(L_mm, dtype=torch.float32),
            rew_cfg,
        ).item()
    )


class O23Tracker:
    """Builds o23 exactly like `_make_o23` (running search-coverage record of x + eps relative to its start)."""

    def __init__(self, xg_init: np.ndarray):
        self.xg_init = np.asarray(xg_init, dtype=np.float64).copy()
        self.cov = np.zeros(5, dtype=np.float64)  # min dy, max dy, min dz, max dz, max dx0 (all start at 0.0)

    def make(self, xg: np.ndarray, ug: np.ndarray, da: np.ndarray) -> np.ndarray:
        f18 = np.concatenate([xg, ug, da]).astype(np.float32)
        dx0 = float(xg[0] - self.xg_init[0])
        dy = float(xg[1] - self.xg_init[1])
        dz = float(xg[2] - self.xg_init[2])
        self.cov[0] = min(self.cov[0], dy)
        self.cov[1] = max(self.cov[1], dy)
        self.cov[2] = min(self.cov[2], dz)
        self.cov[3] = max(self.cov[3], dz)
        self.cov[4] = max(self.cov[4], dx0)
        cov5 = np.array(self.cov, dtype=np.float32)
        return np.concatenate([f18, cov5]).astype(np.float32)


class BlindInsertionCore:
    def __init__(
        self,
        seed: int,
        obs_mode: str = "stack8",
        horizon: int = V2_STEPS,
        eps_per_setup: int = 3,
        split: str = "data/split.json",
        grasps_dir: str = "data/wm_v1_src",
        anchor: str = DEFAULT_ANCHOR,
    ):
        if obs_mode not in ("o23", "stack8"):
            raise ValueError(obs_mode)
        self.obs_mode = obs_mode
        from baselines.obs_norm import env_constants

        self.obs_norm = env_constants()  # None: raw o23 (no BL_OBS_NORM)
        self.horizon = int(horizon)
        self.eps_per_setup = int(eps_per_setup)
        self.rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
        _meta, self.train_list = load_grasp_metadata(ROOT / split, ROOT / grasps_dir)
        self.train_gids = frozenset(r["gid"] for r in self.train_list)
        self.A_lin, self.B_lin = load_fixed_anchor(anchor)
        self.rew_cfg = RewardCfg()
        self.eps_sampler = DiskErrorSampler(device="cpu")
        self.scale = np.r_[np.full(3, 1000.0), np.full(3, float(ROT_LEVER_MM))]
        self.act_scale = ACT_SCALE.astype(np.float64)
        self.stats = {"setups": 0, "setup_fails": 0, "place_fails": 0, "episodes": 0, "steps": 0, "strict": 0, "ik_fails": 0}
        self._setup_key = None
        self._eps_on_setup = 0
        self._n_placed = 0  # successful placements (quadrant cycling, like DreamIn's ep_global counter)
        self._t = None
        _setup_worker()
        torch.set_num_threads(1)

    @property
    def obs_dim(self) -> int:
        return O23_DIM if self.obs_mode == "o23" else O23_DIM * STACK

    # ------------------------------------------------------------------ setup
    def _setup_grasp(self, grasp_idx: int, grasp_v2: tuple[float, float]) -> bool:
        from mani_skill.envs.tasks.tabletop.wminsertion_v2.ports import get_port_spec
        from wm.env.robot import Robot
        from wm.sim.geometry import port_axes

        rec = self.train_list[int(grasp_idx)]
        port_name = str(rec["port"])
        gid = parse_gid(port_name, str(rec["grasp"]))
        if gid != int(rec["gid"]) or gid not in self.train_gids:
            raise ValueError(f"LEAKAGE VIOLATION: gid={gid} ({rec['grasp']}) not in train split!")
        if _WORKER_STATE["port"] != port_name:
            _close_worker_env()
            _WORKER_STATE["robot"], _WORKER_STATE["port"] = Robot(port_name), port_name
        robot = _WORKER_STATE["robot"]
        robot.reset(int(rec["episode_seed"]), float(grasp_v2[0]), float(grasp_v2[1]))
        axis = np.asarray(rec["axis"], dtype=np.float64)
        H_star, ex, _reason = setup_standoff_v2(robot, axis)
        self.stats["setups"] += 1
        if H_star is None or ex is None:
            self.stats["setup_fails"] += 1
            self._setup_key = None
            return False
        self.robot = robot
        self.rec = rec
        self.H_star, self.ex = H_star, ex
        self.R = port_axes(axis)
        self.L_mm = float(get_port_spec(port_name).pin_length_m) * 1000.0
        self.st_standoff = clone_state_dict(robot.env.unwrapped.get_state_dict())
        self._setup_key = (int(grasp_idx), float(grasp_v2[0]), float(grasp_v2[1]))
        self._eps_on_setup = 0
        return True

    def _place(self, eps: np.ndarray) -> bool:
        robot = self.robot
        robot.env.unwrapped.set_state_dict(clone_state_dict(self.st_standoff))
        robot.base.agent.controller.reset()
        stage, _gap = place_with_offset_v2(robot, self.ex, self.H_star, eps, self.L_mm, st_standoff=self.st_standoff)
        if not is_place_ok(stage):
            self.stats["place_fails"] += 1
            return False
        return True

    # ------------------------------------------------------------------ API
    def reset(self, spec: dict | None = None) -> np.ndarray:
        """Start an episode. `spec` (tests only) forces grasp_idx, grasp_v2, eps, u_cap."""
        from wm.sim.geometry import relative_state

        n_try = 0
        while True:
            n_try += 1
            if n_try > 50:
                raise RuntimeError(f"50 consecutive setup/placement failures: {self.stats}")
            if spec is not None:
                key = (int(spec["grasp_idx"]), float(spec["grasp_v2"][0]), float(spec["grasp_v2"][1]))
                if self._setup_key != key and not self._setup_grasp(key[0], key[1:]):
                    raise RuntimeError("forced setup failed")
                eps = np.asarray(spec["eps"], dtype=np.float64)
                u_cap = float(spec["u_cap"])
            else:
                if self._setup_key is None or self._eps_on_setup >= self.eps_per_setup:
                    gi = int(self.rng.integers(0, len(self.train_list)))
                    gv2 = sample_fixed_grasp(self.rng)
                    if not self._setup_grasp(gi, gv2):
                        continue
                pid = int(self.rec["port_id"])
                eps = self.eps_sampler.sample_np(pid, self.rng, quad_id=self._n_placed % 4)
                u_cap = float(self.rng.uniform(U_CAP_MIN, U_CAP_MAX))
            if self._place(eps):
                break
            if spec is not None:
                raise RuntimeError("forced placement failed")
        self._eps_on_setup += 1
        self._n_placed += 1
        self.eps = eps
        self.u_cap = u_cap
        x = relative_state(self.robot.hand_pose(), self.H_star, self.R) * self.scale
        self.x = x
        self.cmd = x.copy()
        self.hist_x = [x.copy()] * (HIST + 1)
        self.hist_xc = [self.cmd.copy()] * (HIST + 1)
        self.x_traj = np.zeros((self.horizon + 1, 6), dtype=np.float32)
        self.xc_traj = np.zeros((self.horizon, 6), dtype=np.float32)
        self.x_traj[0] = x.astype(np.float32)
        self.tracker = O23Tracker(x + eps)
        self.ik_fails = 0
        self._t = 0
        o23 = self._o23()
        self.frames = deque([o23] * STACK, maxlen=STACK)
        return self._obs(o23)

    # ------------------------------------------------------------------ resume (episode boundaries only)
    def get_state(self) -> dict:
        """Everything that decides future episodes: RNG, grasp-setup reuse, quadrant counter, counters."""
        return {"rng": self.rng.bit_generator.state, "n_placed": int(self._n_placed), "setup_key": self._setup_key,
                "eps_on_setup": int(self._eps_on_setup), "stats": dict(self.stats)}

    def set_state(self, st: dict) -> None:
        """Restore get_state() output in a fresh simulator. The grasp setup still in use is rebuilt (same grasp and
        episode seed). Not bit-exact: the motion planner's own RNGs (mplib/OMPL, never seeded, as in DreamIn's
        training env) start fresh, so IK restarts may differ; episodes follow the same distribution."""
        key = st["setup_key"]
        self._setup_key = None
        self._eps_on_setup = 0
        if key is not None and int(st["eps_on_setup"]) < self.eps_per_setup:
            # a setup that reset() would reuse; one whose episodes are used up is replaced by reset() anyway
            if self._setup_grasp(int(key[0]), (float(key[1]), float(key[2]))):
                self._eps_on_setup = int(st["eps_on_setup"])
            else:  # rare: reset() then draws the next setup, like after any failed setup
                print(f"resume: rebuilding setup {key} failed; the next reset draws a new one", flush=True)
        self._n_placed = int(st["n_placed"])
        self.rng.bit_generator.state = st["rng"]
        self.stats = dict(st["stats"])
        self._t = None

    def _o23(self) -> np.ndarray:
        xg = self.hist_x[-1] + self.eps
        ug = self.hist_xc[-1] - self.hist_x[-1]
        da = self.hist_xc[-1] - self.hist_xc[-2]
        return self.tracker.make(xg, ug, da)

    def _obs(self, o23: np.ndarray) -> np.ndarray:
        x = o23 if self.obs_mode == "o23" else np.concatenate(list(self.frames)).astype(np.float32)
        if self.obs_norm is None:
            return x
        from baselines.obs_norm import normalize_stack8

        return normalize_stack8(x, self.obs_norm)

    def step(self, a_norm) -> tuple[np.ndarray, float, bool, dict]:
        from blindins.cam_goal import local_dls_ik
        from wm.sim.geometry import pose_from_state, relative_state

        if self._t is None or self._t >= self.horizon:
            raise RuntimeError("step() called without reset()")
        t = self._t
        a_norm = np.clip(np.asarray(a_norm, dtype=np.float64).reshape(6), -1.0, 1.0)
        if not np.all(np.isfinite(a_norm)):
            raise ValueError(f"non-finite action {a_norm}")
        a_mm = a_norm * self.act_scale
        robot, x, eps = self.robot, self.x, self.eps
        new_cmd = np.clip(self.cmd + a_mm, -eps - BOX, -eps + BOX)
        lead = new_cmd - x
        nl = float(np.linalg.norm(lead))
        if nl > self.u_cap:
            lead *= self.u_cap / nl
        cmd_cand = x + lead
        sol = local_dls_ik(robot, pose_from_state(cmd_cand / self.scale, self.H_star, self.R), robot.qpos())
        if sol is None:
            self.ik_fails += 1
            sol = np.array(robot.qpos(), dtype=np.float32, copy=True)
            cmd_exec = x.copy()
        else:
            cmd_exec = cmd_cand
        robot._command(sol, 1)
        x = relative_state(robot.hand_pose(), self.H_star, self.R) * self.scale
        self.x = x
        self.cmd = cmd_exec
        self.x_traj[t + 1] = x.astype(np.float32)
        self.xc_traj[t] = cmd_exec.astype(np.float32)
        self.hist_x.append(x.copy())
        self.hist_xc.append(cmd_exec.copy())
        r = step_reward(self.x_traj, self.xc_traj, t, self.L_mm, self.A_lin, self.B_lin, self.rew_cfg)
        self._t = t + 1
        self.stats["steps"] += 1
        o23 = self._o23()
        self.frames.append(o23)
        done = self._t >= self.horizon
        info: dict = {"t": self._t}
        if done:
            from wm.data.outcome import diagnosis
            from wm.data.recorder import _truth_rel

            d = diagnosis(_truth_rel(robot))
            depth_end = float(d["depth_left_m"]) * 1000.0
            lat_end = float(d["lateral_m"]) * 1000.0
            ang_end = float(d["angle_deg"])
            strict = (abs(depth_end) < 1.25) and (lat_end < 2.0) and (ang_end < 4.0)
            self.stats["episodes"] += 1
            self.stats["strict"] += int(strict)
            self.stats["ik_fails"] += int(self.ik_fails)
            info.update(
                strict=bool(strict),
                depth_end=round(depth_end, 3),
                lat_end=round(lat_end, 3),
                ang_end=round(ang_end, 3),
                ik_fails=int(self.ik_fails),
                gid=int(self.rec["gid"]),
            )
        return self._obs(o23), r, done, info

    def close(self) -> None:
        _close_worker_env()
