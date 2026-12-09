"""Fair Zero-Offline DreamerV3 (Hafner et al., Nature 2025) Baseline for DreamIn v2.

Matches DreamIn v2 & `mf_strong` training protocol bit-for-bit on environment interaction:
  - Strictly `train` 32 grasps from `data/split.json` (hard-blocks `dev` / `test`).
  - Identical `DiskErrorSampler` (5.0 mm area-uniform 4-quadrant disk, +-1.5 mm axial, 2.53 deg rot),
    `sample_fixed_grasp` (-35 deg +-2 deg, -20 mm +-1 mm), `U_CAP ~ U(1.25, 2.00)`, `V2_STEPS = 240`,
    `ROT_LEVER_MM = 17.0`, `ACT_SCALE`, `BOX`, `local_dls_ik`, and `RewardCfg`.
  - Strictly ZERO offline data: linear free-space anchor `(A_lin, B_lin)` for `RewardCfg.w_c` is fitted
    ONCE from Round-0's own online contact-free rollouts (>= 2,000 rows) BEFORE inserting Round-0
    episodes into replay (with Round-0 rewards recomputed using the fitted anchor), and frozen thereafter.
  - Deployable checkpoints (`ckpt_r{r}.pt`) contain ONLY `encoder`, `rssm`, `actor`, `act_scale`
    with `protocol = "dreamin_v2_cadfree"`, `policy_type = "dreamerv3"`, evaluated directly inside
    `scripts/v2_eval_cadfree.py` on identical 0-CAD suites (`--seed 20261208`).
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path

for _thr_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thr_var] = "1"

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blindins.analysis_common import load_locked_split, parse_gid  # noqa: E402
from blindins.cat_wm import fit_free_space_anchor  # noqa: E402
from blindins.core import (  # noqa: E402
    ACT_SCALE,
    BOX,
    FIXED_GRASP_PITCH_DEG,
    FIXED_GRASP_POS_M,
    FREE_SPACE_GATE_MM,
    GPUMonitor,
    GRASP_PITCH_JITTER_DEG,
    GRASP_POS_JITTER_M,
    HIST,
    ROT_LEVER_MM,
    U_PHYS,
    V2_STEPS,
    V_PHYS,
    XG0_AXIAL_MM,
    RewardCfg,
    clone_state_dict,
    reward,
)
from blindins.dreamerv3 import DreamerV3Agent, DreamerV3Cfg, DreamerV3DeployPolicy  # noqa: E402
from blindins.gru_policy import GRU_IN_DIM  # noqa: E402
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
    _append_jsonl,
    _atomic_torch_save,
    _atomic_write_json,
    _close_worker_env,
    _prune_metrics_jsonl,
    _resolve,
    _setup_worker,
    load_grasp_metadata,
)


def _compute_step_rewards(
    x_traj: np.ndarray,
    xc_traj: np.ndarray,
    L_mm: float,
    A_lin: np.ndarray,
    B_lin: np.ndarray,
    rew_cfg: RewardCfg,
    use_anchor: bool,
) -> np.ndarray:
    """Compute per-step scalar rewards `r_0..r_{T-1}` matching `train_cam_dyna.py` bit-for-bit."""
    steps = int(xc_traj.shape[0])
    rew_out = np.zeros((steps,), dtype=np.float32)
    for t in range(steps):
        x_prev = x_traj[t].astype(np.float64)
        x_cur = x_traj[t + 1].astype(np.float64)
        cmd_exec = xc_traj[t].astype(np.float64)
        v_prev = np.zeros(6, dtype=np.float64) if t == 0 else (x_traj[t] - x_traj[t - 1]).astype(np.float64)
        if (not use_anchor) or ((x_prev[0] + L_mm) < -float(FREE_SPACE_GATE_MM)):
            r_pred_np = np.zeros(6, dtype=np.float64)
        else:
            dx_step = x_cur - x_prev
            u_cl = np.clip(cmd_exec - x_prev, -U_PHYS, U_PHYS)
            v_cl = np.clip(v_prev, -V_PHYS, V_PHYS)
            f_lin = u_cl @ A_lin.T + v_cl @ B_lin.T
            r_pred_np = dx_step - f_lin
        rew_out[t] = float(
            reward(
                torch.tensor(x_cur, dtype=torch.float32),
                torch.tensor(r_pred_np, dtype=torch.float32),
                torch.tensor(L_mm, dtype=torch.float32),
                rew_cfg,
            ).item()
        )
    return rew_out


def _dv3_rollout_worker(job: tuple) -> dict:
    """Run real ManiSkill episodes strictly on ONE `train` grasp using `DreamerV3DeployPolicy`."""
    (
        grasp_rec,
        grasp_v2,
        ep_specs,
        policy_path_str,
        dv3_cfg_dict,
        A_lin_np,
        B_lin_np,
        steps,
        train_gids,
        rew_cfg_dict,
        explore_random,
        need_raw_traj,
    ) = job

    _setup_worker()
    from blindins.cam_goal import local_dls_ik
    from mani_skill.envs.tasks.tabletop.wminsertion_v2.ports import get_port_spec
    from wm.data.outcome import diagnosis
    from wm.data.recorder import _truth_rel
    from wm.env.robot import Robot
    from wm.sim.geometry import port_axes, pose_from_state, relative_state

    port_name = str(grasp_rec["port"])
    gid_meta = parse_gid(port_name, str(grasp_rec["grasp"]))
    if gid_meta != int(grasp_rec["gid"]) or gid_meta not in train_gids:
        raise ValueError(f"LEAKAGE VIOLATION: gid={gid_meta} ({grasp_rec['grasp']}) not in train split!")

    out: dict = {
        "gid": gid_meta,
        "port": port_name,
        "grasp": str(grasp_rec["grasp"]),
        "episodes": [],
        "replay_eps": [],
        "free_hx": [],
        "free_cmd": [],
        "free_dx": [],
    }

    try:
        torch.set_num_threads(1)
        device = torch.device("cpu")
        rew_cfg = RewardCfg(**rew_cfg_dict)
        anchor_ready = bool(np.any(A_lin_np != 0.0) or np.any(B_lin_np != 0.0))

        if _WORKER_STATE["port"] != port_name:
            _close_worker_env()
            _WORKER_STATE["robot"], _WORKER_STATE["port"] = Robot(port_name), port_name
        robot = _WORKER_STATE["robot"]

        pitch_v2, pos_v2 = float(grasp_v2[0]), float(grasp_v2[1])
        robot.reset(int(grasp_rec["episode_seed"]), pitch_v2, pos_v2)
        axis = np.asarray(grasp_rec["axis"], dtype=np.float64)
        H_star, ex, st_reason = setup_standoff_v2(robot, axis)
        if H_star is None or ex is None:
            out["error"] = f"standoff setup failed: {st_reason}"
            return out
        R = port_axes(axis)
        L_mm = float(get_port_spec(port_name).pin_length_m) * 1000.0
        scale = np.r_[np.full(3, 1000.0), np.full(3, float(ROT_LEVER_MM))]
        st_standoff = clone_state_dict(robot.env.unwrapped.get_state_dict())

        ctrl = DreamerV3DeployPolicy(cfg=dv3_cfg_dict).to(device)
        deploy_sd_cpu = torch.load(policy_path_str, map_location="cpu", weights_only=True)
        ctrl.load_state_dict(deploy_sd_cpu, strict=True)
        ctrl.eval()
        act_scale_np = ctrl.act_scale.detach().cpu().numpy().astype(np.float64)

        for ep in ep_specs:
            ep_seed = int(ep["seed"]) & 0xFFFFFFFF
            rng = np.random.default_rng(ep_seed)
            torch.manual_seed(ep_seed & 0x7FFFFFFF)
            eps = np.asarray(ep["eps"], dtype=np.float64)
            u_cap_ep = float(ep["u_cap"])
            stochastic = bool(ep["stochastic"])

            robot.env.unwrapped.set_state_dict(clone_state_dict(st_standoff))
            robot.base.agent.controller.reset()
            stage, _true_gap_mm = place_with_offset_v2(robot, ex, H_star, eps, L_mm, st_standoff=st_standoff)
            if not is_place_ok(stage):
                out["episodes"].append({"ok": False, "stage": stage, "strict": False, "stochastic": stochastic})
                continue

            x = relative_state(robot.hand_pose(), H_star, R) * scale
            cmd = x.copy()
            hist_x = [x.copy()] * (HIST + 1)
            hist_xc = [cmd.copy()] * (HIST + 1)
            x_traj = np.zeros((steps + 1, 6), dtype=np.float32)
            xc_traj = np.zeros((steps, 6), dtype=np.float32)
            x_traj[0] = x.astype(np.float32)

            # DreamerV3 episode arrays of length (steps + 1):
            # index 0: o_0, prev_a=0, rew=0, is_first=True
            # index t+1: o_{t+1}, prev_a=a_t (norm in [-1, 1]), rew=r_t, is_first=False
            obs_ep = np.zeros((steps + 1, GRU_IN_DIM), dtype=np.float32)
            act_ep = np.zeros((steps + 1, 6), dtype=np.float32)
            rew_ep = np.zeros((steps + 1,), dtype=np.float32)
            is_first_ep = np.zeros((steps + 1,), dtype=np.bool_)
            is_first_ep[0] = True

            ctrl.reset(1)
            xg_init = x + eps
            cov_min_y = 0.0
            cov_max_y = 0.0
            cov_min_z = 0.0
            cov_max_z = 0.0
            cov_max_x0 = 0.0

            def _make_o23(x_cur: np.ndarray, cmd_cur: np.ndarray, cmd_prev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                nonlocal cov_min_y, cov_max_y, cov_min_z, cov_max_z, cov_max_x0
                xg = x_cur + eps
                ug = cmd_cur - x_cur
                da = cmd_cur - cmd_prev
                f18 = np.concatenate([xg, ug, da]).astype(np.float32)
                dx0 = float(xg[0] - xg_init[0])
                dy = float(xg[1] - xg_init[1])
                dz = float(xg[2] - xg_init[2])
                cov_min_y = min(cov_min_y, dy)
                cov_max_y = max(cov_max_y, dy)
                cov_min_z = min(cov_min_z, dz)
                cov_max_z = max(cov_max_z, dz)
                cov_max_x0 = max(cov_max_x0, dx0)
                cov5 = np.array([cov_min_y, cov_max_y, cov_min_z, cov_max_z, cov_max_x0], dtype=np.float32)
                return f18, np.concatenate([f18, cov5]).astype(np.float32)

            ik_fails = 0
            for t in range(steps):
                f18_t, o23_t = _make_o23(hist_x[-1], hist_xc[-1], hist_xc[-2])
                obs_ep[t] = o23_t
                if explore_random:
                    a_norm = rng.uniform(-1.0, 1.0, size=6).astype(np.float64)
                    a_mm = a_norm * act_scale_np
                else:
                    with torch.no_grad():
                        a_t, _ = ctrl.act(torch.from_numpy(f18_t[None, :]), noise=stochastic)
                    a_mm = a_t.detach().cpu().numpy()[0].astype(np.float64)
                    a_norm = np.clip(a_mm / act_scale_np, -1.0, 1.0)

                new_cmd = np.clip(cmd + a_mm, -eps - BOX, -eps + BOX)
                lead = new_cmd - x
                nl = float(np.linalg.norm(lead))
                if nl > u_cap_ep:
                    lead *= u_cap_ep / nl
                cmd_cand = x + lead

                sol = local_dls_ik(robot, pose_from_state(cmd_cand / scale, H_star, R), robot.qpos())
                if sol is None:
                    ik_fails += 1
                    sol = np.array(robot.qpos(), dtype=np.float32, copy=True)
                    cmd_exec = x.copy()
                else:
                    cmd_exec = cmd_cand
                robot._command(sol, 1)
                x = relative_state(robot.hand_pose(), H_star, R) * scale
                cmd = cmd_exec

                x_traj[t + 1] = x.astype(np.float32)
                xc_traj[t] = cmd_exec.astype(np.float32)
                hist_x.append(x.copy())
                hist_xc.append(cmd_exec.copy())
                act_ep[t + 1] = a_norm.astype(np.float32)

            _, o23_end = _make_o23(hist_x[-1], hist_xc[-1], hist_xc[-2])
            obs_ep[steps] = o23_end
            rew_ep[1:] = _compute_step_rewards(
                x_traj, xc_traj, L_mm, A_lin_np, B_lin_np, rew_cfg, use_anchor=anchor_ready
            )

            d = diagnosis(_truth_rel(robot))
            depth_end = float(d["depth_left_m"]) * 1000.0
            lat_end = float(d["lateral_m"]) * 1000.0
            ang_end = float(d["angle_deg"])
            strict = (abs(depth_end) < 1.25) and (lat_end < 2.0) and (ang_end < 4.0)

            out["episodes"].append({
                "ok": True,
                "strict": bool(strict),
                "depth_end": round(depth_end, 3),
                "lat_end": round(lat_end, 3),
                "ang_end": round(ang_end, 3),
                "ik_fails": int(ik_fails),
                "stochastic": bool(stochastic),
            })
            ep_rec: dict = {
                "obs": obs_ep,
                "act": act_ep,
                "rew": rew_ep,
                "is_first": is_first_ep,
            }
            if need_raw_traj:
                ep_rec["x_traj"] = x_traj
                ep_rec["xc_traj"] = xc_traj
                ep_rec["L_mm"] = float(L_mm)
            out["replay_eps"].append(ep_rec)

            if need_raw_traj and steps >= 2:
                for t0 in range(1, steps):
                    fr_c = float(x_traj[t0, 0]) + L_mm
                    fr_n = float(x_traj[t0 + 1, 0]) + L_mm
                    if (
                        fr_c < -float(FREE_SPACE_GATE_MM)
                        and fr_n < -1.0
                        and bool(np.all(np.isfinite(x_traj[t0 - 1 : t0 + 2])))
                        and bool(np.all(np.isfinite(xc_traj[t0])))
                    ):
                        out["free_hx"].append(x_traj[t0 - 1 : t0 + 1])
                        out["free_cmd"].append(xc_traj[t0])
                        out["free_dx"].append(x_traj[t0 + 1] - x_traj[t0])
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["traceback"] = traceback.format_exc()
        _close_worker_env()
    return out


class StepReplayBuffer:
    """Flat contiguous circular step buffer crossing episode boundaries cleanly via `is_first`.

    Eliminates 64x boundary under-sampling of standoff (`t=0`) and seated (`t=240`) transitions,
    holds 1.25M steps (> 5,180 full episodes, zero eviction over 96 rounds = 1.11M steps), and
    never samples across the circular write seam `self.ptr`.
    """

    def __init__(self, max_steps: int = 1_250_000, obs_dim: int = GRU_IN_DIM) -> None:
        self.max_steps = int(max_steps)
        self.obs_dim = int(obs_dim)
        self.obs = np.zeros((self.max_steps, self.obs_dim), dtype=np.float32)
        self.act = np.zeros((self.max_steps, 6), dtype=np.float32)
        self.rew = np.zeros((self.max_steps,), dtype=np.float32)
        self.is_first = np.zeros((self.max_steps,), dtype=np.bool_)
        self.size = 0
        self.ptr = 0
        self.n_episodes = 0

    def add_episodes(self, eps: list[dict]) -> None:
        for ep in eps:
            obs_e = ep["obs"]
            act_e = ep["act"]
            rew_e = ep["rew"]
            isf_e = ep["is_first"]
            L = int(obs_e.shape[0])
            if L > self.max_steps:
                raise ValueError(f"Episode len {L} > max_steps {self.max_steps}")
            end = self.ptr + L
            if end <= self.max_steps:
                self.obs[self.ptr : end] = obs_e
                self.act[self.ptr : end] = act_e
                self.rew[self.ptr : end] = rew_e
                self.is_first[self.ptr : end] = isf_e
            else:
                first = self.max_steps - self.ptr
                rest = L - first
                self.obs[self.ptr :] = obs_e[:first]
                self.act[self.ptr :] = act_e[:first]
                self.rew[self.ptr :] = rew_e[:first]
                self.is_first[self.ptr :] = isf_e[:first]
                self.obs[:rest] = obs_e[first:]
                self.act[:rest] = act_e[first:]
                self.rew[:rest] = rew_e[first:]
                self.is_first[:rest] = isf_e[first:]
            self.ptr = end % self.max_steps
            self.size = min(self.max_steps, self.size + L)
            self.n_episodes += 1

    def sample_batch(
        self,
        batch_size: int,
        seq_len: int,
        rng: np.random.Generator,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        L = int(seq_len)
        if self.size < L:
            raise RuntimeError(f"StepReplayBuffer size {self.size} < seq_len {L}")
        max_off = self.size - L
        offsets = rng.integers(0, max_off + 1, size=int(batch_size))
        base = self.ptr if self.size == self.max_steps else 0
        idx = (base + offsets[:, None] + np.arange(L, dtype=np.int64)[None, :]) % self.max_steps
        obs_b = torch.from_numpy(self.obs[idx]).to(device=device, non_blocking=True)
        act_b = torch.from_numpy(self.act[idx]).to(device=device, non_blocking=True)
        rew_b = torch.from_numpy(self.rew[idx]).to(device=device, non_blocking=True)
        isf_b = torch.from_numpy(self.is_first[idx]).to(device=device, non_blocking=True)
        # Fixed-horizon PEB episodes never terminate early -> cont = 1.0 everywhere (Pardo et al., ICML 2018)
        cont_b = torch.ones_like(rew_b)
        return obs_b, act_b, rew_b, isf_b, cont_b

    def state_dict(self) -> dict:
        n = int(self.size)
        return {
            "max_steps": int(self.max_steps),
            "size": n,
            "ptr": int(self.ptr),
            "n_episodes": int(self.n_episodes),
            "obs": torch.from_numpy(self.obs[:n].copy()),
            "act": torch.from_numpy(self.act[:n].copy()),
            "rew": torch.from_numpy(self.rew[:n].copy()),
            "is_first": torch.from_numpy(self.is_first[:n].copy()),
        }

    def load_state_dict(self, sd: dict) -> None:
        n = int(sd["size"])
        saved_max = int(sd.get("max_steps", self.max_steps))
        saved_ptr = int(sd["ptr"])
        if n > self.max_steps:
            raise ValueError(f"Saved replay size {n} > max_steps {self.max_steps}")
        obs_np = sd["obs"].detach().cpu().numpy()
        act_np = sd["act"].detach().cpu().numpy()
        rew_np = sd["rew"].detach().cpu().numpy()
        isf_np = sd["is_first"].detach().cpu().numpy()
        if n == saved_max and saved_max != self.max_steps:
            # Unroll wrapped ring buffer chronologically into larger capacity
            shift = -(saved_ptr % saved_max)
            obs_np = np.roll(obs_np, shift, axis=0)
            act_np = np.roll(act_np, shift, axis=0)
            rew_np = np.roll(rew_np, shift, axis=0)
            isf_np = np.roll(isf_np, shift, axis=0)
            new_ptr = n % self.max_steps
        else:
            new_ptr = saved_ptr % self.max_steps
        self.obs[:n] = obs_np
        self.act[:n] = act_np
        self.rew[:n] = rew_np
        self.is_first[:n] = isf_np
        self.size = n
        self.ptr = new_ptr
        self.n_episodes = int(sd.get("n_episodes", 0))


def main() -> None:
    ap = argparse.ArgumentParser(description="Fair Zero-Offline DreamerV3 Baseline for DreamIn v2")
    ap.add_argument("--split", default="data/split.json")
    ap.add_argument("--grasps-dir", default="data/wm_v1_src")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=48)
    ap.add_argument("--online-eps-per-round", type=int, default=48)
    ap.add_argument("--horizon", type=int, default=V2_STEPS)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--batch-length", type=int, default=64)
    ap.add_argument("--train-ratio", type=float, default=256.0)
    ap.add_argument("--pretrain-steps", type=int, default=100)
    ap.add_argument("--grasp-stats-decay", type=float, default=0.95)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for DreamerV3 training")
    if args.rounds < 1 or args.online_eps_per_round < 1 or args.horizon < 16:
        raise ValueError("Invalid rounds / eps / horizon")
    if args.batch_size < 1 or args.batch_length < 8 or args.batch_length > args.horizon + 1:
        raise ValueError(f"batch_length={args.batch_length} must be in [8, {args.horizon + 1}]")
    if not (math.isfinite(args.train_ratio) and args.train_ratio > 0.0):
        raise ValueError(f"Invalid --train-ratio={args.train_ratio}")
    if not (math.isfinite(args.grasp_stats_decay) and 0.0 < args.grasp_stats_decay <= 1.0):
        raise ValueError(f"Invalid --grasp-stats-decay={args.grasp_stats_decay}")

    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(int(args.seed))
    torch.cuda.manual_seed_all(int(args.seed))
    np.random.seed(int(args.seed) & 0xFFFFFFFF)

    out_dir = _resolve(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "train_state.pt"
    metrics_path = out_dir / "metrics.jsonl"
    worker_policy_path = out_dir / ".worker_policy.pt"

    split_path = _resolve(args.split)
    grasps_dir = _resolve(args.grasps_dir)
    split_gids = load_locked_split(split_path)
    _meta_by_gid, train_list = load_grasp_metadata(split_path, grasps_dir)
    train_gids = frozenset(r["gid"] for r in train_list)

    eps_sampler = DiskErrorSampler(device=device)
    rew_cfg = RewardCfg()
    dv3_cfg = DreamerV3Cfg(discount=float(rew_cfg.gamma), discount_lambda=float(rew_cfg.lam))
    agent = DreamerV3Agent(dv3_cfg, device=device)

    replay = StepReplayBuffer(max_steps=1_250_000, obs_dim=GRU_IN_DIM)
    grasp_stats: dict[int, dict[str, float]] = {r["gid"]: {"ok": 0.0, "strict": 0.0} for r in train_list}
    A_lin = np.zeros((6, 6), dtype=np.float32)
    B_lin = np.zeros((6, 6), dtype=np.float32)
    free_buf: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    start_round = 0
    total_grad_steps = 0

    if args.resume and state_path.is_file():
        ck = torch.load(state_path, map_location="cpu", weights_only=True)
        if ck.get("protocol") != "dreamin_v2_cadfree" or ck.get("mode") != "dreamerv3":
            raise ValueError(f"Resume protocol/mode mismatch in {state_path}")
        if int(ck.get("seed", -1)) != int(args.seed) or int(ck.get("horizon", -1)) != int(args.horizon):
            raise ValueError(f"Resume seed/horizon mismatch in {state_path}")
        saved_gids = {int(k) for k in ck.get("grasp_stats", {})}
        if not saved_gids.issubset(split_gids["train"]):
            raise ValueError("LEAKAGE VIOLATION in saved grasp_stats")
        agent.load_state_dict(ck["agent"], strict=True)
        agent.opt_wm.load_state_dict(ck["opt_wm"])
        agent.opt_actor.load_state_dict(ck["opt_actor"])
        agent.opt_critic.load_state_dict(ck["opt_critic"])
        replay.load_state_dict(ck["replay"])
        A_lin = ck["A_lin"].detach().cpu().numpy().astype(np.float32)
        B_lin = ck["B_lin"].detach().cpu().numpy().astype(np.float32)
        if ck.get("free_buf") is not None:
            fb = ck["free_buf"]
            free_buf = (
                fb["hx"].detach().cpu().numpy().astype(np.float32),
                fb["cmd"].detach().cpu().numpy().astype(np.float32),
                fb["dx"].detach().cpu().numpy().astype(np.float32),
            )
        for gk, gv in ck.get("grasp_stats", {}).items():
            grasp_stats[int(gk)] = {"ok": float(gv["ok"]), "strict": float(gv["strict"])}
        start_round = int(ck["completed_round"]) + 1
        total_grad_steps = int(ck.get("total_grad_steps", 0))
        _prune_metrics_jsonl(metrics_path, keep_before_round=start_round)
        print(
            f"[RESUME] Resumed dreamerv3 (seed={args.seed}) from round {start_round}/{args.rounds} "
            f"(replay_steps={replay.size}, eps={replay.n_episodes}, grad_steps={total_grad_steps})",
            flush=True,
        )
        if start_round >= int(args.rounds):
            print(f"[RESUME] Already completed all {args.rounds} rounds; exiting cleanly.", flush=True)
            return
    else:
        metrics_path.unlink(missing_ok=True)

    if not bool(args.no_compile):
        agent.enable_compile()

    cfg_meta = {
        "protocol": "dreamin_v2_cadfree",
        "mode": "dreamerv3",
        "policy_type": "dreamerv3",
        "seed": int(args.seed),
        "rounds": int(args.rounds),
        "online_eps_per_round": int(args.online_eps_per_round),
        "horizon": int(args.horizon),
        "batch_size": int(args.batch_size),
        "batch_length": int(args.batch_length),
        "train_ratio": float(args.train_ratio),
        "pretrain_steps": int(args.pretrain_steps),
        "grasp_stats_decay": float(args.grasp_stats_decay),
        "zero_offline": True,
        "dv3_cfg": asdict(dv3_cfg),
        "eps_sampler": eps_sampler.describe(),
        "act_scale_mm": [float(v) for v in ACT_SCALE],
        "box_mm": [float(v) for v in BOX],
        "rot_lever_mm": float(ROT_LEVER_MM),
        "xg0_axial_mm": float(XG0_AXIAL_MM),
        "u_cap_range_mm": [U_CAP_MIN, U_CAP_MAX],
        "fixed_grasp": {
            "pitch_deg": FIXED_GRASP_PITCH_DEG,
            "pos_m": FIXED_GRASP_POS_M,
            "pitch_jitter_deg": GRASP_PITCH_JITTER_DEG,
            "pos_jitter_m": GRASP_POS_JITTER_M,
        },
    }
    _atomic_write_json(cfg_meta, out_dir / "config.json")

    rew_cfg_dict = {
        "w_p": rew_cfg.w_p,
        "w_r": rew_cfg.w_r,
        "bonus": rew_cfg.bonus,
        "w_c": rew_cfg.w_c,
        "gamma": rew_cfg.gamma,
        "lam": rew_cfg.lam,
    }
    dv3_cfg_dict = asdict(dv3_cfg)
    steps_per_round = int(args.online_eps_per_round) * int(args.horizon)
    updates_per_round = max(
        1, int(round(float(steps_per_round) * float(args.train_ratio) / float(args.batch_size * args.batch_length)))
    )
    print(
        f"[DREAMERV3] seed={args.seed} rounds={args.rounds} eps/rd={args.online_eps_per_round} "
        f"steps/rd={steps_per_round} bs={args.batch_size} bl={args.batch_length} "
        f"train_ratio={args.train_ratio} -> {updates_per_round} grad_updates/round",
        flush=True,
    )

    pool = mp.get_context("spawn").Pool(int(args.workers))
    gmon = GPUMonitor(interval_s=0.5)
    gmon.start()
    t_all = time.time()
    completed_ok = False

    try:
        for r_idx in range(start_round, int(args.rounds)):
            t_rd = time.time()
            rng_col = np.random.default_rng((int(args.seed) * 10007 + int(r_idx) * 7919 + 13) & 0xFFFFFFFF)
            rng_trn = np.random.default_rng((int(args.seed) * 31337 + int(r_idx) * 104729 + 7) & 0xFFFFFFFF)
            rd_torch_seed = (int(args.seed) * 100003 + int(r_idx) * 9973 + 31) & 0x7FFFFFFF
            torch.manual_seed(rd_torch_seed)
            torch.cuda.manual_seed_all(rd_torch_seed)

            # Grasp allocation identical to train_cam_dyna.py
            n_grasps = len(train_list)
            base_per = (2 * int(args.online_eps_per_round)) // (3 * n_grasps)
            counts = {r["gid"]: base_per for r in train_list}
            rem = int(args.online_eps_per_round) - base_per * n_grasps
            if rem > 0:
                weights = np.zeros(n_grasps, dtype=np.float64)
                for i, r in enumerate(train_list):
                    st = grasp_stats[r["gid"]]
                    fail_rate = 1.0 - (float(st["strict"]) / float(st["ok"])) if st["ok"] > 0 else 0.5
                    weights[i] = fail_rate + 0.15
                weights /= weights.sum()
                replace_flag = not (base_per == 0 and rem <= n_grasps)
                extra_idx = rng_col.choice(n_grasps, size=rem, replace=replace_flag, p=weights)
                for idx_i in extra_idx:
                    counts[train_list[int(idx_i)]["gid"]] += 1

            # Atomic single-file policy broadcast avoids 740 MB/round mp.Pool pickle IPC
            _atomic_torch_save(agent.deploy_state_dict(), worker_policy_path)
            explore_random = (r_idx == 0 and replay.size == 0)
            anchor_fitted = bool(np.any(A_lin != 0.0) or np.any(B_lin != 0.0))
            need_raw_traj = not anchor_fitted

            jobs = []
            ep_global = 0
            for r in train_list:
                gid = r["gid"]
                pid = r["port_id"]
                n_ep = counts[gid]
                if n_ep <= 0:
                    continue
                ep_specs = []
                for _ in range(n_ep):
                    eps = eps_sampler.sample_np(pid, rng_col, quad_id=(r_idx * 4 + ep_global) % 4)
                    u_cap_ep = float(rng_col.uniform(U_CAP_MIN, U_CAP_MAX))
                    ep_specs.append({
                        "seed": int(rng_col.integers(0, 1 << 30)),
                        "eps": eps.tolist(),
                        "u_cap": u_cap_ep,
                        "stochastic": True,
                    })
                    ep_global += 1
                grasp_v2 = sample_fixed_grasp(rng_col)
                jobs.append((
                    r,
                    grasp_v2,
                    ep_specs,
                    str(worker_policy_path),
                    dv3_cfg_dict,
                    A_lin,
                    B_lin,
                    int(args.horizon),
                    train_gids,
                    rew_cfg_dict,
                    explore_random,
                    need_raw_traj,
                ))

            if float(args.grasp_stats_decay) < 1.0:
                for _st in grasp_stats.values():
                    _st["ok"] = float(_st["ok"]) * float(args.grasp_stats_decay)
                    _st["strict"] = float(_st["strict"]) * float(args.grasp_stats_decay)

            total_ok = 0
            total_strict = 0
            total_place_fails = 0
            errors = []
            by_port = {p: {"ok": 0, "strict": 0} for p in "ABCD"}
            new_eps: list[dict] = []
            fhx_all, fcmd_all, fdx_all = [], [], []

            for res in pool.imap(_dv3_rollout_worker, jobs):
                if "error" in res:
                    err_entry = {"grasp": res.get("grasp"), "error": res["error"]}
                    errors.append(err_entry)
                    print(f"[WORKER ERROR] R{r_idx:02d} {err_entry['grasp']}: {err_entry['error']}", flush=True)
                    if res.get("traceback"):
                        print(res["traceback"], flush=True)
                    continue
                gid = int(res["gid"])
                port = str(res["port"])
                for ep in res["episodes"]:
                    if not ep["ok"]:
                        total_place_fails += 1
                        continue
                    total_ok += 1
                    by_port[port]["ok"] += 1
                    grasp_stats[gid]["ok"] += 1.0
                    if ep["strict"]:
                        total_strict += 1
                        by_port[port]["strict"] += 1
                        grasp_stats[gid]["strict"] += 1.0
                if res["replay_eps"]:
                    new_eps.extend(res["replay_eps"])
                if res.get("free_hx"):
                    fhx_all.append(np.asarray(res["free_hx"], dtype=np.float32))
                    fcmd_all.append(np.asarray(res["free_cmd"], dtype=np.float32))
                    fdx_all.append(np.asarray(res["free_dx"], dtype=np.float32))

            max_allowed_err = max(2, len(jobs) // 4)
            if total_ok == 0 or not new_eps or len(errors) > max_allowed_err:
                raise RuntimeError(
                    f"Round {r_idx}: worker failure threshold exceeded "
                    f"(ok={total_ok}/{ep_global}, errors={len(errors)}/{len(jobs)}): {errors[:5]}"
                )

            # One-shot zero-offline online anchor fit BEFORE inserting Round-0 episodes into replay
            anchor_just_fitted = False
            if (not anchor_fitted) and fhx_all:
                fhx_o = np.concatenate(fhx_all, axis=0)
                fcmd_o = np.concatenate(fcmd_all, axis=0)
                fdx_o = np.concatenate(fdx_all, axis=0)
                cap_fb = 14_000
                if free_buf is None:
                    free_buf = (fhx_o[-cap_fb:], fcmd_o[-cap_fb:], fdx_o[-cap_fb:])
                else:
                    free_buf = (
                        np.concatenate([free_buf[0], fhx_o], axis=0)[-cap_fb:],
                        np.concatenate([free_buf[1], fcmd_o], axis=0)[-cap_fb:],
                        np.concatenate([free_buf[2], fdx_o], axis=0)[-cap_fb:],
                    )
                if len(free_buf[2]) >= 2_000:
                    A_cand, B_cand = fit_free_space_anchor(free_buf[0], free_buf[1], free_buf[2], pin_mm=None)
                    if (
                        bool(np.all(np.isfinite(A_cand)))
                        and bool(np.all(np.isfinite(B_cand)))
                        and float(np.max(np.abs(A_cand))) <= 25.0
                        and float(np.max(np.abs(B_cand))) <= 25.0
                    ):
                        A_lin, B_lin = A_cand, B_cand
                        anchor_fitted = True
                        anchor_just_fitted = True
                        print(
                            f"[ANCHOR] zero-offline DreamerV3 fitted & frozen at R{r_idx:02d} "
                            f"(n={len(free_buf[2])}, max_A={float(np.max(np.abs(A_lin))):.2f}, "
                            f"max_B={float(np.max(np.abs(B_lin))):.2f})",
                            flush=True,
                        )
                    else:
                        print(
                            f"[WARN ANCHOR] rejected zero-offline DreamerV3 anchor fit at R{r_idx:02d}",
                            flush=True,
                        )

            # Recompute new_eps rewards with newly fitted anchor before inserting into off-policy replay
            if anchor_just_fitted:
                for ep_rec in new_eps:
                    if "x_traj" in ep_rec:
                        ep_rec["rew"][1:] = _compute_step_rewards(
                            ep_rec["x_traj"],
                            ep_rec["xc_traj"],
                            float(ep_rec["L_mm"]),
                            A_lin,
                            B_lin,
                            rew_cfg,
                            use_anchor=True,
                        )
            for ep_rec in new_eps:
                ep_rec.pop("x_traj", None)
                ep_rec.pop("xc_traj", None)
                ep_rec.pop("L_mm", None)

            replay.add_episodes(new_eps)

            # DreamerV3 GPU gradient updates
            t_gpu = time.time()
            n_updates = updates_per_round + (int(args.pretrain_steps) if r_idx == 0 else 0)
            last_stats: dict[str, float] = {}
            for u_idx in range(n_updates):
                obs_b, act_b, rew_b, isf_b, cont_b = replay.sample_batch(
                    int(args.batch_size), int(args.batch_length), rng_trn, device
                )
                is_last = (u_idx == n_updates - 1)
                stats_u = agent.train_step(
                    obs_b,
                    act_b,
                    rew_b,
                    isf_b,
                    cont_b,
                    use_bf16=(not bool(args.no_bf16)),
                    return_stats=is_last,
                )
                if is_last:
                    last_stats = stats_u
                total_grad_steps += 1
            gpu_s = time.time() - t_gpu

            real_st = round(float(total_strict) / float(total_ok), 4)
            deploy_ck = {
                "protocol": "dreamin_v2_cadfree",
                "mode": "dreamerv3",
                "policy_type": "dreamerv3",
                "dv3_cfg": dv3_cfg_dict,
                "seed": int(args.seed),
                "round": int(r_idx),
                "policy": agent.deploy_state_dict(),
                "act_scale": [float(v) for v in ACT_SCALE],
                "rot_lever_mm": float(ROT_LEVER_MM),
                "xg0_axial_mm": float(XG0_AXIAL_MM),
            }
            _atomic_torch_save(deploy_ck, out_dir / f"ckpt_r{r_idx}.pt")

            rec_log = {
                "stage": "round",
                "round": int(r_idx),
                "mode": "dreamerv3",
                "seed": int(args.seed),
                "elapsed_round_s": round(time.time() - t_rd, 1),
                "elapsed_gpu_s": round(gpu_s, 1),
                "elapsed_total_s": round(time.time() - t_all, 1),
                "replay_steps": int(replay.size),
                "replay_eps": int(replay.n_episodes),
                "total_grad_steps": int(total_grad_steps),
                "anchor_fitted": bool(anchor_fitted),
                "real_online": {
                    "attempted": int(ep_global),
                    "ok": int(total_ok),
                    "place_fails": int(total_place_fails),
                    "strict_rate": real_st,
                    "by_port": {
                        p: round(float(v["strict"]) / float(v["ok"]), 4) if v["ok"] > 0 else None
                        for p, v in by_port.items()
                    },
                    "n_errors": len(errors),
                    "errors": errors[:10],
                },
                "dv3_last": last_stats,
            }
            _append_jsonl(rec_log, metrics_path)

            full_state = {
                "protocol": "dreamin_v2_cadfree",
                "mode": "dreamerv3",
                "seed": int(args.seed),
                "horizon": int(args.horizon),
                "completed_round": int(r_idx),
                "total_grad_steps": int(total_grad_steps),
                "agent": {k: v.detach().cpu().clone() for k, v in agent.state_dict().items()},
                "opt_wm": agent.opt_wm.state_dict(),
                "opt_actor": agent.opt_actor.state_dict(),
                "opt_critic": agent.opt_critic.state_dict(),
                "replay": replay.state_dict(),
                "grasp_stats": {str(k): v for k, v in grasp_stats.items()},
                "A_lin": torch.from_numpy(A_lin.copy()),
                "B_lin": torch.from_numpy(B_lin.copy()),
                "free_buf": (
                    {
                        "hx": torch.from_numpy(free_buf[0].copy()),
                        "cmd": torch.from_numpy(free_buf[1].copy()),
                        "dx": torch.from_numpy(free_buf[2].copy()),
                    }
                    if free_buf is not None
                    else None
                ),
            }
            _atomic_torch_save(full_state, state_path)

            print(
                f"[R{r_idx:02d}/{args.rounds - 1:02d}] mode=dreamerv3 s={args.seed} "
                f"real_st={real_st} ok={total_ok}/{ep_global} err={len(errors)} "
                f"wm={last_stats.get('wm_loss')} kl={last_stats.get('kl')} "
                f"rew={last_stats.get('rew_loss')} pi={last_stats.get('pi_loss')} "
                f"v={last_stats.get('v_loss')} ent={last_stats.get('ent')} "
                f"scale={last_stats.get('ret_scale')} (tot={time.time() - t_rd:.1f}s gpu={gpu_s:.1f}s)",
                flush=True,
            )

        completed_ok = True
    finally:
        gpu_summary = gmon.stop()
        if completed_ok:
            pool.close()
            pool.join()
        else:
            pool.terminate()
            pool.join()
        worker_policy_path.unlink(missing_ok=True)
        if completed_ok:
            print(f"DONE dreamerv3 seed={args.seed} in {time.time() - t_all:.1f}s | gpu={gpu_summary}", flush=True)


if __name__ == "__main__":
    main()
