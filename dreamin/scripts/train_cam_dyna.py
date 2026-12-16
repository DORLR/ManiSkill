"""Stage 3: online Dyna co-training of the blind GRU policy inside the world model (DreamIn v2, PiPER port).

Modes (`--mode`):
  - `cat_ar_gru`          : 13-D `CatAR-WM` (E=5, 512x4, 101 symlog bins, + wrench output) + `BlindGRUPolicy(192)`
                            + `AsymGRUValue(priv_dim=25)` online Dyna co-training (main method).
  - `cont_mse_gru`        : matched-architecture 13-D `Cont-MSE` WM (+ wrench output) + the same policy / critic.
  - `cat_ar_frozen_gru`, `cont_mse_frozen_gru`: round-0 offline WM frozen throughout policy training.

Zero leakage as v2: `dev` / `test` grasps are blocked everywhere (WM fitting, imagined starts, Gate-0, online workers);
deployed `ckpt_r{r}.pt` holds only the actor.

PiPER (HANDOFF_dreamin_piper.md 1.2, 1.4, 9.7, 10, 12, 12.1): policy observation per step = [x_g, W_obs] (12 numbers;
x_g = x + eps normalised as v2, W_obs = noisy Bota wrench (Fx, Fy, Fz, Mx, My, Mz, tool frame) at the end of the
previous step divided per channel by the WM bundle's `w_obs_scale` (std of W_obs on the offline pool, DECISIONS 25;
held in the policy's `w_scale` buffer); a sensor input only, no thresholds); critic = the 6-D
x_g + 25-D privileged state (`pack_priv`). WM input 13-D (zero-width `cond`), outputs dx and W_t+1, the noise-free
wrench at the end of the step. No contact rules. Each imagined step mirrors `blindins.piper_episode.PiperEpisode.step`:
0.9 mm limit -> cmd limits -> WM step; the cell's stops on the prediction, |W_hat[:3]| > 14.7 N (force) or
|W_hat[3:]| > 1.91 N m (torque) -> failure, else success if the strict pose holds at the end of the step (both ->
failure). Imagined reading W_obs_t+1 = W_hat_t+1 + b_ep + n_t (per-episode sensor model, `core.sample_wrench_sensor`).
Reward r_t = r_t(v2) - w_f * |W_hat[:3]|_t (no noise); the terminating step pays r_T / (1 - gamma) (force term
included; stop: without the strict +1 term); time-limit truncation at H bootstraps as v2.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import atexit
import json
import math
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = (
    CODE_ROOT.parent
    if (CODE_ROOT.name == "code" and not (CODE_ROOT / "data/split.json").exists() and (CODE_ROOT.parent / "data/split.json").exists())
    else CODE_ROOT
)
REPO_ROOT = CODE_ROOT.parent  # PiPER port: R (holds piper_sim/ and third_party/); this script lives at R/dreamin/scripts
WM_SRC = REPO_ROOT / "third_party/ms_automate-autodl/world_model/src"
for _p in (WM_SRC, REPO_ROOT, CODE_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from blindins.analysis_common import load_locked_split, parse_gid  # noqa: E402
from blindins.cat_wm import (  # noqa: E402
    CatARWorldModelEnsemble,
    TransitionBank,
    build_symlog_bins,
    check_w_scale,
    extract_1step_transitions,
    padded_wm_history,
    fit_free_space_anchor,
    run_gate0_diagnostics,
    workspace_mask_np,
)
from blindins.cont_wm import ContMSEWorldModelEnsemble  # noqa: E402
from blindins.core import (  # noqa: E402
    ACT_SCALE,
    BOX,
    FREE_SPACE_GATE_MM,
    GPUMonitor,
    HIST,
    BOTA_SIGMA_F_RANGE,
    OBS_DIM,
    ROT_LEVER_MM,
    RewardCfg,
    U_CAP,
    U_PHYS,
    V2_STEPS,
    V_PHYS,
    W_DIM,
    XG0_AX_RANGE_MM,
    XG0_LAT_HALF_MM,
    apply_cmd_limits,
    assert_test_split_integrity,
    imagined_w_obs,
    reading_stops,
    ENTRY_DEPTHS,
    insertion_depth,
    tick_reading_stops,
    wm_force_target,
    WM_PEAK,
    imagined_peak_stop,
    WM_F_DIM,
    WM_EXTRA_DIM,
    reward,
    sample_wrench_sensor,
    strict_pose,
    W_SCALE_FLOOR,
    wrench_scales,
)
from blindins.action_limits import F_STOP_N, TRANS_STEP_MAX_MM, limit_action_t  # noqa: E402
from blindins.force_metrics import (  # noqa: E402
    contact_rmse,
    mean_contact_force,
    merge_contact_rmse,
    merge_mean_contact_force,
    merge_stop_agreement,
    merge_wrench_contact_rmse,
    sliding_mm,
    stop_agreement,
    wrench_contact_rmse,
)
from blindins.gru_policy import POLICY_OBS_DIM, AsymGRUValue, BlindGRUPolicy  # noqa: E402
from blindins.piper_grasps import load_split_grasps  # noqa: E402
from blindins.v2_sim import DiskErrorSampler  # noqa: E402
from piper_sim.cell import BOTA_OFFSET_F_N, BOTA_OFFSET_M_NM, BOTA_SIGMA_M_PER_F, TORQUE_STOP_NM  # noqa: E402
from piper_sim.insertion import port_spec  # noqa: E402

MODES = ("cat_ar_gru", "cont_mse_gru", "cat_ar_frozen_gru", "cont_mse_frozen_gru")
TRAIN_PROTOCOL = "dreamin_piper_v1"
# Step limit, cell stops and force cost (HANDOFF 10, 12.1) stored in train_state.pt and checked on resume
# HANDOFF 17-T (Qingxin 2026-12-15 21:35), two default-off one-change variants (CLI --stop-margin / --force-pen):
# A: imagined stop at F_STOP_N - m_r (force) and TORQUE_STOP_NM - mt_r (torque); m_r = mean(|F_true| - |F_hat|) over
#    the sim force-stop steps of the previous round (WM ensemble mean, before the WM update), clipped to [0, 4] N;
#    m_0 = the same on the offline pool's force-stop steps after the offline WM fit; torque likewise with its own margin
#    (clip [0, 4 x TORQUE_STOP_NM / F_STOP_N] N m, the same share of the limit). No stop steps in a round -> keep m.
# B: per-step reward - FPEN_W x max(0, |F_hat| - FPEN_SAFE_N) / (F_STOP_N - FPEN_SAFE_N), on top of -w_f |F_hat|.
STOP_MARGIN_F_MAX_N = 4.0
FPEN_SAFE_N = 10.0
FPEN_W = 1.0
_LIMIT_CONSTS = {"TRANS_STEP_MAX_MM": float(TRANS_STEP_MAX_MM), "F_STOP_N": float(F_STOP_N),
                 "TORQUE_STOP_NM": float(TORQUE_STOP_NM), "w_f": float(RewardCfg().w_f),
                 "stop_pen": float(RewardCfg().stop_pen)}
# Policy observation and sensor model (HANDOFF 12.1) stored in train_state.pt and checked on resume
_OBS_CONSTS = {"policy_obs_dim": int(POLICY_OBS_DIM), "w_dim": int(W_DIM),
               "sigma_f_range": [float(v) for v in BOTA_SIGMA_F_RANGE], "sigma_m_per_f": float(BOTA_SIGMA_M_PER_F),
               "offset_f_n": float(BOTA_OFFSET_F_N), "offset_m_nm": float(BOTA_OFFSET_M_NM),
               "w_obs_law": "W_obs = W + b_ep + n_t (sim W_true, imagination W_hat), n_t ~ N(0, diag(sigma_F^2 I3, "
                            "sigma_M^2 I3)), W_obs_0 = b_ep + n; policy dims 6..11 = W_obs / WM w_obs_scale (std W_obs); "
                            "WM loss on W / w_scale, w_scale = max(std W_true, floor)",
               "w_scale_floor": [round(float(v), 6) for v in W_SCALE_FLOOR],
               "wm_force_target": ("[W_true (6), p = per-step noise-free peak stop force]; imagined force stop max_k "
                                   "(p_hat + n_k) > 14.7 N, torque on 5 readings (HANDOFF 18 = 13)") if WM_PEAK else
                                  "W_true (6), end of step (HANDOFF 14.1); imagined stop: any of 5 readings W_hat + b + n_k",
               "wm_extra_input": "W_obs_t = noisy reading at the start of the step (imagination: own imagined reading)",
               "wm_online_batch": "0.40 offline quad_balance + 0.25 online face_strata + 0.25 newest-round uniform + "
                                  "rest online uniform (HANDOFF 15)"}
# PiPER: v2 pack_priv_32 minus pin(1) and cond(6) (port / grasp identity) = 25
PRIV_DIM = 25  # Stationary infinite-horizon PEB critic (Pardo et al., ICML 2018; no t_frac)
U_CAP_MIN = 1.25
U_CAP_MAX = 2.00
LOG_STD_MIN = math.log(0.04)
LOG_STD_MAX = math.log(0.40)
LOG_STD_INIT = math.log(0.22)

# PiPER port: one PiperInsertion per worker process, built lazily (it caches one articulation per port itself)
_WORKER_STATE = {"ready": False, "env": None}


def _close_worker_env() -> None:
    _WORKER_STATE["env"] = None


def _setup_worker() -> None:
    if _WORKER_STATE["ready"]:
        return
    for _p in (WM_SRC, REPO_ROOT, CODE_ROOT):
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
    torch.set_num_threads(1)
    atexit.register(_close_worker_env)
    _WORKER_STATE["ready"] = True


def _worker_env():
    if _WORKER_STATE["env"] is None:
        from piper_sim.insertion import PiperInsertion

        _WORKER_STATE["env"] = PiperInsertion()
    return _WORKER_STATE["env"]


def _resolve(p_str: str) -> Path:
    p = Path(p_str)
    return p if p.is_absolute() else (ROOT / p)


def _atomic_torch_save(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp{path.suffix}")
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_write_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp{path.suffix}")
    try:
        tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _check_policy_obs_dim(sd: dict, where: str) -> None:
    """Checkpoint guard (HANDOFF 12.1): the GRU policy takes [x_g, W_obs] (input dim 12) and stores a valid per-channel
    w_scale (6,) finite > 0."""
    w_in = sd.get("in_proj.0.weight")
    if w_in is None or int(w_in.shape[1]) != int(POLICY_OBS_DIM) or int(POLICY_OBS_DIM) != 12:
        raise ValueError(f"CKPT GUARD ({where}): policy input dim "
                         f"{None if w_in is None else int(w_in.shape[1])} != 12 ([x_g, W_obs])")
    check_w_scale(sd.get("w_scale"), where=f"CKPT GUARD ({where}) policy")


def _append_jsonl(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj) + "\n")
        fh.flush()


def _prune_metrics_jsonl(path: Path, keep_before_round: int) -> None:
    """Keep only completed records prior to `keep_before_round` when resuming (prevents duplicate rows)."""
    if not path.is_file():
        return
    kept: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line_s = line.strip()
        if not line_s:
            continue
        try:
            rec = json.loads(line_s)
        except json.JSONDecodeError:
            continue
        st = rec.get("stage")
        if st == "wm_r0":
            if keep_before_round > 0:
                kept.append(line_s)
        elif st == "round":
            if int(rec.get("round", 10**9)) < keep_before_round:
                kept.append(line_s)
        else:
            kept.append(line_s)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp{path.suffix}")
    try:
        tmp.write_text(("\n".join(kept) + "\n") if kept else "", encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def make_train_val_mask(traj: np.ndarray, is_test: np.ndarray, val_frac: float = 0.10, seed: int = 20261205) -> np.ndarray:
    """Group-by-trajectory validation mask strictly inside `train` (`~is_test`)."""
    train_trajs = np.unique(traj[~is_test])
    if len(train_trajs) < 10:
        raise ValueError(f"Too few train trajectories ({len(train_trajs)}) for train/val split")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(train_trajs)
    n_val = max(2, int(round(len(train_trajs) * float(val_frac))))
    val_trajs = set(perm[:n_val].tolist())
    val_mask = (~is_test) & np.isin(traj, list(val_trajs))
    if not bool(val_mask.any()) or not bool(((~is_test) & (~val_mask)).any()):
        raise RuntimeError("Degenerate train-internal val_mask")
    return val_mask


def pack_priv(
    x: torch.Tensor,
    eps: torch.Tensor,
    cmd: torch.Tensor,
    pin: torch.Tensor,
    u_cap: torch.Tensor,
    mi: torch.Tensor,
) -> torch.Tensor:
    """Pack exact 25D stationary training-only privileged critic state `s_priv` (never visible to deployed actor).

    PiPER: v2 `pack_priv_32` minus the port / grasp identity (`pin` column and `cond(6)`); `pin` is still used to
    compute fr. Layout: [x(6), eps(6), cmd(6), fr, lat, tilt, u_cap, in_hole, strict_now, mi].
    """
    B = x.shape[0]
    fr = (x[:, 0] + pin).unsqueeze(-1)
    lat = torch.linalg.norm(x[:, 1:3], dim=-1, keepdim=True)
    tilt = (torch.linalg.norm(x[:, 3:], dim=-1) / float(ROT_LEVER_MM)).unsqueeze(-1)
    uc_col = u_cap.unsqueeze(-1) if u_cap.ndim == 1 else u_cap
    in_hole = (fr > 1.0).to(dtype=x.dtype)
    st_now = strict_pose(x, pin).to(dtype=x.dtype).unsqueeze(-1)
    mi_col = mi.unsqueeze(-1)
    out = torch.cat([x, eps, cmd, fr, lat, tilt, uc_col, in_hole, st_now, mi_col], dim=-1)
    if out.shape != (B, PRIV_DIM):
        raise RuntimeError(f"pack_priv produced {tuple(out.shape)}, expected ({B}, {PRIV_DIM})")
    return out


class TrainStandoffSampler:
    """PiPER start-box sampler strictly over the 32 `train` grasps (Handoff 1.2).

    Start pose in the policy frame g: axial `xg0[0] ~ U[-35, -25]` mm, lateral `xg0[1:3] ~ U[-2, 2]` mm each,
    rotation 0; true pose `x0 = xg0 - eps`. Per imagined episode also the lead cap. No WM condition vector
    (zero-width `cond`).
    """

    def __init__(
        self,
        train_list: list[dict],
        pin_by_gid: dict[int, float],
        eps_sampler: DiskErrorSampler,
        device: torch.device,
    ):
        self.device = device
        self.eps_sampler = eps_sampler
        n = len(train_list)
        if n != 32:
            raise ValueError(f"Expected 32 train grasps, got {n}")
        self.port_id = torch.tensor([r["port_id"] for r in train_list], dtype=torch.int64, device=device)
        self.gid = torch.tensor([r["gid"] for r in train_list], dtype=torch.int64, device=device)
        self.pin = torch.tensor([float(pin_by_gid[r["gid"]]) for r in train_list], dtype=torch.float32, device=device)

    @torch.no_grad()
    def sample(
        self,
        B: int,
        randomize_u_cap: bool = True,
        fixed_u_cap: float = U_CAP,
        grasp_probs: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if B < 1:
            raise ValueError(f"B must be >= 1, got {B}")
        if grasp_probs is not None:
            idx = torch.multinomial(grasp_probs.to(self.device), num_samples=B, replacement=True)
        else:
            idx = torch.randint(0, len(self.gid), (B,), device=self.device)
        port_b = self.port_id[idx]
        gid_b = self.gid[idx]
        pin_b = self.pin[idx]

        # PiPER: no WM condition vector (zero-width slot)
        cond_b = torch.zeros((B, WM_EXTRA_DIM), dtype=torch.float32, device=self.device)  # placeholder: the WM extra
        # input is the reading W_obs_t, supplied per step by the caller (imagination / gate0), not by the sampler

        eps = self.eps_sampler.sample_torch(port_b)
        xg0 = torch.zeros((B, 6), dtype=torch.float32, device=self.device)
        ax_lo, ax_hi = float(XG0_AX_RANGE_MM[0]), float(XG0_AX_RANGE_MM[1])
        xg0[:, 0] = ax_lo + (ax_hi - ax_lo) * torch.rand((B,), device=self.device)
        xg0[:, 1:3] = (torch.rand((B, 2), device=self.device) * 2.0 - 1.0) * float(XG0_LAT_HALF_MM)
        x0 = xg0 - eps

        hist_x = x0[:, None, :].expand(B, HIST + 1, 6).contiguous()
        hist_xc = x0[:, None, :].expand(B, HIST + 1, 6).contiguous()
        if randomize_u_cap:
            u_cap = torch.empty((B,), dtype=torch.float32, device=self.device).uniform_(U_CAP_MIN, U_CAP_MAX)
        else:
            u_cap = torch.full((B,), float(fixed_u_cap), dtype=torch.float32, device=self.device)
        return {
            "hist_x": hist_x,
            "hist_xc": hist_xc,
            "eps": eps,
            "pin": pin_b,
            "cond": cond_b,
            "gid": gid_b,
            "port_id": port_b,
            "u_cap": u_cap,
        }


def _compute_gae(
    rew: torch.Tensor,
    val: torch.Tensor,
    last_val: torch.Tensor,
    gamma: float,
    lam: float,
    done: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Finite-horizon truncation GAE with exact terminal bootstrap `last_val` (Pardo et al., ICML 2018).

    PiPER: `done[t] = 1` on the step that terminates an episode (success or force stop): no bootstrap through
    it and the GAE trace is cut there. Steps after `done` are dead (masked out by the caller).
    """
    H, B = rew.shape
    adv = torch.zeros((H, B), dtype=rew.dtype, device=rew.device)
    gae = torch.zeros((B,), dtype=rew.dtype, device=rew.device)
    for t in range(H - 1, -1, -1):
        v_next = last_val if t == H - 1 else val[t + 1]
        nd = 1.0 if done is None else (1.0 - done[t])
        delta = rew[t] + gamma * v_next * nd - val[t]
        gae = delta + gamma * lam * nd * gae
        adv[t] = gae
    ret = adv + val
    return adv, ret


def _masked_mean(v: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    return (v * m).sum() / m.sum().clamp(min=1.0)


@torch.no_grad()
def collect_imagined_rollout(
    wm: nn.Module,
    policy: BlindGRUPolicy,
    critic: AsymGRUValue,
    log_std: torch.Tensor,
    sampler: TrainStandoffSampler,
    B: int,
    H: int,
    rew_cfg: RewardCfg,
    min_p: float,
    device: torch.device,
    explore_random: bool = False,
    log_std_max: float = LOG_STD_MAX,
    stop_margin: tuple[float, float] | None = None,
    force_pen: bool = False,
) -> dict[str, torch.Tensor]:
    """Roll out `B` parallel `H`-step imagined episodes inside `wm` (HANDOFF 9.7, 10, 12.1).

    HANDOFF 17-T (default off = unchanged): `stop_margin` = (m_F N, m_M N m) lowers the imagined stop limits to
    F_STOP_N - m_F and TORQUE_STOP_NM - m_M (variant A); `force_pen` adds -FPEN_W x max(0, |F_hat| - FPEN_SAFE_N) /
    (F_STOP_N - FPEN_SAFE_N) to every step's reward (variant B).

    Each step mirrors `blindins.piper_episode.PiperEpisode.step` (no contact rules): policy observation
    [x_g, W_obs] with x_g = x + eps and W_obs the wrench reading at the end of the previous step (per episode sigma_F ~
    U[0.1, 0.4] N, sigma_M = 0.038 m sigma_F, offset b_ep; W_obs_0 = b_ep + n in free air; W_obs_t+1 = W_hat_t+1 +
    b_ep + n_t); the critic sees x_g and the privileged state. a_exec = 0.9 mm limit of the policy action -> cmd
    limits -> WM step (dx and the noise-free wrench W_hat at the end of the step, same member choice). The cell's
    stops on W_hat: |W_hat[:3]| > 14.7 N (force) or |W_hat[3:]| > 1.91 N m (torque) -> failure (wins over success),
    else success if the strict pose holds at the end of the step. r_t = r_t(v2) - w_f * |W_hat[:3]|_t; the terminating
    step pays r_T / (1 - gamma) (force term included; stop: without the strict +1 term). Finished envs are frozen;
    `alive[t]` marks real steps and `done[t]` the terminating step.
    """
    was_pi_tr = policy.training
    was_v_tr = critic.training
    policy.eval()
    critic.eval()
    try:
        st = sampler.sample(B, randomize_u_cap=True)
        hx = st["hist_x"].clone()
        hxc = st["hist_xc"].clone()
        cmd = hxc[:, -1, :].clone()
        eps = st["eps"]
        pin = st["pin"]
        cond = st["cond"]
        u_cap = st["u_cap"]
        box = torch.tensor(BOX, dtype=torch.float32, device=device)
        act_scale = policy.act_scale.to(device=device)
        std = torch.exp(log_std.clamp(LOG_STD_MIN, log_std_max)).to(device=device)
        term_scale = 1.0 / (1.0 - float(rew_cfg.gamma))

        policy.reset(B)
        h_v: torch.Tensor | None = None

        obs_seq = torch.empty((H, B, POLICY_OBS_DIM), dtype=torch.float32, device=device)
        priv_seq = torch.empty((H, B, PRIV_DIM), dtype=torch.float32, device=device)
        act_u_seq = torch.empty((H, B, 6), dtype=torch.float32, device=device)
        logp_seq = torch.empty((H, B), dtype=torch.float32, device=device)
        rew_seq = torch.empty((H, B), dtype=torch.float32, device=device)
        val_seq = torch.empty((H, B), dtype=torch.float32, device=device)
        alive_seq = torch.empty((H, B), dtype=torch.float32, device=device)
        done_seq = torch.empty((H, B), dtype=torch.float32, device=device)

        mi_prev = torch.zeros((B,), dtype=torch.float32, device=device)
        g_15 = torch.zeros((B,), dtype=torch.bool, device=device)
        alive = torch.ones((B,), dtype=torch.bool, device=device)
        succ_any = torch.zeros((B,), dtype=torch.bool, device=device)
        fail_any = torch.zeros((B,), dtype=torch.bool, device=device)
        fstop_any = torch.zeros((B,), dtype=torch.bool, device=device)   # force stop on the imagined reading (HANDOFF 14.1)
        tstop_any = torch.zeros((B,), dtype=torch.bool, device=device)   # torque stop (|M| of the imagined reading > 1.91 N m, 14.1)
        f_contact_sum = torch.zeros((), dtype=torch.float32, device=device)  # |F| summed over contact steps
        n_contact = torch.zeros((), dtype=torch.float32, device=device)
        w_sigma, w_bias = sample_wrench_sensor(B, device)           # per-episode Bota sensor model (HANDOFF 12.1)
        w_obs = imagined_w_obs(torch.zeros((B, W_DIM), device=device), w_sigma, w_bias)  # W_obs_0: free air

        for t in range(H):
            x_cur = hx[:, -1]
            xg_t = x_cur + eps
            obs_t = torch.cat([xg_t, w_obs], dim=-1)
            pre, _ = policy.step_blind(obs_t)
            s_priv_t = pack_priv(x_cur, eps, cmd, pin, u_cap, mi_prev)
            v_t, h_v = critic.step_value(xg_t, s_priv_t, h_v)

            if explore_random:
                u_act = torch.randn((B, 6), device=device) * 0.65
                u_act[:, 0] = u_act[:, 0] * 0.4 + 0.55
                u_act = u_act.clamp(-1.0, 1.0)
                lp = torch.zeros((B,), dtype=torch.float32, device=device)
            else:
                mu = torch.tanh(pre)
                dist = torch.distributions.Normal(mu, std)
                u_act = mu + std * torch.randn_like(mu)
                lp = dist.log_prob(u_act).sum(dim=-1)

            # PiPER step (same order as PiperEpisode.step; PPO keeps u_act, the step limit is environment dynamics)
            a_exec = limit_action_t(u_act * act_scale)
            prev_cmd = cmd
            cmd_new = apply_cmd_limits(cmd, a_exec, x_cur, eps, box, u_cap=u_cap)
            xn_new, rp, mi, f_hat = wm.step(hx[:, -4:], hxc[:, -3:], cmd_new, w_obs, pin, min_p=min_p,  # WM input W_obs_t
                                            return_mi=True, return_force=True)
            w_hat = f_hat[:, :W_DIM]                                     # end-of-step noise-free wrench
            f_mag = torch.linalg.norm(w_hat[:, :3], dim=-1)             # |F| for the reward (noise-free, HANDOFF 10.2)
            # HANDOFF 14.1 + 5 readings per step (Qingxin 12-15): 5 imagined readings W_hat + b_ep + n_k against the
            # cell limits (any crossing stops, like the cell's 5 ticks); the last one is the policy's next input
            f_lim, m_lim = float(F_STOP_N), float(TORQUE_STOP_NM)
            if stop_margin is not None:   # HANDOFF 17-T A: limits lowered by the WM's measured |F| / |M| shortfall
                f_lim, m_lim = f_lim - float(stop_margin[0]), m_lim - float(stop_margin[1])
            fstop_t, tstop_t, w_read = tick_reading_stops(w_hat, w_sigma, w_bias, f_lim, m_lim)
            if WM_PEAK:   # HANDOFF 18 (= 13): force stop on the predicted per-step peak with per-tick sensor noise
                fstop_t = imagined_peak_stop(f_hat[:, W_DIM], w_sigma, w_bias, f_lim)
            fail_t = fstop_t | tstop_t
            strict_t = strict_pose(xn_new, pin)
            succ_t = strict_t & ~fail_t  # HANDOFF 9.2: both on one step -> failure
            done_t = alive & (succ_t | fail_t)
            r_t = reward(xn_new, rp, pin, rew_cfg) - float(rew_cfg.w_f) * f_mag  # HANDOFF 10.2, |W_hat[:3]|
            if force_pen:   # HANDOFF 17-T B: ramp 0 at 10 N -> -1 at 14.7 N (per step, before the terminal scaling)
                r_t = r_t - float(FPEN_W) * (f_mag - float(FPEN_SAFE_N)).clamp(min=0.0) / (float(F_STOP_N) - float(FPEN_SAFE_N))
            # stop terminal (force or torque): r_T without the strict +1 term (Qingxin 2026-12-15)
            r_t = torch.where(fail_t, r_t - float(rew_cfg.bonus) * strict_t.float(), r_t)
            r_t = torch.where(done_t, r_t * term_scale, r_t)  # absorbing end: r_T / (1 - gamma)
            # HANDOFF 14: cell stop (force or torque) pays an extra -stop_pen / (1 - gamma) (= -100 at gamma 0.99)
            r_t = torch.where(done_t & fail_t, r_t - float(rew_cfg.stop_pen) * term_scale, r_t)
            alive_f = alive.float()

            obs_seq[t] = obs_t
            priv_seq[t] = s_priv_t
            act_u_seq[t] = u_act
            logp_seq[t] = lp
            rew_seq[t] = r_t * alive_f
            val_seq[t] = v_t
            alive_seq[t] = alive_f
            done_seq[t] = done_t.float()
            contact_t = alive & (f_mag >= 1.0)
            f_contact_sum += (f_mag * contact_t.float()).sum()
            n_contact += contact_t.float().sum()
            succ_any |= alive & succ_t
            fail_any |= alive & fail_t
            fstop_any |= alive & fstop_t
            tstop_any |= alive & tstop_t

            # Freeze finished envs: state, command and histories stop changing
            am = alive[:, None]
            xn = torch.where(am, xn_new, x_cur)
            cmd = torch.where(am, cmd_new, prev_cmd)
            mi_prev = torch.where(alive, mi, mi_prev)
            w_obs = torch.where(am, w_read, w_obs)  # reading at the end of this step (the one the stop tested)

            fr = xn[:, 0] + pin
            lat = torch.linalg.norm(xn[:, 1:3], dim=-1)
            g_15 |= alive & (fr > 1.0) & (lat >= 1.5)

            hx = torch.where(am[:, :, None], torch.cat([hx[:, 1:], xn[:, None]], dim=1), hx)
            hxc = torch.where(am[:, :, None], torch.cat([hxc[:, 1:], cmd[:, None]], dim=1), hxc)
            alive = alive & ~done_t

        # Exact stationary terminal bootstrap value at t = H (time-limit truncation only)
        x_end = hx[:, -1]
        s_priv_end = pack_priv(x_end, eps, cmd, pin, u_cap, mi_prev)
        last_val, _ = critic.step_value(x_end + eps, s_priv_end, h_v)
        last_val = last_val * alive.float()

        n_alive = alive_seq.sum().clamp(min=1.0)
        return {
            "obs": obs_seq,
            "priv": priv_seq,
            "act_u": act_u_seq,
            "logp": logp_seq,
            "rew": rew_seq,
            "val": val_seq,
            "last_val": last_val,
            "alive": alive_seq,
            "done": done_seq,
            "strict_rate": succ_any.float().mean(),  # PiPER: "strict" = success
            "fail_force_rate": fail_any.float().mean(),       # any cell stop (force or torque)
            "force_stop_rate": fstop_any.float().mean(),
            "torque_stop_rate": tstop_any.float().mean(),
            "timeout_rate": alive.float().mean(),
            "contact_step_rate": n_contact / n_alive,
            "f_contact_mean": f_contact_sum / n_contact.clamp(min=1.0),  # mean |F| per contact step (|F| >= 1 N)
            "ep_len": alive_seq.sum(dim=0).mean(),
            "clean_strict_15": (succ_any & ~g_15).float().mean(),
            "ghost_15": g_15.float().mean(),
            "mean_ret": rew_seq.sum(dim=0).mean(),
        }
    finally:
        policy.reset(1)
        if was_pi_tr:
            policy.train()
        if was_v_tr:
            critic.train()


def _wrench_stops(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The cell's stops on a noise-free wrench (B, 6) (HANDOFF 10.1, 12.1): (force stop |W[:3]| > 14.7 N, torque stop
    |W[3:]| > 1.91 N m, |W[:3]|)."""
    f_mag = torch.linalg.norm(w[:, :3], dim=-1)
    return f_mag > float(F_STOP_N), torch.linalg.norm(w[:, 3:], dim=-1) > float(TORQUE_STOP_NM), f_mag


def ppo_update(
    policy: BlindGRUPolicy,
    critic: AsymGRUValue,
    log_std: nn.Parameter,
    opt_pi: torch.optim.Optimizer,
    opt_v: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
    rew_cfg: RewardCfg,
    ppo_epochs: int = 4,
    minibatches: int = 4,
    clip_eps: float = 0.2,
    ent_coef: float = 0.005,
    pre_reg_coef: float = 1e-3,
    target_kl: float = 0.03,
    update_actor: bool = True,
    v_epochs: int | None = None,
    log_std_max: float = LOG_STD_MAX,
) -> dict[str, float]:
    """Exact Recurrent PPO update with finite-horizon bootstrapped GAE and unclipped Huber value loss.

    Critic epochs are decoupled from actor `target_kl` early stopping so KL spikes never starve value learning.
    When `update_actor=False`, executes actor-frozen critic warmup (Ren et al., ICLR 2025; Zhou et al., ICLR 2025).
    """
    obs = batch["obs"]      # (H, B, 12) [x_g, W_obs]; the critic uses x_g = obs[..., :6]
    priv = batch["priv"]    # (H, B, PRIV_DIM)
    act_u = batch["act_u"]  # (H, B, 6)
    logp_old = batch["logp"]
    rew = batch["rew"]
    val_old = batch["val"]
    last_val = batch["last_val"]
    # PiPER early termination: alive (H, B) masks real steps, done (H, B) marks the terminating step
    alive = batch["alive"]
    done = batch["done"]
    _, B, _ = obs.shape
    if B < 2:
        raise ValueError(f"ppo_update requires batch size B >= 2, got B={B}")
    n_chunks = max(1, min(int(minibatches), B // 2))
    n_pi_epochs = int(ppo_epochs) if update_actor else 0
    n_v_epochs = int(ppo_epochs) if v_epochs is None else int(v_epochs)
    total_epochs = max(n_pi_epochs, n_v_epochs)
    if total_epochs < 1:
        raise ValueError(f"ppo_update requires >= 1 epoch, got pi={n_pi_epochs}, v={n_v_epochs}")

    with torch.no_grad():
        # During actor-frozen critic warmup, use MC + PEB terminal bootstrap (lam=1.0) so V=0
        # does not contract targets to (1-gamma)/(1-gamma*lam) = 16.8% of true stationary V*.
        lam_eff = 1.0 if not update_actor else rew_cfg.lam
        adv, ret = _compute_gae(rew, val_old, last_val, rew_cfg.gamma, lam_eff, done=done)
        m_all = alive > 0.5
        adv_mu = adv[m_all].mean()
        adv_sd = adv[m_all].std().clamp(min=1e-6) if int(m_all.sum().item()) > 1 else torch.ones((), device=adv.device)
        adv = torch.where(m_all, (adv - adv_mu) / adv_sd, torch.zeros_like(adv))
        # critic explained variance on alive steps (HANDOFF 8.1-2): 1 - Var(ret - V) / Var(ret)
        _r, _v = ret[m_all], val_old[m_all]
        v_ev = float((1.0 - (_r - _v).var() / _r.var().clamp(min=1e-8)).item()) if _r.numel() > 1 else float("nan")

    policy.train()
    critic.train()
    kl_vals, pi_losses, v_losses, ent_vals, clip_fracs = [], [], [], [], []
    stopped_early = False

    for ep_idx in range(total_epochs):
        perm = torch.randperm(B, device=obs.device)
        do_actor = bool(update_actor) and (not stopped_early) and (ep_idx < n_pi_epochs)
        do_critic = ep_idx < n_v_epochs
        ep_kls = []
        for idx in torch.tensor_split(perm, n_chunks):
            ob_m = obs[:, idx]
            pr_m = priv[:, idx]
            ret_m = ret[:, idx]
            al_m = alive[:, idx]

            if do_actor:
                au_m = act_u[:, idx]
                lpo_m = logp_old[:, idx]
                adv_m = adv[:, idx]

                pre = policy.forward_seq(ob_m)
                mu = torch.tanh(pre)
                std = torch.exp(log_std.clamp(LOG_STD_MIN, log_std_max))
                dist = torch.distributions.Normal(mu, std)
                logp = dist.log_prob(au_m).sum(dim=-1)
                ent = _masked_mean(dist.entropy().sum(dim=-1), al_m)

                log_ratio = (logp - lpo_m).clamp(-20.0, 20.0)
                ratio = torch.exp(log_ratio)
                approx_kl = _masked_mean((ratio - 1.0) - log_ratio, al_m)
                surr1 = ratio * adv_m
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_m
                pi_loss = (
                    -_masked_mean(torch.minimum(surr1, surr2), al_m)
                    - ent_coef * ent
                    + pre_reg_coef * _masked_mean((pre ** 2).mean(dim=-1), al_m)
                )

                opt_pi.zero_grad(set_to_none=True)
                pi_loss.backward()
                nn.utils.clip_grad_norm_(list(policy.parameters()) + [log_std], 1.0)
                opt_pi.step()
                with torch.no_grad():
                    log_std.clamp_(LOG_STD_MIN, log_std_max)

                kl_f = float(approx_kl.detach().item())
                ep_kls.append(kl_f)
                kl_vals.append(kl_f)
                pi_losses.append(float(pi_loss.detach().item()))
                ent_vals.append(float(ent.detach().item()))
                clip_fracs.append(float(_masked_mean(((ratio - 1.0).abs() > clip_eps).float(), al_m).item()))

            if do_critic:
                # Unclipped Huber loss on O(100) returns (Engstrom et al., ICLR 2020; Andrychowicz et al., ICLR 2021)
                v_pred = critic.forward_seq(ob_m[..., :OBS_DIM], pr_m)
                v_loss = 0.5 * _masked_mean(F.smooth_l1_loss(v_pred, ret_m, beta=5.0, reduction="none"), al_m)

                opt_v.zero_grad(set_to_none=True)
                v_loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                opt_v.step()
                v_losses.append(float(v_loss.detach().item()))

        if do_actor and ep_kls and (float(np.mean(ep_kls)) > float(target_kl)):
            stopped_early = True

    if not v_losses and not kl_vals:
        raise RuntimeError("ppo_update executed 0 gradient steps")

    return {
        "pi_loss": round(float(np.mean(pi_losses)), 4) if pi_losses else 0.0,
        "v_loss": round(float(np.mean(v_losses)), 4) if v_losses else 0.0,
        "kl": round(float(np.mean(kl_vals)), 5) if kl_vals else 0.0,
        "ent": round(float(np.mean(ent_vals)), 3) if ent_vals else 0.0,
        "clip_frac": round(float(np.mean(clip_fracs)), 4) if clip_fracs else 0.0,
        "std_mean": round(float(torch.exp(log_std.clamp(LOG_STD_MIN, log_std_max)).mean().item()), 4),
        "kl_stop": bool(stopped_early),
        "actor_updated": bool(update_actor and bool(kl_vals)),
        "v_ev": round(v_ev, 4),
    }


def _real_rollout_worker(job: tuple) -> dict:
    """Run PiPER sim episodes strictly on ONE `train` grasp (one `PiperInsertion` per worker process).

    Every episode draws its own spec (`sample_episode_spec`: start box, grasp jitter, cell parameters) from the
    episode seed; `PiperEpisode.step` applies the 0.9 mm limit, the cmd limits and IK (no contact rules). Policy
    observation [x + eps, ep.w_obs] (HANDOFF 12.1). The episode ends on success (strict true pose at the end of a
    step), a cell stop (force or torque) or H. Returns WM transitions (wrench target = noise-free W at the end of the
    step, rec `w_true_next`) and, per episode, the trajectory needed for the main-process telemetry (HANDOFF 10.5).
    """
    grasp_rec, ep_specs, policy_sd_cpu, hidden_dim, log_std_np, steps, allowed_train_gids, min_fr_mm, log_std_max = job
    _setup_worker()
    from blindins.piper_episode import PiperEpisode
    from piper_sim.insertion import sample_episode_spec

    gid_meta = parse_gid(str(grasp_rec["port"]), str(grasp_rec["grasp"]))
    if gid_meta != int(grasp_rec["gid"]) or gid_meta not in allowed_train_gids:
        raise ValueError(f"LEAKAGE VIOLATION in online worker: gid={gid_meta} ({grasp_rec['grasp']}) not in train split!")

    torch.set_num_threads(1)
    pi = BlindGRUPolicy(obs_dim=POLICY_OBS_DIM, hidden_dim=int(hidden_dim))
    pi.load_state_dict(policy_sd_cpu, strict=True)
    pi.eval()
    act_scale_np = pi.act_scale.detach().cpu().numpy().astype(np.float64)
    std_np = np.exp(np.clip(np.asarray(log_std_np, dtype=np.float64), LOG_STD_MIN, float(log_std_max)))

    out = {
        "gid": gid_meta,
        "port": grasp_rec["port"],
        "grasp": grasp_rec["grasp"],
        "episodes": [],
        "hx": [],
        "hxc": [],
        "cmd": [],
        "pin": [],
        "dx": [],
        "f": [],
        "free_hx": [],
        "cond": [],
        "free_cmd": [],
        "free_dx": [],
    }
    try:
        env = _worker_env()

        for ep_spec in ep_specs:
            ep_seed = int(ep_spec["seed"]) & 0xFFFFFFFF
            rng = np.random.default_rng(ep_seed)
            eps = np.asarray(ep_spec["eps"], dtype=np.float64)
            stochastic = bool(ep_spec["stochastic"])

            spec = sample_episode_spec(rng, str(grasp_rec["port"]), grasp_rec["hole_yz_m"], eps, float(ep_spec["u_cap"]))
            try:
                ep = PiperEpisode(env, spec)
            except RuntimeError as exc:  # IK failure at the seated or start pose (v2: placement failure)
                out["episodes"].append({"ok": False, "stage": f"reset: {exc}", "strict": False, "stochastic": stochastic})
                continue
            L_mm = float(ep.pin_mm)  # true pin: face_rel / workspace only

            x_traj = np.zeros((steps + 1, 6), dtype=np.float32)
            xc_traj = np.zeros((steps, 6), dtype=np.float32)
            w_true_next = np.zeros((steps, W_DIM), dtype=np.float32)
            w_obs_now = np.zeros((steps, W_DIM), dtype=np.float32)   # reading at the start of each step (WM input)
            f_peak_next = np.zeros((steps,), dtype=np.float32)   # HANDOFF 13 per-step noise-free peak
            x_traj[0] = ep.x.astype(np.float32)

            pi.reset(1)
            f_max = 0.0
            depth_left_min = float("inf")   # TRUE depth left (sim truth), HANDOFF 16 entry-share log
            lat_true, f_ax_true = [], []    # HANDOFF 17-W time-out log: true lateral offset (mm), true F_ax (N) per step
            stop_ax = stop_lat = stop_torque = False
            n_steps = 0
            for t in range(steps):
                # HANDOFF 12.1: observation = [x_g, W_obs] (W_obs = reading at the end of the previous step / reset)
                obs = np.concatenate([ep.x + eps, ep.w_obs]).astype(np.float32)
                with torch.no_grad():
                    pre_t, _ = pi.step_blind(torch.from_numpy(obs[None, :]))
                    mu_np = np.tanh(pre_t.numpy()[0].astype(np.float64))
                u_act = mu_np + std_np * rng.standard_normal(6) if stochastic else mu_np

                rec = ep.step(u_act * act_scale_np)  # 0.9 mm limit -> cmd limits -> IK -> 5 ticks
                n_steps = t + 1
                x_traj[t + 1] = np.asarray(rec["x_next"], dtype=np.float32)
                xc_traj[t] = np.asarray(rec["cmd_exec"], dtype=np.float32)
                w_true_next[t] = np.asarray(rec["w_true_next"], dtype=np.float32)
                w_obs_now[t] = np.asarray(rec["w_obs"], dtype=np.float32)
                f_peak_next[t] = float(rec["f_peak_next"])
                f_max = max(f_max, abs(float(rec["fmax_ax"])), abs(float(rec["fmax_lat"])))
                depth_left_min = min(depth_left_min, float(rec["depth_left_mm"]))
                lat_true.append(float(rec["lateral_mm"]))
                f_ax_true.append(float(rec["f_true_ax_next"]))
                if ep.fail_force:  # any cell stop on this step: split into axial / lateral force and torque
                    stop_ax = bool(rec["fail_force_only"]) and abs(float(rec["fmax_ax"])) > float(F_STOP_N)
                    stop_lat = bool(rec["fail_force_only"]) and abs(float(rec["fmax_lat"])) > float(F_STOP_N)
                    stop_torque = bool(rec["fail_torque"])
                if ep.done:
                    break

            T_ep = int(n_steps)
            outcome = "success" if ep.success else ("fail_force" if ep.fail_force else "timeout")
            out["episodes"].append({
                "ok": True,
                "strict": bool(ep.success),  # PiPER: round "strict" statistics = success
                "outcome": outcome,
                "stop_ax": bool(stop_ax),
                "stop_lat": bool(stop_lat),
                "stop_force": bool(stop_ax or stop_lat),
                "stop_torque": bool(stop_torque),
                "steps": T_ep,
                "f_max": round(float(f_max), 3),
                # HANDOFF 17-W (DIAG_timeouts columns): final / smallest true lateral offset, true F_ax over the
                # last 100 steps (mean, max)
                "end_tel": {"lat_end_mm": lat_true[-1] if lat_true else None,
                            "lat_min_mm": min(lat_true) if lat_true else None,
                            "f_ax_mean_last100": float(np.mean(f_ax_true[-100:])) if f_ax_true else None,
                            "f_ax_max_last100": float(np.max(f_ax_true[-100:])) if f_ax_true else None},
                "ik_fails": int(ep.ik_fails),
                "strict_true_vs_enc": dict(ep.strict_true_vs_enc),
                "stochastic": bool(stochastic),
                # HANDOFF 10.5 / 12.1 telemetry (main process, current WM): true trajectory, wrench, stop step
                "tel": {
                    "x": x_traj[: T_ep + 1].copy(),
                    "xc": xc_traj[:T_ep].copy(),
                    "w_true_next": w_true_next[:T_ep].copy(),
                    "f_peak_next": f_peak_next[:T_ep].copy(),
                    "w_obs": w_obs_now[:T_ep].copy(),
                    "bota_sigma": float(spec.params.bota_sigma),                      # this episode's sensor model
                    "bota_sigma_m": (None if getattr(spec.params, "bota_sigma_m", None) is None
                                     else [float(v) for v in spec.params.bota_sigma_m]),   # HANDOFF 17-P
                    "bota_offset": np.asarray(spec.params.bota_offset, np.float32).copy(),  # (HANDOFF 13 stop agreement)
                    "fail_force": bool(ep.fail_force),  # any cell stop; if True, the stop is on the last step T_ep - 1
                    "stop_force": bool(stop_ax or stop_lat),  # cell FORCE stop (HANDOFF 15 residual log)
                    "stop_torque": bool(stop_torque),          # cell TORQUE stop (HANDOFF 17-T margin)
                    "pin": L_mm,
                    "outcome": outcome,                                   # HANDOFF 16-L per-bin outcome log
                    "eps_lat": float(np.linalg.norm(eps[1:3])),           # goal-estimate lateral error (mm)
                    "depth_left_min": float(depth_left_min),               # TRUE minimum depth left (mm)
                },
            })

            if T_ep >= 4:
                ws = workspace_mask_np(x_traj[: T_ep + 1], np.full((T_ep + 1,), L_mm, dtype=np.float32), min_fr_mm=float(min_fr_mm))
                for t0 in range(3, T_ep):
                    if bool(ws[t0 - 3 : t0 + 2].all()):
                        out["hx"].append(x_traj[t0 - 3 : t0 + 1])
                        out["hxc"].append(xc_traj[t0 - 3 : t0])
                        out["cmd"].append(xc_traj[t0])
                        out["pin"].append(L_mm)
                        out["dx"].append(x_traj[t0 + 1] - x_traj[t0])
                        out["f"].append(np.r_[w_true_next[t0], f_peak_next[t0]].astype(np.float32) if WM_PEAK
                                        else w_true_next[t0])                          # W (14.1) [+ p, HANDOFF 18]
                        out["cond"].append(w_obs_now[t0])                                              # WM input W_obs_t
            # Also record contact-free steps to validate & refit the linear free-space anchor (r_pred) online
            if T_ep >= 2:
                for t0 in range(1, T_ep):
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


def collect_online_real_round(
    pool: mp.pool.Pool,
    train_list: list[dict],
    eps_sampler: DiskErrorSampler,
    policy: BlindGRUPolicy,
    hidden_dim: int,
    log_std: torch.Tensor,
    grasp_stats: dict[int, dict[str, float]],
    round_idx: int,
    eps_per_round: int,
    steps: int,
    seed: int,
    min_fr_mm: float = -40.0,
    log_std_max: float = LOG_STD_MAX,
    grasp_stats_decay: float = 1.0,
) -> dict:
    """Collect PiPER sim episodes strictly on `train` 32 grasps honoring exact `eps_per_round` budget."""
    rng = np.random.default_rng((int(seed) * 10007 + int(round_idx) * 7919 + 13) & 0xFFFFFFFF)
    train_gids = frozenset(r["gid"] for r in train_list)

    n_grasps = len(train_list)
    base_per = (2 * int(eps_per_round)) // (3 * n_grasps)
    counts = {r["gid"]: base_per for r in train_list}
    rem = int(eps_per_round) - base_per * n_grasps
    if rem > 0:
        weights = np.zeros(n_grasps, dtype=np.float64)
        for i, r in enumerate(train_list):
            st = grasp_stats[r["gid"]]
            fail_rate = 1.0 - (float(st["strict"]) / float(st["ok"])) if st["ok"] > 0 else 0.5
            weights[i] = fail_rate + 0.15
        weights /= weights.sum()
        replace_flag = not (base_per == 0 and rem <= n_grasps)
        extra_idx = rng.choice(n_grasps, size=rem, replace=replace_flag, p=weights)
        for idx_i in extra_idx:
            counts[train_list[int(idx_i)]["gid"]] += 1

    policy_sd_cpu = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
    log_std_np = log_std.detach().cpu().numpy().astype(np.float64)

    jobs = []
    ep_global = 0
    for r in train_list:
        gid = r["gid"]
        pid = r["port_id"]
        n_ep = counts[gid]
        if n_ep <= 0:
            continue
        ep_specs = []
        for k in range(n_ep):
            eps = eps_sampler.sample_np(pid, rng, quad_id=(round_idx * 4 + ep_global) % 4)
            u_cap_ep = float(rng.uniform(U_CAP_MIN, U_CAP_MAX))
            ep_specs.append({
                "seed": int(rng.integers(0, 1 << 30)),
                "eps": eps.tolist(),
                "u_cap": u_cap_ep,
                "stochastic": ((round_idx + ep_global) % 2) == 1,
            })
            ep_global += 1
        # PiPER: the grasp jitter is drawn per episode inside the worker (sample_episode_spec from the episode seed)
        jobs.append((r, ep_specs, policy_sd_cpu, hidden_dim, log_std_np, steps, train_gids, float(min_fr_mm),
                     float(log_std_max)))

    hx_all, hxc_all, cmd_all, pin_all, dx_all, f_all, cond_all = [], [], [], [], [], [], []
    fhx_all, fcmd_all, fdx_all = [], [], []
    tel_eps: list[dict] = []
    by_port = {p: {"ok": 0, "strict": 0, "det_ok": 0, "det_strict": 0} for p in "ABCD"}
    errors = []
    total_attempted = ep_global
    total_place_fails = 0
    total_ok = 0
    total_strict = 0
    total_det_ok = 0
    total_det_strict = 0
    outcomes = {"success": 0, "fail_force": 0, "timeout": 0}
    n_stop_ax = n_stop_lat = n_stop_force = n_stop_torque = 0
    tot_steps = tot_ik_fails = 0
    strict_tve = {"n_true_only": 0, "n_enc_only": 0, "n_both": 0}
    f_max_list: list[float] = []
    f_max_succ: list[float] = []   # HANDOFF 17-T log: the episode's largest sim force (N), successes only
    to_tel: list[dict] = []        # HANDOFF 17-W log: end telemetry of the time-out episodes

    if float(grasp_stats_decay) < 1.0:
        for _st in grasp_stats.values():
            _st["ok"] = float(_st["ok"]) * float(grasp_stats_decay)
            _st["strict"] = float(_st["strict"]) * float(grasp_stats_decay)

    for res in pool.imap_unordered(_real_rollout_worker, jobs):
        if "error" in res:
            errors.append({"grasp": res.get("grasp"), "error": res["error"]})
            continue
        gid = int(res["gid"])
        port = str(res["port"])
        for ep in res["episodes"]:
            if not ep["ok"]:
                total_place_fails += 1
                continue
            total_ok += 1
            outcomes[ep["outcome"]] += 1
            n_stop_ax += int(ep["stop_ax"])
            n_stop_lat += int(ep["stop_lat"])
            n_stop_force += int(ep["stop_force"])
            n_stop_torque += int(ep["stop_torque"])
            tot_steps += int(ep["steps"])
            tot_ik_fails += int(ep["ik_fails"])
            for k in strict_tve:
                strict_tve[k] += int(ep["strict_true_vs_enc"][k])
            f_max_list.append(float(ep["f_max"]))
            if ep["outcome"] == "success":
                f_max_succ.append(float(ep["f_max"]))
            elif ep["outcome"] == "timeout" and ep.get("end_tel") and ep["end_tel"]["lat_end_mm"] is not None:
                to_tel.append(ep["end_tel"])
            tel_eps.append(ep["tel"])
            by_port[port]["ok"] += 1
            grasp_stats[gid]["ok"] += 1
            if ep["strict"]:
                total_strict += 1
                by_port[port]["strict"] += 1
                grasp_stats[gid]["strict"] += 1
            if not ep["stochastic"]:
                total_det_ok += 1
                by_port[port]["det_ok"] += 1
                if ep["strict"]:
                    total_det_strict += 1
                    by_port[port]["det_strict"] += 1
        if res["hx"]:
            hx_all.append(np.asarray(res["hx"], dtype=np.float32))
            hxc_all.append(np.asarray(res["hxc"], dtype=np.float32))
            cmd_all.append(np.asarray(res["cmd"], dtype=np.float32))
            pin_all.append(np.asarray(res["pin"], dtype=np.float32))
            dx_all.append(np.asarray(res["dx"], dtype=np.float32))
            f_all.append(np.asarray(res["f"], dtype=np.float32).reshape(-1, WM_F_DIM))
            cond_all.append(np.asarray(res["cond"], dtype=np.float32).reshape(-1, WM_EXTRA_DIM))
        if res.get("free_hx"):
            fhx_all.append(np.asarray(res["free_hx"], dtype=np.float32))
            fcmd_all.append(np.asarray(res["free_cmd"], dtype=np.float32))
            fdx_all.append(np.asarray(res["free_dx"], dtype=np.float32))

    if errors or total_place_fails > 0:
        print(
            f"[WARN R{round_idx:02d} online] attempted={total_attempted} ok={total_ok} "
            f"place_fails={total_place_fails} worker_errors={len(errors)} sample={errors[:3]}",
            flush=True,
        )
    if total_ok == 0:
        raise RuntimeError(
            f"Online real collection produced 0 completed episodes! "
            f"attempted={total_attempted}, place_fails={total_place_fails}, errors={errors[:5]}"
        )

    trans = None
    if hx_all:
        pin_cat = np.concatenate(pin_all, axis=0)
        trans = (
            np.concatenate(hx_all, axis=0),
            np.concatenate(hxc_all, axis=0),
            np.concatenate(cmd_all, axis=0),
            np.concatenate(cond_all, axis=0),  # WM extra input W_obs_t (Qingxin 12-15)
            pin_cat,
            np.concatenate(dx_all, axis=0),
            np.concatenate(f_all, axis=0),
        )
    free_trans = None
    if fhx_all:
        free_trans = (
            np.concatenate(fhx_all, axis=0),
            np.concatenate(fcmd_all, axis=0),
            np.concatenate(fdx_all, axis=0),
        )

    def _rate(n: int, d: int) -> float:
        return round(float(n) / float(max(1, d)), 4)

    return {
        "trans": trans,
        "free_trans": free_trans,
        "tel_eps": tel_eps,
        "attempted": total_attempted,
        "place_fails": total_place_fails,
        "ok": total_ok,
        "strict": total_strict,
        "strict_rate": _rate(total_strict, total_ok),
        "det_ok": total_det_ok,
        "det_strict_rate": _rate(total_det_strict, total_det_ok) if total_det_ok > 0 else None,
        "by_port": {p: _rate(v["strict"], v["ok"]) if v["ok"] > 0 else None for p, v in by_port.items()},
        "errors": errors,
        # PiPER episode outcomes ("strict" above = success)
        "success_rate": _rate(outcomes["success"], total_ok),
        "fail_force_rate": _rate(outcomes["fail_force"], total_ok),  # any cell stop (force or torque)
        "force_stop_rate": _rate(n_stop_force, total_ok),
        "force_stop_ax_rate": _rate(n_stop_ax, total_ok),
        "force_stop_lat_rate": _rate(n_stop_lat, total_ok),
        "torque_stop_rate": _rate(n_stop_torque, total_ok),
        "timeout_rate": _rate(outcomes["timeout"], total_ok),
        "mean_steps": round(float(tot_steps) / float(total_ok), 2),
        "ik_fails": int(tot_ik_fails),
        # steps where strict on the true pose != strict on the encoder x_next (success stays on the true pose)
        "strict_true_vs_enc": strict_tve,
        "f_max_n": {
            "p50": round(float(np.percentile(f_max_list, 50)), 3),
            "p90": round(float(np.percentile(f_max_list, 90)), 3),
            "max": round(float(np.max(f_max_list)), 3),
        },
        # HANDOFF 17-T: largest force of the episode in the successes (quantiles, share below 10 N)
        "f_max_success_n": ({
            "n": len(f_max_succ),
            **{f"p{q}": round(float(np.percentile(f_max_succ, q)), 3) for q in (25, 50, 75, 90)},
            "max": round(float(np.max(f_max_succ)), 3),
            "share_lt_10n": round(float(np.mean(np.asarray(f_max_succ) < 10.0)), 4),
        } if f_max_succ else {"n": 0}),
        # HANDOFF 17-W: time-out episodes (DIAG_timeouts columns): median [p10, p90] of the final true lateral offset,
        # median smallest lateral offset, median of the mean / max true F_ax over the last 100 steps
        "timeout_tel": ({
            "n": len(to_tel),
            "lat_end_mm": [round(float(np.percentile([e["lat_end_mm"] for e in to_tel], q)), 3) for q in (50, 10, 90)],
            "lat_min_mm_p50": round(float(np.median([e["lat_min_mm"] for e in to_tel])), 3),
            "f_ax_mean_last100_p50": round(float(np.median([e["f_ax_mean_last100"] for e in to_tel])), 3),
            "f_ax_max_last100_p50": round(float(np.median([e["f_ax_max_last100"] for e in to_tel])), 3),
        } if to_tel else {"n": 0}),
    }


def _clip_margins(f_mean, m_mean, prev: tuple[float, float]) -> tuple[float, float]:
    """HANDOFF 17-T A: margins from the stop-step residual means (None = no stop step -> keep the previous margin)."""
    m_cap = STOP_MARGIN_F_MAX_N * float(TORQUE_STOP_NM) / float(F_STOP_N)
    mf = prev[0] if f_mean is None else float(np.clip(float(f_mean), 0.0, STOP_MARGIN_F_MAX_N))
    mm = prev[1] if m_mean is None else float(np.clip(float(m_mean), 0.0, m_cap))
    return mf, mm


@torch.no_grad()
def pool_stop_residuals(wm: nn.Module, z: dict, rows_ok: np.ndarray, device: torch.device) -> dict:
    """HANDOFF 17-T A, m_0: |F_true| - |F_hat| (ensemble mean) on the offline pool's cell FORCE-stop steps (per-step
    fmax_ax or fmax_lat > F_STOP_N) and |M_true| - |M_hat| on its TORQUE-stop steps (fail_torque), restricted to
    `rows_ok` (train grasps). Each stop step sees its trajectory's history built as in force_telemetry
    (padded_wm_history over the trajectory's rows in t order)."""
    traj = np.asarray(z["traj"])
    t_arr = np.asarray(z["t"], np.int64)
    # stop step = the LAST step of a trajectory whose per-step sim peak crosses the limit (the cell ends the episode
    # there; same test as the collector's stop_axial / stop_lateral / stop_torque)
    last = np.ones(len(traj), bool)
    order = np.lexsort((t_arr, traj))
    last[order[:-1]] = traj[order[:-1]] != traj[order[1:]]
    fstop = last & (np.maximum(np.abs(z["fmax_ax"]), np.abs(z["fmax_lat"])) > float(F_STOP_N)) & rows_ok
    tstop = last & np.asarray(z["fail_torque"], bool) & rows_ok
    out = {}
    for name, sel in (("force", fstop), ("torque", tstop)):
        hx_l, hxc_l, cmd_l, cd_l, pn_l, wt_l = [], [], [], [], [], []
        for i in np.flatnonzero(sel):
            rows = np.flatnonzero(traj == traj[i])
            rows = rows[np.argsort(t_arr[rows])]
            rows = rows[t_arr[rows] <= t_arr[i]]
            hx_e, hxc_e = padded_wm_history(z["x"][rows], z["xc"][rows])
            hx_l.append(hx_e[-1:]); hxc_l.append(hxc_e[-1:]); cmd_l.append(z["xc"][rows[-1:]])
            cd_l.append(z["w_obs"][rows[-1:]]); pn_l.append(z["pin_mm"][rows[-1:]]); wt_l.append(z["w_true_next"][rows[-1:]])
        if not hx_l:
            out[name] = {"n": 0, "mean": None}
            continue
        tt = lambda a: torch.as_tensor(np.concatenate(a).astype(np.float32), device=device)
        was_tr = wm.training
        wm.eval()
        try:
            w_mean = wm.predict_force(tt(hx_l), tt(hxc_l), tt(cmd_l), tt(cd_l), tt(pn_l)).float().cpu().numpy()
        finally:
            if was_tr:
                wm.train()
        wt = np.concatenate(wt_l).astype(np.float64)
        sl = slice(0, 3) if name == "force" else slice(3, W_DIM)
        r = np.linalg.norm(wt[:, sl], axis=-1) - np.linalg.norm(w_mean[:, sl].astype(np.float64), axis=-1)
        out[name] = {"n": int(r.size), "mean": round(float(r.mean()), 4), "median": round(float(np.median(r)), 4)}
    return out


@torch.no_grad()
def force_telemetry(
    wm: nn.Module,
    tel_eps: list[dict],
    min_p: float,
    device: torch.device,
    chunk: int = 8192,
) -> dict:
    """HANDOFF 10.5 / 12.1 on the policy's own sim episodes with the WM used in this round's imagination. One-step WM
    wrench W_hat given the TRUE state history (same call and member choice as imagination: `wm.step(...,
    return_force=True)`) vs the sim's noise-free `w_true_next`: per-channel RMSE / bias on contact steps (true
    |F| >= 1 N) and |F| RMSE; stop agreement: predicted cell stop (|W_hat[:3]| > 14.7 N or |W_hat[3:]| > 1.91 N m, as
    imagination) vs the episode's stop step (`fail_force`: any cell stop, force or torque), exact and +-2 steps.
    Sim-only reports: mean |F| per contact step and lateral sliding while |F| >= 1 N (`blindins.force_metrics`). The
    WM history at step t is built exactly as in imagination: x[t-3..t], cmd[t-3..t-1], padded with the start pose
    (cmd_0 = x_0)."""
    eps_l = [e for e in tel_eps if len(e["xc"]) > 0]
    if not eps_l:
        return {}
    hx_l, hxc_l, cmd_l, pin_l = [], [], [], []
    for e in eps_l:
        x, xc = np.asarray(e["x"], np.float32), np.asarray(e["xc"], np.float32)
        hx_e, hxc_e = padded_wm_history(x, xc)
        hx_l.append(hx_e)
        hxc_l.append(hxc_e)
        cmd_l.append(xc)
        pin_l.append(np.full((len(xc),), float(e["pin"]), np.float32))
    hx = torch.as_tensor(np.concatenate(hx_l), device=device)
    hxc = torch.as_tensor(np.concatenate(hxc_l), device=device)
    cmd = torch.as_tensor(np.concatenate(cmd_l), device=device)
    pin = torch.as_tensor(np.concatenate(pin_l), device=device)
    N = hx.shape[0]
    cond = torch.as_tensor(np.concatenate([np.asarray(e["w_obs"], np.float32).reshape(-1, WM_EXTRA_DIM) for e in eps_l]),
                           device=device)   # WM extra input W_obs_t (the sim reading at the start of each step)
    was_tr = wm.training
    wm.eval()
    try:
        w_pred_t = torch.cat([
            wm.step(hx[i:i + chunk], hxc[i:i + chunk], cmd[i:i + chunk], cond[i:i + chunk], pin[i:i + chunk],
                    min_p=min_p, return_force=True)[-1]
            for i in range(0, N, chunk)
        ]).float()
        # HANDOFF 15 log: ensemble-MEAN wrench (no member sampling) for the |F| residual
        w_mean_t = torch.cat([
            wm.predict_force(hx[i:i + chunk], hxc[i:i + chunk], cmd[i:i + chunk], cond[i:i + chunk], pin[i:i + chunk])
            for i in range(0, N, chunk)
        ]).float()
    finally:
        if was_tr:
            wm.train()
    # each episode's own sensor model (sigma_F, offset) for the predicted stops below
    sig_l, off_l = [], []
    for e in eps_l:
        T = len(e["xc"])
        sf = float(e["bota_sigma"])
        sm = e.get("bota_sigma_m")
        sm = [sf * BOTA_SIGMA_M_PER_F] * 3 if sm is None else list(sm)   # HANDOFF 17-P: torque noise on its own
        sig_l.append(np.tile(np.r_[[sf] * 3, sm].astype(np.float32), (T, 1)))
        off_l.append(np.tile(np.asarray(e["bota_offset"], np.float32).reshape(1, W_DIM), (T, 1)))
    sig_t = torch.as_tensor(np.concatenate(sig_l), device=device)
    off_t = torch.as_tensor(np.concatenate(off_l), device=device)
    # HANDOFF 14.1: predicted stop = the imagined reading W_hat + offset + noise (this episode's sensor model) over the
    # cell limits; diagnostic: the same test on the noise-free W_hat
    fstop_p, tstop_p, _ = tick_reading_stops(w_pred_t[:, :W_DIM], sig_t, off_t, float(F_STOP_N), float(TORQUE_STOP_NM))
    if WM_PEAK:   # HANDOFF 18 (= 13): predicted force stop = max_k (p_hat + n_k) > 14.7 N, this episode's sensor model
        fstop_p = imagined_peak_stop(w_pred_t[:, W_DIM], sig_t, off_t, float(F_STOP_N))
    fstop_nf, tstop_nf = reading_stops(w_pred_t[:, :W_DIM], float(F_STOP_N), float(TORQUE_STOP_NM))
    if WM_PEAK:   # noise-free diagnostic mirrors the active force stop: p_hat > 14.7 N (DECISIONS 34)
        fstop_nf = w_pred_t[:, W_DIM] > float(F_STOP_N)
    stop_pred = (fstop_p | tstop_p).cpu().numpy()
    stop_pred_nf = (fstop_nf | tstop_nf).cpu().numpy()
    w_pred = w_pred_t[:, :W_DIM].cpu().numpy().astype(np.float64)
    w_rm_l, f_rm_l, stop_l, mcf_l, slide_l, o = [], [], [], [], [], 0
    stop_nf_l = []
    for e in eps_l:
        T = len(e["xc"])
        wp = w_pred[o:o + T]
        sp = stop_pred[o:o + T]
        sp_nf = stop_pred_nf[o:o + T]
        o += T
        wt = np.asarray(e["w_true_next"], np.float64).reshape(T, W_DIM)
        ft = np.linalg.norm(wt[:, :3], axis=-1)
        stop_true = np.zeros((T,), bool)
        stop_true[-1] = bool(e["fail_force"])
        w_rm_l.append(wrench_contact_rmse(wt, wp))
        f_rm_l.append(contact_rmse(ft, np.linalg.norm(wp[:, :3], axis=-1)))
        stop_l.append(stop_agreement(stop_true, stop_pred=sp, tol=2))
        stop_nf_l.append(stop_agreement(stop_true, stop_pred=sp_nf, tol=2))
        mcf_l.append(mean_contact_force(ft))
        slide_l.append(sliding_mm(np.asarray(e["x"], np.float64)[1:], ft))  # |F|_t+1 is the force at x[t+1]
    # HANDOFF 15: |F_true| - |F_hat| (member mean) on this round's episodes, before the WM update; contact = true
    # |F| >= 1 N; stop = the step of a cell FORCE stop (last step of the episode)
    f_mean_hat = torch.linalg.norm(w_mean_t[:, :3], dim=-1).cpu().numpy().astype(np.float64)
    m_mean_hat = torch.linalg.norm(w_mean_t[:, 3:W_DIM], dim=-1).cpu().numpy().astype(np.float64)
    res_ct, res_st, res_mst, o2 = [], [], [], 0
    for e in eps_l:
        T = len(e["xc"])
        wt_e = np.asarray(e["w_true_next"], np.float64).reshape(T, W_DIM)
        ft = np.linalg.norm(wt_e[:, :3], axis=-1)
        r = ft - f_mean_hat[o2:o2 + T]
        rm = np.linalg.norm(wt_e[:, 3:], axis=-1) - m_mean_hat[o2:o2 + T]
        o2 += T
        res_ct.append(r[ft >= 1.0])
        if bool(e.get("stop_force", False)):
            res_st.append(r[-1:])
        if bool(e.get("stop_torque", False)):   # HANDOFF 17-T: |M_true| - |M_hat| on the cell TORQUE-stop step
            res_mst.append(rm[-1:])

    def _rs(parts):
        v = np.concatenate(parts) if parts else np.zeros((0,))
        return {"n": int(v.size), "mean": round(float(v.mean()), 4) if v.size else None,
                "median": round(float(np.median(v)), 4) if v.size else None}
    resid_absf = {"contact": _rs(res_ct), "stop": _rs(res_st)}
    resid_absm = {"stop": _rs(res_mst)}
    resid_p = None
    if WM_PEAK:   # HANDOFF 18: p_true - p_hat (member mean) on contact steps (true p >= 1 N) and force-stop steps
        p_mean_hat = w_mean_t[:, W_DIM].cpu().numpy().astype(np.float64)
        pc, ps, o3 = [], [], 0
        for e in eps_l:
            T = len(e["xc"])
            pt = np.asarray(e["f_peak_next"], np.float64).reshape(T)
            r = pt - p_mean_hat[o3:o3 + T]
            o3 += T
            pc.append(r[pt >= 1.0])
            if bool(e.get("stop_force", False)):
                ps.append(r[-1:])
        resid_p = {"contact": _rs(pc), "stop": _rs(ps)}
    wrm = merge_wrench_contact_rmse(w_rm_l)
    frm = merge_contact_rmse(f_rm_l)
    mcf = merge_mean_contact_force(mcf_l)
    n_ct = int(mcf["n"])
    return {
        "n_steps": int(N),
        "wm_w_rmse_contact": wrm["rmse"],    # per channel (Fx, Fy, Fz N; Mx, My, Mz N m), contact steps
        "wm_w_bias_contact": wrm["bias"],
        "wm_f_rmse_contact_n": frm["rmse"],  # |F| = |W[:3]|
        "wm_absf_resid_mean_member": resid_absf,  # HANDOFF 15: |F_true| - |F_hat_mean|, contact / force-stop steps
        "wm_p_resid_mean_member": resid_p,        # HANDOFF 18: p_true - p_hat_mean (None without the peak output)
        "wm_absm_resid_mean_member": resid_absm,  # HANDOFF 17-T: |M_true| - |M_hat_mean| on torque-stop steps
        "n_contact_steps": n_ct,
        "wm_stop": merge_stop_agreement(stop_l),              # HANDOFF 14.1 stop: imagined reading over the cell limits
        "wm_stop_noisefree": merge_stop_agreement(stop_nf_l),  # diagnostic: the same test on the noise-free W_hat
        "wm_pred_stop_steps": int(stop_pred.sum()),
        "wm_pred_force_stop_steps": int(fstop_p.sum().item()),
        "wm_pred_torque_stop_steps": int(tstop_p.sum().item()),
        "sim_f_contact_mean_n": mcf["mean"],
        "sim_sliding_mm_per_ep": round(float(np.mean(slide_l)), 4),
        "sim_sliding_mm_per_contact_step": round(float(np.sum(slide_l)) / n_ct, 4) if n_ct else None,
    }


def train_wm_steps(
    wm: nn.Module,
    base_bank: TransitionBank,
    online_bank: TransitionBank | None,
    n_steps: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    noise_pos: float,
    noise_rot: float,
    z_loss_coef: float,
    is_cat: bool,
    newest_round: int | None = None,
) -> dict[str, float]:
    """Train `CatARWorldModelEnsemble` or `ContMSEWorldModelEnsemble` with independent per-member minibatches.

    Online rounds (HANDOFF 15), per member: 0.40 B offline (quad_balance) + 0.25 B online face_strata + 0.25 B
    uniform over the NEWEST round's online rows (`newest_round` = the round_id just pushed) + rest online uniform."""
    if int(batch_size) < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if int(n_steps) == 0:
        wm.eval()
        return {"train_loss_tail": 0.0}

    wm.train()
    opt = torch.optim.AdamW(wm.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(n_steps)), eta_min=float(lr) * 0.1)
    has_online = online_bank is not None and online_bank.size >= 64
    newest_idx = None
    if has_online:
        if newest_round is None:
            raise ValueError("train_wm_steps: online rounds need newest_round (HANDOFF 15)")
        newest_idx = online_bank.round_indices(int(newest_round))
        if newest_idx.numel() == 0:
            raise ValueError(f"train_wm_steps: no online rows with round_id {newest_round} (HANDOFF 15)")
    bs = int(batch_size)
    losses, f_losses = [], []

    for _step in range(int(n_steps)):
        member_batches = []
        for _m in range(wm.n_members):
            if not has_online:
                member_batches.append(base_bank.sample(bs, mode="quad_balance"))
            else:
                b_base = int(0.40 * bs)
                b_face = int(0.25 * bs)
                b_new = int(0.25 * bs)
                b_uni = bs - b_base - b_face - b_new
                slices = []
                if b_base > 0:
                    slices.append(base_bank.sample(b_base, mode="quad_balance"))
                if b_face > 0:
                    slices.append(online_bank.sample(b_face, mode="face_strata"))
                if b_new > 0:
                    slices.append(online_bank.sample(b_new, mode="newest_round", newest_idx=newest_idx))
                if b_uni > 0:
                    slices.append(online_bank.sample(b_uni, mode="uniform"))
                member_batches.append(tuple(torch.cat(cols, dim=0) for cols in zip(*slices)))

        loss, info = wm.loss_member_batches(
            member_batches,
            noise_pos=noise_pos,
            noise_rot=noise_rot,
            z_loss_coef=z_loss_coef if is_cat else 0.0,
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(wm.parameters(), 2.0)
        opt.step()
        sched.step()
        losses.append(float(info["ce"]))
        f_losses.append(float(info["f_mse"]))

    wm.eval()
    tail = losses[-min(200, len(losses)) :]
    f_tail = f_losses[-min(200, len(f_losses)) :]
    out = {"train_loss_tail": round(float(np.mean(tail)), 4), "train_f_mse_tail": round(float(np.mean(f_tail)), 5)}
    if newest_idx is not None:
        out["newest_round"] = int(newest_round)
        out["newest_rows"] = int(newest_idx.numel())
        out["online_rows"] = int(online_bank.size)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Clean Online Dyna Co-Training & Controlled Ablation Suite")
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--states", default=str(REPO_ROOT / "data/piper_train_states.npz"))
    ap.add_argument("--split", default="data_meta/split.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--horizon", type=int, default=V2_STEPS)
    ap.add_argument("--wm-steps-r0", type=int, default=6000)
    ap.add_argument("--wm-steps-online", type=int, default=1500)
    ap.add_argument("--wm-batch", type=int, default=512)
    ap.add_argument("--wm-lr-r0", type=float, default=5e-4)
    ap.add_argument("--wm-lr-online", type=float, default=2e-4)
    ap.add_argument("--wm-width", type=int, default=512)
    ap.add_argument("--wm-depth", type=int, default=4)
    ap.add_argument("--wm-members", type=int, default=5)
    ap.add_argument("--wm-bins", type=int, default=101)
    ap.add_argument("--min-p", type=float, default=0.15)
    ap.add_argument("--reward", choices=("v2", "insert_pose"), default="v2",
                    help="HANDOFF 16-R: insert_pose = -w_e e_in - w_d |d| instead of -w_p |x[:3]|")
    ap.add_argument("--entry-depth", choices=ENTRY_DEPTHS, default="tips_1mm",
                    help="HANDOFF 16-R depth left at the insertion pose: tips_1mm = L - 1 mm (provisional), half = L / 2")
    ap.add_argument("--init-wm", default="", help="Optional WM bundle .pt (e.g. wm_r0.pt or converged wm_r18.pt for frozen-WM transfer)")
    ap.add_argument(
        "--init-log-std",
        type=float,
        default=None,
        help="Optional initial Gaussian policy log_std (default log(0.22))",
    )
    ap.add_argument(
        "--critic-warmup-rounds",
        type=int,
        default=0,
        help="Actor-frozen critic warmup rounds (0 = off; >0 = freeze actor for that many full rounds)",
    )
    ap.add_argument("--ppo-batch", type=int, default=1024)
    ap.add_argument("--ppo-iters", type=int, default=48)   # HANDOFF 15: 12 -> 48 for every run
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--ppo-minibatches", type=int, default=4)
    ap.add_argument("--target-kl", type=float, default=0.03)
    ap.add_argument("--max-std", type=float, default=0.40)
    ap.add_argument("--grasp-stats-decay", type=float, default=1.0)
    ap.add_argument("--pi-lr", type=float, default=3e-4)
    ap.add_argument("--v-lr", type=float, default=5e-4)
    ap.add_argument("--gru-hidden", type=int, default=192)
    ap.add_argument("--online-eps-per-round", type=int, default=96)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--stop-margin", action="store_true",
                    help="HANDOFF 17-T A: imagined stop limits lowered by the WM's measured |F| / |M| shortfall")
    ap.add_argument("--stop-margin-fixed", type=float, nargs=2, default=None, metavar=("M_F", "M_M"),
                    help="HANDOFF 17-Y: with --stop-margin and a frozen WM, keep the margins fixed at these values "
                         "(the run's final margin) instead of m_0 from the pool")
    ap.add_argument("--force-pen", action="store_true",
                    help="HANDOFF 17-T B: per-step reward ramp -max(0, |F_hat| - 10 N) / 4.7 N")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("train_cam_dyna.py requires CUDA GPU")
    if args.stop_margin_fixed is not None and not (args.stop_margin and args.mode.endswith("_frozen_gru")):
        raise ValueError("--stop-margin-fixed needs --stop-margin and a frozen-WM mode (HANDOFF 17-Y)")
    if args.stop_margin and WM_PEAK:   # HANDOFF 17-T A is defined on the end-of-step |F|, not on the peak output
        raise ValueError("--stop-margin is not defined with PIPER_WM_PEAK=1 (the margin is an |F| residual, not a peak one)")
    if args.rounds < 1 or args.horizon < 16 or args.online_eps_per_round < 1:
        raise ValueError("rounds >= 1, horizon >= 16, online_eps_per_round >= 1 required")
    if args.ppo_iters < 1 or args.ppo_batch < 2 or args.ppo_epochs < 1 or args.ppo_minibatches < 1:
        raise ValueError("ppo-iters >= 1, ppo-batch >= 2, ppo-epochs >= 1, ppo-minibatches >= 1 required")
    if args.wm_batch < 1 or args.wm_steps_r0 < 0 or args.wm_steps_online < 0 or args.workers < 1:
        raise ValueError("wm-batch >= 1, wm-steps >= 0, workers >= 1 required")
    if not (math.isfinite(float(args.min_p)) and float(args.min_p) > 0.0):
        raise ValueError(f"--min-p must be finite > 0, got {args.min_p}")
    if int(args.critic_warmup_rounds) < 0:
        raise ValueError(f"--critic-warmup-rounds must be >= 0, got {args.critic_warmup_rounds}")
    if not (math.isfinite(float(args.target_kl)) and float(args.target_kl) > 0.0):
        raise ValueError(f"--target-kl must be finite > 0, got {args.target_kl}")
    if not (math.isfinite(float(args.max_std)) and 0.10 <= float(args.max_std) <= 1.50):
        raise ValueError(f"--max-std must be in [0.10, 1.50], got {args.max_std}")
    if not (math.isfinite(float(args.grasp_stats_decay)) and 0.0 < float(args.grasp_stats_decay) <= 1.0):
        raise ValueError(f"--grasp-stats-decay must be in (0, 1], got {args.grasp_stats_decay}")
    log_std_max = math.log(float(args.max_std))
    if args.init_log_std is not None and not (
        math.isfinite(float(args.init_log_std)) and LOG_STD_MIN <= float(args.init_log_std) <= log_std_max
    ):
        raise ValueError(
            f"--init-log-std must be in [{LOG_STD_MIN:.4f}, {log_std_max:.4f}] (std in [0.04, {args.max_std:.2f}]), got {args.init_log_std}"
        )

    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(int(args.seed))
    torch.cuda.manual_seed_all(int(args.seed))
    np.random.seed(int(args.seed) & 0xFFFFFFFF)

    if not str(args.states).strip():
        raise ValueError("--states is required")

    out_dir = _resolve(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    split_path = _resolve(args.split)

    split_gids = load_locked_split(split_path)
    train_list = load_split_grasps(split_path)["train"]
    if len(train_list) != 32 or {r["gid"] for r in train_list} != split_gids["train"]:
        raise RuntimeError(f"Expected exact 32 train grasps, got {len(train_list)}")
    # PiPER: no free-space linear law (Handoff 1.4); the neural WM trains on all rows with fr >= -40 mm
    use_free_space_gate = False
    min_fr_mm = -40.0

    eps_sampler = DiskErrorSampler(device=device)
    rew_cfg = RewardCfg(insert_pose=(args.reward == "insert_pose"), entry_depth=str(args.entry_depth))

    states_path = _resolve(args.states)
    with np.load(states_path, allow_pickle=False) as raw_z:
        if "protocol" not in raw_z or str(raw_z["protocol"].item()) != TRAIN_PROTOCOL:
            raise ValueError(
                f"DATA GUARD: {states_path} is not a PiPER DreamIn dataset "
                f"(missing protocol={TRAIN_PROTOCOL!r}; collect via scripts/piper_collect_offline.py)"
            )
        if "rot_lever_mm" not in raw_z or not math.isclose(
            float(raw_z["rot_lever_mm"].item()), float(ROT_LEVER_MM), rel_tol=0.0, abs_tol=1e-4
        ):
            raise ValueError(
                f"ROTATION LEVER GUARD: {states_path} rot_lever_mm != {ROT_LEVER_MM}"
            )
        if "cond" in raw_z:
            raise ValueError(f"{states_path} has a 'cond' array; the PiPER WM has no port/grasp condition")
        for _wk in ("w_true_next", "w_obs_next", "w_obs"):
            if _wk not in raw_z:
                raise ValueError(f"{states_path} has no {_wk!r} (WM wrench target / obs scale, HANDOFF 12.1): "
                                 f"re-collect the pool")
        z = {k: raw_z[k] for k in ("x", "xc", "dx", "traj", "t", "grasp", "port", "pin_mm", "w_true_next",
                                   "w_obs_next", "w_obs")}
        if WM_PEAK:   # HANDOFF 18 (= 13): the per-step noise-free peak label
            if "f_peak_next" not in raw_z:
                raise ValueError(f"{states_path} has no 'f_peak_next' (PIPER_WM_PEAK=1): use the press-16 pool")
            z["f_peak_next"] = raw_z["f_peak_next"]
        if args.stop_margin:   # HANDOFF 17-T A: the pool's stop steps for m_0
            for _k in ("fmax_ax", "fmax_lat", "fail_torque"):
                z[_k] = raw_z[_k]
    z["grasp"] = np.asarray(z["grasp"], dtype=np.int64)
    z["pin_mm"] = np.asarray(z["pin_mm"], dtype=np.float32)
    for _wk in ("w_true_next", "w_obs_next", "w_obs"):
        z[_wk] = np.asarray(z[_wk], dtype=np.float32)
        if z[_wk].shape != (len(z["x"]), W_DIM) or not bool(np.isfinite(z[_wk]).all()):
            raise ValueError(f"{states_path}: {_wk} must be finite ({len(z['x'])}, {W_DIM}), got {z[_wk].shape}")
    if WM_PEAK:   # HANDOFF 18: [W, p] target; the pool's per-step noise-free peak
        z["f_peak_next"] = np.asarray(z["f_peak_next"], dtype=np.float32).reshape(-1)
        if z["f_peak_next"].shape != (len(z["x"]),) or not bool(np.isfinite(z["f_peak_next"]).all()):
            raise ValueError(f"{states_path}: f_peak_next must be finite ({len(z['x'])},), got {z['f_peak_next'].shape}")
    z["wm_f"] = wm_force_target(z["w_true_next"], z.get("f_peak_next") if WM_PEAK else None)   # W [+ p, HANDOFF 18]
    cond = z["w_obs"]  # WM extra input = W_obs_t, the reading at the start of the step (Qingxin 12-15)
    is_test = ~np.isin(z["grasp"], list(split_gids["train"]))
    assert_test_split_integrity(z, is_test, split_gids=split_gids)
    val_mask = make_train_val_mask(z["traj"], is_test, val_frac=0.10, seed=20261208)

    pin_by_gid: dict[int, float] = {}
    for r in train_list:
        m = (~is_test) & (z["grasp"] == r["gid"])
        if not bool(m.any()):
            raise RuntimeError(f"Train grasp {r['grasp']} (gid={r['gid']}) missing from {states_path}")
        pin_by_gid[r["gid"]] = 1000.0 * float(port_spec(r["port"]).pin_length_m)
        dev_pin = float(np.max(np.abs(z["pin_mm"][m] - pin_by_gid[r["gid"]])))
        if dev_pin > 1e-3:
            raise RuntimeError(
                f"Offline pin_mm of grasp {r['grasp']} disagrees with port {r['port']} pin "
                f"{pin_by_gid[r['gid']]:.3f} mm (max |diff| {dev_pin:.4f} mm)"
            )

    # workspace on the pose AND on the next pose x + dx (as v2 and the online worker)
    ws = workspace_mask_np(z["x"], z["pin_mm"], min_fr_mm=min_fr_mm) & workspace_mask_np(
        z["x"] + z["dx"], z["pin_mm"], min_fr_mm=min_fr_mm)
    fit_mask = (~is_test) & (~val_mask) & ws
    val_tr_mask = (~is_test) & val_mask & ws
    hx_f, hxc_f, cmd_f, cd_f, pn_f, dx_f, f_f = extract_1step_transitions(
        z["x"], z["xc"], z["dx"], z["pin_mm"], cond, z["traj"], z["t"], fit_mask, f=z["wm_f"]
    )
    hx_v, hxc_v, cmd_v, cd_v, pn_v, dx_v, f_v = extract_1step_transitions(
        z["x"], z["xc"], z["dx"], z["pin_mm"], cond, z["traj"], z["t"], val_tr_mask, f=z["wm_f"]
    )
    if len(hx_f) < 1000 or len(hx_v) < 100:
        raise RuntimeError(f"Insufficient transitions: fit={len(hx_f)}, val={len(hx_v)}")

    # Fit exact v2 6-DoF free-space anchor on ALL contact-free rows (including fr < -12 far free air!)
    fr_all = z["x"][:, 0] + z["pin_mm"]
    finite_fs = np.all(np.isfinite(z["x"]), axis=-1) & np.all(np.isfinite(z["xc"]), axis=-1) & np.isfinite(z["pin_mm"])
    free_fit_mask = (~is_test) & (~val_mask) & (fr_all < -float(FREE_SPACE_GATE_MM)) & finite_fs
    free_val_mask = (~is_test) & val_mask & (fr_all < -float(FREE_SPACE_GATE_MM)) & finite_fs
    hx_fs, _hxc_fs, cmd_fs, _cd_fs, pn_fs, dx_fs, _f_fs = extract_1step_transitions(
        z["x"], z["xc"], z["dx"], z["pin_mm"], cond, z["traj"], z["t"], free_fit_mask, f=z["wm_f"]
    )
    hx_fsv, _hxc_fsv, cmd_fsv, _cd_fsv, pn_fsv, dx_fsv, _f_fsv = extract_1step_transitions(
        z["x"], z["xc"], z["dx"], z["pin_mm"], cond, z["traj"], z["t"], free_val_mask, f=z["wm_f"]
    )
    A_lin, B_lin = fit_free_space_anchor(hx_fs, cmd_fs, dx_fs, pin_mm=pn_fs)
    _free_fit = ((hx_fs[:, -1, 0] + pn_fs) < -float(FREE_SPACE_GATE_MM)) & ((hx_fs[:, -1, 0] + pn_fs + dx_fs[:, 0]) < -1.0)
    _fl_fit = (
        np.clip(cmd_fs[_free_fit] - hx_fs[_free_fit, -1], -U_PHYS, U_PHYS) @ A_lin.T
        + np.clip(hx_fs[_free_fit, -1] - hx_fs[_free_fit, -2], -V_PHYS, V_PHYS) @ B_lin.T
    )
    _free_val = ((hx_fsv[:, -1, 0] + pn_fsv) < -float(FREE_SPACE_GATE_MM)) & ((hx_fsv[:, -1, 0] + pn_fsv + dx_fsv[:, 0]) < -1.0)
    if bool(_free_val.any()):
        _fl_val = (
            np.clip(cmd_fsv[_free_val] - hx_fsv[_free_val, -1], -U_PHYS, U_PHYS) @ A_lin.T
            + np.clip(hx_fsv[_free_val, -1] - hx_fsv[_free_val, -2], -V_PHYS, V_PHYS) @ B_lin.T
        )
        val_free_rmse = [round(float(v), 4) for v in np.sqrt(((dx_fsv[_free_val] - _fl_val) ** 2).mean(axis=0))]
    else:
        val_free_rmse = None
    anchor_fit_info = {
        "source": "piper_offline_train",
        "n_free_fit_rows": int(_free_fit.sum()),
        "n_free_val_rows": int(_free_val.sum()),
        "fit_free_resid_rmse_mm": [round(float(v), 4) for v in np.sqrt(((dx_fs[_free_fit] - _fl_fit) ** 2).mean(axis=0))],
        "val_free_resid_rmse_mm": val_free_rmse,
        "free_dx_rms_mm": [round(float(v), 4) for v in np.sqrt((dx_fs[_free_fit] ** 2).mean(axis=0))],
        "A_diag": [round(float(v), 4) for v in np.diag(A_lin)],
        "B_diag": [round(float(v), 4) for v in np.diag(B_lin)],
    }
    print(f"[ANCHOR] free-space anchor fit (r_pred only, no gate): {anchor_fit_info}", flush=True)
    # Permanent deterministically-shuffled 6-DoF offline anchor core (never evicted by online straight-push FIFO!)
    _core_cap = 6_000
    _idx_all = np.flatnonzero(_free_fit)
    _rng_core = np.random.default_rng(20261208)
    _perm_core = _rng_core.permutation(_idx_all)[: min(_core_cap, len(_idx_all))]
    free_core_offline: tuple[np.ndarray, np.ndarray, np.ndarray] = (
        hx_fs[_perm_core, -2:].astype(np.float32),
        cmd_fs[_perm_core].astype(np.float32),
        dx_fs[_perm_core].astype(np.float32),
    )
    sampler = TrainStandoffSampler(train_list, pin_by_gid, eps_sampler, device)
    is_cat = args.mode in ("cat_ar_gru", "cat_ar_frozen_gru")
    freeze_wm = args.mode in ("cat_ar_frozen_gru", "cont_mse_frozen_gru")
    expected_wm_type = "cat_ar_resmlp_ens" if is_cat else "cont_mse_resmlp_ens"

    policy = BlindGRUPolicy(obs_dim=POLICY_OBS_DIM, hidden_dim=int(args.gru_hidden)).to(device)
    critic = AsymGRUValue(priv_dim=PRIV_DIM, gru_dim=128, hidden=256).to(device)
    init_ls = (
        float(args.init_log_std)
        if args.init_log_std is not None
        else min(LOG_STD_INIT, log_std_max)
    )
    log_std = nn.Parameter(torch.full((6,), init_ls, dtype=torch.float32, device=device))

    opt_pi = torch.optim.Adam(list(policy.parameters()) + [log_std], lr=float(args.pi_lr), eps=1e-5)
    opt_v = torch.optim.Adam(critic.parameters(), lr=float(args.v_lr), eps=1e-5)

    base_bank = TransitionBank(cap=len(hx_f), cond_dim=WM_EXTRA_DIM, device=device)
    base_bank.push_np(hx_f, hxc_f, cmd_f, cd_f, pn_f, dx_f, f_f, round_id=0, build_quads=True, build_face_strata=False)
    online_bank: TransitionBank | None = None if freeze_wm else TransitionBank(cap=220_000, cond_dim=WM_EXTRA_DIM, device=device)
    val_tensors = tuple(
        torch.as_tensor(a, dtype=torch.float32, device=device) for a in (hx_v, hxc_v, cmd_v, cd_v, pn_v, dx_v)
    )
    val_f = torch.as_tensor(f_v, dtype=torch.float32, device=device)
    wm: CatARWorldModelEnsemble | ContMSEWorldModelEnsemble
    if is_cat:
        # v2 bin floors >= 1.67 * ACT_SCALE so fast contact/approach steps are never boundary-clamped
        bins, symlog_s, symlog_alpha = build_symlog_bins(dx_f, n_bins=int(args.wm_bins), pos_floor=2.0, rot_floor=0.14)
        wm = CatARWorldModelEnsemble(
            bins=bins,
            symlog_s=symlog_s,
            symlog_alpha=symlog_alpha,
            A_lin=A_lin,
            B_lin=B_lin,
            n_members=int(args.wm_members),
            width=int(args.wm_width),
            depth=int(args.wm_depth),
            seed=int(args.seed),
            default_min_p=float(args.min_p),
            use_free_space_gate=use_free_space_gate,
            extra_dim=WM_EXTRA_DIM,
        ).to(device)
    else:
        dx_sd = np.maximum(dx_f.std(axis=0).astype(np.float32), 1e-3)
        wm = ContMSEWorldModelEnsemble(
            dx_sd=dx_sd,
            A_lin=A_lin,
            B_lin=B_lin,
            n_members=int(args.wm_members),
            width=int(args.wm_width),
            depth=int(args.wm_depth),
            seed=int(args.seed),
            default_min_p=float(args.min_p),
            use_free_space_gate=use_free_space_gate,
            extra_dim=WM_EXTRA_DIM,
        ).to(device)
    wm.set_input_stats(
        base_bank.hx[: base_bank.size],
        base_bank.hxc[: base_bank.size],
        base_bank.cmd[: base_bank.size],
        base_bank.cond[: base_bank.size],
        base_bank.pin[: base_bank.size],
    )
    # HANDOFF 12.1 scales (DECISIONS 25), both stored in the WM bundle: WM loss / target scale w_scale = per-channel
    # max(std of W_true on the offline fit rows, sensor-noise floor); policy obs scale w_obs_scale = per-channel std of
    # the noisy reading W_obs (npz w_obs_next) on the offline train-grasp rows.
    wm.set_force_stats(*wrench_scales(f_f, z["w_obs_next"][~is_test]))
    wm.eval()

    def _wm_val() -> dict:
        w_pred_v = wm.predict_force(*val_tensors[:5])
        return {"val_nll": round(float(wm.score_nll(*val_tensors).mean().item()), 4),
                "val_w_rmse": [round(float(v), 4) for v in (w_pred_v - val_f).pow(2).mean(dim=0).sqrt().tolist()]}

    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
        torch.manual_seed(20261205)
        eval_start = sampler.sample(256, randomize_u_cap=False, fixed_u_cap=U_CAP)

    grasp_stats: dict[int, dict[str, float]] = {r["gid"]: {"ok": 0.0, "strict": 0.0} for r in train_list}
    # Rolling online-only contact-free FIFO ring (concatenated with permanent `free_core_offline` on each refit)
    free_buf: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    start_round = 0
    stats_initialized = False
    # HANDOFF 17-T: variant switches (default off) and the stop margins (m_F N, m_M N m) of variant A
    variant_17t = {"stop_margin": bool(args.stop_margin), "force_pen": bool(args.force_pen)}
    stop_m: tuple[float, float] = (0.0, 0.0)
    state_path = out_dir / "train_state.pt"
    metrics_path = out_dir / "metrics.jsonl"

    if args.resume and state_path.is_file():
        # Load on CPU so Adam's CPU `step` tensors remain on CPU and online_bank VRAM is not doubled
        ck = torch.load(state_path, map_location="cpu", weights_only=True)
        if ck.get("protocol") != TRAIN_PROTOCOL:
            raise ValueError(f"Resume protocol mismatch: checkpoint={ck.get('protocol')!r} != {TRAIN_PROTOCOL!r}")
        if ck.get("mode") != args.mode:
            raise ValueError(f"Resume mode mismatch: checkpoint={ck.get('mode')!r} vs args={args.mode!r}")
        if int(ck.get("seed", -1)) != int(args.seed):
            raise ValueError(f"Resume seed mismatch: checkpoint={ck.get('seed')!r} vs args={args.seed!r}")
        if int(ck.get("horizon", -1)) != int(args.horizon):
            raise ValueError(f"Resume horizon mismatch: checkpoint={ck.get('horizon')!r} vs args={args.horizon!r}")
        if not math.isclose(float(ck.get("min_p", -1.0)), float(args.min_p), rel_tol=0.0, abs_tol=1e-6):
            raise ValueError(f"Resume min_p mismatch: checkpoint={ck.get('min_p')!r} vs args={args.min_p!r}")
        if ck.get("limit_consts") != _LIMIT_CONSTS:
            raise ValueError(f"Resume limit_consts mismatch: checkpoint={ck.get('limit_consts')!r} vs {_LIMIT_CONSTS!r}")
        if ck.get("obs_consts") != _OBS_CONSTS:
            raise ValueError(f"Resume obs_consts mismatch: checkpoint={ck.get('obs_consts')!r} vs {_OBS_CONSTS!r}")
        _rc_ck = ck.get("reward_cfg", asdict(RewardCfg()))   # pre-16 states: the old (default) reward
        if _rc_ck != asdict(rew_cfg):
            raise ValueError(f"Resume reward_cfg mismatch: checkpoint={_rc_ck!r} vs {asdict(rew_cfg)!r}")
        _v_ck = ck.get("variant_17t", {"stop_margin": False, "force_pen": False})
        if _v_ck != variant_17t:
            raise ValueError(f"Resume 17-T variant mismatch: checkpoint={_v_ck!r} vs args={variant_17t!r}")
        if args.stop_margin:
            stop_m = (float(ck["stop_margin"][0]), float(ck["stop_margin"][1]))
        _check_policy_obs_dim(ck["policy"], f"resume {state_path}")
        for _sk in ("w_scale", "w_obs_scale"):
            check_w_scale(ck.get("wm_bundle", {}).get("state_dict", {}).get(_sk), where=f"resume {state_path} WM {_sk}",
                              dim=WM_F_DIM if _sk == "w_scale" else W_DIM)
        saved_gids = {int(k) for k in ck.get("grasp_stats", {}).keys()}
        if not saved_gids.issubset(split_gids["train"]):
            raise ValueError(f"LEAKAGE VIOLATION in saved grasp_stats: {sorted(saved_gids - split_gids['train'])}")

        policy.load_state_dict(ck["policy"], strict=True)
        critic.load_state_dict(ck["critic"], strict=True)
        with torch.no_grad():
            log_std.copy_(ck["log_std"].to(device).clamp(LOG_STD_MIN, log_std_max))
        opt_pi.load_state_dict(ck["opt_pi"])
        opt_v.load_state_dict(ck["opt_v"])
        if "wm_bundle" not in ck or ck["wm_bundle"].get("wm_type") != expected_wm_type:
            raise ValueError(f"Resume wm_bundle mismatch: expected {expected_wm_type!r}")
        saved_gate = bool(ck["wm_bundle"].get("cfg", {}).get("use_free_space_gate", True))
        if saved_gate != use_free_space_gate:
            raise ValueError(f"Resume use_free_space_gate mismatch: checkpoint={saved_gate} vs {use_free_space_gate}")
        wm.load_state_dict(ck["wm_bundle"]["state_dict"], strict=True)
        wm.eval()
        A_lin = wm.A_lin.detach().cpu().numpy().astype(np.float32)
        B_lin = wm.B_lin.detach().cpu().numpy().astype(np.float32)
        if "free_buf" in ck and ck["free_buf"] is not None:
            fb = ck["free_buf"]
            free_buf = (
                fb["hx"].detach().cpu().numpy().astype(np.float32),
                fb["cmd"].detach().cpu().numpy().astype(np.float32),
                fb["dx"].detach().cpu().numpy().astype(np.float32),
            )
        if online_bank is not None and "online_bank" in ck:
            online_bank.load_state_dict_cpu(ck["online_bank"], build_quads=False, build_face_strata=True)
        for gid_k, st_v in ck.get("grasp_stats", {}).items():
            grasp_stats[int(gid_k)] = {"ok": float(st_v["ok"]), "strict": float(st_v["strict"])}
        start_round = int(ck["completed_round"]) + 1
        stats_initialized = True
        _prune_metrics_jsonl(metrics_path, keep_before_round=start_round)
        print(f"[RESUME] Resumed {args.mode} (seed={args.seed}) from round {start_round}/{args.rounds}", flush=True)
        if start_round >= int(args.rounds):
            print(f"[RESUME] Already completed all {args.rounds} rounds; exiting cleanly.", flush=True)
            return
    else:
        metrics_path.unlink(missing_ok=True)

    critic_warmup_rounds = int(args.critic_warmup_rounds)

    need_pool = not freeze_wm
    pool = mp.get_context("spawn").Pool(int(args.workers)) if need_pool else None
    gmon = GPUMonitor(interval_s=0.5)
    gmon.start()
    t_all = time.time()
    completed_ok = False

    try:
        # Round-0 World Model initialization / pretraining
        if start_round == 0:
            t_r0 = time.time()
            if args.init_wm:
                init_p = _resolve(args.init_wm)
                bundle = torch.load(init_p, map_location="cpu", weights_only=True)
                if bundle.get("wm_type") != expected_wm_type:
                    raise ValueError(f"--init-wm type {bundle.get('wm_type')!r} != expected {expected_wm_type!r}")
                bundle_gate = bool(bundle.get("cfg", {}).get("use_free_space_gate", True))
                if bundle_gate != use_free_space_gate:
                    raise ValueError(f"--init-wm use_free_space_gate={bundle_gate} != {use_free_space_gate}")
                for _sk in ("w_scale", "w_obs_scale"):
                    check_w_scale(bundle["state_dict"].get(_sk), where=f"--init-wm {init_p} {_sk}",
                              dim=WM_F_DIM if _sk == "w_scale" else W_DIM)
                wm.load_state_dict(bundle["state_dict"], strict=True)
                wm.eval()
                A_lin = wm.A_lin.detach().cpu().numpy().astype(np.float32)
                B_lin = wm.B_lin.detach().cpu().numpy().astype(np.float32)
                anchor_fit_info = {"source": "init_wm", "path": str(init_p)}
                r0_info = {"loaded_from": str(init_p)}
            else:
                r0_info = train_wm_steps(
                    wm,
                    base_bank,
                    None,
                    n_steps=int(args.wm_steps_r0),
                    batch_size=int(args.wm_batch),
                    lr=float(args.wm_lr_r0),
                    weight_decay=1e-4,
                    noise_pos=0.01,
                    noise_rot=0.001,
                    z_loss_coef=1e-4,
                    is_cat=is_cat,
                )
            wm_val_r0 = _wm_val()
            g0_r0 = run_gate0_diagnostics(
                wm,
                z,
                is_test,
                cond,
                val_mask,
                eval_start,
                policies={},
                device=device,
                min_p=float(args.min_p),
                roll_horizon=int(args.horizon),
                split_gids=split_gids,
                rew_cfg=rew_cfg,
            )
            _atomic_torch_save(wm.state_dict_bundle(), out_dir / "wm_r0.pt")
            print(
                f"[R0 WM] mode={args.mode} seed={args.seed} val_nll={wm_val_r0['val_nll']} val_w_rmse={wm_val_r0['val_w_rmse']} "
                f"drop_p50={g0_r0['val_dropin_canary'].get('drop_p_enter_p50')} "
                f"steel={g0_r0['val_dropin_canary'].get('steel_p_enter_mean')} "
                f"scrub_ghost15={g0_r0['face_scrub_2mm'].get('ghost_15_rate')} "
                f"v2fast_r4={g0_r0['v2_fast_standoff']['r_4.0mm'].get('ghost_15_rate')} "
                f"({time.time() - t_r0:.1f}s)",
                flush=True,
            )
            m0_info = None
            if args.stop_margin and args.stop_margin_fixed is not None:   # HANDOFF 17-Y: frozen WM, fixed margin
                stop_m = (float(args.stop_margin_fixed[0]), float(args.stop_margin_fixed[1]))
                m0_info = {"fixed": [round(stop_m[0], 4), round(stop_m[1], 5)]}
                print(f"[17-Y] fixed stop margin {stop_m}", flush=True)
            elif args.stop_margin:   # HANDOFF 17-T A: m_0 on the offline pool's stop steps (train grasps)
                m0_info = pool_stop_residuals(wm, z, ~is_test, device)
                stop_m = _clip_margins(m0_info["force"]["mean"], m0_info["torque"]["mean"], (0.0, 0.0))
                m0_info["margin"] = [round(stop_m[0], 4), round(stop_m[1], 5)]
                print(f"[17-T A] m_0 from the pool: {m0_info}", flush=True)
            _append_jsonl({"stage": "wm_r0", **wm_val_r0, "info": r0_info, "gate0": g0_r0,
                           **({"stop_margin_r0": m0_info} if m0_info is not None else {})}, metrics_path)

        # Initialize normalization stats BEFORE Round 0 rollout collection (guaranteeing ratio==1.0 on Round 0)
        if not stats_initialized:
            exp_batch = collect_imagined_rollout(
                wm,
                policy,
                critic,
                log_std,
                sampler,
                B=min(512, int(args.ppo_batch)),
                H=int(args.horizon),
                rew_cfg=rew_cfg,
                min_p=float(args.min_p),
                device=device,
                explore_random=True,
                log_std_max=log_std_max,
                stop_margin=(stop_m if args.stop_margin else None),
                force_pen=bool(args.force_pen),
            )
            _alive_m = exp_batch["alive"].reshape(-1) > 0.5  # PiPER: stats over real (pre-termination) steps only
            xg_flat = exp_batch["obs"].reshape(-1, POLICY_OBS_DIM)[_alive_m][:, :OBS_DIM]
            priv_flat = exp_batch["priv"].reshape(-1, PRIV_DIM)[_alive_m]
            policy.set_stats(xg_flat, w_scale=wm.w_obs_scale.detach().cpu())  # W_obs / WM bundle w_obs_scale (12.1)
            critic.set_stats(xg_flat, priv_flat)
            stats_initialized = True

        cfg_meta = vars(args).copy()
        cfg_meta["protocol"] = TRAIN_PROTOCOL
        cfg_meta["eps_sampler"] = eps_sampler.describe()
        cfg_meta["act_scale_mm"] = [float(v) for v in ACT_SCALE]
        cfg_meta["box_mm"] = [float(v) for v in BOX]
        cfg_meta["rot_lever_mm"] = float(ROT_LEVER_MM)
        cfg_meta["xg0_box_mm"] = {"axial": [float(v) for v in XG0_AX_RANGE_MM], "lat_half": float(XG0_LAT_HALF_MM)}
        cfg_meta["limit_consts"] = dict(_LIMIT_CONSTS)
        cfg_meta["stop_margin_fixed"] = args.stop_margin_fixed
        cfg_meta["variant_17t"] = {**variant_17t, "stop_margin_f_max_n": STOP_MARGIN_F_MAX_N,
                                   "force_pen_safe_n": FPEN_SAFE_N, "force_pen_w": FPEN_W}
        cfg_meta["reward"] = ("r_t = r_t(v2) - w_f * |W_hat[:3]|_t (WM wrench, no noise); stops |W_hat[:3]| > 14.7 N or "
                              "|W_hat[3:]| > 1.91 N m; r_T / (1 - gamma) on the success / stop step (stop: no strict "
                              "+1); truncation at H bootstraps")
        cfg_meta["obs_dim"] = POLICY_OBS_DIM
        cfg_meta["obs_consts"] = dict(_OBS_CONSTS)
        cfg_meta["critic_obs_dim"] = OBS_DIM
        cfg_meta["wm_w_scale"] = [round(float(v), 6) for v in wm.w_scale.tolist()]
        cfg_meta["wm_w_obs_scale"] = [round(float(v), 6) for v in wm.w_obs_scale.tolist()]
        cfg_meta["policy_w_scale"] = [round(float(v), 6) for v in policy.w_scale.tolist()]
        cfg_meta["use_free_space_gate"] = bool(use_free_space_gate)
        cfg_meta["min_fr_mm"] = float(min_fr_mm)
        cfg_meta["free_space_gate_mm"] = float(FREE_SPACE_GATE_MM)
        cfg_meta["grasp"] = "piper_sim.insertion.sample_episode_spec (nominal PiPER grasp + per-episode jitter)"
        cfg_meta["anchor_fit"] = anchor_fit_info
        if is_cat:
            cfg_meta["symlog_bins_max_abs"] = [round(float(v), 4) for v in wm.bins[:, -1].detach().cpu().numpy()]
        cfg_meta["u_cap_range_mm"] = [U_CAP_MIN, U_CAP_MAX]
        cfg_meta["priv_dim"] = PRIV_DIM
        cfg_meta["init_log_std_eff"] = round(float(init_ls), 6)
        cfg_meta["max_std_eff"] = round(float(args.max_std), 6)
        cfg_meta["target_kl_eff"] = round(float(args.target_kl), 6)
        cfg_meta["grasp_stats_decay_eff"] = round(float(args.grasp_stats_decay), 6)
        cfg_meta["critic_warmup_rounds_eff"] = int(critic_warmup_rounds)
        if start_round == 0 or not (out_dir / "config.json").is_file():
            _atomic_write_json(cfg_meta, out_dir / "config.json")

        for r_idx in range(start_round, int(args.rounds)):
            t_rd = time.time()
            ppo_logs = []
            _stop_m_next = stop_m   # HANDOFF 17-T A: kept when the round has no sim stop step

            n_warmup_iters = int(args.ppo_iters) if (r_idx < critic_warmup_rounds) else 0
            for it_idx in range(int(args.ppo_iters)):
                ib = collect_imagined_rollout(
                    wm,
                    policy,
                    critic,
                    log_std,
                    sampler,
                    B=int(args.ppo_batch),
                    H=int(args.horizon),
                    rew_cfg=rew_cfg,
                    min_p=float(args.min_p),
                    device=device,
                    explore_random=False,
                    log_std_max=log_std_max,
                    stop_margin=(stop_m if args.stop_margin else None),
                    force_pen=bool(args.force_pen),
                )
                is_wu_iter = it_idx < n_warmup_iters
                up_info = ppo_update(
                    policy,
                    critic,
                    log_std,
                    opt_pi,
                    opt_v,
                    ib,
                    rew_cfg,
                    ppo_epochs=int(args.ppo_epochs),
                    minibatches=int(args.ppo_minibatches),
                    target_kl=float(args.target_kl),
                    update_actor=(not is_wu_iter),
                    v_epochs=(max(12, int(args.ppo_epochs) * 3) if is_wu_iter else int(args.ppo_epochs)),
                    log_std_max=log_std_max,
                )
                for k_img in ("strict_rate", "clean_strict_15", "ghost_15", "fail_force_rate", "force_stop_rate",
                              "torque_stop_rate", "timeout_rate", "contact_step_rate", "f_contact_mean", "ep_len",
                              "mean_ret"):
                    up_info[f"img_{k_img}"] = round(float(ib[k_img].item()), 4)
                ppo_logs.append(up_info)
            img_summary = {k: v for k, v in ppo_logs[-1].items() if k.startswith("img_")}

            online_free_rmse = None
            online_dx_clamp_frac = None
            if not freeze_wm:
                real_res = collect_online_real_round(
                    pool,
                    train_list,
                    eps_sampler,
                    policy,
                    int(args.gru_hidden),
                    log_std,
                    grasp_stats,
                    r_idx,
                    int(args.online_eps_per_round),
                    int(args.horizon),
                    int(args.seed),
                    min_fr_mm=min_fr_mm,
                    log_std_max=log_std_max,
                    grasp_stats_decay=float(args.grasp_stats_decay),
                )
                # HANDOFF 10.5 with the WM used in this round's imagination (before it sees these episodes)
                # HANDOFF 16 / 16-R log: share of real episodes that ever reached the entry stage = TRUE depth left
                # (sim truth, not the encoder x: pressing on the face moves the encoders 1-3 mm past it through the
                # hidden compliance) at or below d_in (`rew_cfg.entry_depth`); time-out share = timeout_rate
                _tel = real_res["tel_eps"]
                real_res["entry_stage_share"] = round(float(np.mean([
                    float(e["depth_left_min"]) <= float(insertion_depth(float(e["pin"]), rew_cfg.entry_depth))
                    for e in _tel])), 4) if _tel else None
                real_res["entry_stage_share_encoder"] = round(float(np.mean([
                    bool(np.any(-np.asarray(e["x"], np.float64)[1:, 0]
                                <= float(insertion_depth(float(e["pin"]), rew_cfg.entry_depth))))
                    for e in _tel])), 4) if _tel else None   # what the WM state x shows (reward's d)
                # HANDOFF 16-L: outcome split per goal-estimate lateral error bin |eps_y,z| (0-2, 2-3, 3-4, 4-5 mm)
                _bins = {}
                for _lo, _hi in ((0.0, 2.0), (2.0, 3.0), (3.0, 4.0), (4.0, 5.01)):
                    _es = [e for e in _tel if _lo <= float(e["eps_lat"]) < _hi]
                    _n = len(_es)
                    _bins[f"{_lo:g}-{min(_hi, 5.0):g}"] = {"n": _n, **{
                        o: (round(sum(e["outcome"] == o for e in _es) / _n, 4) if _n else None)
                        for o in ("success", "fail_force", "timeout")}}
                real_res["outcome_by_eps_lat"] = _bins
                real_res["force_tel"] = force_telemetry(wm, real_res.pop("tel_eps"), float(args.min_p), device)
                if args.stop_margin:   # HANDOFF 17-T A: m_{r+1} from this round's sim stop steps (WM before its update)
                    _ft = real_res["force_tel"] or {}
                    _stop_m_next = _clip_margins(
                        ((_ft.get("wm_absf_resid_mean_member") or {}).get("stop") or {}).get("mean"),
                        ((_ft.get("wm_absm_resid_mean_member") or {}).get("stop") or {}).get("mean"), stop_m)
                if real_res["trans"] is not None:
                    hx_o, hxc_o, cmd_o, cd_o, pn_o, dx_o, f_o = real_res["trans"]
                    if is_cat:
                        b_max = wm.bins[:, -1].detach().cpu().numpy()[None, :]
                        online_dx_clamp_frac = [round(float(v), 5) for v in (np.abs(dx_o) > b_max).mean(axis=0)]
                    online_bank.push_np(
                        hx_o,
                        hxc_o,
                        cmd_o,
                        cd_o,
                        pn_o,
                        dx_o,
                        f_o,
                        round_id=r_idx + 1,
                        build_quads=False,
                        build_face_strata=True,
                    )
                # Validate & refit linear free-space anchor on real policy-visited contact-free rows
                if real_res.get("free_trans") is not None:
                    fhx_o, fcmd_o, fdx_o = real_res["free_trans"]
                    fl_o = (
                        np.clip(fcmd_o - fhx_o[:, -1], -U_PHYS, U_PHYS) @ A_lin.T
                        + np.clip(fhx_o[:, -1] - fhx_o[:, -2], -V_PHYS, V_PHYS) @ B_lin.T
                    )
                    online_free_rmse = [round(float(v), 4) for v in np.sqrt(((fdx_o - fl_o) ** 2).mean(axis=0))]
                    cap_fb = 14_000
                    if free_buf is None:
                        free_buf = (fhx_o[-cap_fb:], fcmd_o[-cap_fb:], fdx_o[-cap_fb:])
                    else:
                        free_buf = (
                            np.concatenate([free_buf[0], fhx_o], axis=0)[-cap_fb:],
                            np.concatenate([free_buf[1], fcmd_o], axis=0)[-cap_fb:],
                            np.concatenate([free_buf[2], fdx_o], axis=0)[-cap_fb:],
                        )
                    if bool(args.init_wm):
                        fit_hx, fit_cmd, fit_dx = free_buf
                    else:
                        fit_hx = np.concatenate([free_core_offline[0], free_buf[0]], axis=0)
                        fit_cmd = np.concatenate([free_core_offline[1], free_buf[1]], axis=0)
                        fit_dx = np.concatenate([free_core_offline[2], free_buf[2]], axis=0)
                    if len(fit_dx) >= 200:
                        A_lin, B_lin = fit_free_space_anchor(fit_hx, fit_cmd, fit_dx, pin_mm=None)
                        wm.update_free_space_anchor(A_lin, B_lin)
                # HANDOFF 15: no epistemic slice any more (no JS0 priorities); the newest round gets 0.25 B instead
                wm.shrink_and_perturb(keep_frac=0.98, seed=int(args.seed) * 997 + r_idx + 1)
                wm_up_info = train_wm_steps(
                    wm,
                    base_bank,
                    online_bank,
                    n_steps=int(args.wm_steps_online),
                    batch_size=int(args.wm_batch),
                    lr=float(args.wm_lr_online),
                    weight_decay=1e-4,
                    noise_pos=0.01,
                    noise_rot=0.001,
                    z_loss_coef=1e-4,
                    is_cat=is_cat,
                    newest_round=r_idx + 1,
                )
            else:
                real_res = {
                    "attempted": 0,
                    "place_fails": 0,
                    "ok": 0,
                    "strict_rate": None,
                    "det_strict_rate": None,
                    "by_port": {},
                    "errors": [],
                }
                wm_up_info = {"frozen": True}

            wm_val = _wm_val()
            gate0_pol = run_gate0_diagnostics(
                wm,
                z,
                is_test,
                cond,
                val_mask,
                eval_start,
                policies={"actor": policy},
                device=device,
                min_p=float(args.min_p),
                roll_horizon=int(args.horizon),
                split_gids=split_gids,
                rew_cfg=rew_cfg,
            )
            if not freeze_wm:
                # Save post-round-(r_idx+1) WM without overwriting pure offline `wm_r0.pt`!
                _atomic_torch_save(wm.state_dict_bundle(), out_dir / f"wm_r{r_idx + 1}.pt")

            # Save deployment-only blind policy checkpoint (ZERO critic weights!)
            deploy_ck = {
                "protocol": TRAIN_PROTOCOL,
                "policy": {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()},
                "policy_type": "gru",
                "gru_hidden": int(args.gru_hidden),
                "obs_dim": int(POLICY_OBS_DIM),  # [x_g, W_obs]; W_obs scale = the policy's w_scale buffer (6,)
                "w_scale": [float(v) for v in policy.w_scale.tolist()],
                "mode": args.mode,
                "seed": int(args.seed),
                "min_p": float(args.min_p),
                "horizon": int(args.horizon),
                "round": int(r_idx),
                "train_real_strict": real_res["strict_rate"],
                "train_real_det_strict": real_res["det_strict_rate"],
            }
            _check_policy_obs_dim(deploy_ck["policy"], f"ckpt_r{r_idx}.pt")
            _atomic_torch_save(deploy_ck, out_dir / f"ckpt_r{r_idx}.pt")

            rec_log = {
                "stage": "round",
                "round": int(r_idx),
                "mode": args.mode,
                "seed": int(args.seed),
                "elapsed_round_s": round(time.time() - t_rd, 1),
                "elapsed_total_s": round(time.time() - t_all, 1),
                "ppo_last": ppo_logs[-1],
                "img": img_summary,
                "real_online": {
                    "attempted": real_res["attempted"],
                    "ok": real_res["ok"],
                    "place_fails": real_res["place_fails"],
                    "strict_rate": real_res["strict_rate"],
                    "det_strict_rate": real_res["det_strict_rate"],
                    "by_port": real_res["by_port"],
                    **{k: real_res.get(k) for k in (
                        "success_rate", "fail_force_rate", "force_stop_rate", "force_stop_ax_rate",
                        "force_stop_lat_rate", "torque_stop_rate", "timeout_rate", "mean_steps", "ik_fails",
                        "strict_true_vs_enc", "f_max_n", "force_tel",
                        "entry_stage_share", "entry_stage_share_encoder", "outcome_by_eps_lat",   # HANDOFF 16 / 16-L
                        "f_max_success_n",                                                          # HANDOFF 17-T
                        "timeout_tel",                                                              # HANDOFF 17-W
                    )},
                    "n_errors": len(real_res["errors"]),
                    "errors": real_res["errors"][:10],
                },
                "wm_val": wm_val,
                "wm_up": wm_up_info,
                "online_free_resid_rmse_mm": online_free_rmse,
                "online_dx_clamp_frac": online_dx_clamp_frac,
                "online_bank_size": int(online_bank.size) if online_bank is not None else 0,
                "gate0_actor_noforce": gate0_pol["policies"]["actor"],   # diagnostic: the run's reward (rew_cfg), no force cost or stop
                "gate0_scrub_ghost15": gate0_pol["face_scrub_2mm"]["ghost_15_rate"],
            }
            if args.stop_margin:   # HANDOFF 17-T A: margins used in this round's imagination and for the next one
                rec_log["stop_margin"] = {"used": [round(stop_m[0], 4), round(stop_m[1], 5)],
                                          "next": [round(_stop_m_next[0], 4), round(_stop_m_next[1], 5)]}
                stop_m = _stop_m_next
            # Log metrics BEFORE committing train_state.pt so a crash can never skip a metrics row
            _append_jsonl(rec_log, metrics_path)

            full_state = {
                "protocol": TRAIN_PROTOCOL,
                "mode": args.mode,
                "seed": int(args.seed),
                "min_p": float(args.min_p),
                "horizon": int(args.horizon),
                "limit_consts": dict(_LIMIT_CONSTS),
                "obs_consts": dict(_OBS_CONSTS),
                "reward_cfg": asdict(rew_cfg),
                "variant_17t": dict(variant_17t),
                "stop_margin": [float(stop_m[0]), float(stop_m[1])],
                "completed_round": int(r_idx),
                "policy": deploy_ck["policy"],
                "critic": {k: v.detach().cpu().clone() for k, v in critic.state_dict().items()},
                "log_std": log_std.detach().cpu().clone(),
                "opt_pi": opt_pi.state_dict(),
                "opt_v": opt_v.state_dict(),
                "grasp_stats": {str(k): v for k, v in grasp_stats.items()},
                "A_lin": torch.from_numpy(A_lin.copy()),
                "B_lin": torch.from_numpy(B_lin.copy()),
                "wm_bundle": wm.state_dict_bundle(),
            }
            if online_bank is not None:
                full_state["online_bank"] = online_bank.state_dict_cpu()
            if free_buf is not None:
                full_state["free_buf"] = {
                    "hx": torch.from_numpy(free_buf[0].copy()),
                    "cmd": torch.from_numpy(free_buf[1].copy()),
                    "dx": torch.from_numpy(free_buf[2].copy()),
                }
            _atomic_torch_save(full_state, state_path)

            ftel = real_res.get("force_tel") or {}
            fstop = ftel.get("wm_stop") or {}
            print(
                f"[R{r_idx:02d}/{args.rounds - 1:02d}] mode={args.mode} s={args.seed} "
                f"real_succ={real_res['strict_rate']} det={real_res['det_strict_rate']} "
                f"ok={real_res['ok']}/{real_res['attempted']} err={len(real_res['errors'])} "
                f"success={real_res.get('success_rate')} "
                f"img_succ={img_summary['img_strict_rate']} img_ff={img_summary['img_force_stop_rate']} "
                f"img_tf={img_summary['img_torque_stop_rate']} "
                f"img_F={img_summary['img_f_contact_mean']} img_len={img_summary['img_ep_len']} "
                f"ff={real_res.get('force_stop_rate')} (ax={real_res.get('force_stop_ax_rate')} "
                f"lat={real_res.get('force_stop_lat_rate')}) tf={real_res.get('torque_stop_rate')} "
                f"real_F={ftel.get('sim_f_contact_mean_n')} "
                f"slide={ftel.get('sim_sliding_mm_per_ep')} wmW_rmse={ftel.get('wm_w_rmse_contact')} "
                f"stop_rec/prec={fstop.get('recall_tol')}/{fstop.get('precision_tol')} "
                f"v_ev={ppo_logs[-1]['v_ev']} wm={wm_val} std={ppo_logs[-1]['std_mean']} kl={ppo_logs[-1]['kl']} "
                f"ks={int(ppo_logs[-1]['kl_stop'])} ({time.time() - t_rd:.1f}s)",
                flush=True,
            )
        completed_ok = True
    finally:
        gpu_summary = gmon.stop()
        if pool is not None:
            if completed_ok:
                pool.close()
            else:
                pool.terminate()
            pool.join()

    _atomic_write_json(
        {"mode": args.mode, "seed": int(args.seed), "gpu_util": gpu_summary, "elapsed_s": round(time.time() - t_all, 1)},
        out_dir / "run_summary.json",
    )
    print(f"DONE {args.mode} seed={args.seed} in {time.time() - t_all:.1f}s | gpu={gpu_summary}", flush=True)


if __name__ == "__main__":
    main()
