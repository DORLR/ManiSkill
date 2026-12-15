"""Stage 3: Unified Online Dyna Co-Training & Controlled Ablation Suite (100% Zero-Leakage).

Modes (`--mode`):
  - `cat_ar_gru`        : Pure-Markov 19D `CatAR-WM` (E=5, 512x4, 101 symlog bins) + `BlindGRUPolicy(192)`
                          + `AsymGRUValue(priv_dim=32)` online Dyna co-training (Main Method).
  - `cont_mse_gru`      : Matched-architecture Pure-Markov 19D `Cont-MSE` (E=5, 512x4) + `BlindGRUPolicy(192)`
                          + `AsymGRUValue(priv_dim=32)` online Dyna co-training (Core Mechanism Control).
  - `cat_ar_frozen_gru` : Round-0 offline `CatAR-WM` frozen throughout policy training (No-Online-WM Ablation).
  - `cat_ar_mlp`        : Pure-Markov 19D `CatAR-WM` + memoryless 8-frame `MLPPolicy` + `AsymMLPValue` (No-GRU Ablation).
  - `modelfree_gru`     : Equal-real-step Recurrent PPO directly on real ManiSkill `train` episodes (No-WM Control).

Strict zero-leakage & deployment parity guarantees:
  - Loads `data/split.json` via `load_locked_split`; `dev` (9 grasps) and `test` (12 grasps) are hard-blocked
    everywhere (WM fitting, imagined starts, Gate-0, online CPU workers).
  - DreamIn v2: `DiskErrorSampler` offsets (area-uniform 0-5 mm lateral disk, 4-quadrant balanced), fixed
    repeatable grasp + small jitter, far 0-CAD-matched standoff start `xg_0 = [-35, 0, 0, 0, 0, 0]` mm
    (true tip gap 15-21 mm), rotation lever `ROT_LEVER_MM = 17` everywhere, 240-step horizon.
  - Per-episode randomized `U_CAP ~ Uniform(1.25, 2.00) mm` (exposed only to training-time stationary PEB critic).
  - Stubborn-grasp online collection quota strictly within the 32 `train` grasps, with PhysX standoff snapshotting.
  - Deployed `ckpt_r{r}.pt` stores ONLY blind actor weights + metadata (zero critic weights, `weights_only=True` safe).
"""
from __future__ import annotations

import argparse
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
sys.path.insert(0, str(CODE_ROOT))

from blindins.analysis_common import PORT_TO_ID, load_locked_split, parse_gid  # noqa: E402
from blindins.cat_wm import (  # noqa: E402
    CatARWorldModelEnsemble,
    TransitionBank,
    build_symlog_bins,
    extract_1step_transitions,
    fit_free_space_anchor,
    run_gate0_diagnostics,
    workspace_mask_np,
)
from blindins.cont_wm import ContMSEWorldModelEnsemble  # noqa: E402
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
    MLPPolicy,
    OBS_DIM,
    ROT_LEVER_MM,
    RewardCfg,
    U_CAP,
    U_PHYS,
    V2_STEPS,
    V_PHYS,
    XG0_AXIAL_MM,
    apply_cmd_limits,
    assert_test_split_integrity,
    build_causal_start_obs,
    clone_state_dict,
    reward,
    strict_pose,
)
from blindins.gru_policy import AsymGRUValue, BlindGRUPolicy, GRU_IN_DIM, compute_blind_coverage_seq  # noqa: E402
from blindins.v2_sim import (  # noqa: E402
    DiskErrorSampler,
    grasp_cond,
    is_place_ok,
    place_with_offset_v2,
    sample_fixed_grasp,
    setup_standoff_v2,
)

MODES = (
    "cat_ar_gru",
    "cont_mse_gru",
    "cat_ar_frozen_gru",
    "cont_mse_frozen_gru",
    "cat_ar_mlp",
    "cat_ar_frozen_mlp",
    "cont_mse_frozen_mlp",
    "modelfree_gru",
)
PRIV_DIM = 32  # Stationary infinite-horizon PEB critic (Pardo et al., ICML 2018; no t_frac)
U_CAP_MIN = 1.25
U_CAP_MAX = 2.00
LOG_STD_MIN = math.log(0.04)
LOG_STD_MAX = math.log(0.40)
LOG_STD_INIT = math.log(0.22)

# Fixed physical scale priors for Model-Free PPO Round-0 init (zero offline data, exact ratio=1.0 on Round 0)
# v2: centered for far start (xg0[0] = -35 mm -> mid-trajectory ~-15 mm, cov[4] ~+15 mm, pin ~17 mm)
MF_OBS_MU = [
    -18.0, 0.0, 0.0, 0.0, 0.0, 0.0,    # xg (6): mid-trajectory between -35 mm standoff and seated 0 mm
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,      # ug (6)
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,      # da (6)
    0.0, 0.0, 0.0, 0.0, 15.0,          # cov (5)
]
MF_OBS_SD = [
    8.0, 4.0, 4.0, 0.5, 0.5, 0.5,      # xg (6): axial span + 5 mm disk + 0.75 mm rot lever
    0.5, 0.5, 0.5, 0.04, 0.04, 0.04,   # ug (6): physical compliance lag (trans ~0.5 mm, rot ~0.04 mm)
    0.5, 0.5, 0.5, 0.04, 0.04, 0.04,   # da (6): per-step command deltas
    4.0, 4.0, 4.0, 4.0, 8.0,           # cov (5)
]
MF_PRIV_MU = [
    -18.0, 0.0, 0.0, 0.0, 0.0, 0.0,    # x (6)
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,      # eps (6)
    -18.0, 0.0, 0.0, 0.0, 0.0, 0.0,    # cmd (6)
    -2.0, 4.0, 0.04, 17.0,             # fr, lat, tilt (rad), pin (mm) (4)
    0.25, 0.25, 0.25, 0.25, -2.0, -0.778,  # cond (6): 4-port one-hot + fixed grasp (-2.0 cm, -35/45)
    1.625, 0.0, 0.0, 0.0,              # u_cap, in_hole, st_now, mi (4)
]
MF_PRIV_SD = [
    8.0, 4.0, 4.0, 0.5, 0.5, 0.5,      # x (6)
    0.87, 2.5, 2.5, 0.25, 0.25, 0.25,  # eps (6): analytical stds of U(+-1.5), 5mm disk, 0.75mm 3D sphere
    8.0, 4.0, 4.0, 0.5, 0.5, 0.5,      # cmd (6)
    6.0, 4.0, 0.04, 2.0,               # fr, lat, tilt (rad), pin (mm) (4)
    0.43, 0.43, 0.43, 0.43, 0.058, 0.026,  # cond (6): exact analytical stds for v2 fixed grasp jitter
    0.217, 0.25, 0.25, 0.25,           # u_cap=U(1.25,2.0) std=0.2165 + binary/small flags (4)
]

_WORKER_STATE = {"ready": False, "robot": None, "port": None}


def _close_worker_env() -> None:
    try:
        if _WORKER_STATE["robot"] is not None:
            _WORKER_STATE["robot"].env.close()
    except Exception:  # noqa: BLE001
        pass
    _WORKER_STATE["robot"], _WORKER_STATE["port"] = None, None


def _setup_worker() -> None:
    if _WORKER_STATE["ready"]:
        return
    sys.path.insert(0, str(CODE_ROOT))
    sys.path.insert(0, str(ROOT / "third_party/ManiSkill/world_model/src"))
    from blindins import norender

    norender.apply()
    from blindins.wm_glue import state_only_robot

    state_only_robot()
    atexit.register(_close_worker_env)
    _WORKER_STATE["ready"] = True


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


class AsymMLPValue(nn.Module):
    """Privileged state-observation critic `V(obs_144, s_priv_32)` for the memoryless `MLPPolicy` ablation."""

    def __init__(self, obs_dim: int = OBS_DIM, priv_dim: int = PRIV_DIM, hidden: int = 256):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.priv_dim = int(priv_dim)
        self.register_buffer("obs_mu", torch.zeros(self.obs_dim))
        self.register_buffer("obs_sd", torch.ones(self.obs_dim))
        self.register_buffer("priv_mu", torch.zeros(self.priv_dim))
        self.register_buffer("priv_sd", torch.ones(self.priv_dim))
        self.net = nn.Sequential(
            nn.Linear(self.obs_dim + self.priv_dim, hidden),
            nn.LayerNorm(hidden),
            nn.Mish(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.Mish(),
            nn.Linear(hidden, 1),
        )

    def set_stats(self, X_obs: torch.Tensor, S_priv: torch.Tensor) -> None:
        if X_obs.ndim != 2 or X_obs.shape[0] < 2 or X_obs.shape[1] != self.obs_dim:
            raise ValueError(f"Expected (N>=2, {self.obs_dim}) obs tensor, got {tuple(X_obs.shape)}")
        if S_priv.ndim != 2 or S_priv.shape[0] != X_obs.shape[0] or S_priv.shape[1] != self.priv_dim:
            raise ValueError(f"Expected ({X_obs.shape[0]}, {self.priv_dim}) priv tensor, got {tuple(S_priv.shape)}")
        if not (bool(torch.isfinite(X_obs).all().item()) and bool(torch.isfinite(S_priv).all().item())):
            raise ValueError("Non-finite values in AsymMLPValue.set_stats")
        self.obs_mu.copy_(X_obs.mean(0))
        osd = X_obs.std(0)
        self.obs_sd.copy_(torch.where(osd < 1e-2, torch.ones_like(osd), osd))
        self.priv_mu.copy_(S_priv.mean(0))
        psd = S_priv.std(0)
        self.priv_sd.copy_(torch.where(psd < 1e-2, torch.ones_like(psd), psd))

    def forward(self, obs: torch.Tensor, s_priv: torch.Tensor) -> torch.Tensor:
        on = (obs - self.obs_mu) / self.obs_sd
        sn = (s_priv - self.priv_mu) / self.priv_sd
        return self.net(torch.cat([on, sn], dim=-1))[..., 0]


def load_grasp_metadata(split_path: Path, grasps_dir: Path) -> tuple[dict[int, dict], list[dict]]:
    """Load authoritative `split.json` metadata + `axis` from `grasps_dir` for all 53 grasps; return (by_gid, train_list)."""
    split_gids = load_locked_split(split_path)
    raw = json.loads(split_path.read_text(encoding="utf-8"))
    axis_by_gid: dict[int, list[float]] = {}
    for gj in sorted(grasps_dir.glob("*/*/grasp.json")):
        info = json.loads(gj.read_text(encoding="utf-8"))
        gid = parse_gid(str(info["port"]), str(info["grasp"]))
        if info.get("axis") is not None:
            axis_by_gid[gid] = [float(v) for v in info["axis"]]

    by_gid: dict[int, dict] = {}
    train_list: list[dict] = []
    for sp_name in ("train", "dev", "test"):
        for item in raw["splits"][sp_name]:
            gid = parse_gid(str(item["port"]), str(item["grasp"]))
            if gid != int(item["gid"]):
                raise ValueError(f"gid mismatch in {split_path}: {gid} != {item['gid']}")
            pid = PORT_TO_ID[str(item["port"])]
            cond = np.zeros(6, dtype=np.float32)
            cond[pid] = 1.0
            cond[4] = float(item["grasp_pos_m"]) * 100.0
            cond[5] = float(item["pitch_deg"]) / 45.0
            rec = {
                "grasp": str(item["grasp"]),
                "port": str(item["port"]),
                "port_id": pid,
                "gid": gid,
                "split": sp_name,
                "episode_seed": int(item["episode_seed"]),
                "pitch_deg": float(item["pitch_deg"]),
                "grasp_pos_m": float(item["grasp_pos_m"]),
                "cond": cond,
            }
            if sp_name == "train":
                if gid not in axis_by_gid:
                    raise KeyError(f"Missing 'axis' for train grasp {rec['grasp']} (gid={gid}) under {grasps_dir}")
                rec["axis"] = axis_by_gid[gid]
                train_list.append(rec)
            by_gid[gid] = rec

    train_list.sort(key=lambda r: (r["port"], r["grasp"]))
    if len(train_list) != 32 or {r["gid"] for r in train_list} != split_gids["train"]:
        raise RuntimeError(f"Expected exact 32 train grasps, got {len(train_list)}")
    return by_gid, train_list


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


def pack_priv_32(
    x: torch.Tensor,
    eps: torch.Tensor,
    cmd: torch.Tensor,
    pin: torch.Tensor,
    cond: torch.Tensor,
    u_cap: torch.Tensor,
    mi: torch.Tensor,
) -> torch.Tensor:
    """Pack exact 32D stationary training-only privileged critic state `s_priv` (never visible to deployed actor)."""
    B = x.shape[0]
    fr = (x[:, 0] + pin).unsqueeze(-1)
    lat = torch.linalg.norm(x[:, 1:3], dim=-1, keepdim=True)
    tilt = (torch.linalg.norm(x[:, 3:], dim=-1) / float(ROT_LEVER_MM)).unsqueeze(-1)
    pin_col = pin.unsqueeze(-1)
    uc_col = u_cap.unsqueeze(-1) if u_cap.ndim == 1 else u_cap
    in_hole = (fr > 1.0).to(dtype=x.dtype)
    st_now = strict_pose(x, pin).to(dtype=x.dtype).unsqueeze(-1)
    mi_col = mi.unsqueeze(-1)
    out = torch.cat([x, eps, cmd, fr, lat, tilt, pin_col, cond, uc_col, in_hole, st_now, mi_col], dim=-1)
    if out.shape != (B, PRIV_DIM):
        raise RuntimeError(f"pack_priv_32 produced {tuple(out.shape)}, expected ({B}, {PRIV_DIM})")
    return out


class TrainStandoffSampler:
    """v2 live-deployment-matched far free-space standoff start sampler strictly over the 32 `train` grasps.

    Start pose in the policy frame g: `xg0 = [XG0_AXIAL_MM, 0, 0, 0, 0, 0] + small hover noise` (identical to the
    0-CAD live hover `L_HOVER_NOM_MM + HOVER_GAP_MM`), true pose `x0 = xg0 - eps`. The WM condition vector uses the
    fixed repeatable grasp + per-sample calibration jitter (training-only privileged input).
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

        # Fixed repeatable grasp + uniform calibration jitter -> WM condition (same encoding as v1 cond)
        cond_b = torch.zeros((B, 6), dtype=torch.float32, device=self.device)
        cond_b[torch.arange(B, device=self.device), port_b] = 1.0
        pitch_b = FIXED_GRASP_PITCH_DEG + (torch.rand((B,), device=self.device) * 2.0 - 1.0) * GRASP_PITCH_JITTER_DEG
        pos_b = FIXED_GRASP_POS_M + (torch.rand((B,), device=self.device) * 2.0 - 1.0) * GRASP_POS_JITTER_M
        cond_b[:, 4] = pos_b * 100.0
        cond_b[:, 5] = pitch_b / 45.0

        eps = self.eps_sampler.sample_torch(port_b)
        xg0 = torch.zeros((B, 6), dtype=torch.float32, device=self.device)
        xg0[:, 0] = float(XG0_AXIAL_MM)
        # Matched to measured live 0-CAD hover accuracy (dev p50=0.01 mm, p90=0.17 mm)
        xg0[:, :3] = xg0[:, :3] + torch.randn((B, 3), device=self.device) * 0.06
        xg0[:, 3:] = xg0[:, 3:] + torch.randn((B, 3), device=self.device) * 0.006
        x0 = xg0 - eps
        if not bool((x0[:, 0] + pin_b <= -(float(FREE_SPACE_GATE_MM) + float(U_CAP))).all().item()):
            raise RuntimeError("v2 standoff sampler produced a start too close to the free-space gate boundary")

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


def _policy_pre(policy: nn.Module, policy_type: str, obs_in: torch.Tensor, h0: torch.Tensor | None = None) -> torch.Tensor:
    if policy_type == "gru":
        return policy.forward_seq(obs_in, h0=h0)
    H, B, D = obs_in.shape
    flat = obs_in.reshape(H * B, D)
    h = F.silu(policy.enc(flat))
    return policy.act_head(h).reshape(H, B, 6)


def _critic_val(
    critic: nn.Module,
    policy_type: str,
    obs_in: torch.Tensor,
    s_priv_seq: torch.Tensor,
    h0: torch.Tensor | None = None,
) -> torch.Tensor:
    if policy_type == "gru":
        return critic.forward_seq(obs_in, s_priv_seq, h0=h0)
    H, B, D = obs_in.shape
    return critic(obs_in.reshape(H * B, D), s_priv_seq.reshape(H * B, PRIV_DIM)).reshape(H, B)


def _compute_gae(
    rew: torch.Tensor,
    val: torch.Tensor,
    last_val: torch.Tensor,
    gamma: float,
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Finite-horizon truncation GAE with exact terminal bootstrap `last_val` (Pardo et al., ICML 2018)."""
    H, B = rew.shape
    adv = torch.zeros((H, B), dtype=rew.dtype, device=rew.device)
    gae = torch.zeros((B,), dtype=rew.dtype, device=rew.device)
    for t in range(H - 1, -1, -1):
        v_next = last_val if t == H - 1 else val[t + 1]
        delta = rew[t] + gamma * v_next - val[t]
        gae = delta + gamma * lam * gae
        adv[t] = gae
    ret = adv + val
    return adv, ret


@torch.no_grad()
def collect_imagined_rollout(
    wm: nn.Module,
    policy: nn.Module,
    critic: nn.Module,
    log_std: torch.Tensor,
    policy_type: str,
    sampler: TrainStandoffSampler,
    B: int,
    H: int,
    rew_cfg: RewardCfg,
    min_p: float,
    device: torch.device,
    explore_random: bool = False,
    log_std_max: float = LOG_STD_MAX,
) -> dict[str, torch.Tensor]:
    """Roll out `B` parallel `H`-step imagined episodes inside `wm` with exact causal blind observations."""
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

        ow = build_causal_start_obs(hx, hxc, eps)  # (B, HIST, 18)
        if policy_type == "gru":
            policy.reset(B)
        h_v: torch.Tensor | None = None

        obs_dim = GRU_IN_DIM if policy_type == "gru" else OBS_DIM
        obs_seq = torch.empty((H, B, obs_dim), dtype=torch.float32, device=device)
        priv_seq = torch.empty((H, B, PRIV_DIM), dtype=torch.float32, device=device)
        act_u_seq = torch.empty((H, B, 6), dtype=torch.float32, device=device)
        logp_seq = torch.empty((H, B), dtype=torch.float32, device=device)
        rew_seq = torch.empty((H, B), dtype=torch.float32, device=device)
        val_seq = torch.empty((H, B), dtype=torch.float32, device=device)

        mi_prev = torch.zeros((B,), dtype=torch.float32, device=device)
        g_15 = torch.zeros((B,), dtype=torch.bool, device=device)

        for t in range(H):
            x_cur = hx[:, -1]
            f18 = ow[:, -1, :]
            if policy_type == "gru":
                pre, x23 = policy.step_blind(f18)
                obs_t = x23
            else:
                obs_t = ow.reshape(B, OBS_DIM)
                pre = policy.act_head(F.silu(policy.enc(obs_t)))

            s_priv_t = pack_priv_32(x_cur, eps, cmd, pin, cond, u_cap, mi_prev)
            if policy_type == "gru":
                v_t, h_v = critic.step_value(obs_t, s_priv_t, h_v)
            else:
                v_t = critic(obs_t, s_priv_t)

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

            a = u_act * act_scale
            prev_cmd = cmd
            cmd = apply_cmd_limits(cmd, a, x_cur, eps, box, u_cap=u_cap)
            xn, rp, mi = wm.step(hx[:, -4:], hxc[:, -3:], cmd, cond, pin, min_p=min_p, return_mi=True)
            r_t = reward(xn, rp, pin, rew_cfg)

            obs_seq[t] = obs_t
            priv_seq[t] = s_priv_t
            act_u_seq[t] = u_act
            logp_seq[t] = lp
            rew_seq[t] = r_t
            val_seq[t] = v_t
            mi_prev = mi

            fr = xn[:, 0] + pin
            lat = torch.linalg.norm(xn[:, 1:3], dim=-1)
            g_15 |= (fr > 1.0) & (lat >= 1.5)

            hx = torch.cat([hx[:, 1:], xn[:, None]], dim=1)
            hxc = torch.cat([hxc[:, 1:], cmd[:, None]], dim=1)
            nf = torch.cat([xn + eps, cmd - xn, cmd - prev_cmd], dim=-1)
            ow = torch.cat([ow[:, 1:], nf[:, None]], dim=1)

        # Exact stationary terminal bootstrap value at t = H
        x_end = hx[:, -1]
        s_priv_end = pack_priv_32(x_end, eps, cmd, pin, cond, u_cap, mi_prev)
        if policy_type == "gru":
            f18_end = ow[:, -1, :]
            xg_e = f18_end[:, :6]
            xg0_ref = policy._xg0
            cov_ref = policy._cov
            dy = xg_e[:, 1] - xg0_ref[:, 1]
            dz = xg_e[:, 2] - xg0_ref[:, 2]
            dx0 = xg_e[:, 0] - xg0_ref[:, 0]
            cov_end = torch.stack(
                [
                    torch.minimum(cov_ref[:, 0], dy),
                    torch.maximum(cov_ref[:, 1], dy),
                    torch.minimum(cov_ref[:, 2], dz),
                    torch.maximum(cov_ref[:, 3], dz),
                    torch.maximum(cov_ref[:, 4], dx0),
                ],
                dim=-1,
            )
            obs_end = torch.cat([f18_end, cov_end], dim=-1)
            last_val, _ = critic.step_value(obs_end, s_priv_end, h_v)
        else:
            last_val = critic(ow.reshape(B, OBS_DIM), s_priv_end)

        st_end = strict_pose(x_end, pin)
        clean_st = st_end & (~g_15)
        return {
            "obs": obs_seq,
            "priv": priv_seq,
            "act_u": act_u_seq,
            "logp": logp_seq,
            "rew": rew_seq,
            "val": val_seq,
            "last_val": last_val,
            "strict_rate": st_end.float().mean(),
            "clean_strict_15": clean_st.float().mean(),
            "ghost_15": g_15.float().mean(),
            "mean_ret": rew_seq.sum(dim=0).mean(),
        }
    finally:
        if policy_type == "gru":
            policy.reset(1)
        if was_pi_tr:
            policy.train()
        if was_v_tr:
            critic.train()


def ppo_update(
    policy: nn.Module,
    critic: nn.Module,
    log_std: nn.Parameter,
    opt_pi: torch.optim.Optimizer,
    opt_v: torch.optim.Optimizer,
    policy_type: str,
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
    """Exact Recurrent / MLP PPO update with finite-horizon bootstrapped GAE and unclipped Huber value loss.

    Critic epochs are decoupled from actor `target_kl` early stopping so KL spikes never starve value learning.
    When `update_actor=False`, executes actor-frozen critic warmup (Ren et al., ICLR 2025; Zhou et al., ICLR 2025).
    """
    obs = batch["obs"]      # (H, B, D)
    priv = batch["priv"]    # (H, B, 32)
    act_u = batch["act_u"]  # (H, B, 6)
    logp_old = batch["logp"]
    rew = batch["rew"]
    val_old = batch["val"]
    last_val = batch["last_val"]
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
        adv, ret = _compute_gae(rew, val_old, last_val, rew_cfg.gamma, lam_eff)
        adv = (adv - adv.mean()) / adv.std().clamp(min=1e-6)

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

            if do_actor:
                au_m = act_u[:, idx]
                lpo_m = logp_old[:, idx]
                adv_m = adv[:, idx]

                pre = _policy_pre(policy, policy_type, ob_m)
                mu = torch.tanh(pre)
                std = torch.exp(log_std.clamp(LOG_STD_MIN, log_std_max))
                dist = torch.distributions.Normal(mu, std)
                logp = dist.log_prob(au_m).sum(dim=-1)
                ent = dist.entropy().sum(dim=-1).mean()

                log_ratio = (logp - lpo_m).clamp(-20.0, 20.0)
                ratio = torch.exp(log_ratio)
                approx_kl = ((ratio - 1.0) - log_ratio).mean()
                surr1 = ratio * adv_m
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_m
                pi_loss = -torch.minimum(surr1, surr2).mean() - ent_coef * ent + pre_reg_coef * (pre ** 2).mean()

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
                clip_fracs.append(float(((ratio - 1.0).abs() > clip_eps).float().mean().item()))

            if do_critic:
                # Unclipped Huber loss on O(100) returns (Engstrom et al., ICLR 2020; Andrychowicz et al., ICLR 2021)
                v_pred = _critic_val(critic, policy_type, ob_m, pr_m)
                v_loss = 0.5 * F.smooth_l1_loss(v_pred, ret_m, beta=5.0)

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
    }


def _real_rollout_worker(job: tuple) -> dict:
    """Run real ManiSkill episodes strictly on ONE `train` grasp with clean PhysX standoff snapshot/restore."""
    (
        grasp_rec,
        grasp_v2,
        ep_specs,
        policy_type,
        policy_sd_cpu,
        hidden_dim,
        log_std_np,
        A_lin_np,
        B_lin_np,
        steps,
        allowed_train_gids,
        record_ppo,
        rew_cfg_dict,
        min_fr_mm,
        log_std_max,
    ) = job
    _setup_worker()
    from mani_skill.envs.tasks.tabletop.wminsertion_v2.ports import get_port_spec
    from wm.data.outcome import diagnosis
    from wm.data.recorder import _truth_rel
    from wm.env.robot import Robot
    from wm.sim.geometry import pose_from_state, port_axes, relative_state
    from blindins.cam_goal import local_dls_ik

    gid_meta = parse_gid(str(grasp_rec["port"]), str(grasp_rec["grasp"]))
    if gid_meta != int(grasp_rec["gid"]) or gid_meta not in allowed_train_gids:
        raise ValueError(f"LEAKAGE VIOLATION in online worker: gid={gid_meta} ({grasp_rec['grasp']}) not in train split!")

    torch.set_num_threads(1)
    if policy_type == "gru":
        pi: nn.Module = BlindGRUPolicy(hidden_dim=int(hidden_dim))
    else:
        pi = MLPPolicy()
    pi.load_state_dict(policy_sd_cpu, strict=True)
    pi.eval()
    act_scale_np = pi.act_scale.detach().cpu().numpy().astype(np.float64)
    std_np = np.exp(np.clip(np.asarray(log_std_np, dtype=np.float64), LOG_STD_MIN, float(log_std_max)))
    rew_cfg = RewardCfg(**rew_cfg_dict)

    out = {
        "gid": gid_meta,
        "port": grasp_rec["port"],
        "grasp": grasp_rec["grasp"],
        "episodes": [],
        "hx": [],
        "hxc": [],
        "cmd": [],
        "cond": [],
        "pin": [],
        "dx": [],
        "free_hx": [],
        "free_cmd": [],
        "free_dx": [],
        "ppo_trajs": [],
    }
    try:
        if _WORKER_STATE["port"] != grasp_rec["port"]:
            _close_worker_env()
            _WORKER_STATE["robot"], _WORKER_STATE["port"] = Robot(grasp_rec["port"]), grasp_rec["port"]
        robot = _WORKER_STATE["robot"]
        pitch_v2, pos_v2 = float(grasp_v2[0]), float(grasp_v2[1])
        robot.reset(int(grasp_rec["episode_seed"]), pitch_v2, pos_v2)
        axis = np.asarray(grasp_rec["axis"], dtype=np.float64)
        H_star, ex, st_reason = setup_standoff_v2(robot, axis)
        if H_star is None or ex is None:
            out["error"] = f"standoff setup failed: {st_reason}"
            return out
        R = port_axes(axis)
        L_mm = float(get_port_spec(grasp_rec["port"]).pin_length_m) * 1000.0  # true pin: face_rel / workspace only
        scale = np.r_[np.full(3, 1000.0), np.full(3, float(ROT_LEVER_MM))]
        # Snapshot exact PhysX state at clean standoff so plug slip on episode k NEVER corrupts H_star on episode k+1
        st_standoff = clone_state_dict(robot.env.unwrapped.get_state_dict())
        cond_vec = grasp_cond(int(grasp_rec["port_id"]), pitch_v2, pos_v2)

        for ep_spec in ep_specs:
            ep_seed = int(ep_spec["seed"]) & 0xFFFFFFFF
            rng = np.random.default_rng(ep_seed)
            eps = np.asarray(ep_spec["eps"], dtype=np.float64)
            u_cap_ep = float(ep_spec["u_cap"])
            stochastic = bool(ep_spec["stochastic"])

            robot.env.unwrapped.set_state_dict(clone_state_dict(st_standoff))
            robot.base.agent.controller.reset()
            # v2 far standoff: policy-frame xg0[0] = XG0_AXIAL_MM, true tip gap = 35 - L + eps[0]
            stage, _true_gap_mm = place_with_offset_v2(robot, ex, H_star, eps, L_mm, st_standoff=st_standoff)
            if not is_place_ok(stage):
                out["episodes"].append({"ok": False, "stage": stage, "strict": False, "stochastic": stochastic, "fallback": False})
                continue
            used_fallback = stage == "ok_fallback"

            x = relative_state(robot.hand_pose(), H_star, R) * scale
            cmd = x.copy()
            hist_x = [x.copy()] * (HIST + 1)
            hist_xc = [cmd.copy()] * (HIST + 1)
            x_traj = np.zeros((steps + 1, 6), dtype=np.float32)
            xc_traj = np.zeros((steps, 6), dtype=np.float32)
            x_traj[0] = x.astype(np.float32)

            if policy_type == "gru":
                pi.reset(1)
            if record_ppo:
                f18_buf = np.zeros((steps + 1, 18), dtype=np.float32)
                x_ppo_buf = np.zeros((steps + 1, 6), dtype=np.float32)
                cmd_ppo_buf = np.zeros((steps + 1, 6), dtype=np.float32)
                act_u_buf = np.zeros((steps, 6), dtype=np.float32)
                logp_buf = np.zeros((steps,), dtype=np.float32)
                rew_buf = np.zeros((steps,), dtype=np.float32)

            ik_fails = 0
            for t in range(steps):
                obs_frames = [
                    np.concatenate([
                        hist_x[-HIST + k] + eps,
                        hist_xc[-HIST + k] - hist_x[-HIST + k],
                        hist_xc[-HIST + k] - hist_xc[-HIST + k - 1],
                    ])
                    for k in range(HIST)
                ]
                obs_vec = np.concatenate(obs_frames).astype(np.float32)
                f18_cur = obs_frames[-1].astype(np.float32)

                with torch.no_grad():
                    if policy_type == "gru":
                        pre_t, _ = pi.step_blind(torch.from_numpy(f18_cur[None, :]))
                    else:
                        pre_t = pi.act_head(F.silu(pi.enc(torch.from_numpy(obs_vec[None, :]))))
                    mu_np = np.tanh(pre_t.numpy()[0].astype(np.float64))

                if stochastic:
                    u_act = mu_np + std_np * rng.standard_normal(6)
                    lp = float(
                        np.sum(-0.5 * ((u_act - mu_np) / std_np) ** 2 - np.log(std_np) - 0.5 * math.log(2.0 * math.pi))
                    )
                else:
                    u_act = mu_np
                    lp = 0.0

                if record_ppo:
                    f18_buf[t] = f18_cur
                    x_ppo_buf[t] = x.astype(np.float32)
                    cmd_ppo_buf[t] = cmd.astype(np.float32)
                    act_u_buf[t] = u_act.astype(np.float32)
                    logp_buf[t] = lp

                a = u_act * act_scale_np
                new_cmd = np.clip(cmd + a, -eps - BOX, -eps + BOX)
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
                x_prev = x
                v_prev = hist_x[-1] - hist_x[-2]
                x = relative_state(robot.hand_pose(), H_star, R) * scale
                cmd = cmd_exec

                x_traj[t + 1] = x.astype(np.float32)
                xc_traj[t] = cmd_exec.astype(np.float32)
                hist_x.append(x.copy())
                hist_xc.append(cmd_exec.copy())

                if record_ppo:
                    if (x_prev[0] + L_mm) < -float(FREE_SPACE_GATE_MM):
                        r_pred_np = np.zeros(6, dtype=np.float64)
                    else:
                        dx_step = x - x_prev
                        u_cl = np.clip(cmd_exec - x_prev, -U_PHYS, U_PHYS)
                        v_cl = np.clip(v_prev, -V_PHYS, V_PHYS)
                        f_lin = u_cl @ A_lin_np.T + v_cl @ B_lin_np.T
                        r_pred_np = dx_step - f_lin
                    rew_buf[t] = float(
                        reward(
                            torch.tensor(x, dtype=torch.float32),
                            torch.tensor(r_pred_np, dtype=torch.float32),
                            torch.tensor(L_mm, dtype=torch.float32),
                            rew_cfg,
                        ).item()
                    )

            if record_ppo:
                xg_end = hist_x[-1] + eps
                ug_end = hist_xc[-1] - hist_x[-1]
                da_end = hist_xc[-1] - hist_xc[-2]
                f18_buf[steps] = np.concatenate([xg_end, ug_end, da_end]).astype(np.float32)
                x_ppo_buf[steps] = x.astype(np.float32)
                cmd_ppo_buf[steps] = cmd.astype(np.float32)
                out["ppo_trajs"].append({
                    "f18": f18_buf,
                    "x": x_ppo_buf,
                    "cmd": cmd_ppo_buf,
                    "act_u": act_u_buf,
                    "logp": logp_buf,
                    "rew": rew_buf,
                    "eps": eps.astype(np.float32),
                    "cond": cond_vec.copy(),
                    "pin": np.float32(L_mm),
                    "u_cap": np.float32(u_cap_ep),
                })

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
                "fallback": bool(used_fallback),
            })

            if not record_ppo and steps >= 4:
                ws = workspace_mask_np(x_traj, np.full((steps + 1,), L_mm, dtype=np.float32), min_fr_mm=float(min_fr_mm))
                for t0 in range(3, steps):
                    if bool(ws[t0 - 3 : t0 + 2].all()):
                        out["hx"].append(x_traj[t0 - 3 : t0 + 1])
                        out["hxc"].append(xc_traj[t0 - 3 : t0])
                        out["cmd"].append(xc_traj[t0])
                        out["cond"].append(cond_vec)
                        out["pin"].append(L_mm)
                        out["dx"].append(x_traj[t0 + 1] - x_traj[t0])
            # Also record contact-free steps to validate & fit the linear free-space anchor online
            # (needed for both WM modes and zero-offline modelfree_gru Round-0 anchor ID)
            if steps >= 2:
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


def collect_online_real_round(
    pool: mp.pool.Pool,
    train_list: list[dict],
    eps_sampler: DiskErrorSampler,
    policy: nn.Module,
    policy_type: str,
    hidden_dim: int,
    log_std: torch.Tensor,
    A_lin: np.ndarray,
    B_lin: np.ndarray,
    grasp_stats: dict[int, dict[str, float]],
    round_idx: int,
    eps_per_round: int,
    steps: int,
    seed: int,
    rew_cfg: RewardCfg,
    record_ppo: bool,
    min_fr_mm: float = -12.0,
    log_std_max: float = LOG_STD_MAX,
    grasp_stats_decay: float = 1.0,
) -> dict:
    """Collect real ManiSkill episodes strictly on `train` 32 grasps honoring exact `eps_per_round` budget."""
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
    rew_cfg_dict = {
        "w_p": rew_cfg.w_p,
        "w_r": rew_cfg.w_r,
        "bonus": rew_cfg.bonus,
        "w_c": rew_cfg.w_c,
        "gamma": rew_cfg.gamma,
        "lam": rew_cfg.lam,
    }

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
            stoch = True if record_ppo else (((round_idx + ep_global) % 2) == 1)
            ep_specs.append({
                "seed": int(rng.integers(0, 1 << 30)),
                "eps": eps.tolist(),
                "u_cap": u_cap_ep,
                "stochastic": stoch,
            })
            ep_global += 1
        # One fixed-grasp calibration-jitter draw per (grasp slot, round) job (robot.reset is per job)
        grasp_v2 = sample_fixed_grasp(rng)
        jobs.append((
            r,
            grasp_v2,
            ep_specs,
            policy_type,
            policy_sd_cpu,
            hidden_dim,
            log_std_np,
            A_lin,
            B_lin,
            steps,
            train_gids,
            record_ppo,
            rew_cfg_dict,
            float(min_fr_mm),
            float(log_std_max),
        ))

    hx_all, hxc_all, cmd_all, cond_all, pin_all, dx_all = [], [], [], [], [], []
    fhx_all, fcmd_all, fdx_all = [], [], []
    ppo_trajs = []
    by_port = {p: {"ok": 0, "strict": 0, "det_ok": 0, "det_strict": 0} for p in "ABCD"}
    errors = []
    total_attempted = ep_global
    total_place_fails = 0
    total_fallbacks = 0
    total_ok = 0
    total_strict = 0
    total_det_ok = 0
    total_det_strict = 0

    if float(grasp_stats_decay) < 1.0:
        for _st in grasp_stats.values():
            _st["ok"] = float(_st["ok"]) * float(grasp_stats_decay)
            _st["strict"] = float(_st["strict"]) * float(grasp_stats_decay)

    _iter_res = pool.imap(_real_rollout_worker, jobs) if record_ppo else pool.imap_unordered(_real_rollout_worker, jobs)
    for res in _iter_res:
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
            if ep.get("fallback"):
                total_fallbacks += 1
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
            cond_all.append(np.asarray(res["cond"], dtype=np.float32))
            pin_all.append(np.asarray(res["pin"], dtype=np.float32))
            dx_all.append(np.asarray(res["dx"], dtype=np.float32))
        if res.get("free_hx"):
            fhx_all.append(np.asarray(res["free_hx"], dtype=np.float32))
            fcmd_all.append(np.asarray(res["free_cmd"], dtype=np.float32))
            fdx_all.append(np.asarray(res["free_dx"], dtype=np.float32))
        if res["ppo_trajs"]:
            ppo_trajs.extend(res["ppo_trajs"])

    if errors or total_place_fails > 0:
        print(
            f"[WARN R{round_idx:02d} online] attempted={total_attempted} ok={total_ok} "
            f"place_fails={total_place_fails} fallbacks={total_fallbacks} worker_errors={len(errors)} sample={errors[:3]}",
            flush=True,
        )
    if total_ok == 0:
        raise RuntimeError(
            f"Online real collection produced 0 completed episodes! "
            f"attempted={total_attempted}, place_fails={total_place_fails}, errors={errors[:5]}"
        )

    trans = None
    if hx_all:
        trans = (
            np.concatenate(hx_all, axis=0),
            np.concatenate(hxc_all, axis=0),
            np.concatenate(cmd_all, axis=0),
            np.concatenate(cond_all, axis=0),
            np.concatenate(pin_all, axis=0),
            np.concatenate(dx_all, axis=0),
        )
    free_trans = None
    if fhx_all:
        free_trans = (
            np.concatenate(fhx_all, axis=0),
            np.concatenate(fcmd_all, axis=0),
            np.concatenate(fdx_all, axis=0),
        )
    return {
        "trans": trans,
        "free_trans": free_trans,
        "ppo_trajs": ppo_trajs,
        "attempted": total_attempted,
        "place_fails": total_place_fails,
        "fallback_places": total_fallbacks,
        "ok": total_ok,
        "strict": total_strict,
        "strict_rate": round(float(total_strict) / float(total_ok), 4),
        "det_ok": total_det_ok,
        "det_strict_rate": round(float(total_det_strict) / float(total_det_ok), 4) if total_det_ok > 0 else None,
        "by_port": {
            p: round(float(v["strict"]) / float(v["ok"]), 4) if v["ok"] > 0 else None for p, v in by_port.items()
        },
        "errors": errors,
    }


@torch.no_grad()
def build_modelfree_ppo_batch(
    ppo_trajs: list[dict],
    critic: AsymGRUValue,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Convert real CPU ManiSkill rollouts into an exact Recurrent PPO batch for `modelfree_gru`."""
    B = len(ppo_trajs)
    if B < 2:
        raise ValueError(f"Need at least 2 real PPO trajectories, got {B}")
    H = int(ppo_trajs[0]["act_u"].shape[0])

    f18_all = torch.tensor(np.stack([tr["f18"] for tr in ppo_trajs], axis=1), dtype=torch.float32, device=device)
    x_all = torch.tensor(np.stack([tr["x"] for tr in ppo_trajs], axis=1), dtype=torch.float32, device=device)
    cmd_all = torch.tensor(np.stack([tr["cmd"] for tr in ppo_trajs], axis=1), dtype=torch.float32, device=device)
    act_u = torch.tensor(np.stack([tr["act_u"] for tr in ppo_trajs], axis=1), dtype=torch.float32, device=device)
    logp = torch.tensor(np.stack([tr["logp"] for tr in ppo_trajs], axis=1), dtype=torch.float32, device=device)
    rew = torch.tensor(np.stack([tr["rew"] for tr in ppo_trajs], axis=1), dtype=torch.float32, device=device)
    eps = torch.tensor(np.stack([tr["eps"] for tr in ppo_trajs], axis=0), dtype=torch.float32, device=device)
    cond = torch.tensor(np.stack([tr["cond"] for tr in ppo_trajs], axis=0), dtype=torch.float32, device=device)
    pin = torch.tensor(np.array([tr["pin"] for tr in ppo_trajs], dtype=np.float32), dtype=torch.float32, device=device)
    u_cap = torch.tensor(np.array([tr["u_cap"] for tr in ppo_trajs], dtype=np.float32), dtype=torch.float32, device=device)

    cov_all = compute_blind_coverage_seq(f18_all)
    x23_all = torch.cat([f18_all, cov_all], dim=-1)
    mi_zero = torch.zeros((B,), dtype=torch.float32, device=device)
    priv_all = torch.stack(
        [pack_priv_32(x_all[t], eps, cmd_all[t], pin, cond, u_cap, mi_zero) for t in range(H + 1)],
        dim=0,
    )

    was_tr = critic.training
    critic.eval()
    try:
        v_all = critic.forward_seq(x23_all, priv_all)
    finally:
        if was_tr:
            critic.train()
    return {
        "obs": x23_all[:H],
        "priv": priv_all[:H],
        "act_u": act_u,
        "logp": logp,
        "rew": rew,
        "val": v_all[:H],
        "last_val": v_all[H],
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
) -> dict[str, float]:
    """Train `CatARWorldModelEnsemble` or `ContMSEWorldModelEnsemble` with independent per-member minibatches."""
    if int(batch_size) < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if int(n_steps) == 0:
        wm.eval()
        return {"train_loss_tail": 0.0}

    wm.train()
    opt = torch.optim.AdamW(wm.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(n_steps)), eta_min=float(lr) * 0.1)
    has_online = online_bank is not None and online_bank.size >= 64
    bs = int(batch_size)
    losses = []

    for _step in range(int(n_steps)):
        member_batches = []
        for _m in range(wm.n_members):
            if not has_online:
                member_batches.append(base_bank.sample(bs, mode="quad_balance"))
            else:
                b_base = int(0.40 * bs)
                b_face = int(0.25 * bs)
                b_epi = int(0.25 * bs)
                b_uni = bs - b_base - b_face - b_epi
                slices = []
                if b_base > 0:
                    slices.append(base_bank.sample(b_base, mode="quad_balance"))
                if b_face > 0:
                    slices.append(online_bank.sample(b_face, mode="face_strata"))
                if b_epi > 0:
                    slices.append(online_bank.sample(b_epi, mode="epistemic"))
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

    wm.eval()
    tail = losses[-min(200, len(losses)) :]
    return {"train_loss_tail": round(float(np.mean(tail)), 4) if tail else 0.0}


def main() -> None:
    ap = argparse.ArgumentParser(description="Clean Online Dyna Co-Training & Controlled Ablation Suite")
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--states", default="data_v2/v2_train_states.npz")
    ap.add_argument("--split", default="data/split.json")
    ap.add_argument("--grasps-dir", default="data/wm_v1_src")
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
    ap.add_argument(
        "--no-free-gate",
        action="store_true",
        help="Ablation: disable linear free-space kinematic gate and train neural WM across all free-space rows (fr >= -40 mm)",
    )
    ap.add_argument("--init-wm", default="", help="Optional WM bundle .pt (e.g. wm_r0.pt or converged wm_r18.pt for frozen-WM transfer)")
    ap.add_argument(
        "--init-policy",
        default="",
        help="Optional warm-start blind policy checkpoint .pt (e.g. BC -> Online PPO fairness control; preserves policy mu/sd)",
    )
    ap.add_argument(
        "--init-log-std",
        type=float,
        default=None,
        help="Optional initial Gaussian policy log_std (defaults to log(0.11) when --init-policy is set, else log(0.22))",
    )
    ap.add_argument(
        "--critic-warmup-rounds",
        type=int,
        default=-1,
        help=(
            "Actor-frozen critic warmup rounds on fresh warm-start "
            "(-1 = auto: 1 full round for modelfree_gru + --init-policy, or up to 4 Round-0 imagined iters for WM + --init-policy; "
            "0 = disable everywhere; >0 = freeze actor for that many full rounds)"
        ),
    )
    ap.add_argument("--ppo-batch", type=int, default=1024)
    ap.add_argument("--ppo-iters", type=int, default=12)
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
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("train_cam_dyna.py requires CUDA GPU")
    if args.rounds < 1 or args.horizon < 16 or args.online_eps_per_round < 1:
        raise ValueError("rounds >= 1, horizon >= 16, online_eps_per_round >= 1 required")
    if args.ppo_iters < 1 or args.ppo_batch < 2 or args.ppo_epochs < 1 or args.ppo_minibatches < 1:
        raise ValueError("ppo-iters >= 1, ppo-batch >= 2, ppo-epochs >= 1, ppo-minibatches >= 1 required")
    if args.wm_batch < 1 or args.wm_steps_r0 < 0 or args.wm_steps_online < 0 or args.workers < 1:
        raise ValueError("wm-batch >= 1, wm-steps >= 0, workers >= 1 required")
    if not (math.isfinite(float(args.min_p)) and float(args.min_p) > 0.0):
        raise ValueError(f"--min-p must be finite > 0, got {args.min_p}")
    if int(args.critic_warmup_rounds) < -1:
        raise ValueError(f"--critic-warmup-rounds must be >= -1, got {args.critic_warmup_rounds}")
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
    if args.mode == "modelfree_gru" and args.init_wm:
        raise ValueError("--init-wm is invalid for mode='modelfree_gru'")
    if args.mode == "modelfree_gru" and args.no_free_gate:
        raise ValueError("--no-free-gate is invalid for mode='modelfree_gru'")
    if args.mode == "modelfree_gru" and args.online_eps_per_round < 2:
        raise ValueError("modelfree_gru requires --online-eps-per-round >= 2 for PPO batching")

    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(int(args.seed))
    torch.cuda.manual_seed_all(int(args.seed))
    np.random.seed(int(args.seed) & 0xFFFFFFFF)

    is_modelfree = args.mode == "modelfree_gru"
    zero_offline = is_modelfree and (not str(args.states).strip())
    if (not is_modelfree) and (not str(args.states).strip()):
        raise ValueError(f"--states is required for non-modelfree mode {args.mode!r}")

    out_dir = _resolve(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    split_path = _resolve(args.split)
    grasps_dir = _resolve(args.grasps_dir)

    split_gids = load_locked_split(split_path)
    _meta_by_gid, train_list = load_grasp_metadata(split_path, grasps_dir)
    use_free_space_gate = not bool(args.no_free_gate)
    min_fr_mm = -12.0 if use_free_space_gate else -40.0

    eps_sampler = DiskErrorSampler(device=device)
    rew_cfg = RewardCfg()

    if zero_offline:
        A_lin = np.zeros((6, 6), dtype=np.float32)
        B_lin = np.zeros((6, 6), dtype=np.float32)
        anchor_fit_info = {"source": "zero_offline_modelfree_online_anchor"}
        free_core_offline = None
        sampler = None
        print("[ANCHOR] modelfree_gru zero-offline mode: skipped offline states; anchor will fit online from own free-air rollouts", flush=True)
    else:
        states_path = _resolve(args.states)
        with np.load(states_path, allow_pickle=False) as raw_z:
            if "protocol" not in raw_z or str(raw_z["protocol"].item()) != "dreamin_v2_cadfree":
                raise ValueError(
                    f"V1 DATA GUARD: {states_path} is not a native DreamIn v2 dataset "
                    "(missing protocol='dreamin_v2_cadfree'; collect via scripts/v2_collect_offline_wm.py)"
                )
            if "rot_lever_mm" not in raw_z or not math.isclose(
                float(raw_z["rot_lever_mm"].item()), float(ROT_LEVER_MM), rel_tol=0.0, abs_tol=1e-4
            ):
                raise ValueError(
                    f"ROTATION LEVER GUARD: {states_path} rot_lever_mm != {ROT_LEVER_MM}"
                )
            if "cond" not in raw_z:
                raise ValueError(f"{states_path} missing native per-row fixed-grasp 'cond' array")
            z = {k: raw_z[k] for k in ("x", "xc", "dx", "traj", "t", "grasp", "port", "pin_mm")}
            cond = np.asarray(raw_z["cond"], dtype=np.float32)
        if cond.ndim != 2 or cond.shape != (len(z["x"]), 6) or not bool(np.all(np.isfinite(cond))):
            raise ValueError(f"Invalid native 'cond' array shape={cond.shape} in {states_path}")
        is_test = ~np.isin(z["grasp"], list(split_gids["train"]))
        assert_test_split_integrity(z, is_test, split_gids=split_gids)
        val_mask = make_train_val_mask(z["traj"], is_test, val_frac=0.10, seed=20261208)

        pin_by_gid: dict[int, float] = {}
        for r in train_list:
            m = (~is_test) & (z["grasp"] == r["gid"])
            if not bool(m.any()):
                raise RuntimeError(f"Train grasp {r['grasp']} (gid={r['gid']}) missing from {states_path}")
            pin_by_gid[r["gid"]] = float(np.median(z["pin_mm"][m]))

        ws = workspace_mask_np(z["x"], z["pin_mm"], min_fr_mm=min_fr_mm)
        fit_mask = (~is_test) & (~val_mask) & ws
        val_tr_mask = (~is_test) & val_mask & ws
        hx_f, hxc_f, cmd_f, cd_f, pn_f, dx_f = extract_1step_transitions(
            z["x"], z["xc"], z["pin_mm"], cond, z["traj"], z["t"], fit_mask
        )
        hx_v, hxc_v, cmd_v, cd_v, pn_v, dx_v = extract_1step_transitions(
            z["x"], z["xc"], z["pin_mm"], cond, z["traj"], z["t"], val_tr_mask
        )
        if len(hx_f) < 1000 or len(hx_v) < 100:
            raise RuntimeError(f"Insufficient transitions: fit={len(hx_f)}, val={len(hx_v)}")

        # Fit exact v2 6-DoF free-space anchor on ALL contact-free rows (including fr < -12 far free air!)
        fr_all = z["x"][:, 0] + z["pin_mm"]
        finite_fs = np.all(np.isfinite(z["x"]), axis=-1) & np.all(np.isfinite(z["xc"]), axis=-1) & np.isfinite(z["pin_mm"])
        free_fit_mask = (~is_test) & (~val_mask) & (fr_all < -float(FREE_SPACE_GATE_MM)) & finite_fs
        free_val_mask = (~is_test) & val_mask & (fr_all < -float(FREE_SPACE_GATE_MM)) & finite_fs
        hx_fs, _hxc_fs, cmd_fs, _cd_fs, pn_fs, dx_fs = extract_1step_transitions(
            z["x"], z["xc"], z["pin_mm"], cond, z["traj"], z["t"], free_fit_mask
        )
        hx_fsv, _hxc_fsv, cmd_fsv, _cd_fsv, pn_fsv, dx_fsv = extract_1step_transitions(
            z["x"], z["xc"], z["pin_mm"], cond, z["traj"], z["t"], free_val_mask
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
            "source": "native_v2_offline_train",
            "n_free_fit_rows": int(_free_fit.sum()),
            "n_free_val_rows": int(_free_val.sum()),
            "fit_free_resid_rmse_mm": [round(float(v), 4) for v in np.sqrt(((dx_fs[_free_fit] - _fl_fit) ** 2).mean(axis=0))],
            "val_free_resid_rmse_mm": val_free_rmse,
            "free_dx_rms_mm": [round(float(v), 4) for v in np.sqrt((dx_fs[_free_fit] ** 2).mean(axis=0))],
            "A_diag": [round(float(v), 4) for v in np.diag(A_lin)],
            "B_diag": [round(float(v), 4) for v in np.diag(B_lin)],
        }
        print(f"[ANCHOR] v2 native free-space anchor fit: {anchor_fit_info}", flush=True)
        # Permanent deterministically-shuffled 6-DoF offline anchor core (never evicted by online straight-push FIFO!)
        _core_cap = 6_000
        _idx_all = np.flatnonzero(_free_fit)
        _rng_core = np.random.default_rng(20261208)
        _perm_core = _rng_core.permutation(_idx_all)[: min(_core_cap, len(_idx_all))]
        free_core_offline: tuple[np.ndarray, np.ndarray, np.ndarray] | None = (
            hx_fs[_perm_core, -2:].astype(np.float32),
            cmd_fs[_perm_core].astype(np.float32),
            dx_fs[_perm_core].astype(np.float32),
        )
        sampler = TrainStandoffSampler(train_list, pin_by_gid, eps_sampler, device)
    is_cat = args.mode in ("cat_ar_gru", "cat_ar_frozen_gru", "cat_ar_mlp", "cat_ar_frozen_mlp")
    freeze_wm = args.mode in ("cat_ar_frozen_gru", "cont_mse_frozen_gru", "cat_ar_frozen_mlp", "cont_mse_frozen_mlp")
    policy_type = "mlp" if args.mode in ("cat_ar_mlp", "cat_ar_frozen_mlp", "cont_mse_frozen_mlp") else "gru"
    expected_wm_type = "cat_ar_resmlp_ens" if is_cat else "cont_mse_resmlp_ens"

    if policy_type == "gru":
        policy: nn.Module = BlindGRUPolicy(hidden_dim=int(args.gru_hidden)).to(device)
        critic: nn.Module = AsymGRUValue(priv_dim=PRIV_DIM, gru_dim=128, hidden=256).to(device)
    else:
        policy = MLPPolicy().to(device)
        critic = AsymMLPValue(obs_dim=OBS_DIM, priv_dim=PRIV_DIM, hidden=256).to(device)
    init_ls = (
        float(args.init_log_std)
        if args.init_log_std is not None
        else min(math.log(0.11) if args.init_policy else LOG_STD_INIT, log_std_max)
    )
    log_std = nn.Parameter(torch.full((6,), init_ls, dtype=torch.float32, device=device))

    opt_pi = torch.optim.Adam(list(policy.parameters()) + [log_std], lr=float(args.pi_lr), eps=1e-5)
    opt_v = torch.optim.Adam(critic.parameters(), lr=float(args.v_lr), eps=1e-5)

    wm: nn.Module | None = None
    base_bank: TransitionBank | None = None
    online_bank: TransitionBank | None = None
    val_tensors = None

    if not is_modelfree:
        base_bank = TransitionBank(cap=len(hx_f), cond_dim=6, device=device)
        base_bank.push_np(hx_f, hxc_f, cmd_f, cd_f, pn_f, dx_f, round_id=0, build_quads=True, build_face_strata=False)
        if not freeze_wm:
            online_bank = TransitionBank(cap=220_000, cond_dim=6, device=device)
        val_tensors = (
            torch.as_tensor(hx_v, dtype=torch.float32, device=device),
            torch.as_tensor(hxc_v, dtype=torch.float32, device=device),
            torch.as_tensor(cmd_v, dtype=torch.float32, device=device),
            torch.as_tensor(cd_v, dtype=torch.float32, device=device),
            torch.as_tensor(pn_v, dtype=torch.float32, device=device),
            torch.as_tensor(dx_v, dtype=torch.float32, device=device),
        )
        if is_cat:
            # v2 bin floors >= 1.67 * ACT_SCALE so fast contact/approach steps are never boundary-clamped
            bins, symlog_s, symlog_alpha = build_symlog_bins(
                dx_f, n_bins=int(args.wm_bins), pos_floor=2.0, rot_floor=0.14
            )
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
            ).to(device)
        wm.set_input_stats(
            base_bank.hx[: base_bank.size],
            base_bank.hxc[: base_bank.size],
            base_bank.cmd[: base_bank.size],
            base_bank.cond[: base_bank.size],
            base_bank.pin[: base_bank.size],
        )
        wm.eval()

    eval_start = None
    if sampler is not None:
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
            torch.manual_seed(20261205)
            eval_start = sampler.sample(256, randomize_u_cap=False, fixed_u_cap=U_CAP)

    grasp_stats: dict[int, dict[str, float]] = {r["gid"]: {"ok": 0.0, "strict": 0.0} for r in train_list}
    # Rolling online-only contact-free FIFO ring (concatenated with permanent `free_core_offline` on each refit)
    free_buf: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    start_round = 0
    stats_initialized = False
    state_path = out_dir / "train_state.pt"
    metrics_path = out_dir / "metrics.jsonl"

    if args.resume and state_path.is_file():
        # Load on CPU so Adam's CPU `step` tensors remain on CPU and online_bank VRAM is not doubled
        ck = torch.load(state_path, map_location="cpu", weights_only=True)
        if ck.get("protocol") != "dreamin_v2_cadfree":
            raise ValueError(f"Resume protocol mismatch: checkpoint={ck.get('protocol')!r} != 'dreamin_v2_cadfree'")
        if ck.get("mode") != args.mode:
            raise ValueError(f"Resume mode mismatch: checkpoint={ck.get('mode')!r} vs args={args.mode!r}")
        if int(ck.get("seed", -1)) != int(args.seed):
            raise ValueError(f"Resume seed mismatch: checkpoint={ck.get('seed')!r} vs args={args.seed!r}")
        if int(ck.get("horizon", -1)) != int(args.horizon):
            raise ValueError(f"Resume horizon mismatch: checkpoint={ck.get('horizon')!r} vs args={args.horizon!r}")
        if not math.isclose(float(ck.get("min_p", -1.0)), float(args.min_p), rel_tol=0.0, abs_tol=1e-6):
            raise ValueError(f"Resume min_p mismatch: checkpoint={ck.get('min_p')!r} vs args={args.min_p!r}")
        saved_gids = {int(k) for k in ck.get("grasp_stats", {}).keys()}
        if not saved_gids.issubset(split_gids["train"]):
            raise ValueError(f"LEAKAGE VIOLATION in saved grasp_stats: {sorted(saved_gids - split_gids['train'])}")

        policy.load_state_dict(ck["policy"], strict=True)
        critic.load_state_dict(ck["critic"], strict=True)
        with torch.no_grad():
            log_std.copy_(ck["log_std"].to(device).clamp(LOG_STD_MIN, log_std_max))
        opt_pi.load_state_dict(ck["opt_pi"])
        opt_v.load_state_dict(ck["opt_v"])
        if wm is not None:
            if "wm_bundle" not in ck or ck["wm_bundle"].get("wm_type") != expected_wm_type:
                raise ValueError(f"Resume wm_bundle mismatch: expected {expected_wm_type!r}")
            saved_gate = bool(ck["wm_bundle"].get("cfg", {}).get("use_free_space_gate", True))
            if saved_gate != use_free_space_gate:
                raise ValueError(
                    f"Resume use_free_space_gate mismatch: checkpoint={saved_gate} vs --no-free-gate={args.no_free_gate}"
                )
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
        if wm is None:
            if "A_lin" in ck and "B_lin" in ck:
                A_lin = ck["A_lin"].detach().cpu().numpy().astype(np.float32)
                B_lin = ck["B_lin"].detach().cpu().numpy().astype(np.float32)
            elif free_buf is not None and len(free_buf[2]) >= 200:
                A_lin, B_lin = fit_free_space_anchor(free_buf[0], free_buf[1], free_buf[2], pin_mm=None)
        if online_bank is not None and "online_bank" in ck:
            online_bank.load_state_dict_cpu(ck["online_bank"], build_quads=False, build_face_strata=True)
        for gid_k, st_v in ck.get("grasp_stats", {}).items():
            grasp_stats[int(gid_k)] = {"ok": float(st_v["ok"]), "strict": float(st_v["strict"])}
        start_round = int(ck["completed_round"]) + 1
        stats_initialized = True
        if online_bank is not None and online_bank.size > 0 and wm is not None:
            online_bank.refresh_epistemic_priorities(wm, latest_round=start_round)
        _prune_metrics_jsonl(metrics_path, keep_before_round=start_round)
        print(f"[RESUME] Resumed {args.mode} (seed={args.seed}) from round {start_round}/{args.rounds}", flush=True)
        if start_round >= int(args.rounds):
            print(f"[RESUME] Already completed all {args.rounds} rounds; exiting cleanly.", flush=True)
            return
    else:
        metrics_path.unlink(missing_ok=True)

    # Validate & load optional warm-start policy BEFORE Round-0 WM pretraining (fail-fast; skipped on --resume)
    loaded_init_policy = False
    if args.init_policy and start_round == 0:
        init_pi_p = _resolve(args.init_policy)
        if not init_pi_p.is_file():
            raise FileNotFoundError(f"--init-policy checkpoint not found: {init_pi_p}")
        ck_pi = torch.load(init_pi_p, map_location="cpu", weights_only=True)
        if not isinstance(ck_pi, dict) or not isinstance(ck_pi.get("policy"), dict):
            raise ValueError(f"--init-policy checkpoint missing valid 'policy' state_dict: {init_pi_p}")
        if "policy_type" not in ck_pi:
            raise ValueError(f"--init-policy checkpoint missing required 'policy_type' metadata: {init_pi_p}")
        ck_pt = str(ck_pi["policy_type"]).lower()
        if ck_pt != policy_type:
            raise ValueError(f"--init-policy policy_type={ck_pt!r} != expected {policy_type!r}")
        if policy_type == "gru":
            raw_h = ck_pi.get("gru_hidden")
            if isinstance(raw_h, bool) or not isinstance(raw_h, int) or raw_h != int(args.gru_hidden):
                raise ValueError(f"--init-policy gru_hidden={raw_h!r} != expected {int(args.gru_hidden)}")
        policy.load_state_dict(ck_pi["policy"], strict=True)
        if not all(bool(torch.isfinite(p).all().item()) for p in policy.parameters()):
            raise ValueError(f"--init-policy contains non-finite parameters: {init_pi_p}")
        if (
            not bool(torch.isfinite(policy.act_scale).all().item())
            or not bool((policy.act_scale > 0.0).all().item())
            or not torch.allclose(policy.act_scale.detach().cpu(), torch.tensor(ACT_SCALE, dtype=torch.float32))
        ):
            raise ValueError(f"--init-policy has invalid or mismatched act_scale: {init_pi_p}")
        if policy_type == "gru":
            mu_chk, sd_chk = policy.mu, policy.sd
        else:
            mu_chk, sd_chk = policy.enc.mu, policy.enc.sd
        if (not bool(torch.isfinite(mu_chk).all().item())) or (not bool(torch.isfinite(sd_chk).all().item())) or (
            not bool((sd_chk > 0.0).all().item())
        ):
            raise ValueError(f"--init-policy has non-finite or non-positive normalization stats: {init_pi_p}")
        loaded_init_policy = True
        print(
            f"[INIT POLICY] Loaded warm-start policy from {init_pi_p} "
            f"(preserving policy mu/sd, init_std={math.exp(init_ls):.3f})",
            flush=True,
        )

    critic_warmup_rounds = (
        (1 if (is_modelfree and bool(args.init_policy)) else 0)
        if int(args.critic_warmup_rounds) < 0
        else int(args.critic_warmup_rounds)
    )

    need_pool = not freeze_wm
    pool = mp.get_context("spawn").Pool(int(args.workers)) if need_pool else None
    gmon = GPUMonitor(interval_s=0.5)
    gmon.start()
    t_all = time.time()
    completed_ok = False

    try:
        # Round-0 World Model initialization / pretraining
        if wm is not None and start_round == 0:
            t_r0 = time.time()
            if args.init_wm:
                init_p = _resolve(args.init_wm)
                bundle = torch.load(init_p, map_location="cpu", weights_only=True)
                if bundle.get("wm_type") != expected_wm_type:
                    raise ValueError(f"--init-wm type {bundle.get('wm_type')!r} != expected {expected_wm_type!r}")
                bundle_gate = bool(bundle.get("cfg", {}).get("use_free_space_gate", True))
                if bundle_gate != use_free_space_gate:
                    raise ValueError(
                        f"--init-wm use_free_space_gate={bundle_gate} conflicts with --no-free-gate={args.no_free_gate}"
                    )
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
            val_nll_r0 = float(wm.score_nll(*val_tensors).mean().item())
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
            )
            _atomic_torch_save(wm.state_dict_bundle(), out_dir / "wm_r0.pt")
            print(
                f"[R0 WM] mode={args.mode} seed={args.seed} val_nll={val_nll_r0:.4f} "
                f"drop_p50={g0_r0['val_dropin_canary'].get('drop_p_enter_p50')} "
                f"steel={g0_r0['val_dropin_canary'].get('steel_p_enter_mean')} "
                f"scrub_ghost15={g0_r0['face_scrub_2mm'].get('ghost_15_rate')} "
                f"v2fast_r4={g0_r0['v2_fast_standoff']['r_4.0mm'].get('ghost_15_rate')} "
                f"({time.time() - t_r0:.1f}s)",
                flush=True,
            )
            _append_jsonl({"stage": "wm_r0", "val_nll": round(val_nll_r0, 4), "info": r0_info, "gate0": g0_r0}, metrics_path)

        # Initialize normalization stats BEFORE Round 0 rollout collection (guaranteeing ratio==1.0 on Round 0)
        if not stats_initialized:
            if wm is not None:
                exp_batch = collect_imagined_rollout(
                    wm,
                    policy,
                    critic,
                    log_std,
                    policy_type,
                    sampler,
                    B=min(512, int(args.ppo_batch)),
                    H=int(args.horizon),
                    rew_cfg=rew_cfg,
                    min_p=float(args.min_p),
                    device=device,
                    explore_random=(not loaded_init_policy),
                    log_std_max=log_std_max,
                )
                obs_flat = exp_batch["obs"].reshape(-1, exp_batch["obs"].shape[-1])
                priv_flat = exp_batch["priv"].reshape(-1, PRIV_DIM)
                if not loaded_init_policy:
                    if policy_type == "gru":
                        policy.set_stats(obs_flat)
                    else:
                        policy.enc.set_stats(obs_flat)
                critic.set_stats(obs_flat, priv_flat)
            else:
                # Model-Free PPO: fixed physical-unit scales (or preserve warm-start BC policy mu/sd)
                with torch.no_grad():
                    priv_mu_t = torch.tensor(MF_PRIV_MU, dtype=torch.float32, device=device)
                    priv_sd_t = torch.tensor(MF_PRIV_SD, dtype=torch.float32, device=device)
                    if loaded_init_policy:
                        obs_mu_t = policy.mu.detach().clone()
                        obs_sd_t = policy.sd.detach().clone()
                    else:
                        obs_mu_t = torch.tensor(MF_OBS_MU, dtype=torch.float32, device=device)
                        obs_sd_t = torch.tensor(MF_OBS_SD, dtype=torch.float32, device=device)
                        policy.mu.copy_(obs_mu_t)
                        policy.sd.copy_(obs_sd_t)
                    critic.obs_mu.copy_(obs_mu_t)
                    critic.obs_sd.copy_(obs_sd_t)
                    critic.priv_mu.copy_(priv_mu_t)
                    critic.priv_sd.copy_(priv_sd_t)
            stats_initialized = True

        cfg_meta = vars(args).copy()
        cfg_meta["protocol"] = "dreamin_v2_cadfree"
        cfg_meta["eps_sampler"] = eps_sampler.describe()
        cfg_meta["act_scale_mm"] = [float(v) for v in ACT_SCALE]
        cfg_meta["box_mm"] = [float(v) for v in BOX]
        cfg_meta["rot_lever_mm"] = float(ROT_LEVER_MM)
        cfg_meta["xg0_axial_mm"] = float(XG0_AXIAL_MM)
        cfg_meta["use_free_space_gate"] = bool(use_free_space_gate)
        cfg_meta["min_fr_mm"] = float(min_fr_mm)
        cfg_meta["free_space_gate_mm"] = float(FREE_SPACE_GATE_MM)
        cfg_meta["fixed_grasp"] = {
            "pitch_deg": FIXED_GRASP_PITCH_DEG,
            "pos_m": FIXED_GRASP_POS_M,
            "pitch_jitter_deg": GRASP_PITCH_JITTER_DEG,
            "pos_jitter_m": GRASP_POS_JITTER_M,
        }
        cfg_meta["anchor_fit"] = anchor_fit_info
        if is_cat and wm is not None:
            cfg_meta["symlog_bins_max_abs"] = [round(float(v), 4) for v in wm.bins[:, -1].detach().cpu().numpy()]
        cfg_meta["u_cap_range_mm"] = [U_CAP_MIN, U_CAP_MAX]
        cfg_meta["priv_dim"] = PRIV_DIM
        cfg_meta["init_log_std_eff"] = round(float(init_ls), 6)
        cfg_meta["max_std_eff"] = round(float(args.max_std), 6)
        cfg_meta["target_kl_eff"] = round(float(args.target_kl), 6)
        cfg_meta["grasp_stats_decay_eff"] = round(float(args.grasp_stats_decay), 6)
        cfg_meta["zero_offline"] = bool(zero_offline)
        cfg_meta["critic_warmup_rounds_eff"] = int(critic_warmup_rounds)
        if start_round == 0 or not (out_dir / "config.json").is_file():
            _atomic_write_json(cfg_meta, out_dir / "config.json")

        for r_idx in range(start_round, int(args.rounds)):
            t_rd = time.time()
            ppo_logs = []

            if is_modelfree:
                real_res = collect_online_real_round(
                    pool,
                    train_list,
                    eps_sampler,
                    policy,
                    policy_type,
                    int(args.gru_hidden),
                    log_std,
                    A_lin,
                    B_lin,
                    grasp_stats,
                    r_idx,
                    int(args.online_eps_per_round),
                    int(args.horizon),
                    int(args.seed),
                    rew_cfg,
                    record_ppo=True,
                    min_fr_mm=min_fr_mm,
                    log_std_max=log_std_max,
                    grasp_stats_decay=float(args.grasp_stats_decay),
                )
                warmup_only = r_idx < critic_warmup_rounds
                if warmup_only:
                    # 4 target-refresh passes x 10 critic epochs with lam=1.0 MC + refreshed PEB terminal last_val
                    for _wp in range(4):
                        mf_batch = build_modelfree_ppo_batch(real_res["ppo_trajs"], critic, device)
                        up_info = ppo_update(
                            policy,
                            critic,
                            log_std,
                            opt_pi,
                            opt_v,
                            policy_type,
                            mf_batch,
                            rew_cfg,
                            ppo_epochs=int(args.ppo_epochs),
                            minibatches=int(args.ppo_minibatches),
                            target_kl=float(args.target_kl),
                            update_actor=False,
                            v_epochs=10,
                            log_std_max=log_std_max,
                        )
                    ppo_logs.append(up_info)
                else:
                    mf_batch = build_modelfree_ppo_batch(real_res["ppo_trajs"], critic, device)
                    up_info = ppo_update(
                        policy,
                        critic,
                        log_std,
                        opt_pi,
                        opt_v,
                        policy_type,
                        mf_batch,
                        rew_cfg,
                        ppo_epochs=int(args.ppo_epochs),
                        minibatches=int(args.ppo_minibatches),
                        target_kl=float(args.target_kl),
                        update_actor=True,
                        v_epochs=int(args.ppo_epochs),
                        log_std_max=log_std_max,
                    )
                    ppo_logs.append(up_info)
                # Zero-offline MF-PPO: fit linear free-space anchor ONCE from early isotropic 6-DoF
                # contact-free steps (>=2,000 rows, typically Round 0), then freeze so reward stays stationary
                # and later collinear straight-push free-air steps never degrade (A_lin, B_lin) conditioning.
                anchor_already_fitted = bool(np.any(A_lin != 0.0) or np.any(B_lin != 0.0))
                if zero_offline and (not anchor_already_fitted) and real_res.get("free_trans") is not None:
                    fhx_o, fcmd_o, fdx_o = real_res["free_trans"]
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
                            print(
                                f"[ANCHOR] zero-offline MF-PPO fitted & frozen at R{r_idx:02d} "
                                f"(n={len(free_buf[2])}, max_A={float(np.max(np.abs(A_lin))):.2f}, "
                                f"max_B={float(np.max(np.abs(B_lin))):.2f}, "
                                f"A_diag={[round(float(v), 4) for v in np.diag(A_lin)]}, "
                                f"B_diag={[round(float(v), 4) for v in np.diag(B_lin)]})",
                                flush=True,
                            )
                        else:
                            print(
                                f"[WARN ANCHOR] rejected zero-offline anchor fit at R{r_idx:02d} "
                                f"(finite={bool(np.all(np.isfinite(A_cand)) and np.all(np.isfinite(B_cand)))}, "
                                f"max_A={float(np.max(np.abs(A_cand))):.2f}, max_B={float(np.max(np.abs(B_cand))):.2f})",
                                flush=True,
                            )
                wm_val_nll = None
                wm_up_info = None
                gate0_pol = None
                img_summary = {}
            else:
                if int(args.critic_warmup_rounds) > 0:
                    n_warmup_iters = int(args.ppo_iters) if (r_idx < critic_warmup_rounds) else 0
                elif int(args.critic_warmup_rounds) == 0:
                    n_warmup_iters = 0
                else:
                    # Auto (-1): up to 4 Round-0 critic-only imagined iters when --init-policy loaded,
                    # always leaving at least 1 actor update when ppo_iters >= 1.
                    n_warmup_iters = (
                        min(4, max(0, min(int(args.ppo_iters) - 1, max(2, int(args.ppo_iters) // 3))))
                        if (r_idx == 0 and loaded_init_policy)
                        else 0
                    )
                for it_idx in range(int(args.ppo_iters)):
                    ib = collect_imagined_rollout(
                        wm,
                        policy,
                        critic,
                        log_std,
                        policy_type,
                        sampler,
                        B=int(args.ppo_batch),
                        H=int(args.horizon),
                        rew_cfg=rew_cfg,
                        min_p=float(args.min_p),
                        device=device,
                        explore_random=False,
                        log_std_max=log_std_max,
                    )
                    is_wu_iter = it_idx < n_warmup_iters
                    up_info = ppo_update(
                        policy,
                        critic,
                        log_std,
                        opt_pi,
                        opt_v,
                        policy_type,
                        ib,
                        rew_cfg,
                        ppo_epochs=int(args.ppo_epochs),
                        minibatches=int(args.ppo_minibatches),
                        target_kl=float(args.target_kl),
                        update_actor=(not is_wu_iter),
                        v_epochs=(max(12, int(args.ppo_epochs) * 3) if is_wu_iter else int(args.ppo_epochs)),
                        log_std_max=log_std_max,
                    )
                    up_info["img_strict"] = round(float(ib["strict_rate"].item()), 4)
                    up_info["img_clean15"] = round(float(ib["clean_strict_15"].item()), 4)
                    up_info["img_ghost15"] = round(float(ib["ghost_15"].item()), 4)
                    up_info["img_ret"] = round(float(ib["mean_ret"].item()), 2)
                    ppo_logs.append(up_info)

                img_summary = {
                    "img_strict_last": ppo_logs[-1]["img_strict"],
                    "img_clean15_last": ppo_logs[-1]["img_clean15"],
                    "img_ghost15_last": ppo_logs[-1]["img_ghost15"],
                    "img_ret_last": ppo_logs[-1]["img_ret"],
                }

                online_free_rmse = None
                online_dx_clamp_frac = None
                if not freeze_wm:
                    real_res = collect_online_real_round(
                        pool,
                        train_list,
                        eps_sampler,
                        policy,
                        policy_type,
                        int(args.gru_hidden),
                        log_std,
                        A_lin,
                        B_lin,
                        grasp_stats,
                        r_idx,
                        int(args.online_eps_per_round),
                        int(args.horizon),
                        int(args.seed),
                        rew_cfg,
                        record_ppo=False,
                        min_fr_mm=min_fr_mm,
                        log_std_max=log_std_max,
                        grasp_stats_decay=float(args.grasp_stats_decay),
                    )
                    if real_res["trans"] is not None:
                        hx_o, hxc_o, cmd_o, cd_o, pn_o, dx_o = real_res["trans"]
                        if is_cat:
                            b_max = wm.bins[:, -1].detach().cpu().numpy()[None, :]
                            online_dx_clamp_frac = [
                                round(float(v), 5) for v in (np.abs(dx_o) > b_max).mean(axis=0)
                            ]
                        online_bank.push_np(
                            hx_o,
                            hxc_o,
                            cmd_o,
                            cd_o,
                            pn_o,
                            dx_o,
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
                        online_free_rmse = [
                            round(float(v), 4) for v in np.sqrt(((fdx_o - fl_o) ** 2).mean(axis=0))
                        ]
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
                    if online_bank.size > 0:
                        online_bank.refresh_epistemic_priorities(wm, latest_round=r_idx + 1)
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
                    )
                else:
                    real_res = {
                        "attempted": 0,
                        "place_fails": 0,
                        "fallback_places": 0,
                        "ok": 0,
                        "strict_rate": None,
                        "det_strict_rate": None,
                        "by_port": {},
                        "errors": [],
                    }
                    wm_up_info = {"frozen": True}

                wm_val_nll = round(float(wm.score_nll(*val_tensors).mean().item()), 4)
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
                )
                if not freeze_wm:
                    # Save post-round-(r_idx+1) WM without overwriting pure offline `wm_r0.pt`!
                    _atomic_torch_save(wm.state_dict_bundle(), out_dir / f"wm_r{r_idx + 1}.pt")

            # Save deployment-only blind policy checkpoint (ZERO critic weights!)
            deploy_ck = {
                "protocol": "dreamin_v2_cadfree",
                "policy": {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()},
                "policy_type": policy_type,
                "gru_hidden": int(args.gru_hidden) if policy_type == "gru" else 0,
                "mode": args.mode,
                "seed": int(args.seed),
                "min_p": float(args.min_p),
                "horizon": int(args.horizon),
                "round": int(r_idx),
                "train_real_strict": real_res["strict_rate"],
                "train_real_det_strict": real_res["det_strict_rate"],
            }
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
                    "fallback_places": real_res.get("fallback_places", 0),
                    "strict_rate": real_res["strict_rate"],
                    "det_strict_rate": real_res["det_strict_rate"],
                    "by_port": real_res["by_port"],
                    "n_errors": len(real_res["errors"]),
                    "errors": real_res["errors"][:10],
                },
                "wm_val_nll": wm_val_nll,
                "wm_up": wm_up_info,
                "online_free_resid_rmse_mm": None if is_modelfree else online_free_rmse,
                "online_dx_clamp_frac": None if is_modelfree else online_dx_clamp_frac,
                "online_bank_size": int(online_bank.size) if online_bank is not None else 0,
                "gate0_actor": gate0_pol["policies"]["actor"] if gate0_pol is not None else None,
                "gate0_scrub_ghost15": gate0_pol["face_scrub_2mm"]["ghost_15_rate"] if gate0_pol is not None else None,
            }
            # Log metrics BEFORE committing train_state.pt so a crash can never skip a metrics row
            _append_jsonl(rec_log, metrics_path)

            full_state = {
                "protocol": "dreamin_v2_cadfree",
                "mode": args.mode,
                "seed": int(args.seed),
                "min_p": float(args.min_p),
                "horizon": int(args.horizon),
                "completed_round": int(r_idx),
                "policy": deploy_ck["policy"],
                "critic": {k: v.detach().cpu().clone() for k, v in critic.state_dict().items()},
                "log_std": log_std.detach().cpu().clone(),
                "opt_pi": opt_pi.state_dict(),
                "opt_v": opt_v.state_dict(),
                "grasp_stats": {str(k): v for k, v in grasp_stats.items()},
                "A_lin": torch.from_numpy(A_lin.copy()),
                "B_lin": torch.from_numpy(B_lin.copy()),
            }
            if wm is not None:
                full_state["wm_bundle"] = wm.state_dict_bundle()
            if online_bank is not None:
                full_state["online_bank"] = online_bank.state_dict_cpu()
            if free_buf is not None:
                full_state["free_buf"] = {
                    "hx": torch.from_numpy(free_buf[0].copy()),
                    "cmd": torch.from_numpy(free_buf[1].copy()),
                    "dx": torch.from_numpy(free_buf[2].copy()),
                }
            _atomic_torch_save(full_state, state_path)

            print(
                f"[R{r_idx:02d}/{args.rounds - 1:02d}] mode={args.mode} s={args.seed} "
                f"real_st={real_res['strict_rate']} det_st={real_res['det_strict_rate']} "
                f"ok={real_res['ok']}/{real_res['attempted']} err={len(real_res['errors'])} "
                f"img_st={img_summary.get('img_strict_last')} ghost15={img_summary.get('img_ghost15_last')} "
                f"wm_nll={wm_val_nll} std={ppo_logs[-1]['std_mean']} kl={ppo_logs[-1]['kl']} ks={int(ppo_logs[-1]['kl_stop'])} ({time.time() - t_rd:.1f}s)",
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
