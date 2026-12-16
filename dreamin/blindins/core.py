"""Core blind insertion constants, reward, and shared utilities.

DreamIn v2 (0-CAD, far start, larger step, 240 steps):
  - Rotation coordinates use a FIXED port-agnostic lever `ROT_LEVER_MM = 17.0` (rotation vector x 17 mm)
    everywhere (offline data, WM, policy obs, reward tilt check, live 0-CAD eval), because the deployed
    system never knows the true pin length of an unseen connector.
  - `ACT_SCALE`, `BOX` enlarged for 15-21 mm free-space approach and 0-5 mm lateral search.

Frames and privilege:
  x    hand pose relative to the true inserted pose H* of the episode's grasp
       (6D: translation mm; rotation = rotation vector x ROT_LEVER_MM, mm).
  g    the pose estimate given to the policy (e.g., from wrist D405 camera);
       eps = pose of H* relative to g (6D mm), so g sits at -eps in the H* frame.
  x_g  the pose part of what the policy sees: x_g = x + eps (100% blind to H*). HIST is the world-model history length
       (not a policy frame stack).
  obs  policy observation per step (HANDOFF 12.1): [x_g (6), W_obs (6)], W_obs = noisy Bota wrench (Fx, Fy, Fz, Mx,
       My, Mz) in the tool frame at the end of the previous step: W_obs = W + b_ep + n_t (sim / robot: W = W_true;
       imagination: W = the WM's noise-free W_hat, `imagined_w_obs`), n_t ~ N(0, diag(sigma_F^2 I3, sigma_M^2 I3)),
       sigma_F ~ U[0.1, 0.4] N and the offset b_ep drawn per episode (`sample_wrench_sensor`, constants of
       piper_sim.cell). The critic's observation part stays x_g (OBS_DIM).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
import subprocess
import threading

import numpy as np
import torch

from piper_sim.cell import BOTA_OFFSET_F_N, BOTA_OFFSET_M_NM, BOTA_SIGMA_M_PER_F
from piper_sim.cell import (SIM17, BOTA_SIGMA_F_RANGE_S17, BOTA_SIGMA_MXY_RANGE_S17,  # HANDOFF 17-P
                            BOTA_SIGMA_MZ_RANGE_S17)

HIST = 8                      # world-model history buffer length (hist_x / hist_xc hold HIST + 1 poses)
ACT_SCALE = np.array([0.9, 0.9, 0.9, 0.08, 0.08, 0.08], np.float32)  # mm per step (PiPER: 0.9 mm, Handoff 1.2;
# the 3-D translation norm <= 0.9 mm is applied by action_limits.limit_action_* in the environment step)
BOX = np.array([55.0, 14.0, 14.0, 3.0, 3.0, 3.0], np.float32)       # mm box around g (v2)
U_CAP = 2.0
NOISE_STD = 0.1
OBS_DIM = 6                   # x_g = x + eps: pose part of the policy observation and the critic's observation
W_DIM = 6                     # Bota wrench (Fx, Fy, Fz, Mx, My, Mz), tool frame (HANDOFF 12.1)
# HANDOFF 18: the Section 13 per-step peak output, switched by the environment (set before import, inherited by the
# spawned sim workers): PIPER_WM_PEAK=1 -> WM force target / output [W (6), p] with p = per-step noise-free peak stop
# force, imagined force stop max_k (p_hat + n_k) > 14.7 N. Default (unset / 0): HANDOFF 14.1, W (6) only.
WM_PEAK = os.environ.get("PIPER_WM_PEAK", "0") == "1"
WM_F_DIM = W_DIM + (1 if WM_PEAK else 0)   # WM force target / output: W (6) [+ p (HANDOFF 13 / 18)]
WM_EXTRA_DIM = W_DIM          # WM extra input = W_obs_t, the noisy reading at the start of the step (Qingxin 12-15)
TICKS_PER_STEP = 5            # 100 Hz cell ticks per 20 Hz policy step (piper_sim SIM_STEPS_PER_ACTION)
BOTA_SIGMA_F_RANGE = BOTA_SIGMA_F_RANGE_S17 if SIM17 else (0.1, 0.4)  # N, per-episode sigma_F (cell.sample_params)
TILT_RAD_4DEG = math.radians(4.0)  # 4 deg tilt limit in radians (times ROT_LEVER_MM -> mm)
TILT_MM_PER_PIN = TILT_RAD_4DEG    # Back-compat alias

U_PHYS = np.array([3.0, 3.0, 3.0, 0.5, 0.5, 0.5], np.float32)  # mm, physical lead support
V_PHYS = np.array([2.0, 2.0, 2.0, 0.3, 0.3, 0.3], np.float32)  # mm per step, move support

for _const_arr in (ACT_SCALE, BOX, U_PHYS, V_PHYS):
    _const_arr.setflags(write=False)

# ---------------------------------------------------------------------------
# DreamIn v2 protocol constants (single source of truth for train / tune / eval)
# ---------------------------------------------------------------------------
V2_STEPS = 240                    # Blind control horizon (training == evaluation)
ROT_LEVER_MM = 17.0               # Fixed port-agnostic rotation lever (rotvec x 17 mm), ZERO per-port CAD
EPS_LAT_RADIUS_MM = 5.0           # Training lateral offset disk radius (area-uniform, 4-quadrant balanced)
# HANDOFF 17-Q / 17-R: the 17-Q wrist-camera marker scatter is a calibration-chain check (lower bound), NOT a pose-
# estimate accuracy; 17-R withdrew it as the training law. Kept only for one secondary evaluation line. PIPER_EPS17=1 (read at import,
# inherited by spawned workers) replaces the area-uniform disk by independent N(0, 1.5^2) per lateral axis, redrawn
# beyond EPS_LAT_RADIUS_MM (cap), 4-quadrant balance kept. Default off = the disk, bit-identical.
EPS17 = os.environ.get("PIPER_EPS17", "0") == "1"
EPS_LAT_SIGMA_MM = 1.5
EPS_LAT_LAW = "gauss" if EPS17 else "disk"
EPS_AX_MM = 1.5                   # Training axial offset half-range (covers +-1 mm grasp jitter + camera plane noise)
EPS_ROT_MM = 0.75                 # Training rotation offset 3D-norm max at ROT_LEVER (~2.53 deg; covers real max ~2.3 deg)
# PiPER episode start box in g (Handoff 1.2): axial U[-35, -25] mm, lateral U[-2, 2] mm each, rotation 0
XG0_AX_RANGE_MM = (-35.0, -25.0)
XG0_LAT_HALF_MM = 2.0
FREE_SPACE_GATE_MM = 4.0          # face_rel < -gate => contact-free; WM uses linear free-space kinematics


def _as_cloned_act_scale(act_scale) -> torch.Tensor:
    src = ACT_SCALE if act_scale is None else act_scale
    t = (
        src.detach().to(device="cpu", dtype=torch.float32).clone()
        if isinstance(src, torch.Tensor)
        else torch.tensor(np.asarray(src, dtype=np.float32), dtype=torch.float32)
    )
    if t.shape != (6,) or not bool(torch.isfinite(t).all().item()) or not bool((t > 0).all().item()):
        raise ValueError(f"act_scale must be finite positive (6,), got shape={tuple(t.shape)}")
    return t


@dataclass
class RewardCfg:
    """O(1) reward scale: |x| is tens of mm, so weights keep per-step R in ~[-3, 1].

    `w_f` (HANDOFF 10.2): per-step force cost per N of |F| (noise-free contact force magnitude at the end of the
    step); `reward` is the v2 term, the trainer subtracts w_f * |F|."""

    w_p: float = 0.05
    w_r: float = 0.025
    bonus: float = 1.0
    w_c: float = 0.0025
    w_f: float = 0.02
    stop_pen: float = 1.0   # HANDOFF 14: cell-stop terminal = r_T/(1-gamma) - stop_pen/(1-gamma)
    # HANDOFF 16-R (switch, default off = the old reward bit-identical): position term = error to the insertion
    # pose P_in + depth: -w_e * e_in - w_d * |d|, e_in = sqrt(max(d - d_in, 0)^2 + lat^2), d = -x[0] depth left (mm),
    # lat = |x[1:3]|, d_in = depth left at P_in: "tips_1mm" = L - 1 mm (provisional default) or "half" = L / 2
    insert_pose: bool = False
    w_e: float = 0.05
    w_d: float = 0.05
    entry_depth: str = "tips_1mm"
    gamma: float = 0.99
    lam: float = 0.95


def strict_pose(x: torch.Tensor, pin_mm: torch.Tensor) -> torch.Tensor:
    """Registered criterion: depth < 1.25 mm, lateral < 2 mm, tilt < 4 deg.

    v2: rotation dims are rotvec x ROT_LEVER_MM, so the tilt threshold uses ROT_LEVER_MM; `pin_mm` is kept
    only for batch-shape validation (callers pass the true pin length, which is used elsewhere for face_rel).
    """
    if x.shape[-1] != 6:
        raise ValueError(f"strict_pose expects x[..., 6], got {tuple(x.shape)}")
    try:
        b_shape = torch.broadcast_shapes(x.shape[:-1], pin_mm.shape)
    except RuntimeError as exc:
        raise ValueError(
            f"Incompatible shapes in strict_pose: x={tuple(x.shape)}, pin_mm={tuple(pin_mm.shape)}"
        ) from exc
    if b_shape != x.shape[:-1]:
        raise ValueError(
            f"pin_mm shape {tuple(pin_mm.shape)} would expand batch shape {tuple(x.shape[:-1])} to {tuple(b_shape)}"
        )
    return (
        (x[..., 0].abs() < 1.25)
        & (torch.linalg.norm(x[..., 1:3], dim=-1) < 2.0)
        & (torch.linalg.norm(x[..., 3:], dim=-1) < TILT_MM_PER_PIN * float(ROT_LEVER_MM))
    )


ENTRY_DEPTHS = ("tips_1mm", "half")


def insertion_depth(pin_mm, entry_depth: str):
    """HANDOFF 16-R: depth left d_in at the insertion pose P_in (aligned at the hole mouth, pin tips just inside)."""
    if entry_depth == "tips_1mm":
        return pin_mm - 1.0
    if entry_depth == "half":
        return pin_mm / 2.0
    raise ValueError(f"entry_depth must be one of {ENTRY_DEPTHS}, got {entry_depth!r}")


def reward(x: torch.Tensor, r_pred: torch.Tensor, pin_mm: torch.Tensor, cfg: RewardCfg) -> torch.Tensor:
    if cfg.insert_pose:   # HANDOFF 16-R: error to the insertion pose + depth
        if not torch.is_tensor(pin_mm):
            pin_mm = torch.as_tensor(pin_mm, dtype=x.dtype, device=x.device)
        d = -x[..., 0]
        d_in = insertion_depth(pin_mm, cfg.entry_depth)
        e_in = torch.sqrt(torch.clamp(d - d_in, min=0.0) ** 2 + (x[..., 1] ** 2 + x[..., 2] ** 2))
        return (
            -cfg.w_e * e_in
            - cfg.w_d * d.abs()   # |d| = d over the physical range (d >= 0); no gain for an imagined over-insertion
            - cfg.w_r * torch.linalg.norm(x[..., 3:], dim=-1)
            + cfg.bonus * strict_pose(x, pin_mm).float()
            - cfg.w_c * torch.linalg.norm(r_pred, dim=-1)
        )
    return (
        -cfg.w_p * torch.linalg.norm(x[..., :3], dim=-1)
        - cfg.w_r * torch.linalg.norm(x[..., 3:], dim=-1)
        + cfg.bonus * strict_pose(x, pin_mm).float()
        - cfg.w_c * torch.linalg.norm(r_pred, dim=-1)
    )


def sample_wrench_sensor(B: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-episode Bota sensor model of the cell (HANDOFF 12.1): returns (sigma (B, 6), b_ep (B, 6)).

    sigma = (sigma_F x3, sigma_M x3) with sigma_F ~ U[0.1, 0.4] N and sigma_M = BOTA_SIGMA_M_PER_F * sigma_F; b_ep =
    constant offset, force U[-BOTA_OFFSET_F_N, BOTA_OFFSET_F_N] N and torque U[-BOTA_OFFSET_M_NM, BOTA_OFFSET_M_NM] N m
    per axis (same law as piper_sim.cell.sample_params / PiperCell.wrench)."""
    lo, hi = BOTA_SIGMA_F_RANGE
    B = int(B)
    sf = lo + (hi - lo) * torch.rand((B, 1), dtype=torch.float32, device=device)
    if SIM17:   # HANDOFF 17-P: torque noise drawn on its own (x, y one draw; z its own), as cell.sample_params
        u = torch.rand((B, 2), dtype=torch.float32, device=device)
        mxy = BOTA_SIGMA_MXY_RANGE_S17[0] + (BOTA_SIGMA_MXY_RANGE_S17[1] - BOTA_SIGMA_MXY_RANGE_S17[0]) * u[:, :1]
        mz = BOTA_SIGMA_MZ_RANGE_S17[0] + (BOTA_SIGMA_MZ_RANGE_S17[1] - BOTA_SIGMA_MZ_RANGE_S17[0]) * u[:, 1:]
        sigma = torch.cat([sf.expand(B, 3), mxy, mxy, mz], dim=-1)
    else:
        sigma = torch.cat([sf.expand(B, 3), (float(BOTA_SIGMA_M_PER_F) * sf).expand(B, 3)], dim=-1)
    half = torch.tensor([BOTA_OFFSET_F_N] * 3 + [BOTA_OFFSET_M_NM] * 3, dtype=torch.float32, device=device)
    b_ep = (2.0 * torch.rand((B, W_DIM), dtype=torch.float32, device=device) - 1.0) * half
    return sigma, b_ep


# WM wrench loss / target scale floor (DECISIONS 25): mean sigma_F of U[0.1, 0.4] = 0.25 N for the force channels and
# 0.25 N x BOTA_SIGMA_M_PER_F for the torque channels, so channels far below the sensor noise are not blown up.
# HANDOFF 17-P: with PIPER_SIM17=1 the floor follows the new noise law (mean sigma per channel: 0.19 N; 0.0155,
# 0.0155, 0.00185 N m), as DECISIONS 25 defines it.
_F_FLOOR = 0.5 * sum(BOTA_SIGMA_F_RANGE)
_M_FLOOR = ([0.5 * sum(BOTA_SIGMA_MXY_RANGE_S17)] * 2 + [0.5 * sum(BOTA_SIGMA_MZ_RANGE_S17)]) if SIM17 else \
    [0.25 * BOTA_SIGMA_M_PER_F] * 3
W_SCALE_FLOOR = np.array([_F_FLOOR] * 3 + _M_FLOOR + ([_F_FLOOR] if WM_PEAK else []), np.float32)
W_SCALE_FLOOR.setflags(write=False)


def wrench_scales(w_true: np.ndarray, w_obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel scales of the offline pool (HANDOFF 12.1, DECISIONS 25): w_scale (6,) = max(std(W_true),
    W_SCALE_FLOOR) (WM loss / target scale), w_obs_scale (6,) = std(W_obs) (policy obs scale)."""
    wt = np.asarray(w_true, np.float64).reshape(-1, WM_F_DIM)
    wo = np.asarray(w_obs, np.float64).reshape(-1, W_DIM)
    if len(wt) < 2 or len(wo) < 2:
        raise ValueError(f"wrench_scales needs >= 2 rows, got {len(wt)} / {len(wo)}")
    w_scale = np.maximum(wt.std(axis=0), W_SCALE_FLOOR).astype(np.float32)
    w_obs_scale = wo.std(axis=0).astype(np.float32)
    if not (np.isfinite(w_obs_scale).all() and (w_obs_scale > 0).all()):
        raise ValueError(f"W_obs std must be finite > 0 per channel, got {w_obs_scale}")
    return w_scale, w_obs_scale


def imagined_w_obs(w_hat: torch.Tensor, sigma: torch.Tensor, b_ep: torch.Tensor) -> torch.Tensor:
    """Imagined wrench reading W_obs = W_hat + b_ep + n, n ~ N(0, diag(sigma^2)) (HANDOFF 12.1), (B, 6).

    `w_hat` (B, 6) is the WM's noise-free wrench (zeros = free air: W_obs_0 = b_ep + n); `sigma`, `b_ep` from
    `sample_wrench_sensor`. Same law as the sim / robot reading W_true + b_ep + n_t."""
    return w_hat + b_ep.to(w_hat.dtype) + torch.randn_like(w_hat) * sigma.to(w_hat.dtype)


def wm_force_target(w_true: np.ndarray, f_peak: np.ndarray | None = None) -> np.ndarray:
    """WM force target, float32: (N, 6) = W_true, the noise-free wrench at the end of the step (HANDOFF 14.1;
    `f_peak` ignored), or with WM_PEAK (HANDOFF 18 = 13) (N, 7) = [W_true (6), p (1)]."""
    w = np.asarray(w_true, np.float32).reshape(-1, W_DIM)
    if not WM_PEAK:
        return w
    if f_peak is None:
        raise ValueError("wm_force_target: PIPER_WM_PEAK=1 needs the per-step peak f_peak")
    p = np.asarray(f_peak, np.float32).reshape(-1, 1)
    if len(w) != len(p):
        raise ValueError(f"wm_force_target: {len(w)} wrench rows vs {len(p)} peak rows")
    return np.concatenate([w, p], axis=1)


def imagined_peak_stop(p_hat: torch.Tensor, sigma: torch.Tensor, b_ep: torch.Tensor,
                       thr: float, ticks: int = TICKS_PER_STEP) -> torch.Tensor:
    """Imagined cell force stop (HANDOFF 13, restored by 18): max_k (p_hat + n_k) > thr over the `ticks` ticks of the
    step, with n_k = the per-tick force noise on the insertion axis: per-episode offset of that axis + N(0, sigma_F^2).
    The insertion axis is tool -z (pressing gives Fz < 0 and F_ax = -Fz >= 0), so the offset term is -b_ep[:, 2].
    p_hat (B,), sigma / b_ep (B, 6) from `sample_wrench_sensor`. Returns (B,) bool."""
    p = p_hat.reshape(-1, 1)
    n = -b_ep[:, 2:3].to(p.dtype) + torch.randn((p.shape[0], int(ticks)), dtype=p.dtype, device=p.device) \
        * sigma[:, 0:1].to(p.dtype)
    return (p + n).amax(dim=-1) > float(thr)


def reading_stops(w_read: torch.Tensor, f_thr: float, m_thr: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The cell's stops tested on a wrench READING (HANDOFF 14.1): (force stop, torque stop), (B,) bool each.
    Force: |F_ax| > f_thr or |F_lat| > f_thr with the insertion axis = tool -z (F_ax = -Fz, F_lat = |(Fx, Fy)|; the
    port axes differ from the tool axes by the small grasp tilt only). Torque: |M| > m_thr (the sim cell tests the norm
    of the torque reading, piper_sim.insertion.advance)."""
    f_ax = -w_read[..., 2]
    f_lat = torch.linalg.norm(w_read[..., 0:2], dim=-1)
    fstop = (f_ax.abs() > float(f_thr)) | (f_lat > float(f_thr))
    tstop = torch.linalg.norm(w_read[..., 3:6], dim=-1) > float(m_thr)
    return fstop, tstop


def tick_reading_stops(w_hat: torch.Tensor, sigma: torch.Tensor, b_ep: torch.Tensor, f_thr: float, m_thr: float,
                       ticks: int = TICKS_PER_STEP) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Imagined cell stops over the `ticks` readings of one step (Qingxin 12-15, amends 14.1): reading_k = W_hat + b_ep
    + n_k (independent noise draws on the same W_hat, like the cell's 5 ticks); force / torque stop if ANY reading
    crosses the limits (`reading_stops`). Returns (force stop (B,), torque stop (B,), the LAST reading (B, 6) = the
    policy's next W_obs and the WM's next input)."""
    fs = torch.zeros(w_hat.shape[:-1], dtype=torch.bool, device=w_hat.device)
    ts = torch.zeros_like(fs)
    w_read = w_hat
    for _ in range(int(ticks)):
        w_read = imagined_w_obs(w_hat, sigma, b_ep)
        f_k, t_k = reading_stops(w_read, f_thr, m_thr)
        fs |= f_k
        ts |= t_k
    return fs, ts, w_read


def assert_test_split_integrity(
    z: dict[str, np.ndarray],
    is_test: np.ndarray,
    split_gids: dict[str, set[int]] | None = None,
) -> None:
    """Verify held-out mask `is_test` (`dev | test`) is 1D bool, matches `z`, and never overlaps active `train` grasps."""
    if not (isinstance(is_test, np.ndarray) and is_test.ndim == 1 and is_test.dtype == np.bool_):
        raise ValueError(
            f"is_test must be 1D bool ndarray, got shape={getattr(is_test, 'shape', None)} dtype={getattr(is_test, 'dtype', None)}"
        )
    if len(is_test) != len(z["traj"]):
        raise ValueError(f"is_test length {len(is_test)} != states {len(z['traj'])}")
    if "grasp" not in z:
        raise KeyError("z must contain 'grasp' array for split integrity verification")
    grasp_arr = z["grasp"]
    if not (isinstance(grasp_arr, np.ndarray) and grasp_arr.ndim == 1 and np.issubdtype(grasp_arr.dtype, np.integer)):
        raise ValueError(
            f"z['grasp'] must be 1D integer ndarray, got shape={getattr(grasp_arr, 'shape', None)} dtype={getattr(grasp_arr, 'dtype', None)}"
        )
    if len(grasp_arr) != len(is_test):
        raise ValueError(f"z['grasp'] length {len(grasp_arr)} != is_test length {len(is_test)}")
    test_g = set(np.unique(grasp_arr[is_test]).tolist())
    train_g = set(np.unique(grasp_arr[~is_test]).tolist())
    if not train_g:
        raise ValueError("Empty training grasp set: all rows were marked held-out!")
    if not test_g.isdisjoint(train_g):
        raise ValueError(f"LEAKAGE VIOLATION: grasp leaked across train/heldout: {sorted(test_g & train_g)}")
    if split_gids is not None:
        from blindins.analysis_common import assert_strictly_train_grasps

        assert_strictly_train_grasps(grasp_arr, is_test, split_gids)


def apply_cmd_limits(
    cmd: torch.Tensor,
    a: torch.Tensor,
    x: torch.Tensor,
    eps: torch.Tensor,
    box: torch.Tensor,
    u_cap: float | torch.Tensor = U_CAP,
) -> torch.Tensor:
    """Exact command update shared across imagination rollouts and live evaluation (`scripts/eval_live_cam.py`)."""
    new_cmd = torch.clamp(cmd + a, -eps - box, -eps + box)
    lead = new_cmd - x
    if isinstance(u_cap, torch.Tensor):
        u_cap_t = u_cap.to(device=lead.device, dtype=lead.dtype)
        if u_cap_t.ndim == 0:
            pass
        elif u_cap_t.ndim == 1:
            u_cap_t = u_cap_t.unsqueeze(-1)
        if u_cap_t.ndim != 0 and u_cap_t.shape not in ((1, 1), (lead.shape[0], 1)):
            raise ValueError(
                f"u_cap tensor must be scalar or have shape ({lead.shape[0]},) / ({lead.shape[0]}, 1), got {tuple(u_cap.shape)}"
            )
        if not bool((torch.isfinite(u_cap_t) & (u_cap_t >= 0.0)).all().item()):
            raise ValueError("u_cap tensor must be finite and >= 0")
        scale = (u_cap_t / lead.norm(dim=-1, keepdim=True).clamp(min=1e-6)).clamp(max=1.0)
    else:
        u_cap_f = float(u_cap)
        if not (math.isfinite(u_cap_f) and u_cap_f >= 0.0):
            raise ValueError(f"u_cap must be finite and >= 0, got {u_cap}")
        scale = (u_cap_f / lead.norm(dim=-1, keepdim=True).clamp(min=1e-6)).clamp(max=1.0)
    return x + lead * scale


class GPUMonitor:
    """Samples nvidia-smi GPU utilization periodically in a background thread."""

    def __init__(self, interval_s: float = 0.25, gpu_index: int | str | None = None):
        self.interval_s = float(interval_s)
        if gpu_index is None:
            vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
            first = vis.split(",")[0].strip() if vis else ""
            self.gpu_target = first if first else "0"
        else:
            self.gpu_target = str(gpu_index).strip()
        self.gpu_index: int | str = int(self.gpu_target) if self.gpu_target.isdigit() else self.gpu_target
        self.samples: list[int] = []
        self.errors = 0
        self.last_error: str | None = None
        self._stop = threading.Event()
        self._started = False
        self._th = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        cmd = [
            "nvidia-smi",
            "-i", self.gpu_target,
            "--query-gpu=utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
        consecutive_errors = 0
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=2.0)
                self.samples.append(int(out.strip().splitlines()[0]))
                consecutive_errors = 0
            except FileNotFoundError as exc:
                self.errors += 1
                self.last_error = f"FileNotFoundError: {exc}"
                break
            except Exception as exc:  # noqa: BLE001
                self.errors += 1
                consecutive_errors += 1
                self.last_error = f"{type(exc).__name__}: {exc}"
                if consecutive_errors >= 5:
                    break
            self._stop.wait(self.interval_s)

    def start(self):
        if not self._started:
            self._started = True
            self._th.start()

    def stop(self) -> dict:
        self._stop.set()
        if self._started and self._th.is_alive():
            self._th.join(timeout=3.0)
        if not self.samples:
            return {
                "gpu_index": self.gpu_index,
                "n": 0,
                "mean": None,
                "p50": None,
                "p90": None,
                "max": None,
                "errors": self.errors,
                "last_error": self.last_error,
            }
        arr = np.asarray(self.samples, dtype=np.float32)
        return {
            "gpu_index": self.gpu_index,
            "n": len(self.samples),
            "mean": round(float(arr.mean()), 1),
            "p50": round(float(np.median(arr)), 1),
            "p90": round(float(np.quantile(arr, 0.9)), 1),
            "max": int(arr.max()),
            "errors": self.errors,
            "last_error": self.last_error,
        }
