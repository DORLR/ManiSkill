"""Core blind insertion constants, memoryless MLP baseline actor, reward, and shared utilities.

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
  x_g  what the policy sees: x_g = x + eps (100% blind to H*).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
import subprocess
import threading

import numpy as np
import torch
import torch.nn as nn

HIST = 8
ACT_SCALE = np.array([0.9, 0.9, 0.9, 0.08, 0.08, 0.08], np.float32)  # mm per step (PiPER: 0.9 mm, Handoff 1.2;
# the 3-D translation norm <= 0.9 mm is applied by contact_rules.limit_action_* in the environment step)
BOX = np.array([55.0, 14.0, 14.0, 3.0, 3.0, 3.0], np.float32)       # mm box around g (v2)
U_CAP = 2.0
NOISE_STD = 0.1
OBS_DIM = HIST * 18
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
L_HOVER_NOM_MM = 20.0             # Constant pin-length envelope used for 0-CAD hover (>= longest pin)
HOVER_GAP_MM = 15.0               # Hover gap beyond L_HOVER_NOM_MM -> true tip gap = 35 - L + eps0 in [13.5, 22.5] mm
APPROACH_GAP_MM = 25.0            # Pre-hover approach waypoint gap (must exceed HOVER_GAP_MM)
XG0_AXIAL_MM = -(L_HOVER_NOM_MM + HOVER_GAP_MM)  # Policy-frame start axial coordinate (-35 mm)
EPS_LAT_RADIUS_MM = 5.0           # Training lateral offset disk radius (area-uniform, 4-quadrant balanced)
EPS_AX_MM = 1.5                   # Training axial offset half-range (covers +-1 mm grasp jitter + camera plane noise)
EPS_ROT_MM = 0.75                 # Training rotation offset 3D-norm max at ROT_LEVER (~2.53 deg; covers real max ~2.3 deg)
# PiPER episode start box in g (Handoff 1.2): axial U[-35, -25] mm, lateral U[-2, 2] mm each, rotation 0
XG0_AX_RANGE_MM = (-35.0, -25.0)
XG0_LAT_HALF_MM = 2.0
FREE_SPACE_GATE_MM = 4.0          # face_rel < -gate => contact-free; WM uses linear free-space kinematics
# Fixed, repeatable grasp (environment's narrow-pitch band center + fixed grasp position) + small jitter
FIXED_GRASP_PITCH_DEG = -35.0
FIXED_GRASP_POS_M = -0.020
GRASP_PITCH_JITTER_DEG = 2.0
GRASP_POS_JITTER_M = 0.001


def convert_rot_to_lever(arr: np.ndarray, pin_mm: np.ndarray) -> np.ndarray:
    """Rescale rotation dims of `(N, 6)` rows stored as rotvec x true pin length into rotvec x ROT_LEVER_MM."""
    a = np.asarray(arr, dtype=np.float32)
    p = np.asarray(pin_mm, dtype=np.float32)
    if a.ndim != 2 or a.shape[1] != 6 or p.shape != (a.shape[0],):
        raise ValueError(f"convert_rot_to_lever expects arr=(N, 6), pin=(N,), got {a.shape}, {p.shape}")
    if not (np.all(np.isfinite(p)) and np.all(p > 1.0)):
        raise ValueError("convert_rot_to_lever requires finite pin_mm > 1 mm")
    out = a.copy()
    out[:, 3:] = out[:, 3:] * (float(ROT_LEVER_MM) / p)[:, None]
    return out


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


def mlp(d_in: int, widths: list[int], d_out: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = int(d_in)
    for w in widths:
        layers += [nn.Linear(d, int(w)), nn.SiLU()]
        d = int(w)
    layers.append(nn.Linear(d, int(d_out)))
    return nn.Sequential(*layers)


class Normed(nn.Module):
    def __init__(self, d_in: int, widths: list[int], d_out: int):
        super().__init__()
        self.net = mlp(d_in, widths, d_out)
        self.register_buffer("mu", torch.zeros(int(d_in)))
        self.register_buffer("sd", torch.ones(int(d_in)))

    def set_stats(self, X: torch.Tensor):
        if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] != self.mu.shape[0]:
            raise ValueError(f"Normed.set_stats expects (N>=2, {self.mu.shape[0]}), got {tuple(X.shape)}")
        if not bool(torch.isfinite(X).all().item()):
            raise ValueError("Non-finite values in Normed.set_stats")
        self.mu.copy_(X.mean(0))
        sd = X.std(0)
        self.sd.copy_(torch.where(sd < 1e-2, torch.ones_like(sd), sd))

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        return self.net((f - self.mu) / self.sd)


class MLPPolicy(nn.Module):
    """Memoryless 8-frame blind MLP policy ablation (identical blind interface, zero recurrent state)."""

    def __init__(self, act_scale=None, noise_std: float = NOISE_STD):
        super().__init__()
        self.enc = Normed(OBS_DIM, [256], 128)
        self.act_head = mlp(128, [128], 6)
        self.register_buffer("act_scale", _as_cloned_act_scale(act_scale))
        self.noise_std = float(noise_std)
        self.last_pre: torch.Tensor | None = None

    def act(self, obs: torch.Tensor, noise: bool = True):
        if obs.ndim != 2 or obs.shape[1] != OBS_DIM:
            raise ValueError(f"MLPPolicy expects (B, {OBS_DIM}), got {tuple(obs.shape)}")
        h = torch.nn.functional.silu(self.enc(obs))
        pre = self.act_head(h)
        a = torch.tanh(pre) * self.act_scale
        if noise:
            a = a + self.noise_std * self.act_scale * torch.randn_like(a)
        self.last_pre = pre
        return a, h


Policy = MLPPolicy


@dataclass
class RewardCfg:
    """O(1) reward scale: |x| is tens of mm, so weights keep per-step R in ~[-3, 1]."""

    w_p: float = 0.05
    w_r: float = 0.025
    bonus: float = 1.0
    w_c: float = 0.0025
    gamma: float = 0.99
    lam: float = 0.95
    # PiPER (Handoff 2.1/2.2, defaults per Section 5): on the step that ends the episode by success add
    # bonus x (remaining steps to the horizon) ("remaining") or nothing ("none"); retreat penalty per step in which
    # rule 2 overrides the action (0.0 = off).
    terminal_bonus: str = "remaining"
    retreat_penalty: float = 0.0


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


def reward(x: torch.Tensor, r_pred: torch.Tensor, pin_mm: torch.Tensor, cfg: RewardCfg) -> torch.Tensor:
    return (
        -cfg.w_p * torch.linalg.norm(x[..., :3], dim=-1)
        - cfg.w_r * torch.linalg.norm(x[..., 3:], dim=-1)
        + cfg.bonus * strict_pose(x, pin_mm).float()
        - cfg.w_c * torch.linalg.norm(r_pred, dim=-1)
    )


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


def build_causal_start_obs(hist_x: torch.Tensor, hist_xc: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
    """Build exact live-eval-aligned initial observation stack of shape (B, HIST, 18)."""
    if hist_x.ndim != 3 or hist_x.shape[1] != HIST + 1 or hist_x.shape[2] != 6:
        raise ValueError(f"hist_x must have shape (B, {HIST + 1}, 6), got {tuple(hist_x.shape)}")
    if hist_xc.shape != hist_x.shape:
        raise ValueError(f"hist_xc shape {tuple(hist_xc.shape)} != hist_x shape {tuple(hist_x.shape)}")
    if eps.shape != (hist_x.shape[0], 6):
        raise ValueError(f"eps must have shape ({hist_x.shape[0]}, 6), got {tuple(eps.shape)}")
    x_win = hist_x[:, 1:, :]
    xc_exec = hist_xc[:, 1:, :]
    xc_prev = hist_xc[:, :-1, :]
    xg = x_win + eps[:, None, :]
    ug = xc_exec - x_win
    da = xc_exec - xc_prev
    return torch.cat([xg, ug, da], dim=-1)


def clone_state_dict(obj):
    """Deep-clone nested ManiSkill `get_state_dict()` payloads (tensors, ndarrays, dicts, lists)."""
    if isinstance(obj, dict):
        return {k: clone_state_dict(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clone_state_dict(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(clone_state_dict(v) for v in obj)
    if isinstance(obj, torch.Tensor):
        return obj.detach().clone()
    if isinstance(obj, np.ndarray):
        return obj.copy()
    return obj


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
