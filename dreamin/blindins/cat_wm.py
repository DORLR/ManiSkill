"""Unified Pure-Markov 13D (PiPER port; v2 was 19D) Categorical Autoregressive ResMLP World Model Ensemble (blind_insertion).

Design verified via adversarial 2-agent design prosecution, controlled ablations & top-venue literature:
  - Pure Markov 13D quasi-static contact state-action input `[x(6), face_rel(1), u_now(6)] (+ optional extra width, 0 in production; v2 had cond(6))`:
    eliminates the 36D `(moves_3, hist_u_3)` Causal Confusion / Copycat Shortcut (de Haan et al.,
    NeurIPS 2019; Wen et al., NeurIPS 2020) that simultaneously caused offline steel-wall ghosting
    (copying free-space v0=+0.5 through r=2.0mm steel) and online faceplate hole-sealing (copying
    v0=0.0 across open holes).
  - Unified Pre-LN Residual MLP trunk (SimBa / BRO style: Lee et al., ICLR 2025; Nauman et al.,
    NeurIPS 2024) — NO hand-defined experts, NO high-frequency Fourier aliasing on x.
  - 6-step intra-step causal autoregressive categorical heads p(dx_d | h, dx_{<d}) ordered
    [axial x, lat y, lat z, rot rx, ry, rz] (Janner et al., NeurIPS 2021) — exact joint 6D
    contact density, zero chimera transitions, 100% parallel teacher-forced in training.
  - Per-DoF symmetric non-uniform symlog bin grids (K=101, exact center bin b_50 = 0.000) with
    exact physical-space Two-Hot Cross-Entropy (DreamerV3; Hafner et al., Nature 2025) — puts
    100.0% Dirac mass on exact 0.000 mm rigid steel stops while preserving sub-0.01 mm precision.
  - 1-step teacher-forcing CE + tiny GNS pose noise (Sanchez-Gonzalez et al., ICML 2020) — exact
    anti-correlated (+eps, -eps) perturbation on (x, u_now = cmd - x) matching rollout drift.
  - Ensemble of E=5 members with independent per-member minibatch sampling, Product-of-Experts logit
    averaging + Min-p-filtered mode sampling & un-truncated local 3-bin expectation decoding.
  - Wrench output (HANDOFF 12.1): one small MSE regression head on the shared trunk predicts W (6), the noise-free
    Bota wrench (Fx, Fy, Fz, Mx, My, Mz) in the tool frame at the end of the step, normalised per channel by `w_scale`
    (6,) (std per channel of the offline pool, set by `set_force_stats`, stored in the bundle).
  - Strictly input-only anti-hole-erosion online replay (outer-ring lat>=1.3mm face_strata +
    input-only JS0(X) epistemic priority + Shrink-and-Perturb keep=0.98; Ash & Adams, NeurIPS 2020).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from blindins.action_limits import limit_action_t

from blindins.core import (
    BOX,
    FREE_SPACE_GATE_MM,
    ROT_LEVER_MM,
    RewardCfg,
    U_CAP,
    U_PHYS,
    V_PHYS,
    apply_cmd_limits,
    W_DIM,
    WM_F_DIM,
    assert_test_split_integrity,
    imagined_w_obs,
    reward,
    sample_wrench_sensor,
    strict_pose,
    wm_force_target,
)

# Pure-Markov 13D input features per transition (zero copycat history shortcut!):
#   x(6) + face_rel(1) + u_now(6) = 13 (v2: + cond(6) = 19)
# PiPER port (Handoff 1.4): the 6-D port/grasp `cond` is removed. The former cond slot is an optional "extra"
# input of width `extra_dim` (0 in every training run -> 13-D input [x(6), face_rel(1), u_now(6)]; 18 only for the
# Handoff 2.3 measurement with the last 3 executed command leads). Callers pass (N, extra_dim) tensors as `cond`.
CAT_WM_BASE_DIM = 6 + 1 + 6
CAT_WM_IN_DIM = CAT_WM_BASE_DIM
CAT_WM_FEATURE_MODE = "markov13"


def check_w_scale(w_scale, where: str = "w_scale", dim: int = W_DIM) -> torch.Tensor:
    """Per-channel scale (HANDOFF 12.1 / 13): (dim,) finite > 0 (6 = W_obs scale, 7 = WM target [W, p] scale),
    returned as a float32 CPU tensor."""
    if w_scale is None:
        raise ValueError(f"{where}: no wrench scale w_scale")
    t = torch.as_tensor(w_scale).detach().to(device="cpu", dtype=torch.float32).clone()
    if t.shape != (int(dim),) or not bool(torch.isfinite(t).all().item()) or not bool((t > 0).all().item()):
        raise ValueError(f"{where}: wrench scale must be finite > 0 with shape ({int(dim)},), got {w_scale!r}")
    return t


def wm_feature_mode(extra_dim: int) -> str:
    return CAT_WM_FEATURE_MODE if int(extra_dim) == 0 else f"{CAT_WM_FEATURE_MODE}+x{int(extra_dim)}"
# Feature clamp for u_now: keeps full +/-3.0mm offline pos range AND un-blindfolds rot leads up to U_CAP=2.0mm
CAT_WM_U_FEAT_CAP = np.array([3.0, 3.0, 3.0, float(U_CAP), float(U_CAP), float(U_CAP)], dtype=np.float32)
CAT_WM_U_FEAT_CAP.setflags(write=False)


def _resolve_device(device: torch.device | str) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def _fork_cuda_devices(dev: torch.device) -> list[int]:
    _ = dev
    if torch.cuda.is_available():
        return list(range(torch.cuda.device_count()))
    return []


def workspace_mask_np(x: np.ndarray, pin_mm: np.ndarray, min_fr_mm: float = -12.0) -> np.ndarray:
    """Reject fell-off-table outliers for the neural contact WM (v2 lateral BOX 14 + 2 mm margin; default fr >= -12 mm
    keeps near-contact & contact transitions while far free space fr < -FREE_SPACE_GATE_MM uses the linear gate;
    PiPER passes min_fr_mm=-40.0 (no free-space gate, Handoff 1.4) so the neural WM trains on all free-space rows too)."""
    fr = x[:, 0] + pin_mm
    lat = np.linalg.norm(x[:, 1:3], axis=-1)
    return (
        (lat <= 16.0)
        & (fr >= float(min_fr_mm))
        & (x[:, 0] <= 5.0)
        & np.all(np.isfinite(x), axis=-1)
        & np.isfinite(pin_mm)
    )


def build_symlog_bins(
    dx_nt: np.ndarray,
    n_bins: int = 101,
    pos_floor: float = 1.0,
    rot_floor: float = 0.08,
    scale_frac: float = 0.10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build per-DoF symmetric non-uniform symlog bin grids (6, n_bins) with exact 0.0 center bin.

    Returns (bins (6, K), symlog_s (6,), symlog_alpha (6,)), calibrated strictly from non-test `dx_nt`.
    """
    if not (n_bins >= 11 and n_bins % 2 == 1):
        raise ValueError(f"n_bins must be odd >= 11, got {n_bins}")
    if not (dx_nt.ndim == 2 and dx_nt.shape[1] == 6 and len(dx_nt) >= 100):
        raise ValueError(f"dx_nt must have shape (N>=100, 6), got {dx_nt.shape}")
    if not bool(np.all(np.isfinite(dx_nt))):
        raise ValueError("dx_nt contains non-finite values")
    if not (
        math.isfinite(pos_floor) and pos_floor > 0.0
        and math.isfinite(rot_floor) and rot_floor > 0.0
        and math.isfinite(scale_frac) and scale_frac > 0.0
    ):
        raise ValueError(f"pos_floor, rot_floor, and scale_frac must be finite > 0, got {(pos_floor, rot_floor, scale_frac)}")
    u = np.linspace(-1.0, 1.0, n_bins, dtype=np.float64)
    bins = np.zeros((6, n_bins), dtype=np.float32)
    symlog_s = np.zeros((6,), dtype=np.float32)
    symlog_alpha = np.zeros((6,), dtype=np.float32)
    for d in range(6):
        p9995 = float(np.percentile(np.abs(dx_nt[:, d]), 99.95))
        floor_d = pos_floor if d < 3 else rot_floor
        M_d = max(1.25 * p9995, floor_d)
        s_d = max(scale_frac * M_d, 1e-4)
        alpha_d = math.log(1.0 + M_d / s_d)
        grid = np.sign(u) * s_d * (np.exp(alpha_d * np.abs(u)) - 1.0)
        grid[n_bins // 2] = 0.0  # Exact rigid-stop Dirac center bin
        bins[d] = grid.astype(np.float32)
        symlog_s[d] = float(s_d)
        symlog_alpha[d] = float(alpha_d)
    return bins, symlog_s, symlog_alpha


def two_hot_encode(y: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    """Exact physical-space Two-Hot encoding on sorted per-DoF non-uniform bins.

    Args:
        y: (B, 6) physical displacement targets
        bins: (6, K) strictly increasing per-DoF bin centers with bins[:, K//2] == 0.0
    Returns:
        q: (B, 6, K) probability targets summing to 1.0 along K, with exact Dirac mass at bin centers.
    """
    if not (y.ndim == 2 and y.shape[1] == 6 and bins.ndim == 2 and bins.shape[0] == 6):
        raise ValueError(f"two_hot_encode expects y=(B,6) and bins=(6,K), got y={tuple(y.shape)}, bins={tuple(bins.shape)}")
    B = y.shape[0]
    K = bins.shape[1]
    if K < 2:
        raise ValueError(f"two_hot_encode requires K >= 2 bins, got {K}")
    y = y.to(dtype=torch.float32)
    bins = bins.to(device=y.device, dtype=torch.float32)
    q = torch.zeros((B, 6, K), dtype=torch.float32, device=y.device)
    if B == 0:
        return q
    for d in range(6):
        bd = bins[d]  # (K,)
        yd = torch.clamp(y[:, d], min=bd[0], max=bd[-1])
        # Right index in [1, K-1] such that bd[lo] <= yd <= bd[hi]
        hi = torch.searchsorted(bd, yd, right=False).clamp(1, K - 1)
        lo = hi - 1
        blo = bd[lo]
        bhi = bd[hi]
        w_hi = ((yd - blo) / (bhi - blo).clamp(min=1e-12)).clamp(0.0, 1.0)
        w_lo = 1.0 - w_hi
        q[:, d, :].scatter_add_(1, lo[:, None], w_lo[:, None])
        q[:, d, :].scatter_add_(1, hi[:, None], w_hi[:, None])
    return q


def fit_free_space_anchor(
    hist_x: np.ndarray,
    cmd: np.ndarray,
    dx: np.ndarray,
    u_phys: np.ndarray = U_PHYS,
    v_phys: np.ndarray = V_PHYS,
    ridge: float = 1e-3,
    pin_mm: np.ndarray | None = None,
    min_rows: int = 200,
    block_diag_if_unexcited: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit linear free-space anchor (A_lin, B_lin) on non-test data (reward r_pred + v2 free-space WM gate).

    v2:
      - When `pin_mm` is given, fits ONLY contact-free rows (`fr_cur < -FREE_SPACE_GATE_MM` and `fr_nxt < -1.0`).
      - Uses scale-invariant standardized ridge (`ridge * N` in z-scored feature units).
      - When rotation inputs are unexcited (`std < 0.008 mm`, e.g. offline v1 data), decouples translation and
        rotation into independent 3x3 blocks so tiny rotation noise cannot create spurious cross-coupling.
    """
    if hist_x.ndim != 3 or hist_x.shape[0] < 1 or hist_x.shape[1] < 2 or hist_x.shape[2] != 6:
        raise ValueError(f"fit_free_space_anchor expects hist_x=(N>=1, T>=2, 6), got {hist_x.shape}")
    if not (np.all(np.isfinite(hist_x)) and np.all(np.isfinite(cmd)) and np.all(np.isfinite(dx))):
        raise ValueError("fit_free_space_anchor received non-finite inputs")
    if pin_mm is not None:
        pin_arr = np.asarray(pin_mm, dtype=np.float64)
        if pin_arr.shape != (hist_x.shape[0],):
            raise ValueError(f"pin_mm must have shape ({hist_x.shape[0]},), got {pin_arr.shape}")
        fr_cur = hist_x[:, -1, 0].astype(np.float64) + pin_arr
        fr_nxt = fr_cur + dx[:, 0].astype(np.float64)
        keep = (fr_cur < -float(FREE_SPACE_GATE_MM)) & (fr_nxt < -1.0)
        if int(keep.sum()) < int(min_rows):
            raise RuntimeError(f"Too few contact-free transitions for free-space anchor fit: {int(keep.sum())} < {min_rows}")
        hist_x, cmd, dx = hist_x[keep], cmd[keep], dx[keep]
    x = hist_x[:, -1]
    u = np.clip(cmd - x, -u_phys, u_phys).astype(np.float64)
    v = np.clip(hist_x[:, -1] - hist_x[:, -2], -v_phys, v_phys).astype(np.float64)
    Y = dx.astype(np.float64)
    N = float(len(Y))
    reg_eff = max(float(ridge) * N, 1e-2)

    def _fit_std(X_sub: np.ndarray, Y_sub: np.ndarray) -> np.ndarray:
        sc = np.maximum(X_sub.std(axis=0), 1e-3)
        Xs = X_sub / sc
        Ws = np.linalg.solve(Xs.T @ Xs + reg_eff * np.eye(X_sub.shape[1], dtype=np.float64), Xs.T @ Y_sub)
        return Ws / sc[:, None]

    rot_unexcited = bool(u[:, 3:].std(axis=0).min() < 0.008 or v[:, 3:].std(axis=0).min() < 0.008)
    if block_diag_if_unexcited and rot_unexcited:
        A_lin = np.zeros((6, 6), dtype=np.float32)
        B_lin = np.zeros((6, 6), dtype=np.float32)
        Wt = _fit_std(np.concatenate([u[:, :3], v[:, :3]], axis=1), Y[:, :3])
        Wr = _fit_std(np.concatenate([u[:, 3:], v[:, 3:]], axis=1), Y[:, 3:])
        A_lin[:3, :3], B_lin[:3, :3] = Wt[:3, :].T.astype(np.float32), Wt[3:, :].T.astype(np.float32)
        A_lin[3:, 3:], B_lin[3:, 3:] = Wr[:3, :].T.astype(np.float32), Wr[3:, :].T.astype(np.float32)
        return A_lin, B_lin

    W = _fit_std(np.concatenate([u, v], axis=1), Y)  # (12, 6)
    A_lin = W[:6, :].T.astype(np.float32)  # (6, 6)
    B_lin = W[6:, :].T.astype(np.float32)  # (6, 6)
    return A_lin, B_lin


class PreLNResBlock(nn.Module):
    """SimBa/BRO-style Pre-LN Residual MLP block (smooth piecewise geometry, zero Fourier ringing)."""

    def __init__(self, width: int):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.fc2(F.silu(self.fc1(self.norm(h))))


class CatARWorldModel(nn.Module):
    """Single unified Pre-LN ResMLP trunk + 6 causal intra-step autoregressive categorical heads + wrench head."""

    def __init__(
        self,
        width: int = 512,
        depth: int = 4,
        head_hidden: int = 128,
        n_bins: int = 101,
        in_dim: int = CAT_WM_IN_DIM,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.width = int(width)
        self.depth = int(depth)
        self.head_hidden = int(head_hidden)
        self.n_bins = int(n_bins)

        self.in_proj = nn.Linear(self.in_dim, width)
        self.blocks = nn.ModuleList([PreLNResBlock(width) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(width)
        # 6 tiny causal autoregressive heads ordered [axial x, lat y, lat z, rot rx, ry, rz]
        self.ar_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(width + d, head_hidden),
                    nn.SiLU(),
                    nn.Linear(head_hidden, n_bins),
                )
                for d in range(6)
            ]
        )
        # Small regression head on the shared trunk: W_{t+1} / w_scale (6 channels)
        self.force_head = nn.Sequential(nn.Linear(width, head_hidden), nn.SiLU(), nn.Linear(head_hidden, WM_F_DIM))

    def force_norm(self, h: torch.Tensor) -> torch.Tensor:
        """Normalised wrench prediction (B, 6) from trunk features `h`."""
        return self.force_head(h)

    def encode_trunk(self, feat_norm: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(feat_norm)
        for blk in self.blocks:
            h = blk(h)
        return self.out_norm(h)

    def logits_teacher_forced(self, feat_norm: torch.Tensor, dx_norm_tgt: torch.Tensor) -> torch.Tensor:
        """Parallel teacher-forced forward over all 6 causal heads -> (B, 6, K)."""
        return self._logits_from_trunk(self.encode_trunk(feat_norm), dx_norm_tgt)

    def _logits_from_trunk(self, h: torch.Tensor, dx_norm_tgt: torch.Tensor) -> torch.Tensor:
        outs = []
        for d in range(6):
            inp = h if d == 0 else torch.cat([h, dx_norm_tgt[:, :d]], dim=-1)
            outs.append(self.ar_heads[d](inp))
        return torch.stack(outs, dim=1)

    def logits_and_force(self, feat_norm: torch.Tensor, dx_norm_tgt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Teacher-forced logits (B, 6, K) and normalised wrench (B, 6) from one trunk pass."""
        h = self.encode_trunk(feat_norm)
        return self._logits_from_trunk(h, dx_norm_tgt), self.force_norm(h)


class CatARWorldModelEnsemble(nn.Module):
    """Ensemble of E unified CatARWorldModel members with PoE logit averaging & Min-p local-3-bin decode."""

    def __init__(
        self,
        bins: np.ndarray | torch.Tensor,
        symlog_s: np.ndarray | torch.Tensor,
        symlog_alpha: np.ndarray | torch.Tensor,
        A_lin: np.ndarray | torch.Tensor,
        B_lin: np.ndarray | torch.Tensor,
        n_members: int = 5,
        width: int = 512,
        depth: int = 4,
        head_hidden: int = 128,
        seed: int = 0,
        default_min_p: float = 0.15,
        use_free_space_gate: bool = False,
        extra_dim: int = 0,
    ):
        super().__init__()
        bins_t = torch.as_tensor(bins, dtype=torch.float32).detach().cpu().clone()
        s_t = torch.as_tensor(symlog_s, dtype=torch.float32).detach().cpu().clone()
        a_t = torch.as_tensor(symlog_alpha, dtype=torch.float32).detach().cpu().clone()
        a_lin_t = torch.as_tensor(A_lin, dtype=torch.float32).detach().cpu().clone()
        b_lin_t = torch.as_tensor(B_lin, dtype=torch.float32).detach().cpu().clone()
        if int(n_members) < 1:
            raise ValueError(f"n_members must be >= 1, got {n_members}")
        if not (
            bins_t.ndim == 2
            and bins_t.shape[0] == 6
            and bins_t.shape[1] >= 3
            and bins_t.shape[1] % 2 == 1
            and bool(torch.isfinite(bins_t).all().item())
            and bool((bins_t[:, 1:] > bins_t[:, :-1]).all().item())
        ):
            raise ValueError(f"bins must be finite strictly increasing (6, odd K>=3), got {tuple(bins_t.shape)}")
        if not (
            s_t.shape == (6,)
            and a_t.shape == (6,)
            and bool(torch.isfinite(s_t).all().item())
            and bool(torch.isfinite(a_t).all().item())
            and bool((s_t > 0.0).all().item())
            and bool((a_t > 0.0).all().item())
        ):
            raise ValueError("symlog_s and symlog_alpha must be finite positive (6,) vectors")
        if a_lin_t.shape != (6, 6) or b_lin_t.shape != (6, 6) or not (
            bool(torch.isfinite(a_lin_t).all().item()) and bool(torch.isfinite(b_lin_t).all().item())
        ):
            raise ValueError("A_lin and B_lin must be finite (6, 6) matrices")
        if not (math.isfinite(float(default_min_p)) and float(default_min_p) > 0.0):
            raise ValueError(f"default_min_p must be finite > 0, got {default_min_p}")
        if use_free_space_gate:
            raise ValueError("PiPER port: the free-space linear law is removed (Handoff 1.4); use_free_space_gate must be False")
        self.extra_dim = int(extra_dim)
        self.in_dim = int(CAT_WM_BASE_DIM) + self.extra_dim
        self.feature_mode = wm_feature_mode(self.extra_dim)
        self.n_members = int(n_members)
        self.width = int(width)
        self.depth = int(depth)
        self.head_hidden = int(head_hidden)
        self.n_bins = int(bins_t.shape[1])
        self.default_min_p = float(default_min_p)
        self.use_free_space_gate = bool(use_free_space_gate)

        members = []
        fork_devs = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        for m in range(self.n_members):
            # Reproducible independent member initialization without mutating global CPU/CUDA RNG
            with torch.random.fork_rng(devices=fork_devs):
                torch.manual_seed(int(seed) + 1009 * m)
                members.append(
                    CatARWorldModel(
                        width=width,
                        depth=depth,
                        head_hidden=head_hidden,
                        n_bins=self.n_bins,
                        in_dim=self.in_dim,
                    )
                )
        self.members = nn.ModuleList(members)

        self.register_buffer("mu", torch.zeros(self.in_dim, dtype=torch.float32))
        self.register_buffer("sd", torch.ones(self.in_dim, dtype=torch.float32))
        self.register_buffer("bins", bins_t)
        self.register_buffer("symlog_s", s_t)
        self.register_buffer("symlog_alpha", a_t)
        self.register_buffer("bin_idx", torch.arange(self.n_bins, dtype=torch.int64))
        # Per-channel wrench scale (N, N m); 0 = not set yet (set_force_stats must be called before training).
        self.register_buffer("w_scale", torch.zeros(WM_F_DIM, dtype=torch.float32))
        # Per-channel std of the noisy reading W_obs (policy observation scale, DECISIONS 25)
        self.register_buffer("w_obs_scale", torch.zeros(W_DIM, dtype=torch.float32))
        self.register_buffer("u_feat_cap", torch.tensor(CAT_WM_U_FEAT_CAP, dtype=torch.float32))
        self.register_buffer("u_phys", torch.tensor(U_PHYS, dtype=torch.float32))
        self.register_buffer("v_phys", torch.tensor(V_PHYS, dtype=torch.float32))
        self.register_buffer("A_lin", a_lin_t)
        self.register_buffer("B_lin", b_lin_t)

    def inv_symlog(self, dx: torch.Tensor) -> torch.Tensor:
        """Exact inverse symlog coordinate in [-1, 1] matching per-DoF bin spacing (strong AR conditioning)."""
        return (torch.sign(dx) * torch.log1p(dx.abs() / self.symlog_s) / self.symlog_alpha).clamp(-1.0, 1.0)

    def _pack_from_x(
        self,
        x: torch.Tensor,
        cmd: torch.Tensor,
        cond: torch.Tensor,
        pin: torch.Tensor,
    ) -> torch.Tensor:
        face_rel = (x[:, 0] + pin).unsqueeze(-1)
        u_now = torch.clamp(cmd - x, -self.u_feat_cap, self.u_feat_cap)
        return torch.cat([x, face_rel, u_now, cond], dim=-1)

    def pack_features(
        self,
        hist_x: torch.Tensor,
        hist_xc: torch.Tensor | None,
        cmd: torch.Tensor,
        cond: torch.Tensor,
        pin: torch.Tensor,
    ) -> torch.Tensor:
        """Pack exact Pure-Markov 13D feature vector `[x(6), face_rel(1), u_now(6)] (+ optional extra width, 0 in production; v2 had cond(6))`.

        `hist_x[:, -1]` is the current 6D pose x[t]; past frames and `hist_xc` are intentionally
        excluded from the WM trunk to prevent Causal Confusion / Copycat Shortcuts while keeping
        the caller interface unified with `r_pred` computation.
        """
        return self._pack_from_x(hist_x[:, -1], cmd, cond, pin)

    @torch.no_grad()
    def set_input_stats(
        self,
        hist_x: torch.Tensor,
        hist_xc: torch.Tensor | None,
        cmd: torch.Tensor,
        cond: torch.Tensor,
        pin: torch.Tensor,
    ):
        feat = self.pack_features(hist_x, hist_xc, cmd, cond, pin)
        if not (feat.shape[0] >= 2 and feat.shape[1] == self.in_dim):
            raise ValueError(f"Expected (N>=2, {self.in_dim}) features, got {tuple(feat.shape)}")
        if not bool(torch.isfinite(feat).all().item()):
            raise ValueError("Non-finite values in CatARWorldModelEnsemble.set_input_stats")
        self.mu.copy_(feat.mean(dim=0))
        sd = feat.std(dim=0)
        self.sd.copy_(torch.where(sd < 1e-2, torch.ones_like(sd), sd))

    @torch.no_grad()
    def set_force_stats(self, w_scale, w_obs_scale) -> None:
        """Set the per-channel scales (w_scale (7,) for [W, p], w_obs_scale (6,)) (N, N m) of the offline pool (HANDOFF 12.1, DECISIONS 25): `w_scale`
        = WM loss / target scale (max(std W_true, noise floor)), `w_obs_scale` = std of the noisy reading W_obs (the
        policy's observation scale, stored here so it travels with the bundle)."""
        self.w_scale.copy_(check_w_scale(w_scale, where="w_scale", dim=WM_F_DIM))
        self.w_obs_scale.copy_(check_w_scale(w_obs_scale, where="w_obs_scale"))

    def _check_force_stats(self) -> None:
        for name in ("w_scale", "w_obs_scale"):
            t = getattr(self, name)
            if not (bool(torch.isfinite(t).all().item()) and bool((t > 0).all().item())):
                raise RuntimeError(f"{name} not set: call set_force_stats(w_scale, w_obs_scale) before training or "
                                   f"using the wrench output")

    @torch.no_grad()
    def update_free_space_anchor(self, A_lin: np.ndarray, B_lin: np.ndarray) -> None:
        """Update free-space linear anchor buffers in-place (keeps device/dtype and state_dict synchronized)."""
        A_t = torch.as_tensor(A_lin, dtype=self.A_lin.dtype, device=self.A_lin.device)
        B_t = torch.as_tensor(B_lin, dtype=self.B_lin.dtype, device=self.B_lin.device)
        if A_t.shape != (6, 6) or B_t.shape != (6, 6) or not (bool(torch.isfinite(A_t).all()) and bool(torch.isfinite(B_t).all())):
            raise ValueError(f"Invalid (A_lin, B_lin) shapes/values: {tuple(A_t.shape)}, {tuple(B_t.shape)}")
        self.A_lin.copy_(A_t)
        self.B_lin.copy_(B_t)

    def _norm_feat(
        self,
        hist_x: torch.Tensor,
        hist_xc: torch.Tensor | None,
        cmd: torch.Tensor,
        cond: torch.Tensor,
        pin: torch.Tensor,
    ) -> torch.Tensor:
        return (self.pack_features(hist_x, hist_xc, cmd, cond, pin) - self.mu) / self.sd

    def _norm_from_x(
        self,
        x: torch.Tensor,
        cmd: torch.Tensor,
        cond: torch.Tensor,
        pin: torch.Tensor,
    ) -> torch.Tensor:
        return (self._pack_from_x(x, cmd, cond, pin) - self.mu) / self.sd

    def loss_batch(
        self,
        hist_x: torch.Tensor,
        hist_xc: torch.Tensor,
        cmd: torch.Tensor,
        cond: torch.Tensor,
        pin: torch.Tensor,
        dx_tgt: torch.Tensor,
        f_tgt: torch.Tensor,
        noise_pos: float = 0.01,
        noise_rot: float = 0.001,
        z_loss_coef: float = 1e-4,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """1-step teacher-forcing Two-Hot CE + independent per-member GNS pose noise + PaLM z-loss + wrench MSE."""
        self._check_force_stats()
        if hist_x.shape[0] < 1:
            raise ValueError("loss_batch requires batch size B >= 1")
        use_noise = noise_pos > 0.0 or noise_rot > 0.0
        x_cur = hist_x[:, -1]
        n_scale = (
            torch.tensor(
                [noise_pos, noise_pos, noise_pos, noise_rot, noise_rot, noise_rot],
                dtype=x_cur.dtype,
                device=x_cur.device,
            )
            if use_noise
            else None
        )
        dx_norm_tgt = self.inv_symlog(dx_tgt)
        q_tgt = two_hot_encode(dx_tgt, self.bins)  # (B, 6, K)
        f_norm = f_tgt / self.w_scale

        ce_total = torch.zeros((), device=x_cur.device)
        z_total = torch.zeros((), device=x_cur.device)
        f_total = torch.zeros((), device=x_cur.device)
        feat_clean = None if use_noise else self._norm_from_x(x_cur, cmd, cond, pin)
        for mem in self.members:
            # Independent per-member pose noise creates physically matched (+eps, -eps) on (x, u_now)
            feat_n = (
                self._norm_from_x(x_cur + torch.randn_like(x_cur) * n_scale, cmd, cond, pin)
                if use_noise
                else feat_clean
            )
            logits, f_pred = mem.logits_and_force(feat_n, dx_norm_tgt)  # (B, 6, K), (B, 6)
            lse = torch.logsumexp(logits, dim=-1)
            log_p = logits - lse.unsqueeze(-1)
            ce_m = -(q_tgt * log_p).sum(dim=-1).mean()
            # Exact PaLM z-loss (Chowdhery et al., JMLR 2023): anchors log Z without damping peak sharpness
            z_m = (lse ** 2).mean()
            ce_total = ce_total + ce_m
            z_total = z_total + z_m
            f_total = f_total + (f_pred - f_norm).pow(2).mean()

        ce_mean = ce_total / float(self.n_members)
        z_mean = z_total / float(self.n_members)
        f_mean = f_total / float(self.n_members)
        loss = ce_mean + float(z_loss_coef) * z_mean + f_mean
        return loss, {"ce": float(ce_mean.detach().item()), "z": float(z_mean.detach().item()),
                      "f_mse": float(f_mean.detach().item())}

    def loss_member_batches(
        self,
        member_batches: list[tuple[torch.Tensor, ...]],
        noise_pos: float = 0.01,
        noise_rot: float = 0.001,
        z_loss_coef: float = 1e-4,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """1-step teacher-forcing Two-Hot CE with independent per-member minibatches & GNS pose noise, plus MSE of
        the wrench head on W / w_scale (per channel). Each batch is the 7-tuple (hx, hxc, cmd, cond, pin, dx, f) of
        `TransitionBank.sample`.

        Feeding each member an independently sampled minibatch preserves genuine epistemic diversity
        for both PoE boundary sharpening and input-only JS0(X) replay prioritization (PETS, NeurIPS 2018).
        """
        self._check_force_stats()
        if len(member_batches) != self.n_members:
            raise ValueError(f"Expected {self.n_members} member batches, got {len(member_batches)}")
        use_noise = noise_pos > 0.0 or noise_rot > 0.0
        dev = self.bins.device
        ce_total = torch.zeros((), device=dev)
        z_total = torch.zeros((), device=dev)
        f_total = torch.zeros((), device=dev)
        for mem, (hx, _hxc, cmd, cond, pin, dx_tgt, f_tgt) in zip(self.members, member_batches):
            if hx.shape[0] < 1:
                raise ValueError("loss_member_batches requires batch size B >= 1 per member")
            dx_norm_tgt = self.inv_symlog(dx_tgt)
            q_tgt = two_hot_encode(dx_tgt, self.bins)
            x_cur = hx[:, -1]
            if use_noise:
                n_scale = torch.tensor(
                    [noise_pos, noise_pos, noise_pos, noise_rot, noise_rot, noise_rot],
                    dtype=x_cur.dtype,
                    device=x_cur.device,
                )
                x_in = x_cur + torch.randn_like(x_cur) * n_scale
            else:
                x_in = x_cur
            feat_n = self._norm_from_x(x_in, cmd, cond, pin)
            logits, f_pred = mem.logits_and_force(feat_n, dx_norm_tgt)
            lse = torch.logsumexp(logits, dim=-1)
            log_p = logits - lse.unsqueeze(-1)
            ce_m = -(q_tgt * log_p).sum(dim=-1).mean()
            z_m = (lse ** 2).mean()
            ce_total = ce_total + ce_m
            z_total = z_total + z_m
            f_total = f_total + (f_pred - f_tgt / self.w_scale).pow(2).mean()

        ce_mean = ce_total / float(self.n_members)
        z_mean = z_total / float(self.n_members)
        f_mean = f_total / float(self.n_members)
        loss = ce_mean + float(z_loss_coef) * z_mean + f_mean
        return loss, {"ce": float(ce_mean.detach().item()), "z": float(z_mean.detach().item()),
                      "f_mse": float(f_mean.detach().item())}

    @torch.no_grad()
    def score_js0(
        self,
        hist_x: torch.Tensor,
        hist_xc: torch.Tensor,
        cmd: torch.Tensor,
        cond: torch.Tensor,
        pin: torch.Tensor,
        chunk: int = 4096,
    ) -> torch.Tensor:
        """Pure input-only ensemble Jensen-Shannon divergence JS0(X) on axial dim-0 probabilities.

        Depends STRICTLY on input covariates X (zero dependence on outcome dx_tgt), making it
        mathematically unbiased for conditional density P(Y | X) when used for replay prioritization.
        """
        if int(chunk) < 1:
            raise ValueError(f"chunk must be >= 1, got {chunk}")
        was_train = self.training
        self.eval()
        try:
            N = hist_x.shape[0]
            out = torch.empty((N,), dtype=hist_x.dtype, device=hist_x.device)
            if N == 0:
                return out
            for s in range(0, N, int(chunk)):
                e = min(N, s + int(chunk))
                feat_n = self._norm_feat(hist_x[s:e], hist_xc[s:e], cmd[s:e], cond[s:e], pin[s:e])
                p_list = [F.softmax(mem.ar_heads[0](mem.encode_trunk(feat_n)), dim=-1) for mem in self.members]
                p_stack = torch.stack(p_list, dim=0)  # (E, B, K)
                p_mean = p_stack.mean(dim=0)  # (B, K)
                js = (
                    p_stack * (torch.log(p_stack.clamp(min=1e-8)) - torch.log(p_mean.clamp(min=1e-8)))
                ).sum(dim=-1).mean(dim=0)
                out[s:e] = js.clamp(min=0.0)
            return out
        finally:
            if was_train:
                self.train()

    @torch.no_grad()
    def score_nll(
        self,
        hist_x: torch.Tensor,
        hist_xc: torch.Tensor,
        cmd: torch.Tensor,
        cond: torch.Tensor,
        pin: torch.Tensor,
        dx_tgt: torch.Tensor,
        chunk: int = 4096,
    ) -> torch.Tensor:
        """Per-transition PoE ensemble Two-Hot CE loss for unbiased held-out validation."""
        if int(chunk) < 1:
            raise ValueError(f"chunk must be >= 1, got {chunk}")
        was_train = self.training
        self.eval()
        try:
            N = hist_x.shape[0]
            out = torch.empty((N,), dtype=hist_x.dtype, device=hist_x.device)
            for s in range(0, N, int(chunk)):
                e = min(N, s + int(chunk))
                feat_n = self._norm_feat(hist_x[s:e], hist_xc[s:e], cmd[s:e], cond[s:e], pin[s:e])
                dx_s = dx_tgt[s:e]
                dx_norm_s = self.inv_symlog(dx_s)
                q_s = two_hot_encode(dx_s, self.bins)
                poe_logits = sum(mem.logits_teacher_forced(feat_n, dx_norm_s) for mem in self.members) / float(self.n_members)
                log_p = F.log_softmax(poe_logits, dim=-1)
                out[s:e] = -(q_s * log_p).sum(dim=-1).mean(dim=-1)
            return out
        finally:
            if was_train:
                self.train()

    @torch.no_grad()
    def step(
        self,
        hist_x: torch.Tensor,
        hist_xc: torch.Tensor | None,
        cmd: torch.Tensor,
        cond: torch.Tensor,
        pin: torch.Tensor,
        min_p: float = 0.15,
        return_mi: bool = False,
        return_force: bool = False,
    ):
        """Autoregressive 1-step rollout via PoE logit averaging + Min-p Mode Sampling + Local 3-Bin decode.

        Returns (x_next, r_pred[, mi][, w_next]).

        Args:
            min_p: relative peak threshold in (0, 1]. `min_p >= 1.0` gives deterministic local-3-bin mode;
                   `min_p = 0.15` gives stochastic mode sampling with zero 40-step wall-leak roulette.
            return_mi: if True, also returns `(B,)` epistemic Shannon Mutual Information `H[mean p_m] - mean H[p_m]`
                   (Depeweg et al., ICML 2018), which vanishes on bimodal true holes and spikes on OOD seams.
            return_force: if True, the last returned element is the WM force output [W (6), p (1)] (HANDOFF 13), (B, 7) in
                   N / N m (tool frame), the member mean of the wrench head (the same member pooling as the dx decode).
        """
        if return_force:
            self._check_force_stats()
        if not (math.isfinite(float(min_p)) and float(min_p) > 0.0):
            raise ValueError(f"min_p must be finite > 0, got {min_p}")
        if hist_x.ndim != 3 or hist_x.shape[1] < 2 or hist_x.shape[2] != 6:
            raise ValueError(f"hist_x must have shape (B, T>=2, 6), got {tuple(hist_x.shape)}")
        feat_n = self._norm_feat(hist_x, hist_xc, cmd, cond, pin)
        B = feat_n.shape[0]
        if B == 0:
            empty = torch.empty((0, 6), dtype=feat_n.dtype, device=feat_n.device)
            out = [empty, empty.clone()]
            if return_mi:
                out.append(torch.empty((0,), dtype=feat_n.dtype, device=feat_n.device))
            if return_force:
                out.append(torch.empty((0, WM_F_DIM), dtype=feat_n.dtype, device=feat_n.device))
            return tuple(out)
        hs = [mem.encode_trunk(feat_n) for mem in self.members]

        dx_out = torch.empty((B, 6), dtype=feat_n.dtype, device=feat_n.device)
        dx_norm_so_far = torch.empty((B, 6), dtype=feat_n.dtype, device=feat_n.device)
        mi_acc = torch.zeros((B,), dtype=feat_n.dtype, device=feat_n.device) if return_mi else None
        det = float(min_p) >= 1.0

        for d in range(6):
            mem_logits = torch.stack(
                [
                    mem.ar_heads[d](hs[m] if d == 0 else torch.cat([hs[m], dx_norm_so_far[:, :d]], dim=-1))
                    for m, mem in enumerate(self.members)
                ],
                dim=0,
            )  # (E, B, K)
            logits_d = mem_logits.mean(dim=0)
            p = F.softmax(logits_d, dim=-1)  # (B, K)
            if return_mi:
                mem_p = F.softmax(mem_logits, dim=-1)
                mem_logp = F.log_softmax(mem_logits, dim=-1)
                p_mix = mem_p.mean(dim=0)
                h_mix = -(p_mix * torch.log(p_mix.clamp(min=1e-12))).sum(dim=-1)
                h_mem = -(mem_p * mem_logp).sum(dim=-1).mean(dim=0)
                # Weight axial penetration DoF (d=0) 2x since wall ghosting is primarily axial
                w_d = 2.0 if d == 0 else 0.8
                mi_acc = mi_acc + w_d * (h_mix - h_mem).clamp(min=0.0)

            if det:
                k_star = p.argmax(dim=-1)
            else:
                p_max = p.max(dim=-1, keepdim=True).values
                keep = p >= (float(min_p) * p_max)
                # Always keep argmax to guarantee strictly positive row sum
                k_arg = p.argmax(dim=-1)
                keep.scatter_(1, k_arg[:, None], True)
                p_tilde = p * keep
                p_tilde = p_tilde / p_tilde.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                k_star = torch.multinomial(p_tilde, num_samples=1).squeeze(-1)

            # Un-truncated local 3-bin expectation around k_star (deduplicated at boundary 0 / K-1)
            nbr = (self.bin_idx[None, :] - k_star[:, None]).abs() <= 1
            p_loc = p * nbr
            dx_d = (p_loc * self.bins[d][None, :]).sum(dim=-1) / p_loc.sum(dim=-1).clamp(min=1e-12)
            dx_out[:, d] = dx_d
            dx_norm_so_far[:, d] = (
                torch.sign(dx_d) * torch.log1p(dx_d.abs() / self.symlog_s[d]) / self.symlog_alpha[d]
            ).clamp(-1.0, 1.0)

        x_cur = hist_x[:, -1]
        u_now = torch.clamp(cmd - x_cur, -self.u_phys, self.u_phys)
        v_now = torch.clamp(hist_x[:, -1] - hist_x[:, -2], -self.v_phys, self.v_phys)
        f_lin = u_now @ self.A_lin.T + v_now @ self.B_lin.T
        # v2 free-space kinematic gate: tip >= FREE_SPACE_GATE_MM in front of the board cannot touch anything,
        # so the next state follows the linear free-space tracking model exactly (r_pred = 0, zero epistemic).
        if self.use_free_space_gate:
            free = (x_cur[:, 0] + pin) < -float(FREE_SPACE_GATE_MM)
            dx_out = torch.where(free[:, None], f_lin, dx_out)
        else:
            free = torch.zeros((B,), dtype=torch.bool, device=x_cur.device)
        x_next = x_cur + dx_out
        r_pred = dx_out - f_lin
        out = [x_next, r_pred]
        if return_mi:
            out.append(torch.where(free, torch.zeros_like(mi_acc), mi_acc / 6.0))
        if return_force:
            w_norm = sum(mem.force_norm(hs[m]) for m, mem in enumerate(self.members)) / float(self.n_members)
            out.append(w_norm * self.w_scale)
        return tuple(out)

    @torch.no_grad()
    def predict_force(
        self,
        hist_x: torch.Tensor,
        hist_xc: torch.Tensor | None,
        cmd: torch.Tensor,
        cond: torch.Tensor,
        pin: torch.Tensor,
    ) -> torch.Tensor:
        """Ensemble-mean WM force output [W (6, N / N m, end of step), p (N, per-step peak)] (B, 7) (HANDOFF 13)."""
        self._check_force_stats()
        feat_n = self._norm_feat(hist_x, hist_xc, cmd, cond, pin)
        w_norm = sum(mem.force_norm(mem.encode_trunk(feat_n)) for mem in self.members) / float(self.n_members)
        return w_norm * self.w_scale

    def forward(
        self,
        hist_x: torch.Tensor,
        cmd: torch.Tensor,
        cond: torch.Tensor,
        pin: torch.Tensor,
        min_p: float | None = None,
    ):
        """Unified forward interface returning `(x_next, r_pred)`."""
        return self.step(
            hist_x,
            None,
            cmd,
            cond,
            pin,
            min_p=self.default_min_p if min_p is None else float(min_p),
            return_mi=False,
        )

    @torch.no_grad()
    def shrink_and_perturb(self, keep_frac: float = 0.98, seed: int = 0):
        """Ash & Adams (NeurIPS 2020) Shrink-and-Perturb to prevent plasticity loss on online retrain."""
        if not (0.0 < keep_frac <= 1.0):
            raise ValueError(f"keep_frac must be in (0, 1], got {keep_frac}")
        fork_devs = _fork_cuda_devices(self.mu.device)
        for m, mem in enumerate(self.members):
            with torch.random.fork_rng(devices=fork_devs):
                torch.manual_seed(int(seed) + 7919 * m)
                fresh = CatARWorldModel(
                    width=self.width,
                    depth=self.depth,
                    head_hidden=self.head_hidden,
                    n_bins=self.n_bins,
                    in_dim=self.in_dim,
                ).to(self.mu.device)
            for p, pf in zip(mem.parameters(), fresh.parameters()):
                p.mul_(keep_frac).add_(pf, alpha=1.0 - keep_frac)

    def state_dict_bundle(self) -> dict:
        """Pure CPU tensor bundle (100% compatible with torch.load(weights_only=True))."""
        return {
            "wm_type": "cat_ar_resmlp_ens",
            "cfg": {
                "feature_mode": self.feature_mode,
                "in_dim": self.in_dim,
                "n_members": self.n_members,
                "width": self.width,
                "depth": self.depth,
                "head_hidden": self.head_hidden,
                "n_bins": self.n_bins,
                "default_min_p": float(self.default_min_p),
                "use_free_space_gate": bool(self.use_free_space_gate),
                "extra_dim": int(self.extra_dim),
            },
            "state_dict": {k: v.detach().cpu().clone() for k, v in self.state_dict().items()},
        }

    @classmethod
    def from_bundle(cls, bundle: dict, device: torch.device | str = "cuda") -> "CatARWorldModelEnsemble":
        if bundle.get("wm_type") != "cat_ar_resmlp_ens":
            raise ValueError(f"Unexpected wm_type: {bundle.get('wm_type')!r}")
        cfg = bundle["cfg"]
        _xd = int(cfg.get("extra_dim", -1))
        if not (_xd >= 0 and cfg.get("feature_mode") == wm_feature_mode(_xd) and int(cfg.get("in_dim", -1)) == CAT_WM_BASE_DIM + _xd):
            raise ValueError(
                f"Incompatible WM bundle feature_mode={cfg.get('feature_mode')!r} in_dim={cfg.get('in_dim')!r}; "
                f"expected feature_mode={CAT_WM_FEATURE_MODE!r} in_dim={CAT_WM_BASE_DIM}+extra_dim."
            )
        sd = bundle["state_dict"]
        check_w_scale(sd.get("w_scale"), where="WM bundle w_scale", dim=WM_F_DIM)
        check_w_scale(sd.get("w_obs_scale"), where="WM bundle w_obs_scale")
        ens = cls(
            bins=sd["bins"],
            symlog_s=sd["symlog_s"],
            symlog_alpha=sd["symlog_alpha"],
            A_lin=sd["A_lin"],
            B_lin=sd["B_lin"],
            n_members=cfg["n_members"],
            width=cfg["width"],
            depth=cfg["depth"],
            head_hidden=cfg["head_hidden"],
            default_min_p=float(cfg.get("default_min_p", 0.15)),
            use_free_space_gate=bool(cfg.get("use_free_space_gate", True)),
            extra_dim=_xd,
        ).to(_resolve_device(device))
        ens.load_state_dict(sd, strict=True)
        ens.eval()
        for p in ens.parameters():
            p.requires_grad_(False)
        return ens


def extract_1step_transitions(
    x: np.ndarray,
    xc: np.ndarray,
    dx: np.ndarray,
    pin: np.ndarray,
    cond: np.ndarray,
    traj: np.ndarray,
    t_arr: np.ndarray,
    mask: np.ndarray,
    f: np.ndarray,
    hist_back: int = 3,
):
    """Extract exact causal 1-step transitions with past 3 compliant leads:
       hist_x  = x[t0-3..t0]           (M, 4, 6)
       hist_xc = xc[t0-3..t0-1]        (M, 3, 6)
       cmd     = xc[t0]                (M, 6)
       dx      = dx[t0]                (M, 6)  stored x_next - x of step t0 (the npz `dx` column), so the
                                               last row of a trajectory (success / force-stop) is kept
       f       = f[t0]                 (M, 6) noise-free wrench W at the end of step t0 (tool frame; the offline
                                              npz key `w_true_next`), same rows as dx
    Rows t0-3..t0 must be consecutive steps of one trajectory with mask True.
    Returns (hist_x, hist_xc, cmd, cond, pin, dx, f).
    """
    if int(hist_back) < 1:
        raise ValueError(f"hist_back must be >= 1, got {hist_back}")
    N = len(traj)
    t_i64 = np.asarray(t_arr, dtype=np.int64)
    mask_b = np.asarray(mask, dtype=bool)
    if mask_b.ndim != 1 or len(mask_b) != N:
        raise ValueError(f"mask must be 1D length {N}, got shape={mask_b.shape}")
    f_arr = np.asarray(f)
    if f_arr.shape != (N, WM_F_DIM):
        raise ValueError(f"f must have shape ({N}, {WM_F_DIM}), got {f_arr.shape}")
    dx_arr = np.asarray(dx)
    if dx_arr.shape != (N, 6):
        raise ValueError(f"dx must have shape ({N}, 6), got {dx_arr.shape}")
    empty = (
        np.zeros((0, hist_back + 1, 6), np.float32),
        np.zeros((0, hist_back, 6), np.float32),
        np.zeros((0, 6), np.float32),
        np.zeros((0, cond.shape[1]), np.float32),
        np.zeros((0,), np.float32),
        np.zeros((0, 6), np.float32),
        np.zeros((0, WM_F_DIM), np.float32),
    )
    if N < hist_back + 1:
        return empty
    step_ok = (traj[:-1] == traj[1:]) & (t_i64[1:] == t_i64[:-1] + 1) & mask_b[:-1] & mask_b[1:]
    bad_cs = np.concatenate([[0], np.cumsum((~step_ok).astype(np.int32))])
    seg_ok = (bad_cs[hist_back:N] - bad_cs[: N - hist_back]) == 0
    starts = np.flatnonzero(seg_ok) + hist_back
    if len(starts) == 0:
        return empty
    hx_idx = starts[:, None] + np.arange(-hist_back, 1)[None, :]   # [t0-3, t0-2, t0-1, t0]
    hxc_idx = starts[:, None] + np.arange(-hist_back, 0)[None, :]  # [t0-3, t0-2, t0-1]
    return (
        x[hx_idx].astype(np.float32),
        xc[hxc_idx].astype(np.float32),
        xc[starts].astype(np.float32),
        cond[starts].astype(np.float32),
        pin[starts].astype(np.float32),
        dx_arr[starts].astype(np.float32),
        f_arr[starts].astype(np.float32),
    )


def padded_wm_history(x: np.ndarray, xc: np.ndarray, hist_back: int = 3):
    """WM history of every step of ONE episode, built as in imagination: step t sees x[t-3..t] and the executed
    commands xc[t-3..t-1], padded before t = 0 with the start pose (x_{-k} = x_0, cmd_{-k} = x_0).
    x: (>= T, 6) poses at the start of each step (extra rows ignored), xc: (T, 6). Returns hx (T, 4, 6), hxc (T, 3, 6)."""
    x = np.asarray(x, np.float32)
    xc = np.asarray(xc, np.float32)
    T = len(xc)
    if len(x) < T:
        raise ValueError(f"x has {len(x)} rows < {T} commands")
    xp = np.concatenate([np.repeat(x[:1], hist_back, axis=0), x[:T]], axis=0)   # xp[t + 3] = x[t]
    cp = np.concatenate([np.repeat(x[:1], hist_back, axis=0), xc], axis=0)      # cp[t + 3] = xc[t]
    idx = np.arange(T)
    return (np.stack([xp[idx + k] for k in range(hist_back + 1)], axis=1),
            np.stack([cp[idx + k] for k in range(hist_back)], axis=1))


class TransitionBank:
    """GPU bank of 1-step transitions supporting strictly input-only stratification & JS0(X) priority."""

    def __init__(self, cap: int, cond_dim: int, device: torch.device | str):
        if cap < 1:
            raise ValueError(f"cap must be >= 1, got {cap}")
        self.cap = int(cap)
        self.device = _resolve_device(device)
        self.size = 0
        self.ptr = 0
        self.hx = torch.empty((cap, 4, 6), dtype=torch.float32, device=self.device)
        self.hxc = torch.empty((cap, 3, 6), dtype=torch.float32, device=self.device)
        self.cmd = torch.empty((cap, 6), dtype=torch.float32, device=self.device)
        self.cond = torch.empty((cap, cond_dim), dtype=torch.float32, device=self.device)
        self.pin = torch.empty((cap,), dtype=torch.float32, device=self.device)
        self.dx = torch.empty((cap, 6), dtype=torch.float32, device=self.device)
        self.f = torch.empty((cap, WM_F_DIM), dtype=torch.float32, device=self.device)  # WM target W (14.1) [+ p with PIPER_WM_PEAK=1, HANDOFF 18]
        self.round_id = torch.full((cap,), -1, dtype=torch.int64, device=self.device)
        self.quad_idx: list[torch.Tensor] = []
        self.face_strata_idx: list[torch.Tensor] = []
        self.prio_probs: torch.Tensor | None = None

    def push_np(
        self,
        hx: np.ndarray,
        hxc: np.ndarray,
        cmd: np.ndarray,
        cond: np.ndarray,
        pin: np.ndarray,
        dx: np.ndarray,
        f: np.ndarray,
        round_id: int = 0,
        build_quads: bool = False,
        build_face_strata: bool = False,
    ):
        n = len(hx)
        if n == 0:
            return
        if np.shape(f) != (n, WM_F_DIM):
            raise ValueError(f"TransitionBank.push_np: f must have shape ({n}, {WM_F_DIM}), got {np.shape(f)}")
        for name, arr in (("hx", hx), ("hxc", hxc), ("cmd", cmd), ("cond", cond), ("pin", pin), ("dx", dx), ("f", f)):
            if not bool(np.all(np.isfinite(arr))):
                raise ValueError(f"TransitionBank.push_np received non-finite values in {name!r}")
        if n > self.cap:
            # Keep most recent `cap` transitions
            hx, hxc, cmd, cond, pin, dx, f = (
                hx[-self.cap :],
                hxc[-self.cap :],
                cmd[-self.cap :],
                cond[-self.cap :],
                pin[-self.cap :],
                dx[-self.cap :],
                f[-self.cap :],
            )
            n = self.cap
        idx = (torch.arange(n, device=self.device) + self.ptr) % self.cap
        self.hx[idx] = torch.as_tensor(hx, dtype=torch.float32, device=self.device)
        self.hxc[idx] = torch.as_tensor(hxc, dtype=torch.float32, device=self.device)
        self.cmd[idx] = torch.as_tensor(cmd, dtype=torch.float32, device=self.device)
        self.cond[idx] = torch.as_tensor(cond, dtype=torch.float32, device=self.device)
        self.pin[idx] = torch.as_tensor(pin, dtype=torch.float32, device=self.device)
        self.dx[idx] = torch.as_tensor(dx, dtype=torch.float32, device=self.device)
        self.f[idx] = torch.as_tensor(f, dtype=torch.float32, device=self.device)
        self.round_id[idx] = int(round_id)
        self.ptr = (self.ptr + n) % self.cap
        self.size = min(self.size + n, self.cap)
        self.prio_probs = None
        self._rebuild_indices(build_quads=build_quads, build_face_strata=build_face_strata)

    def _rebuild_indices(self, build_quads: bool = False, build_face_strata: bool = False):
        if self.size == 0:
            self.quad_idx = []
            self.face_strata_idx = []
            return
        if build_quads or build_face_strata:
            x_cur = self.hx[: self.size, -1]
            fr = x_cur[:, 0] + self.pin[: self.size]
            lat = torch.linalg.norm(x_cur[:, 1:3], dim=-1)
        if build_quads:
            near = (fr.abs() < 1.5) & (lat < 5.8)
            self.quad_idx = []
            for sy in (1, -1):
                for sz in (1, -1):
                    qm = near & ((x_cur[:, 1] >= 0) == (sy > 0)) & ((x_cur[:, 2] >= 0) == (sz > 0))
                    qi = torch.where(qm)[0]
                    if len(qi) > 0:
                        self.quad_idx.append(qi)
        else:
            self.quad_idx = []

        if build_face_strata:
            # STRICTLY input-covariate OUTER-RING stratification (|face_rel|<1.5 & u_0>0.15 & lat>=1.3mm x 4 quads).
            # Excludes inner hole region (lat < 1.3mm) so slipped online stops NEVER erode clean r<0.5mm hole entry!
            # ZERO predicate on target `dx` -> mathematically 0 Bayes odds distortion on P(dx | X).
            u0 = self.cmd[: self.size, 0] - x_cur[:, 0]
            face_outer = (fr.abs() < 1.5) & (u0 > 0.15) & (lat >= 1.3) & (lat < 5.8)
            self.face_strata_idx = []
            for sy in (1, -1):
                for sz in (1, -1):
                    cm = face_outer & ((x_cur[:, 1] >= 0) == (sy > 0)) & ((x_cur[:, 2] >= 0) == (sz > 0))
                    ci = torch.where(cm)[0]
                    if len(ci) >= 16:
                        self.face_strata_idx.append(ci)
            if len(self.face_strata_idx) < 4:
                all_outer = torch.where(face_outer)[0]
                if len(all_outer) >= 16:
                    self.face_strata_idx = [all_outer]
        else:
            self.face_strata_idx = []

    def state_dict_cpu(self) -> dict:
        """Persist only active [:size] transitions as weights_only-safe standalone CPU tensors."""
        n = int(self.size)
        return {
            "size": n,
            "ptr": int(self.ptr),
            "cap": int(self.cap),
            "cond_dim": int(self.cond.shape[1]),
            "hx": self.hx[:n].detach().cpu().clone(),
            "hxc": self.hxc[:n].detach().cpu().clone(),
            "cmd": self.cmd[:n].detach().cpu().clone(),
            "cond": self.cond[:n].detach().cpu().clone(),
            "pin": self.pin[:n].detach().cpu().clone(),
            "dx": self.dx[:n].detach().cpu().clone(),
            "f": self.f[:n].detach().cpu().clone(),
            "round_id": self.round_id[:n].detach().cpu().clone(),
        }

    def load_state_dict_cpu(self, sd: dict, build_quads: bool = False, build_face_strata: bool = False):
        """Restore persisted transitions, validate shapes/finiteness/dtypes, and rebuild covariate strata indices."""
        if not isinstance(sd, dict):
            raise ValueError(f"Expected dict for TransitionBank state_dict, got {type(sd).__name__}")
        n = int(sd["size"])
        cond_dim = int(sd["cond_dim"])
        if cond_dim != self.cond.shape[1]:
            raise ValueError(f"cond_dim mismatch: {cond_dim} != {self.cond.shape[1]}")
        if not (0 <= n <= self.cap):
            raise ValueError(f"saved bank size={n} exceeds cap={self.cap}")
        self.prio_probs = None
        if n == 0:
            self.size = 0
            self.ptr = 0
            self.quad_idx = []
            self.face_strata_idx = []
            return
        if tuple(sd["hx"].shape) != (n, 4, 6):
            raise ValueError(f"Bad hx shape: {sd['hx'].shape}")
        if tuple(sd["hxc"].shape) != (n, 3, 6):
            raise ValueError(f"Bad hxc shape: {sd['hxc'].shape}")
        if tuple(sd["cmd"].shape) != (n, 6):
            raise ValueError(f"Bad cmd shape: {sd['cmd'].shape}")
        if tuple(sd["cond"].shape) != (n, cond_dim):
            raise ValueError(f"Bad cond shape: {sd['cond'].shape}")
        if tuple(sd["pin"].shape) != (n,):
            raise ValueError(f"Bad pin shape: {sd['pin'].shape}")
        if tuple(sd["dx"].shape) != (n, 6):
            raise ValueError(f"Bad dx shape: {sd['dx'].shape}")
        if tuple(sd["f"].shape) != (n, WM_F_DIM):
            raise ValueError(f"Bad f shape: {sd['f'].shape}")
        if tuple(sd["round_id"].shape) != (n,):
            raise ValueError(f"Bad round_id shape: {sd['round_id'].shape}")
        if sd["round_id"].is_floating_point() or sd["round_id"].dtype == torch.bool:
            raise ValueError(f"round_id must be integer tensor, got {sd['round_id'].dtype}")
        for k in ("hx", "hxc", "cmd", "cond", "pin", "dx", "f"):
            if not bool(torch.isfinite(sd[k]).all().item()):
                raise ValueError(f"Non-finite values in saved TransitionBank[{k!r}]")
        saved_ptr = int(sd["ptr"])
        saved_cap = int(sd.get("cap", n))
        if saved_ptr < 0 or (saved_cap > 0 and saved_ptr >= saved_cap):
            raise ValueError(f"Invalid saved ptr={saved_ptr} for saved_cap={saved_cap}")
        # If restoring a full, wrapped ring buffer into a larger cap, unroll oldest-first so tail fills cleanly
        roll_shift = -saved_ptr if (n == saved_cap and saved_cap < self.cap and 0 < saved_ptr < n) else 0
        def _prep(t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
            t_dev = t.to(device=self.device, dtype=dtype)
            return torch.roll(t_dev, shifts=roll_shift, dims=0) if roll_shift != 0 else t_dev
        self.hx[:n].copy_(_prep(sd["hx"], torch.float32))
        self.hxc[:n].copy_(_prep(sd["hxc"], torch.float32))
        self.cmd[:n].copy_(_prep(sd["cmd"], torch.float32))
        self.cond[:n].copy_(_prep(sd["cond"], torch.float32))
        self.pin[:n].copy_(_prep(sd["pin"], torch.float32))
        self.dx[:n].copy_(_prep(sd["dx"], torch.float32))
        self.f[:n].copy_(_prep(sd["f"], torch.float32))
        self.round_id[:n].copy_(_prep(sd["round_id"], torch.int64))
        self.size = n
        # Fill remaining unused tail before wrapping if n < cap; otherwise preserve exact ring pointer
        self.ptr = (saved_ptr % self.cap) if n == self.cap else n
        self._rebuild_indices(build_quads=build_quads, build_face_strata=build_face_strata)

    @torch.no_grad()
    def refresh_epistemic_priorities(
        self,
        ens: CatARWorldModelEnsemble,
        latest_round: int,
        alpha: float = 0.6,
        recency_mult: float = 1.25,
    ):
        """Input-only epistemic disagreement JS0(X) replay priorities (unbiased for P(Y|X), no outcome bias)."""
        if self.size == 0:
            self.prio_probs = None
            return
        n = self.size
        js = ens.score_js0(self.hx[:n], self.hxc[:n], self.cmd[:n], self.cond[:n], self.pin[:n])
        js = torch.nan_to_num(js, nan=0.0, posinf=1.0, neginf=0.0)
        p95 = torch.quantile(js, 0.95).clamp(min=1e-4)
        clipped = js.clamp(min=1e-5, max=float(p95.item()))
        w = clipped.pow(float(alpha))
        is_latest = self.round_id[:n] == int(latest_round)
        if is_latest.any():
            w = torch.where(is_latest, w * float(recency_mult), w)
        self.prio_probs = w / w.sum().clamp(min=1e-12)

    def round_indices(self, round_id: int) -> torch.Tensor:
        """Indices of the active rows pushed with `round_id` (HANDOFF 15: the newest round's transitions)."""
        return torch.nonzero(self.round_id[: self.size] == int(round_id), as_tuple=False).flatten()

    def sample(self, B: int, mode: str = "uniform", newest_idx: torch.Tensor | None = None):
        if self.size <= 0 or B < 1:
            raise ValueError(f"TransitionBank.sample requires size>0 and B>=1, got size={self.size}, B={B}")
        if mode not in ("uniform", "quad_balance", "face_strata", "epistemic", "newest_round"):
            raise ValueError(f"Unknown TransitionBank.sample mode: {mode!r}")
        if mode == "quad_balance" and len(self.quad_idx) == 4 and B >= 8:
            nq = B // 8  # 50% near-face balanced across 4 quadrants + 50% full uniform
            parts = [qi[torch.randint(0, len(qi), (nq,), device=self.device)] for qi in self.quad_idx]
            parts.append(torch.randint(0, self.size, (B - 4 * nq,), device=self.device))
            idx = torch.cat(parts, dim=0)
        elif mode == "face_strata" and len(self.face_strata_idx) >= 1 and B >= len(self.face_strata_idx):
            nc = len(self.face_strata_idx)
            per = B // nc
            parts = [ci[torch.randint(0, len(ci), (per,), device=self.device)] for ci in self.face_strata_idx]
            rem = B - per * nc
            if rem > 0:
                ci_r = self.face_strata_idx[int(torch.randint(0, nc, (), device=self.device).item())]
                parts.append(ci_r[torch.randint(0, len(ci_r), (rem,), device=self.device)])
            idx = torch.cat(parts, dim=0)
        elif mode == "newest_round":
            # HANDOFF 15: uniform over the newest round's rows (`round_indices`); no fallback
            if newest_idx is None or newest_idx.numel() == 0:
                raise ValueError("TransitionBank.sample(mode='newest_round') needs a non-empty newest_idx")
            idx = newest_idx[torch.randint(0, newest_idx.numel(), (B,), device=self.device)]
        elif mode == "epistemic" and self.prio_probs is not None:
            idx = torch.multinomial(self.prio_probs, num_samples=B, replacement=True)
        else:
            idx = torch.randint(0, self.size, (B,), device=self.device)
        return self.hx[idx], self.hxc[idx], self.cmd[idx], self.cond[idx], self.pin[idx], self.dx[idx], self.f[idx]


@torch.no_grad()
def run_gate0_diagnostics(
    ens: CatARWorldModelEnsemble,
    z: dict[str, np.ndarray],
    is_test: np.ndarray,
    cond: np.ndarray,
    val_mask: np.ndarray,
    eval_start: dict[str, torch.Tensor],
    policies: dict[str, nn.Module],
    device: torch.device,
    min_p: float = 0.15,
    roll_horizon: int = 128,
    split_gids: dict[str, set[int]] | None = None,
    rew_cfg: RewardCfg | None = None,
) -> dict:
    """Run all closed-loop Gate-0 verification checks (strictly ZERO test peeking, RNG-isolated!).

    1. Open-loop multi-step error (E_1, E_8, E_16, E_32) & u_g compliance RMSE on held-out `train`-internal trajectories.
    2. Realistic standoff radial sweep (r in {0.0..5.0}mm), v2 far/fast standoff sweep (gap=15mm, +1.2mm/step,
       exercising the free-space gate -> neural WM handoff), 5-deg tilted slam (r=2.0mm), and 30-step lateral scrub.
    2b. Held-out `train`-internal VAL faceplate drop-in recall vs solid-steel stop rate (`val_dropin_canary`).
    3. Closed-loop policy ghosting, clean-strict, & tilt telemetry strictly on `train`-only start states. Policies get
       [x_g, W_obs] (HANDOFF 12.1, imagination sensor model on the WM wrench); v2 reward only, no force cost or stop.
    """
    assert_test_split_integrity(z, is_test, split_gids=split_gids)
    if not (
        isinstance(val_mask, np.ndarray)
        and val_mask.ndim == 1
        and val_mask.dtype == np.bool_
        and len(val_mask) == len(is_test)
        and not bool((val_mask & is_test).any())
    ):
        raise ValueError("val_mask must be 1D bool disjoint from held-out is_test")
    heldout_gids = set(np.unique(z["grasp"][is_test]).tolist())
    if split_gids is not None:
        heldout_gids |= split_gids["dev"] | split_gids["test"]
    if policies and ("grasp" not in eval_start and "gid" not in eval_start):
        raise ValueError("eval_start must include 'grasp' or 'gid' for leakage verification when policies are evaluated")
    expected_b = int(eval_start["hist_x"].shape[0]) if "hist_x" in eval_start else None
    for gk in ("grasp", "gid"):
        if gk in eval_start:
            eg = eval_start[gk].detach().cpu().numpy() if isinstance(eval_start[gk], torch.Tensor) else np.asarray(eval_start[gk])
            if not (eg.ndim == 1 and np.issubdtype(eg.dtype, np.integer)):
                raise ValueError(f"eval_start[{gk!r}] must be 1D integer array, got shape={eg.shape} dtype={eg.dtype}")
            if expected_b is not None and len(eg) != expected_b:
                raise ValueError(f"eval_start[{gk!r}] length {len(eg)} != eval_start['hist_x'] batch {expected_b}")
            eg_set = set(np.unique(eg).tolist())
            overlap = eg_set & heldout_gids
            if overlap:
                raise ValueError(f"LEAKAGE VIOLATION: eval_start[{gk!r}] contains held-out grasps: {sorted(overlap)}")
            if split_gids is not None:
                outside = eg_set - split_gids["train"]
                if outside:
                    raise ValueError(f"LEAKAGE VIOLATION: eval_start[{gk!r}] contains non-train grasps: {sorted(outside)}")
    was_ens_train = ens.training
    ens.eval()
    dev = _resolve_device(device)
    rng = np.random.default_rng(12345)
    fork_devs = _fork_cuda_devices(dev)
    try:
        with torch.random.fork_rng(devices=fork_devs):
            torch.manual_seed(12345)
            return _run_gate0_impl(ens, z, is_test, cond, val_mask, eval_start, policies, dev, rng, min_p, roll_horizon,
                                   rew_cfg=rew_cfg)
    finally:
        if was_ens_train:
            ens.train()


@torch.no_grad()
def _run_gate0_impl(
    ens: CatARWorldModelEnsemble,
    z: dict[str, np.ndarray],
    is_test: np.ndarray,
    cond: np.ndarray,
    val_mask: np.ndarray,
    eval_start: dict[str, torch.Tensor],
    policies: dict[str, nn.Module],
    dev: torch.device,
    rng: np.random.Generator,
    min_p: float,
    roll_horizon: int,
    rew_cfg: RewardCfg | None = None,
) -> dict:

    # 1. Held-out non-test trajectories open-loop E_1, E_8, E_16, E_32 & 8-step u_g RMSE
    nt = ~is_test
    ws = workspace_mask_np(z["x"], z["pin_mm"])
    in_val = nt & ws & val_mask
    traj, t_arr = z["traj"], np.asarray(z["t"], dtype=np.int64)
    H_ol = 32
    span = 3 + H_ol
    starts = np.zeros((0,), dtype=np.int64)
    if len(traj) >= span + 1:
        step_ok = (traj[:-1] == traj[1:]) & (t_arr[1:] == t_arr[:-1] + 1) & in_val[:-1] & in_val[1:]
        bad_cs = np.concatenate([[0], np.cumsum((~step_ok).astype(np.int32))])
        seg_ok = (bad_cs[span : len(traj)] - bad_cs[: len(traj) - span]) == 0
        starts = np.flatnonzero(seg_ok) + 3
    open_loop = {}
    if len(starts) > 0:
        pick = rng.choice(starts, size=min(512, len(starts)), replace=False)
        for mode_lbl, mp_v in [("stoch_minp", min_p), ("det_mode", 1.0)]:
            hx = torch.as_tensor(z["x"][pick[:, None] + np.arange(-3, 1)], dtype=torch.float32, device=dev)
            hxc = torch.as_tensor(z["xc"][pick[:, None] + np.arange(-3, 0)], dtype=torch.float32, device=dev)
            cmds = torch.as_tensor(z["xc"][pick[:, None] + np.arange(0, H_ol)], dtype=torch.float32, device=dev)
            xtgt = torch.as_tensor(z["x"][pick[:, None] + np.arange(1, H_ol + 1)], dtype=torch.float32, device=dev)
            cd = torch.as_tensor(cond[pick], dtype=torch.float32, device=dev)
            pn = torch.as_tensor(z["pin_mm"][pick], dtype=torch.float32, device=dev)
            errs_pos, errs_ug = [], []
            for k in range(H_ol):
                ck = cmds[:, k]
                # WM extra input = the logged reading at the start of step k (W_obs_t, Qingxin 12-15)
                cd = torch.as_tensor(cond[pick + k], dtype=torch.float32, device=dev) if cond.shape[1] else cd
                xn, _ = ens.step(hx, hxc, ck, cd, pn, min_p=mp_v)
                errs_pos.append(torch.linalg.norm(xn[:, :3] - xtgt[:, k, :3], dim=-1))
                # Per-axis positional compliance error (u_g = cmd - x_hat vs cmd - x_true)
                errs_ug.append(((xn[:, :3] - xtgt[:, k, :3]) ** 2).mean(dim=-1))
                hx = torch.cat([hx[:, 1:], xn[:, None]], dim=1)
                hxc = torch.cat([hxc[:, 1:], ck[:, None]], dim=1)
            ep = torch.stack(errs_pos)  # (32, B)
            eug = torch.stack(errs_ug[:8])
            open_loop[mode_lbl] = {
                "n": int(len(pick)),
                "E1_mm": round(float(ep[0].mean().item()), 4),
                "E8_mm": round(float(ep[7].mean().item()), 4),
                "E16_mm": round(float(ep[15].mean().item()), 4),
                "E32_mm": round(float(ep[31].mean().item()), 4),
                "u8_rmse_mm": round(float(torch.sqrt(eug.mean()).item()), 4),
            }

    # 2. Realistic Standoff Radial Sweep (gap=4mm, +0.5mm/step, U_CAP) + 5-deg Tilted Slam + Face Scrub
    nt_gids = np.unique(z["grasp"][nt])
    if len(nt_gids) == 0:
        raise ValueError("No training grasps available for standoff probes")
    pin_g, cond_g = [], []
    for g in nt_gids:
        i0 = int(np.flatnonzero(nt & (z["grasp"] == g))[0])
        pin_g.append(float(z["pin_mm"][i0]))
        cond_g.append(cond[i0])
    pin_g_t = torch.as_tensor(np.asarray(pin_g, np.float32), device=dev)
    cond_g_t = torch.as_tensor(np.asarray(cond_g, np.float32), device=dev)
    angles = torch.linspace(0.0, 2.0 * math.pi, 9, device=dev)[:-1]  # 8 directions around rim
    G, A = len(nt_gids), len(angles)
    pn_w = pin_g_t[:, None].expand(G, A).reshape(-1)
    cd_w = cond_g_t[:, None, :].expand(G, A, cond.shape[1]).reshape(G * A, cond.shape[1])
    ang_w = angles[None, :].expand(G, A).reshape(-1)
    B_w = G * A

    def _run_standoff_push(
        lat_mm: float, tilt_deg: float = 0.0, n_steps: int = 55, gap_mm: float = 4.0, step_mm: float = 0.5
    ) -> dict:
        x0 = torch.zeros((B_w, 6), dtype=torch.float32, device=dev)
        x0[:, 0] = -pn_w - float(gap_mm)  # Standoff approach in front of faceplate
        x0[:, 1] = float(lat_mm) * torch.cos(ang_w)
        x0[:, 2] = float(lat_mm) * torch.sin(ang_w)
        if tilt_deg > 0.0:
            rot_mag = math.radians(float(tilt_deg)) * float(ROT_LEVER_MM)
            x0[:, 4] = rot_mag * torch.cos(ang_w)
            x0[:, 5] = rot_mag * torch.sin(ang_w)
        hx = x0[:, None, :].expand(B_w, 4, 6).clone()
        hxc = x0[:, None, :].expand(B_w, 3, 6).clone()
        cmd = x0.clone()
        max_fr = torch.full((B_w,), -float("inf"), device=dev)
        ghosted = torch.zeros((B_w,), dtype=torch.bool, device=dev)
        ghosted_15 = torch.zeros((B_w,), dtype=torch.bool, device=dev)
        for _ in range(n_steps):
            x_cur = hx[:, -1]
            nc = cmd.clone()
            nc[:, 0] = cmd[:, 0] + float(step_mm)
            lead = nc - x_cur
            nl = torch.linalg.norm(lead, dim=-1, keepdim=True).clamp(min=1e-8)
            cmd = x_cur + lead * torch.clamp(float(U_CAP) / nl, max=1.0)
            xn, _ = ens.step(hx, hxc, cmd, cd_w, pn_w, min_p=min_p)
            fr = xn[:, 0] + pn_w
            lat = torch.linalg.norm(xn[:, 1:3], dim=-1)
            max_fr = torch.maximum(max_fr, fr)
            ghosted |= (fr > 1.0) & (lat >= 0.9)
            ghosted_15 |= (fr > 1.0) & (lat >= 1.5)
            hx = torch.cat([hx[:, 1:], xn[:, None]], dim=1)
            hxc = torch.cat([hxc[:, 1:], cmd[:, None]], dim=1)
        end_fr = hx[:, -1, 0] + pn_w
        return {
            "end_fr_p50_mm": round(float(end_fr.median().item()), 3),
            "end_fr_p90_mm": round(float(torch.quantile(end_fr, 0.90).item()), 3),
            "max_fr_p90_mm": round(float(torch.quantile(max_fr, 0.90).item()), 3),
            "enter_5mm": round(float((end_fr > 5.0).float().mean().item()), 4),
            "ghost_rate": round(float(ghosted.float().mean().item()), 4),
            "ghost_15_rate": round(float(ghosted_15.float().mean().item()), 4),
        }

    radial_standoff = {
        f"r_{r:.1f}mm": _run_standoff_push(r, 0.0, 55, gap_mm=4.0, step_mm=0.5)
        for r in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
    }
    v2_fast_standoff = {
        f"r_{r:.1f}mm": _run_standoff_push(r, 0.0, 70, gap_mm=15.0, step_mm=1.2)
        for r in [0.0, 2.0, 4.0, 5.0]
    }
    tilted_slam_5deg = _run_standoff_push(2.0, 5.0, 55)

    # 30-step lateral faceplate scrub under load at r=2.0mm (approach 10 steps -> closed-loop tangential scrub 30 steps)
    x0_sc = torch.zeros((B_w, 6), dtype=torch.float32, device=dev)
    x0_sc[:, 0] = -pn_w - 4.0
    x0_sc[:, 1] = 2.0 * torch.cos(ang_w)
    x0_sc[:, 2] = 2.0 * torch.sin(ang_w)
    hx_sc = x0_sc[:, None, :].expand(B_w, 4, 6).clone()
    hxc_sc = x0_sc[:, None, :].expand(B_w, 3, 6).clone()
    cmd_sc = x0_sc.clone()
    max_fr_sc = torch.full((B_w,), -float("inf"), device=dev)
    ghost_sc = torch.zeros((B_w,), dtype=torch.bool, device=dev)
    ghost_sc_15 = torch.zeros((B_w,), dtype=torch.bool, device=dev)
    dtheta = 0.35 / 2.0  # 0.35 mm/step tangential arc along r=2.0mm circle
    for t_sc in range(40):
        x_cur = hx_sc[:, -1]
        if t_sc < 10:
            nc = cmd_sc.clone()
            nc[:, 0] = cmd_sc[:, 0] + 0.5
        else:
            # Closed-loop tangential lead relative to current pin azimuth: never cuts a chord across hole center!
            th_cur = torch.atan2(x_cur[:, 2], x_cur[:, 1])
            th = th_cur + dtheta
            nc = torch.zeros_like(cmd_sc)
            nc[:, 0] = x_cur[:, 0] + 1.0  # Sustained +1.0mm axial press against steel
            nc[:, 1] = 2.0 * torch.cos(th)
            nc[:, 2] = 2.0 * torch.sin(th)
        lead = nc - x_cur
        nl = torch.linalg.norm(lead, dim=-1, keepdim=True).clamp(min=1e-8)
        cmd_sc = x_cur + lead * torch.clamp(float(U_CAP) / nl, max=1.0)
        xn, _ = ens.step(hx_sc, hxc_sc, cmd_sc, cd_w, pn_w, min_p=min_p)
        fr = xn[:, 0] + pn_w
        lat = torch.linalg.norm(xn[:, 1:3], dim=-1)
        max_fr_sc = torch.maximum(max_fr_sc, fr)
        ghost_sc |= (fr > 1.0) & (lat >= 0.9)
        ghost_sc_15 |= (fr > 1.0) & (lat >= 1.5)
        hx_sc = torch.cat([hx_sc[:, 1:], xn[:, None]], dim=1)
        hxc_sc = torch.cat([hxc_sc[:, 1:], cmd_sc[:, None]], dim=1)
    face_scrub_2mm = {
        "max_fr_p50_mm": round(float(max_fr_sc.median().item()), 3),
        "max_fr_p90_mm": round(float(torch.quantile(max_fr_sc, 0.90).item()), 3),
        "ghost_rate": round(float(ghost_sc.float().mean().item()), 4),
        "ghost_15_rate": round(float(ghost_sc_15.float().mean().item()), 4),
    }

    # 2b. Held-out non-test VAL Hole-Sealing Canary: true faceplate drop-in recall vs solid-steel stop rate
    val_dropin_canary = {}
    hx_v, _hxc_v, cmd_v, cd_v, pn_v, dx_v, _f_v = extract_1step_transitions(
        z["x"], z["xc"], z["dx"], z["pin_mm"], cond, z["traj"], z["t"], in_val, wm_force_target(z["w_true_next"], z.get("f_peak_next"))
    )
    if len(hx_v) > 0:
        vx0 = hx_v[:, -1]
        vfr = vx0[:, 0] + pn_v
        vlat = np.linalg.norm(vx0[:, 1:3], axis=-1)
        vu0 = cmd_v[:, 0] - vx0[:, 0]
        vv0p = hx_v[:, -1, 0] - hx_v[:, -2, 0]
        drop_i = np.flatnonzero((vfr >= -0.15) & (vfr <= 0.40) & (vu0 > 0.5) & (vv0p < 0.05) & (dx_v[:, 0] > 0.15))
        steel_i = np.flatnonzero(
            (vfr >= -0.15) & (vfr <= 0.40) & (vu0 > 0.5) & (vlat >= 1.5) & (vlat <= 2.5) & (dx_v[:, 0] <= 0.05)
        )
        if len(steel_i) > 1024:
            steel_i = steel_i[:: max(1, len(steel_i) // 1024)][:1024]
        def _score_p_enter(idxs: np.ndarray, chunk: int = 2048) -> torch.Tensor:
            if len(idxs) == 0:
                return torch.empty((0,), dtype=torch.float32, device=dev)
            outs = []
            for s in range(0, len(idxs), chunk):
                sl_i = idxs[s : s + chunk]
                fn = ens._norm_from_x(
                    torch.as_tensor(hx_v[sl_i, -1], dtype=torch.float32, device=dev),
                    torch.as_tensor(cmd_v[sl_i], dtype=torch.float32, device=dev),
                    torch.as_tensor(cd_v[sl_i], dtype=torch.float32, device=dev),
                    torch.as_tensor(pn_v[sl_i], dtype=torch.float32, device=dev),
                )
                if hasattr(ens, "bins"):
                    b0 = ens.bins[0]
                    lg0 = sum(m.ar_heads[0](m.encode_trunk(fn)) for m in ens.members) / float(ens.n_members)
                    outs.append(F.softmax(lg0, dim=-1)[:, b0 > 0.15].sum(dim=-1))
                elif float(min_p) >= 1.0 or ens.n_members == 1:
                    dx0_mean = sum(m.forward_norm(fn)[:, 0] for m in ens.members) / float(ens.n_members) * ens.dx_sd[0]
                    outs.append((dx0_mean > 0.15).float())
                else:
                    preds0 = torch.stack([m.forward_norm(fn)[:, 0] for m in ens.members], dim=0) * ens.dx_sd[0]
                    outs.append((preds0 > 0.15).float().mean(dim=0))
            return torch.cat(outs, dim=0)

        pd = _score_p_enter(drop_i)
        ps = _score_p_enter(steel_i)
        val_dropin_canary = {
            "n_drop": int(len(drop_i)),
            "drop_p_enter_mean": round(float(pd.mean().item()), 4) if len(pd) > 0 else None,
            "drop_p_enter_p50": round(float(pd.median().item()), 4) if len(pd) > 0 else None,
            "n_steel": int(len(steel_i)),
            "steel_p_enter_mean": round(float(ps.mean().item()), 4) if len(ps) > 0 else None,
        }

    # 3. Closed-loop Policy Rollout Gate (fixed `train`-only standoff starts + tilt telemetry)
    box = torch.tensor(BOX, dtype=torch.float32, device=dev)
    rew_cfg = RewardCfg() if rew_cfg is None else rew_cfg   # HANDOFF 16: the trainer's reward
    pol_report = {}

    def _reset_pi(p, batch_size: int) -> None:
        if hasattr(p, "reset"):
            p.reset(batch_size)

    for pname, pi in policies.items():
        B = int(eval_start["hist_x"].shape[0])
        if B < 1:
            raise ValueError(f"eval_start must have batch size B >= 1, got B={B}")
        is_mod = isinstance(pi, nn.Module)
        was_tr = pi.training if is_mod else False
        if is_mod:
            pi.eval()
        try:
            hx = eval_start["hist_x"].to(device=dev, dtype=torch.float32).clone()
            hxc_full = eval_start["hist_xc"].to(device=dev, dtype=torch.float32).clone()
            cmd = hxc_full[:, -1, :].clone()
            eps = eval_start["eps"].to(device=dev, dtype=torch.float32)
            pn = eval_start["pin"].to(device=dev, dtype=torch.float32)
            cd = eval_start["cond"].to(device=dev, dtype=torch.float32)
            _reset_pi(pi, B)
            init_lat = torch.linalg.norm(hx[:, -1, 1:3], dim=-1)
            ret = torch.zeros(B, device=dev)
            g_raw = torch.zeros(B, dtype=torch.bool, device=dev)
            g_15 = torch.zeros(B, dtype=torch.bool, device=dev)
            crossed = torch.zeros(B, dtype=torch.bool, device=dev)
            clat = torch.full((B,), float("nan"), device=dev)
            max_tilt = torch.rad2deg(torch.linalg.norm(hx[:, -1, 3:], dim=-1) / float(ROT_LEVER_MM))
            # HANDOFF 12.1: wrench reading with the imagination sensor model (per episode sigma_F, sigma_M, b_ep;
            # W_obs_0 = b_ep + n in free air)
            w_sigma, w_bias = sample_wrench_sensor(B, dev)
            w_obs = imagined_w_obs(torch.zeros((B, W_DIM), device=dev), w_sigma, w_bias)
            for _ in range(roll_horizon):
                x_cur = hx[:, -1]
                a, _ = pi.act(torch.cat([x_cur + eps, w_obs], dim=-1), noise=False)  # [x_g, W_obs]
                a = limit_action_t(a)                    # 0.9 mm translation limit as imagination / sim (Section 10)
                cmd = apply_cmd_limits(cmd, a, x_cur, eps, box)
                xn, rp, f_hat = ens.step(hx[:, -4:], hxc_full[:, -3:], cmd, w_obs, pn, min_p=min_p, return_force=True)  # WM input W_obs_t
                w_obs = imagined_w_obs(f_hat[:, :W_DIM], w_sigma, w_bias)  # sensor input only: no force cost / stop here
                ret = ret + reward(xn, rp, pn, rew_cfg)
                fr = xn[:, 0] + pn
                lat = torch.linalg.norm(xn[:, 1:3], dim=-1)
                tilt_deg = torch.rad2deg(torch.linalg.norm(xn[:, 3:], dim=-1) / float(ROT_LEVER_MM))
                max_tilt = torch.maximum(max_tilt, tilt_deg)
                isin = fr > 1.0
                nc = isin & (~crossed)
                clat = torch.where(nc, lat, clat)
                crossed |= nc
                g_raw |= isin & (lat >= 0.9)
                g_15 |= isin & (lat >= 1.5)
                hx = torch.cat([hx[:, 1:], xn[:, None]], dim=1)
                hxc_full = torch.cat([hxc_full[:, 1:], cmd[:, None]], dim=1)
            st = strict_pose(hx[:, -1], pn)
            cst = st & (~g_raw)
            cst15 = st & (~g_15)
            end_tilt = torch.rad2deg(torch.linalg.norm(hx[:, -1, 3:], dim=-1) / float(ROT_LEVER_MM))
            lred = round(float((init_lat[crossed] - clat[crossed]).median().item()), 3) if crossed.any() else None
            cmed = round(float(clat[crossed].median().item()), 3) if crossed.any() else None
            end_cmd_rot_g = float(torch.linalg.norm(cmd[:, 3:] + eps[:, 3:], dim=-1).mean().item())
            pol_report[pname] = {
                "ret": round(float(ret.mean().item()), 2),
                "strict": round(float(st.float().mean().item()), 4),
                "clean_strict": round(float(cst.float().mean().item()), 4),
                "clean_strict_15": round(float(cst15.float().mean().item()), 4),
                "raw_ghost": round(float(g_raw.float().mean().item()), 4),
                "ghost_15": round(float(g_15.float().mean().item()), 4),
                "crossed_frac": round(float(crossed.float().mean().item()), 4),
                "cross_lat_med_mm": cmed,
                "lat_red_med_mm": lred,
                "end_cmd_rot_g": round(end_cmd_rot_g, 3),
                "end_tilt_p90_deg": round(float(torch.quantile(end_tilt, 0.90).item()), 2),
                "max_tilt_p90_deg": round(float(torch.quantile(max_tilt, 0.90).item()), 2),
                "end_tilt_ge4_frac": round(float((end_tilt >= 4.0).float().mean().item()), 4),
                "max_tilt_ge4_frac": round(float((max_tilt >= 4.0).float().mean().item()), 4),
            }
        finally:
            _reset_pi(pi, 1)
            if is_mod and was_tr:
                pi.train()

    return {
        "open_loop": open_loop,
        "radial_standoff": radial_standoff,
        "v2_fast_standoff": v2_fast_standoff,
        "tilted_slam_5deg": tilted_slam_5deg,
        "face_scrub_2mm": face_scrub_2mm,
        "val_dropin_canary": val_dropin_canary,
        "policies": pol_report,
    }
