"""Matched-Architecture Pure-Markov 13D (PiPER port; v2 was 19D) Continuous MSE ResMLP World Model Ensemble.

Controlled ablation against `CatARWorldModelEnsemble`:
  - IDENTICAL 13D Pure-Markov input `[x(6), face_rel(1), u_now(6)] (+ optional extra width, 0 in production; v2 had cond(6))` and input normalization.
  - IDENTICAL E=5 Pre-LN Residual MLP trunk (`width=512, depth=4`, independent member seeds).
  - IDENTICAL per-member independent minibatch sampling + anti-correlated GNS pose noise.
  - IDENTICAL linear free-space anchor `(A_lin, B_lin)` for `r_pred` reward computation.
  - IDENTICAL input-only epistemic priority (`score_js0` via ensemble axial variance) & Shrink-and-Perturb.
  - ONLY difference: replaces the 6-step autoregressive 101-bin symlog categorical distribution +
    Two-Hot Cross-Entropy with direct 6D continuous displacement regression trained by per-DoF
    variance-normalized MSE loss, plus PETS/MBPO TS1 (stochastic) / mean (deterministic) stepping.
  - Wrench output (HANDOFF 12.1): the same MSE head has 6 extra outputs, W = the noise-free Bota wrench (Fx, Fy, Fz,
    Mx, My, Mz) in the tool frame at the end of the step, normalised per channel by `w_scale` (6,) (std per channel of
    the offline pool, set by `set_force_stats`, stored in the bundle).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from blindins.cat_wm import (
    CAT_WM_BASE_DIM,
    CAT_WM_IN_DIM,
    wm_feature_mode,
    CAT_WM_U_FEAT_CAP,
    PreLNResBlock,
    _fork_cuda_devices,
    _resolve_device,
    check_w_scale,
)
from blindins.core import FREE_SPACE_GATE_MM, U_PHYS, V_PHYS, WM_F_DIM


class ContMSEWorldModel(nn.Module):
    """Single Pre-LN ResMLP trunk + continuous regression head: 6D displacement + 6D normalised wrench W."""

    def __init__(
        self,
        width: int = 512,
        depth: int = 4,
        head_hidden: int = 128,
        in_dim: int = CAT_WM_IN_DIM,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.width = int(width)
        self.depth = int(depth)
        self.head_hidden = int(head_hidden)

        self.in_proj = nn.Linear(self.in_dim, self.width)
        self.blocks = nn.ModuleList([PreLNResBlock(self.width) for _ in range(self.depth)])
        self.out_norm = nn.LayerNorm(self.width)
        self.out_head = nn.Sequential(
            nn.Linear(self.width, self.head_hidden),
            nn.SiLU(),
            nn.Linear(self.head_hidden, 6 + WM_F_DIM),
        )

    def forward_norm(self, feat_norm: torch.Tensor) -> torch.Tensor:
        """(B, 13): columns 0..5 are dx / dx_sd, columns 6..12 are [W_{t+1}, p_t] / w_scale (HANDOFF 13)."""
        h = self.in_proj(feat_norm)
        for blk in self.blocks:
            h = blk(h)
        return self.out_head(self.out_norm(h))


class ContMSEWorldModelEnsemble(nn.Module):
    """E-member matched-architecture Continuous MSE ensemble with PETS/MBPO TS1 stepping."""

    def __init__(
        self,
        dx_sd: np.ndarray | torch.Tensor,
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
        dx_sd_t = torch.as_tensor(dx_sd, dtype=torch.float32).detach().cpu().clone()
        a_lin_t = torch.as_tensor(A_lin, dtype=torch.float32).detach().cpu().clone()
        b_lin_t = torch.as_tensor(B_lin, dtype=torch.float32).detach().cpu().clone()
        if int(n_members) < 1:
            raise ValueError(f"n_members must be >= 1, got {n_members}")
        if (
            dx_sd_t.shape != (6,)
            or not bool(torch.isfinite(dx_sd_t).all().item())
            or not bool((dx_sd_t > 0).all().item())
        ):
            raise ValueError(f"dx_sd must be finite positive (6,), got shape={tuple(dx_sd_t.shape)}")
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
        self.default_min_p = float(default_min_p)
        self.use_free_space_gate = bool(use_free_space_gate)

        members = []
        fork_devs = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        for m in range(self.n_members):
            with torch.random.fork_rng(devices=fork_devs):
                torch.manual_seed(int(seed) + 1009 * m)
                members.append(
                    ContMSEWorldModel(
                        width=self.width,
                        depth=self.depth,
                        head_hidden=self.head_hidden,
                        in_dim=self.in_dim,
                    )
                )
        self.members = nn.ModuleList(members)

        self.register_buffer("mu", torch.zeros(self.in_dim, dtype=torch.float32))
        self.register_buffer("sd", torch.ones(self.in_dim, dtype=torch.float32))
        self.register_buffer("dx_sd", dx_sd_t.clamp(min=1e-3))
        # Per-channel wrench scale (N, N m); 0 = not set yet (set_force_stats must be called before training).
        self.register_buffer("w_scale", torch.zeros(WM_F_DIM, dtype=torch.float32))
        # Per-channel std of the noisy reading W_obs (policy observation scale, DECISIONS 25)
        self.register_buffer("w_obs_scale", torch.zeros(6, dtype=torch.float32))
        self.register_buffer("u_feat_cap", torch.tensor(CAT_WM_U_FEAT_CAP, dtype=torch.float32))
        self.register_buffer("u_phys", torch.tensor(U_PHYS, dtype=torch.float32))
        self.register_buffer("v_phys", torch.tensor(V_PHYS, dtype=torch.float32))
        self.register_buffer("A_lin", a_lin_t)
        self.register_buffer("B_lin", b_lin_t)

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
            raise ValueError("Non-finite values in ContMSEWorldModelEnsemble.set_input_stats")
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
        z_loss_coef: float = 0.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Per-DoF variance-normalized dx MSE + per-channel normalised wrench MSE (`z_loss_coef`: interface parity)."""
        _ = z_loss_coef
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
        tgt_norm = dx_tgt / self.dx_sd
        f_norm = f_tgt / self.w_scale
        feat_clean = None if use_noise else self._norm_from_x(x_cur, cmd, cond, pin)
        mse_total = torch.zeros((), device=x_cur.device)
        f_total = torch.zeros((), device=x_cur.device)
        for mem in self.members:
            feat_n = (
                self._norm_from_x(x_cur + torch.randn_like(x_cur) * n_scale, cmd, cond, pin)
                if use_noise
                else feat_clean
            )
            pred_norm = mem.forward_norm(feat_n)
            mse_total = mse_total + (pred_norm[:, :6] - tgt_norm).pow(2).mean()
            f_total = f_total + (pred_norm[:, 6:] - f_norm).pow(2).mean()
        mse_mean = mse_total / float(self.n_members)
        f_mean = f_total / float(self.n_members)
        info = {"ce": float(mse_mean.detach().item()), "mse": float(mse_mean.detach().item()), "z": 0.0,
                "f_mse": float(f_mean.detach().item())}
        return mse_mean + f_mean, info

    def loss_member_batches(
        self,
        member_batches: list[tuple[torch.Tensor, ...]],
        noise_pos: float = 0.01,
        noise_rot: float = 0.001,
        z_loss_coef: float = 0.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Independent per-member minibatch dx MSE + wrench MSE on W / w_scale (per channel).

        Each batch is the 7-tuple (hx, hxc, cmd, cond, pin, dx, f) of `TransitionBank.sample`.
        `z_loss_coef` is accepted for interface parity with CatAR-WM.
        """
        _ = z_loss_coef
        self._check_force_stats()
        if len(member_batches) != self.n_members:
            raise ValueError(f"Expected {self.n_members} member batches, got {len(member_batches)}")
        use_noise = noise_pos > 0.0 or noise_rot > 0.0
        dev = self.dx_sd.device
        mse_total = torch.zeros((), device=dev)
        f_total = torch.zeros((), device=dev)
        for mem, (hx, _hxc, cmd, cond, pin, dx_tgt, f_tgt) in zip(self.members, member_batches):
            if hx.shape[0] < 1:
                raise ValueError("loss_member_batches requires batch size B >= 1 per member")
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
            pred_norm = mem.forward_norm(feat_n)
            tgt_norm = dx_tgt / self.dx_sd
            mse_total = mse_total + (pred_norm[:, :6] - tgt_norm).pow(2).mean()
            f_total = f_total + (pred_norm[:, 6:] - f_tgt / self.w_scale).pow(2).mean()
        mse_mean = mse_total / float(self.n_members)
        f_mean = f_total / float(self.n_members)
        info = {"ce": float(mse_mean.detach().item()), "mse": float(mse_mean.detach().item()), "z": 0.0,
                "f_mse": float(f_mean.detach().item())}
        return mse_mean + f_mean, info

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
        """Pure input-only ensemble axial predictive variance (unbiased epistemic proxy for TransitionBank)."""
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
                preds0 = torch.stack([mem.forward_norm(feat_n)[:, 0] for mem in self.members], dim=0)
                out[s:e] = preds0.var(dim=0, unbiased=False).clamp(min=0.0)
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
        """Per-transition ensemble-mean normalized MSE for held-out validation."""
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
                pred_mean = sum(mem.forward_norm(feat_n)[:, :6] for mem in self.members) / float(self.n_members)
                tgt_norm = dx_tgt[s:e] / self.dx_sd
                out[s:e] = (pred_mean - tgt_norm).pow(2).mean(dim=-1)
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
        """1-step rollout via PETS/MBPO TS1 (`min_p < 1.0`) or ensemble mean (`min_p >= 1.0`).

        Returns (x_next, r_pred[, epistemic][, w_next]); with `return_force` the last element is the noise-free
        WM force output [W (6, N / N m, tool frame, end of step), p (per-step peak stop force, N)] (B, 7) (HANDOFF 13).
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

        preds_all = torch.stack([mem.forward_norm(feat_n) for mem in self.members], dim=0)  # (E, B, 13)
        if float(min_p) >= 1.0 or self.n_members == 1:
            out_norm = preds_all.mean(dim=0)
        else:
            m_idx = torch.randint(0, self.n_members, (B,), device=feat_n.device)
            out_norm = preds_all[m_idx, torch.arange(B, device=feat_n.device)]
        preds_norm = preds_all[..., :6]
        dx_norm = out_norm[:, :6]

        dx_out = dx_norm * self.dx_sd
        x_cur = hist_x[:, -1]
        u_now = torch.clamp(cmd - x_cur, -self.u_phys, self.u_phys)
        v_now = torch.clamp(hist_x[:, -1] - hist_x[:, -2], -self.v_phys, self.v_phys)
        f_lin = u_now @ self.A_lin.T + v_now @ self.B_lin.T
        # v2 free-space kinematic gate (identical to CatARWorldModelEnsemble.step)
        if self.use_free_space_gate:
            free = (x_cur[:, 0] + pin) < -float(FREE_SPACE_GATE_MM)
            dx_out = torch.where(free[:, None], f_lin, dx_out)
        else:
            free = torch.zeros((B,), dtype=torch.bool, device=x_cur.device)
        x_next = x_cur + dx_out
        r_pred = dx_out - f_lin

        out = [x_next, r_pred]
        if return_mi:
            var_d = preds_norm.var(dim=0, unbiased=False)  # (B, 6)
            w = torch.tensor([2.0, 0.8, 0.8, 0.8, 0.8, 0.8], dtype=var_d.dtype, device=var_d.device)
            epistemic = (var_d * w).sum(dim=-1) / 6.0
            epistemic = torch.where(free, torch.zeros_like(epistemic), epistemic)
            out.append(epistemic.clamp(min=0.0))
        if return_force:
            out.append(out_norm[:, 6:] * self.w_scale)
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
        w_norm = sum(mem.forward_norm(feat_n)[:, 6:] for mem in self.members) / float(self.n_members)
        return w_norm * self.w_scale

    def forward(
        self,
        hist_x: torch.Tensor,
        cmd: torch.Tensor,
        cond: torch.Tensor,
        pin: torch.Tensor,
        min_p: float | None = None,
    ):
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
        if not (0.0 < keep_frac <= 1.0):
            raise ValueError(f"keep_frac must be in (0, 1], got {keep_frac}")
        fork_devs = _fork_cuda_devices(self.mu.device)
        for m, mem in enumerate(self.members):
            with torch.random.fork_rng(devices=fork_devs):
                torch.manual_seed(int(seed) + 7919 * m)
                fresh = ContMSEWorldModel(
                    width=self.width,
                    depth=self.depth,
                    head_hidden=self.head_hidden,
                    in_dim=self.in_dim,
                ).to(self.mu.device)
            for p, pf in zip(mem.parameters(), fresh.parameters()):
                p.mul_(keep_frac).add_(pf, alpha=1.0 - keep_frac)

    def state_dict_bundle(self) -> dict:
        return {
            "wm_type": "cont_mse_resmlp_ens",
            "cfg": {
                "feature_mode": self.feature_mode,
                "in_dim": self.in_dim,
                "n_members": self.n_members,
                "width": self.width,
                "depth": self.depth,
                "head_hidden": self.head_hidden,
                "default_min_p": float(self.default_min_p),
                "use_free_space_gate": bool(self.use_free_space_gate),
                "extra_dim": int(self.extra_dim),
            },
            "state_dict": {k: v.detach().cpu().clone() for k, v in self.state_dict().items()},
        }

    @classmethod
    def from_bundle(cls, bundle: dict, device: torch.device | str = "cuda") -> "ContMSEWorldModelEnsemble":
        if bundle.get("wm_type") != "cont_mse_resmlp_ens":
            raise ValueError(f"Unexpected wm_type: {bundle.get('wm_type')!r}")
        cfg = bundle["cfg"]
        _xd = int(cfg.get("extra_dim", -1))
        if not (_xd >= 0 and cfg.get("feature_mode") == wm_feature_mode(_xd) and int(cfg.get("in_dim", -1)) == CAT_WM_BASE_DIM + _xd):
            raise ValueError(
                f"Incompatible WM bundle feature_mode={cfg.get('feature_mode')!r} in_dim={cfg.get('in_dim')!r}"
            )
        sd = bundle["state_dict"]
        check_w_scale(sd.get("w_scale"), where="WM bundle w_scale", dim=WM_F_DIM)
        check_w_scale(sd.get("w_obs_scale"), where="WM bundle w_obs_scale")
        ens = cls(
            dx_sd=sd["dx_sd"],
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
