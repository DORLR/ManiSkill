"""Recurrent Blind GRU Policy & Unbiased History-State Asymmetric Critic.

Maintains a full-episode recurrent belief state `h_t` (192D GRU) over the search trajectory,
augmented with 100% blind running search-coverage statistics `[min_yg, max_yg, min_zg, max_zg, max_dx0_gain]`
derived exclusively from `xg = x + eps` (zero `eps`, zero privilege).
Pairs with an independent Critic GRU `V(o_{0:t}, s_priv_t)` (Baisero & Amato, AAMAS 2022) during training.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from blindins.core import HIST, NOISE_STD, _as_cloned_act_scale

STEP_RAW_DIM = 18
COV_DIM = 5
GRU_IN_DIM = STEP_RAW_DIM + COV_DIM


def compute_blind_coverage_seq(f18_seq: torch.Tensor) -> torch.Tensor:
    """Compute causal 5D running search-coverage summary strictly from blind `f18_seq` (H, B, 18)."""
    if f18_seq.ndim != 3 or f18_seq.shape[-1] != 18:
        raise ValueError(f"Expected (H, B, 18) tensor, got {tuple(f18_seq.shape)}")
    xg = f18_seq[:, :, :6]
    xg0 = xg[0:1, :, :]
    dy = xg[:, :, 1] - xg0[:, :, 1]
    dz = xg[:, :, 2] - xg0[:, :, 2]
    dx0 = xg[:, :, 0] - xg0[:, :, 0]
    min_dy = torch.cummin(dy, dim=0).values
    max_dy = torch.cummax(dy, dim=0).values
    min_dz = torch.cummin(dz, dim=0).values
    max_dz = torch.cummax(dz, dim=0).values
    max_dx0 = torch.cummax(dx0, dim=0).values
    return torch.stack([min_dy, max_dy, min_dz, max_dz, max_dx0], dim=-1)


class BlindGRUPolicy(nn.Module):
    """Stateful 100% blind GRU actor with direct fast-reflex skip connection."""

    def __init__(self, hidden_dim: int = 192, act_scale=None, noise_std: float = NOISE_STD):
        super().__init__()
        if hidden_dim < 32:
            raise ValueError(f"hidden_dim must be >= 32, got {hidden_dim}")
        self.hidden_dim = int(hidden_dim)
        self.register_buffer("mu", torch.zeros(GRU_IN_DIM))
        self.register_buffer("sd", torch.ones(GRU_IN_DIM))
        self.register_buffer("act_scale", _as_cloned_act_scale(act_scale))
        self.noise_std = float(noise_std)

        self.in_proj = nn.Sequential(
            nn.Linear(GRU_IN_DIM, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        self.gru = nn.GRUCell(128, self.hidden_dim)
        self.act_head = nn.Sequential(
            nn.LayerNorm(self.hidden_dim + GRU_IN_DIM),
            nn.Linear(self.hidden_dim + GRU_IN_DIM, 128),
            nn.SiLU(),
            nn.Linear(128, 6),
        )
        self._init_orthogonal()
        self._h: torch.Tensor | None = None
        self._xg0: torch.Tensor | None = None
        self._cov: torch.Tensor | None = None
        self.last_pre: torch.Tensor | None = None

    def _init_orthogonal(self):
        for m in self.in_proj.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.constant_(m.bias, 0.0)
        for name, p in self.gru.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(p, gain=1.0)
            elif "bias" in name:
                nn.init.constant_(p, 0.0)
        linears = [m for m in self.act_head.modules() if isinstance(m, nn.Linear)]
        nn.init.orthogonal_(linears[0].weight, gain=math.sqrt(2.0))
        nn.init.constant_(linears[0].bias, 0.0)
        nn.init.orthogonal_(linears[-1].weight, gain=0.01)
        nn.init.constant_(linears[-1].bias, 0.0)

    def set_stats(self, X23: torch.Tensor):
        if X23.ndim != 2 or X23.shape[0] < 16 or X23.shape[1] != GRU_IN_DIM:
            raise ValueError(f"Expected (N>=16, {GRU_IN_DIM}) tensor, got {tuple(X23.shape)}")
        if not bool(torch.isfinite(X23).all().item()):
            raise ValueError("Non-finite values in BlindGRUPolicy.set_stats")
        self.mu.copy_(X23.mean(0))
        sd = X23.std(0)
        self.sd.copy_(torch.where(sd < 1e-2, torch.ones_like(sd), sd))

    def _norm(self, x23: torch.Tensor) -> torch.Tensor:
        return (x23 - self.mu) / self.sd

    def reset(self, batch_size: int = 1):
        _ = batch_size
        self._h = None
        self._xg0 = None
        self._cov = None
        self.last_pre = None

    def reset_state(self, batch_size: int = 1, device=None):
        _ = device
        self.reset(batch_size)

    def step_blind(self, f18: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if f18.ndim != 2 or f18.shape[1] != 18:
            raise ValueError(f"Expected (B, 18) tensor, got {tuple(f18.shape)}")
        B = f18.shape[0]
        xg = f18[:, :6]
        if self._h is None or self._h.shape[0] != B or self._h.device != f18.device or self._h.dtype != f18.dtype:
            self._h = torch.zeros((B, self.hidden_dim), dtype=f18.dtype, device=f18.device)
            self._xg0 = xg.detach().clone()
            self._cov = torch.zeros((B, COV_DIM), dtype=f18.dtype, device=f18.device)
        else:
            dy = xg[:, 1] - self._xg0[:, 1]
            dz = xg[:, 2] - self._xg0[:, 2]
            dx0 = xg[:, 0] - self._xg0[:, 0]
            self._cov = torch.stack(
                [
                    torch.minimum(self._cov[:, 0], dy),
                    torch.maximum(self._cov[:, 1], dy),
                    torch.minimum(self._cov[:, 2], dz),
                    torch.maximum(self._cov[:, 3], dz),
                    torch.maximum(self._cov[:, 4], dx0),
                ],
                dim=-1,
            )

        x23 = torch.cat([f18, self._cov], dim=-1)
        xn = self._norm(x23)
        emb = self.in_proj(xn)
        self._h = self.gru(emb, self._h)
        pre = self.act_head(torch.cat([self._h, xn], dim=-1))
        return pre, x23

    def act(self, obs: torch.Tensor, noise: bool = True):
        if obs.ndim != 2 or obs.shape[1] not in (18, HIST * 18):
            raise ValueError(f"Expected (B, 18) or (B, {HIST * 18}), got {tuple(obs.shape)}")
        f18 = obs[:, -18:]
        pre, _ = self.step_blind(f18)
        a = torch.tanh(pre) * self.act_scale
        if noise:
            a = a + self.noise_std * self.act_scale * torch.randn_like(a)
        self.last_pre = pre
        return a, self._h

    def forward_seq(self, x23_seq: torch.Tensor, h0: torch.Tensor | None = None) -> torch.Tensor:
        if x23_seq.ndim != 3 or x23_seq.shape[-1] != GRU_IN_DIM:
            raise ValueError(f"Expected (H, B, {GRU_IN_DIM}), got {tuple(x23_seq.shape)}")
        H, B, _ = x23_seq.shape
        if H == 0:
            return torch.empty((0, B, 6), dtype=x23_seq.dtype, device=x23_seq.device)
        xn_seq = self._norm(x23_seq.reshape(H * B, GRU_IN_DIM)).reshape(H, B, GRU_IN_DIM)
        emb_seq = self.in_proj(xn_seq.reshape(H * B, GRU_IN_DIM)).reshape(H, B, 128)
        h = torch.zeros((B, self.hidden_dim), dtype=x23_seq.dtype, device=x23_seq.device) if h0 is None else h0
        hs = []
        for t in range(H):
            h = self.gru(emb_seq[t], h)
            hs.append(h)
        h_seq = torch.stack(hs, dim=0)
        cat_in = torch.cat([h_seq, xn_seq], dim=-1).reshape(H * B, self.hidden_dim + GRU_IN_DIM)
        return self.act_head(cat_in).reshape(H, B, 6)


class AsymGRUValue(nn.Module):
    """Unbiased POMDP History-State Critic `V(o_{0:t}, s_priv_t)` (Baisero & Amato, AAMAS 2022)."""

    def __init__(self, priv_dim: int = 32, gru_dim: int = 128, hidden: int = 256):
        super().__init__()
        self.priv_dim = int(priv_dim)
        self.gru_dim = int(gru_dim)
        self.register_buffer("obs_mu", torch.zeros(GRU_IN_DIM))
        self.register_buffer("obs_sd", torch.ones(GRU_IN_DIM))
        self.register_buffer("priv_mu", torch.zeros(self.priv_dim))
        self.register_buffer("priv_sd", torch.ones(self.priv_dim))

        self.obs_proj = nn.Sequential(
            nn.Linear(GRU_IN_DIM, 128),
            nn.LayerNorm(128),
            nn.Mish(),
        )
        self.gru = nn.GRUCell(128, self.gru_dim)
        self.v_head = nn.Sequential(
            nn.Linear(self.gru_dim + self.priv_dim, hidden),
            nn.LayerNorm(hidden),
            nn.Mish(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.Mish(),
            nn.Linear(hidden, 1),
        )

    def set_stats(self, X23: torch.Tensor, S_priv: torch.Tensor):
        if X23.ndim != 2 or X23.shape[0] < 2 or X23.shape[1] != GRU_IN_DIM:
            raise ValueError(f"Expected (N>=2, {GRU_IN_DIM}) obs tensor, got {tuple(X23.shape)}")
        if S_priv.ndim != 2 or S_priv.shape[0] != X23.shape[0] or S_priv.shape[1] != self.priv_dim:
            raise ValueError(f"Expected ({X23.shape[0]}, {self.priv_dim}) priv tensor, got {tuple(S_priv.shape)}")
        if not (bool(torch.isfinite(X23).all().item()) and bool(torch.isfinite(S_priv).all().item())):
            raise ValueError("Non-finite values in AsymGRUValue.set_stats")
        self.obs_mu.copy_(X23.mean(0))
        obs_sd = X23.std(0)
        self.obs_sd.copy_(torch.where(obs_sd < 1e-2, torch.ones_like(obs_sd), obs_sd))
        self.priv_mu.copy_(S_priv.mean(0))
        priv_sd = S_priv.std(0)
        self.priv_sd.copy_(torch.where(priv_sd < 1e-2, torch.ones_like(priv_sd), priv_sd))

    def step_value(self, x23: torch.Tensor, s_priv: torch.Tensor, h_v: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        B = x23.shape[0]
        if h_v is None:
            h_v = torch.zeros((B, self.gru_dim), dtype=x23.dtype, device=x23.device)
        on = (x23 - self.obs_mu) / self.obs_sd
        sn = (s_priv - self.priv_mu) / self.priv_sd
        h_next = self.gru(self.obs_proj(on), h_v)
        v = self.v_head(torch.cat([h_next, sn], dim=-1))[..., 0]
        return v, h_next

    def forward_seq(self, x23_seq: torch.Tensor, s_priv_seq: torch.Tensor, h0: torch.Tensor | None = None) -> torch.Tensor:
        if x23_seq.ndim != 3 or x23_seq.shape[-1] != GRU_IN_DIM:
            raise ValueError(f"Expected (H, B, {GRU_IN_DIM}) obs seq, got {tuple(x23_seq.shape)}")
        if s_priv_seq.ndim != 3 or s_priv_seq.shape[:2] != x23_seq.shape[:2] or s_priv_seq.shape[-1] != self.priv_dim:
            raise ValueError(
                f"Expected ({x23_seq.shape[0]}, {x23_seq.shape[1]}, {self.priv_dim}) priv seq, got {tuple(s_priv_seq.shape)}"
            )
        H, B, _ = x23_seq.shape
        if H == 0:
            return torch.empty((0, B), dtype=x23_seq.dtype, device=x23_seq.device)
        on_seq = ((x23_seq.reshape(H * B, GRU_IN_DIM) - self.obs_mu) / self.obs_sd)
        emb_seq = self.obs_proj(on_seq).reshape(H, B, 128)
        sn_seq = ((s_priv_seq.reshape(H * B, self.priv_dim) - self.priv_mu) / self.priv_sd).reshape(H, B, self.priv_dim)
        h = torch.zeros((B, self.gru_dim), dtype=x23_seq.dtype, device=x23_seq.device) if h0 is None else h0
        hs = []
        for t in range(H):
            h = self.gru(emb_seq[t], h)
            hs.append(h)
        h_seq = torch.stack(hs, dim=0)
        cat_in = torch.cat([h_seq, sn_seq], dim=-1).reshape(H * B, self.gru_dim + self.priv_dim)
        return self.v_head(cat_in).reshape(H, B)
