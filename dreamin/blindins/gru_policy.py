"""Recurrent blind GRU policy and history-state asymmetric critic.

Observation per step (HANDOFF 9.7): x_g = x + eps (6 numbers, goal frame), normalised with fixed mean / std set once
from data (`set_stats`, as v2). The policy keeps a 192-D GRU belief over the episode; its action head sees the GRU
state and the normalised x_g. The critic `V(o_{0:t}, s_priv_t)` (Baisero & Amato, AAMAS 2022) runs its own GRU over
the same 6-D observation plus the privileged state (training only).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from blindins.core import NOISE_STD, OBS_DIM, _as_cloned_act_scale


def _stats(X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Column mean / std with std < 1e-2 replaced by 1 (v2)."""
    sd = X.std(0)
    return X.mean(0), torch.where(sd < 1e-2, torch.ones_like(sd), sd)


class BlindGRUPolicy(nn.Module):
    """Stateful blind GRU actor on x_g with a skip connection from the normalised observation to the action head."""

    def __init__(self, hidden_dim: int = 192, act_scale=None, noise_std: float = NOISE_STD):
        super().__init__()
        if hidden_dim < 32:
            raise ValueError(f"hidden_dim must be >= 32, got {hidden_dim}")
        self.hidden_dim = int(hidden_dim)
        self.register_buffer("mu", torch.zeros(OBS_DIM))
        self.register_buffer("sd", torch.ones(OBS_DIM))
        self.register_buffer("act_scale", _as_cloned_act_scale(act_scale))
        self.noise_std = float(noise_std)

        self.in_proj = nn.Sequential(nn.Linear(OBS_DIM, 128), nn.LayerNorm(128), nn.SiLU())
        self.gru = nn.GRUCell(128, self.hidden_dim)
        self.act_head = nn.Sequential(
            nn.LayerNorm(self.hidden_dim + OBS_DIM),
            nn.Linear(self.hidden_dim + OBS_DIM, 128),
            nn.SiLU(),
            nn.Linear(128, 6),
        )
        self._init_orthogonal()
        self._h: torch.Tensor | None = None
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

    def set_stats(self, X: torch.Tensor):
        if X.ndim != 2 or X.shape[0] < 16 or X.shape[1] != OBS_DIM:
            raise ValueError(f"Expected (N>=16, {OBS_DIM}) tensor, got {tuple(X.shape)}")
        if not bool(torch.isfinite(X).all().item()):
            raise ValueError("Non-finite values in BlindGRUPolicy.set_stats")
        mu, sd = _stats(X)
        self.mu.copy_(mu)
        self.sd.copy_(sd)

    def _norm(self, xg: torch.Tensor) -> torch.Tensor:
        return (xg - self.mu) / self.sd

    def reset(self, batch_size: int = 1):
        _ = batch_size
        self._h = None
        self.last_pre = None

    def step_blind(self, xg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """One step on x_g (B, 6); advances the GRU state. Returns (pre-tanh action (B, 6), new state (B, hidden))."""
        if xg.ndim != 2 or xg.shape[1] != OBS_DIM:
            raise ValueError(f"Expected (B, {OBS_DIM}) tensor, got {tuple(xg.shape)}")
        B = xg.shape[0]
        if self._h is None or self._h.shape[0] != B or self._h.device != xg.device or self._h.dtype != xg.dtype:
            self._h = torch.zeros((B, self.hidden_dim), dtype=xg.dtype, device=xg.device)
        xn = self._norm(xg)
        self._h = self.gru(self.in_proj(xn), self._h)
        return self.act_head(torch.cat([self._h, xn], dim=-1)), self._h

    def act(self, xg: torch.Tensor, noise: bool = True):
        pre, h = self.step_blind(xg)
        a = torch.tanh(pre) * self.act_scale
        if noise:
            a = a + self.noise_std * self.act_scale * torch.randn_like(a)
        self.last_pre = pre
        return a, h

    def forward_seq(self, xg_seq: torch.Tensor, h0: torch.Tensor | None = None) -> torch.Tensor:
        """Pre-tanh actions (H, B, 6) for an observation sequence (H, B, 6) from state h0 (zeros if None)."""
        if xg_seq.ndim != 3 or xg_seq.shape[-1] != OBS_DIM:
            raise ValueError(f"Expected (H, B, {OBS_DIM}), got {tuple(xg_seq.shape)}")
        H, B, _ = xg_seq.shape
        if H == 0:
            return torch.empty((0, B, 6), dtype=xg_seq.dtype, device=xg_seq.device)
        xn_seq = self._norm(xg_seq)
        emb_seq = self.in_proj(xn_seq)
        h = torch.zeros((B, self.hidden_dim), dtype=xg_seq.dtype, device=xg_seq.device) if h0 is None else h0
        hs = []
        for t in range(H):
            h = self.gru(emb_seq[t], h)
            hs.append(h)
        return self.act_head(torch.cat([torch.stack(hs, dim=0), xn_seq], dim=-1))


class AsymGRUValue(nn.Module):
    """History-state critic `V(o_{0:t}, s_priv_t)` (Baisero & Amato, AAMAS 2022); o_t = x_g (6)."""

    def __init__(self, priv_dim: int = 32, gru_dim: int = 128, hidden: int = 256):
        super().__init__()
        self.priv_dim = int(priv_dim)
        self.gru_dim = int(gru_dim)
        self.register_buffer("obs_mu", torch.zeros(OBS_DIM))
        self.register_buffer("obs_sd", torch.ones(OBS_DIM))
        self.register_buffer("priv_mu", torch.zeros(self.priv_dim))
        self.register_buffer("priv_sd", torch.ones(self.priv_dim))

        self.obs_proj = nn.Sequential(nn.Linear(OBS_DIM, 128), nn.LayerNorm(128), nn.Mish())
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

    def set_stats(self, X: torch.Tensor, S_priv: torch.Tensor):
        if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] != OBS_DIM:
            raise ValueError(f"Expected (N>=2, {OBS_DIM}) obs tensor, got {tuple(X.shape)}")
        if S_priv.ndim != 2 or S_priv.shape[0] != X.shape[0] or S_priv.shape[1] != self.priv_dim:
            raise ValueError(f"Expected ({X.shape[0]}, {self.priv_dim}) priv tensor, got {tuple(S_priv.shape)}")
        if not (bool(torch.isfinite(X).all().item()) and bool(torch.isfinite(S_priv).all().item())):
            raise ValueError("Non-finite values in AsymGRUValue.set_stats")
        for (mu_b, sd_b), src in (((self.obs_mu, self.obs_sd), X), ((self.priv_mu, self.priv_sd), S_priv)):
            mu, sd = _stats(src)
            mu_b.copy_(mu)
            sd_b.copy_(sd)

    def step_value(self, xg: torch.Tensor, s_priv: torch.Tensor, h_v: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        if xg.ndim != 2 or xg.shape[1] != OBS_DIM:
            raise ValueError(f"Expected (B, {OBS_DIM}) obs, got {tuple(xg.shape)}")
        B = xg.shape[0]
        if h_v is None:
            h_v = torch.zeros((B, self.gru_dim), dtype=xg.dtype, device=xg.device)
        on = (xg - self.obs_mu) / self.obs_sd
        sn = (s_priv - self.priv_mu) / self.priv_sd
        h_next = self.gru(self.obs_proj(on), h_v)
        v = self.v_head(torch.cat([h_next, sn], dim=-1))[..., 0]
        return v, h_next

    def forward_seq(self, xg_seq: torch.Tensor, s_priv_seq: torch.Tensor, h0: torch.Tensor | None = None) -> torch.Tensor:
        if xg_seq.ndim != 3 or xg_seq.shape[-1] != OBS_DIM:
            raise ValueError(f"Expected (H, B, {OBS_DIM}) obs seq, got {tuple(xg_seq.shape)}")
        if s_priv_seq.ndim != 3 or s_priv_seq.shape[:2] != xg_seq.shape[:2] or s_priv_seq.shape[-1] != self.priv_dim:
            raise ValueError(
                f"Expected ({xg_seq.shape[0]}, {xg_seq.shape[1]}, {self.priv_dim}) priv seq, got {tuple(s_priv_seq.shape)}"
            )
        H, B, _ = xg_seq.shape
        if H == 0:
            return torch.empty((0, B), dtype=xg_seq.dtype, device=xg_seq.device)
        emb_seq = self.obs_proj((xg_seq - self.obs_mu) / self.obs_sd)
        sn_seq = (s_priv_seq - self.priv_mu) / self.priv_sd
        h = torch.zeros((B, self.gru_dim), dtype=xg_seq.dtype, device=xg_seq.device) if h0 is None else h0
        hs = []
        for t in range(H):
            h = self.gru(emb_seq[t], h)
            hs.append(h)
        return self.v_head(torch.cat([torch.stack(hs, dim=0), sn_seq], dim=-1))[..., 0]
