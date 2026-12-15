"""Recurrent blind GRU policy and history-state asymmetric critic.

Policy observation per step (HANDOFF 12.1): obs_t = [x_g (6), W_obs (6)] with x_g = x + eps (goal frame) and W_obs =
noisy Bota wrench (Fx, Fy, Fz, Mx, My, Mz) in the tool frame at the end of the previous step (t = 0: the reset reading).
Normalisation: dims 0..5 with fixed mean / std set once from data (`set_stats`, as v2); dims 6..11 = W_obs / w_scale
(per channel, the WM bundle's wrench scale), stored as a buffer so it travels with the state_dict. W_obs is a sensor
input only (no thresholds, no overrides). The policy keeps a 192-D GRU belief over the episode; its action head sees
the GRU state and the normalised observation.
The critic `V(o_{0:t}, s_priv_t)` (Baisero & Amato, AAMAS 2022) runs its own GRU over the 6-D x_g plus the privileged
state (training only; unchanged by HANDOFF 12 / 12.1).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from blindins.core import NOISE_STD, _as_cloned_act_scale

XG_DIM = 6                       # x_g = x + eps (critic observation; policy obs dims 0..5)
W_DIM = 6                        # Bota wrench (Fx, Fy, Fz, Mx, My, Mz), tool frame
POLICY_OBS_DIM = XG_DIM + W_DIM  # [x_g, W_obs] (HANDOFF 12.1)


def _stats(X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Column mean / std with std < 1e-2 replaced by 1 (v2)."""
    sd = X.std(0)
    return X.mean(0), torch.where(sd < 1e-2, torch.ones_like(sd), sd)


class BlindGRUPolicy(nn.Module):
    """Stateful blind GRU actor on [x_g, W_obs] with a skip connection from the normalised observation to the head."""

    def __init__(self, obs_dim: int = POLICY_OBS_DIM, hidden_dim: int = 192, act_scale=None,
                 noise_std: float = NOISE_STD):
        super().__init__()
        if int(obs_dim) != POLICY_OBS_DIM:
            raise ValueError(f"obs_dim must be {POLICY_OBS_DIM} ([x_g, W_obs], HANDOFF 12.1), got {obs_dim}")
        if hidden_dim < 32:
            raise ValueError(f"hidden_dim must be >= 32, got {hidden_dim}")
        self.obs_dim = POLICY_OBS_DIM
        self.hidden_dim = int(hidden_dim)
        self.register_buffer("mu", torch.zeros(XG_DIM))
        self.register_buffer("sd", torch.ones(XG_DIM))
        self.register_buffer("w_scale", torch.ones(W_DIM))
        self.register_buffer("act_scale", _as_cloned_act_scale(act_scale))
        self.noise_std = float(noise_std)

        D = self.obs_dim
        self.in_proj = nn.Sequential(nn.Linear(D, 128), nn.LayerNorm(128), nn.SiLU())
        self.gru = nn.GRUCell(128, self.hidden_dim)
        self.act_head = nn.Sequential(
            nn.LayerNorm(self.hidden_dim + D),
            nn.Linear(self.hidden_dim + D, 128),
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

    def set_stats(self, X: torch.Tensor, w_scale):
        """X: (N >= 16, 6) x_g samples (dims 0..5 mean / std, v2); w_scale: (6,) WM wrench scale per channel (N, N m)
        for dims 6..11."""
        if X.ndim != 2 or X.shape[0] < 16 or X.shape[1] != XG_DIM:
            raise ValueError(f"Expected (N>=16, {XG_DIM}) x_g tensor, got {tuple(X.shape)}")
        if not bool(torch.isfinite(X).all().item()):
            raise ValueError("Non-finite values in BlindGRUPolicy.set_stats")
        ws = torch.as_tensor(w_scale, dtype=self.w_scale.dtype).detach().to(self.w_scale.device)
        if ws.shape != (W_DIM,) or not bool(torch.isfinite(ws).all().item()) or not bool((ws > 0).all().item()):
            raise ValueError(f"w_scale must be ({W_DIM},) finite > 0, got {w_scale!r}")
        mu, sd = _stats(X)
        self.mu.copy_(mu)
        self.sd.copy_(sd)
        self.w_scale.copy_(ws)

    def _norm(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.cat([(obs[..., :XG_DIM] - self.mu) / self.sd, obs[..., XG_DIM:] / self.w_scale], dim=-1)

    def reset(self, batch_size: int = 1):
        _ = batch_size
        self._h = None
        self.last_pre = None

    def step_blind(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """One step on obs (B, 12); advances the GRU state. Returns (pre-tanh action (B, 6), new state (B, hidden))."""
        if obs.ndim != 2 or obs.shape[1] != self.obs_dim:
            raise ValueError(f"Expected (B, {self.obs_dim}) tensor, got {tuple(obs.shape)}")
        B = obs.shape[0]
        if self._h is None or self._h.shape[0] != B or self._h.device != obs.device or self._h.dtype != obs.dtype:
            self._h = torch.zeros((B, self.hidden_dim), dtype=obs.dtype, device=obs.device)
        xn = self._norm(obs)
        self._h = self.gru(self.in_proj(xn), self._h)
        return self.act_head(torch.cat([self._h, xn], dim=-1)), self._h

    def act(self, obs: torch.Tensor, noise: bool = True):
        pre, h = self.step_blind(obs)
        a = torch.tanh(pre) * self.act_scale
        if noise:
            a = a + self.noise_std * self.act_scale * torch.randn_like(a)
        self.last_pre = pre
        return a, h

    def forward_seq(self, obs_seq: torch.Tensor, h0: torch.Tensor | None = None) -> torch.Tensor:
        """Pre-tanh actions (H, B, 6) for an observation sequence (H, B, 12) from state h0 (zeros if None)."""
        if obs_seq.ndim != 3 or obs_seq.shape[-1] != self.obs_dim:
            raise ValueError(f"Expected (H, B, {self.obs_dim}), got {tuple(obs_seq.shape)}")
        H, B, _ = obs_seq.shape
        if H == 0:
            return torch.empty((0, B, 6), dtype=obs_seq.dtype, device=obs_seq.device)
        xn_seq = self._norm(obs_seq)
        emb_seq = self.in_proj(xn_seq)
        h = torch.zeros((B, self.hidden_dim), dtype=obs_seq.dtype, device=obs_seq.device) if h0 is None else h0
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
        self.register_buffer("obs_mu", torch.zeros(XG_DIM))
        self.register_buffer("obs_sd", torch.ones(XG_DIM))
        self.register_buffer("priv_mu", torch.zeros(self.priv_dim))
        self.register_buffer("priv_sd", torch.ones(self.priv_dim))

        self.obs_proj = nn.Sequential(nn.Linear(XG_DIM, 128), nn.LayerNorm(128), nn.Mish())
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
        if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] != XG_DIM:
            raise ValueError(f"Expected (N>=2, {XG_DIM}) obs tensor, got {tuple(X.shape)}")
        if S_priv.ndim != 2 or S_priv.shape[0] != X.shape[0] or S_priv.shape[1] != self.priv_dim:
            raise ValueError(f"Expected ({X.shape[0]}, {self.priv_dim}) priv tensor, got {tuple(S_priv.shape)}")
        if not (bool(torch.isfinite(X).all().item()) and bool(torch.isfinite(S_priv).all().item())):
            raise ValueError("Non-finite values in AsymGRUValue.set_stats")
        for (mu_b, sd_b), src in (((self.obs_mu, self.obs_sd), X), ((self.priv_mu, self.priv_sd), S_priv)):
            mu, sd = _stats(src)
            mu_b.copy_(mu)
            sd_b.copy_(sd)

    def step_value(self, xg: torch.Tensor, s_priv: torch.Tensor, h_v: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        if xg.ndim != 2 or xg.shape[1] != XG_DIM:
            raise ValueError(f"Expected (B, {XG_DIM}) obs, got {tuple(xg.shape)}")
        B = xg.shape[0]
        if h_v is None:
            h_v = torch.zeros((B, self.gru_dim), dtype=xg.dtype, device=xg.device)
        on = (xg - self.obs_mu) / self.obs_sd
        sn = (s_priv - self.priv_mu) / self.priv_sd
        h_next = self.gru(self.obs_proj(on), h_v)
        v = self.v_head(torch.cat([h_next, sn], dim=-1))[..., 0]
        return v, h_next

    def forward_seq(self, xg_seq: torch.Tensor, s_priv_seq: torch.Tensor, h0: torch.Tensor | None = None) -> torch.Tensor:
        if xg_seq.ndim != 3 or xg_seq.shape[-1] != XG_DIM:
            raise ValueError(f"Expected (H, B, {XG_DIM}) obs seq, got {tuple(xg_seq.shape)}")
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
