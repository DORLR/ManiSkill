"""Faithful PyTorch DreamerV3 (Hafner et al., Nature 2025) for low-dim proprioceptive blind insertion.

Architecture & equations follow Hafner et al. (Nature 2025, `danijar/dreamerv3` `dmc_proprio`):
  - Input preprocessing: `symlog(o23)` on 23D blind proprioceptive obs `[xg(6), ug(6), da(6), cov(5)]`.
  - RSSM: deterministic GRU (`deter=512`, `LayerNorm` + `SiLU`, learned initial state used strictly at
    true `is_first` episode boundaries) + discrete categorical stochastic latent (`32 x 32` one-hot
    straight-through, `unimix=0.01`).
  - World-model heads:
      * Symlog-MSE observation decoder (`0.5 * sum((pred - symlog(o))^2)`)
      * 255-bin `symexp` two-hot reward head (`symexp(linspace(-20, 20, 255))`, zero-init output layer,
        unbiased linear interpolation weights in `symexp` space, center-out symmetric expectation)
      * Bernoulli continuation head
      * Free-bits balanced KL (`free_bits=1.0`, `dyn_scale=0.5`, `rep_scale=0.1`, masked at mid-episode `t=0`)
  - Imagination behavior (`imag_horizon=15`, `gamma=0.99`, `lambda=0.95`):
      * Continuous actor: `Normal(tanh(mu), std in [0.1, 1.0])`, `out_scale=0.01`, clamped to `[-1, 1]`
        in env/imagination, optimized via unbiased Nature 2025 unified REINFORCE (`log_prob(raw) * sg(adv)`)
        + entropy bonus (`3e-4`) + 5th-95th percentile `ReturnEMA` scaling.
      * Critic: 255-bin `symexp` two-hot (zero-init output layer) + EMA slow target regularizer (`tau=0.02`).
  - Deployment wrapper (`DreamerV3DeployPolicy`):
      * Stores ONLY `encoder`, `rssm`, `actor`, `act_scale` (zero critic/reward/decoder weights).
      * Implements exact `reset(B)` and `act(obs_144, noise=False)` API for `scripts/v2_eval_cadfree.py`.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from blindins.core import ACT_SCALE, HIST, OBS_DIM
from blindins.gru_policy import GRU_IN_DIM

RAW_DIM = OBS_DIM // HIST


def symlog(x: torch.Tensor) -> torch.Tensor:
    """Smooth signed log1p with exact unit derivative at x = 0."""
    pos = torch.where(x >= 0, x, torch.zeros_like(x))
    neg = torch.where(x < 0, -x, torch.zeros_like(x))
    return torch.log1p(pos) - torch.log1p(neg)


def symexp(x: torch.Tensor) -> torch.Tensor:
    """Smooth signed expm1 with exact unit derivative at x = 0."""
    return torch.where(x >= 0, torch.expm1(x.clamp(max=20.0)), -torch.expm1((-x).clamp(max=20.0)))


def _init_linear(m: nn.Linear, scale: float = 1.0) -> None:
    if scale == 0.0:
        nn.init.zeros_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    else:
        nn.init.xavier_uniform_(m.weight, gain=scale)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


class NormSiLUMLP(nn.Module):
    """DreamerV3 MLP block: Linear(bias=False) -> LayerNorm -> SiLU repeated `layers` times."""

    def __init__(self, in_dim: int, out_dim: int, units: int = 512, layers: int = 2, out_scale: float = 1.0) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        d = int(in_dim)
        for _ in range(int(layers)):
            lin = nn.Linear(d, int(units), bias=False)
            _init_linear(lin, 1.0)
            blocks.extend([lin, nn.LayerNorm(int(units), eps=1e-3), nn.SiLU()])
            d = int(units)
        self.trunk = nn.Sequential(*blocks)
        self.out = nn.Linear(d, int(out_dim))
        _init_linear(self.out, out_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.trunk(x))


class SymexpTwoHotDist:
    """255-bin `symexp` two-hot categorical distribution (Hafner et al., Nature 2025).

    Bins are exponentially spaced `B_k = symexp(linspace(low, high, 255))`.
    - `mean()` computes the center-out symmetric sum so uniform logits evaluate to exact `0.0`.
    - `log_prob(y)` brackets `y` in `B_k` space via `torch.searchsorted` (exact to the last ULP,
      zero GPU->CPU syncs) with linear weights satisfying `w_below * B_below + w_above * B_above == y`.
    """

    def __init__(
        self,
        logits: torch.Tensor,
        sym_bins: torch.Tensor | None = None,
        low: float = -20.0,
        high: float = 20.0,
    ) -> None:
        self.logits = logits.float()
        self.num_bins = int(logits.shape[-1])
        self.low = float(low)
        self.high = float(high)
        if sym_bins is not None:
            self.sym_bins = sym_bins
        else:
            buckets = torch.linspace(self.low, self.high, steps=self.num_bins, device=logits.device, dtype=torch.float32)
            self.sym_bins = symexp(buckets)

    def mean(self) -> torch.Tensor:
        probs = torch.softmax(self.logits, dim=-1)
        if self.num_bins % 2 == 1 and self.low == -self.high:
            half = self.num_bins // 2
            p_neg = probs[..., :half]
            b_neg = self.sym_bins[:half]
            p_pos = probs[..., half + 1 :]
            b_pos = self.sym_bins[half + 1 :]
            # Center bin (index `half`) is exact 0.0; center-out pair sum avoids float32 cancellation.
            return torch.sum(p_neg.flip(-1) * b_neg.flip(-1) + p_pos * b_pos, dim=-1)
        return torch.sum(probs * self.sym_bins, dim=-1)

    def log_prob(self, target: torch.Tensor) -> torch.Tensor:
        y_cl = target.float().clamp(min=self.sym_bins[0], max=self.sym_bins[-1])
        below = (torch.searchsorted(self.sym_bins, y_cl.contiguous(), right=True) - 1).clamp(0, self.num_bins - 1)
        above = (below + 1).clamp(0, self.num_bins - 1)
        b_lo = self.sym_bins[below]
        b_hi = self.sym_bins[above]
        same = below == above
        denom = torch.where(same, torch.ones_like(b_lo), (b_hi - b_lo).clamp(min=1e-8))
        w_above = torch.where(same, torch.zeros_like(y_cl), ((y_cl - b_lo) / denom).clamp(0.0, 1.0))
        w_below = 1.0 - w_above
        twohot = (
            F.one_hot(below, num_classes=self.num_bins).float() * w_below.unsqueeze(-1)
            + F.one_hot(above, num_classes=self.num_bins).float() * w_above.unsqueeze(-1)
        )
        log_probs = F.log_softmax(self.logits, dim=-1)
        return torch.sum(twohot * log_probs, dim=-1)


class ReturnEMA(nn.Module):
    """5th-95th percentile exponential moving average return normalizer (Hafner et al., Nature 2025)."""

    def __init__(self, alpha: float = 1e-2) -> None:
        super().__init__()
        self.alpha = float(alpha)
        self.register_buffer("ema_vals", torch.zeros(2, dtype=torch.float32))
        self.register_buffer("initialized", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("_q", torch.tensor([0.05, 0.95], dtype=torch.float32), persistent=False)

    @torch.no_grad()
    def update_and_get(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        flat = x.detach().float().reshape(-1)
        quants = torch.quantile(flat, self._q)
        new_vals = torch.where(
            self.initialized,
            self.ema_vals * (1.0 - self.alpha) + self.alpha * quants,
            quants,
        )
        self.ema_vals.copy_(new_vals)
        self.initialized.fill_(True)
        offset = self.ema_vals[0].detach()
        scale = torch.clamp(self.ema_vals[1] - self.ema_vals[0], min=1.0).detach()
        return offset, scale


class BlockNormGRUCell(nn.Module):
    """DreamerV3 GRUCell with LayerNorm and bias shift (-1 on update gate)."""

    def __init__(self, inp_size: int, size: int, update_bias: float = -1.0) -> None:
        super().__init__()
        self.size = int(size)
        self.update_bias = float(update_bias)
        self.linear = nn.Linear(int(inp_size) + int(size), 3 * int(size), bias=False)
        _init_linear(self.linear, 1.0)
        self.norm = nn.LayerNorm(3 * int(size), eps=1e-3)

    def forward(self, inp: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        parts = self.norm(self.linear(torch.cat([inp, state], dim=-1)))
        reset, cand, update = torch.chunk(parts, 3, dim=-1)
        reset = torch.sigmoid(reset)
        cand = torch.tanh(reset * cand)
        update = torch.sigmoid(update + self.update_bias)
        return update * cand + (1.0 - update) * state


class RSSM(nn.Module):
    """DreamerV3 Discrete Categorical RSSM (`deter=512`, `32 x 32` stochastic latent)."""

    def __init__(
        self,
        embed_dim: int = 512,
        act_dim: int = 6,
        deter_dim: int = 512,
        hidden_dim: int = 512,
        stoch: int = 32,
        discrete: int = 32,
        unimix: float = 0.01,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.act_dim = int(act_dim)
        self.deter_dim = int(deter_dim)
        self.hidden_dim = int(hidden_dim)
        self.stoch = int(stoch)
        self.discrete = int(discrete)
        self.stoch_flat = int(stoch) * int(discrete)
        self.feat_dim = self.deter_dim + self.stoch_flat
        self.unimix = float(unimix)

        self.img_in = nn.Sequential(
            nn.Linear(self.stoch_flat + self.act_dim, self.hidden_dim, bias=False),
            nn.LayerNorm(self.hidden_dim, eps=1e-3),
            nn.SiLU(),
        )
        _init_linear(self.img_in[0], 1.0)
        self.gru = BlockNormGRUCell(self.hidden_dim, self.deter_dim)

        self.img_out = nn.Sequential(
            nn.Linear(self.deter_dim, self.hidden_dim, bias=False),
            nn.LayerNorm(self.hidden_dim, eps=1e-3),
            nn.SiLU(),
        )
        _init_linear(self.img_out[0], 1.0)
        self.prior_head = nn.Linear(self.hidden_dim, self.stoch_flat)
        _init_linear(self.prior_head, 1.0)

        self.obs_out = nn.Sequential(
            nn.Linear(self.deter_dim + self.embed_dim, self.hidden_dim, bias=False),
            nn.LayerNorm(self.hidden_dim, eps=1e-3),
            nn.SiLU(),
        )
        _init_linear(self.obs_out[0], 1.0)
        self.post_head = nn.Linear(self.hidden_dim, self.stoch_flat)
        _init_linear(self.post_head, 1.0)

        self.init_deter = nn.Parameter(torch.zeros(1, self.deter_dim))

    def zero_state(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> dict[str, torch.Tensor]:
        return {
            "deter": torch.zeros((batch_size, self.deter_dim), device=device, dtype=dtype),
            "stoch": torch.zeros((batch_size, self.stoch, self.discrete), device=device, dtype=dtype),
            "logit": torch.zeros((batch_size, self.stoch, self.discrete), device=device, dtype=dtype),
        }

    def initial(self, batch_size: int, device: torch.device) -> dict[str, torch.Tensor]:
        deter = torch.tanh(self.init_deter).to(device=device).expand(batch_size, -1).contiguous()
        logits = self.prior_head(self.img_out(deter)).view(batch_size, self.stoch, self.discrete)
        probs = self._unimix_probs(logits)
        idx = torch.argmax(probs, dim=-1)
        hard = F.one_hot(idx, num_classes=self.discrete).to(dtype=probs.dtype)
        # Straight-through from probs so `init_deter` also receives clean gradients through `stoch`
        stoch = (hard + probs - probs.detach()).to(dtype=deter.dtype)
        return {"deter": deter, "stoch": stoch, "logit": logits}

    def _unimix_probs(self, logits: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits.float(), dim=-1)
        if self.unimix > 0.0:
            probs = probs * (1.0 - self.unimix) + self.unimix / float(self.discrete)
        return probs

    def _sample_stoch(self, logits: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        probs = self._unimix_probs(logits)
        if deterministic:
            idx = torch.argmax(probs, dim=-1)
            hard = F.one_hot(idx, num_classes=self.discrete).to(dtype=probs.dtype)
        else:
            idx = torch.multinomial(probs.reshape(-1, self.discrete), 1).view(*probs.shape[:-1])
            hard = F.one_hot(idx, num_classes=self.discrete).to(dtype=probs.dtype)
        return (hard + probs - probs.detach()).to(dtype=logits.dtype)

    def get_feat(self, state: dict[str, torch.Tensor]) -> torch.Tensor:
        stoch = state["stoch"].reshape(*state["deter"].shape[:-1], self.stoch_flat)
        return torch.cat([stoch, state["deter"]], dim=-1)

    def img_step(
        self,
        prev_state: dict[str, torch.Tensor],
        prev_action: torch.Tensor,
        deterministic: bool = False,
    ) -> dict[str, torch.Tensor]:
        bsz = prev_state["deter"].shape[0]
        prev_stoch = prev_state["stoch"].reshape(bsz, self.stoch_flat)
        x = self.img_in(torch.cat([prev_stoch, prev_action], dim=-1))
        deter = self.gru(x, prev_state["deter"])
        logits = self.prior_head(self.img_out(deter)).view(bsz, self.stoch, self.discrete)
        stoch = self._sample_stoch(logits, deterministic=deterministic)
        return {"deter": deter, "stoch": stoch, "logit": logits}

    def obs_step(
        self,
        prev_state: dict[str, torch.Tensor],
        prev_action: torch.Tensor,
        embed: torch.Tensor,
        is_first: torch.Tensor | None = None,
        init_state: dict[str, torch.Tensor] | None = None,
        deterministic: bool = False,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        if is_first is not None:
            init_st = init_state if init_state is not None else self.initial(prev_state["deter"].shape[0], prev_state["deter"].device)
            mask1 = is_first.to(dtype=prev_state["deter"].dtype).unsqueeze(-1)
            mask2 = mask1.unsqueeze(-1)
            prev_state = {
                "deter": prev_state["deter"] * (1.0 - mask1) + init_st["deter"].to(dtype=prev_state["deter"].dtype) * mask1,
                "stoch": prev_state["stoch"] * (1.0 - mask2) + init_st["stoch"].to(dtype=prev_state["stoch"].dtype) * mask2,
                "logit": prev_state["logit"] * (1.0 - mask2) + init_st["logit"].to(dtype=prev_state["logit"].dtype) * mask2,
            }
            prev_action = prev_action * (1.0 - mask1)
        prior = self.img_step(prev_state, prev_action, deterministic=deterministic)
        post_in = torch.cat([prior["deter"], embed], dim=-1)
        logits = self.post_head(self.obs_out(post_in)).view(embed.shape[0], self.stoch, self.discrete)
        stoch = self._sample_stoch(logits, deterministic=deterministic)
        post = {"deter": prior["deter"], "stoch": stoch, "logit": logits}
        return post, prior

    def observe(
        self,
        embeds: torch.Tensor,
        actions: torch.Tensor,
        is_first: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Run posterior & prior scan across `(B, T, ...)` sequences.

        Uses detached zero state + zero action at `t=0` for mid-episode chunk starts (`~is_first[:, 0]`),
        so learnable `self.init_deter` receives gradients strictly from true episode starts (`is_first=True`).
        """
        B, T, _ = embeds.shape
        init_st = self.initial(B, embeds.device)
        state = self.zero_state(B, embeds.device, dtype=embeds.dtype)
        zero_act = torch.zeros_like(actions[:, 0])
        post_d, post_s, post_l = [], [], []
        prior_d, prior_s, prior_l = [], [], []
        for t in range(T):
            act_t = zero_act if t == 0 else actions[:, t]
            state, prior = self.obs_step(
                state,
                act_t,
                embeds[:, t],
                is_first=is_first[:, t],
                init_state=init_st,
            )
            post_d.append(state["deter"])
            post_s.append(state["stoch"])
            post_l.append(state["logit"])
            prior_d.append(prior["deter"])
            prior_s.append(prior["stoch"])
            prior_l.append(prior["logit"])
        post = {
            "deter": torch.stack(post_d, dim=1),
            "stoch": torch.stack(post_s, dim=1),
            "logit": torch.stack(post_l, dim=1),
        }
        prior = {
            "deter": torch.stack(prior_d, dim=1),
            "stoch": torch.stack(prior_s, dim=1),
            "logit": torch.stack(prior_l, dim=1),
        }
        return post, prior

    def kl_loss(
        self,
        post_logit: torch.Tensor,
        prior_logit: torch.Tensor,
        free_bits: float = 1.0,
        dyn_scale: float = 0.5,
        rep_scale: float = 0.1,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        p_post = self._unimix_probs(post_logit.float()).clamp(min=1e-8)
        p_prior = self._unimix_probs(prior_logit.float()).clamp(min=1e-8)
        p_post_sg = p_post.detach()
        p_prior_sg = p_prior.detach()
        dyn_kl = torch.sum(p_post_sg * (torch.log(p_post_sg) - torch.log(p_prior)), dim=(-2, -1))
        rep_kl = torch.sum(p_post * (torch.log(p_post) - torch.log(p_prior_sg)), dim=(-2, -1))
        kl_value = dyn_kl.detach()
        dyn_loss = torch.clamp(dyn_kl, min=float(free_bits))
        rep_loss = torch.clamp(rep_kl, min=float(free_bits))
        total = float(dyn_scale) * dyn_loss + float(rep_scale) * rep_loss
        return total, kl_value, dyn_loss, rep_loss


class DreamerV3Actor(nn.Module):
    """Continuous Normal actor (`mean = tanh(mu)`, `std in [min_std, max_std]`, `out_scale=0.01`)."""

    def __init__(
        self,
        feat_dim: int,
        act_dim: int = 6,
        units: int = 512,
        layers: int = 2,
        min_std: float = 0.1,
        max_std: float = 1.0,
    ) -> None:
        super().__init__()
        self.act_dim = int(act_dim)
        self.min_std = float(min_std)
        self.max_std = float(max_std)
        self.net = NormSiLUMLP(feat_dim, 2 * int(act_dim), units=units, layers=layers, out_scale=0.01)

    def dist(self, feat: torch.Tensor) -> torch.distributions.Normal:
        raw = self.net(feat).float()
        mean_raw, std_raw = torch.chunk(raw, 2, dim=-1)
        mean = torch.tanh(mean_raw)
        # Initial std ~ 0.55 when std_raw ~ 0 (matches Hafner et al. minstd=0.1, maxstd=1.0)
        std = (self.max_std - self.min_std) * torch.sigmoid(std_raw) + self.min_std
        return torch.distributions.Normal(mean, std, validate_args=False)

    def sample_act(self, feat: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(clamped_act_in_[-1,1], raw_sample)` for env / REINFORCE imagination."""
        d = self.dist(feat)
        if deterministic:
            return d.mean, d.mean
        raw = d.sample()
        return raw.clamp(-1.0, 1.0), raw


@dataclass
class DreamerV3Cfg:
    obs_dim: int = GRU_IN_DIM
    act_dim: int = 6
    embed_dim: int = 512
    enc_layers: int = 3
    dec_layers: int = 3
    deter_dim: int = 512
    hidden_dim: int = 512
    stoch: int = 32
    discrete: int = 32
    unimix: float = 0.01
    units: int = 512
    head_layers: int = 2
    kl_free: float = 1.0
    dyn_scale: float = 0.5
    rep_scale: float = 0.1
    imag_horizon: int = 15
    discount: float = 0.99
    discount_lambda: float = 0.95
    actor_entropy: float = 3e-4
    actor_min_std: float = 0.1
    actor_max_std: float = 1.0
    slow_target_tau: float = 0.02
    model_lr: float = 1e-4
    actor_lr: float = 3e-5
    critic_lr: float = 3e-5
    model_grad_clip: float = 1000.0
    ac_grad_clip: float = 100.0


class DreamerV3DeployPolicy(nn.Module):
    """Lightweight deploy-only DreamerV3 policy matching `BlindGRUPolicy`'s `reset()`/`act()` API.

    Contains ONLY `encoder`, `rssm`, `actor`, and `act_scale` (zero critic/reward/decoder weights).
    """

    def __init__(self, cfg: DreamerV3Cfg | dict | None = None) -> None:
        super().__init__()
        if cfg is None:
            c = DreamerV3Cfg()
        elif isinstance(cfg, dict):
            c = DreamerV3Cfg(**{k: v for k, v in cfg.items() if k in DreamerV3Cfg.__dataclass_fields__})
        else:
            c = cfg
        self.cfg = c
        self.encoder = NormSiLUMLP(c.obs_dim, c.embed_dim, units=c.units, layers=c.enc_layers, out_scale=1.0)
        self.rssm = RSSM(
            embed_dim=c.embed_dim,
            act_dim=c.act_dim,
            deter_dim=c.deter_dim,
            hidden_dim=c.hidden_dim,
            stoch=c.stoch,
            discrete=c.discrete,
            unimix=c.unimix,
        )
        self.actor = DreamerV3Actor(
            feat_dim=self.rssm.feat_dim,
            act_dim=c.act_dim,
            units=c.units,
            layers=c.head_layers,
            min_std=c.actor_min_std,
            max_std=c.actor_max_std,
        )
        self.register_buffer("act_scale", torch.tensor(ACT_SCALE, dtype=torch.float32))
        self._state: dict[str, torch.Tensor] | None = None
        self._prev_a: torch.Tensor | None = None
        self._xg0: torch.Tensor | None = None
        self._cov: torch.Tensor | None = None

    @torch.no_grad()
    def reset(self, batch_size: int = 1) -> None:
        dev = self.act_scale.device
        self._state = self.rssm.initial(int(batch_size), dev)
        self._prev_a = torch.zeros((int(batch_size), self.cfg.act_dim), dtype=torch.float32, device=dev)
        self._xg0 = None
        self._cov = None

    def _compute_blind_o23(self, obs_flat: torch.Tensor) -> torch.Tensor:
        if obs_flat.shape[-1] == HIST * RAW_DIM:
            f18 = obs_flat[:, -RAW_DIM:]
        elif obs_flat.shape[-1] == RAW_DIM:
            f18 = obs_flat
        else:
            raise ValueError(f"Expected obs dim {HIST * RAW_DIM} or {RAW_DIM}, got {obs_flat.shape[-1]}")
        xg = f18[:, :6]
        if self._xg0 is None or self._xg0.shape[0] != f18.shape[0]:
            self._xg0 = xg.detach().clone()
            self._cov = torch.zeros((f18.shape[0], 5), dtype=f18.dtype, device=f18.device)
        dx0 = xg[:, 0] - self._xg0[:, 0]
        dy = xg[:, 1] - self._xg0[:, 1]
        dz = xg[:, 2] - self._xg0[:, 2]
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
        return torch.cat([f18, self._cov], dim=-1)

    @torch.no_grad()
    def act(self, obs_flat: torch.Tensor, noise: bool = False) -> tuple[torch.Tensor, None]:
        dev = self.act_scale.device
        obs_t = obs_flat.to(device=dev, dtype=torch.float32)
        B = int(obs_t.shape[0])
        if self._state is None or self._state["deter"].shape[0] != B:
            self.reset(B)
        o23 = self._compute_blind_o23(obs_t)
        embed = self.encoder(symlog(o23))
        self._state, _ = self.rssm.obs_step(
            self._state,
            self._prev_a,
            embed,
            is_first=None,
            deterministic=(not bool(noise)),
        )
        feat = self.rssm.get_feat(self._state)
        a_norm, _ = self.actor.sample_act(feat, deterministic=(not bool(noise)))
        self._prev_a = a_norm.detach().clone()
        return a_norm * self.act_scale, None


class DreamerV3Agent(nn.Module):
    """Full training-time DreamerV3 (WorldModel + REINFORCE Actor + SymexpTwoHot Critic + Slow Target)."""

    def __init__(self, cfg: DreamerV3Cfg, device: torch.device) -> None:
        super().__init__()
        self.cfg = cfg
        self.device = device
        self.encoder = NormSiLUMLP(cfg.obs_dim, cfg.embed_dim, units=cfg.units, layers=cfg.enc_layers, out_scale=1.0)
        self.rssm = RSSM(
            embed_dim=cfg.embed_dim,
            act_dim=cfg.act_dim,
            deter_dim=cfg.deter_dim,
            hidden_dim=cfg.hidden_dim,
            stoch=cfg.stoch,
            discrete=cfg.discrete,
            unimix=cfg.unimix,
        )
        feat_dim = self.rssm.feat_dim
        self.decoder = NormSiLUMLP(feat_dim, cfg.obs_dim, units=cfg.units, layers=cfg.dec_layers, out_scale=1.0)
        self.reward_head = NormSiLUMLP(feat_dim, 255, units=cfg.units, layers=cfg.head_layers, out_scale=0.0)
        self.cont_head = NormSiLUMLP(feat_dim, 1, units=cfg.units, layers=cfg.head_layers, out_scale=1.0)

        self.actor = DreamerV3Actor(
            feat_dim=feat_dim,
            act_dim=cfg.act_dim,
            units=cfg.units,
            layers=cfg.head_layers,
            min_std=cfg.actor_min_std,
            max_std=cfg.actor_max_std,
        )
        self.critic = NormSiLUMLP(feat_dim, 255, units=cfg.units, layers=cfg.head_layers, out_scale=0.0)
        self.slow_critic = copy.deepcopy(self.critic)
        for p in self.slow_critic.parameters():
            p.requires_grad_(False)
        self.return_ema = ReturnEMA(alpha=1e-2)
        self.register_buffer("act_scale", torch.tensor(ACT_SCALE, dtype=torch.float32))
        self.register_buffer("_sym_bins", symexp(torch.linspace(-20.0, 20.0, steps=255, dtype=torch.float32)), persistent=False)
        self.to(device)

        self.wm_params = (
            list(self.encoder.parameters())
            + list(self.rssm.parameters())
            + list(self.decoder.parameters())
            + list(self.reward_head.parameters())
            + list(self.cont_head.parameters())
        )
        self.opt_wm = torch.optim.Adam(self.wm_params, lr=cfg.model_lr, eps=1e-8)
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr, eps=1e-5)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr, eps=1e-5)

    def enable_compile(self) -> None:
        """Compile hot RSSM step methods without altering `nn.Module` hierarchy or `state_dict` keys."""
        if self.device.type == "cuda" and hasattr(torch, "compile"):
            self.rssm.obs_step = torch.compile(self.rssm.obs_step)  # type: ignore[method-assign]
            self.rssm.img_step = torch.compile(self.rssm.img_step)  # type: ignore[method-assign]

    def deploy_state_dict(self) -> dict[str, torch.Tensor]:
        """Extract deploy-only state_dict matching `DreamerV3DeployPolicy` (ZERO critic/decoder/reward weights)."""
        out: dict[str, torch.Tensor] = {}
        for pref, mod in (("encoder", self.encoder), ("rssm", self.rssm), ("actor", self.actor)):
            for k, v in mod.state_dict().items():
                out[f"{pref}.{k}"] = v.detach().cpu().clone()
        out["act_scale"] = self.act_scale.detach().cpu().clone()
        return out

    @torch.no_grad()
    def _update_slow_critic(self) -> None:
        tau = float(self.cfg.slow_target_tau)
        for p, sp in zip(self.critic.parameters(), self.slow_critic.parameters()):
            sp.data.lerp_(p.data, tau)

    @staticmethod
    def _lambda_return(
        rewards: torch.Tensor,
        values: torch.Tensor,
        discounts: torch.Tensor,
        bootstrap: torch.Tensor,
        lam: float,
    ) -> torch.Tensor:
        """Compute lambda-returns over imagination horizon `(H, N)`."""
        H = rewards.shape[0]
        rets = [None] * H
        nxt = bootstrap
        for t in range(H - 1, -1, -1):
            inp = rewards[t] + discounts[t] * (1.0 - lam) * values[t]
            nxt = inp + discounts[t] * lam * nxt
            rets[t] = nxt
        return torch.stack(rets, dim=0)

    def train_step(
        self,
        obs_bt: torch.Tensor,
        act_bt: torch.Tensor,
        rew_bt: torch.Tensor,
        is_first_bt: torch.Tensor,
        cont_bt: torch.Tensor,
        use_bf16: bool = True,
        return_stats: bool = False,
    ) -> dict[str, float]:
        """Single DreamerV3 world-model + imagination REINFORCE actor-critic update (zero CUDA syncs unless `return_stats`)."""
        amp_dtype = torch.bfloat16 if (use_bf16 and self.device.type == "cuda") else torch.float32
        amp_en = bool(use_bf16 and self.device.type == "cuda")

        # --- 1. World Model update ---
        self.train()
        with torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=amp_en):
            obs_sym = symlog(obs_bt)
            embeds = self.encoder(obs_sym)
            post, prior = self.rssm.observe(embeds, act_bt, is_first_bt)
            feat = self.rssm.get_feat(post)
            pred_obs = self.decoder(feat)
            rew_logits = self.reward_head(feat)
            cont_logits = self.cont_head(feat).squeeze(-1)

        obs_loss = 0.5 * torch.sum((pred_obs.float() - obs_sym.float()) ** 2, dim=-1).mean()
        # Mask placeholder rew=0.0 at true episode start `is_first=True`
        rew_mask = (~is_first_bt).float()
        rew_nll = -SymexpTwoHotDist(rew_logits, sym_bins=self._sym_bins).log_prob(rew_bt)
        rew_loss = (rew_nll * rew_mask).sum() / rew_mask.sum().clamp(min=1.0)
        cont_loss = F.binary_cross_entropy_with_logits(cont_logits.float(), cont_bt.float()).mean()

        kl_loss, kl_val, _dyn_l, _rep_l = self.rssm.kl_loss(
            post["logit"],
            prior["logit"],
            free_bits=self.cfg.kl_free,
            dyn_scale=self.cfg.dyn_scale,
            rep_scale=self.cfg.rep_scale,
        )
        # Mask t=0 KL for mid-episode chunk starts (~is_first[:, 0]) so zero cold-start doesn't corrupt prior/init_deter
        kl_mask = torch.ones_like(kl_loss)
        kl_mask[:, 0] = is_first_bt[:, 0].float()
        kl_loss_mean = (kl_loss * kl_mask).sum() / kl_mask.sum().clamp(min=1.0)
        wm_loss = obs_loss + rew_loss + cont_loss + kl_loss_mean

        self.opt_wm.zero_grad(set_to_none=True)
        wm_loss.backward()
        nn.utils.clip_grad_norm_(self.wm_params, self.cfg.model_grad_clip)
        self.opt_wm.step()

        # --- 2. Imagination rollout under `torch.no_grad()` (Hafner et al., Nature 2025) ---
        self._update_slow_critic()
        H = int(self.cfg.imag_horizon)
        # Skip t=0 cold-start slice (T >= 8); episode starts still appear uniformly across t=1..T-1
        start = {k: v[:, 1:].detach().reshape(-1, *v.shape[2:]) for k, v in post.items()}

        with torch.no_grad():
            with torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=amp_en):
                st = start
                imag_feats = []
                imag_raws = []
                for _h in range(H):
                    f_h = self.rssm.get_feat(st)
                    act_h, raw_h = self.actor.sample_act(f_h, deterministic=False)
                    imag_feats.append(f_h)
                    imag_raws.append(raw_h)
                    st = self.rssm.img_step(st, act_h, deterministic=False)
                imag_feats.append(self.rssm.get_feat(st))
                feats_all = torch.stack(imag_feats, dim=0)   # (H+1, N, F)
                raws_h = torch.stack(imag_raws, dim=0)       # (H, N, A)

                rew_h = SymexpTwoHotDist(self.reward_head(feats_all[1:]), sym_bins=self._sym_bins).mean()
                cont_p = torch.sigmoid(self.cont_head(feats_all[1:]).squeeze(-1).float())
                disc_h = float(self.cfg.discount) * cont_p
                val_all = SymexpTwoHotDist(self.critic(feats_all), sym_bins=self._sym_bins).mean()
                slow_val = SymexpTwoHotDist(self.slow_critic(feats_all[:-1]), sym_bins=self._sym_bins).mean()

            target = self._lambda_return(
                rew_h.float(),
                val_all[1:].float(),
                disc_h.float(),
                bootstrap=val_all[-1].float(),
                lam=float(self.cfg.discount_lambda),
            )  # (H, N)
            weights = torch.cumprod(
                torch.cat([torch.ones_like(disc_h[:1]), disc_h[:-1]], dim=0), dim=0
            )  # (H, N)
            _offset, scale = self.return_ema.update_and_get(target)
            adv = ((target - val_all[:-1].float()) / scale).detach()

        # --- 3. Unified REINFORCE Actor update (single batched pass over (H, N, F)) ---
        feats_in = feats_all[:-1].detach()
        with torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=amp_en):
            d_actor = self.actor.dist(feats_in)
        logp_h = d_actor.log_prob(raws_h.detach()).sum(dim=-1)
        ents_h = d_actor.entropy().sum(dim=-1)
        actor_loss = -(weights * (logp_h * adv + float(self.cfg.actor_entropy) * ents_h)).mean()

        self.opt_actor.zero_grad(set_to_none=True)
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.ac_grad_clip)
        self.opt_actor.step()

        # --- 4. Critic update (symexp two-hot vs lambda-return + slow EMA critic) ---
        with torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=amp_en):
            v_logits = self.critic(feats_in)
        v_dist = SymexpTwoHotDist(v_logits, sym_bins=self._sym_bins)
        v_loss_mat = -v_dist.log_prob(target) - v_dist.log_prob(slow_val)
        critic_loss = (weights * v_loss_mat).mean()

        self.opt_critic.zero_grad(set_to_none=True)
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.ac_grad_clip)
        self.opt_critic.step()

        if not return_stats:
            return {}
        return {
            "wm_loss": round(float(wm_loss.item()), 4),
            "obs_loss": round(float(obs_loss.item()), 4),
            "rew_loss": round(float(rew_loss.item()), 4),
            "kl": round(float((kl_val * kl_mask).sum().item() / kl_mask.sum().clamp(min=1.0).item()), 4),
            "pi_loss": round(float(actor_loss.item()), 4),
            "v_loss": round(float(critic_loss.item()), 4),
            "ent": round(float(ents_h.mean().item()), 3),
            "ret_scale": round(float(scale.item()), 3),
        }
