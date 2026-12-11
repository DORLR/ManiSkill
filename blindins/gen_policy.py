"""Lightweight State-Based Diffusion (`dm`) & Flow Matching (`fm`) Action-Chunking Policies.

Faithful pure-PyTorch adaptation of the user's ORCA imitation policies (`dm.py`, `fm.py`, `models/unet.py`)
to the exact 100% blind `eval_live_cam.py` proprioceptive interface (`HIST=8` frames of 18D `[xg, ug, da]`
+ 5D causal blind workspace coverage = 23D per frame, zero `H*`, zero CAD/port geometry, zero critic).

Methods:
  - `dm`: DDPM training (`num_train_timesteps=100`, `squaredcos_cap_v2` beta schedule, epsilon prediction)
          with exact `inference_steps`-step deterministic DDIM (`eta=0`, `clip_sample=True` `pred_x0` clamp)
          receding-horizon sampling (Chi et al., RSS 2023; Song et al., ICLR 2021; Nichol & Dhariwal, ICML 2021).
  - `fm`: Conditional Optimal-Transport Flow Matching (`x_t = (1-t) x_0 + t x_1`, velocity `x_1 - x_0`,
          continuous `t * 100.0` sinusoidal time embedding) with `inference_steps`-step Midpoint ODE integration
          (Lipman et al., ICLR 2023).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from blindins.core import HIST, OBS_DIM, _as_cloned_act_scale
from blindins.gru_policy import GRU_IN_DIM


def _squaredcos_cap_v2_betas(num_timesteps: int, max_beta: float = 0.999) -> torch.Tensor:
    """Exact `diffusers.DDPMScheduler(..., beta_schedule='squaredcos_cap_v2')` cosine beta schedule."""
    if int(num_timesteps) < 2:
        raise ValueError(f"num_timesteps must be >= 2, got {num_timesteps}")

    def alpha_bar_fn(t: float) -> float:
        return math.cos(((t + 0.008) / 1.008) * (math.pi / 2.0)) ** 2

    betas = []
    for i in range(int(num_timesteps)):
        t1 = float(i) / float(num_timesteps)
        t2 = float(i + 1) / float(num_timesteps)
        betas.append(min(1.0 - alpha_bar_fn(t2) / alpha_bar_fn(t1), float(max_beta)))
    return torch.tensor(betas, dtype=torch.float32)


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        if int(dim) < 2 or int(dim) % 2 != 0:
            raise ValueError(f"SinusoidalPosEmb dim must be even >= 2, got {dim}")
        self.dim = int(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        denom = max(half - 1, 1)
        scale = math.log(10000.0) / float(denom)
        freqs = torch.exp(torch.arange(half, device=x.device, dtype=torch.float32) * (-scale))
        args = x.to(dtype=torch.float32).unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([args.sin(), args.cos()], dim=-1)


class Conv1dBlock(nn.Module):
    def __init__(self, inp_channels: int, out_channels: int, kernel_size: int = 5, n_groups: int = 8):
        super().__init__()
        if int(out_channels) % int(n_groups) != 0:
            raise ValueError(f"out_channels={out_channels} not divisible by n_groups={n_groups}")
        self.block = nn.Sequential(
            nn.Conv1d(inp_channels, out_channels, kernel_size, padding=kernel_size // 2),
            nn.GroupNorm(n_groups, out_channels),
            nn.Mish(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ConditionalResidualBlock1D(nn.Module):
    """Stanford Diffusion Policy FiLM-conditioned 1D residual block (`cond_predict_scale=True`)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        cond_dim: int,
        kernel_size: int = 5,
        n_groups: int = 8,
    ):
        super().__init__()
        self.blocks = nn.ModuleList([
            Conv1dBlock(in_channels, out_channels, kernel_size=kernel_size, n_groups=n_groups),
            Conv1dBlock(out_channels, out_channels, kernel_size=kernel_size, n_groups=n_groups),
        ])
        self.out_channels = int(out_channels)
        self.cond_encoder = nn.Sequential(
            nn.Mish(),
            nn.Linear(cond_dim, out_channels * 2),
        )
        self.residual_conv = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        out = self.blocks[0](x)
        embed = self.cond_encoder(cond).reshape(cond.shape[0], 2, self.out_channels, 1)
        scale, bias = embed[:, 0], embed[:, 1]
        out = scale * out + bias
        out = self.blocks[1](out)
        return out + self.residual_conv(x)


class ConditionalUnet1D(nn.Module):
    """Lightweight 1D FiLM Conditional UNet for action-chunk denoising / velocity prediction."""

    def __init__(
        self,
        input_dim: int = 6,
        global_cond_dim: int = 256,
        diffusion_step_embed_dim: int = 128,
        down_dims: tuple[int, ...] = (64, 128, 256),
        kernel_size: int = 5,
        n_groups: int = 8,
    ):
        super().__init__()
        if len(down_dims) != 3:
            raise ValueError(f"Expected 3 UNet down_dims stages, got {down_dims}")
        all_dims = [int(input_dim)] + [int(d) for d in down_dims]
        start_dim = int(down_dims[0])
        dsed = int(diffusion_step_embed_dim)

        self.diffusion_step_encoder = nn.Sequential(
            SinusoidalPosEmb(dsed),
            nn.Linear(dsed, dsed * 4),
            nn.Mish(),
            nn.Linear(dsed * 4, dsed),
        )
        cond_dim = dsed + int(global_cond_dim)
        in_out = list(zip(all_dims[:-1], all_dims[1:]))

        mid_dim = all_dims[-1]
        self.mid_modules = nn.ModuleList([
            ConditionalResidualBlock1D(mid_dim, mid_dim, cond_dim, kernel_size=kernel_size, n_groups=n_groups),
            ConditionalResidualBlock1D(mid_dim, mid_dim, cond_dim, kernel_size=kernel_size, n_groups=n_groups),
        ])

        self.down_modules = nn.ModuleList([])
        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (len(in_out) - 1)
            self.down_modules.append(nn.ModuleList([
                ConditionalResidualBlock1D(dim_in, dim_out, cond_dim, kernel_size=kernel_size, n_groups=n_groups),
                ConditionalResidualBlock1D(dim_out, dim_out, cond_dim, kernel_size=kernel_size, n_groups=n_groups),
                nn.Conv1d(dim_out, dim_out, 3, stride=2, padding=1) if not is_last else nn.Identity(),
            ]))

        self.up_modules = nn.ModuleList([])
        for dim_in, dim_out in reversed(in_out[1:]):
            self.up_modules.append(nn.ModuleList([
                ConditionalResidualBlock1D(dim_out * 2, dim_in, cond_dim, kernel_size=kernel_size, n_groups=n_groups),
                ConditionalResidualBlock1D(dim_in, dim_in, cond_dim, kernel_size=kernel_size, n_groups=n_groups),
                nn.ConvTranspose1d(dim_in, dim_in, 4, stride=2, padding=1),
            ]))

        self.final_conv = nn.Sequential(
            Conv1dBlock(start_dim, start_dim, kernel_size=kernel_size, n_groups=n_groups),
            nn.Conv1d(start_dim, input_dim, 1),
        )

    def forward(self, sample: torch.Tensor, timestep: torch.Tensor, global_cond: torch.Tensor) -> torch.Tensor:
        # sample: (B, T, input_dim) -> (B, input_dim, T); T must be >= 4 and divisible by 4
        if sample.ndim != 3 or sample.shape[1] < 4 or sample.shape[1] % 4 != 0:
            raise ValueError(f"UNet expects sample (B, T>=4 and T%4==0, D), got {tuple(sample.shape)}")
        x = sample.transpose(1, 2)
        if timestep.ndim == 0:
            timestep = timestep.expand(sample.shape[0])
        t_feat = self.diffusion_step_encoder(timestep.to(device=sample.device, dtype=torch.float32))
        cond = torch.cat([t_feat, global_cond], dim=-1)

        h_skips: list[torch.Tensor] = []
        for ind, (res1, res2, downsample) in enumerate(self.down_modules):
            x = res1(x, cond)
            x = res2(x, cond)
            if ind >= 1:
                h_skips.append(x)
            x = downsample(x)

        for mid in self.mid_modules:
            x = mid(x, cond)

        for res1, res2, upsample in self.up_modules:
            x = torch.cat([x, h_skips.pop()], dim=1)
            x = res1(x, cond)
            x = res2(x, cond)
            x = upsample(x)

        x = self.final_conv(x)
        return x.transpose(1, 2)


class BlindChunkGenPolicy(nn.Module):
    """Blind receding-horizon Diffusion (`dm`) or Flow Matching (`fm`) action-chunking policy.

    Implements the exact `.reset(B, seed=...)` + `.act(obs_144, noise=False)` deployment interface.
    """

    def __init__(
        self,
        method: str = "dm",
        chunk_horizon: int = 8,
        n_action_steps: int = 2,
        cond_dim: int = 256,
        down_dims: tuple[int, ...] = (64, 128, 256),
        noise_steps: int = 100,
        inference_steps: int = 16,
        act_scale=None,
    ):
        super().__init__()
        m = str(method).lower()
        if m not in ("dm", "fm"):
            raise ValueError(f"method must be 'dm' or 'fm', got {method!r}")
        if int(chunk_horizon) < 4 or int(chunk_horizon) % 4 != 0:
            raise ValueError(f"chunk_horizon must be divisible by 4 and >= 4, got {chunk_horizon}")
        if not (1 <= int(n_action_steps) <= int(chunk_horizon)):
            raise ValueError(f"n_action_steps must lie in [1, {chunk_horizon}], got {n_action_steps}")
        if int(cond_dim) < 1:
            raise ValueError(f"cond_dim must be >= 1, got {cond_dim}")
        if int(noise_steps) < 2 or int(inference_steps) < 1:
            raise ValueError(f"Invalid noise_steps={noise_steps} or inference_steps={inference_steps}")

        self.method = m
        self.chunk_horizon = int(chunk_horizon)
        self.n_action_steps = int(n_action_steps)
        self.cond_dim = int(cond_dim)
        self.down_dims = tuple(int(d) for d in down_dims)
        self.noise_steps = int(noise_steps)
        self.inference_steps = int(inference_steps)

        self.register_buffer("mu", torch.zeros(GRU_IN_DIM))
        self.register_buffer("sd", torch.ones(GRU_IN_DIM))
        self.register_buffer("act_scale", _as_cloned_act_scale(act_scale))

        betas = _squaredcos_cap_v2_betas(self.noise_steps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))

        self.obs_encoder = nn.Sequential(
            nn.Linear(HIST * GRU_IN_DIM, self.cond_dim),
            nn.LayerNorm(self.cond_dim),
            nn.Mish(),
            nn.Linear(self.cond_dim, self.cond_dim),
            nn.LayerNorm(self.cond_dim),
            nn.Mish(),
        )
        self.unet = ConditionalUnet1D(
            input_dim=6,
            global_cond_dim=self.cond_dim,
            diffusion_step_embed_dim=128,
            down_dims=self.down_dims,
            kernel_size=5,
            n_groups=8,
        )

        # Streaming deployment state (reset before each episode; CPU RNG guarantees exact CPU/CUDA parity)
        self._xg0: torch.Tensor | None = None
        self._cov: torch.Tensor | None = None
        self._cov_hist: torch.Tensor | None = None
        self._chunk_buf: torch.Tensor | None = None
        self._chunk_idx: int = 0
        self._eval_seed: int = 20261206
        self._eval_gen: torch.Generator | None = None

    def set_stats(self, x23_flat: torch.Tensor) -> None:
        if x23_flat.ndim != 2 or x23_flat.shape[0] < 2 or x23_flat.shape[1] != GRU_IN_DIM:
            raise ValueError(f"Expected (N>=2, {GRU_IN_DIM}), got {tuple(x23_flat.shape)}")
        if not bool(torch.isfinite(x23_flat).all().item()):
            raise ValueError("Non-finite values in BlindChunkGenPolicy.set_stats")
        self.mu.copy_(x23_flat.mean(0))
        sd = x23_flat.std(0)
        self.sd.copy_(torch.where(sd < 1e-2, torch.ones_like(sd), sd))

    def encode_obs_window(self, x23_win: torch.Tensor) -> torch.Tensor:
        """Encode causal `(B, HIST, 23)` blind sequence into `(B, cond_dim)`."""
        if x23_win.ndim != 3 or x23_win.shape[1] != HIST or x23_win.shape[2] != GRU_IN_DIM:
            raise ValueError(f"Expected (B, {HIST}, {GRU_IN_DIM}), got {tuple(x23_win.shape)}")
        xn = (x23_win - self.mu.view(1, 1, -1)) / self.sd.view(1, 1, -1)
        return self.obs_encoder(xn.reshape(x23_win.shape[0], HIST * GRU_IN_DIM))

    def compute_loss(self, x23_win: torch.Tensor, u_chunk: torch.Tensor) -> torch.Tensor:
        """Compute training MSE loss (`dm`: epsilon prediction; `fm`: CondOT velocity prediction)."""
        if u_chunk.ndim != 3 or u_chunk.shape[1] != self.chunk_horizon or u_chunk.shape[2] != 6:
            raise ValueError(f"Expected u_chunk (B, {self.chunk_horizon}, 6), got {tuple(u_chunk.shape)}")
        B = u_chunk.shape[0]
        cond = self.encode_obs_window(x23_win)

        if self.method == "dm":
            t_int = torch.randint(0, self.noise_steps, (B,), device=u_chunk.device, dtype=torch.long)
            noise = torch.randn_like(u_chunk)
            sa = self.sqrt_alphas_cumprod[t_int].view(B, 1, 1)
            sb = self.sqrt_one_minus_alphas_cumprod[t_int].view(B, 1, 1)
            noisy = sa * u_chunk + sb * noise
            pred_eps = self.unet(noisy, t_int.to(dtype=torch.float32), global_cond=cond)
            return F.mse_loss(pred_eps, noise)

        # Flow Matching (`CondOTScheduler` linear path, continuous time scaled by 100.0 matching ORCA `fm.py`)
        t_cont = torch.rand((B,), device=u_chunk.device, dtype=u_chunk.dtype)
        x0 = torch.randn_like(u_chunk)
        t_view = t_cont.view(B, 1, 1)
        xt = (1.0 - t_view) * x0 + t_view * u_chunk
        target_v = u_chunk - x0
        pred_v = self.unet(xt, t_cont * 100.0, global_cond=cond)
        return F.mse_loss(pred_v, target_v)

    @torch.no_grad()
    def sample_chunk(self, x23_win: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        """Sample normalized action chunk `(B, chunk_horizon, 6)` in `[-1, 1]`."""
        B = x23_win.shape[0]
        dev = x23_win.device
        cond = self.encode_obs_window(x23_win)
        if generator is not None:
            x = torch.randn((B, self.chunk_horizon, 6), device=generator.device, dtype=torch.float32, generator=generator).to(dev)
        else:
            x = torch.randn((B, self.chunk_horizon, 6), device=dev, dtype=torch.float32)

        if self.method == "dm":
            # Exact `n_inf`-step deterministic DDIM (`eta=0.0`, `clip_sample=True` matching diffusers & Chi et al. RSS 2023)
            n_inf = min(self.inference_steps, self.noise_steps)
            if n_inf == 1:
                t_unique = [self.noise_steps - 1]
            else:
                t_steps = [
                    int(round(float(self.noise_steps - 1) * float(n_inf - 1 - i) / float(n_inf - 1)))
                    for i in range(n_inf)
                ]
                t_unique = []
                for ts in t_steps:
                    if not t_unique or ts < t_unique[-1]:
                        t_unique.append(ts)

            for idx, t_cur in enumerate(t_unique):
                t_tensor = torch.full((B,), float(t_cur), device=dev, dtype=torch.float32)
                eps_pred = self.unet(x, t_tensor, global_cond=cond)
                ab_t = self.alphas_cumprod[t_cur]
                sqrt_ab_t = torch.sqrt(ab_t)
                sqrt_1m_ab_t = torch.sqrt(1.0 - ab_t)
                pred_x0 = ((x - sqrt_1m_ab_t * eps_pred) / sqrt_ab_t.clamp(min=1e-6)).clamp(-1.0, 1.0)
                if idx + 1 < len(t_unique):
                    t_prev = t_unique[idx + 1]
                    ab_prev = self.alphas_cumprod[t_prev]
                    x = torch.sqrt(ab_prev) * pred_x0 + torch.sqrt(1.0 - ab_prev) * eps_pred
                else:
                    x = pred_x0
            return x.clamp(-1.0, 1.0)

        # Flow Matching: `inference_steps`-step Midpoint ODE integration matching ORCA `fm.py`
        n_inf = self.inference_steps
        dt = 1.0 / float(n_inf)
        for i in range(n_inf):
            t0 = float(i) * dt
            t_mid = t0 + 0.5 * dt
            k1 = self.unet(x, torch.full((B,), t0 * 100.0, device=dev, dtype=torch.float32), global_cond=cond)
            x_mid = x + 0.5 * dt * k1
            k2 = self.unet(x_mid, torch.full((B,), t_mid * 100.0, device=dev, dtype=torch.float32), global_cond=cond)
            x = x + dt * k2
        return x.clamp(-1.0, 1.0)

    def reset(self, batch_size: int = 1, seed: int = 20261206) -> None:
        self._xg0 = None
        self._cov = None
        self._cov_hist = None
        self._chunk_buf = None
        self._chunk_idx = 0
        self._eval_seed = int(seed) & 0x7FFFFFFF
        gen = torch.Generator(device="cpu")
        gen.manual_seed(self._eval_seed)
        self._eval_gen = gen

    @torch.no_grad()
    def act(self, obs: torch.Tensor, noise: bool = False):
        """Exact `eval_live_cam.py` deployment API: `(B, 144)` -> `(a_mm (B, 6), None)`."""
        if obs.ndim != 2 or obs.shape[1] != OBS_DIM:
            raise ValueError(f"BlindChunkGenPolicy.act expects (B, {OBS_DIM}), got {tuple(obs.shape)}")
        dev = self.act_scale.device
        dtype = self.act_scale.dtype
        obs_d = obs.to(device=dev, dtype=dtype)
        B = obs_d.shape[0]
        f18_hist = obs_d.reshape(B, HIST, 18)
        f18_cur = f18_hist[:, -1, :]
        xg = f18_cur[:, :6]

        if (
            self._xg0 is None
            or self._xg0.shape[0] != B
            or self._xg0.device != dev
            or self._xg0.dtype != dtype
        ):
            self._xg0 = xg.detach().clone()
            self._cov = torch.zeros((B, 5), dtype=dtype, device=dev)
            self._cov_hist = torch.zeros((B, HIST, 5), dtype=dtype, device=dev)
            self._chunk_buf = None
            self._chunk_idx = 0
            if self._eval_gen is None:
                self._eval_gen = torch.Generator(device="cpu")
                self._eval_gen.manual_seed(self._eval_seed)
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
            self._cov_hist = torch.cat([self._cov_hist[:, 1:, :], self._cov[:, None, :]], dim=1)

        if self._chunk_buf is None or self._chunk_idx >= self.n_action_steps:
            x23_win = torch.cat([f18_hist, self._cov_hist], dim=-1)
            gen = None if noise else self._eval_gen
            self._chunk_buf = self.sample_chunk(x23_win, generator=gen)
            self._chunk_idx = 0

        u = self._chunk_buf[:, self._chunk_idx, :]
        self._chunk_idx += 1
        a = u * self.act_scale
        return a, None
