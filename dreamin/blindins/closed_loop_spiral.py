"""Scripted blind baseline on the policy observation [x_g, W_obs] (HANDOFF 12.1).

Same interface as `blindins.gru_policy.BlindGRUPolicy`: `reset(B)`, `act(obs (B, 12), noise) -> (a (B, 6), None)`,
`act_scale`. Uses x_g = obs[..., :6] only (ignores the wrench W_obs = obs[..., 6:]); no access to the true pose, eps
or the port (no contact rules, HANDOFF Section 10).
"""
from __future__ import annotations

import numpy as np
import torch

from blindins.core import ACT_SCALE
from blindins.gru_policy import POLICY_OBS_DIM, XG_DIM

LAT_GAIN = 0.5          # fraction of the lateral x_g offset corrected per step
LAT_STEP_MM = 0.3       # lateral correction cap per step (mm), keeps most of the 0.9 mm norm for the axial push
ROT_STEP_MM = 0.025     # rotation correction cap per step (lever-mm), IK-safe wrist step


class StraightPushController:
    """Push along +x of g at full axial step while steering x_g's lateral and rotation offsets towards the g axis."""

    def __init__(self):
        self.act_scale = ACT_SCALE.copy()

    def reset(self, batch_size: int = 1):
        _ = batch_size

    def act(self, obs: torch.Tensor, noise: bool = False):
        _ = noise
        if obs.ndim != 2 or obs.shape[1] != POLICY_OBS_DIM:
            raise ValueError(f"Expected (B, {POLICY_OBS_DIM}) tensor, got {tuple(obs.shape)}")
        x = obs[..., :XG_DIM].detach().cpu().numpy().astype(np.float64)
        a = np.zeros_like(x)
        a[:, 0] = self.act_scale[0]
        a[:, 1:3] = np.clip(-LAT_GAIN * x[:, 1:3], -LAT_STEP_MM, LAT_STEP_MM)
        a[:, 3:6] = np.clip(-x[:, 3:6], -ROT_STEP_MM, ROT_STEP_MM)
        return torch.as_tensor(a, dtype=obs.dtype, device=obs.device), None
