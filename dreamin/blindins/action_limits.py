"""Per-step action limit and command limits, shared by the PiPER sim (numpy), imagination (torch) and the robot
(HANDOFF Section 10.1: no contact rules; the executed action is the policy action after the 0.9 mm per-step
translation limit, then the v2 command box / lead cap)."""
from __future__ import annotations

import numpy as np
import torch

TRANS_STEP_MAX_MM = 0.9          # 3-D norm of the translation part of the action
F_STOP_N = 14.7                  # the cell's force stop (sim: any tick |F_ax| or |F_lat|; imagination: predicted |F|)


def limit_action_np(a: np.ndarray) -> np.ndarray:
    """Scale a[:3] to a 3-D norm <= 0.9 mm. Rotation is not clipped here; as in v2, tanh x ACT_SCALE (0.08) bounds
    the deterministic action, stochastic exploration is unclipped."""
    a = np.asarray(a, dtype=np.float64).copy()
    n = float(np.linalg.norm(a[:3]))
    if n > TRANS_STEP_MAX_MM:
        a[:3] *= TRANS_STEP_MAX_MM / n
    return a


def limit_action_t(a: torch.Tensor) -> torch.Tensor:
    n = torch.linalg.norm(a[..., :3], dim=-1, keepdim=True)
    s = (TRANS_STEP_MAX_MM / n.clamp(min=1e-9)).clamp(max=1.0)
    return torch.cat([a[..., :3] * s, a[..., 3:]], dim=-1)


def apply_cmd_limits_np(cmd, a, x, eps, box, u_cap):
    """numpy twin of core.apply_cmd_limits (box around g, 6-D lead cap)."""
    new_cmd = np.clip(cmd + a, -eps - box, -eps + box)
    lead = new_cmd - x
    n = float(np.linalg.norm(lead))
    if n > u_cap:
        lead = lead * (u_cap / n)
    return x + lead
