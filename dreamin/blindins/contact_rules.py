"""Contact rules, per-step action limit and command limits (HANDOFF Section 9.1), shared by the PiPER sim (numpy),
imagination (torch) and the real robot (numpy). One definition, two array backends; `tests/test_contact_rules.py`
checks that both agree step by step.

F_t = axial force at the end of step t (+ = pushing the plug out of the board). Sim / robot: Bota axial reading at
the last tick; imagination: the world model's force output plus Bota noise.
  R2: F_t >= 3 N (and not already retreating) -> retreat: the actions are replaced by (-0.9, 0, 0, 0, 0, 0) until
      the axial position is 1.5 mm behind the axial position at which R2 fired; then the policy resumes.
  R1: otherwise, F_t >= 1 N -> the lateral and rotation components of the action are set to 0 (axial only).
The action is the command increment (as in v2: cmd_t+1 = limits(cmd_t + a_t)). The axial coordinate may be x (sim,
imagination) or x_g (robot): only differences of it are used, and eps is constant within an episode.
"""
from __future__ import annotations

import numpy as np
import torch

F_R1_N = 1.0
F_R2_N = 3.0
RETREAT_CLEAR_MM = 1.5
RETREAT_STEP_MM = 0.9
TRANS_STEP_MAX_MM = 0.9          # 3-D norm of the translation part of the action
F_STOP_N = 14.7


# ----------------------------------------------------------------------------------------------- numpy (sim / real)
class RuleStateNP:
    __slots__ = ("retreating", "x_end")

    def __init__(self):
        self.retreating = False
        self.x_end = float("nan")     # axial position that ends the current retreat (R2 position - 1.5 mm)


def limit_action_np(a: np.ndarray) -> np.ndarray:
    """Per-step translation limit: scale a[:3] to a 3-D norm <= 0.9 mm. Rotation is not clipped here; as in v2,
    tanh x ACT_SCALE (0.08) bounds the deterministic action, stochastic exploration is unclipped."""
    a = np.asarray(a, dtype=np.float64).copy()
    n = float(np.linalg.norm(a[:3]))
    if n > TRANS_STEP_MAX_MM:
        a[:3] *= TRANS_STEP_MAX_MM / n
    return a


def apply_rules_np(a: np.ndarray, f_ax: float, x_ax: float, st: RuleStateNP) -> tuple[np.ndarray, dict]:
    """Return the executed action and flags {rule1, rule2, r2_fire}. Mutates `st`."""
    a = np.asarray(a, dtype=np.float64).copy()
    if st.retreating and x_ax <= st.x_end:
        st.retreating = False                       # 1.5 mm behind the R2 position: the policy resumes
    fire = (not st.retreating) and f_ax >= F_R2_N
    if fire:
        st.retreating, st.x_end = True, x_ax - RETREAT_CLEAR_MM
    rule1 = False
    if st.retreating:
        a[:] = 0.0
        a[0] = -RETREAT_STEP_MM
    elif f_ax >= F_R1_N:
        a[1:] = 0.0
        rule1 = True
    return a, {"rule1": rule1, "rule2": bool(st.retreating), "r2_fire": bool(fire)}


def apply_cmd_limits_np(cmd, a, x, eps, box, u_cap):
    """numpy twin of core.apply_cmd_limits (box around g, 6-D lead cap)."""
    new_cmd = np.clip(cmd + a, -eps - box, -eps + box)
    lead = new_cmd - x
    n = float(np.linalg.norm(lead))
    if n > u_cap:
        lead = lead * (u_cap / n)
    return x + lead


# ----------------------------------------------------------------------------------------------- torch (imagination)
def limit_action_t(a: torch.Tensor) -> torch.Tensor:
    n = torch.linalg.norm(a[..., :3], dim=-1, keepdim=True)
    s = (TRANS_STEP_MAX_MM / n.clamp(min=1e-9)).clamp(max=1.0)
    return torch.cat([a[..., :3] * s, a[..., 3:]], dim=-1)


def init_rule_state_t(B: int, device) -> dict[str, torch.Tensor]:
    return {"retreating": torch.zeros((B,), dtype=torch.bool, device=device),
            "x_end": torch.full((B,), float("nan"), device=device)}


def apply_rules_t(a: torch.Tensor, f_ax: torch.Tensor, x_ax: torch.Tensor, st: dict) -> tuple[torch.Tensor, dict]:
    """Batched twin of apply_rules_np. Returns (executed action, flags); updates `st` in place (new tensors)."""
    ret = st["retreating"] & ~(x_ax <= st["x_end"])
    fire = ~ret & (f_ax >= F_R2_N)
    x_end = torch.where(fire, x_ax - RETREAT_CLEAR_MM, st["x_end"])
    ret = ret | fire
    rule1 = ~ret & (f_ax >= F_R1_N)
    a_ret = torch.zeros_like(a)
    a_ret[..., 0] = -RETREAT_STEP_MM
    a_r1 = torch.cat([a[..., :1], torch.zeros_like(a[..., 1:])], dim=-1)
    a_out = torch.where(ret[..., None], a_ret, torch.where(rule1[..., None], a_r1, a))
    st["retreating"], st["x_end"] = ret, x_end
    return a_out, {"rule1": rule1, "rule2": ret, "r2_fire": fire}
