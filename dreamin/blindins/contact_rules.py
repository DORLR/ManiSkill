"""Contact rules (Handoff 1.3), the per-step action limit (Handoff 1.2) and episode termination, shared by the
PiPER sim rollouts (numpy), imagination (torch) and the real robot (numpy). One definition, two array backends;
`tests/test_contact_rules.py` checks that both backends agree step by step.

Per policy step t, given the force F_t (axial, pushing the plug out = positive), the axial position x_t,ax, and the
rule state (z_touch, retreating):
  0. a retreat is over when x_t,ax <= z_touch - 1.5 mm: retreating = False, z_touch reset. A voluntary back-off to
     the same depth also resets z_touch (the approach is over).
  1. z_touch := x_t,ax when F_t >= 1 N and no z_touch is set (first touch of the current approach).
  2. entered := z_touch set and x_t,ax - z_touch >= 2 mm.
  3. F_t >= 3 N and not entered -> retreating = True.
  4. retreating -> action := (-0.9, 0, 0, 0, 0, 0)            (rule 2, forced retreat)
     else F_t >= 1 N and not entered -> action[1:] := 0       (rule 1, no sliding on the face)
The action is the cmd increment (as in v2: cmd_t+1 = limits(cmd_t + a_t)). The axial coordinate may be x (sim,
imagination) or x_g (real robot): only differences of it are used, and eps is constant within an episode.

Imagination force (Handoff Section 7, replaces rule 4 of 1.3; Qingxin 2026-12-15):
  F_hat_t = k_ep * max(0, c_t,ax - z_face) * 1[not entered],  z_face = -pin (H* frame), i.e. k_ep * max(0, c_ax + L).
  c_t,ax = the current (executed) axial command; "entered" = the rule state BEFORE this step's update
  (z_touch set and x_t,ax - z_touch >= 2 mm). A formula outside all networks.
"""
from __future__ import annotations

import numpy as np
import torch

F_TOUCH_N = 1.0
F_RETREAT_N = 3.0
ENTER_MM = 2.0
RETREAT_CLEAR_MM = 1.5
RETREAT_STEP_MM = 0.9
TRANS_STEP_MAX_MM = 0.9          # 3-D norm of the translation part of the action
F_STOP_N = 14.7
STRICT_HOLD_STEPS = 10


# ----------------------------------------------------------------------------------------------- numpy (sim / real)
class RuleStateNP:
    __slots__ = ("z_touch", "retreating")

    def __init__(self):
        self.z_touch = float("nan")
        self.retreating = False


def limit_action_np(a: np.ndarray) -> np.ndarray:
    """Per-step translation limit: scale a[:3] to a 3-D norm <= 0.9 mm (rotation keeps the per-axis 0.08 clip)."""
    a = np.asarray(a, dtype=np.float64).copy()
    n = float(np.linalg.norm(a[:3]))
    if n > TRANS_STEP_MAX_MM:
        a[:3] *= TRANS_STEP_MAX_MM / n
    return a


def apply_rules_np(a: np.ndarray, f_ax: float, x_ax: float, st: RuleStateNP) -> tuple[np.ndarray, dict]:
    """Return the executed action and flags {touch_set, entered, rule1, rule2}. Mutates `st`."""
    a = np.asarray(a, dtype=np.float64).copy()
    if not np.isnan(st.z_touch) and x_ax <= st.z_touch - RETREAT_CLEAR_MM:
        st.retreating = False
        st.z_touch = float("nan")
    touch_set = False
    if np.isnan(st.z_touch) and f_ax >= F_TOUCH_N:
        st.z_touch = float(x_ax)
        touch_set = True
    entered = (not np.isnan(st.z_touch)) and (x_ax - st.z_touch >= ENTER_MM)
    if f_ax >= F_RETREAT_N and not entered:
        st.retreating = True
    rule1 = False
    if st.retreating:
        a[:] = 0.0
        a[0] = -RETREAT_STEP_MM
    elif f_ax >= F_TOUCH_N and not entered:
        a[1:] = 0.0
        rule1 = True
    return a, {"touch_set": touch_set, "entered": bool(entered), "rule1": rule1, "rule2": bool(st.retreating)}


def entered_np(x_ax: float, st: RuleStateNP) -> bool:
    return (not np.isnan(st.z_touch)) and (x_ax - st.z_touch >= ENTER_MM)


def f_hat_np(x: np.ndarray, cmd: np.ndarray, pin_mm: float, k_n_per_mm: float, entered: bool) -> float:
    """Section 7: k_ep * max(0, c_ax + L) * 1[not entered]."""
    return 0.0 if entered else float(k_n_per_mm * max(0.0, float(cmd[0]) + float(pin_mm)))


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
    return {"z_touch": torch.full((B,), float("nan"), device=device),
            "retreating": torch.zeros((B,), dtype=torch.bool, device=device)}


def apply_rules_t(a: torch.Tensor, f_ax: torch.Tensor, x_ax: torch.Tensor, st: dict) -> tuple[torch.Tensor, dict]:
    """Batched twin of apply_rules_np. Returns (executed action, flags); updates `st` in place (new tensors)."""
    z = st["z_touch"]
    has = ~torch.isnan(z)
    clear = has & (x_ax <= z - RETREAT_CLEAR_MM)
    retreating = st["retreating"] & ~clear
    z = torch.where(clear, torch.full_like(z, float("nan")), z)
    has = ~torch.isnan(z)
    touch_set = (~has) & (f_ax >= F_TOUCH_N)
    z = torch.where(touch_set, x_ax, z)
    has = ~torch.isnan(z)
    entered = has & (x_ax - torch.nan_to_num(z, nan=0.0) >= ENTER_MM)
    retreating = retreating | ((f_ax >= F_RETREAT_N) & ~entered)
    rule1 = (~retreating) & (f_ax >= F_TOUCH_N) & ~entered
    a_ret = torch.zeros_like(a)
    a_ret[:, 0] = -RETREAT_STEP_MM
    a_r1 = torch.cat([a[:, :1], torch.zeros_like(a[:, 1:])], dim=-1)
    a_exec = torch.where(retreating[:, None], a_ret, torch.where(rule1[:, None], a_r1, a))
    st["z_touch"], st["retreating"] = z, retreating
    return a_exec, {"touch_set": touch_set, "entered": entered, "rule1": rule1, "rule2": retreating}


def entered_t(x_ax: torch.Tensor, st: dict) -> torch.Tensor:
    z = st["z_touch"]
    return (~torch.isnan(z)) & (x_ax - torch.nan_to_num(z, nan=0.0) >= ENTER_MM)


def f_hat_t(x: torch.Tensor, cmd: torch.Tensor, pin_mm: torch.Tensor, k_n_per_mm: torch.Tensor,
            entered: torch.Tensor) -> torch.Tensor:
    """Section 7: k_ep * max(0, c_ax + L) * 1[not entered]. `x` unused (kept for call symmetry)."""
    return k_n_per_mm * (cmd[:, 0] + pin_mm).clamp(min=0.0) * (~entered).to(cmd.dtype)
