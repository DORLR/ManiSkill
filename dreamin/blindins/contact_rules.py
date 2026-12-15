"""Contact rules (Handoff 1.3), the per-step action limit (Handoff 1.2) and episode termination, shared by the
PiPER sim rollouts (numpy), imagination (torch) and the real robot (numpy). One definition, two array backends;
`tests/test_contact_rules.py` checks that both backends agree step by step.

Per policy step t, given the force F_t (axial, pushing the plug out = positive), the axial position x_t,ax, and the
rule state (z_touch, retreating):
  0. a retreat is over when x_t,ax <= z_touch - 1.5 mm: retreating = False, z_touch reset. A voluntary back-off to
     the same depth also resets z_touch (the approach is over).
  1. touch registration (Qingxin 2026-12-15, answer C: one noisy Bota reading must not register a touch): with no
     z_touch set, z_touch := the axial position of the FIRST of two consecutive steps with F >= 1 N; a single
     reading F_t >= 3 N registers z_touch := x_t,ax at once (rule 2 acts immediately).
  2. entered := (z_touch set and x_t,ax - z_touch >= 2 mm) OR x_g,t,ax >= -6 mm (near the camera-estimated seat;
     Qingxin 2026-12-15, HANDOFF 7.4: a free aligned insertion first feels force at the bottom, which must not count
     as a face touch). x_g = x + eps is what the policy sees, so this is identical on the real robot.
  3. F_t >= 3 N and not entered -> retreating = True.
  4. retreating -> action := (-0.9, 0, 0, 0, 0, 0)            (rule 2, forced retreat)
     else F_t >= 1 N and not entered -> action[1:] := 0       (rule 1, no sliding on the face)
The action is the cmd increment (as in v2: cmd_t+1 = limits(cmd_t + a_t)). The axial coordinate may be x (sim,
imagination) or x_g (real robot): only differences of it are used, and eps is constant within an episode.

Imagination force (Handoff Section 7 + 7.4, replaces rule 4 of 1.3; Qingxin 2026-12-15):
  F_hat_t = k_ep * max(0, c_t,ax - z_block) * 1[not entered]
  z_block = -L (faceplate) unless every pin tip is within the 0.5 mm clearance of its own hole (lateral y and z,
  including the effect of rotation about the axis and tilt, from the port pin layout: privileged, imagination only),
  then 0 (seated bottom). c_t,ax = the current (executed) axial command; "entered" = the rule state BEFORE this
  step's update. A formula outside all networks.
  Alignment latch (answer A): alignment is judged when the pin tips cross the face plane (x_ax goes from <= -L to
  > -L) and kept while they stay past it (pins inside their holes are aligned by construction; the reading-based x
  can show 0.5-0.7 mm lateral error there). While the tips are in front of the face, the current alignment is used.
  Stop force in imagination (answer B): F_stop = k_ep * max(0, c_ax - z_block), WITHOUT the "not entered" factor,
  so pushing on at the seat fails at 14.7 N as in the sim.
"""
from __future__ import annotations

import numpy as np
import torch

F_TOUCH_N = 1.0
F_RETREAT_N = 3.0
ENTER_MM = 2.0
NEAR_SEAT_XG_MM = -6.0           # x_g axial >= this counts as entered (HANDOFF 7.4)
PIN_CLEARANCE_MM = 0.5           # per side (WMInsertion-v2 ports.CLEARANCE_M)
# Alignment tolerance used by the imagination F_hat only: clearance 0.5 + 0.3 mm reading error (Qingxin 2026-12-15,
# after the smoke5 acceptance sweep: 0.5 -> rule2 P 0.63 fail; 0.8 -> R/P 0.88/0.97 and 0.90/0.99 pass at +-2 steps)
F_HAT_ALIGN_TOL_MM = 0.8
ROT_LEVER_MM = 17.0
RETREAT_CLEAR_MM = 1.5
RETREAT_STEP_MM = 0.9
TRANS_STEP_MAX_MM = 0.9          # 3-D norm of the translation part of the action
F_STOP_N = 14.7
STRICT_HOLD_STEPS = 10


# ----------------------------------------------------------------------------------------------- numpy (sim / real)
class RuleStateNP:
    __slots__ = ("z_touch", "retreating", "pend")

    def __init__(self):
        self.z_touch = float("nan")
        self.retreating = False
        self.pend = float("nan")      # axial position of the previous step if its reading was >= 1 N


def limit_action_np(a: np.ndarray) -> np.ndarray:
    """Per-step translation limit: scale a[:3] to a 3-D norm <= 0.9 mm. Rotation is not clipped here; as in v2,
    tanh x ACT_SCALE (0.08) bounds the deterministic action, stochastic exploration is unclipped."""
    a = np.asarray(a, dtype=np.float64).copy()
    n = float(np.linalg.norm(a[:3]))
    if n > TRANS_STEP_MAX_MM:
        a[:3] *= TRANS_STEP_MAX_MM / n
    return a


def apply_rules_np(a: np.ndarray, f_ax: float, x_ax: float, st: RuleStateNP, xg_ax: float) -> tuple[np.ndarray, dict]:
    """Return the executed action and flags {touch_set, entered, rule1, rule2}. Mutates `st`."""
    a = np.asarray(a, dtype=np.float64).copy()
    if not np.isnan(st.z_touch) and x_ax <= st.z_touch - RETREAT_CLEAR_MM:
        st.retreating = False
        st.z_touch = float("nan")
    touch_set = False
    if np.isnan(st.z_touch):
        if f_ax >= F_TOUCH_N and not np.isnan(st.pend):
            st.z_touch, touch_set = float(st.pend), True
        elif f_ax >= F_RETREAT_N:
            st.z_touch, touch_set = float(x_ax), True
    st.pend = float(x_ax) if f_ax >= F_TOUCH_N else float("nan")
    entered = entered_np(x_ax, st, xg_ax)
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


def entered_np(x_ax: float, st: RuleStateNP, xg_ax: float) -> bool:
    return ((not np.isnan(st.z_touch)) and (x_ax - st.z_touch >= ENTER_MM)) or (xg_ax >= NEAR_SEAT_XG_MM)


def _rotvec_mat_np(r):
    th = float(np.linalg.norm(r))
    if th < 1e-12:
        return np.eye(3)
    k = r / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def aligned_np(x: np.ndarray, pins_yz_mm: np.ndarray, pin_mm: float) -> bool:
    """Every pin tip within the clearance of its own hole (lateral y, z in the seated plug frame = port axes).
    x: hand state relative to H* (mm, rotvec x 17); pins_yz_mm: (P, 2) pin centres in the plug frame."""
    R = _rotvec_mat_np(np.asarray(x[3:6], float) / ROT_LEVER_MM)
    tips = np.column_stack([np.full(len(pins_yz_mm), float(pin_mm)), np.asarray(pins_yz_mm, float)])
    off = np.asarray(x[:3], float)[None, :] + tips @ R.T - tips
    return bool(np.all(np.abs(off[:, 1:]) <= F_HAT_ALIGN_TOL_MM))


def hole_latch_np(latch_prev: bool, past_prev: bool, x: np.ndarray, pins_yz_mm, pin_mm: float):
    """Alignment latch. Returns (latch, past, bottom_blocks): bottom_blocks = the pins block at the seated bottom
    (aligned) rather than at the face."""
    past = bool(float(x[0]) > -float(pin_mm))
    aligned_now = aligned_np(x, pins_yz_mm, pin_mm)
    if not past:
        latch = False
    elif past_prev:
        latch = bool(latch_prev)
    else:
        latch = aligned_now
    return latch, past, (latch if past else aligned_now)


def f_stop_np(cmd: np.ndarray, pin_mm: float, k_n_per_mm: float, aligned: bool) -> float:
    """k_ep * max(0, c_ax - z_block), z_block = 0 if aligned else -L (no entered factor; for the 14.7 N stop)."""
    z_block = 0.0 if aligned else -float(pin_mm)
    return float(k_n_per_mm * max(0.0, float(cmd[0]) - z_block))


def f_hat_np(x: np.ndarray, cmd: np.ndarray, pin_mm: float, k_n_per_mm: float, entered: bool, aligned: bool) -> float:
    """Section 7.4: k_ep * max(0, c_ax - z_block) * 1[not entered], z_block = 0 if aligned else -L.
    `aligned` = bottom_blocks from hole_latch_np."""
    return 0.0 if entered else f_stop_np(cmd, pin_mm, k_n_per_mm, aligned)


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
            "retreating": torch.zeros((B,), dtype=torch.bool, device=device),
            "pend": torch.full((B,), float("nan"), device=device)}


def apply_rules_t(a: torch.Tensor, f_ax: torch.Tensor, x_ax: torch.Tensor, st: dict,
                  xg_ax: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """Batched twin of apply_rules_np. Returns (executed action, flags); updates `st` in place (new tensors)."""
    z = st["z_touch"]
    has = ~torch.isnan(z)
    clear = has & (x_ax <= z - RETREAT_CLEAR_MM)
    retreating = st["retreating"] & ~clear
    z = torch.where(clear, torch.full_like(z, float("nan")), z)
    has = ~torch.isnan(z)
    pend = st["pend"]
    t2 = (~has) & (f_ax >= F_TOUCH_N) & ~torch.isnan(pend)
    t3 = (~has) & ~t2 & (f_ax >= F_RETREAT_N)
    touch_set = t2 | t3
    z = torch.where(t2, pend, torch.where(t3, x_ax, z))
    st["pend"] = torch.where(f_ax >= F_TOUCH_N, x_ax, torch.full_like(x_ax, float("nan")))
    has = ~torch.isnan(z)
    entered = (has & (x_ax - torch.nan_to_num(z, nan=0.0) >= ENTER_MM)) | (xg_ax >= NEAR_SEAT_XG_MM)
    retreating = retreating | ((f_ax >= F_RETREAT_N) & ~entered)
    rule1 = (~retreating) & (f_ax >= F_TOUCH_N) & ~entered
    a_ret = torch.zeros_like(a)
    a_ret[:, 0] = -RETREAT_STEP_MM
    a_r1 = torch.cat([a[:, :1], torch.zeros_like(a[:, 1:])], dim=-1)
    a_exec = torch.where(retreating[:, None], a_ret, torch.where(rule1[:, None], a_r1, a))
    st["z_touch"], st["retreating"] = z, retreating
    return a_exec, {"touch_set": touch_set, "entered": entered, "rule1": rule1, "rule2": retreating}


def entered_t(x_ax: torch.Tensor, st: dict, xg_ax: torch.Tensor) -> torch.Tensor:
    z = st["z_touch"]
    return ((~torch.isnan(z)) & (x_ax - torch.nan_to_num(z, nan=0.0) >= ENTER_MM)) | (xg_ax >= NEAR_SEAT_XG_MM)


def _rotvec_mat_t(r: torch.Tensor) -> torch.Tensor:
    th = torch.linalg.norm(r, dim=-1, keepdim=True)
    k = r / th.clamp(min=1e-12)
    z0 = torch.zeros_like(k[:, 0])
    K = torch.stack([torch.stack([z0, -k[:, 2], k[:, 1]], -1), torch.stack([k[:, 2], z0, -k[:, 0]], -1),
                     torch.stack([-k[:, 1], k[:, 0], z0], -1)], dim=-2)
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    eye = torch.eye(3, dtype=r.dtype, device=r.device).expand(r.shape[0], 3, 3)
    return eye + s * K + (1 - c) * (K @ K)


def aligned_t(x: torch.Tensor, pins_yz_mm: torch.Tensor, pin_mask: torch.Tensor, pin_mm: torch.Tensor) -> torch.Tensor:
    """Batched aligned_np. pins_yz_mm (B, P, 2) padded, pin_mask (B, P) bool (True = real pin)."""
    R = _rotvec_mat_t(x[:, 3:6] / ROT_LEVER_MM)
    tips = torch.cat([pin_mm[:, None, None].expand(-1, pins_yz_mm.shape[1], 1), pins_yz_mm], dim=-1)
    off = x[:, None, :3] + tips @ R.transpose(1, 2) - tips
    ok = (off[..., 1:].abs() <= F_HAT_ALIGN_TOL_MM).all(dim=-1) | ~pin_mask
    return ok.all(dim=-1)


def hole_latch_t(latch_prev, past_prev, x, pins_yz_mm, pin_mask, pin_mm):
    """Batched hole_latch_np. Returns (latch, past, bottom_blocks)."""
    past = x[:, 0] > -pin_mm
    aligned_now = aligned_t(x, pins_yz_mm, pin_mask, pin_mm)
    latch = past & torch.where(past_prev, latch_prev, aligned_now)
    return latch, past, torch.where(past, latch, aligned_now)


def f_stop_t(cmd: torch.Tensor, pin_mm: torch.Tensor, k_n_per_mm: torch.Tensor, aligned: torch.Tensor) -> torch.Tensor:
    z_block = torch.where(aligned, torch.zeros_like(pin_mm), -pin_mm)
    return k_n_per_mm * (cmd[:, 0] - z_block).clamp(min=0.0)


def f_hat_t(x: torch.Tensor, cmd: torch.Tensor, pin_mm: torch.Tensor, k_n_per_mm: torch.Tensor,
            entered: torch.Tensor, aligned: torch.Tensor) -> torch.Tensor:
    """Section 7.4: k_ep * max(0, c_ax - z_block) * 1[not entered]; `aligned` = bottom_blocks from hole_latch_t."""
    return f_stop_t(cmd, pin_mm, k_n_per_mm, aligned) * (~entered).to(cmd.dtype)
