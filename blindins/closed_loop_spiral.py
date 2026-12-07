"""Model-free physical search baselines for 6-DoF blind peg-in-hole insertion.

All controllers strictly obey the identical blind interface as `blindins.core.MLPPolicy`:
  - Input at each control step t: `obs` of shape (B, HIST * 18), where the latest frame
    `obs[:, -18:]` is `[xg(6), ug(6), da(6)]` in tip-mm (`xg = x + eps`, `ug = cmd_{t-1} - x`,
    `da = cmd_{t-1} - cmd_{t-2}`).
  - Output: `(a, None)` where `a` has shape `(B, 6)` clipped to `[-ACT_SCALE, +ACT_SCALE]`.
  - Zero access to true pose `x`, `eps`, `H*`, port ID, force/torque sensors, or vision.

Key algebraic invariances exploited by `ClosedLoopSpiralController` (Park et al., IEEE TIE 2017):
  1. `ug = cmd_{t-1} - x` is 100% invariant to unknown `eps` (exact physical compliance deflection).
  2. `cmd_g_prev = xg + ug = (x + eps) + (cmd_{t-1} - x) = cmd_{t-1} + eps` recovers the exact
     previous command in the `g` frame without knowing `eps`.
  3. Within an episode (`eps` constant), `xg[0] - x0_face == x[0] - x0_true_face` measures exact
     physical axial pocket dip / drop-in past the faceplate.
  4. Wrist orientation lead `||cmd_g[3:6] - xg[3:6]||_inf <= rot_step_cap_mm` keeps single-step
     rotational twist strictly inside `mplib` single-seed `1e-5` IK convergence basin, with
     automatic blind backoff whenever a step exhibits zero FK motion (`max(|xg - xg_prev|) < 1e-6`).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np
import torch

from blindins.core import ACT_SCALE, HIST


@dataclass
class SpiralCfg:
    u_approach_mm: float = 0.85       # Axial approach lead cmd_0 - x_0 during free-space approach
    min_approach_mm: float = 1.50     # Min physical advance xg[0] - xg_init0 before contact lock (standoff >= 2mm)
    u_contact_mm: float = 0.45        # Axial compliance lag ug[0] threshold to confirm faceplate contact
    contact_vel_mm: float = 0.08      # Max 2-step axial motion |dx0| to confirm rigid stop on faceplate
    u_preload_mm: float = 0.72        # Normal axial preload lead cmd_0 - x_0 during faceplate spiral (< 1.90)
    u_insert_mm: float = 1.68         # Axial push lead cmd_0 - x_0 during COMPLIANT_INSERT (< 1.95)
    pitch_mm: float = 0.42            # Radial spacing per 2*pi revolution (< 0.5mm radial hole clearance)
    v_lat_mm: float = 0.26            # Tangential sweep speed along Archimedes spiral (mm/step)
    dip_dwell_mm: float = 0.16        # Early axial pocket-dip threshold triggering 5x lateral dwell + preload boost
    r_max_mm: float = 3.50            # Commanded outer radius around gravity-compensated contact center
    drop_thresh_mm: float = 0.40      # Axial advance past x0_face triggering COMPLIANT_INSERT (> 0.08)
    rx_dither_mm: float = 0.22        # Axial roll clocking dither amplitude on dim 3 during spiral (tip-mm)
    rx_dither_omega: float = 0.14     # Roll dither angular frequency (rad/step)
    rot_step_cap_mm: float = 0.025    # Max wrist orientation lead |cmd_g[3:6] - xg[3:6]| for IK branch safety
    lat_insert_keep: float = 0.10     # Fraction [0,1] of ug[1:3] kept during insert (gravity support vs release)
    wrist_compliance: float = 0.78    # 0.0 = hold g-orientation (0), 1.0 = full passive follow xg[3:6] inside hole
    enable_recovery: bool = True      # Re-enter spiral if shallow rim catch (< 3.0mm past face) stalls for 18 steps
    free_entry_mm: float = 7.0        # APPROACH advance beyond which a contact-free hole entry is assumed (v2: > far gap)

    def __post_init__(self):
        if not (0.0 < self.u_approach_mm < 1.95):
            raise ValueError(f"u_approach_mm must be in (0, 1.95), got {self.u_approach_mm}")
        if not (self.min_approach_mm >= 0.0 and math.isfinite(self.min_approach_mm)):
            raise ValueError(f"min_approach_mm must be finite >= 0, got {self.min_approach_mm}")
        if not (self.u_contact_mm > 0.0 and math.isfinite(self.u_contact_mm)):
            raise ValueError(f"u_contact_mm must be finite > 0, got {self.u_contact_mm}")
        if not (self.contact_vel_mm > 0.0 and math.isfinite(self.contact_vel_mm)):
            raise ValueError(f"contact_vel_mm must be finite > 0, got {self.contact_vel_mm}")
        if not (0.0 < self.u_preload_mm < 1.90):
            raise ValueError(f"u_preload_mm must be in (0, 1.90), got {self.u_preload_mm}")
        if not (0.0 < self.u_insert_mm < 1.98):
            raise ValueError(f"u_insert_mm must be in (0, 1.98), got {self.u_insert_mm}")
        if not (self.drop_thresh_mm > 0.08 and math.isfinite(self.drop_thresh_mm)):
            raise ValueError(f"drop_thresh_mm must be finite > 0.08, got {self.drop_thresh_mm}")
        if not (0.0 <= self.dip_dwell_mm <= self.drop_thresh_mm):
            raise ValueError(f"dip_dwell_mm must be in [0, drop_thresh_mm], got {self.dip_dwell_mm}")
        if not (
            math.isfinite(self.pitch_mm) and self.pitch_mm > 0.0
            and math.isfinite(self.v_lat_mm) and self.v_lat_mm > 0.0
            and math.isfinite(self.r_max_mm) and self.r_max_mm > 0.05
        ):
            raise ValueError("pitch_mm, v_lat_mm must be finite > 0 and r_max_mm must be finite > 0.05")
        if not (0.002 <= self.rot_step_cap_mm <= 0.15):
            raise ValueError(f"rot_step_cap_mm must be in [0.002, 0.15], got {self.rot_step_cap_mm}")
        if not (math.isfinite(self.free_entry_mm) and self.free_entry_mm > self.min_approach_mm):
            raise ValueError(
                f"free_entry_mm must be finite and > min_approach_mm ({self.min_approach_mm}), got {self.free_entry_mm}"
            )

    def to_dict(self) -> dict:
        return asdict(self)


def _extract_blind_kinematics(obs_1d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Extract (xg(6), ug(6), xg_prev1(6), dx0_2step) strictly from blind (HIST*18,) vector."""
    if HIST < 3:
        raise ValueError(f"HIST must be >= 3, got {HIST}")
    if obs_1d.shape != (HIST * 18,):
        raise ValueError(f"Expected ({HIST * 18},), got {obs_1d.shape}")
    xg = obs_1d[-18:-12]
    ug = obs_1d[-12:-6]
    xg_prev1 = obs_1d[-2 * 18 : -2 * 18 + 6]
    xg_prev2 = obs_1d[-3 * 18 : -3 * 18 + 6]
    dx0_2step = float(xg[0] - xg_prev2[0])
    return xg, ug, xg_prev1, dx0_2step


def _is_ik_stalled(step_idx: int, xg: np.ndarray, xg_prev1: np.ndarray, ug: np.ndarray) -> bool:
    """Detect exact zero-FK-motion step (`robot._ik` returned None) purely from blind `xg, ug`."""
    return bool(
        step_idx > 0
        and float(np.max(np.abs(xg - xg_prev1))) < 1e-6
        and float(np.linalg.norm(ug)) > 0.15
    )


class StraightPushController:
    """Pure blind straight push along +x holding g-frame lateral/rotational origin (IK-safe wrist cap)."""

    def __init__(self):
        self.act_scale = ACT_SCALE.copy()
        self.reset(1)

    def reset(self, batch_size: int = 1):
        self.step_idx = np.zeros(batch_size, dtype=np.int64)

    def act(self, obs: torch.Tensor, noise: bool = False):
        obs_np = obs.detach().cpu().numpy()
        B = obs_np.shape[0]
        if len(self.step_idx) != B:
            self.reset(B)
        out = np.zeros((B, 6), dtype=np.float32)
        for i in range(B):
            xg, ug, xg_prev1, _ = _extract_blind_kinematics(obs_np[i])
            cmd_g_prev = xg + ug
            target_cmd_g = np.zeros(6, dtype=np.float32)
            if _is_ik_stalled(int(self.step_idx[i]), xg, xg_prev1, ug):
                target_cmd_g[:3] = xg[:3] + 0.20 * ug[:3]
                target_cmd_g[3:6] = xg[3:6]
            else:
                target_cmd_g[0] = float(xg[0] + 1.65)
                target_cmd_g[1:3] = 0.0
                target_cmd_g[3:6] = xg[3:6] + np.clip(-xg[3:6], -0.025, 0.025)
            self.step_idx[i] += 1
            out[i] = np.clip(target_cmd_g - cmd_g_prev, -self.act_scale, self.act_scale)
        return torch.as_tensor(out, dtype=obs.dtype, device=obs.device), None


class OpenLoopSpiralController:
    """Open-loop Archimedes spiral + constant axial push (no contact gate, dip dwell, or drop-in trigger)."""

    def __init__(self, pitch_mm: float = 0.50, v_lat_mm: float = 0.28, r_max_mm: float = 3.40):
        self.pitch_mm = float(pitch_mm)
        self.v_lat_mm = float(v_lat_mm)
        self.r_max_mm = float(r_max_mm)
        if not (
            math.isfinite(self.pitch_mm) and self.pitch_mm > 0.0
            and math.isfinite(self.v_lat_mm) and self.v_lat_mm > 0.0
            and math.isfinite(self.r_max_mm) and self.r_max_mm > 0.05
        ):
            raise ValueError(
                f"OpenLoopSpiralController requires finite positive pitch/v_lat and r_max>0.05, "
                f"got ({pitch_mm}, {v_lat_mm}, {r_max_mm})"
            )
        self.act_scale = ACT_SCALE.copy()
        self.reset(1)

    def reset(self, batch_size: int = 1):
        self.theta = np.zeros(batch_size, dtype=np.float64)
        self.r = np.zeros(batch_size, dtype=np.float64)
        self.dir_sign = np.ones(batch_size, dtype=np.float64)
        self.step_idx = np.zeros(batch_size, dtype=np.int64)

    def act(self, obs: torch.Tensor, noise: bool = False):
        obs_np = obs.detach().cpu().numpy()
        B = obs_np.shape[0]
        if len(self.theta) != B:
            self.reset(B)
        out = np.zeros((B, 6), dtype=np.float32)
        b_sp = max(self.pitch_mm / (2.0 * math.pi), 1e-4)
        for i in range(B):
            xg, ug, xg_prev1, _ = _extract_blind_kinematics(obs_np[i])
            cmd_g_prev = xg + ug
            target_cmd_g = np.zeros(6, dtype=np.float32)
            if _is_ik_stalled(int(self.step_idx[i]), xg, xg_prev1, ug):
                target_cmd_g[:3] = xg[:3] + 0.20 * ug[:3]
                target_cmd_g[3:6] = xg[3:6]
            else:
                target_cmd_g[0] = float(xg[0] + 1.15)
                target_cmd_g[3:6] = xg[3:6] + np.clip(-xg[3:6], -0.025, 0.025)
                if self.step_idx[i] >= 16:
                    dth = min(self.v_lat_mm / math.hypot(b_sp, self.r[i]), 0.30)
                    self.theta[i] += dth
                    r_new = self.r[i] + self.dir_sign[i] * b_sp * dth
                    if r_new >= self.r_max_mm:
                        r_new = self.r_max_mm
                        self.dir_sign[i] = -1.0
                    elif r_new <= 0.05:
                        r_new = 0.05
                        self.dir_sign[i] = 1.0
                        self.theta[i] += 0.5 * math.pi
                    self.r[i] = r_new
                    raw_yz = np.array(
                        [self.r[i] * math.cos(self.theta[i]), self.r[i] * math.sin(self.theta[i])],
                        dtype=np.float64,
                    )
                    rot_sq = float(np.sum((target_cmd_g[3:6].astype(np.float64) - xg[3:6].astype(np.float64)) ** 2))
                    max_ll = math.sqrt(max(1.95 * 1.95 - 1.15 * 1.15 - rot_sq, 0.0))
                    lat_lead = raw_yz - xg[1:3].astype(np.float64)
                    ll_norm = float(np.linalg.norm(lat_lead))
                    if ll_norm > max_ll and ll_norm > 1e-9:
                        lat_lead *= max_ll / ll_norm
                    target_cmd_g[1:3] = (xg[1:3].astype(np.float64) + lat_lead).astype(np.float32)
            self.step_idx[i] += 1
            out[i] = np.clip(target_cmd_g - cmd_g_prev, -self.act_scale, self.act_scale)
        return torch.as_tensor(out, dtype=obs.dtype, device=obs.device), None


class ClosedLoopSpiralController:
    """Closed-loop compliant Archimedes spiral search with dip-dwell & 3-stage wrist compliance.

    States per episode:
      0 = APPROACH: advance +x holding initial wrist orientation (`target_cmd_g[3:6] = xg[3:6]`,
          zero IK branch jumps) until true faceplate contact (`xg[0] - xg_init0 >= min_approach_mm`,
          2 consecutive non-stalled steps with `ug[0] >= u_contact_mm` and `|dx0_2step| <= contact_vel_mm`)
          OR direct free hole entry (`xg[0] - xg_init0 > cfg.free_entry_mm`; v2 tuning uses 25 mm > far gap).
      1 = SPIRAL_SEARCH: press against faceplate (`u_preload_mm`), center spiral around measured
          contact gravity sag `yz_bias = clip(ug_contact[1:3], -1.2, 1.2)`, bound angular step
          `dth <= 0.30 rad`, hold upright wrist with IK-safe `rot_step_cap_mm` + optional roll dither,
          dwell (`0.22 * v_lat_mm` + preload boost) when an early pocket dip `>= dip_dwell_mm` is felt,
          and switch to COMPLIANT_INSERT once `xg[0] - x0_face >= drop_thresh_mm`.
      2 = COMPLIANT_INSERT: release lateral search shear (`xg[1:3] + lat_insert_keep * ug[1:3]`),
          blend wrist compliance (`wrist_compliance * xg[3:6]` + micro-dither if stalled >= 6 steps),
          and push axially (`u_insert_mm`), with cooldown-guarded shallow rim-catch recovery (`< 3.0mm`).
    """

    def __init__(self, cfg: SpiralCfg | None = None):
        self.cfg = cfg if cfg is not None else SpiralCfg()
        self.act_scale = ACT_SCALE.copy()
        self.reset(1)

    def reset(self, batch_size: int = 1):
        self.state = np.zeros(batch_size, dtype=np.int64)
        self.step_idx = np.zeros(batch_size, dtype=np.int64)
        self.xg_init0 = np.full(batch_size, np.nan, dtype=np.float64)
        self.contact_cnt = np.zeros(batch_size, dtype=np.int64)
        self.x0_face = np.zeros(batch_size, dtype=np.float64)
        self.yz_bias = np.zeros((batch_size, 2), dtype=np.float64)
        self.theta = np.zeros(batch_size, dtype=np.float64)
        self.r = np.zeros(batch_size, dtype=np.float64)
        self.dir_sign = np.ones(batch_size, dtype=np.float64)
        self.best_x0_ins = np.zeros(batch_size, dtype=np.float64)
        self.stall_steps = np.zeros(batch_size, dtype=np.int64)
        self.cooldown = np.zeros(batch_size, dtype=np.int64)

    def act(self, obs: torch.Tensor, noise: bool = False):
        obs_np = obs.detach().cpu().numpy()
        B = obs_np.shape[0]
        if len(self.state) != B:
            self.reset(B)
        cfg = self.cfg
        b_sp = max(cfg.pitch_mm / (2.0 * math.pi), 1e-4)
        rcap = float(cfg.rot_step_cap_mm)
        out = np.zeros((B, 6), dtype=np.float32)

        for i in range(B):
            xg, ug, xg_prev1, dx0_2step = _extract_blind_kinematics(obs_np[i])
            cmd_g_prev = xg + ug
            if math.isnan(self.xg_init0[i]):
                self.xg_init0[i] = float(xg[0])
            ik_stalled = _is_ik_stalled(int(self.step_idx[i]), xg, xg_prev1, ug)

            # Blind state transitions
            if self.state[i] == 0:
                if (xg[0] - self.xg_init0[i]) > cfg.free_entry_mm:
                    self.state[i] = 2
                    self.x0_face[i] = float(xg[0]) - 1.0
                    self.best_x0_ins[i] = float(xg[0])
                    self.stall_steps[i] = 0
                elif (
                    (xg[0] - self.xg_init0[i]) >= cfg.min_approach_mm
                    and (not ik_stalled)
                    and ug[0] >= cfg.u_contact_mm
                    and abs(dx0_2step) <= cfg.contact_vel_mm
                ):
                    self.contact_cnt[i] += 1
                    if self.contact_cnt[i] >= 2:
                        self.state[i] = 1
                        self.x0_face[i] = float(xg[0])
                        self.yz_bias[i] = np.clip(ug[1:3].astype(np.float64), -1.2, 1.2)
                else:
                    self.contact_cnt[i] = 0
            elif self.state[i] == 1:
                if self.cooldown[i] > 0:
                    self.cooldown[i] -= 1
                    # Only recalibrate flat faceplate if pin is back near plate height (not stuck in a rim!)
                    if (
                        (not ik_stalled)
                        and ug[0] >= cfg.u_contact_mm
                        and abs(dx0_2step) <= cfg.contact_vel_mm
                        and float(xg[0]) <= self.x0_face[i] + 0.25
                    ):
                        self.x0_face[i] = float(xg[0])
                else:
                    # Track tiny flat-plate elastic creep without swallowing real hole dips
                    if (
                        (not ik_stalled)
                        and ug[0] >= max(cfg.u_contact_mm, 0.50)
                        and abs(dx0_2step) <= 0.04
                        and abs(float(xg[0]) - self.x0_face[i]) < 0.12
                    ):
                        self.x0_face[i] = 0.95 * self.x0_face[i] + 0.05 * float(xg[0])
                    if (xg[0] - self.x0_face[i]) >= cfg.drop_thresh_mm:
                        self.state[i] = 2
                        self.best_x0_ins[i] = float(xg[0])
                        self.stall_steps[i] = 0
            elif self.state[i] == 2:
                if xg[0] > self.best_x0_ins[i] + 0.12:
                    self.best_x0_ins[i] = float(xg[0])
                    self.stall_steps[i] = 0
                else:
                    self.stall_steps[i] += 1
                if cfg.enable_recovery and (xg[0] - self.x0_face[i]) < 3.0 and self.stall_steps[i] >= 18:
                    self.state[i] = 1
                    self.cooldown[i] = 8
                    self.stall_steps[i] = 0

            # Command generation per state
            target_cmd_g = np.zeros(6, dtype=np.float32)
            t_cur = int(self.step_idx[i])
            if ik_stalled:
                target_cmd_g[:3] = xg[:3] + 0.20 * ug[:3]
                target_cmd_g[3:6] = xg[3:6]
            elif self.state[i] == 0:
                target_cmd_g[0] = float(xg[0] + cfg.u_approach_mm)
                target_cmd_g[1:3] = 0.0
                target_cmd_g[3:6] = xg[3:6]
            elif self.state[i] == 1:
                dip = float(xg[0]) - self.x0_face[i]
                dipping = (self.cooldown[i] == 0) and (dip >= cfg.dip_dwell_mm)
                v_eff = 0.22 * cfg.v_lat_mm if dipping else cfg.v_lat_mm
                u_pre_eff = max(cfg.u_preload_mm, min(1.80, cfg.u_preload_mm + 0.32)) if dipping else cfg.u_preload_mm

                dth = min(v_eff / math.hypot(b_sp, self.r[i]), 0.30)
                self.theta[i] += dth
                r_new = self.r[i] + self.dir_sign[i] * b_sp * dth
                if r_new >= cfg.r_max_mm:
                    r_new = cfg.r_max_mm
                    self.dir_sign[i] = -1.0
                elif r_new <= 0.05:
                    r_new = 0.05
                    self.dir_sign[i] = 1.0
                    self.theta[i] += 0.5 * math.pi
                self.r[i] = r_new

                target_cmd_g[0] = float(xg[0] + u_pre_eff)
                des_rot = np.zeros(3, dtype=np.float64)
                if cfg.rx_dither_mm > 0.0:
                    des_rot[0] = cfg.rx_dither_mm * math.sin(cfg.rx_dither_omega * t_cur)
                rot_step = np.clip(des_rot - xg[3:6].astype(np.float64), -rcap, rcap)
                target_cmd_g[3:6] = (xg[3:6].astype(np.float64) + rot_step).astype(np.float32)

                rot_sq = float(np.dot(rot_step, rot_step))
                raw_yz = self.yz_bias[i] + np.array(
                    [self.r[i] * math.cos(self.theta[i]), self.r[i] * math.sin(self.theta[i])],
                    dtype=np.float64,
                )
                lat_lead = raw_yz - xg[1:3].astype(np.float64)
                rem_sq = 1.95 * 1.95 - u_pre_eff * u_pre_eff - rot_sq
                max_lat_lead = math.sqrt(max(rem_sq, 0.0))
                ll_norm = float(np.linalg.norm(lat_lead))
                if ll_norm > max_lat_lead and ll_norm > 1e-9:
                    lat_lead *= max_lat_lead / ll_norm
                target_cmd_g[1:3] = (xg[1:3].astype(np.float64) + lat_lead).astype(np.float32)
            else:
                target_cmd_g[0] = float(xg[0] + cfg.u_insert_mm)
                k_lat = float(np.clip(cfg.lat_insert_keep, 0.0, 1.0))
                target_cmd_g[1:3] = xg[1:3] + k_lat * ug[1:3]
                w_c = float(np.clip(cfg.wrist_compliance, 0.0, 1.0))
                dith = (
                    np.array(
                        [
                            0.14 * math.sin(0.25 * t_cur),
                            0.10 * math.cos(0.21 * t_cur),
                            0.10 * math.sin(0.17 * t_cur),
                        ],
                        dtype=np.float64,
                    )
                    if self.stall_steps[i] >= 6
                    else np.zeros(3, dtype=np.float64)
                )
                des_rot_ins = w_c * xg[3:6].astype(np.float64) + dith
                rot_step_ins = np.clip(des_rot_ins - xg[3:6].astype(np.float64), -rcap, rcap)
                target_cmd_g[3:6] = (xg[3:6].astype(np.float64) + rot_step_ins).astype(np.float32)

            self.step_idx[i] += 1
            out[i] = np.clip(target_cmd_g - cmd_g_prev, -self.act_scale, self.act_scale)

        return torch.as_tensor(out, dtype=obs.dtype, device=obs.device), None
