"""One PiPER sim episode step, shared by the online training worker, the offline collector and the evaluation
(replaces the Franka `local_dls_ik` + `robot._command` paths of v2). Same order as imagination (HANDOFF Section 9):

  a_lim  = limit_action(a)                       0.9 mm 3-D translation norm (rotation as v2: tanh x 0.08 bounds the
                                                 deterministic action, stochastic exploration is unclipped)
  a_exec = apply_rules(a_lim, F_t, x_t,ax)       R1 / R2 (F_t = Bota axial reading at the last tick of step t-1)
  cmd    = apply_cmd_limits(cmd, a_exec, x, eps, BOX, u_cap)
  IK -> one 20 Hz joint target -> 5 physics ticks (BRAID interpolation, delay, servo, compliance, readings)
  x_t+1 = FK(readings);  F_t+1 = Bota axial at the last tick
  end: force stop (any tick |F_ax| or |F_lat| > 14.7 N) = failure; else strict TRUE pose at the end of the step =
  success (no hold). Both on one step -> failure.

If IK fails the robot holds (v2: cmd_exec = x).

Telemetry `strict_true_vs_enc`: per-episode step counts where the strict test on the true pose (success) and the same
test as imagination (core.strict_pose) on the encoder-based x_next disagree or both hold.
"""
from __future__ import annotations

import numpy as np
import torch

from blindins.contact_rules import RuleStateNP, apply_cmd_limits_np, apply_rules_np, limit_action_np
from blindins.core import BOX, strict_pose


class PiperEpisode:
    def __init__(self, env, spec):
        """env: piper_sim.insertion.PiperInsertion; spec: EpisodeSpec. Resets the sim."""
        self.env = env
        self.spec = spec
        self.x = env.reset(spec)
        self.cmd = self.x.copy()
        self.eps = np.asarray(spec.eps, np.float64)
        self.u_cap = float(spec.u_cap)
        self.pin_mm = float(env.pin_mm)
        self.k_ep = float(spec.k_ep_n_per_mm)
        self.bota_sigma = float(spec.params.bota_sigma)   # per-episode Bota noise (imagination adds the same law)
        self.rules = RuleStateNP()
        self.f_ax = float(env.force_port(noisy=True)[0])   # reading before the first step (free air)
        self.t = 0
        self.done = False
        self.success = False
        self.fail_force = False
        self.ik_fails = 0
        self.strict_true_vs_enc = {"n_true_only": 0, "n_enc_only": 0, "n_both": 0}
        self.log: list[dict] = []

    def step(self, a: np.ndarray) -> dict:
        """a: policy action in mm / lever-mm (u * act_scale). Returns the step record."""
        if self.done:
            raise RuntimeError("step() after done")
        x, cmd = self.x, self.cmd
        a_lim = limit_action_np(a)
        a_exec, flags = apply_rules_np(a_lim, self.f_ax, float(x[0]), self.rules)
        cmd_cand = apply_cmd_limits_np(cmd, a_exec, x, self.eps, BOX.astype(np.float64), self.u_cap)
        if self.env.command(cmd_cand):
            cmd_exec = cmd_cand
        else:
            self.env.hold()
            self.ik_fails += 1
            cmd_exec = x.copy()
        fr = self.env.advance()
        x_next = self.env.observe()
        tr = self.env.truth()
        self.fail_force = bool(fr["stop"])
        self.success = bool(tr["strict"]) and not self.fail_force      # both on one step -> failure (9.2)
        strict_enc = bool(strict_pose(torch.as_tensor(x_next, dtype=torch.float32)[None],
                                      torch.tensor([self.pin_mm], dtype=torch.float32))[0])
        key = {(True, False): "n_true_only", (False, True): "n_enc_only", (True, True): "n_both"}.get(
            (bool(tr["strict"]), strict_enc))
        if key is not None:
            self.strict_true_vs_enc[key] += 1
        rec = {
            "t": self.t, "x": x.copy(), "cmd_prev": cmd.copy(), "cmd_exec": np.asarray(cmd_exec, float).copy(),
            "x_next": x_next.copy(), "a_policy": np.asarray(a, float).copy(), "a_exec": a_exec.copy(),
            "f_ax": self.f_ax, "f_ax_next": fr["f_ax"], "f_true_ax_next": fr["f_true_ax"],
            "fmax_ax": fr["fmax_ax"], "fmax_lat": fr["fmax_lat"], "f_true_max": fr["f_true_max"],
            "rule1": flags["rule1"], "rule2": flags["rule2"], "r2_fire": flags["r2_fire"],
            "strict_true": tr["strict"], "strict_enc": strict_enc, "depth_left_mm": tr["depth_left_mm"],
            "lateral_mm": tr["lateral_mm"], "angle_deg": tr["angle_deg"],
            "success": self.success, "fail_force": self.fail_force,
        }
        self.log.append(rec)
        self.x, self.cmd, self.f_ax = x_next, np.asarray(cmd_exec, float), fr["f_ax"]
        self.t += 1
        self.done = self.success or self.fail_force
        return rec
