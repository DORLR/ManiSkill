"""One PiPER sim episode step, shared by the online training worker, the offline collector and the evaluation
(replaces the Franka `local_dls_ik` + `robot._command` paths of v2). The order inside a step is the same as in
imagination (scripts/train_cam_dyna.py collect_imagined_rollout):

  a_lim  = limit_action(a)                       0.9 mm 3-D translation norm (rotation is not clipped here; as in v2,
                                                 tanh x ACT_SCALE (0.08) bounds the deterministic action, stochastic
                                                 exploration is unclipped)
  a_exec = apply_rules(a_lim, F_t, x_t,ax)       Handoff 1.3 rules 1-2 (F_t = measured axial force, last tick)
  cmd    = apply_cmd_limits(cmd, a_exec, x, eps, BOX, u_cap)
  IK -> one 20 Hz joint target -> 5 physics ticks (BRAID interpolation, delay, servo, compliance, readings)
  x_t+1  = FK(readings);  F_t+1 = Bota axial at the last tick;  stop if any tick |F_ax| or |F_lat| > 14.7 N
  strict counter on the TRUE plug pose; success when strict held 10 consecutive steps.

If IK fails the robot holds (v2: cmd_exec = x).
"""
from __future__ import annotations

import numpy as np

from blindins.contact_rules import (
    STRICT_HOLD_STEPS,
    RuleStateNP,
    apply_cmd_limits_np,
    apply_rules_np,
    hole_latch_np,
    entered_np,
    f_hat_np,
    f_stop_np,
    limit_action_np,
)
from blindins.core import BOX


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
        self.rules = RuleStateNP()
        self.latch, self.past = False, bool(self.x[0] > -self.pin_mm)
        self.pins_yz_mm = np.array([[1000.0 * v for v in p.center_yz_m] for p in env.port.pins], float)
        self.f_ax = float(env.force_port(noisy=True)[0])   # reading before the first step (free air)
        self.held = 0
        self.t = 0
        self.done = False
        self.success = False
        self.fail_force = False
        self.ik_fails = 0
        self.log: list[dict] = []

    def step(self, a: np.ndarray) -> dict:
        """a: policy action in mm / lever-mm (u * act_scale). Returns the step record."""
        if self.done:
            raise RuntimeError("step() after done")
        x, cmd = self.x, self.cmd
        xg_ax = float(x[0] + self.eps[0])
        self.latch, self.past, aligned = hole_latch_np(self.latch, self.past, x, self.pins_yz_mm, self.pin_mm)
        # imagination force formula on the sim state, logged only (Section 7 acceptance check)
        f_hat = f_hat_np(x, cmd, self.pin_mm, self.k_ep, entered_np(float(x[0]), self.rules, xg_ax), aligned)
        a_lim = limit_action_np(a)
        a_exec, flags = apply_rules_np(a_lim, self.f_ax, float(x[0]), self.rules, xg_ax)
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
        self.held = self.held + 1 if tr["strict"] else 0
        self.fail_force = bool(fr["stop"])
        # Handoff 1.2: a force stop on the step that would complete the hold is a failure, not a success
        self.success = self.held >= STRICT_HOLD_STEPS and not self.fail_force
        rec = {
            "t": self.t, "x": x.copy(), "cmd_prev": cmd.copy(), "cmd_exec": np.asarray(cmd_exec, float).copy(),
            "x_next": x_next.copy(), "a_policy": np.asarray(a, float).copy(), "a_exec": a_exec.copy(),
            "f_ax": self.f_ax, "f_hat": f_hat, "f_stop_hat": f_stop_np(cmd, self.pin_mm, self.k_ep, aligned), "aligned": aligned, "f_ax_next": fr["f_ax"], "f_true_ax_next": fr["f_true_ax"],
            "fmax_ax": fr["fmax_ax"], "fmax_lat": fr["fmax_lat"], "f_true_max": fr["f_true_max"],
            "touch_set": flags["touch_set"], "entered": flags["entered"], "rule1": flags["rule1"],
            "rule2": flags["rule2"], "strict_true": tr["strict"], "depth_left_mm": tr["depth_left_mm"],
            "lateral_mm": tr["lateral_mm"], "angle_deg": tr["angle_deg"], "held": self.held,
            "success": self.success, "fail_force": self.fail_force,
        }
        self.log.append(rec)
        self.x, self.cmd, self.f_ax = x_next, np.asarray(cmd_exec, float), fr["f_ax"]
        self.t += 1
        self.done = self.success or self.fail_force
        return rec
