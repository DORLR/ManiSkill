"""One PiPER sim episode step, shared by the online training worker, the offline collector and the evaluation
(replaces the Franka `local_dls_ik` + `robot._command` paths of v2). Same order as imagination (HANDOFF Section 10):

  a_exec = limit_action(a)                       0.9 mm 3-D translation norm (no contact rules; rotation as v2: tanh x
                                                 0.08 bounds the deterministic action, stochastic exploration unclipped)
  cmd    = apply_cmd_limits(cmd, a_exec, x, eps, BOX, u_cap)
  IK -> one 20 Hz joint target -> 5 physics ticks (BRAID interpolation, delay, servo, compliance, readings)
  x_t+1 = FK(readings);  |F|_t+1 = noise-free contact force magnitude at the last tick (reward term, WM target);
  W_obs_t+1 = noisy 6-axis Bota wrench (tool point, tool axes) at the last tick (policy sensor input, 12.1;
  policy obs = [x_g, W_obs]); W_true_t+1 noise-free (WM target)
  end: the cell's stops (any tick |F_ax| or |F_lat| > 14.7 N, or |torque| > 1.91 N m) = failure; else strict TRUE pose at the end of the
  step = success (no hold). Both on one step -> failure.

If IK fails the robot holds (v2: cmd_exec = x).

Telemetry `strict_true_vs_enc`: per-episode step counts where the strict test on the true pose (success) and the same
test as imagination (core.strict_pose) on the encoder-based x_next disagree or both hold.
"""
from __future__ import annotations

import numpy as np
import torch

from blindins.action_limits import apply_cmd_limits_np, limit_action_np
from blindins.core import BOX, strict_pose


class PiperEpisode:
    def __init__(self, env, spec):
        """env: piper_sim.insertion.PiperInsertion; spec: EpisodeSpec. Resets the sim."""
        self.env = env
        self.spec = spec
        self.x = env.reset(spec)
        self.cmd = self.x.copy()
        self.w_obs = env.wrench(noisy=True)       # W_obs before the first step (free air: offset + noise), 12.1
        self.eps = np.asarray(spec.eps, np.float64)
        self.u_cap = float(spec.u_cap)
        self.pin_mm = float(env.pin_mm)
        self.k_ep = float(spec.k_ep_n_per_mm)
        self.bota_sigma = float(spec.params.bota_sigma)   # per-episode Bota noise on the readings (force-stop test)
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
        a_exec = limit_action_np(a)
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
            "f_ax_next": fr["f_ax"], "f_true_ax_next": fr["f_true_ax"], "f_mag_next": fr["f_true_mag"],
            "w_obs": self.w_obs.copy(), "w_obs_next": fr["w_obs"], "w_true_next": fr["w_true"],
            "tmax": fr["tmax"], "fail_force_only": fr["stop_force"], "fail_torque": fr["stop_torque"],
            "fmax_ax": fr["fmax_ax"], "fmax_lat": fr["fmax_lat"], "f_true_max": fr["f_true_max"],
            "f_peak_next": fr["f_peak"],
            "strict_true": tr["strict"], "strict_enc": strict_enc, "depth_left_mm": tr["depth_left_mm"],
            "lateral_mm": tr["lateral_mm"], "angle_deg": tr["angle_deg"],
            "success": self.success, "fail_force": self.fail_force,
        }
        self.log.append(rec)
        self.x, self.cmd, self.w_obs = x_next, np.asarray(cmd_exec, float), fr["w_obs"]
        self.t += 1
        self.done = self.success or self.fail_force
        return rec
