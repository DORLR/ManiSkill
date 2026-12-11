#!/usr/bin/env python3
"""Per-step contact-force, arm-load and true-pose trace for the locked v2 evaluator (analysis only).

Runs `scripts/v2_eval_cadfree.py` unchanged (same CLI, same plan, same perception, same control loop) and adds a
`trace` entry to every controller rollout. Nothing in the control path is copied or edited: the original
`_run_blind_rollout` is called as is, and two read-only hooks collect the data while it runs.

Hooks (both only READ simulator state; they never write to it):
  1. `env._after_simulation_step` (called by ManiSkill after every physics substep, 100 Hz): reads every
     plug-socket contact point of that substep, and the arm joint state. The stock evaluator reads the contact force
     once per control step, i.e. only for the last of the 5 substeps, so its `max_force_n` can miss the other 4.
  2. `robot._command` (called once per control step, 20 Hz): remembers the joint target, and after the step reads
     the true plug pose in the socket frame (the same `diagnosis(_truth_rel(robot))` the evaluator scores with).

Force definitions (all in newtons; F is the force ON the plug FROM the socket, as in the stock evaluator):
  F       vector sum over all plug-socket contact points of impulse / substep length (= the stock quantity).
          It is a NET normal force: opposite slot walls cancel in it, and friction is not included.
  F_abs   sum over contact points of |point force|; F_abs >> |F| means walls squeezing a pin from both sides.
  F_house part of F from contacts on the plug housing (shape centre x < 0; the pins have x > 0). The housing
          touches the faceplate only when the plug is fully seated, so this is the seated hard stop.
  F_pin   |F - F_house|: net force carried by the pins.
  axial   F . (socket insertion axis); NEGATIVE = the socket pushes the plug back (resists insertion).

Trace columns, one row per control step t = 0 .. steps-1 (state AFTER the step's physics; "peak" = the substep
with the largest |F| in that step):
  f_peak_n     |F| at the peak substep
  f_ax_n       signed axial F at the peak substep
  f_lat_n      lateral |F| (perpendicular to the axis) at the peak substep
  f_abs_n      F_abs at the peak substep
  f_pin_n      F_pin at the peak substep
  f_house_n    |F_house| at the peak substep
  f_mean_n     mean of |F| over the step's substeps (peak >> mean = one-substep spike; peak ~ mean = sustained)
  f_last_n     |F| at the last substep (what the stock evaluator samples)
  pen_mm       deepest penetration over the step's loaded contact points (penetration-recovery indicator)
  tau_nm       largest |arm joint drive torque| over the step's substeps, clip(K (q_target - q) - D qd, +-limit)
  tau_joint    index 0..6 of that joint
  depth_mm     true depth left to fully seated (0 = seated, pin length = pin-root plane at the faceplate)
  lat_mm       true lateral offset of the plug from the socket axis
  ang_deg      true tilt of the plug relative to the socket

Per rollout also: `pin_length_mm`, and `free_force_rows` = rows with depth > pin length + 2 mm (plug clearly in
free air) but f_peak_n > 0.5 N; it should be 0 (a stale contact left over from a state restore would show here).

Self-checks per rollout (abort the whole run on any failure): every substep's point-sum F equals the stock
`get_pairwise_contact_forces` vector; row count == steps; exactly sim/control substeps per step; all values
finite; max(f_last_n) == the evaluator's own max_force_n; last depth/lateral/tilt == the evaluator's end values.

The hooks are installed at module import so they are also active in the `spawn`ed worker processes
(each worker re-imports this file as `__mp_main__`).
"""
from __future__ import annotations

import v2_eval_cadfree as ev  # noqa: E402  (sets thread limits and sys.path exactly as the stock evaluator does)

import numpy as np  # noqa: E402  (after ev, so BLAS starts with the thread limits ev sets)

_ORIG_ROLLOUT = ev._run_blind_rollout


class TraceCheckError(BaseException):
    """Trace self-check failure. A BaseException on purpose: the stock worker's `except Exception` would otherwise
    turn it into a silent per-episode failure; this way it aborts the whole run."""


TRACE_COLS = [
    "f_peak_n", "f_ax_n", "f_lat_n", "f_abs_n", "f_pin_n", "f_house_n", "f_mean_n", "f_last_n",
    "pen_mm", "tau_nm", "tau_joint", "depth_mm", "lat_mm", "ang_deg",
]
_C = {c: i for i, c in enumerate(TRACE_COLS)}


def _np(x) -> np.ndarray:
    return np.asarray(x.detach().cpu().numpy() if hasattr(x, "detach") else x, dtype=np.float64)


def _traced_rollout(robot, ctrl, ctrl_kind, H_star_cam, R_cam, steps, u_cap_mm, ep_rng_seed) -> dict:
    from wm.data.outcome import diagnosis
    from wm.data.recorder import _truth_rel

    base = robot.base
    if "_after_simulation_step" in vars(base) or "_command" in vars(robot):
        raise TraceCheckError("trace hooks already installed (nested rollout?)")
    R_goal = ev._sapien_pose_T(base.goal_pose)[:3, :3]   # column 0 = insertion axis (the evaluator's depth axis)
    chg_e = base.charger._bodies[0].entity
    rec_e = base.receptacle._bodies[0].entity
    dt = float(base.scene.px.timestep)
    art = base.agent.robot
    arm_cfg = base.agent.controller.controllers["arm"].config
    K, D, LIM = float(arm_cfg.stiffness), float(arm_cfg.damping), float(arm_cfg.force_limit)
    pin_mm = float(robot.port_spec.pin_length_m) * 1000.0

    sub: list[tuple[float, ...]] = []   # per substep: |F|, F_ax, F_lat, F_abs, F_pin, |F_house|, pen_mm, tau, joint
    rows: list[tuple[float, ...]] = []
    target = {"q": None}
    orig_after = base._after_simulation_step     # bound class method (no-op unless the env overrides it)
    orig_command = robot._command                # bound class method

    def after_step() -> None:
        orig_after()
        try:
            f = np.zeros(3)
            f_house = np.zeros(3)
            f_abs = 0.0
            pen = 0.0
            for c in base.scene.px.get_contacts():   # same filter and sign as sapien_utils.get_pairwise_contacts
                if c.bodies[0].entity == chg_e and c.bodies[1].entity == rec_e:
                    sgn, shape = 1.0, c.shapes[0]
                elif c.bodies[0].entity == rec_e and c.bodies[1].entity == chg_e:
                    sgn, shape = -1.0, c.shapes[1]
                else:
                    continue
                housing = float(np.asarray(shape.local_pose.p)[0]) < 0.0
                for pt in c.points:
                    fi = sgn * np.asarray(pt.impulse, dtype=np.float64) / dt
                    f += fi
                    f_abs += float(np.linalg.norm(fi))
                    if housing:
                        f_house += fi
                    if np.any(fi != 0.0):
                        pen = max(pen, -float(pt.separation))
            f_stock = _np(base.scene.get_pairwise_contact_forces(base.charger, base.receptacle)).reshape(3)
            if np.linalg.norm(f - f_stock) > 1e-3 * max(1.0, float(np.linalg.norm(f_stock))):
                raise TraceCheckError(f"point sum {f.tolist()} != stock force {f_stock.tolist()}")
            fg = R_goal.T @ f
            q = _np(art.qpos).reshape(-1)[:7]
            qd = _np(art.qvel).reshape(-1)[:7]
            tau = np.clip(K * (target["q"] - q) - D * qd, -LIM, LIM)
            j = int(np.argmax(np.abs(tau)))
            sub.append((
                float(np.linalg.norm(f)), float(fg[0]), float(np.hypot(fg[1], fg[2])), f_abs,
                float(np.linalg.norm(f - f_house)), float(np.linalg.norm(f_house)), pen * 1000.0,
                float(abs(tau[j])), float(j),
            ))
        except TraceCheckError:
            raise
        except Exception as exc:  # noqa: BLE001  (a hook bug must abort the run, not fail one episode quietly)
            raise TraceCheckError(f"trace hook failed: {type(exc).__name__}: {exc}") from exc

    def command(sol, n: int = 1) -> None:
        target["q"] = np.asarray(sol, dtype=np.float64).reshape(-1)[:7].copy()
        n0 = len(sub)
        orig_command(sol, n)
        s = sub[n0:]
        if not s:
            raise TraceCheckError("no physics substep was observed inside a control step")
        k = int(np.argmax([v[0] for v in s]))
        jt = int(np.argmax([v[7] for v in s]))
        d = diagnosis(_truth_rel(robot))
        rows.append((
            s[k][0], s[k][1], s[k][2], s[k][3], s[k][4], s[k][5],
            float(np.mean([v[0] for v in s])), s[-1][0],
            max(v[6] for v in s), s[jt][7], s[jt][8],
            float(d["depth_left_m"]) * 1000.0, float(d["lateral_m"]) * 1000.0, float(d["angle_deg"]),
        ))

    base._after_simulation_step = after_step
    robot._command = command
    try:
        out = _ORIG_ROLLOUT(robot, ctrl, ctrl_kind, H_star_cam, R_cam, steps, u_cap_mm, ep_rng_seed)
    finally:
        del robot._command
        del base._after_simulation_step

    n = int(steps)
    if len(rows) != n or len(sub) != n * int(base._sim_steps_per_control) or not np.isfinite(np.asarray(rows)).all():
        raise TraceCheckError(f"trace length/finite check failed: rows={len(rows)} substeps={len(sub)} steps={n}")
    arr = np.asarray(rows, dtype=np.float64)
    if abs(round(float(arr[:, _C["f_last_n"]].max()), 2) - float(out["max_force_n"])) > 0.011:
        raise TraceCheckError(f"force mismatch: trace {arr[:, _C['f_last_n']].max():.3f} vs evaluator {out['max_force_n']}")
    end = (float(out["depth_end_mm"]), float(out["lat_end_mm"]), float(out["ang_end_deg"]))
    last = arr[-1, [_C["depth_mm"], _C["lat_mm"], _C["ang_deg"]]]
    if any(abs(float(last[i]) - end[i]) > 2e-3 for i in range(3)):
        raise TraceCheckError(f"end-pose mismatch: trace {last.tolist()} vs evaluator {end}")
    free = (arr[:, _C["depth_mm"]] > pin_mm + 2.0) & (arr[:, _C["f_peak_n"]] > 0.5)
    out["trace"] = {
        "cols": TRACE_COLS,
        "substeps_per_step": len(sub) // n,
        "pin_length_mm": round(pin_mm, 3),
        "free_force_rows": int(free.sum()),
        "rows": np.round(arr, 3).tolist(),
    }
    return out


def _atomic_write_json_compact(obj: dict, path) -> None:
    """Same as ev._atomic_write_json but without indentation (per-step traces would make the indented file
    about 5x larger). Content is identical; only whitespace differs."""
    import json
    import os

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp{path.suffix}")
    try:
        tmp.write_text(json.dumps(obj, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


ev._run_blind_rollout = _traced_rollout
ev._atomic_write_json = _atomic_write_json_compact

if __name__ == "__main__":
    ev.main()
