"""HANDOFF 36.3 failure diagnostic: run the locked evaluator unchanged on a subset of test episodes, with a per-step
trace added to each rollout record. Diagnostic only (never a table number).

The evaluator's own _run_blind_rollout is not edited: this module installs, inside each spawned worker, a copy of it
that records per step the relative state x (mm; x[0] = axial, 0 = fully inserted, negative = outside), the policy
action a (commanded delta, mm units), the executed command delta (after box clip, u_cap and IK fallback), the
contact force norm and the true insertion diagnosis (depth left, lateral, angle). The returned record is the
evaluator's original dict plus a "trace" key, so strict / reason / max_force_n can be checked against the locked eval.

usage: python baselines/trace36.py EVAL_ROOT  <v2_eval_cadfree.py args ...>
       (EVAL_ROOT = the code root whose scripts/v2_eval_cadfree.py runs, e.g. bi2_v31, or DreamIn's root for its ckpt)
"""
import importlib.util
import os
import sys

import numpy as np


def _load_eval(root):
    sys.path.insert(0, os.path.join(root, "scripts"))
    spec = importlib.util.spec_from_file_location("v2_eval_cadfree", os.path.join(root, "scripts", "v2_eval_cadfree.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["v2_eval_cadfree"] = mod
    spec.loader.exec_module(mod)
    return mod


def _traced_rollout_factory(v2):
    def _run_blind_rollout(robot, ctrl, ctrl_kind, H_star_cam, R_cam, steps, u_cap_mm, ep_rng_seed):
        # identical to v2_eval_cadfree._run_blind_rollout (same order of every call) + trace lists
        import torch
        from blindins.cam_goal import local_dls_ik
        from wm.data.outcome import diagnosis
        from wm.data.recorder import _truth_rel
        from wm.sim.geometry import pose_from_state, relative_state

        scale = np.r_[np.full(3, 1000.0), np.full(3, float(v2.ROT_LEVER_MM))]
        box = v2.BOX.astype(np.float64)
        HIST = v2.HIST
        x_cam = relative_state(robot.hand_pose(), H_star_cam, R_cam) * scale
        x_start = x_cam.copy()
        cmd_cam = x_cam.copy()
        hist_x = [x_cam.copy()] * (HIST + 1)
        hist_xc = [cmd_cam.copy()] * (HIST + 1)
        if hasattr(ctrl, "reset"):
            if ctrl_kind in ("dm", "fm", "external"):
                ctrl.reset(1, seed=int(ep_rng_seed))
            else:
                ctrl.reset(1)
        ik_fails = 0
        box_clips = 0
        max_force_n = 0.0
        base = robot.base
        tr = {"x": [], "a": [], "dcmd_exec": [], "dx": [], "force": [], "depth_left_mm": [], "lat_mm": [], "ang_deg": [],
              "ik_fail": [], "x0": np.round(x_start, 3).tolist()}
        for _t in range(int(steps)):
            frames = [
                np.concatenate([hist_x[-HIST + k], hist_xc[-HIST + k] - hist_x[-HIST + k], hist_xc[-HIST + k] - hist_xc[-HIST + k - 1]])
                for k in range(HIST)
            ]
            obs_t = torch.from_numpy(np.concatenate(frames).astype(np.float32)[None, :])
            with torch.no_grad():
                a_t, _ = ctrl.act(obs_t, noise=False)
            a = a_t.detach().cpu().numpy()[0].astype(np.float64)
            raw_cmd = cmd_cam + a
            new_cmd = np.clip(raw_cmd, -box, box)
            if not np.array_equal(new_cmd, raw_cmd):
                box_clips += 1
            lead = new_cmd - x_cam
            nl = float(np.linalg.norm(lead))
            if nl > float(u_cap_mm):
                lead *= float(u_cap_mm) / nl
            cmd_cand = x_cam + lead
            sol = local_dls_ik(robot, pose_from_state(cmd_cand / scale, H_star_cam, R_cam), robot.qpos())
            ikf = sol is None
            if sol is None:
                ik_fails += 1
                sol = np.array(robot.qpos(), dtype=np.float32, copy=True)
                cmd_exec = x_cam.copy()
            else:
                cmd_exec = cmd_cand
            robot._command(sol, 1)
            x_prev = x_cam
            x_cam = relative_state(robot.hand_pose(), H_star_cam, R_cam) * scale
            dcmd = cmd_exec - cmd_cam
            cmd_cam = cmd_exec
            hist_x.append(x_cam.copy())
            hist_xc.append(cmd_exec.copy())
            f_w = base.scene.get_pairwise_contact_forces(base.charger, base.receptacle)
            f_np = f_w.detach().cpu().numpy() if hasattr(f_w, "detach") else np.asarray(f_w)
            fn = float(np.linalg.norm(np.asarray(f_np, dtype=np.float64).reshape(3)))
            max_force_n = max(max_force_n, fn)
            dg = diagnosis(_truth_rel(robot))  # read-only query of the sim state
            tr["x"].append(np.round(x_cam, 3).tolist()); tr["a"].append(np.round(a, 4).tolist())
            tr["dcmd_exec"].append(np.round(dcmd, 4).tolist()); tr["dx"].append(np.round(x_cam - x_prev, 4).tolist())
            tr["force"].append(round(fn, 2)); tr["depth_left_mm"].append(round(float(dg["depth_left_m"]) * 1000.0, 3))
            tr["lat_mm"].append(round(float(dg["lateral_m"]) * 1000.0, 3)); tr["ang_deg"].append(round(float(dg["angle_deg"]), 3))
            tr["ik_fail"].append(bool(ikf))

        d = diagnosis(_truth_rel(robot))
        depth = float(d["depth_left_m"]) * 1000.0
        lat = float(d["lateral_m"]) * 1000.0
        ang = float(d["angle_deg"])
        strict = (abs(depth) < 1.25) and (lat < 2.0) and (ang < 4.0)
        L_true_mm = float(robot.port_spec.pin_length_m) * 1000.0
        if strict:
            reason = "ok"
        elif depth >= L_true_mm - 1.5:
            reason = "never_entered"
        elif abs(depth) < 1.25:
            reason = "full_depth_misaligned"
        else:
            reason = "jam_or_shallow"
        return {
            "strict": bool(strict), "reason": reason, "depth_end_mm": round(depth, 3), "lat_end_mm": round(lat, 3),
            "ang_end_deg": round(ang, 3), "ik_fails": int(ik_fails), "box_clips": int(box_clips),
            "max_force_n": round(max_force_n, 2), "xg_start": np.round(x_start, 3).tolist(),
            "pin_length_mm": round(L_true_mm, 3), "trace": tr,
        }
    return _run_blind_rollout


def traced_init_worker(*args):
    """Worker initializer: patch the evaluator module in THIS (spawned) process, then run its own initializer."""
    v2 = sys.modules.get("v2_eval_cadfree") or _load_eval(os.environ["TRACE36_EVAL_ROOT"])
    v2._run_blind_rollout = _traced_rollout_factory(v2)
    return v2._ORIG_INIT(*args) if hasattr(v2, "_ORIG_INIT") else _orig_init(v2)(*args)


def _orig_init(v2):
    import inspect
    assert inspect.isfunction(v2._init_worker)
    return v2._init_worker


def main():
    root = os.path.realpath(sys.argv[1])
    os.environ["TRACE36_EVAL_ROOT"] = root
    v2 = _load_eval(root)
    v2._ORIG_INIT = v2._init_worker
    v2._init_worker = traced_init_worker
    assert "--limit" in sys.argv and "--out" in sys.argv, "diagnostic subset only: pass --limit and --out"
    sys.argv = [os.path.join(root, "scripts", "v2_eval_cadfree.py")] + sys.argv[2:]
    os.chdir(root)
    v2.main()


if __name__ == "__main__":
    main()
