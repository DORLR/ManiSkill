"""DreamIn v2 physics smoke test (train grasps only; no learned model; read-only diagnostics).

For a few `train` grasps (fixed grasp + jitter) and lateral offsets {0, 3, 5} mm, place the plug at the v2 far
standoff with `place_with_offset_v2` (exactly the training-collection placement) and roll out 240 steps of:
  straight_push, default v2 spiral (free_entry 25 mm), random actions (uniform in +-ACT_SCALE).
Reports: placement stage, true gap, start error vs the intended policy-frame start (`xg0 = [-35,0,...]`),
IK failures, BOX clips, peak contact force, final depth / lateral / angle, strict success.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))

from blindins.analysis_common import load_locked_split, parse_gid  # noqa: E402
from blindins.core import ACT_SCALE, BOX, HIST, ROT_LEVER_MM, U_CAP, V2_STEPS, XG0_AXIAL_MM, clone_state_dict  # noqa: E402
from blindins.v2_sim import place_with_offset_v2, sample_fixed_grasp  # noqa: E402

_W: dict = {"ready": False}


class _RandomCtrl:
    def __init__(self, seed: int):
        self.act_scale = ACT_SCALE.copy()
        self.rng = np.random.default_rng(seed)

    def reset(self, _b=1):
        pass

    def act(self, obs, noise=False):
        return torch.from_numpy((self.rng.uniform(-1, 1, size=(1, 6)) * self.act_scale).astype(np.float32)), None


def _job(job: tuple) -> list[dict]:
    g, grasp, eps_list, steps, seed = job
    if not _W["ready"]:
        torch.set_num_threads(1)
        sys.path.insert(0, str(CODE_ROOT / "third_party/ManiSkill/world_model/src"))
        from blindins import norender

        norender.apply()
        from blindins.wm_glue import state_only_robot

        state_only_robot()
        _W["ready"] = True
    from mani_skill.envs.tasks.tabletop.wminsertion_v2.ports import get_port_spec
    from blindins.cam_goal import local_dls_ik
    from blindins.closed_loop_spiral import ClosedLoopSpiralController, SpiralCfg, StraightPushController
    from wm.collect.explore import Explorer
    from wm.data.outcome import diagnosis
    from wm.data.recorder import _truth_rel
    from wm.env.expert import Expert
    from wm.env.robot import Robot
    from wm.sim.geometry import pose_from_state, port_axes, relative_state

    robot = Robot(g["port"])
    out = []
    try:
        robot.reset(int(g["episode_seed"]), float(grasp[0]), float(grasp[1]))
        expert = Expert(robot)
        if not (expert.to_safe_from_spawn() and expert.run("insert", lambda *a: None, seed_offset=0).get("completed")):
            return [{"grasp": g["grasp"], "error": "ref_insert_fail"}]
        H_star = robot.hand_pose()
        R = port_axes(np.asarray(g["axis"], dtype=np.float64))
        L_mm = float(get_port_spec(g["port"]).pin_length_m) * 1000.0
        scale = np.r_[np.full(3, 1000.0), np.full(3, float(ROT_LEVER_MM))]
        ex = Explorer(robot, H_star, np.asarray(g["axis"], dtype=np.float64))
        if not ex.remember_standoff():
            return [{"grasp": g["grasp"], "error": "standoff_fail"}]
        st0 = clone_state_dict(robot.env.unwrapped.get_state_dict())
        ctrls = {
            "straight_push": StraightPushController(),
            "spiral_v2_default": ClosedLoopSpiralController(SpiralCfg(free_entry_mm=25.0)),
            "random": _RandomCtrl(seed),
        }
        for eps_raw in eps_list:
            eps = np.asarray(eps_raw, dtype=np.float64)
            robot.env.unwrapped.set_state_dict(clone_state_dict(st0))
            robot.base.agent.controller.reset()
            t0 = time.time()
            stage, gap = place_with_offset_v2(robot, ex, H_star, eps, L_mm, st_standoff=st0)
            rec = {"grasp": g["grasp"], "port": g["port"], "eps": np.round(eps, 3).tolist(), "stage": stage, "true_gap_mm": round(gap, 2), "place_s": round(time.time() - t0, 1)}
            if stage != "ok":
                out.append(rec)
                continue
            x0 = relative_state(robot.hand_pose(), H_star, R) * scale
            xg0 = x0 + eps
            rec["xg0"] = np.round(xg0, 3).tolist()
            rec["xg0_err_mm"] = round(float(np.linalg.norm(xg0[:3] - np.r_[XG0_AXIAL_MM, 0.0, 0.0])), 3)
            snap = clone_state_dict(robot.env.unwrapped.get_state_dict())
            rec["ctrl"] = {}
            for cname, ctrl in ctrls.items():
                robot.env.unwrapped.set_state_dict(clone_state_dict(snap))
                robot.base.agent.controller.reset()
                x = relative_state(robot.hand_pose(), H_star, R) * scale
                cmd = x.copy()
                hx, hc = [x.copy()] * (HIST + 1), [cmd.copy()] * (HIST + 1)
                ctrl.reset(1)
                ik_f = clips = 0
                fmax = 0.0
                for _t in range(steps):
                    fr = [np.concatenate([hx[-HIST + k] + eps, hc[-HIST + k] - hx[-HIST + k], hc[-HIST + k] - hc[-HIST + k - 1]]) for k in range(HIST)]
                    a = ctrl.act(torch.from_numpy(np.concatenate(fr).astype(np.float32)[None]), noise=False)[0].numpy()[0].astype(np.float64)
                    raw = cmd + a
                    new = np.clip(raw, -eps - BOX, -eps + BOX)
                    clips += int(not np.array_equal(new, raw))
                    lead = new - x
                    nl = float(np.linalg.norm(lead))
                    if nl > U_CAP:
                        lead *= U_CAP / nl
                    cand = x + lead
                    sol = local_dls_ik(robot, pose_from_state(cand / scale, H_star, R), robot.qpos())
                    if sol is None:
                        ik_f += 1
                        sol = np.array(robot.qpos(), dtype=np.float32, copy=True)
                        cmd = x.copy()
                    else:
                        cmd = cand
                    robot._command(sol, 1)
                    x = relative_state(robot.hand_pose(), H_star, R) * scale
                    hx.append(x.copy())
                    hc.append(cmd.copy())
                    f = robot.base.scene.get_pairwise_contact_forces(robot.base.charger, robot.base.receptacle)
                    f = f.detach().cpu().numpy() if hasattr(f, "detach") else np.asarray(f)
                    fmax = max(fmax, float(np.linalg.norm(np.asarray(f, dtype=np.float64).reshape(3))))
                d = diagnosis(_truth_rel(robot))
                dep, lat, ang = float(d["depth_left_m"]) * 1e3, float(d["lateral_m"]) * 1e3, float(d["angle_deg"])
                rec["ctrl"][cname] = {
                    "strict": bool(abs(dep) < 1.25 and lat < 2.0 and ang < 4.0),
                    "depth_left_mm": round(dep, 2), "lat_mm": round(lat, 2), "ang_deg": round(ang, 2),
                    "ik_fails": ik_f, "box_clips": clips, "max_force_n": round(fmax, 1),
                }
            out.append(rec)
    finally:
        try:
            robot.env.close()
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] close: {exc}", file=sys.stderr, flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="data/split.json")
    ap.add_argument("--grasps-dir", default="data/wm_v1_src")
    ap.add_argument("--n-grasps", type=int, default=8)
    ap.add_argument("--steps", type=int, default=V2_STEPS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="results_v2_cadfree/smoke_test.json")
    args = ap.parse_args()

    split_path = CODE_ROOT / args.split
    split_gids = load_locked_split(split_path)
    raw = json.loads(split_path.read_text(encoding="utf-8"))
    axis = {}
    for gj in sorted((CODE_ROOT / args.grasps_dir).glob("*/*/grasp.json")):
        info = json.loads(gj.read_text(encoding="utf-8"))
        axis[parse_gid(str(info["port"]), str(info["grasp"]))] = info.get("axis")
    train = []
    for item in raw["splits"]["train"]:
        gid = parse_gid(str(item["port"]), str(item["grasp"]))
        if gid not in split_gids["train"] or axis.get(gid) is None:
            raise ValueError(f"bad train grasp {item['grasp']}")
        train.append({**item, "axis": axis[gid]})
    # 2 grasps per port (ports A-D) by default
    by_port: dict[str, list] = {}
    for it in train:
        by_port.setdefault(it["port"], []).append(it)
    per = max(1, args.n_grasps // 4)
    chosen = [it for p in sorted(by_port) for it in by_port[p][:per]]
    rng = np.random.default_rng(args.seed)
    jobs = []
    for i, g in enumerate(chosen):
        eps_list = []
        for r in (0.0, 3.0, 5.0):
            th = float(rng.uniform(0, 2 * math.pi))
            eps_list.append([float(rng.uniform(-1, 1)), r * math.cos(th), r * math.sin(th), *rng.uniform(-0.75, 0.75, 3).tolist()])
        jobs.append((g, sample_fixed_grasp(rng), eps_list, int(args.steps), int(args.seed) + i))
    t0 = time.time()
    recs = []
    with mp.get_context("spawn").Pool(min(args.workers, len(jobs))) as pool:
        for r in pool.imap_unordered(_job, jobs):
            recs.extend(r)
    summ = {"n": len(recs), "place_ok": sum(1 for r in recs if r.get("stage") == "ok"), "errors": [r for r in recs if "error" in r]}
    for c in ("straight_push", "spiral_v2_default", "random"):
        rs = [r["ctrl"][c] for r in recs if "ctrl" in r]
        if rs:
            summ[c] = {
                "strict": sum(x["strict"] for x in rs), "n": len(rs),
                "ik_fails_max": max(x["ik_fails"] for x in rs), "box_clips_max": max(x["box_clips"] for x in rs),
                "force_max": max(x["max_force_n"] for x in rs),
            }
    summ["xg0_err_mm_max"] = max((r["xg0_err_mm"] for r in recs if "xg0_err_mm" in r), default=None)
    summ["elapsed_s"] = round(time.time() - t0, 1)
    out = CODE_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summ, "records": recs}, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1), flush=True)
    for r in recs:
        print(r.get("grasp"), r.get("eps", [None])[1:3] if r.get("eps") else None, r.get("stage"), r.get("true_gap_mm"), r.get("xg0_err_mm"),
              {c: (v["strict"], v["depth_left_mm"], v["lat_mm"], v["ik_fails"], v["max_force_n"]) for c, v in r.get("ctrl", {}).items()}, flush=True)


if __name__ == "__main__":
    main()
