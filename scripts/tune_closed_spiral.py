"""Tune `ClosedLoopSpiralController` strictly on `train` (32 grasps) and verify on `dev` (9 grasps).

Zero `test` / unseen-shape peeking:
  - Grid-searches `SpiralCfg` parameters ONLY on the 32 `train` grasps using `data/cam_eps_bank.npz`
    (`train`-only empirical camera errors + 4-quadrant uniform mix).
  - Evaluates the top candidates on `dev` (9 grasps) using the exact locked split and selects the
    best configuration by `dev` 4-Port Macro strict success rate.
  - Restores clean PhysX standoff snapshot before every episode so zero plug slip contaminates `H_star`.
  - Saves `results/closed_spiral_tuned.json` atomically for `scripts/eval_live_cam.py`.
"""
from __future__ import annotations

import argparse
import atexit
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = (
    CODE_ROOT.parent
    if (CODE_ROOT.name == "code" and not (CODE_ROOT / "data/split.json").exists() and (CODE_ROOT.parent / "data/split.json").exists())
    else CODE_ROOT
)
sys.path.insert(0, str(CODE_ROOT))

from blindins.analysis_common import PORT_TO_ID, load_locked_split, parse_gid  # noqa: E402
from blindins.cam_goal import CameraErrorBank, local_dls_ik, robust_kinematic_move  # noqa: E402
from blindins.closed_loop_spiral import ClosedLoopSpiralController, SpiralCfg  # noqa: E402
from blindins.core import BOX, HIST, U_CAP, clone_state_dict  # noqa: E402

_WSTATE = {"ready": False, "robot": None, "port": None}


def _close_env() -> None:
    try:
        if _WSTATE["robot"] is not None:
            _WSTATE["robot"].env.close()
    except Exception:  # noqa: BLE001
        pass
    _WSTATE["robot"], _WSTATE["port"] = None, None


def _setup() -> None:
    if _WSTATE["ready"]:
        return
    torch.set_num_threads(1)
    sys.path.insert(0, str(CODE_ROOT))
    sys.path.insert(0, str(ROOT / "third_party/ManiSkill/world_model/src"))
    from blindins import norender

    norender.apply()
    from blindins.wm_glue import state_only_robot

    state_only_robot()
    atexit.register(_close_env)
    _WSTATE["ready"] = True


def _resolve(p_str: str) -> Path:
    p = Path(p_str)
    return p if p.is_absolute() else (ROOT / p)


def _eval_grasp_worker(job: tuple) -> dict:
    g, cfg_dict, eps_list, steps, allowed_gids = job
    _setup()
    from mani_skill.envs.tasks.tabletop.wminsertion_v2.ports import get_port_spec
    from wm.collect.explore import Explorer, offset_pose
    from wm.data.outcome import diagnosis
    from wm.data.recorder import _truth_rel
    from wm.env.expert import Expert
    from wm.env.robot import Robot
    from wm.sim.geometry import pose_from_state, port_axes, relative_state

    gid = parse_gid(str(g["port"]), str(g["grasp"]))
    if gid not in allowed_gids:
        raise ValueError(f"LEAKAGE VIOLATION in spiral tuner worker: gid={gid} ({g['grasp']}) forbidden")

    ctrl = ClosedLoopSpiralController(SpiralCfg(**cfg_dict))
    ok_cnt = 0
    strict_cnt = 0
    try:
        if _WSTATE["port"] != g["port"]:
            _close_env()
            _WSTATE["robot"], _WSTATE["port"] = Robot(g["port"]), g["port"]
        robot = _WSTATE["robot"]
        expert = Expert(robot)
        robot.reset(int(g["episode_seed"]), float(g["pitch_deg"]), float(g["grasp_pos_m"]))
        if not (expert.to_safe_from_spawn() and expert.run("insert", lambda *a: None, seed_offset=0).get("completed")):
            return {"port": g["port"], "gid": gid, "attempted": len(eps_list), "ok": 0, "strict": 0, "error": "ref_insert_fail"}
        H_star = robot.hand_pose()
        axis = np.asarray(g["axis"], dtype=np.float64)
        R = port_axes(axis)
        L_mm = float(get_port_spec(g["port"]).pin_length_m) * 1000.0
        scale = np.r_[np.full(3, 1000.0), np.full(3, L_mm)]
        ex = Explorer(robot, H_star, axis)
        if not ex.remember_standoff():
            return {"port": g["port"], "gid": gid, "attempted": len(eps_list), "ok": 0, "strict": 0, "error": "standoff_fail"}
        st_standoff = clone_state_dict(robot.env.unwrapped.get_state_dict())

        for eps_raw, gap_mm in eps_list:
            eps = np.asarray(eps_raw, dtype=np.float64)
            # Exact H*-frame axial gap matching live place_at_cam_preinsert & TrainStandoffSampler
            true_gap_mm = min(11.5, max(float(gap_mm) + float(eps[0]), 0.8))
            lat_m = (-eps[1:3] / 1000.0).tolist()
            rot_d = (-np.degrees(eps[3:] / L_mm)).tolist()

            robot.env.unwrapped.set_state_dict(clone_state_dict(st_standoff))
            robot.base.agent.controller.reset()
            stage = ex.place({
                "gap_m": true_gap_mm / 1000.0,
                "lateral_m": lat_m,
                "rotvec_deg": rot_d,
            })
            if stage != "ok":
                robot.env.unwrapped.set_state_dict(clone_state_dict(st_standoff))
                robot.base.agent.controller.reset()
                far_T = offset_pose(H_star, ex.F, -(ex.L + 0.015), lat_m, rot_d)
                near_T = offset_pose(H_star, ex.F, -(ex.L + true_gap_mm / 1000.0), lat_m, rot_d)
                if robust_kinematic_move(
                    robot, far_T, max_lin=0.0015, settle_steps=40, tol_m=0.0015, tol_deg=0.8, fk_trim_iters=2, allow_rrt=False
                ) and robust_kinematic_move(
                    robot, near_T, max_lin=0.0012, settle_steps=50, tol_m=0.0010, tol_deg=0.6, fk_trim_iters=3, allow_rrt=False
                ):
                    stage = "ok"
            if stage != "ok":
                # Zero-skip discipline: place failure counts as episode failure in full denominator!
                continue
            ok_cnt += 1
            x = relative_state(robot.hand_pose(), H_star, R) * scale
            cmd = x.copy()
            hist_x = [x.copy()] * (HIST + 1)
            hist_xc = [cmd.copy()] * (HIST + 1)
            ctrl.reset(1)
            for _t in range(steps):
                frames = [
                    np.concatenate([
                        hist_x[-HIST + k] + eps,
                        hist_xc[-HIST + k] - hist_x[-HIST + k],
                        hist_xc[-HIST + k] - hist_xc[-HIST + k - 1],
                    ])
                    for k in range(HIST)
                ]
                obs = torch.from_numpy(np.concatenate(frames).astype(np.float32)[None, :])
                a_t, _ = ctrl.act(obs, noise=False)
                a = a_t.numpy()[0].astype(np.float64)
                new_cmd = np.clip(cmd + a, -eps - BOX, -eps + BOX)
                lead = new_cmd - x
                nl = float(np.linalg.norm(lead))
                if nl > U_CAP:
                    lead *= U_CAP / nl
                cmd_cand = x + lead
                sol = local_dls_ik(robot, pose_from_state(cmd_cand / scale, H_star, R), robot.qpos())
                if sol is None:
                    sol = np.array(robot.qpos(), dtype=np.float32, copy=True)
                    cmd = x.copy()
                else:
                    cmd = cmd_cand
                robot._command(sol, 1)
                x = relative_state(robot.hand_pose(), H_star, R) * scale
                hist_x.append(x.copy())
                hist_xc.append(cmd.copy())
            d = diagnosis(_truth_rel(robot))
            if (
                abs(float(d["depth_left_m"]) * 1000.0) < 1.25
                and float(d["lateral_m"]) * 1000.0 < 2.0
                and float(d["angle_deg"]) < 4.0
            ):
                strict_cnt += 1
    except Exception as exc:  # noqa: BLE001
        _close_env()
        return {
            "port": g["port"],
            "gid": gid,
            "attempted": len(eps_list),
            "ok": ok_cnt,
            "strict": strict_cnt,
            "fatal_error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }

    return {"port": g["port"], "gid": gid, "attempted": len(eps_list), "ok": ok_cnt, "strict": strict_cnt}


def _evaluate_cfg(pool, grasps: list[dict], cfg_dict: dict, eps_by_gid: dict[int, list], steps: int, allowed_gids: frozenset[int]) -> dict:
    jobs = [(g, cfg_dict, eps_by_gid[g["gid"]], steps, allowed_gids) for g in grasps]
    by_port = {p: {"att": 0, "st": 0} for p in "ABCD"}
    ok_total = 0
    errors = []
    fatal_errors = []
    for res in pool.imap_unordered(_eval_grasp_worker, jobs):
        if "fatal_error" in res:
            fatal_errors.append({"gid": res["gid"], "error": res["fatal_error"]})
        if "error" in res:
            errors.append({"gid": res["gid"], "error": res["error"]})
        p = res["port"]
        by_port[p]["att"] += int(res["attempted"])
        by_port[p]["st"] += int(res["strict"])
        ok_total += int(res.get("ok", 0))

    if fatal_errors:
        raise RuntimeError(f"Worker crashed during spiral evaluation: {fatal_errors[:3]}")
    if ok_total == 0:
        raise RuntimeError(f"Zero episodes completed during spiral evaluation (errors={errors[:5]})")

    rates = {p: (float(v["st"]) / float(v["att"]) if v["att"] > 0 else 0.0) for p, v in by_port.items()}
    macro = float(np.mean([rates[p] for p in "ABCD"]))
    total_att = sum(v["att"] for v in by_port.values())
    total_st = sum(v["st"] for v in by_port.values())
    return {
        "macro": round(macro, 4),
        "micro": round(float(total_st) / float(total_att), 4) if total_att > 0 else 0.0,
        "by_port": {p: round(rates[p], 4) for p in "ABCD"},
        "strict": total_st,
        "ok": ok_total,
        "attempted": total_att,
        "errors": errors,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Tune ClosedLoopSpiralController strictly on train -> select on dev (zero test leakage)")
    ap.add_argument("--split", default="data/split.json")
    ap.add_argument("--grasps-dir", default="data/wm_v1_src")
    ap.add_argument("--cam-bank", default="data/cam_eps_bank.npz")
    ap.add_argument("--out", default="results/closed_spiral_tuned.json")
    ap.add_argument("--eps-per-grasp", type=int, default=6)
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261205)
    args = ap.parse_args()

    if args.eps_per_grasp < 1 or args.steps < 1 or args.workers < 1:
        raise ValueError("eps-per-grasp >= 1, steps >= 1, and workers >= 1 required")

    split_path = _resolve(args.split)
    grasps_dir = _resolve(args.grasps_dir)
    cam_bank_path = _resolve(args.cam_bank)
    out_path = _resolve(args.out)

    split_gids = load_locked_split(split_path)
    raw = json.loads(split_path.read_text(encoding="utf-8"))
    axis_by_gid: dict[int, list[float]] = {}
    for gj in sorted(grasps_dir.glob("*/*/grasp.json")):
        info = json.loads(gj.read_text(encoding="utf-8"))
        gid = parse_gid(str(info["port"]), str(info["grasp"]))
        if info.get("axis") is not None:
            axis_by_gid[gid] = [float(v) for v in info["axis"]]

    splits_grasps: dict[str, list[dict]] = {}
    for sp in ("train", "dev"):
        gl = []
        for item in raw["splits"][sp]:
            gid = parse_gid(str(item["port"]), str(item["grasp"]))
            if gid in split_gids["test"]:
                raise ValueError(f"LEAKAGE VIOLATION: test gid={gid} entered spiral tuning")
            if gid not in axis_by_gid:
                raise KeyError(f"Missing axis for {item['grasp']} under {grasps_dir}")
            rec = dict(item)
            rec["gid"] = gid
            rec["axis"] = axis_by_gid[gid]
            gl.append(rec)
        splits_grasps[sp] = gl

    cam_bank = CameraErrorBank(
        cam_bank_path,
        device="cpu",
        empirical_prob=0.50,
        uniform_scale_mm=(1.0, 2.2, 2.2, 0.55, 0.55, 0.55),
        verify_split=True,
        split_path=split_path,
    )
    rng = np.random.default_rng(int(args.seed) & 0xFFFFFFFF)
    eps_by_split: dict[str, dict[int, list]] = {}
    for sp in ("train", "dev"):
        eps_by_split[sp] = {}
        for g in splits_grasps[sp]:
            pid = PORT_TO_ID[g["port"]]
            eps_by_split[sp][g["gid"]] = [
                (cam_bank.sample_np(pid, rng, quad_id=k % 4).tolist(), float(rng.uniform(2.5, 5.0)))
                for k in range(int(args.eps_per_grasp))
            ]

    candidates = [
        SpiralCfg().to_dict(),
        SpiralCfg(pitch_mm=0.35, v_lat_mm=0.22, u_preload_mm=0.65).to_dict(),
        SpiralCfg(pitch_mm=0.35, v_lat_mm=0.28, u_preload_mm=0.75).to_dict(),
        SpiralCfg(pitch_mm=0.42, v_lat_mm=0.24, u_preload_mm=0.80, drop_thresh_mm=0.50).to_dict(),
        SpiralCfg(pitch_mm=0.42, v_lat_mm=0.30, u_preload_mm=0.70, drop_thresh_mm=0.55).to_dict(),
        SpiralCfg(pitch_mm=0.50, v_lat_mm=0.26, u_preload_mm=0.72, r_max_mm=3.60).to_dict(),
        SpiralCfg(pitch_mm=0.50, v_lat_mm=0.32, u_preload_mm=0.85, drop_thresh_mm=0.60).to_dict(),
        SpiralCfg(pitch_mm=0.38, v_lat_mm=0.26, u_preload_mm=0.75, wrist_compliance=0.85, rx_dither_mm=0.14).to_dict(),
        SpiralCfg(pitch_mm=0.45, v_lat_mm=0.26, u_preload_mm=0.68, enable_recovery=False).to_dict(),
    ]

    t0 = time.time()
    train_results = []
    with mp.get_context("spawn").Pool(int(args.workers)) as pool:
        for i, cfg_d in enumerate(candidates):
            tr_m = _evaluate_cfg(pool, splits_grasps["train"], cfg_d, eps_by_split["train"], int(args.steps), frozenset(split_gids["train"]))
            train_results.append({"idx": i, "cfg": cfg_d, "train": tr_m})
            print(f"[TRAIN {i + 1}/{len(candidates)}] macro={tr_m['macro']:.4f} micro={tr_m['micro']:.4f} ok={tr_m['ok']}/{tr_m['attempted']} by_port={tr_m['by_port']}", flush=True)

        train_results.sort(key=lambda x: (x["train"]["macro"], x["train"]["micro"]), reverse=True)
        top_k = train_results[:3]
        for entry in top_k:
            dev_m = _evaluate_cfg(pool, splits_grasps["dev"], entry["cfg"], eps_by_split["dev"], int(args.steps), frozenset(split_gids["dev"]))
            entry["dev"] = dev_m
            print(f"[DEV   idx={entry['idx']}] macro={dev_m['macro']:.4f} micro={dev_m['micro']:.4f} ok={dev_m['ok']}/{dev_m['attempted']} by_port={dev_m['by_port']}", flush=True)

    top_k.sort(key=lambda x: (x["dev"]["macro"], x["dev"]["micro"]), reverse=True)
    best = top_k[0]
    payload = {
        "best_cfg": best["cfg"],
        "best_train": best["train"],
        "best_dev": best["dev"],
        "candidates_train": train_results,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f"{out_path.stem}.{os.getpid()}.tmp{out_path.suffix}")
    try:
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, out_path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    print(f"SELECTED SpiralCfg idx={best['idx']} dev_macro={best['dev']['macro']:.4f} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
