"""Tune `ClosedLoopSpiralController` strictly on `train` (32 grasps) and verify on `dev` (9 grasps).

DreamIn v2 protocol (identical start distribution to v2 training): fixed repeatable grasp + jitter,
`DiskErrorSampler` 0-5 mm lateral offsets, far standoff (`xg0[0] = -35 mm`), rotation lever 17 mm, 240 steps.

Zero `test` / unseen-shape peeking:
  - Grid-searches `SpiralCfg` parameters ONLY on the 32 `train` grasps.
  - Evaluates the top candidates on `dev` (9 grasps) using the exact locked split, ranks them by `dev`
    4-Port Macro strict success rate, and saves the ranked top-k (final pick is re-done inside the 0-CAD
    live `dev` sweep together with every learned controller).
  - Restores clean PhysX standoff snapshot before every episode so zero plug slip contaminates `H_star`.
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

from blindins.analysis_common import load_locked_split, parse_gid  # noqa: E402
from blindins.cam_goal import local_dls_ik  # noqa: E402
from blindins.closed_loop_spiral import ClosedLoopSpiralController, SpiralCfg  # noqa: E402
from blindins.core import BOX, HIST, ROT_LEVER_MM, U_CAP, V2_STEPS, clone_state_dict  # noqa: E402
from blindins.v2_sim import (  # noqa: E402
    DiskErrorSampler,
    is_place_ok,
    place_with_offset_v2,
    sample_fixed_grasp,
    setup_standoff_v2,
)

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
    g, grasp_v2, cfg_dict, eps_list, steps, allowed_gids = job
    _setup()
    from mani_skill.envs.tasks.tabletop.wminsertion_v2.ports import get_port_spec
    from wm.data.outcome import diagnosis
    from wm.data.recorder import _truth_rel
    from wm.env.robot import Robot
    from wm.sim.geometry import pose_from_state, port_axes, relative_state

    gid = parse_gid(str(g["port"]), str(g["grasp"]))
    if gid not in allowed_gids:
        raise ValueError(f"LEAKAGE VIOLATION in spiral tuner worker: gid={gid} ({g['grasp']}) forbidden")

    ctrl = ClosedLoopSpiralController(SpiralCfg(**cfg_dict))
    ok_cnt = 0
    fb_cnt = 0
    strict_cnt = 0
    try:
        if _WSTATE["port"] != g["port"]:
            _close_env()
            _WSTATE["robot"], _WSTATE["port"] = Robot(g["port"]), g["port"]
        robot = _WSTATE["robot"]
        robot.reset(int(g["episode_seed"]), float(grasp_v2[0]), float(grasp_v2[1]))
        axis = np.asarray(g["axis"], dtype=np.float64)
        H_star, ex, st_reason = setup_standoff_v2(robot, axis)
        if H_star is None or ex is None:
            return {"port": g["port"], "gid": gid, "attempted": len(eps_list), "ok": 0, "fallback": 0, "strict": 0, "error": st_reason}
        R = port_axes(axis)
        L_mm = float(get_port_spec(g["port"]).pin_length_m) * 1000.0  # true pin: placement geometry only
        scale = np.r_[np.full(3, 1000.0), np.full(3, float(ROT_LEVER_MM))]
        st_standoff = clone_state_dict(robot.env.unwrapped.get_state_dict())

        for eps_raw in eps_list:
            eps = np.asarray(eps_raw, dtype=np.float64)
            robot.env.unwrapped.set_state_dict(clone_state_dict(st_standoff))
            robot.base.agent.controller.reset()
            stage, _true_gap_mm = place_with_offset_v2(robot, ex, H_star, eps, L_mm, st_standoff=st_standoff)
            if not is_place_ok(stage):
                # Zero-skip discipline: place failure counts as episode failure in full denominator!
                continue
            if stage == "ok_fallback":
                fb_cnt += 1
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
            "fallback": fb_cnt,
            "strict": strict_cnt,
            "fatal_error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }

    return {"port": g["port"], "gid": gid, "attempted": len(eps_list), "ok": ok_cnt, "fallback": fb_cnt, "strict": strict_cnt}


def _evaluate_cfg(
    pool,
    grasps: list[dict],
    cfg_dict: dict,
    eps_by_gid: dict[int, list],
    grasp_by_gid: dict[int, tuple[float, float]],
    steps: int,
    allowed_gids: frozenset[int],
) -> dict:
    jobs = [(g, grasp_by_gid[g["gid"]], cfg_dict, eps_by_gid[g["gid"]], steps, allowed_gids) for g in grasps]
    by_port = {p: {"att": 0, "st": 0} for p in "ABCD"}
    ok_total = 0
    fb_total = 0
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
        fb_total += int(res.get("fallback", 0))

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
        "fallback_places": fb_total,
        "attempted": total_att,
        "errors": errors,
    }


def _v2_candidates() -> list[dict]:
    """v2 grid: free_entry_mm=28 (> max true gap 22.5 mm + live axial margin, < ~34 mm full insertion).

    Under the 240-step budget (~25-35 steps approach + ~205 steps search), covering a 5 mm disk
    (area ~78.5 mm^2) creates a genuine pitch-vs-coverage tradeoff (steps ~ pi*R^2 / (pitch*v_lat)):
    we include both fine-pitch (<0.50 mm, matches 0.50 mm clearance) and faster-sweep (0.60-0.85 mm)
    candidates so `train` -> `dev` picks the empirical optimum fairly.
    """
    base = dict(free_entry_mm=28.0)
    grid = [
        dict(),  # SpiralCfg defaults (v1 tuned) with v2 free-entry guard
        dict(u_approach_mm=1.60, pitch_mm=0.45, v_lat_mm=0.90, r_max_mm=5.5),
        dict(u_approach_mm=1.60, pitch_mm=0.50, v_lat_mm=0.80, r_max_mm=5.5),
        dict(u_approach_mm=1.60, pitch_mm=0.50, v_lat_mm=1.00, r_max_mm=5.5),
        dict(u_approach_mm=1.60, pitch_mm=0.60, v_lat_mm=0.80, r_max_mm=5.5),
        dict(u_approach_mm=1.60, pitch_mm=0.70, v_lat_mm=0.90, r_max_mm=5.5),
        dict(u_approach_mm=1.60, pitch_mm=0.80, v_lat_mm=1.00, r_max_mm=5.5),
        dict(u_approach_mm=1.60, pitch_mm=0.60, v_lat_mm=0.60, r_max_mm=5.0),
        dict(u_approach_mm=1.60, pitch_mm=0.70, v_lat_mm=0.80, r_max_mm=6.0, u_preload_mm=0.85),
        dict(u_approach_mm=1.60, pitch_mm=0.80, v_lat_mm=1.00, r_max_mm=6.0, drop_thresh_mm=0.50),
        dict(u_approach_mm=1.60, pitch_mm=0.70, v_lat_mm=0.90, r_max_mm=5.5, enable_recovery=False),
        dict(u_approach_mm=1.60, pitch_mm=0.85, v_lat_mm=1.00, r_max_mm=6.0, u_preload_mm=0.90),
    ]
    return [SpiralCfg(**{**base, **g}).to_dict() for g in grid]


def main() -> None:
    ap = argparse.ArgumentParser(description="v2: tune ClosedLoopSpiralController on train -> rank on dev (zero test leakage)")
    ap.add_argument("--split", default="data/split.json")
    ap.add_argument("--grasps-dir", default="data/wm_v1_src")
    ap.add_argument("--out", default="results_v2_cadfree/closed_spiral_v2_tuned.json")
    ap.add_argument("--eps-per-grasp", type=int, default=8)
    ap.add_argument("--steps", type=int, default=V2_STEPS)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261205)
    args = ap.parse_args()

    if args.eps_per_grasp < 1 or args.steps < 1 or args.workers < 1 or args.top_k < 1:
        raise ValueError("eps-per-grasp >= 1, steps >= 1, top-k >= 1 and workers >= 1 required")

    split_path = _resolve(args.split)
    grasps_dir = _resolve(args.grasps_dir)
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

    eps_sampler = DiskErrorSampler(device="cpu")
    rng = np.random.default_rng(int(args.seed) & 0xFFFFFFFF)
    eps_by_split: dict[str, dict[int, list]] = {}
    grasp_by_split: dict[str, dict[int, tuple[float, float]]] = {}
    for sp in ("train", "dev"):
        eps_by_split[sp] = {}
        grasp_by_split[sp] = {}
        for g_idx, g in enumerate(splits_grasps[sp]):
            eps_by_split[sp][g["gid"]] = [
                eps_sampler.sample_np(0, rng, quad_id=(g_idx * int(args.eps_per_grasp) + k) % 4).tolist()
                for k in range(int(args.eps_per_grasp))
            ]
            grasp_by_split[sp][g["gid"]] = sample_fixed_grasp(rng)

    candidates = _v2_candidates()

    t0 = time.time()
    train_results = []
    with mp.get_context("spawn").Pool(int(args.workers)) as pool:
        for i, cfg_d in enumerate(candidates):
            tr_m = _evaluate_cfg(
                pool, splits_grasps["train"], cfg_d, eps_by_split["train"], grasp_by_split["train"],
                int(args.steps), frozenset(split_gids["train"]),
            )
            train_results.append({"idx": i, "cfg": cfg_d, "train": tr_m})
            print(f"[TRAIN {i + 1}/{len(candidates)}] macro={tr_m['macro']:.4f} micro={tr_m['micro']:.4f} ok={tr_m['ok']}/{tr_m['attempted']} by_port={tr_m['by_port']}", flush=True)

        train_results.sort(key=lambda x: (x["train"]["macro"], x["train"]["micro"]), reverse=True)
        top_k = train_results[: int(args.top_k)]
        for entry in top_k:
            dev_m = _evaluate_cfg(
                pool, splits_grasps["dev"], entry["cfg"], eps_by_split["dev"], grasp_by_split["dev"],
                int(args.steps), frozenset(split_gids["dev"]),
            )
            entry["dev"] = dev_m
            print(f"[DEV   idx={entry['idx']}] macro={dev_m['macro']:.4f} micro={dev_m['micro']:.4f} ok={dev_m['ok']}/{dev_m['attempted']} by_port={dev_m['by_port']}", flush=True)

    top_k.sort(key=lambda x: (x["dev"]["macro"], x["dev"]["micro"]), reverse=True)
    best = top_k[0]
    payload = {
        "protocol": "dreamin_v2_cadfree",
        "complete": True,
        "eps_sampler": eps_sampler.describe(),
        "steps": int(args.steps),
        "best_cfg": best["cfg"],
        "best_train": best["train"],
        "best_dev": best["dev"],
        "ranked_top_k": [{"idx": e["idx"], "cfg": e["cfg"], "train": e["train"], "dev": e["dev"]} for e in top_k],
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
