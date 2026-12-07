"""Stage 2: Pure scripted 4-quadrant blind-search & wall-blocking simulator collector strictly on `train` (32 grasps).

Purpose (purely model-free physics data supplementation — scripted 4-quadrant exploration):
  - Collects 80-step real ManiSkill trajectories STRICTLY on the 32 `train` grasps in `data/split.json`
    (`dev` 9 grasps and `test` 12 grasps are hard-blocked via `load_locked_split`).
  - Balances initial `eps` across all 4 `(x_y, x_z)` quadrants (oversampling starved `x_z >= 0` quadrants 2:1)
    with exact 50/50 mode balance (`straight_push` wall-blocking counterexamples and `spiral_sweep`
    light-normal-force search + hole-entry positives) inside EVERY single quadrant.
  - Saves both `t##_explore.npz` and `grasp.json` atomically (`tmp` + `os.replace`) in the schema ingested
    by `scripts/prep_states.py`, cleaning up partial artifacts on any error.
"""
from __future__ import annotations

import argparse
import atexit
import glob
import json
import math
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = (
    CODE_ROOT.parent
    if (CODE_ROOT.name == "code" and not (CODE_ROOT / "data/split.json").exists() and (CODE_ROOT.parent / "data/split.json").exists())
    else CODE_ROOT
)
_STATE = {"ready": False, "robot": None, "port": None}


def _close_worker_env() -> None:
    try:
        if _STATE["robot"] is not None:
            _STATE["robot"].env.close()
    except Exception:  # noqa: BLE001
        pass
    _STATE["robot"], _STATE["port"] = None, None


def _setup() -> None:
    if _STATE["ready"]:
        return
    sys.path.insert(0, str(CODE_ROOT))
    sys.path.insert(0, str(ROOT / "third_party/ManiSkill/world_model/src"))
    from blindins import norender

    norender.apply()
    from blindins.wm_glue import state_only_robot

    state_only_robot()
    atexit.register(_close_worker_env)
    _STATE["ready"] = True


def _make_force_recorder(robot):
    from wm.data.recorder import Recorder

    class ForceRecorder(Recorder):
        def __init__(self, rob):
            super().__init__(rob, images=False)

        def _sample(self, image):
            super()._sample(image=False)
            base = self.robot.base
            force = base.scene.get_pairwise_contact_forces(base.charger, base.receptacle)
            force = force.cpu().numpy() if hasattr(force, "cpu") else np.asarray(force)
            self.buf.setdefault("eval_force_world", []).append(np.asarray(force, np.float32).reshape(3))

        def end(self):
            out = super().end()
            out["eval_force_world"] = np.asarray(self.buf["eval_force_world"], np.float32)
            return out

    return ForceRecorder(robot)


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp{path.suffix}")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _cleanup_grasp_dir(gdir: Path) -> None:
    if not gdir.exists():
        return
    for stale in gdir.glob("t*_explore*.npz"):
        stale.unlink(missing_ok=True)
    for tmpf in gdir.glob("*.tmp*"):
        tmpf.unlink(missing_ok=True)


def run_grasp(job: tuple) -> dict:
    g, out_dir, cfg_dict, seed, allowed_train_gids = job
    _setup()
    from mani_skill.envs.tasks.tabletop.wminsertion_v2.ports import get_port_spec
    from wm.collect.explore import Explorer, offset_pose
    from wm.data import store
    from wm.data.outcome import diagnosis
    from wm.data.recorder import _truth_rel
    from wm.env.expert import Expert
    from wm.env.robot import Robot
    from wm.sim.geometry import pose_from_state, port_axes, relative_state
    from blindins.analysis_common import parse_gid
    from blindins.cam_goal import local_dls_ik, robust_kinematic_move
    from blindins.core import BOX, U_CAP

    gid_meta = parse_gid(str(g["port"]), str(g["grasp"]))
    gid_worker = int(g["_gid"])
    if gid_meta != gid_worker:
        raise ValueError(f"LEAKAGE/METADATA MISMATCH inside worker: parsed gid={gid_meta} != _gid={gid_worker}")
    if gid_meta not in allowed_train_gids:
        raise ValueError(f"LEAKAGE VIOLATION inside worker: gid={gid_meta} ({g['grasp']}) not in train split!")

    seed_u32 = int(seed) & 0xFFFFFFFF
    rng = np.random.default_rng(seed_u32)

    act_mm = float(cfg_dict["act_mm"])
    act_scale_np = np.array([act_mm] * 3 + [0.05] * 3, dtype=np.float32)
    n_eps = int(cfg_dict["episodes_per_grasp"])
    steps = int(cfg_dict["steps"])
    eps_max = float(cfg_dict["eps_max_mm"])
    if eps_max <= 0.3:
        raise ValueError(f"eps_max_mm must be > 0.3, got {eps_max}")
    r_max_spiral = math.hypot(eps_max, eps_max) + 0.3
    ep_pad = max(2, len(str(max(0, n_eps - 1))))

    gdir = Path(out_dir) / g["port"] / g["grasp"]
    summary = {
        "grasp": g["grasp"],
        "port": g["port"],
        "gid": gid_meta,
        "pitch_deg": g["pitch_deg"],
        "grasp_pos_m": g["grasp_pos_m"],
        "episode_seed": g["episode_seed"],
        "axis": list(g["axis"]),
        "cfg": dict(cfg_dict),
        "trajectories": [],
        "bytes": 0,
    }

    # Explicit 12-entry schedule: 2:1 oversampling of starved x_z>=0 quadrants AND exact 50/50
    # (straight_push, spiral_sweep) balance inside ALL 4 quadrants.
    quad_mode_cycle = [
        (-1.0, -1.0, "straight_push"),  # x_y >= 0, x_z >= 0
        (-1.0, -1.0, "spiral_sweep"),
        (-1.0, -1.0, "straight_push"),
        (-1.0, -1.0, "spiral_sweep"),
        (+1.0, -1.0, "straight_push"),  # x_y < 0,  x_z >= 0
        (+1.0, -1.0, "spiral_sweep"),
        (+1.0, -1.0, "straight_push"),
        (+1.0, -1.0, "spiral_sweep"),
        (-1.0, +1.0, "straight_push"),  # x_y >= 0, x_z < 0
        (-1.0, +1.0, "spiral_sweep"),
        (+1.0, +1.0, "straight_push"),  # x_y < 0,  x_z < 0
        (+1.0, +1.0, "spiral_sweep"),
    ]

    try:
        gdir.mkdir(parents=True, exist_ok=True)
        _cleanup_grasp_dir(gdir)
        (gdir / "grasp.json").unlink(missing_ok=True)

        if _STATE["port"] != g["port"]:
            _close_worker_env()
            _STATE["robot"], _STATE["port"] = Robot(g["port"]), g["port"]
        robot = _STATE["robot"]
        expert = Expert(robot)
        robot.reset(int(g["episode_seed"]), float(g["pitch_deg"]), float(g["grasp_pos_m"]))
        if not (expert.to_safe_from_spawn() and expert.run("insert", lambda *a: None, seed_offset=0).get("completed")):
            summary["error"] = "reference insertion failed"
            return summary
        H_star = robot.hand_pose()
        axis = np.asarray(g["axis"], dtype=np.float64)
        R = port_axes(axis)
        L_mm = get_port_spec(g["port"]).pin_length_m * 1000.0
        scale = np.r_[np.full(3, 1000.0), np.full(3, L_mm)]
        ex = Explorer(robot, H_star, axis)
        if not ex.remember_standoff():
            summary["error"] = "standoff not reachable"
            return summary

        for ep in range(n_eps):
            sy_eps, sz_eps, mode = quad_mode_cycle[ep % len(quad_mode_cycle)]
            stage = "fail"
            eps = np.zeros(6, dtype=np.float64)
            for attempt in range(8):
                rot_mul = 0.25 if attempt < 4 else (0.12 if attempt < 6 else 0.0)
                eps = rng.uniform(-1.0, 1.0, 6) * np.r_[0.5, 1.0, 1.0, rot_mul, rot_mul, rot_mul] * eps_max
                eps[1] = sy_eps * rng.uniform(0.3, eps_max)
                eps[2] = sz_eps * rng.uniform(0.3, eps_max)
                gap = float(rng.uniform(0.002, 0.005))
                lat_m = (-eps[1:3] / 1000.0).tolist()
                rot_d = (-np.degrees(eps[3:] / L_mm)).tolist()
                stage = ex.place({
                    "gap_m": gap,
                    "lateral_m": lat_m,
                    "rotvec_deg": rot_d,
                })
                if stage == "ok":
                    break
                # Fine Cartesian interpolation fallback from remembered standoff for tight-joint grasps (e.g. pitch=-47 deg)
                ex._joint_move(ex.q_back)
                far_T = offset_pose(H_star, ex.F, -(ex.L + 0.015), lat_m, rot_d)
                near_T = offset_pose(H_star, ex.F, -(ex.L + gap), lat_m, rot_d)
                if robust_kinematic_move(
                    robot, far_T, max_lin=0.0015, settle_steps=40, tol_m=0.0015, tol_deg=0.8, fk_trim_iters=2, allow_rrt=False
                ) and robust_kinematic_move(
                    robot, near_T, max_lin=0.0012, settle_steps=50, tol_m=0.0010, tol_deg=0.6, fk_trim_iters=3, allow_rrt=False
                ):
                    stage = "ok"
                    break
            if stage != "ok":
                summary["trajectories"].append({"ep": ep, "mode": mode, "outcome": f"place:{stage}"})
                continue

            rec = _make_force_recorder(robot)
            rec.begin()
            x = relative_state(robot.hand_pose(), H_star, R) * scale
            cmd = x.copy()
            min_depth_mm = float(-x[0])
            spiral_dir = 1.0 if rng.random() < 0.5 else -1.0
            spiral_phi0 = float(rng.uniform(0.0, 2.0 * np.pi))
            t_face = 0

            for _t in range(steps):
                if mode == "straight_push":
                    a = np.zeros(6, dtype=np.float32)
                    a[0] = act_mm * rng.uniform(0.7, 1.0)
                    a[1:3] = rng.normal(0.0, 0.08, size=2).astype(np.float32) * act_mm
                    a = np.clip(a, -act_scale_np, act_scale_np)
                else:
                    a = np.zeros(6, dtype=np.float32)
                    if x[0] < -(L_mm + 0.5):
                        a[0] = act_mm
                    elif x[0] > -(L_mm - 0.8):
                        a[0] = act_mm
                        a[1:3] = np.clip(-0.2 * (cmd[1:3] - x[1:3]), -0.2 * act_mm, 0.2 * act_mm)
                    else:
                        r_t = min(r_max_spiral, 0.055 * t_face)
                        th = spiral_phi0 + spiral_dir * 0.25 * t_face
                        tgt_y = r_t * math.cos(th)
                        tgt_z = r_t * math.sin(th)
                        a[0] = np.clip((x[0] + 0.6) - cmd[0], -0.3 * act_mm, 0.35 * act_mm)
                        a[1] = np.clip((tgt_y - eps[1]) - cmd[1], -act_mm, act_mm)
                        a[2] = np.clip((tgt_z - eps[2]) - cmd[2], -act_mm, act_mm)
                        a[3:6] = np.clip((-eps[3:]) - cmd[3:6], -act_scale_np[3:], act_scale_np[3:])
                        t_face += 1
                    a = np.clip(a, -act_scale_np, act_scale_np)

                new_cmd = np.clip(cmd + a, -eps - BOX, -eps + BOX)
                lead = new_cmd - x
                nl = float(np.linalg.norm(lead))
                if nl > U_CAP:
                    lead *= U_CAP / nl
                cmd = x + lead
                sol = local_dls_ik(robot, pose_from_state(cmd / scale, H_star, R), robot.qpos())
                ik_ok = sol is not None
                if not ik_ok:
                    sol = np.array(robot.qpos(), dtype=np.float32, copy=True)
                    cmd = x.copy()
                robot._command(sol, 1)
                rec.on_step("other", np.asarray(sol, np.float32), {})
                x = relative_state(robot.hand_pose(), H_star, R) * scale
                min_depth_mm = min(min_depth_mm, float(-x[0]))

            d = diagnosis(_truth_rel(robot))
            depth_end = float(d["depth_left_m"]) * 1000.0
            lat_end = float(d["lateral_m"]) * 1000.0
            ang_end = float(d["angle_deg"])
            strict = (abs(depth_end) < 1.25) and (lat_end < 2.0) and (ang_end < 4.0)
            entered12 = (depth_end < 12.0) or (min_depth_mm < 12.0)

            arrays = rec.end()
            meta = {
                "grasp": g["grasp"],
                "port": g["port"],
                "condition": g.get("condition", "train"),
                "pitch_deg": g["pitch_deg"],
                "grasp_pos_m": g["grasp_pos_m"],
                "episode_seed": g["episode_seed"],
                "H_star": H_star.tolist(),
                "axis": list(g["axis"]),
                "kind": f"blind_sim_{mode}",
                "eps_mm": eps.round(4).tolist(),
                "final_depth_left_mm": depth_end,
                "final_lateral_mm": lat_end,
            }
            fname = f"t{ep:0{ep_pad}d}_explore.npz"
            target_npz = gdir / fname
            tmp_npz = gdir / f"t{ep:0{ep_pad}d}_explore.{os.getpid()}.tmp.npz"
            try:
                summary["bytes"] += store.save(tmp_npz, arrays, meta)
                os.replace(tmp_npz, target_npz)
            except Exception:
                tmp_npz.unlink(missing_ok=True)
                raise
            summary["trajectories"].append({
                "ep": ep,
                "file": fname,
                "mode": mode,
                "depth_left_mm": round(depth_end, 3),
                "min_depth_mm": round(min_depth_mm, 3),
                "lateral_mm": round(lat_end, 3),
                "angle_deg": round(ang_end, 3),
                "entered12": bool(entered12),
                "strict_success": bool(strict),
            })
    except Exception as exc:  # noqa: BLE001
        summary["error"] = f"{type(exc).__name__}: {exc}"
        summary["traceback"] = traceback.format_exc()
        _cleanup_grasp_dir(gdir)
        _close_worker_env()
        return summary

    ok_ts = [t for t in summary["trajectories"] if "depth_left_mm" in t]
    min_ok = max(1, (n_eps + 1) // 2)
    if len(ok_ts) < min_ok:
        summary["error"] = f"insufficient completed episodes: {len(ok_ts)}/{n_eps} (min_ok={min_ok})"
        _cleanup_grasp_dir(gdir)
        return summary

    _atomic_write_text(gdir / "grasp.json", json.dumps(summary))
    return summary


def _is_grasp_complete(gdir: Path, cfg_dict: dict) -> bool:
    gj = gdir / "grasp.json"
    if not gj.is_file():
        return False
    saved = json.loads(gj.read_text(encoding="utf-8"))
    if saved.get("cfg") != cfg_dict or "error" in saved:
        return False
    ok_ts = [t for t in saved.get("trajectories", []) if "depth_left_mm" in t]
    min_ok = max(1, (int(cfg_dict["episodes_per_grasp"]) + 1) // 2)
    if len(ok_ts) < min_ok:
        return False
    for t in ok_ts:
        fname = t.get("file", f"t{int(t['ep']):02d}_explore.npz")
        if not (gdir / fname).is_file():
            return False
    return True


def main() -> None:
    sys.path.insert(0, str(CODE_ROOT))
    from blindins.analysis_common import load_locked_split, parse_gid

    ap = argparse.ArgumentParser(description="Collect 4-quadrant blind search trajectories strictly on `train` (32 grasps)")
    ap.add_argument("--split", default="data/split.json")
    ap.add_argument("--grasps-dir", default="data/wm_v1_src")
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes-per-grasp", type=int, default=12)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--act-mm", type=float, default=0.5)
    ap.add_argument("--eps-max-mm", type=float, default=2.2)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=70_000_000)
    args = ap.parse_args()

    if args.steps < 1 or args.episodes_per_grasp < 1 or args.workers < 1:
        raise ValueError("steps, episodes-per-grasp, and workers must be >= 1")
    if args.act_mm <= 0.0 or args.eps_max_mm <= 0.3:
        raise ValueError("act_mm must be > 0 and eps_max_mm > 0.3")

    split_p = Path(args.split) if Path(args.split).is_absolute() else (ROOT / args.split)
    split_gids = load_locked_split(split_p)
    train_ids = frozenset(split_gids["train"])
    forbidden_ids = split_gids["dev"] | split_gids["test"]

    grasps_dir = Path(args.grasps_dir) if Path(args.grasps_dir).is_absolute() else (ROOT / args.grasps_dir)
    out_dir_p = Path(args.out) if Path(args.out).is_absolute() else (ROOT / args.out)
    if out_dir_p.resolve() == grasps_dir.resolve():
        raise ValueError(f"Refusing to write into grasps source directory: {out_dir_p}")
    if out_dir_p.exists():
        for existing_dir in sorted(out_dir_p.glob("*/*")):
            if existing_dir.is_dir():
                egid = parse_gid(existing_dir.parent.name, existing_dir.name)
                if egid not in train_ids:
                    raise ValueError(
                        f"LEAKAGE VIOLATION: output directory {out_dir_p} already contains non-train grasp {existing_dir.name} (gid={egid})"
                    )

    gs = []
    seen_gids: set[int] = set()
    for f in sorted(glob.glob(str(grasps_dir / "*/*/grasp.json"))):
        g = json.loads(Path(f).read_text(encoding="utf-8"))
        gid = parse_gid(str(g["port"]), str(g["grasp"]))
        if g.get("reference_ok") and (gid in train_ids):
            if gid in forbidden_ids:
                raise ValueError(f"LEAKAGE VIOLATION: held-out gid={gid} matched train_ids!")
            if gid in seen_gids:
                raise ValueError(f"Duplicate train grasp gid={gid} in {grasps_dir}")
            if "axis" not in g:
                raise KeyError(f"Missing 'axis' in {f}")
            g["_gid"] = gid
            seen_gids.add(gid)
            gs.append(g)
    gs.sort(key=lambda g: (g["port"], g["grasp"]))
    if len(gs) != 32 or seen_gids != set(train_ids):
        raise RuntimeError(
            f"Expected exact 32 train grasps in {grasps_dir}, found {len(gs)} (missing={sorted(set(train_ids) - seen_gids)})"
        )

    cfg_dict = {
        "episodes_per_grasp": args.episodes_per_grasp,
        "steps": args.steps,
        "act_mm": args.act_mm,
        "eps_max_mm": args.eps_max_mm,
    }
    gs = [g for g in gs if not _is_grasp_complete(out_dir_p / g["port"] / g["grasp"], cfg_dict)]
    seed_base = int(args.seed) & 0xFFFFFFFF
    jobs = [(g, str(out_dir_p), cfg_dict, (seed_base + 41 * int(g["_gid"])) & 0xFFFFFFFF, train_ids) for g in gs]
    print(f"Collecting {len(jobs)} train grasps x {args.episodes_per_grasp} eps x {args.steps} steps", flush=True)
    if not jobs:
        print("All 32 train grasps already collected with matching config; nothing to do.", flush=True)
        return

    t0 = time.time()
    all_trajs = []
    grasp_errors = []
    with mp.get_context("spawn").Pool(min(args.workers, len(jobs))) as pool:
        for done, s in enumerate(pool.imap_unordered(run_grasp, jobs), 1):
            ok_ts = [t for t in s.get("trajectories", []) if "depth_left_mm" in t]
            if "error" in s or not ok_ts:
                grasp_errors.append({"grasp": s.get("grasp"), "error": s.get("error", "zero completed episodes")})
            else:
                all_trajs.extend(ok_ts)
            ent = sum(1 for t in ok_ts if t["entered12"])
            suc = sum(1 for t in ok_ts if t["strict_success"])
            print(
                f"[{done:2d}/{len(jobs)}] {s.get('grasp')} ok={len(ok_ts)} ent12={ent} strict={suc} "
                f"{s.get('error', '')} ({time.time() - t0:.0f}s)",
                flush=True,
            )

    n_ok = len(all_trajs)
    summary = {
        "episodes_ok": n_ok,
        "grasp_errors": len(grasp_errors),
        "entry12_rate": round(float(np.mean([t["entered12"] for t in all_trajs])), 4) if n_ok else 0.0,
        "strict_rate": round(float(np.mean([t["strict_success"] for t in all_trajs])), 4) if n_ok else 0.0,
        "by_mode": {},
        "elapsed_s": round(time.time() - t0, 1),
    }
    for m in sorted({t["mode"] for t in all_trajs}):
        sub = [t for t in all_trajs if t["mode"] == m]
        summary["by_mode"][m] = {
            "n": len(sub),
            "entry12_rate": round(float(np.mean([t["entered12"] for t in sub])), 4),
            "strict_rate": round(float(np.mean([t["strict_success"] for t in sub])), 4),
        }
    print("COLLECT SUMMARY:", json.dumps(summary), flush=True)
    if n_ok == 0 or grasp_errors:
        raise RuntimeError(f"Collection failed/incomplete (episodes_ok={n_ok}, errors={grasp_errors[:5]})")


if __name__ == "__main__":
    main()
