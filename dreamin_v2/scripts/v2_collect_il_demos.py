"""Collect 100% native DreamIn v2 blind-search demonstrations for BC & Diffusion Policy (DM) baselines.

Strict scientific & zero-leakage guarantees:
  1. Uses ONLY the 32 `train` aperture-placement entries (`load_locked_split` + per-worker `allowed_train_gids`).
     ZERO `dev` / `test` / `unseen` access, ZERO v1 data rows.
  2. Realizable blind teachers: rolls out trained blind GRU policies (e.g. balanced 50/50 mix of `cat_ar_mp03_s0`
     and `cont_mse_s0`) under the exact v2 physics (`fixed grasp -35 deg +- 2 deg, -20 +- 1 mm`, `ROT_LEVER_MM = 17`,
     `DiskErrorSampler` 0-5 mm, `U_CAP ~ U[1.25, 2.0]`, `V2_STEPS = 240`, `setup_standoff_v2` + `place_with_offset_v2`).
  3. Exact strictly-causal recording: records `(f18[t], u_tgt[t])` BEFORE stepping at every `t = 0..V2_STEPS-1`,
     bit-identical to deployment `v2_eval_cadfree.py` (`x_g = x + eps`, `cmd_g = cmd + eps`, zero `H*` leakage).
  4. Keeps ONLY strictly successful trajectories (`|depth| < 1.25 mm`, `lat < 2.0 mm`, `ang < 4.0 deg`).
  5. Writes `data_v2/v2_il_demos.npz` (`protocol="dreamin_v2_cadfree"`, `zero_v1_rows=True`) +
     `data_v2/v2_il_demos_meta.json` (`complete=True`) atomically.
"""
from __future__ import annotations

import argparse
import atexit
import json
import math
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

for _thr_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thr_var] = "1"

import numpy as np
import torch

torch.set_num_threads(1)

CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = (
    CODE_ROOT.parent
    if (CODE_ROOT.name == "code" and not (CODE_ROOT / "data/split.json").exists() and (CODE_ROOT.parent / "data/split.json").exists())
    else CODE_ROOT
)
sys.path.insert(0, str(CODE_ROOT))

from blindins.analysis_common import PORT_TO_ID, load_locked_split, parse_gid  # noqa: E402
from blindins.core import (  # noqa: E402
    ACT_SCALE,
    BOX,
    HIST,
    ROT_LEVER_MM,
    V2_STEPS,
    clone_state_dict,
)
from blindins.gru_policy import BlindGRUPolicy  # noqa: E402
from blindins.v2_sim import (  # noqa: E402
    DiskErrorSampler,
    is_place_ok,
    place_with_offset_v2,
    sample_fixed_grasp,
    setup_standoff_v2,
)

U_CAP_MIN = 1.25
U_CAP_MAX = 2.00

_WORKER_STATE: dict = {"ready": False, "robot": None, "port": None, "teachers": None}


def _resolve(p_str: str) -> Path:
    p = Path(p_str)
    return p if p.is_absolute() else (ROOT / p)


def _close_worker_env() -> None:
    try:
        if _WORKER_STATE["robot"] is not None:
            _WORKER_STATE["robot"].env.close()
    except Exception:  # noqa: BLE001
        pass
    _WORKER_STATE["robot"], _WORKER_STATE["port"] = None, None


def _init_worker(teacher_specs: list[tuple[int, dict]]) -> None:
    torch.set_num_threads(1)
    sys.path.insert(0, str(CODE_ROOT))
    sys.path.insert(0, str(ROOT / "third_party/ManiSkill/world_model/src"))
    from blindins import norender
    from blindins.wm_glue import state_only_robot

    norender.apply()
    state_only_robot()
    atexit.register(_close_worker_env)
    teachers = []
    for hdim, sd in teacher_specs:
        pi = BlindGRUPolicy(hidden_dim=int(hdim))
        pi.load_state_dict(sd, strict=True)
        pi.eval()
        if not np.allclose(pi.act_scale.detach().cpu().numpy(), ACT_SCALE, atol=1e-6):
            raise ValueError("Teacher act_scale != v2 ACT_SCALE")
        teachers.append(pi)
    _WORKER_STATE["teachers"] = teachers
    _WORKER_STATE["ready"] = True


def _load_train_entries(split_path: Path, grasps_dir: Path) -> list[dict]:
    split_gids = load_locked_split(split_path)
    raw = json.loads(split_path.read_text(encoding="utf-8"))
    out: list[dict] = []
    seen: set[int] = set()
    for item in raw["splits"]["train"]:
        port = str(item["port"])
        grasp = str(item["grasp"])
        gid = parse_gid(port, grasp)
        if gid not in split_gids["train"]:
            raise ValueError(f"LEAKAGE VIOLATION: gid={gid} ({grasp}) not in train split")
        gp = grasps_dir / port / grasp / "grasp.json"
        gmeta = json.loads(gp.read_text(encoding="utf-8"))
        axis = np.asarray(gmeta.get("axis"), dtype=np.float64)
        axis = axis / float(np.linalg.norm(axis))
        out.append({
            "port": port,
            "port_id": PORT_TO_ID[port],
            "grasp": grasp,
            "gid": gid,
            "episode_seed": int(item["episode_seed"]),
            "axis": axis.tolist(),
        })
        seen.add(gid)
    if seen != split_gids["train"]:
        raise ValueError(f"Train split mismatch: expected {len(split_gids['train'])}, got {len(seen)}")
    return out


def _collect_job(job: tuple) -> dict:
    entry, grasp_v2, ep_specs, steps, allowed_train_gids = job
    from mani_skill.envs.tasks.tabletop.wminsertion_v2.ports import get_port_spec
    from blindins.cam_goal import local_dls_ik
    from wm.data.outcome import diagnosis
    from wm.data.recorder import _truth_rel
    from wm.env.robot import Robot
    from wm.sim.geometry import pose_from_state, port_axes, relative_state

    gid = int(entry["gid"])
    if gid not in allowed_train_gids:
        raise ValueError(f"LEAKAGE VIOLATION: gid={gid} not in allowed train split")

    teachers = _WORKER_STATE["teachers"]
    scale = np.r_[np.full(3, 1000.0), np.full(3, float(ROT_LEVER_MM))]
    box = BOX.astype(np.float64)
    act_scale_f64 = ACT_SCALE.astype(np.float64)

    res = {
        "gid": gid,
        "port": entry["port"],
        "attempted": 0,
        "place_fails": 0,
        "strict_ok": 0,
        "total_ik_fails": 0,
        "f18": [],
        "u_tgt": [],
        "port_id": [],
        "gids": [],
        "teacher_id": [],
        "eps_lat_mm": [],
        "quad_id": [],
        "error": None,
    }
    try:
        if _WORKER_STATE["port"] != entry["port"]:
            _close_worker_env()
            _WORKER_STATE["robot"], _WORKER_STATE["port"] = Robot(entry["port"]), entry["port"]
        robot = _WORKER_STATE["robot"]
        robot.reset(int(entry["episode_seed"]), float(grasp_v2[0]), float(grasp_v2[1]))
        axis = np.asarray(entry["axis"], dtype=np.float64)
        H_star, ex, st_reason = setup_standoff_v2(robot, axis)
        if H_star is None or ex is None:
            res["error"] = f"standoff failed: {st_reason}"
            return res
        R = port_axes(axis)
        L_mm = float(get_port_spec(entry["port"]).pin_length_m) * 1000.0
        st_standoff = clone_state_dict(robot.env.unwrapped.get_state_dict())

        for ep in ep_specs:
            res["attempted"] += 1
            eps = np.asarray(ep["eps"], dtype=np.float64)
            u_cap = float(ep["u_cap"])
            tid = int(ep["teacher_id"])
            qid = int(ep["quad_id"])
            pi = teachers[tid]

            robot.env.unwrapped.set_state_dict(clone_state_dict(st_standoff))
            robot.base.agent.controller.reset()
            stage, _gap = place_with_offset_v2(robot, ex, H_star, eps, L_mm, st_standoff=st_standoff)
            if not is_place_ok(stage):
                res["place_fails"] += 1
                continue

            x = relative_state(robot.hand_pose(), H_star, R) * scale
            cmd = x.copy()
            hx = [x.copy()] * (HIST + 1)
            hc = [cmd.copy()] * (HIST + 1)
            pi.reset(1)

            f18_ep = np.empty((int(steps), 18), dtype=np.float32)
            u_ep = np.empty((int(steps), 6), dtype=np.float32)
            ik_f = 0

            for t in range(int(steps)):
                # Strictly causal current blind frame & HIST window (bit-identical to v2_eval_cadfree.py)
                frames = [
                    np.concatenate([
                        hx[-HIST + k] + eps,
                        hc[-HIST + k] - hx[-HIST + k],
                        hc[-HIST + k] - hc[-HIST + k - 1],
                    ])
                    for k in range(HIST)
                ]
                f18_ep[t] = frames[-1].astype(np.float32)
                obs_t = torch.from_numpy(np.concatenate(frames).astype(np.float32)[None, :])
                with torch.no_grad():
                    a_t, _ = pi.act(obs_t, noise=False)
                a = a_t.detach().cpu().numpy()[0].astype(np.float64)
                u_ep[t] = np.clip(a / act_scale_f64, -1.0, 1.0).astype(np.float32)

                new_cmd = np.clip(cmd + a, -eps - box, -eps + box)
                lead = new_cmd - x
                nl = float(np.linalg.norm(lead))
                if nl > u_cap:
                    lead *= u_cap / nl
                cand = x + lead
                sol = local_dls_ik(robot, pose_from_state(cand / scale, H_star, R), robot.qpos())
                if sol is None:
                    ik_f += 1
                    sol = np.array(robot.qpos(), dtype=np.float32, copy=True)
                    cmd_exec = x.copy()
                else:
                    cmd_exec = cand
                robot._command(sol, 1)
                x = relative_state(robot.hand_pose(), H_star, R) * scale
                cmd = cmd_exec
                hx.append(x.copy())
                hc.append(cmd_exec.copy())

            res["total_ik_fails"] += ik_f
            d = diagnosis(_truth_rel(robot))
            dep = float(d["depth_left_m"]) * 1000.0
            lat = float(d["lateral_m"]) * 1000.0
            ang = float(d["angle_deg"])
            if abs(dep) < 1.25 and lat < 2.0 and ang < 4.0:
                res["strict_ok"] += 1
                res["f18"].append(f18_ep)
                res["u_tgt"].append(u_ep)
                res["port_id"].append(int(entry["port_id"]))
                res["gids"].append(gid)
                res["teacher_id"].append(tid)
                res["eps_lat_mm"].append(float(math.hypot(eps[1], eps[2])))
                res["quad_id"].append(qid)
    except Exception as exc:  # noqa: BLE001
        res["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        _close_worker_env()
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Collect native v2 blind-search demos for BC & DM")
    ap.add_argument("--teacher", action="append", required=True, help="Trained v2 BlindGRUPolicy ckpt .pt (repeatable)")
    ap.add_argument("--split", default="data/split.json")
    ap.add_argument("--grasps-dir", default="data/wm_v1_src")
    ap.add_argument("--eps-per-entry", type=int, default=75, help="Attempted episodes per train entry (32*75=2400 -> ~576K steps)")
    ap.add_argument("--jitter-blocks", type=int, default=5, help="Fixed-grasp jitter blocks per train entry")
    ap.add_argument("--steps", type=int, default=V2_STEPS)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--out", default="data_v2/v2_il_demos.npz")
    args = ap.parse_args()

    if args.eps_per_entry < 1 or args.jitter_blocks < 1 or args.steps < 16 or args.workers < 1:
        raise ValueError("Invalid collection arguments")

    teacher_specs: list[tuple[int, dict]] = []
    teacher_paths: list[str] = []
    for t_str in args.teacher:
        tp = _resolve(t_str)
        ck = torch.load(tp, map_location="cpu", weights_only=True)
        if ck.get("protocol") != "dreamin_v2_cadfree":
            raise ValueError(f"V1 GUARD: teacher {tp} is not a v2 checkpoint")
        if str(ck.get("policy_type", "")).lower() != "gru":
            raise ValueError(f"Expected BlindGRUPolicy teacher, got {ck.get('policy_type')!r}")
        sd = ck["policy"]
        hdim = int(ck.get("gru_hidden", sd["gru.weight_hh"].shape[1]))
        teacher_specs.append((hdim, sd))
        teacher_paths.append(str(tp))

    split_path = _resolve(args.split)
    entries = _load_train_entries(split_path, _resolve(args.grasps_dir))
    allowed_train_gids = frozenset(e["gid"] for e in entries)

    rng = np.random.default_rng(int(args.seed))
    eps_s = DiskErrorSampler()
    n_t = len(teacher_specs)
    n_blk = min(int(args.jitter_blocks), int(args.eps_per_entry))

    jobs = []
    ep_counter = 0
    for entry in entries:
        base_n = int(args.eps_per_entry) // n_blk
        rem_n = int(args.eps_per_entry) % n_blk
        for b in range(n_blk):
            cnt = base_n + (1 if b < rem_n else 0)
            if cnt <= 0:
                continue
            grasp_v2 = sample_fixed_grasp(rng)
            ep_specs = []
            for _ in range(cnt):
                qid = ep_counter % 4
                tid = (ep_counter // 4) % n_t
                eps = eps_s.sample_np(int(entry["port_id"]), rng, quad_id=qid)
                ep_specs.append({
                    "eps": eps.tolist(),
                    "u_cap": float(rng.uniform(U_CAP_MIN, U_CAP_MAX)),
                    "teacher_id": tid,
                    "quad_id": qid,
                })
                ep_counter += 1
            jobs.append((entry, grasp_v2, ep_specs, int(args.steps), allowed_train_gids))

    t0 = time.time()
    all_f18, all_u = [], []
    all_pid, all_gid, all_tid, all_lat, all_q = [], [], [], [], []
    tot_att = tot_pf = tot_ok = tot_ik = 0
    errors = []

    with mp.get_context("spawn").Pool(
        min(int(args.workers), len(jobs)), initializer=_init_worker, initargs=(teacher_specs,)
    ) as pool:
        for r in pool.imap(_collect_job, jobs):
            if r["error"] is not None:
                errors.append({"gid": r["gid"], "port": r["port"], "error": r["error"]})
                continue
            tot_att += r["attempted"]
            tot_pf += r["place_fails"]
            tot_ok += r["strict_ok"]
            tot_ik += r["total_ik_fails"]
            all_f18.extend(r["f18"])
            all_u.extend(r["u_tgt"])
            all_pid.extend(r["port_id"])
            all_gid.extend(r["gids"])
            all_tid.extend(r["teacher_id"])
            all_lat.extend(r["eps_lat_mm"])
            all_q.extend(r["quad_id"])

    if errors:
        raise RuntimeError(f"Collection had {len(errors)} worker errors: {errors[:2]}")
    if tot_ok < 100:
        raise RuntimeError(f"Too few successful demos collected: {tot_ok}/{tot_att}")

    f18_arr = np.stack(all_f18, axis=0).astype(np.float32)
    u_arr = np.stack(all_u, axis=0).astype(np.float32)
    pid_arr = np.asarray(all_pid, dtype=np.int32)
    gid_arr = np.asarray(all_gid, dtype=np.int32)
    tid_arr = np.asarray(all_tid, dtype=np.int32)
    lat_arr = np.asarray(all_lat, dtype=np.float32)
    q_arr = np.asarray(all_q, dtype=np.int32)

    out_p = _resolve(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_p.with_name(f"{out_p.stem}.{os.getpid()}.tmp.npz")
    try:
        np.savez(
            tmp_npz,
            f18=f18_arr,
            u_tgt=u_arr,
            port_id=pid_arr,
            gid=gid_arr,
            teacher_id=tid_arr,
            eps_lat_mm=lat_arr,
            quad_id=q_arr,
            protocol=np.array("dreamin_v2_cadfree"),
            zero_v1_rows=np.array(True),
            rot_lever_mm=np.array(float(ROT_LEVER_MM), dtype=np.float32),
            act_scale=ACT_SCALE.astype(np.float32),
        )
        os.replace(tmp_npz, out_p)
    except BaseException:
        tmp_npz.unlink(missing_ok=True)
        raise

    id_to_port = {v: k for k, v in PORT_TO_ID.items()}
    meta = {
        "protocol": "dreamin_v2_cadfree",
        "complete": True,
        "zero_v1_rows": True,
        "teachers": teacher_paths,
        "seed": int(args.seed),
        "steps_per_ep": int(args.steps),
        "attempted_episodes": int(tot_att),
        "executed_episodes": int(tot_att - tot_pf),
        "total_real_steps_executed": int((tot_att - tot_pf) * int(args.steps)),
        "place_fails": int(tot_pf),
        "strict_demos_kept": int(tot_ok),
        "total_demo_transitions": int(tot_ok * int(args.steps)),
        "strict_yield_rate": round(tot_ok / max(1, tot_att), 4),
        "total_ik_fails": int(tot_ik),
        "by_port": {id_to_port[p]: int(np.sum(pid_arr == p)) for p in sorted(id_to_port)},
        "by_teacher": {str(t): int(np.sum(tid_arr == t)) for t in range(n_t)},
        "by_quad": {str(q): int(np.sum(q_arr == q)) for q in range(4)},
        "by_lat_bin": {
            "<1mm": int(np.sum(lat_arr < 1.0)),
            "1-2mm": int(np.sum((lat_arr >= 1.0) & (lat_arr < 2.0))),
            "2-3mm": int(np.sum((lat_arr >= 2.0) & (lat_arr < 3.0))),
            "3-4mm": int(np.sum((lat_arr >= 3.0) & (lat_arr < 4.0))),
            "4-5mm": int(np.sum(lat_arr >= 4.0)),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    meta_p = out_p.with_name(out_p.stem + "_meta.json")
    tmp_m = meta_p.with_name(f"{meta_p.stem}.{os.getpid()}.tmp.json")
    try:
        tmp_m.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        os.replace(tmp_m, meta_p)
    except BaseException:
        tmp_m.unlink(missing_ok=True)
        raise
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
