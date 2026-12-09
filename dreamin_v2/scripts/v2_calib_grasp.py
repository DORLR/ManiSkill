"""DreamIn v2: one-time calibration of the nominal plug-in-hand transform `T_hp` for the fixed repeatable grasp.

Deployment story: the robot always grasps the plug the same way (pitch -35 deg, grasp position -20 mm, small
repeatability jitter). `T_hp` (charger/plug frame expressed in the hand frame) is calibrated ONCE on the four
`train` ports and is then used as a constant for every episode of every suite (no per-episode measurement,
no sim ground truth at runtime).

Calibration set: the 32 `train` grasps' episode seeds, nominal grasp (no jitter).
Read-only diagnostics (never used to set any parameter):
  * jitter sensitivity on `train` (grasp corners +-2 deg / +-1 mm),
  * shape independence on a few unseen shapes (deviation of their `T_hp` from the train nominal).

Output: `results_v2_cadfree/T_hp_nominal.json` with `T_hp` (4x4) and the spread statistics.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))

from blindins.analysis_common import load_locked_split, parse_gid  # noqa: E402
from blindins.core import (  # noqa: E402
    FIXED_GRASP_PITCH_DEG,
    FIXED_GRASP_POS_M,
    GRASP_PITCH_JITTER_DEG,
    GRASP_POS_JITTER_M,
)

_W: dict = {"ready": False}


def _setup() -> None:
    if _W.get("ready"):
        return
    sys.path.insert(0, str(CODE_ROOT / "third_party/ManiSkill/world_model/src"))
    from blindins import norender

    norender.apply()
    from blindins.wm_glue import state_only_robot

    state_only_robot()
    # Register unseen shapes in every worker (pool workers are reused across port jobs)
    from blindins.unseen_shapes import register_unseen_4pin_shapes

    register_unseen_4pin_shapes()
    _W["ready"] = True


def _pose_T(pose) -> np.ndarray:
    from wm.sim.geometry import pose_to_T

    p = pose.p.detach().cpu().numpy() if hasattr(pose.p, "detach") else np.asarray(pose.p)
    q = pose.q.detach().cpu().numpy() if hasattr(pose.q, "detach") else np.asarray(pose.q)
    return pose_to_T(np.asarray(p, np.float64).reshape(-1, 3)[0], np.asarray(q, np.float64).reshape(-1, 4)[0])


def _job(job: tuple) -> list[dict]:
    """job = (port, [(tag, seed, pitch_deg, grasp_pos_m), ...]) -> list of records with `T_hp`."""
    port, items = job
    _setup()
    from wm.env.robot import Robot

    robot = Robot(port)
    out = []
    try:
        for tag, seed, pitch, pos in items:
            robot.reset(int(seed), float(pitch), float(pos))
            T_hp = np.linalg.inv(robot.hand_pose()) @ _pose_T(robot.base.charger.pose)
            out.append({"port": port, "tag": tag, "seed": int(seed), "pitch": float(pitch), "pos": float(pos), "T_hp": T_hp.tolist()})
    finally:
        try:
            robot.env.close()
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] env.close failed for {port}: {exc}", file=sys.stderr, flush=True)
    return out


def _mean_T(Ts: list[np.ndarray]) -> np.ndarray:
    """Chordal L2 mean of rigid transforms (mean translation, SVD-projected mean rotation)."""
    Rm = np.mean([T[:3, :3] for T in Ts], axis=0)
    U, _s, Vt = np.linalg.svd(Rm)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.mean([T_[:3, 3] for T_ in Ts], axis=0)
    return T


def _dev(T: np.ndarray, T_ref: np.ndarray) -> tuple[float, float, list[float]]:
    """(translation deviation mm, rotation deviation deg, translation delta in T_ref frame mm)."""
    D = np.linalg.inv(T_ref) @ T
    ang = math.degrees(math.acos(float(np.clip((np.trace(D[:3, :3]) - 1.0) / 2.0, -1.0, 1.0))))
    return float(np.linalg.norm(D[:3, 3]) * 1000.0), ang, (D[:3, 3] * 1000.0).round(3).tolist()


def _stats(v: list[float]) -> dict:
    a = np.asarray(v, dtype=np.float64)
    return {"n": int(a.size), "mean": round(float(a.mean()), 3), "p90": round(float(np.percentile(a, 90)), 3), "max": round(float(a.max()), 3)}


def main() -> None:
    ap = argparse.ArgumentParser(description="v2: calibrate nominal T_hp on train ports (fixed repeatable grasp)")
    ap.add_argument("--split", default="data/split.json")
    ap.add_argument("--out", default="results_v2_cadfree/T_hp_nominal.json")
    ap.add_argument("--n-unseen-diag", type=int, default=8, help="unseen shapes for read-only shape-independence check")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    split_path = Path(args.split) if Path(args.split).is_absolute() else CODE_ROOT / args.split
    out_path = Path(args.out) if Path(args.out).is_absolute() else CODE_ROOT / args.out
    split_gids = load_locked_split(split_path)
    raw = json.loads(split_path.read_text(encoding="utf-8"))

    p0, g0 = FIXED_GRASP_PITCH_DEG, FIXED_GRASP_POS_M
    corners = [(p0 + sp * GRASP_PITCH_JITTER_DEG, g0 + sg * GRASP_POS_JITTER_M) for sp in (-1, 1) for sg in (-1, 1)]
    by_port: dict[str, list] = {}
    for g in raw["splits"]["train"]:
        gid = parse_gid(str(g["port"]), str(g["grasp"]))
        if gid not in split_gids["train"]:
            raise ValueError(f"LEAKAGE GUARD: {g['grasp']} not in train")
        items = by_port.setdefault(str(g["port"]), [])
        items.append(("nominal", int(g["episode_seed"]), p0, g0))
        for ci, (pc, gc) in enumerate(corners):
            items.append((f"corner{ci}", int(g["episode_seed"]), pc, gc))

    jobs = [(p, it) for p, it in sorted(by_port.items())]
    if args.n_unseen_diag > 0:
        # Fixed shape list (first G and F shapes in ID order) -> diagnostic only, never feeds back into T_hp.
        sys.path.insert(0, str(CODE_ROOT / "third_party/ManiSkill/world_model/src"))
        from blindins import norender

        norender.apply()
        from blindins.unseen_shapes import list_valid_unseen_shapes

        valid = list_valid_unseen_shapes(include_4pin=True)
        g_sh = [s for s in valid if s.startswith("G")][: args.n_unseen_diag // 2]
        f_sh = [s for s in valid if s.startswith("F")][: args.n_unseen_diag - len(g_sh)]
        for k, sh in enumerate(g_sh + f_sh):
            jobs.append((sh, [("unseen_nominal", 7_000_000 + 101 * k, p0, g0)]))

    t0 = time.time()
    recs: list[dict] = []
    with mp.get_context("spawn").Pool(min(int(args.workers), len(jobs))) as pool:
        for r in pool.imap_unordered(_job, jobs):
            recs.extend(r)

    nominal = [np.asarray(r["T_hp"]) for r in recs if r["tag"] == "nominal"]
    if len(nominal) != len(raw["splits"]["train"]):
        raise RuntimeError(f"Expected {len(raw['splits']['train'])} nominal calibration resets, got {len(nominal)}")
    T_nom = _mean_T(nominal)

    def _devs(sel) -> dict:
        tr, an = [], []
        for r in recs:
            if sel(r):
                d_t, d_a, _ = _dev(np.asarray(r["T_hp"]), T_nom)
                tr.append(d_t)
                an.append(d_a)
        return {"trans_mm": _stats(tr), "rot_deg": _stats(an)} if tr else {}

    per_port = {p: _devs(lambda r, p=p: r["tag"] == "nominal" and r["port"] == p) for p in sorted(by_port)}
    payload = {
        "protocol": "dreamin_v2_cadfree_fixed_grasp",
        "grasp_nominal": {"pitch_deg": p0, "grasp_pos_m": g0},
        "grasp_jitter": {"pitch_deg": GRASP_PITCH_JITTER_DEG, "grasp_pos_m": GRASP_POS_JITTER_M},
        "calibration_set": "train split, nominal grasp, episode seeds",
        "T_hp": T_nom.tolist(),
        "nominal_spread_all_train": _devs(lambda r: r["tag"] == "nominal"),
        "nominal_spread_per_port": per_port,
        "diag_jitter_corners_train": _devs(lambda r: r["tag"].startswith("corner")),
        "diag_unseen_shapes": [
            {"port": r["port"], **dict(zip(("trans_mm", "rot_deg", "delta_mm"), _dev(np.asarray(r["T_hp"]), T_nom)))}
            for r in recs
            if r["tag"] == "unseen_nominal"
        ],
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f"{out_path.stem}.{os.getpid()}.tmp{out_path.suffix}")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, out_path)
    print(json.dumps({k: v for k, v in payload.items() if k != "T_hp"}, indent=1), flush=True)
    print(f"[DONE] T_hp nominal -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
