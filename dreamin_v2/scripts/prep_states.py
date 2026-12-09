"""Precompute per-step state/command/move/contact features for a trajectory directory.

Saves one flat `.npz` (`x, xc, u, dx, r, v, f_t1, phase, traj, port, grasp, t, depth_left_mm,
lateral_mm, angle_deg, pin_mm, q7, files`) atomically with full length/completeness validation.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = (
    CODE_ROOT.parent
    if (CODE_ROOT.name == "code" and not (CODE_ROOT / "data/split.json").exists() and (CODE_ROOT.parent / "data/split.json").exists())
    else CODE_ROOT
)
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(ROOT / "third_party/ManiSkill/world_model/src"))

FORCE_CONTACT_N = 0.1
JAM_STILL_MM = 0.02
JAM_PUSH_MM = 0.5
JAM_MIN_STEPS = 5


def _runs(cond: np.ndarray, min_len: int) -> np.ndarray:
    out = np.zeros_like(cond, dtype=bool)
    i, n = 0, len(cond)
    while i < n:
        if not cond[i]:
            i += 1
            continue
        j = i
        while j < n and cond[j]:
            j += 1
        if j - i >= min_len:
            out[i:j] = True
        i = j
    return out


def main() -> None:
    from blindins import norender

    norender.apply()
    from blindins.wm_glue import state_only_robot

    state_only_robot()
    from blindins.analysis_common import ENTERED_MM, PORT_TO_ID, parse_gid
    from mani_skill.envs.tasks.tabletop.wminsertion_v2.ports import get_port_spec
    from wm.data import store
    from wm.data.kinematics import build_fk
    from wm.data.outcome import diagnosis, inserted
    from wm.sim.geometry import port_axes, relative_state

    ap = argparse.ArgumentParser(description="Build flat state .npz from collected explore trajectories")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    data_dir = Path(args.data) if Path(args.data).is_absolute() else (ROOT / args.data)
    out_path = Path(args.out) if Path(args.out).is_absolute() else (ROOT / args.out)
    if out_path.suffix != ".npz":
        raise ValueError(f"--out must end with .npz, got {out_path}")

    files = sorted(glob.glob(str(data_dir / "*/*/t*_explore.npz")))
    if not files:
        raise FileNotFoundError(f"No trajectory files matching */*/t*_explore.npz under {data_dir}")

    # Verify every grasp directory has a committed grasp.json (prevents ingesting partial crash debris)
    for gdir in sorted({Path(f).parent for f in files}):
        if not (gdir / "grasp.json").is_file():
            raise RuntimeError(f"Incomplete grasp directory (missing grasp.json): {gdir}")

    fk, robot = build_fk("A")
    cols = {
        k: []
        for k in (
            "x",
            "xc",
            "u",
            "dx",
            "r",
            "v",
            "f_t1",
            "phase",
            "traj",
            "port",
            "grasp",
            "t",
            "depth_left_mm",
            "lateral_mm",
            "angle_deg",
            "pin_mm",
            "q7",
        )
    }
    norm_files: list[str] = []
    try:
        for k, f in enumerate(files):
            arrays, meta = store.load(f, decode_rgb=False)
            q, H, a = arrays["qpos"], arrays["hand"].astype(np.float64), arrays["action"]
            T = len(a)
            if T < 1:
                raise ValueError(f"Empty trajectory (T=0): {f}")
            if len(H) < T + 1 or len(q) < T:
                raise ValueError(f"Truncated trajectory arrays in {f}: T={T}, len(H)={len(H)}, len(q)={len(q)}")
            if len(arrays["eval_force_world"]) != T + 1 or len(arrays["eval_rel"]) != T + 1:
                raise ValueError(
                    f"Mismatched eval array lengths in {f}: T={T}, "
                    f"force={len(arrays['eval_force_world'])}, rel={len(arrays['eval_rel'])}"
                )

            Hc = fk.commanded(a, q)
            Hs = np.asarray(meta["H_star"], np.float64)
            R = port_axes(np.asarray(meta["axis"], np.float64))
            port = str(meta["port"])
            grasp = str(meta["grasp"])
            gid = parse_gid(port, grasp)
            port_id = PORT_TO_ID[port]
            L_mm = get_port_spec(port).pin_length_m * 1000.0
            scale = np.r_[np.full(3, 1000.0), np.full(3, L_mm)]

            def rel(A, B):
                return relative_state(A, B, R) * scale

            x = np.stack([rel(H[t], Hs) for t in range(T)])
            xc = np.stack([rel(Hc[t], Hs) for t in range(T)])
            u = np.stack([rel(Hc[t], H[t]) for t in range(T)])
            dx = np.stack([rel(H[t + 1], H[t]) for t in range(T)])
            r = np.stack([rel(H[t + 1], Hc[t]) for t in range(T)])
            v = np.vstack([np.zeros((1, 6)), dx[:-1]])
            F = arrays["eval_force_world"].astype(np.float64)[1:] @ R  # world -> port axes, after step
            d = diagnosis(arrays["eval_rel"][1:])
            depth_left = d["depth_left_m"] * 1000.0
            contact = np.linalg.norm(F, axis=1) > FORCE_CONTACT_N
            entered = depth_left < L_mm - ENTERED_MM
            seated = inserted(arrays["eval_rel"][1:])
            still = np.abs(dx[:, 0]) < JAM_STILL_MM
            pushing = u[:, 0] > JAM_PUSH_MM
            jam = _runs(contact & entered & ~seated & still & pushing, JAM_MIN_STEPS)
            phase = np.where(~contact, 0, np.where(~entered, 1, 2))
            phase = np.where(jam, 3, phase)
            phase = np.where(seated & contact, 4, phase)

            for name, val in (("x", x), ("xc", xc), ("u", u), ("dx", dx), ("r", r), ("v", v), ("f_t1", F)):
                cols[name].append(val.astype(np.float32))
            cols["phase"].append(phase.astype(np.int8))
            cols["traj"].append(np.full(T, k, np.int32))
            cols["port"].append(np.full(T, port_id, np.int8))
            cols["grasp"].append(np.full(T, gid, np.int16))
            cols["t"].append(np.arange(T, dtype=np.int16))
            cols["depth_left_mm"].append(depth_left.astype(np.float32))
            cols["lateral_mm"].append((d["lateral_m"] * 1000.0).astype(np.float32))
            cols["angle_deg"].append(d["angle_deg"].astype(np.float32))
            cols["pin_mm"].append(np.full(T, L_mm, np.float32))
            cols["q7"].append(q[:T, :7].astype(np.float32))  # measured arm joint angles at step t
            fp = Path(f).resolve()
            try:
                norm_files.append(fp.relative_to(ROOT.resolve()).as_posix())
            except ValueError:
                norm_files.append(fp.as_posix())
            if k % 50 == 0:
                print(f"{k}/{len(files)} {Path(f).parent.name}/{Path(f).name} steps {T}", flush=True)
    finally:
        robot.env.close()

    out = {k: np.concatenate(v) for k, v in cols.items()}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f"{out_path.stem}.{os.getpid()}.tmp.npz")
    try:
        np.savez_compressed(tmp, **out, files=np.asarray(norm_files))
        os.replace(tmp, out_path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    counts = np.bincount(out["phase"], minlength=5)
    print(f"{len(files)} trajectories, {len(out['t'])} transitions; phases free/face/entered/jam/seated = {counts.tolist()}")


if __name__ == "__main__":
    main()
