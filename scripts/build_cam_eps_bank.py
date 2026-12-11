"""Build empirical signed 6D `eps_cam` bank on `train` (32 grasps) via the `H*`-free two-stage camera pipeline.

Runs the exact deployment two-stage autonomous perception sequence (`run_autonomous_two_stage_cam`):
  1. `robot.reset(seed, pitch_deg, grasp_pos_m)` -> proprioceptive `+Z` lift -> hardcoded fixed workspace
     overview pose (`FIXED_OVERVIEW_TCP_POSES`) -> Look 1 RANSAC `(p_board_coarse, n_coarse)`.
  2. Autonomous move to `3.5 cm` close-up pose directly in front of `(p_board_coarse, n_coarse)` -> Look 2
     `640x480` D405 solve `(axis_cam, R_cam, H_star_cam)` under constant per-episode hand-eye calibration bias
     (`0.3..0.5 deg`, `0.3..0.6 mm`) and `50%..80%` specular metal-pin depth dropout.

Outputs:
  - `data/cam_eps_bank.npz`        : strictly `train` (32 grasps ONLY; hard leakage guard blocks `dev`/`test`/`G*`/`F*`).
  - `results/cam_bank_summary.json`: full per-split (`train` & read-only `dev`) accuracy, stage breakdown,
                                     per-grasp retention accounting, and a dedicated **100% metal-pin wipeout**
                                     stress-test verification on `dev`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter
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

from blindins.analysis_common import load_locked_split  # noqa: E402
from blindins.cam_goal import (  # noqa: E402
    D405NoiseCfg,
    FullD405Frame,
    capture_full_d405_depth,
    configure_vulkan_icd,
    estimate_cam_goal,
    run_autonomous_two_stage_cam,
)

ALLOWED_SPLITS = frozenset({"train", "dev"})
ALLOWED_PORTS = frozenset({"A", "B", "C", "D"})


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    dot = float(np.clip(np.dot(a / np.linalg.norm(a), b / np.linalg.norm(b)), -1.0, 1.0))
    return float(math.degrees(math.acos(dot)))


def _truth_H_star_and_axis(robot) -> tuple[np.ndarray, np.ndarray]:
    """Read exact ground-truth `(H_star_true, axis_true)` AFTER camera perception purely to label `eps_cam`."""
    import sapien

    base = robot.base
    T_goal = sapien.Pose(
        base.goal_pose.p[0].detach().cpu().numpy(),
        base.goal_pose.q[0].detach().cpu().numpy(),
    ).to_transformation_matrix()
    T_tcp = sapien.Pose(
        base.agent.tcp.pose.p[0].detach().cpu().numpy(),
        base.agent.tcp.pose.q[0].detach().cpu().numpy(),
    ).to_transformation_matrix()
    T_plug = sapien.Pose(
        base.charger.pose.p[0].detach().cpu().numpy(),
        base.charger.pose.q[0].detach().cpu().numpy(),
    ).to_transformation_matrix()
    T_held = np.linalg.inv(T_tcp) @ T_plug
    H_star_true = T_goal @ np.linalg.inv(T_held)
    axis_true = T_goal[:3, 0].astype(np.float64).copy()
    axis_true /= np.linalg.norm(axis_true)
    return H_star_true, axis_true


def _wipe_100pct_true_pins_for_stress_test(raw_frame: FullD405Frame, robot) -> FullD405Frame:
    """Diagnostic-only stress test on `dev`: wipe 100.0% of true `x_plug > -0.2 mm` pin pixels to 0.0 depth."""
    import sapien

    d = raw_frame.depth_m.copy()
    valid = d >= 0.070
    if not np.any(valid):
        return raw_frame
    vy, ux = np.nonzero(valid)
    zv = d[vy, ux]
    K = raw_frame.K
    xc = (ux.astype(np.float64) + 0.5 - K[0, 2]) * zv / K[0, 0]
    yc = (vy.astype(np.float64) + 0.5 - K[1, 2]) * zv / K[1, 1]
    R_cw = raw_frame.cam_T_world[:3, :3]
    t_cw = raw_frame.cam_T_world[:3, 3]
    pw = (np.stack([xc, yc, zv], axis=1) - t_cw[None, :]) @ R_cw

    T_plug = sapien.Pose(
        robot.base.charger.pose.p[0].detach().cpu().numpy(),
        robot.base.charger.pose.q[0].detach().cpu().numpy(),
    ).to_transformation_matrix()
    p_plug = (pw - T_plug[:3, 3][None, :]) @ T_plug[:3, :3]
    is_true_pin = (p_plug[:, 0] > -0.0002) & (p_plug[:, 0] <= float(robot.port_spec.pin_length_m) + 0.004) & (
        np.linalg.norm(p_plug[:, 1:3], axis=1) < 0.025
    )
    d[vy[is_true_pin], ux[is_true_pin]] = 0.0
    return FullD405Frame(
        depth_m=d,
        K=raw_frame.K.copy(),
        cam_T_world=raw_frame.cam_T_world.copy(),
        hand=raw_frame.hand.copy(),
        qpos=raw_frame.qpos.copy(),
    )


def _summarize_samples(eps_list: list[np.ndarray], axis_errs: list[float], n_attempted: int, fails: Counter) -> dict:
    n_ok = len(eps_list)
    if n_ok == 0:
        return {"attempted": int(n_attempted), "ok": 0, "ok_rate": 0.0, "fail_reasons": dict(fails)}
    E = np.asarray(eps_list, dtype=np.float64)
    ae = np.asarray(axis_errs, dtype=np.float64)
    r_yz = np.hypot(E[:, 1], E[:, 2])
    r_rot = np.linalg.norm(E[:, 3:6], axis=1)
    return {
        "attempted": int(n_attempted),
        "ok": int(n_ok),
        "ok_rate": round(n_ok / max(1, n_attempted), 4),
        "fail_reasons": dict(fails),
        "axis_err_deg": {
            "rmse": round(float(np.sqrt(np.mean(ae ** 2))), 4),
            "median": round(float(np.median(ae)), 4),
            "p90": round(float(np.percentile(ae, 90)), 4),
            "max": round(float(np.max(ae)), 4),
        },
        "eps_x_mm": {
            "mean": round(float(np.mean(E[:, 0])), 4),
            "std": round(float(np.std(E[:, 0])), 4),
            "rmse": round(float(np.sqrt(np.mean(E[:, 0] ** 2))), 4),
            "p90_abs": round(float(np.percentile(np.abs(E[:, 0]), 90)), 4),
        },
        "eps_y_mm_signed": {"mean": round(float(np.mean(E[:, 1])), 4), "std": round(float(np.std(E[:, 1])), 4)},
        "eps_z_mm_signed": {"mean": round(float(np.mean(E[:, 2])), 4), "std": round(float(np.std(E[:, 2])), 4)},
        "eps_yz_rad_mm": {
            "rmse": round(float(np.sqrt(np.mean(r_yz ** 2))), 4),
            "median": round(float(np.median(r_yz)), 4),
            "p90": round(float(np.percentile(r_yz, 90)), 4),
            "max": round(float(np.max(r_yz)), 4),
        },
        "eps_rot_tip_mm": {
            "rmse": round(float(np.sqrt(np.mean(r_rot ** 2))), 4),
            "median": round(float(np.median(r_rot)), 4),
            "p90": round(float(np.percentile(r_rot, 90)), 4),
        },
    }


def _atomic_save_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build empirical 6D eps_cam bank strictly on `train` (with read-only `dev` check)")
    ap.add_argument("--splits", nargs="+", default=["train", "dev"])
    ap.add_argument("--episodes-per-grasp", type=int, default=16, help="Distinct noisy two-stage episodes per grasp")
    ap.add_argument("--eval-hover-gap-mm", type=float, default=5.0)
    ap.add_argument("--no-noise", action="store_true", help="Disable D405 noise (diagnostic ablation only)")
    ap.add_argument("--max-grasps", type=int, default=0, help="Optional per-port grasp cap for smoke test")
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--vk-icd", type=str, default=None)
    ap.add_argument("--out-bank", type=str, default="data/cam_eps_bank.npz")
    ap.add_argument("--out-summary", type=str, default="results/cam_bank_summary.json")
    args = ap.parse_args()

    splits_clean = list(dict.fromkeys(args.splits))
    for sp_name in splits_clean:
        if sp_name not in ALLOWED_SPLITS:
            raise ValueError(f"FORBIDDEN split {sp_name!r}! Strictly allowed: {sorted(ALLOWED_SPLITS)}")
    if args.episodes_per_grasp < 1:
        raise ValueError("--episodes-per-grasp must be >= 1")
    if args.max_grasps < 0:
        raise ValueError("--max-grasps must be >= 0")

    out_bank_p = Path(args.out_bank) if Path(args.out_bank).is_absolute() else (ROOT / args.out_bank)
    out_sum_p = Path(args.out_summary) if Path(args.out_summary).is_absolute() else (ROOT / args.out_summary)
    prod_bank = (ROOT / "data/cam_eps_bank.npz").resolve()
    if ("train" in splits_clean) and out_bank_p.resolve() == prod_bank:
        if args.max_grasps > 0:
            raise ValueError("Refusing to overwrite production data/cam_eps_bank.npz with --max-grasps > 0; pass --out-bank")
        if args.no_noise:
            raise ValueError("Refusing to overwrite production data/cam_eps_bank.npz with --no-noise; pass --out-bank")
        if args.episodes_per_grasp < 4:
            raise ValueError("Refusing to overwrite production data/cam_eps_bank.npz with --episodes-per-grasp < 4; pass --out-bank")

    vk_icd = configure_vulkan_icd(ROOT, args.vk_icd)
    noise_cfg = D405NoiseCfg(enabled=not args.no_noise)
    t_start = time.time()

    from wm.env.robot import Robot
    from wm.sim.geometry import port_axes, relative_state

    split_path = ROOT / "data/split.json"
    split_gids = load_locked_split(split_path)
    split_data = json.loads(split_path.read_text(encoding="utf-8"))
    test_grasps = {g["grasp"] for g in split_data["splits"]["test"]}
    dev_grasps = {g["grasp"] for g in split_data["splits"]["dev"]}

    tasks: list[tuple[str, dict]] = []
    for sp_name in splits_clean:
        full_glist = list(split_data["splits"][sp_name])
        if args.max_grasps > 0:
            glist = []
            for p_code in "ABCD":
                glist.extend([g for g in full_glist if g["port"] == p_code][: args.max_grasps])
        else:
            glist = full_glist
        for g in glist:
            gid_i = int(g["gid"])
            if gid_i not in split_gids[sp_name]:
                raise ValueError(f"gid={gid_i} ({g['grasp']}) missing from authoritative split_gids[{sp_name!r}]")
            if g["grasp"] in test_grasps or gid_i in split_gids["test"]:
                raise ValueError(f"LEAKAGE GUARD tripped on test grasp {g['grasp']} (gid={gid_i})")
            if sp_name == "train" and (g["grasp"] in dev_grasps or gid_i in split_gids["dev"]):
                raise ValueError(f"LEAKAGE GUARD tripped on dev grasp {g['grasp']} (gid={gid_i}) inside train")
            if g["port"] not in ALLOWED_PORTS:
                raise ValueError(f"FORBIDDEN port {g['port']!r} in split {sp_name!r}")
            tasks.append((sp_name, g))

    by_port: dict[str, list[tuple[str, dict]]] = {}
    for sp_name, g in tasks:
        by_port.setdefault(g["port"], []).append((sp_name, g))

    buckets = {
        sp: {
            "all_eps_cam": [],
            "all_axis_err": [],
            "bank_eps_cam": [],
            "bank_axis_err": [],
            "bank_port_id": [],
            "bank_gid": [],
            "bank_outliers_dropped": 0,
            "per_grasp_bank_kept": {},
            "housing_fallback_used": 0,
            "pin_only_near_used": 0,
            "pin_drop_fracs": [],
            "attempted": 0,
            "fails": Counter(),
        }
        for sp in splits_clean
    }
    by_port_stats = {
        sp: {p: {"eps_cam": [], "axis_err": [], "attempted": 0, "fails": Counter()} for p in "ABCD"}
        for sp in splits_clean
    }
    dev_zero_pin_stress = {"eps_cam": [], "axis_err": [], "attempted": 0, "fails": Counter()}
    seed_u32 = int(args.seed) & 0xFFFFFFFF

    for port in sorted(by_port.keys()):
        robot = Robot(port)
        p_idx = "ABCD".index(port)
        L_m = float(robot.port_spec.pin_length_m)
        L_mm = L_m * 1000.0
        scale = np.r_[np.full(3, 1000.0), np.full(3, L_mm)]
        try:
            for sp_name, g in by_port[port]:
                gname = g["grasp"]
                gid = int(g["gid"])
                base_seed = int(g["episode_seed"])
                rng_g = np.random.default_rng((seed_u32 * 1009 + gid * 37) & 0xFFFFFFFF)
                kept_this_grasp = 0

                for ep_k in range(int(args.episodes_per_grasp)):
                    ep_seed = (base_seed if ep_k == 0 else (base_seed + 100_000 * ep_k + 17)) % (1 << 32)
                    robot.reset(ep_seed, float(g["pitch_deg"]), float(g["grasp_pos_m"]))

                    buckets[sp_name]["attempted"] += 1
                    by_port_stats[sp_name][port]["attempted"] += 1

                    rng_ep = np.random.default_rng(int(rng_g.integers(1 << 30)))
                    est = run_autonomous_two_stage_cam(robot, rng_ep, noise_cfg=noise_cfg)
                    if not est.get("ok"):
                        rsn = str(est.get("reason", est.get("stage", "unknown")))
                        buckets[sp_name]["fails"][rsn] += 1
                        by_port_stats[sp_name][port]["fails"][rsn] += 1
                        continue

                    # Read simulator truth ONLY AFTER autonomous Look 1 + Look 2 has finished!
                    H_star_true, axis_true = _truth_H_star_and_axis(robot)
                    R_true = port_axes(axis_true)

                    axis_cam = np.asarray(est["axis_cam"], dtype=np.float64)
                    H_star_cam = np.asarray(est["H_star_cam"], dtype=np.float64)
                    H_eval = H_star_cam.copy()
                    H_eval[:3, 3] = H_star_cam[:3, 3] - axis_cam * (L_m + float(args.eval_hover_gap_mm) * 1e-3)

                    x_true_eval = relative_state(H_eval, H_star_true, R_true) * scale
                    x_cam_eval = np.array([-L_mm - float(args.eval_hover_gap_mm), 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
                    eps_cam = x_cam_eval - x_true_eval
                    ax_err = _angle_deg(axis_cam, axis_true)

                    buckets[sp_name]["all_eps_cam"].append(eps_cam)
                    buckets[sp_name]["all_axis_err"].append(ax_err)
                    by_port_stats[sp_name][port]["eps_cam"].append(eps_cam)
                    by_port_stats[sp_name][port]["axis_err"].append(ax_err)
                    if est.get("plug_info", {}).get("used_housing_fallback"):
                        buckets[sp_name]["housing_fallback_used"] += 1
                    if est.get("plug_info", {}).get("used_pin_only_d405_near"):
                        buckets[sp_name]["pin_only_near_used"] += 1
                    if "noise" in est and "pin_drop_frac" in est["noise"]:
                        buckets[sp_name]["pin_drop_fracs"].append(float(est["noise"]["pin_drop_frac"]))

                    if sp_name == "train":
                        if (
                            abs(float(eps_cam[0])) <= 4.0
                            and float(np.hypot(eps_cam[1], eps_cam[2])) <= 6.0
                            and float(np.linalg.norm(eps_cam[3:6])) <= 3.0
                        ):
                            buckets["train"]["bank_eps_cam"].append(eps_cam.astype(np.float32))
                            buckets["train"]["bank_axis_err"].append(float(ax_err))
                            buckets["train"]["bank_port_id"].append(p_idx)
                            buckets["train"]["bank_gid"].append(gid)
                            kept_this_grasp += 1
                        else:
                            buckets["train"]["bank_outliers_dropped"] += 1

                    # On `dev` (ep_k < 4), run the decoupled 100% total metal-pin wipeout stress test reusing `est["hand_eye_bias"]`!
                    if sp_name == "dev" and ep_k < 4:
                        dev_zero_pin_stress["attempted"] += 1
                        raw_cl = capture_full_d405_depth(robot)
                        wiped_cl = _wipe_100pct_true_pins_for_stress_test(raw_cl, robot)
                        cfg_nopindrop = D405NoiseCfg(enabled=noise_cfg.enabled, pin_dropout_enabled=False)
                        rng_z = np.random.default_rng((seed_u32 * 7919 + gid * 131 + ep_k) & 0xFFFFFFFF)
                        bias_z = np.asarray(est["hand_eye_bias"], dtype=np.float64)
                        est_z = estimate_cam_goal(
                            wiped_cl, robot.port_spec, rng_z, noise_cfg=cfg_nopindrop, hand_eye_bias=bias_z
                        )
                        if not est_z.get("ok"):
                            dev_zero_pin_stress["fails"][str(est_z.get("reason", "failed"))] += 1
                        else:
                            H_sc_z = np.asarray(est_z["H_star_cam"], dtype=np.float64)
                            ax_z = np.asarray(est_z["axis_cam"], dtype=np.float64)
                            H_ev_z = H_sc_z.copy()
                            H_ev_z[:3, 3] = H_sc_z[:3, 3] - ax_z * (L_m + float(args.eval_hover_gap_mm) * 1e-3)
                            xt_z = relative_state(H_ev_z, H_star_true, R_true) * scale
                            dev_zero_pin_stress["eps_cam"].append(x_cam_eval - xt_z)
                            dev_zero_pin_stress["axis_err"].append(_angle_deg(ax_z, axis_true))

                if sp_name == "train":
                    buckets["train"]["per_grasp_bank_kept"][gname] = int(kept_this_grasp)
                print(
                    f"[{sp_name:5s} | {gname}] ok={len(buckets[sp_name]['all_eps_cam'])}/{buckets[sp_name]['attempted']} "
                    f"housing_fb={buckets[sp_name]['housing_fallback_used']} elapsed={time.time() - t_start:.1f}s",
                    flush=True,
                )
        finally:
            robot.env.close()

    if "train" in buckets:
        b_tr = buckets["train"]
        min_req = 32 if args.max_grasps == 0 else max(4, 4 * args.max_grasps)
        if len(b_tr["bank_eps_cam"]) < min_req:
            raise RuntimeError(f"Too few valid train eps_cam samples ({len(b_tr['bank_eps_cam'])} < {min_req})!")
        bank_gid_set = set(b_tr["bank_gid"])
        if not bank_gid_set.issubset(split_gids["train"]):
            raise ValueError(f"LEAKAGE GUARD: bank_gid contains non-train gids: {sorted(bank_gid_set - split_gids['train'])}")
        if args.max_grasps == 0:
            drop_frac = b_tr["bank_outliers_dropped"] / max(1, b_tr["attempted"])
            if drop_frac > 0.05:
                raise RuntimeError(
                    f"Excessive train bank outlier drop rate {drop_frac:.4f} (> 0.05): investigate registration bias!"
                )
            min_per_grasp = max(1, int(math.ceil(0.50 * int(args.episodes_per_grasp))))
            starved = {gn: c for gn, c in b_tr["per_grasp_bank_kept"].items() if c < min_per_grasp}
            if starved:
                raise RuntimeError(f"Grasp-specific bank starvation (< {min_per_grasp} kept): {starved}")
        _atomic_save_npz(
            out_bank_p,
            split=np.array("train"),
            git_commit=np.array(_git_commit()),
            noise_enabled=np.array(bool(noise_cfg.enabled)),
            eval_hover_gap_mm=np.array(float(args.eval_hover_gap_mm), dtype=np.float32),
            eps_cam=np.asarray(b_tr["bank_eps_cam"], dtype=np.float32),
            axis_err_deg=np.asarray(b_tr["bank_axis_err"], dtype=np.float32),
            port_id=np.asarray(b_tr["bank_port_id"], dtype=np.int64),
            gid=np.asarray(b_tr["bank_gid"], dtype=np.int64),
        )

    summary = {
        "git_commit": _git_commit(),
        "vk_icd": vk_icd,
        "elapsed_s": round(time.time() - t_start, 2),
        "protocol": "two_stage_autonomous_fixed_overview_to_3.5cm_closeup_zero_H_star",
        "noise_cfg": {
            "enabled": noise_cfg.enabled,
            "sigma_z_at_10cm_m": noise_cfg.sigma_z_at_10cm_m,
            "frame_bias_std_m": noise_cfg.frame_bias_std_m,
            "hand_eye_rot_deg_range": [noise_cfg.hand_eye_rot_min_deg, noise_cfg.hand_eye_rot_max_deg],
            "hand_eye_trans_mm_range": [noise_cfg.hand_eye_trans_min_mm, noise_cfg.hand_eye_trans_max_mm],
            "pin_drop_frac_range": [noise_cfg.pin_drop_min_frac, noise_cfg.pin_drop_max_frac],
        },
        "splits": {},
        "dev_100pct_pin_wipeout_stress_test": _summarize_samples(
            dev_zero_pin_stress["eps_cam"],
            dev_zero_pin_stress["axis_err"],
            dev_zero_pin_stress["attempted"],
            dev_zero_pin_stress["fails"],
        ),
    }
    for sp_name in splits_clean:
        b = buckets[sp_name]
        sp_sum = _summarize_samples(b["all_eps_cam"], b["all_axis_err"], b["attempted"], b["fails"])
        sp_sum["bank_kept"] = len(b["bank_eps_cam"]) if sp_name == "train" else 0
        sp_sum["bank_outliers_dropped"] = int(b["bank_outliers_dropped"])
        if sp_name == "train":
            sp_sum["per_grasp_bank_kept"] = dict(b["per_grasp_bank_kept"])
        sp_sum["housing_fallback_used"] = int(b["housing_fallback_used"])
        sp_sum["pin_only_near_used"] = int(b["pin_only_near_used"])
        sp_sum["mean_pin_drop_frac"] = round(float(np.mean(b["pin_drop_fracs"])), 4) if b["pin_drop_fracs"] else 0.0
        sp_sum["by_port"] = {
            p: _summarize_samples(
                by_port_stats[sp_name][p]["eps_cam"],
                by_port_stats[sp_name][p]["axis_err"],
                by_port_stats[sp_name][p]["attempted"],
                by_port_stats[sp_name][p]["fails"],
            )
            for p in "ABCD"
        }
        summary["splits"][sp_name] = sp_sum

    out_sum_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_s = out_sum_p.with_name(f"{out_sum_p.stem}.{os.getpid()}.tmp.json")
    tmp_s.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_s, out_sum_p)
    if "train" in buckets:
        print(f"\nSaved train bank -> {out_bank_p} and summary -> {out_sum_p}", flush=True)
    else:
        print(f"\nSaved summary -> {out_sum_p} (no train split requested; bank untouched)", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
