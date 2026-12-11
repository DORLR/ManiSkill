"""Stage 5: Unbiased 1080p (1920x1080, 30fps) 3D Rollout Video Recorder (100% H*-Free Execution).

Records full autonomous end-to-end episodes matching `scripts/eval_live_cam.py`'s exact perception/control loop:
  Reset -> Lift -> Look 1 Overview -> Look 2 Close-up (3.5 cm) -> 5 mm Camera Ready ->
  160-step Blind Insertion -> Post-Episode Scored Badge (`diagnosis(_truth_rel(robot))` called ONLY
  once strictly after step 160 ends).

Layout (1920 x 1080 RGB):
  - Left  (1280 x 1080): External 3D fixed-workspace 3/4 tabletop view (SAPIEN RenderCameraComponent).
  - Top-R ( 640 x  540): External 3D zoomed side-oblique socket workspace view (fixed workspace pose, zero H*).
  - Bot-R ( 640 x  540): Live Wrist D405 RGB feed (exact 640x480 sensor stream padded cleanly with HUD).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import cv2
import imageio
import numpy as np
import torch

CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = (
    CODE_ROOT.parent
    if (CODE_ROOT.name == "code" and not (CODE_ROOT / "data/split.json").exists() and (CODE_ROOT.parent / "data/split.json").exists())
    else CODE_ROOT
)
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(CODE_ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "third_party/ManiSkill/world_model/src"))

from blindins.cam_goal import (  # noqa: E402
    D405NoiseCfg,
    configure_vulkan_icd,
    local_dls_ik,
    place_at_cam_preinsert,
    run_autonomous_two_stage_cam,
)
from blindins.core import BOX, HIST, U_CAP  # noqa: E402
from blindins.unseen_shapes import register_unseen_4pin_shapes, set_socket_clearance_m  # noqa: E402
from eval_live_cam import load_controller  # noqa: E402


def _resolve(p_str: str) -> Path:
    p = Path(p_str)
    return p if p.is_absolute() else (ROOT / p)


def _look_at_sapien_pose(eye: np.ndarray, target: np.ndarray, up: np.ndarray | None = None):
    """Construct a SAPIEN world pose for RenderCameraComponent (+X forward, +Y left, +Z up)."""
    import sapien
    from scipy.spatial.transform import Rotation

    fwd = np.asarray(target, dtype=np.float64) - np.asarray(eye, dtype=np.float64)
    fwd_norm = float(np.linalg.norm(fwd))
    if fwd_norm < 1e-9:
        raise ValueError(f"Degenerate camera pose: eye == target ({eye})")
    fwd = fwd / fwd_norm
    up_vec = np.array([0.0, 0.0, 1.0], dtype=np.float64) if up is None else np.asarray(up, dtype=np.float64)
    left = np.cross(up_vec, fwd)
    left_norm = float(np.linalg.norm(left))
    if left_norm < 1e-6:
        up_vec = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        left = np.cross(up_vec, fwd)
        left_norm = float(np.linalg.norm(left))
    left = left / left_norm
    cam_up = np.cross(fwd, left)
    R = np.column_stack([fwd, left, cam_up])
    q_xyzw = Rotation.from_matrix(R).as_quat()
    q_wxyz = [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])]
    return sapien.Pose(p=[float(eye[0]), float(eye[1]), float(eye[2])], q=q_wxyz)


def _attach_external_camera(robot, name: str, width: int, height: int, fovy_deg: float, eye: list[float], target: list[float]):
    import sapien

    sub_scene = robot.base.scene.sub_scenes[0]
    ent = sapien.Entity()
    ent.name = name
    cam = sapien.render.RenderCameraComponent(int(width), int(height))
    cam.set_fovy(math.radians(float(fovy_deg)), compute_x=True)
    cam.near = 0.01
    cam.far = 5.0
    ent.add_component(cam)
    ent.set_pose(_look_at_sapien_pose(np.asarray(eye, dtype=np.float64), np.asarray(target, dtype=np.float64)))
    sub_scene.add_entity(ent)
    return ent, cam


def _to_rgb_u8(raw) -> np.ndarray:
    """Convert SAPIEN / ManiSkill RGB(A) tensor or ndarray into `(H, W, 3)` uint8 RGB safely."""
    arr = raw.detach().cpu().numpy() if hasattr(raw, "detach") else np.asarray(raw)
    if arr.ndim == 4:
        arr = arr[0]
    rgb = arr[..., :3]
    if rgb.dtype == np.uint8:
        return rgb.copy()
    rgb_f = np.asarray(rgb, dtype=np.float32)
    if rgb_f.size > 0 and float(np.nanmax(rgb_f)) <= 1.5:
        rgb_f = rgb_f * 255.0
    return np.clip(np.nan_to_num(rgb_f, nan=0.0), 0.0, 255.0).astype(np.uint8)


def _capture_rgb_u8(cam) -> np.ndarray:
    cam.take_picture()
    return _to_rgb_u8(cam.get_picture("Color"))


def _capture_wrist_rgb_u8(robot) -> np.ndarray:
    cam, _ = robot._camera()
    cam.capture()
    return _to_rgb_u8(cam.get_picture("Color"))


def _compose_1080p_frame(
    ext_main: np.ndarray,
    ext_zoom: np.ndarray,
    wrist_rgb: np.ndarray,
    header_lines: list[str],
    badge_text: str | None = None,
    badge_ok: bool | None = None,
) -> np.ndarray:
    """Compose crisp 1920x1080 RGB frame with dark semi-transparent HUD banner and auto-sized badge."""
    canvas = np.zeros((1080, 1920, 3), dtype=np.uint8)
    canvas[:, :1280] = cv2.resize(ext_main, (1280, 1080), interpolation=cv2.INTER_AREA)
    canvas[:540, 1280:] = cv2.resize(ext_zoom, (640, 540), interpolation=cv2.INTER_AREA)

    canvas[540:600, 1280:] = (24, 28, 36)
    canvas[600:1080, 1280:] = cv2.resize(wrist_rgb, (640, 480), interpolation=cv2.INTER_AREA)

    cv2.line(canvas, (1280, 0), (1280, 1080), (200, 205, 215), 2)
    cv2.line(canvas, (1280, 540), (1920, 540), (200, 205, 215), 2)

    cv2.putText(canvas, "External 3D View (Workspace)", (20, 1058), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (240, 240, 240), 2, cv2.LINE_AA)
    cv2.putText(canvas, "Socket Close-Up View (Fixed)", (1300, 522), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 240, 240), 2, cv2.LINE_AA)
    cv2.putText(canvas, "Wrist D405 Stream (640x480)", (1300, 578), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (240, 245, 255), 2, cv2.LINE_AA)

    hud_h = 22 + 34 * len(header_lines)
    overlay = canvas.copy()
    cv2.rectangle(overlay, (14, 14), (1264, 14 + hud_h), (16, 20, 28), -1)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0.0, canvas)
    for idx, line in enumerate(header_lines):
        cv2.putText(canvas, line, (28, 48 + 34 * idx), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (245, 248, 255), 2, cv2.LINE_AA)

    if badge_text is not None:
        bg_col = (34, 139, 34) if badge_ok else (180, 40, 40)
        fscale = 0.80
        (bw, _), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, fscale, 2)
        max_text_w = 1264 - 28 - 20
        if bw > max_text_w and bw > 0:
            fscale = max(0.45, fscale * (float(max_text_w) / float(bw)))
            (bw, _), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, fscale, 2)
        box_x2 = min(1264, 28 + bw + 20)
        cv2.rectangle(canvas, (14, 14 + hud_h + 10), (box_x2, 14 + hud_h + 62), bg_col, -1)
        cv2.putText(canvas, badge_text, (28, 14 + hud_h + 46), cv2.FONT_HERSHEY_SIMPLEX, fscale, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas


def record_single_episode(
    port: str,
    ep_seed: int,
    pitch_deg: float,
    grasp_pos_m: float,
    cam_seed: int,
    controller_spec: str,
    out_mp4: Path,
    steps: int = 160,
    u_cap_mm: float = U_CAP,
    clearance_m: float | None = None,
    noise_enabled: bool = True,
    title_label: str = "",
) -> dict:
    """Record one full 1080p MP4 episode with 100% H*-free deployment execution."""
    if int(steps) < 1 or not (math.isfinite(float(u_cap_mm)) and float(u_cap_mm) > 0.0):
        raise ValueError(f"steps must be >= 1 and u_cap_mm finite > 0, got steps={steps}, u_cap_mm={u_cap_mm}")

    from wm.data.outcome import diagnosis
    from wm.data.recorder import _truth_rel
    from wm.env.robot import Robot
    from wm.sim.geometry import pose_from_state, relative_state

    if port.startswith("F"):
        register_unseen_4pin_shapes()
    elif port.startswith("G"):
        from wm.sim import ports_ext

        ports_ext.register_generated()

    device = torch.device("cpu")
    cname, ctrl, ckind = load_controller(controller_spec, device)
    noise_cfg = D405NoiseCfg(enabled=noise_enabled)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = out_mp4.with_name(f"{out_mp4.stem}.{os.getpid()}.tmp.mp4")

    robot = None
    writer = None
    finalized = False
    n_frames = 0
    stage_label = "RESET"
    hud_detail = ""
    sim_step_counter = 0

    try:
        robot = Robot(port)
        if clearance_m is not None:
            set_socket_clearance_m(robot, float(clearance_m))
        L_m = float(robot.port_spec.pin_length_m)
        L_mm = L_m * 1000.0
        scale = np.r_[np.full(3, 1000.0), np.full(3, L_mm)]

        writer = imageio.get_writer(
            str(tmp_mp4),
            fps=30,
            codec="libx264",
            quality=8,
            macro_block_size=1,
            ffmpeg_params=["-pix_fmt", "yuv420p"],
        )

        robot.reset(int(ep_seed), float(pitch_deg), float(grasp_pos_m))
        if clearance_m is not None:
            if (
                abs(float(robot.base.port_spec.clearance_m) - float(clearance_m)) > 1e-9
                or abs(float(robot.port_spec.clearance_m) - float(clearance_m)) > 1e-9
            ):
                raise RuntimeError(
                    f"Clearance drift after reset: expected {clearance_m}, "
                    f"got base={robot.base.port_spec.clearance_m}, robot={robot.port_spec.clearance_m}"
                )

        # Fixed workspace external 3D cameras (ZERO H*, ZERO ground-truth socket pose!)
        _, cam_main = _attach_external_camera(
            robot, "ext_main", 1280, 1080, 40.0, eye=[-0.36, -0.44, 0.42], target=[0.04, 0.00, 0.11]
        )
        _, cam_zoom = _attach_external_camera(
            robot, "ext_zoom", 640, 540, 28.0, eye=[-0.12, -0.22, 0.20], target=[0.05, 0.00, 0.095]
        )

        clr_str = f" | clr={clearance_m * 1000.0:.2f}mm" if clearance_m is not None else ""
        base_title = f"{title_label or cname} | Port {port} | u_cap={u_cap_mm:.2f}mm{clr_str} | 100% H*-Free"

        def _snap(badge: str | None = None, badge_ok: bool | None = None, repeat: int = 1) -> None:
            nonlocal n_frames
            robot.base.scene.update_render()
            img_main = _capture_rgb_u8(cam_main)
            img_zoom = _capture_rgb_u8(cam_zoom)
            img_wrist = _capture_wrist_rgb_u8(robot)
            lines = [base_title, f"Stage: {stage_label}  {hud_detail}"]
            frame = _compose_1080p_frame(img_main, img_zoom, img_wrist, lines, badge_text=badge, badge_ok=badge_ok)
            for _ in range(repeat):
                writer.append_data(frame)
                n_frames += 1

        orig_command = robot._command
        record_stride = 6

        def _hooked_command(*cmd_args, **cmd_kwargs):
            nonlocal sim_step_counter
            res = orig_command(*cmd_args, **cmd_kwargs)
            step_inc = (
                int(cmd_args[1])
                if len(cmd_args) >= 2
                else int(cmd_kwargs.get("steps", cmd_kwargs.get("n_steps", 1)))
            )
            sim_step_counter += max(1, step_inc)
            if sim_step_counter >= record_stride:
                sim_step_counter = 0
                _snap()
            return res

        _snap(repeat=15)
        result_payload: dict | None = None
        robot._command = _hooked_command
        try:
            stage_label = "AUTONOMOUS TWO-STAGE D405 PERCEPTION (LOOK 1 -> LOOK 2)"
            hud_detail = "(No H*, No Seg, No GT)"
            rng_cam = np.random.default_rng(int(cam_seed))
            est = run_autonomous_two_stage_cam(robot, rng_cam, noise_cfg=noise_cfg)
            if not est.get("ok"):
                stage_label = f"PERCEPTION FAILED ({est.get('stage')})"
                hud_detail = f"reason={est.get('reason')}"
                _snap(badge=f"FAIL: {est.get('reason')}", badge_ok=False, repeat=45)
                result_payload = {
                    "ok": False,
                    "strict_success": False,
                    "stage": str(est.get("stage")),
                    "frames": n_frames,
                    "out_mp4": str(out_mp4),
                }
            else:
                H_star_cam = np.asarray(est["H_star_cam"], dtype=np.float64)
                axis_cam = np.asarray(est["axis_cam"], dtype=np.float64)
                R_cam = np.asarray(est["R_cam"], dtype=np.float64)

                stage_label = "MOVE TO 5mm CAMERA-FRAME STANDOFF"
                hud_detail = "(Pure camera frame)"
                ok_place, hover_err_mm = place_at_cam_preinsert(
                    robot, H_star_cam, axis_cam, L_m, hover_gap_m=0.005, approach_gap_m=0.015
                )
                if not ok_place:
                    stage_label = "READY MOVE FAILED"
                    hud_detail = "place_fail"
                    _snap(badge="FAIL: place_fail (Zero-Skip)", badge_ok=False, repeat=45)
                    result_payload = {
                        "ok": False,
                        "strict_success": False,
                        "stage": "ready_move",
                        "frames": n_frames,
                        "out_mp4": str(out_mp4),
                    }
        finally:
            robot._command = orig_command

        if result_payload is None:
            x_cam = relative_state(robot.hand_pose(), H_star_cam, R_cam) * scale
            cmd_cam = x_cam.copy()
            hist_x = [x_cam.copy()] * (HIST + 1)
            hist_xc = [cmd_cam.copy()] * (HIST + 1)
            if hasattr(ctrl, "reset"):
                ctrl.reset(1)

            base = robot.base
            max_force_n = 0.0
            for t in range(int(steps)):
                frames = [
                    np.concatenate([
                        hist_x[-HIST + k],
                        hist_xc[-HIST + k] - hist_x[-HIST + k],
                        hist_xc[-HIST + k] - hist_xc[-HIST + k - 1],
                    ])
                    for k in range(HIST)
                ]
                obs_np = np.concatenate(frames).astype(np.float32)[None, :]
                obs_t = torch.from_numpy(obs_np).to(device=device if ckind in ("gru", "mlp") else torch.device("cpu"))
                with torch.no_grad():
                    a_t, _ = ctrl.act(obs_t, noise=False)
                a = a_t.detach().cpu().numpy()[0].astype(np.float64)

                new_cmd = np.clip(cmd_cam + a, -BOX, BOX)
                lead = new_cmd - x_cam
                nl = float(np.linalg.norm(lead))
                if nl > float(u_cap_mm):
                    lead *= float(u_cap_mm) / nl
                cmd_cand = x_cam + lead

                sol = local_dls_ik(robot, pose_from_state(cmd_cand / scale, H_star_cam, R_cam), robot.qpos())
                if sol is None:
                    sol = np.array(robot.qpos(), dtype=np.float32, copy=True)
                    cmd_exec = x_cam.copy()
                else:
                    cmd_exec = cmd_cand

                robot._command(sol, 1)
                x_cam = relative_state(robot.hand_pose(), H_star_cam, R_cam) * scale
                cmd_cam = cmd_exec
                hist_x.append(x_cam.copy())
                hist_xc.append(cmd_exec.copy())

                f_w = base.scene.get_pairwise_contact_forces(base.charger, base.receptacle)
                f_np = f_w.detach().cpu().numpy() if hasattr(f_w, "detach") else np.asarray(f_w)
                fn = float(np.linalg.norm(np.asarray(f_np, dtype=np.float64).reshape(3)))
                max_force_n = max(max_force_n, fn)

                ug_norm = float(np.linalg.norm(cmd_cam - x_cam))
                stage_label = f"BLIND INSERTION  Step {t + 1:03d}/{steps}"
                hud_detail = f"| x_cam_x={x_cam[0]:+5.1f}mm | ||u_g||={ug_norm:.2f}mm | ||F||={fn:4.1f}N"
                _snap(repeat=1)

            # Score strictly ONCE AFTER step 160 completes!
            d = diagnosis(_truth_rel(robot))
            depth_end = float(d["depth_left_m"]) * 1000.0
            lat_end = float(d["lateral_m"]) * 1000.0
            ang_end = float(d["angle_deg"])
            strict = (abs(depth_end) < 1.25) and (lat_end < 2.0) and (ang_end < 4.0)
            badge = (
                f"{'STRICT SUCCESS' if strict else 'FAIL'} | "
                f"depth={depth_end:.2f}mm lat={lat_end:.2f}mm tilt={ang_end:.2f}deg Fmax={max_force_n:.1f}N"
            )
            stage_label = "FINAL SCORED RESULT (POST-ROLLOUT)"
            _snap(badge=badge, badge_ok=strict, repeat=60)
            result_payload = {
                "ok": True,
                "strict_success": bool(strict),
                "depth_end_mm": round(depth_end, 3),
                "lat_end_mm": round(lat_end, 3),
                "ang_end_deg": round(ang_end, 3),
                "max_force_n": round(max_force_n, 2),
                "hover_err_mm": round(float(hover_err_mm), 3),
                "frames": n_frames,
                "out_mp4": str(out_mp4),
            }

        writer.close()
        writer = None
        os.replace(tmp_mp4, out_mp4)
        finalized = True
        return result_payload
    finally:
        in_exc = sys.exc_info()[0] is not None
        if writer is not None:
            try:
                writer.close()
            except Exception as w_exc:
                if in_exc:
                    print(f"[WARN] video writer.close() failed during unwind: {w_exc}", file=sys.stderr, flush=True)
                else:
                    raise
        if not finalized:
            tmp_mp4.unlink(missing_ok=True)
        if robot is not None:
            try:
                robot.env.close()
            except Exception as r_exc:
                if in_exc:
                    print(f"[WARN] robot.env.close() failed during unwind: {r_exc}", file=sys.stderr, flush=True)
                else:
                    raise


def main() -> None:
    ap = argparse.ArgumentParser(description="Record unbiased 1080p 3D MP4 videos of 100% H*-free blind insertion rollouts")
    ap.add_argument("--manifest", required=True, help="JSON list of episode specs to record")
    ap.add_argument("--vk-icd", type=str, default=None)
    ap.add_argument("--out-summary", default="results/videos_manifest_summary.json")
    args = ap.parse_args()

    configure_vulkan_icd(ROOT, args.vk_icd)
    manifest_p = _resolve(args.manifest)
    specs = json.loads(manifest_p.read_text(encoding="utf-8"))
    if not isinstance(specs, list) or not specs:
        raise ValueError(f"Manifest {manifest_p} must be a non-empty JSON list")
    out_paths = [_resolve(sp["out_mp4"]).resolve() for sp in specs]
    if len(set(out_paths)) != len(out_paths):
        raise ValueError(f"Duplicate out_mp4 paths in manifest {manifest_p}")

    results = []
    for i, sp in enumerate(specs, 1):
        out_mp4 = _resolve(sp["out_mp4"])
        res = record_single_episode(
            port=str(sp["port"]),
            ep_seed=int(sp["ep_seed"]),
            pitch_deg=float(sp["pitch_deg"]),
            grasp_pos_m=float(sp["grasp_pos_m"]),
            cam_seed=int(sp["cam_seed"]),
            controller_spec=str(sp["controller"]),
            out_mp4=out_mp4,
            steps=int(sp.get("steps", 160)),
            u_cap_mm=float(sp.get("u_cap_mm", U_CAP)),
            clearance_m=float(sp["clearance_m"]) if sp.get("clearance_m") is not None else None,
            noise_enabled=bool(sp.get("noise_enabled", True)),
            title_label=str(sp.get("title", "")),
        )
        results.append({"spec": sp, "result": res})
        print(
            f"[VIDEO {i}/{len(specs)}] {out_mp4.name} strict={res['strict_success']} "
            f"frames={res['frames']} depth={res.get('depth_end_mm')}",
            flush=True,
        )

    out_sum = _resolve(args.out_summary)
    out_sum.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_sum.with_name(f"{out_sum.stem}.{os.getpid()}.tmp{out_sum.suffix}")
    try:
        tmp.write_text(json.dumps(results, indent=2), encoding="utf-8")
        os.replace(tmp, out_sum)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    print(f"All {len(results)} 1080p videos recorded -> {out_sum}", flush=True)


if __name__ == "__main__":
    main()
