# DreamIn v2 Cleanup & Data Provenance Record

## 1. Preserved v1 Artifacts (Untouched)
- Remote v1 directory `/root/autodl-tmp/blind_insertion/` (all v1 code, `data/`, `runs/`, `results/`, reports) was **NOT modified or deleted** (verified by SHA-256 diff against `/tmp/v1_sha_before.txt`).
- Local v1 mirror `/home/qingxin/projects/dreamIn/` was **NOT modified or deleted**.
- Only `data/split.json` (locked train/dev/test grasp split), `data/wm_v1_src/*/*/grasp.json` (port insertion axis metadata), `third_party/` (ManiSkill simulator), and `egl_nvidia_icd.json` are read-only symlinked into `/root/autodl-tmp/blind_insertion_v2/`.

## 2. Aborted & Wiped Trial Run (2026-12-08 05:32–05:40 CST)
- **What was stopped and deleted**:
  - Aborted the 5-minute Stage 1 pilot started at `2026-12-08 05:32:47` (master PID `106562`) and removed all partial files under:
    - `/root/autodl-tmp/blind_insertion_v2/runs_v2_cadfree/*`
    - `/root/autodl-tmp/blind_insertion_v2/logs_v2/*`
    - `/root/autodl-tmp/blind_insertion_v2/results_v2_cadfree/closed_spiral_v2_tuned.json` (partial)
    - `/root/autodl-tmp/blind_insertion_v2/results_v2_cadfree/smoke_test*.json` (pre-run smoke logs)
    - `/tmp/dev_diag_only.json`, `/tmp/check_32_grasps.py`, `/tmp/test_analytic_standoff.py`
  - **Kept**: `/root/autodl-tmp/blind_insertion_v2/results_v2_cadfree/T_hp_nominal.json` (pure v2 fixed-grasp `-35 deg, -20 mm` one-time nominal calibration on the 32 train grasps; 0.000 mm spread across all train ports & unseen shapes).
- **Reason**: That pilot initialized Round-0 world models from the v1 offline dataset `data/merged_train_states.npz`. Per user instruction, **zero v1 rows** may enter DreamIn v2 training; the offline exploration dataset is now collected 100% from scratch under the native v2 protocol (`scripts/v2_collect_offline_wm.py` -> `data_v2/v2_train_states.npz`), and `scripts/train_cam_dyna.py` hard-rejects any non-v2 dataset (`V1 DATA GUARD`).
