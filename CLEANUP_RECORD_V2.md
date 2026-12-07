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

## 3. Legacy Naming Clarification (v1 `split.json` vs v2 Terminology)
- **What the legacy v1 fields meant**: `data/split.json` (locked in v1) stores 53 entries (32 `train`, 9 `dev`, 12 `test`) with legacy field names `"grasp"` (`A_g00`, `B_g03`, ...) and `"pitch_deg"` / `"grasp_pos_m"`. In v1, each entry defined BOTH a receptacle placement scene (`port`, `episode_seed`, `axis`) AND a distinct varied grasp angle/position.
- **What those 53 entries mean in DreamIn v2**:
  - In v2, the robot uses **ONE fixed repeatable grasp** (`pitch = -35 deg +- 2 deg`, `grasp_pos = -20 mm +- 1 mm`) across ALL episodes of ALL splits (`train`, `dev`, `dev_inj`, `test`, `test_inj`, `unseen_f`, `unseen_g`), with ONE calibrated nominal `T_hp` (`results_v2_cadfree/T_hp_nominal.json`).
  - The legacy `"pitch_deg"` and `"grasp_pos_m"` columns in `data/split.json` are **completely ignored / discarded** in every v2 script (`v2_collect_offline_wm.py`, `train_cam_dyna.py`, `tune_closed_spiral.py`, `v2_eval_cadfree.py`).
  - The 32 / 9 / 12 entries are therefore **32 train scenes / 9 dev scenes / 12 test scenes** (distinct receptacle table positions & orientations indexed by `episode_seed`), NOT 32 / 9 / 12 distinct grasps.
- **Standardized terminology going forward**:
  - Always refer to the 32 / 9 / 12 locked split entries as **桌面场景槽位 / receptacle scenes** (never "32 个握姿").
  - Reserve **握姿 (grasp)** exclusively for the single fixed repeatable grasp (`-35° ± 2°, -20 ± 1 mm`).
  - Internal JSON/NPZ schema key `"grasp"` / `"gid"` is retained solely for backward-compatible parsing of the read-only locked `data/split.json` split file, and represents the scene ID.

