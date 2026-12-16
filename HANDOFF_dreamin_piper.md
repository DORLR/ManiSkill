# HANDOFF: DreamIn v2 on the AgileX PiPER (sim-to-real version)

Written 2026-12-14 (Toronto) by the laptop session after a long design discussion with Qingxin.
Every decision below was made by Qingxin unless it is marked **PENDING**. Do not change any of them.
Anything that would change the model, its inputs/outputs, the reward, the rules, or the success
criterion beyond this document must be asked first (AskUserQuestion), not announced.

Working directory: `/mnt/storage3/qingxin/dreamin_piper` (storage2 is 100 % full; use storage3 only).
Inputs already copied to `inputs/`:

| Path | What |
|---|---|
| `inputs/maniskill_branches.bundle` | DORLR/ManiSkill branches `automate-autodl` @ ab26708 (contains `mani_skill/envs/tasks/tabletop/wminsertion_v2` and `world_model/`; this is what the AutoDL container used as `third_party/ManiSkill`), `dreamin-v2-baselines` @ 180f0cb (DreamIn v2 code = `blindins/`, `scripts/`, baselines, docs, ext patches), `dreamin-v2` @ ef46421 (older package layout, reference only). Clone with `git clone inputs/maniskill_branches.bundle -b <branch>` after `git init`; rs2 has no GitHub access. |
| `inputs/ramy_rs5_snapshot_2026-12-14/` | Read-only copy of Ramy's BRAID PiPER cell from rs5: `stacks/piper/**` (URDF/xacro, meshes, `piper_cell*.yaml`, calibration), `braid/**` (PiPER arm driver, Bota driver, force stop, skills), `braid_records/{contact_stiffness,table_force_check,free_motion_bota}_20261213/session_*/trace.jsonl`, `to_rs4.md`, `piper_lead_brief.txt`, `AGENTS.md`. |
| `inputs/my_analysis_scripts/` | Laptop analysis of Ramy's records (`realside/`, `rev_data/` = independent re-fit, `rev_plan/`, `simside/` = Franka sim force analysis). Use them to re-derive the numbers below. |
| `inputs/docs/` | DreamIn v2 paper draft (HTML) and the OLD sim2real draft (superseded by this file). |
| `/mnt/storage3/qingxin/dreamin_v2_container_backup_2026-12-13/` | Full AutoDL container backup: `blind_insertion_v2/` (data_v2, results, T_hp_nominal.json, data/cam_eps_bank.npz, runs). Read only; copy what you need. |

## 0. Hard rules (unchanged from the baseline handoff, plus new ones)

1. rs2 is Ramy's account. Never kill, pause, renice or modify any process you did not start. Never touch
   `~/.bashrc`, `~/.ssh`, `~/.npmrc`, `~/.claude`, other conda envs, `/mnt/storage2/qingxin/code/ManiSkill`
   (another project's checkout, 195 dirty files) or env `paf`.
2. **rs5 is strictly read-only** ("禁止动，只准查看"): if you ever need more from rs5, only read; never run,
   edit, start or stop anything there. Ramy's agents drive the real arm.
3. GPU: **GPU 0 only** (`CUDA_VISIBLE_DEVICES=0`). GPU 0 holds Ramy's `VLLM::EngineCore` (~14.4 GB) — never
   disturb it; keep our GPU 0 memory ≤ 60 GB. GPU 1 runs our AutoMate `wm320_v2` training (pid 3909961): do
   not touch it.
4. RAM: all our processes together inside a hard limit (`systemd-run --user --scope -p MemoryMax=48G -p
   MemorySwapMax=0 ...`). CPU ≤ 16 threads at `nice 19`. Start processes one at a time, ~1 min apart, check
   `free -g` and `nvidia-smi` first. Ask before raising any cap.
5. Disk: `/mnt/storage3` had 93 GB free on 2026-12-14. `df -h` before anything that writes > 5 GB.
6. Long jobs in tmux sessions named `qingxin-*`; check liveness by pid, never `pgrep -f`.
7. Code in a local git repo under the working directory; commit often, author `qingxin <dorl.robotics.2@gmail.com>`,
   **no Co-Authored-By / AI trailers**. No push (the laptop pushes via bundles when asked).
8. Docs and status files in English; messages to Qingxin in plain Chinese, conclusion first, every term
   explained, formulas in plain text, times in Toronto time.
9. Use mature libraries and the existing DreamIn code; hand-write only what is genuinely new.
10. Never shrink agreed work (episode counts, pool size, rounds, seeds, eval sets). If something does not fit,
    show numbers and ask.
11. Order of work (standing rule): write → multi-agent code review → fix → re-review until reviewers have no
    remaining issue → smoke → report to Qingxin → **stop**. No long run, no full collection, no training
    launch without Qingxin's explicit go.

## 1. What changes versus DreamIn v2 (Franka) — all decided

### 1.1 Robot: PiPER, strictly per piper_sdk and Ramy's cell

| Item | Value | Source |
|---|---|---|
| Model | PiPER arm + gripper + Bota MimX between flange and gripper | `stacks/piper/piper_description`, `piper_cell*.urdf.xacro`, `piper_cell_bota.yaml` |
| Control | position mode: joint targets (SDK `JointCtrl`, `MotionCtrl_2(0x01,0x01,100,0x00)`) | `braid/.../piper_arm.py`, `connections/piper_bus.py` |
| Timing | policy 20 Hz; each target linearly interpolated over 50 ms at 100 Hz (BRAID `Arm.send`); physics ≥ 100 Hz | `arm.py`, `servo_stream.py` |
| Joint limits | URDF limits, plus Bota cable: j5 ≥ −23.5°, \|j6\| ≤ 92.8° | `piper_cell_bota.yaml` |
| Tool speed cap | 18 mm/s (`max_speed_mps: 0.018`) | `piper_cell.yaml` |
| Force stop | 14.7 N (software stop; in sim: episode ends as failure if exceeded) | `piper_cell.yaml`, `force_stop.py` |
| Gripper | 69 mm max opening, 10 N per pad | `piper_cell.yaml` |

Randomised per episode, from Ramy's 2026-12-13 records (re-derive from the traces and report if your fit
disagrees; do not silently change ranges):

| Quantity | Range | Meaning |
|---|---|---|
| Transport delay | U[45, 125] ms, on top of the 50 ms interpolation | measured free-air lag 94–124 ms horizontal incl. the 50 ms interpolation; motion stands still 95–145 ms then jumps |
| Joint stick-slip | a joint moves only after its tracking error reaches ~1.5 mrad, then jumps 1.3–2.0 mrad (≈ 0.6–0.9 mm at the tool for j1–j3, 0.44–0.48 mm/mrad) | free-motion records |
| Rest error | target vs encoder at rest: median 0.41, p90 0.72, max 1.20 mm — the sim must reproduce this distribution | free-motion records |
| Axial contact stiffness k | U[3, 6] N/mm at the tool (Ramy: 8 axial presses 3.67–5.16 N/mm, mean 4.44 ± 0.53; force ≈ 3.95 N/mm × travel of the sent, delayed joint target past touch, R² 0.84) | `contact_stiffness_20261213` |
| Bota noise | σ ∈ U[0.1, 0.4] N | `table_force_check`, `piper_cell_bota.yaml` |

Rotational compliance: no real data exists. Use a wide range and state it in the report.
How compliance, delay and stick-slip are realised in PhysX (drive gains, a command queue, a joint-level
dead-band model) is your engineering choice, but it must be validated by **sim replicas of Ramy's three
recordings** (Section 4, step 1) before anything else is built on it.

### 1.2 Episode

- **No look/hover phase in sim.** The episode starts directly with the hand inside a box in frame g
  (axis 0 = insertion direction, hand pose relative to g):
  - axial x_g0 ∈ U[−35, −25] mm (true tip-to-face gap = |x_g0| − L ± 1.5 mm: C 5–15, B 7–17, A 9–19, D 11–21 mm);
  - lateral x_g1, x_g2 ∈ U[−2, +2] mm;
  - rotation 0 relative to g.
  Camera error ε on top, unchanged from v2: axial ±1.5 mm, lateral area-uniform disk r ≤ 5 mm (4-quadrant
  balanced), rotation ≤ 0.75 mm at the 17 mm lever (2.53°).
- Ports A–D (pins 16/18/20/14 mm, 0.5 mm clearance per side) as in WMInsertion-v2. Place the board where
  every start pose and the inserted pose are reachable by IK within all PiPER limits (tool straight down only
  reaches x ≈ 0.42 m); report the layout. Layout itself does not matter to the policy (it acts in g).
- Grasp: one fixed nominal grasp feasible for the PiPER gripper, small jitter (±2° pitch, ±1 mm position, as
  in v2). Report the nominal values.
- **Per-step translation command limit 0.9 mm** (= 18 mm/s × 50 ms; interpret as the norm of the 3-D
  translation change; rotation limit 0.08 per axis as before). Lead cap u_cap unchanged: U[1.25, 2.0] mm in
  training, 2.0 mm at evaluation.
- **Horizon 240 steps as a cap; the episode ends when seated**: strict pose (depth < 1.25 mm, lateral < 2 mm,
  tilt < 4°) held for 10 consecutive steps → success, terminate. 240 steps without that → failure.
- Force > 14.7 N at any step → terminate as failure (mirrors the real software stop).

### 1.3 Contact rules (identical in sim rollouts, in imagination, and on the real robot)

Symbols: F_t = force along the insertion axis (sim: PhysX contact force on the plug + Bota noise; real: Bota;
imagination: F̂_t below). z_touch = axial position where F first reached 1 N in the current approach (reset
after each retreat). Δ_t = x_t,ax − z_touch (advance since touch). "Entered" ⇔ Δ_t ≥ 2 mm.

1. **No sliding on the face:** if F_t ≥ 1 N and not entered → lateral (y, z) and rotation components of the
   action are set to 0 (axial only).
2. **Forced retreat:** if F_t ≥ 3 N and not entered → the environment overrides the action with axial
   −0.9 mm/step (lateral/rotation 0) until the axial position is ≤ z_touch − 1.5 mm; then the policy resumes.
3. Force is **only** a protection: it is NOT an input to the policy, the critic or the world model.
4. In imagination the rules use F̂_t = k_ep · u_t,ax · 1[d_t ≥ 0], where k_ep is the episode's stiffness,
   u_t,ax the axial lead (cmd − x), d_t the signed tip-to-face distance (already in the WM state).
   Log the true sim force during collection to check F̂ against it (report the agreement).
5. Data for the world model must store the **executed** (post-rule) action/command, not the policy's raw one.

### 1.4 World model and policy

- WM condition vector: **remove port one-hot and both grasp parameters** (the whole 6-D `cond` of
  `grasp_cond()` goes; the WM input becomes [x(6), face_rel(1), u_now(6)] unless the PENDING item below adds
  inputs).
- **No free-space linear law**: the WM predicts every step from the first (the existing "nogate" path,
  `cat_ar_nogate_s0` ablation, shows how).
- Policy inputs unchanged (o23 = xg, ug, da, cov; GRU hidden 192). Critic privileged state as v2 minus port/grasp
  identity if present (report what you remove).
- Everything else as DreamIn v2: offline pool size 1,280 × 120 = 153,600 steps, 18 rounds × 96 online
  episodes, WM ensemble of 5, PPO in imagination, Cont and Cat heads, 3 seeds each, same eval suites. Retrain
  from scratch (no warm start from Franka weights).

### 1.5 Offline data

Re-collect the whole offline pool in the PiPER sim. The old scripted collector sweeps and pushes on the
faceplate; it must be redesigned to obey Section 1.3 (touch → retreat → shift → touch again, no sliding),
with random offsets from the same ε distribution and starts from the Section 1.2 box. Log per-step force.

## 2. PENDING decisions (implement behind a flag; do not train until Qingxin answers)

1. **Terminal reward when the episode ends at seating.** Current reward per step:
   r = −0.05·|x_pos| − 0.025·|x_rot| + 1·[strict pose] − 0.0025·|r_pred|. With early termination the
   per-step +1 after seating disappears, so "seat earlier" earns less. Proposal: at the terminating step add
   1 × (remaining steps). Flag `--terminal_bonus remaining` (default) / `none`.
2. **Retreat penalty λ_b.** Proposal: do NOT add a new term at first (the existing −0.0025·|r_pred| contact
   term already penalises pushing into things); measure how often rule 2 fires on dev; only then decide.
   Implement the term behind `--retreat_penalty 0.0`.
3. **In-flight commands as WM input.** With 2–3 steps of delay the one-step WM state may not be Markov.
   Before changing anything, measure on smoke data the one-step WM error with and without the last 3 executed
   commands as extra input, and report both. Do not adopt it without Qingxin's yes.

## 3. Facts to keep in mind

- In v2 the plug really moved ≤ 0.33 × 2 mm = 0.66 mm per step axially (median 0.42–0.54 mm/step during the
  approach) although the command limit was 1.2 mm. Always state per-step numbers as actual motion, not
  command limit; measure the PiPER-sim actual per-step motion and re-check whether 240 steps suffice
  (v2 Cont: ~25 steps to first touch, 11–31 median search steps, ~18 steps to seat).
- v2 sim force: seating impact median ≈ 60 N (Franka, stiff), face search 4–9 N; with PiPER compliance and
  the lead cap the max force should be about k · u_cap ≤ 12 N — verify.
- Real hand-eye (wrist D405) held-out error: 2.92 mm / 0.41° (2026-12-13 calibration; the old 8.4 mm figure
  is from Nov 4 and obsolete). Real camera-on-socket error has never been measured; keep ε ranges.
- Real deployment (later, not your task): per grasp, one teach-mode insertion calibrates the hand pose relative
  to the camera's socket estimate; it only builds g and never enters the method.

## 4. Work plan and stop point

1. Set up: clone branches from the bundle into the working dir, make an own env (copy of the container's
   `wmins` recipe: torch for Blackwell CUDA ≥ 12.8, sapien 3.0.0b1, mani_skill from the cloned
   `automate-autodl`). Do not modify `paf`.
2. PiPER sim + controller model. **Validation gate**, sim replicas of Ramy's recordings, compared in a table
   with the real numbers: (a) axial press on a rigid surface → k and R² of force vs target travel; (b) free
   motion at ~6 mm/s → lag, stand-still time, jump sizes; (c) rest error distribution; (d) actual per-step
   motion under the 0.9 mm command limit. Stop and report if any is far off.
3. Rules (1.3), episode (1.2), WM/policy changes (1.4), collector (1.5), pending flags (2).
4. Multi-agent review: independent reviewers (spec fidelity line by line against this file; fidelity to the
   original DreamIn v2 code for everything that should be unchanged, with a provenance table; physics vs
   Ramy's data; sim/imagination/real rule parity and privileged-information leaks) + a referee. Fix, re-review
   until clean.
5. Smoke on GPU 0: a few collector episodes, short WM training, one short PPO round in imagination, a few eval
   episodes; report rule-fire rates, F̂-vs-true-force agreement, per-step motion, memory/GPU use.
6. Report to Qingxin (Chinese, tables) with the pending questions, then **stop**.

Status file: `STATUS_dreamin_piper.md` in the working directory, updated at each step.

## 5. Launch authorisation (Qingxin, 2026-12-14 ~23:55 Toronto) — replaces the stop point of Section 4 step 6

"你审核过试跑完你直接运行，如果没有重要的事情就不用报告了，你就直接开始"

1. After the multi-agent review loop is clean and the smoke run passes, **launch the full pipeline directly**
   (offline pool collection 153,600 steps → Stage 1/2 training: Cont and Cat, 3 seeds each, 18 rounds × 96 online
   episodes → dev selection → final evaluation on the same suites as v2). Do not wait for Qingxin.
2. Pending items of Section 2 take these defaults: terminal bonus = remaining steps (`--terminal_bonus remaining`);
   retreat penalty 0.0 (log how often rule 2 fires); WM input unchanged (no in-flight commands) — but measure the
   one-step WM error with vs without the last 3 executed commands in the smoke run; if the gap is large (say the
   error with them is < 0.7× the error without), that IS important: stop before the full launch and ask.
3. Report to Qingxin (AskUserQuestion or a clear message on screen) only for important things: a hard rule would be
   broken; a validation number is far off; a model / reward / rule change seems needed; a run crashes twice or shows
   confirmed harm; any conflict with other people's processes or resources. Otherwise just keep STATUS current.
4. The full run is long. Keep yourself awake: run jobs in tmux `qingxin-*`, and use a background watcher (by pid, not
   pgrep -f) that wakes you on job exit; check periodic dev evaluations; stop early only on confirmed harm.
5. Same resource caps as Section 0 (GPU 0 only, ≤ 60 GB there; ≤ 48 GB RAM hard limit; ≤ 16 threads, nice 19;
   storage3, check df). Ask before raising them.
6. When the final evaluation is done, write the results report (English file + Chinese summary on screen) and stop.

## 6. Work in parallel with sub-agents (Qingxin, 2026-12-15 ~00:10 Toronto)

"你最好干活也是几个智能体吧分工做了，一个智能体聚合，最后多智能体审核，加快开发进度"

1. You are the integrator. Split the remaining development (Section 4 step 3) into independent pieces with clear
   interfaces, e.g. (a) episode + contact-rule module in the sim, (b) the same rules + F̂ inside imagination and the
   terminal-bonus / termination logic in the learning code, (c) WM / critic input changes (cond removal, nogate),
   (d) the rule-obeying offline collector + force logging, (e) smoke and calibration scripts.
2. Run them as parallel sub-agents (Agent tool), each in its own git worktree or on disjoint files, each given the
   relevant handoff sections, the interface it must meet, and the hard rules of Section 0 (no touching others'
   processes, GPU 0 only, storage3 only, resource caps count for all sub-agents together, no model/reward/rule
   change beyond this file).
3. You merge, resolve conflicts, run the unit checks, then the multi-agent review (independent reviewers + referee,
   Section 4 step 4) on the merged code; fix → re-review until clean; then smoke; then Section 5.

## 7. Force inside imagination: new formula + acceptance check (Qingxin, 2026-12-15 ~00:40 Toronto) — replaces rule 4 of Section 1.3

Reason: the validation gate showed the visible lead u = cmd − reading barely tracks force on the PiPER (R² 0.11 real,
0.14 sim), so F̂ = k·u_ax·1[d ≥ 0] under-predicts. Force tracks the travel of the command past the touch point
(R² 0.84 real, 0.86 sim).

1. In imagination: **F̂_t = k_ep · max(0, c_t,ax − z_face) · 1[not entered]**, where c_t,ax is the axial command
   (same frame as x), z_face is the axial command/pose value at which the pin tips reach the faceplate (x_ax = −L,
   i.e. c_ax − z_face = c_ax + L in the H* frame), k_ep the episode stiffness, "entered" as in Section 1.3. Still a
   formula outside all networks; force is still not an input or output of the WM, policy or critic.
2. Acceptance check in the smoke run (sim rollouts, same steps): decide each rule from the true sim force and from F̂.
   For rule 2 (retreat) and rule 1 (no-slide) separately: recall = share of true-force firing steps where F̂ also fires,
   precision = share of F̂ firing steps where the true force also fires. Pass if both ≥ 0.8 for both rules. Report the
   four numbers in STATUS. Expected bias: F̂ fires ~1–2 steps earlier than the true force (delay); count a fire within
   ±2 steps as matched and report the exact-step numbers too.
3. If it fails: stop before the full launch and ask Qingxin. The fallback (needs her yes) is a force output head on the
   WM trained on the logged sim force.

### 7.4 Correction (Qingxin, 2026-12-15 ~01:15 Toronto): blocking position switches by alignment
F̂_t = k_ep · max(0, c_t,ax − z_block) · 1[not entered]. z_block = the faceplate (x_ax = −L) when the pins are NOT
aligned with their holes; the seated bottom (x_ax = 0) when they are. "Aligned" is checked **per pin**, using the
port's pin layout (privileged, available in imagination): every pin's lateral offset from its own hole, including the
offset caused by rotation about the insertion axis and by tilt, must be within the 0.5 mm clearance (the per-pin check
is used only inside this imagination formula). Still a formula outside all networks; the ≥ 0.8 precision/recall
acceptance check of 7.2 is unchanged.

### 7.5 "Entered" near the seated pose (Qingxin, 2026-12-15 ~01:30 Toronto)
Problem found by the agent: an aligned plug slides to the bottom with ~0 N; pushing at the bottom raises the force, the
rules took that as a first face touch and the 3 N retreat pulled the plug out every ~8 steps, so 10 held steps never
happened. Rule change: "entered" is ALSO true when the policy-visible axial position x_g,ax ≥ −6 mm (face contacts
always happen at x_g,ax ≤ −12.5 mm: shortest pin 14 mm minus 1.5 mm axial camera error). When entered, rules 1 and 2
are off; only the 14.7 N stop remains. This uses only x_g, so it is identical in sim, imagination and on the real robot.
(A geometric "tips ≥ 2 mm past the face" criterion was considered and dropped: it needs the true pose.)

### 7.6 Three rule fixes from the agent's tests (Qingxin, 2026-12-15 ~02:00 Toronto)
A. Alignment for F̂ is judged once, when the pin tips cross the face plane from outside, and locked until the tips are
   back outside the face (readings-based x is 0.5–0.7 mm off laterally inside the hole). Imagination-only.
B. The 14.7 N stop in imagination uses k_ep · max(0, c_ax − z_block) WITHOUT the "not entered" factor (seated over-push
   fails as in sim). Rules 1 and 2 keep the factor.
C. z_touch is set only when two consecutive control-step readings are ≥ 1 N (position of the first); rule 2 (≥ 3 N
   retreat) still fires on a single reading. Identical in sim, imagination and real.

### 7.7 Alignment tolerance in F̂ (Qingxin, 2026-12-15 ~02:30 Toronto)
Per-pin alignment tolerance inside F̂ = 0.8 mm (0.5 mm clearance + ~0.3 mm reading error). Chosen on the agent's first
check (0.5 mm: rule 2 R/P 0.96/0.63 fail; 0.8 mm: 0.88/0.97 and rule 1 0.90/0.99 pass). Because it was picked on that
data, the smoke re-check must use fresh data (new collector episodes + the policy's own trajectories); pass = recall and
precision ≥ 0.8 for both rules within ±2 steps; otherwise stop and ask.

## 8. Finish in one go (Qingxin, 2026-12-15 ~02:35 Toronto): "你一口气做完吧，审核完，然后告诉我你改了什么"

1. Stop asking about tuning-level choices. For thresholds, tolerances and formula details of the rules / F̂, pick the
   option your own measurements support (as you have been recommending), log each such decision with its numbers in
   `notes/DECISIONS_auto.md`, and keep going. Still stop and ask only for: a hard rule of Section 0; a method-level
   change (new network input/output, e.g. the WM force head; a reward term change; a success-criterion change); or a
   failed acceptance check that no tuning-level choice fixes.
2. Finish development, then the multi-agent review loop until clean.
3. Right after the review is clean, write `notes/CHANGES_after_review.md`: a complete list of every change versus DreamIn
   v2 (code, env, rules, reward, WM / policy / critic inputs and outputs, data, training settings), each with the reason
   and the file(s); plus every review finding and how it was fixed. Then print the line `CHANGE REPORT READY` on screen.
4. Then continue with the smoke run and Section 5 (launch) without waiting.

### 8.1 Review questions 1-4 (Qingxin chose the agent's four recommendations, 2026-12-15 Toronto)
1. Critic keeps fr (pin length is recoverable as fr − x); state it honestly in STATUS and the change report.
2. Terminal bonus stays "remaining steps"; report the critic's explained variance in the smoke run; ask if clearly poor.
3. No force-stop penalty yet; smoke gate: force-stop rate ≈ 0 in imagination, sim and evaluation; if clearly > 0, stop
   and ask (candidate fix: terminal r_t/(1−γ)).
4. Delay stays U[0,40] ms; document that the sim is 15–55 ms slower than the real arm along the 45° insertion axis.

## 9. SIMPLIFIED DESIGN (Qingxin, 2026-12-15 Toronto) — supersedes 1.3, 2.1, 2.2, 5.2 (bonus/penalty defaults), 7, 7.4–7.7, 8.1 items 2–3

Qingxin: "我特别反感你加了一堆补丁 ... 堆砌了一堆废物让系统看起来不够美观简洁". Root cause: hand-coded force rules
running inside an imagination that has no force, patched again and again. New design, as small as possible:

### 9.1 Two rules only (identical in sim, imagination and on the robot)
F_t = axial force at the end of step t (sim / robot: Bota axial reading at the last tick; imagination: WM output + noise).
- R1: F_t ≥ 1 N → the lateral and rotation components of the next action are set to 0 (axial only).
- R2: F_t ≥ 3 N → the next actions are replaced by (−0.9, 0, 0, 0, 0, 0) mm until the axial position is 1.5 mm behind
  the axial position at which R2 fired; then the policy resumes. No new R2 trigger while retreating.
No z_touch, no "entered", no alignment test, no consecutive-reading filter, no x_g threshold.

### 9.2 Episode end and reward
- Success: the strict pose (depth < 1.25 mm, lateral < 2 mm, tilt < 4°, true pose) at the end of a step → terminate.
  No 10-step hold.
- Force stop: sim/robot any tick |F_ax| or |F_lat| > 14.7 N; imagination predicted F > 14.7 N → terminate (failure).
  If both happen on one step, failure.
- Terminal step reward = r_T / (1 − γ), where r_T is the ordinary per-step reward of that step (v2 formula; it already
  contains +1 when strict). This treats the end as an absorbing state; one formula for success and force stop. No
  "remaining steps" bonus, no retreat penalty term. Time-limit truncation at 240 bootstraps as in v2.

### 9.3 World model: one extra output
- Input unchanged (13-D: x, face_rel, u_now). Outputs: dx (as now) + F_{t+1}, the noise-free axial contact force at the end
  of the step. Cont: one more regression output in the same MSE head (force normalised). Cat: one small regression
  output on the shared trunk (MSE), dx head unchanged. Train on the logged sim force.
- In imagination: use the same ensemble member choice as for dx (Cont TS1 member; Cat member mean), add N(0, σ_ep²)
  Bota noise, then apply R1/R2/force stop exactly as in sim.
- Delete: F_hat formula, per-pin alignment, latch, 0.8 mm tolerance, imagined-stop formula and their flags/tests.

### 9.4 Everything else unchanged
PiPER cell and randomisation (delay U[0,40] ms etc.), start box, 0.9 mm limit, WM/critic/policy inputs (Section 4 of the
change report), pool size, 7 runs × 18 rounds, eval suites. Data: re-collect under the two rules (smoke data from the old
rules is not reused for training).

### 9.5 Acceptance in the smoke run (fresh data, collector episodes + the policy's own trajectories)
- WM force: for R1 and R2 separately, firing from the WM-predicted force (one-step, given the true state, with noise)
  vs from the true reading: recall and precision ≥ 0.8 (±2 steps), exact-step numbers also reported.
- Force-stop rate ≈ 0 in imagination, sim online and evaluation; critic explained variance reported.
- **If anything fails: do not add a patch.** Stop, write the root cause, and ask Qingxin.

### 9.6 Process
Implement with sub-agents (Section 6), delete the obsolete code instead of leaving flags, multi-agent review until clean,
update notes/CHANGES_after_review.md (final, including what was deleted), then smoke. If the 9.5 gates pass, Section 5
(launch without waiting) applies again.

### 9.7 Policy input: pose + GRU (Qingxin, 2026-12-15 Toronto)
Policy observation = x_g only (6 numbers: pose of the plug relative to the goal, in the goal frame, as already
computed for o23). Drop the other 17 numbers of o23 (commanded pose, last executed action, and the rest). Keep the GRU
(192) and the action output (3 translation + 3 rotation, same limits). Observation normalisation as v2 over the 6 dims.
Critic unchanged (privileged, training only). WM unchanged. Delete the dropped-feature code paths rather than flagging
them. Record in CHANGES_after_review.md. Smoke training may start now.

### 9.8 Review answers (Qingxin, 2026-12-15 Toronto)
1. Success stays judged on the TRUE plug pose in sim and evaluation (imagination necessarily uses the WM-predicted
   encoder pose); the smoke run and training telemetry report how often true-pose and encoder-pose strict disagree.
2. On a force-stop terminal step, r_T excludes the strict +1 term (other v2 terms unchanged), still divided by (1 − γ).
3. Process from now on: review questions whose answer only makes the code match the agreed design (Section 9) or is a
   reporting choice are decided by the agent (conservative option), logged in notes/DECISIONS_auto.md and the change
   report. Stop and ask only if a 9.5 gate fails or a change would alter the design itself (rules, reward formula,
   network inputs/outputs).

## 10. NO HAND-WRITTEN RULES (Qingxin, 2026-12-15 Toronto) — supersedes 1.3, 7.x, 9.1, the rule parts of 9.2/9.3/9.5, 9.8
Qingxin: "手写规则一律不接受". The two pending smoke-gate questions (force-rule agreement, lateral force stop) are void.

### 10.1 Environment
- No contact rules anywhere (sim, imagination, robot). The executed action is the policy action after the 0.9 mm
  per-step translation limit (action range, unchanged). Delete contact_rules.py and every R1/R2 path, flag and test.
- Force stop is the environment's own (Ramy's cell): sim stops when any 100 Hz tick has |F_ax| or |F_lat| > 14.7 N
  (unchanged) → terminate, failure. Imagination: predicted F_{t+1} > 14.7 N → terminate, failure.
- Success as 9.2 (strict pose at the end of a step → terminate; both on one step → failure, r_T without the +1).

### 10.2 Reward (Qingxin chose "by reward" over rules)
r_t = r_t(v2) − c · F_t,  F_t = |F| = magnitude of the noise-free contact force vector at the end of step t (sim: true
contact force; imagination: WM prediction), c = 0.02 per N (3 N costs 0.06 per step ≈ the v2 position term at 1.2 mm;
14.7 N costs 0.29). Terminal step: r_T / (1 − γ) as 9.2, with the force term included. Time-limit truncation bootstraps.

### 10.3 World model
Force output target changes from axial force to |F| (noise-free vector magnitude). Everything else as 9.3/9.7.

### 10.4 Data
Re-collect the offline pool without rules (collector primitives may still press, back off and shift as scripted motions;
same size and mix as before unless the rules removal makes a primitive meaningless — then log the change).

### 10.5 Smoke gates (fresh data)
- Force-stop rate: imagination vs sim online vs eval reported; sim/eval ≈ 0 and imagination within a factor of 2 of sim.
- WM |F| prediction: RMSE on contact steps and the 14.7 N stop agreement (recall/precision ±2 steps) reported.
- Report (no gate): critic explained variance; per contact step mean |F|; lateral travel while |F| ≥ 1 N (sliding).
- If a gate fails: no patch, no rule. Stop and ask with the root cause.
Then multi-agent review → CHANGES_after_review.md (incl. deletions) → smoke → launch (Section 5) if the gates pass.

## 11. OVERNIGHT MODE (Qingxin, 2026-12-15 ~01:30 Toronto; her laptop and Claude relay are OFF until morning)
Nobody can answer questions until ~09:00 Toronto. Do NOT use AskUserQuestion and do not wait for answers.
1. Implement Section 10, multi-agent review until clean, smoke (short), then LAUNCH the full training (Section 5 scale)
   tonight on GPU 0 without waiting. Hard rules of Section 0 still apply (GPU 0 only, never touch others' processes,
   memory cap, storage3 only).
2. The 10.5 gates no longer block the launch. Launch unless the code is broken (crash, NaN, an episode never
   terminates, force-stop rate > 10 % in sim online). Record every gate number in the morning report.
3. Any question: pick the option that keeps Section 10 as written (no rules, no patches, no extra inputs), log it in
   notes/DECISIONS_auto.md and the morning report, and continue.
4. If something breaks after launch: fix only real bugs (log them), restart the affected run; never change the design.
5. By 08:30 Toronto write notes/MORNING_REPORT.md (English): what was done, gate numbers, runs launched (PIDs, paths,
   progress, ETA in Toronto time), first learning-curve numbers (success rate on dev, force-stop rate, mean contact |F|,
   sliding), bugs fixed, decisions taken, open questions for Qingxin. Commit everything.

## 12. POLICY GETS THE FORCE READING (Qingxin, 2026-12-15 ~02:00 Toronto) — amends 9.7 and Section 10
Reason (smoke of Section 10): with no rules, no force input, no port info and the hidden compliance (encoder pose keeps
advancing when the plug is blocked) the policy cannot sense contact at all: Cont online success 5 % -> 0 -> 0 while the
force-stop rate fell 95 % -> 25 % -> 3 % (it learned to stay off the board); Cat force-stop 100 % -> 83 %.
Giving force only to the WM or the critic does not help: the policy still cannot tell "pressing" from "free".
- Policy observation per step = [x_g (6), F_obs (1)], GRU 192 unchanged, action output unchanged.
  F_obs = magnitude of the noisy Bota force vector at the last tick of the step (sim and robot: |F_true + n|,
  n ~ N(0, σ_ep² I3) as in the cell; imagination: |F̂·e_ax + n| with F̂ = the WM's predicted noise-free |F| and the same
  noise model, e_ax = insertion axis). Normalise with the WM force scale. Same definition everywhere.
- Force is a sensor input, NOT a rule: no thresholds, no overrides. Section 10 otherwise unchanged (reward −0.02·|F|,
  cell 14.7 N stop, WM outputs dx + |F|, critic unchanged).
- Stop the Section 10 extended smoke (it answered the question). Implement, multi-agent review until clean, smoke
  (≥ 4 rounds Cont and Cat: report online success, force-stop rate, mean contact |F|, sliding, imagined-vs-sim stop
  agreement, critic explained variance per round), then launch the full training per Section 5 if the code is not
  broken (Section 11 items 2–4 still apply; Qingxin is awake again, ask only for design changes).

### 12.1 FULL 6-AXIS WRENCH instead of |F| (Qingxin, 2026-12-15 Toronto) — replaces the F_obs definition of Section 12
Reason: |F| only says "touching or not"; the direction to the hole is in the force direction and mostly in the torque
(pins partly on the face, partly over the hole).
- Policy observation = [x_g (6), W_obs (6)], W = Bota wrench (Fx, Fy, Fz, Mx, My, Mz) in the tool (sensor) frame at the
  last tick of the step. GRU 192 and action output unchanged. Per-channel normalisation (scales from the offline pool).
- Sim / robot: W_obs = W_true + b_ep + n_t. n_t ~ N(0, diag(σ_F²·I3, σ_M²·I3)) per tick (σ_F as the cell, U[0.1,0.4] N);
  b_ep = per-episode constant sensor offset, force U[−0.41, 0.41] N per axis (Ramy's measured offsets). Take σ_M and the
  torque offset range from Ramy's records/cell config; if absent use σ_M = σ_F × 0.02 m and offset 0, and log it.
- WM: force output becomes the noise-free wrench (6) in the same frame, replacing |F|; WM outputs dx (6) + W (6).
  Imagination: W_obs = Ŵ + b_ep + n_t with the same noise model.
- Stops (environment facts of Ramy's cell): force stop as before (any tick |F_ax| or |F_lat| > 14.7 N) PLUS the cell's
  torque stop (1.91 N·m, as in the cell config) in sim and imagination (imagination uses Ŵ). Terminate, failure.
- Reward unchanged: −0.02·|F| with |F| = magnitude of the noise-free force part.
- Still a sensor input only: no thresholds on W anywhere except the cell's own stops.
- Smoke additionally reports per-channel WM wrench RMSE on contact steps and the torque-stop rate.

## 13. WM PREDICTS THE PER-STEP PEAK FORCE (Qingxin, 2026-12-15 ~11:00 Toronto) — amends 12.1 stops
Reason (MORNING_REPORT): 41–78 % of test episodes end in the axial 14.7 N cell stop; imagination almost never predicts
it (one-step stop recall 0–7 %) because the cell checks every 100 Hz tick of the noisy reading while imagination checks
the end-of-step noise-free force. The press-16 pool did not fix it, so the definitions must match.
- WM gets ONE extra output: p_t = max over the 5 ticks of step t of max(|F_ax|, |F_lat|) of the noise-free contact force
  in the sensor frame (the quantity the cell stop tests, before noise). Logged in sim and in the pool; same MSE head
  (Cont) / same regression head as the wrench (Cat).
- Imagination stop: max_k (p̂_t + n_k) > 14.7 N, k = 1..5, n_k drawn from the same per-tick force noise model (σ_ep, plus
  the per-episode offset on that axis). Torque stop unchanged. Nothing else changes: policy input [x_g, W_obs],
  reward −0.02·|F|, the end-of-step wrench output, critic, sizes.
- No margin, no rule, no extra term.
- Rerun the full Section 5 pipeline (7 runs × 18 rounds, dev sweep, selection, final eval) on the normal pool, with a
  fresh pool collected under the new logging. Short review and a 2-round smoke first. Report every round: success,
  force stop (sim vs imagination), one-step stop recall/precision (exact and ±2), mean contact |F|, sliding, critic EV.
  Write notes/REPORT_s13.md when done. Fix problems yourself (Section 11 items 3–4); ask only for design changes.

## 14. FORCE-STOP PENALTY (Qingxin, 2026-12-15 ~12:40 Toronto) — amends the terminal reward of 9.2 / 10.2
Reason (Section 13 runs, rounds 9–12): imagination now matches the sim on stops (Cont 30 % vs 36 %), but the policy still
presses into the stop (Cat: imagined stops 77 %, sim 94–97 %; success 3–7 %; Cont 21–24 %). With the absorbing terminal
r_T/(1−γ), a stop at the face is worth ≈ −1.1·100 = −110, the same as failing slowly (≈ −1.1/(1−γ)), so the stop costs
nothing extra.
- Cell stop (force or torque; sim and imagination) terminal reward:  r_T/(1−γ) − 1/(1−γ)   (= r_T/(1−γ) − 100 at γ = 0.99),
  i.e. the stopped state is worth one more unit per step less than being stuck there. Success terminal and time-limit
  truncation unchanged. Nothing else changes (Sections 12.1, 13, 13.1, pool, sizes, 32 threads).
- STOP the three Section 13 runs now (our own processes only), keep their logs/results as "s13_nopenalty" for comparison.
- Rerun from scratch: cont_mse_s0, cat_ar_mp03_s0, cat_ar_mp15_s0 together, then dev selection and final eval.
  Report per round as before in notes/REPORT_s14.md. Fix problems yourself; ask only for design changes.

### 14.1 DROP THE PEAK OUTPUT (Qingxin, 2026-12-15 ~12:55 Toronto) — supersedes Section 13's extra output
Qingxin: input the force, predict the force; no separate peak. Data (press-16 pool, 31,808 contact rows): peak − end-of-step
force median 0 N, p90 2.0 N; of 400 steps with peak > 14.7 N, 348 also have end-of-step force > 14.7 N. The stop-recall gain
of 13.1 came from the W_obs_t input, not the peak.
- WM: input [x, face_rel, u_now, W_obs_t] (19-D, as 13.1); output dx (6) + next wrench W (6). No peak output.
- Imagined cell stop = the imagined READING crosses the cell limits: W_obs_next = Ŵ + b_ep + n (the same reading the
  policy sees) with |F_ax| or |F_lat| > 14.7 N, or a torque component > 1.91 N·m (as in the cell config).
- Everything else as Section 14 (stop terminal r_T/(1−γ) − 1/(1−γ)), pool unchanged (no re-collection needed).
- Stop the Section 14 rerun that just started, implement, quick offline check (stop recall/precision ±2 steps on the check
  pool, report next to the peak version's 0.79/0.78 Cont, 0.78/0.86 Cat), then rerun the 3 runs from scratch. REPORT_s14.md.

### 14.2 EXTRA RUN: 4x PPO per round (Qingxin, 2026-12-15 ~13:35 Toronto)
Evidence the policy is under-trained per round (Section 14.1 Cont rounds 0–6): PPO KL 0.003–0.006, clip fraction 2–7 %,
policy std rising 0.226 → 0.250, imagined success at round 5 only 9 % (≈ sim 12.5 %).
- Add ONE extra run beside the three running ones (do not touch them): cont_mse_s0 with --ppo-iters 48 (instead of 12),
  everything else identical to Section 14.1 (same pool, seed, design, 18 rounds × 96 episodes). Name x_cont_mse_s0_ppo48.
- Share the 32-thread budget (total stays ≤ 32). Then its own dev selection and final eval like the others.
- Report it next to cont_mse_s0 per round (success, sim/imagined stops, imagined success, PPO KL, policy std) in
  REPORT_s14.md.

## 15. Online WM training follows the newest data + PPO 48 (Qingxin 2026-12-15 16:40)

Evidence: final 14.3 locked test (n = 180): Cont ppo48 57.2 %, Cont 41.7 %, Cat mp03 21.1 %. DIAG_stop_gap.md: on the
policy's own states the WM under-predicts |F| at real stop steps by 1.8 N (0.5 N on the scripted pool), and the
ensemble spread barely rises there, so the "epistemic" (disagreement-prioritised) slice of the WM batch does not pick
these states. The newest round's transitions are ~14k of up to 220k rows in the online bank, i.e. ~0.6 % of a
uniform draw.

Changes (nothing else changes):
1. PPO iterations per round: 12 -> 48 for every run (as x_cont_mse_s0_ppo48).
2. WM batch of size B on online rounds, per member:
   old: 0.40 B offline (quad_balance) + 0.25 B online face_strata + 0.25 B online epistemic + rest online uniform
   new: 0.40 B offline (quad_balance) + 0.25 B online face_strata + 0.25 B NEWEST-ROUND uniform + rest online uniform
   where NEWEST-ROUND = the transitions collected by collect_online_real_round in the current round (the 96 episodes
   just added, before this round's WM update). The epistemic slice is removed (measured not to target the gap).
   Round 0 (offline only) unchanged.
3. Logging per round (before the WM update): on the newest round's rows, contact-step and stop-step |F| residual
   (|F_true| - |F_hat|, member mean) - so we can see whether the gap shrinks round by round.

Runs (seed 0, from scratch, same pipeline as 14.3: dev selection + final eval on test / test_inj / unseen_f /
unseen_g): cont_mse_s0, cat_ar_mp03_s0, cat_ar_mp15_s0. 32-thread cap, GPU 0, memory caps as before. Review the code
change (multi-agent review until clean), smoke, then launch without asking. Report in notes/REPORT_s15.md next to the
14.3 numbers (ppo48 57.2 % is the reference for Cont). If a gate fails: stop and ask, no patches.

---

## 16. Reward without the lateral term: depth + entry stage (Qingxin, 2026-12-15 18:30 Toronto) — PREPARE ONLY, DO NOT LAUNCH

**Why.** `notes/DIAG_timeouts.md`: all 30 time-outs press on the board face 3–7 mm beside the hole. The user's
decision: the reward must not contain a lateral term at all. Progress is (i) getting the pins into the hole mouth and
(ii) depth.

**Symbols.** d = depth left in mm (x[0], true relative pose; d = L when the pin tips touch the face), L = pin length
in mm (`pin_mm`), tilt = |x[3:]| (unchanged units), F = force magnitude as used today.

**Today (core.reward + trainer):**
r = −0.05·√(d² + lat²) − 0.025·tilt + 1·[success] − 0.0025·|r_pred| − 0.02·|F|

**New:**
r = −w_d·|d| + b_in·[d < L − δ_in] − 0.025·tilt + 1·[success] − 0.0025·|r_pred| − 0.02·|F|
- w_d = 0.05 (same weight as before, now on depth only; no lateral anywhere in the reward).
- Entry stage: b_in = 0.25 per step while the pin tips are at least δ_in = 1.0 mm past the face.
- b_in and δ_in are PROVISIONAL (waiting for the user's confirmation). Make w_d, b_in, δ_in fields of `RewardCfg`,
  with a switch that keeps the old reward bit-identical when off (default off), so old runs still reproduce.
- Success criterion, terminal values (success r_T/(1−γ), cell stop r_T/(1−γ) − 1/(1−γ)), force cost, stop rule,
  everything else: unchanged. The success criterion still checks lateral < 2 mm; that is the criterion, not the reward.

**Scope.** One change only. Base = Section 15 Cont (PPO 48, newest-round WM slice). Apply the same reward wherever the
reward is computed (imagination, real-episode return/value targets, logging). Check there is no second copy.

**Do now:** implement → multi-agent review against this section → tests → smoke (Cont, 2 rounds, ≤ 4 CPU threads so
the running Section 15 runs are not slowed). Add to the per-round log: share of real episodes that ever reached the
entry stage, and time-out share. Then STOP and report in the tmux pane; do not launch the full run until told.

**Planned run (after confirmation):** `cont_mse_s0` from scratch as `runs_piper_s16`, same pipeline (dev selection +
final evaluation), compared with Section 15 Cont s0 and the 57.2 % reference. Report `notes/REPORT_s16.md` with the
outcome split (success / force stop / time-out) per goal-estimate-error bin, as in DIAG_timeouts.

### 16-R. REVISION of Section 16 (2026-12-15 18:35 Toronto) — this replaces the reward formula above

The user's meaning was misread above. There is NO entry bonus b_in. The reward is: **error to the insertion pose +
depth**. The insertion pose P_in is the aligned pose at the hole mouth with the pin tips just inside.

Symbols: d = depth left (mm), lat = lateral offset from the hole axis (mm), L = pin length (mm), d_in = depth left at
the insertion pose.

e_in = √( max(d − d_in, 0)² + lat² )      (position error to P_in; its axial part stops counting once the tips are in)
r = −w_e·e_in − w_d·d − 0.025·tilt + 1·[success] − 0.0025·|r_pred| − 0.02·|F|

- w_e = 0.05, w_d = 0.05. tilt, success, r_pred, force terms and all terminal values: unchanged.
- d_in is a config field. Provisional default d_in = L − 1.0 mm (tips 1 mm inside). The alternative the user may pick
  is d_in = L / 2 ("half inserted"). Implement both as one field `entry_depth` in {"tips_1mm", "half"}.
- Check on the face (L = 16, lat = 4): old reward −0.82, sideways 1 mm gains 0.012; new reward −1.01, sideways 1 mm
  gains ≈ 0.05. Put this as a unit test.
- Everything else in Section 16 stands (switch that keeps the old reward bit-identical, one change, per-round log of
  entry share and time-out share).

## 17. Sim arm response from the real PiPER (Qingxin, 2026-12-15 18:35 Toronto)

**Why.** Real free-space measurements on rs5 (same control as the sim: 20 Hz absolute tool targets, ≤ 0.9 mm per
step, braid `cartesian_command` → joint targets → PiPER firmware MOVE J). The arm does not track small steps; the sim
does. Traces: `data/real_probe_2026-12-15/runs/*/data.npz` (+ `summary.json`; array layout in
`piper_latency_probe.py`: cmd = [t, stamp, k, offset, target xyz], pose = [t, plant_t, xyz, quat wxyz],
joint = [t, plant_t, q1..q6, target1..6], jcmd = [t, stamp, q1..q6], wrench = [t, plant_t, F xyz, M xyz, valid]).
Pose/joint readback is 30 Hz, so delays are ± 33 ms.

**Measured (centre pose, joints [0, 1.40, −1.10, 0, 0.90, 0]):**
| test | real arm |
|---|---|
| single 0.5 mm step (−tool_z) | no motion at all (joint targets changed ≤ 1.83 mrad) |
| single 0.9 mm step (−tool_z), n = 26 | first motion 85–144 ms after the command; travel 0.54–0.64 mm; 0.25–0.74 mm sideways |
| single 0.9 mm step (tool_x), n = 10 | first motion 42–89 ms; travel 0.57–0.97 mm |
| 0.27° turn about tool_x / tool_y | 0.21–0.45° travel, first motion 60–119 ms, 90 % at up to 187 ms |
| 0.27° turn about tool_z | no motion |
| ramp 18 / 6 / 2 mm/s | lag 106 / 156 / 333 ms; first motion only after the command accumulated 1.1–1.8 mm; rests 0.2–0.6 mm short |
| 0.3 mm staircase, 1 s per tread | holds 2–4 treads, then jumps 0.4–1.0 mm; settled error −0.7…+0.7 mm; on reversal no motion until the command went back 1.2 mm |
Joint level: a joint moves only when its target leads its reading by about 1.5–1.9 mrad (1.54 mrad never moved,
1.75 mrad moved). The cell's own file states a per-joint floor of [2.62, 1.91, 1.84, 1.99, 2.49, 2.31] mrad (3σ).

**Change (sim physics only; no agent rule):**
1. Per-joint dead zone in the arm servo model: joint j holds while |target_j − q_j| < θ_j, and moves to its target
   once it exceeds θ_j. θ_j per joint, randomised per episode around the fitted value.
2. Command delay: replace U[0, 40] ms by a range fitted to the traces (expected roughly 40–140 ms).
3. Fit θ_j and the delay range by replaying the real command sequences (`cmd` rows) through the sim arm from the same
   joint pose and comparing with the real `pose`/`joint` rows. Acceptance table real vs sim for every row above;
   say plainly which rows the model does not reproduce. Keep the fit simple; no extra mechanisms unless a row fails
   badly, and then stop and report instead of patching.
4. Not measured yet, so unchanged: contact stiffness, camera goal-estimate error, force-sensor model.

**Consequences (retrain from scratch, upstream → downstream):** new sim ⇒ re-collect the scripted pool ⇒ offline WM
⇒ online rounds. Check first that the scripted pool controller still works with the dead zone (pool success and
coverage vs the old pool); report it before the long collection.

**Order of work:** (a) finish Section 16-R prepare (code, review, tests); (b) Section 17 implement + replay fit +
acceptance table + multi-agent review; (c) STOP and report both in the pane. The full pipeline (pool → WM → Cont
online with the 16-R reward, PPO 48, Section 15 WM mix, seed 0, `runs_piper_s17`) is launched only after Qingxin
confirms d_in and sees the acceptance table. Section 15 runs keep going; stay inside the 32-thread cap.

### 16-L. Decisions and launch order (Qingxin, 2026-12-15 18:50 Toronto)

1. **Cat is dropped.** Stop the two running Section 15 Cat runs (`cat_ar_mp03_s0`, `cat_ar_mp15_s0`; your own
   processes only) and note in `notes/REPORT_s15.md` that they were stopped at the user's decision, with their last
   round numbers. Section 15 Cont keeps running to the end (dev selection + final evaluation as planned).
2. **Insertion pose:** d_in = L − 1.0 mm (`entry_depth = "tips_1mm"`). Decided by default; the user accepted the
   reward and did not pick the alternative.
3. **Launch without asking again, as soon as 16-R has passed review, tests and the 2-round smoke:** Cont with the
   16-R reward on the CURRENT sim (no Section 17 change), from scratch, seeds 0, 1, 2, as `runs_piper_s16`
   (`cont_mse_s0/1/2`). Everything else as Section 15 Cont (PPO 48, newest-round WM slice). One change only: the
   reward. Same pipeline (dev selection + final evaluation). Start as many seeds as fit inside the 32-thread cap now
   and the rest when Section 15 Cont frees its workers.
4. **Rounds:** use 24 online rounds only if rounds 0–17 are then identical in schedule to an 18-round run (no
   learning-rate or other schedule tied to the total). If anything depends on the total, keep 18 and say so.
5. **Per-round log to watch:** outcome split success / force stop / time-out, share of episodes that reached the
   entry pose, and the same split per goal-estimate lateral error bin (0–2, 2–3, 3–4, 4–5 mm). `notes/REPORT_s16.md`
   compares with Section 15 Cont s0 round by round.
6. **Section 17 (sim dead zone + delay) continues in parallel as PREPARE ONLY** (implement, replay fit, acceptance
   table, review), then stop and report. Its pipeline waits for the user's camera-error measurement.
7. Not decided, do not implement: any change to how imagined stops are decided.

## 18. Bring back the per-step peak force for the stop check (Qingxin approved, 2026-12-15 19:00 Toronto)

**Why.** This restores Section 13's extra output, which 14.1 removed. Evidence since then:
- With the peak output (Section 13 runs, rounds 9–12): imagined stops 30 % vs sim 36 % for Cont.
- Without it (14.1 → Section 15): imagined stops 1–9 % vs sim 17–42 %; the stop-step force error floors at ~1.5 N.
- `DIAG_stop_gap.md`: on the policy's own states 35 % of real stops are peaks inside the step (the 14.1 pool statistic,
  348 of 400, came from scripted presses and does not hold on policy states).

**Change (exactly Section 13 + DECISIONS 31, 33; nothing new):**
- WM gets one extra output p_t = max over the 5 ticks of step t of max(|F_ax|, |F_lat|) of the noise-free force
  (the quantity the cell stop tests). Same MSE head. Label `f_peak` already in the press-16 pool and online rows.
- Imagined force stop: max_k (p̂_t + n_k) > 14.7 N, k = 1..5, same per-tick noise law as before. Torque stop unchanged
  (on the imagined reading). Stop rule itself unchanged: force over the limit.
- Unchanged: WM input [x, face_rel, u_now, W_obs_t], the 6-D end-of-step wrench output, policy input, reward force
  cost (end-of-step |F̂|), stop terminal value, everything else.

**Base and run.** Section 16-R reward + Section 15 settings + this change, Cont seed 0, from scratch, 
`runs_piper_s18/cont_mse_s0`, same pipeline. It is compared with `runs_piper_s16/cont_mse_s0` (same seed, reward
only), so the two differ in the peak output only.

**Slots (32-thread cap = three runs):** run Section 16 seeds 0 and 1 now and give the third slot to Section 18 seed 0.
Section 16 seed 2 runs when a slot frees. If seed 2 has already started, stop it (your own process) and say so.

**Before launch:** restore from the Section 13 code (git history) rather than rewriting; multi-agent review against
this section; tests; the Section 13 offline stop recall/precision check on the check pool (report next to 0.79 / 0.78);
2-round smoke. Then launch without asking. Per round report imagined vs sim stops and the stop-step error of p̂.

## 19. Old reward + peak-force output (Qingxin approved, 2026-12-15 20:30 Toronto)

**Why.** Section 15 Cont (old reward) is the best base so far (test 72.8 %). At round 12 the 16-R reward is behind it
on both seeds (0.36 / 0.30 vs 0.57). Section 18 shows the peak output cuts sim force stops (3–9 % vs 20–45 %), but it
was only tested together with the 16-R reward. This run isolates the peak output on the best base.

- **Slot:** stop `runs_piper_s16/cont_mse_s1` now (your own process; keep its logs and checkpoints, note in
  REPORT_s16.md that it was stopped at round N at the user's decision). `runs_piper_s16/cont_mse_s0` and
  `runs_piper_s18/cont_mse_s0` run to round 24 as planned. Section 16 seed 2 is cancelled.
- **Run:** `runs_piper_s19/cont_mse_s0`, from scratch, seed 0 = Section 15 Cont exactly (OLD reward, 16-R switch
  off; PPO 48; newest-round WM slice; current sim; press-16 pool) + the Section 18 peak output and peak stop test.
  One change vs Section 15: the peak output. 24 rounds, same pipeline (dev selection + final evaluation).
- **Before launch:** confirm by config diff that the only difference from Section 15 Cont s0 is the peak output (and
  the round count); no new code is needed, so no new review beyond that diff. Launch without asking.
- **Report** `notes/REPORT_s19.md`: per round vs Section 15 Cont s0: success / force stop / time-out, imagined vs sim
  stops, p̂ error at stop steps; final suites next to 72.8 / 50.6 / 54.2 / 67.4 %.

### 17-L. LAUNCH the dead-zone sim pipeline now (Qingxin, 2026-12-15 20:40 Toronto)

Every result so far (Sections 14–19, including the 72.8 %) is on the sim WITHOUT the measured dead zone. The user had
said "change it" and expects training on the changed sim; holding it for the camera-error measurement was my mistake.
The camera goal-error range stays as it is until it is measured.

1. **Slot:** stop `runs_piper_s18/cont_mse_s0` now (your own process; keep logs and checkpoints; note the round in
   REPORT_s18.md, "stopped to free the slot for Section 17"). `runs_piper_s16/cont_mse_s0` and
   `runs_piper_s19/cont_mse_s0` keep running.
2. **Sim:** `PIPER_SIM17=1` with the best fit of REPORT_s17_prepare.md (dead zone θ_j ~ U[0.7, 0.9] × cell floor,
   transport delay U[10, 30] ms, reading = true joint, i.e. the config that scored 37/58). Decided by the fit.
3. **Algorithm:** exactly Section 15 Cont (old reward, PPO 48, newest-round WM slice, NO peak output), seed 0, so the
   only change against the 72.8 % run is the sim.
4. **Pipeline, from scratch, upstream → downstream:** scripted-controller check in the new sim (pool success and
   coverage vs the old pool; if it collapses, stop and report instead of patching) → collect the pool → offline WM
   (18k steps) → online rounds (24) → dev selection → final evaluation on the locked suites, evaluated IN THE NEW SIM.
   Also evaluate the finished Section 15 r17 policy in the new sim on the same suites (no retraining), so we see what
   the dead zone alone does to the old policy. Outputs `runs_piper_s17/`, `results_piper_s17/`, `notes/REPORT_s17.md`.
5. Stay inside the 32-thread cap and GPU 0. Launch without asking again.

### 17-P. Randomisation parameters set from the real measurements (Qingxin, 2026-12-15 21:00 Toronto) — amends 17-L

The user: "set the sim env's randomisation parameters from the measured results and retrain". The pool collection
that started 20:46 used the first fit and the old sensor noise: stop it (your own process) and restart the pipeline
with the table below. Rule for a measured range: sim range = [min, max] of the measured values, widened by 25 % of
(max − min) on each side. Unmeasured parameters keep their current range; do not touch them.

| parameter | sim now | measured on the real cell (2026-12-15) | new sim range |
|---|---|---|---|
| per-joint servo dead zone θ_j | none (stick-slip reading 1.2–1.5 mrad) | replay fit of 8 probe runs | per-joint fit, see below |
| transport delay | U[0, 40] ms | replay fit: 10–30 ms | from the refit below |
| joint reading model | stick-slip | fit: reading = true joint | reading = true joint |
| force noise σ_F (one value per episode) | U[0.1, 0.4] N | per axis 0.088–0.199 N at rest, 0.094–0.292 N moving in free space (100 Hz `wrench` at "tool", 8 runs) | U[0.04, 0.34] N |
| torque noise about tool x, y | 0.038·σ_F = 0.004–0.015 N·m | 0.013–0.018 N·m | U[0.012, 0.019] N·m, drawn on its own |
| torque noise about tool z | 0.038·σ_F | 0.0017–0.0020 N·m | U[0.0016, 0.0021] N·m |
| force / torque offset b_ep | ±0.41 N, ±0.026 N·m | at rest after tare ≤ 0.05 N, 0.006 N·m (short runs only; 0.41 N is the cell file's free-motion offset over poses) | unchanged |
| k_axial, k_lateral, k_ep, k_rot | U[3, 6] N/mm, log-U[20, 200] N·m/rad | not measured with our plug and board | unchanged |
| goal-estimate error, grasp jitter, start box | as now | not measured yet | unchanged |

**Dead zone and delay refit (bounded, max 30 min, ≤ 4 threads).** The first fit used ONE scale for all joints and
missed the direction dependence (tool_x faster and overshooting, −tool_z slower and short, 0.27° about tool_z not
moving). At the centre pose tool_x is mostly joint1, −tool_z is joints 2/3/5, the tool_z turn is the wrist. So fit a
scale s_j per joint (θ_j = s_j × cell floor_j; group joints if the data cannot separate them) and the delay, by
coordinate descent on the same 58-row acceptance score. Sim range per joint = best s_j ± 0.1. Same mechanism, no new
one. If the per-joint fit does not beat 37/58, keep the first fit and say so. Report the new acceptance score and
the rows still failing in REPORT_s17.md.

**Then, without asking:** the 17-L pipeline (scripted-controller check → pool → offline WM → Section 15 Cont
algorithm seed 0, 24 rounds → dev selection → final evaluation in the new sim, plus the Section 15 r17 policy
evaluated in the new sim). The noise changes touch `sample_params` and `sample_wrench_sensor` (imagination must draw
the same law as the sim: check both places and the test that ties them).

### 17-Q. Goal-estimate error set from the real wrist camera (Qingxin, 2026-12-15 21:05 Toronto) — amends 17-P, apply BEFORE the pool is collected

The user: "the error will not be that large; find suitable image data on rs5 and measure it". Measured tonight
(read-only, from Ramy's recorded teleop session `records/teleop_spiral/session_2026-12-15_23-34-54`, 227 wrist D405
frames with depth and tool pose, Ramy's accepted hand-eye mount `stacks/calibration/output/piper/accepted.json`):

- Method: detect the printed 5x5 markers on the table board, take each marker centre in 3-D from the depth image,
  map it to the base frame with the tool pose and the camera mount. The marker does not move, so the scatter of its
  estimated position over viewpoints is the error of the chain camera + mount + arm. Frames with the tool slower than
  3 mm/s and 1 deg/s only: n = 54 estimates, 4 markers, viewpoints spread 100 x 108 x 94 mm, range 249-355 mm.
- Result, deviation from each marker's median: across the insertion axis median 1.27 mm, RMS 1.81 mm, 90 % below
  3.15 mm, 95 % below 3.81 mm, max 4.11 mm, share above 3 mm 13 %, above 5 mm 0 %; along the axis RMS 0.85 mm.
- Ramy's own calibration check (8 held-out views): wrist camera 2.92 mm 3-D RMS, 0.41 deg. Same size.
- Not in this number: a bias common to all views, the error of the port detector itself, grasp offset (the sim has
  its own grasp jitter). Frames taken while the arm moves are far worse (10 % above 5 mm): the goal is to be
  estimated with the arm still.

**Change (one law, replaces the area-uniform 5 mm disc `EPS_LAT_RADIUS_MM`):**
lateral goal error (e_y, e_z) ~ independent N(0, sigma^2), sigma = 1.5 mm, redrawn if sqrt(e_y^2 + e_z^2) > 5 mm
(the old bound stays as the cap), 4-quadrant balance kept. Why 1.5: my RMS gives sigma = 1.81 / sqrt(2) = 1.28 mm,
Ramy's gives 2.92 / sqrt(3) = 1.69 mm, 1.5 is between and reproduces the measured 13 % share above 3 mm
(exp(-9 / (2 * 1.5^2)) = 13.5 %). `EPS_AX_MM` and `EPS_ROT_MM` stay (measured along-axis 0.85 mm RMS and 0.41 deg are
inside them). Put it behind a switch that is off by default and bit-identical when off.

Use the new law everywhere in the Section 17 pipeline: pool, online episodes, imagination starts, dev selection, final
evaluation. Evaluation suites: the four suites with the new law are the main result; ALSO run the old area-uniform
5 mm `test` suite as a secondary "wide error" line so it can be compared with the 72.8 %. Evaluate the Section 15 r17
policy in the new sim under both laws as well. Then continue the 17-L/17-P pipeline without asking.

### 17-R. Withdraw 17-Q (Qingxin, 2026-12-15 21:15 Toronto)

The user rejected the 17-Q measurement: the scatter of a printed marker over viewpoints is a check of the calibration
chain (camera + mount + arm), not the accuracy of estimating the port pose. It is a lower bound only and must not set
the goal-estimate error. So:

- Main line of Section 17: goal-estimate error law back to the original area-uniform 5 mm disc (`PIPER_EPS17` off).
  Stop the pool collection started 21:04 with `PIPER_EPS17=1` (your own process), delete that partial pool, restart
  with `PIPER_SIM17=1` only. Everything else of 17-L / 17-P stays (dead zone, delay, sensor noise).
- Keep the `PIPER_EPS17` switch in the code, default off. In the final evaluation add ONE secondary line with it on,
  labelled "calibration-chain error only (lower bound, not a pose-estimate accuracy)". It is never the headline.
- A real number for the goal-estimate error is still missing. It needs the actual port estimate compared with the
  encoder pose of the seated plug. Until it exists the 5 mm disc stays.

### 17-S. Push the success rate on the dead-zone sim (Qingxin, 2026-12-15 21:25 Toronto)

The user: stop the camera-error digression ("go with our own"), start running and raise the success rate first.
Goal error stays the 5 mm disc. Facts: Section 15 r17 policy in the dead-zone sim = 67.8 % test (122/180; 46 force
stops, 12 time-outs) against 72.8 % in the old sim. Success was still rising when Section 15 stopped (r15-r17: 67,
71, 62, 66 %) and when Section 16 stopped (r22-r24: 43, 51, 57 %). So the first lever is training length.

1. `runs_piper_s17/cont_mse_s0` (started 21:21): train 40 online rounds instead of 24. If the trainer can extend a
   run, let it go on to 40; otherwise restart it now with `--rounds 40` (it has only just begun). Nothing else changes.
2. In parallel, same pool, same settings: `runs_piper_s17/cont_mse_s1` (seed 1), 40 rounds. Keep the total of our
   PiPER runs inside the 32-thread cap (Section 19 is still running); if seed 1 does not fit now, start it the moment
   Section 19 or the Section 16 dev sweep frees threads.
3. Dev selection over all rounds for each seed, final evaluation in the dead-zone sim (four suites), per-round table
   with success / force stop / time-out and the imagined stop rate. `notes/REPORT_s17.md`.
4. Section 19 (old reward + peak output, old sim) runs to its end as planned; its result decides whether the peak
   output goes onto the dead-zone sim next. Do not start that yet.

### 17-T. Force stops must not happen: two penalty variants on the dead-zone sim (Qingxin, 2026-12-15 21:35 Toronto) — amends 17-S item 2

The user: "a force stop must be punished, it must not happen". Facts (Section 15 r17 policy in the dead-zone sim,
test + unseen_g, 456 episodes): 106 force stops, 105 of them axial; median stop step 51. In the 300 successes the
largest force of the episode is 11.4 N at the median, above 12.9 N in 25 %, above 14.1 N in 10 % (limit 14.7 N); only
30 % of the successes stay below 10 N. The stop already costs r_T/(1-gamma) - 1/(1-gamma) = about -100, but in
imagination the stop fires in 1-9 % of episodes against 17-42 % in the sim (the WM under-predicts |F| at stop steps by
1.5-2 N), so the policy almost never meets the penalty while it trains.

Baseline `runs_piper_s17/cont_mse_s0` (40 rounds) stays untouched. Seed 1 of 17-S is postponed (stop it if it has
started). Instead run these two, each ONE change against the baseline, same pool, seed 0, 40 rounds, each behind a
default-off switch (bit-identical when off), usual review + smoke before launch, inside the 32-thread cap:

**A. `runs_piper_s17/stopmargin_s0` — imagined stop with the WM's measured error as margin.**
Imagined stop at step t if max over k = 1..5 of (|F^_t| + b_ep + n_k) > F_stop - m_r, with F_stop = 14.7 N (unchanged
in the sim and in every evaluation) and m_r = mean of (true |F| - predicted |F|) over the sim stop steps of round
r - 1, clipped to [0, 4] N; m_0 = the same quantity on the offline pool's stop steps. Same for the torque limit with
its own margin. Nothing else changes: no new head, no new reward term. Log m_r, imagined stop rate and sim stop rate
per round; the two rates should now agree within about 10 points.

**B. `runs_piper_s17/forcepen_s0` — reward shaping near the limit.**
Per step, in addition to the existing -w_f * |F^|: r -= 1.0 * max(0, |F^_t| - F_safe) / (F_stop - F_safe), with
F_safe = 10 N. So 0 below 10 N, -0.5 at 12.35 N, -1.0 at 14.7 N (the size of the stop cost per step). Imagined stop
rule unchanged.

Report for baseline, A and B per round: success, force stop, time-out, imagined stop rate, and the distribution of
the episode's largest force in successes. Final evaluation of each in the dead-zone sim. Whichever variant brings
the force stops down without losing successes is combined with nothing else until I say so.

### 17-U. Report at equal data, not only at 40 rounds (Qingxin, 2026-12-15 21:45 Toronto)

The user asked whether 40 rounds makes us less sample-efficient than the earlier 18-round runs. Rule for every
Section 17 run (baseline, A, B): cumulative real online steps N_r = sum over rounds 0..r of (episodes x mean_steps).
Report and select at three budgets, each with its own dev-selected checkpoint among rounds inside that budget:
(1) 18 rounds (same rounds as Sections 14-15); (2) N_r <= 414,720 real steps (the data budget agreed for all methods;
Section 15 used 225,629 steps in 18 rounds); (3) all 40 rounds. The headline is (2). Log N_r per round in the table.

### 17-V. Standing rule: measured-parameter sim only from now on (Qingxin, 2026-12-15 21:47 Toronto)

The user: "after the old-sim runs finish, everything uses the actually measured parameters". So: Section 16 seed 0
(final evaluation) and Section 19 (old sim) run to their end and are reported as old-sim reference lines. No new run,
pool, smoke result or evaluation is started on the old sim after that. Every later training, pool and evaluation
uses the measured-parameter sim (`PIPER_SIM17=1`: per-joint dead zone, fitted delay, reading = true joint, measured
sensor noise). Parameters not measured yet (contact stiffness, goal-estimate error, grasp jitter) keep their current
ranges until a measurement exists. Old-sim numbers (72.8 % and all of Sections 14-16, 19) are never the headline.

### 17-W. Variant A works on force stops: add a second seed (Qingxin, 2026-12-15 23:02 Toronto)

Read at 22:59, measured-parameter sim, seed 0, per online round (success / force stop / time-out, %):
- baseline `cont_mse_s0` r1-r14: stops 1 45 54 78 93 74 70 39 44 50 53 59 39 36; success 61 at r13-r14; imagined stop
  rate 2-11 %.
- A `stopmargin_s0` r1-r8: stops 2 1 0 0 3 0 4 2; success 17 38 42 49 45 54 61 62; time-outs 81 -> 35; imagined stop
  rate 9-13 %.
- B `forcepen_s0` r1-r9: stops 1 88 40 33 74 70 64 51 41; success 49 at r9. No effect on stops so far.

1. All three keep running to 40 rounds, nothing is stopped.
2. As soon as the Section 19 dev sweep and final evaluation free threads (32-thread cap): start
   `runs_piper_s17/stopmargin_s1` = variant A exactly, seed 1, same pool, 40 rounds.
3. In REPORT_s17.md add, per round for A: m_r (force and torque margins), imagined stop rate, sim stop rate, and for
   the time-out episodes the final lateral distance to the hole and the pressing force (same columns as
   DIAG_timeouts). Time-outs are now A's main failure (35 % at r8).
4. Section 19 final evaluation: report as the last old-sim line (17-V).

### 17-X. Stop the run that does not work (Qingxin, 2026-12-15 23:08 Toronto) — amends 17-W item 1

The user: "stop the bad runs". 
1. Stop `runs_piper_s17/forcepen_s0` (variant B) now: your own process only. Keep its folder and logs; record it in
   REPORT_s17.md as a negative result with its per-round table (force stops 33-88 %, no different from the baseline).
2. Use the freed threads at once: start `runs_piper_s17/stopmargin_s1` (variant A, seed 1, same pool, 40 rounds) now,
   and `stopmargin_s2` (seed 2) when the Section 19 evaluation has finished, inside the 32-thread cap.
3. The baseline `cont_mse_s0` keeps running: it is the control that A is compared against.

### 17-Y. After training: frozen world model trains other policies (Qingxin, 2026-12-16 00:25 Toronto)

Two user decisions.

**(a) Acceptance for force stops:** 1-5 % is good enough. Criterion: force-stop rate <= 5 % on the locked `test`
suite in the measured-parameter sim. Report every final evaluation against it.

**(b) Frozen-WM test (user: "after training ends, use the frozen WM to train other online policies, to test what the
WM can do").** Purpose: show that the world model alone, with no further sim data, is good enough to train a policy
with a different learner. Prepare the code now (review + smoke on the newest checkpoint of `stopmargin_s0`), launch
when the 40-round runs and their final evaluations are done. Measured-parameter sim only.

- World models under test, each frozen (no update, no new sim step during policy training): the final WM ensemble of
  `stopmargin_s0` and of the baseline `cont_mse_s0`.
- Imagination set-up exactly as in that run's own training: same start-state sampler (its final buffers), same reward,
  same terminations (each run's own imagined-stop rule), same horizon, same observation [x_g, W_obs].
- Policies trained from scratch inside the frozen WM only:
  P1. our PPO + GRU, 2 new seeds (same code and settings as the run);
  P2. RecurrentPPO from sb3-contrib (LSTM policy, library defaults except the network size = ours);
  P3. SAC from Stable-Baselines3 (MLP, the last 4 observations stacked, library defaults).
  Use the libraries as they are; our code is only the wrapper that exposes the WM as a vectorised gymnasium
  environment. Same budget for all: the number of imagined steps the run's own PPO consumed over its 40 rounds
  (state the number).
- Evaluation of every policy: the four locked suites in the measured-parameter sim (the policy has never acted in
  the sim before), plus the same policy's success / stop / time-out rates inside imagination. Table per WM:
  policy | imagined success | sim success | gap | sim force stop | sim time-out. Reference line = the run's own
  co-trained policy (its final evaluation).
- Reading: sim success of P1-P3 close to the reference -> the WM is sufficient on its own; a large imagined-vs-sim
  gap for a new learner -> the WM is only accurate where the co-trained policy went.
- Output: `runs_piper_s17/frozenwm_*`, `results_piper_s17/frozenwm/`, `notes/REPORT_s17_frozenwm.md`. Do not ask;
  log choices in DECISIONS_auto.md.

### 17-Z. ACCEPTANCE CRITERIA AND OVERNIGHT PLAN (Qingxin, 2026-12-16 00:40 Toronto) — replaces 17-Y (a); the user's laptop is going off, nobody will answer until the morning: run this to the end without asking

**The user's bar (all three must hold, measured-parameter sim only, locked suites):**
1. Force-stop rate < 3 % (report it on every suite; the bar applies to `test`, `unseen_f` and `unseen_g`).
2. Generalisation success > 70 %: success on `unseen_f` > 70 % AND on `unseen_g` > 70 % (the user means the unseen
   suites, not `test`).
3. Sample efficiency far above a warm-started online PPO, in a FAIR comparison: same inputs and outputs.

**Baseline for criterion 3 — warm-started online PPO (`runs_piper_s17/ppo_warm_s{0,1,2}`).**
- Model-free: the policy acts in the measured-parameter sim itself, no world model, no imagination.
- Identical to our policy in everything a reviewer could call unfair: observation [x_g (6), W_obs (6)], action
  (6 numbers, same scaling and per-step limits), network (GRU 192, same heads), same PPO code and hyperparameters as
  our imagination PPO, same reward, same terminations (the real cell stop at 14.7 N / 1.91 N m, success, 240 steps),
  same start distribution and goal error, same evaluation suites and dev-selection rule, same seeds.
- Warm start from the SAME offline pool we use (`piper_train_states_s17_press16.npz`, 153,600 steps): behaviour
  cloning of the pool's actions into the actor and a value fit on the pool's returns, then online PPO. The pool counts
  as offline data for both methods; online steps are counted the same way for both (real sim steps).
- Budget: run to 2,073,600 real online steps (5 x 414,720) or until its dev success passes ours, whichever is first.
  Evaluate on the four suites at 414,720 steps and at the end.
- Report: (i) success of both methods at equal real online steps (curve, and the table at 100k / 200k / 414,720);
  (ii) steps PPO needs to reach the success we have at 414,720, and the ratio to our steps. "Far above" is the
  user's word; print the ratio, do not declare pass/fail on it yourself.
- Start seed 0 as soon as threads allow inside the 32-thread cap (one start at a time, watch memory pressure), seeds 1
  and 2 as slots free up. This baseline has priority over the frozen-WM test.

**Order for the night.**
1. The four running 40-round runs finish (`cont_mse_s0`, `stopmargin_s0/s1/s2`); for each: dev selection and final
   evaluation at the three budgets of 17-U, with the acceptance table below.
2. `ppo_warm_s0` (then s1, s2) as above.
3. Frozen-WM test of 17-Y (b), with the same fairness rule: P2 and P3 use exactly the same observation and action as
   ours.
4. If criterion 1 or 2 fails for every run: do NOT invent a new mechanism. Write a failure breakdown for `unseen_f`
   and `unseen_g` (outcome by goal-error bin, by board face / grasp, stop step, final lateral distance and force for
   time-outs) and stop there. Allowed without asking: more rounds of an existing run, more seeds, and variant A on top
   of a longer run. Anything that changes the model, the reward or the agent rules waits for the user.

**Morning report: top of `notes/REPORT_s17.md`** — one table, one row per run:
run | real online steps | test success | unseen_f | unseen_g | test_inj | force stop (test / unseen_f / unseen_g) |
time-out | bar 1 (<3 %) | bar 2 (>70 % both unseen) | then the PPO comparison for bar 3. Say plainly which bars pass.
Keep `STATUS.md` current every hour. Standing limits unchanged: 32 threads, memory cap, GPU 0, measured sim only
(17-V), touch only our own processes and folders.

### 17-AA. Fix problems yourself, results by morning (Qingxin, 2026-12-16 00:48 Toronto) — adds to 17-Z

The user: "if something goes wrong in between, fix it directly; I want results tomorrow morning". The laptop session
that relays to you will be OFF. You are on your own until the morning.

1. Any operational problem (crash, out-of-memory, hung process, failing smoke or review, a bug in new code, a full
   disk, a run that silently stopped logging): find the cause, fix it at its source, relaunch from the last good
   checkpoint, and log one line in `notes/DECISIONS_auto.md` (what broke, cause, fix, time lost). Do not wait, do not
   ask. Never touch anyone else's processes, files or GPU jobs; our limits stay (32 threads, memory cap, GPU 0).
2. If a run cannot reach the bars of 17-Z, you may combine mechanisms the user has ALREADY approved, one at a time
   against the best run, measured-parameter sim only: variant A (stop margin), the WM peak-force output (Section
   18/19), longer training, more seeds. Nothing else: no new reward term, no new model head, no hand-written rule.
   Those wait for the user; put your proposal with numbers at the end of the morning report instead.
3. Priority if time or threads run short: (i) final evaluations of the finished 40-round runs with the acceptance
   table, (ii) `ppo_warm_s0` to at least 414,720 real steps with its evaluation, (iii) remaining PPO seeds, (iv)
   frozen-WM test. By 08:00 Toronto the table at the top of `notes/REPORT_s17.md` must exist with whatever is finished,
   unfinished rows marked "running, at step N".
4. An automatic nudge will type into your prompt every 30 minutes when you are idle. Treat it as "check everything,
   continue the plan", not as a new instruction.
