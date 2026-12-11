# Audit: PyTorch DreamerV3 baseline vs official danijar/dreamerv3

Official source: `git clone --depth 1 https://github.com/danijar/dreamerv3`, commit
`e01491fad6434b2245a3b8ca201dd7faedcc458c` (2026-10-03). Local copy:
`/tmp/claude-1000/-home-qingxin-projects-dexjoco/3f426c3d-1948-4e54-824e-6369cb07e0e0/scratchpad/dv3_official`.

Ours: `blindins/dreamerv3.py` (D), `scripts/v2_train_dreamerv3.py` (T), `scripts/v2_run_dreamerv3.sh` (S),
all under `/home/qingxin/projects/dreamIn_v2`. Official paths are abbreviated: cfg = `dreamerv3/configs.yaml`,
ag = `dreamerv3/agent.py`, rs = `dreamerv3/rssm.py`, hd = `embodied/jax/heads.py`, ou = `embodied/jax/outs.py`,
nt = `embodied/jax/nets.py`, op = `embodied/jax/opt.py`, ut = `embodied/jax/utils.py`, tr = `embodied/run/train.py`,
rp = `embodied/core/replay.py`, mn = `dreamerv3/main.py`.

## Summary verdict

The losses and the imagination/return equations are implemented correctly: two-hot symexp, lambda-return, REINFORCE
with return-percentile scaling, slow-critic regulariser, free bits, unimix, straight-through. I found **no hard bug**
(no wrong signs, misplaced stop-gradients, action/reward off-by-one, wrong time-limit handling, or train/deploy state
mismatch).

It is **not** a faithful copy of the current official DreamerV3. It is a hybrid of the 2023 preprint (optimizer, KL
scales, learned initial state, plain LayerNorm-GRU) and the Nature version (REINFORCE for continuous actions). On top
of that it uses a **much smaller update budget** than the official proprio preset it claims to follow.

The deviations a reviewer could reasonably blame for weak results:
1. 16x fewer gradient updates than official `dmc_proprio`.
2. Round-based collection with a frozen policy.
3. Lower initial actor std (missing +2 offset).
4. gamma 0.99 instead of 0.997.
5. Missing replay-value loss and replay context.
6. Old-version optimizer (Adam with global-norm clipping instead of LaProp with AGC).

## 1. Provenance table

| Component | Official (file:line, value) | Ours (file:line, value) | Verdict | Impact / reason |
|---|---|---|---|---|
| Size preset | cfg:178-182 `dmc_proprio` = `size1m` (cfg:120-123): deter 512, hidden 64, classes 4, units 64 | D:415-425 deter 512, hidden 512, 32x32, units 512 (~12M params) | DEVIATION | low: larger than official; DreamerV3 claims larger is not worse |
| Encoder | rs:215-224 symlog concat, 3x [Linear+RMSNorm+SiLU], **no output projection** | D:458/545 symlog (D:644), 3x [Linear(no bias)+LayerNorm+SiLU] **+ Linear->512** | DEVIATION (minor) | low |
| Norm / act / init | nt:361-395 RMSNorm eps 1e-4; SiLU; nt:168-170 trunc_normal fan_in; Linear bias=True | D:69-71 LayerNorm eps 1e-3; SiLU; D:56 xavier_uniform; bias=False | DEVIATION | low |
| RSSM core | rs:135-159 block GRU (blocks=8): deter, stoch and action each Linear+Norm+act; 1 hidden BlockLinear; GRU update bias -1; action divided by max(1,\|a\|) (rs:137) | D:163-180, 207-213 2023-style: Linear(cat(stoch,a))+LN+SiLU -> LN-GRU, update bias -1; action clamped to [-1,1] before input | DEVIATION | low-med: 2023 design, not the Nature one. clamp = a/max(1,\|a\|) elementwise, so the action input is equivalent |
| Prior / posterior nets | rs:161-166 prior imglayers=2; rs:83-86 obslayers=1 on cat(deter,tokens) | D:215-222 prior 1 layer; D:224-231 posterior 1 layer on cat(deter,embed) | DEVIATION (prior depth) | low |
| Stoch / unimix / ST | rs:173-176 OneHot unimix 0.01; ou:265-270 straight-through | D:252-266 unimix 0.01, ST | MATCH | - |
| Initial state | rs:45-49 zeros; rs:76-79 mask deter, stoch and action to 0 at is_first | D:233, 242-250 learned tanh(init_deter) + argmax prior stoch; D:295-304 swapped in at is_first | DEVIATION (2023 style) | low; deploy uses the same convention (D:485) |
| Replay context (burn-in) | cfg:15 `replay_context: 1`; ag:312-340, ag:94-99 stored deter/stoch from collection initialise each sampled chunk | D:323-330 zero state + zero action at chunk start; KL masked at t=0 (D:667-669); imagination skips t=0 (D:681) | MISSING | low-med: mid-episode chunks start cold; blind POMDP leans on memory |
| KL scales / free bits | cfg:86 dyn **1.0**, rep 0.1; rs:125-129 free_nats 1.0 per (B,T) after summing over latents | D:427-428 dyn **0.5**, rep 0.1; D:356-374 free bits 1.0 per (B,T) | DEVIATION (2023 value) | low |
| Decoder loss | rs:297-306 MLP 3 layers -> symlog_mse; ou:138-141 `(pred - symlog(x))^2` summed, **no 0.5** | D:556, 652 `0.5 * sum((pred - symlog(o))^2)` | DEVIATION | low: recon weight halved relative to KL and reward |
| Reward head | cfg:98 layers **1**, 255 bins, outscale 0; hd:132-144 bins = symexp(linspace(-20,20)); ou:311-330 two-hot linear in raw space; ou:285-309 symmetric mean | D:557 layers **2**, 255 bins, out 0-init; D:81-134 same bins, interpolation and symmetric mean | MATCH (depth differs) | low |
| Reward on is_first rows | ag:173 unmasked | D:654-656 masked (placeholder 0) | DEVIATION | negligible |
| Continue head / discount | cfg:106-107 horizon 333, contdisc True; ag:174-177 con target = 1-1/333 = **0.997**; ag:401 disc=1 in imagination | D:558 cont head; T:402-403 target 1.0; D:700 disc = **gamma 0.99** (T:498 from RewardCfg) x cont | DEVIATION | med: effective horizon 100 steps vs 333 for a 240-step task. Same gamma as DreamIn |
| Time limit | is_last is not terminal; con stays 0.997 | cont = 1 everywhere, no terminal | MATCH | - |
| Imagination | cfg:105 H=15; ag:189-199 starts from all B*T posterior states (imag_last 0), first state stop-gradded | D:429 H=15; D:681 starts B*(T-1) (t=0 skipped), under no_grad | MATCH (t=0 skip OK) | - |
| Lambda return | ag:482-490 ret_t = r_{t+1} + c_{t+1}((1-lam)V_{t+1} + lam ret_{t+1}), boot V_H; cfg:108 lam 0.95; tarval = val (slowtar False) | D:610-625, 704-710 same recursion, rew/cont from feats[1:], current critic, lam 0.95 | MATCH | - |
| Trajectory weight | ag:402 weight = cumprod(con) incl. con at start, no gamma | D:711-713 weight_t = prod_{i=1..t} gamma*cont_i, w_0 = 1 | DEVIATION (minor) | low: extra gamma^t decay |
| Return normaliser | cfg:111 perc 5/95, rate 0.01, limit 1, debias False (ut:16-74: EMA from 0) | D:137-160 5/95, alpha 0.01, clamp >= 1; first update copies quantiles (no zero start) | MATCH (init differs) | low |
| Advantage | ag:408 (ret - val)/rscale; advnorm none | D:715 same | MATCH | - |
| Actor dist | hd:146-155 Normal(tanh(mean), (max-min)*sigmoid(**x+2**)+min), min 0.1, max 1.0; outscale 0.01; cfg:100 layers **3** | D:395-401 sigmoid(**x**), no +2; outscale 0.01; layers **2** | DEVIATION | **med**: initial std 0.55 vs 0.89 (less exploration from the start); the D:399 comment claiming a match is false |
| Actor loss | ag:411-415 -sg(w)(logp(sg a)*sg(adv) + 3e-4*H) | D:718-723 same, logp on raw (unclamped) sample | MATCH | - |
| Action to env / replay | mn:249-258 env clips; replay stores raw sample; RSSM normalises | T:256, 280 store clamped a_norm; env gets clamp*ACT_SCALE | MATCH (equivalent) | - |
| Critic | cfg:101 two-hot 255, layers **3**, outscale 0; ag:417-422 loss(ret) + 1.0*loss(slowval.pred()); cfg:110 slow rate 0.02 every 1 | D:568, 731-740 same losses; layers 2; D:604-607 lerp 0.02 every step (before AC step) | MATCH (depth differs) | low |
| Replay value loss | cfg:86 repval 0.3; ag:218-235 lambda-return on replay posteriors, boot from imag ret, gradient into WM (cfg:116 repval_grad True) | none | **MISSING** | low-med: extra critic signal on real states and extra representation gradient |
| Optimizer | ag:342-379, op:109-164: ONE LaProp (RMS then momentum), lr **4e-5**, eps **1e-20**, AGC **0.3** per tensor, warmup 1000 | D:584-586 THREE Adam: WM 1e-4 / eps 1e-8, actor 3e-5 / eps 1e-5, critic 3e-5 / eps 1e-5; D:674, 727, 739 global-norm clip 1000 / 100; no warmup | DEVIATION (2023-preprint values) | low-med |
| Precision | cfg:74 bfloat16 | D:638-643 bf16 autocast | MATCH | - |
| Batch | cfg:10-11 batch_size **16**, batch_length 64 (+1 context, mn:187) | S:130-131 batch 64, length 64 | DEVIATION | see next row |
| Train ratio | tr:24-25 updates/env-step = train_ratio/(B*L); cfg:182 dmc_proprio **1024** -> 1024/1024 = **1 update per env step** | T:590-593 same formula, ratio **256** at B=64 -> 720 updates/round = **1/16 update per env step**; 34,660 updates total for 552,960 steps | DEVIATION | **HIGH**: 16x fewer optimiser steps and 4x fewer replayed samples than official dmc_proprio. S:8 calls this the "dmc_proprio regime", which is wrong (256 is the dmc_vision value) |
| Train schedule | tr:57-97 training interleaved with env steps; policy refreshed every step | T:608-800 collect 48 eps (11,520 steps) with frozen policy, then 720 updates | DEVIATION | **med**: only 48 policy versions ever collect data |
| Replay sampling | cfg:39-42 uniform, online=True; rp:114-118, 158-160 each fresh chunk sampled once first | T:384-404 uniform over flat buffer, no online queue; 1.25M capacity, never evicts | DEVIATION (minor) | low |
| Prefill / pretrain | no random prefill; train starts once replay >= B*L (tr:71) | T:635 round 0 = uniform-random actions; T:782 +100 extra updates in round 0 | ADDED | low |
| Eval policy | ag:115-126 always samples latent and action | D:530, 533 noise=False -> argmax latent + mean action | DEVIATION | low (common practice) |

## 2. Bugs (checked, none found that break learning)

I checked each of the following against the code.

- **Action/reward/obs alignment.** Row t+1 holds (o_{t+1}, a_t, r_t) (T:211-218, 276-284), and `observe` uses
  `actions[:, t]` as the previous action (D:330). The reward head reads the posterior at o_{t+1} and imagination
  reads reward from feats[1:] (D:698). This matches official (ag:173, ag:317-318, ag:487).
- **is_first.** State and action are reset inside the scan (D:295-304), sequences may cross episode boundaries, and
  the t=0 cold start has its KL masked (D:667-669). Correct.
- **240-step limit.** No terminal; cont = 1 (T:402-403). This is the correct (non-terminal) time-limit treatment.
- **Stop-gradients.**
  - Dyn and rep KL use separate stop-gradients (D:366-369).
  - Imagination runs under no_grad, so world-model gradients cannot leak into the actor/critic (D:683).
  - The advantage is detached (D:715), as is the critic target.
- **Normaliser.** Scale only, no offset, clamp >= 1, updated before use (D:714). Same as official.
- **Two-hot.** Bracketing and weights are correct at the bin edges (D:120-128). The mean is symmetric (D:107-117).
- **Deploy vs training state.**
  - `reset` gives the learned initial state (D:483-488). The first `act` then applies one GRU step with zero action,
    which is exactly what training does at is_first (D:295-305).
  - The previous action is the clamped normalised action, the same value stored in replay (D:534, T:256).
  - The o23 coverage features are rebuilt identically in deploy (D:490-514) and in the worker (T:228-243). The
    first step has dy = 0 in both.
  - The eval script passes the 144-number history and deploy takes the last 18 numbers (D:491-492). The eval frame
    `[x_cam, cmd-x, dcmd]` matches the training frame `[x+eps, cmd-x, dcmd]`.
- **Minor, conditional reward inconsistency.** Rewards are recomputed with the anchor only for the round in which
  the anchor is first fitted (T:761-772). If round 0 yields fewer than 2,000 free-space rows, or the fit is rejected
  (T:737-744), the earlier rounds' episodes stay in replay with the `w_c` term = 0 and are never relabelled. Check
  `anchor_fitted` at R00 in `metrics.jsonl`. If it is True at R00 there is no issue.
- **Wrong docstrings or comments, not code bugs.**
  - D:399 says the initial std 0.55 matches Hafner. Official is about 0.89.
  - D:3 and S:8 cite the `dmc_proprio` config. The sizes, ratio and batch do not match it.
  - D:13 dyn 0.5 is the preprint value, not the current code.

## 3. Additions not in DreamerV3, and fairness

| Addition | Where | Does DreamIn get the same? |
|---|---|---|
| Hand-built 5-number coverage features (23-D input instead of 18-D) | T:228-243, D:490-514 | Yes: same GRU_IN_DIM=23 policy input |
| Free-space linear anchor inside the reward (`w_c` term) | T:82-115, 722-778 | Partly. DreamIn fits its anchor on offline + online free-space rows and **refits every round** (train_cam_dyna.py:2103-2130). DreamerV3 fits once from round-0 random-action data and freezes it. The term is small (w_c = 0.0025 x residual mm), so impact is low |
| Round-0 uniform-random exploration | T:249-251, 635 | DreamIn's zero-offline MF path uses a forward-biased Gaussian (train_cam_dyna.py:548-551); DreamIn proper uses offline data |
| 100 extra pretrain updates | T:782 | n/a |
| Failure-weighted grasp allocation, decay 0.95 | T:616-631, 674-677 | Yes: identical code to train_cam_dyna.py:1043-1056 and 1122-1125 |
| Deterministic eval (argmax latent, mean action) | D:530-533 | Same `noise=False` call for every controller |

## 4. Interaction budget and fairness

- **Steps.** 48 rounds x 48 episodes x 240 steps = 552,960 attempted (T:590, S:127-129). The allocation is
  base_per = 96 // 96 = 1 per grasp for the 32 train grasps, plus 16 failure-weighted extra episodes = 48.
  - Placement failures (T:199-201) and worker errors (T:328-331) produce no data, so the real count is at most
    552,960.
  - mf_strong's comment gives DreamIn as 545,280, so 1.01x holds for attempted steps.
  - DreamIn's total includes about 130k offline steps (18 x 96 x 240 = 414,720 online). DreamerV3 is all-online.
    Equal total, different mix. This is fair but should be stated.
- **Start-state distribution, grasp jitter, u_cap, action scale, BOX, IK, reward weights.** The code matches
  `train_cam_dyna.py`:
  - same RNG seed formula (T:610 vs train_cam_dyna.py:1039);
  - same `DiskErrorSampler` quad rotation (T:649);
  - same u_cap draw;
  - same `sample_fixed_grasp`;
  - same RewardCfg.
  One difference: DreamerV3 collects all episodes stochastically. DreamIn's non-PPO collection alternates
  stochastic and deterministic (train_cam_dyna.py:1083).
- **train_ratio semantics.** These are correct: replayed steps per env step, updates = steps x ratio / (B x L), the
  same as tr:24-25. The *value* 256 with B = 64 is the problem (see table).

## 5. Bottom line: deviations ranked by how plausibly they make it under-perform

1. **Gradient-update budget (HIGH).** 34,660 updates in total. Official `dmc_proprio` (ratio 1024, batch 16) would
   do about 553k updates over the same 553k env steps, with 4x more replayed samples. This is the most likely reason
   for a weak DreamerV3 and the easiest for a reviewer to spot.
   - Fix: `--train-ratio 1024 --batch-size 16` (official).
   - If compute forbids that, use at least ratio 1024 at B = 64 (about 138k updates) and state the deviation.
2. **Collect-then-train rounds (MED).** The policy is frozen for 11,520 steps at a time.
   - Fix: refresh the worker policy more often (for example 4-8 sub-rounds per round), or train interleaved.
   - At minimum, report it as a protocol choice shared with DreamIn.
3. **Actor std offset (MED, one-line fix).** D:400 should be `torch.sigmoid(std_raw + 2.0)`.
4. **Discount (MED).** Official uses 0.997 via contdisc (horizon 333); ours uses 0.99.
   - Fix: set `discount = 1 - 1/333`, or keep 0.99 and justify it explicitly as the task-shared gamma.
5. **Missing replay-value loss (LOW-MED).** Add repl_loss (scale 0.3, slowreg 1, lambda-return on replay
   posteriors bootstrapped from the imagination return, gradient into the world model).
6. **Missing replay context (LOW-MED).** Store deter/stoch at collection time and initialise chunks from them. The
   cheaper alternative is to sample chunks from episode starts more often or burn in for a few steps. The current
   KL mask is a reasonable mitigation.
7. **Optimizer (LOW-MED).** Use one LaProp optimizer with lr 4e-5, eps 1e-20, AGC 0.3 and 1000-step warmup. The
   alternative is to label the baseline honestly as "DreamerV3 (2023 hyper-parameters)".
8. **Small architectural mismatches (LOW).**
   - KL dyn 0.5 -> 1.0.
   - Recon loss without the 0.5 factor.
   - Head depths: reward/cont 1 layer, actor/critic 3 layers.
   - RMSNorm, trunc-normal init, zero initial state.
   - Block-GRU core.
   - Size: either size1m to match the preset, or keep the larger model and say so.
   - No random round 0 and no pretrain burst.
   - Online replay queue.

Items 1-4 are the ones I would fix before calling it a faithful baseline. Item 3 is a one-line change. Items 1 and 4
are flag changes (`--train-ratio`, `--batch-size`) plus one config value (`discount`). Item 2 needs a loop change.
Everything else can be listed as a disclosed deviation.
