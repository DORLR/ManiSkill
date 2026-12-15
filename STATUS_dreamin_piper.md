# STATUS: DreamIn v2 on PiPER (sim-to-real)

Times in Toronto time. Handoff: `HANDOFF_dreamin_piper.md`.

## 2026-12-14 20:15 — Step 1 (setup) started
- Host robotics-server-2 (user `ramy` account). GPU0: Ramy VLLM 14.4 GB + sunshine 0.5 GB; GPU1: our wm320_v2 (pid 3909961) + others. RAM 250 GB (177 avail). /mnt/storage3 93 GB free.
- Bundle branch refs are `refs/remotes/origin/<name>`; cloned into `third_party/ms_<branch>` via `git fetch` (automate-autodl ab26708, dreamin-v2-baselines 180f0cb, dreamin-v2 ef46421).
