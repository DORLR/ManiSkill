"""HANDOFF 37.4 (read-only): DreamerV3 training strict success per quarter-budget window of real (online) env steps.
Reads every env*/sim_server.log of a run (one JSON line per finished episode with that env's cumulative "steps"),
orders all episodes by time and assigns each to the window of the run's total real steps when it ended
(sum over envs of each env's latest cumulative steps; the pool prefill is not in these logs).
usage: python dv3_train_success.py RUN_DIR [window=103680]"""
import glob, json, sys

run = sys.argv[1]; W = int(sys.argv[2]) if len(sys.argv) > 2 else 103680
ev = []
for f in sorted(glob.glob(f"{run}/env*/sim_server.log")):
    for line in open(f):
        line = line.strip()
        if line.startswith("{") and '"ep_strict"' in line:
            d = json.loads(line); ev.append((d["time"], f, d["steps"], bool(d["ep_strict"])))
ev.sort()
last, win = {}, {}
for t, f, st, ok in ev:
    last[f] = st; tot = sum(last.values()); w = tot // W
    n, k = win.get(w, (0, 0)); win[w] = (n + 1, k + ok)
print(f"{run}: {len(ev)} episodes from {len(last)} env logs, total real steps {sum(last.values())}; window {W}")
print("window (real steps)            | budget k   | episodes | strict | rate")
for w in sorted(win):
    n, k = win[w]
    print(f"[{w*W:>9,d}, {(w+1)*W:>9,d}) | {w*W/414720:4.2f}-{(w+1)*W/414720:4.2f}x | {n:8d} | {k:6d} | {k/n:.3f}")
