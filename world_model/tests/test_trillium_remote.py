"""CPU tests of the Trillium learner chain and the rs2 remote rounds (2026-11-29; scripts/automate/trillium_lib.py,
trillium_learner.sh, trillium_submit.sh, trillium_queue.sh, online_automate_remote.sh, trillium_remote_lib.sh,
trillium_archive.sh, rounds_lib.sh). Fake ssh / sbatch / squeue / torchrun / nvidia-smi / online_job.sh through PATH
shims, TL_* / TRI_* overrides and fake trees; no GPU, no network, nothing on Trillium. Runs on rs2 (torch required:
a missing torch fails, it is never skipped). The pool is read with b313334's own train_wm320 (B313334_WM, default
rs2's /mnt/storage3/qingxin/automate/code/automate-autodl_b313334/world_model; required).

  1 schedule: need_R, candidates, learner_state, the args gate (start_ref, gate_problems, args-gate exit codes,
    check-ref), the chain-spin guard (S4) and chain-after's unreadable last line, val500, the finished-grasp listing
  2 watchdog_step, hang_policy, chain_decision
  3 trillium_learner.sh / trillium_submit.sh / trillium_queue.sh: code frozen and rechecked, TDMPC2 hash; the run-dir
    guard (squeue only, 3 tries, "Invalid job id" = not running, alive only while its job runs, "ended", each exit an
    ALERT); the successor (afterany:<job> from %E; a refused in-job sbatch: a log line with a pending successor, the
    ALERT "chain ends after this job" without); trillium_queue.sh (fills to N, chained afterany, STOP / DONE.json /
    squeue refusals, the first job through the guard); the submit guard; tl_wait, tl_versions, the heartbeat
    (startup / validation times once, args gate crash / OK); USR1 to the ranks; the watchdog; tl_finish's STOP rules
  3b whole learner jobs with a fake venv / torchrun: a clean job; a gate difference stops torchrun (no
    args_gate.done); every fail-closed exit before the successor (args_reference.json missing or without split too)
  4 the rounds' functions: streaming upload, .origin, the stream flag, publish (sha256 captured then checked),
    verify_remote, mirror (DONE.json, Trillium ALERT / STOP lines into logs/ALERT once), online-mismatch ALERT,
    datamover ALERT, resolve_remote counted once, stdin /dev/null, the archive copy; trillium_archive.sh (its own
    process: caps / $PROJECT refusals, ignores the rounds' STOP, transfer timeout, own lock / stop file, restart,
    ends at DONE.json)
  4b the round-model gate on the pulled checkpoint (atomic model.json), wait_round with a kept step*.pt
  5 online_automate_remote.sh main end to end with the archiver, a fake collector and a fake datamover; refusals
    (caps scope, QX_WORKER_GPU, pool lock, $PROJECT, args gate, split identity, gate crash, a remote round with DONE
    or another .origin before collecting); the exit kills a hanging background publish and frees the pool lock
  5b the selection / stop block and rounds_lib.sh identical to online_automate.sh's

    python tests/test_trillium_remote.py [name filter...]
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch  # noqa: F401  (required: the gate test loads checkpoints; a missing torch fails here)

HERE = Path(__file__).resolve().parent
WM = HERE.parent
AUTO = WM / "scripts" / "automate"
B313334 = Path(os.environ.get("B313334_WM", "/mnt/storage3/qingxin/automate/code/automate-autodl_b313334/world_model"))
sys.path.insert(0, str(WM / "src"))
spec = importlib.util.spec_from_file_location("trillium_lib", AUTO / "trillium_lib.py")
TL = importlib.util.module_from_spec(spec)
spec.loader.exec_module(TL)


def clean_env(path_dir: Path | None = None, extra=None) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "TL_", "TRI", "QX_WORKER", "TRA_"))}
    if path_dir is not None:
        env["PATH"] = f"{path_dir}:{env['PATH']}"
    env.update(extra or {})
    return env


def sh(script: str, env_extra=None, timeout=120, path_dir: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=clean_env(path_dir, env_extra),
                          timeout=timeout, stdin=subprocess.DEVNULL)


def shim(d: Path, name: str, body: str):
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text("#!/bin/bash\n" + body)
    (d / name).chmod(0o755)


def nlines(p: Path) -> int:
    return p.read_text().count("\n") if p.exists() else 0


SQUEUE = """# fake squeue: rows "<id> <STATE> <name> [<dependency>]" in $SQ_TABLE; honours -t, -n, -j, -o (%E prints the
# dependency, %T the state). Every call appends a line to $SQ_CALLS. SQ_FAIL=1 fails every call; SQ_FAIL_N=k fails the first k
# calls (counted in $SQ_CALLS); SQ_FAIL_J=1 fails (a timeout) only with -j. As Slurm: -j of a job not in the table
# (purged) answers "Invalid job id specified" with exit 1.
echo "$*" >> "${SQ_CALLS:-/dev/null}"
[ -n "${SQ_FAIL:-}" ] && { echo "squeue: error: slurm_load_jobs error: Socket timed out on send/recv operation" >&2; exit 1; }
if [ -n "${SQ_FAIL_N:-}" ] && [ "$(wc -l < "$SQ_CALLS")" -le "$SQ_FAIL_N" ]; then
  echo "squeue: error: slurm_load_jobs error: Unable to contact slurm controller" >&2; exit 1
fi
st=""; nm=""; jj=""; fmt=""
while [ $# -gt 0 ]; do case "$1" in -t) st=$2; shift ;; -n) nm=$2; shift ;; -j) jj=$2; shift ;; -o) fmt=$2; shift ;; -u) shift ;; esac; shift; done
[ -n "$jj" ] && [ -n "${SQ_FAIL_J:-}" ] && { echo "squeue: error: slurm_load_jobs error: Socket timed out" >&2; exit 1; }
if [ -n "$jj" ] && ! awk -v j="$jj" '$1 == j {f = 1} END {exit !f}' "${SQ_TABLE:-/dev/null}"; then
  echo "slurm_load_jobs error: Invalid job id specified" >&2; exit 1
fi
while read -r id s n dep; do
  [ -z "$id" ] && continue
  [ -n "$nm" ] && [ "$n" != "$nm" ] && continue
  [ -n "$jj" ] && [ "$id" != "$jj" ] && continue
  [ -n "$st" ] && [[ ",$st," != *",$s,"* ]] && continue
  o=$id; [[ "$fmt" == *%T* ]] && o="$o $s"; [[ "$fmt" == *%E* ]] && o="$o ${dep:-(null)}"; echo "$o"
done < "${SQ_TABLE:-/dev/null}"
"""


# ---------------------------------------------------------------------------------------------------------------- 1
def test_schedule(tmp: Path) -> str:
    assert [TL.round_target(r) for r in (1, 2, 3, 10)] == [5500, 10500, 15500, 50500]
    assert TL.need_step(1, 1, -1) == 5500 and TL.need_step(1, 0, -1) is None
    assert TL.need_step(2, 1, -1) is None, "round 2 needs round 1 read"
    assert TL.need_step(2, 1, 9000) == 10500 and TL.need_step(2, 1, 9800) == 10800, "max(s_R, read + 1000)"
    assert TL.need_step(3, 1, 16000) == 17000 and TL.need_step(3, 1, 12000) == 15500
    assert TL.round_ready(2, 1, 10800, 9800) and not TL.round_ready(2, 1, 10799, 9800)
    assert TL.pick_checkpoints(10800, 10900, [5000, 10000, 15000]) == ["last.pt", "step15000.pt"]
    assert TL.pick_checkpoints(10800, 10700, [5000, 10000]) == [], "the log has not reached need: nothing to pull"
    assert TL.pick_checkpoints(5500, 6000, []) == ["last.pt"]
    pool = "/scratch/qingxin/automate/pools/p1"
    log = "\n".join(json.dumps(r) for r in [
        {"event": "start", "step": 0, "args": {"online": pool + "/"}},           # trailing slash: normalised
        {"event": "data", "step": 0, "online_rounds": []},
        {"step": 5250}, {"step": 5750, "event": "val"},
        {"event": "resume", "step": 9000, "args": {"online": "/scratch/qingxin/automate/pools/../pools/p1"}},
        {"event": "data", "step": 9000, "online_rounds": ["r1"]},
        {"event": "data", "step": 9250, "online_rounds": ["r1"]},
        {"step": 10750}]) + "\nnot json\n"
    assert TL.learner_state(log, pool, "r1") == (1, 10750, 9000), "'..' normalised"
    assert TL.learner_state(log, pool, "r2") == (1, 10750, -1)
    assert TL.learner_state(log, "/scratch/qingxin/automate/pools/other", "r1")[0] == 0, "another pool"
    gap = log + json.dumps({"event": "data", "step": 11000, "online_rounds": []}) + "\n"
    assert TL.learner_state(gap, pool, "r1")[2] == -1, "a data record without r1 ends the run (as rs2)"
    nolater = log + json.dumps({"event": "resume", "step": 11000, "args": {}}) + "\n"
    assert TL.learner_state(nolater, pool, "r1")[0] == 0, "the newest start / resume decides (no sticky ok)"
    kept = log + json.dumps({"step": 11500, "event": "val"}) + "\n"
    assert TL.learner_state(kept, pool, "r1")[0] == 1, "ok stays from the newest start / resume record"
    # the args gate
    ref = {"stem": "standard", "steps": 100000, "wm_batch": 16, "accum": 10, "device": "cuda:0", "data": "/a", "online": "/x"}
    tri = {**ref, "wm_batch": 20, "accum": 2, "device": "cuda", "data": "/b", "online": "/y"}
    assert TL.args_diff(tri, ref) == {}
    assert TL.args_diff({**tri, "keep_every": 10000}, {**ref, "keep_every": 5000}) == {"keep_every": (10000, 5000)}
    assert TL.args_diff({**tri, "seed": 1}, ref) == {"seed": (1, "<missing>")}
    lg = "\n".join(json.dumps(r) for r in [{"event": "resume", "args": {"x": 0}}, {"event": "start", "args": ref},
                                            {"event": "start", "args": {"y": 1}}])
    assert TL.start_args(lg) == ref and TL.start_args("") is None, "the FIRST start record"
    S = {"name": "automate_v1", "file": "split_automate_v1.json", "sha256": "0b" * 32, "plan_sha": "49" * 32}
    rec = lambda a, s=S, w=160, i=320: {"event": "start", "step": 0, "args": a, "provenance": {"split": s},  # noqa: E731
                                        "windows_per_step": w, "imitation_samples_per_step": i}
    sref = TL.start_ref(json.dumps({"event": "resume"}) + "\n" + json.dumps(rec(ref)) + "\n")
    assert sref == {"args": ref, "split": S, "windows_per_step": 160, "imitation_samples_per_step": 320} and TL.start_ref("") is None
    assert TL.gate_problems(TL.start_ref(json.dumps(rec(tri))), sref) == {}
    assert set(TL.gate_problems(TL.start_ref(json.dumps(rec({**tri, "seed": 1}))), sref)) == {"args"}
    assert set(TL.gate_problems(TL.start_ref(json.dumps(rec(tri, {**S, "plan_sha": "x"}))), sref)) == {"split"}
    assert set(TL.gate_problems(TL.start_ref(json.dumps(rec(tri, None))), {**sref, "split": None})) == {"split"}, "no split never passes"
    assert set(TL.gate_problems(TL.start_ref(json.dumps(rec(tri, S, 128, 256))), sref)) == {"windows_per_step", "imitation_samples_per_step"}
    (tmp / "ref.json").write_text(json.dumps(sref))
    (tmp / "bad.json").write_text("{not json")
    cli = lambda *a: subprocess.run([sys.executable, "-I", str(AUTO / "trillium_lib.py"), *map(str, a)],  # noqa: E731
                                    capture_output=True, text=True)
    for body, rc in ((rec(tri), 0), (rec({**tri, "seed": 1}), 4), ({"event": "resume", "args": tri}, 3)):
        (tmp / "l.jsonl").write_text(json.dumps(body) + "\n")
        r = cli("args-gate", tmp / "l.jsonl", tmp / "ref.json")
        assert r.returncode == rc, (body, r.returncode, r.stdout, r.stderr)
    (tmp / "l.jsonl").write_text(json.dumps(rec(tri)) + "\n")
    r = cli("args-gate", tmp / "l.jsonl", tmp / "bad.json")
    assert r.returncode not in (0, 3, 4), "a crash of the gate is neither pass, wait nor differ"
    assert cli("check-ref", tmp / "ref.json").returncode == 0
    for bad in ({**sref, "split": None}, {k: v for k, v in sref.items() if k != "args"}, {**sref, "windows_per_step": "160"},
                {**sref, "imitation_samples_per_step": True}, [sref]):
        (tmp / "badref.json").write_text(json.dumps(bad))
        assert cli("check-ref", tmp / "badref.json").returncode == 1, bad
    assert cli("check-ref", tmp / "bad.json").returncode == 1 and cli("check-ref", tmp / "none.json").returncode == 1
    (tmp / "noref.jsonl").write_text("{}\n")
    assert cli("start-ref", tmp / "noref.jsonl").returncode == 3
    # the chain-spin guard (S4)
    J = lambda j, s0, s1, rc=0, k=False: {"job": j, "start_step": s0, "end_step": s1, "rc": rc, "killed": k}  # noqa: E731
    assert TL.chain_after_job([]) == ("continue", "")
    assert TL.chain_after_job([J(1, 0, 900)]) == ("continue", "")
    assert TL.chain_after_job([J(1, 0, 900), J(2, 900, 900)]) == ("continue", ""), "one flat job"
    assert TL.chain_after_job([J(1, 900, 900), J(2, 900, 900)])[0] == "stop", "two flat jobs"
    assert TL.chain_after_job([J(1, 0, 900, rc=1)]) == ("continue", ""), "a non-zero exit WITH progress continues"
    assert TL.chain_after_job([J(1, 900, 900, rc=1)])[0] == "stop", "a non-zero exit without progress"
    assert TL.chain_after_job([J(1, 0, 900, rc=1), J(2, 900, 1800, rc=1)])[0] == "stop", "two non-zero exits"
    assert TL.chain_after_job([J(1, 0, 900, rc=1), J(2, 900, 1800, rc=143, k=True)]) == ("continue", ""), "kills apart"
    assert TL.chain_after_job([J(1, 900, 900, rc=143, k=True)]) == ("continue", ""), "a watchdog kill continues"
    jl = tmp / "jobs.log"
    jl.write_text(json.dumps(J(1, 0, 900)) + "\n{cut")
    r = cli("chain-after", jl)
    assert r.returncode == 0 and r.stdout.startswith("stop") and "unreadable" in r.stdout, r.stdout
    jl.write_text("{cut\n" + json.dumps(J(1, 0, 900)) + "\n")
    assert cli("chain-after", jl).stdout.startswith("continue"), "only the LAST line must be readable"
    v = "\n".join(json.dumps(r) for r in [{"step": 500, "minutes": 10.0, "it_per_s": 0.8},
                                           {"event": "val", "step": 500, "minutes": 12.5}])
    assert TL.val500_seconds(v) == 150.0 and TL.val500_seconds("") is None
    p = tmp / "lp"
    (p / "r1" / "results" / "00015").mkdir(parents=True)
    (p / "r1" / "results" / "00015" / "g0.json").write_text(json.dumps({"entries": [{"path": "r1/traj/a.npz"}]}))
    (p / "r1" / "results" / "00015" / "g1.json").write_text(json.dumps({"error": "crash", "entries": [{"path": "r1/traj/b.npz"}]}))
    (p / "r1" / "results" / "00015" / "g2.json.tmp1").write_text("{}")
    (p / "r1" / "results" / "00015" / "bad.json").write_text("{not json")
    assert TL.finished_grasps(p, "r1") == [("r1/results/00015/g0.json", ["r1/traj/a.npz"])]
    return "need_R; candidates; learner_state; args gate (start_ref, args / split / 160-320, CLI 0/4/3/crash); " \
           "chain-spin guard S4 and an unreadable last jobs.log line; val500; finished grasps as b313334 reads them"


# ---------------------------------------------------------------------------------------------------------------- 2
def test_watchdog_chain(tmp: Path) -> str:
    st, act, _ = TL.watchdog_step({}, 1000.0, 50, 990.0, [100.0] * 4)
    assert act == "ok" and st["grown_at"] == 1000.0 and st["low"] == 0, st
    for k in range(1, 4):
        t = 1000.0 + TL.HANG_IDLE_S + 300 * (k - 1)
        st, act, why = TL.watchdog_step(st, t, 50, 990.0, [150.0, 180.0, 120.0, 100.0])
        assert st["low"] == k and act == ("kill" if k == 3 else "ok"), (k, st, act, why)
    st2, act, _ = TL.watchdog_step({"size": 50, "grown_at": 0.0, "low": 2}, 5000.0, 50, 0.0, [250.0] * 4)
    assert act == "ok" and st2["low"] == 0, "busy GPUs"
    st2, act, _ = TL.watchdog_step({"size": 50, "grown_at": 0.0, "low": 2}, 5000.0, 60, 4990.0, [10.0] * 4)
    assert act == "ok" and st2["grown_at"] == 4990.0 and st2["low"] == 0, "the log grew"
    st2, act, _ = TL.watchdog_step({"size": 50, "grown_at": 0.0, "low": 2}, 5000.0, 50, 0.0, [])
    assert act == "ok" and st2["low"] == 0, "no power reading never counts as low"
    now = 100000.0
    assert not TL.hang_policy([now - 100, now], now) and TL.hang_policy([now - 3600, now - 100, now], now)
    assert not TL.hang_policy([now - TL.HANG_WINDOW_S - 1, now - 100, now], now)
    run = tmp / "run"
    run.mkdir()
    assert TL.chain_decision(run) == ("continue", "")
    (run / "STOP").write_text("x\n2026 hangs\n")
    assert TL.chain_decision(run) == ("stop", "STOP: 2026 hangs")
    (run / "STOP").unlink()
    (run / "DONE.json").write_text("{}")
    assert TL.chain_decision(run)[0] == "stop"
    return "watchdog: kill after 3 low checks; growth / power / no reading reset; 3 hangs in 24 h stop; DONE / STOP"


# ---------------------------------------------------------------------------------------------------------------- 3
def tree_hash(d: Path) -> str:
    lines = []
    for p in sorted(d.rglob("*"), key=lambda q: ("./" + q.relative_to(d).as_posix()).encode()):
        if p.is_file() and p.suffix != ".pyc":
            lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  ./{p.relative_to(d).as_posix()}\n")
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def launcher(tmp: Path) -> Path:
    """A launcher dir as on Trillium (a copy of the three files), so args_reference.json never lands in the tree."""
    L = tmp / "launch"
    if not L.exists():
        L.mkdir()
        for f in ("trillium_lib.py", "trillium_submit.sh", "trillium_learner.sh", "trillium_queue.sh"):
            shutil.copy2(AUTO / f, L / f)
    return L


def tl(tmp: Path, script: str, env_extra=None, timeout=120) -> subprocess.CompletedProcess:
    L = launcher(tmp)
    env = {"TL_SOURCE_ONLY": "1", "TL_BASE": str(tmp / "base"), "SLURM_JOB_ID": "777", "USER": "qingxin",
           "TL_PY": sys.executable, "SQ_TABLE": str(tmp / "sq"), "TL_SQUEUE": str(tmp / "bin" / "squeue"),
           "TL_SQ_SLEEP": "0.1", "SQ_CALLS": str(tmp / "sq_calls"), **(env_extra or {})}
    pre = f"source {L}/trillium_learner.sh r1 p1 {L}; mkdir -p \"$RUN/logs\"; "
    return sh(pre + script, env, timeout, tmp / "bin")


SPLIT_ID = {"name": "automate_v1", "file": "split_automate_v1.json", "sha256": "0b" * 32, "plan_sha": "49" * 32}
REF_ARGS = {"stem": "standard", "encoder": "segformer_b1", "steps": 100000, "wm_batch": 16, "bc_batch": 32, "accum": 10,
            "device": "cuda:0", "data": "/rs2/data", "out": "/rs2/out", "online": "/rs2/pool", "resume": False,
            "keep_every": 5000, "seed": 0}


def start_rec(args, split=SPLIT_ID, w=160, i=320) -> dict:
    return {"event": "start", "step": 0, "args": args, "provenance": {"split": split}, "windows_per_step": w,
            "imitation_samples_per_step": i}


def tri_args(pool: str, **kw) -> dict:
    return {**REF_ARGS, "wm_batch": 20, "bc_batch": 40, "accum": 2, "device": "cuda", "data": "/proj/data",
            "out": "/scratch/run", "online": pool, "resume": True, **kw}


def test_learner_job(tmp: Path) -> str:
    src = tmp / "src_wm"
    (src / "src" / "wm" / "__pycache__").mkdir(parents=True)
    (src / "src" / "wm" / "a.py").write_text("x = 1\n")
    (src / "src" / "wm" / "__pycache__" / "a.cpython-311.pyc").write_text("junk")
    tdm = tmp / "tdmpc2"
    tdm.mkdir()
    (tdm / "t.py").write_text("t\n")
    h, ht = tree_hash(src), tree_hash(tdm)
    shim(tmp / "bin", "squeue", SQUEUE)
    (tmp / "sq").write_text("")
    env = {"TL_CODE_SRC": str(src), "TL_EXPECT_CODE": h, "TL_TDMPC2": str(tdm), "TL_EXPECT_TDMPC2": ht}
    run = tmp / "base" / "runs" / "r1"
    L = launcher(tmp)
    r = tl(tmp, "tl_freeze; echo rc=$?; tl_check_tdmpc2; echo rc2=$?; stat -c %a \"$RUN/code.sha256\"", env)
    assert "rc=0" in r.stdout and "rc2=0" in r.stdout and "444" in r.stdout, r.stdout + r.stderr
    assert not (run / "code" / "src" / "wm" / "__pycache__").exists()
    assert "rc=1" in tl(tmp, "tl_freeze; echo rc=$?", {**env, "TL_EXPECT_CODE": "0" * 64}).stdout, "every job rechecks the expected hash"
    assert "rc2=1" in tl(tmp, "tl_check_tdmpc2; echo rc2=$?", {**env, "TL_EXPECT_TDMPC2": "0" * 64}).stdout
    subprocess.run(["chmod", "-R", "u+w", str(run / "code")])
    (run / "code" / "src" / "wm" / "a.py").write_text("x = 3\n")
    assert "rc=1" in tl(tmp, "tl_freeze; echo rc=$?", env).stdout and "changed since" in (run / "ALERT").read_text()
    # the run-dir guard: squeue only; every exit an ALERT
    al = run / "ALERT"

    def guard(table: str, expect: int, why: str, **kw):
        (tmp / "sq").write_text(table)
        (tmp / "sq_calls").write_text("")
        n = nlines(al)
        r = tl(tmp, "tl_guard; echo g=$?", {**env, **kw})
        assert f"g={expect}" in r.stdout, (why, r.stdout, r.stderr)
        assert nlines(al) == n + (expect != 0), (why, "every guard exit is one ALERT line", al.read_text()[-500:])
        return al.read_text()

    guard("777 RUNNING am_learn_r1\n779 PENDING am_learn_r1\n", 0, "only this job runs")
    assert "another job of am_learn_r1 is running (775" in guard("777 RUNNING am_learn_r1\n775 COMPLETING am_learn_r1\n", 1, "another job runs")
    guard("777 RUNNING am_learn_r1\n775 RUNNING am_learn_other\n", 0, "another run's job does not count")
    guard("777 RUNNING am_learn_r1\n775 CONFIGURING am_learn_r1\n", 1, "a CONFIGURING job of the run counts")
    (run / "alive").write_text("job 770 step 5 time x\n")
    guard("777 RUNNING am_learn_r1\n", 0, "a fresh alive of a predecessor that Slurm has purged (Invalid job id) passes")
    assert nlines(tmp / "sq_calls") == 2, "Invalid job id is an answer, not retried"
    guard("777 RUNNING am_learn_r1\n770 COMPLETED renamed\n", 0, "a fresh alive of a finished predecessor passes (afterany)")
    assert "names job 770, which is still running" in guard("777 RUNNING am_learn_r1\n770 RUNNING renamed\n", 1, "named job runs")
    guard("770 RUNNING renamed\n", 2, "squeue -j failing", SQ_FAIL_J="1")
    (run / "alive").write_text("job 770 step 5 time x ended\n")
    guard("770 RUNNING renamed\n", 0, "an alive stamped ended never blocks")
    (run / "alive").write_text("job 777 step 5 time x\n")
    guard("777 RUNNING am_learn_r1\n", 0, "this job's own alive")
    old = time.time() - 600
    (run / "alive").write_text("job 770 step 5 time x\n")
    os.utime(run / "alive", (old, old))
    guard("770 RUNNING renamed\n", 0, "an old alive")
    assert "squeue failed" in guard("", 2, "squeue failing", SQ_FAIL="1")
    assert nlines(tmp / "sq_calls") == 3, "3 tries before failing closed"
    guard("777 RUNNING am_learn_r1\n", 0, "two failures, then an answer", SQ_FAIL_N="2")
    assert nlines(tmp / "sq_calls") == 3
    assert "another job" in guard("777 RUNNING am_learn_r1\n775 RUNNING am_learn_r1\n", 1, "retried answer counts", SQ_FAIL_N="2")
    assert "not executable" in guard("", 2, "no squeue", TL_SQUEUE=str(tmp / "nothing"))
    # the successor: counted from the pending jobs' dependency (%E)
    shim(tmp / "bin", "fake_sbatch", f"echo \"$@\" >> {tmp}/sbatch_calls; echo 'Submitted batch job 778'\n")
    senv = {**env, "TL_SBATCH": str(tmp / "bin" / "fake_sbatch")}
    nsub = lambda: (tmp / "sbatch_calls").read_text().count("--dependency") if (tmp / "sbatch_calls").exists() else 0  # noqa: E731
    for table, more, why in (("777 RUNNING am_learn_r1\n", 1, "none pending"),
                             ("777 RUNNING am_learn_r1\n779 PENDING am_learn_r1 afterany:777(unfulfilled)\n", 0, "one depends on 777"),
                             ("779 PENDING am_learn_r1 afterany:7770(unfulfilled)\n", 1, "afterany:7770 is not afterany:777"),
                             ("779 PENDING am_learn_r1 (null)\n", 1, "a pending job without dependency is not a successor"),
                             ("779 PENDING am_learn_other afterany:777\n", 1, "another run's job does not count")):
        (tmp / "sq").write_text(table)
        n = nsub()
        tl(tmp, "tl_submit_next", senv)
        assert nsub() == n + more, (why, (tmp / "sbatch_calls").read_text())
    calls = (tmp / "sbatch_calls").read_text().splitlines()[0]
    for o in ("--dependency=afterany:777", "--partition=compute_full_node", "--signal=B:USR1@900", "--time=24:00:00",
              "--cpus-per-task=96", "--gpus-per-node=4", "--job-name=am_learn_r1", "--no-requeue", "--export=NONE"):
        assert o in calls, (o, calls)
    assert calls.rstrip().endswith(f"{L}/trillium_learner.sh r1 p1 {L}"), calls
    n, na = nsub(), nlines(al)
    tl(tmp, "tl_submit_next", {**senv, "SQ_FAIL": "1"})
    assert nsub() == n and nlines(al) == na + 1, "a failing squeue never submits; ALERT"
    # Trillium refuses sbatch from a compute job: a pending successor (queued from a login node) is one log line, none
    # is the ALERT "chain ends after this job"
    refuse = "echo 'sbatch: error: Job submission for the partition compute_full_node cannot be done from this node or from a compute job; use a login node instead' >&2; exit 1\n"
    shim(tmp / "bin", "sbatch_refused", refuse)
    shim(tmp / "bin", "sbatch_refused_queued", f"echo '779 PENDING am_learn_r1 afterany:777(unfulfilled)' >> {tmp}/sq\n" + refuse)
    jl = run / "logs" / "job_777.log"
    for table, sb, alert, why in (("777 RUNNING am_learn_r1\n779 PENDING am_learn_r1 afterany:777(unfulfilled)\n", "sbatch_refused", False, "queued before"),
                                  ("777 RUNNING am_learn_r1\n", "sbatch_refused_queued", False, "queued meanwhile"),
                                  ("777 RUNNING am_learn_r1\n", "sbatch_refused", True, "none queued")):
        (tmp / "sq").write_text(table)
        na, nj = nlines(al), nlines(jl)
        tl(tmp, "tl_submit_next", {**env, "TL_SBATCH": str(tmp / "bin" / sb)})
        assert nlines(al) == na + alert and nlines(jl) == nj + 1, (why, al.read_text()[-400:], jl.read_text()[-400:])
        if alert:
            assert "chain ends after this job: run trillium_queue.sh on a login node" in al.read_text().splitlines()[-1]
        else:
            assert "depends on afterany:777" in jl.read_text().splitlines()[-1], jl.read_text()[-400:]
    # trillium_queue.sh (login node): fills the chain up to N, each afterany:<the newest>; STOP / DONE.json refuse
    shim(tmp / "bin", "sbatch_q", f"""n=$(( $(cat {tmp}/qid 2>/dev/null || echo 900) + 1 )); echo $n > {tmp}/qid
dep=""; name=""; for a in "$@"; do case $a in --dependency=*) dep=${{a#--dependency=}} ;; --job-name=*) name=${{a#--job-name=}} ;; esac; done
echo "$n PENDING $name ${{dep:-(null)}}" >> {tmp}/sq; echo "$*" >> {tmp}/q_calls; echo "Submitted batch job $n"
""")
    qe = {"TL_BASE": str(tmp / "base"), "TL_SBATCH": str(tmp / "bin" / "sbatch_q"), "SQ_TABLE": str(tmp / "sq"), "USER": "qingxin",
          "TL_SQUEUE": str(tmp / "bin" / "squeue"), "TL_SQ_SLEEP": "0.1", "SQ_CALLS": str(tmp / "sq_calls")}
    que = lambda a, **kw: sh(f"bash {L}/trillium_queue.sh {a}", {**qe, **kw}, path_dir=tmp / "bin")  # noqa: E731
    qrun = tmp / "base" / "runs" / "q1"
    qrun.mkdir(parents=True)
    (tmp / "sq").write_text("")
    r = que("q1 p1 3")
    assert r.returncode == 0, (r.stdout, r.stderr)
    q = [ln.split() for ln in (tmp / "sq").read_text().splitlines()]
    assert [x[0] for x in q] == ["901", "902", "903"] and [x[3] for x in q] == ["(null)", "afterany:901", "afterany:902"], q
    assert "903 PENDING afterany:902" in r.stdout and "--no-requeue" in (tmp / "q_calls").read_text()
    r = que("q1 p1 3")
    assert r.returncode == 0 and "3 pending, configuring or running" in r.stdout and nlines(tmp / "q_calls") == 3, "already N"
    r = sh(f"exec 9>>{qrun}/.queue.lock; flock -n 9; bash {L}/trillium_queue.sh q1 p1 5", qe, path_dir=tmp / "bin")
    assert r.returncode == 3 and "another trillium_queue.sh" in r.stdout and nlines(tmp / "q_calls") == 3, "one queue at a time"
    saved = (tmp / "sq").read_text()
    (tmp / "sq").write_text("901 CONFIGURING am_learn_q1 (null)\n")
    r = que("q1 p1 1")
    assert r.returncode == 0 and nlines(tmp / "q_calls") == 3, "a CONFIGURING job counts"
    (tmp / "sq").write_text(saved)
    (tmp / "sq").write_text("901 RUNNING am_learn_q1 (null)\n902 PENDING am_learn_q1 afterany:901\n")
    r = que("q1 p1 4")
    q = [ln.split() for ln in (tmp / "sq").read_text().splitlines()]
    assert r.returncode == 0 and [x[3] for x in q[2:]] == ["afterany:902", "afterany:904"], (q, r.stdout)
    (tmp / "sq").write_text("950 COMPLETING am_learn_q1 (null)\n")
    r = que("q1 p1 1")
    assert r.returncode == 0 and (tmp / "sq").read_text().splitlines()[-1].endswith("afterany:950"), "a completing job is the newest"
    n = nlines(tmp / "q_calls")
    for f in ("STOP", "DONE.json"):
        (qrun / f).write_text("x\n")
        r = que("q1 p1 9")
        assert r.returncode == 3 and f"{f} exists" in r.stdout and nlines(tmp / "q_calls") == n, (f, r.stdout)
        (qrun / f).unlink()
    r = que("q1 p1 9", SQ_FAIL="1")
    assert r.returncode == 3 and "squeue failed" in r.stdout and nlines(tmp / "q_calls") == n
    (tmp / "sq").write_text("")
    (qrun / "alive").write_text("job 960 step 5 time x\n")
    r = que("q1 p1 2")
    assert r.returncode == 1 and "younger than 3 min" in r.stdout and nlines(tmp / "q_calls") == n, "the first job goes through the guard"
    assert que("q1 p1 0").returncode == 2
    # trillium_submit.sh's guard
    se = {"TL_BASE": str(tmp / "base"), "TL_SBATCH": str(tmp / "bin" / "fake_sbatch"), "SQ_TABLE": str(tmp / "sq"),
          "USER": "qingxin", "TL_SQUEUE": str(tmp / "bin" / "squeue")}
    sub = lambda a, **kw: sh(f"bash {L}/trillium_submit.sh {a}", {**se, **kw}, path_dir=tmp / "bin")  # noqa: E731
    (tmp / "sq").write_text("779 PENDING am_learn_r1\n")
    r = sub("r1 p1")
    assert r.returncode == 3 and "already pending, configuring, running or completing" in r.stdout, r.stdout
    (tmp / "sq").write_text("779 CONFIGURING am_learn_r1\n")
    assert sub("r1 p1").returncode == 3, "a CONFIGURING job blocks a manual submission"
    (tmp / "sq").write_text("779 PENDING am_learn_r1\n")
    for dep in ("--dependency afterany:5", "--dependency=afterany:5", "-d afterany:5", "-dafterany:5"):
        r = sub(f"r1 p1 {dep}")
        assert r.returncode == 0 and "Submitted" in r.stdout, (dep, r.stdout, r.stderr)
    r = sub("r1 p1", SQ_FAIL="1")
    assert r.returncode == 3 and "squeue failed" in r.stdout
    r = sub("r1 p1", TL_SQUEUE=str(tmp / "nothing"))
    assert r.returncode == 3 and "not executable" in r.stdout
    (tmp / "sq").write_text("")
    (run / "alive").write_text("job 770 step 5 time x\n")
    r = sub("r1 p1")
    assert r.returncode == 3 and "younger than 3 min" in r.stdout
    (run / "alive").write_text("job 770 step 5 time x ended\n")
    assert sub("r1 p1").returncode == 0, "an alive stamped ended does not block"
    (run / "alive").write_text("job 770 step 5 time x\n")
    os.utime(run / "alive", (old, old))
    r = sub("r1 p1")
    assert r.returncode == 0 and "Submitted" in r.stdout, r.stdout + r.stderr
    assert sh(f"bash {L}/trillium_submit.sh 'a b' p1", se).returncode == 2
    (run / "alive").unlink()
    # chain check and main order
    assert tl(tmp, "tl_chain").stdout.strip() == "continue"
    body = (AUTO / "trillium_learner.sh").read_text()
    main = body[body.index("chain=$(tl_chain) ||"):]
    order = [main.index(k) for k in ("exit 0; fi", "tl_guard;", "tl_freeze ||", "tl_check_tdmpc2 ||", "-f \"$TL_NCCL\"",
                                     "check-ref \"$HERE/args_reference.json\"", "tl_submit_next", "LD_PRELOAD=$TL_NCCL NCCL_DEBUG=WARN setsid",
                                     "torchrun_$JOB.pid", "tl_heartbeat \"$N0\" &")]
    assert order == sorted(order), "every check before the successor; LD_PRELOAD on torchrun only; pid file before the heartbeat"
    assert "export LD_PRELOAD" not in body
    # tl_wait: a trapped signal interrupts wait (> 128); the loop waits again for torchrun's own exit code
    r = tl(tmp, "bash -c 'sleep 1.5; exit 7' & P=$!; trap 'echo got-usr1' USR1; (sleep 0.4; kill -USR1 $$) & "
                "tl_wait $P; echo rc=$?", env, timeout=60)
    assert "got-usr1" in r.stdout and "rc=7" in r.stdout, (r.stdout, r.stderr)
    # tl_versions: packages, the NCCL library, torch's NCCL under LD_PRELOAD
    (tmp / "libnccl.so.2").write_text("not a library")
    r = tl(tmp, "tl_versions", {**env, "TL_NCCL": str(tmp / "libnccl.so.2")}, timeout=300)
    assert "torch " in r.stdout and "NCCL library unreadable" in r.stdout and \
        "torch.cuda.nccl.version() under LD_PRELOAD:" in r.stdout, r.stdout
    # the heartbeat: startup / validation times, the args gate (crash -> ALERT and again; OK -> done)
    pool = str(tmp / "base" / "pools" / "p1")
    (L / "args_reference.json").write_text("{not json")
    (run / "log.jsonl").write_text(json.dumps(start_rec(tri_args(pool))) + "\n")
    hb = {**env, "TL_HB_PERIOD": "0.2", "TL_SLOW_S": "1"}         # date +%s is whole seconds: > 1 s needs the 2.6 s wait
    tl(tmp, "tl_heartbeat & H=$!; sleep 2.6; echo '{\"event\": \"data\", \"step\": 0}' >> $RUN/log.jsonl; "
            "echo '{\"step\": 500, \"minutes\": 1.0, \"it_per_s\": 0.8}' >> $RUN/log.jsonl; "
            "echo '{\"event\": \"val\", \"step\": 500, \"minutes\": 1.5}' >> $RUN/log.jsonl; sleep 1; kill $H", hb, timeout=60)
    a = al.read_text()
    jl = (run / "logs" / "job_777.log").read_text()
    assert a.count("args gate crash") >= 2, "a crash is an ALERT, retried at the next beat"
    assert "slow startup: no data / training record" in a and "slow startup:" in jl and "startup:" in jl
    assert "the step-500 validation took 30.0 s" in jl and "slow validation" in a, (a, jl)
    assert not (run / "args_gate.done").exists() and (run / "val500.logged").exists()
    assert re.match(r"job 777 step 500 time \S+$", (run / "alive").read_text().strip()), (run / "alive").read_text()
    sref = TL.start_ref(json.dumps(start_rec(REF_ARGS)))
    (L / "args_reference.json").write_text(json.dumps(sref))
    tl(tmp, "tl_heartbeat & H=$!; sleep 1; kill $H", {**hb, "TL_SLOW_S": "1000"}, timeout=60)
    assert (run / "args_gate.done").read_text().strip() == "OK" and not (run / "STOP").exists()
    assert (run / "logs" / "job_777.log").read_text().count("job 777: the step-500 validation took") == 1, ("logged once per run", (run / "logs" / "job_777.log").read_text()[-3000:])
    (run / "args_gate.done").unlink()
    # USR1 to the ranks only
    child = ("import signal, sys, time\n"
             f"signal.signal(signal.SIGUSR1, lambda *a: (open('{tmp}/got_usr1_' + sys.argv[1], 'w').write('1'), sys.exit(0)))\n"
             "time.sleep(30)\n")
    (tmp / "child.py").write_text(child)
    tl(tmp, f"bash -c 'trap \"echo x > {tmp}/parent_usr1\" USR1; {sys.executable} {tmp}/child.py 0 & "
            f"{sys.executable} {tmp}/child.py 1 & wait; wait' & TR=$!; sleep 1.5; tl_forward_usr1; sleep 1; wait", env, timeout=60)
    assert (tmp / "got_usr1_0").exists() and (tmp / "got_usr1_1").exists() and not (tmp / "parent_usr1").exists()
    # watchdog: kills torchrun's group and the ranks' own groups; 3 unreadable power checks -> ALERT; a failing check
    shim(tmp / "bin", "nvidia-smi", "printf '50\\n60\\n40\\n50\\n'\n")
    (run / "log.jsonl").write_text('{"step": 1}\n')
    now = time.time()
    (run / "hangs.log").write_text(f"{now - 7200:.0f}\n{now - 3600:.0f}\n")
    r = tl(tmp, "setsid bash -c 'setsid sleep 300 & echo $! > " + str(tmp) + "/rank.pid; sleep 300 & wait' & TR=$!; "
                "sleep 0.7; tl_watchdog $TR; sleep 0.5; kill -0 $TR 2>/dev/null && echo tr-alive || echo tr-killed; "
                f"kill -0 $(cat {tmp}/rank.pid) 2>/dev/null && echo rank-alive || echo rank-killed",
           {**env, "TL_WD_PERIOD": "0.2", "TL_HANG_IDLE_S": "0", "TL_KILL_GRACE": "1"}, timeout=120)
    assert "tr-killed" in r.stdout and "rank-killed" in r.stdout, (r.stdout, r.stderr)
    alert = al.read_text()
    assert "hang:" in alert and "3 hangs within 24 h" in alert and (run / "STOP").exists()
    assert (run / "logs" / "killed_777").exists()
    (run / "STOP").unlink()
    shim(tmp / "bin", "nvidia-smi", "exit 9\n")
    tl(tmp, "sleep 3 & TR=$!; tl_watchdog $TR", {**env, "TL_WD_PERIOD": "0.2"}, timeout=60)
    assert "power unreadable at 3 consecutive checks" in al.read_text()
    shim(tmp / "bin", "nvidia-smi", "printf '50\\n'\n")
    tl(tmp, "sleep 1.5 & TR=$!; PY=/bin/false; tl_watchdog $TR", {**env, "TL_WD_PERIOD": "0.2"}, timeout=60)
    assert "watchdog: the check failed" in al.read_text()
    # tl_finish: alive "ended", jobs.log, the chain-spin guard
    (run / "logs" / "killed_777").unlink()
    (run / "jobs.log").write_text(json.dumps({"job": "770", "start_step": 500, "end_step": 500, "rc": 0, "killed": False}) + "\n")
    (run / "log.jsonl").write_text('{"step": 500}\n')
    tl(tmp, "tl_finish 0 500", env)
    assert (run / "STOP").exists() and "no step progress" in (run / "STOP").read_text()
    assert (run / "alive").read_text().strip().endswith(" ended")
    (run / "STOP").unlink()
    (run / "jobs.log").write_text("")
    (run / "log.jsonl").write_text('{"step": 1500}\n')
    tl(tmp, "tl_finish 1 1500", env)
    assert (run / "STOP").exists() and "exit 1 without step progress" in (run / "STOP").read_text()
    (run / "STOP").unlink()
    (run / "jobs.log").write_text(json.dumps({"job": "770", "start_step": 0, "end_step": 500, "rc": 1, "killed": False}) + "\n")
    tl(tmp, "tl_finish 1 500", env)
    assert "both ended with a non-zero exit" in (run / "STOP").read_text()
    (run / "STOP").unlink()
    (run / "logs" / "killed_777").write_text("1")
    (run / "jobs.log").write_text("")
    tl(tmp, "tl_finish 143 1500", env)
    assert not (run / "STOP").exists(), "a watchdog kill continues the chain"
    assert json.loads((run / "jobs.log").read_text().splitlines()[-1])["killed"] is True
    (run / "logs" / "killed_777").unlink()
    (run / "jobs.log").write_text('{"job": "770", "start_step": 0, "end_step": 5')
    tl(tmp, "tl_finish 0 1500", env)                   # appends after an unterminated line: the last line is unreadable
    assert (run / "STOP").exists() and "unreadable" in (run / "STOP").read_text(), "fail closed"
    (run / "STOP").unlink()
    tl(tmp, "PY=/bin/false; tl_finish 0 1500", env)
    assert "the chain-spin check failed" in (run / "STOP").read_text(), "a failing check writes STOP"
    return "code frozen + rechecked, TDMPC2 hash; guard (squeue only, 3 tries, Invalid job id = not running, alive " \
           "only while its job runs, ended, ALERT on every exit); successor from %E (afterany:777 exact); a refused " \
           "in-job sbatch: log line with a pending successor, ALERT without; trillium_queue.sh fills to N with chained " \
           "afterany, STOP / DONE.json / squeue refuse, first job through the guard; submit guard (4 dependency " \
           "forms, missing squeue, ended alive); tl_wait; tl_versions; heartbeat (startup / val500 times + ALERTs, " \
           "gate crash retried, gate OK); USR1 to the ranks; watchdog kill, unreadable power, failing check; " \
           "tl_finish S4 rules, unreadable last line, failing check"


def test_learner_main(tmp: Path) -> str:
    """Whole jobs (main of trillium_learner.sh) with a fake venv, fake torchrun and fake sbatch / squeue."""
    src = tmp / "src_wm"
    (src / "scripts" / "train").mkdir(parents=True)
    (src / "scripts" / "train" / "train_wm320.py").write_text("# the learner (fake: torchrun is faked)\n")
    tdm = tmp / "tdmpc2"
    tdm.mkdir()
    (tdm / "t.py").write_text("t\n")
    proj = tmp / "project"
    (proj / "env" / "bin").mkdir(parents=True)
    (proj / "env" / "bin" / "activate").write_text("# fake venv\n")
    (proj / "cache" / "hf").mkdir(parents=True)
    (proj / "cache" / "hf" / "x").write_text("hf")
    (tmp / "libnccl.so.2").write_text("not a library")
    L = launcher(tmp)
    shim(tmp / "bin", "squeue", SQUEUE)
    shim(tmp / "bin", "nvidia-smi", "printf '300\\n300\\n300\\n300\\n'\n")
    shim(tmp / "bin", "fake_sbatch", f"echo \"$@\" >> {tmp}/sbatch_calls; echo 'Submitted batch job 902'\n")
    shim(tmp / "bin", "fake_torchrun", f"""echo "LD_PRELOAD=$LD_PRELOAD PWD=$PWD" > {tmp}/tr_$SLURM_JOB_ID; echo "$@" >> {tmp}/tr_$SLURM_JOB_ID
out=""; prev=""; for a in "$@"; do [ "$prev" = --out ] && out=$a; prev=$a; done
cat "$FAKE_LOG" >> "$out/log.jsonl"
sleep "$FAKE_SLEEP" & wait
exit "${{FAKE_RC:-0}}"
""")
    (tmp / "sq").write_text("")
    base = tmp / "base"
    pool = base / "pools" / "p1"
    env = {"TL_BASE": str(base), "TL_PROJECT": str(proj), "TL_CODE_SRC": str(src), "TL_EXPECT_CODE": tree_hash(src),
           "TL_TDMPC2": str(tdm), "TL_EXPECT_TDMPC2": tree_hash(tdm), "TL_NCCL": str(tmp / "libnccl.so.2"),
           "TL_SQUEUE": str(tmp / "bin" / "squeue"), "TL_SBATCH": str(tmp / "bin" / "fake_sbatch"),
           "TL_TORCHRUN": str(tmp / "bin" / "fake_torchrun"), "TL_PY": sys.executable, "TL_HB_PERIOD": "0.3",
           "TL_WD_PERIOD": "0.5", "TL_KILL_GRACE": "1", "SQ_TABLE": str(tmp / "sq"), "USER": "qingxin", "TL_SQ_SLEEP": "0.1",
           "SQ_CALLS": str(tmp / "sq_calls")}
    (L / "args_reference.json").write_text(json.dumps(TL.start_ref(json.dumps(start_rec(REF_ARGS)))))
    nsub = lambda: (tmp / "sbatch_calls").read_text().count("--dependency") if (tmp / "sbatch_calls").exists() else 0  # noqa: E731

    def job(run: str, jid: str, recs: list[dict], sleep=2.5, **kw):
        (tmp / "fake.log").write_text("".join(json.dumps(x) + "\n" for x in recs))
        t0 = time.time()
        r = sh(f"bash {L}/trillium_learner.sh {run} p1 {L}",
               {**env, "SLURM_JOB_ID": jid, "FAKE_LOG": str(tmp / "fake.log"), "FAKE_SLEEP": str(sleep), **kw},
               timeout=300, path_dir=tmp / "bin")
        return r, time.time() - t0, base / "runs" / run

    good = [start_rec(tri_args(str(pool))), {"event": "data", "step": 0, "online_rounds": []},
            {"step": 500, "minutes": 1.0, "it_per_s": 0.8}, {"event": "val", "step": 500, "minutes": 1.5}]
    r, _, run = job("ok", "901", good)
    assert r.returncode == 0, (r.stdout, r.stderr)
    jl = (run / "logs" / "job_901.log").read_text()
    tr = (tmp / "tr_901").read_text()
    assert f"LD_PRELOAD={tmp}/libnccl.so.2 PWD={run}/code" in tr and f"--online {pool}" in tr and \
        "--wm-batch 20 --bc-batch 40 --accum 2" in tr and "--keep-every 5000" in tr and "--resume" in tr, tr
    assert (run / "args_gate.done").read_text().strip() == "OK", jl
    assert "versions:" in jl and "successor submitted" in jl and "startup:" in jl and "the step-500 validation took 30.0 s" in jl, jl
    assert "--dependency=afterany:901" in (tmp / "sbatch_calls").read_text()
    assert json.loads((run / "jobs.log").read_text().splitlines()[-1])["rc"] == 0
    assert (run / "alive").read_text().strip().endswith(" ended") and not (run / "STOP").exists()
    assert (base / "cache" / "hf" / "x").exists() and (run / "logs" / "torchrun_901.pid").exists()
    assert not (run / "ALERT").exists(), (run / "ALERT").read_text()
    # a start record that differs from the rs2 learner's: ALERT, STOP, torchrun and its children killed, fast
    bad = [start_rec(tri_args(str(pool), seed=1))] + good[1:]
    r, dt, run = job("bad", "903", bad, sleep=120)
    assert r.returncode == 0 and dt < 60, (dt, r.stdout, r.stderr)
    st, a = (run / "STOP").read_text(), (run / "ALERT").read_text()
    assert "args gate" in st and "seed" in st and "killing torchrun" in a, (st, a)
    assert not (run / "args_gate.done").exists(), "args_gate.done only on OK"
    assert json.loads((run / "jobs.log").read_text().splitlines()[-1])["rc"] != 0
    # every fail-closed exit before the successor: nothing submitted, an ALERT (or a log line for a plain stop)
    n = nsub()
    (base / "runs" / "stopped").mkdir(parents=True)
    (base / "runs" / "stopped" / "STOP").write_text("by hand\n")
    r, _, run = job("stopped", "910", good)
    assert r.returncode == 0 and "the chain ends: STOP" in (run / "logs" / "job_910.log").read_text() and nsub() == n
    shim(tmp / "bin", "pychainfail", f'[ "${{3:-}}" = chain ] && {{ echo boom >&2; exit 1; }}; exec {sys.executable} "$@"\n')
    r, _, run = job("cf", "911", good, TL_PY=str(tmp / "bin" / "pychainfail"))
    assert r.returncode == 1 and "the chain check failed" in (run / "ALERT").read_text() and nsub() == n, (r.stdout, r.stderr)
    early = lambda run: json.loads((run / "jobs.log").read_text().splitlines()[-1])["rc"] == 1 and \
        "chain-spin guard" in (run / "STOP").read_text()  # noqa: E731
    assert early(run), "a failure before torchrun is a job record; STOP"
    (tmp / "sq").write_text("905 RUNNING am_learn_busy\n")
    r, _, run = job("busy", "912", good)
    assert r.returncode == 0 and "another job of am_learn_busy is running" in (run / "ALERT").read_text() and nsub() == n
    assert not (run / "jobs.log").exists() and not (run / "STOP").exists(), "a guard exit is not a job record"
    (tmp / "sq").write_text("")
    r, _, run = job("nosq", "913", good, TL_SQUEUE=str(tmp / "nothing"))
    assert r.returncode == 0 and "not executable" in (run / "ALERT").read_text() and nsub() == n
    r, _, run = job("code", "914", good, TL_EXPECT_CODE="0" * 64)
    assert r.returncode == 1 and "must run b313334" in (run / "ALERT").read_text() and nsub() == n and early(run)
    r, _, run = job("tdm", "915", good, TL_EXPECT_TDMPC2="0" * 64)
    assert r.returncode == 1 and "TDMPC2_DIR" in (run / "ALERT").read_text() and nsub() == n and early(run)
    r, _, run = job("nccl", "916", good, TL_NCCL=str(tmp / "none.so"))
    assert r.returncode == 1 and "NCCL 2.27.7" in (run / "ALERT").read_text() and nsub() == n and early(run)
    (L / "args_reference.json").rename(L / "args_reference.json.off")
    r, _, run = job("noref", "917", good)
    assert r.returncode == 1 and "args_reference.json unusable" in (run / "ALERT").read_text() and nsub() == n and early(run)
    (L / "args_reference.json").write_text(json.dumps({"args": REF_ARGS, "windows_per_step": 160, "imitation_samples_per_step": 320}))
    r, _, run = job("nosplit", "919", good)
    assert r.returncode == 1 and "missing / wrong: split" in (run / "ALERT").read_text() and nsub() == n and early(run)
    (L / "args_reference.json.off").rename(L / "args_reference.json")
    r, _, run = job("novenv", "918", good, TL_PROJECT=str(tmp / "nowhere"))
    assert "timeout -k 5 120 bash \"$HERE/trillium_submit.sh\"" in (AUTO / "trillium_learner.sh").read_text()
    assert r.returncode == 1 and "cannot activate" in (run / "ALERT").read_text() and nsub() == n and early(run)
    return "a clean job (LD_PRELOAD on torchrun, args, gate OK, startup / val500 logged, successor, jobs.log, alive " \
           "ended, caches, no ALERT); a gate difference -> STOP, torchrun killed within a minute; STOP / chain-check " \
           "failure / running job / no squeue / code / TDMPC2 / NCCL / args_reference.json missing or without split / " \
           "venv each end before the successor; the pre-torchrun ones are job records that write STOP, guard exits not"


# ---------------------------------------------------------------------------------------------------------------- 4
SPLIT = "ab" * 32


def b313334_entries():
    """online_entries of b313334's own train_wm320 (pinned; the learner on Trillium runs that code)."""
    f = B313334 / "scripts" / "train" / "train_wm320.py"
    assert f.exists(), f"the b313334 reference {f} is required (B313334_WM)"
    sys.path.insert(0, str(B313334 / "scripts" / "train"))
    sp = importlib.util.spec_from_file_location("train_wm320_b313334", f)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m.online_entries


def grasp(lp: Path, r: int, g: str, n: int = 2) -> list[dict]:
    """A finished grasp of round r: its trajectory files and its result JSON (whole), as the collector writes them."""
    ents = []
    for i in range(n):
        p = f"r{r}/traj/00015/{g}/s{i}.npz"
        (lp / p).parent.mkdir(parents=True, exist_ok=True)
        (lp / p).write_bytes(os.urandom(3000))
        ents.append({"path": p, "simulator": "automate", "condition": "train", "split_sha256": SPLIT, "steps": 64,
                     "grasp": g, "outcome": "seated_fk"})
    (lp / f"r{r}" / "results" / "00015").mkdir(parents=True, exist_ok=True)
    (lp / f"r{r}" / "results" / "00015" / f"{g}.json").write_text(json.dumps({"grasp": g, "entries": ents}))
    return ents


def model_json(lp: Path, r: int, body: bytes = b"m" * 100):
    (lp / f"r{r}").mkdir(parents=True, exist_ok=True)
    (lp / f"r{r}" / "model.pt").write_bytes(body)
    (lp / f"r{r}" / "model.json").write_text(json.dumps({"round": r, "need": 5500, "sha256": hashlib.sha256(body).hexdigest()}))


def finish_round(lp: Path, r: int, ents: list[dict]):
    (lp / f"r{r}" / "manifest.json").write_text(json.dumps({"entries": ents}))
    (lp / f"r{r}" / "DONE").write_text("done\n")


FAKESSH = 'while [ "${1:-}" = -o ] || [ "${1:-}" = -F ]; do shift 2; done; shift; exec bash -c "$*"\n'


def remote(tmp: Path, script: str, env_extra=None, timeout=180) -> subprocess.CompletedProcess:
    """online_automate_remote.sh's functions (TRA_SOURCE_ONLY); the datamover is a local shim (TRI_SSH runs the
    command here; rsync's server side runs locally too); Trillium's scratch / project = <tmp>/tri, <tmp>/proj."""
    shim(tmp / "bin", "fakessh", FAKESSH)
    (tmp / "lp" / "logs").mkdir(parents=True, exist_ok=True)
    env = {"TRA_SOURCE_ONLY": "1", "TRI_SSH": str(tmp / "bin" / "fakessh"), "TRI_HOST": "tri-dm",
           "TRI_BASE": str(tmp / "tri"), "TRI_PROJ": str(tmp / "proj"), **(env_extra or {})}
    pre = (f"source {AUTO}/online_automate_remote.sh r1 p1 {tmp}/lp {tmp}/gr 5 3000 11G 400% 5 3; "
           f"LOG={tmp}/lp/logs/online.log; olog() {{ echo \"$*\" >> \"$LOG\"; }}; ")
    return sh(pre + script, env, timeout, tmp / "bin")


def test_upload(tmp: Path) -> str:
    online_entries = b313334_entries()
    lp, rp = tmp / "lp", tmp / "tri" / "pools" / "p1"
    lg, ALERT = lp / "logs" / "online.log", lp / "logs" / "ALERT"
    model_json(lp, 1)
    e0 = grasp(lp, 1, "00015_g00")
    # a pass whose trajectory transfer leaves a file missing on Trillium: the "OK" check fails, no result JSON goes up
    real = shutil.which("rsync")
    assert real, "rsync is required"
    shim(tmp / "bin", "rsync", f'if [[ "$*" == *files-from=*upload_r1.*.traj* ]] && [ -e {tmp}/break_traj ]; then '
                               f'{real} "$@"; rc=$?; rm -f {tmp}/tri/pools/p1/r1/traj/00015/00015_g00/s1.npz; exit $rc; fi\n'
                               f'exec {real} "$@"\n')
    (tmp / "break_traj").touch()
    r = remote(tmp, "upload_pass 1; echo rc=$?")
    assert "rc=1" in r.stdout and not (rp / "r1" / "results").exists(), (r.stdout, r.stderr)
    assert "MISSING r1/traj/00015/00015_g00/s1.npz" in lg.read_text(), ("the missing files are logged", lg.read_text(), (lp / "logs" / "remote.err").read_text()[-3000:])
    assert online_entries(rp, SPLIT) == ([], []), "the learner reads nothing: no result JSON without its trajectories"
    (tmp / "break_traj").unlink()
    # verify_remote fails closed on an empty answer and on a transport failure
    (tmp / "one.list").write_text("r1/traj/00015/00015_g00/s0.npz\n")
    shim(tmp / "bin", "vempty", f'[[ "$*" == *MISSING* ]] && {{ cat > /dev/null; exit 0; }}; exec {tmp}/bin/fakessh "$@"\n')
    shim(tmp / "bin", "vdead", f'[[ "$*" == *MISSING* ]] && {{ echo "Connection reset" >&2; exit 255; }}; exec {tmp}/bin/fakessh "$@"\n')
    assert "rc=0" in remote(tmp, f"verify_remote {tmp}/one.list; echo rc=$?").stdout
    assert "rc=1" in remote(tmp, f"verify_remote {tmp}/one.list; echo rc=$?", {"TRI_SSH": str(tmp / "bin" / "vempty")}).stdout
    assert "<empty answer>" in lg.read_text()
    assert "rc=1" in remote(tmp, f"verify_remote {tmp}/one.list; echo rc=$?", {"TRI_SSH": str(tmp / "bin" / "vdead")}).stdout
    assert "failed (exit 255" in lg.read_text()
    # trajectories first: after upload_traj alone the learner still reads nothing; after the results it reads the grasp
    assert "rc=0" in remote(tmp, "upload_traj 1 $P/logs/t; echo rc=$?").stdout
    assert online_entries(rp, SPLIT) == ([], [])
    assert "rc=0" in remote(tmp, "upload_results 1 $P/logs/t; echo rc=$?").stdout
    got, rounds = online_entries(rp, SPLIT)
    assert rounds == [] and len(got) == 2 and all(e["partial"] for e in got), "streamed: read while collected"
    for f in (lp / "logs").glob("t.*"):
        f.unlink()
    # the stream (in the background, per-process list files) with its .origin; ends at the flag file
    e1 = grasp(lp, 1, "00015_g01")
    (lp / "r1" / "results" / "00015" / "00015_g02.json").write_text(json.dumps({"error": "crash", "entries": [{"path": "r1/traj/x.npz"}]}))
    r = remote(tmp, "stream_round 1 & S=$!; sleep 2.5; touch $P/logs/stream_r1.stop; t0=$(date +%s); wait $S; "
                    "echo rc=$? dt=$(( $(date +%s) - t0 ))", {"STREAM_S": "1"}, timeout=60)
    assert "rc=0" in r.stdout and int(r.stdout.split("dt=")[1]) <= 3, (r.stdout, r.stderr)
    assert len(online_entries(rp, SPLIT)[0]) == 4 and not (rp / "r1" / "results" / "00015" / "00015_g02.json").exists()
    want = f"pool={lp} model_sha256={hashlib.sha256(b'm' * 100).hexdigest()}"
    assert (rp / "r1" / ".origin").read_text().strip() == want
    assert not list((lp / "logs").glob("upload_r1.*")), "the list files are removed"
    (lp / "logs" / "stream_r1.stop").unlink()
    # publish: manifest then DONE; the remote manifest sha equals the local one; only the round's data goes up
    finish_round(lp, 1, e0 + e1)
    r = remote(tmp, "publish_round 1; echo rc=$?")
    assert "rc=0" in r.stdout, (r.stdout, r.stderr)
    got, rounds = online_entries(rp, SPLIT)
    assert rounds == ["r1"] and len(got) == 4 and not any(e["partial"] for e in got)
    assert not (rp / "r1" / "model.pt").exists()
    assert "rc=0" in remote(tmp, "publish_round 1; echo rc=$?").stdout, "already published, same manifest"
    # K1: sha256sum failing (exit 255), answering nothing or junk never publishes, never refuses: a retry
    for name, body in (("shadead", 'echo "Broken pipe" >&2; exit 255'), ("shaempty", "exit 0"), ("shajunk", "echo 'sha256sum: x'; exit 0")):
        shim(tmp / "bin", name, f'[[ "$*" == *sha256sum* ]] && {{ {body}; }}; exec {tmp}/bin/fakessh "$@"\n')
        na = nlines(ALERT)
        r = remote(tmp, "publish_round 1; echo rc=$?", {"TRI_SSH": str(tmp / "bin" / name)})
        assert "rc=1" in r.stdout and nlines(ALERT) == na, (name, r.stdout, r.stderr)
    (lp / "logs" / "remote.fails").write_text("0\n")
    src = "".join((AUTO / f).read_text() for f in ("online_automate_remote.sh", "trillium_remote_lib.sh", "trillium_archive.sh"))
    assert not re.search(r"""\$\(\s*rcmd(_in)?\s+(?:"(?:[^"\\]|\\.)*"|'[^']*')\s*\|""", src), \
        "no remote answer goes through a pipe unchecked (K1)"
    (rp / "r1" / "manifest.json").write_text("{}")
    assert "rc=2" in remote(tmp, "publish_round 1; echo rc=$?").stdout and "another round" in ALERT.read_text()
    # R3: a round whose remote .origin differs is refused; a remote round with DONE is never streamed into
    model_json(lp, 2, b"other")
    e2 = grasp(lp, 2, "00015_g00")
    (rp / "r2").mkdir(parents=True)
    (rp / "r2" / ".origin").write_text("pool=/elsewhere model_sha256=x\n")
    assert "rc=2" in remote(tmp, "stream_round 2; echo rc=$?", {"STREAM_S": "1"}).stdout
    finish_round(lp, 2, e2)
    assert "rc=2" in remote(tmp, "publish_round 2; echo rc=$?").stdout and not (rp / "r2" / "results").exists()
    assert ALERT.read_text().count("/.origin is 'pool=/elsewhere") == 2
    model_json(lp, 3)
    grasp(lp, 3, "00015_g00")
    (rp / "r3").mkdir(parents=True)
    (rp / "r3" / "DONE").write_text("x")
    assert "rc=3" in remote(tmp, "stream_round 3; echo rc=$?", {"STREAM_S": "1"}).stdout and not (rp / "r3" / "results").exists()
    assert "already has DONE: no streaming" in ALERT.read_text()
    # no remote file name a reader could take for a result or trajectory (rsync's temp / partial names)
    assert not [p for p in rp.rglob("*") if p.name.startswith(".") and p.name.endswith(".json")]
    # mirror: DONE.json there -> copied; gone there -> removed here; Trillium's ALERT / STOP lines into online.log once
    run = tmp / "tri" / "runs" / "r1"
    run.mkdir(parents=True)
    (run / "log.jsonl").write_text(json.dumps({"event": "start", "step": 0, "args": {"online": str(rp)}}) + "\n")
    (run / "DONE.json").write_text("{}")
    assert "rc=0" in remote(tmp, "mirror_learner; echo rc=$?").stdout and (lp / "learner" / "r1" / "DONE.json").exists()
    (run / "DONE.json").unlink()
    (run / "ALERT").write_text("a1 hang\n")
    remote(tmp, "mirror_learner")
    assert not (lp / "learner" / "r1" / "DONE.json").exists(), "a stale DONE.json is removed"
    (run / "ALERT").write_text("a1 hang\na2 slow\n")
    (run / "STOP").write_text("s1 gate\n")
    remote(tmp, "mirror_learner")
    t = lg.read_text()
    assert t.count("Trillium ALERT: a1 hang") == 1 and t.count("Trillium ALERT: a2 slow") == 1 and "Trillium STOP: s1 gate" in t, t[-1500:]
    a = ALERT.read_text()
    assert a.count("Trillium ALERT: a1 hang") == 1 and a.count("Trillium ALERT: a2 slow") == 1 and a.count("Trillium STOP: s1 gate") == 1
    remote(tmp, "mirror_learner")
    assert ALERT.read_text() == a, "unchanged files are not reported again"
    (run / "STOP").write_text("s2 gate\n")                          # rewritten in place: same inode and size
    later = time.time() + 5
    os.utime(run / "STOP", (later, later))
    remote(tmp, "mirror_learner")
    assert ALERT.read_text().count("Trillium STOP: s2 gate") == 1, "a rewritten STOP is mirrored again"
    (lp / "learner" / "r1" / ".STOP.seen").write_text("")
    remote(tmp, "mirror_learner")
    assert ALERT.read_text().count("Trillium STOP: s2 gate") == 2, "an empty .seen counts as never seen"
    (run / "ALERT").unlink()
    (run / "STOP").unlink()
    assert remote(tmp, "online_mismatch").stdout.strip() == ""
    (run / "log.jsonl").write_text(json.dumps({"event": "start", "step": 0, "args": {"online": "/elsewhere"}}) + "\n")
    remote(tmp, "mirror_learner")
    assert remote(tmp, "online_mismatch").stdout.strip() == "/elsewhere"
    # the online-path mismatch in wait_round: one ALERT, no round starts; STOP ends the wait
    na = ALERT.read_text().count("reads --online /elsewhere")
    r = remote(tmp, f"(sleep 2; touch {lp}/STOP) & wait_round 4; echo rc=$?", {"POLL_S": "0.3"}, timeout=60)
    assert ALERT.read_text().count("reads --online /elsewhere") == na + 1 and not (lp / "r4" / "model.pt").exists(), r.stdout
    (lp / "STOP").unlink()
    # the datamover unreachable: every call fails with 255 -> an ALERT after TRI_FAIL_ALERT failures, no prompt
    shim(tmp / "bin", "deadssh", "echo 'ssh: connect to host tri-dm port 22: Connection timed out' >&2; exit 255\n")
    (lp / "logs" / "remote.fails").write_text("0\n")
    remote(tmp, "for i in 1 2 3; do rcmd true; done", {"TRI_SSH": str(tmp / "bin" / "deadssh"), "TRI_FAIL_ALERT": "3"})
    al = ALERT.read_text()
    assert "datamover unreachable: 3 consecutive failures" in al and "Connection timed out" in al, al
    assert "Connection timed out" in (lp / "logs" / "remote.err").read_text()
    remote(tmp, "for i in 1 2 3; do rcmd true; done", {"TRI_SSH": str(tmp / "bin" / "deadssh"), "TRI_FAIL_ALERT": "0"})
    assert ALERT.read_text().count("datamover unreachable") == 2, "TRI_FAIL_ALERT=0 falls back to 6 (never divides by 0)"
    remote(tmp, "rcmd true")
    assert (lp / "logs" / "remote.fails").read_text().strip() == "0", "a success resets the count"
    shim(tmp / "bin", "emptyssh", "exit 0\n")
    for s in ("deadssh", "emptyssh"):
        remote(tmp, "rcmd true")
        r = remote(tmp, "resolve_remote; echo rc=$?", {"TRI_SSH": str(tmp / "bin" / s), "TRI_BASE": "", "TRI_PROJ": ""})
        assert "rc=1" in r.stdout and (lp / "logs" / "remote.fails").read_text().strip() == "1", (s, "one failure counted once")
    assert not list((lp / "logs").glob("remote.fails.tmp*"))
    assert "-o BatchMode=yes -o ControlMaster=no -o ConnectTimeout=30 -o ServerAliveInterval=15 -o ServerAliveCountMax=4" in src
    assert "--timeout=300 --partial-dir=.rsync-partial" in src and 'timeout -k 5 "$t"' in src
    r = sh(f"source {AUTO}/online_automate_remote.sh r1 p1 {lp} {tmp}/gr 5 3000 11G 400% 5 3; "
           f"echo hello | rcmd 'cat > {tmp}/stdin_seen'; echo rc=$?",
           {"TRA_SOURCE_ONLY": "1", "TRI_SSH": str(tmp / "bin" / "fakessh"), "TRI_BASE": str(tmp / "tri"), "TRI_PROJ": str(tmp / "proj")},
           path_dir=tmp / "bin")
    assert "rc=0" in r.stdout and (tmp / "stdin_seen").read_text() == "", "rcmd reads stdin from /dev/null"
    # on_exit kills only this shell's own children with the start time recorded at spawn: an unrelated process that
    # holds the recorded PID (a reused PID) survives, an own child with another start time survives, an own child with
    # its recorded start time dies with its descendants
    other = subprocess.Popen(["sleep", "300"])
    try:
        r = remote(tmp, f"SPID={other.pid}; SPID_T=$(pstat {other.pid} 20); PUBPID={other.pid}; PUBPID_T=$SPID_T; R=9; on_exit; "
                        f"bash -c 'sleep 300 & echo $! > {tmp}/gc; wait' & SPID=$!; sleep 0.5; SPID_T=$(pstat $SPID 20); "
                        "sleep 300 & PUBPID=$!; PUBPID_T=123; K=$PUBPID; S=$SPID; on_exit; kill -0 $K && echo pub-alive; kill $K; "
                        "kill -0 $S 2>/dev/null || echo s-dead; [ -z \"$SPID$PUBPID\" ] && echo cleared", timeout=60)
        time.sleep(0.5)
        assert other.poll() is None, "an unrelated process holding the recorded PID survives"
        gc = (tmp / "gc").read_text().strip()
        st = Path(f"/proc/{gc}/stat")
        assert not st.exists() or st.read_text().rsplit(") ", 1)[1].split()[0] == "Z", "the grandchild is killed too"
        assert "pub-alive" in r.stdout and "s-dead" in r.stdout and "cleared" in r.stdout, (r.stdout, r.stderr)
    finally:
        other.kill()
        other.wait()
    (lp / "logs" / "stream_r9.stop").unlink()
    # kept checkpoints archived to the project side (temp + rename); a changed file is archived again
    pr = tmp / "proj" / "automate" / "runs" / "r1"
    (run / "step5000.pt").write_bytes(b"k" * 10)
    remote(tmp, "archive_checkpoints")
    assert (pr / "step5000.pt").read_bytes() == b"k" * 10
    (run / "step5000.pt").write_bytes(b"K" * 20)
    (run / "step10000.pt").write_bytes(b"n" * 10)
    remote(tmp, "archive_checkpoints")
    assert (pr / "step5000.pt").read_bytes() == b"K" * 20 and (pr / "step10000.pt").exists()
    assert not [p for p in pr.iterdir() if p.name.startswith(".")]
    # trillium_archive.sh: its own process (local STOP does not stop it), the transfer timeout for the copy, the
    # Trillium ALERT mirror (each line once, also with the rounds' mirror), its own lock, stop file and restart
    arch, alog = AUTO / "trillium_archive.sh", lp / "logs" / "archive.log"
    shim(tmp / "bin", "slowssh", f'[[ "$*" == *out-format* ]] && sleep 2; exec {tmp}/bin/fakessh "$@"\n')
    aenv = {"TRI_SSH": str(tmp / "bin" / "slowssh"), "TRI_BASE": str(tmp / "tri"), "TRI_PROJ": str(tmp / "proj"),
            "TRI_LEARNER_PROJECT": str(tmp / "proj" / "automate"), "POLL_S": "1", "TRI_CMD_TIMEOUT": "1", "TRA_UNCAPPED": "1"}
    r = sh(f"bash {arch} r1 {lp}", {**aenv, "TRA_UNCAPPED": ""}, path_dir=tmp / "bin")
    assert r.returncode == 1 and "not inside a qingxin-* scope" in r.stdout
    r = sh(f"bash {arch} r1 {lp}", {**aenv, "TRI_LEARNER_PROJECT": "/project/x/automate"}, path_dir=tmp / "bin")
    assert r.returncode == 1 and "archiver refused" in ALERT.read_text()
    (lp / "STOP").write_text("rounds stopped\n")
    (run / "ALERT").write_text("a1 hang\na2 slow\na3 late\n")
    (run / "step15000.pt").write_bytes(b"f" * 10)
    start = lambda: subprocess.Popen(["bash", str(arch), "r1", str(lp)], env=clean_env(tmp / "bin", aenv),  # noqa: E731
                                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    pa, t0 = start(), time.time()
    while not (pr / "step15000.pt").exists() and time.time() - t0 < 30:
        time.sleep(0.3)
    assert (pr / "step15000.pt").exists() and pa.poll() is None, "archived under the transfer timeout; local STOP ignored"
    r = sh(f"bash {arch} r1 {lp}", aenv, path_dir=tmp / "bin")
    assert r.returncode == 1 and "another trillium_archive.sh runs" in r.stdout
    remote(tmp, "mirror_learner")
    time.sleep(1.5)
    assert ALERT.read_text().count("Trillium ALERT: a3 late") == 1 and "Trillium ALERT: a3 late" in alog.read_text()
    (lp / "archive.STOP").touch()
    assert pa.wait(timeout=15) == 0 and "archive.STOP: the archiver ends" in alog.read_text()
    (lp / "archive.STOP").unlink()
    pa = start()
    time.sleep(1.2)                                                     # inside a slow (2 s) copy
    pa.kill()
    pa.wait()
    assert sh(f"flock -n {lp}/.archive.lock true").returncode == 0, "the children of a killed archiver hold no lock"
    time.sleep(2.5)
    pa = start()
    time.sleep(1.5)
    (run / "DONE.json").write_text("{}")
    assert pa.wait(timeout=30) == 0 and "the learner has DONE.json: the archiver ends" in alog.read_text()
    (lp / "STOP").unlink()
    return "streaming (trajectories, OK check with MISSING logged, results; empty / failed check fail closed); " \
           ".origin written and checked, stream flag stops within 3 s; publish manifest then DONE, sha256sum failure / " \
           "empty / junk = retry (K1); origin / DONE refusals; mirror DONE.json + Trillium ALERT/STOP lines once; " \
           "online mismatch ALERT in wait_round; datamover ALERT (TRI_FAIL_ALERT 0 safe), resolve_remote counts once; " \
           "stdin /dev/null; on_exit spares a reused PID and kills only its own children's trees; archive re-archives a changed file; trillium_archive.sh: caps / $PROJECT refusals, " \
           "ignores the rounds' STOP, copy under the transfer timeout, ALERT mirror once, own lock, own stop file, " \
           "restart, ends at DONE.json, a killed archiver's children hold no lock; mirror keyed on inode / size / " \
           "mtime (rewritten STOP again, empty .seen = unseen)"


def test_gate(tmp: Path) -> str:
    run = tmp / "tri" / "runs" / "r1"
    run.mkdir(parents=True)
    (tmp / "lp" / "r1").mkdir(parents=True)
    (tmp / "lp" / "r2").mkdir(parents=True)
    rp = str(tmp / "tri" / "pools" / "p1")
    torch.save({"step": 5000}, run / "last.pt")
    r = remote(tmp, "try_pull 1 5500 last.pt -1; echo rc=$?")
    assert "rc=1" in r.stdout and (tmp / "lp" / "r1" / "model.pt.tmp").exists() and not (tmp / "lp" / "r1" / "model.pt").exists()
    assert not (tmp / "lp" / "r1" / "model.json").exists()
    torch.save({"step": 5500}, run / "last.pt")
    r = remote(tmp, "try_pull 1 5500 last.pt -1; echo rc=$?")
    m = json.loads((tmp / "lp" / "r1" / "model.json").read_text())
    assert "rc=0" in r.stdout and m["step"] == 5500 and m["need"] == 5500 and \
        m["sha256"] == hashlib.sha256((tmp / "lp" / "r1" / "model.pt").read_bytes()).hexdigest(), (r.stdout, r.stderr, m)
    assert not list((tmp / "lp" / "r1").glob("*.tmp")), "model.json and model.pt moved into place"
    # wait_round: round 2 needs max(10500, read_1 + 1000) = 11000; the learner is down (no alive) but a kept
    # checkpoint passes: the round starts anyway (no live learner needed)
    log = [{"event": "start", "step": 0, "args": {"online": rp}}, {"event": "data", "step": 10000, "online_rounds": ["r1"]},
           {"step": 12500}]
    (run / "log.jsonl").write_text("\n".join(json.dumps(x) for x in log) + "\n")
    torch.save({"step": 10500}, run / "last.pt")                       # last.pt below need (as if saved early)
    torch.save({"step": 12000}, run / "step12000.pt")
    r = remote(tmp, "wait_round 2; echo rc=$?", {"POLL_S": "0.2"}, timeout=120)
    m = json.loads((tmp / "lp" / "r2" / "model.json").read_text())
    assert "rc=0" in r.stdout and m["step"] == 12000 and m["need"] == 11000 and m["read_prev"] == 10000 and \
        m["source"].endswith("step12000.pt"), (r.stdout, r.stderr, m)
    return "gate on the pulled checkpoint (tmp kept below need, no model.json); model.json then model.pt atomically; " \
           "a kept step*.pt passes while the learner is down"


# ---------------------------------------------------------------------------------------------------------------- 5
FAKE_JOB = r"""#!/bin/bash
# fake online_job.sh <code> <switches> <job dir> <workers> <mem> <cpu> <gpu> <prepare args...>: records its arguments;
# --mode collect writes two finished grasps (2 s apart, so a stream pass sees the first), then manifest.json and DONE;
# a selection mode writes summary.json (strict success from $FAKE_SUCC/<round>_<mode>) and job.json
J=$3; shift 7
echo "$J $*" >> "$FAKE_JOBS"
mode=""; R=""; prev=""; for a in "$@"; do case $prev in --mode) mode=$a ;; --round) R=$a ;; esac; prev=$a; done
if [ "$mode" = collect ]; then
  "$FAKE_PY" - "$J" "$R" <<'EOF'
import json, os, sys, time
from pathlib import Path
d, R = Path(sys.argv[1]), int(sys.argv[2])
ents = []
for k in range(2):
    g = f"00015_g{k:02d}"
    e = []
    for i in range(2):
        p = f"r{R}/traj/00015/{g}/s{i}.npz"
        (d.parent / p).parent.mkdir(parents=True, exist_ok=True)
        (d.parent / p).write_bytes(os.urandom(2000))
        e.append({"path": p, "simulator": "automate", "condition": "train", "split_sha256": "ab" * 32, "steps": 64,
                  "grasp": g, "outcome": "seated_fk"})
    (d / "results" / "00015").mkdir(parents=True, exist_ok=True)
    (d / "results" / "00015" / f"{g}.json").write_text(json.dumps({"grasp": g, "entries": e}))
    ents += e
    time.sleep(2)
(d / "manifest.json").write_text(json.dumps({"entries": ents}))
(d / "DONE").write_text("done\n")
EOF
else
  R=$(basename "$(dirname "$J")"); R=${R#r}
  [ -n "${FAKE_EXIT4:-}" ] && [ "$mode" = act_done ] && { sleep 8; exit 4; }
  s=$(cat "$FAKE_SUCC/${R}_$mode" 2>/dev/null || echo 0.1)
  mkdir -p "$J"
  printf '{"groups": {"all": {"strict_success": %s, "success": %s}}, "strict_angle": "symmetric", "gpu_placements": {"1": 5}}\n' "$s" "$s" > "$J/summary.json"
  echo '{"seed": 0, "starts": 4, "grasps": [{"grasp": "a"}, {"grasp": "b"}]}' > "$J/job.json"
fi
"""


def test_main_e2e(tmp: Path) -> str:
    online_entries = b313334_entries()
    live = tmp / "live" / "world_model"
    (live / "scripts").mkdir(parents=True)
    ign = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(WM / "src", live / "src", ignore=ign)
    shutil.copytree(AUTO, live / "scripts" / "automate", ignore=ign)
    shutil.copytree(WM / "scripts" / "online", live / "scripts" / "online", ignore=ign)
    (live / "scripts" / "automate" / "online_job.sh").write_text(FAKE_JOB)
    script = live / "scripts" / "automate" / "online_automate_remote.sh"
    shim(tmp / "bin", "fakessh", FAKESSH)
    real = shutil.which("rsync")
    shim(tmp / "bin", "rsync", 'if [ -n "${SLOW_MANIFEST:-}" ] && [[ "$*" == *manifest.json* ]] && [[ "$*" != *--server* ]]; then '
                               f'echo $$ >> "$SLOW_MANIFEST"; sleep 60; fi\nexec {real} "$@"\n')
    lh = subprocess.run(["bash", "-c", f"source {AUTO}/caps.sh; source {AUTO}/collect_lib.sh; cl_code_hash {live}"],
                        capture_output=True, text=True).stdout.strip()
    assert re.fullmatch(r"[0-9a-f]{64}", lh), lh
    # the collection (plan.json without a split file) and its split identity in both learners' start records
    gr = tmp / "gr"
    (gr / "inputs").mkdir(parents=True)
    (gr / "plan.json").write_text(json.dumps({"plan_sha": "p" * 64, "split": {"name": "fake_split"}}))
    (gr / "inputs" / "switches.env").write_text("")
    S = {"name": "fake_split", "file": None, "sha256": None, "plan_sha": "p" * 64}

    def trillium(scr: Path, first: dict | None = None):
        rrun, rpool = scr / "automate" / "runs" / "r1", scr / "automate" / "pools" / "p1"
        rrun.mkdir(parents=True)
        (rpool / "r1").mkdir(parents=True)
        (rrun / "code.sha256").write_text(lh + "\n")
        recs = [first or start_rec(tri_args(str(rpool)), S), {"event": "data", "step": 7000, "online_rounds": ["r1"]},
                {"event": "data", "step": 12000, "online_rounds": ["r1", "r2"]}, {"step": 17000}]
        (rrun / "log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in recs))
        torch.save({"step": 17000}, rrun / "last.pt")
        (rrun / "step5000.pt").write_bytes(b"k" * 10)
        return rrun, rpool

    scr, projroot = tmp / "scr", tmp / "projroot"
    RRUN, RPOOL = trillium(scr)
    (tmp / "rs2.log").write_text(json.dumps(start_rec(REF_ARGS, S)) + "\n")
    succ = tmp / "succ"
    succ.mkdir()
    for R, s in ((1, 0.5), (2, 0.4), (3, 0.3)):
        (succ / f"{R}_wm").write_text(str(s))
    base = {"TRA_UNCAPPED": "1", "TRI_SSH": str(tmp / "bin" / "fakessh"), "SCRATCH": str(scr), "PROJECT": str(projroot),
            "TRI_LEARNER_PROJECT": str(projroot / "automate"), "LEARNER_REF": str(live), "RS2_LEARNER_LOG": str(tmp / "rs2.log"),
            "POLL_S": "1", "STREAM_S": "1", "FAKE_JOBS": str(tmp / "jobs.txt"), "FAKE_SUCC": str(succ), "FAKE_PY": sys.executable}
    args = lambda lp, g=gr: f"r1 p1 {lp} {g} 5 3000 11G 400% 5 3"  # noqa: E731
    # the archiver first (its own process), then the rounds; the rounds end on their own, the archiver at DONE.json
    lp = tmp / "lp"
    alog, lg = lp / "logs" / "archive.log", lp / "logs" / "online.log"
    pa = subprocess.Popen(["bash", str(live / "scripts" / "automate" / "trillium_archive.sh"), "r1", str(lp)],
                          env=clean_env(tmp / "bin", base), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t0 = time.time()
    while not (alog.exists() and "archiving" in alog.read_text()) and time.time() - t0 < 60:
        time.sleep(0.3)
    with open(tmp / "main.out", "w") as fo:
        pr = subprocess.run(["bash", str(script), *args(lp).split()], env=clean_env(tmp / "bin", base),
                            stdin=subprocess.DEVNULL, stdout=fo, stderr=subprocess.STDOUT, timeout=900)
    out = (tmp / "main.out").read_text() + (lg.read_text() if lg.exists() else "")
    assert pr.returncode == 0, out[-5000:]
    assert pa.poll() is None, "the archiver outlives the rounds"
    (RRUN / "DONE.json").write_text("{}")
    assert pa.wait(timeout=60) == 0 and "the learner has DONE.json: the archiver ends" in alog.read_text()
    t = lg.read_text()
    for k in ("args gate: the Trillium learner's start record matches", "split identity: the Trillium learner, the rs2 learner",
              "round 1 published", "round 2 published", "round 3 published", "two rounds without improvement; rounds end after round 3"):
        assert k in t, (k, t[-3000:])
    jobs = (tmp / "jobs.txt").read_text().splitlines()
    need = {1: 5500, 2: 10500, 3: 15500}
    for R in (1, 2, 3):
        mine = [j for j in jobs if j.startswith(f"{lp}/r{R}")]
        assert len(mine) == 3 and all(f"--min-step {need[R]}" in j for j in mine), (R, mine)
        assert any("--mode collect" in j and "--split train" in j for j in mine)
    got, rounds = online_entries(RPOOL, SPLIT)
    assert rounds == ["r1", "r2", "r3"] and len(got) == 12, rounds
    for R in (1, 2, 3):
        assert (RPOOL / f"r{R}" / ".origin").read_text().startswith(f"pool={lp} model_sha256=")
    assert (projroot / "automate" / "runs" / "r1" / "step5000.pt").exists(), "archived"
    assert not list((lp / "logs").glob("upload_r*")), "no list files left"
    assert not (lp / "logs" / "ALERT").exists(), (lp / "logs" / "ALERT").read_text()

    # refusals: not in a caps scope; QX_WORKER_GPU; the pool lock; $PROJECT; args gate; split; gate crash
    def refused(name: str, want: str, g=gr, **kw):
        r = sh(f"bash {script} {args(tmp / name, g)}", {**base, **kw}, timeout=300, path_dir=tmp / "bin")
        al = tmp / name / "logs" / "ALERT"
        txt = r.stdout + (al.read_text() if al.exists() else "")
        assert r.returncode == 1 and want in txt, (want, r.returncode, txt[-2000:], r.stderr[-1000:])
        return txt

    refused("c1", "not inside a qingxin-* scope", TRA_UNCAPPED="")
    refused("c2", "GPU 1 only", QX_WORKER_GPU="0")
    (tmp / "c3").mkdir()
    r = sh(f"exec 9>>{tmp}/c3/.lock; flock -n 9; bash {script} {args(tmp / 'c3')}", base, timeout=60, path_dir=tmp / "bin")
    assert r.returncode == 1 and "another online_automate_remote.sh runs" in r.stdout, (r.stdout, r.stderr)
    refused("c4", "the learner's project folder is", TRI_LEARNER_PROJECT="/project/elsewhere/automate")
    (tmp / "rs2_seed.log").write_text(json.dumps(start_rec({**REF_ARGS, "seed": 1}, S)) + "\n")
    refused("c5", "args gate: the Trillium learner's start record differs", RS2_LEARNER_LOG=str(tmp / "rs2_seed.log"))
    (tmp / "rs2_split.log").write_text(json.dumps(start_rec(REF_ARGS, {**S, "plan_sha": "q" * 64})) + "\n")
    refused("c6", "args gate: the Trillium learner's start record differs", RS2_LEARNER_LOG=str(tmp / "rs2_split.log"))
    gr2 = tmp / "gr2"
    shutil.copytree(gr, gr2)
    (gr2 / "plan.json").write_text(json.dumps({"plan_sha": "z" * 64, "split": {"name": "fake_split"}}))
    refused("c7", "refused: split identity", g=gr2)
    scr2 = tmp / "scr2"
    trillium(scr2, {**start_rec({}, S), "args": "not a dict"})
    refused("c8", "refused: args gate crash", SCRATCH=str(scr2))
    # the round's .origin is checked before its collection: a remote round with DONE, or another .origin, refuses
    scr6, scr7 = tmp / "scr6", tmp / "scr7"
    trillium(scr6)[1].joinpath("r1", "DONE").write_text("x")
    txt = refused("c10", "already has DONE while the local round 1 is not done", SCRATCH=str(scr6))
    assert "the checkpoint archiver is not running" in txt
    trillium(scr7)[1].joinpath("r1", ".origin").write_text("pool=/elsewhere model_sha256=x\n")
    refused("c11", "/.origin is 'pool=/elsewhere", SCRATCH=str(scr7))
    assert not [j for j in (tmp / "jobs.txt").read_text().splitlines() if "/c10/" in j or "/c11/" in j], "nothing collected"
    # the exit cleans up: a start_success stop (exit 1) while the background publish hangs in rsync; the publish tree
    # is killed, no process keeps the pool lock, a restart is not blocked
    scr5 = tmp / "scr5"
    trillium(scr5)
    t0 = time.time()
    refused("c9", "start_success stop", SCRATCH=str(scr5), SLOW_MANIFEST=str(tmp / "slow.pids"), FAKE_EXIT4="1")
    dt = time.time() - t0
    pids = (tmp / "slow.pids").read_text().split()
    assert pids and dt < 45, (pids, dt)
    time.sleep(1)
    assert not [q for q in pids if subprocess.run(["kill", "-0", q], capture_output=True).returncode == 0], "publish killed"
    assert sh(f"flock -n {tmp}/c9/.lock true").returncode == 0, "no orphan holds the pool lock"
    return "archiver + 3 rounds end to end: $SCRATCH / $PROJECT resolved, args gate, split identity, --min-step 5500 / " \
           "10500 / 15500 on every job, streaming + background publish, .origin, b313334 reads r1-r3 complete, stop " \
           "rule, no ALERT; the archiver outlives the rounds and ends at DONE.json; refusals: caps scope, " \
           "QX_WORKER_GPU, lock, $PROJECT, args gate (seed, split), split identity, args gate crash, remote DONE / " \
           "other .origin before collecting (archiver-missing ALERT); exit kills a hanging publish, lock free"


def test_verbatim(tmp: Path) -> str:
    oa, rem, rl = ((AUTO / f).read_text() for f in ("online_automate.sh", "online_automate_remote.sh", "rounds_lib.sh"))
    blk = lambda s: s[s.index("  for m in act_done wm; do"):s.index("rounds end after round $R\"; break; fi") + 40]  # noqa: E731
    assert blk(oa) == blk(rem), "the selection / stop loop drifted from online_automate.sh"
    for name in ("success_of", "paired", "act_done_options", "stop_on_start_success"):
        a = oa[oa.index(f"\n{name}() {{") + 1:oa.index("\n}\n", oa.index(f"\n{name}() {{")) + 3]
        b = rl[rl.index(f"\n{name}() {{") + 1:rl.index("\n}\n", rl.index(f"\n{name}() {{")) + 3]
        assert a == b, name
    assert "<<'ALLOW'" in oa and "ROUND_CODE_ALLOW=$(sed -n \"/<<'ALLOW'$/,/^ALLOW$/p\" \"$LIVE/scripts/automate/online_automate.sh\"" in rem
    return "selection / stop block and rounds_lib.sh = online_automate.sh's; ROUND_CODE_ALLOW read from online_automate.sh"


if __name__ == "__main__":
    tests = [("1 test_schedule", test_schedule), ("2 test_watchdog_chain", test_watchdog_chain),
             ("3 test_learner_job", test_learner_job), ("3b test_learner_main", test_learner_main),
             ("4 test_upload", test_upload), ("4b test_gate", test_gate), ("5 test_main_e2e", test_main_e2e),
             ("5b test_verbatim", test_verbatim)]
    only = sys.argv[1:]
    for name, fn in tests:
        if only and not any(o in name for o in only):
            continue
        tmp = Path(tempfile.mkdtemp())
        try:
            print(name, "OK:", fn(tmp), flush=True)
        finally:
            subprocess.run(["chmod", "-R", "u+w", str(tmp)])
            shutil.rmtree(tmp, ignore_errors=True)
