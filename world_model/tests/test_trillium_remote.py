"""CPU tests of the Trillium learner chain and the rs2 remote rounds (2026-11-29; scripts/automate/trillium_lib.py,
trillium_learner.sh, trillium_submit.sh, online_automate_remote.sh, rounds_lib.sh). Fake ssh / sbatch / squeue /
nvidia-smi through PATH shims and fake trees; no GPU, no network, nothing on Trillium.

  1 schedule: s_R, round_ready, learner_state parsing (online_automate.sh's semantics on a mirrored log)
  2 watchdog_step decisions, hang_policy, chain_decision (DONE.json / STOP)
  3 trillium_learner.sh: freezing the code (expected hash, a changed copy refused), the successor (submitted with
    afterany:<job> unless one is pending; never after DONE.json / STOP), USR1 forwarded to the ranks only, the hang
    watchdog's kill of the process group (ALERT, hangs.log, STOP after 3 hangs in 24 h), trillium_submit.sh's options
  4 online_automate_remote.sh: upload (rsync over the datamover shim to r<R>.part, every entry checked, mv to r<R>;
    train_wm320.online_entries never sees a half-copied round), an incomplete remote r<R> refused, pull_model's step
    check; rounds_lib.sh's functions identical to online_automate.sh's

    python tests/test_trillium_remote.py
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WM = HERE.parent
AUTO = WM / "scripts" / "automate"
sys.path.insert(0, str(WM / "src"))
sys.path.insert(0, str(WM / "scripts" / "train"))
spec = importlib.util.spec_from_file_location("trillium_lib", AUTO / "trillium_lib.py")
TL = importlib.util.module_from_spec(spec)
spec.loader.exec_module(TL)


def sh(script: str, env_extra=None, timeout=120, path_dir: Path | None = None) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "TL_", "TRI"))}
    if path_dir is not None:
        env["PATH"] = f"{path_dir}:{env['PATH']}"
    env.update(env_extra or {})
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env, timeout=timeout)


def shim(d: Path, name: str, body: str):
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text("#!/bin/bash\n" + body)
    (d / name).chmod(0o755)


# ---------------------------------------------------------------------------------------------------------------- 1
def test_schedule(tmp: Path) -> str:
    assert [TL.round_target(r) for r in (1, 2, 3, 10)] == [5500, 10500, 15500, 50500]
    try:
        TL.round_target(0)
        raise AssertionError("round 0 accepted")
    except ValueError:
        pass
    pool = "/scratch/qingxin/automate/pools/p1"
    log = "\n".join(json.dumps(r) for r in [
        {"event": "start", "step": 0, "args": {"online": pool + "/"}},
        {"event": "data", "step": 0, "online_rounds": []},
        {"step": 5250}, {"step": 5750, "event": "val"},
        {"event": "resume", "step": 9000, "args": {"online": pool}},
        {"event": "data", "step": 9000, "online_rounds": ["r1"]},
        {"event": "data", "step": 9250, "online_rounds": ["r1"]},
        {"step": 10750}]) + "\nnot json\n"
    assert TL.learner_state(log, pool, "r1") == (1, 10750, 9000)
    assert TL.learner_state(log, pool, "r2") == (1, 10750, -1)
    assert TL.learner_state(log, "/scratch/qingxin/automate/pools/other", "r1")[0] == 0, "another pool"
    gap = log + json.dumps({"event": "data", "step": 11000, "online_rounds": []}) + "\n"
    assert TL.learner_state(gap, pool, "r1")[2] == -1, "a data record without r1 ends the run of records (as rs2)"
    nostart = "\n".join(json.dumps(r) for r in [{"event": "start", "step": 0, "args": {}}, {"step": 6000}])
    assert TL.learner_state(nostart, pool, "")[0] == 0, "a learner without --online"
    assert TL.round_ready(1, 1, 5500, -1) and not TL.round_ready(1, 1, 5499, -1) and not TL.round_ready(1, 0, 9000, -1)
    assert not TL.round_ready(2, 1, 10500, -1), "round 2 needs round 1 read"
    assert TL.round_ready(2, 1, 10500, 9000) and not TL.round_ready(2, 1, 10499, 9000)
    f = tmp / "log.jsonl"
    f.write_text(log)
    r = sh(f"{sys.executable} {AUTO}/trillium_lib.py learner-state {f} {pool} r1; "
           f"{sys.executable} {AUTO}/trillium_lib.py ready 2 1 10750 9000; echo rc=$?; "
           f"{sys.executable} {AUTO}/trillium_lib.py ready 3 1 10750 9000; echo rc=$?; "
           f"{sys.executable} {AUTO}/trillium_lib.py learner-state {tmp}/missing.jsonl {pool}")
    assert r.stdout.split("\n")[:5] == ["1 10750 9000", "rc=0", "rc=1", "0 0 -1", ""], r.stdout + r.stderr
    return "s_R = 5500 + 5000 (R-1); learner_state as rs2 (pool path normalised, runs of data records); ready rules"


# ---------------------------------------------------------------------------------------------------------------- 2
def test_watchdog_chain(tmp: Path) -> str:
    st, act, _ = TL.watchdog_step({}, 1000.0, 50, 990.0, [100.0] * 4)
    assert act == "ok" and st["grown_at"] == 1000.0 and st["low"] == 0, st
    t = 1000.0
    for k in range(1, 4):                                          # idle 25 min+, low power: kill at the 3rd check
        t = 1000.0 + TL.HANG_IDLE_S + 300 * (k - 1)
        st, act, why = TL.watchdog_step(st, t, 50, 990.0, [150.0, 180.0, 120.0, 100.0])
        assert st["low"] == k and act == ("kill" if k == 3 else "ok"), (k, st, act, why)
    st2, act, _ = TL.watchdog_step({"size": 50, "grown_at": 0.0, "low": 2}, 5000.0, 50, 0.0, [250.0] * 4)
    assert act == "ok" and st2["low"] == 0, "busy GPUs: no hang however old the log"
    st2, act, _ = TL.watchdog_step({"size": 50, "grown_at": 0.0, "low": 2}, 5000.0, 60, 4990.0, [10.0] * 4)
    assert act == "ok" and st2["grown_at"] == 4990.0 and st2["low"] == 0, "the log grew"
    st2, act, _ = TL.watchdog_step({"size": 50, "grown_at": 0.0, "low": 2}, 5000.0, 50, 0.0, [])
    assert act == "ok" and st2["low"] == 0, "no power reading never counts as low"
    st2, _, _ = TL.watchdog_step({"size": 50, "grown_at": 4000.0, "low": 0}, 4000.0 + TL.HANG_IDLE_S - 1, 50, 0.0, [0.0])
    assert st2["low"] == 0, "under 25 min idle"
    now = 100000.0
    assert not TL.hang_policy([now], now) and not TL.hang_policy([now - 100, now], now)
    assert TL.hang_policy([now - 3600, now - 100, now], now)
    assert not TL.hang_policy([now - TL.HANG_WINDOW_S - 1, now - 100, now], now), "older than 24 h"
    run = tmp / "run"
    run.mkdir()
    assert TL.chain_decision(run) == ("continue", "")
    (run / "STOP").write_text("x\n2026 hangs\n")
    assert TL.chain_decision(run) == ("stop", "STOP: 2026 hangs")
    (run / "STOP").unlink()
    (run / "DONE.json").write_text("{}")
    assert TL.chain_decision(run)[0] == "stop"
    hl = tmp / "hangs.log"
    out = [sh(f"{sys.executable} {AUTO}/trillium_lib.py hang {hl} {now + i}").stdout.strip() for i in range(3)]
    assert out == ["continue", "continue", "stop"], out
    sf = tmp / "wd.json"
    r = sh(f"{sys.executable} {AUTO}/trillium_lib.py watchdog {sf} 100 5 90 150 150")
    assert r.stdout.startswith("ok") and json.loads(sf.read_text())["size"] == 5, r.stdout + r.stderr
    return "watchdog: kill after 3 low checks (25 min idle, < 200 W); growth / power / no reading reset; 3 hangs in 24 h stop; DONE.json / STOP"


# ---------------------------------------------------------------------------------------------------------------- 3
def tl(tmp: Path, script: str, env_extra=None, timeout=120) -> subprocess.CompletedProcess:
    """trillium_learner.sh's functions (TL_SOURCE_ONLY) with the run under <tmp>/base, the job id 777."""
    env = {"TL_SOURCE_ONLY": "1", "TL_BASE": str(tmp / "base"), "SLURM_JOB_ID": "777", "USER": "qingxin",
           "TL_PY": sys.executable, **(env_extra or {})}
    pre = f"source {AUTO}/trillium_learner.sh r1 p1 {AUTO}; mkdir -p \"$RUN/logs\"; "
    return sh(pre + script, env, timeout, tmp / "bin")


def tree_hash(d: Path) -> str:
    lines = []
    for p in sorted(d.rglob("*"), key=lambda q: ("./" + q.relative_to(d).as_posix()).encode()):
        if p.is_file() and p.suffix != ".pyc":
            lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  ./{p.relative_to(d).as_posix()}\n")
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def test_learner_job(tmp: Path) -> str:
    src = tmp / "src_wm"
    (src / "src" / "wm").mkdir(parents=True)
    (src / "src" / "wm" / "a.py").write_text("x = 1\n")
    (src / "scripts").mkdir()
    (src / "scripts" / "t.py").write_text("y = 2\n")
    (src / "src" / "wm" / "__pycache__").mkdir()
    (src / "src" / "wm" / "__pycache__" / "a.cpython-311.pyc").write_text("junk")
    h = tree_hash(src)
    (tmp / "bin").mkdir()
    env = {"TL_CODE_SRC": str(src), "TL_EXPECT_CODE": h}
    r = tl(tmp, "tl_freeze; echo rc=$?; cat \"$RUN/code.sha256\"", env)
    run = tmp / "base" / "runs" / "r1"
    assert "rc=0" in r.stdout and h in r.stdout and not (run / "code" / "src" / "wm" / "__pycache__").exists(), r.stdout + r.stderr
    assert tl(tmp, "tl_freeze; echo rc=$?", env).stdout.strip() == "rc=0", "a later job: unchanged copy accepted"
    subprocess.run(["chmod", "-R", "u+w", str(run / "code")])
    (run / "code" / "src" / "wm" / "a.py").write_text("x = 3\n")
    r = tl(tmp, "tl_freeze; echo rc=$?", env)
    assert "rc=1" in r.stdout and "changed since it was frozen" in (run / "ALERT").read_text(), r.stdout
    r = tl(tmp / "o", "tl_freeze; echo rc=$?", {**env, "TL_EXPECT_CODE": "0" * 64})
    assert "rc=1" in r.stdout and "must run b313334" in (tmp / "o" / "base" / "runs" / "r1" / "ALERT").read_text()
    # successor: fake squeue (pending ids from a file) and sbatch (records its arguments)
    shim(tmp / "bin", "squeue", f"cat {tmp}/pending 2>/dev/null\n")
    shim(tmp / "bin", "fake_sbatch", f"echo \"$@\" >> {tmp}/sbatch_calls; echo 'Submitted batch job 778'\n")
    senv = {**env, "TL_SBATCH": str(tmp / "bin" / "fake_sbatch")}
    (tmp / "pending").write_text("777\n")                         # only this job itself: submit
    tl(tmp, "tl_submit_next", senv)
    calls = (tmp / "sbatch_calls").read_text()
    assert "--dependency=afterany:777" in calls and "--partition=compute_full_node" in calls and \
        "--signal=B:USR1@900" in calls and "--time=24:00:00" in calls and "--cpus-per-task=96" in calls and \
        "--gpus-per-node=4" in calls and "--job-name=am_learn_r1" in calls and \
        calls.rstrip().endswith(f"{AUTO}/trillium_learner.sh r1 p1 {AUTO}"), calls
    (tmp / "pending").write_text("777\n779\n")                    # a successor is already pending: none more
    tl(tmp, "tl_submit_next", senv)
    assert (tmp / "sbatch_calls").read_text().count("--dependency") == 1
    shim(tmp / "bin", "fake_sbatch_fail", "echo 'sbatch: error: no submission from here' >&2; exit 1\n")
    (tmp / "pending").write_text("")
    tl(tmp, "tl_submit_next", {**senv, "TL_SBATCH": str(tmp / "bin" / "fake_sbatch_fail")})
    assert "could not submit the successor" in (run / "ALERT").read_text()
    # chain: DONE.json / STOP -> stop (the main body exits before tl_freeze / tl_submit_next)
    assert tl(tmp, "tl_chain").stdout.strip() == "continue"
    (run / "STOP").write_text("2026-11-29 test\n")
    assert tl(tmp, "tl_chain").stdout.startswith("stop STOP"), "STOP ends the chain"
    (run / "STOP").unlink()
    body = (AUTO / "trillium_learner.sh").read_text().split("# ---- main", 1)[-1] if "# ---- main" in \
        (AUTO / "trillium_learner.sh").read_text() else (AUTO / "trillium_learner.sh").read_text()
    main = body[body.index('read -r act why < <(tl_chain)'):]
    assert main.index("exit 0; fi") < main.index("tl_freeze") < main.index("tl_submit_next"), "stop before submitting"
    # USR1: forwarded to the children of torchrun only (the ranks); torchrun itself is untouched
    child = ("import signal, sys, time\n"
             f"signal.signal(signal.SIGUSR1, lambda *a: (open('{tmp}/got_usr1_' + sys.argv[1], 'w').write('1'), sys.exit(0)))\n"
             "time.sleep(30)\n")
    (tmp / "child.py").write_text(child)
    r = tl(tmp, f"bash -c 'trap \"echo parent-usr1 > {tmp}/parent_usr1\" USR1; {sys.executable} {tmp}/child.py 0 & "
                f"{sys.executable} {tmp}/child.py 1 & wait; wait' & TR=$!; sleep 1.5; tl_forward_usr1; sleep 1; "
                "kill -0 $TR 2>/dev/null && echo parent-alive; wait", env, timeout=60)
    assert (tmp / "got_usr1_0").exists() and (tmp / "got_usr1_1").exists() and not (tmp / "parent_usr1").exists(), \
        (r.stdout, r.stderr)
    assert "forwarded to 2 rank(s)" in (run / "logs" / "job_777.log").read_text()
    # hang watchdog: 3 low checks kill torchrun's process group; ALERT, hangs.log; the 3rd hang in 24 h writes STOP
    shim(tmp / "bin", "nvidia-smi", "printf '50\\n60\\n40\\n50\\n'\n")
    (run / "log.jsonl").write_text('{"step": 1}\n')
    now = time.time()
    (run / "hangs.log").write_text(f"{now - 7200:.0f}\n{now - 3600:.0f}\n")
    r = tl(tmp, f"setsid bash -c 'sleep 300 & sleep 300 & wait' & TR=$!; sleep 0.5; tl_watchdog $TR; "
                "sleep 0.5; kill -0 $TR 2>/dev/null && echo still-alive || echo killed",
           {**env, "TL_WD_PERIOD": "0.2", "TL_HANG_IDLE_S": "0", "TL_KILL_GRACE": "1"}, timeout=120)
    assert "killed" in r.stdout and "still-alive" not in r.stdout, (r.stdout, r.stderr)
    alert = (run / "ALERT").read_text()
    assert "hang:" in alert and "3 hangs within 24 h: STOP written" in alert and (run / "STOP").exists(), alert
    assert len((run / "hangs.log").read_text().split()) == 3
    # trillium_submit.sh refuses bad names
    r = sh(f"bash {AUTO}/trillium_submit.sh 'a b' p1", {"TL_BASE": str(tmp / "base"), "TL_SBATCH": "false"})
    assert r.returncode == 2 and "names" in r.stdout
    return "code frozen once (expected hash; pycache skipped; a changed copy refused); successor with afterany unless " \
           "pending, ALERT when sbatch fails; DONE / STOP stop before submitting; USR1 to the ranks only; watchdog " \
           "kills the process group, 3rd hang in 24 h writes STOP; sbatch options"


# ---------------------------------------------------------------------------------------------------------------- 4
SPLIT = "ab" * 32


def make_round(lp: Path, r: int, n: int = 2) -> list[dict]:
    d = lp / f"r{r}"
    ents = []
    for i in range(n):
        p = f"r{r}/traj/00015/00015_g0{i}/s0.npz"
        (lp / p).parent.mkdir(parents=True, exist_ok=True)
        (lp / p).write_bytes(os.urandom(2000))
        ents.append({"path": p, "simulator": "automate", "condition": "train", "split_sha256": SPLIT, "steps": 64,
                     "grasp": f"00015_g0{i}", "outcome": "seated_fk"})
    (d / "manifest.json").write_text(json.dumps({"entries": ents}))
    (d / "DONE").write_text("done\n")
    (d / "model.pt").write_bytes(b"model" * 100)
    (d / "model.json").write_text("{}")
    (d / "select_wm").mkdir()
    (d / "select_wm" / "summary.json").write_text("{}")
    return ents


def remote(tmp: Path, script: str, timeout=180) -> subprocess.CompletedProcess:
    """online_automate_remote.sh's functions (TRA_SOURCE_ONLY) with the datamover as a local shim: TRI_SSH runs the
    command here (rsync then runs its server side locally too); Trillium's base = <tmp>/tri."""
    shim(tmp / "bin", "fakessh", 'shift; exec bash -c "$*"\n')                # drop the host, run the rest
    env = {"TRA_SOURCE_ONLY": "1", "TRI_SSH": str(tmp / "bin" / "fakessh"), "TRI_HOST": "tri-dm",
           "TRI_BASE": str(tmp / "tri")}
    pre = (f"source {AUTO}/online_automate_remote.sh r1 p1 {tmp}/lp {tmp}/gr 1 3000 11G 400% 5 3; "
           f"LOG={tmp}/online.log; olog() {{ echo \"$*\" >> \"$LOG\"; }}; ")
    return sh(pre + script, env, timeout, tmp / "bin")


def test_upload(tmp: Path) -> str:
    import train_wm320 as T
    lp, rp = tmp / "lp", tmp / "tri" / "pools" / "p1"
    ents = make_round(lp, 1)
    # a broken upload (a manifest file missing locally): r1.part stays, r1 is never published, the learner sees nothing
    missing = lp / ents[1]["path"]
    keep = missing.read_bytes()
    missing.unlink()
    r = remote(tmp, "upload_round 1; echo rc=$?")
    assert "rc=1" in r.stdout and (rp / "r1.part").is_dir() and not (rp / "r1").exists(), (r.stdout, r.stderr)
    assert "files missing" in (tmp / "online.log").read_text()
    got, rounds = T.online_entries(rp, SPLIT)
    assert rounds == [] and got == [], ("a half-copied round is invisible to the learner", rounds, got)
    missing.write_bytes(keep)
    r = remote(tmp, "upload_round 1; echo rc=$?")
    assert "rc=0" in r.stdout and (rp / "r1" / "DONE").exists() and not (rp / "r1.part").exists(), (r.stdout, r.stderr)
    assert not (rp / "r1" / "model.pt").exists() and not (rp / "r1" / "select_wm").exists(), "only the round's data"
    got, rounds = T.online_entries(rp, SPLIT)
    assert rounds == ["r1"] and len(got) == 2 and all(not e["partial"] for e in got), (rounds, got)
    assert (rp / ents[0]["path"]).read_bytes() == (lp / ents[0]["path"]).read_bytes()
    assert "rc=0" in remote(tmp, "upload_round 1; echo rc=$?").stdout, "already published: nothing again"
    # a remote r2 without DONE (e.g. left by hand): refused, not overwritten
    make_round(lp, 2)
    (rp / "r2").mkdir()
    r = remote(tmp, "upload_round 2; echo rc=$?")
    assert "rc=1" in r.stdout and "exists without DONE" in (tmp / "online.log").read_text() and \
        not (rp / "r2" / "DONE").exists()
    # a local round without DONE is not uploaded
    (lp / "r3").mkdir()
    assert "rc=1" in remote(tmp, "upload_round 3; echo rc=$?").stdout
    # the learner state through the shim: alive age, the mirrored log
    run = tmp / "tri" / "runs" / "r1"
    run.mkdir(parents=True)
    assert remote(tmp, "remote_alive_age").stdout.strip() == "none"
    (run / "alive").write_text("job 1 step 5 time x\n")
    old = time.time() - 1000
    os.utime(run / "alive", (old, old))
    age = int(remote(tmp, "remote_alive_age").stdout.strip())
    assert 990 <= age <= 1100, age
    (run / "log.jsonl").write_text(json.dumps({"event": "start", "step": 0, "args": {"online": str(rp)}}) + "\n")
    r = remote(tmp, "mirror_learner; echo rc=$?; ls $P/learner")
    assert "rc=0" in r.stdout and "log.jsonl" in r.stdout and "DONE.json" not in r.stdout, r.stdout + r.stderr
    (run / "DONE.json").write_text("{}")
    assert "DONE.json" in remote(tmp, "mirror_learner; ls $P/learner").stdout
    # the learner's code check: Trillium's <run>/code.sha256 must be LEARNER_REF's tree hash
    ref = tmp / "ref"
    (ref / "src" / "wm").mkdir(parents=True)
    (ref / "src" / "wm" / "a.py").write_text("1\n")
    r = remote(tmp, f"LEARNER_REF={ref}; check_learner_code; echo rc=$?")
    assert "rc=2" in r.stdout, "not frozen yet: wait"
    (run / "code.sha256").write_text(tree_hash(ref) + "\n")
    assert "rc=0" in remote(tmp, f"LEARNER_REF={ref}; check_learner_code; echo rc=$?").stdout
    (run / "code.sha256").write_text("0" * 64 + "\n")
    r = remote(tmp, f"LEARNER_REF={ref}; check_learner_code; echo rc=$?")
    assert "rc=" not in r.stdout and "is not" in (tmp / "online.log").read_text(), "another learner code: exit"
    return "upload: a broken copy stays r1.part (online_entries sees no round), a good one is published by mv with " \
           "only the round's data; republishing skipped; an incomplete remote r<R> refused; alive age, mirror, code check"


def test_pull_model_and_lib(tmp: Path) -> str:
    try:
        import torch
    except ImportError:
        return "SKIPPED (no torch)"
    run = tmp / "tri" / "runs" / "r1"
    run.mkdir(parents=True)
    (tmp / "lp" / "r1").mkdir(parents=True)
    torch.save({"step": 5000}, run / "last.pt")
    r = remote(tmp, f"pull_model 1 {tmp}/lp/r1; echo rc=$?")
    assert "rc=1" in r.stdout and not (tmp / "lp" / "r1" / "model.pt").exists() and \
        not (tmp / "lp" / "r1" / "model.pt.tmp").exists(), (r.stdout, r.stderr)
    torch.save({"step": 5500}, run / "last.pt")
    r = remote(tmp, f"pull_model 1 {tmp}/lp/r1; echo rc=$?")
    m = json.loads((tmp / "lp" / "r1" / "model.json").read_text())
    assert "rc=0" in r.stdout and m["step"] == 5500 and m["target_step"] == 5500 and \
        m["sha256"] == hashlib.sha256((tmp / "lp" / "r1" / "model.pt").read_bytes()).hexdigest(), (r.stdout, r.stderr, m)
    # rounds_lib.sh holds online_automate.sh's functions verbatim
    oa, rl = (AUTO / "online_automate.sh").read_text(), (AUTO / "rounds_lib.sh").read_text()
    for name in ("success_of", "paired", "act_done_options", "stop_on_start_success"):
        a = oa[oa.index(f"\n{name}() {{") + 1:oa.index("\n}\n", oa.index(f"\n{name}() {{")) + 3]
        b = rl[rl.index(f"\n{name}() {{") + 1:rl.index("\n}\n", rl.index(f"\n{name}() {{")) + 3]
        assert a == b, name
    rem = (AUTO / "online_automate_remote.sh").read_text()
    assert "--min-step \"$tgt\"" in rem and "QX_WORKER_GPU=1" in rem and "until upload_round" in rem
    return "pull_model: last.pt under s_R refused, at s_R accepted (model.json step, sha256); rounds_lib.sh = online_automate.sh's functions"


if __name__ == "__main__":
    tests = [("1 test_schedule", test_schedule), ("2 test_watchdog_chain", test_watchdog_chain),
             ("3 test_learner_job", test_learner_job), ("4 test_upload", test_upload),
             ("5 test_pull_model_and_lib", test_pull_model_and_lib)]
    for name, fn in tests:
        tmp = Path(tempfile.mkdtemp())
        try:
            print(name, "OK:", fn(tmp), flush=True)
        finally:
            subprocess.run(["chmod", "-R", "u+w", str(tmp)])
            shutil.rmtree(tmp, ignore_errors=True)
