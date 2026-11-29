"""The code-identity rule of online_automate.sh (its header, 1; 2026-11-29): may the online rounds run with <pool code>
while the learner runs <learner code>?

    python round_code_check.py <pool code> <learner code> < <allowlist table>

Compared: every file under src/wm (recursively; __pycache__ folders and *.pyc skipped) plus ROUND_SCRIPTS, in both
trees. A file differs when it is missing in one tree or its sha256 differs. The allowlist (stdin) has one line per
file, "<path> <learner sha256> <pool sha256>" ("-" for a file missing on that side; "#" starts a comment). Exit 0 when
every differing file is listed with exactly these two sha256 values, else 1. Prints the sha256 of each tree's src/wm
(cl_code_hash's scheme: sha256 over the sorted "sha256  ./path" lines), every differing file with "allowed" or
"NOT ALLOWED", and the verdict. Standard library only.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROUND_SCRIPTS = ("scripts/online/run_wm320_attempts.py", "scripts/online/run_wm320_automate.py",
                 "scripts/eval/eval_policy320.py")


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def files(root: Path) -> dict[str, str]:
    """{relative path: sha256} of the compared files of one code tree."""
    out = {}
    base = root / "src" / "wm"
    if base.is_dir():
        for p in sorted(base.rglob("*")):
            if p.is_file() and "__pycache__" not in p.relative_to(root).parts and p.suffix != ".pyc":
                out[p.relative_to(root).as_posix()] = sha256(p)
    for s in ROUND_SCRIPTS:
        if (root / s).is_file():
            out[s] = sha256(root / s)
    return out


def tree_hash(root: Path) -> str:
    """sha256 of src/wm as collect_lib.sh cl_code_hash computes it (find . -type f ! -name '*.pyc' | sort | sha256sum)."""
    base = root / "src" / "wm"
    lines = []
    for p in sorted(base.rglob("*"), key=lambda q: ("./" + q.relative_to(base).as_posix()).encode()):
        if p.is_file() and p.suffix != ".pyc":
            lines.append(f"{sha256(p)}  ./{p.relative_to(base).as_posix()}\n")
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def parse_allow(text: str) -> dict[str, tuple[str, str]]:
    allow = {}
    for ln in text.splitlines():
        ln = ln.split("#", 1)[0].strip()
        if not ln:
            continue
        parts = ln.split()
        if len(parts) != 3:
            raise SystemExit(f"allowlist line {ln!r}: want '<path> <learner sha256> <pool sha256>'")
        if parts[0] in allow:
            raise SystemExit(f"allowlist: {parts[0]} is listed twice")
        allow[parts[0]] = (parts[1], parts[2])
    return allow


def check(pool: Path, learner: Path, allow: dict[str, tuple[str, str]]) -> tuple[bool, list[str]]:
    a, b = files(pool), files(learner)
    lines, ok = [], True
    for path in sorted(set(a) | set(b)):
        pa, lb = a.get(path, "-"), b.get(path, "-")
        if pa == lb:
            continue
        good = allow.get(path) == (lb, pa)
        ok &= good
        lines.append(f"{'allowed' if good else 'NOT ALLOWED'} {path} learner {lb} pool {pa}")
    return ok, lines


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    pool, learner = Path(argv[0]), Path(argv[1])
    allow = parse_allow(sys.stdin.read())
    print(f"src/wm sha256: pool {tree_hash(pool)}, learner {tree_hash(learner)}")
    ok, lines = check(pool, learner, allow)
    for ln in lines:
        print(ln)
    print(f"{'OK' if ok else 'REFUSED'}: {len(lines)} differing file(s), "
          f"{sum(ln.startswith('allowed') for ln in lines)} allowed")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
