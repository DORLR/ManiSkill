"""Build validated `--controllers` argument list for locked paired evaluation from `selected_dev_checkpoints.json`.

Fails loudly if any expected run is missing, if a selected checkpoint is missing on disk, or if any
extra spec is malformed. Resolves relative paths against repository ROOT (matching `eval_live_cam.py`).
Zero `test` access: consumes strictly `dev`-selected checkpoints produced by `scripts/select_dev_ckpts.py`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = (
    CODE_ROOT.parent
    if (CODE_ROOT.name == "code" and not (CODE_ROOT / "data/split.json").exists() and (CODE_ROOT.parent / "data/split.json").exists())
    else CODE_ROOT
)
VALID_SCRIPTED_SPECS = frozenset({"straight_push", "open_spiral", "closed_spiral_default"})


def _resolve(p_str: str) -> Path:
    p = Path(p_str)
    return p if p.is_absolute() else (ROOT / p)


def main() -> None:
    ap = argparse.ArgumentParser(description="Emit newline-separated `name=spec` entries for eval_live_cam.py")
    ap.add_argument("--selected", required=True, help="Path to results/selected_dev_checkpoints.json")
    ap.add_argument("--runs", nargs="+", required=True, help="Ordered list of run names required in --selected")
    ap.add_argument("--extra", nargs="*", default=[], help="Extra explicit `name=spec` specs (e.g. closed_spiral, straight_push)")
    args = ap.parse_args()

    sel_p = _resolve(args.selected)
    if not sel_p.is_file():
        raise FileNotFoundError(f"Selected dev checkpoints JSON not found: {sel_p}")
    data = json.loads(sel_p.read_text(encoding="utf-8"))
    if data.get("selection_split") != "dev":
        raise ValueError(f"LEAKAGE GUARD: selection_split must be 'dev', got {data.get('selection_split')!r}")
    selected = data.get("selected", {})
    if not isinstance(selected, dict):
        raise ValueError(f"Invalid 'selected' dict in {sel_p}")

    specs: list[str] = []
    seen_names: set[str] = set()
    for rname in args.runs:
        if rname not in selected:
            raise KeyError(f"Required run {rname!r} missing from {sel_p} (available: {sorted(selected.keys())})")
        entry = selected[rname]
        if not isinstance(entry, dict) or "selected_ckpt" not in entry:
            raise ValueError(f"Malformed selection entry for {rname!r} in {sel_p}")
        ckpt_p = _resolve(str(entry["selected_ckpt"]))
        if not ckpt_p.is_file():
            raise FileNotFoundError(f"Selected checkpoint for {rname!r} missing on disk: {ckpt_p}")
        if rname in seen_names:
            raise ValueError(f"Duplicate controller name: {rname!r}")
        line = f"{rname}={ckpt_p}"
        if "\n" in line or "\r" in line:
            raise ValueError(f"Invalid newline in controller spec: {line!r}")
        seen_names.add(rname)
        specs.append(line)

    for ex in args.extra:
        if "=" not in ex:
            raise ValueError(f"Extra spec must be `name=spec`, got {ex!r}")
        cname, cspec = ex.split("=", 1)
        cname = cname.strip()
        cspec = cspec.strip()
        if not cname or not cspec:
            raise ValueError(f"Malformed extra spec: {ex!r}")
        if cname in seen_names:
            raise ValueError(f"Duplicate controller name: {cname!r}")
        if cspec in VALID_SCRIPTED_SPECS:
            resolved_spec = cspec
        elif cspec.startswith("closed_spiral:"):
            cfg_p = _resolve(cspec.split(":", 1)[1])
            if not cfg_p.is_file():
                raise FileNotFoundError(f"Closed-spiral config missing on disk: {cfg_p}")
            resolved_spec = f"closed_spiral:{cfg_p}"
        elif cspec.endswith(".pt"):
            ck_p = _resolve(cspec)
            if not ck_p.is_file():
                raise FileNotFoundError(f"Extra checkpoint missing on disk: {ck_p}")
            resolved_spec = str(ck_p)
        else:
            raise ValueError(
                f"Unsupported extra controller spec {cspec!r}; expected .pt path, closed_spiral:<json>, "
                f"or one of {sorted(VALID_SCRIPTED_SPECS)}"
            )
        line = f"{cname}={resolved_spec}"
        if "\n" in line or "\r" in line:
            raise ValueError(f"Invalid newline in extra controller spec: {line!r}")
        seen_names.add(cname)
        specs.append(line)

    for s in specs:
        print(s)


if __name__ == "__main__":
    main()
