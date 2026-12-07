"""Select best checkpoint round strictly on locked `dev` (9 grasps) — ZERO `test` access.

Reads one or more `dev` evaluation JSON files produced by `scripts/eval_live_cam.py --suite dev`,
verifies `suite == "dev"`, `zero_skip_full_denominator is True`, `noise_enabled is True`, full
4-port denominator completeness, and unique round indices per run, selects for each run the
checkpoint round maximizing `dev` 4-Port Macro strict success rate (tie-breaking by `micro_rate`,
then higher round index), and writes `results/selected_dev_checkpoints.json` atomically.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = (
    CODE_ROOT.parent
    if (CODE_ROOT.name == "code" and not (CODE_ROOT / "data/split.json").exists() and (CODE_ROOT.parent / "data/split.json").exists())
    else CODE_ROOT
)
EXPECTED_DEV_PORTS = frozenset({"A", "B", "C", "D"})


def _resolve(p_str: str) -> Path:
    p = Path(p_str)
    return p if p.is_absolute() else (ROOT / p)


def _parse_round_index(ctrl_name: str) -> int:
    m = re.search(r"_r(\d+)$", ctrl_name)
    if not m:
        raise ValueError(f"Expected controller name ending in `_r<round>`, got {ctrl_name!r}")
    return int(m.group(1))


def _split_eval_and_dir(rest: str) -> tuple[str, str]:
    """Split `dev_eval_json::run_dir` or `dev_eval_json:run_dir` safely even with Windows drive colons."""
    if "::" in rest:
        a, b = rest.split("::", 1)
        return a.strip(), b.strip()
    m = re.match(r"^(.*\.json):(.+)$", rest.strip(), flags=re.IGNORECASE)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    if ":" not in rest:
        raise ValueError(f"Expected `dev_eval_json:run_dir` (or `::`), got {rest!r}")
    a, b = rest.rsplit(":", 1)
    return a.strip(), b.strip()


def main() -> None:
    ap = argparse.ArgumentParser(description="Select best checkpoint round strictly from locked `dev` evaluation JSONs")
    ap.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="List of `run_name=dev_eval_json:run_dir` (or `run_name=dev_eval_json::run_dir`) entries",
    )
    ap.add_argument("--out", default="results/selected_dev_checkpoints.json")
    args = ap.parse_args()

    selected: dict[str, dict] = {}
    for entry in args.runs:
        if "=" not in entry:
            raise ValueError(f"Expected `run_name=dev_eval_json:run_dir`, got {entry!r}")
        run_name, rest = entry.split("=", 1)
        eval_json_s, run_dir_s = _split_eval_and_dir(rest)
        run_name = run_name.strip()
        if not run_name or not eval_json_s or not run_dir_s:
            raise ValueError(f"Malformed --runs entry: {entry!r}")
        if run_name in selected:
            raise ValueError(f"Duplicate run_name {run_name!r}")

        eval_p = _resolve(eval_json_s)
        run_dir = _resolve(run_dir_s)
        if not eval_p.is_file():
            raise FileNotFoundError(f"Dev eval JSON not found: {eval_p}")
        data = json.loads(eval_p.read_text(encoding="utf-8"))
        if data.get("suite") != "dev":
            raise ValueError(
                f"LEAKAGE GUARD: Checkpoint selection strictly requires suite=='dev', got {data.get('suite')!r} in {eval_p}"
            )
        if data.get("zero_skip_full_denominator") is not True:
            raise ValueError(f"Dev eval JSON {eval_p} must have zero_skip_full_denominator=True")
        if data.get("noise_enabled") is not True:
            raise ValueError(f"Dev eval JSON {eval_p} must have noise_enabled=True (refusing noiseless selection)")
        total_eps = int(data.get("total_episodes", 0))
        if total_eps <= 0:
            raise ValueError(f"Invalid total_episodes={total_eps} in {eval_p}")

        summaries = data.get("summaries", {})
        if not summaries:
            raise ValueError(f"Empty summaries in {eval_p}")

        ranked = []
        seen_rounds: set[int] = set()
        for cname, sm in summaries.items():
            r_idx = _parse_round_index(cname)
            if r_idx in seen_rounds:
                raise ValueError(f"Duplicate round index r{r_idx} inside dev eval JSON {eval_p} ({cname!r})")
            seen_rounds.add(r_idx)
            sm_total = int(sm["total"])
            if sm_total != total_eps:
                raise ValueError(f"Incomplete denominator for {cname}: total={sm_total} != total_episodes={total_eps}")
            by_group = sm.get("by_group", {})
            if set(by_group.keys()) != EXPECTED_DEV_PORTS:
                raise ValueError(
                    f"Incomplete 4-port dev summary for {cname}: got ports {sorted(by_group.keys())}, expected A/B/C/D"
                )
            macro_r = float(sm["macro_rate"])
            micro_r = float(sm["micro_rate"])
            if not (math.isfinite(macro_r) and math.isfinite(micro_r)):
                raise ValueError(f"Non-finite rates for {cname} in {eval_p}")
            ckpt_p = run_dir / f"ckpt_r{r_idx}.pt"
            if not ckpt_p.is_file():
                raise FileNotFoundError(f"Referenced checkpoint missing: {ckpt_p}")
            ranked.append({
                "ctrl_name": cname,
                "round": r_idx,
                "ckpt": str(ckpt_p),
                "macro_rate": macro_r,
                "micro_rate": micro_r,
                "strict": int(sm["strict"]),
                "total": sm_total,
                "by_group": by_group,
            })
        ranked.sort(key=lambda x: (x["macro_rate"], x["micro_rate"], x["round"]), reverse=True)
        best = ranked[0]
        selected[run_name] = {
            "selected_round": best["round"],
            "selected_ckpt": best["ckpt"],
            "dev_macro_rate": best["macro_rate"],
            "dev_micro_rate": best["micro_rate"],
            "dev_strict": best["strict"],
            "dev_total": best["total"],
            "dev_by_port": best["by_group"],
            "dev_eval_json": str(eval_p),
            "all_rounds": ranked,
        }
        print(
            f"[DEV SELECT] {run_name:24s} -> r{best['round']:02d} "
            f"macro={100.0 * best['macro_rate']:5.1f}% micro={100.0 * best['micro_rate']:5.1f}% "
            f"({best['strict']}/{best['total']})",
            flush=True,
        )

    out_p = _resolve(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_p.with_name(f"{out_p.stem}.{os.getpid()}.tmp{out_p.suffix}")
    try:
        tmp.write_text(json.dumps({"selection_split": "dev", "selected": selected}, indent=2), encoding="utf-8")
        os.replace(tmp, out_p)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    print(f"Saved dev selections -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
