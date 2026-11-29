"""Peaks of the budget lines the online smoke writes (online_smoke.sh: caps.sh qx_budget rows and "peak <unit> <bytes>"
lines in <out>/budget.log). qx_budget prints 7 columns since d8b8c3e (2026-11-29: unit, MemoryMax_B, CPU_%, dev,
GPUdecl_MiB, GPU1meas_MiB, GPU0meas_MiB); the 5-column rows of older code (unit, MemoryMax_B, CPU_%, GPUdecl_MiB,
GPUmeas_MiB = GPU 1) are still read. Standard library only."""

from __future__ import annotations


def budget_peaks(text: str) -> dict:
    """-> {"gpu1_measured_mib": {unit: max}, "gpu0_measured_mib": {unit: max}, "memory_peak_bytes": {unit: max}}."""
    g1, g0, mem = {}, {}, {}
    for line in text.splitlines():
        p = line.split()
        if p and p[0].startswith("qingxin-"):
            if len(p) == 7 and p[3] in ("0", "1") and p[5].isdigit() and p[6].isdigit():
                g1[p[0]] = max(g1.get(p[0], 0), int(p[5]))
                g0[p[0]] = max(g0.get(p[0], 0), int(p[6]))
            elif len(p) == 5 and p[4].isdigit():
                g1[p[0]] = max(g1.get(p[0], 0), int(p[4]))
        if len(p) == 3 and p[0] == "peak" and p[2].isdigit():
            mem[p[1]] = max(mem.get(p[1], 0), int(p[2]))
    return {"gpu1_measured_mib": g1, "gpu0_measured_mib": g0, "memory_peak_bytes": mem}
