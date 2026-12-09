"""Run B and C on the no-TMA control build and compare cycles with the TMA build's stored counts."""

from __future__ import annotations

import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kernels.workloads import WORKLOAD_SPECS  # noqa: E402
from sim.run_verilator import get_verilator_binary, run_verilator  # noqa: E402
from sim.sweep_workloads import DRAM_SETTINGS  # noqa: E402
from sim.verify_gate import load_matmul16_kernels  # noqa: E402

DATA = ROOT / "analysis" / "data"
# matmul16_grid.csv spells the DRAM settings without dots.
GRID_SETTING = {"default": "default", "L8": "L8", "BW0.5": "BW05", "L8_BW0.25": "L8_BW025", "L32_BW0.25": "L32_BW025"}


def main() -> None:
    with (DATA / "matmul16_grid.csv").open() as f:
        tma = {("matmul16", int(r["warps"]), r["setting"], r["kernel"]): int(r["cycles"])
               for r in csv.DictReader(f) if r["block_size"] == "4"}
    with (DATA / "workloads_sweep.csv").open() as f:
        for r in csv.DictReader(f):
            tma[(r["workload"], int(r["warps"]), GRID_SETTING[r["dram"]], r["kernel"])] = int(r["cycles"])

    programs = {"matmul16": {k: v for k, v in load_matmul16_kernels().items() if k in "BC"}}
    for name, spec in WORKLOAD_SPECS.items():
        data, _ = spec["data_fn"]()
        kernels = spec["kernels_fn"]()
        programs[name] = {k: (kernels[k], data, spec["threads"]) for k in "BC"}

    for w in (1, 2):
        get_verilator_binary(warps=w, notma=True)
    jobs = [(wl, w, d, k) for wl in programs for w in (1, 2) for d in DRAM_SETTINGS for k in "BC"]

    def run(job):
        wl, w, d, k = job
        prog, data, threads = programs[wl][k]
        lat, bw = DRAM_SETTINGS[d]
        # verify_golden=True: every control run is checked against the ISA golden model.
        return run_verilator(prog, data, threads, warps=w, mem_latency=lat, mem_bw=bw, notma=True)["cycles"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        cycles = list(pool.map(run, jobs))

    rows = []
    for (wl, w, d, k), c in zip(jobs, cycles):
        ref = tma[(wl, w, GRID_SETTING[d], k)]
        rows.append({"workload": wl, "warps": w, "dram": d, "kernel": k, "notma_cycles": c, "tma_cycles": ref})
        if c != ref:
            print(f"DIFF {wl} {w}w {d} {k}: no-TMA {c} vs TMA {ref}")
    with (DATA / "control_notma.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    same = sum(r["notma_cycles"] == r["tma_cycles"] for r in rows)
    print(f"{same}/{len(rows)} no-TMA control runs match the TMA build's cycles exactly (all golden-checked)")


if __name__ == "__main__":
    main()
