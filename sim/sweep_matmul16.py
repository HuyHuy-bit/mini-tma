"""Run matmul16 configurations in Icarus and upsert their trace metrics into analysis/data/matmul16_grid.csv.

Usage: sweep_matmul16.py BLOCK,WARPS,SETTING ...   (SETTING as in the CSV, e.g. 8,2,L8_BW025)
The first configuration given is re-run and must reproduce its stored row before anything is written.
"""

from __future__ import annotations

import csv
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from analysis.parse_log import parse  # noqa: E402

GRID = ROOT / "analysis" / "data" / "matmul16_grid.csv"
TESTS = {"Ap": "matmul16_coarse", "B": "matmul16_tiled", "C": "matmul16_tiled_db", "D": "matmul16_tma", "E": "matmul16_tma_db"}
DRAM = {"default": {}, "L8": {"MEM_LATENCY": "8"}, "BW05": {"MEM_BW": "0.5"},
        "L8_BW025": {"MEM_LATENCY": "8", "MEM_BW": "0.25"}, "L32_BW025": {"MEM_LATENCY": "32", "MEM_BW": "0.25"}}
SETTING_ORDER = list(DRAM)
KERNEL_ORDER = ["A", "Ap", "B", "C", "D", "E"]
FIELDS = ["cycles", "instructions", "requests", "global_stall", "shared_stall", "tma_stall", "bus_utilization"]


def run(block: int, warps: int, setting: str, kernel: str) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("MEM_LATENCY", "MEM_BW")} | DRAM[setting]
    out = subprocess.run(
        ["make", f"test_{TESTS[kernel]}", f"THREADS_PER_BLOCK={block}", f"WARPS_PER_CORE={warps}"],
        cwd=ROOT, env=env, text=True, capture_output=True,
    )
    if out.returncode != 0:  # make fails when the cocotb golden-model check fails
        raise RuntimeError(f"{block},{warps},{setting},{kernel} failed:\n{out.stdout[-3000:]}{out.stderr[-2000:]}")
    trace = ROOT / "test" / "logs" / re.findall(r"^(log_\S+\.txt)$", out.stdout, re.M)[-1]
    r = parse(trace)
    row = {"block_size": block, "warps": warps, "setting": setting, "kernel": kernel,
           "cycles": r["cycles"], "instructions": r["instructions"], "requests": r["memory"]["requests"],
           "global_stall": round(r["global_stall_fraction"], 6), "shared_stall": round(r["shared_stall_fraction"], 6),
           "tma_stall": round(r["tma_stall_fraction"], 6), "bus_utilization": round(r["bus_utilization"], 6)}
    print(",".join(str(v) for v in row.values()), flush=True)
    return row


def key(r: dict) -> tuple:
    return int(r["block_size"]), int(r["warps"]), SETTING_ORDER.index(r["setting"]), KERNEL_ORDER.index(r["kernel"])


def main(configs: list[str]) -> None:
    with GRID.open() as f:
        rows = list(csv.DictReader(f))
    header = list(rows[0])
    stored = {key(r): r for r in rows}
    parsed = [(int(b), int(w), s) for b, w, s in (c.split(",") for c in configs)]

    check, todo = parsed[0], parsed[1:]
    for k in TESTS:
        new = run(*check, k)
        old = stored[key(new)]
        for f in FIELDS:
            assert abs(float(old[f]) - float(new[f])) <= 1e-6, f"{check} {k} {f}: stored {old[f]}, rerun {new[f]}"
    print(f"reproduced stored row {check} exactly", flush=True)

    for cfg in todo:
        for k in TESTS:
            new = run(*cfg, k)
            stored[key(new)] = {h: new[h] for h in header}
    with GRID.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(stored.values())  # existing rows keep their order; new rows append
    print(f"wrote {len(stored)} rows to {GRID}")


if __name__ == "__main__":
    main(sys.argv[1:])
