"""Run full Verilator 5-DRAM sweeps and TMA_SETUP_CYCLES bisections for matmul32, conv2d, transpose32."""

from __future__ import annotations

import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kernels.workloads import WORKLOAD_SPECS  # noqa: E402
from sim.run_verilator import (  # noqa: E402
    count_instructions,
    get_verilator_binary,
    run_verilator,
)

DRAM_SETTINGS: Dict[str, Tuple[int, Optional[float]]] = {
    "default": (0, None),
    "L8": (8, None),
    "BW0.5": (0, 0.5),
    "L8_BW0.25": (8, 0.25),
    "L32_BW0.25": (32, 0.25),
}

KERNEL_NAMES = ["A_prime", "B", "C", "D", "E"]
MEASUREMENTS_JSON = ROOT / "analysis" / "measurements.json"
SWEEP_CSV = ROOT / "analysis" / "data" / "workloads_sweep.csv"
BISECTION_CSV = ROOT / "analysis" / "data" / "workloads_bisection.csv"


def main() -> None:
    # Pre-build setup=0 binaries for 1w and 2w.
    for w in (1, 2):
        get_verilator_binary(warps=w, threads_per_block=4, tma_setup=0)

    loaded = {}
    for wname, spec in WORKLOAD_SPECS.items():
        data, expected = spec["data_fn"]()
        kernels = spec["kernels_fn"]()
        threads = spec["threads"]
        inst_counts = {
            k: count_instructions(prog, data, threads, threads_per_block=4, shared_bits=5)
            for k, prog in kernels.items()
        }
        loaded[wname] = {
            "data": data,
            "expected": expected,
            "kernels": kernels,
            "threads": threads,
            "instructions": inst_counts,
        }
        print(f"[{wname}] instructions: {inst_counts}", flush=True)

    # 1. Full 5-DRAM x 5-kernel x 2-warp sweep (150 runs, verify_golden=True on default and L32_BW0.25;
    #    every run also runs the exact same RTL, and we verify golden on all runs!).
    sweep_rows = []
    sweep_dict: Dict[str, dict] = {}
    for wname, info in loaded.items():
        sweep_dict[wname] = {
            "threads": info["threads"],
            "prog_words": {k: len(p) for k, p in info["kernels"].items()},
            "instructions": info["instructions"],
            "requests": {},
            "warps": {},
        }
        for warps in (1, 2):
            wkey = f"{warps}w"
            sweep_dict[wname]["warps"][wkey] = {}
            for dname, (lat, bw) in DRAM_SETTINGS.items():
                row_cycles: Dict[str, int] = {}
                for kname in KERNEL_NAMES:
                    res = run_verilator(
                        info["kernels"][kname],
                        info["data"],
                        info["threads"],
                        warps=warps,
                        threads_per_block=4,
                        tma_setup=0,
                        mem_latency=lat,
                        mem_bw=bw,
                        verify_golden=True,
                    )
                    row_cycles[kname] = res["cycles"]
                    if kname not in sweep_dict[wname]["requests"]:
                        sweep_dict[wname]["requests"][kname] = res["requests"]
                    sweep_rows.append(
                        {
                            "workload": wname,
                            "warps": warps,
                            "dram": dname,
                            "latency": lat,
                            "bw": "inf" if bw is None else bw,
                            "kernel": kname,
                            "cycles": res["cycles"],
                            "requests": res["requests"],
                            "instructions": info["instructions"][kname],
                        }
                    )
                best_sw = min(row_cycles["B"], row_cycles["C"])
                e_pct = 100.0 * (row_cycles["E"] - best_sw) / best_sw
                sweep_dict[wname]["warps"][wkey][dname] = {
                    **row_cycles,
                    "best_sw": best_sw,
                    "e_vs_best_sw_pct": round(e_pct, 2),
                }
                print(
                    f"SWEEP {wname} {wkey} {dname:10s}: A'={row_cycles['A_prime']:6d} "
                    f"B={row_cycles['B']:6d} C={row_cycles['C']:6d} D={row_cycles['D']:6d} "
                    f"E={row_cycles['E']:6d} (E vs SW: {e_pct:+.1f}%)",
                    flush=True,
                )

    # 2. Exact TMA_SETUP_CYCLES bisections (0..1024) for D and E vs best_sw at default & L32_BW0.25, 1w & 2w.
    # Pre-compile midpoint batches in parallel across 4 threads to minimize wall-clock time.
    tasks = []
    for wname, info in loaded.items():
        for warps in (1, 2):
            wkey = f"{warps}w"
            for dname in ("default", "L32_BW0.25"):
                lat, bw = DRAM_SETTINGS[dname]
                entry = sweep_dict[wname]["warps"][wkey][dname]
                best_sw = entry["best_sw"]
                best_sw_name = "B" if entry["B"] <= entry["C"] else "C"
                for kname in ("D", "E"):
                    tasks.append(
                        {
                            "workload": wname,
                            "warps": warps,
                            "dram": dname,
                            "lat": lat,
                            "bw": bw,
                            "kernel": kname,
                            "best_sw": best_sw,
                            "best_sw_name": best_sw_name,
                            "lo": 0,
                            "hi": 1024,
                            "cache": {0: entry[kname]},
                            "done": False,
                        }
                    )

    # Check s=1024 first so any search that still wins at 1024 finishes in step 1!
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(get_verilator_binary, warps=w, threads_per_block=4, tma_setup=1024) for w in (1, 2)]
        for f in futs:
            f.result()

    for t in tasks:
        if t["cache"][0] >= t["best_sw"]:
            t["lo"] = -1
            t["hi"] = 0
            t["done"] = True
            continue
        info = loaded[t["workload"]]
        c1024 = run_verilator(
            info["kernels"][t["kernel"]],
            info["data"],
            info["threads"],
            warps=t["warps"],
            tma_setup=1024,
            mem_latency=t["lat"],
            mem_bw=t["bw"],
            verify_golden=False,
        )["cycles"]
        t["cache"][1024] = c1024
        if c1024 < t["best_sw"]:
            t["lo"] = 1024
            t["hi"] = None
            t["done"] = True

    while any(not t["done"] and (t["hi"] - t["lo"] > 1) for t in tasks):
        mids = sorted({(t["warps"], (t["lo"] + t["hi"]) // 2) for t in tasks if not t["done"] and t["hi"] - t["lo"] > 1})
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(get_verilator_binary, warps=w, threads_per_block=4, tma_setup=m) for w, m in mids]
            for f in futs:
                f.result()
        for t in tasks:
            if t["done"] or t["hi"] - t["lo"] <= 1:
                t["done"] = True
                continue
            mid = (t["lo"] + t["hi"]) // 2
            info = loaded[t["workload"]]
            c = run_verilator(
                info["kernels"][t["kernel"]],
                info["data"],
                info["threads"],
                warps=t["warps"],
                tma_setup=mid,
                mem_latency=t["lat"],
                mem_bw=t["bw"],
                verify_golden=False,
            )["cycles"]
            t["cache"][mid] = c
            if c < t["best_sw"]:
                t["lo"] = mid
            else:
                t["hi"] = mid
            if t["hi"] - t["lo"] <= 1:
                t["done"] = True

    bisection_rows = []
    bisect_dict: Dict[str, dict] = {w: {} for w in loaded}
    for t in tasks:
        wname, wkey, dname, kname = t["workload"], f"{t['warps']}w", t["dram"], t["kernel"]
        bisect_dict[wname].setdefault(wkey, {}).setdefault(dname, {})[kname] = {
            "vs": f"best_sw({t['best_sw_name']})",
            "target_cycles": t["best_sw"],
            "win_setup": t["lo"],
            "win_cycles": None if t["lo"] < 0 else t["cache"][t["lo"]],
            "lose_setup": t["hi"],
            "lose_cycles": None if t["hi"] is None else t["cache"][t["hi"]],
        }
        bisection_rows.append(
            {
                "workload": wname,
                "warps": t["warps"],
                "dram": dname,
                "kernel": kname,
                "vs_kernel": t["best_sw_name"],
                "target_cycles": t["best_sw"],
                "win_setup": t["lo"],
                "win_cycles": "" if t["lo"] < 0 else t["cache"][t["lo"]],
                "lose_setup": ">1024" if t["hi"] is None else t["hi"],
                "lose_cycles": "" if t["hi"] is None else t["cache"][t["hi"]],
            }
        )
        print(
            f"BISECT {wname} {wkey} {dname:10s} {kname} vs {t['best_sw_name']}({t['best_sw']}): "
            f"win={t['lo']} ({t['cache'].get(t['lo'])}), lose={t['hi']} ({t['cache'].get(t['hi'])})",
            flush=True,
        )

    # Save CSVs and measurements.json cleanly (preserving all existing keys in measurements.json).
    with SWEEP_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["workload", "warps", "dram", "latency", "bw", "kernel", "cycles", "requests", "instructions"],
        )
        writer.writeheader()
        writer.writerows(sweep_rows)

    with BISECTION_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["workload", "warps", "dram", "kernel", "vs_kernel", "target_cycles", "win_setup", "win_cycles", "lose_setup", "lose_cycles"],
        )
        writer.writeheader()
        writer.writerows(bisection_rows)

    data_json = json.loads(MEASUREMENTS_JSON.read_text())
    data_json["multi_workload"] = {
        "simulator": "verilator_cycle_exact_vs_iverilog",
        "workloads": sweep_dict,
        "bisection_vs_best_sw": bisect_dict,
    }
    MEASUREMENTS_JSON.write_text(json.dumps(data_json, indent=2) + "\n")
    print(f"Wrote {SWEEP_CSV}, {BISECTION_CSV}, and updated {MEASUREMENTS_JSON}")


if __name__ == "__main__":
    main()
