"""Summarize core and LSU cycles from a tiny-gpu simulation trace."""

import re
import sys
from collections import Counter
from pathlib import Path

STATE_RE = re.compile(r"^STATE cycle=(\d+) core=(\d+) state=(\w+) lsu=([\w,]*)(?: shared=([01]))?(?: tma=([01]))?$")
DONE_RE = re.compile(r"^Completed in (\d+) cycles$")
MEMORY_RE = re.compile(
    r"^MEMORY name=(\w+) latency=(\d+) bandwidth=(\S+) channels=(\d+) requests=(\d+)(?: tma_setup=(\d+))?$"
)
LOG_DIR = Path(__file__).resolve().parent.parent / "test" / "logs"

CORE_STATES = {
    "IDLE": "waiting to start",
    "FETCH": "fetching the instruction from program memory",
    "DECODE": "decoding the instruction",
    "REQUEST": "reading operands and starting memory operations",
    "WAIT": "waiting for all lanes to proceed",
    "EXECUTE": "ALU and branch",
    "UPDATE": "writing registers, NZP, and PC",
    "DONE": "finished the current block",
}
LSU_STATES = {
    "IDLE": "no load/store in flight",
    "REQUESTING": "sending a request to memory",
    "WAITING": "waiting for memory to answer",
    "DONE": "holding the result until the core moves on",
}


def parse(path):
    per_core = {}
    next_cycle = Counter()
    peak_lanes = Counter()
    lsu = Counter()
    held_by = {}
    in_request = set()
    stalls = Counter()
    completed = None
    memory = None

    with Path(path).open() as trace:
        for line in trace:
            if match := STATE_RE.match(line):
                cycle, core = int(match[1]), int(match[2])
                state = match[3]
                lanes = match[4].split(",") if match[4] else []
                if cycle != next_cycle[core]:
                    raise ValueError(
                        f"{path}: core {core} expected cycle {next_cycle[core]}, got {cycle}"
                    )
                if state not in CORE_STATES or any(lane not in LSU_STATES for lane in lanes):
                    raise ValueError(f"{path}: unknown state in {line.rstrip()}")
                next_cycle[core] += 1
                per_core.setdefault(core, Counter())[state] += 1
                peak_lanes[core] = max(peak_lanes[core], len(lanes))
                lsu.update(lanes)
                if state == "REQUEST":
                    if core in in_request:
                        stalls["global"] += 1
                    else:
                        in_request.add(core)
                else:
                    in_request.discard(core)
                if state == "WAIT":
                    # A second WAIT sample confirms the preceding cycle held the scheduler.
                    if core in held_by:
                        stalls[held_by[core]] += 1
                    if match[6] == "1":
                        held_by[core] = "tma"
                    elif any(lane in ("REQUESTING", "WAITING") for lane in lanes):
                        held_by[core] = "shared" if match[5] == "1" else "global"
                    else:
                        held_by[core] = "divide"
                else:
                    held_by.pop(core, None)
            elif line.startswith("STATE "):
                raise ValueError(f"{path}: malformed STATE record: {line.rstrip()}")
            elif match := DONE_RE.match(line):
                completed = int(match[1])
            elif match := MEMORY_RE.match(line):
                memory = {
                    "name": match[1],
                    "latency": int(match[2]),
                    "bandwidth": float(match[3]),
                    "channels": int(match[4]),
                    "requests": int(match[5]),
                    "tma_setup": int(match[6]) if match[6] else None,
                }
            elif line.startswith("MEMORY "):
                raise ValueError(f"{path}: malformed MEMORY record: {line.rstrip()}")

    if not per_core:
        raise ValueError(f"{path}: no STATE records")
    cycles = max(next_cycle.values())
    for core, count in next_cycle.items():
        if count != cycles:
            raise ValueError(f"{path}: core {core} has {count} STATE records for {cycles} cycles")
    if completed is not None and completed != cycles:
        raise ValueError(f"{path}: STATE records cover {cycles} cycles, log says {completed}")

    core_states = sum(per_core.values(), Counter())
    bus_utilization = None
    if memory:
        if not memory["bandwidth"] > 0 or memory["channels"] == 0:
            raise ValueError(f"{path}: invalid memory bandwidth or channel count")
        peak = min(memory["bandwidth"], memory["channels"])
        bus_utilization = memory["requests"] / (cycles * peak)
    core_cycles = sum(core_states.values())
    lane_cycles = sum(lsu.values())
    return {
        "cycles": cycles,
        "cores": sorted(per_core),
        "threads": sum(peak_lanes.values()),
        "instructions": core_states["DECODE"],
        "core_states": dict(core_states),
        "per_core": {core: dict(states) for core, states in sorted(per_core.items())},
        "lsu_states": dict(lsu),
        "mem_stall_fraction": (stalls["global"] + stalls["shared"]) / core_cycles,
        "global_stall_fraction": stalls["global"] / core_cycles,
        "shared_stall_fraction": stalls["shared"] / core_cycles,
        "tma_stall_fraction": stalls["tma"] / core_cycles,
        "divide_stall_fraction": stalls["divide"] / core_cycles,
        "lsu_busy_fraction": (lsu["REQUESTING"] + lsu["WAITING"]) / lane_cycles
        if lane_cycles
        else 0.0,
        "memory": memory,
        "bus_utilization": bus_utilization,
    }


def _table(counts, meanings):
    total = sum(counts.values())
    for state, meaning in meanings.items():
        count = counts.get(state, 0)
        fraction = count / total if total else 0.0
        bar = "█" * round(20 * fraction)
        print(f"    {state:<11}{count:>6}  {fraction:6.1%}  {bar:<20}  {meaning}")


def main(paths):
    if not paths:
        latest = max(
            LOG_DIR.glob("log_*.txt"), key=lambda path: path.stat().st_mtime_ns, default=None
        )
        if latest is None:
            sys.exit("no traces in test/logs; run make test_matadd or make test_matmul")
        paths = [latest]

    for path in paths:
        report = parse(path)
        core_cycles = sum(report["core_states"].values())
        instructions = report["instructions"]
        print(f"\n{Path(path).name}")
        print(
            f"  {report['cycles']} cycles, cores {report['cores']}, "
            f"{report['threads']} peak lanes summed across cores"
        )
        if instructions:
            print(
                f"  {instructions} decoded instructions ({core_cycles / instructions:.1f} core-cycles each)"
            )
        else:
            print("  0 decoded instructions")
        print(
            f"  stall: global memory {report['global_stall_fraction']:.1%}, shared memory "
            f"{report['shared_stall_fraction']:.1%}, TMA {report['tma_stall_fraction']:.1%}, "
            f"divide {report['divide_stall_fraction']:.1%} "
            "of core time; "
            f"LSUs busy {report['lsu_busy_fraction']:.1%} of lane time"
        )
        if memory := report["memory"]:
            print(
                f"  {memory['name']} memory: latency {memory['latency']} cycles, "
                f"bandwidth {memory['bandwidth']:g} req/cycle, {memory['requests']} requests, "
                f"bus {report['bus_utilization']:.1%} of peak"
                + (f", TMA setup delay {memory['tma_setup']} cycles" if memory["tma_setup"] is not None else "")
            )
        print(f"\n  Core time by state ({core_cycles} core-cycles)")
        _table(report["core_states"], CORE_STATES)
        print(f"\n  LSU time by state ({sum(report['lsu_states'].values())} lane-cycles)")
        _table(report["lsu_states"], LSU_STATES)


if __name__ == "__main__":
    main(sys.argv[1:])
