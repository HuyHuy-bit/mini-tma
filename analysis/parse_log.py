"""Summarize core and LSU cycles from a tiny-gpu simulation trace."""

import re
import sys
from collections import Counter
from pathlib import Path

STATE_RE = re.compile(r"^STATE cycle=(\d+) core=(\d+) state=(\w+) lsu=([\w,]*)$")
DONE_RE = re.compile(r"^Completed in (\d+) cycles$")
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
    previous_state = {}
    stall_cycles = 0
    completed = None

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
                # The first WAIT cycle is mandatory even for a non-memory instruction.
                if state == "WAIT" and previous_state.get(core) == "WAIT":
                    stall_cycles += 1
                previous_state[core] = state
            elif line.startswith("STATE "):
                raise ValueError(f"{path}: malformed STATE record: {line.rstrip()}")
            elif match := DONE_RE.match(line):
                completed = int(match[1])

    if not per_core:
        raise ValueError(f"{path}: no STATE records")
    cycles = max(next_cycle.values())
    for core, count in next_cycle.items():
        if count != cycles:
            raise ValueError(f"{path}: core {core} has {count} STATE records for {cycles} cycles")
    if completed is not None and completed != cycles:
        raise ValueError(f"{path}: STATE records cover {cycles} cycles, log says {completed}")

    core_states = sum(per_core.values(), Counter())
    lane_cycles = sum(lsu.values())
    return {
        "cycles": cycles,
        "cores": sorted(per_core),
        "threads": sum(peak_lanes.values()),
        "instructions": core_states["DECODE"],
        "core_states": dict(core_states),
        "per_core": {core: dict(states) for core, states in sorted(per_core.items())},
        "lsu_states": dict(lsu),
        "mem_stall_fraction": stall_cycles / sum(core_states.values()),
        "lsu_busy_fraction": (lsu["REQUESTING"] + lsu["WAITING"]) / lane_cycles
        if lane_cycles
        else 0.0,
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
            f"  memory stall {report['mem_stall_fraction']:.1%} of core time, "
            f"LSUs busy {report['lsu_busy_fraction']:.1%} of lane time"
        )
        print(f"\n  Core time by state ({core_cycles} core-cycles)")
        _table(report["core_states"], CORE_STATES)
        print(f"\n  LSU time by state ({sum(report['lsu_states'].values())} lane-cycles)")
        _table(report["lsu_states"], LSU_STATES)


if __name__ == "__main__":
    main(sys.argv[1:])
