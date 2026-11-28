"""Self-check for parse_log.py. Run: python analysis/test_parse_log.py"""

import tempfile
from pathlib import Path

from parse_log import parse

# Core 0 waits on memory while core 1 waits on division.
LOG = """\
STATE cycle=0 core=0 state=DECODE lsu=IDLE,IDLE
STATE cycle=0 core=1 state=DECODE lsu=IDLE
STATE cycle=1 core=0 state=WAIT lsu=REQUESTING,REQUESTING
STATE cycle=1 core=1 state=WAIT lsu=IDLE
STATE cycle=2 core=0 state=WAIT lsu=WAITING,DONE
STATE cycle=2 core=1 state=WAIT lsu=IDLE
STATE cycle=3 core=0 state=WAIT lsu=DONE,DONE
STATE cycle=3 core=1 state=WAIT lsu=IDLE
Completed in 4 cycles
MEMORY name=data latency=2 bandwidth=inf channels=3 requests=3
"""


def check(text):
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "log.txt"
        path.write_text(text)
        return parse(path)


def test_parse():
    r = check(LOG)
    assert r["cycles"] == 4 and r["cores"] == [0, 1] and r["threads"] == 3
    assert r["instructions"] == 2
    assert r["core_states"] == {"DECODE": 2, "WAIT": 6}
    assert r["mem_stall_fraction"] == 2 / 8 and r["divide_stall_fraction"] == 2 / 8
    assert r["lsu_busy_fraction"] == 3 / 12
    assert r["memory"]["latency"] == 2 and r["bus_utilization"] == 3 / 12
    assert check(LOG.replace("bandwidth=inf", "bandwidth=2"))["bus_utilization"] == 3 / 8
    assert check(LOG.replace("MEMORY", "#"))["memory"] is None


def test_unfinished_wait():
    unfinished = check("STATE cycle=0 core=0 state=WAIT lsu=REQUESTING\n")
    assert unfinished["mem_stall_fraction"] == 0 and unfinished["divide_stall_fraction"] == 0


def test_rejects_bad_logs():
    for bad in (
        LOG.replace("Completed in 4", "Completed in 5"),
        LOG.replace("STATE cycle=3 core=1 state=WAIT lsu=IDLE\n", ""),
        LOG.replace("cycle=1 core=1", "cycle=0 core=1"),
        LOG.replace("state=WAIT", "state=TYPO"),
        "Completed in 3 cycles\n",
        LOG.replace("requests=3", "requests=x"),
        LOG.replace("channels=3", "channels=0"),
        LOG.replace("bandwidth=inf", "bandwidth=nan"),
    ):
        try:
            check(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted bad log:\n{bad}")


if __name__ == "__main__":
    test_parse()
    test_unfinished_wait()
    test_rejects_bad_logs()
    print("parse_log self-check passed")
