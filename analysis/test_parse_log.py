"""Self-check for parse_log.py. Run: python analysis/test_parse_log.py"""

import tempfile
from pathlib import Path

from parse_log import parse

# Core 0: one load that stalls 1 extra cycle. Core 1: one non-memory instruction, then done.
LOG = """\
STATE cycle=0 core=0 state=DECODE lsu=IDLE,IDLE
STATE cycle=0 core=1 state=DECODE lsu=IDLE
STATE cycle=1 core=0 state=WAIT lsu=REQUESTING,REQUESTING
STATE cycle=1 core=1 state=WAIT lsu=IDLE
STATE cycle=2 core=0 state=WAIT lsu=WAITING,DONE
STATE cycle=2 core=1 state=DONE lsu=IDLE
Completed in 3 cycles
"""


def check(text):
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "log.txt"
        path.write_text(text)
        return parse(path)


def test_parse():
    r = check(LOG)
    assert r["cycles"] == 3 and r["cores"] == [0, 1] and r["threads"] == 3
    assert r["instructions"] == 2
    assert r["core_states"] == {"DECODE": 2, "WAIT": 3, "DONE": 1}
    assert r["mem_stall_fraction"] == 1 / 6
    assert r["lsu_busy_fraction"] == 3 / 9


def test_rejects_bad_logs():
    for bad in (
        LOG.replace("Completed in 3", "Completed in 4"),
        LOG.replace("STATE cycle=2 core=1 state=DONE lsu=IDLE\n", ""),
        LOG.replace("cycle=1 core=1", "cycle=0 core=1"),
        LOG.replace("state=WAIT", "state=TYPO"),
        "Completed in 3 cycles\n",
    ):
        try:
            check(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted bad log:\n{bad}")


if __name__ == "__main__":
    test_parse()
    test_rejects_bad_logs()
    print("parse_log self-check passed")
