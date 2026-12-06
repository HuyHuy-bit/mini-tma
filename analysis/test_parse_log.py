"""Self-check for parse_log.py. Run: python analysis/test_parse_log.py"""

import re
import tempfile
from pathlib import Path

from parse_log import parse

# Core 0 waits on a global load while core 1 waits on division.
LOG = """\
STATE cycle=0 core=0 state=DECODE lsu=IDLE,IDLE shared=0
STATE cycle=0 core=1 state=DECODE lsu=IDLE shared=0
STATE cycle=1 core=0 state=WAIT lsu=REQUESTING,REQUESTING shared=0
STATE cycle=1 core=1 state=WAIT lsu=IDLE shared=0
STATE cycle=2 core=0 state=WAIT lsu=WAITING,DONE shared=0
STATE cycle=2 core=1 state=WAIT lsu=IDLE shared=0
STATE cycle=3 core=0 state=WAIT lsu=DONE,DONE shared=0
STATE cycle=3 core=1 state=WAIT lsu=IDLE shared=0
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
    assert r["global_stall_fraction"] == 2 / 8 and r["shared_stall_fraction"] == 0
    assert r["divide_stall_fraction"] == 2 / 8
    assert r["lsu_busy_fraction"] == 3 / 12
    assert r["memory"]["latency"] == 2 and r["bus_utilization"] == 3 / 12
    assert check(LOG.replace("bandwidth=inf", "bandwidth=2"))["bus_utilization"] == 3 / 8
    assert check(LOG.replace("MEMORY", "#"))["memory"] is None
    assert r["memory"]["tma_setup"] is None
    assert check(LOG.replace("requests=3", "requests=3 tma_setup=128"))["memory"]["tma_setup"] == 128


def test_legacy_trace():
    result = check(LOG.replace(" shared=0", ""))
    assert result["global_stall_fraction"] == 2 / 8
    assert result["shared_stall_fraction"] == 0
    assert result["mem_stall_fraction"] == 2 / 8


def test_shared_stall():
    r = check(re.sub(r"(core=0 .*)shared=0", r"\1shared=1", LOG))
    assert r["global_stall_fraction"] == 0 and r["shared_stall_fraction"] == 2 / 8
    assert r["mem_stall_fraction"] == 2 / 8
    assert r["divide_stall_fraction"] == 2 / 8


def test_tma_stall():
    # core 1's three WAIT samples (all lanes IDLE) become TMA stall instead of divide
    r = check(re.sub(r"(core=1 .*shared=0)", r"\1 tma=1", LOG))
    assert r["tma_stall_fraction"] == 2 / 8 and r["divide_stall_fraction"] == 0
    assert r["global_stall_fraction"] == 2 / 8
    assert check(LOG)["tma_stall_fraction"] == 0  # records without tma= still parse
    # tma=1 in WAIT still classifies as TMA stall even when a background non-blocking load is WAITING
    bg = check(re.sub(r"(core=0 state=WAIT lsu=\S+ shared=0)", r"\1 tma=1", LOG))
    assert bg["tma_stall_fraction"] == 2 / 8 and bg["global_stall_fraction"] == 0


def test_request_stall():
    req_log = """\
STATE cycle=0 core=0 state=DECODE lsu=IDLE shared=0 tma=0
STATE cycle=1 core=0 state=REQUEST lsu=WAITING shared=0 tma=0
STATE cycle=2 core=0 state=REQUEST lsu=DONE shared=0 tma=0
STATE cycle=3 core=0 state=REQUEST lsu=IDLE shared=0 tma=0
STATE cycle=4 core=0 state=WAIT lsu=IDLE shared=0 tma=0
Completed in 5 cycles
"""
    r = check(req_log)
    assert r["global_stall_fraction"] == 2 / 5


def test_unfinished_wait():
    unfinished = check("STATE cycle=0 core=0 state=WAIT lsu=REQUESTING shared=0\n")
    assert unfinished["global_stall_fraction"] == 0 and unfinished["divide_stall_fraction"] == 0


def test_rejects_bad_logs():
    for bad in (
        LOG.replace("Completed in 4", "Completed in 5"),
        LOG.replace("STATE cycle=3 core=1 state=WAIT lsu=IDLE shared=0\n", ""),
        LOG.replace("cycle=1 core=1", "cycle=0 core=1"),
        LOG.replace("state=WAIT", "state=TYPO"),
        LOG.replace("lsu=IDLE shared=0", "lsu=IDLE shared=2"),
        LOG.replace("lsu=IDLE shared=0", "lsu=IDLE shared=0 tma=2"),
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
    test_legacy_trace()
    test_shared_stall()
    test_tma_stall()
    test_request_stall()
    test_unfinished_wait()
    test_rejects_bad_logs()
    print("parse_log self-check passed")
