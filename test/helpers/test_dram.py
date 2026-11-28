"""Self-check for dram.py. Run: python test/helpers/test_dram.py"""

from dram import DramTiming


def served_cycles(timing, arrivals, cycles=12):
    """Return the grant cycle for each channel’s single request."""
    valid = [False] * len(arrivals)
    served = [None] * len(arrivals)
    for cycle in range(cycles):
        valid = [v or arrival == cycle for v, arrival in zip(valid, arrivals)]
        ready = timing.step(valid)
        served = [s if s is not None or not r else cycle for s, r in zip(served, ready)]
        valid = [v and not r for v, r in zip(valid, ready)]
    return served


def test_timing():
    assert served_cycles(DramTiming(2), [0, 0]) == [0, 0]
    assert served_cycles(DramTiming(1, latency=3), [1]) == [4]
    assert served_cycles(DramTiming(3, bandwidth=1), [0, 0, 0]) == [0, 1, 2]
    assert served_cycles(DramTiming(2, bandwidth=0.5), [0, 0]) == [1, 3]
    assert served_cycles(DramTiming(2, latency=2, bandwidth=1), [0, 0]) == [2, 3]
    assert served_cycles(DramTiming(2, bandwidth=1), [5, 5]) == [5, 6]

    timing = DramTiming(3, latency=1)
    served_cycles(timing, [0, 2, 4])
    assert timing.requests == 3


def test_rejects_bad_settings():
    for kwargs in (
        {"latency": -1},
        {"bandwidth": 0},
        {"bandwidth": -2},
        {"bandwidth": float("nan")},
    ):
        try:
            DramTiming(1, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"accepted {kwargs}")


def test_fractional_bandwidth():
    assert served_cycles(DramTiming(4, bandwidth=1.5), [0] * 4) == [0, 1, 1, 2]
    assert served_cycles(DramTiming(3, bandwidth=0.75), [0] * 3) == [1, 2, 3]
    assert served_cycles(DramTiming(1, bandwidth=0.1), [0]) == [9]


if __name__ == "__main__":
    test_timing()
    test_fractional_bandwidth()
    test_rejects_bad_settings()
    print("dram self-check passed")
