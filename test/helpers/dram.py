"""Fixed request latency and shared channel bandwidth for the testbench memory."""

from fractions import Fraction


class DramTiming:
    def __init__(self, channels, latency=0, bandwidth=None):
        if latency < 0:
            raise ValueError(f"MEM_LATENCY must be >= 0 cycles, got {latency}")
        if bandwidth is not None and not bandwidth > 0:
            raise ValueError(f"MEM_BW must be > 0 requests/cycle, got {bandwidth}")
        self.latency = latency
        self.bandwidth = bandwidth
        self.first_seen = [None] * channels
        self.ready = [False] * channels
        rate = Fraction(str(min(channels, bandwidth) if bandwidth is not None else channels))
        self.credit_per_cycle = rate.numerator
        self.cost_per_request = rate.denominator
        self.credit = 0
        self.cycle = 0
        self.requests = 0

    def step(self, valid):
        """Serve eligible requests oldest first and hold ready until valid drops."""
        for ch, requesting in enumerate(valid):
            if not requesting:
                self.first_seen[ch], self.ready[ch] = None, False
            elif self.first_seen[ch] is None:
                self.first_seen[ch] = self.cycle
        # Keep fractional credit across cycles, with at most one cycle's grants after idle.
        self.credit = min(
            self.credit + self.credit_per_cycle, self.credit_per_cycle + self.cost_per_request - 1
        )
        due = sorted(
            (self.first_seen[ch], ch)
            for ch, requesting in enumerate(valid)
            if requesting
            and not self.ready[ch]
            and self.cycle - self.first_seen[ch] >= self.latency
        )
        for _, ch in due:
            if self.credit < self.cost_per_request:
                break
            self.credit -= self.cost_per_request
            self.ready[ch] = True
            self.requests += 1
        self.cycle += 1
        return list(self.ready)
