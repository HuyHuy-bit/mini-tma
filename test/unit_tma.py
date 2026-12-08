import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, Timer

from .helpers.memory import pack, unpack

WAIT, EXECUTE = 0b100, 0b101
IDLE, BUSY, RELAY = range(3)
# Cycles from the LD commit edge to the first port valid at SETUP_CYCLES = 0, measured.
FIRST_ISSUE = 2
INPUTS = (
    "warp", "warp_reset", "core_state", "decoded_tma_cfg", "decoded_tma_ld", "decoded_tma_wait",
    "decoded_ret", "decoded_rd_address", "decoded_immediate", "rs", "rt", "mem_read_ready",
    "mem_read_data", "shared_write_ready",
)


def memory(address):
    return 0x4000 + address


def tile(base, rows, cols, stride, dst):
    return {dst + w: memory(base + w // cols * stride + w % cols) for w in range(rows * cols)}


class Env:
    """Per-port controller behind gpu.sv's one-register bridge each way, plus shared memory."""

    def __init__(self, dut, max_latency, grant):
        self.dut, self.max_latency, self.grant = dut, max_latency, grant
        self.addr_bits = int(dut.ADDR_BITS.value)
        self.data_bits = int(dut.DATA_BITS.value)
        self.shared_bits = int(dut.SHARED_ADDR_BITS.value)
        n = int(dut.NUM_PORTS.value)
        self.valid, self.address = [0] * n, [0] * n
        self.valid_seen, self.address_seen = [0] * n, [0] * n
        self.state, self.count, self.request = [IDLE] * n, [0] * n, [0] * n
        self.ready, self.data = [0] * n, [0] * n
        self.rises = [0] * n
        self.words = {}

    async def run(self):
        while True:
            await FallingEdge(self.dut.clk)
            self.step()

    def step(self):
        dut = self.dut
        valid = unpack(dut.mem_read_valid, 1)
        address = unpack(dut.mem_read_address, self.addr_bits)
        ready_seen, data_seen = self.ready[:], self.data[:]
        for k in range(len(valid)):
            if self.state[k] == IDLE and self.valid_seen[k]:
                self.state[k], self.request[k] = BUSY, self.address_seen[k]
                self.count[k] = random.randint(0, self.max_latency)
            elif self.state[k] == BUSY and self.count[k]:
                self.count[k] -= 1
            elif self.state[k] == BUSY:
                self.state[k], self.ready[k], self.data[k] = RELAY, 1, memory(self.request[k])
            elif self.state[k] == RELAY and not self.valid_seen[k]:
                self.state[k], self.ready[k] = IDLE, 0
            if valid[k] and not self.valid[k]:
                self.rises[k] += 1
                # unpack lists port NUM_PORTS-1 first.
                assert not ready_seen[k], f"port {len(valid) - 1 - k} raised valid while it sees ready"
        self.valid_seen, self.address_seen = self.valid, self.address
        self.valid, self.address = valid, address
        dut.mem_read_ready.value = pack(ready_seen, 1)
        dut.mem_read_data.value = pack(data_seen, self.data_bits)

        write_valid = unpack(dut.shared_write_valid, 1)
        write_address = unpack(dut.shared_write_address, self.shared_bits)
        write_data = unpack(dut.shared_write_data, self.data_bits)
        grant = [int(random.random() < self.grant) for _ in write_valid]
        for v, g, a, d in zip(write_valid, grant, write_address, write_data):
            if v and g:
                assert a not in self.words, f"shared word {a} written twice"
                self.words[a] = d
        dut.shared_write_ready.value = pack(grant, 1)


async def start(dut, max_latency=5, grant=0.7):
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())
    for name in INPUTS:
        getattr(dut, name).value = 0
    dut.reset.value = 1
    await FallingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.reset.value = 0
    env = Env(dut, max_latency, grant)
    cocotb.start_soon(env.run())
    return env


async def execute(dut, **signals):
    dut.core_state.value = EXECUTE
    for name, value in signals.items():
        getattr(dut, name).value = value
    await FallingEdge(dut.clk)
    dut.core_state.value = 0
    dut.decoded_tma_cfg.value = 0
    dut.decoded_tma_ld.value = 0


async def cfg(dut, f, v):
    await execute(dut, decoded_tma_cfg=1, decoded_rd_address=f, decoded_immediate=v)


async def describe(dut, rows, cols, stride):
    for f, v in enumerate((rows, cols, stride)):
        await cfg(dut, f, v)


async def ld(dut, base, dst):
    await execute(dut, decoded_tma_ld=1, rs=base, rt=dst)


async def stalled(dut, **signals):
    dut.core_state.value = WAIT
    for name, value in signals.items():
        getattr(dut, name).value = value
    await Timer(1, units="ns")
    stall = int(dut.stall.value)
    for name in signals:
        getattr(dut, name).value = 0
    return stall


async def wait_until(dut, n):
    dut.core_state.value = WAIT
    dut.decoded_tma_wait.value = 1
    dut.decoded_immediate.value = n
    for _ in range(2000):
        await FallingEdge(dut.clk)
        if not dut.stall.value:
            break
    else:
        assert False, f"TMA.WAIT #{n} never released"
    dut.decoded_tma_wait.value = 0
    dut.core_state.value = 0


@cocotb.test()
async def test_tile_4x4(dut):
    env = await start(dut)
    await describe(dut, 4, 4, 16)
    await ld(dut, 0x100, 0)
    await wait_until(dut, 0)
    assert env.words == tile(0x100, 4, 4, 16, 0)


@cocotb.test()
async def test_odd_tiles(dut):
    env = await start(dut)
    for i, (rows, cols, stride, dst) in enumerate([(1, 1, 0, 63), (3, 5, 7, 10), (2, 8, 16, 40)]):
        env.words = {}
        base = 0x100 * (i + 1)
        await describe(dut, rows, cols, stride)
        await ld(dut, base, dst)
        await wait_until(dut, 0)
        assert env.words == tile(base, rows, cols, stride, dst), (rows, cols, stride, dst)


@cocotb.test()
async def test_one_row_back_to_back(dut):
    # Full grants keep the issue order fixed, so 8 words over 4 ports reuse every port once.
    env = await start(dut, max_latency=0, grant=1.0)
    await describe(dut, 1, 8, 0)
    await ld(dut, 0x100, 0)
    await wait_until(dut, 0)
    assert env.words == tile(0x100, 1, 8, 0, 0)
    assert env.rises == [2, 2, 2, 2]


@cocotb.test()
async def test_queue_full_and_wait(dut):
    env = await start(dut)
    a, b = tile(0x500, 4, 4, 16, 0), tile(0x600, 4, 4, 16, 16)
    await describe(dut, 4, 4, 16)
    await ld(dut, 0x500, 0)
    await ld(dut, 0x600, 16)
    assert await stalled(dut, decoded_tma_ld=1) == 1
    await wait_until(dut, 1)
    assert {k: v for k, v in env.words.items() if k in a} == a
    assert await stalled(dut, decoded_tma_wait=1, decoded_immediate=0) == 1
    await wait_until(dut, 0)
    assert env.words == {**a, **b}
    assert await stalled(dut, decoded_tma_ld=1) == 0


@cocotb.test()
async def test_wait_idle(dut):
    await start(dut)
    assert await stalled(dut, decoded_tma_wait=1, decoded_immediate=0) == 0


@cocotb.test()
async def test_setup_delay(dut):
    await start(dut)
    setup = int(dut.SETUP_CYCLES.value)
    await describe(dut, 1, 1, 0)
    await ld(dut, 0x100, 0)
    cycles = 0
    while not any(unpack(dut.mem_read_valid, 1)):
        assert cycles < 100 + setup, "no word issued"
        await FallingEdge(dut.clk)
        cycles += 1
    dut._log.info(f"SETUP_CYCLES={setup}: first issue {cycles} cycles after the LD commit edge")
    assert cycles == FIRST_ISSUE + setup
    await wait_until(dut, 0)


@cocotb.test()
async def test_cfg_and_ret_wait_for_copies(dut):
    # A descriptor change or a block exit with reads outstanding would corrupt a copy.
    env = await start(dut)
    await describe(dut, 4, 4, 16)
    await ld(dut, 0x700, 0)
    assert await stalled(dut, decoded_tma_cfg=1) == 1
    assert await stalled(dut, decoded_ret=1) == 1
    await wait_until(dut, 0)
    assert env.words == tile(0x700, 4, 4, 16, 0)
    assert await stalled(dut, decoded_tma_cfg=1) == 0
    assert await stalled(dut, decoded_ret=1) == 0


@cocotb.test()
async def test_zero_size_copy_is_empty(dut):
    env = await start(dut)
    for rows, cols in [(1, 0), (0, 4), (0, 0)]:
        await describe(dut, rows, cols, 16)
        await ld(dut, 0x100, 8)
        await wait_until(dut, 0)
        assert env.words == {}, (rows, cols)


@cocotb.test()
async def test_descriptor_resets_to_empty(dut):
    env = await start(dut)
    await describe(dut, 4, 4, 16)
    dut.reset.value = 1
    await FallingEdge(dut.clk)
    dut.reset.value = 0
    await ld(dut, 0x100, 0)
    await wait_until(dut, 0)
    assert env.words == {}


@cocotb.test()
async def test_completion_waits_for_shared_writes(dut):
    env = await start(dut, max_latency=0, grant=0.0)
    await describe(dut, 1, 4, 0)
    await ld(dut, 0x100, 0)
    for _ in range(20):
        await FallingEdge(dut.clk)
    assert not any(unpack(dut.mem_read_valid, 1)), "reads should have returned"
    assert await stalled(dut, decoded_tma_wait=1, decoded_immediate=0) == 1
    env.grant = 1.0
    await wait_until(dut, 0)
    assert env.words == tile(0x100, 1, 4, 0, 0)


@cocotb.test()
async def test_ld_on_the_pop_cycle(dut):
    # Sweep the second LD across the first copy's completion so push and pop land on one edge.
    env = await start(dut, max_latency=0, grant=1.0)
    await describe(dut, 1, 4, 0)
    hits = 0
    for delay in range(24):
        env.words = {}
        await ld(dut, 0x100, 0)
        for _ in range(delay):
            await FallingEdge(dut.clk)
        dut.core_state.value = EXECUTE
        dut.decoded_tma_ld.value = 1
        dut.rs.value, dut.rt.value = 0x200, 8
        await Timer(1, units="ns")
        hits += int(dut.pop.value)
        await FallingEdge(dut.clk)
        dut.core_state.value = 0
        dut.decoded_tma_ld.value = 0
        await wait_until(dut, 0)
        assert env.words == {**tile(0x100, 1, 4, 0, 0), **tile(0x200, 1, 4, 0, 8)}, delay
    assert hits, "no delay put the LD on the pop cycle"


@cocotb.test()
async def test_warp_reset_clears_descriptor(dut):
    env = await start(dut)
    warps = int(dut.WARPS.value)
    dut.warp.value = 0
    await describe(dut, 2, 2, 4)
    if warps > 1:
        dut.warp.value = 1
        await describe(dut, 3, 2, 8)
    dut.warp_reset.value = 1
    await FallingEdge(dut.clk)
    dut.warp_reset.value = 0
    dut.warp.value = 0
    await ld(dut, 0x100, 0)
    await wait_until(dut, 0)
    assert env.words == {}
    if warps > 1:
        dut.warp.value = 1
        await ld(dut, 0x200, 32)
        await wait_until(dut, 0)
        assert env.words == tile(0x200, 3, 2, 8, 32)


@cocotb.test()
async def test_dst_ptr_stays_in_warp_partition(dut):
    env = await start(dut)
    if int(dut.WARPS.value) <= 1:
        return
    dut.warp.value = 0
    await describe(dut, 1, 4, 0)
    await ld(dut, 0x100, 30)
    await wait_until(dut, 0)
    assert set(env.words) == {30, 31, 0, 1}
    assert all(addr < 32 for addr in env.words)
