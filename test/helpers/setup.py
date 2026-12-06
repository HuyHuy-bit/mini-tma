import os
from typing import List

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge

from . import golden
from .format import format_cycle
from .logger import logger
from .memory import Memory


async def setup(
    dut,
    program_memory: Memory,
    program: List[int],
    data_memory: Memory,
    data: List[int],
    threads: int,
):
    clock = Clock(dut.clk, 25, units="us")
    cocotb.start_soon(clock.start())

    dut.start.value = 0  # a previous test in the same simulation leaves it high
    dut.reset.value = 1
    await RisingEdge(dut.clk)
    dut.reset.value = 0

    program_memory.load(program)
    data_memory.load(data)

    dut.device_control_write_enable.value = 1
    dut.device_control_data.value = threads
    await RisingEdge(dut.clk)
    dut.device_control_write_enable.value = 0

    dut.start.value = 1


async def run_kernel(dut, program, data, threads, rows, thread_id=None):
    warps_per_core = int(dut.WARPS_PER_CORE.value)
    warp_bits = (warps_per_core - 1).bit_length()
    program_memory = Memory(dut, addr_bits=8, data_bits=16, channels=1, name="program")
    bandwidth = os.environ.get("MEM_BW")
    data_memory = Memory(
        dut,
        addr_bits=int(dut.DATA_MEM_ADDR_BITS.value),
        data_bits=int(dut.DATA_MEM_DATA_BITS.value),
        channels=int(dut.DATA_MEM_NUM_CHANNELS.value),
        name="data",
        latency=int(os.environ.get("MEM_LATENCY") or 0),
        bandwidth=float(bandwidth) if bandwidth else None,
    )
    expected = golden.run(
        program,
        data,
        threads,
        threads_per_block=int(dut.THREADS_PER_BLOCK.value),
        data_bits=data_memory.data_bits,
        addr_bits=data_memory.addr_bits,
        shared_bits=int(dut.SHARED_MEM_ADDR_BITS.value) - warp_bits,
    )
    await setup(dut, program_memory, program, data_memory, data, threads)
    data_memory.display(rows)

    cycles = 0
    while dut.done.value != 1:
        data_memory.run()
        program_memory.run()
        await ReadOnly()
        format_cycle(dut, cycles, thread_id)
        await RisingEdge(dut.clk)
        cycles += 1

    logger.info(f"Completed in {cycles} cycles")
    timing = data_memory.timing
    logger.info(
        f"MEMORY name=data latency={timing.latency} "
        f"bandwidth={'inf' if timing.bandwidth is None else timing.bandwidth} "
        f"channels={data_memory.channels} requests={timing.requests} "
        f"tma_setup={int(dut.TMA_SETUP_CYCLES.value)}"
    )
    data_memory.display(rows)
    assert len(data_memory.memory) == len(expected)
    for address, reference in enumerate(expected):
        actual = data_memory.memory[address]
        assert actual == reference, f"data[{address}]: RTL {actual}, reference {reference}"
    return data_memory.memory
