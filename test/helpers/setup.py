from typing import List
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge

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
    program_memory = Memory(dut, addr_bits=8, data_bits=16, channels=1, name="program")
    data_memory = Memory(dut, addr_bits=8, data_bits=8, channels=4, name="data")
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
    data_memory.display(rows)
    return data_memory.memory
