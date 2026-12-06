import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from kernels.asm import assemble

from .helpers.setup import run_kernel


async def check_warp_handoff(core, clk):
    while True:
        await RisingEdge(clk)
        await ReadOnly()
        if core.park_active.value.is_resolvable and core.park_active.value == 1:
            break
    active = int(core.active_warp.value)
    assert int(core.warp_start.value) == 0b11 and int(core.warp_done.value) == 0
    await RisingEdge(clk)
    await ReadOnly()
    assert int(core.active_warp.value) == 1 - active, "stall did not hand off the warp"
    assert int(core.core_state.value) in (1, 2)  # FETCH or DECODE


@cocotb.test()
async def test_shared(dut):
    # Global words 60-63 expose any shared store routed to the wrong memory.
    program = assemble("""
        MUL R0, %blockIdx, %blockDim
        ADD R0, R0, %threadIdx
        LDR R1, R0
        CONST R2, #60
        ADD R2, R2, %threadIdx
        STS R2, R1
        CONST R3, #63
        SUB R3, R3, %threadIdx
        LDS R4, R3
        CONST R5, #16
        ADD R5, R5, R0
        STR R5, R4
        RET
    """)
    a = [1000 + 37 * i for i in range(16)]
    handoff = None
    if int(dut.WARPS_PER_CORE.value) == 2:
        handoff = cocotb.start_soon(check_warp_handoff(dut.cores[0].core_instance, dut.clk))
    memory = await run_kernel(dut, program, a, threads=16, rows=32, thread_id=1)
    if handoff is not None:
        assert handoff.done(), "no warp handoff was observed"
        await handoff
    expected = [a[4 * (i // 4) + 3 - i % 4] for i in range(16)]
    assert memory[16:32] == expected
    assert memory[60:64] == [0, 0, 0, 0]
