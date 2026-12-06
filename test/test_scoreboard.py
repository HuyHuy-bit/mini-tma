import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from kernels.asm import assemble

from .helpers.setup import run_kernel

EXECUTE = 0b101
WAITING = 0b10


async def watch_overlap(dut, overlaps):
    cores = [dut.cores[c].core_instance for c in range(int(dut.NUM_CORES.value))]
    while True:
        await RisingEdge(dut.clk)
        await ReadOnly()
        for core in cores:
            if not (core.core_state.value.is_resolvable and core.active_warp.value.is_resolvable):
                continue
            active = int(core.active_warp.value)
            lsu_state_val = core.threads[0].warps[active].lsu_instance.lsu_state.value
            if not (lsu_state_val.is_resolvable and core.pending_load.value.is_resolvable):
                continue
            lsu_state = int(lsu_state_val)
            if int(core.core_state.value) == EXECUTE and int(core.pending_load.value) >> active & 1:
                if lsu_state == WAITING:
                    overlaps[0] += 1


@cocotb.test()
async def test_scoreboard(dut):
    # Exercises non-blocking LDR overlap, RAW stall, WAW stall, structural back-to-back LDR, LDR->STR, and LDR->RET.
    program = assemble("""
        MUL R0, %blockIdx, %blockDim
        ADD R0, R0, %threadIdx
        CONST R6, #16
        ADD R6, R6, R0
        CONST R7, #32
        ADD R7, R7, R0

        ; 1. Overlap: LDR R1 runs in background while independent ADD/CONST execute
        LDR R1, R0
        CONST R2, #10
        ADD R2, R2, %threadIdx
        ADD R3, R2, R2

        ; 2. RAW hazard: immediate use of LDR R4
        LDR R4, R6
        ADD R4, R4, R1                 ; stalls on R4 (and R1 if still pending)

        ; 3. WAW hazard: CONST must overwrite LDR result, never vice versa
        LDR R5, R0
        CONST R5, #99

        ; 4. Structural hazard: back-to-back LDR then STR then trailing LDR before RET
        LDR R8, R6
        LDR R9, R7
        ADD R10, R8, R9
        ADD R10, R10, R4
        ADD R10, R10, R5
        CONST R11, #48
        ADD R11, R11, R0               ; out = 48 + i
        STR R11, R10
        LDR R12, R0                    ; in flight into RET
        RET
    """)
    data = [100 + i for i in range(16)] + [200 + i for i in range(16)] + [300 + i for i in range(16)]
    overlaps = [0]
    cocotb.start_soon(watch_overlap(dut, overlaps))
    memory = await run_kernel(dut, program, data, threads=16, rows=64, thread_id=1)
    assert overlaps[0] > 0, "non-blocking LDR never overlapped an independent instruction"
    for i in range(16):
        expected = (200 + i) + (300 + i) + ((200 + i) + (100 + i)) + 99
        assert memory[48 + i] == expected, f"out[{48 + i}]: {memory[48 + i]} != {expected}"
