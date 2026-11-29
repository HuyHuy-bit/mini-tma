import cocotb

from kernels.asm import assemble

from .helpers.setup import run_kernel


@cocotb.test()
async def test_matadd(dut):
    program = assemble("""
        MUL R0, %blockIdx, %blockDim
        ADD R0, R0, %threadIdx
        CONST R1, #0
        CONST R2, #8
        CONST R3, #16
        ADD R4, R1, R0
        LDR R4, R4
        ADD R5, R2, R0
        LDR R5, R5
        ADD R6, R4, R5
        ADD R7, R3, R0
        STR R7, R6
        RET
    """)
    data = [
        0, 1, 2, 3, 4, 5, 6, 7,  # Matrix A (1 x 8)
        0, 1, 2, 3, 4, 5, 6, 7  # Matrix B (1 x 8)
    ]
    memory = await run_kernel(dut, program, data, threads=8, rows=24)
    expected = [a + b for a, b in zip(data[:8], data[8:])]
    assert memory[16:24] == expected
