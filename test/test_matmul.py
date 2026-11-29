import cocotb

from kernels.asm import assemble

from .helpers.setup import run_kernel


@cocotb.test()
async def test_matmul(dut):
    program = assemble("""
        MUL R0, %blockIdx, %blockDim
        ADD R0, R0, %threadIdx
        CONST R1, #1
        CONST R2, #2
        CONST R3, #0
        CONST R4, #4
        CONST R5, #8
        DIV R6, R0, R2
        MUL R7, R6, R2
        SUB R7, R0, R7
        CONST R8, #0
        CONST R9, #0
        LOOP:
          MUL R10, R6, R2
          ADD R10, R10, R9
          ADD R10, R10, R3
          LDR R10, R10
          MUL R11, R9, R2
          ADD R11, R11, R7
          ADD R11, R11, R4
          LDR R11, R11
          MUL R12, R10, R11
          ADD R8, R8, R12
          ADD R9, R9, R1
          CMP R9, R2
          BRn LOOP
        ADD R9, R5, R0
        STR R9, R8
        RET
    """)
    data = [
        1, 2, 3, 4,  # Matrix A (2 x 2)
        1, 2, 3, 4,  # Matrix B (2 x 2)
    ]
    memory = await run_kernel(dut, program, data, threads=4, rows=12, thread_id=1)
    expected = [
        sum(data[2 * row + k] * data[4 + 2 * k + col] for k in range(2))
        for row in range(2)
        for col in range(2)
    ]
    assert memory[8:12] == expected
