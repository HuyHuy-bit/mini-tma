import cocotb

from kernels.asm import assemble

from .helpers.setup import run_kernel

N = 16


@cocotb.test()
async def test_matmul16(dut):
    program = assemble("""
        MUL R0, %blockIdx, %blockDim
        ADD R0, R0, %threadIdx
        CONST R1, #1
        CONST R2, #16
        CONST R3, #0
        MUL R4, R2, R2
        ADD R5, R4, R4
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
    # Every A value exercises bits above the low byte.
    a = [256 + (r * N + k) % 45 for r in range(N) for k in range(N)]
    b = [(k * 3 + c) % 8 + 1 for k in range(N) for c in range(N)]
    memory = await run_kernel(dut, program, a + b, threads=N * N, rows=N, thread_id=1)
    expected = [
        sum(a[r * N + k] * b[k * N + c] for k in range(N)) for r in range(N) for c in range(N)
    ]
    assert max(expected) < 2**16
    assert memory[2 * N * N : 3 * N * N] == expected
