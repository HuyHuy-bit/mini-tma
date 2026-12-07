import cocotb

from kernels.asm import assemble

from .helpers.setup import run_kernel

N, T = 16, 4


@cocotb.test()
async def test_matmul16_coarse(dut):
    # Kernel A': the control for kernel B. Same thread mapping, unrolling and loop control as
    # test_matmul16_tiled (lane r of block b computes row r of one 4x4 C tile), but every operand
    # comes straight from global memory. The A value is reused from a register across the four
    # columns; all four lanes load the same B words.
    block_size = int(dut.THREADS_PER_BLOCK.value)
    assert block_size in (2, 4, 8)
    row_mul = "" if block_size == 4 else "\n        MUL R10, R9, %blockDim"
    program = assemble(f"""
        CONST R3, #1
        CONST R2, #13
        CONST R8, #4
        CONST R12, #16
        DIV R9, %blockIdx, R8          ; tile_row
        MUL R10, R9, R8
        SUB R11, %blockIdx, R10        ; tile_col{row_mul}
        ADD R10, R10, %threadIdx       ; row = blockDim * tile_row + r
        MUL R0, R10, R12               ; pA = &A[row][0]
        MUL R1, R11, R8
        MUL R9, R12, R12
        ADD R1, R1, R9                 ; pB = &B[0][4 * tile_col], B starts at 256
        CONST R4, #0                   ; acc[0..3]
        CONST R5, #0
        CONST R6, #0
        CONST R7, #0
        CONST R12, #0                  ; k-step

    STEP:
        ; Four unrolled k: acc[c] += A[row][k] * B[k][4 * tile_col + c]
        LDR R8, R0
        ADD R0, R0, R3
        LDR R9, R1
        MUL R9, R8, R9
        ADD R4, R4, R9
        ADD R1, R1, R3
        LDR R9, R1
        MUL R9, R8, R9
        ADD R5, R5, R9
        ADD R1, R1, R3
        LDR R9, R1
        MUL R9, R8, R9
        ADD R6, R6, R9
        ADD R1, R1, R3
        LDR R9, R1
        MUL R9, R8, R9
        ADD R7, R7, R9
        ADD R1, R1, R2                 ; 3 + 13 = 16 words: next row of B

        LDR R8, R0
        ADD R0, R0, R3
        LDR R9, R1
        MUL R9, R8, R9
        ADD R4, R4, R9
        ADD R1, R1, R3
        LDR R9, R1
        MUL R9, R8, R9
        ADD R5, R5, R9
        ADD R1, R1, R3
        LDR R9, R1
        MUL R9, R8, R9
        ADD R6, R6, R9
        ADD R1, R1, R3
        LDR R9, R1
        MUL R9, R8, R9
        ADD R7, R7, R9
        ADD R1, R1, R2

        LDR R8, R0
        ADD R0, R0, R3
        LDR R9, R1
        MUL R9, R8, R9
        ADD R4, R4, R9
        ADD R1, R1, R3
        LDR R9, R1
        MUL R9, R8, R9
        ADD R5, R5, R9
        ADD R1, R1, R3
        LDR R9, R1
        MUL R9, R8, R9
        ADD R6, R6, R9
        ADD R1, R1, R3
        LDR R9, R1
        MUL R9, R8, R9
        ADD R7, R7, R9
        ADD R1, R1, R2

        LDR R8, R0
        ADD R0, R0, R3
        LDR R9, R1
        MUL R9, R8, R9
        ADD R4, R4, R9
        ADD R1, R1, R3
        LDR R9, R1
        MUL R9, R8, R9
        ADD R5, R5, R9
        ADD R1, R1, R3
        LDR R9, R1
        MUL R9, R8, R9
        ADD R6, R6, R9
        ADD R1, R1, R3
        LDR R9, R1
        MUL R9, R8, R9
        ADD R7, R7, R9
        ADD R1, R1, R2

        ADD R12, R12, R3
        CONST R8, #4
        CMP R12, R8
        BRn STEP

        ; pA ends at 16 * row + 16 and pB at 512 + 4 * tile_col, so &C[row][4 * tile_col] = pA + pB - 16
        CONST R8, #16
        ADD R9, R0, R1
        SUB R9, R9, R8
        STR R9, R4
        ADD R9, R9, R3
        STR R9, R5
        ADD R9, R9, R3
        STR R9, R6
        ADD R9, R9, R3
        STR R9, R7
        RET
    """)
    # Same inputs as test_matmul16 and test_matmul16_tiled.
    a = [256 + (r * N + k) % 45 for r in range(N) for k in range(N)]
    b = [(k * 3 + c) % 8 + 1 for k in range(N) for c in range(N)]
    threads = (N // T) ** 2 * T
    memory = await run_kernel(dut, program, a + b, threads=threads, rows=N, thread_id=1)
    expected = [
        sum(a[r * N + k] * b[k * N + c] for k in range(N)) for r in range(N) for c in range(N)
    ]
    assert memory[2 * N * N : 3 * N * N] == expected
