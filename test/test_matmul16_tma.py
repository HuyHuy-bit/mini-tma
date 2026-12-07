import cocotb

from kernels.asm import assemble

from .helpers.setup import run_kernel

N, T = 16, 4


@cocotb.test()
async def test_matmul16_tma(dut):
    # Kernel D: kernel B with the B-tile copy done by the TMA engine. Lane 0 issues one TMA.LD per
    # k-step, which moves the 4x4 tile from global memory to shared words 0-15; TMA.WAIT blocks the
    # core until it lands. A still comes straight from global memory as in kernel B.
    block_size = int(dut.THREADS_PER_BLOCK.value)
    assert block_size in (2, 4, 8)
    row_mul = "" if block_size == 4 else "\n        MUL R10, R9, %blockDim"
    program = assemble(f"""
        CONST R3, #1
        CONST R8, #4
        CONST R12, #16
        DIV R9, %blockIdx, R8          ; tile_row
        MUL R10, R9, R8
        SUB R11, %blockIdx, R10        ; tile_col{row_mul}
        ADD R10, R10, %threadIdx       ; row = blockDim * tile_row + r
        MUL R0, R10, R12               ; pA = &A[row][0]
        MUL R2, %threadIdx, R8         ; &Bs[r][0] = 4r
        MUL R1, %threadIdx, R12
        MUL R9, R11, R8
        ADD R1, R1, R9
        MUL R9, R12, R12
        ADD R1, R1, R9                 ; pB = &B[r][4 * tile_col], B starts at 256
        CONST R11, #64
        CONST R4, #0                   ; acc[0..3]
        CONST R5, #0
        CONST R6, #0
        CONST R7, #0
        CONST R12, #0                  ; k-step
        TMA.CFG #0, #4
        TMA.CFG #1, #4
        TMA.CFG #2, #16

    STEP:
        TMA.LD R1, R2                  ; lane 0: &B[k0][4 * tile_col] -> shared 0-15 (lane 0's R2 = 0)
        TMA.WAIT #0
        ADD R1, R1, R11                ; down 4 rows of B

        ; Four unrolled k: acc[c] += A[row][k0 + k] * Bs[k][c], at shared 4k + c for every lane
        LDR R8, R0
        ADD R0, R0, R3
        CONST R9, #0
        LDS R10, R9
        MUL R10, R8, R10
        ADD R4, R4, R10
        CONST R9, #1
        LDS R10, R9
        MUL R10, R8, R10
        ADD R5, R5, R10
        CONST R9, #2
        LDS R10, R9
        MUL R10, R8, R10
        ADD R6, R6, R10
        CONST R9, #3
        LDS R10, R9
        MUL R10, R8, R10
        ADD R7, R7, R10

        LDR R8, R0
        ADD R0, R0, R3
        CONST R9, #4
        LDS R10, R9
        MUL R10, R8, R10
        ADD R4, R4, R10
        CONST R9, #5
        LDS R10, R9
        MUL R10, R8, R10
        ADD R5, R5, R10
        CONST R9, #6
        LDS R10, R9
        MUL R10, R8, R10
        ADD R6, R6, R10
        CONST R9, #7
        LDS R10, R9
        MUL R10, R8, R10
        ADD R7, R7, R10

        LDR R8, R0
        ADD R0, R0, R3
        CONST R9, #8
        LDS R10, R9
        MUL R10, R8, R10
        ADD R4, R4, R10
        CONST R9, #9
        LDS R10, R9
        MUL R10, R8, R10
        ADD R5, R5, R10
        CONST R9, #10
        LDS R10, R9
        MUL R10, R8, R10
        ADD R6, R6, R10
        CONST R9, #11
        LDS R10, R9
        MUL R10, R8, R10
        ADD R7, R7, R10

        LDR R8, R0
        ADD R0, R0, R3
        CONST R9, #12
        LDS R10, R9
        MUL R10, R8, R10
        ADD R4, R4, R10
        CONST R9, #13
        LDS R10, R9
        MUL R10, R8, R10
        ADD R5, R5, R10
        CONST R9, #14
        LDS R10, R9
        MUL R10, R8, R10
        ADD R6, R6, R10
        CONST R9, #15
        LDS R10, R9
        MUL R10, R8, R10
        ADD R7, R7, R10

        ADD R12, R12, R3
        CONST R8, #4
        CMP R12, R8
        BRn STEP

        ; pB ends at 512 + 16r + 4 * tile_col, so &C[row][4 * tile_col] = pB + (16 * blockDim) * tile_row
        DIV R9, %blockIdx, R8          ; R8 is still 4
        CONST R10, #{16 * block_size}
        MUL R9, R9, R10
        ADD R9, R9, R1
        STR R9, R4
        ADD R9, R9, R3
        STR R9, R5
        ADD R9, R9, R3
        STR R9, R6
        ADD R9, R9, R3
        STR R9, R7
        RET
    """)
    # Same inputs as test_matmul16 and test_matmul16_coarse, so kernels A, A', B and D compare directly.
    a = [256 + (r * N + k) % 45 for r in range(N) for k in range(N)]
    b = [(k * 3 + c) % 8 + 1 for k in range(N) for c in range(N)]
    threads = (N // T) ** 2 * T
    memory = await run_kernel(dut, program, a + b, threads=threads, rows=N, thread_id=1)
    expected = [
        sum(a[r * N + k] * b[k * N + c] for k in range(N)) for r in range(N) for c in range(N)
    ]
    assert memory[2 * N * N : 3 * N * N] == expected
