import cocotb

from kernels.asm import assemble

from .helpers.setup import run_kernel

N, T = 16, 4


@cocotb.test()
async def test_matmul16_tiled(dut):
    # Kernel B: kernel A' with the B operands read from shared memory. Each 4-lane block computes
    # one 4x4 tile of C. Per k-step, lane r copies row r of the 4x4 B tile into shared words 4r-4r+3,
    # then accumulates row r of the C tile. Only the B tile is staged: lane r alone reads A[row], so
    # A comes straight from global memory as in kernel A'. Lockstep lanes need no barrier.
    program = assemble("""
        CONST R3, #1
        CONST R8, #4
        CONST R12, #16
        DIV R9, %blockIdx, R8          ; tile_row
        MUL R10, R9, R8
        SUB R11, %blockIdx, R10        ; tile_col
        ADD R10, R10, %threadIdx       ; row = 4 * tile_row + r
        MUL R0, R10, R12               ; pA = &A[row][0]
        MUL R2, %threadIdx, R8         ; &Bs[r][0] = 4r
        MUL R1, %threadIdx, R12
        MUL R9, R11, R8
        ADD R1, R1, R9
        MUL R9, R12, R12
        ADD R1, R1, R9                 ; pB = &B[r][4 * tile_col], B starts at 256
        CONST R11, #61
        CONST R4, #0                   ; acc[0..3]
        CONST R5, #0
        CONST R6, #0
        CONST R7, #0
        CONST R12, #0                  ; k-step

    STEP:
        ; Bs[r][j] = B[k0 + r][4 * tile_col + j], stored at 4r + j
        LDR R8, R1
        STS R2, R8
        ADD R1, R1, R3
        ADD R9, R2, R3
        LDR R8, R1
        STS R9, R8
        ADD R1, R1, R3
        ADD R9, R9, R3
        LDR R8, R1
        STS R9, R8
        ADD R1, R1, R3
        ADD R9, R9, R3
        LDR R8, R1
        STS R9, R8
        ADD R1, R1, R11                ; 3 + 61 = 64 words: down 4 rows of B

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

        ; pB ends at 512 + 16r + 4 * tile_col, so &C[row][4 * tile_col] = pB + 64 * tile_row
        DIV R9, %blockIdx, R8          ; R8 is still 4
        CONST R10, #64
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
    # Same inputs as test_matmul16 and test_matmul16_coarse, so kernels A, A' and B compare directly.
    a = [256 + (r * N + k) % 45 for r in range(N) for k in range(N)]
    b = [(k * 3 + c) % 8 + 1 for k in range(N) for c in range(N)]
    threads = (N // T) ** 2 * T
    memory = await run_kernel(dut, program, a + b, threads=threads, rows=N, thread_id=1)
    expected = [
        sum(a[r * N + k] * b[k * N + c] for k in range(N)) for r in range(N) for c in range(N)
    ]
    assert memory[2 * N * N : 3 * N * N] == expected
