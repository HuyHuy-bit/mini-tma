import cocotb

from kernels.asm import assemble

from .helpers.setup import run_kernel

N, T = 16, 4


@cocotb.test()
async def test_matmul16_tiled(dut):
    # Kernel B: each 4-lane block computes one 4x4 tile of C. Per k-step, every lane copies one row
    # of the A tile and one row of the B tile into shared memory (As at 0-15, Bs at 16-31), then
    # lane r accumulates row r of the C tile from shared memory. Lockstep lanes need no barrier.
    program = assemble("""
        CONST R3, #1
        CONST R8, #4
        CONST R12, #16
        DIV R9, %blockIdx, R8          ; tile_row
        MUL R10, R9, R8
        SUB R11, %blockIdx, R10        ; tile_col
        ADD R10, R10, %threadIdx       ; row = 4 * tile_row + r
        MUL R0, R10, R12               ; pA = &A[row][0]
        MUL R2, %threadIdx, R8         ; &As[r][0] = 4r
        MUL R1, %threadIdx, R12
        MUL R9, R11, R8
        ADD R1, R1, R9
        MUL R9, R12, R12
        ADD R1, R1, R9                 ; pB = &B[r][4 * tile_col], B starts at 256
        CONST R4, #0                   ; acc[0..3]
        CONST R5, #0
        CONST R6, #0
        CONST R7, #0
        CONST R12, #0                  ; k-step

    STEP:
        ; As[r][j] = A[row][k0 + j]
        LDR R8, R0
        STS R2, R8
        ADD R0, R0, R3
        ADD R9, R2, R3
        LDR R8, R0
        STS R9, R8
        ADD R0, R0, R3
        ADD R9, R9, R3
        LDR R8, R0
        STS R9, R8
        ADD R0, R0, R3
        ADD R9, R9, R3
        LDR R8, R0
        STS R9, R8
        ADD R0, R0, R3

        ; Bs[r][j] = B[k0 + r][4 * tile_col + j], stored at 16 + 4r + j
        CONST R9, #16
        ADD R9, R9, R2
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
        ADD R1, R1, R3
        ADD R9, R9, R3
        LDR R8, R1
        STS R9, R8
        CONST R8, #61
        ADD R1, R1, R8                 ; 3 + 61 = 64 words: down 4 rows of B

        ; acc[c] += As[r][k] * Bs[k][c]; Bs[k][c] is at 16 + 4k + c for every lane
        LDS R10, R2                    ; As[r][0]
        CONST R9, #16
        LDS R11, R9
        MUL R11, R10, R11
        ADD R4, R4, R11
        CONST R9, #17
        LDS R11, R9
        MUL R11, R10, R11
        ADD R5, R5, R11
        CONST R9, #18
        LDS R11, R9
        MUL R11, R10, R11
        ADD R6, R6, R11
        CONST R9, #19
        LDS R11, R9
        MUL R11, R10, R11
        ADD R7, R7, R11

        ADD R8, R2, R3
        LDS R10, R8                    ; As[r][1]
        CONST R9, #20
        LDS R11, R9
        MUL R11, R10, R11
        ADD R4, R4, R11
        CONST R9, #21
        LDS R11, R9
        MUL R11, R10, R11
        ADD R5, R5, R11
        CONST R9, #22
        LDS R11, R9
        MUL R11, R10, R11
        ADD R6, R6, R11
        CONST R9, #23
        LDS R11, R9
        MUL R11, R10, R11
        ADD R7, R7, R11

        ADD R8, R8, R3
        LDS R10, R8                    ; As[r][2]
        CONST R9, #24
        LDS R11, R9
        MUL R11, R10, R11
        ADD R4, R4, R11
        CONST R9, #25
        LDS R11, R9
        MUL R11, R10, R11
        ADD R5, R5, R11
        CONST R9, #26
        LDS R11, R9
        MUL R11, R10, R11
        ADD R6, R6, R11
        CONST R9, #27
        LDS R11, R9
        MUL R11, R10, R11
        ADD R7, R7, R11

        ADD R8, R8, R3
        LDS R10, R8                    ; As[r][3]
        CONST R9, #28
        LDS R11, R9
        MUL R11, R10, R11
        ADD R4, R4, R11
        CONST R9, #29
        LDS R11, R9
        MUL R11, R10, R11
        ADD R5, R5, R11
        CONST R9, #30
        LDS R11, R9
        MUL R11, R10, R11
        ADD R6, R6, R11
        CONST R9, #31
        LDS R11, R9
        MUL R11, R10, R11
        ADD R7, R7, R11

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
    # Same inputs as test_matmul16, so kernel A and kernel B compare directly.
    a = [256 + (r * N + k) % 45 for r in range(N) for k in range(N)]
    b = [(k * 3 + c) % 8 + 1 for k in range(N) for c in range(N)]
    threads = (N // T) ** 2 * T
    memory = await run_kernel(dut, program, a + b, threads=threads, rows=N, thread_id=1)
    expected = [
        sum(a[r * N + k] * b[k * N + c] for k in range(N)) for r in range(N) for c in range(N)
    ]
    assert memory[2 * N * N : 3 * N * N] == expected
