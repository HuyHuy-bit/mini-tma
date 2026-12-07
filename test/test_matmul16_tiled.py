import cocotb

from kernels.asm import assemble

from .helpers.setup import run_kernel

N, T = 16, 4

_K_STEP = """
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
"""


def _build_tiled_program(block_size: int):
    assert block_size in (2, 4, 8)
    if block_size == 4:
        return assemble(f"""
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
{_K_STEP}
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
    if block_size == 2:
        return assemble(f"""
        CONST R3, #1
        CONST R8, #4
        CONST R12, #16
        DIV R9, %blockIdx, R8          ; tile_row
        MUL R10, R9, R8
        SUB R11, %blockIdx, R10        ; tile_col
        MUL R10, R9, %blockDim
        ADD R10, R10, %threadIdx       ; row = 2 * tile_row + t
        MUL R0, R10, R12               ; pA = &A[row][0]
        MUL R2, %threadIdx, R8         ; &Bs[t][0] = 4t
        MUL R1, %threadIdx, R12
        MUL R9, R11, R8
        ADD R1, R1, R9
        MUL R9, R12, R12
        ADD R1, R1, R9                 ; pB = &B[t][4 * tile_col], B starts at 256
        CONST R11, #29                 ; 3 + 29 = 32 words: down 2 rows of B
        CONST R4, #0                   ; acc[0..3]
        CONST R5, #0
        CONST R6, #0
        CONST R7, #0
        CONST R12, #0                  ; k-step

    STEP:
        ; Each lane copies rows t and t+2 of the 4x4 B tile into shared words 4t..4t+3 and 4t+8..4t+11.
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
        ADD R1, R1, R11
        CONST R10, #5
        ADD R9, R9, R10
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
        ADD R1, R1, R11
{_K_STEP}
        ADD R12, R12, R3
        CONST R8, #4
        CMP R12, R8
        BRn STEP

        ; pB ends at 512 + 16t + 4 * tile_col, so &C[row][4 * tile_col] = pB + 32 * tile_row
        DIV R9, %blockIdx, R8
        CONST R10, #32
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
    return assemble(f"""
        CONST R3, #1
        CONST R8, #4
        CONST R12, #16
        DIV R9, %blockIdx, R8          ; tile_row
        MUL R10, R9, R8
        SUB R11, %blockIdx, R10        ; tile_col
        MUL R10, R9, %blockDim
        ADD R10, R10, %threadIdx       ; row = 8 * tile_row + t
        MUL R0, R10, R12               ; pA = &A[row][0]
        CONST R10, #2
        MUL R2, %threadIdx, R10        ; &Bs[t/2][2*(t%2)] = 2t
        DIV R9, %threadIdx, R10        ; sub_row = t / 2
        MUL R1, R9, R12
        MUL R9, R9, R10
        SUB R9, %threadIdx, R9         ; t % 2
        MUL R9, R9, R10                ; sub_col = 2 * (t % 2)
        ADD R1, R1, R9
        MUL R9, R11, R8
        ADD R1, R1, R9
        MUL R9, R12, R12
        ADD R1, R1, R9                 ; pB = &B[sub_row][4 * tile_col + sub_col]
        CONST R11, #63                 ; 1 + 63 = 64 words: down 4 rows of B
        CONST R4, #0                   ; acc[0..3]
        CONST R5, #0
        CONST R6, #0
        CONST R7, #0
        CONST R12, #0                  ; k-step

    STEP:
        ; Each of 8 lanes copies 2 words of the 4x4 B tile into shared 2t..2t+1.
        LDR R8, R1
        STS R2, R8
        ADD R1, R1, R3
        ADD R9, R2, R3
        LDR R8, R1
        STS R9, R8
        ADD R1, R1, R11
{_K_STEP}
        ADD R12, R12, R3
        CONST R8, #4
        CMP R12, R8
        BRn STEP

        ; pA ends at 16 * row + 16, so &C[row][4 * tile_col] = pA + 4 * tile_col + 496
        DIV R9, %blockIdx, R8
        MUL R10, R9, R8
        SUB R10, %blockIdx, R10        ; tile_col
        MUL R10, R10, R8
        ADD R9, R0, R10
        CONST R10, #248
        ADD R9, R9, R10
        ADD R9, R9, R10
        STR R9, R4
        ADD R9, R9, R3
        STR R9, R5
        ADD R9, R9, R3
        STR R9, R6
        ADD R9, R9, R3
        STR R9, R7
        RET
    """)


@cocotb.test()
async def test_matmul16_tiled(dut):
    # Kernel B: kernel A' with the B operands read from shared memory. Each block computes
    # blockDim rows x 4 columns of C over a 4x4 B tile staged in shared words 0-15.
    program = _build_tiled_program(int(dut.THREADS_PER_BLOCK.value))
    # Same inputs as test_matmul16 and test_matmul16_coarse, so kernels A, A' and B compare directly.
    a = [256 + (r * N + k) % 45 for r in range(N) for k in range(N)]
    b = [(k * 3 + c) % 8 + 1 for k in range(N) for c in range(N)]
    threads = (N // T) ** 2 * T
    memory = await run_kernel(dut, program, a + b, threads=threads, rows=N, thread_id=1)
    expected = [
        sum(a[r * N + k] * b[k * N + c] for k in range(N)) for r in range(N) for c in range(N)
    ]
    assert memory[2 * N * N : 3 * N * N] == expected
