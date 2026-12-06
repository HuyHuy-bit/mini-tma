import cocotb

from kernels.asm import assemble

from .helpers.setup import run_kernel

N, T = 16, 4


@cocotb.test()
async def test_matmul16_tiled_db(dut):
    # Kernel C: kernel B with software double buffering, the k-loop unrolled by 2 as in kernel E.
    # Tile 0 is copied with B's block. Each later tile goes through R11 and R12 two words at a
    # time: loaded before two k-steps on the other buffer, stored to shared after them. LDR blocks
    # the core, so the early loads hide no latency here. BRz guards skip the nonexistent tile 4.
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
        CONST R11, #61                 ; tile 0's copy only; R11 and R12 stage words in the loop
        CONST R4, #0                   ; acc[0..3]
        CONST R5, #0
        CONST R6, #0
        CONST R7, #0

        ; Tile 0 -> buffer 0 with B's copy: Bs[r][j] = B[r][4 * tile_col + j], stored at 4r + j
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
        ADD R2, R2, R12                ; 16 + 4r; from here R2 walks the copy destination

    LOOP:
        CMP R12, R3                    ; R12 is 16 on entry, 1 on the back edge: Z = last iteration

        ; Buffer 0 holds tile 2i; tile 2i+1 goes to buffer 1, words 0-1 staged across k = 0-1
        LDR R11, R1
        ADD R1, R1, R3
        LDR R12, R1
        ADD R1, R1, R3

        ; Four unrolled k from buffer 0: acc[c] += A[row][k0 + k] * Bs[k][c], at shared 4k + c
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

        STS R2, R11
        ADD R2, R2, R3
        STS R2, R12
        ADD R2, R2, R3
        LDR R11, R1                    ; words 2-3 staged across k = 2-3
        ADD R1, R1, R3
        LDR R12, R1
        CONST R9, #61
        ADD R1, R1, R9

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

        STS R2, R11
        ADD R2, R2, R3
        STS R2, R12
        CONST R9, #19
        SUB R2, R2, R9                 ; 16 + 4r + 3 - 19 = 4r: buffer 0

        ; Same from buffer 1, staging tile 2i+2 into buffer 0
        BRz SKIP1                      ; last iteration: there is no tile 4
        LDR R11, R1
        ADD R1, R1, R3
        LDR R12, R1
        ADD R1, R1, R3
    SKIP1:

        LDR R8, R0
        ADD R0, R0, R3
        CONST R9, #16
        LDS R10, R9
        MUL R10, R8, R10
        ADD R4, R4, R10
        CONST R9, #17
        LDS R10, R9
        MUL R10, R8, R10
        ADD R5, R5, R10
        CONST R9, #18
        LDS R10, R9
        MUL R10, R8, R10
        ADD R6, R6, R10
        CONST R9, #19
        LDS R10, R9
        MUL R10, R8, R10
        ADD R7, R7, R10

        LDR R8, R0
        ADD R0, R0, R3
        CONST R9, #20
        LDS R10, R9
        MUL R10, R8, R10
        ADD R4, R4, R10
        CONST R9, #21
        LDS R10, R9
        MUL R10, R8, R10
        ADD R5, R5, R10
        CONST R9, #22
        LDS R10, R9
        MUL R10, R8, R10
        ADD R6, R6, R10
        CONST R9, #23
        LDS R10, R9
        MUL R10, R8, R10
        ADD R7, R7, R10

        BRz SKIP2
        STS R2, R11
        ADD R2, R2, R3
        STS R2, R12
        ADD R2, R2, R3
        LDR R11, R1
        ADD R1, R1, R3
        LDR R12, R1
        CONST R9, #61
        ADD R1, R1, R9
    SKIP2:

        LDR R8, R0
        ADD R0, R0, R3
        CONST R9, #24
        LDS R10, R9
        MUL R10, R8, R10
        ADD R4, R4, R10
        CONST R9, #25
        LDS R10, R9
        MUL R10, R8, R10
        ADD R5, R5, R10
        CONST R9, #26
        LDS R10, R9
        MUL R10, R8, R10
        ADD R6, R6, R10
        CONST R9, #27
        LDS R10, R9
        MUL R10, R8, R10
        ADD R7, R7, R10

        LDR R8, R0
        ADD R0, R0, R3
        CONST R9, #28
        LDS R10, R9
        MUL R10, R8, R10
        ADD R4, R4, R10
        CONST R9, #29
        LDS R10, R9
        MUL R10, R8, R10
        ADD R5, R5, R10
        CONST R9, #30
        LDS R10, R9
        MUL R10, R8, R10
        ADD R6, R6, R10
        CONST R9, #31
        LDS R10, R9
        MUL R10, R8, R10
        ADD R7, R7, R10

        BRz DONE
        STS R2, R11
        ADD R2, R2, R3
        STS R2, R12
        CONST R9, #13
        ADD R2, R2, R9                 ; 4r + 3 + 13 = 16 + 4r: buffer 1
        CONST R12, #1
        BRn LOOP                       ; flags from the CMP at LOOP
    DONE:

        ; pB ends at 512 + 16r + 4 * tile_col, so &C[row][4 * tile_col] = pB + 64 * tile_row
        CONST R8, #4
        DIV R9, %blockIdx, R8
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
    # Same inputs as test_matmul16 and test_matmul16_coarse, so kernels A, A', B and C compare directly.
    a = [256 + (r * N + k) % 45 for r in range(N) for k in range(N)]
    b = [(k * 3 + c) % 8 + 1 for k in range(N) for c in range(N)]
    threads = (N // T) ** 2 * T
    memory = await run_kernel(dut, program, a + b, threads=threads, rows=N, thread_id=1)
    expected = [
        sum(a[r * N + k] * b[k * N + c] for k in range(N)) for r in range(N) for c in range(N)
    ]
    assert memory[2 * N * N : 3 * N * N] == expected
