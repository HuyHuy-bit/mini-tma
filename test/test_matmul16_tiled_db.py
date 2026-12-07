import cocotb

from kernels.asm import assemble

from .helpers.setup import run_kernel

N, T = 16, 4


def _k_step(k, buffer_base, is_last_k, skip_prefix=None, skip_done=False):
    # Compute one k-substep (4 columns) from buffer_base while prefetching 1 word of the next B tile.
    # LDR R8, R0 overlaps ADD R0, CONST, LDS before MUL consumes R8; LDR R11, R1 overlaps the other 3 columns.
    b = buffer_base + 4 * k
    ld_guard = f"        BRz {skip_prefix}_LD{k}\n" if skip_prefix else ""
    ld_label = f"    {skip_prefix}_LD{k}:\n" if skip_prefix else ""
    st_guard = f"        BRz {'DONE' if skip_done else f'{skip_prefix}_ST{k}'}\n" if skip_prefix else ""
    st_label = "" if (not skip_prefix or skip_done) else f"    {skip_prefix}_ST{k}:\n"
    pb_step = "ADD R1, R1, R12" if is_last_k else "ADD R1, R1, R3"
    if not is_last_k:
        p2_step = "        ADD R2, R2, R3"
    elif buffer_base == 0:
        p2_step = "        CONST R9, #19\n        SUB R2, R2, R9                 ; 16 + 4r + 3 - 19 = 4r: buffer 0"
    else:
        p2_step = "        CONST R9, #13\n        ADD R2, R2, R9                 ; 4r + 3 + 13 = 16 + 4r: buffer 1"

    return f"""
        LDR R8, R0
        ADD R0, R0, R3
        CONST R9, #{b}
        LDS R10, R9
        MUL R10, R8, R10
{ld_guard}        LDR R11, R1
        {pb_step}
{ld_label}        ADD R4, R4, R10
        CONST R9, #{b + 1}
        LDS R10, R9
        MUL R10, R8, R10
        ADD R5, R5, R10
        CONST R9, #{b + 2}
        LDS R10, R9
        MUL R10, R8, R10
        ADD R6, R6, R10
        CONST R9, #{b + 3}
        LDS R10, R9
        MUL R10, R8, R10
        ADD R7, R7, R10
{st_guard}        STS R2, R11
{p2_step}
{st_label}"""


def _k_step_b2(k):
    pb_step = "        ADD R1, R1, R3" if k in (0, 2) else "        CONST R10, #29\n        ADD R1, R1, R10"
    if k in (0, 2):
        r2_step = "        ADD R2, R2, R3\n"
    elif k == 1:
        r2_step = "        CONST R10, #5\n        ADD R2, R2, R10\n"
    else:
        r2_step = ""
    return f"""
        LDR R8, R0
        ADD R0, R0, R3
        LDS R10, R9
        MUL R10, R8, R10
        BRz SK_A{k}
        LDR R11, R1
        ADD R1, R1, R3
    SK_A{k}:
        ADD R4, R4, R10
        ADD R9, R9, R3
        LDS R10, R9
        MUL R10, R8, R10
        ADD R5, R5, R10
        BRz SK_B{k}
        STS R2, R11
        ADD R2, R2, R3
        LDR R11, R1
{pb_step}
    SK_B{k}:
        ADD R9, R9, R3
        LDS R10, R9
        MUL R10, R8, R10
        ADD R6, R6, R10
        ADD R9, R9, R3
        LDS R10, R9
        MUL R10, R8, R10
        ADD R7, R7, R10
        BRz SK_C{k}
        STS R2, R11
{r2_step}    SK_C{k}:
        ADD R9, R9, R3
"""


def _k_step_b8(k, buffer_base, skip_prefix=None):
    b = buffer_base + 4 * k
    ld_guard = f"        BRz {skip_prefix}_LD{k}\n" if skip_prefix else ""
    ld_label = f"    {skip_prefix}_LD{k}:\n" if skip_prefix else ""
    st_guard = f"        BRz {skip_prefix}_ST{k}\n" if skip_prefix else ""
    st_label = f"    {skip_prefix}_ST{k}:\n" if skip_prefix else ""

    if k == 0:
        prefetch = f"{ld_guard}        LDR R11, R1\n        ADD R1, R1, R3\n{ld_label}"
        commit = f"{st_guard}        STS R2, R11\n        ADD R2, R2, R3\n{st_label}"
    elif k == 2:
        toggle = (
            "        CONST R9, #17\n        SUB R2, R2, R9"
            if buffer_base == 0
            else "        CONST R9, #15\n        ADD R2, R2, R9"
        )
        prefetch = f"{ld_guard}        LDR R11, R1\n        ADD R1, R1, R12\n{ld_label}"
        commit = f"{st_guard}        STS R2, R11\n{toggle}\n{st_label}"
    else:
        prefetch = ""
        commit = ""

    return f"""
        LDR R8, R0
        ADD R0, R0, R3
        CONST R9, #{b}
        LDS R10, R9
        MUL R10, R8, R10
{prefetch}        ADD R4, R4, R10
        CONST R9, #{b + 1}
        LDS R10, R9
        MUL R10, R8, R10
        ADD R5, R5, R10
        CONST R9, #{b + 2}
        LDS R10, R9
        MUL R10, R8, R10
        ADD R6, R6, R10
        CONST R9, #{b + 3}
        LDS R10, R9
        MUL R10, R8, R10
        ADD R7, R7, R10
{commit}"""


def _build_tiled_db_program(block_size: int):
    assert block_size in (2, 4, 8)
    if block_size == 4:
        half0 = "".join(_k_step(k, 0, k == 3) for k in range(4))
        half1 = "".join(_k_step(k, 16, k == 3, skip_prefix="S1", skip_done=(k == 3)) for k in range(4))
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
        CONST R11, #61                 ; tile 0's copy stride; R11 stages prefetches in the loop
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
        ADD R2, R2, R12                ; 16 + 4r: buffer 1
        CONST R12, #61                 ; loop row-stride advance for pB
        CMP R12, R3                    ; Z=0 for iter 0

    LOOP:
{half0}
{half1}
        CMP R3, R3                     ; Z=1 for iter 1 so BRz guards skip tile 4
        BR LOOP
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
    if block_size == 2:
        loop_body = "".join(_k_step_b2(k) for k in range(4))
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
        CONST R11, #29                 ; tile 0 stride; R11 stages prefetches in LOOP
        CONST R4, #0                   ; acc[0..3]
        CONST R5, #0
        CONST R6, #0
        CONST R7, #0

        ; Tile 0 -> buffer 0 (rows t and t+2)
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
        ADD R2, R2, R12                ; 16 + 4t: buffer 1 write base
        CONST R9, #0                   ; buffer 0 read cursor
        CONST R12, #0                  ; tile index 0..3
        CONST R10, #3
        CMP R12, R10                   ; Z=0 for tiles 0..2, Z=1 for tile 3

    LOOP:
{loop_body}
        BRz DONE
        CONST R10, #16
        CMP R9, R10
        BRz WAS_BUF0
        CONST R10, #32
        SUB R9, R9, R10
        CONST R10, #5
        ADD R2, R2, R10
        BR NEXT_TILE
    WAS_BUF0:
        CONST R10, #27
        SUB R2, R2, R10
    NEXT_TILE:
        ADD R12, R12, R3
        CONST R10, #3
        CMP R12, R10
        BR LOOP
    DONE:

        ; pB ends at 512 + 16t + 4 * tile_col, so &C[row][4 * tile_col] = pB + 32 * tile_row
        CONST R8, #4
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
    half0 = "".join(_k_step_b8(k, 0) for k in range(4))
    half1 = "".join(_k_step_b8(k, 16, skip_prefix="S1") for k in range(4))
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
        CONST R11, #63                 ; tile 0 stride; R11 stages prefetches in LOOP
        CONST R4, #0                   ; acc[0..3]
        CONST R5, #0
        CONST R6, #0
        CONST R7, #0

        ; Tile 0 -> buffer 0 (2 words per lane at shared 2t..2t+1)
        LDR R8, R1
        STS R2, R8
        ADD R1, R1, R3
        ADD R9, R2, R3
        LDR R8, R1
        STS R9, R8
        ADD R1, R1, R11
        ADD R2, R2, R12                ; 16 + 2t: buffer 1
        CONST R12, #63                 ; loop row-stride advance for pB
        CMP R12, R3                    ; Z=0 for iter 0

    LOOP:
{half0}
{half1}
        BRz DONE
        CMP R3, R3                     ; Z=1 for iter 1 so BRz guards skip tile 4
        BR LOOP
    DONE:

        ; pA ends at 16 * row + 16, so &C[row][4 * tile_col] = pA + 4 * tile_col + 496
        CONST R8, #4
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
async def test_matmul16_tiled_db(dut):
    # Kernel C: kernel B with software double buffering over shared 0-15 and 16-31.
    program = _build_tiled_db_program(int(dut.THREADS_PER_BLOCK.value))
    # Same inputs as test_matmul16 and test_matmul16_coarse, so kernels A, A', B and C compare directly.
    a = [256 + (r * N + k) % 45 for r in range(N) for k in range(N)]
    b = [(k * 3 + c) % 8 + 1 for k in range(N) for c in range(N)]
    threads = (N // T) ** 2 * T
    memory = await run_kernel(dut, program, a + b, threads=threads, rows=N, thread_id=1)
    expected = [
        sum(a[r * N + k] * b[k * N + c] for k in range(N)) for r in range(N) for c in range(N)
    ]
    assert memory[2 * N * N : 3 * N * N] == expected
