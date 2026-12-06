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


@cocotb.test()
async def test_matmul16_tiled_db(dut):
    # Kernel C: kernel B with software double buffering over shared 0-15 and 16-31 (k-loop unrolled by 2).
    # Tile 0 is copied with B's block. Each later tile prefetches 1 word per k-substep into R11 via
    # non-blocking LDR across the remaining 3 multiply-adds before STS commits it. BRz guards skip tile 4.
    half0 = "".join(_k_step(k, 0, k == 3) for k in range(4))
    half1 = "".join(_k_step(k, 16, k == 3, skip_prefix="S1", skip_done=(k == 3)) for k in range(4))
    program = assemble(f"""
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
    # Same inputs as test_matmul16 and test_matmul16_coarse, so kernels A, A', B and C compare directly.
    a = [256 + (r * N + k) % 45 for r in range(N) for k in range(N)]
    b = [(k * 3 + c) % 8 + 1 for k in range(N) for c in range(N)]
    threads = (N // T) ** 2 * T
    memory = await run_kernel(dut, program, a + b, threads=threads, rows=N, thread_id=1)
    expected = [
        sum(a[r * N + k] * b[k * N + c] for k in range(N)) for r in range(N) for c in range(N)
    ]
    assert memory[2 * N * N : 3 * N * N] == expected
