"""Multi-workload 5-kernel (A', B, C, D, E) benchmark suite for tiny-gpu + mini-TMA.

Every kernel uses THREADS_PER_BLOCK=4, fits in 256 instruction words (PROGRAM_MEM_ADDR_BITS=8),
and stays within 32 shared words per warp (SHARED_MEM_ADDR_BITS=6 at WARPS_PER_CORE=1 or 2).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kernels.asm import assemble  # noqa: E402


# ---------------------------------------------------------------------------
# 1. matmul32: 32 x 32 integer matrix multiply (64 blocks x 4 lanes = 256 threads)
# Memory: A[32][32] at 0..1023, B[32][32] at 1024..2047, C[32][32] at 2048..3071
# ---------------------------------------------------------------------------

def matmul32_data() -> Tuple[List[int], List[int]]:
    n = 32
    a = [((r * 7 + k * 3) % 13) + 1 for r in range(n) for k in range(n)]
    b = [((k * 5 + c * 2) % 9) + 1 for k in range(n) for c in range(n)]
    expected = [
        sum(a[r * n + k] * b[k * n + c] for k in range(n)) & 0xFFFF
        for r in range(n)
        for c in range(n)
    ]
    return a + b, expected


def _matmul32_k_step_shared(buffer_base: int) -> str:
    lines = []
    for k in range(4):
        b = buffer_base + 4 * k
        lines.append(
            f"""
        LDR R8, R0
        ADD R0, R0, R3
        CONST R9, #{b}
        LDS R10, R9
        MUL R10, R8, R10
        ADD R4, R4, R10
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
        ADD R7, R7, R10"""
        )
    return "".join(lines)


def _matmul32_db_step(k: int, buffer_base: int, skip_prefix: str | None = None, skip_done: bool = False) -> str:
    b = buffer_base + 4 * k
    ld_guard = f"        BRz {skip_prefix}_LD{k}\n" if skip_prefix else ""
    ld_label = f"    {skip_prefix}_LD{k}:\n" if skip_prefix else ""
    st_guard = (
        f"        BRz {'DONE' if skip_done else f'{skip_prefix}_ST{k}'}\n" if skip_prefix else ""
    )
    st_label = "" if (not skip_prefix or skip_done) else f"    {skip_prefix}_ST{k}:\n"
    is_last = k == 3
    pb_step = (
        "        CONST R9, #125\n        ADD R1, R1, R9"
        if is_last
        else "        ADD R1, R1, R3"
    )
    if not is_last:
        p2_step = "        ADD R2, R2, R3"
    elif buffer_base == 0:
        p2_step = "        CONST R9, #19\n        SUB R2, R2, R9"
    else:
        p2_step = "        CONST R9, #13\n        ADD R2, R2, R9"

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


def matmul32_kernels() -> Dict[str, List[int]]:
    epilogue_from_pb = """
        ; pB ends at 2048 + 32*r + 4*tile_col, so &C[row][4*tile_col] = pB + 128*tile_row
        CONST R8, #8
        DIV R9, %blockIdx, R8
        CONST R10, #128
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
    """

    k_a_prime_step = "".join(
        """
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
        ADD R1, R1, R2"""
        for _ in range(4)
    )
    a_prime = assemble(f"""
        CONST R3, #1
        CONST R2, #29
        CONST R8, #8
        CONST R12, #32
        DIV R9, %blockIdx, R8          ; tile_row
        MUL R10, R9, R8
        SUB R11, %blockIdx, R10        ; tile_col
        CONST R8, #4
        MUL R10, R9, R8
        ADD R10, R10, %threadIdx       ; row = 4*tile_row + r
        MUL R0, R10, R12               ; pA = &A[row][0]
        MUL R1, R11, R8
        MUL R9, R12, R12               ; 1024
        ADD R1, R1, R9                 ; pB = &B[0][4*tile_col]
        CONST R4, #0
        CONST R5, #0
        CONST R6, #0
        CONST R7, #0
        CONST R12, #0
    STEP:{k_a_prime_step}
        ADD R12, R12, R3
        CONST R8, #8
        CMP R12, R8
        BRn STEP
        ; pA ends at 32*row + 32; &C[row][4*tile_col] = pA + 4*tile_col + 2016 (32 * 63)
        CONST R8, #4
        MUL R9, R11, R8
        ADD R9, R0, R9
        CONST R10, #32
        CONST R12, #63
        MUL R10, R10, R12              ; 2016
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

    b_prog = assemble(f"""
        CONST R3, #1
        CONST R8, #8
        CONST R12, #32
        DIV R9, %blockIdx, R8          ; tile_row
        MUL R10, R9, R8
        SUB R11, %blockIdx, R10        ; tile_col
        CONST R8, #4
        MUL R10, R9, R8
        ADD R10, R10, %threadIdx       ; row
        MUL R0, R10, R12               ; pA = 32*row
        MUL R2, %threadIdx, R8         ; 4r
        MUL R1, %threadIdx, R12
        MUL R9, R11, R8
        ADD R1, R1, R9
        MUL R9, R12, R12               ; 1024
        ADD R1, R1, R9                 ; pB = 1024 + 32*r + 4*tile_col
        CONST R11, #125                ; 3 + 125 = 128 words (4 rows of B)
        CONST R4, #0
        CONST R5, #0
        CONST R6, #0
        CONST R7, #0
        CONST R12, #0
    STEP:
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
        ADD R1, R1, R11{_matmul32_k_step_shared(0)}
        ADD R12, R12, R3
        CONST R8, #8
        CMP R12, R8
        BRn STEP{epilogue_from_pb}
    """)

    half0 = "".join(_matmul32_db_step(k, 0) for k in range(4))
    half1 = "".join(_matmul32_db_step(k, 16, skip_prefix="H1", skip_done=(k == 3)) for k in range(4))
    c_prog = assemble(f"""
        CONST R3, #1
        CONST R8, #8
        CONST R12, #32
        DIV R9, %blockIdx, R8          ; tile_row
        MUL R10, R9, R8
        SUB R11, %blockIdx, R10        ; tile_col
        CONST R8, #4
        MUL R10, R9, R8
        ADD R10, R10, %threadIdx       ; row
        MUL R0, R10, R12               ; pA
        MUL R2, %threadIdx, R8         ; 4r
        MUL R1, %threadIdx, R12
        MUL R9, R11, R8
        ADD R1, R1, R9
        MUL R9, R12, R12               ; 1024
        ADD R1, R1, R9                 ; pB
        CONST R11, #125
        CONST R12, #16
        CONST R4, #0
        CONST R5, #0
        CONST R6, #0
        CONST R7, #0

        ; Tile 0 -> buffer 0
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
        ADD R2, R2, R12                ; 16 + 4r: buffer 1
        CONST R12, #0                  ; iter = 0..3

    LOOP:{half0}
        CONST R9, #3
        CMP R12, R9                    ; Z=1 only on final iter=3 -> skip tile 8 prefetch{half1}
        ADD R12, R12, R3
        BR LOOP
    DONE:{epilogue_from_pb}
    """)

    d_prog = assemble(f"""
        CONST R3, #1
        CONST R8, #8
        CONST R12, #32
        DIV R9, %blockIdx, R8
        MUL R10, R9, R8
        SUB R11, %blockIdx, R10
        CONST R8, #4
        MUL R10, R9, R8
        ADD R10, R10, %threadIdx
        MUL R0, R10, R12
        MUL R2, %threadIdx, R8
        MUL R1, %threadIdx, R12
        MUL R9, R11, R8
        ADD R1, R1, R9
        MUL R9, R12, R12
        ADD R1, R1, R9
        CONST R11, #128
        CONST R4, #0
        CONST R5, #0
        CONST R6, #0
        CONST R7, #0
        CONST R12, #0
        TMA.CFG #0, #4
        TMA.CFG #1, #4
        TMA.CFG #2, #32
    STEP:
        TMA.LD R1, R2
        TMA.WAIT #0
        ADD R1, R1, R11{_matmul32_k_step_shared(0)}
        ADD R12, R12, R3
        CONST R8, #8
        CMP R12, R8
        BRn STEP{epilogue_from_pb}
    """)

    e_prog = assemble(f"""
        CONST R3, #1
        CONST R8, #8
        CONST R12, #32
        DIV R9, %blockIdx, R8
        MUL R10, R9, R8
        SUB R11, %blockIdx, R10
        CONST R8, #4
        MUL R10, R9, R8
        ADD R10, R10, %threadIdx
        MUL R0, R10, R12
        CONST R2, #16
        MUL R1, %threadIdx, R12
        MUL R9, R11, R8
        ADD R1, R1, R9
        MUL R9, R12, R12
        ADD R1, R1, R9
        CONST R11, #128
        CONST R4, #0
        CONST R5, #0
        CONST R6, #0
        CONST R7, #0
        CONST R12, #0
        TMA.CFG #0, #4
        TMA.CFG #1, #4
        TMA.CFG #2, #32
        TMA.LD R1, %threadIdx
        ADD R1, R1, R11
    LOOP:
        TMA.LD R1, R2
        ADD R1, R1, R11
        TMA.WAIT #1{_matmul32_k_step_shared(0)}
        ADD R12, R12, R3
        CONST R8, #4
        CMP R12, R8
        BRz FINAL
        TMA.LD R1, %threadIdx
        ADD R1, R1, R11
        TMA.WAIT #1
        BR COMPUTE1
    FINAL:
        TMA.WAIT #0
    COMPUTE1:{_matmul32_k_step_shared(16)}
        CONST R8, #4
        CMP R12, R8
        BRn LOOP{epilogue_from_pb}
    """)
    return {"A_prime": a_prime, "B": b_prog, "C": c_prog, "D": d_prog, "E": e_prog}


# ---------------------------------------------------------------------------
# 2. conv2d: 8-channel 3x3 2D convolution over 18x18 padded input -> 16x16 output
# Memory: Input[8][18][18] at 0..2591, Weights[8][3][3] at 2592..2663, Output[16][16] at 2664..2919
# ---------------------------------------------------------------------------

def conv2d_data() -> Tuple[List[int], List[int]]:
    c_in, h_in, w_in, h_out, w_out = 8, 18, 18, 16, 16
    inp = [
        ((c * 11 + y * 5 + x * 3 + 1) % 13) + 1
        for c in range(c_in)
        for y in range(h_in)
        for x in range(w_in)
    ]
    wt = [((c * 7 + ky * 3 + kx + 2) % 5) + 1 for c in range(c_in) for ky in range(3) for kx in range(3)]
    expected = []
    for y in range(h_out):
        for x in range(w_out):
            acc = 0
            for c in range(c_in):
                for ky in range(3):
                    for kx in range(3):
                        acc += inp[(c * h_in + (y + ky)) * w_in + (x + kx)] * wt[(c * 3 + ky) * 3 + kx]
            expected.append(acc & 0xFFFF)
    return inp + wt, expected


def _conv2d_taps_shared(prefetch_c: bool = False, skip_prefix: str | None = None) -> str:
    # Assumes R9 initialized to buf_base + s0; advances R0 by +9, computes 9 MACs into R4.
    # If prefetch_c=True, interleaves 4 non-blocking LDR R11, R1 + STS R12, R11 (advancing R1 by +1, +1, +1, +321 and toggling R12 by +0..3).
    lines = []
    pf_pairs = {0: 1, 2: 3, 4: 5, 6: 7}
    for t in range(9):
        if prefetch_c and t in (0, 2, 4, 6):
            idx = t // 2
            ld_g = f"        BRz {skip_prefix}_LD{idx}\n" if skip_prefix else ""
            ld_l = f"    {skip_prefix}_LD{idx}:\n" if skip_prefix else ""
            p_adv = "ADD R1, R1, R6" if idx == 3 else "ADD R1, R1, R3"
            pf_ld = f"\n{ld_g}        LDR R11, R1\n        {p_adv}\n{ld_l}"
        else:
            pf_ld = ""

        if prefetch_c and t in (1, 3, 5, 7):
            idx = (t - 1) // 2
            st_g = f"        BRz {skip_prefix}_ST{idx}\n" if skip_prefix else ""
            st_l = f"    {skip_prefix}_ST{idx}:\n" if skip_prefix else ""
            if idx < 3:
                dst_step = "        ADD R12, R12, R3\n"
            elif skip_prefix is None:
                # End of half0: reset R12 from 16+4t+3 to 4t -> SUB 19
                dst_step = "        CONST R10, #19\n        SUB R12, R12, R10\n"
            else:
                # End of half1: reset R12 from 4t+3 to 16+4t -> ADD 13
                dst_step = "        CONST R10, #13\n        ADD R12, R12, R10\n"
            pf_st = f"\n{st_g}        STS R12, R11\n{dst_step}{st_l}"
        else:
            pf_st = ""

        if t in (2, 5):
            r9_step = "\n        ADD R9, R9, R3\n        ADD R9, R9, R3"
        elif t < 8:
            r9_step = "\n        ADD R9, R9, R3"
        else:
            r9_step = ""

        lines.append(
            f"""
        LDR R8, R0
        ADD R0, R0, R3
        LDS R10, R9{r9_step}
        MUL R10, R8, R10{pf_ld}
        ADD R4, R4, R10{pf_st}"""
        )
    return "".join(lines)


def conv2d_kernels() -> Dict[str, List[int]]:
    # Shared prologue calculations:
    # by = blockIdx / 8, bx = blockIdx % 8
    # ry = threadIdx / 2, rx = threadIdx % 2
    # s0 = 4*ry + rx = 2*ry + threadIdx
    # Weight base 2592 = 8 * 324 -> 162 * 16 = 2592
    # Output addr = 2664 + 16*(2*by + ry) + 2*bx + rx = 2664 + 32*by + 2*bx + 16*ry + rx
    # Note 2664 = 2592 + 72.
    epilogue = """
        ; Recompute &Output[2*by + ry][2*bx + rx] from %blockIdx and %threadIdx
        CONST R8, #8
        DIV R9, %blockIdx, R8          ; by
        MUL R10, R9, R8
        SUB R11, %blockIdx, R10        ; bx
        CONST R8, #2
        DIV R12, %threadIdx, R8        ; ry
        MUL R10, R12, R8
        SUB R10, %threadIdx, R10       ; rx
        CONST R8, #32
        MUL R9, R9, R8                 ; 32 * by
        CONST R8, #16
        MUL R12, R12, R8               ; 16 * ry
        ADD R9, R9, R12
        ADD R9, R9, R11
        ADD R9, R9, R11                ; + 2 * bx
        ADD R9, R9, R10                ; + rx
        CONST R8, #162
        CONST R10, #16
        MUL R8, R8, R10                ; 2592
        CONST R10, #72
        ADD R8, R8, R10                ; 2664
        ADD R9, R9, R8
        STR R9, R4
        RET
    """

    prologue_addrs = """
        CONST R3, #1
        CONST R8, #8
        DIV R9, %blockIdx, R8          ; by
        MUL R10, R9, R8
        SUB R11, %blockIdx, R10        ; bx
        CONST R8, #2
        DIV R12, %threadIdx, R8        ; ry
        ADD R5, R12, R12
        ADD R5, R5, %threadIdx         ; s0 = 4*ry + rx
        ; pW = 2592 = 162 * 16
        CONST R0, #162
        CONST R10, #16
        MUL R0, R0, R10
        ; pIn_base = 36*by + 2*bx
        CONST R8, #36
        MUL R1, R9, R8
        ADD R1, R1, R11
        ADD R1, R1, R11
    """

    # A': global halo reads, R1 = 36*by + 2*bx + 18*ry + rx; stride 16 on row change, 286 on channel change (324 - 38)
    a_taps = []
    for t in range(9):
        if t in (2, 5):
            step_in = "CONST R9, #16\n        ADD R1, R1, R9"
        elif t < 8:
            step_in = "ADD R1, R1, R3"
        else:
            step_in = "ADD R1, R1, R6"
        a_taps.append(f"""
        LDR R8, R0
        ADD R0, R0, R3
        LDR R10, R1
        {step_in}
        MUL R10, R8, R10
        ADD R4, R4, R10""")
    a_prime = assemble(f"""{prologue_addrs}
        CONST R8, #18
        MUL R12, R12, R8               ; 18*ry
        ADD R1, R1, R12
        CONST R8, #2
        DIV R12, %threadIdx, R8
        ADD R12, R12, R12
        SUB R12, %threadIdx, R12       ; rx
        ADD R1, R1, R12                ; &In[0][2*by+ry][2*bx+rx]
        CONST R6, #143
        ADD R6, R6, R6                 ; 286 = 324 - 38
        CONST R4, #0
        CONST R7, #0
    CH_LOOP:{''.join(a_taps)}
        ADD R7, R7, R3
        CONST R8, #8
        CMP R7, R8
        BRn CH_LOOP{epilogue}
    """)

    b_prog = assemble(f"""{prologue_addrs}
        CONST R8, #18
        MUL R10, %threadIdx, R8
        ADD R1, R1, R10                ; &In[0][2*by + t][2*bx]
        CONST R8, #4
        MUL R12, %threadIdx, R8        ; pShDst = 4*t
        CONST R6, #160
        ADD R6, R6, R6
        ADD R6, R6, R3                 ; 321 (3 + 321 = 324)
        CONST R4, #0
        CONST R7, #0
    CH_LOOP:
        LDR R8, R1
        STS R12, R8
        ADD R1, R1, R3
        ADD R9, R12, R3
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
        ADD R1, R1, R6
        ADD R9, R5, R5
        SUB R9, R9, R5                 ; R9 = s0{_conv2d_taps_shared(False)}
        ADD R7, R7, R3
        CONST R8, #8
        CMP R7, R8
        BRn CH_LOOP{epilogue}
    """)

    half0 = _conv2d_taps_shared(prefetch_c=True, skip_prefix=None)
    half1 = _conv2d_taps_shared(prefetch_c=True, skip_prefix="H1")
    c_prog = assemble(f"""{prologue_addrs}
        CONST R8, #18
        MUL R10, %threadIdx, R8
        ADD R1, R1, R10                ; &In[0][2*by + t][2*bx]
        CONST R2, #16
        CONST R8, #4
        MUL R12, %threadIdx, R8        ; 4*t
        CONST R6, #160
        ADD R6, R6, R6
        ADD R6, R6, R3                 ; 321
        CONST R4, #0

        ; Channel 0 tile -> buffer 0
        LDR R8, R1
        STS R12, R8
        ADD R1, R1, R3
        ADD R9, R12, R3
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
        ADD R1, R1, R6
        ADD R12, R12, R2               ; 16 + 4*t (buffer 1)
        CONST R7, #0                   ; iter = 0..3

    CH_LOOP:
        ADD R9, R5, R5
        SUB R9, R9, R5                 ; R9 = s0 (buffer 0){half0}
        CONST R8, #3
        CMP R7, R8                     ; Z=1 only on iter=3 -> skip prefetching c=8
        ADD R9, R5, R2                 ; s0 + 16 (buffer 1; ADD preserves Z!){half1}
        BRz DONE
        ADD R7, R7, R3
        BR CH_LOOP
    DONE:{epilogue}
    """)

    d_prog = assemble(f"""{prologue_addrs}
        CONST R6, #162
        ADD R6, R6, R6                 ; 324
        CONST R4, #0
        CONST R7, #0
        CONST R12, #0
        TMA.CFG #0, #4
        TMA.CFG #1, #4
        TMA.CFG #2, #18
    CH_LOOP:
        TMA.LD R1, R12
        TMA.WAIT #0
        ADD R1, R1, R6
        ADD R9, R5, R5
        SUB R9, R9, R5                 ; s0{_conv2d_taps_shared(False)}
        ADD R7, R7, R3
        CONST R8, #8
        CMP R7, R8
        BRn CH_LOOP{epilogue}
    """)

    e_prog = assemble(f"""{prologue_addrs}
        CONST R2, #16
        CONST R6, #162
        ADD R6, R6, R6                 ; 324
        CONST R4, #0
        CONST R7, #0
        CONST R12, #0
        TMA.CFG #0, #4
        TMA.CFG #1, #4
        TMA.CFG #2, #18
        TMA.LD R1, R12
        ADD R1, R1, R6
    CH_LOOP:
        TMA.LD R1, R2
        ADD R1, R1, R6
        TMA.WAIT #1
        ADD R9, R5, R5
        SUB R9, R9, R5                 ; s0{_conv2d_taps_shared(False)}
        ADD R7, R7, R3
        CONST R8, #4
        CMP R7, R8
        BRz FINAL
        TMA.LD R1, R12
        ADD R1, R1, R6
        TMA.WAIT #1
        BR COMPUTE1
    FINAL:
        TMA.WAIT #0
    COMPUTE1:
        ADD R9, R5, R2                 ; s0 + 16{_conv2d_taps_shared(False)}
        CONST R8, #4
        CMP R7, R8
        BRn CH_LOOP{epilogue}
    """)
    return {"A_prime": a_prime, "B": b_prog, "C": c_prog, "D": d_prog, "E": e_prog}


# ---------------------------------------------------------------------------
# 3. transpose32: 32 x 32 blocked matrix transpose (16 blocks x 4 lanes = 64 threads)
# Memory: In[32][32] at 0..1023, Out[32][32] at 1024..2047
# ---------------------------------------------------------------------------

def transpose32_data() -> Tuple[List[int], List[int]]:
    n = 32
    inp = [(r * 37 + c * 11 + 5) & 0xFFFF for r in range(n) for c in range(n)]
    expected = [inp[c * n + r] for r in range(n) for c in range(n)]
    return inp, expected


def transpose32_kernels() -> Dict[str, List[int]]:
    # Each block processes 4 horizontal 4x4 tiles:
    # strip_row = blockIdx / 2 (0..7), strip_half = blockIdx % 2 (0..1)
    # pIn_0 (for B/C) = 32*(4*strip_row + t) + 16*strip_half; tile step = +4
    # pIn_0 (for D/E) = 32*(4*strip_row) + 16*strip_half; tile step = +4
    # pOut_0 = 1024 + 32*(16*strip_half + t) + 4*strip_row; within tile +1,+1,+1, next tile +125 (total +128)
    prologue = """
        CONST R3, #1
        CONST R8, #2
        CONST R12, #32
        DIV R9, %blockIdx, R8          ; strip_row (0..7)
        MUL R10, R9, R8
        SUB R11, %blockIdx, R10        ; strip_half (0..1)
        CONST R8, #4
        MUL R10, R9, R8                ; 4*strip_row
        CONST R4, #16
        MUL R5, R11, R4                ; 16*strip_half
        ; pOut in R0 = 1024 + 32*(16*strip_half + t) + 4*strip_row
        ADD R6, R5, %threadIdx
        MUL R6, R6, R12
        ADD R6, R6, R10
        MUL R7, R12, R12               ; 1024
        ADD R0, R6, R7                 ; R0 = pOut
        CONST R6, #125                 ; 3 + 125 = 128 (+4 rows in Out)
        CONST R7, #0                   ; loop counter
    """

    a_prime = assemble(f"""{prologue}
        ; pIn = 32*(4*strip_row) + 16*strip_half + %threadIdx, advance +32,+32,+32, then -92 (+4 next tile)
        MUL R1, R10, R12
        ADD R1, R1, R5
        ADD R1, R1, %threadIdx         ; R1 = &In[4*strip_row][16*strip_half + t]
    STEP:
        LDR R8, R1
        ADD R1, R1, R12
        STR R0, R8
        ADD R0, R0, R3
        LDR R8, R1
        ADD R1, R1, R12
        STR R0, R8
        ADD R0, R0, R3
        LDR R8, R1
        ADD R1, R1, R12
        STR R0, R8
        ADD R0, R0, R3
        LDR R8, R1
        CONST R9, #92
        SUB R1, R1, R9                 ; 96 - 92 = +4 columns -> next tile
        STR R0, R8
        ADD R0, R0, R6
        ADD R7, R7, R3
        CONST R8, #4
        CMP R7, R8
        BRn STEP
        RET
    """)

    b_prog = assemble(f"""{prologue}
        ADD R1, R10, %threadIdx
        MUL R1, R1, R12
        ADD R1, R1, R5                 ; &In[4*strip_row + t][16*strip_half]
        CONST R8, #4
        MUL R2, %threadIdx, R8         ; 4*t
        CONST R5, #0                   ; iter
    STEP:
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
        ADD R1, R1, R3                 ; +4 -> next tile

        ; Read column t from shared[0, 4, 8, 12] + t
        ADD R9, %threadIdx, R7         ; R7 == 0? wait use R4=#4, keep R9 = %threadIdx
        MUL R9, R7, R3                 ; dummy? Better: ADD R9, %threadIdx, R9? Use CONST R11, #0 + %threadIdx
        CONST R11, #0
        ADD R9, R11, %threadIdx
        LDS R8, R9
        ADD R9, R9, R4                 ; R4? reset below -> CONST R11, #4!
    """)
    # Clean rewrite of B, C, D, E without scratch confusion:
    # Prologue registers kept live:
    # R0 = pOut, R3 = 1, R4 = 4 (shared col stride!), R6 = 125 (pOut tile step), R12 = 32
    pro_clean = """
        CONST R3, #1
        CONST R8, #2
        CONST R12, #32
        DIV R9, %blockIdx, R8          ; strip_row (0..7)
        MUL R10, R9, R8
        SUB R11, %blockIdx, R10        ; strip_half (0..1)
        CONST R4, #4
        MUL R10, R9, R4                ; 4*strip_row
        CONST R5, #16
        MUL R5, R11, R5                ; 16*strip_half
        ADD R6, R5, %threadIdx
        MUL R6, R6, R12
        ADD R6, R6, R10
        MUL R7, R12, R12               ; 1024
        ADD R0, R6, R7                 ; R0 = pOut
        CONST R6, #125                 ; 3 + 125 = 128
    """

    b_prog = assemble(f"""{pro_clean}
        ADD R1, R10, %threadIdx
        MUL R1, R1, R12
        ADD R1, R1, R5                 ; pIn
        MUL R2, %threadIdx, R4         ; 4*t
        CONST R7, #0                   ; tile idx
    STEP:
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
        ADD R1, R1, R3

        CONST R11, #0
        ADD R9, R11, %threadIdx
        LDS R8, R9
        ADD R9, R9, R4
        STR R0, R8
        ADD R0, R0, R3
        LDS R8, R9
        ADD R9, R9, R4
        STR R0, R8
        ADD R0, R0, R3
        LDS R8, R9
        ADD R9, R9, R4
        STR R0, R8
        ADD R0, R0, R3
        LDS R8, R9
        STR R0, R8
        ADD R0, R0, R6

        ADD R7, R7, R3
        CMP R7, R4
        BRn STEP
        RET
    """)

    # C: SW DB over buffer 0 (0..15) and buffer 1 (16..31), 2 iterations x 2 halves
    def _tr_c_half(buf_base: int, skip_pf: bool) -> str:
        # Prefetches 4 words via LDR R11, R1 while outputting 4 words from buf_base.
        # Interleaving: LDR before LDS/ADD so transfer runs during LDS+ADD, before STR/STS.
        g_ld = ["        BRz DONE\n" if (skip_pf and j == 3) else (f"        BRz H1_LD{j}\n" if skip_pf else "") for j in range(4)]
        l_ld = ["" if (skip_pf and j == 3) else (f"    H1_LD{j}:\n" if skip_pf else "") for j in range(4)]
        g_st = ["" if (skip_pf and j == 3) else (f"        BRz H1_ST{j}\n" if skip_pf else "") for j in range(4)]
        l_st = ["" if (skip_pf and j == 3) else (f"    H1_ST{j}:\n" if skip_pf else "") for j in range(4)]

        lines = [f"        CONST R9, #{buf_base}\n        ADD R9, R9, %threadIdx"]
        for j in range(4):
            r0_step = "ADD R0, R0, R6" if j == 3 else "ADD R0, R0, R3"
            if j < 3:
                r2_step = "ADD R2, R2, R3"
            elif buf_base == 0:
                r2_step = "CONST R10, #19\n        SUB R2, R2, R10"
            else:
                r2_step = "CONST R10, #13\n        ADD R2, R2, R10"
            r9_step = "" if j == 3 else "\n        ADD R9, R9, R4"
            if skip_pf and j == 3:
                # Final element of final half (iter==1): no prefetch, store last output and finish!
                lines.append(f"""
        LDS R8, R9
        BRz FINAL_STR
        LDR R11, R1
        ADD R1, R1, R3
        STR R0, R8
        {r0_step}
        STS R2, R11
        {r2_step}
        BR NEXT_ITER
    FINAL_STR:
        STR R0, R8
        BR DONE""")
            else:
                lines.append(f"""
{g_ld[j]}        LDR R11, R1
        ADD R1, R1, R3
{l_ld[j]}        LDS R8, R9{r9_step}
        STR R0, R8
        {r0_step}
{g_st[j]}        STS R2, R11
        {r2_step}
{l_st[j]}""")
        return "".join(lines)

    c_prog = assemble(f"""{pro_clean}
        ADD R1, R10, %threadIdx
        MUL R1, R1, R12
        ADD R1, R1, R5                 ; pIn
        MUL R2, %threadIdx, R4         ; 4*t
        CONST R5, #16
        CONST R7, #0                   ; iter = 0..1

        ; Tile 0 -> buffer 0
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
        ADD R1, R1, R3
        ADD R2, R2, R5                 ; 16 + 4*t

    LOOP:{_tr_c_half(0, False)}
        CMP R7, R3                     ; Z=1 only on iter=1 (skip tile 4)
{_tr_c_half(16, True)}
    NEXT_ITER:
        ADD R7, R7, R3
        BR LOOP
    DONE:
        RET
    """)

    d_prog = assemble(f"""{pro_clean}
        MUL R1, R10, R12
        ADD R1, R1, R5                 ; lane 0: &In[4*strip_row][16*strip_half]
        CONST R2, #0
        CONST R7, #0
        TMA.CFG #0, #4
        TMA.CFG #1, #4
        TMA.CFG #2, #32
    STEP:
        TMA.LD R1, R2
        TMA.WAIT #0
        ADD R1, R1, R4

        ADD R9, R2, %threadIdx
        LDS R8, R9
        ADD R9, R9, R4
        STR R0, R8
        ADD R0, R0, R3
        LDS R8, R9
        ADD R9, R9, R4
        STR R0, R8
        ADD R0, R0, R3
        LDS R8, R9
        ADD R9, R9, R4
        STR R0, R8
        ADD R0, R0, R3
        LDS R8, R9
        STR R0, R8
        ADD R0, R0, R6

        ADD R7, R7, R3
        CMP R7, R4
        BRn STEP
        RET
    """)

    def _tr_e_store(base: int) -> str:
        return f"""
        CONST R9, #{base}
        ADD R9, R9, %threadIdx
        LDS R8, R9
        ADD R9, R9, R4
        STR R0, R8
        ADD R0, R0, R3
        LDS R8, R9
        ADD R9, R9, R4
        STR R0, R8
        ADD R0, R0, R3
        LDS R8, R9
        ADD R9, R9, R4
        STR R0, R8
        ADD R0, R0, R3
        LDS R8, R9
        STR R0, R8
        ADD R0, R0, R6"""

    e_prog = assemble(f"""{pro_clean}
        MUL R1, R10, R12
        ADD R1, R1, R5
        CONST R2, #16
        CONST R7, #0
        TMA.CFG #0, #4
        TMA.CFG #1, #4
        TMA.CFG #2, #32
        TMA.LD R1, %threadIdx
        ADD R1, R1, R4
    LOOP:
        TMA.LD R1, R2
        ADD R1, R1, R4
        TMA.WAIT #1{_tr_e_store(0)}
        ADD R7, R7, R3
        CONST R8, #2
        CMP R7, R8
        BRz FINAL
        TMA.LD R1, %threadIdx
        ADD R1, R1, R4
        TMA.WAIT #1
        BR COMPUTE1
    FINAL:
        TMA.WAIT #0
    COMPUTE1:{_tr_e_store(16)}
        CONST R8, #2
        CMP R7, R8
        BRn LOOP
        RET
    """)
    return {"A_prime": a_prime, "B": b_prog, "C": c_prog, "D": d_prog, "E": e_prog}


WORKLOAD_SPECS = {
    "matmul32": {
        "threads": 256,
        "data_fn": matmul32_data,
        "kernels_fn": matmul32_kernels,
        "out_slice": slice(2048, 3072),
    },
    "conv2d": {
        "threads": 256,
        "data_fn": conv2d_data,
        "kernels_fn": conv2d_kernels,
        "out_slice": slice(2664, 2920),
    },
    "transpose32": {
        "threads": 64,
        "data_fn": transpose32_data,
        "kernels_fn": transpose32_kernels,
        "out_slice": slice(1024, 2048),
    },
}
