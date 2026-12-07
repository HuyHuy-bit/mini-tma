import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from kernels.asm import assemble

from .helpers.setup import run_kernel

N, T = 16, 4


async def check_tma_handoffs(dut, handoffs):
    # Every park on an engine stall must hand the core to the other warp on the next cycle.
    cores = [dut.cores[c].core_instance for c in range(int(dut.NUM_CORES.value))]
    parked_from = {}
    while True:
        await RisingEdge(dut.clk)
        await ReadOnly()
        for c, core in enumerate(cores):
            if c in parked_from:
                assert int(core.active_warp.value) != parked_from.pop(c), f"core {c}: engine stall did not hand off"
            if core.park_active.value.is_resolvable and core.park_active.value == 1 and core.tma_stall.value == 1:
                parked_from[c] = int(core.active_warp.value)
                handoffs.append(c)


@cocotb.test()
async def test_matmul16_tma_db(dut):
    # Kernel E: kernel D with double buffering. The k-loop is unrolled by 2: buffer 0 is shared 0-15, buffer 1 is 16-31.
    # The next tile's copy runs while the core computes from the other buffer; TMA.WAIT #1 waits for tile 2i
    # while tile 2i+1 stays queued, and TMA.WAIT #0 waits for tile 2i+1. Only tile 0's copy has no compute to overlap.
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
        CONST R2, #16                  ; lane 0's shared destination of buffer 1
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
        CONST R12, #0                  ; iteration
        TMA.CFG #0, #4
        TMA.CFG #1, #4
        TMA.CFG #2, #16
        TMA.LD R1, %threadIdx          ; tile 0 -> buffer 0 (lane 0's %threadIdx = 0)
        ADD R1, R1, R11                ; down 4 rows of B

    LOOP:
        TMA.LD R1, R2                  ; tile 2i+1 -> buffer 1
        ADD R1, R1, R11
        TMA.WAIT #1                    ; tile 2i landed, tile 2i+1 still in flight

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

        TMA.WAIT #0                    ; tile 2i+1 landed
        ADD R12, R12, R3
        CONST R8, #2
        CMP R12, R8
        BRz SKIP                       ; last iteration: there is no tile 4
        TMA.LD R1, %threadIdx          ; tile 2i+2 -> buffer 0
        ADD R1, R1, R11
    SKIP:

        ; Same from buffer 1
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

        BRn LOOP                       ; flags from the CMP above

        ; pB ends at 512 + 16r + 4 * tile_col, so &C[row][4 * tile_col] = pB + (16 * blockDim) * tile_row
        CONST R8, #4
        DIV R9, %blockIdx, R8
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
    # Same inputs as test_matmul16 and test_matmul16_coarse, so kernels A, A', B, D and E compare directly.
    a = [256 + (r * N + k) % 45 for r in range(N) for k in range(N)]
    b = [(k * 3 + c) % 8 + 1 for k in range(N) for c in range(N)]
    threads = (N // T) ** 2 * T
    handoffs, monitor = [], None
    if int(dut.WARPS_PER_CORE.value) == 2:
        monitor = cocotb.start_soon(check_tma_handoffs(dut, handoffs))
    memory = await run_kernel(dut, program, a + b, threads=threads, rows=N, thread_id=1)
    if monitor is not None:
        if monitor.done():
            monitor.result()  # re-raise the handoff assertion
        assert handoffs, "no warp ever parked on an engine stall"
    expected = [
        sum(a[r * N + k] * b[k * N + c] for k in range(N)) for r in range(N) for c in range(N)
    ]
    assert memory[2 * N * N : 3 * N * N] == expected
