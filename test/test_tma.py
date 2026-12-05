import os

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from kernels.asm import assemble

from .helpers.memory import Memory
from .helpers.setup import run_kernel, setup

STS_REPEATS = 8

PROGRAM = """
        CONST R1, #32
        MUL R0, %blockIdx, R1          ; base = 32 * blockIdx
        CONST R4, #8
        ADD R5, R0, R4                 ; base + 8
        CONST R2, #0
        CONST R3, #16
        TMA.CFG #0, #2
        TMA.CFG #1, #8
        TMA.CFG #2, #16
        TMA.LD R0, R2                  ; copy 1: base+{0..7,16..23} -> shared 0-15
        TMA.LD R5, R3                  ; copy 2: base+{8..15,24..31} -> shared 16-31
        TMA.LD R0, R1                  ; copy 3 -> shared 32-47; queue full, stalls until copy 1 completes
        CONST R6, #48
        ADD R6, R6, %threadIdx
__STS__
        ADD R7, R0, %threadIdx
        LDR R7, R7                     ; global load while copies use the controller
        CONST R9, #64
        MUL R10, %blockIdx, R9
        ADD R10, R10, R9               ; out = 64 + 64 * blockIdx
        CONST R4, #4
        ADD R11, R2, %threadIdx        ; w = lane
        CONST R12, #32
        ADD R12, R12, %threadIdx       ; CMP flags any inequality, so stop at exactly 32 + lane
        TMA.WAIT #1                    ; copies 1-2 complete
    FIRST:
        LDS R8, R11
        ADD R6, R10, R11
        STR R6, R8
        ADD R11, R11, R4
        CMP R11, R12
        BRn FIRST
        TMA.WAIT #0
        CONST R12, #52
        ADD R12, R12, %threadIdx
    SECOND:
        LDS R8, R11
        ADD R6, R10, R11
        STR R6, R8
        ADD R11, R11, R4
        CMP R11, R12
        BRn SECOND
        ADD R6, R10, R12               ; out + 52 + lane
        STR R6, R7
        RET
""".replace(
    "__STS__",
    # Repeated idempotent stores to shared 48-51 make lane i's write port collide with engine port i.
    "        STS R6, %threadIdx             ; lane i's write port while engine port i may be writing\n" * STS_REPEATS,
)

# Each block stores its own waited copy, then exits with a second copy never waited. The golden model
# rejects that, so the check is by hand: a later block on the same core must not read the old copy's data.
RET_PROGRAM = """
        CONST R2, #16
        MUL R0, %blockIdx, R2          ; src = 16 * blockIdx
        CONST R3, #0
        TMA.CFG #0, #1
        TMA.CFG #1, #4
        TMA.CFG #2, #0
        TMA.LD R0, R3
        TMA.WAIT #0
        LDS R4, %threadIdx
        CONST R5, #128
        ADD R5, R5, R0
        ADD R5, R5, %threadIdx
        STR R5, R4                     ; out[128 + 16 * blockIdx + lane] = shared[lane]
        CONST R6, #64
        ADD R6, R6, R0
        CONST R7, #32
        CONST R8, #0
        CONST R9, #1
        CONST R10, #30
    SPIN:
        ADD R8, R8, R9
        CMP R8, R10
        BRn SPIN                       ; let memory go idle before the last copy
        TMA.LD R6, R7                  ; never waited
        RET
"""

LANES = 4
EXECUTE, WAIT = 0b101, 0b100


def signal(handle):
    try:
        return int(handle.value)
    except ValueError:
        return None


async def monitor(dut, cores, violations, stats):
    """Check the scheduler hookup (never EXECUTE while stalled) and the LSU-priority shared-write arbiter."""
    while True:
        await RisingEdge(dut.clk)
        await ReadOnly()
        for c in range(cores):
            core = dut.cores[c].core_instance
            state, stall, ld = (signal(core.core_state), signal(core.tma_stall), signal(core.decoded_tma_ld))
            if None in (state, stall, ld):
                continue
            if state == EXECUTE and stall:
                violations.append(f"core {c}: EXECUTE while tma_stall")
            if state == WAIT and stall and ld:
                stats[c]["ld_stall"] += 1
            lsu_valid = signal(core.lsu_shared_write_valid)
            tma_valid = signal(core.tma_shared_write_valid)
            address = signal(core.shared_write_address)
            data = signal(core.shared_write_data)
            lsu_ready = signal(core.lsu_shared_write_ready)
            tma_ready = signal(core.tma_shared_write_ready)
            if None in (lsu_valid, tma_valid, address, data, lsu_ready, tma_ready):
                continue
            for lane in range(LANES):
                if not (lsu_valid >> lane & 1 and tma_valid >> lane & 1):
                    continue
                stats[c]["contention"] += 1
                lsu_address = signal(core.lsu_shared_write_address[lane])
                lsu_data = signal(core.lsu_shared_write_data[lane])
                if address >> (6 * lane) & 0x3F != lsu_address or data >> (16 * lane) & 0xFFFF != lsu_data:
                    violations.append(f"core {c} lane {lane}: engine won the shared write port")
                if tma_ready >> lane & 1 or not lsu_ready >> lane & 1:
                    violations.append(f"core {c} lane {lane}: ready not given to the LSU only")


@cocotb.test()
async def test_tma(dut):
    data = [1000 + i for i in range(64)]
    cores = int(dut.NUM_CORES.value)
    violations = []
    stats = [{"ld_stall": 0, "contention": 0} for _ in range(cores)]
    cocotb.start_soon(monitor(dut, cores, violations, stats))
    memory = await run_kernel(dut, assemble(PROGRAM), data, threads=8, rows=192)
    dut._log.info(f"TMA monitor {stats}")
    assert not violations, violations[:5]
    for c, stat in enumerate(stats):
        assert stat["ld_stall"] >= 1, f"core {c}: TMA.LD never stalled on a full queue"
    # Contention was only observed at setup <= 64 cycles and memory latency <= 8; the monitor line above logs the counts elsewhere.
    if int(dut.TMA_SETUP_CYCLES.value) <= 64 and int(os.environ.get("MEM_LATENCY") or 0) <= 8:
        assert sum(stat["contention"] for stat in stats) >= 1, "LSU and engine never collided on a shared write port"
    for b in range(2):
        base, out = 32 * b, 64 + 64 * b
        tile = [base + r * 16 + c for r in range(2) for c in range(8)]
        expected = (
            [data[t] for t in tile]
            + [data[t + 8] for t in tile]
            + [data[t] for t in tile]
            + list(range(4))
            + [data[base + lane] for lane in range(4)]
        )
        assert memory[out : out + 56] == expected


@cocotb.test()
async def test_ret_waits_for_copies(dut):
    # Fixed long latency leaves the unwaited copy's reads outstanding at RET.
    program = Memory(dut, addr_bits=8, data_bits=16, channels=1, name="program")
    memory = Memory(
        dut,
        addr_bits=int(dut.DATA_MEM_ADDR_BITS.value),
        data_bits=int(dut.DATA_MEM_DATA_BITS.value),
        channels=int(dut.DATA_MEM_NUM_CHANNELS.value),
        name="data",
        latency=150,
    )
    data = [1000 + a for a in range(64)] + [5000 + a for a in range(64)]
    await setup(dut, program, assemble(RET_PROGRAM), memory, data, threads=16)
    for _ in range(100000):
        if dut.done.value == 1:
            break
        memory.run()
        program.run()
        await ReadOnly()
        await RisingEdge(dut.clk)
    else:
        assert False, "kernel never finished"
    for b in range(4):
        out = 128 + 16 * b
        assert memory.memory[out : out + 4] == [1000 + 16 * b + lane for lane in range(4)], f"block {b}"
