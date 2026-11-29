import cocotb

from kernels.asm import assemble

from .helpers.setup import run_kernel

# Unsigned (dividend, divisor) pairs.
CASES = [
    (65535, 1), (65535, 65535), (1, 65535), (0, 5),
    (100, 7), (65535, 2), (32768, 3), (12345, 123),
    (7, 7), (6, 7), (65534, 65535), (40000, 200),
    (256, 16), (1000, 1), (7, 0), (50000, 256),
]


@cocotb.test()
async def test_div(dut):
    program = assemble("""
        MUL R0, %blockIdx, %blockDim
        ADD R0, R0, %threadIdx
        CONST R1, #16
        CONST R2, #32
        LDR R3, R0
        ADD R4, R1, R0
        LDR R4, R4
        DIV R5, R3, R4
        ADD R6, R2, R0
        STR R6, R5
        RET
    """)
    dividends, divisors = zip(*CASES)
    memory = await run_kernel(
        dut, program, list(dividends) + list(divisors), threads=len(CASES), rows=48, thread_id=14
    )
    expected = [a // b if b else 0xFFFF for a, b in CASES]
    assert memory[32:48] == expected
