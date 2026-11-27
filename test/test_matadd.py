import cocotb

from .helpers.setup import run_kernel


@cocotb.test()
async def test_matadd(dut):
    program = [
        0b0101000011011110,  # MUL R0, %blockIdx, %blockDim
        0b0011000000001111,  # ADD R0, R0, %threadIdx
        0b1001000100000000,  # CONST R1,  #0
        0b1001001000001000,  # CONST R2,  #8
        0b1001001100010000,  # CONST R3,  #16
        0b0011010000010000,  # ADD R4, R1, R0
        0b0111010001000000,  # LDR R4, R4
        0b0011010100100000,  # ADD R5, R2, R0
        0b0111010101010000,  # LDR R5, R5
        0b0011011001000101,  # ADD R6, R4, R5
        0b0011011100110000,  # ADD R7, R3, R0
        0b1000000001110110,  # STR R7, R6
        0b1111000000000000,  # RET
    ]
    data = [
        0, 1, 2, 3, 4, 5, 6, 7,  # Matrix A (1 x 8)
        0, 1, 2, 3, 4, 5, 6, 7  # Matrix B (1 x 8)
    ]
    memory = await run_kernel(dut, program, data, threads=8, rows=24)
    expected = [a + b for a, b in zip(data[:8], data[8:])]
    assert memory[16:24] == expected
