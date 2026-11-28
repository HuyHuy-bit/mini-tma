import cocotb

from .helpers.setup import run_kernel

N = 16


@cocotb.test()
async def test_matmul16(dut):
    program = [
        0b0101000011011110,  # MUL R0, %blockIdx, %blockDim
        0b0011000000001111,  # ADD R0, R0, %threadIdx
        0b1001000100000001,  # CONST R1,  #1
        0b1001001000010000,  # CONST R2,  #16
        0b1001001100000000,  # CONST R3,  #0
        0b0101010000100010,  # MUL R4, R2, R2
        0b0011010101000100,  # ADD R5, R4, R4
        0b0110011000000010,  # DIV R6, R0, R2
        0b0101011101100010,  # MUL R7, R6, R2
        0b0100011100000111,  # SUB R7, R0, R7
        0b1001100000000000,  # CONST R8,  #0
        0b1001100100000000,  # CONST R9,  #0
        # LOOP:
        0b0101101001100010,  #   MUL R10, R6, R2
        0b0011101010101001,  #   ADD R10, R10, R9
        0b0011101010100011,  #   ADD R10, R10, R3
        0b0111101010100000,  #   LDR R10, R10
        0b0101101110010010,  #   MUL R11, R9, R2
        0b0011101110110111,  #   ADD R11, R11, R7
        0b0011101110110100,  #   ADD R11, R11, R4
        0b0111101110110000,  #   LDR R11, R11
        0b0101110010101011,  #   MUL R12, R10, R11
        0b0011100010001100,  #   ADD R8, R8, R12
        0b0011100110010001,  #   ADD R9, R9, R1
        0b0010000010010010,  #   CMP R9, R2
        0b0001100000001100,  #   BRn LOOP
        0b0011100101010000,  # ADD R9, R5, R0
        0b1000000010011000,  # STR R9, R8
        0b1111000000000000,  # RET
    ]
    # Every A value exercises bits above the low byte.
    a = [256 + (r * N + k) % 45 for r in range(N) for k in range(N)]
    b = [(k * 3 + c) % 8 + 1 for k in range(N) for c in range(N)]
    memory = await run_kernel(dut, program, a + b, threads=N * N, rows=N, thread_id=1)
    expected = [
        sum(a[r * N + k] * b[k * N + c] for k in range(N)) for r in range(N) for c in range(N)
    ]
    assert max(expected) < 2**16
    assert memory[2 * N * N : 3 * N * N] == expected
