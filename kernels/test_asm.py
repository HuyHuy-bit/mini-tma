"""Self-check for asm.py. Run: python kernels/test_asm.py"""

from asm import assemble

MATMUL = """
    MUL R0, %blockIdx, %blockDim
    ADD R0, R0, %threadIdx
    CONST R1, #1
    CONST R2, #2
    CONST R3, #0
    CONST R4, #4
    CONST R5, #8
    DIV R6, R0, R2
    MUL R7, R6, R2
    SUB R7, R0, R7
    CONST R8, #0
    CONST R9, #0
LOOP:
    MUL R10, R6, R2
    ADD R10, R10, R9
    ADD R10, R10, R3
    LDR R10, R10
    MUL R11, R9, R2
    ADD R11, R11, R7
    ADD R11, R11, R4
    LDR R11, R11
    MUL R12, R10, R11
    ADD R8, R8, R12
    ADD R9, R9, R1
    CMP R9, R2
    BRn LOOP
    ADD R9, R5, R0
    STR R9, R8
    RET
"""

# Hand-encoded 2x2 matmul kernel, as the RTL test carried it before the assembler.
MATMUL_WORDS = [
    0b0101000011011110, 0b0011000000001111, 0b1001000100000001, 0b1001001000000010,
    0b1001001100000000, 0b1001010000000100, 0b1001010100001000, 0b0110011000000010,
    0b0101011101100010, 0b0100011100000111, 0b1001100000000000, 0b1001100100000000,
    0b0101101001100010, 0b0011101010101001, 0b0011101010100011, 0b0111101010100000,
    0b0101101110010010, 0b0011101110110111, 0b0011101110110100, 0b0111101110110000,
    0b0101110010101011, 0b0011100010001100, 0b0011100110010001, 0b0010000010010010,
    0b0001100000001100, 0b0011100101010000, 0b1000000010011000, 0b1111000000000000,
]


def rejects(source, message):
    try:
        assemble(source)
    except ValueError as error:
        assert message in str(error), (source, str(error))
    else:
        raise AssertionError(f"accepted {source!r}")


def test_matches_hand_encoded_matmul():
    assert assemble(MATMUL) == MATMUL_WORDS


def test_branches():
    assert assemble("TOP: BRz TOP\nBRnp #7\nBR TOP") == [
        0b0001_010_0_00000000, 0b0001_101_0_00000111, 0b0001_111_0_00000000,
    ]
    assert assemble("BRn END\n" + "NOP\n" * 254 + "END: RET")[0] == 0b0001_100_0_11111111


def test_proposed_opcodes():
    source = "LDS R1, R2\nSTS R3, R4\nTMA.CFG #2, #16\nTMA.LD R5, R6\nTMA.WAIT #1"
    assert assemble(source) == [0xA120, 0xB034, 0xC210, 0xD056, 0xE001]


def test_errors():
    rejects("ADD R1, R2", "line 1: ADD takes 3 operands, got 2")
    rejects("NOP\nBRn END", "line 2: unknown label END")
    rejects("A:\nA: RET", "line 2: duplicate label A")
    rejects("CONST R1, #256", "#256 is outside 0..255")
    rejects("CONST %threadIdx, #1", "%threadIdx is read-only")
    rejects("ADD R13, R0, R0", "R13 is read-only")
    rejects("ADD R1, R16, R0", "bad register R16")
    rejects("TMA.CFG #16, #0", "#16 is outside 0..15")
    rejects("JMP #0", "unknown instruction JMP")
    rejects("RET\n" * 257, "257 instructions")
    rejects("BRn END\n" + "NOP\n" * 255 + "END:", "line 1: label END at 256 is outside 0..255")


if __name__ == "__main__":
    test_matches_hand_encoded_matmul()
    test_branches()
    test_proposed_opcodes()
    test_errors()
    print("asm self-check passed")
