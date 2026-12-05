"""Self-check for golden.py. Run: python test/helpers/test_golden.py"""

from golden import (
    ADD,
    BRNZP,
    CMP,
    CONST,
    DIV,
    LDR,
    LDS,
    MUL,
    NOP,
    RET,
    STR,
    STS,
    SUB,
    TMA_CFG,
    TMA_LD,
    TMA_WAIT,
    run,
)


def ins(op, a=0, b=0, c=0):
    return op << 12 | a << 8 | b << 4 | c


def imm(op, rd, value):
    return op << 12 | rd << 8 | value


GLOBAL_ID = [ins(MUL, 0, 13, 14), ins(ADD, 0, 0, 15)]  # R0 = blockIdx * blockDim + threadIdx


def test_thread_ids_are_read_only():
    program = [
        ins(MUL, 0, 13, 14),
        imm(CONST, 15, 99),
        ins(ADD, 0, 0, 15),
        ins(STR, 0, 0, 0),
        ins(RET),
    ]
    assert run(program, [], threads=8)[:9] == [0, 1, 2, 3, 4, 5, 6, 7, 0]


def test_alu_width():
    program = [imm(CONST, 1, 200), imm(CONST, 2, 100), imm(CONST, 3, 10)]
    program += [ins(ADD, 4, 1, 2), ins(SUB, 5, 2, 1), ins(MUL, 6, 1, 3), ins(DIV, 7, 1, 3)]
    for address, register in enumerate((4, 5, 6, 7)):
        program += [imm(CONST, 8, address), ins(STR, 0, 8, register)]
    program += [ins(RET)]
    assert run(program, [], threads=4)[:4] == [44, 156, 208, 20]
    assert run(program, [], threads=4, data_bits=16, addr_bits=16)[:4] == [300, 65436, 2000, 20]


def test_divide_by_zero():
    program = [imm(CONST, 1, 0), imm(CONST, 2, 7), ins(DIV, 3, 2, 1), ins(STR, 0, 1, 3), ins(RET)]
    assert run(program, [], threads=4)[0] == 255
    assert run(program, [], threads=4, data_bits=16, addr_bits=16)[0] == 65535


def test_load_loop():
    program = [
        imm(CONST, 1, 0),
        imm(CONST, 2, 0),
        imm(CONST, 3, 1),
        imm(CONST, 4, 3),
        ins(LDR, 5, 1),
        ins(ADD, 2, 2, 5),
        ins(ADD, 1, 1, 3),
        ins(CMP, 0, 1, 4),
        imm(BRNZP, 0b1000, 4),
        ins(STR, 0, 4, 2),
        ins(NOP),
        ins(RET),
    ]
    assert run(program, [5, 6, 7], threads=4)[3] == 18


def test_pc_wraps_after_last_instruction():
    program = [ins(NOP)] * 256
    program[:5] = [
        ins(CMP, 0, 0, 1),
        imm(BRNZP, 0b1000, 3),
        imm(BRNZP, 0b0100, 254),
        ins(STR, 0, 1, 0),
        ins(RET),
    ]
    program[254] = imm(CONST, 0, 1)
    assert run(program, [], threads=4)[0] == 1


def test_matmul_2x2_from_rtl_test():
    program = [
        0b0101000011011110,
        0b0011000000001111,
        0b1001000100000001,
        0b1001001000000010,
        0b1001001100000000,
        0b1001010000000100,
        0b1001010100001000,
        0b0110011000000010,
        0b0101011101100010,
        0b0100011100000111,
        0b1001100000000000,
        0b1001100100000000,
        0b0101101001100010,
        0b0011101010101001,
        0b0011101010100011,
        0b0111101010100000,
        0b0101101110010010,
        0b0011101110110111,
        0b0011101110110100,
        0b0111101110110000,
        0b0101110010101011,
        0b0011100010001100,
        0b0011100110010001,
        0b0010000010010010,
        0b0001100000001100,
        0b0011100101010000,
        0b1000000010011000,
        0b1111000000000000,
    ]
    assert run(program, [1, 2, 3, 4, 1, 2, 3, 4], threads=4)[8:12] == [7, 10, 15, 22]


def test_shared_memory():
    # Each block reverses its lanes through shared words 60-63; global 60-63 must stay zero.
    program = GLOBAL_ID + [
        ins(LDR, 1, 0),
        imm(CONST, 2, 60),
        ins(ADD, 2, 2, 15),
        ins(STS, 0, 2, 1),
        imm(CONST, 3, 63),
        ins(SUB, 3, 3, 15),
        ins(LDS, 4, 3),
        imm(CONST, 5, 16),
        ins(ADD, 5, 5, 0),
        ins(STR, 0, 5, 4),
        ins(RET),
    ]
    memory = run(program, list(range(100, 108)), threads=8)
    assert memory[16:24] == [103, 102, 101, 100, 107, 106, 105, 104]
    assert memory[60:64] == [0, 0, 0, 0]


def test_rejects_undefined_behavior():
    # Block 0 stores shared word 0; block 1 skips the store, then loads it.
    stale_shared = [
        imm(CONST, 1, 0),
        ins(CMP, 0, 13, 1),
        imm(BRNZP, 0b1000, 4),
        ins(STS, 0, 1, 1),
        ins(LDS, 2, 1),
        ins(RET),
    ]
    cases = [
        (GLOBAL_ID + [ins(RET)], 6, ValueError),  # partial block
        (
            GLOBAL_ID + [imm(CONST, 1, 1), ins(CMP, 0, 0, 1), imm(BRNZP, 0b0100, 0), ins(RET)],
            4,
            ValueError,
        ),
        (GLOBAL_ID + [imm(CONST, 1, 0), ins(STR, 0, 1, 0), ins(RET)], 4, ValueError),  # store race
        (GLOBAL_ID + [imm(CONST, 1, 0), ins(STS, 0, 1, 0), ins(RET)], 4, ValueError),
        ([imm(CONST, 1, 0), ins(LDS, 2, 1), ins(RET)], 4, ValueError),  # load before store
        (stale_shared, 8, ValueError),
        ([ins(NOP)], 4, IndexError),
        ([ins(CMP, 0, 0, 0), imm(BRNZP, 0b0100, 0)], 4, RuntimeError),  # BRz to itself forever
    ]
    for program, threads, error in cases:
        try:
            run(program, [], threads, max_steps=1000)
        except error:
            continue
        raise AssertionError(f"accepted {program} with {threads} threads")


W = dict(data_bits=16, addr_bits=16)


def tma_program(body, lane_offset=False):
    # rows 2, cols 3, stride 5; R1 = 10 (global base), R2 = 4 (shared dst)
    head = [imm(TMA_CFG, 0, 2), imm(TMA_CFG, 1, 3), imm(TMA_CFG, 2, 5)]
    head += [imm(CONST, 1, 10), imm(CONST, 2, 4)]
    head += [ins(ADD, 1, 1, 15)] if lane_offset else []  # R1 = 10 + threadIdx
    return head + [ins(TMA_LD, 0, 1, 2)] + body + [ins(RET)]


def read_back(words):  # LDS shared 4.. and STR to global 100..
    out = []
    for w in range(words):
        out += [imm(CONST, 3, 4 + w), ins(LDS, 4, 3), imm(CONST, 5, 100 + w), ins(STR, 0, 5, 4)]
    return out


def rejects(program, message):
    try:
        run(program, [0] * 40, threads=4, **W)
    except ValueError as error:
        assert message in str(error), error
        return
    raise AssertionError(f"accepted {message!r} case")


def test_tma_copies_tile():
    program = tma_program([imm(TMA_WAIT, 0, 0)] + read_back(6))
    assert run(program, list(range(1000, 1040)), threads=4, **W)[100:106] == [
        1010, 1011, 1012, 1015, 1016, 1017
    ]


def test_tma_uses_lane_zero_registers():
    program = tma_program([imm(TMA_WAIT, 0, 0)] + read_back(1), lane_offset=True)
    assert run(program, list(range(1000, 1040)), threads=4, **W)[100] == 1010


def test_tma_rules():
    second = [imm(CONST, 6, 20), ins(TMA_LD, 0, 1, 6), imm(TMA_WAIT, 0, 1)]
    run(tma_program(second + [imm(CONST, 3, 4), ins(LDS, 4, 3), imm(TMA_WAIT, 0, 0)]), [0] * 40, 4, **W)
    rejects(tma_program(second + [ins(LDS, 4, 6)]), "before TMA.WAIT")  # WAIT #1 keeps copy 2 pending
    rejects(tma_program([imm(CONST, 3, 4), ins(LDS, 4, 3)]), "before TMA.WAIT")
    rejects(tma_program([imm(CONST, 3, 9), ins(STS, 0, 3, 3)]), "before TMA.WAIT")
    rejects(tma_program([imm(TMA_CFG, 0, 1)]), "TMA.CFG while")
    rejects(tma_program([]), "RET with")
    rejects([imm(TMA_CFG, 3, 1), ins(RET)], "TMA.CFG field")
    rejects([imm(TMA_CFG, 0, 0), imm(TMA_CFG, 1, 3), imm(TMA_CFG, 2, 5), imm(CONST, 1, 0), ins(TMA_LD, 0, 1, 1), ins(RET)], "tile")  # rows = 0
    rejects([imm(TMA_CFG, 0, 2), imm(TMA_CFG, 1, 3), imm(CONST, 1, 0), ins(TMA_LD, 0, 1, 1), ins(RET)], "TMA.LD before TMA.CFG")
    rejects(tma_program([imm(CONST, 3, 12), ins(STR, 0, 3, 3)]), "pending TMA.LD source")  # sources are 10-12, 15-17
    run(tma_program([imm(CONST, 3, 13), ins(STR, 0, 3, 3), imm(TMA_WAIT, 0, 0)]), [0] * 40, 4, **W)
    run(tma_program([imm(TMA_WAIT, 0, 0), imm(CONST, 3, 12), ins(STR, 0, 3, 3)]), [0] * 40, 4, **W)
    rejects([imm(TMA_CFG, 0, 8), imm(TMA_CFG, 1, 8), imm(TMA_CFG, 2, 8), imm(CONST, 1, 1), ins(TMA_LD, 0, 1, 1), ins(RET)], "tile")  # 1 + 64 > 64


def test_positional_step_limit():
    try:
        run([ins(NOP), ins(RET)], [], 4, 4, 8, 8, 1)
    except RuntimeError:
        return
    raise AssertionError("positional max_steps was ignored")


if __name__ == "__main__":
    test_positional_step_limit()
    test_thread_ids_are_read_only()
    test_alu_width()
    test_divide_by_zero()
    test_load_loop()
    test_pc_wraps_after_last_instruction()
    test_matmul_2x2_from_rtl_test()
    test_shared_memory()
    test_rejects_undefined_behavior()
    test_tma_copies_tile()
    test_tma_uses_lane_zero_registers()
    test_tma_rules()
    print("golden self-check passed")
