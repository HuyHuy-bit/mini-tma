"""Self-check for golden.py. Run: python test/helpers/test_golden.py"""

from golden import ADD, BRNZP, CMP, CONST, DIV, LDR, LDS, MUL, NOP, RET, STR, STS, SUB, run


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
        ([ins(0b1100), ins(RET)], 4, NotImplementedError),
        ([ins(NOP)], 4, IndexError),
        ([ins(CMP, 0, 0, 0), imm(BRNZP, 0b0100, 0)], 4, RuntimeError),  # BRz to itself forever
    ]
    for program, threads, error in cases:
        try:
            run(program, [], threads, max_steps=1000)
        except error:
            continue
        raise AssertionError(f"accepted {program} with {threads} threads")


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
    print("golden self-check passed")
