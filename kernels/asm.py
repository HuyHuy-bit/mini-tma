"""Assemble labels and instructions into 16-bit words for the kernel test harness."""

import re

# Fields map to register addresses (d/s/t), immediates (i/f), and branch targets (l).
FORMATS = {
    "NOP": (0b0000, ""),
    "CMP": (0b0010, "st"),
    "ADD": (0b0011, "dst"),
    "SUB": (0b0100, "dst"),
    "MUL": (0b0101, "dst"),
    "DIV": (0b0110, "dst"),
    "LDR": (0b0111, "ds"),
    "STR": (0b1000, "st"),
    "CONST": (0b1001, "di"),
    "LDS": (0b1010, "ds"),
    "STS": (0b1011, "st"),
    # Proposed mini-TMA encodings.
    "TMA.CFG": (0b1100, "fi"),
    "TMA.LD": (0b1101, "st"),
    "TMA.WAIT": (0b1110, "i"),
    "RET": (0b1111, ""),
}
SHIFT = {"d": 8, "s": 4, "t": 0, "i": 0, "f": 8, "l": 0}
SPECIAL = {"%blockIdx": 13, "%blockDim": 14, "%threadIdx": 15}
BRANCH = re.compile(r"BR(n?)(z?)(p?)")
PROGRAM_WORDS = 256


def assemble(source):
    # Resolve label addresses before encoding branches.
    labels, lines = {}, []
    for number, text in enumerate(source.splitlines(), 1):
        label, colon, rest = text.split(";")[0].partition(":")
        if colon:
            label = label.strip()
            if not label.isidentifier():
                raise ValueError(f"line {number}: bad label {label!r}")
            if label in labels:
                raise ValueError(f"line {number}: duplicate label {label}")
            labels[label] = len(lines)
        words = (rest if colon else label).replace(",", " ").split()
        if words:
            lines.append((number, words))
    if len(lines) > PROGRAM_WORDS:
        raise ValueError(f"{len(lines)} instructions; the 8-bit PC reaches {PROGRAM_WORDS}")

    program = []
    for number, (mnemonic, *operands) in lines:
        try:
            program.append(_encode(mnemonic, operands, labels))
        except ValueError as error:
            raise ValueError(f"line {number}: {error}") from None
    return program


def _encode(mnemonic, operands, labels):
    branch = BRANCH.fullmatch(mnemonic)
    opcode, fields = (0b0001, "l") if branch else FORMATS.get(mnemonic, (None, ""))
    if opcode is None:
        raise ValueError(f"unknown instruction {mnemonic}")
    if len(operands) != len(fields):
        raise ValueError(f"{mnemonic} takes {len(fields)} operands, got {len(operands)}")
    word = opcode << 12
    if branch:
        word |= (sum(4 >> i for i, flag in enumerate(branch.groups()) if flag) or 0b111) << 9
    for field, operand in zip(fields, operands):
        word |= _operand(field, operand, labels) << SHIFT[field]
    return word


def _operand(field, text, labels):
    if field in "dst":
        register = re.fullmatch(r"R(\d+)", text)
        number = SPECIAL.get(text, int(register[1]) if register else 16)
        if number > 15:
            raise ValueError(f"bad register {text}")
        if field == "d" and number > 12:
            raise ValueError(f"{text} is read-only")
        return number
    if field == "l" and not text.startswith("#"):
        if text not in labels:
            raise ValueError(f"unknown label {text}")
        value, text = labels[text], f"label {text} at {labels[text]}"
    elif text.startswith("#"):
        value = int(text[1:], 0)
    else:
        raise ValueError(f"expected an immediate like #5, got {text}")
    limit = 16 if field == "f" else 256
    if not 0 <= value < limit:
        raise ValueError(f"{text} is outside 0..{limit - 1}")
    return value
