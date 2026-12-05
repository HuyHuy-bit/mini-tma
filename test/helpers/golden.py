"""Instruction-level reference for tiny-gpu kernels.

TMA copies a rows x cols tile of global memory into shared memory at once, using lane 0's
registers. The model has no timing, so it tracks pending copies instead: touching a pending
shared word or storing to a source word before TMA.WAIT, changing the descriptor while a copy
is pending, copying before every descriptor field is set, or returning with one pending is rejected.
"""

import collections

NOP, BRNZP, CMP, ADD, SUB, MUL, DIV, LDR, STR, CONST, LDS, STS, RET = (
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    15,
)
TMA_CFG, TMA_LD, TMA_WAIT = 12, 13, 14
ALU = {
    ADD: lambda a, b: a + b,
    SUB: lambda a, b: a - b,
    MUL: lambda a, b: a * b,
    DIV: lambda a, b: a // b if b else -1,
}


def run(
    program,
    data,
    threads,
    threads_per_block=4,
    data_bits=8,
    addr_bits=8,
    max_steps=100_000,
    shared_bits=6,
):
    """Execute independent full blocks, requiring each shared load to follow a block-local store."""
    if threads % threads_per_block:
        raise ValueError(
            f"{threads} threads leave a partial block; the RTL takes the PC from the last lane, "
            "which a partial block disables"
        )
    mask, addr_mask = (1 << data_bits) - 1, (1 << addr_bits) - 1
    memory = (list(data) + [0] * (1 << addr_bits))[: 1 << addr_bits]

    for block in range(threads // threads_per_block):
        shared = [None] * (1 << shared_bits)
        _run_block(program, memory, shared, block, threads_per_block, mask, addr_mask, max_steps)
    return memory


def _store(target, regs, rs, rt, address_mask, where):
    stores = {}
    for r in regs:
        address = r[rs] & address_mask
        if stores.setdefault(address, r[rt]) != r[rt]:
            raise ValueError(f"{where}: lanes store different values to address {address}")
    for address, value in stores.items():
        target[address] = value


def _check_settled(copies, addresses, where):
    for a in addresses:
        if any(a in destination for destination, _ in copies):
            raise ValueError(f"{where}: shared word {a} accessed before TMA.WAIT")


def _run_block(program, memory, shared, block, lanes, mask, addr_mask, max_steps):
    desc = [0, 0, 0]  # rows, cols, global row stride
    configured = set()  # descriptor fields set by TMA.CFG in this block
    copies = collections.deque()  # (shared destinations, global sources) of each pending copy, oldest first
    regs = [[0] * 13 + [block & mask, lanes & mask, lane & mask] for lane in range(lanes)]
    nzp = [0] * lanes
    pc = 0
    for _ in range(max_steps):
        where = f"block {block}, PC {pc}"
        if pc >= len(program):
            raise IndexError(f"{where}: past the end of the program")
        word = program[pc]
        op = word >> 12
        rd = (word >> 8) & 15
        rs = (word >> 4) & 15
        rt = word & 15
        imm = word & 0xFF
        if op == RET:
            if copies:
                raise ValueError(f"{where}: RET with copies in flight")
            return
        next_pc = (pc + 1) & 0xFF
        result = None
        if op == BRNZP:
            taken = {bool(flags & (word >> 9) & 7) for flags in nzp}
            if len(taken) > 1:
                raise ValueError(f"{where}: lanes disagree on the branch")
            if taken.pop():
                next_pc = imm
        elif op == CMP:
            # The RTL sets N for unequal operands in either order.
            nzp = [0b010 if r[rs] == r[rt] else 0b100 for r in regs]
        elif op in ALU:
            result = [ALU[op](r[rs], r[rt]) & mask for r in regs]
        elif op == LDR:
            result = [memory[r[rs] & addr_mask] for r in regs]
        elif op == STR:
            for r in regs:
                if any(r[rs] & addr_mask in sources for _, sources in copies):
                    raise ValueError(f"{where}: STR to pending TMA.LD source {r[rs] & addr_mask}")
            _store(memory, regs, rs, rt, addr_mask, where)
        elif op == LDS:
            _check_settled(copies, [r[rs] & (len(shared) - 1) for r in regs], where)
            result = [shared[r[rs] & (len(shared) - 1)] for r in regs]
            if None in result:
                raise ValueError(f"{where}: loads a shared word this block has not stored")
        elif op == STS:
            _check_settled(copies, [r[rs] & (len(shared) - 1) for r in regs], where)
            _store(shared, regs, rs, rt, len(shared) - 1, f"{where}, shared memory")
        elif op == CONST:
            result = [imm & mask] * lanes
        elif op == TMA_CFG:
            if rd > 2:
                raise ValueError(f"{where}: TMA.CFG field {rd} does not exist")
            if copies:
                raise ValueError(f"{where}: TMA.CFG while a copy is in flight")
            desc[rd] = imm
            configured.add(rd)
        elif op == TMA_LD:
            if len(configured) < 3:
                raise ValueError(f"{where}: TMA.LD before TMA.CFG set rows, cols and stride")
            rows, cols, stride = desc
            base, dst, n = regs[0][rs], regs[0][rt], rows * cols
            if n == 0 or dst + n > len(shared):
                raise ValueError(f"{where}: tile of {n} words at shared {dst} does not fit")
            sources = [(base + w // cols * stride + w % cols) & addr_mask for w in range(n)]
            for w, source in enumerate(sources):
                shared[dst + w] = memory[source]
            copies.append((set(range(dst, dst + n)), set(sources)))
        elif op == TMA_WAIT:
            while len(copies) > imm:
                copies.popleft()
        if result is not None and rd < 13:
            for r, value in zip(regs, result):
                r[rd] = value
        pc = next_pc
    raise RuntimeError(f"block {block}: no RET within {max_steps} instructions")
