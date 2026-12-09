"""Cycle-exact Verilator simulation runner for tiny-gpu + mini-TMA."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Dict, Iterable, List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from test.helpers import golden  # noqa: E402

BUILD_V = ROOT / "build" / "gpu.v"
CPP_SRC = ROOT / "sim" / "verilator_runner.cpp"
BIN_ROOT = ROOT / "build" / "verilator"
OUT_RE = re.compile(r"^cycles=(\d+)\s+requests=(\d+)$")


def ensure_compiled_verilog() -> None:
    src_files = list((ROOT / "src").glob("*.sv"))
    if not BUILD_V.exists() or max(f.stat().st_mtime for f in src_files) > BUILD_V.stat().st_mtime:
        subprocess.run(["make", "compile"], cwd=ROOT, check=True)


def get_verilator_binary(
    *, warps: int = 1, threads_per_block: int = 4, tma_setup: int = 0, notma: bool = False
) -> Path:
    if notma:
        build_v = ROOT / "build" / "gpu_notma.v"
        subprocess.run(["make", "-s", "build/gpu_notma.v"], cwd=ROOT, check=True)
    else:
        build_v = BUILD_V
        ensure_compiled_verilog()
    tag = f"gpu{'_notma' if notma else ''}_w{warps}_b{threads_per_block}_s{tma_setup}"
    obj_dir = BIN_ROOT / tag
    binary = obj_dir / f"Vgpu_{tag}"
    if (
        binary.exists()
        and binary.stat().st_mtime >= build_v.stat().st_mtime
        and binary.stat().st_mtime >= CPP_SRC.stat().st_mtime
    ):
        return binary

    obj_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "verilator",
        "--cc",
        "--exe",
        "--build",
        "-j",
        str(max(1, min(8, os.cpu_count() or 4))),
        "-O3",
        "--x-initial",
        "0",
        "--top-module",
        "gpu",
        "--Mdir",
        str(obj_dir),
        "-o",
        f"Vgpu_{tag}",
        "-Wno-WIDTHTRUNC",
        "-Wno-WIDTHEXPAND",
        "-Wno-BLKSEQ",
        "-Wno-PINCONNECTEMPTY",
        "-Wno-UNUSEDSIGNAL",
        "-Wno-UNOPTFLAT",
        f"-GWARPS_PER_CORE={warps}",
        f"-GTHREADS_PER_BLOCK={threads_per_block}",
        f"-GTMA_SETUP_CYCLES={tma_setup}",
        str(build_v),
        str(CPP_SRC),
    ]
    env = os.environ.copy()
    env["CCACHE_DISABLE"] = "1"
    env["CCACHE_DIR"] = "/tmp/ccache"
    proc = subprocess.run(
        cmd, cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Verilator build failed ({proc.returncode}):\n{proc.stdout}")
    return binary


def count_instructions(
    program: List[int],
    data: List[int],
    threads: int,
    *,
    threads_per_block: int = 4,
    shared_bits: int = 5,
    max_steps: int = 200_000,
) -> int:
    """Count exact dynamic instructions executed across all thread blocks via the golden ISA model."""
    total = 0
    memory = (list(data) + [0] * (1 << 16))[: (1 << 16)]
    mask = 0xFFFF
    addr_mask = 0xFFFF
    for block in range(threads // threads_per_block):
        shared = [None] * (1 << shared_bits)
        # Re-use golden internals by counting executed instructions on a deterministic block run.
        desc = [0, 0, 0]
        configured = set()
        import collections

        copies = collections.deque()
        regs = [[0] * 13 + [block & mask, threads_per_block & mask, lane & mask] for lane in range(threads_per_block)]
        nzp = [0] * threads_per_block
        pc = 0
        for step in range(max_steps):
            word = program[pc]
            total += 1
            op = word >> 12
            rd = (word >> 8) & 15
            rs = (word >> 4) & 15
            rt = word & 15
            imm = word & 0xFF
            if op == golden.RET:
                if copies:
                    raise ValueError(f"block {block}, PC {pc}: RET with copies in flight")
                break
            next_pc = (pc + 1) & 0xFF
            result = None
            if op == golden.BRNZP:
                taken = {bool(flags & (word >> 9) & 7) for flags in nzp}
                if len(taken) > 1:
                    raise ValueError(f"block {block}, PC {pc}: lanes disagree on branch")
                if taken.pop():
                    next_pc = imm
            elif op == golden.CMP:
                nzp = [0b010 if r[rs] == r[rt] else 0b100 for r in regs]
            elif op in golden.ALU:
                result = [golden.ALU[op](r[rs], r[rt]) & mask for r in regs]
            elif op == golden.LDR:
                result = [memory[r[rs] & addr_mask] for r in regs]
            elif op == golden.STR:
                golden._store(memory, regs, rs, rt, addr_mask, f"block {block}, PC {pc}")
            elif op == golden.LDS:
                golden._check_settled(copies, [r[rs] & (len(shared) - 1) for r in regs], f"block {block}, PC {pc}")
                result = [shared[r[rs] & (len(shared) - 1)] for r in regs]
                if None in result:
                    raise ValueError(f"block {block}, PC {pc}: read uninitialized shared")
            elif op == golden.STS:
                golden._check_settled(copies, [r[rs] & (len(shared) - 1) for r in regs], f"block {block}, PC {pc}")
                golden._store(shared, regs, rs, rt, len(shared) - 1, f"block {block}, PC {pc}")
            elif op == golden.CONST:
                result = [imm & mask] * threads_per_block
            elif op == golden.TMA_CFG:
                if rd > 2 or copies:
                    raise ValueError(f"block {block}, PC {pc}: invalid TMA.CFG")
                desc[rd] = imm
                configured.add(rd)
            elif op == golden.TMA_LD:
                if len(configured) < 3:
                    raise ValueError(f"block {block}, PC {pc}: TMA.LD before TMA.CFG")
                rows, cols, stride = desc
                base, dst, n = regs[0][rs], regs[0][rt], rows * cols
                if n == 0 or dst + n > len(shared):
                    raise ValueError(f"block {block}, PC {pc}: tile does not fit")
                sources = [(base + w // cols * stride + w % cols) & addr_mask for w in range(n)]
                for w, source in enumerate(sources):
                    shared[dst + w] = memory[source]
                copies.append((set(range(dst, dst + n)), set(sources)))
            elif op == golden.TMA_WAIT:
                while len(copies) > imm:
                    copies.popleft()
            if result is not None and rd < 13:
                for r, value in zip(regs, result):
                    r[rd] = value
            pc = next_pc
        else:
            raise RuntimeError(f"block {block}: no RET within {max_steps} instructions")
    return total


def run_verilator(
    program: List[int],
    data: Iterable[int],
    threads: int,
    *,
    warps: int = 1,
    threads_per_block: int = 4,
    tma_setup: int = 0,
    mem_latency: int = 0,
    mem_bw: Optional[float] = None,
    verify_golden: bool = True,
    max_cycles: int = 5_000_000,
    notma: bool = False,
) -> Dict[str, int]:
    assert len(program) <= 256, f"Program length {len(program)} exceeds 256-word program memory"
    data_list = [int(x) & 0xFFFF for x in data]
    binary = get_verilator_binary(
        warps=warps, threads_per_block=threads_per_block, tma_setup=tma_setup, notma=notma
    )
    channels = 4
    rate = Fraction(str(min(channels, mem_bw) if mem_bw is not None else channels))

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        prog_path = tmp / "prog.hex"
        data_in_path = tmp / "data_in.hex"
        data_out_path = tmp / "data_out.hex"
        prog_path.write_text("\n".join(f"{w & 0xFFFF:04x}" for w in program) + "\n")
        data_in_path.write_text("\n".join(f"{w:04x}" for w in data_list) + "\n")

        cmd = [
            str(binary),
            "--prog",
            str(prog_path),
            "--data-in",
            str(data_in_path),
            "--threads",
            str(threads),
            "--latency",
            str(mem_latency),
            "--bw-num",
            str(rate.numerator),
            "--bw-den",
            str(rate.denominator),
            "--max-cycles",
            str(max_cycles),
        ]
        if verify_golden:
            cmd.extend(["--data-out", str(data_out_path)])

        proc = subprocess.run(cmd, cwd=ROOT, check=True, text=True, capture_output=True)
        line = proc.stdout.strip().splitlines()[-1]
        match = OUT_RE.match(line)
        if not match:
            raise RuntimeError(f"Unexpected verilator_runner output: {proc.stdout!r}")
        cycles, requests = int(match.group(1)), int(match.group(2))

        if verify_golden:
            actual = [int(x, 16) for x in data_out_path.read_text().splitlines() if x.strip()]
            warp_bits = (warps - 1).bit_length()
            expected = golden.run(
                program,
                data_list,
                threads,
                threads_per_block=threads_per_block,
                data_bits=16,
                addr_bits=16,
                max_steps=200_000,
                shared_bits=6 - warp_bits,
            )
            assert len(actual) == len(expected)
            for addr, (a, e) in enumerate(zip(actual, expected)):
                if a != e:
                    raise AssertionError(f"Mismatch at data[{addr}]: Verilator={a}, golden={e}")

    return {"cycles": cycles, "requests": requests}
