"""Cycle-exactness gate check: Verilator vs. verified Icarus Verilog 16x16 matmul results."""

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim.run_verilator import run_verilator  # noqa: E402
from test.helpers import golden  # noqa: E402
import test.test_matmul16_tiled as kb  # noqa: E402
import test.test_matmul16_tiled_db as kc  # noqa: E402
import test.test_matmul16_tma as kd  # noqa: E402
import test.test_matmul16_tma_db as ke  # noqa: E402


class _FakeVal:
    def __init__(self, v):
        self.value = v


class _FakeDut:
    THREADS_PER_BLOCK = _FakeVal(4)
    WARPS_PER_CORE = _FakeVal(1)


def load_matmul16_kernels():
    captured = {}

    async def fake_run_kernel(dut, program, data, threads, rows, thread_id=None):
        captured["program"] = program
        captured["data"] = data
        captured["threads"] = threads
        return golden.run(
            program,
            data,
            threads,
            threads_per_block=4,
            data_bits=16,
            addr_bits=16,
            shared_bits=6,
        )

    progs = {}
    for name, mod, fn_name in [
        ("B", kb, "test_matmul16_tiled"),
        ("C", kc, "test_matmul16_tiled_db"),
        ("D", kd, "test_matmul16_tma"),
        ("E", ke, "test_matmul16_tma_db"),
    ]:
        orig = mod.run_kernel
        mod.run_kernel = fake_run_kernel
        try:
            fn = getattr(mod, fn_name)
            asyncio.run(fn._func(_FakeDut()) if hasattr(fn, "_func") else fn(_FakeDut()))
            progs[name] = (captured["program"], captured["data"], captured["threads"])
        finally:
            mod.run_kernel = orig
    return progs


def main():
    progs = load_matmul16_kernels()
    checks = [
        ("B", 1, None, 0, 35408),
        ("C", 1, None, 0, 36376),
        ("D", 1, None, 0, 33016),
        ("E", 1, None, 0, 31136),
        ("C", 1, (32, 0.25), 0, 40618),
        ("D", 1, (32, 0.25), 0, 43355),
        ("E", 1, (32, 0.25), 0, 37003),
        ("D", 2, None, 0, 31245),
        ("E", 2, None, 0, 30781),
        ("C", 2, (32, 0.25), 0, 38068),
        ("D", 2, (32, 0.25), 0, 33522),
        ("E", 2, (32, 0.25), 0, 32895),
        ("D", 1, None, 170, 38456),
        ("E", 1, None, 170, 32496),
    ]
    for k, w, dram, s, exp in checks:
        p, d, t = progs[k]
        lat, bw = dram if dram else (0, None)
        res = run_verilator(
            p, d, t, warps=w, tma_setup=s, mem_latency=lat, mem_bw=bw, verify_golden=True
        )
        cyc, req = res["cycles"], res["requests"]
        ok = "OK" if (cyc == exp and req == 2304) else "MISMATCH"
        print(f"{ok} {k} w={w} lat={lat} bw={bw} s={s}: cycles={cyc} (exp {exp}), reqs={req}")
        assert cyc == exp and req == 2304, f"Mismatch on {k} w={w} lat={lat} bw={bw} s={s}"
    print("ALL 14 VERILATOR GATE CHECKS EXACTLY MATCHED!")


if __name__ == "__main__":
    main()
