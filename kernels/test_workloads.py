"""Golden-model and assembly-budget verification for multi-workload benchmarks."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kernels.workloads import WORKLOAD_SPECS  # noqa: E402
from test.helpers import golden  # noqa: E402


def verify_all() -> None:
    for wname, spec in WORKLOAD_SPECS.items():
        data, expected = spec["data_fn"]()
        kernels = spec["kernels_fn"]()
        threads = spec["threads"]
        out_slice = spec["out_slice"]
        assert list(kernels.keys()) == ["A_prime", "B", "C", "D", "E"], wname

        for kname, prog in kernels.items():
            assert len(prog) <= 256, f"{wname}.{kname}: {len(prog)} instructions > 256 limit"
            # Verify under shared_bits=5 (2-warp partition = 32 words) so every kernel fits 1w and 2w.
            mem = golden.run(
                prog,
                data,
                threads,
                threads_per_block=4,
                data_bits=16,
                addr_bits=16,
                shared_bits=5,
                max_steps=100_000,
            )
            assert mem[out_slice] == expected, f"{wname}.{kname}: output mismatch vs reference"
            print(f"OK {wname}.{kname}: {len(prog)} prog words, {threads} threads")


if __name__ == "__main__":
    verify_all()
    print("workloads self-check passed")
