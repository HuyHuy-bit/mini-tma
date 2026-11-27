# Mini-TMA on tiny-gpu

This repository uses a small SIMD GPU to study which data-loading jobs are worth dedicated hardware. It will compare software-managed loads with a mini-TMA, an asynchronous tile-copy engine modeled on NVIDIA's Tensor Memory Accelerator, in cycles and synthesized area. The GPU design and original diagrams come from [Adam Majmudar’s tiny-gpu](https://github.com/adam-maj/tiny-gpu).

**Status:** the baseline runs matrix addition and multiplication on two four-lane cores and summarizes a per-cycle trace for each run. Shared memory and mini-TMA are not built yet.

<img src="docs/images/gpu.png" alt="Upstream tiny-gpu overview: device control register, dispatcher, four compute cores, a cache, and program and data memory controllers" width="420">

*Upstream overview. The current RTL has two cores by default and no cache.*

## Run the simulations

The baseline uses sv2v v0.0.13, Icarus Verilog 12.0 (`iverilog` and `vvp`), and cocotb 1.9.2. With sv2v and Icarus on your PATH, run these commands from the repository root.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install cocotb==1.9.2
make test
```

Use `make test_matadd` or `make test_matmul` to run one kernel. Each target checks the output matrix and prints cycle counts from that run’s trace. For synthesis, `make compile` produces the Verilog input used by [the LibreLane configuration](synth/config.yaml).

- [Architecture and ISA](docs/architecture.md) covers the memory interfaces, instruction stages, register map, and branch limitations.
- [Kernel verification](docs/verification.md) includes the assembly listings, expected results, and how to interpret a trace.
