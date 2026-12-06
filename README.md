# Mini-TMA on tiny-gpu

This repository uses a small SIMD GPU to study which data-loading jobs are worth dedicated hardware. It will compare software-managed loads with a mini-TMA, an asynchronous tile-copy engine modeled on NVIDIA's Tensor Memory Accelerator, in cycles and synthesized area. The GPU design and original diagrams come from [Adam Majmudar’s tiny-gpu](https://github.com/adam-maj/tiny-gpu).

**Status:** the baseline runs matrix addition and 2 × 2 and 16 × 16 matrix multiplication on two four-lane cores with 16-bit data and addresses. Each core also has a 64-word shared memory. Every run is checked against a Python reference model, and its per-cycle trace is summarized. The mini-TMA engine, a kernel that uses it (kernel D), and two double-buffered kernels, one in software (C) and one with the engine (E), are built; see [architecture](docs/architecture.md) and [verification](docs/verification.md).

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

Use `make test_matadd`, `make test_matmul`, `make test_div`, `make test_matmul16`, `make test_shared`, `make test_matmul16_tiled`, `make test_matmul16_tiled_db`, `make test_matmul16_coarse`, `make test_tma`, `make test_matmul16_tma`, or `make test_matmul16_tma_db` to run one kernel, or `make unit_tma` to test the TMA engine alone. Each target checks its output values and final data memory and prints cycle counts from that run’s trace.

- [Architecture and ISA](docs/architecture.md) covers the memory interfaces, instruction stages, register map, and branch limitations.
- [Kernel verification](docs/verification.md) includes the assembly listings, expected results, memory latency and bandwidth settings, and how to interpret a trace.

## Synthesis

The GPU logic is synthesized for sky130A (`sky130_fd_sc_hd`, open_pdks `8afc8346`) with LibreLane v3.0.16 and [synth/config.yaml](synth/config.yaml): Yosys `AREA 3`, a 20 ns clock, and pre-route timing. Nothing is placed or routed. Program and data memory live in the testbench, so they are not counted.

| Design | Cell area | Typical corner (tt, 25 °C, 1.80 V) | Slow corner (ss, 100 °C, 1.60 V) |
| --- | ---: | ---: | ---: |
| 16-bit, iterative divider, 64-word shared memory per core (before the mini-TMA) | 597,014 µm² | 228 MHz | 111 MHz |
| 16-bit, iterative divider, no shared memory | 346,693 µm² | 226 MHz | 110 MHz |
| 16-bit, single-cycle divider | 412,514 µm² | 62 MHz | 32 MHz |
| 8-bit upstream RTL | 168,417 µm² | 168 MHz | 86 MHz |

Frequency is 1000 / (clock period − worst flip-flop-to-flip-flop setup slack), in ns. These are pre-route estimates with an ideal clock and no wire parasitics, and require routed timing checks. The 8-bit row was measured at 6.7 ns; the clock period does not change the `AREA 3` netlist. The current 16-bit divider adds 17 WAIT cycles per division. Shared memory adds 250,321 µm² (+72%) for its 2,048 storage flip-flops and their per-lane read and write ports. The slowest flip-flop-to-flip-flop path starts at the ALU operand register in both designs. All rows were measured before the mini-TMA engine was added; synthesis of the engine is pending.

```sh
make compile
docker run --rm --user "$(id -u):$(id -g)" -e HOME="$HOME" -v "$HOME:$HOME" -w "$PWD" \
  ghcr.io/librelane/librelane@sha256:02d50f259d483979e126ef188a50f5b61e1d285b9d538312f280b087439b0302 \
  librelane --pdk-root "$HOME/.ciel" --pdk sky130A --to OpenROAD.STAPrePNR synth/config.yaml
```
