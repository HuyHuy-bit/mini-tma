# Mini-TMA on tiny-gpu

**Question:** which data-loading jobs are worth dedicated hardware, and which should stay in software?

Recent NVIDIA GPUs have a Tensor Memory Accelerator (TMA), a hardware engine that copies tiles of data from global memory into shared memory so the threads don't have to. Existing studies measure TMA on fixed commercial chips, where it can't be changed or removed. Here we add a small TMA-style engine (mini-TMA) to an open-source SystemVerilog GPU, [tiny-gpu](https://github.com/adam-maj/tiny-gpu), and compare it with software copies on the same hardware, in simulated cycles and synthesized area.

We set out to test two hypotheses:
- **H1:** with many threads, software tiling plus double buffering hides most memory latency, but costs extra instructions.
- **H2:** a copy engine wins when few threads share a copy, or when address calculation is expensive.

## What we compare

Every kernel computes the same 16 × 16 matrix multiply. They differ only in how tiles of B reach shared memory.

| Kernel | How it loads B |
| --- | --- |
| A′ | No tiling: every operand comes straight from global memory |
| B | Software tiling: the lanes copy each 4 × 4 tile into shared memory |
| C | B plus software double buffering: load the next tile while computing on the current one |
| D | Mini-TMA: one `TMA.LD` replaces B's copy loop, then the core waits for it |
| E | Mini-TMA plus double buffering: the engine copies the next tile while the core computes |

Each kernel runs with added memory latency (`MEM_LATENCY`) and limited bandwidth (`MEM_BW`), with 1 or 2 warps per core and 2, 4 or 8 lanes per block. Every run's final memory is checked against a Python reference model. A naive kernel (A) is also measured; it is 2–3× slower and is left out below.

## Results

![Cycles for kernels A′ to E across five memory settings, at one and two warps per core](paper/figures/fig1_dram_sweep_b4.png)

*4 lanes per block. default = no added latency and full bandwidth; L = `MEM_LATENCY` in cycles; BW = `MEM_BW` in requests per cycle. Lower is better.*

**In short:** copying tiles in hardware pays off when memory is slow and when few threads share each copy. Software double buffering can hide latency too, but it pays for it in instructions; the engine hides latency without that cost.

1. **The engine with double buffering (E) is the fastest tiled kernel in every configuration we ran.** At 4 lanes and 1 warp it is 12.1% faster than the best software-tiled kernel with ideal memory, and 8.9% faster with slow memory (`L32 BW0.25`).
   *What it means:* removing the copy instructions and overlapping the copy with compute both help, at every memory speed.
2. **Its lead grows when fewer lanes share each copy:** 24–32% over the best software-tiled kernel at 2 lanes per block, 8–12% at 8 lanes ([thread sweep](paper/figures/fig3_h2_threads_sweep.png)).
   *What it means:* with fewer lanes, each lane copies more words, so software copying costs more instructions. This supports the few-threads half of H2.
3. **Software double buffering (C) helps only under heavy memory pressure.** At 4 lanes and 1 warp it beats plain tiling only in the two bandwidth-limited settings. With `L32 BW0.25` it even beats the waiting engine kernel D (40,618 cycles, against 43,791 for B and 43,355 for D). At 2 lanes it loses to B everywhere.
   *What it means:* H1 holds only partly. Software does hide latency, but at an instruction cost the engine avoids: E beats C by 8.9–15.0% at 4 lanes.
4. **With ideal memory, skipping tiling (A′) is fastest** at 2 and 4 lanes per block. Once latency is added, E beats every other kernel.
   *What it means:* staging tiles only pays off when memory is the bottleneck. With free memory it is pure overhead.
5. **A second warp per core hides the engine's waits,** just as it hides load waits. D's time stalled on the engine falls from 20.8% to <0.1%, and D gets 22.7% faster with slow memory (43,355 to 33,522 cycles).
   *What it means:* a copy engine and warp switching work together.
6. **Double buffering makes a fixed per-copy setup cost matter far less.** With ideal memory (4 lanes, 1 warp), D stays ahead of B up to 74 setup cycles per copy, and E up to 533.
   *What it means:* overlapping copies with compute absorbs the engine's startup cost.
7. **Cost:** with a flat 4-channel controller arbiter, adding the engine plus scoreboard added 4.2% cell area (622,238 vs. 597,014 µm²) and dropped the clock estimate from 228 to 156 MHz (`tma_sb_w1`). Partitioning the memory controller into independent per-channel slices recovers pre-route timing to 220 MHz at 1 warp (165 MHz at 2 warps) while cutting cell area to 594,824 µm² (`−0.4%` vs. pre-TMA `shared64`), beating pre-TMA `shared64` software double buffering in wall-clock time (`167.8` vs. `178.1 µs` at `L32 BW0.25`, down from `235.5 µs` flat).
   *What it means:* partitioning arbitration by channel eliminates the crossbar bottleneck and pays for the engine's area overhead.

## Limits

- The core has no pipeline, so each instruction takes about a dozen cycles. Removing instructions is worth more here than on a real GPU.
- Each warp can have only one global load in flight. There is no cache, and each of the 4 memory channels holds one request until its data returns. At `MEM_LATENCY=32` that caps throughput at 0.125 requests per cycle, so the 0.25 bandwidth limit in "L32 BW0.25" never binds.
- There is one workload, with regular 4 × 4 tiles. Expensive address calculation (gathers, strided tiles), the other half of H2, is not tested.
- Synthesis results are pre-route estimates.

## Run it

You need sv2v v0.0.13 and Icarus Verilog 12 on your PATH. From the repository root:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install cocotb==1.9.2
make test                                        # every test, 1 warp
MEM_LATENCY=32 MEM_BW=0.25 make test_matmul16_tma_db WARPS_PER_CORE=2
```

Each run checks its output against the reference model and prints its cycles, instruction count and stall breakdown.

| Option | Default | What it changes |
| --- | --- | --- |
| `WARPS_PER_CORE` | 1 | Blocks resident per core (1 or 2) |
| `THREADS_PER_BLOCK` | 4 | Lanes per block (2, 4 or 8 for the 16 × 16 matmul kernels) |
| `TMA_SETUP_CYCLES` | 0 | Extra cycles before each copy starts |
| `MEM_LATENCY` | 0 | Cycles before memory answers a request (environment variable) |
| `MEM_BW` | 1 per channel per cycle | Requests per cycle across all channels (environment variable) |

To redraw the figures from the recorded measurements in `analysis/data/`:

```sh
python -m pip install matplotlib numpy
python analysis/plot_paper.py                    # writes paper/figures/
```

## More detail

- [Architecture, ISA and synthesis](docs/architecture.md): the GPU, the engine, warp switching, the scoreboard, and area and clock results ([mini-TMA draw.io diagram](docs/images/tma.drawio)).
- [Verification and full results](docs/verification.md): every kernel listing, all result tables, the setup sweep, and how to read a trace.
