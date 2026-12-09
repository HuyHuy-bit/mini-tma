# Mini-TMA on tiny-gpu

This repository adds a small hardware tile-copy engine, mini-TMA (`TMA.CFG`, `TMA.LD`, `TMA.WAIT`), to [tiny-gpu](https://github.com/adam-maj/tiny-gpu) and measures when it beats loading tiles in software. The GPU is widened to 16 bits and given what a fair software baseline needs: 64 words of shared memory per core, a scoreboarded non-blocking `LDR`, and switching between two resident warps. Every result comes from cycle-exact simulation checked against an ISA golden model, plus sky130A synthesis.

We test two hypotheses:

- H1: with non-blocking loads, software tiling and double buffering hide most memory latency, but pay for it in copy and address instructions.
- H2: a hardware copy engine helps most when few threads share each tile copy.

Each workload has five kernels that differ in one mechanism at a time:

| Kernel | Tile loading |
| --- | --- |
| A′ | No shared-memory staging; every operand comes from global memory |
| B | Lanes copy each `4 × 4` tile with `LDR` + `STS`, then compute |
| C | B over two buffers, prefetching the next tile with non-blocking `LDR` |
| D | One `TMA.LD` replaces B's copy loop, followed by `TMA.WAIT #0` |
| E | D over two buffers; `TMA.WAIT #1` lets the next copy run during compute |

![Mini-TMA and tiny-gpu RTL architecture](paper/figures/fig0_mini_tma_rtl.png)

## Results

### DRAM latency and bandwidth (16 × 16 matmul, 4 lanes per block)

![DRAM sweep across 1 and 2 warps per core](paper/figures/fig1_dram_sweep_b4.png)

Under the slowest DRAM setting (32-cycle latency, 0.25 requests per cycle, one warp), software double buffering C takes 40,618 cycles and beats synchronous TMA D at 43,355. Double-buffered TMA E beats both at 37,003. E is the fastest tiled kernel in every setting, 8.9 to 14.0% ahead of the best software kernel at one warp and 12.5 to 13.6% at two. With ideal memory, A′ is fastest because staging is pure overhead when loads return at once.

![Active vs. global and TMA stall breakdown](paper/figures/fig2_stall_breakdown.png)

At that slowest setting and one warp, C cuts B's global-memory stall from 19.3% to 10.6% of core time, and E cuts D's TMA stall from 20.8% to 5.4%. With two lanes per block, the software kernels spend nearly all their time issuing instructions.

### Block width (H2)

![Block-width scaling across 2, 4, and 8 threads per block](paper/figures/fig3_h2_threads_sweep.png)

The 16-word tile is shared by 8, 4 or 2 lanes, so B's dynamic instruction count grows from 3,000 to 6,336 to 14,880 while E still issues one `TMA.LD` per tile. E's lead over the best software kernel grows from 7.7 to 8.8% at 8 lanes to 24.2 to 31.9% at 2 lanes (one warp).

### Per-copy setup cost

![Setup overhead sweep and exact bisection boundaries](paper/figures/fig4_setup_crossover.png)

At 4 lanes, E stays ahead of the best software kernel up to 494 to 533 setup cycles per copy at one warp and 817 to 986 at two. D falls behind after 74 cycles at one warp with ideal memory, and loses even at zero setup under the slowest DRAM. Hopper's measured TMA overhead is about 170 cycles, though that is end-to-end latency on a pipelined SM and not directly comparable.

### Synthesis (sky130A, pre-route)

![Sky130A cell area, pre-route frequency, and wall-clock time](paper/figures/fig5_sky130_area_fmax.png)

With the original four-channel arbiter, which grants channels in a chain, adding the engine's memory ports moved the critical path into the memory controller and cut the typical-corner clock from 228.1 to 156.2 MHz. Arbitrating each channel separately restored 220.5 MHz. Against matched builds without the engine, mini-TMA adds 11.9% cell area and lowers the clock 5.0% at one warp, so E's wall-clock gain shrinks to 4.1 to 7.5%. At two warps it adds 9.2% area at the same clock and cuts wall-clock time by 13.5 to 14.6%.

### Other workloads (Verilator)

![Multi-workload E speedup and setup crossover](paper/figures/fig6_multi_workload.png)

A Verilator model of the same RTL ([sim/verilator_runner.cpp](sim/verilator_runner.cpp)) matches Icarus to the cycle on 14 reference runs. Against the best software kernel, E cuts cycles by 11.8 to 15.8% on a 32 × 32 matmul, 4.7 to 18.6% on an 8-channel 3 × 3 convolution, and 6.8 to 27.3% on a 32 × 32 transpose. Its setup-cost boundary is 645 to 1,001 cycles on the matmul and 585 to 842 on the convolution, and drops to 192 to 379 on the transpose, which has no arithmetic to hide a copy behind.

## Reproducing

Put `.venv/bin` on `PATH` (the Makefile calls `cocotb-config`).

- `make test`: Icarus and cocotb unit and kernel tests.
- `make verilator-check`: the 14 Verilator runs that must match Icarus.
- `python sim/sweep_workloads.py`: the multi-workload sweep and setup bisections.
- `python sim/sweep_matmul16.py 8,2,default 8,2,L8`: rerun the first matmul16 configuration as a check, then add the rest to the grid CSV.
- `python sim/control_notma.py`: run B and C on the no-TMA control build ([synth/notma.patch](synth/notma.patch)).
- `python3 analysis/plot_paper.py`: the paper's figures.

Synthesis commands are in [docs/architecture.md](docs/architecture.md), and test details, full result tables and kernel listings are in [docs/verification.md](docs/verification.md).
