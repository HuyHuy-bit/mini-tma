# Mini-TMA on tiny-gpu

## Problem

**Which data-loading jobs justify dedicated TMA hardware, and which can stay in software?** Commercial GPU studies evaluate fixed silicon where the engine, thread hierarchy, and setup cost cannot be changed. Here we integrate a parameterized **mini-TMA** engine (`TMA.CFG`, `TMA.LD`, `TMA.WAIT`) into an open-source SystemVerilog GPU ([tiny-gpu](https://github.com/adam-maj/tiny-gpu), extended to 16-bit data/addresses across 2 cores with decoupled shared memory, 1-deep scoreboarded non-blocking `LDR`, 1–2 resident warps, and channel-partitioned arbitration) and compare software vs. hardware tile movement in cycle-exact simulation and `sky130A` ASIC synthesis:

- **H1:** With non-blocking loads and double buffering, software hides most DRAM latency, but pays extra instructions and registers for address arithmetic.
- **H2:** Dedicated tile-copy hardware wins widest when fewer threads share each copy or when addressing is complex.

| Kernel | Tile loading strategy |
| --- | --- |
| **A′** | No shared staging: every operand read directly from global memory |
| **B** | Software tiled: lanes cooperatively load each `4 × 4` tile (`LDR` + `STS`) |
| **C** | Software double-buffered: overlaps non-blocking `LDR` prefetches across two shared buffers |
| **D** | Synchronous mini-TMA: one `TMA.LD` replaces B's copy loop, followed by `TMA.WAIT #0` |
| **E** | Double-buffered mini-TMA: queues the next tile's `TMA.LD` while computing (`TMA.WAIT #1`) |

![Mini-TMA and tiny-gpu RTL architecture](paper/figures/fig0_mini_tma_rtl.png)

## Results

### 1. DRAM Latency/Bandwidth Sweep & Overlap vs. Instructions (`16 × 16` MatMul, 4 lanes/block)

![DRAM sweep across 1 and 2 warps per core](paper/figures/fig1_dram_sweep_b4.png)

- **Asynchronous overlap beats instruction removal alone:** At 1 warp under the most constrained DRAM (`L32 BW0.25`), software double buffering **C** (`40,618` cycles) beats synchronous TMA **D** (`43,355` cycles).
- **Double-buffered TMA (E) wins across all settings:** By eliminating 976 copy/address instructions while overlapping transfers, **E** cuts cycles vs. **C** by **8.9–14.5%** at 1 warp and **13.6–15.0%** at 2 warps (even when warp switching drops software stalls to `0.0–2.6%`). With ideal `default` memory, un-staged **A′** remains fastest; staging pays off once DRAM latency or bandwidth limits execution.

![Active vs. global and TMA stall breakdown](paper/figures/fig2_stall_breakdown.png)

- **Stall breakdown (`L32 BW0.25`, 1 warp):** **C** roughly halves global stalls (`19.3% → 10.6%`), while **E** drops TMA stalls from `20.8%` (**D**) to `5.4%` (`<0.1%` at 2 warps via stall-parked warp handoff).

### 2. Block-Width Scaling (`THREADS_PER_BLOCK ∈ {2, 4, 8}`, H2)

![Block-width scaling across 2, 4, and 8 threads per block](paper/figures/fig3_h2_threads_sweep.png)

- Shrinking block width forces software lanes to serialize more tile words (`3,000 → 6,336 → 14,880` instructions in **B**), so **E**'s reduction over best software `min(B, C)` grows from **7.7–8.8%** at 8 lanes/block (`1w`) to **24.2–31.9%** at 2 lanes/block.

### 3. Per-Copy Setup Overhead Sensitivity (`TMA_SETUP_CYCLES`)

![Setup overhead sweep and exact bisection boundaries](paper/figures/fig4_setup_crossover.png)

- **E** tolerates **494–654** setup cycles at 1 warp (**817 to >1,024** at 2 warps, with exact `0–241` and `0–307` cycle zero-slope ceilings under `default` DRAM for **D** and **E**), absorbing **2.9–5.8×** Hopper's `~170`-cycle end-to-end TMA gap before crossing software double buffering.

### 4. Sky130A Area, Timing, and Wall-Clock Time (Crossbar Co-Design)

![Sky130A cell area, pre-route frequency, and wall-clock time](paper/figures/fig5_sky130_area_fmax.png)

- With a flat 4-channel arbiter, mini-TMA + scoreboard degrades pre-route clock (`228.1 → 156.2 MHz` at 1w; `135.7 MHz` at 2w), making flat **E** slower in wall-clock time (`235.5 µs` 1w; `243.4 µs` 2w) than matched no-TMA **C** controls (`178.1 µs` 1w; `233.0 µs` 2w).
- Partitioning arbitration into independent per-channel slices removes the controller from the critical path, recovering **220.5 MHz** (1w, `594,824 µm²`, `−0.4%` vs. pre-TMA `shared64`) and **165.3 MHz** (2w, `770,757 µm²`, `+9.2%` vs. the `706,020 µm²` 2w no-TMA control), delivering true wall-clock speedups of **5.8%** at 1 warp (`167.8` vs. `178.1 µs`) and **14.6%** at 2 warps (`199.0` vs. `233.0 µs`).

### 5. Multi-Workload Generalization (Cycle-Exact Verilator)

![Multi-workload E speedup and setup crossover](paper/figures/fig6_multi_workload.png)

- Evaluated via [sim/verilator_runner.cpp](sim/verilator_runner.cpp) (**0-cycle difference** across all 14 `16 × 16` checks vs. Icarus Verilog) across `matmul32` (`32 × 32` GEMM), `conv2d` (`8`-ch `3 × 3` over `18 × 18`, stride `18`), and zero-MAC `transpose32` (`32 × 32`):
  - **Cycle reduction (`E` vs. best SW):** `11.8–15.8%` on `matmul32`, `4.7–18.6%` on `conv2d`, and `6.8–27.3%` on `transpose32`.
  - **Setup crossover (`E` vs. best SW):** `645–1,001` cycles on `matmul32` and `585–842` on `conv2d`, narrowing to `192–379` on zero-MAC `transpose32` where no arithmetic hides copy latency (all remaining above Hopper's `~170`-cycle reference).

## Reproducing & Docs

- **Architecture, ISA, & Synthesis:** [docs/architecture.md](docs/architecture.md) · [tma.drawio](docs/images/tma.drawio)
- **Full Tables & Kernel Listings:** [docs/verification.md](docs/verification.md)
- **Quick commands:** `make test` (Icarus + cocotb), `make verilator-check` (14 Verilator vs. Icarus checks), `python3 kernels/test_workloads.py`, `.venv/bin/python sim/sweep_workloads.py`, `python3 analysis/plot_paper.py`.
