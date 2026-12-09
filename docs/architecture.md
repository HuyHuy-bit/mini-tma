# GPU architecture and ISA

The default GPU has two cores with four lanes each. A core holds `WARPS_PER_CORE` resident blocks (`1` by default, or any power of two that fits in shared memory). All enabled lanes of the active warp execute the same 16-bit instruction on their own registers. The warps of a core share its per-lane ALUs, its fetcher and decoder, its shared memory and its mini-TMA engine. [Top-level wiring](../src/gpu.sv) · [Core](../src/core.sv)

## Launch and memory

Load program and data memory, write the total thread count through the device control port, then hold `start` high until `done`. The dispatcher assigns blocks to free warp slots and tells each core how many lanes are enabled in the last block. Reset before each new launch. [Dispatcher](../src/dispatch.sv)

| External memory | Default capacity | Channels | Consumers |
| --- | --- | --- | --- |
| Program | 256 × 16-bit instructions | 1 read | One fetcher per core (`WRITE_ENABLE=0`) |
| Data | 65,536 × 16-bit values | 4 read/write | One LSU per warp and lane (`0..NUM_LSUS-1`), then the mini-TMA engine's 4 read ports per core (`NUM_LSUS..`: consumers 8 to 15 at 1 warp, 16 to 23 at 2 warps) |

`DATA_MEM_DATA_BITS` sets the width of data words, registers, block IDs and the launch thread count, and `DATA_MEM_ADDR_BITS` sets the data address width. Both default to 16. Instructions are 16 bits wide, with an 8-bit PC and 8-bit immediates. [Top-level parameters](../src/gpu.sv)

The controllers connect directly to external memory. Each channel slice `ch` works on its own and arbitrates only the consumers mapped to it (`consumer_idx % NUM_CHANNELS == ch`) through a balanced binary priority tree: the lowest consumer index wins, and a consumer's read goes before its write. No combinational chain crosses channels. With 4 data channels (`B_T=4`), each channel serves 4 consumers at 1 warp (2 LSUs and 2 TMA ports) or 6 at 2 warps (4 LSUs and 2 TMA ports), and the 1-channel program memory controller serves 2 fetchers. A channel waits for its memory response and holds it until the consumer drops valid. The upstream overview below shows four example cores and a proposed cache; the current RTL instantiates two cores by default and has no cache. [Memory controller](../src/controller.sv)

### Non-blocking global `LDR` and scoreboard

Each warp has a 1-deep scoreboard (`pending_load`, `pending_rd`) and one LSU per lane that handles only global memory (`lsu.sv`). A global `LDR` starts its LSU request in `REQUEST`, and the warp continues through `WAIT`, `EXECUTE` and `UPDATE` without blocking. When all enabled lanes have their data, the LSU writes it back through the register file's single write port, yielding for one cycle if the active warp is doing a synchronous `UPDATE` write. A later instruction stalls in `REQUEST` if it reads or writes `pending_rd` (a RAW or WAW hazard), or if it is a global `LDR`, global `STR` or `RET` while any lane's LSU or bridge `ready` signal is still busy. [LSU](../src/lsu.sv) · [Register file](../src/registers.sv)

### Shared memory

Each core has 64 16-bit words by default (`SHARED_MEM_ADDR_BITS = 6`), split equally among the `WARPS_PER_CORE` slots (64 words at 1 warp, 32 at 2 warps). `LDS` and `STS` bypass the global LSU and access the active warp's partition of `shared_memory` directly, so they can run while a global `LDR` is in flight. `LDS` reads combinationally, latches `shared_out` in `EXECUTE` and writes the register file in `UPDATE`. `STS` writes at the `EXECUTE` clock edge through a per-lane 2:1 arbiter that gives the lane priority over the mini-TMA engine. Every `LDS` and `STS` spends one mandatory cycle in `WAIT`. Each block must initialize the words it reads, and lanes that store to the same word in one instruction must store the same value. [Shared memory](../src/shared_memory.sv)

### Mini-TMA engine

Each core has one engine that copies a rows × cols tile from global memory into the issuing warp's shared-memory partition (`TMA.CFG`, `TMA.LD`, `TMA.WAIT`). Its `THREADS_PER_BLOCK` read-only ports sit behind the same registered bridge as the LSUs, at the lowest fixed priority on `data_memory_controller`. Returned words enter shared memory through lane `i`'s write port, behind the 2:1 arbiter where the lane wins. Lane 0's registers supply the `TMA.LD` operands. When `WARPS > 1`, the destination pointer is masked to `SHARED_OFFSET_BITS = SHARED_MEM_ADDR_BITS - $clog2(WARPS)` at issue, so a copy cannot wrap into another warp's partition.

Each warp has its own 8-bit `(rows, cols, stride)` descriptor and an `in_flight` counter (at most 2 copies per warp), and the warps share one in-order FIFO of `2 * WARPS` entries. Only the head copy runs, so copies complete in order. A per-warp `warp_reset` clears a finished slot's descriptor and wait flags without a global reset. `TMA.WAIT #n` stalls until at most `n` of the active warp's copies are queued or running; `TMA.LD` stalls while the warp's quota is full; `TMA.CFG` and `RET` stall until all of the warp's copies drain. `TMA_SETUP_CYCLES` (default 0) delays each copy's first word. Zero-sized copies write nothing, `TMA.CFG` ignores `f >= 3`, and global addresses wrap at their width without error.

The golden model rejects kernels that break the remaining rules: `TMA.CFG` during a copy, `TMA.LD` before all three fields are set, a copy that overflows the warp's shared partition, touching destination words before the covering `TMA.WAIT`, storing to a pending copy's source, and reaching `RET` without `TMA.WAIT #0`. [Engine](../src/tma.sv) · [Mini-TMA block diagram](images/tma.drawio)

![Upstream GPU overview showing a proposed cache and four example cores](images/gpu.png)

## Instruction execution

![Upstream core diagram showing the scheduler and per-lane execution units](images/core.png)

The diagram predates shared memory, the scoreboarded `LDR` and multiple warps. In the current RTL, `LDS` and `STS` access the active warp's partition of `shared_memory` directly, `lsu` handles only global memory, and each warp has a single `pc` unit on lane `THREADS_PER_BLOCK - 1`.

| Scheduler state | Work |
| --- | --- |
| FETCH | Read the instruction at the active warp's PC through the program memory controller. |
| DECODE | Latch register addresses, immediate, branch mask, and control signals. If `WARPS_PER_CORE > 1`, save the fetched instruction and resume either `REQUEST` (if parked in `REQUEST`) or `EXECUTE` (if parked in `WAIT`). |
| REQUEST | Read register operands. If a scoreboard or global-LSU hazard (`pre_stall`) holds and another warp is runnable (`WARPS_PER_CORE > 1`), park the warp and switch; otherwise hold in `REQUEST` until `pre_stall` clears, then start global `LDR`/`STR` or `DIV`. |
| WAIT | Spend one cycle here for every instruction. Stay until `DIV`, blocking global `STR`, and engine stalls (`tma_stall`) finish; if another warp is runnable on a `STR` or TMA stall, park the warp and switch. Non-blocking global `LDR` and `LDS`/`STS` do not stall in `WAIT`. |
| EXECUTE | Compute the arithmetic result or comparison flags, latch `shared_out` for `LDS` or write shared memory for `STS`, commit `TMA.CFG`/`TMA.LD`, and compute the warp's candidate next PC. |
| UPDATE | Write synchronous results (`ALU`, `LDS`, `CONST`) or comparison flags, clear `STR` LSU state, and advance the warp's PC (or mark the warp done on `RET`). |

Each warp's `pc` instance is tied to lane `THREADS_PER_BLOCK - 1`, so branches must converge. If that last lane is disabled in a partial block, the PC does not advance and the block can hang. All kernel tests use full blocks. [Scheduler](../src/scheduler.sv) · [PC](../src/pc.sv)

![Per-thread execution path](images/thread.png)

## ISA

![Instruction encodings](images/isa.png)

Each lane in each warp has thirteen writable 16-bit registers (`R0` to `R12`). The other three supply `%blockIdx` (R13), `%blockDim` (R14) and `%threadIdx` (R15), so a kernel computes its global thread index as `%blockIdx * %blockDim + %threadIdx`. [Register file](../src/registers.sv)

| Instruction | Operation |
| --- | --- |
| `NOP` | Advance to the next instruction. |
| `ADD`, `SUB`, `MUL`, `DIV` | Operate on two registers and write the low 16 bits of the result to the destination. |
| `LDR Rd, Rs` | Start a non-blocking global load from the address in `Rs`; stalls only on register use/overwrite (`Rd`) or a second global memory instruction while busy. |
| `STR Rs, Rt` | Store the value in `Rt` to global memory at the address in `Rs` (blocks in `WAIT` until acknowledged). |
| `LDS Rd, Rs` | Load a value from the warp's shared-memory partition using the low bits of `Rs` (1 cycle in `WAIT`). |
| `STS Rs, Rt` | Store the value in `Rt` into the warp's shared-memory partition (1 cycle in `WAIT`). |
| `TMA.CFG #f, #imm` | Set a copy descriptor field: `f=0` rows, `f=1` cols, `f=2` global row stride. |
| `TMA.LD Rs, Rt` | Queue a copy of the configured tile from global address `Rs` to shared address `Rt`. |
| `TMA.WAIT #n` | Stall until at most `n` of the warp's copies are queued or running. |
| `CONST Rd, #imm` | Write a zero-extended 8-bit immediate. Build larger constants with `MUL` and `ADD`. |
| `CMP Rs, Rt` | Set the three per-lane condition bits used by a later branch. |
| `BRnzp #target` | Jump to an absolute instruction address when any selected condition bit is set. |
| `RET` | Complete the current block (waits for any pending global `LDR` or TMA copies). |

The ALU compares unsigned operands only for equality: unequal operands set `N=1` (`100`) in either order, equal operands set `Z=1` (`010`), and `P` is always 0. Matrix loops count up until a counter equals its limit, so they never need less-than. [ALU](../src/alu.sv) · [PC](../src/pc.sv)

The unsigned restoring divider loads its operands on the first `WAIT` edge and computes one quotient bit per cycle, so a 16-bit divide adds 17 cycles beyond the mandatory `WAIT` cycle. Division by zero returns `0xFFFF`. [ALU](../src/alu.sv)

## Synthesis

The GPU logic is synthesized for sky130A (`sky130_fd_sc_hd`, open_pdks `8afc8346`) with LibreLane v3.0.16 and [synth/config.yaml](../synth/config.yaml): Yosys `AREA 3`, a 20 ns clock and pre-route timing. Nothing is placed or routed. Program and data memory live in the testbench and are not counted.

| Design | Cell area | Typical corner (tt, 25 °C, 1.80 V) | Slow corner (ss, 100 °C, 1.60 V) |
| --- | ---: | ---: | ---: |
| 16-bit, 2 warps, shared mem, scoreboard, mini-TMA (banked) | 770,757 µm² | 165 MHz | 79 MHz |
| 16-bit, 2 warps, shared mem, scoreboard, mini-TMA (flat) | 829,310 µm² | 136 MHz | 66 MHz |
| 16-bit, 2 warps, shared mem, scoreboard, no TMA (banked) | 706,020 µm² | 163 MHz | 78 MHz |
| 16-bit, 1 warp, shared mem, scoreboard, mini-TMA (banked) | 594,824 µm² | 220 MHz | 114 MHz |
| 16-bit, 1 warp, shared mem, scoreboard, mini-TMA (flat) | 622,238 µm² | 156 MHz | 77 MHz |
| 16-bit, 1 warp, shared mem, scoreboard, no TMA (banked) | 531,472 µm² | 232 MHz | 117 MHz |
| 16-bit, iterative divider, 64-word shared memory per core (pre-TMA) | 597,014 µm² | 228 MHz | 111 MHz |
| 16-bit, iterative divider, no shared memory | 346,693 µm² | 226 MHz | 110 MHz |
| 16-bit, single-cycle divider | 412,514 µm² | 62 MHz | 32 MHz |
| 8-bit upstream RTL | 168,417 µm² | 168 MHz | 86 MHz |

Frequency is 1000 / (clock period − worst flip-flop-to-flip-flop setup slack), in ns. These are pre-route estimates with an ideal clock and no wire parasitics, so they still need routed timing checks. The 8-bit row was synthesized at 6.7 ns; the clock period does not change the `AREA 3` netlist.

The first mini-TMA builds used the upstream controller, which claims the four channels in a chain (`claimed[0..4]`) across all 16 or 24 consumers. Mini-TMA and the scoreboard then added 25,224 µm² (+4.2%, 7,531 flops) over `shared64`, and the worst flop-to-flop path ran from the LSU bridge into the `data_memory_controller` arbiter: `6.40 ns` tt (156.2 MHz) at 1 warp and `7.37 ns` (135.7 MHz) at 2 warps. Splitting `data_memory_controller` into `NUM_CHANNELS` independent slices took it off the critical path and cut cell area by 27,414 µm² (−4.4%) at 1 warp and 58,554 µm² (−7.1%) at 2 warps. The 1-warp build, at 594,824 µm² and 7,505 flops, is then 2,190 µm² smaller than pre-TMA `shared64`. Pre-route frequency recovered to 220.5 MHz at 1 warp (critical path at `core_state[2]`, `4.54 ns` tt) and 165.3 MHz at 2 warps (`active_warp[0]`, `6.05 ns`).

The no-TMA controls are the banked builds with the engine and its controller ports removed ([synth/notma.patch](../synth/notma.patch)); nothing else changes, and B and C take the same cycles on them as on the TMA builds. At 2 warps the control has 706,020 µm², 71,799 cells, 10,003 flops and 163.4 MHz tt, so the engine adds 64,737 µm² (+9.2%) at the same clock (165.3 MHz). E's wall-clock time at `L32 BW0.25` falls from 233.0 µs for the control's best software kernel to 199.0 µs (−14.6%); with the flat arbiter it was 243.4 µs (+4.5%). At 1 warp the control has 531,472 µm², 57,396 cells, 6,543 flops and 232.0 MHz tt. The engine adds 63,352 µm² (+11.9%) and 962 flops and lowers the clock to 220.5 MHz (−5.0%), so E's wall-clock gain over the control is 7.5% at `default` (152.6 to 141.2 µs) and 4.1% at `L32 BW0.25` (175.1 to 167.8 µs).

```sh
make compile
docker run --rm --user "$(id -u):$(id -g)" -e HOME="$HOME" -v "$HOME:$HOME" -w "$PWD" \
  ghcr.io/librelane/librelane@sha256:02d50f259d483979e126ef188a50f5b61e1d285b9d538312f280b087439b0302 \
  librelane --pdk-root "$HOME/.ciel" --pdk sky130A --to OpenROAD.STAPrePNR synth/config.yaml
```

For a no-TMA control, run `make build/gpu_notma.v` and pass [synth/config_notma.yaml](../synth/config_notma.yaml) instead. Both configs synthesize the default `WARPS_PER_CORE = 1`; for a 2-warp build, change that parameter default in `src/gpu.sv` before compiling.
