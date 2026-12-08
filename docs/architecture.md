# GPU architecture and ISA

The default GPU has two cores with four lanes each. A core holds `WARPS_PER_CORE` resident blocks (`1` by default, or any power of two that fits shared memory). All enabled lanes in the active warp execute the same 16-bit instruction on their own registers, while ALUs, fetcher, decoder, shared memory, and the mini-TMA engine are shared per core. [Top-level wiring](../src/gpu.sv) · [Core](../src/core.sv)

## Launch and memory

Load program and data memory, write the total thread count through the device control port, then hold `start` high until `done`. The dispatcher assigns blocks to available warp slots and supplies the number of enabled lanes in the last block. Reset before a new launch. [Dispatcher](../src/dispatch.sv)

| External memory | Default capacity | Channels | Consumers |
| --- | --- | --- | --- |
| Program | 256 × 16-bit instructions | 1 read | One fetcher per core (`WRITE_ENABLE=0`) |
| Data | 65,536 × 16-bit values | 4 read/write | One LSU per warp and lane (`0..NUM_LSUS-1`), plus the mini-TMA engine's 4 read ports per core (`NUM_LSUS..`, consumers 8–15 at 1 warp, 16–23 at 2 warps) |

`DATA_MEM_DATA_BITS` sets the width of data words, registers, block IDs, and the launch thread count. `DATA_MEM_ADDR_BITS` sets the data address width. Both default to 16. Instructions are 16 bits wide, with an 8-bit PC and 8-bit immediates. [Top-level parameters](../src/gpu.sv)

The controllers connect directly to external memory. Each channel slice `ch` operates independently and arbitrates only consumers mapped to that channel (`consumer_idx % NUM_CHANNELS == ch`) through a local balanced binary priority tree (lowest consumer index wins, reads before writes on the same consumer), eliminating cross-channel combinational daisy-chains. At 4 data channels (`B_T=4`), each channel serves 4 consumers at 1 warp (2 LSUs + 2 TMA ports) or 6 at 2 warps (4 LSUs + 2 TMA ports), while the 1-channel program memory controller serves 2 fetchers. Each channel waits for its memory response and holds the response until the consumer drops valid. The original overview below shows four illustrative cores and a proposed cache. The current RTL instantiates two cores by default and has no cache. [Memory controller](../src/controller.sv)

**Non-blocking global `LDR` and scoreboard.** Each warp has a 1-deep scoreboard (`pending_load`, `pending_rd`) and one global-only LSU per lane (`lsu.sv` handles only global memory). A global `LDR` starts its LSU request in `REQUEST` and lets the warp continue immediately through `WAIT`, `EXECUTE`, and `UPDATE` without blocking. When all enabled lanes finish, the LSU writes back asynchronously over the register file's single write port (yielding one cycle if the active warp is performing a synchronous `UPDATE` register write). A subsequent instruction stalls in `REQUEST` if it reads or writes `pending_rd` (RAW or WAW hazard), or if it is a global `LDR`, global `STR`, or `RET` while any lane's LSU or bridge `ready` signal is still busy. [LSU](../src/lsu.sv) · [Register file](../src/registers.sv)

**Shared memory.** Each core has 64 words of 16-bit storage by default (`SHARED_MEM_ADDR_BITS = 6`), partitioned equally across `WARPS_PER_CORE` slots (64 words at 1 warp, 32 words at 2 warps). `LDS` and `STS` are decoupled from the global LSU and access `shared_memory` directly on the active warp's partition, so they run concurrently with an in-flight global `LDR`. `LDS` reads combinationally, latches `shared_out` in `EXECUTE`, and writes the register file in `UPDATE`; `STS` writes at the `EXECUTE` clock edge through a per-lane 2:1 arbiter with LSU priority over the mini-TMA engine. Every `LDS` and `STS` spends one mandatory cycle in `WAIT`. Each block must initialize the words it reads, and concurrent stores to the same word must agree on the value. [Shared memory](../src/shared_memory.sv)

**Mini-TMA engine.** Each core has one engine that copies a rows × cols tile from global memory to the issuing warp's shared-memory partition (`TMA.CFG`, `TMA.LD`, `TMA.WAIT`). It has `THREADS_PER_BLOCK` read-only ports, wired behind the same registered bridge as the LSUs at lowest fixed priority on `data_memory_controller`, and writes returned words through lane `i`'s shared write port behind the LSU-priority 2:1 arbiter. Lane 0's registers supply `TMA.LD` operands, and on `TMA.LD` issue the destination pointer is masked to `SHARED_OFFSET_BITS = SHARED_MEM_ADDR_BITS - $clog2(WARPS)` when `WARPS > 1` so copies cannot wrap into another warp's shared partition. Each warp has its own 8-bit `(rows, cols, stride)` descriptor and per-warp `in_flight` counter (max 2 copies per warp) sharing one `2 * WARPS`-entry in-order FIFO; per-warp `warp_reset` clears a finished warp slot's descriptor and wait flags without requiring a global reset, and only the head copy runs at a time, so copies complete in order. `TMA.WAIT #n` stalls until at most `n` of the active warp's copies are queued or running, a full per-warp quota stalls `TMA.LD`, and `TMA.CFG` or `RET` stalls until all of that warp's copies drain. `TMA_SETUP_CYCLES` (default 0) delays each copy's first word. Zero-sized copies write nothing, `TMA.CFG` ignores `f >= 3`, and global addresses wrap at their width without error. The golden model rejects kernels that break the remaining rules (`TMA.CFG` during a copy, `TMA.LD` before all three fields are set, overflowing the warp's shared partition, touching destination words before the covering `TMA.WAIT`, storing to a pending copy's source, or reaching `RET` without `TMA.WAIT #0`). [Engine](../src/tma.sv) · [Mini-TMA block diagram](images/tma.drawio)

![Upstream GPU overview showing a proposed cache and four example cores](images/gpu.png)

## Instruction execution

![Upstream core diagram showing the scheduler and per-lane execution units](images/core.png)

The diagram predates shared memory, scoreboarded `LDR`, and multi-warp slots. In the current RTL, `LDS`/`STS` access `shared_memory` directly per active warp, `lsu` handles global memory only, and a single `pc` unit per warp sits on lane `THREADS_PER_BLOCK - 1`.

| Scheduler state | Work |
| --- | --- |
| FETCH | Read the instruction at the active warp's PC through the program memory controller. |
| DECODE | Latch register addresses, immediate, branch mask, and control signals. If `WARPS_PER_CORE > 1`, save the fetched instruction and resume either `REQUEST` (if parked in `REQUEST`) or `EXECUTE` (if parked in `WAIT`). |
| REQUEST | Read register operands. If a scoreboard or global-LSU hazard (`pre_stall`) holds and another warp is runnable (`WARPS_PER_CORE > 1`), park the warp and switch; otherwise hold in `REQUEST` until `pre_stall` clears, then start global `LDR`/`STR` or `DIV`. |
| WAIT | Spend one cycle here for every instruction. Stay until `DIV`, blocking global `STR`, and engine stalls (`tma_stall`) finish; if another warp is runnable on a `STR` or TMA stall, park the warp and switch. Non-blocking global `LDR` and `LDS`/`STS` do not stall in `WAIT`. |
| EXECUTE | Compute the arithmetic result or comparison flags, latch `shared_out` for `LDS` or write shared memory for `STS`, commit `TMA.CFG`/`TMA.LD`, and compute the warp's candidate next PC. |
| UPDATE | Write synchronous results (`ALU`, `LDS`, `CONST`) or comparison flags, clear `STR` LSU state, and advance the warp's PC (or mark the warp done on `RET`). |

Each warp has one `pc` instance tied to lane `THREADS_PER_BLOCK - 1`. Branches must converge. If the last physical lane is disabled in a partial block, its PC unit does not advance, which can prevent forward progress. All kernel tests use full blocks. [Scheduler](../src/scheduler.sv) · [PC](../src/pc.sv)

![Per-thread execution path](images/thread.png)

## ISA

![Instruction encodings](images/isa.png)

Each lane in each warp has thirteen writable 16-bit registers (`R0`–`R12`). The remaining registers supply `%blockIdx` (R13), `%blockDim` (R14), and `%threadIdx` (R15). A kernel can compute a global thread index as `%blockIdx * %blockDim + %threadIdx`. [Register file](../src/registers.sv)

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

**Comparison limitation.** The ALU compares unsigned operands as `(rs != rt)` (`N=1`) and `(rs == rt)` (`Z=1`), with `P=0`. Unequal operands produce `100` in either order, and equal operands produce `010`. Matrix loops increment counters until equality, so they pass without distinguishing less-than from greater-than. [ALU](../src/alu.sv) · [PC](../src/pc.sv)

**Division.** The unsigned restoring divider loads its operands on the first `WAIT` edge and computes one quotient bit per cycle. A 16-bit divide adds 17 cycles beyond the mandatory `WAIT` cycle. Division by zero returns `0xFFFF` at this width. [ALU](../src/alu.sv)

## Synthesis

The GPU logic is synthesized for sky130A (`sky130_fd_sc_hd`, open_pdks `8afc8346`) with LibreLane v3.0.16 and [synth/config.yaml](../synth/config.yaml): Yosys `AREA 3`, a 20 ns clock, and pre-route timing. Nothing is placed or routed. Program and data memory live in the testbench, so they are not counted.

| Design | Cell area | Typical corner (tt, 25 °C, 1.80 V) | Slow corner (ss, 100 °C, 1.60 V) |
| --- | ---: | ---: | ---: |
| 16-bit, 2 warps, shared mem, scoreboard, mini-TMA (banked) | 770,757 µm² | 165 MHz | 79 MHz |
| 16-bit, 2 warps, shared mem, scoreboard, mini-TMA (flat) | 829,310 µm² | 136 MHz | 66 MHz |
| 16-bit, 2 warps, shared mem, scoreboard, no TMA (banked) | 706,020 µm² | 163 MHz | 78 MHz |
| 16-bit, 1 warp, shared mem, scoreboard, mini-TMA (banked) | 594,824 µm² | 220 MHz | 114 MHz |
| 16-bit, 1 warp, shared mem, scoreboard, mini-TMA (flat) | 622,238 µm² | 156 MHz | 77 MHz |
| 16-bit, iterative divider, 64-word shared memory per core (pre-TMA) | 597,014 µm² | 228 MHz | 111 MHz |
| 16-bit, iterative divider, no shared memory | 346,693 µm² | 226 MHz | 110 MHz |
| 16-bit, single-cycle divider | 412,514 µm² | 62 MHz | 32 MHz |
| 8-bit upstream RTL | 168,417 µm² | 168 MHz | 86 MHz |

Frequency is 1000 / (clock period − worst flip-flop-to-flip-flop setup slack), in ns. These are pre-route estimates with an ideal clock and no wire parasitics, and require routed timing checks. The 8-bit row was measured at 6.7 ns; the clock period does not change the `AREA 3` netlist. With the initial flat 4-channel `claimed[0..4]` daisy-chain controller (`16` or `24` consumers), mini-TMA plus the 1-deep scoreboard added 25,224 µm² (+4.2%, 7,531 flops) over `shared64` and shifted the worst flop-to-flop setup path to the LSU bridge → `data_memory_controller` arbiter (`6.40 ns` tt / 156.2 MHz at 1 warp; `7.37 ns` tt / 135.7 MHz at 2 warps). Partitioning `data_memory_controller` into `NUM_CHANNELS` independent per-channel slices removes `data_memory_controller` from the critical path, cutting cell area by 27,414 µm² (−4.4%, to 594,824 µm², 7,505 flops — 2,190 µm² smaller than pre-TMA `shared64`) and 58,554 µm² (−7.1%, to 770,757 µm², 11,119 flops) while recovering pre-route frequency to 220.5 MHz (`core_state[2]` `4.54 ns` tt) at 1 warp and 165.3 MHz (`active_warp[0]` `6.05 ns` tt) at 2 warps. Compared against the matched 2-warp no-TMA banked control (`706,020 µm²`, `71,799` cells, `10,003` flops, `163.4 MHz tt`), banked 2-warp mini-TMA adds `+64,737 µm²` (`+9.2%`) and matches clock speed (`165.3 MHz`), turning flat 2-warp `E`'s wall-clock regression at `L32 BW0.25 tt` (`243.4` vs. `233.0 µs`, `+4.5%`) into a `−14.6%` speedup (`199.0` vs. `233.0 µs`).

```sh
make compile
docker run --rm --user "$(id -u):$(id -g)" -e HOME="$HOME" -v "$HOME:$HOME" -w "$PWD" \
  ghcr.io/librelane/librelane@sha256:02d50f259d483979e126ef188a50f5b61e1d285b9d538312f280b087439b0302 \
  librelane --pdk-root "$HOME/.ciel" --pdk sky130A --to OpenROAD.STAPrePNR synth/config.yaml
```
