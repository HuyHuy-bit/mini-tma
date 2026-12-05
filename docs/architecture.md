# GPU architecture and ISA

The default GPU has two cores with four lanes each. A core runs one block at a time. All enabled lanes in the block execute the same 16-bit instruction on their own registers. [Top-level wiring](../src/gpu.sv) · [Core](../src/core.sv)

## Launch and memory

Load program and data memory, write the total thread count through the device control port, then hold `start` high until `done`. The dispatcher assigns blocks to available cores and supplies the number of enabled lanes in the last block. Reset before a new launch. [Dispatcher](../src/dispatch.sv)

| External memory | Default capacity | Channels | Consumers |
| --- | --- | --- | --- |
| Program | 256 × 16-bit instructions | 1 read | One fetcher per core |
| Data | 65,536 × 16-bit values | 4 read/write | One load-store unit (LSU) per lane, plus the mini-TMA engine's 4 read ports per core (controller consumers 8–15) |

`DATA_MEM_DATA_BITS` sets the width of data words, registers, block IDs, and the launch thread count. `DATA_MEM_ADDR_BITS` sets the data address width. Both default to 16. Instructions are 16 bits wide, with an 8-bit PC and 8-bit immediates. [Top-level parameters](../src/gpu.sv)

The controllers connect directly to external memory. Each channel takes a pending request, waits for the memory response, then holds the response until its consumer drops valid. The original overview below shows four illustrative cores and a proposed cache. The current RTL instantiates two cores by default and has no cache. [Memory controller](../src/controller.sv)

**Shared memory.** Each core has 64 words of 16-bit storage by default, with one read port and one write port per lane. The read port goes straight to the lane's LSU. The write port is shared with the mini-TMA engine, with LSU priority. `SHARED_MEM_ADDR_BITS` sets the address width. The LSU takes the low address bits independently for each memory. For example, with 4 global and 6 shared address bits, Rs = 0x3D selects global word 13 for `LDR` and shared word 61 for `LDS`. Each block must initialize the words it reads. Concurrent stores to the same word must agree on the value. [Shared memory](../src/shared_memory.sv) · [LSU](../src/lsu.sv)

**Mini-TMA engine.** Each core has one engine that copies a rows × cols tile from global memory to shared memory (`TMA.CFG`, `TMA.LD`, `TMA.WAIT`). It has `THREADS_PER_BLOCK` ports. Port `i` issues a global read as data controller consumer `NUM_CORES * THREADS_PER_BLOCK + core * THREADS_PER_BLOCK + i` (8-15 by default), through the same registered bridge as the LSUs, then writes the word to shared memory through lane `i`'s write port. A per-lane 2:1 arbiter gives that port to the LSU whenever it writes. Lane 0's registers supply `TMA.LD` operands. A 2-entry FIFO queues copies and the head runs alone, so copies complete in order. `TMA.WAIT #n` stalls until at most n copies are queued or running, and a full FIFO stalls `TMA.LD`. The scheduler stays in WAIT while the engine's stall is high. `TMA_SETUP_CYCLES` (default 0) delays each copy's first word. `TMA.CFG` and `RET` also stall until no copy is queued or running, so a new descriptor cannot reshape a queued copy and a block cannot exit with reads outstanding. The descriptor resets to zero, and a copy with zero rows or columns writes nothing. The stride is 8 bits (at most 255 words between rows), `TMA.CFG` ignores f ≥ 3, and global and shared addresses wrap at their width without an error. The hardware does not check the remaining rules; the golden model rejects kernels that use `TMA.CFG` during a copy, `TMA.LD` before setting all three fields, overflow shared memory, touch destination words before the covering `TMA.WAIT`, store to a pending copy's source, or reach `RET` without `TMA.WAIT #0`. [Engine](../src/tma.sv)

The scheduler waits for every lane's store to complete before starting the next instruction. This provides ordering between `STS` and a following `LDS` within a block. With the default configuration, a shared access spends three cycles in WAIT. An uncontended global access spends eight with the zero-latency testbench memory. [Core wiring](../src/core.sv)


![Upstream GPU overview showing a proposed cache and four example cores](images/gpu.png)

## Instruction execution

![Upstream core diagram showing the scheduler and per-lane execution units](images/core.png)

The diagram predates shared memory. In the current RTL, LSU lane `i` drives shared read port `i` and, with the mini-TMA engine, write port `i` on the same core.

| Scheduler state | Work |
| --- | --- |
| FETCH | Read the instruction at the shared PC through the program memory controller. |
| DECODE | Latch register addresses, immediate, branch mask, and control signals. |
| REQUEST | Read register operands. For a load or store, start each enabled lane’s LSU. |
| WAIT | Spend one cycle here for every instruction. Stay until all outstanding lane requests and divides finish, and while the engine stalls (`TMA.LD` with a full queue, `TMA.WAIT #n` with more than n copies in flight, `TMA.CFG` or `RET` with any copy in flight). |
| EXECUTE | Compute the arithmetic result or comparison flags and each lane’s candidate next PC. |
| UPDATE | Write registers or flags. Advance the shared PC, or mark the block done on `RET`. |

The scheduler takes the next PC from lane `THREADS_PER_BLOCK - 1`. Branches must converge. If the last physical lane is disabled in a partial block, its PC unit does not advance, which can also prevent forward progress. All kernel tests use full blocks. [Scheduler](../src/scheduler.sv) · [Per-lane enables](../src/core.sv) · [PC](../src/pc.sv)

![Per-thread execution path](images/thread.png)

## ISA

![Instruction encodings](images/isa.png)

Each lane has thirteen writable 16-bit registers (`R0`–`R12`). The remaining registers supply `%blockIdx` (R13), `%blockDim` (R14), and `%threadIdx` (R15). A kernel can compute a global thread index as `%blockIdx * %blockDim + %threadIdx`. [Register file](../src/registers.sv)

| Instruction | Operation |
| --- | --- |
| `NOP` | Advance to the next instruction. |
| `ADD`, `SUB`, `MUL`, `DIV` | Operate on two registers and write the low 16 bits of the result to the destination. |
| `LDR Rd, Rs` | Load a value from the address in Rs. |
| `STR Rs, Rt` | Store the value in Rt at the address in Rs. |
| `LDS Rd, Rs` | Load a value from the core's shared memory using the low `SHARED_MEM_ADDR_BITS` bits of Rs. |
| `STS Rs, Rt` | Store the value in Rt in shared memory using the low `SHARED_MEM_ADDR_BITS` bits of Rs. |
| `TMA.CFG #f, #imm` | Set a copy descriptor field: f=0 rows, f=1 cols, f=2 global row stride. |
| `TMA.LD Rs, Rt` | Queue a copy of the configured tile from global address Rs to shared address Rt. |
| `TMA.WAIT #n` | Stall until at most n copies are queued or running. |
| `CONST Rd, #imm` | Write a zero-extended 8-bit immediate. Build larger constants with `MUL` and `ADD`. |
| `CMP Rs, Rt` | Set the three per-lane condition bits used by a later branch. |
| `BRnzp #target` | Jump to an absolute instruction address when any selected condition bit is set. |
| `RET` | Complete the current block. |

**Comparison limitation.** The ALU compares an unsigned difference against zero. Equal operands produce NZP `010`. Unequal operands produce `100` in either order. For example, comparing registers containing 1 and 2 or 3 and 2 sets N in both cases. The example matrix loop increments its counter until equality, so it can pass without distinguishing less-than from greater-than. [ALU](../src/alu.sv) · [Branch mask](../src/pc.sv)

**Division.** The unsigned restoring divider loads its operands on the first WAIT edge and computes one quotient bit per cycle. A 16-bit divide adds 17 cycles beyond the mandatory WAIT cycle. Division by zero returns 0xFFFF at this width. In the earlier single-cycle design, typical-corner pre-route STA reported a 15.8 ns data arrival on the worst setup path. [ALU](../src/alu.sv)

## Extensions discussed in the upstream design

Caches could serve repeated fetches and loads locally. A coalescer could combine adjacent lane requests into one memory transaction.

The baseline scheduler waits for each instruction to finish. Pipelining could overlap instructions, and warp scheduling could issue work from a different group of threads while one group waits for memory. Supporting divergent branches would also require tracking which lanes are active on each path and when they reconverge.

The original project also lists a Tiny Tapeout adapter, shorter control paths, and a graphics demonstration as possible extensions. Its README provides further background on the teaching design. [Upstream project and roadmap](https://github.com/adam-maj/tiny-gpu#next-steps)
