# Kernel verification

Run `make test` with the toolchain in the [README](../README.md), or run `make` with one of the targets below. Each test checks its output values and compares the entire final data memory with a timing-independent Python execution of the same program. The 16 × 16 case writes about 30 MB of trace data. [Test harness](../test/helpers/setup.py) · [Golden model](../test/helpers/golden.py)

The reference executes full blocks in order. Kernels must be independent across blocks. The model rejects divergent branches, conflicting stores by lanes in the same instruction, and shared loads from words the block has not stored. Run its self-check with `python3 test/helpers/test_golden.py`.

Tests pass assembly source to `assemble(source)`, which returns 16-bit instruction words. Labels name the next instruction address, semicolons start comments, and immediates use a `#` prefix. Branch suffixes select n, z, and p in that order. Plain `BR` selects all three flags. The assembler also accepts `TMA.CFG`, `TMA.LD`, and `TMA.WAIT`, which the RTL implements. Run its self-check with `python3 kernels/test_asm.py`. [Assembler](../kernels/asm.py)

`make unit_tma` compiles [the engine](../src/tma.sv) alone and drives it from [a cocotb test](../test/unit_tma.py) against a random-latency memory model and a randomly granting shared-memory port. It checks 4 × 4 and odd-shaped tiles, back-to-back one-row copies that reuse every port, a full queue and `TMA.WAIT #n`, a wait with nothing in flight, and the 2 cycles from `TMA.LD` commit to the first request, plus `TMA_SETUP_CYCLES`. It also checks that `TMA.CFG` and `RET` stall while a copy is in flight, that zero-size copies and the reset descriptor write nothing, that a copy completes only after its last shared write lands, and a `TMA.LD` on the cycle the previous copy completes. Unit tests seed from `RANDOM_SEED` (default 1), and `make test` runs them again at `TMA_SETUP_CYCLES=3`. `make test_tma` runs [a kernel](../test/test_tma.py) on the whole GPU with three queued copies. It checks the golden model's final memory, that the core never reaches EXECUTE while stalled on the engine, that `TMA.LD` stalls on a full queue, and that an LSU wins when its shared write collides with an engine port. A second test runs four blocks on two cores at a fixed 150-cycle latency. Each block exits with a copy it never waited for, and the test checks by hand that the next block on the same core reads its own data, because the golden model rejects this kernel. The collision count is asserted to be at least 1 only when `TMA_SETUP_CYCLES` ≤ 64 and `MEM_LATENCY` ≤ 8, the settings where collisions were observed; at other settings the test checks the priority on any collision and logs the per-core counts. `TMA_SETUP_CYCLES=N make test_*` adds N cycles per copy.

| Target | Threads | Output addresses | Expected values | Baseline cycles |
| --- | ---: | --- | --- | ---: |
| `test_matadd` | 8 | 16–23 | 0, 2, 4, 6, 8, 10, 12, 14 | 178 |
| `test_matmul` | 4 | 8–11 | 7, 10, 15, 22 | 508 |
| `test_div` | 16 | 32–47 | 16 quotients, including a zero divisor | 338 |
| `test_matmul16` | 256 | 512–767 | A × B, computed in the test | 87,592 |
| `test_shared` | 16 | 16–31 | Each block's inputs in reverse lane order | 340 |
| `test_matmul16_tiled` | 64 | 512–767 | The same A × B as `test_matmul16` | 38,736 |
| `test_matmul16_coarse` | 64 | 512–767 | The same A × B as `test_matmul16` | 34,760 |
| `test_matmul16_tma` | 64 | 512–767 | The same A × B as `test_matmul16` | 35,575 |
| `test_tma` | 8 | 64–119, 128–183 | Copies, a queue-full stall, and shared-write collisions, per block | 1,562 |

## Memory timing

Data requests are eligible `MEM_LATENCY` cycles after arrival (default 0). Eligible requests share `MEM_BW` across all data channels, oldest first. The default allows one grant per channel per cycle. A fractional rate accumulates credit across cycles. For example, at 1.5 requests/cycle, a sustained backlog can receive three grants in two cycles. Idle cycles can accumulate at most one cycle’s worth of whole grants, rounded up. Program memory uses its own timing model with no added delay. Contention between fetchers can still affect fetch time.

```sh
MEM_LATENCY=8 make test_matmul
MEM_LATENCY=8 MEM_BW=0.25 make test
```

| Setting | `test_matadd` cycles | `test_matmul` cycles |
| --- | ---: | ---: |
| default | 178 | 508 |
| `MEM_LATENCY=8` | 209 | 548 |
| `MEM_BW=0.5` | 199 | 538 |
| `MEM_LATENCY=8 MEM_BW=0.25` | 245 | 608 |

The timing model is [dram.py](../test/helpers/dram.py). Run `python3 test/helpers/test_dram.py` for its self-check.

## Reading a trace

Each target writes its own `test/logs/log_*.txt` and prints a summary. To summarize a saved run, pass its path to `python3 analysis/parse_log.py`. Running the parser without arguments selects the latest trace. Run `python3 analysis/test_parse_log.py` for the parser self-check.

- Each `STATE` record covers one participating core in one cycle, lists LSU states in lane order, and ends with `shared=1` while the core runs `LDS` or `STS` and `tma=1` while it runs `TMA.LD` or `TMA.WAIT`. Matmul limits detailed register dumps to global thread 1. Its summary still includes every enabled lane.
- A trace without `shared=` counts memory stalls as global, and one without `tma=` counts idle-lane WAIT stalls as divide. `mem_stall_fraction` is the sum of the global and shared memory stall fractions and excludes TMA stall, so the memory stall of `LDR`/`STS` kernels and the `TMA.WAIT` stall of kernel D are reported separately.
- Instruction count is the number of core DECODE cycles. One instruction can operate on four lanes.
- A WAIT cycle stalls the core if the next sample is also WAIT. The parser attributes that extra cycle to memory when any LSU was REQUESTING or WAITING, and otherwise to the engine when the record says `tma=1` and to division when it does not. A memory stall counts as shared when the record says `shared=1` and as global otherwise. In the 2 × 2 matmul, 93 WAIT cycles comprise 41 mandatory cycles, 35 global memory stalls (6.9% of 508 core-cycles), and 17 divide stalls (3.3%).
- LSU busy time is the fraction of logged lane-cycles spent REQUESTING or WAITING. If only one of four lanes waits on memory, the core stalls for that cycle while the other three LSUs are idle.
- Bus utilization is the number of data requests granted divided by `elapsed cycles × peak requests per cycle`. The peak is the smaller of the bandwidth cap and channel count, or the channel count alone when uncapped. Handshake cycles also count in elapsed time.

![Example execution trace](images/trace.png)

## Kernel listings

The listings include illustrative `.threads` and `.data` metadata. The assembler accepts instructions and labels only. Tests supply thread counts and initial memory through `run_kernel`.

### Matrix Addition

Each of eight threads uses its block and lane indices to select one pair of input values and store their sum.

Assembly listing from [the matrix-add test](../test/test_matadd.py)

```asm
.threads 8
.data 0 1 2 3 4 5 6 7          ; matrix A (1 x 8)
.data 0 1 2 3 4 5 6 7          ; matrix B (1 x 8)

MUL R0, %blockIdx, %blockDim
ADD R0, R0, %threadIdx         ; i = blockIdx * blockDim + threadIdx

CONST R1, #0                   ; baseA (matrix A base address)
CONST R2, #8                   ; baseB (matrix B base address)
CONST R3, #16                  ; baseC (matrix C base address)

ADD R4, R1, R0                 ; addr(A[i]) = baseA + i
LDR R4, R4                     ; load A[i] from global memory

ADD R5, R2, R0                 ; addr(B[i]) = baseB + i
LDR R5, R5                     ; load B[i] from global memory

ADD R6, R4, R5                 ; C[i] = A[i] + B[i]

ADD R7, R3, R0                 ; addr(C[i]) = baseC + i
STR R7, R6                     ; store C[i] in global memory

RET                            ; end of kernel
```

### Matrix Multiplication

Each of four threads computes one output value as the dot product of a row of A and a column of B. All four lanes take the loop branch together.

Assembly listing from [the matrix-multiply test](../test/test_matmul.py)

```asm
.threads 4
.data 1 2 3 4                  ; matrix A (2 x 2)
.data 1 2 3 4                  ; matrix B (2 x 2)

MUL R0, %blockIdx, %blockDim
ADD R0, R0, %threadIdx         ; i = blockIdx * blockDim + threadIdx

CONST R1, #1                   ; increment
CONST R2, #2                   ; N (matrix inner dimension)
CONST R3, #0                   ; baseA (matrix A base address)
CONST R4, #4                   ; baseB (matrix B base address)
CONST R5, #8                   ; baseC (matrix C base address)

DIV R6, R0, R2                 ; row = i // N
MUL R7, R6, R2
SUB R7, R0, R7                 ; col = i % N

CONST R8, #0                   ; acc = 0
CONST R9, #0                   ; k = 0

LOOP:
  MUL R10, R6, R2
  ADD R10, R10, R9
  ADD R10, R10, R3             ; addr(A[i]) = row * N + k + baseA
  LDR R10, R10                 ; load A[i] from global memory

  MUL R11, R9, R2
  ADD R11, R11, R7
  ADD R11, R11, R4             ; addr(B[i]) = k * N + col + baseB
  LDR R11, R11                 ; load B[i] from global memory

  MUL R12, R10, R11
  ADD R8, R8, R12              ; acc = acc + A[i] * B[i]

  ADD R9, R9, R1               ; increment k

  CMP R9, R2
  BRn LOOP                    ; repeat until k equals N

ADD R9, R5, R0                 ; addr(C[i]) = baseC + i
STR R9, R8                     ; store C[i] in global memory

RET                            ; end of kernel
```

The [16 × 16 test](../test/test_matmul16.py) runs the same loop with N = 16 on 256 threads (64 blocks). `CONST` holds only 8 bits, so the kernel computes baseB = N × N = 256 and baseC = 2 × N × N = 512 with `MUL` and `ADD`. Matrix A holds values 256–300, so every load from A exercises bits above bit 7.

The [divide test](../test/test_div.py) loads one dividend and one divisor per thread and stores the quotient. Its 16 cases cover 65535 / 1, 65535 / 65535, a divisor larger than the dividend, powers of two, and a zero divisor, which returns 65535.

The [shared-memory test](../test/test_shared.py) stores each lane's input in shared words 60–63, then loads them back in reverse lane order. Global words 60–63 are unused, so a shared access that reached data memory would show in the final memory comparison. Its 32 data requests are the 16 `LDR` and 16 `STR`. Every `LDS` and `STS` spends 3 cycles in WAIT, both by default and at `MEM_LATENCY=8 MEM_BW=0.25`, while each global access spends at least 8.

The [tiled 16 × 16 test](../test/test_matmul16_tiled.py) runs the same inputs as `test_matmul16`. Each 4-lane block computes one 4 × 4 tile of C. In each of four k-steps, every lane copies one row of a 4 × 4 B tile into shared memory, then accumulates its row of the C tile from B in shared memory and A in global memory. Only B is staged because all four lanes read each B word, while each lane alone reads its row of A. It issues 2,304 data requests against 8,448 for the naive kernel.

The [coarsened control](../test/test_matmul16_coarse.py) keeps the tiled kernel's thread mapping, unrolling, and loop control, but reads every operand from global memory. It runs 5,312 instructions and issues 5,376 data requests. The tiled kernel runs 6,336 and issues 2,304, and the naive kernel runs 14,272 and issues 8,448.

| Setting | `test_matmul16` | `test_matmul16_coarse` | `test_matmul16_tiled` | `test_matmul16_tma` |
| --- | ---: | ---: | ---: | ---: |
| default | 87,592 | 34,760 | 38,736 | 35,575 |
| `MEM_LATENCY=8` | 95,057 | 39,489 | 41,417 | 38,545 |
| `MEM_BW=0.5` | 94,984 | 39,464 | 40,752 | 36,050 |
| `MEM_LATENCY=8 MEM_BW=0.25` | 107,729 | 47,553 | 44,873 | 40,008 |
| `MEM_LATENCY=32 MEM_BW=0.25` | 135,268 | 64,533 | 51,499 | 47,233 |

Values are cycles. Computing four outputs per thread accounts for the drop from the naive kernel. Copying B tiles into shared memory costs the tiled kernel 1,024 instructions more than the control. It overtakes the control only once memory is slow enough for the 3,072 avoided requests to pay off, in the last two settings.

Kernel D ([`test_matmul16_tma`](../test/test_matmul16_tma.py)) is the tiled kernel with its 15-instruction copy block replaced by `TMA.LD`, `TMA.WAIT #0`, and the `ADD` that steps down B. Three `TMA.CFG` instructions before the loop describe a 4 × 4 tile with a row stride of 16. It runs 5,616 instructions, 720 fewer than the tiled kernel, and issues the same 2,304 data requests. Each `TMA.LD` is followed at once by `TMA.WAIT #0`, so no copy overlaps computation: D's gain over the tiled kernel comes from the removed instructions, not from hidden memory latency. At every setting it beats the tiled kernel. It beats the coarsened control except at default, where it takes 35,575 cycles against 34,760. The engine stalls the core 3.3% of core time at default and 12.8% at `MEM_LATENCY=32 MEM_BW=0.25`.

Sweeping `TMA_SETUP_CYCLES` adds a fixed delay per copy (cycles):

| `TMA_SETUP_CYCLES` | default | `MEM_LATENCY=32 MEM_BW=0.25` |
| ---: | ---: | ---: |
| 0 | 35,575 | 47,233 |
| 32 | 36,622 | 48,645 |
| 64 | 37,646 | 49,669 |
| 128 | 39,694 | 51,717 |
| 170 | 41,038 | 53,061 |
| tiled kernel | 38,736 | 51,499 |

Each added cycle of delay costs exactly 32 cycles in both columns, so the crossover is the per-copy overhead budget of a kernel that never overlaps a copy, not a property of the engine. Kernel D still beats the tiled kernel at a delay of 98 (38,734 against 38,736 cycles) and loses at 99 (38,766); at `MEM_LATENCY=32 MEM_BW=0.25` it wins at 121 (51,493 against 51,499) and loses at 122 (51,525).
