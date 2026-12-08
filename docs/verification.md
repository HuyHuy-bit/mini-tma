# Kernel verification

Run `make test` with the toolchain in the [README](../README.md), or run `make` with one of the targets below (pass `WARPS_PER_CORE=2` to test two resident blocks per core, and `THREADS_PER_BLOCK=2` or `8` to vary block size on the 16 × 16 matmul kernels). Each test checks its output values and compares the entire final data memory with a timing-independent Python execution of the same program. The 16 × 16 case writes about 30 MB of trace data. [Test harness](../test/helpers/setup.py) · [Golden model](../test/helpers/golden.py)

The reference executes full blocks in order. Kernels must be independent across blocks. The model rejects divergent branches, conflicting stores by lanes in the same instruction, and shared loads from words the block has not stored. Run its self-check with `python3 test/helpers/test_golden.py`.

Tests pass assembly source to `assemble(source)`, which returns 16-bit instruction words. Labels name the next instruction address, semicolons start comments, and immediates use a `#` prefix. Branch suffixes select n, z, and p in that order. Plain `BR` selects all three flags. The assembler also accepts `TMA.CFG`, `TMA.LD`, and `TMA.WAIT`, which the RTL implements. Run its self-check with `python3 kernels/test_asm.py`. [Assembler](../kernels/asm.py)

`make unit_tma` compiles [the engine](../src/tma.sv) alone and drives it from [a cocotb test](../test/unit_tma.py) against a random-latency memory model and a randomly granting shared-memory port (13 unit tests). It checks 4 × 4 and odd-shaped tiles, back-to-back one-row copies that reuse every port, a full queue and `TMA.WAIT #n`, a wait with nothing in flight, and the 2 cycles from `TMA.LD` commit to the first request, plus `TMA_SETUP_CYCLES`. It also checks that `TMA.CFG` and `RET` stall while a copy is in flight, that zero-size copies and the reset descriptor write nothing, that a copy completes only after its last shared write lands, a `TMA.LD` on the cycle the previous copy completes, per-slot `warp_reset` clearing descriptors without waiting for a global reset, and hardware clamping of `dst_ptr` within a warp's shared partition (`WARPS_PER_CORE=2`). Unit tests seed from `RANDOM_SEED` (default 1), and `make test` runs them at `TMA_SETUP_CYCLES=0`, `TMA_SETUP_CYCLES=3`, and `WARPS_PER_CORE=2`. `make test_tma` runs [a kernel](../test/test_tma.py) on the whole GPU with three queued copies, checking the golden model, stall invariants, and LSU priority on shared-write collisions, plus `test_ret_waits_for_copies` across four blocks at 150-cycle latency. `make test_scoreboard` runs [a kernel](../test/test_scoreboard.py) exercising non-blocking `LDR` overlap, RAW/WAW scoreboard stalls, back-to-back `LDR`, `LDR→STR`, and `LDR→RET` at both `WARPS_PER_CORE=1` and `2`. `TMA_SETUP_CYCLES=N make test_*` adds N cycles per copy.

| Target | Threads | Output addresses | Expected values | 1-warp cycles |
| --- | ---: | --- | --- | ---: |
| `test_matadd` | 8 | 16–23 | 0, 2, 4, 6, 8, 10, 12, 14 | 162 |
| `test_matmul` | 4 | 8–11 | 7, 10, 15, 22 | 480 |
| `test_div` | 16 | 32–47 | 16 quotients, including a zero divisor | 306 |
| `test_matmul16` | 256 | 512–767 | A × B, computed in the test | 79,400 |
| `test_shared` | 16 | 16–31 | Each block's inputs in reverse lane order | 316 |
| `test_scoreboard` | 16 | 48–63 | Overlap, RAW, WAW, and structural hazards | 562 |
| `test_matmul16_tiled` | 64 | 512–767 | The same A × B as `test_matmul16` | 35,408 |
| `test_matmul16_tiled_db` | 64 | 512–767 | The same A × B as `test_matmul16` | 36,376 |
| `test_matmul16_coarse` | 64 | 512–767 | The same A × B as `test_matmul16` | 29,640 |
| `test_matmul16_tma` | 64 | 512–767 | The same A × B as `test_matmul16` | 33,016 |
| `test_matmul16_tma_db` | 64 | 512–767 | The same A × B as `test_matmul16` | 31,136 |
| `test_tma` | 8 | 64–119, 128–183 | Copies, a queue-full stall, and shared-write collisions, per block | 1,437 |

## Memory timing

Data requests are eligible `MEM_LATENCY` cycles after arrival (default 0). Eligible requests share `MEM_BW` across all data channels, oldest first. The default allows one grant per channel per cycle. A fractional rate accumulates credit across cycles. For example, at 1.5 requests/cycle, a sustained backlog can receive three grants in two cycles. Idle cycles can accumulate at most one cycle’s worth of whole grants, rounded up. Program memory uses its own timing model with no added delay. Contention between fetchers can still affect fetch time.

```sh
MEM_LATENCY=8 make test_matmul
MEM_LATENCY=8 MEM_BW=0.25 make test
```

| Setting | `test_matadd` cycles | `test_matmul` cycles |
| --- | ---: | ---: |
| default | 162 | 480 |
| `MEM_LATENCY=8` | 193 | 500 |
| `MEM_BW=0.5` | 175 | 494 |
| `MEM_LATENCY=8 MEM_BW=0.25` | 219 | 536 |

The timing model is [dram.py](../test/helpers/dram.py). Run `python3 test/helpers/test_dram.py` for its self-check.

## Reading a trace

Each target writes its own `test/logs/log_*.txt` and prints a summary. To summarize a saved run, pass its path to `python3 analysis/parse_log.py`. Running the parser without arguments selects the latest trace. Run `python3 analysis/test_parse_log.py` for the parser self-check.

- Each `STATE` record covers one participating core in one cycle, lists the active warp's LSU states in lane order, and ends with `shared=1` while the core runs `LDS` or `STS` and `tma=1` while it runs `TMA.LD` or `TMA.WAIT`. Matmul limits detailed register dumps to global thread 1. Its summary still includes every enabled lane.
- Instruction count is the number of core `DECODE` cycles. One instruction can operate on four lanes.
- Repeated consecutive `REQUEST` samples on the same core count as `"global"` memory stalls (scoreboard RAW/WAW hazards or global-LSU structural hazards on `LDR`/`STR`/`RET`).
- Repeated consecutive `WAIT` samples count as `"tma"` when `tma=1` (even if a background non-blocking `LDR` is still in `WAITING`), else `"shared"` or `"global"` when any lane's LSU is `REQUESTING` or `WAITING` (blocking `STR`), and `"divide"` otherwise. In the 2 × 2 `test_matmul` at default memory (480 cycles, 41 instructions), 65 `WAIT` cycles comprise 41 mandatory cycles, 7 global memory stalls from `STR` (1.5% of 480), and 17 divide stalls (3.5%).
- LSU busy time is the fraction of logged lane-cycles spent `REQUESTING` or `WAITING`.
- Bus utilization is the number of data requests granted divided by `elapsed cycles × peak requests per cycle`. The peak is the smaller of the bandwidth cap and channel count, or the channel count alone when uncapped.

![Example execution trace](images/trace.png)

## 16 × 16 Matmul Results

All kernels compute the same 16 × 16 matrix multiply (`threads = 64` for A′–E, `256` for A). Every tiled and TMA kernel (`B`, `C`, `D`, `E`) issues exactly **2,304** global data requests (`A` issues 8,448; `A′` issues 5,376).

### 1 Warp per Core (`WARPS_PER_CORE=1`, `TMA_SETUP_CYCLES=0`)

| Setting | `test_matmul16` (A) | `test_matmul16_coarse` (A′) | `test_matmul16_tiled` (B) | `test_matmul16_tiled_db` (C) | `test_matmul16_tma` (D) | `test_matmul16_tma_db` (E) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Instructions | 14,272 | 5,312 | 6,336 | 6,512 | 5,616 | 5,536 |
| default | 79,400 | 29,640 | 35,408 | 36,376 | 33,016 | 31,136 |
| `MEM_LATENCY=8` | — | 35,654 | 36,485 | 36,829 | 35,062 | 31,838 |
| `MEM_BW=0.5` | — | 32,936 | 36,400 | 36,792 | 33,560 | 31,440 |
| `MEM_LATENCY=8 MEM_BW=0.25` | — | 40,775 | 38,345 | 37,585 | 35,895 | 32,335 |
| `MEM_LATENCY=32 MEM_BW=0.25` | — | 59,925 | 43,791 | 40,618 | 43,355 | 37,003 |

### 2 Warps per Core (`WARPS_PER_CORE=2`, `TMA_SETUP_CYCLES=0`)

| Setting | `test_matmul16` (A) | `test_matmul16_coarse` (A′) | `test_matmul16_tiled` (B) | `test_matmul16_tiled_db` (C) | `test_matmul16_tma` (D) | `test_matmul16_tma_db` (E) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| default | 79,129 | 29,405 | 35,173 | 36,141 | 31,245 | 30,781 |
| `MEM_LATENCY=8` | — | 31,021 | 35,690 | 36,418 | 31,461 | 30,992 |
| `MEM_BW=0.5` | — | 30,437 | 35,437 | 36,213 | 31,249 | 30,785 |
| `MEM_LATENCY=8 MEM_BW=0.25` | — | 33,103 | 35,871 | 36,561 | 31,666 | 31,260 |
| `MEM_LATENCY=32 MEM_BW=0.25` | — | 54,455 | 39,021 | 38,068 | 33,522 | 32,895 |

- **Kernel A′** ([`test_matmul16_coarse`](../test/test_matmul16_coarse.py)) uses B's thread mapping and 4-way unrolling with global-only operands (5,312 instructions, 5,376 requests). At `default` memory it is the fastest kernel (29,640 at 1 warp; 29,405 at 2 warps), because non-blocking `LDR` overlaps address updates and shared-memory staging is pure instruction overhead when DRAM has zero latency and full bandwidth.
- **Kernel B** ([`test_matmul16_tiled`](../test/test_matmul16_tiled.py)) stages each 4 × 4 B tile into shared words 0–15 using synchronous per-lane `LDR`/`STS` (6,336 instructions, 2,304 requests). It overtakes A′ once memory becomes constrained (`L8 BW0.25` and `L32 BW0.25`).
- **Kernel C** ([`test_matmul16_tiled_db`](../test/test_matmul16_tiled_db.py)) unrolls the k-loop by 2 over two shared buffers (0–15 and 16–31; 238 program words, 6,512 instructions at 1 warp, 2,304 requests) and exploits the 1-deep scoreboarded `LDR` via one staging register (`R11`): each `k`-substep loads `A[row][k]` (`LDR R8, R0`), lets `ADD`/`CONST`/`LDS` execute before `MUL` consumes `R8`, then issues one non-blocking `LDR R11, R1` for the next B tile across the remaining 14 instructions before `STS R2, R11` commits it; `BRz` guards skip tile 4. At 1 warp, C cuts global memory stall roughly in half relative to B (`8.3% → 3.8%` at `L8 BW0.25`; `19.3% → 10.6%` at `L32 BW0.25`), beating B by 760 and 3,173 cycles — and beating synchronous TMA kernel D at `L32 BW0.25` (40,618 vs. 43,355). At 2 warps `L32 BW0.25`, C still beats B (38,068 vs. 39,021, 2.6% vs. 4.7% global stall), but E widens its lead over C from 8.9% (1 warp) to 13.6% (2 warps) because C remains bound by its 976 extra software copy/address instructions.
- **Kernel D** ([`test_matmul16_tma`](../test/test_matmul16_tma.py)) replaces B's copy block with `TMA.LD` + `TMA.WAIT #0` + `ADD` (5,616 instructions at 1 warp, 2,304 requests). At 1 warp each `TMA.LD` stalls immediately, so D loses to C at `L32 BW0.25` (43,355 vs. 40,618). With `WARPS_PER_CORE=2`, warp yielding on `TMA.WAIT` hides most of the TMA stall (`20.8% → 0.04%` at `L32 BW0.25`), cutting D's cycles from 43,355 to 33,522 (−22.7%) and overtaking C.
- **Kernel E** ([`test_matmul16_tma_db`](../test/test_matmul16_tma_db.py)) overlaps the next tile's `TMA.LD` with compute using `TMA.WAIT #1` (5,536 instructions at 1 warp, 2,304 requests). It beats B, C, and D across every setting at both 1 warp and 2 warps (0.4% / 5.4% TMA stall at 1 warp `default` / `L32 BW0.25` vs. D's 4.7% / 20.8%).

### `TMA_SETUP_CYCLES` Sweep and Bisection Boundaries

Sweeping `TMA_SETUP_CYCLES` models a fixed per-copy setup overhead (cycles). L32 denotes `MEM_LATENCY=32 MEM_BW=0.25`:

| `TMA_SETUP_CYCLES` | D (1w def) | E (1w def) | D (1w L32) | E (1w L32) | D (2w def) | E (2w def) | D (2w L32) | E (2w L32) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 33,016 | 31,136 | 43,355 | 37,003 | 31,245 | 30,781 | 33,522 | 32,895 |
| 32 | 34,040 | 31,392 | 44,379 | 37,379 | 31,245 | 30,781 | 34,067 | 32,825 |
| 64 | 35,064 | 31,648 | 45,403 | 37,635 | 31,245 | 30,781 | 34,046 | 32,395 |
| 128 | 37,112 | 32,160 | 47,451 | 37,843 | 31,245 | 30,781 | 34,048 | 32,525 |
| 170 | 38,456 | 32,496 | 48,795 | 38,315 | 31,245 | 30,781 | 34,285 | 32,750 |
| 256 | 41,208 | 33,184 | 51,547 | 39,171 | 31,302 | 30,781 | 34,496 | 32,864 |
| 512 | 49,400 | 35,232 | 59,739 | 40,731 | 32,326 | 31,606 | 35,217 | 33,958 |
| 1024 | 65,784 | 45,672 | 76,123 | 55,064 | 37,350 | 35,981 | 45,400 | 45,480 |
| **B (software tiled)** | 35,408 | 35,408 | 43,791 | 43,791 | 35,173 | 35,173 | 39,021 | 39,021 |
| **C (software DB)** | 36,376 | 36,376 | 40,618 | 40,618 | 36,141 | 36,141 | 38,068 | 38,068 |

Segment slopes (cycles per added setup cycle between consecutive measured points):

| Setup interval | D (1w def) | E (1w def) | D (1w L32) | E (1w L32) | D (2w def) | E (2w def) | D (2w L32) | E (2w L32) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 to 32 | 32.000 | 8.000 | 32.000 | 11.750 | 0.000 | 0.000 | 17.031 | −2.188 |
| 32 to 64 | 32.000 | 8.000 | 32.000 | 8.000 | 0.000 | 0.000 | −0.656 | −13.438 |
| 64 to 128 | 32.000 | 8.000 | 32.000 | 3.250 | 0.000 | 0.000 | 0.031 | 2.031 |
| 128 to 170 | 32.000 | 8.000 | 32.000 | 11.238 | 0.000 | 0.000 | 5.643 | 5.357 |
| 170 to 256 | 32.000 | 8.000 | 32.000 | 9.953 | 0.663 | 0.000 | 2.453 | 1.326 |
| 256 to 512 | 32.000 | 8.000 | 32.000 | 6.094 | 4.000 | 3.223 | 2.816 | 4.273 |
| 512 to 1024 | 32.000 | 20.391 | 32.000 | 27.994 | 9.812 | 8.545 | 19.889 | 22.504 |

At `WARPS_PER_CORE=2`, `default` (`B_T=4`), exact zero-slope setup ceilings are **0–241** cycles for `D` (constant `31,245` cycles before first rising to `31,247` at `TMA_SETUP_CYCLES=242`) and **0–307** cycles for `E` (constant `30,781` cycles before first rising to `30,783` at `TMA_SETUP_CYCLES=308`).

Exact bisection boundaries (adjacent win/lose pairs; under `L32 BW0.25`, `E` and `2w D` can shift slightly non-monotonically with setup due to contention phase alignment, e.g., `1w E` `648 → 44,833` vs. `649 → 44,827` and `2w E` jumping from `37,275` at `817` to `39,739` at `818` past both `C` and `B`):

- **1 warp, `default`:** D vs. B wins at **74** (35,384) and loses at **75** (35,416); D vs. C wins at **104** (36,344), ties at **105** (36,376), and loses at **106** (36,408). E vs. B wins at **533** (35,400), ties at **534** (35,408), and loses at **535** (35,416); E vs. C wins at **654** (36,368), ties at **655** (36,376), and loses at **656** (36,384).
- **1 warp, `MEM_LATENCY=32 MEM_BW=0.25`:** D loses to C at **0** (43,355 vs. 40,618), and wins against B at **13** (43,771) / loses at **14** (43,803). E vs. C wins at **494** (40,611) and loses at **495** (40,619); E vs. B wins at **645** (42,557) and loses at **646** (44,803).
- **2 warps, `default`:** D vs. B wins at **869** (35,151) and loses at **870** (35,183); D vs. C wins at **905** (36,120) and loses at **906** (36,164). E vs. B wins at **986** (35,152) and loses at **987** (35,225); E vs. C **wins through 1,024** (35,981 vs. 36,141).
- **2 warps, `MEM_LATENCY=32 MEM_BW=0.25`:** D vs. C wins at **737** (38,061) and loses at **738** (38,087); D vs. B wins at **762** (38,801) and loses at **763** (40,759). E vs. C and E vs. B both win at **817** (37,275) and lose at **818** (39,739).

### Thread-Count Sweep (`THREADS_PER_BLOCK = 2, 4, 8`)

Varying `THREADS_PER_BLOCK` keeps `threads = 64` and the 4 × 4 B tile fixed while changing the number of lanes per block sharing each copy (`32` blocks × 2 lanes copying 8 B words/lane at `THREADS_PER_BLOCK=2`, vs. `8` blocks × 8 lanes copying 2 B words/lane at `THREADS_PER_BLOCK=8`). Global data requests for `B`–`E` scale from **3,328** (2 lanes) to **2,304** (4 lanes) to **1,792** (8 lanes), while `A′` remains at **5,376**. At `THREADS_PER_BLOCK=2`, software double buffering (`C`) executes more loop-control and branch-guard instructions than `B` (17,344 vs. 14,880 instructions at 1 warp) and loses to `B` across all memory settings. At `THREADS_PER_BLOCK=8`, 16 active lanes saturate the 4 data channels in `A′` (10.6% global stall at `default`, 73.1% at `L32 BW0.25`), so tiled `B`–`E` beat `A′` everywhere at 1 warp.

#### `THREADS_PER_BLOCK=2` (3,328 requests for B–E, 5,376 for A′)

| Setting | Warps | A′ | B | C | D | E |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Instructions (1w) | 1 | 10,656 | 14,880 | 17,344 | 11,264 | 11,104 |
| `default` | 1 | 59,383 | 82,887 | 96,439 | 67,735 | 62,775 |
| `MEM_LATENCY=8` | 1 | 66,039 | 86,471 | 97,719 | 72,343 | 64,311 |
| `MEM_BW=0.5` | 1 | 59,511 | 83,015 | 96,567 | 67,927 | 62,919 |
| `MEM_LATENCY=8 MEM_BW=0.25` | 1 | 72,824 | 89,928 | 98,872 | 73,048 | 64,776 |
| `MEM_LATENCY=32 MEM_BW=0.25` | 1 | 105,080 | 104,520 | 107,064 | 87,640 | 71,192 |
| `default` | 2 | 58,977 | 82,481 | 96,033 | 62,657 | 61,729 |
| `MEM_LATENCY=32 MEM_BW=0.25` | 2 | 67,899 | 84,880 | 97,664 | 65,937 | 64,260 |

#### `THREADS_PER_BLOCK=8` (1,792 requests for B–E, 5,376 for A′)

| Setting | Warps | A′ | B | C | D | E |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Instructions (1w) | 1 | 2,664 | 3,000 | 3,040 | 2,816 | 2,776 |
| `default` | 1 | 17,900 | 17,125 | 17,225 | 16,477 | 15,762 |
| `MEM_LATENCY=8` | 1 | 25,197 | 18,102 | 17,782 | 17,311 | 16,405 |
| `MEM_BW=0.5` | 1 | 19,389 | 17,461 | 17,393 | 16,647 | 15,895 |
| `MEM_LATENCY=8 MEM_BW=0.25` | 1 | 30,198 | 19,052 | 18,485 | 18,067 | 16,866 |
| `MEM_LATENCY=32 MEM_BW=0.25` | 1 | 59,291 | 28,248 | 26,217 | 24,966 | 23,907 |
| `default` | 2 | 15,688 | 16,933 | 17,090 | 15,761 | 15,552 |
| `MEM_LATENCY=32 MEM_BW=0.25` | 2 | 55,373 | 23,070 | 22,324 | 21,074 | 19,658 |

1-warp `TMA_SETUP_CYCLES` bisection boundaries (adjacent win/lose pairs; under `THREADS_PER_BLOCK=8` at `L32 BW0.25`, `D` and `E` are non-monotonic in setup around the boundary due to channel contention phase shifts — e.g., `E` loses at `685` with `26,231 > C`'s `26,217` before winning at `686` with `26,194`, then loses monotonically from `687` onward):

- **`THREADS_PER_BLOCK=2`, `default`:** D vs. B wins at **236** (82,839) and loses at **237** (82,903); D vs. C wins at **448** (96,407) and loses at **449** (96,471). E vs. B wins at **864** (82,839) and loses at **865** (82,903); E vs. C wins at **1,076** (96,407) and loses at **1,077** (96,471).
- **`THREADS_PER_BLOCK=2`, `L32 BW0.25`:** D vs. B wins at **263** (104,472) and loses at **264** (104,536); D vs. C wins at **303** (107,032) and loses at **304** (107,096). E vs. B wins at **901** (104,472) and loses at **902** (104,536); E vs. C wins at **941** (107,032) and loses at **942** (107,096).
- **`THREADS_PER_BLOCK=8`, `default`:** D vs. B wins at **41** (17,106) and loses at **42** (17,130); D vs. C wins at **51** (17,224) and loses at **52** (17,240). E vs. B wins at **356** (17,121), ties at **357** (17,125), and loses at **358** (17,129); E vs. C wins at **381** (17,221), ties at **382** (17,225), and loses at **383** (17,229).
- **`THREADS_PER_BLOCK=8`, `L32 BW0.25`:** D vs. B wins at **166** (28,244) and loses at **167** (28,261); D vs. C wins at **34** (26,138) and loses at **35** (26,239). E vs. C bracketed at **686** (26,194) / **687** (26,484); E vs. B wins at **981** (28,189) and loses at **982** (28,258).

### Multi-Workload Suite (Verilator)

To evaluate larger and more diverse regular-tile kernels without modifying the synthesized RTL, [sim/verilator_runner.cpp](../sim/verilator_runner.cpp) and [sim/run_verilator.py](../sim/run_verilator.py) replicate `test/helpers/dram.py` and the pre-`ReadOnly` cocotb memory sampling phase. Running `make verilator-check` verifies **0-cycle difference** across all 14 `16 × 16` gate checks (`B`/`C`/`D`/`E`, 1w/2w, `default`/`L32 BW0.25`, `TMA_SETUP_CYCLES=0`/`170`). Three additional 5-kernel (`A′`, `B`, `C`, `D`, `E`) workloads live in [kernels/workloads.py](../kernels/workloads.py) (`<= 256` program words, `< 32` shared words/warp):

- **`matmul32` (256 threads, `32 × 32` GEMM):** 41,984 data requests for `A′`; 17,408 for `B`–`E`; dynamic instructions `A′=41,088`, `B=48,832`, `C=51,200`, `D=42,880`, `E=42,816`.
- **`conv2d` (256 threads, `8`-ch `3 × 3` over `18 × 18`, stride `18`):** 42,624 data requests for `A′`; 24,576 for `B`–`E`; dynamic instructions `A′=34,048`, `B=42,112`, `C=44,032`, `D=35,840`, `E=35,584`.
- **`transpose32` (64 threads, `32 × 32` blocked transpose, `0` MACs):** 2,048 data requests for `A′`–`E`; dynamic instructions `A′=1,680`, `B=2,592`, `C=2,832`, `D=1,792`, `E=1,904`.

| Workload | Warps | Setting | A′ | B | C | D | E | E vs. best SW | E crossover (win/lose) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `matmul32` | 1 | `default` | 227,656 | 270,792 | 283,816 | 250,600 | 238,216 | −12.0% | 834 / 835 (`B`) |
| `matmul32` | 1 | `L32 BW0.25` | 463,421 | 331,263 | 305,826 | 326,819 | 269,891 | −11.8% | 645 / 646 (`C`) |
| `matmul32` | 2 | `default` | 226,713 | 269,849 | 282,873 | 237,369 | 236,793 | −12.2% | 1,001 / 1,002 (`B`) |
| `matmul32` | 2 | `L32 BW0.25` | 420,605 | 287,902 | 289,593 | 251,627 | 245,723 | −14.7% | 845 / 846 (`B`) |
| `conv2d` | 1 | `default` | 190,344 | 234,152 | 244,712 | 212,200 | 198,760 | −15.1% | 697 / 698 (`B`) |
| `conv2d` | 1 | `L32 BW0.25` | 393,281 | 303,139 | 320,157 | 297,385 | 277,384 | −8.5% | 585 / 586 (`B`) |
| `conv2d` | 2 | `default` | 190,073 | 233,881 | 244,441 | 199,641 | 198,009 | −15.3% | 842 / 843 (`B`) |
| `conv2d` | 2 | `L32 BW0.25` | 372,304 | 280,200 | 285,265 | 273,520 | 266,908 | −4.7% | 777 / 778 (`B`) |
| `transpose32` | 1 | `default` | 10,432 | 15,448 | 16,768 | 12,616 | 11,824 | −23.5% | 287 / 288 (`B`) |
| `transpose32` | 1 | `L32 BW0.25` | 23,335 | 26,605 | 27,349 | 25,619 | 22,698 | −14.7% | 257 / 258 (`B`) |
| `transpose32` | 2 | `default` | 9,525 | 14,541 | 15,861 | 10,173 | 10,765 | −26.0% | 379 / 380 (`B`) |
| `transpose32` | 2 | `L32 BW0.25` | 21,235 | 22,122 | 22,880 | 21,190 | 20,614 | −6.8% | 192 / 193 (`B`) |

Full 5-DRAM sweep and `D`/`E` bisection CSVs are in [analysis/data/workloads_sweep.csv](../analysis/data/workloads_sweep.csv) and [analysis/data/workloads_bisection.csv](../analysis/data/workloads_bisection.csv).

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

The [shared-memory test](../test/test_shared.py) stores each lane's input in shared words 60–63, then loads them back in reverse lane order. Global words 60–63 are unused, so a shared access that reached data memory would show in the final memory comparison. Its 32 data requests are the 16 `LDR` and 16 `STR`. Every `LDS` and `STS` spends 1 cycle in `WAIT` (and 0% shared stall) at both default memory and `MEM_LATENCY=8 MEM_BW=0.25`.
