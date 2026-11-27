# Kernel verification

Run `make test` with the toolchain in the [README](../README.md). The individual targets are `make test_matadd` and `make test_matmul`. Each test loads hand-encoded instructions and input data, clocks the GPU until `done`, and checks the output bytes in the testbench memory. The memory model responds to valid requests on each simulated channel without adding a configurable delay. [Memory model](../test/helpers/memory.py)

| Target | Threads | Output addresses | Expected bytes | Baseline cycles |
| --- | ---: | --- | --- | ---: |
| `test_matadd` | 8 | 16–23 | 0, 2, 4, 6, 8, 10, 12, 14 | 178 |
| `test_matmul` | 4 | 8–11 | 7, 10, 15, 22 | 491 |

## Reading a trace

Each target writes its own `test/logs/log_*.txt` and prints a summary. To summarize a saved run, pass its path to `python3 analysis/parse_log.py`. Running the parser without arguments selects the latest trace. Run `python3 analysis/test_parse_log.py` for the parser self-check.

- Each `STATE` record covers one participating core in one cycle and lists LSU states in lane order. Matmul limits detailed register dumps to global thread 1. Its summary still includes every enabled lane.
- Instruction count is the number of core DECODE cycles. One instruction can operate on four lanes.
- Memory stall counts consecutive WAIT cycles after the mandatory first WAIT cycle, divided by all logged core-cycles. For matmul, 76 WAIT cycles include 41 mandatory cycles, leaving 35 stall cycles out of 491 (7.1%).
- LSU busy time counts lane-cycles in REQUESTING or WAITING, divided by all logged lane-cycles. The trace does not measure external bus utilization.

![Example execution trace](images/trace.png)

## Kernel listings

### Matrix Addition

Each of eight threads uses its block and lane indices to select one pair of input bytes and store their sum.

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

Each of four threads computes one output byte as the dot product of a row of A and a column of B. All four lanes take the loop branch together.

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
