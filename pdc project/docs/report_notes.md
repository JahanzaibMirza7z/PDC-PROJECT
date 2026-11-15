# Project Report & Viva Technical Summary: Cache-Blocked OpenMP Matrix Multiplication (#19)

## 1. Test Environment
- **Processor:** `12th Gen Intel(R) Core(TM) i5-1235U` (`12` logical processors)
- **Compiler:** `g++` (MSYS2 UCRT64 Rev3, GCC 13.2.0)
- **Flags:** `-O3 -fopenmp -march=native -std=c++17 -Wall -Wextra -Wpedantic`
- **Verification:** All unit tests passed (`max_abs_err = 0.000000e+00` at $N=1024$), and every benchmarked run passed Freivalds' verification with relative error $\le 8.474 \times 10^{-15}$.

---

## 2. Progressive Optimization Summary (Algorithmic + Parallel)

Using `results/scaling_results.csv`:

| Matrix Size ($N$) | Naive Seq ($i\text{-}j\text{-}k$) | Reordered Seq ($i\text{-}k\text{-}j$) | Cache-Blocked Seq ($B=128$) | Cache-Blocked OpenMP (12T, $B=128$) | Combined Speedup (Naive $\to$ OMP) |
|---:|---:|---:|---:|---:|---:|
| $512 \times 512$ | 1.475 s (0.18 GFLOP/s) | 0.076 s (3.55 GFLOP/s) | 0.098 s (2.73 GFLOP/s) | **0.015 s** (17.41 GFLOP/s) | **95.7×** |
| $1024 \times 1024$ | 12.218 s (0.18 GFLOP/s) | 0.485 s (4.42 GFLOP/s) | 1.275 s (1.69 GFLOP/s) | **0.151 s** (14.23 GFLOP/s) | **81.0×** |
| $2048 \times 2048$ | 89.993 s (0.19 GFLOP/s) | 8.411 s (2.04 GFLOP/s) | 8.508 s (2.02 GFLOP/s) | **1.651 s** (10.41 GFLOP/s)* | **54.5×** *(94.3× at 0.955 s static)* |
| $4096 \times 4096$ | *(>15 min projected)* | — | 64.811 s (2.12 GFLOP/s) | **10.193 s** (8T) / **12.624 s** (12T) | **6.36× vs Blocked Seq (8T)** |

\*Note: In the `schedule` comparison at $N=2048, T=12$, `blocked_omp` achieved **0.955 s** (`17.99 GFLOP/s`, `static`) and **1.063 s** (`16.16 GFLOP/s`, `dynamic`); during tuning (`results/tuning_results.csv`) it achieved **0.779 s** (`22.04 GFLOP/s` mean, `23.11 GFLOP/s` peak). At $N=4096$, `blocked_omp` achieved **8.279 s** (`16.60 GFLOP/s`) in single-run verification when cool and **10.193 s** (`13.48 GFLOP/s`) at 8 threads under sustained suite load.

---

## 3. Block-Size Tuning at $N = 2048$ (`results/tuning_results.csv`)

| Block Size ($B$) | Blocked Seq Mean (s) | Blocked Seq GFLOP/s | Blocked OpenMP 12T Mean (s) | Blocked OpenMP 12T GFLOP/s |
|---:|---:|---:|---:|---:|
| 16 | 15.592 | 1.10 | 3.715 | 4.63 |
| 32 | 10.958 | 1.57 | 2.580 | 6.66 |
| 64 | 6.689 | 2.57 | 1.992 | 8.62 |
| **128** | 7.113 | 2.42 | **0.779** | **22.04** |
| 256 | 4.850 | 3.54 | 1.142 | 15.05 |

**Why $B = 128$ wins in parallel:**
- Small blocks ($B=16, 32$) incur excessive tile-loop overhead and shorter inner `j` vector streams.
- $B=128$ keeps each $B \times B$ `double` tile at $128 \times 128 \times 8 = 128\text{ KB}$ in CPU cache while providing $(2048/128)^2 = 256$ (and $(4096/128)^2 = 1024$) independent tiles for good 12-thread load balance.
- At $B=256$, each tile grows to $512\text{ KB}$ and leaves only $64$ tiles at $N=2048$, increasing cache pressure and load imbalance across 12 threads.

---

## 4. Thread Scaling Results ($B = 128$, `schedule(dynamic, 1)`)

### $N = 4096 \times 4096$ (`137.4 GFLOPs` total work; `blocked_seq` = 64.811 s)
| Threads ($p$) | Mean Time (s) | Min Time (s) | Mean GFLOP/s | Speedup vs $T_{\text{OMP}}(1)$ | Efficiency vs $T_{\text{OMP}}(1)$ | Speedup vs `blocked_seq` |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 61.267 | 54.752 | 2.24 | 1.00× | 100.0% | 1.06× |
| 2 | 28.528 | 28.481 | 4.82 | 2.15× | 107.4% | 2.27× |
| 4 | 12.929 | 12.377 | 10.63 | 4.74× | 118.5% | 5.01× |
| 6 | 16.551 | 14.974 | 8.30 | 3.70× | 61.7% | 3.92× |
| **8** | **10.193** | **9.959** | **13.48** | **6.01×** | **75.1%** | **6.36×** |
| 12 | 12.624 | 11.874 | 10.89 | 4.85× | 40.4% | 5.13× |

### Key Hardware & PDC Observations for Viva Defense
1. **Why is speedup super-linear at $T=2, 4$ for $N=4096$, and why did `blocked_seq` differ from `blocked_omp(1)` at $N=1024, 2048$?**
   - On a hybrid 12th-Gen Intel Core i5-1235U (which combines faster performance cores and slower efficiency cores, inferred from Intel's 12th-Gen hybrid design and the observed ~2× single-thread process variance), the OS scheduler can place one single-thread process (`blocked_seq` at $1024/2048$, or $T=1$ at $4096$) on a slower/lower-clock core while multi-thread runs ($T=2, 4+$) engage higher-throughput cores and aggregate caches.
2. **Why does 8 threads beat 12 threads on $N=2048$ and $N=4096$ under sustained load?**
   - Likely caused by SMT/Hyper-Threading contention on shared execution units, DRAM memory-bandwidth saturation across $128\text{ MiB}$ matrices, and thermal/power throttling under sustained all-thread load (notice single-run $N=4096, T=12$ achieved **8.279 s** / **16.60 GFLOP/s** when cool, vs. **12.624 s** in the sustained suite).
3. **Why zero race conditions and zero false sharing?**
   - Each OpenMP iteration `(ii, jj)` computes one disjoint $B \times B$ output tile of $C$. Only that thread writes to `C[ii:ii+B, jj:jj+B]`; matrices $A$ and $B$ are strictly read-only. Since $B = 128$ doubles ($1024$ bytes per row, 64-byte aligned), distinct tiles never share a 64-byte cache line.
4. **Generated Graphs (`results/plots/`):**
   - [execution_time_vs_threads.png](../results/plots/execution_time_vs_threads.png)
   - [speedup_vs_threads.png](../results/plots/speedup_vs_threads.png)
   - [efficiency_vs_threads.png](../results/plots/efficiency_vs_threads.png)
   - [baseline_comparison.png](../results/plots/baseline_comparison.png)
   - [block_size_tuning.png](../results/plots/block_size_tuning.png)
   - [schedule_comparison.png](../results/plots/schedule_comparison.png)
