# PDC Semester Project Proposal

**Project Title:** Parallel Dense Matrix Multiplication (OpenMP, Cache-Blocked) — Topic #19  
**Course:** Parallel and Distributed Computing (PDC)  
**Group Members:** *(Add 1–3 student names and roll numbers here)*  
**Chosen Parallel Model:** Shared-Memory Multithreading with **OpenMP** (`g++ -O3 -fopenmp -march=native`)  

---

## 1. Problem Size & Justification
We compute the product $C = A \times B$ of two dense double-precision (`64`-bit IEEE 754) matrices up to **$4096 \times 4096$** (with scaling benchmarks across $512 \times 512$, $1024 \times 1024$, $2048 \times 2048$, and $4096 \times 4096$):
- **Computational workload at $4096 \times 4096$:** $2N^3 = 2 \times 4096^3 \approx 1.374 \times 10^{11}$ floating-point operations (~137.4 GFLOPs).
- **Memory footprint:** Three $4096 \times 4096$ `double` matrices ($A$, $B$, $C$) require $3 \times 4096^2 \times 8 \text{ bytes} = 384\text{ MiB}$ ($\approx 402.7\text{ MB}$), far exceeding CPU L1/L2/L3 caches.
- **Why sequential execution is noticeably slow:** A naive sequential $i\text{-}j\text{-}k$ multiplication suffers severe column-major cache misses on $B$ (taking **89.99 s** even at $2048 \times 2048$), and even a cache-blocked sequential execution takes **64.81 s** at $4096 \times 4096$, providing a clear baseline for demonstrating parallel speedup.

## 2. Dataset Generation & Verification
- Inputs $A$ and $B$ are generated deterministically in memory using a 64-bit SplitMix64 PRNG over $[-0.5, 0.5)$ so experiments are 100% reproducible without disk I/O bottlenecks.
- Parallel correctness is verified against sequential execution (`max_abs_err < 1e-9`) on exact and non-block-multiple sizes ($N \in \{4, 63, 64, 65, 129, 255, 513, 1024\}$) and validated at all benchmark sizes via Freivalds' randomized $O(N^2)$ verification ($A(Bx) = Cx$).

## 3. Implementation Plan
1. **Memory & Baseline Kernels (`C++17`):** Implement 64-byte cache-line-aligned row-major matrices (`AlignedMatrix`), naive sequential ($i\text{-}j\text{-}k$), loop-reordered sequential ($i\text{-}k\text{-}j$), and cache-blocked sequential kernels.
2. **Cache Blocking + OpenMP Parallel Kernel:** Partition $C$ into $B \times B$ tiles (`B = 128` selected by tuning) and parallelize over independent output blocks `(ii, jj)` with `#pragma omp parallel for collapse(2) schedule(dynamic, 1)` and a 4-row register-reused $i\text{-}k\text{-}j$ micro-kernel inside each tile, eliminating write races and false sharing.
3. **Correctness Testing & Tuning:** Validate boundary tiles and thread counts ($1$–$12$), and tune tile sizes $B \in \{16, 32, 64, 128, 256\}$.
4. **Performance Evaluation & Reporting:** Measure execution time, GFLOP/s, speedup, and parallel efficiency across $1, 2, 4, 6, 8, 12$ threads, generate graphs with Python (`matplotlib`), and prepare the final report and viva defense.

