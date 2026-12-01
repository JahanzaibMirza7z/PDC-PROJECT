# PDC-PROJECT

**Parallel Dense Matrix Multiplication (OpenMP, Cache-Blocked) — Topic #19**

This project implements and benchmarks progressive algorithmic and shared-memory parallel optimizations for dense double-precision matrix multiplication ($C = A \times B$):

- `naive_seq`: Standard $i\text{-}j\text{-}k$ sequential baseline
- `ikj_seq`: Loop-reordered $i\text{-}k\text{-}j$ sequential kernel with 4-row register reuse and SIMD-friendly unit-stride access
- `blocked_seq`: Cache-blocked (tiled) sequential kernel
- `blocked_omp`: Cache-blocked OpenMP parallel kernel (`collapse(2)` over independent output tiles)

## Project Structure

```text
PDC-PROJECT/
├── README.md
└── pdc project/
    ├── Makefile                  # Build and helper targets
    ├── src/
    │   ├── main.cpp              # CLI entry point (test, single, tune modes)
    │   └── matmul.hpp            # AlignedMatrix, kernels, and Freivalds' verification
    ├── scripts/
    │   ├── run_benchmarks.py     # Automated scaling, baseline, and schedule benchmark runner
    │   └── plot_results.py       # Generates PNG charts from CSV outputs
    ├── docs/
    │   ├── proposal.md
    │   └── report_notes.md
    ├── bin/
    │   └── matmul.exe            # Compiled binary
    └── results/
        ├── scaling_results.csv
        ├── tuning_results.csv
        └── plots/                # Generated performance graphs (.png)
```

---

## Prerequisites

- **C++17 compiler with OpenMP support:** `g++` (e.g., MSYS2 UCRT64 GCC)
- **Make (optional):** `mingw32-make` (on Windows) or `make`
- **Python 3** with `matplotlib` for plotting:
  ```powershell
  pip install matplotlib
  ```

---

## Step-by-Step Instructions (Run from Scratch in Windows PowerShell)

### Step 1: Navigate to the project directory
All build, test, and script commands run from inside `pdc project/`:
```powershell
cd "pdc project"
```

### Step 2: Clean previous build artifacts *(optional)*
Removes the existing `bin/` directory for a fresh build:
```powershell
mingw32-make clean
```

### Step 3: Compile the C++ binary
Build `bin/matmul.exe` using `mingw32-make`:
```powershell
mingw32-make
```
Or compile directly with `g++`:
```powershell
mkdir -Force bin
g++ -O3 -fopenmp -march=native -std=c++17 -Wall -Wextra -Wpedantic src/main.cpp -o bin/matmul.exe -fopenmp
```

### Step 4: Run the correctness test suite
Verifies all four kernels across known $4\times 4$ cases, non-block-multiple matrix sizes (`63, 64, 65, 129, 255, 513`), exact sequential-vs-parallel comparison at $N=1024$, and Freivalds' randomized verification:
```powershell
.\bin\matmul.exe --mode test
```
Expected output ends with: `ALL CORRECTNESS TESTS PASSED.`

### Step 5: Run block-size tuning *(optional preview)*
Evaluates tile sizes $B \in \{16, 32, 64, 128, 256\}$ at $N = 2048$ on `blocked_seq` and `blocked_omp` (12 threads) and prints throughput to the console:
```powershell
.\bin\matmul.exe --mode tune --size 2048 --runs 3 --threads 12 --schedule dynamic
```

### Step 6: Run the full benchmark suite
Runs thread scaling ($N \in \{1024, 2048, 4096\}$, threads $\in \{1, 2, 4, 6, 8, 12\}$), baseline progression (`naive_seq`, `ikj_seq`, `blocked_seq`, `blocked_omp`), and OpenMP `static` vs `dynamic` scheduling, saving results to `results/scaling_results.csv` (and `results/tuning_results.csv` when `--run-tune` is passed):
```powershell
python scripts/run_benchmarks.py --run-tune
```
*(Omit `--run-tune` to skip re-running the block-size tuning CSV. Note that the full suite takes roughly 8–12 minutes due to large $2048\times 2048$ naive and $4096\times 4096$ sequential runs.)*

### Step 7: Generate all performance plots
Reads `results/scaling_results.csv` and `results/tuning_results.csv` to generate 6 PNG graphs in `results/plots/`:
```powershell
python scripts/plot_results.py
```
Generated plots:
- `execution_time_vs_threads.png`
- `speedup_vs_threads.png`
- `efficiency_vs_threads.png`
- `baseline_comparison.png`
- `block_size_tuning.png`
- `schedule_comparison.png`

---

## Quick Live Demo (Viva / Presentation)

For a fast live demonstration (~30 seconds total) without running the full benchmark suite:

```powershell
# 1. Verify correctness
.\bin\matmul.exe --mode test

# 2. Slow naive sequential baseline at N=1024
.\bin\matmul.exe --mode single --kernel naive_seq --size 1024 --runs 1 --warmup 0

# 3. Fast cache-blocked OpenMP parallel run at N=1024 (8 threads, B=128)
.\bin\matmul.exe --mode single --kernel blocked_omp --size 1024 --block 128 --threads 8 --schedule dynamic --runs 3

# 4. Open generated plots folder
explorer results\plots
```

---

## CLI Options Reference (`bin/matmul.exe`)

| Option | Values / Default | Description |
| :--- | :--- | :--- |
| `--mode` | `test` \| `single` \| `tune` *(default: `test`)* | Execution mode |
| `--kernel` | `naive_seq` \| `ikj_seq` \| `blocked_seq` \| `blocked_omp` *(default: `blocked_omp`)* | Matrix multiplication kernel |
| `--schedule` | `dynamic` \| `static` *(default: `dynamic`)* | OpenMP loop schedule for `blocked_omp` |
| `--size` | Integer $N > 0$ *(default: `1024`)* | Matrix dimension ($N \times N$) |
| `--block` | Integer $B > 0$ *(default: `128`)* | Cache tile/block size ($B \times B$) |
| `--threads` | Integer $T > 0$ *(default: max OpenMP threads)* | OpenMP thread count |
| `--runs` | Integer $R > 0$ *(default: `3`)* | Number of timed repetitions |
| `--warmup` | Integer $W \ge 0$ *(default: `1`)* | Warmup runs before timing |
| `--no-verify` | Flag | Skip Freivalds' verification |
| `--csv-row` | Flag | Emit machine-readable CSV output |
