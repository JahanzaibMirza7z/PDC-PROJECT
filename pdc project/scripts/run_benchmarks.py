"""Benchmark orchestrator for Cache-Blocked OpenMP Dense Matrix Multiplication."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "bin" / "matmul.exe"
RESULTS_DIR = ROOT / "results"

CSV_FIELDS = [
    "suite",
    "kernel",
    "schedule",
    "size",
    "block_size",
    "threads",
    "runs",
    "min_sec",
    "mean_sec",
    "max_sec",
    "gflops_mean",
    "gflops_peak",
    "freivalds_err",
    "speedup_vs_blocked_seq",
    "efficiency_vs_blocked_seq_pct",
    "speedup_vs_omp1",
    "efficiency_omp1_pct",
]


def run_single(
    suite: str,
    kernel: str,
    size: int,
    block_size: int = 128,
    threads: int = 1,
    schedule: str = "dynamic",
    runs: int = 3,
    warmup: int = 1,
) -> dict[str, str]:
    """Execute one benchmark configuration via matmul.exe and parse its CSV row."""
    cmd = [
        str(BIN),
        "--mode", "single",
        "--kernel", kernel,
        "--schedule", schedule,
        "--size", str(size),
        "--block", str(block_size),
        "--threads", str(threads),
        "--runs", str(runs),
        "--warmup", str(warmup),
        "--csv-row",
    ]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    line = proc.stdout.strip().splitlines()[-1]
    parts = line.split(",")
    if len(parts) != 12:
        raise RuntimeError(f"Unexpected CSV output from matmul.exe: {line}")

    row = {
        "suite": suite,
        "kernel": parts[0],
        "schedule": parts[1],
        "size": parts[2],
        "block_size": parts[3],
        "threads": parts[4],
        "runs": parts[5],
        "min_sec": parts[6],
        "mean_sec": parts[7],
        "max_sec": parts[8],
        "gflops_mean": parts[9],
        "gflops_peak": parts[10],
        "freivalds_err": parts[11],
        "speedup_vs_blocked_seq": "",
        "efficiency_vs_blocked_seq_pct": "",
        "speedup_vs_omp1": "",
        "efficiency_omp1_pct": "",
    }
    print(
        f"[{suite:8s}] {row['kernel']:11s} sched={row['schedule']:7s} "
        f"N={int(row['size']):4d} B={int(row['block_size']):3d} T={int(row['threads']):2d} -> "
        f"mean={float(row['mean_sec']):7.3f}s (min={float(row['min_sec']):7.3f}s, "
        f"{float(row['gflops_mean']):6.2f} GFLOP/s, err={row['freivalds_err']})",
        flush=True,
    )
    return row


def enrich_and_write(rows: list[dict[str, str]], out_csv: Path) -> None:
    """Compute speedup and efficiency against blocked_seq and 1-thread OpenMP at each N."""
    seq_baseline: dict[int, float] = {}
    omp1_baseline: dict[int, float] = {}
    for row in rows:
        n = int(row["size"])
        if row["kernel"] == "blocked_seq":
            if row["suite"] == "scaling" or n not in seq_baseline:
                seq_baseline[n] = float(row["mean_sec"])
        elif row["suite"] == "scaling" and row["kernel"] == "blocked_omp" and int(row["threads"]) == 1:
            omp1_baseline[n] = float(row["mean_sec"])

    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            n = int(row["size"])
            t_mean = float(row["mean_sec"])
            threads = int(row["threads"])
            out_row = dict(row)
            if n in seq_baseline and t_mean > 0.0:
                speedup = seq_baseline[n] / t_mean
                eff = (speedup / threads) * 100.0
                out_row["speedup_vs_blocked_seq"] = f"{speedup:.4f}"
                out_row["efficiency_vs_blocked_seq_pct"] = f"{eff:.2f}"
            if n in omp1_baseline and t_mean > 0.0:
                sp1 = omp1_baseline[n] / t_mean
                eff1 = (sp1 / threads) * 100.0
                out_row["speedup_vs_omp1"] = f"{sp1:.4f}"
                out_row["efficiency_omp1_pct"] = f"{eff1:.2f}"
            writer.writerow(out_row)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full PDC matrix multiplication benchmarks.")
    parser.add_argument("--block", type=int, default=128, help="Tile block size (default: 128)")
    parser.add_argument("--include-naive-4096", action="store_true", help="Also run naive_seq at N=4096 (~15+ min)")
    parser.add_argument("--run-tune", action="store_true", help="Re-run block-size tuning at N=2048")
    args = parser.parse_args()

    if not BIN.exists():
        print(f"Binary not found at {BIN}. Build it first.", file=sys.stderr)
        return 1

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = RESULTS_DIR / "scaling_results.csv"
    rows: list[dict[str, str]] = []

    def record(row: dict[str, str]) -> None:
        rows.append(row)
        enrich_and_write(rows, out_csv)

    if args.run_tune:
        tune_cmd = [
            str(BIN), "--mode", "tune", "--size", "2048",
            "--runs", "3", "--threads", "12", "--schedule", "dynamic", "--csv-row",
        ]
        proc = subprocess.run(tune_cmd, cwd=ROOT, capture_output=True, text=True, check=True)
        (RESULTS_DIR / "tuning_results.csv").write_text(proc.stdout, encoding="utf-8")
        print("Saved results/tuning_results.csv", flush=True)

    # 1. Thread scaling suite (N = 1024, 2048, 4096; T = 1, 2, 4, 6, 8, 12)
    configs = [
        (1024, 3, {1: (3, 1), 2: (3, 1), 4: (3, 1), 6: (3, 1), 8: (3, 1), 12: (3, 1)}),
        (2048, 3, {1: (3, 1), 2: (3, 1), 4: (3, 1), 6: (3, 1), 8: (3, 1), 12: (3, 1)}),
        (4096, 2, {1: (2, 0), 2: (2, 1), 4: (3, 1), 6: (3, 1), 8: (3, 1), 12: (3, 1)}),
    ]
    for n, seq_runs, omp_cfg in configs:
        record(run_single("scaling", "blocked_seq", n, block_size=args.block, threads=1, schedule="dynamic", runs=seq_runs, warmup=1))
        for t, (runs, warmup) in omp_cfg.items():
            record(run_single("scaling", "blocked_omp", n, block_size=args.block, threads=t, schedule="dynamic", runs=runs, warmup=warmup))

    # 2. Algorithmic progression baselines (Naive i-j-k -> i-k-j -> Blocked Seq -> Blocked OMP 12T)
    record(run_single("baseline", "naive_seq", 512, block_size=args.block, threads=1, schedule="dynamic", runs=3, warmup=0))
    record(run_single("baseline", "ikj_seq", 512, block_size=args.block, threads=1, schedule="dynamic", runs=3, warmup=1))
    record(run_single("baseline", "blocked_seq", 512, block_size=args.block, threads=1, schedule="dynamic", runs=3, warmup=1))
    record(run_single("baseline", "blocked_omp", 512, block_size=args.block, threads=12, schedule="dynamic", runs=3, warmup=1))

    for n, naive_runs, ikj_runs in [(1024, 2, 3), (2048, 1, 2)]:
        record(run_single("baseline", "naive_seq", n, block_size=args.block, threads=1, schedule="dynamic", runs=naive_runs, warmup=0))
        record(run_single("baseline", "ikj_seq", n, block_size=args.block, threads=1, schedule="dynamic", runs=ikj_runs, warmup=1))

    if args.include_naive_4096:
        record(run_single("baseline", "naive_seq", 4096, block_size=args.block, threads=1, schedule="dynamic", runs=1, warmup=0))
        record(run_single("baseline", "ikj_seq", 4096, block_size=args.block, threads=1, schedule="dynamic", runs=1, warmup=0))

    # 3. Schedule comparison on hybrid P/E architecture (static vs dynamic at 12 threads)
    for n in [2048, 4096]:
        for sched in ["static", "dynamic"]:
            record(run_single("schedule", "blocked_omp", n, block_size=args.block, threads=12, schedule=sched, runs=3, warmup=1))

    print(f"\nBenchmark suite complete. Saved {out_csv}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
