"""Generate publication-quality performance plots from benchmark CSV outputs."""

from __future__ import annotations

import csv
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

# Ensure matplotlib writes font/config cache to a writable workspace temp folder.
mpl_cache = RESULTS_DIR / ".mplconfig"
mpl_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(mpl_cache))

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


def load_csv(path: Path) -> list[dict[str, str]]:
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = raw.decode("utf-16")
    else:
        text = raw.decode("utf-8-sig")
    return list(csv.DictReader(text.splitlines()))


def style_axes(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, fontsize=10.5)
    ax.set_ylabel(ylabel, fontsize=10.5)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_scaling(rows: list[dict[str, str]]) -> None:
    scaling = [r for r in rows if r["suite"] == "scaling" and r["kernel"] == "blocked_omp"]
    seq_rows = {int(r["size"]): float(r["mean_sec"]) for r in rows if r["suite"] == "scaling" and r["kernel"] == "blocked_seq"}
    sizes = sorted({int(r["size"]) for r in scaling})
    colors = {1024: "#1f77b4", 2048: "#ff7f0e", 4096: "#2ca02c"}
    markers = {1024: "o", 2048: "s", 4096: "^"}

    # 1. Execution Time vs Threads
    fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
    for n in sizes:
        pts = sorted([r for r in scaling if int(r["size"]) == n], key=lambda r: int(r["threads"]))
        ts = [int(r["threads"]) for r in pts]
        times = [float(r["mean_sec"]) for r in pts]
        ax.plot(ts, times, marker=markers[n], linewidth=2.2, color=colors[n], label=f"N = {n} (OMP, B=128)")
        if n in seq_rows:
            ax.axhline(seq_rows[n], linestyle=":", color=colors[n], alpha=0.65, label=f"N = {n} Blocked Seq ({seq_rows[n]:.2f}s)")
    ax.set_yscale("log")
    ax.set_xticks([1, 2, 4, 6, 8, 12])
    style_axes(ax, "Execution Time vs. OpenMP Thread Count (Log Scale)", "Number of Threads", "Mean Execution Time (seconds)")
    ax.legend(fontsize=8.5, ncol=2)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "execution_time_vs_threads.png")
    plt.close(fig)

    # 2. Speedup vs Threads (relative to 1-thread OpenMP T(1), with Ideal Linear reference)
    omp1_map = {
        int(r["size"]): float(r["mean_sec"])
        for r in scaling
        if int(r["threads"]) == 1
    }

    fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=200)
    all_ts = [1, 2, 4, 6, 8, 12]
    ax.plot(all_ts, all_ts, "k--", linewidth=1.6, alpha=0.75, label="Ideal Linear Speedup (S = p)")
    annot_offsets = {1024: (0, -13), 2048: (0, 8), 4096: (0, 8)}
    for n in sizes:
        pts = sorted([r for r in scaling if int(r["size"]) == n], key=lambda r: int(r["threads"]))
        ts = [int(r["threads"]) for r in pts]
        sp = [omp1_map[n] / float(r["mean_sec"]) for r in pts]
        ax.plot(ts, sp, marker=markers[n], linewidth=2.2, color=colors[n], label=f"N = {n} x {n}")
        for x, y in zip(ts, sp):
            if x in (4, 8, 12):
                ox, oy = annot_offsets[n]
                ax.annotate(f"{y:.2f}x", (x, y), textcoords="offset points", xytext=(ox, oy), ha="center", fontsize=8, color=colors[n], fontweight="bold")
    ax.set_xticks(all_ts)
    ax.set_ylim(0, 12.8)
    style_axes(ax, "Parallel Speedup vs. Threads (Baseline: 1-Thread Tiled Kernel)", "Number of Threads (p)", "Speedup S(p) = T(1) / T(p)")
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "speedup_vs_threads.png")
    plt.close(fig)

    # 3. Parallel Efficiency vs Threads
    fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=200)
    ax.axhline(100.0, linestyle="--", color="black", alpha=0.65, label="Ideal Efficiency (100%)")
    eff_offsets = {1024: (0, -13), 2048: (0, 8), 4096: (0, 8)}
    for n in sizes:
        pts = sorted([r for r in scaling if int(r["size"]) == n], key=lambda r: int(r["threads"]))
        ts = [int(r["threads"]) for r in pts]
        eff = [((omp1_map[n] / float(r["mean_sec"])) / int(r["threads"])) * 100.0 for r in pts]
        ax.plot(ts, eff, marker=markers[n], linewidth=2.2, color=colors[n], label=f"N = {n} x {n}")
        for x, y in zip(ts, eff):
            if x in (4, 8, 12):
                ox, oy = eff_offsets[n]
                ax.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(ox, oy), ha="center", fontsize=8, color=colors[n], fontweight="bold")
    ax.set_xticks(all_ts)
    ax.set_ylim(0, 132)
    style_axes(ax, "Parallel Efficiency vs. Number of Threads", "Number of Threads (p)", "Efficiency E(p) = S(p) / p (%)")
    ax.legend(fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "efficiency_vs_threads.png")
    plt.close(fig)


def plot_baselines(rows: list[dict[str, str]]) -> None:
    base = [r for r in rows if r["suite"] == "baseline"]
    if not base:
        return

    sizes = sorted({int(r["size"]) for r in base})
    kernels = [
        ("naive_seq", "Naive Seq (i-j-k)", "#d62728"),
        ("ikj_seq", "Reordered Seq (i-k-j)", "#9467bd"),
        ("blocked_seq", "Cache-Blocked Seq", "#ff7f0e"),
        ("blocked_omp", "Cache-Blocked OpenMP (12T)", "#2ca02c"),
    ]

    fig, ax = plt.subplots(figsize=(9, 5), dpi=200)
    x_positions = list(range(len(sizes)))
    width = 0.2
    for idx, (kname, label, color) in enumerate(kernels):
        vals = []
        for n in sizes:
            # For blocked_seq and blocked_omp(12T), reuse scaling measurements when not duplicated in baseline.
            match = [r for r in base if int(r["size"]) == n and r["kernel"] == kname]
            if not match and kname == "blocked_seq":
                match = [r for r in rows if r["suite"] == "scaling" and int(r["size"]) == n and r["kernel"] == "blocked_seq"]
            if not match and kname == "blocked_omp":
                match = [r for r in rows if r["suite"] == "scaling" and int(r["size"]) == n and r["kernel"] == "blocked_omp" and int(r["threads"]) == 12]
            vals.append(float(match[0]["mean_sec"]) if match else 0.0)
        offsets = [x + (idx - 1.5) * width for x in x_positions]
        bars = ax.bar(offsets, vals, width=width, label=label, color=color, alpha=0.9)
        for bar, v in zip(bars, vals):
            if v > 0:
                ax.annotate(
                    f"{v:.2f}s" if v < 10 else f"{v:.1f}s",
                    (bar.get_x() + bar.get_width() / 2, v),
                    textcoords="offset points",
                    xytext=(0, 4),
                    ha="center",
                    fontsize=7.5,
                    rotation=0,
                )

    ax.set_yscale("log")
    ax.set_xticks(x_positions)
    ax.set_xticklabels([f"{n} x {n}" for n in sizes])
    style_axes(ax, "Algorithmic + Parallel Speedup Comparison (Log Scale)", "Matrix Size", "Mean Execution Time (seconds)")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "baseline_comparison.png")
    plt.close(fig)


def plot_tuning(tune_rows: list[dict[str, str]]) -> None:
    if not tune_rows:
        return
    seq = sorted([r for r in tune_rows if r["kernel"] == "blocked_seq"], key=lambda r: int(r["block_size"]))
    omp = sorted([r for r in tune_rows if r["kernel"] == "blocked_omp"], key=lambda r: int(r["block_size"]))
    blocks = [int(r["block_size"]) for r in omp]
    x = list(range(len(blocks)))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=200)
    seq_gf = [float(r["gflops_mean"]) for r in seq]
    omp_gf = [float(r["gflops_mean"]) for r in omp]

    b1 = ax.bar([i - width / 2 for i in x], seq_gf, width=width, label="Blocked Sequential (1T)", color="#ff7f0e")
    b2 = ax.bar([i + width / 2 for i in x], omp_gf, width=width, label="Blocked OpenMP (12T)", color="#1f77b4")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([f"B = {b}" for b in blocks])
    style_axes(ax, "Cache Block Size Tuning at N = 2048", "Tile / Block Size (B x B)", "Throughput (GFLOP/s, higher is better)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "block_size_tuning.png")
    plt.close(fig)


def plot_schedule_comparison(rows: list[dict[str, str]]) -> None:
    sched_rows = [r for r in rows if r["suite"] == "schedule"]
    if not sched_rows:
        return
    sizes = sorted({int(r["size"]) for r in sched_rows})
    x = list(range(len(sizes)))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=200)
    for idx, (sched, color) in enumerate([("static", "#7f7f7f"), ("dynamic", "#2ca02c")]):
        vals = []
        for n in sizes:
            match = [r for r in sched_rows if int(r["size"]) == n and r["schedule"] == sched]
            vals.append(float(match[0]["gflops_mean"]) if match else 0.0)
        bars = ax.bar([i + (idx - 0.5) * width for i in x], vals, width=width, label=f"schedule({sched})", color=color)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{n} x {n}" for n in sizes])
    style_axes(ax, "OpenMP Static vs. Dynamic Scheduling (12 Threads, B = 128)", "Matrix Size", "Throughput (GFLOP/s)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "schedule_comparison.png")
    plt.close(fig)


def main() -> int:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    scaling_path = RESULTS_DIR / "scaling_results.csv"
    tuning_path = RESULTS_DIR / "tuning_results.csv"

    if not scaling_path.exists():
        raise FileNotFoundError(f"Missing {scaling_path}. Run scripts/run_benchmarks.py first.")

    rows = load_csv(scaling_path)
    plot_scaling(rows)
    plot_baselines(rows)
    plot_schedule_comparison(rows)

    if tuning_path.exists():
        plot_tuning(load_csv(tuning_path))

    print(f"Generated plots in {PLOTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

