#include "matmul.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct CliOptions {
    std::string mode = "test";
    std::string kernel = "blocked_omp";
    std::string schedule = "dynamic";
    int size = 1024;
    int block_size = 128;
    int threads = omp_get_max_threads();
    int runs = 3;
    int warmup = 1;
    bool verify = true;
    bool csv_row = false;
};

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "  --mode <test|single|tune>   Execution mode (default: test)\n"
              << "  --kernel <name>             naive_seq | ikj_seq | blocked_seq | blocked_omp\n"
              << "  --schedule <dynamic|static> OpenMP schedule for blocked_omp (default: dynamic)\n"
              << "  --size <N>                  Matrix dimension N x N (default: 1024)\n"
              << "  --block <B>                 Cache tile size B (default: 128)\n"
              << "  --threads <T>               OpenMP thread count (default: max)\n"
              << "  --runs <R>                  Timed repetitions (default: 3)\n"
              << "  --warmup <W>                Warmup runs before timing (default: 1)\n"
              << "  --no-verify                 Skip Freivalds verification\n"
              << "  --csv-row                   Emit machine-readable CSV row\n";
}

CliOptions parse_args(int argc, char** argv) {
    CliOptions opts;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next_int = [&](const char* flag) -> int {
            if (i + 1 >= argc) {
                throw std::invalid_argument(std::string("Missing integer after ") + flag);
            }
            return std::stoi(argv[++i]);
        };
        auto next_str = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                throw std::invalid_argument(std::string("Missing value after ") + flag);
            }
            return argv[++i];
        };

        if (arg == "--mode") {
            opts.mode = next_str("--mode");
        } else if (arg == "--kernel") {
            opts.kernel = next_str("--kernel");
        } else if (arg == "--schedule") {
            opts.schedule = next_str("--schedule");
            if (opts.schedule != "dynamic" && opts.schedule != "static") {
                throw std::invalid_argument("Invalid schedule (use dynamic or static): " + opts.schedule);
            }
        } else if (arg == "--size") {
            opts.size = next_int("--size");
        } else if (arg == "--block") {
            opts.block_size = next_int("--block");
        } else if (arg == "--threads") {
            opts.threads = next_int("--threads");
        } else if (arg == "--runs") {
            opts.runs = next_int("--runs");
        } else if (arg == "--warmup") {
            opts.warmup = next_int("--warmup");
        } else if (arg == "--no-verify") {
            opts.verify = false;
        } else if (arg == "--csv-row") {
            opts.csv_row = true;
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else {
            throw std::invalid_argument("Unknown argument: " + arg);
        }
    }
    if (opts.size <= 0 || opts.block_size <= 0 || opts.runs <= 0 || opts.warmup < 0 || opts.threads <= 0) {
        throw std::invalid_argument("Invalid numeric parameter (must be positive, warmup >= 0).");
    }
    return opts;
}

struct TimingSummary {
    double min_sec = 0.0;
    double mean_sec = 0.0;
    double max_sec = 0.0;
    double gflops_mean = 0.0;
    double gflops_peak = 0.0;
    double freivalds_err = 0.0;
};

TimingSummary measure_kernel(const pdc::KernelDescriptor& desc,
                             const pdc::AlignedMatrix& a,
                             const pdc::AlignedMatrix& b,
                             pdc::AlignedMatrix& c,
                             int block_size,
                             int threads,
                             bool use_dynamic,
                             int warmup,
                             int runs,
                             bool verify) {
    for (int w = 0; w < warmup; ++w) {
        pdc::run_kernel(desc.kind, a, b, c, block_size, threads, use_dynamic);
    }

    std::vector<double> samples;
    samples.reserve(runs);
    for (int r = 0; r < runs; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        pdc::run_kernel(desc.kind, a, b, c, block_size, threads, use_dynamic);
        const auto t1 = std::chrono::steady_clock::now();
        const std::chrono::duration<double> elapsed = t1 - t0;
        samples.push_back(elapsed.count());
    }

    TimingSummary out;
    out.min_sec = *std::min_element(samples.begin(), samples.end());
    out.max_sec = *std::max_element(samples.begin(), samples.end());
    out.mean_sec = std::accumulate(samples.begin(), samples.end(), 0.0) / static_cast<double>(samples.size());

    const double n = static_cast<double>(a.dim());
    const double flops = 2.0 * n * n * n;
    out.gflops_mean = flops / (out.mean_sec * 1e9);
    out.gflops_peak = flops / (out.min_sec * 1e9);

    if (verify) {
        out.freivalds_err = pdc::freivalds_max_rel_error(a, b, c, 5);
    }
    return out;
}

bool run_known_4x4_test() {
    pdc::AlignedMatrix a(4), b(4), c(4);
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            a(i, j) = static_cast<double>(i * 4 + j + 1);
            b(i, j) = static_cast<double>((i == j) ? 2.0 : (i - j));
        }
    }
    pdc::AlignedMatrix ref(4);
    pdc::matmul_naive_seq(a.data(), b.data(), ref.data(), 4);

    // Check against exact hand-verified row 0: [1,2,3,4] * B
    // Col 0: 1*2 + 2*1 + 3*2 + 4*3 = 2 + 2 + 6 + 12 = 22
    const double expected_c00 = 22.0;
    if (std::abs(ref(0, 0) - expected_c00) > 1e-12) {
        std::cerr << "[FAIL] Known 4x4 analytic check failed: got " << ref(0, 0) << ", expected " << expected_c00 << "\n";
        return false;
    }

    for (const auto& desc : pdc::kernel_catalog()) {
        pdc::run_kernel(desc.kind, a, b, c, 2, 4);
        const auto diff = pdc::compare_matrices(ref, c);
        if (diff.max_abs_err > 1e-12) {
            std::cerr << "[FAIL] 4x4 kernel " << desc.cli_name << " abs_err=" << diff.max_abs_err << "\n";
            return false;
        }
    }
    std::cout << "[PASS] Known 4x4 analytic test across all 4 kernels\n";
    return true;
}

int run_test_suite() {
    if (!run_known_4x4_test()) {
        return 1;
    }

    const std::vector<int> test_sizes = {63, 64, 65, 129, 255, 513};
    const std::vector<int> block_sizes = {16, 32, 64};
    const std::vector<int> thread_counts = {1, 2, 4, 8, 12};

    for (int n : test_sizes) {
        pdc::AlignedMatrix a(n), b(n), ref(n), cand(n);
        a.fill_deterministic(101ULL + n);
        b.fill_deterministic(202ULL + n);

        pdc::matmul_naive_seq(a.data(), b.data(), ref.data(), n);

        // Verify ikj_seq
        pdc::matmul_ikj_seq(a.data(), b.data(), cand.data(), n);
        auto diff_ikj = pdc::compare_matrices(ref, cand);
        if (diff_ikj.max_abs_err > 1e-9) {
            std::cerr << "[FAIL] ikj_seq N=" << n << " max_abs_err=" << diff_ikj.max_abs_err << "\n";
            return 1;
        }

        // Verify blocked_seq and blocked_omp across multiple block sizes and thread counts
        for (int bs : block_sizes) {
            pdc::matmul_blocked_seq(a.data(), b.data(), cand.data(), n, bs);
            auto diff_bseq = pdc::compare_matrices(ref, cand);
            if (diff_bseq.max_abs_err > 1e-9) {
                std::cerr << "[FAIL] blocked_seq N=" << n << " B=" << bs << " max_abs_err=" << diff_bseq.max_abs_err << "\n";
                return 1;
            }

            for (int t : thread_counts) {
                for (bool dyn : {false, true}) {
                    pdc::matmul_blocked_omp(a.data(), b.data(), cand.data(), n, bs, t, dyn);
                    auto diff_omp = pdc::compare_matrices(ref, cand);
                    const double freiv = pdc::freivalds_max_rel_error(a, b, cand, 3);
                    if (diff_omp.max_abs_err > 1e-9 || freiv > 1e-10) {
                        std::cerr << "[FAIL] blocked_omp N=" << n << " B=" << bs << " T=" << t
                                  << " dyn=" << dyn << " max_abs_err=" << diff_omp.max_abs_err
                                  << " freivalds=" << freiv << "\n";
                        return 1;
                    }
                }
            }
        }
        std::cout << "[PASS] N=" << std::setw(3) << n
                  << " (non-multiple & boundary tile checks, B={16,32,64}, T={1,2,4,8,12})\n";
    }

    // Also test non-trivial size N=1024 exact comparison between blocked_seq and blocked_omp
    {
        const int n = 1024;
        pdc::AlignedMatrix a(n), b(n), ref(n), cand(n);
        a.fill_deterministic(777ULL);
        b.fill_deterministic(888ULL);
        pdc::matmul_blocked_seq(a.data(), b.data(), ref.data(), n, 64);
        pdc::matmul_blocked_omp(a.data(), b.data(), cand.data(), n, 64, 12);
        const auto diff = pdc::compare_matrices(ref, cand);
        const double freiv = pdc::freivalds_max_rel_error(a, b, cand, 5);
        if (diff.max_abs_err > 1e-9 || freiv > 1e-10) {
            std::cerr << "[FAIL] N=1024 exact seq vs omp diff=" << diff.max_abs_err << " freiv=" << freiv << "\n";
            return 1;
        }
        std::cout << "[PASS] N=1024 blocked_seq vs blocked_omp(12T): max_abs_err="
                  << std::scientific << diff.max_abs_err << ", freivalds_rel_err=" << freiv << std::defaultfloat << "\n";
    }

    std::cout << "ALL CORRECTNESS TESTS PASSED.\n";
    return 0;
}

int run_single_mode(const CliOptions& opts) {
    const auto* desc = pdc::find_kernel(opts.kernel);
    if (!desc) {
        std::cerr << "Unknown kernel: " << opts.kernel << "\n";
        return 1;
    }

    pdc::AlignedMatrix a(opts.size), b(opts.size), c(opts.size);
    a.fill_deterministic(42ULL);
    b.fill_deterministic(1337ULL);

    const int eff_block = desc->uses_block ? opts.block_size : 0;
    const int eff_threads = desc->uses_threads ? opts.threads : 1;
    const bool use_dynamic = (opts.schedule == "dynamic");
    const char* eff_sched = desc->uses_threads ? opts.schedule.c_str() : "none";

    const auto stats = measure_kernel(*desc, a, b, c, opts.block_size, opts.threads, use_dynamic, opts.warmup, opts.runs, opts.verify);
    if (opts.verify && stats.freivalds_err > 1e-9) {
        std::cerr << "[ERROR] Verification failed! Freivalds rel err = " << stats.freivalds_err << "\n";
        return 2;
    }

    if (opts.csv_row) {
        std::cout << desc->cli_name << ","
                  << eff_sched << ","
                  << opts.size << ","
                  << eff_block << ","
                  << eff_threads << ","
                  << opts.runs << ","
                  << std::fixed << std::setprecision(6)
                  << stats.min_sec << ","
                  << stats.mean_sec << ","
                  << stats.max_sec << ","
                  << std::setprecision(3)
                  << stats.gflops_mean << ","
                  << stats.gflops_peak << ","
                  << std::scientific << std::setprecision(3)
                  << stats.freivalds_err << "\n";
    } else {
        std::cout << "Kernel:        " << desc->label << " (" << desc->cli_name << ")\n"
                  << "Schedule:      " << eff_sched << "\n"
                  << "Matrix Size:   " << opts.size << " x " << opts.size << "\n"
                  << "Block Size:    " << eff_block << "\n"
                  << "Threads:       " << eff_threads << "\n"
                  << "Min Time (s):  " << std::fixed << std::setprecision(4) << stats.min_sec << "\n"
                  << "Mean Time (s): " << stats.mean_sec << "\n"
                  << "GFLOP/s (mean):" << std::setprecision(2) << stats.gflops_mean << "\n"
                  << "Freivalds Err: " << std::scientific << std::setprecision(3) << stats.freivalds_err << "\n";
    }
    return 0;
}

int run_tune_mode(const CliOptions& opts) {
    const std::vector<int> block_sizes = {16, 32, 64, 128, 256};
    pdc::AlignedMatrix a(opts.size), b(opts.size), c(opts.size);
    a.fill_deterministic(42ULL);
    b.fill_deterministic(1337ULL);

    const auto* seq_desc = pdc::find_kernel("blocked_seq");
    const auto* omp_desc = pdc::find_kernel("blocked_omp");

    const bool use_dynamic = (opts.schedule == "dynamic");
    if (opts.csv_row) {
        std::cout << "kernel,schedule,size,block_size,threads,runs,min_sec,mean_sec,max_sec,gflops_mean,gflops_peak,freivalds_err\n";
    } else {
        std::cout << "Block Size Tuning (N=" << opts.size << ", schedule=" << opts.schedule
                  << ", threads=" << opts.threads << ", runs=" << opts.runs << ")\n";
    }

    for (int bs : block_sizes) {
        for (const auto* desc : {seq_desc, omp_desc}) {
            const int eff_threads = desc->uses_threads ? opts.threads : 1;
            const char* eff_sched = desc->uses_threads ? opts.schedule.c_str() : "none";
            const auto stats = measure_kernel(*desc, a, b, c, bs, eff_threads, use_dynamic, opts.warmup, opts.runs, opts.verify);
            if (opts.verify && stats.freivalds_err > 1e-9) {
                std::cerr << "[ERROR] Verification failed during tuning at B=" << bs << "\n";
                return 2;
            }
            if (opts.csv_row) {
                std::cout << desc->cli_name << "," << eff_sched << "," << opts.size << "," << bs << "," << eff_threads << "," << opts.runs << ","
                          << std::fixed << std::setprecision(6) << stats.min_sec << "," << stats.mean_sec << "," << stats.max_sec << ","
                          << std::setprecision(3) << stats.gflops_mean << "," << stats.gflops_peak << ","
                          << std::scientific << std::setprecision(3) << stats.freivalds_err << "\n";
            } else {
                std::cout << "  " << std::left << std::setw(12) << desc->cli_name
                          << " sched=" << std::setw(8) << eff_sched
                          << " B=" << std::setw(4) << bs
                          << " T=" << std::setw(3) << eff_threads
                          << " mean=" << std::fixed << std::setprecision(4) << stats.mean_sec << " s"
                          << " (" << std::setprecision(2) << stats.gflops_mean << " GFLOP/s)\n";
            }
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const CliOptions opts = parse_args(argc, argv);
        if (opts.mode == "test") {
            return run_test_suite();
        }
        if (opts.mode == "single") {
            return run_single_mode(opts);
        }
        if (opts.mode == "tune") {
            return run_tune_mode(opts);
        }
        std::cerr << "Unknown mode: " << opts.mode << "\n";
        print_usage(argv[0]);
        return 1;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}

