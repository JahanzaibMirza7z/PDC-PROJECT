#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace pdc {

/**
 * @brief 64-byte cache-line aligned contiguous 2D matrix stored in row-major order.
 */
class AlignedMatrix {
public:
    AlignedMatrix() = default;

    explicit AlignedMatrix(int n) : n_(n) {
        if (n_ <= 0) {
            throw std::invalid_argument("Matrix dimension must be positive.");
        }
        const std::size_t count = static_cast<std::size_t>(n_) * static_cast<std::size_t>(n_);
        const std::size_t bytes = count * sizeof(double);
#ifdef _WIN32
        data_ = static_cast<double*>(_aligned_malloc(bytes, 64));
#else
        // std::aligned_alloc requires size to be a multiple of alignment
        const std::size_t padded_bytes = ((bytes + 63) / 64) * 64;
        data_ = static_cast<double*>(std::aligned_alloc(64, padded_bytes));
#endif
        if (!data_) {
            throw std::bad_alloc();
        }
    }

    ~AlignedMatrix() { release(); }

    AlignedMatrix(const AlignedMatrix&) = delete;
    AlignedMatrix& operator=(const AlignedMatrix&) = delete;

    AlignedMatrix(AlignedMatrix&& other) noexcept : n_(other.n_), data_(other.data_) {
        other.n_ = 0;
        other.data_ = nullptr;
    }

    AlignedMatrix& operator=(AlignedMatrix&& other) noexcept {
        if (this != &other) {
            release();
            n_ = other.n_;
            data_ = other.data_;
            other.n_ = 0;
            other.data_ = nullptr;
        }
        return *this;
    }

    int dim() const noexcept { return n_; }
    std::size_t total_elements() const noexcept {
        return static_cast<std::size_t>(n_) * static_cast<std::size_t>(n_);
    }

    double* data() noexcept { return data_; }
    const double* data() const noexcept { return data_; }

    double& operator()(int row, int col) noexcept {
        return data_[static_cast<std::size_t>(row) * n_ + col];
    }
    double operator()(int row, int col) const noexcept {
        return data_[static_cast<std::size_t>(row) * n_ + col];
    }

    void fill_zero() noexcept {
        std::fill_n(data_, total_elements(), 0.0);
    }

    /**
     * @brief Fills matrix deterministically with values in [-0.5, 0.5] using SplitMix64.
     */
    void fill_deterministic(std::uint64_t seed) noexcept {
        const std::size_t total = total_elements();
        for (std::size_t idx = 0; idx < total; ++idx) {
            std::uint64_t z = seed + idx * 0x9e3779b97f4a7c15ULL;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            z = z ^ (z >> 31);
            // Convert upper 53 bits to uniform [0, 1) then shift to [-0.5, 0.5).
            const double unit = static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
            data_[idx] = unit - 0.5;
        }
    }

private:
    int n_ = 0;
    double* data_ = nullptr;

    void release() noexcept {
        if (data_) {
#ifdef _WIN32
            _aligned_free(data_);
#else
            std::free(data_);
#endif
            data_ = nullptr;
        }
        n_ = 0;
    }
};

namespace detail {

inline void zero_tile(double* __restrict__ c,
                      int n,
                      int i_begin, int i_end,
                      int j_begin, int j_end) noexcept {
    for (int i = i_begin; i < i_end; ++i) {
        double* row = c + static_cast<std::size_t>(i) * n;
        std::fill(row + j_begin, row + j_end, 0.0);
    }
}

/**
 * @brief Accumulates C[i_begin:i_end, j_begin:j_end] += A[i_begin:i_end, k_begin:k_end] * B[k_begin:k_end, j_begin:j_end].
 * Uses i-k-j loop order so inner accesses to B and C are unit-stride for cache locality and SIMD vectorization.
 */
inline void accumulate_tile_ikj(const double* __restrict__ a,
                                const double* __restrict__ b,
                                double* __restrict__ c,
                                int n,
                                int i_begin, int i_end,
                                int j_begin, int j_end,
                                int k_begin, int k_end) noexcept {
    int i = i_begin;
    // Process 4 rows simultaneously to reuse each B[k, j] load across 4 C rows.
    for (; i + 3 < i_end; i += 4) {
        const double* __restrict__ a0 = a + static_cast<std::size_t>(i) * n;
        const double* __restrict__ a1 = a0 + n;
        const double* __restrict__ a2 = a1 + n;
        const double* __restrict__ a3 = a2 + n;
        double* __restrict__ c0 = c + static_cast<std::size_t>(i) * n;
        double* __restrict__ c1 = c0 + n;
        double* __restrict__ c2 = c1 + n;
        double* __restrict__ c3 = c2 + n;

        for (int k = k_begin; k < k_end; ++k) {
            const double a0k = a0[k];
            const double a1k = a1[k];
            const double a2k = a2[k];
            const double a3k = a3[k];
            const double* __restrict__ b_row = b + static_cast<std::size_t>(k) * n;
            for (int j = j_begin; j < j_end; ++j) {
                const double bkj = b_row[j];
                c0[j] += a0k * bkj;
                c1[j] += a1k * bkj;
                c2[j] += a2k * bkj;
                c3[j] += a3k * bkj;
            }
        }
    }

    for (; i < i_end; ++i) {
        const double* __restrict__ a_row = a + static_cast<std::size_t>(i) * n;
        double* __restrict__ c_row = c + static_cast<std::size_t>(i) * n;
        for (int k = k_begin; k < k_end; ++k) {
            const double a_ik = a_row[k];
            const double* __restrict__ b_row = b + static_cast<std::size_t>(k) * n;
            for (int j = j_begin; j < j_end; ++j) {
                c_row[j] += a_ik * b_row[j];
            }
        }
    }
}

inline void compute_output_tile(const double* __restrict__ a,
                                const double* __restrict__ b,
                                double* __restrict__ c,
                                int n, int block_size,
                                int ii, int jj) noexcept {
    const int i_end = std::min(ii + block_size, n);
    const int j_end = std::min(jj + block_size, n);
    zero_tile(c, n, ii, i_end, jj, j_end);
    for (int kk = 0; kk < n; kk += block_size) {
        const int k_end = std::min(kk + block_size, n);
        accumulate_tile_ikj(a, b, c, n, ii, i_end, jj, j_end, kk, k_end);
    }
}

}  // namespace detail

enum class KernelKind {
    NaiveSeq,
    IkjSeq,
    BlockedSeq,
    BlockedOmp
};

struct KernelDescriptor {
    KernelKind kind;
    const char* cli_name;
    const char* label;
    bool uses_block;
    bool uses_threads;
};

inline const std::vector<KernelDescriptor>& kernel_catalog() {
    static const std::vector<KernelDescriptor> catalog = {
        {KernelKind::NaiveSeq,   "naive_seq",   "Naive Sequential (i-j-k)",       false, false},
        {KernelKind::IkjSeq,     "ikj_seq",     "Loop-Reordered Sequential (i-k-j)", false, false},
        {KernelKind::BlockedSeq, "blocked_seq", "Cache-Blocked Sequential",       true,  false},
        {KernelKind::BlockedOmp, "blocked_omp", "Cache-Blocked OpenMP",           true,  true},
    };
    return catalog;
}

inline const KernelDescriptor* find_kernel(const std::string& cli_name) {
    for (const auto& entry : kernel_catalog()) {
        if (cli_name == entry.cli_name) {
            return &entry;
        }
    }
    return nullptr;
}

/**
 * @brief Naive i-j-k sequential matrix multiplication (baseline demonstrating strided B access).
 */
inline void matmul_naive_seq(const double* __restrict__ a,
                             const double* __restrict__ b,
                             double* __restrict__ c,
                             int n) noexcept {
    for (int i = 0; i < n; ++i) {
        const double* __restrict__ a_row = a + static_cast<std::size_t>(i) * n;
        double* __restrict__ c_row = c + static_cast<std::size_t>(i) * n;
        for (int j = 0; j < n; ++j) {
            double sum = 0.0;
            for (int k = 0; k < n; ++k) {
                sum += a_row[k] * b[static_cast<std::size_t>(k) * n + j];
            }
            c_row[j] = sum;
        }
    }
}

/**
 * @brief Cache-friendly loop-reordered i-k-j sequential matrix multiplication.
 */
inline void matmul_ikj_seq(const double* __restrict__ a,
                           const double* __restrict__ b,
                           double* __restrict__ c,
                           int n) noexcept {
    detail::zero_tile(c, n, 0, n, 0, n);
    detail::accumulate_tile_ikj(a, b, c, n, 0, n, 0, n, 0, n);
}

/**
 * @brief Cache-blocked (tiled) sequential matrix multiplication.
 */
inline void matmul_blocked_seq(const double* __restrict__ a,
                               const double* __restrict__ b,
                               double* __restrict__ c,
                               int n, int block_size) noexcept {
    for (int ii = 0; ii < n; ii += block_size) {
        for (int jj = 0; jj < n; jj += block_size) {
            detail::compute_output_tile(a, b, c, n, block_size, ii, jj);
        }
    }
}

/**
 * @brief Cache-blocked (tiled) OpenMP parallel matrix multiplication.
 * Each thread exclusively computes distinct output blocks C[ii:ii+B, jj:jj+B],
 * eliminating write races and false sharing when B >= 8 doubles (64 bytes).
 * Dynamic scheduling balances heterogeneous P/E cores on hybrid CPUs.
 */
inline void matmul_blocked_omp(const double* __restrict__ a,
                               const double* __restrict__ b,
                               double* __restrict__ c,
                               int n, int block_size, int threads,
                               bool use_dynamic_schedule = true) noexcept {
    const int effective_threads = (threads > 0) ? threads : omp_get_max_threads();
    if (use_dynamic_schedule) {
        #pragma omp parallel for collapse(2) schedule(dynamic, 1) num_threads(effective_threads)
        for (int ii = 0; ii < n; ii += block_size) {
            for (int jj = 0; jj < n; jj += block_size) {
                detail::compute_output_tile(a, b, c, n, block_size, ii, jj);
            }
        }
    } else {
        #pragma omp parallel for collapse(2) schedule(static) num_threads(effective_threads)
        for (int ii = 0; ii < n; ii += block_size) {
            for (int jj = 0; jj < n; jj += block_size) {
                detail::compute_output_tile(a, b, c, n, block_size, ii, jj);
            }
        }
    }
}

inline void run_kernel(KernelKind kind,
                       const AlignedMatrix& a,
                       const AlignedMatrix& b,
                       AlignedMatrix& c,
                       int block_size,
                       int threads,
                       bool use_dynamic_schedule = true) {
    const int n = a.dim();
    switch (kind) {
        case KernelKind::NaiveSeq:
            matmul_naive_seq(a.data(), b.data(), c.data(), n);
            break;
        case KernelKind::IkjSeq:
            matmul_ikj_seq(a.data(), b.data(), c.data(), n);
            break;
        case KernelKind::BlockedSeq:
            matmul_blocked_seq(a.data(), b.data(), c.data(), n, block_size);
            break;
        case KernelKind::BlockedOmp:
            matmul_blocked_omp(a.data(), b.data(), c.data(), n, block_size, threads, use_dynamic_schedule);
            break;
    }
}

/**
 * @brief Computes max absolute and relative element-wise difference between two matrices.
 */
struct DiffStats {
    double max_abs_err = 0.0;
    double max_rel_err = 0.0;
};

inline DiffStats compare_matrices(const AlignedMatrix& ref, const AlignedMatrix& cand) noexcept {
    DiffStats stats;
    const std::size_t total = ref.total_elements();
    const double* r = ref.data();
    const double* c = cand.data();
    for (std::size_t idx = 0; idx < total; ++idx) {
        const double abs_err = std::abs(r[idx] - c[idx]);
        const double denom = std::max(1.0, std::abs(r[idx]));
        stats.max_abs_err = std::max(stats.max_abs_err, abs_err);
        stats.max_rel_err = std::max(stats.max_rel_err, abs_err / denom);
    }
    return stats;
}

/**
 * @brief Freivalds' O(N^2) randomized check verifying A*(B*x) == C*x across multiple random vectors.
 */
inline double freivalds_max_rel_error(const AlignedMatrix& a,
                                      const AlignedMatrix& b,
                                      const AlignedMatrix& c,
                                      int trials = 5) {
    const int n = a.dim();
    std::vector<double> x(n), bx(n), abx(n), cx(n);
    double worst_rel_err = 0.0;

    for (int t = 0; t < trials; ++t) {
        for (int i = 0; i < n; ++i) {
            std::uint64_t z = 0x123456789abcdef0ULL ^ (static_cast<std::uint64_t>(t) << 32) ^ static_cast<std::uint64_t>(i);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            z = z ^ (z >> 31);
            x[i] = static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0) - 0.5;
        }

        const double* a_data = a.data();
        const double* b_data = b.data();
        const double* c_data = c.data();

        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            const double* b_row = b_data + static_cast<std::size_t>(i) * n;
            const double* c_row = c_data + static_cast<std::size_t>(i) * n;
            double sb = 0.0;
            double sc = 0.0;
            for (int j = 0; j < n; ++j) {
                sb += b_row[j] * x[j];
                sc += c_row[j] * x[j];
            }
            bx[i] = sb;
            cx[i] = sc;
        }

        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            const double* a_row = a_data + static_cast<std::size_t>(i) * n;
            double sa = 0.0;
            for (int j = 0; j < n; ++j) {
                sa += a_row[j] * bx[j];
            }
            abx[i] = sa;
        }

        double max_diff = 0.0;
        double max_norm = 1.0;
        for (int i = 0; i < n; ++i) {
            max_diff = std::max(max_diff, std::abs(abx[i] - cx[i]));
            max_norm = std::max(max_norm, std::abs(cx[i]));
        }
        worst_rel_err = std::max(worst_rel_err, max_diff / max_norm);
    }
    return worst_rel_err;
}

}  // namespace pdc
