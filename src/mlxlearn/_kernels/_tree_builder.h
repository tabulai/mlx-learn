// Shared dense CART training and seeded split selection.
#pragma once
#include "_radius_common.h"
#include <deque>
#include <numeric>

#pragma GCC visibility push(hidden)
namespace mlx_tree {
using mlx_radius::Buffer;
using mlx_radius::DType;
using mlx_radius::InputError;
using mlx_radius::RawVector;
using mlx_radius::get_buffer;
using mlx_radius::parallel_for;
using mlx_radius::raise_exception;

using Index = std::int32_t;
constexpr float feature_tolerance = 1.e-7f;
constexpr double eps = std::numeric_limits<double>::epsilon();

struct Entry {
    float value;
    Index row;
};

// Serialized in native byte order. Keep aligned with the estimator's node dtype.
struct Node {
    Index left = -1, right = -1, feature = -2, samples;
    double threshold = -2., impurity;
};
static_assert(sizeof(Node) == 32 && offsetof(Node, threshold) == 16);

struct Split {
    double score = -std::numeric_limits<double>::infinity();
    int cut = 0;
    double left_gini = 0., right_gini = 0.;
};

inline unsigned bit_width_u32(std::uint32_t v) noexcept {
    if (v == 0u) return 0u;
#if defined(__GNUC__) || defined(__clang__)
    return 32u - unsigned(__builtin_clz(v));
#else
    unsigned w = 0u;
    while (v) {
        v >>= 1;
        ++w;
    }
    return w;
#endif
}

inline unsigned ctz_u64(std::uint64_t v) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return unsigned(__builtin_ctzll(v));
#else
    unsigned c = 0u;
    while ((v & 1ull) == 0ull) {
        v >>= 1;
        ++c;
    }
    return c;
#endif
}

// Inline class label packing into the unused high bits of Entry.row.
struct LabelPacking {
    unsigned shift = 32;
    std::uint32_t row_mask = 0xffffffffu;
    bool enabled = false;

    Index pack(Index row, Index label) const noexcept {
        return enabled ? static_cast<Index>((std::uint32_t(label) << shift) | std::uint32_t(row))
                       : row;
    }
    Index unpack_row(Index packed) const noexcept {
        return static_cast<Index>(std::uint32_t(packed) & row_mask);
    }
    int unpack_label(Index packed) const noexcept {
        return int(std::uint32_t(packed) >> shift);
    }
};

inline LabelPacking make_label_packing(int rows, int classes) noexcept {
    if (classes <= 1 || rows <= 0) return {};
    const unsigned label_bits = bit_width_u32(std::uint32_t(classes - 1));
    if (label_bits == 0u || label_bits >= 32u) return {};
    const unsigned shift = 32u - label_bits;
    if (std::size_t(rows) > (std::size_t(1) << shift)) return {};
    const std::uint32_t row_mask = (std::uint32_t(1) << shift) - 1u;
    return {shift, row_mask, true};
}

inline double gini(std::int64_t sum_squares, double n) {
    return 1. - double(sum_squares) / (n * n);
}

// ---------------------------------------------------------------------------
// Exact division-free Gini threshold scoring (packed and unpacked)
// ---------------------------------------------------------------------------

inline Split packed_binary_best_threshold_bounded(const Entry* __restrict entries, int n,
                                                  const Index* __restrict total, int min_leaf,
                                                  unsigned shift, double* bound_io) {
    Split best;
    if (n < 2 * min_leaf) return best;
    const std::int64_t t0 = total[0], t1 = total[1], nn = n;
    std::int64_t left0 = 0;
    for (int p = 1; p < min_leaf; ++p)
        left0 += ((std::uint32_t(entries[p - 1].row) >> shift) == 0u);
    double bound = bound_io ? *bound_io : -1.;
    const double error = 64. * eps * double(n) * double(n);
    const int limit = n - min_leaf;
    int p = min_leaf;

    // Exact 16-row block monotonicity bound: for pj in [p0, p1],
    // left0_start <= left0(pj) <= left0_end and det(pj) = n*left0(pj) - pj*t0 lies in
    // [n*left0_start - p1*t0, n*left0_end - p0*t0]; p*(n-p) is concave so its min is at p0 or p1.
    constexpr int B = 16;
    if (limit - p + 1 >= 64) {
        for (; p + B - 1 <= limit; p += B) {
            const int p0 = p, p1 = p + B - 1;
            const Entry* __restrict ep = entries + (p0 - 1);
            int b0 = 0;
            for (int j = 0; j < B; ++j) b0 += int((std::uint32_t(ep[j].row) >> shift) == 0u);
            const std::int64_t l0_end = left0 + b0;
            const std::int64_t det_min = nn * left0 - std::int64_t(p1) * t0;
            const std::int64_t det_max = nn * l0_end - std::int64_t(p0) * t0;
            const double d_hi = std::max(std::abs(double(det_min)), std::abs(double(det_max)));
            const double den_lo = std::min(double(p0) * double(n - p0), double(p1) * double(n - p1));
            if (__builtin_expect(d_hi * d_hi >= bound * den_lo, 0)) {
                std::int64_t cl0 = left0;
                std::int64_t det = nn * left0 - std::int64_t(p0 - 1) * t0;
                double dp = double(p0), dq = double(n - p0);
                for (int j = 0; j < B; ++j, dp += 1., dq -= 1.) {
                    const bool is0 = (std::uint32_t(ep[j].row) >> shift) == 0u;
                    cl0 += is0;
                    det += is0 ? t1 : -t0;
                    const double d = double(det);
                    const double sq = d * d, den = dp * dq;
                    if (__builtin_expect(sq >= bound * den, 0)) {
                        if (ep[j + 1].value <= ep[j].value + feature_tolerance) continue;
                        const int pj = p0 + j;
                        const std::int64_t l1 = pj - cl0, r0 = t0 - cl0, r1 = t1 - l1;
                        const double li = gini(cl0 * cl0 + l1 * l1, dp),
                                     ri = gini(r0 * r0 + r1 * r1, dq);
                        const double score = std::fma(-dq, ri, -dp * li);
                        if (score > best.score) {
                            best = {score, pj, li, ri};
                            const double nb = sq / den - error;
                            if (nb > bound) bound = nb;
                        }
                    }
                }
            }
            left0 = l0_end;
        }
    }

    std::int64_t det = nn * left0 - std::int64_t(p - 1) * t0;
    double dp = double(p), dq = double(n - p);
    for (; p <= limit; ++p, dp += 1., dq -= 1.) {
        const bool is0 = (std::uint32_t(entries[p - 1].row) >> shift) == 0u;
        left0 += is0;
        det += is0 ? t1 : -t0;
        const double d = double(det);
        const double square = d * d, denom = dp * dq;
        if (__builtin_expect(square >= bound * denom, 0)) {
            if (entries[p].value <= entries[p - 1].value + feature_tolerance) continue;
            const std::int64_t left1 = p - left0, right0 = t0 - left0, right1 = t1 - left1;
            const double li = gini(left0 * left0 + left1 * left1, dp),
                         ri = gini(right0 * right0 + right1 * right1, dq);
            const double score = std::fma(-dq, ri, -dp * li);
            if (score > best.score) {
                best = {score, p, li, ri};
                const double nb = square / denom - error;
                if (nb > bound) bound = nb;
            }
        }
    }
    if (bound_io && bound > *bound_io) *bound_io = bound;
    return best;
}

inline Split packed_binary_best_threshold(const Entry* __restrict entries, int n,
                                          const Index* __restrict total, int min_leaf,
                                          unsigned shift) {
    return packed_binary_best_threshold_bounded(entries, n, total, min_leaf, shift, nullptr);
}

inline Split binary_best_threshold_bounded(const Entry* __restrict entries, int n,
                                           const Index* __restrict y, const Index* __restrict total,
                                           int min_leaf, double* bound_io) {
    Split best;
    if (n < 2 * min_leaf) return best;
    const std::int64_t t0 = total[0], t1 = total[1];
    std::int64_t left0 = 0;
    std::int64_t det = 0;
    for (int p = 1; p < min_leaf; ++p) {
        const bool is0 = (y[entries[p - 1].row] == 0);
        left0 += is0;
        det += is0 ? t1 : -t0;
    }
    // Binary Gini improvement is monotone in D^2/(p*q), where D =
    // n*left0 - p*total0. This determinant fits in int64 for int32
    // row counts. D^2/(p*q) <= n^2; the margin covers conversion,
    // multiplication, division and roundoff in the canonical Gini score.
    double bound = bound_io ? *bound_io : -1.;
    const double error = 64. * eps * double(n) * double(n);
    const int limit = n - min_leaf;
    double dp = double(min_leaf), dq = double(n - min_leaf);
    for (int p = min_leaf; p <= limit; ++p, dp += 1., dq -= 1.) {
        const bool is0 = (y[entries[p - 1].row] == 0);
        left0 += is0;
        det += is0 ? t1 : -t0;
        const double d = double(det);
        const double square = d * d, denom = dp * dq;
        if (__builtin_expect(square >= bound * denom, 0)) {
            if (entries[p].value <= entries[p - 1].value + feature_tolerance) continue;
            const std::int64_t left1 = p - left0, right0 = t0 - left0, right1 = t1 - left1;
            const double li = gini(left0 * left0 + left1 * left1, dp),
                         ri = gini(right0 * right0 + right1 * right1, dq);
            const double score = std::fma(-dq, ri, -dp * li);
            if (score > best.score) {
                best = {score, p, li, ri};
                const double nb = square / denom - error;
                if (nb > bound) bound = nb;
            }
        }
    }
    if (bound_io && bound > *bound_io) *bound_io = bound;
    return best;
}

inline Split binary_best_threshold(const Entry* __restrict entries, int n,
                                   const Index* __restrict y, const Index* __restrict total,
                                   int min_leaf) {
    return binary_best_threshold_bounded(entries, n, y, total, min_leaf, nullptr);
}

template <int MaxK, bool Packed>
inline Split multiclass_divfree_impl(const Entry* __restrict entries, int size,
                                     const Index* __restrict y, int classes,
                                     const Index* __restrict total, std::int64_t squares,
                                     int min_leaf, unsigned shift, double* bound_io = nullptr) {
    Split best;
    if (size < 2 * min_leaf) return best;
    double bound = bound_io ? *bound_io : -1.;
    const double error = 64. * eps * double(size);
    const int limit = size - min_leaf;

    // K <= 4, size < 128: SWAR 4x16-bit packed (2*left[k]+1) in one uint64_t register.
    // Eliminates stack store-to-load forwarding stalls (2*size - 1 <= 253 << 65535).
    if constexpr (MaxK == 4) {
        if (size < 128) {
            std::uint64_t pleft = 0x0001000100010001ull;
            const std::uint64_t ptt =
                std::uint64_t(2 * total[0]) |
                ((classes > 1) ? (std::uint64_t(2 * total[1]) << 16) : 0ull) |
                ((classes > 2) ? (std::uint64_t(2 * total[2]) << 32) : 0ull) |
                ((classes > 3) ? (std::uint64_t(2 * total[3]) << 48) : 0ull);
            std::int64_t lsq = 0, rsq = squares;
            for (int p = 1; p < min_leaf; ++p) {
                const unsigned k = Packed ? (std::uint32_t(entries[p - 1].row) >> shift)
                                          : unsigned(y[entries[p - 1].row]);
                const unsigned s = k << 4;
                const std::int64_t d = std::int64_t((pleft >> s) & 0xffffu);
                const std::int64_t tt = std::int64_t((ptt >> s) & 0xffffu);
                pleft += (2ull << s);
                lsq += d;
                rsq += d - tt;
            }
            double dp = double(min_leaf), dq = double(size - min_leaf);
            for (int p = min_leaf; p <= limit; ++p, dp += 1., dq -= 1.) {
                const unsigned k = Packed ? (std::uint32_t(entries[p - 1].row) >> shift)
                                          : unsigned(y[entries[p - 1].row]);
                const unsigned s = k << 4;
                const std::int64_t d = std::int64_t((pleft >> s) & 0xffffu);
                const std::int64_t tt = std::int64_t((ptt >> s) & 0xffffu);
                pleft += (2ull << s);
                lsq += d;
                rsq += d - tt;
                const double num = std::fma(dq, double(lsq), dp * double(rsq));
                const double den = dp * dq;
                if (__builtin_expect(num >= bound * den, 0)) {
                    if (entries[p].value <= entries[p - 1].value + feature_tolerance) continue;
                    const double l = gini(lsq, dp), r = gini(rsq, dq);
                    const double sc = std::fma(-dq, r, -dp * l);
                    if (sc > best.score) {
                        best = {sc, p, l, r};
                        const double nb = num / den - error;
                        if (nb > bound) bound = nb;
                    }
                }
            }
            if (bound_io && bound > *bound_io) *bound_io = bound;
            return best;
        }
    }

    // K <= 4 or K <= 8, size >= 128: exact 16-row block monotonicity upper-bound skip
    // with single-word SWAR block histograms (4x16-bit or 8x8-bit, max lane count 16).
    // For all pj in [p0, p1] (q1 = size - p1): lsq(pj) <= lsq(p1), rsq(pj) <= rsq(p0-1),
    // so proxy(pj) <= (q1*lsq_end + p0*rsq_start) / (p0*q1). If fl(hi_num) < fl(bound*lo_den),
    // since bound <= size, H/D < bound + 5*eps*size < proxy(p*) - 55*eps*size strictly.
    if constexpr (MaxK == 4 || MaxK == 8) {
        if (limit - min_leaf + 1 >= 64) {
            constexpr int B = 16;
            Index left[MaxK]{};
            Index tot[MaxK]{};
            for (int c = 0; c < classes; ++c) tot[c] = total[c];
            std::int64_t lsq = 0, rsq = squares;
            for (int p = 1; p < min_leaf; ++p) {
                const int k = Packed ? int(std::uint32_t(entries[p - 1].row) >> shift)
                                     : y[entries[p - 1].row];
                const Index count = left[k]++;
                const std::int64_t d = 2LL * count + 1;
                lsq += d;
                rsq += d - 2LL * tot[k];
            }
            int p = min_leaf;
            for (; p + B - 1 <= limit; p += B) {
                const int p0 = p, p1 = p + B - 1, q1 = size - p1;
                const Entry* __restrict ep = entries + (p0 - 1);
                std::uint64_t blk = 0ull;
                constexpr unsigned lane_shift = (MaxK == 4) ? 4u : 3u;
                for (int j = 0; j < B; ++j) {
                    const unsigned k = Packed ? (std::uint32_t(ep[j].row) >> shift)
                                              : unsigned(y[ep[j].row]);
                    blk += (1ull << (k << lane_shift));
                }
                std::int64_t nl[MaxK];
                std::int64_t lsq_end = 0, rsq_end = 0;
                constexpr std::uint64_t lane_mask = (MaxK == 4) ? 0xffffull : 0xffull;
                constexpr unsigned lane_bits = (MaxK == 4) ? 16u : 8u;
                for (int c = 0; c < MaxK; ++c) {
                    const std::int64_t v = std::int64_t(left[c]) +
                                           std::int64_t((blk >> (unsigned(c) * lane_bits)) & lane_mask);
                    const std::int64_t rv = std::int64_t(tot[c]) - v;
                    nl[c] = v;
                    lsq_end += v * v;
                    rsq_end += rv * rv;
                }
                const double hi_num = std::fma(double(q1), double(lsq_end), double(p0) * double(rsq));
                const double lo_den = double(p0) * double(q1);
                if (__builtin_expect(hi_num >= bound * lo_den, 0)) {
                    std::int64_t clsq = lsq, crsq = rsq;
                    Index cl[MaxK];
                    for (int c = 0; c < MaxK; ++c) cl[c] = left[c];
                    double dp = double(p0), dq = double(size - p0);
                    for (int j = 0; j < B; ++j, dp += 1., dq -= 1.) {
                        const int k = Packed ? int(std::uint32_t(ep[j].row) >> shift)
                                             : y[ep[j].row];
                        const Index count = cl[k]++;
                        const std::int64_t d = 2LL * count + 1;
                        clsq += d;
                        crsq += d - 2LL * tot[k];
                        const double num = std::fma(dq, double(clsq), dp * double(crsq));
                        const double den = dp * dq;
                        if (__builtin_expect(num >= bound * den, 0)) {
                            if (ep[j + 1].value <= ep[j].value + feature_tolerance) continue;
                            const double l = gini(clsq, dp), r = gini(crsq, dq);
                            const double sc = std::fma(-dq, r, -dp * l);
                            if (sc > best.score) {
                                best = {sc, p0 + j, l, r};
                                const double nb = num / den - error;
                                if (nb > bound) bound = nb;
                            }
                        }
                    }
                }
                for (int c = 0; c < MaxK; ++c) left[c] = Index(nl[c]);
                lsq = lsq_end;
                rsq = rsq_end;
            }
            double dp = double(p), dq = double(size - p);
            for (; p <= limit; ++p, dp += 1., dq -= 1.) {
                const int k = Packed ? int(std::uint32_t(entries[p - 1].row) >> shift)
                                     : y[entries[p - 1].row];
                const Index count = left[k]++;
                const std::int64_t d = 2LL * count + 1;
                lsq += d;
                rsq += d - 2LL * tot[k];
                const double num = std::fma(dq, double(lsq), dp * double(rsq));
                const double den = dp * dq;
                if (__builtin_expect(num >= bound * den, 0)) {
                    if (entries[p].value <= entries[p - 1].value + feature_tolerance) continue;
                    const double l = gini(lsq, dp), r = gini(rsq, dq);
                    const double sc = std::fma(-dq, r, -dp * l);
                    if (sc > best.score) {
                        best = {sc, p, l, r};
                        const double nb = num / den - error;
                        if (nb > bound) bound = nb;
                    }
                }
            }
            if (bound_io && bound > *bound_io) *bound_io = bound;
            return best;
        }
    }

    Index left_local[MaxK > 0 ? MaxK : 32]{};
    std::int64_t two_tot_local[MaxK > 0 ? MaxK : 1]{};
    std::vector<Index> extra;
    Index* __restrict left = left_local;
    if constexpr (MaxK > 0) {
        for (int c = 0; c < classes; ++c) two_tot_local[c] = 2LL * total[c];
    } else if (classes > 32) {
        extra.resize(std::size_t(classes), 0);
        left = extra.data();
    }
    std::int64_t left_sq = 0, right_sq = squares;
    const Entry* __restrict ptr = entries;
    for (int p = 1; p < min_leaf; ++p, ++ptr) {
        const int k = Packed ? int(std::uint32_t(ptr->row) >> shift) : y[ptr->row];
        const Index count = left[k]++;
        const std::int64_t delta = 2LL * count + 1;
        const std::int64_t tt = (MaxK > 0) ? two_tot_local[k] : (2LL * total[k]);
        left_sq += delta;
        right_sq += delta - tt;
    }
    double dp = double(min_leaf), dq = double(size - min_leaf);
    for (int p = min_leaf; p <= limit; ++p, ++ptr, dp += 1., dq -= 1.) {
        const int k = Packed ? int(std::uint32_t(ptr->row) >> shift) : y[ptr->row];
        const Index count = left[k]++;
        const std::int64_t delta = 2LL * count + 1;
        const std::int64_t tt = (MaxK > 0) ? two_tot_local[k] : (2LL * total[k]);
        left_sq += delta;
        right_sq += delta - tt;
        const double num = std::fma(dq, double(left_sq), dp * double(right_sq));
        const double den = dp * dq;
        if (__builtin_expect(num >= bound * den, 0)) {
            if (ptr[1].value <= ptr[0].value + feature_tolerance) continue;
            const double l = gini(left_sq, dp), r = gini(right_sq, dq);
            const double score = std::fma(-dq, r, -dp * l);
            if (score > best.score) {
                best = {score, p, l, r};
                const double nb = num / den - error;
                if (nb > bound) bound = nb;
            }
        }
    }
    if (bound_io && bound > *bound_io) *bound_io = bound;
    return best;
}

inline double atomic_load_double(const std::atomic<std::uint64_t>& slot) noexcept {
    const std::uint64_t bits = slot.load(std::memory_order_relaxed);
    double v;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

inline void atomic_max_double(std::atomic<std::uint64_t>& slot, double val) noexcept {
    std::uint64_t cur_bits = slot.load(std::memory_order_relaxed);
    double cur;
    std::memcpy(&cur, &cur_bits, sizeof(cur));
    while (val > cur) {
        std::uint64_t new_bits;
        std::memcpy(&new_bits, &val, sizeof(new_bits));
        if (slot.compare_exchange_weak(cur_bits, new_bits, std::memory_order_relaxed)) break;
        std::memcpy(&cur, &cur_bits, sizeof(cur));
    }
}

inline Split packed_best_threshold_bounded(const Entry* entries, int size, int classes,
                                           const Index* total, std::int64_t squares, int min_leaf,
                                           unsigned shift, double* bound_io) {
    if (classes <= 4)
        return multiclass_divfree_impl<4, true>(entries, size, nullptr, classes, total, squares, min_leaf, shift, bound_io);
    if (classes <= 8)
        return multiclass_divfree_impl<8, true>(entries, size, nullptr, classes, total, squares, min_leaf, shift, bound_io);
    if (classes <= 16)
        return multiclass_divfree_impl<16, true>(entries, size, nullptr, classes, total, squares, min_leaf, shift, bound_io);
    return multiclass_divfree_impl<0, true>(entries, size, nullptr, classes, total, squares, min_leaf, shift, bound_io);
}

inline Split packed_best_threshold(const Entry* entries, int size, int classes,
                                   const Index* total, std::int64_t squares, int min_leaf,
                                   unsigned shift) {
    return packed_best_threshold_bounded(entries, size, classes, total, squares, min_leaf, shift, nullptr);
}

inline Split divfree_best_threshold_bounded(const Entry* entries, int size, const Index* y, int classes,
                                            const Index* total, std::int64_t squares, int min_leaf,
                                            double* bound_io) {
    if (classes == 2) return binary_best_threshold_bounded(entries, size, y, total, min_leaf, bound_io);
    if (classes <= 4)
        return multiclass_divfree_impl<4, false>(entries, size, y, classes, total, squares, min_leaf, 0u, bound_io);
    if (classes <= 8)
        return multiclass_divfree_impl<8, false>(entries, size, y, classes, total, squares, min_leaf, 0u, bound_io);
    if (classes <= 16)
        return multiclass_divfree_impl<16, false>(entries, size, y, classes, total, squares, min_leaf, 0u, bound_io);
    return multiclass_divfree_impl<0, false>(entries, size, y, classes, total, squares, min_leaf, 0u, bound_io);
}

inline Split divfree_best_threshold(const Entry* entries, int size, const Index* y, int classes,
                                    const Index* total, std::int64_t squares, int min_leaf) {
    return divfree_best_threshold_bounded(entries, size, y, classes, total, squares, min_leaf, nullptr);
}

// Moving a single observation of class k changes sum(count**2) by
// 2*count[k]+1. Each distinct threshold therefore costs O(1), irrespective
// of the number of classes. Score arithmetic follows the CART Gini proxy.
inline Split best_threshold(const Entry* entries, int size, const Index* y, int classes,
                            const Index* total, std::int64_t squares, int min_leaf) {
    return divfree_best_threshold(entries, size, y, classes, total, squares, min_leaf);
}

// Incremental chunked scorers for last-active-level no-write scoring.
// Feed consecutive sorted Entry chunks directly from L1D stack staging buffers.
template <bool Packed>
struct BinaryStreamScorer {
    int n = 0, min_leaf = 1, p = 0;
    std::int64_t t0 = 0, t1 = 0, left0 = 0, det = 0;
    float first_val = 0.f, prev_val = 0.f;
    double bound = -1., error = 0.;
    unsigned shift = 0;
    const Index* labels = nullptr;
    Split best;
    double best_thresh = 0.;
    Index best_left0 = 0;

    void init(int size, const Index* total, int minleaf, unsigned s, const Index* y) noexcept {
        n = size;
        min_leaf = minleaf;
        p = 0;
        t0 = total[0];
        t1 = total[1];
        left0 = 0;
        det = 0;
        first_val = prev_val = 0.f;
        bound = -1.;
        error = 64. * eps * double(size) * double(size);
        shift = s;
        labels = y;
        best = Split{};
        best_thresh = 0.;
        best_left0 = 0;
    }

    bool is_zero(Entry e) const noexcept {
        if constexpr (Packed) return (std::uint32_t(e.row) >> shift) == 0u;
        return labels[e.row] == 0;
    }

    void feed(const Entry* __restrict buf, int cnt) noexcept {
        if (cnt <= 0) return;
        int j = 0;
        if (p == 0) {
            first_val = prev_val = buf[0].value;
            const bool is0 = is_zero(buf[0]);
            left0 += is0;
            det += is0 ? t1 : -t0;
            p = 1;
            j = 1;
        }
        while (j < cnt && p < min_leaf) {
            prev_val = buf[j].value;
            const bool is0 = is_zero(buf[j]);
            left0 += is0;
            det += is0 ? t1 : -t0;
            ++p;
            ++j;
        }
        const int max_p = n - min_leaf;
        if (p <= max_p && j < cnt) {
            const int end_j = std::min(cnt, j + (max_p - p + 1));
            for (; j < end_j; ++j, ++p) {
                const Entry e = buf[j];
                const int q = n - p;
                const double d = double(det);
                const double sq = d * d, den = double(p) * double(q);
                if (__builtin_expect(sq >= bound * den, 0)) {
                    if (e.value > prev_val + feature_tolerance) {
                        const std::int64_t l1 = p - left0, r0 = t0 - left0, r1 = t1 - l1;
                        const double li = gini(left0 * left0 + l1 * l1, p),
                                     ri = gini(r0 * r0 + r1 * r1, q);
                        const double score = std::fma(-double(q), ri, -double(p) * li);
                        if (score > best.score) {
                            best = {score, p, li, ri};
                            best_thresh = (double(prev_val) + double(e.value)) * .5;
                            best_left0 = Index(left0);
                            bound = sq / den - error;
                        }
                    }
                }
                prev_val = e.value;
                const bool is0 = is_zero(e);
                left0 += is0;
                det += is0 ? t1 : -t0;
            }
        }
        if (j < cnt) {
            prev_val = buf[cnt - 1].value;
            p += (cnt - j);
        }
    }

    void finish() noexcept {
        if (p > 0 && prev_val <= first_val + feature_tolerance) {
            best = Split{};
            best.cut = -1;
        }
    }
};

template <int MaxK, bool Packed>
struct MultiStreamScorer {
    int n = 0, classes = 0, min_leaf = 1, p = 0;
    std::int64_t left_sq = 0, right_sq = 0;
    float first_val = 0.f, prev_val = 0.f;
    double bound = -1., error = 0.;
    unsigned shift = 0;
    const Index* labels = nullptr;
    const Index* total = nullptr;
    Index* best_left_out = nullptr;
    Index left_local[MaxK > 0 ? MaxK : 32]{};
    Index tot_local[MaxK > 0 ? MaxK : 1]{};
    std::vector<Index> extra;
    Index* left = left_local;
    Split best;
    double best_thresh = 0.;

    void init(int size, int k, const Index* tot, std::int64_t squares, int minleaf,
              unsigned s, const Index* y, Index* left_out) {
        n = size;
        classes = k;
        min_leaf = minleaf;
        p = 0;
        left_sq = 0;
        right_sq = squares;
        first_val = prev_val = 0.f;
        bound = -1.;
        error = 64. * eps * double(size);
        shift = s;
        labels = y;
        best_left_out = left_out;
        best = Split{};
        best_thresh = 0.;
        if constexpr (MaxK > 0) {
            for (int c = 0; c < k; ++c) {
                left_local[c] = 0;
                tot_local[c] = tot[c];
            }
            left = left_local;
            total = tot_local;
        } else {
            if (k > 32) {
                extra.assign(std::size_t(k), 0);
                left = extra.data();
            } else {
                std::fill_n(left_local, k, 0);
                left = left_local;
            }
            total = tot;
        }
    }

    int label_of(Entry e) const noexcept {
        if constexpr (Packed) return int(std::uint32_t(e.row) >> shift);
        return labels[e.row];
    }

    void add(Entry e) noexcept {
        const int k = label_of(e);
        const Index count = left[k]++;
        left_sq += 2LL * count + 1;
        right_sq -= 2LL * (total[k] - count) - 1;
    }

    void feed(const Entry* __restrict buf, int cnt) noexcept {
        if (cnt <= 0) return;
        int j = 0;
        if (p == 0) {
            first_val = prev_val = buf[0].value;
            add(buf[0]);
            p = 1;
            j = 1;
        }
        while (j < cnt && p < min_leaf) {
            prev_val = buf[j].value;
            add(buf[j]);
            ++p;
            ++j;
        }
        const int max_p = n - min_leaf;
        if (p <= max_p && j < cnt) {
            const int end_j = std::min(cnt, j + (max_p - p + 1));
            for (; j < end_j; ++j, ++p) {
                const Entry e = buf[j];
                const int q = n - p;
                const double num = double(q) * double(left_sq) + double(p) * double(right_sq);
                const double den = double(p) * double(q);
                if (__builtin_expect(num >= bound * den, 0)) {
                    if (e.value > prev_val + feature_tolerance) {
                        const double l = gini(left_sq, p), r = gini(right_sq, q);
                        const double score = std::fma(-double(q), r, -double(p) * l);
                        if (score > best.score) {
                            best = {score, p, l, r};
                            best_thresh = (double(prev_val) + double(e.value)) * .5;
                            std::copy_n(left, classes, best_left_out);
                            bound = num / den - error;
                        }
                    }
                }
                prev_val = e.value;
                add(e);
            }
        }
        if (j < cnt) {
            prev_val = buf[cnt - 1].value;
            p += (cnt - j);
        }
    }

    void finish() noexcept {
        if (p > 0 && prev_val <= first_val + feature_tolerance) {
            best = Split{};
            best.cut = -1;
        }
    }
};

// ---------------------------------------------------------------------------
// Task, branching metadata, routing, and partitioning
// ---------------------------------------------------------------------------

struct Task {
    int begin, size, depth, known_constants, parent;
    bool left_child;
    std::vector<Index> total;
    std::vector<Split> candidates;
    std::int64_t squares = 0;
    int plan_index = -1;
    int bin_id = -1;
    int saved_id = -1;

    void prepare(int features, int max_depth, int min_split, int min_leaf) {
        squares = 0;
        for (Index n : total) squares += std::int64_t(n) * n;
        if (depth < max_depth && size >= min_split && size / 2 >= min_leaf &&
            gini(squares, size) > eps)
            candidates.resize(features);
    }
};

inline bool is_last_active_level(const Task& c, int max_depth, int min_split, int min_leaf) noexcept {
    if (c.candidates.empty()) return false;
    if (c.depth + 1 >= max_depth) return true;
    const int max_child = c.size - min_leaf;
    return max_child < min_split || (max_child / 2) < min_leaf;
}

inline int unique_best_feature(const std::vector<Split>& candidates) noexcept {
    double best = -std::numeric_limits<double>::infinity();
    int feature = -1;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        const double score = candidates[i].score;
        if (score > best) {
            best = score;
            feature = int(i);
        } else if (score == best) {
            feature = -1;
        }
    }
    return feature;
}

inline double split_gain(const Task& task, const Split& split, int rows) {
    const int left = split.cut, right = task.size - left;
    return (double(task.size) / rows) * std::fma(-double(left) / task.size, split.left_gini,
        std::fma(-double(right) / task.size, split.right_gini, gini(task.squares, task.size)));
}

// Backward-compatible unpacked route_children.
inline void route_children(const Entry* chosen, const Index* labels, unsigned char* goes_left,
                           Task& left, Task& right, int features, int max_depth, int min_split, int min_leaf) {
    const int total_size = left.size + right.size;
    if (left.size <= right.size) {
        for (int i = 0; i < left.size; ++i) {
            const Index row = chosen[i].row;
            goes_left[row] = 1;
            ++left.total[labels[row]];
        }
        for (int i = left.size; i < total_size; ++i) goes_left[chosen[i].row] = 0;
        for (std::size_t k = 0; k < right.total.size(); ++k) right.total[k] -= left.total[k];
    } else {
        for (int i = 0; i < left.size; ++i) goes_left[chosen[i].row] = 1;
        std::vector<Index> parent_total;
        parent_total.swap(right.total);
        right.total.assign(parent_total.size(), 0);
        for (int i = left.size; i < total_size; ++i) {
            const Index row = chosen[i].row;
            goes_left[row] = 0;
            ++right.total[labels[row]];
        }
        for (std::size_t k = 0; k < parent_total.size(); ++k)
            left.total[k] = parent_total[k] - right.total[k];
    }
    left.prepare(features, max_depth, min_split, min_leaf);
    right.prepare(features, max_depth, min_split, min_leaf);
}

// Packed-aware, smaller-child-counted, optionally parallel route_children.
// On entry: left.total is zero-sized or zero-filled of length classes; right.total holds parent.total.
inline void route_children_packed(const Entry* __restrict chosen, const Index* __restrict labels,
                                  LabelPacking packing, unsigned char* __restrict goes_left,
                                  Task& left, Task& right, int features, int max_depth,
                                  int min_split, int min_leaf, int workers = 1) {
    const int lsz = left.size;
    const int rsz = right.size;
    const int total_size = lsz + rsz;
    const int classes = int(right.total.size());
    const bool count_left = (lsz <= rsz);
    const std::uint32_t row_mask = packing.row_mask;
    const unsigned shift = packing.shift;
    const bool packed = packing.enabled;

    if (total_size >= 32768 && workers > 1 && classes <= 4096) {
        const int chunks = std::min(workers, std::max(1, total_size / 8192));
        std::vector<Index> chunk_hist(std::size_t(chunks) * std::size_t(classes), 0);
        parallel_for(std::size_t(chunks), workers, double(total_size) * 4., [&](std::size_t ci) {
            const int begin = int(std::int64_t(ci) * total_size / chunks);
            const int end = int(std::int64_t(ci + 1) * total_size / chunks);
            const int mid = std::clamp(lsz, begin, end);
            Index* __restrict hist = chunk_hist.data() + ci * std::size_t(classes);
            if (count_left) {
                if (packed) {
                    for (int i = begin; i < mid; ++i) {
                        const std::uint32_t pid = std::uint32_t(chosen[i].row);
                        goes_left[pid & row_mask] = 1;
                        ++hist[pid >> shift];
                    }
                    for (int i = mid; i < end; ++i)
                        goes_left[std::uint32_t(chosen[i].row) & row_mask] = 0;
                } else {
                    for (int i = begin; i < mid; ++i) {
                        const Index row = chosen[i].row;
                        goes_left[row] = 1;
                        ++hist[labels[row]];
                    }
                    for (int i = mid; i < end; ++i) goes_left[chosen[i].row] = 0;
                }
            } else {
                if (packed) {
                    for (int i = begin; i < mid; ++i)
                        goes_left[std::uint32_t(chosen[i].row) & row_mask] = 1;
                    for (int i = mid; i < end; ++i) {
                        const std::uint32_t pid = std::uint32_t(chosen[i].row);
                        goes_left[pid & row_mask] = 0;
                        ++hist[pid >> shift];
                    }
                } else {
                    for (int i = begin; i < mid; ++i) goes_left[chosen[i].row] = 1;
                    for (int i = mid; i < end; ++i) {
                        const Index row = chosen[i].row;
                        goes_left[row] = 0;
                        ++hist[labels[row]];
                    }
                }
            }
        });
        if (count_left) {
            left.total.assign(std::size_t(classes), 0);
            for (int ci = 0; ci < chunks; ++ci) {
                const Index* h = chunk_hist.data() + std::size_t(ci) * std::size_t(classes);
                for (int k = 0; k < classes; ++k) left.total[k] += h[k];
            }
            for (int k = 0; k < classes; ++k) right.total[k] -= left.total[k];
        } else {
            left.total.swap(right.total);  // left.total now holds parent.total
            right.total.assign(std::size_t(classes), 0);
            for (int ci = 0; ci < chunks; ++ci) {
                const Index* h = chunk_hist.data() + std::size_t(ci) * std::size_t(classes);
                for (int k = 0; k < classes; ++k) right.total[k] += h[k];
            }
            for (int k = 0; k < classes; ++k) left.total[k] -= right.total[k];
        }
    } else if (count_left) {
        if (left.total.size() != std::size_t(classes)) left.total.assign(std::size_t(classes), 0);
        if (packed) {
            for (int i = 0; i < lsz; ++i) {
                const std::uint32_t pid = std::uint32_t(chosen[i].row);
                goes_left[pid & row_mask] = 1;
                ++left.total[pid >> shift];
            }
            for (int i = lsz; i < total_size; ++i)
                goes_left[std::uint32_t(chosen[i].row) & row_mask] = 0;
        } else {
            for (int i = 0; i < lsz; ++i) {
                const Index row = chosen[i].row;
                goes_left[row] = 1;
                ++left.total[labels[row]];
            }
            for (int i = lsz; i < total_size; ++i) goes_left[chosen[i].row] = 0;
        }
        for (int k = 0; k < classes; ++k) right.total[k] -= left.total[k];
    } else {
        left.total.swap(right.total);  // left.total now holds parent.total
        right.total.assign(std::size_t(classes), 0);
        if (packed) {
            for (int i = 0; i < lsz; ++i)
                goes_left[std::uint32_t(chosen[i].row) & row_mask] = 1;
            for (int i = lsz; i < total_size; ++i) {
                const std::uint32_t pid = std::uint32_t(chosen[i].row);
                goes_left[pid & row_mask] = 0;
                ++right.total[pid >> shift];
            }
        } else {
            for (int i = 0; i < lsz; ++i) goes_left[chosen[i].row] = 1;
            for (int i = lsz; i < total_size; ++i) {
                const Index row = chosen[i].row;
                goes_left[row] = 0;
                ++right.total[labels[row]];
            }
        }
        for (int k = 0; k < classes; ++k) left.total[k] -= right.total[k];
    }
    left.prepare(features, max_depth, min_split, min_leaf);
    right.prepare(features, max_depth, min_split, min_leaf);
}

// Branchless 256-entry stack-staged partitioning. Zero mispredictions and
// zero out-of-bounds writes (bl + br == j < 256 on every inner store).
inline void partition_branchless(const Entry* __restrict in, int size,
                                 const unsigned char* __restrict goes_left,
                                 std::uint32_t row_mask,
                                 Entry* __restrict out_left,
                                 Entry* __restrict out_right) noexcept {
    constexpr int cap = 256;
    Entry buf_l[cap];
    Entry buf_r[cap];
    int lp = 0, rp = 0;
    int i = 0;
    for (; i + cap <= size; i += cap) {
        int bl = 0, br = 0;
        for (int j = 0; j < cap; ++j) {
            const Entry e = in[i + j];
            const unsigned g = goes_left[std::uint32_t(e.row) & row_mask];
            buf_l[bl] = e;
            buf_r[br] = e;
            bl += int(g);
            br += int(1u - g);
        }
        if (bl) {
            std::memcpy(out_left + lp, buf_l, std::size_t(bl) * sizeof(Entry));
            lp += bl;
        }
        if (br) {
            std::memcpy(out_right + rp, buf_r, std::size_t(br) * sizeof(Entry));
            rp += br;
        }
    }
    const int rem = size - i;
    if (rem > 0) {
        int bl = 0, br = 0;
        for (int j = 0; j < rem; ++j) {
            const Entry e = in[i + j];
            const unsigned g = goes_left[std::uint32_t(e.row) & row_mask];
            buf_l[bl] = e;
            buf_r[br] = e;
            bl += int(g);
            br += int(1u - g);
        }
        if (rem < 32) {
            for (int k = 0; k < bl; ++k) out_left[lp + k] = buf_l[k];
            for (int k = 0; k < br; ++k) out_right[rp + k] = buf_r[k];
        } else {
            if (bl) std::memcpy(out_left + lp, buf_l, std::size_t(bl) * sizeof(Entry));
            if (br) std::memcpy(out_right + rp, buf_r, std::size_t(br) * sizeof(Entry));
        }
    }
}

template <bool KeepLeft>
inline void partition_branchless_single(const Entry* __restrict in, int size,
                                        const unsigned char* __restrict goes_left,
                                        std::uint32_t row_mask,
                                        Entry* __restrict out) noexcept {
    constexpr int cap = 256;
    Entry buf[cap];
    int pos = 0;
    int i = 0;
    for (; i + cap <= size; i += cap) {
        int b = 0;
        for (int j = 0; j < cap; ++j) {
            const Entry e = in[i + j];
            const unsigned g = goes_left[std::uint32_t(e.row) & row_mask];
            buf[b] = e;
            b += int(KeepLeft ? g : (1u - g));
        }
        if (b) {
            std::memcpy(out + pos, buf, std::size_t(b) * sizeof(Entry));
            pos += b;
        }
    }
    const int rem = size - i;
    if (rem > 0) {
        int b = 0;
        for (int j = 0; j < rem; ++j) {
            const Entry e = in[i + j];
            const unsigned g = goes_left[std::uint32_t(e.row) & row_mask];
            buf[b] = e;
            b += int(KeepLeft ? g : (1u - g));
        }
        if (rem < 32) {
            for (int k = 0; k < b; ++k) out[pos + k] = buf[k];
        } else if (b) {
            std::memcpy(out + pos, buf, std::size_t(b) * sizeof(Entry));
        }
    }
}

inline void partition_ids_branchless(const Index* __restrict in, int size,
                                     const unsigned char* __restrict goes_left,
                                     std::uint32_t row_mask,
                                     Index* __restrict out_left,
                                     Index* __restrict out_right) noexcept {
    constexpr int cap = 256;
    Index buf_l[cap];
    Index buf_r[cap];
    int lp = 0, rp = 0;
    int i = 0;
    for (; i + cap <= size; i += cap) {
        int bl = 0, br = 0;
        for (int j = 0; j < cap; ++j) {
            const Index id = in[i + j];
            const unsigned g = goes_left[std::uint32_t(id) & row_mask];
            buf_l[bl] = id;
            buf_r[br] = id;
            bl += int(g);
            br += int(1u - g);
        }
        if (bl) {
            std::memcpy(out_left + lp, buf_l, std::size_t(bl) * sizeof(Index));
            lp += bl;
        }
        if (br) {
            std::memcpy(out_right + rp, buf_r, std::size_t(br) * sizeof(Index));
            rp += br;
        }
    }
    const int rem = size - i;
    if (rem > 0) {
        int bl = 0, br = 0;
        for (int j = 0; j < rem; ++j) {
            const Index id = in[i + j];
            const unsigned g = goes_left[std::uint32_t(id) & row_mask];
            buf_l[bl] = id;
            buf_r[br] = id;
            bl += int(g);
            br += int(1u - g);
        }
        if (bl) std::memcpy(out_left + lp, buf_l, std::size_t(bl) * sizeof(Index));
        if (br) std::memcpy(out_right + rp, buf_r, std::size_t(br) * sizeof(Index));
    }
}

inline void partition_ids_parallel(const Index* __restrict in, int size, int /*left_size*/,
                                   const unsigned char* __restrict goes_left,
                                   std::uint32_t row_mask,
                                   Index* __restrict out_left,
                                   Index* __restrict out_right,
                                   int workers) {
    if (size < 32768 || workers <= 1) {
        partition_ids_branchless(in, size, goes_left, row_mask, out_left, out_right);
        return;
    }
    const int chunks = std::min(workers, std::max(1, size / 8192));
    std::vector<int> lcounts(std::size_t(chunks), 0);
    parallel_for(std::size_t(chunks), workers, double(size) * 2., [&](std::size_t ci) {
        const int begin = int(std::int64_t(ci) * size / chunks);
        const int end = int(std::int64_t(ci + 1) * size / chunks);
        int c = 0;
        for (int i = begin; i < end; ++i)
            c += int(goes_left[std::uint32_t(in[i]) & row_mask]);
        lcounts[ci] = c;
    });
    std::vector<int> loff(std::size_t(chunks), 0);
    std::vector<int> roff(std::size_t(chunks), 0);
    int lp = 0, rp = 0;
    for (int ci = 0; ci < chunks; ++ci) {
        const int begin = int(std::int64_t(ci) * size / chunks);
        const int end = int(std::int64_t(ci + 1) * size / chunks);
        loff[ci] = lp;
        roff[ci] = rp;
        lp += lcounts[ci];
        rp += (end - begin) - lcounts[ci];
    }
    parallel_for(std::size_t(chunks), workers, double(size) * 3., [&](std::size_t ci) {
        const int begin = int(std::int64_t(ci) * size / chunks);
        const int end = int(std::int64_t(ci + 1) * size / chunks);
        partition_ids_branchless(in + begin, end - begin, goes_left, row_mask,
                                 out_left + loff[ci], out_right + roff[ci]);
    });
}

// ---------------------------------------------------------------------------
// Blocked transpose & radix sort with trivial pass skipping
// ---------------------------------------------------------------------------

inline void transpose_blocked(const float* x, int rows, int features, Entry* dst, int workers) {
    constexpr std::size_t block_rows = 512;
    const std::size_t n = std::size_t(rows);
    const std::size_t d = std::size_t(features);
    const std::size_t entries = n * d;
    parallel_for((n + block_rows - 1) / block_rows, workers, double(entries) * 8.,
        [&](std::size_t block) {
            const std::size_t begin = block * block_rows;
            const std::size_t end = std::min(begin + block_rows, n);
            for (std::size_t f = 0; f < d; ++f) {
                Entry* column = dst + f * n;
                for (std::size_t row = begin; row < end; ++row)
                    column[row].value = x[row * d + f];
            }
        });
}

inline std::uint32_t float_radix_key(float value) noexcept {
    std::uint32_t bits = mlx_radius::float_bits(value);
    if ((bits << 1) == 0u) bits = 0u;  // canonicalize -0.0f to +0.0f
    return bits ^ ((bits >> 31) ? UINT32_MAX : 0x80000000u);
}

// The root's scratch column is borrowed from the second partition bank.
// Skips any 11-bit radix pass where a single bin contains all rows.
template <class Load>
inline void sort_feature_values_packed(int rows, Entry* column, Entry* scratch,
                                       const Index* labels, LabelPacking packing, Load load) {
    if (rows <= 0) return;
    auto value_at = [&](int i) {
        const float v = load(i);
        if (!std::isfinite(v)) throw InputError("training features must be finite");
        return v;
    };
    const bool packed = packing.enabled && labels != nullptr;
    if (rows < 1024) {
        if (packed) {
            const unsigned shift = packing.shift;
            for (int i = 0; i < rows; ++i) {
                const float v = value_at(i);
                column[i] = {v, static_cast<Index>((std::uint32_t(labels[i]) << shift) | std::uint32_t(i))};
            }
        } else {
            for (int i = 0; i < rows; ++i) column[i] = {value_at(i), i};
        }
        std::sort(column, column + rows, [](Entry a, Entry b) { return a.value < b.value; });
        return;
    }

    // Three stable radix passes. Fuse the digit histograms and finite check
    // into the strided input load. Flipping a positive sign bit and inverting
    // all bits of a negative float puts finite IEEE values in numerical order.
    constexpr int bins = 1 << 11;
    std::array<std::array<int, bins>, 3> counts{};
    if (packed) {
        const unsigned shift = packing.shift;
        for (int i = 0; i < rows; ++i) {
            const float value = value_at(i);
            const auto k = float_radix_key(value);
            ++counts[0][k & (bins - 1)];
            ++counts[1][(k >> 11) & (bins - 1)];
            ++counts[2][k >> 22];
            scratch[i] = {value, static_cast<Index>((std::uint32_t(labels[i]) << shift) | std::uint32_t(i))};
        }
    } else {
        for (int i = 0; i < rows; ++i) {
            const float value = value_at(i);
            const auto k = float_radix_key(value);
            ++counts[0][k & (bins - 1)];
            ++counts[1][(k >> 11) & (bins - 1)];
            ++counts[2][k >> 22];
            scratch[i] = {value, i};
        }
    }

    const std::uint32_t k0 = float_radix_key(scratch[0].value);
    unsigned active[3];
    int n_active = 0;
    for (unsigned pass = 0; pass < 3; ++pass) {
        const std::uint32_t d0 = (k0 >> (pass * 11u)) & std::uint32_t(bins - 1);
        if (counts[pass][d0] != rows) active[n_active++] = pass;
    }
    if (n_active == 0) {
        std::memcpy(column, scratch, std::size_t(rows) * sizeof(Entry));
        return;
    }

    Entry *in = scratch, *out = column;
    for (int ai = 0; ai < n_active; ++ai) {
        const unsigned pass = active[ai];
        auto& hist = counts[pass];
        const int nbins = (pass == 2u) ? (1 << 10) : bins;
        int prefix = 0;
        for (int b = 0; b < nbins; ++b) {
            const int frequency = hist[b];
            hist[b] = prefix;
            prefix += frequency;
        }
        const unsigned shift = pass * 11u;
        for (int i = 0; i < rows; ++i) {
            const Entry e = in[i];
            const auto digit = (float_radix_key(e.value) >> shift) & std::uint32_t(bins - 1);
            out[hist[digit]++] = e;
        }
        std::swap(in, out);
    }
    if (in != column)
        std::memcpy(column, in, std::size_t(rows) * sizeof(Entry));
}

template <class Load>
inline void sort_feature_values(int rows, Entry* column, Entry* scratch, Load load) {
    sort_feature_values_packed(rows, column, scratch, nullptr, LabelPacking{}, load);
}

inline void sort_feature(const float* x, int stride, int rows, Entry* column, Entry* scratch) {
    sort_feature_values(rows, column, scratch, [&](int row) { return x[std::size_t(row) * stride]; });
}

// ---------------------------------------------------------------------------
// Exact bitpacked binary {+0.0f, -0.0f, +1.0f} column fast path
// ---------------------------------------------------------------------------

class BinaryColumns {
public:
    static bool is_binary_bits(std::uint32_t bits) noexcept {
        return (bits & 0x7fffffffu) == 0u || bits == 0x3f800000u;
    }
    static bool is_binary_float(float v) noexcept {
        return std::isfinite(v) && is_binary_bits(mlx_radius::float_bits(v));
    }

    int rows = 0;
    int total_features = 0;
    int n_bin = 0;
    int n_cont = 0;
    int words_per_row = 0;
    std::vector<int> bin_to_feat;
    std::vector<int> cont_to_feat;
    std::vector<int> feat_to_bin;
    std::vector<int> feat_to_cont;
    RawVector<std::uint64_t> words;

    bool empty() const noexcept { return n_bin == 0; }
    bool is_binary(int feat) const noexcept { return n_bin > 0 && feat_to_bin[feat] >= 0; }

    unsigned get_bit(int row, int bin_idx) const noexcept {
        if (words_per_row == 1)
            return unsigned((words[std::size_t(row)] >> unsigned(bin_idx)) & 1ull);
        return unsigned((words[std::size_t(row) * std::size_t(words_per_row) +
                               std::size_t(bin_idx >> 6)] >>
                         unsigned(bin_idx & 63)) & 1ull);
    }

    void reset(int n_rows, int n_features) {
        rows = n_rows;
        total_features = n_features;
        n_bin = 0;
        n_cont = n_features;
        words_per_row = 0;
        bin_to_feat.clear();
        cont_to_feat.clear();
        feat_to_bin.clear();
        feat_to_cont.clear();
        RawVector<std::uint64_t>().swap(words);
    }

    // Detects exact {+0.0f, -0.0f, +1.0f} columns and packs them into row-major
    // uint64_t words. A tiny sample probe ensures zero overhead when n_bin == 0.
    int detect_and_pack(const float* x, int n_rows, int n_features, int workers,
                        int classes = 2, int max_bin_x_classes = 65536) {
        reset(n_rows, n_features);
        if (n_rows <= 0 || n_features <= 0 || classes <= 0 || classes > 256) return 0;
        const int max_bin = max_bin_x_classes / classes;
        if (max_bin <= 0) return 0;

        // Fast sample pre-screen across up to 64 evenly spaced rows.
        const int sample_count = std::min(n_rows, 64);
        const int step = std::max(1, n_rows / sample_count);
        std::vector<int> cand;
        cand.reserve(std::size_t(std::min(n_features, max_bin)));
        for (int f = 0; f < n_features && int(cand.size()) < max_bin; ++f) {
            bool ok = true;
            for (int s = 0; s < sample_count; ++s) {
                const int r = (s + 1 == sample_count) ? (n_rows - 1) : (s * step);
                const float v = x[std::size_t(r) * std::size_t(n_features) + std::size_t(f)];
                if (!std::isfinite(v)) throw InputError("training features must be finite");
                if (!is_binary_bits(mlx_radius::float_bits(v))) {
                    ok = false;
                    break;
                }
            }
            if (ok) cand.push_back(f);
        }
        if (cand.empty()) return 0;

        const int m = int(cand.size());
        const int cand_wpr = (m + 63) / 64;
        words.resize(std::size_t(n_rows) * std::size_t(cand_wpr));
        std::unique_ptr<std::atomic<unsigned char>[]> valid(new std::atomic<unsigned char>[std::size_t(m)]);
        for (int ci = 0; ci < m; ++ci) valid[ci].store(1u, std::memory_order_relaxed);

        // Single optimistic parallel pass: verify every row and pack into words.
        constexpr int block_rows = 1024;
        const int n_blocks = (n_rows + block_rows - 1) / block_rows;
        parallel_for(std::size_t(n_blocks), workers, double(std::size_t(n_rows) * std::size_t(m)) * 2.,
            [&](std::size_t block) {
                const int begin = int(block) * block_rows;
                const int end = std::min(begin + block_rows, n_rows);
                std::uint64_t ok_small = ~0ull;
                std::vector<unsigned char> ok_big;
                if (m > 64) ok_big.assign(std::size_t(m), 1u);
                const int* cptr = cand.data();
                if (cand_wpr == 1) {
                    for (int r = begin; r < end; ++r) {
                        const float* xr = x + std::size_t(r) * std::size_t(n_features);
                        std::uint64_t w = 0ull;
                        for (int ci = 0; ci < m; ++ci) {
                            const float v = xr[cptr[ci]];
                            const std::uint32_t bits = mlx_radius::float_bits(v);
                            if ((bits & 0x7fffffffu) == 0u) continue;
                            if (bits == 0x3f800000u) {
                                w |= (1ull << unsigned(ci));
                                continue;
                            }
                            if (!std::isfinite(v)) throw InputError("training features must be finite");
                            ok_small &= ~(1ull << unsigned(ci));
                        }
                        words[std::size_t(r)] = w;
                    }
                    const std::uint64_t valid_mask = (m == 64) ? ~0ull : ((1ull << unsigned(m)) - 1ull);
                    std::uint64_t failed = (~ok_small) & valid_mask;
                    while (failed) {
                        const unsigned ci = ctz_u64(failed);
                        valid[ci].store(0u, std::memory_order_relaxed);
                        failed &= failed - 1;
                    }
                } else {
                    for (int r = begin; r < end; ++r) {
                        const float* xr = x + std::size_t(r) * std::size_t(n_features);
                        std::uint64_t* dst = words.data() + std::size_t(r) * std::size_t(cand_wpr);
                        for (int wi = 0; wi < cand_wpr; ++wi) {
                            const int base = wi * 64;
                            const int lim = std::min(64, m - base);
                            std::uint64_t w = 0ull;
                            for (int bit = 0; bit < lim; ++bit) {
                                const int ci = base + bit;
                                const float v = xr[cptr[ci]];
                                const std::uint32_t bits = mlx_radius::float_bits(v);
                                if ((bits & 0x7fffffffu) == 0u) continue;
                                if (bits == 0x3f800000u) {
                                    w |= (1ull << unsigned(bit));
                                    continue;
                                }
                                if (!std::isfinite(v)) throw InputError("training features must be finite");
                                ok_big[std::size_t(ci)] = 0u;
                            }
                            dst[wi] = w;
                        }
                    }
                    for (int ci = 0; ci < m; ++ci)
                        if (!ok_big[std::size_t(ci)]) valid[ci].store(0u, std::memory_order_relaxed);
                }
            });

        bin_to_feat.reserve(std::size_t(m));
        for (int ci = 0; ci < m; ++ci)
            if (valid[ci].load(std::memory_order_relaxed)) bin_to_feat.push_back(cand[std::size_t(ci)]);

        if (bin_to_feat.empty()) {
            reset(n_rows, n_features);
            return 0;
        }

        const bool all_kept = (int(bin_to_feat.size()) == m);
        n_bin = int(bin_to_feat.size());
        words_per_row = (n_bin + 63) / 64;

        // Rare path: an unsampled row held a non-binary finite value; compact words.
        if (!all_kept) {
            RawVector<std::uint64_t> compacted(std::size_t(n_rows) * std::size_t(words_per_row));
            const int* bptr = bin_to_feat.data();
            parallel_for(std::size_t(n_blocks), workers, double(std::size_t(n_rows) * std::size_t(n_bin)) * 2.,
                [&](std::size_t block) {
                    const int begin = int(block) * block_rows;
                    const int end = std::min(begin + block_rows, n_rows);
                    for (int r = begin; r < end; ++r) {
                        const float* xr = x + std::size_t(r) * std::size_t(n_features);
                        std::uint64_t* dst = compacted.data() + std::size_t(r) * std::size_t(words_per_row);
                        for (int wi = 0; wi < words_per_row; ++wi) {
                            const int base = wi * 64;
                            const int lim = std::min(64, n_bin - base);
                            std::uint64_t w = 0ull;
                            for (int bit = 0; bit < lim; ++bit) {
                                if (mlx_radius::float_bits(xr[bptr[base + bit]]) == 0x3f800000u)
                                    w |= (1ull << unsigned(bit));
                            }
                            dst[wi] = w;
                        }
                    }
                });
            words.swap(compacted);
        }

        feat_to_bin.assign(std::size_t(n_features), -1);
        feat_to_cont.assign(std::size_t(n_features), -1);
        for (int b = 0; b < n_bin; ++b) feat_to_bin[std::size_t(bin_to_feat[std::size_t(b)])] = b;
        cont_to_feat.reserve(std::size_t(n_features - n_bin));
        for (int f = 0; f < n_features; ++f) {
            if (feat_to_bin[std::size_t(f)] < 0) {
                feat_to_cont[std::size_t(f)] = int(cont_to_feat.size());
                cont_to_feat.push_back(f);
            }
        }
        n_cont = int(cont_to_feat.size());
        return n_bin;
    }

    void count_ones(const Index* __restrict row_ids, int size, const Index* __restrict labels,
                    LabelPacking packing, int classes, Index* __restrict out, int workers,
                    const std::uint64_t* active_mask = nullptr) const {
        const std::size_t cells = std::size_t(classes) * std::size_t(n_bin);
        std::fill_n(out, cells, 0);
        if (size <= 0 || n_bin <= 0) return;

        auto accum_range = [&](int begin, int end, Index* __restrict dst_base) {
            const std::uint64_t* __restrict wptr = words.data();
            const std::uint32_t row_mask = packing.row_mask;
            const unsigned shift = packing.shift;
            const bool packed = packing.enabled;
            const std::size_t nb = std::size_t(n_bin);
            if (words_per_row == 1) {
                const std::uint64_t mask = active_mask ? active_mask[0] : ~0ull;
                if (packed) {
                    for (int i = begin; i < end; ++i) {
                        const std::uint32_t pid = std::uint32_t(row_ids[i]);
                        std::uint64_t w = wptr[pid & row_mask] & mask;
                        Index* __restrict dst = dst_base + std::size_t(pid >> shift) * nb;
                        while (w) {
                            ++dst[ctz_u64(w)];
                            w &= w - 1;
                        }
                    }
                } else {
                    for (int i = begin; i < end; ++i) {
                        const std::uint32_t row = std::uint32_t(row_ids[i]);
                        std::uint64_t w = wptr[row] & mask;
                        Index* __restrict dst = dst_base + std::size_t(labels[row]) * nb;
                        while (w) {
                            ++dst[ctz_u64(w)];
                            w &= w - 1;
                        }
                    }
                }
            } else {
                const std::size_t wpr = std::size_t(words_per_row);
                for (int i = begin; i < end; ++i) {
                    const std::uint32_t pid = std::uint32_t(row_ids[i]);
                    const std::uint32_t row = pid & row_mask;
                    const int k = packed ? int(pid >> shift) : labels[row];
                    const std::uint64_t* __restrict rw = wptr + std::size_t(row) * wpr;
                    Index* __restrict dst = dst_base + std::size_t(k) * nb;
                    for (std::size_t wi = 0; wi < wpr; ++wi) {
                        std::uint64_t w = active_mask ? (rw[wi] & active_mask[wi]) : rw[wi];
                        const std::size_t base = wi * 64u;
                        while (w) {
                            ++dst[base + ctz_u64(w)];
                            w &= w - 1;
                        }
                    }
                }
            }
        };

        if (size >= 16384 && workers > 1 && cells <= 65536) {
            const int chunks = std::min(workers, std::max(1, size / 8192));
            std::vector<Index> local(std::size_t(chunks) * cells, 0);
            parallel_for(std::size_t(chunks), workers, double(size) * (4. + 2. * words_per_row),
                [&](std::size_t ci) {
                    const int begin = int(std::int64_t(ci) * size / chunks);
                    const int end = int(std::int64_t(ci + 1) * size / chunks);
                    accum_range(begin, end, local.data() + ci * cells);
                });
            for (int ci = 0; ci < chunks; ++ci) {
                const Index* src = local.data() + std::size_t(ci) * cells;
                for (std::size_t j = 0; j < cells; ++j) out[j] += src[j];
            }
        } else {
            accum_range(0, size, out);
        }
    }

    Split score_column(int bin_idx, int size, int classes, const Index* __restrict total,
                       const Index* __restrict ones, int min_leaf) const noexcept {
        const std::size_t nb = std::size_t(n_bin);
        int total_ones = 0;
        for (int k = 0; k < classes; ++k) total_ones += ones[std::size_t(k) * nb + std::size_t(bin_idx)];
        Split s;
        if (total_ones == 0 || total_ones == size) {
            s.cut = -1;
            return s;
        }
        const int cut = size - total_ones;
        if (cut < min_leaf || total_ones < min_leaf) return s;  // cut = 0, score = -inf
        std::int64_t left_sq = 0, right_sq = 0;
        for (int k = 0; k < classes; ++k) {
            const std::int64_t r = ones[std::size_t(k) * nb + std::size_t(bin_idx)];
            const std::int64_t l = std::int64_t(total[k]) - r;
            left_sq += l * l;
            right_sq += r * r;
        }
        const double lg = gini(left_sq, cut);
        const double rg = gini(right_sq, total_ones);
        const double score = std::fma(-double(total_ones), rg, -double(cut) * lg);
        return {score, cut, lg, rg};
    }

    void score_all(Task& task, int classes, const Index* __restrict ones, int min_leaf,
                   const std::uint64_t* active_mask_in = nullptr,
                   std::uint64_t* active_mask_out = nullptr) const noexcept {
        if (active_mask_out) std::fill_n(active_mask_out, words_per_row, 0ull);
        for (int wi = 0; wi < words_per_row; ++wi) {
            const int base = wi * 64;
            const int lim = std::min(64, n_bin - base);
            const std::uint64_t full = (lim == 64) ? ~0ull : ((1ull << unsigned(lim)) - 1ull);
            const std::uint64_t in_mask = active_mask_in ? (active_mask_in[wi] & full) : full;
            std::uint64_t dead = full & ~in_mask;
            while (dead) {
                const unsigned bit = ctz_u64(dead);
                task.candidates[std::size_t(bin_to_feat[std::size_t(base + int(bit))])].cut = -1;
                dead &= dead - 1;
            }
            std::uint64_t live = in_mask;
            std::uint64_t out_word = 0ull;
            while (live) {
                const unsigned bit = ctz_u64(live);
                const int b = base + int(bit);
                const Split s = score_column(b, task.size, classes, task.total.data(), ones, min_leaf);
                task.candidates[std::size_t(bin_to_feat[std::size_t(b)])] = s;
                if (s.cut >= 0) out_word |= (1ull << bit);
                live &= live - 1;
            }
            if (active_mask_out) active_mask_out[wi] = out_word;
        }
    }

    static void subtract_ones(Index* __restrict parent_ones, const Index* __restrict small_ones,
                              int n_bin, int classes) noexcept {
        const std::size_t cells = std::size_t(n_bin) * std::size_t(classes);
        for (std::size_t i = 0; i < cells; ++i) parent_ones[i] -= small_ones[i];
    }

    // Route & stably partition row_ids when binary feature `bin_idx` wins a split.
    // Writes goes_left[row] (0/1) if goes_left != nullptr (when n_cont > 0).
    void route_and_partition_ids(const Index* __restrict ids_in, int size, int bin_idx,
                                 std::uint32_t row_mask, unsigned char* __restrict goes_left,
                                 Index* __restrict ids_out_left, Index* __restrict ids_out_right,
                                 bool write_ids, int workers) const {
        const std::uint64_t* __restrict wptr = words.data();
        const int wi = bin_idx >> 6;
        const unsigned bit = unsigned(bin_idx & 63);
        const std::size_t wpr = std::size_t(words_per_row);
        auto is_left_row = [&](std::uint32_t row) noexcept -> unsigned {
            const std::uint64_t w = (wpr == 1u) ? wptr[row] : wptr[std::size_t(row) * wpr + std::size_t(wi)];
            return unsigned(((w >> bit) & 1ull) ^ 1ull);
        };

        if (!write_ids) {
            if (!goes_left) return;
            if (size >= 32768 && workers > 1) {
                const int chunks = std::min(workers, std::max(1, size / 8192));
                parallel_for(std::size_t(chunks), workers, double(size) * 2., [&](std::size_t ci) {
                    const int begin = int(std::int64_t(ci) * size / chunks);
                    const int end = int(std::int64_t(ci + 1) * size / chunks);
                    for (int i = begin; i < end; ++i) {
                        const std::uint32_t row = std::uint32_t(ids_in[i]) & row_mask;
                        goes_left[row] = static_cast<unsigned char>(is_left_row(row));
                    }
                });
            } else {
                for (int i = 0; i < size; ++i) {
                    const std::uint32_t row = std::uint32_t(ids_in[i]) & row_mask;
                    goes_left[row] = static_cast<unsigned char>(is_left_row(row));
                }
            }
            return;
        }

        if (size >= 32768 && workers > 1) {
            const int chunks = std::min(workers, std::max(1, size / 8192));
            std::vector<int> lcounts(std::size_t(chunks), 0);
            parallel_for(std::size_t(chunks), workers, double(size) * 3., [&](std::size_t ci) {
                const int begin = int(std::int64_t(ci) * size / chunks);
                const int end = int(std::int64_t(ci + 1) * size / chunks);
                int c = 0;
                if (goes_left) {
                    for (int i = begin; i < end; ++i) {
                        const std::uint32_t row = std::uint32_t(ids_in[i]) & row_mask;
                        const unsigned g = is_left_row(row);
                        goes_left[row] = static_cast<unsigned char>(g);
                        c += int(g);
                    }
                } else {
                    for (int i = begin; i < end; ++i) {
                        const std::uint32_t row = std::uint32_t(ids_in[i]) & row_mask;
                        c += int(is_left_row(row));
                    }
                }
                lcounts[ci] = c;
            });
            std::vector<int> loff(std::size_t(chunks), 0);
            std::vector<int> roff(std::size_t(chunks), 0);
            int lp = 0, rp = 0;
            for (int ci = 0; ci < chunks; ++ci) {
                const int begin = int(std::int64_t(ci) * size / chunks);
                const int end = int(std::int64_t(ci + 1) * size / chunks);
                loff[ci] = lp;
                roff[ci] = rp;
                lp += lcounts[ci];
                rp += (end - begin) - lcounts[ci];
            }
            parallel_for(std::size_t(chunks), workers, double(size) * 3., [&](std::size_t ci) {
                const int begin = int(std::int64_t(ci) * size / chunks);
                const int end = int(std::int64_t(ci + 1) * size / chunks);
                constexpr int cap = 256;
                Index buf_l[cap];
                Index buf_r[cap];
                Index* ol = ids_out_left + loff[ci];
                Index* or_ = ids_out_right + roff[ci];
                int lpos = 0, rpos = 0;
                int i = begin;
                for (; i + cap <= end; i += cap) {
                    int bl = 0, br = 0;
                    for (int j = 0; j < cap; ++j) {
                        const Index id = ids_in[i + j];
                        const unsigned g = is_left_row(std::uint32_t(id) & row_mask);
                        buf_l[bl] = id;
                        buf_r[br] = id;
                        bl += int(g);
                        br += int(1u - g);
                    }
                    if (bl) {
                        std::memcpy(ol + lpos, buf_l, std::size_t(bl) * sizeof(Index));
                        lpos += bl;
                    }
                    if (br) {
                        std::memcpy(or_ + rpos, buf_r, std::size_t(br) * sizeof(Index));
                        rpos += br;
                    }
                }
                const int rem = end - i;
                if (rem > 0) {
                    int bl = 0, br = 0;
                    for (int j = 0; j < rem; ++j) {
                        const Index id = ids_in[i + j];
                        const unsigned g = is_left_row(std::uint32_t(id) & row_mask);
                        buf_l[bl] = id;
                        buf_r[br] = id;
                        bl += int(g);
                        br += int(1u - g);
                    }
                    if (bl) std::memcpy(ol + lpos, buf_l, std::size_t(bl) * sizeof(Index));
                    if (br) std::memcpy(or_ + rpos, buf_r, std::size_t(br) * sizeof(Index));
                }
            });
            return;
        }

        constexpr int cap = 256;
        Index buf_l[cap];
        Index buf_r[cap];
        int lp = 0, rp = 0;
        int i = 0;
        for (; i + cap <= size; i += cap) {
            int bl = 0, br = 0;
            for (int j = 0; j < cap; ++j) {
                const Index id = ids_in[i + j];
                const std::uint32_t row = std::uint32_t(id) & row_mask;
                const unsigned g = is_left_row(row);
                if (goes_left) goes_left[row] = static_cast<unsigned char>(g);
                buf_l[bl] = id;
                buf_r[br] = id;
                bl += int(g);
                br += int(1u - g);
            }
            if (bl) {
                std::memcpy(ids_out_left + lp, buf_l, std::size_t(bl) * sizeof(Index));
                lp += bl;
            }
            if (br) {
                std::memcpy(ids_out_right + rp, buf_r, std::size_t(br) * sizeof(Index));
                rp += br;
            }
        }
        const int rem = size - i;
        if (rem > 0) {
            int bl = 0, br = 0;
            for (int j = 0; j < rem; ++j) {
                const Index id = ids_in[i + j];
                const std::uint32_t row = std::uint32_t(id) & row_mask;
                const unsigned g = is_left_row(row);
                if (goes_left) goes_left[row] = static_cast<unsigned char>(g);
                buf_l[bl] = id;
                buf_r[br] = id;
                bl += int(g);
                br += int(1u - g);
            }
            if (bl) std::memcpy(ids_out_left + lp, buf_l, std::size_t(bl) * sizeof(Index));
            if (br) std::memcpy(ids_out_right + rp, buf_r, std::size_t(br) * sizeof(Index));
        }
    }
};

// Authors: The scikit-learn developers
// SPDX-License-Identifier: BSD-3-Clause
// Adapted 2026-12-01 from sklearn/tree/_splitter.pyx and utils/_random.pxd
// to apply CART's seeded feature tie order after parallel candidate scoring.
inline int select_feature(const std::vector<Split>& candidates, int& known,
                          std::vector<int>& order, std::vector<int>& constants, unsigned& seed) {
    const int features = int(order.size());
    int limit = features, fixed = known, drawn = 0;
    int best = -1;
    double score = -std::numeric_limits<double>::infinity();
    while (limit > fixed) {
        if (seed == 0) seed = 1;
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        int j = drawn + int((seed & 0x7fffffffU) % (limit - fixed + known - drawn));
        if (j < known) {
            std::swap(order[drawn++], order[j]);
            continue;
        }
        j += fixed - known;
        const int f = order[j];
        if (candidates[f].cut < 0) {
            std::swap(order[fixed++], order[j]);
        } else {
            std::swap(order[--limit], order[j]);
            if (candidates[f].score > score) {
                score = candidates[f].score;
                best = f;
            }
        }
    }
    std::copy_n(constants.begin(), known, order.begin());
    std::copy(order.begin() + known, order.begin() + fixed, constants.begin() + known);
    known = fixed;
    return best;
}

// Accelerators may provide shared storage and produce split candidates for large
// nodes. The same builder keeps the seeded DFS, stopping rules and node layout.
struct PlannedNode {
    Task task;
    int children = -1;  // Index of the left child; its sibling follows immediately.
    double threshold = 0.;
};

class TrainingBackend {
public:
    virtual ~TrainingBackend() = default;
    virtual bool supports_packed_labels() const { return false; }
    virtual void prepare_root(Task& task, Entry*& sorted, Entry*& scratch) = 0;
    virtual void plan_descendants(Task&, std::deque<PlannedNode>&, int, int, double) = 0;
    virtual bool handles_children(int size, int active) const = 0;
    virtual void partition_and_score(Task& left, Task& right, Entry* target, int known,
                                     const std::vector<int>& order, const unsigned char* goes_left) = 0;
};

class Builder {
public:
    Builder(const float* x, const Index* y, int rows, int features, int classes,
            int max_depth, int min_split, int min_leaf, unsigned seed, double min_decrease,
            TrainingBackend* backend = nullptr)
        : x(x), labels(y, y + rows), rows(rows), features(features), classes(classes), max_depth(max_depth),
          min_split(min_split), min_leaf(min_leaf), seed(seed), min_decrease(min_decrease),
          order(features), constants(features), backend(backend),
          workers(std::max(1u, std::thread::hardware_concurrency())) {
        std::iota(order.begin(), order.end(), 0);
        if (!backend || backend->supports_packed_labels())
            packing = make_label_packing(rows, classes);
    }

    void run() {
        const std::size_t entries = std::size_t(rows) * std::size_t(features);
        if (entries > a.max_size()) throw std::bad_alloc();
        Task root{0, rows, 0, 0, -1, false, std::vector<Index>(std::size_t(classes))};
        for (Index k : labels) {
            if (k < 0 || k >= classes) throw InputError("invalid class index");
            ++root.total[std::size_t(k)];
        }
        root.prepare(features, max_depth, min_split, min_leaf);
        if (root.candidates.empty()) {
            constexpr std::size_t block = 65536;
            parallel_for((entries + block - 1) / block, workers, double(entries) * 1.5,
                [&](std::size_t bi) {
                    const std::size_t begin = bi * block;
                    const std::size_t end = std::min(begin + block, entries);
                    for (std::size_t i = begin; i < end; ++i)
                        if (!std::isfinite(x[i])) throw InputError("training features must be finite");
                });
            append_node(root);
            return;
        }

        // Sort each continuous feature just once. Each split stably partitions its
        // presorted columns into the other bank, preserving both child orders.
        first_bank = nullptr;
        second_bank = nullptr;
        col_stride = features;
        if (backend) {
            goes_left.resize(std::size_t(rows));
            backend->prepare_root(root, first_bank, second_bank);
        } else {
            prepare_root_cpu(root);
        }

        std::deque<PlannedNode> plan;
        std::size_t live_plan_nodes = 0;
        constexpr std::size_t plan_budget = 96 * 1024 * 1024;
        const std::size_t per_plan_node =
            sizeof(PlannedNode) + std::size_t(features) * sizeof(Split) +
            std::size_t(classes) * sizeof(Index);
        const std::size_t max_live_plan = std::max<std::size_t>(3, plan_budget / std::max<std::size_t>(1, per_plan_node));

        std::vector<Task> stack;
        if (backend) {
            backend->plan_descendants(root, plan, max_depth, min_split, min_decrease);
            stack.push_back(std::move(root));
        } else if (entries >= 16384 && max_live_plan >= 3 &&
                   unique_best_feature(root.candidates) >= 0) {
            root.plan_index = 0;
            plan.push_back({std::move(root)});
            live_plan_nodes = 1;
            std::vector<int> init_wave{0};
            plan_cpu_wave(init_wave, plan, live_plan_nodes, max_live_plan);
            stack.push_back(std::move(plan[0].task));
            --live_plan_nodes;
        } else {
            stack.push_back(std::move(root));
        }

        while (!stack.empty()) {
            Task t = std::move(stack.back());
            stack.pop_back();
            const int node = append_node(t);
            if (t.candidates.empty()) {
                release_bin(t.bin_id);
                release_saved(t.saved_id);
                continue;
            }

            int known = t.known_constants;
            const int f = select_feature(t.candidates, known, order, constants, seed);
            if (f < 0) {
                release_bin(t.bin_id);
                release_saved(t.saved_id);
                continue;
            }
            if (t.plan_index >= 0 && plan[std::size_t(t.plan_index)].children >= 0) {
                // The winning feature was unique at this node. Descendants
                // may have reused its bank, so recover its saved threshold.
                // select_feature above still consumes every seeded draw.
                const auto& prepared = plan[std::size_t(t.plan_index)];
                nodes[std::size_t(node)].threshold = prepared.threshold;
                nodes[std::size_t(node)].feature = f;
                for (int side : {1, 0}) {
                    auto& child = plan[std::size_t(prepared.children + side)].task;
                    child.parent = node;
                    child.known_constants = known;
                    stack.push_back(std::move(child));
                    if (!backend && live_plan_nodes > 0) --live_plan_nodes;
                }
                continue;
            }
            const Split split = t.candidates[std::size_t(f)];
            const int left = split.cut, right = t.size - left;
            if (split_gain(t, split, rows) + eps < min_decrease) {
                release_bin(t.bin_id);
                release_saved(t.saved_id);
                continue;
            }

            // Last-active-level no-write node: threshold & left_total are saved,
            // both children are guaranteed terminal leaves.
            if (t.saved_id >= 0) {
                auto splits = std::move(saved_splits[std::size_t(t.saved_id)]);
                release_saved(t.saved_id);
                release_bin(t.bin_id);
                const SavedSplit* chosen = nullptr;
                for (const auto& s : splits) {
                    if (s.feature == f) {
                        chosen = &s;
                        break;
                    }
                }
                nodes[std::size_t(node)].feature = f;
                nodes[std::size_t(node)].threshold = chosen->threshold;
                Task l{t.begin, left, t.depth + 1, known, node, true, chosen->left_total};
                Task r{t.begin + left, right, t.depth + 1, known, node, false, std::move(t.total)};
                for (int k = 0; k < classes; ++k) r.total[std::size_t(k)] -= l.total[std::size_t(k)];
                l.prepare(features, max_depth, min_split, min_leaf);
                r.prepare(features, max_depth, min_split, min_leaf);
                stack.push_back(std::move(r));
                stack.push_back(std::move(l));
                continue;
            }

            // Small-subtree local row renumbering (L1D-resident <= 4 KB goes_left).
            // Larger tied nodes (size >= 256) split first so mini-BFS can parallelize
            // their untied descendants across cores instead of running serially.
            if (!backend && bin_cols.empty() && rows > 4096 && t.size < 256 &&
                !is_last_active_level(t, max_depth, min_split, min_leaf)) {
                finish_small_subtree(t, node, f, known, split);
                continue;
            }

            Task l{t.begin, left, t.depth + 1, known, node, true, std::vector<Index>(std::size_t(classes))};
            Task r{t.begin + left, right, t.depth + 1, known, node, false, std::move(t.total)};
            split_node_dfs(t, node, f, known, l, r);

            // Mini-BFS tie re-entry: when pure CPU DFS resolves a tied node with
            // size >= 128, batch its untied descendants across cores.
            if (!backend && t.size >= 128 && plan.size() + 4 < 2000000u &&
                live_plan_nodes + 4 <= max_live_plan) {
                const bool l_ok = !l.candidates.empty() && l.saved_id < 0 && l.size >= 16 &&
                                  unique_best_feature(l.candidates) >= 0;
                const bool r_ok = !r.candidates.empty() && r.saved_id < 0 && r.size >= 16 &&
                                  unique_best_feature(r.candidates) >= 0;
                if (l_ok || r_ok) {
                    std::vector<int> mini_wave;
                    mini_wave.reserve(2);
                    int id_l = -1, id_r = -1;
                    if (l_ok) {
                        id_l = int(plan.size());
                        l.plan_index = id_l;
                        plan.push_back({std::move(l)});
                        ++live_plan_nodes;
                        mini_wave.push_back(id_l);
                    }
                    if (r_ok) {
                        id_r = int(plan.size());
                        r.plan_index = id_r;
                        plan.push_back({std::move(r)});
                        ++live_plan_nodes;
                        mini_wave.push_back(id_r);
                    }
                    plan_cpu_wave(mini_wave, plan, live_plan_nodes, max_live_plan);
                    if (id_l >= 0) {
                        l = std::move(plan[std::size_t(id_l)].task);
                        --live_plan_nodes;
                    }
                    if (id_r >= 0) {
                        r = std::move(plan[std::size_t(id_r)].task);
                        --live_plan_nodes;
                    }
                }
            }

            stack.push_back(std::move(r));
            stack.push_back(std::move(l));
        }
    }

    std::vector<Node> nodes;
    std::vector<Index> counts;
    int depth = 0;

private:
    struct BinState {
        std::vector<Index> ones;
        std::vector<std::uint64_t> mask;
    };

    struct SavedSplit {
        int feature = -1;
        double threshold = 0.;
        std::vector<Index> left_total;
    };

    struct NoWriteScratch {
        bool enabled = false;
        std::vector<double> thresh;
        std::vector<Index> left0;       // used when classes == 2
        std::vector<Index> left_counts; // [features * classes] when classes > 2
    };

    int alloc_bin() {
        if (!free_bin_ids.empty()) {
            const int id = free_bin_ids.back();
            free_bin_ids.pop_back();
            return id;
        }
        const int id = int(bin_states.size());
        bin_states.emplace_back();
        return id;
    }

    void release_bin(int& id) {
        if (id >= 0) {
            auto& st = bin_states[std::size_t(id)];
            std::vector<Index>().swap(st.ones);
            std::vector<std::uint64_t>().swap(st.mask);
            free_bin_ids.push_back(id);
            id = -1;
        }
    }

    int alloc_saved() {
        if (!free_saved_ids.empty()) {
            const int id = free_saved_ids.back();
            free_saved_ids.pop_back();
            return id;
        }
        const int id = int(saved_splits.size());
        saved_splits.emplace_back();
        return id;
    }

    void release_saved(int& id) {
        if (id >= 0) {
            std::vector<SavedSplit>().swap(saved_splits[std::size_t(id)]);
            free_saved_ids.push_back(id);
            id = -1;
        }
    }

    void init_nowrite(NoWriteScratch& nw) const {
        nw.enabled = true;
        nw.thresh.resize(std::size_t(features));
        if (classes == 2) {
            nw.left0.resize(std::size_t(features));
        } else {
            nw.left_counts.resize(std::size_t(features) * std::size_t(classes));
        }
    }

    bool allow_nowrite_for_classes(std::size_t n_children) const noexcept {
        if (classes == 2) return n_children * std::size_t(features) * 12u <= 16u * 1024u * 1024u;
        const std::size_t per_child =
            std::size_t(features) * (sizeof(double) + std::size_t(classes) * sizeof(Index));
        return std::size_t(features) * std::size_t(classes) <= 4096u &&
               n_children * per_child <= 16u * 1024u * 1024u;
    }

    void finalize_nowrite(Task& child, const NoWriteScratch& nw, const Index* bin_ones) {
        double max_score = -std::numeric_limits<double>::infinity();
        for (int f = 0; f < features; ++f) {
            const double s = child.candidates[std::size_t(f)].score;
            if (s > max_score) max_score = s;
        }
        const int slot = alloc_saved();
        auto& out = saved_splits[std::size_t(slot)];
        out.clear();
        if (max_score > -std::numeric_limits<double>::infinity()) {
            const std::size_t nb = std::size_t(bin_cols.n_bin);
            for (int f = 0; f < features; ++f) {
                const Split& sp = child.candidates[std::size_t(f)];
                if (sp.cut < 0 || sp.score != max_score) continue;
                SavedSplit ss;
                ss.feature = f;
                ss.left_total.resize(std::size_t(classes));
                if (bin_cols.is_binary(f)) {
                    const int b = bin_cols.feat_to_bin[std::size_t(f)];
                    ss.threshold = 0.5;
                    for (int k = 0; k < classes; ++k)
                        ss.left_total[std::size_t(k)] =
                            child.total[std::size_t(k)] - bin_ones[std::size_t(k) * nb + std::size_t(b)];
                } else {
                    ss.threshold = nw.thresh[std::size_t(f)];
                    if (classes == 2) {
                        const Index l0 = nw.left0[std::size_t(f)];
                        ss.left_total[0] = l0;
                        ss.left_total[1] = sp.cut - l0;
                    } else {
                        const Index* src = nw.left_counts.data() + std::size_t(f) * std::size_t(classes);
                        std::copy_n(src, classes, ss.left_total.data());
                    }
                }
                out.push_back(std::move(ss));
            }
        }
        child.saved_id = slot;
        release_bin(child.bin_id);
    }

    void prepare_root_cpu(Task& root) {
        bin_cols.detect_and_pack(x, rows, features, workers, classes);
        const int n_bin = bin_cols.n_bin;
        const int n_cont = bin_cols.n_cont;
        col_stride = (n_bin > 0) ? n_cont : features;
        if (n_cont > 0) goes_left.resize(std::size_t(rows));

        if (n_cont > 0) {
            const std::size_t cont_entries = std::size_t(rows) * std::size_t(n_cont);
            a.resize(cont_entries);
            b.resize(cont_entries);
            first_bank = a.data();
            second_bank = b.data();
            if (n_bin == 0) {
                if (features >= 32 && cont_entries >= (std::size_t(1) << 22)) {
                    transpose_blocked(x, rows, features, first_bank, workers);
                    parallel_for(std::size_t(features), workers, double(cont_entries) * 25.,
                        [&](std::size_t f) {
                            Entry* column = first_bank + f * std::size_t(rows);
                            sort_feature_values_packed(rows, column, second_bank + f * std::size_t(rows),
                                                       labels.data(), packing,
                                                       [&](int row) { return column[row].value; });
                            score_feature(root, int(f), column, labels.data());
                        });
                } else {
                    parallel_for(std::size_t(features), workers, double(cont_entries) * 25.,
                        [&](std::size_t f) {
                            Entry* column = first_bank + f * std::size_t(rows);
                            sort_feature_values_packed(rows, column, second_bank + f * std::size_t(rows),
                                                       labels.data(), packing,
                                                       [&](int row) {
                                                           return x[std::size_t(row) * std::size_t(features) + f];
                                                       });
                            score_feature(root, int(f), column, labels.data());
                        });
                }
            } else {
                const int* c2f = bin_cols.cont_to_feat.data();
                if (n_cont >= 32 && cont_entries >= (std::size_t(1) << 22)) {
                    constexpr std::size_t block_rows = 512;
                    const std::size_t n = std::size_t(rows);
                    const std::size_t d = std::size_t(features);
                    parallel_for((n + block_rows - 1) / block_rows, workers, double(cont_entries) * 8.,
                        [&](std::size_t block) {
                            const std::size_t begin = block * block_rows;
                            const std::size_t end = std::min(begin + block_rows, n);
                            for (int c = 0; c < n_cont; ++c) {
                                const std::size_t orig_f = std::size_t(c2f[c]);
                                Entry* column = first_bank + std::size_t(c) * n;
                                for (std::size_t row = begin; row < end; ++row)
                                    column[row].value = x[row * d + orig_f];
                            }
                        });
                    parallel_for(std::size_t(n_cont), workers, double(cont_entries) * 25.,
                        [&](std::size_t c) {
                            Entry* column = first_bank + c * std::size_t(rows);
                            sort_feature_values_packed(rows, column, second_bank + c * std::size_t(rows),
                                                       labels.data(), packing,
                                                       [&](int row) { return column[row].value; });
                            score_feature(root, c2f[c], column, labels.data());
                        });
                } else {
                    parallel_for(std::size_t(n_cont), workers, double(cont_entries) * 25.,
                        [&](std::size_t c) {
                            const std::size_t orig_f = std::size_t(c2f[c]);
                            Entry* column = first_bank + c * std::size_t(rows);
                            sort_feature_values_packed(rows, column, second_bank + c * std::size_t(rows),
                                                       labels.data(), packing,
                                                       [&](int row) {
                                                           return x[std::size_t(row) * std::size_t(features) + orig_f];
                                                       });
                            score_feature(root, int(orig_f), column, labels.data());
                        });
                }
            }
        }

        if (n_bin > 0) {
            row_ids[0].resize(std::size_t(rows));
            row_ids[1].resize(std::size_t(rows));
            Index* ids0 = row_ids[0].data();
            constexpr int block = 16384;
            parallel_for(std::size_t((rows + block - 1) / block), workers, double(rows) * 1.5,
                [&](std::size_t bi) {
                    const int begin = int(bi) * block;
                    const int end = std::min(begin + block, rows);
                    if (packing.enabled) {
                        const unsigned shift = packing.shift;
                        for (int r = begin; r < end; ++r)
                            ids0[r] = static_cast<Index>((std::uint32_t(labels[std::size_t(r)]) << shift) |
                                                         std::uint32_t(r));
                    } else {
                        for (int r = begin; r < end; ++r) ids0[r] = r;
                    }
                });
            const int bid = alloc_bin();
            auto& st = bin_states[std::size_t(bid)];
            st.ones.resize(std::size_t(classes) * std::size_t(n_bin));
            st.mask.resize(std::size_t(bin_cols.words_per_row));
            bin_cols.count_ones(ids0, rows, labels.data(), packing, classes, st.ones.data(), workers);
            bin_cols.score_all(root, classes, st.ones.data(), min_leaf, nullptr, st.mask.data());
            root.bin_id = bid;
        }
    }

    int append_node(const Task& t) {
        if (nodes.size() >= std::size_t(INT32_MAX)) throw std::bad_alloc();
        const int node = int(nodes.size());
        if (t.parent >= 0)
            (t.left_child ? nodes[std::size_t(t.parent)].left : nodes[std::size_t(t.parent)].right) = node;
        depth = std::max(depth, t.depth);
        counts.insert(counts.end(), t.total.begin(), t.total.end());
        nodes.push_back({-1, -1, -2, t.size, -2., gini(t.squares, t.size)});
        return node;
    }

    void score_feature(Task& task, int feature, const Entry* entries, const Index* y_ptr,
                       double* bound_io = nullptr) const {
        if (is_constant(entries, task.size)) {
            task.candidates[std::size_t(feature)].cut = -1;
        } else if (packing.enabled) {
            if (classes == 2) {
                task.candidates[std::size_t(feature)] = packed_binary_best_threshold_bounded(
                    entries, task.size, task.total.data(), min_leaf, packing.shift, bound_io);
            } else {
                task.candidates[std::size_t(feature)] = packed_best_threshold_bounded(
                    entries, task.size, classes, task.total.data(), task.squares, min_leaf,
                    packing.shift, bound_io);
            }
        } else if (classes == 2) {
            task.candidates[std::size_t(feature)] = binary_best_threshold_bounded(
                entries, task.size, y_ptr, task.total.data(), min_leaf, bound_io);
        } else {
            task.candidates[std::size_t(feature)] = divfree_best_threshold_bounded(
                entries, task.size, y_ptr, classes, task.total.data(), task.squares, min_leaf, bound_io);
        }
    }

    // Partition one continuous column `in` (size = l.size + r.size) and score active children.
    // Supports writing out_left/out_right, skipping terminal children, and streaming no-write
    // scoring directly from L1D 256-entry staging buffers for last-active-level children.
    void partition_and_score_column(const Entry* __restrict in, int parent_size,
                                    const unsigned char* __restrict route_ptr,
                                    const Index* __restrict y_ptr,
                                    int feature,
                                    Task& l, Entry* __restrict out_left, NoWriteScratch* l_nw,
                                    Task& r, Entry* __restrict out_right, NoWriteScratch* r_nw,
                                    double* l_bound = nullptr, double* r_bound = nullptr) const {
        const bool l_active = !l.candidates.empty();
        const bool r_active = !r.candidates.empty();
        const bool l_stream = l_active && l_nw && l_nw->enabled;
        const bool r_stream = r_active && r_nw && r_nw->enabled;
        const std::uint32_t mask = packing.row_mask;

        if (!l_stream && !r_stream) {
            if (l_active && r_active) {
                partition_branchless(in, parent_size, route_ptr, mask, out_left, out_right);
                score_feature(l, feature, out_left, y_ptr, l_bound);
                score_feature(r, feature, out_right, y_ptr, r_bound);
            } else if (l_active) {
                partition_branchless_single<true>(in, parent_size, route_ptr, mask, out_left);
                score_feature(l, feature, out_left, y_ptr, l_bound);
            } else if (r_active) {
                partition_branchless_single<false>(in, parent_size, route_ptr, mask, out_right);
                score_feature(r, feature, out_right, y_ptr, r_bound);
            }
            return;
        }

        auto run_stream = [&](auto& l_scorer, auto& r_scorer) {
            constexpr int cap = 256;
            Entry buf_l[cap];
            Entry buf_r[cap];
            int lp = 0, rp = 0;
            const bool write_l = l_active && !l_stream;
            const bool write_r = r_active && !r_stream;
            int i = 0;
            for (; i < parent_size; i += cap) {
                const int cnt = std::min(cap, parent_size - i);
                int bl = 0, br = 0;
                for (int j = 0; j < cnt; ++j) {
                    const Entry e = in[i + j];
                    const unsigned g = route_ptr[std::uint32_t(e.row) & mask];
                    buf_l[bl] = e;
                    buf_r[br] = e;
                    bl += int(g);
                    br += int(1u - g);
                }
                if (bl) {
                    if (l_stream) l_scorer.feed(buf_l, bl);
                    else if (write_l) {
                        std::memcpy(out_left + lp, buf_l, std::size_t(bl) * sizeof(Entry));
                        lp += bl;
                    }
                }
                if (br) {
                    if (r_stream) r_scorer.feed(buf_r, br);
                    else if (write_r) {
                        std::memcpy(out_right + rp, buf_r, std::size_t(br) * sizeof(Entry));
                        rp += br;
                    }
                }
            }
            if (write_l) score_feature(l, feature, out_left, y_ptr);
            if (write_r) score_feature(r, feature, out_right, y_ptr);
        };

        auto dispatch_multi = [&](auto tag_maxk, auto tag_packed) {
            constexpr int MaxK = decltype(tag_maxk)::value;
            constexpr bool Packed = decltype(tag_packed)::value;
            MultiStreamScorer<MaxK, Packed> ls, rs;
            if (l_stream)
                ls.init(l.size, classes, l.total.data(), l.squares, min_leaf, packing.shift, y_ptr,
                        l_nw->left_counts.data() + std::size_t(feature) * std::size_t(classes));
            if (r_stream)
                rs.init(r.size, classes, r.total.data(), r.squares, min_leaf, packing.shift, y_ptr,
                        r_nw->left_counts.data() + std::size_t(feature) * std::size_t(classes));
            run_stream(ls, rs);
            if (l_stream) {
                ls.finish();
                l.candidates[std::size_t(feature)] = ls.best;
                l_nw->thresh[std::size_t(feature)] = ls.best_thresh;
            }
            if (r_stream) {
                rs.finish();
                r.candidates[std::size_t(feature)] = rs.best;
                r_nw->thresh[std::size_t(feature)] = rs.best_thresh;
            }
        };

        if (classes == 2) {
            if (packing.enabled) {
                BinaryStreamScorer<true> ls, rs;
                if (l_stream) ls.init(l.size, l.total.data(), min_leaf, packing.shift, y_ptr);
                if (r_stream) rs.init(r.size, r.total.data(), min_leaf, packing.shift, y_ptr);
                run_stream(ls, rs);
                if (l_stream) {
                    ls.finish();
                    l.candidates[std::size_t(feature)] = ls.best;
                    l_nw->thresh[std::size_t(feature)] = ls.best_thresh;
                    l_nw->left0[std::size_t(feature)] = ls.best_left0;
                }
                if (r_stream) {
                    rs.finish();
                    r.candidates[std::size_t(feature)] = rs.best;
                    r_nw->thresh[std::size_t(feature)] = rs.best_thresh;
                    r_nw->left0[std::size_t(feature)] = rs.best_left0;
                }
            } else {
                BinaryStreamScorer<false> ls, rs;
                if (l_stream) ls.init(l.size, l.total.data(), min_leaf, 0u, y_ptr);
                if (r_stream) rs.init(r.size, r.total.data(), min_leaf, 0u, y_ptr);
                run_stream(ls, rs);
                if (l_stream) {
                    ls.finish();
                    l.candidates[std::size_t(feature)] = ls.best;
                    l_nw->thresh[std::size_t(feature)] = ls.best_thresh;
                    l_nw->left0[std::size_t(feature)] = ls.best_left0;
                }
                if (r_stream) {
                    rs.finish();
                    r.candidates[std::size_t(feature)] = rs.best;
                    r_nw->thresh[std::size_t(feature)] = rs.best_thresh;
                    r_nw->left0[std::size_t(feature)] = rs.best_left0;
                }
            }
        } else if (packing.enabled) {
            if (classes <= 4) dispatch_multi(std::integral_constant<int, 4>{}, std::true_type{});
            else if (classes <= 8) dispatch_multi(std::integral_constant<int, 8>{}, std::true_type{});
            else if (classes <= 16) dispatch_multi(std::integral_constant<int, 16>{}, std::true_type{});
            else dispatch_multi(std::integral_constant<int, 0>{}, std::true_type{});
        } else {
            if (classes <= 4) dispatch_multi(std::integral_constant<int, 4>{}, std::false_type{});
            else if (classes <= 8) dispatch_multi(std::integral_constant<int, 8>{}, std::false_type{});
            else if (classes <= 16) dispatch_multi(std::integral_constant<int, 16>{}, std::false_type{});
            else dispatch_multi(std::integral_constant<int, 0>{}, std::false_type{});
        }
    }

    // Compute binary ones for children of `parent_bid` via smaller-child counting
    // and exact parent-minus-small subtraction, then score active binary features.
    void update_binary_children(int& parent_bid, int child_depth, Task& l, Task& r, int cnt_workers) {
        const bool l_act = !l.candidates.empty();
        const bool r_act = !r.candidates.empty();
        if (!l_act && !r_act) {
            release_bin(parent_bid);
            return;
        }
        const int n_bin = bin_cols.n_bin;
        const int wpr = bin_cols.words_per_row;
        const std::size_t cells = std::size_t(classes) * std::size_t(n_bin);
        const bool left_small = (l.size <= r.size);
        Task& small = left_small ? l : r;
        Task& large = left_small ? r : l;
        const bool small_act = !small.candidates.empty();
        const bool large_act = !large.candidates.empty();

        auto p_ones = std::move(bin_states[std::size_t(parent_bid)].ones);
        auto p_mask = std::move(bin_states[std::size_t(parent_bid)].mask);
        release_bin(parent_bid);

        const Index* child_ids = row_ids[child_depth & 1].data();
        std::vector<Index> s_ones(cells);
        bin_cols.count_ones(child_ids + small.begin, small.size, labels.data(), packing,
                            classes, s_ones.data(), cnt_workers, p_mask.data());

        if (large_act) {
            BinaryColumns::subtract_ones(p_ones.data(), s_ones.data(), n_bin, classes);
            const int lbid = alloc_bin();
            auto& lst = bin_states[std::size_t(lbid)];
            lst.ones = std::move(p_ones);
            lst.mask.resize(std::size_t(wpr));
            bin_cols.score_all(large, classes, lst.ones.data(), min_leaf, p_mask.data(), lst.mask.data());
            large.bin_id = lbid;
        }
        if (small_act) {
            const int sbid = alloc_bin();
            auto& sst = bin_states[std::size_t(sbid)];
            sst.ones = std::move(s_ones);
            sst.mask.resize(std::size_t(wpr));
            bin_cols.score_all(small, classes, sst.ones.data(), min_leaf, p_mask.data(), sst.mask.data());
            small.bin_id = sbid;
        }
    }

    // Parallel wave BFS over untied nodes on pure CPU (backend == nullptr).
    void plan_cpu_wave(std::vector<int>& wave, std::deque<PlannedNode>& plan,
                       std::size_t& live_plan_nodes, std::size_t max_live_plan) {
        struct WaveJob {
            int parent_id;
            int left_id;
            int right_id;
            int feat;
            int cut;
            int parent_size;
            int parent_begin;
            int parent_bin_id;
            bool win_is_bin;
            bool active_l;
            bool active_r;
            int cont_off;
            int cont_len;
            NoWriteScratch l_nw;
            NoWriteScratch r_nw;
        };
        struct Slice {
            int job_idx;
            int feat_begin;
            int feat_end;
        };
        struct Batch {
            int slice_begin;
            int slice_end;
        };

        const int n_bin = bin_cols.n_bin;
        const int n_cont = bin_cols.n_cont;
        const int* c2f = (n_bin > 0) ? bin_cols.cont_to_feat.data() : nullptr;
        std::vector<int> next;
        std::vector<WaveJob> jobs;
        std::vector<int> active_cont_pool;
        std::vector<int> active_jobs;
        std::vector<Slice> slices;
        std::vector<Batch> batches;

        for (int step = 0; !wave.empty() && step < 64; ++step) {
            const int cur_depth = plan[std::size_t(wave[0])].task.depth;
            const Entry* src_bank = (cur_depth & 1) ? second_bank : first_bank;
            Entry* dst_bank = (cur_depth & 1) ? first_bank : second_bank;
            next.clear();
            jobs.clear();
            active_cont_pool.clear();
            active_jobs.clear();

            for (int id : wave) {
                auto& parent = plan[std::size_t(id)];
                auto& t = parent.task;
                if (t.size < 4 || t.saved_id >= 0 ||
                    plan.size() + 2 >= 2000000u || live_plan_nodes + 2 > max_live_plan)
                    continue;
                const int f = unique_best_feature(t.candidates);
                if (f < 0) continue;
                const Split sp = t.candidates[std::size_t(f)];
                if (split_gain(t, sp, rows) + eps < min_decrease) continue;
                const int cut = sp.cut;
                const bool win_is_bin = bin_cols.is_binary(f);
                if (win_is_bin) {
                    parent.threshold = 0.5;
                } else {
                    const int cslot = (n_bin > 0) ? bin_cols.feat_to_cont[std::size_t(f)] : f;
                    const Entry* col = src_bank + std::size_t(t.begin) * std::size_t(col_stride) +
                                       std::size_t(cslot) * std::size_t(t.size);
                    parent.threshold = (double(col[cut - 1].value) + double(col[cut].value)) * .5;
                }

                Task l{t.begin, cut, cur_depth + 1, 0, -1, true, {}};
                Task r{t.begin + cut, t.size - cut, cur_depth + 1, 0, -1, false, {}};
                if (win_is_bin) {
                    const int b = bin_cols.feat_to_bin[std::size_t(f)];
                    const Index* pones = bin_states[std::size_t(t.bin_id)].ones.data();
                    const std::size_t nb = std::size_t(n_bin);
                    l.total.resize(std::size_t(classes));
                    r.total.resize(std::size_t(classes));
                    for (int k = 0; k < classes; ++k) {
                        const Index rv = pones[std::size_t(k) * nb + std::size_t(b)];
                        r.total[std::size_t(k)] = rv;
                        l.total[std::size_t(k)] = t.total[std::size_t(k)] - rv;
                    }
                } else {
                    l.total.assign(std::size_t(classes), 0);
                    r.total = t.total;
                }

                const int first_child = int(plan.size());
                parent.children = first_child;
                l.plan_index = first_child;
                r.plan_index = first_child + 1;

                WaveJob job{};
                job.parent_id = id;
                job.left_id = first_child;
                job.right_id = first_child + 1;
                job.feat = f;
                job.cut = cut;
                job.parent_size = t.size;
                job.parent_begin = t.begin;
                job.parent_bin_id = t.bin_id;
                t.bin_id = -1;
                job.win_is_bin = win_is_bin;
                jobs.push_back(std::move(job));

                plan.push_back({std::move(l)});
                plan.push_back({std::move(r)});
                live_plan_nodes += 2;
            }
            if (jobs.empty()) break;

            // Phase 1: Parallel wave routing across disjoint sibling row ranges
            // (and parallel chunked routing for huge single nodes).
            const Index* ids_in_bank = (n_bin > 0) ? row_ids[cur_depth & 1].data() : nullptr;
            Index* ids_out_bank = (n_bin > 0) ? row_ids[(cur_depth + 1) & 1].data() : nullptr;
            unsigned char* route_ptr = (n_cont > 0) ? goes_left.data() : nullptr;

            auto route_one = [&](WaveJob& j, int j_workers) {
                Task& l = plan[std::size_t(j.left_id)].task;
                Task& r = plan[std::size_t(j.right_id)].task;
                if (j.win_is_bin) {
                    l.prepare(features, max_depth, min_split, min_leaf);
                    r.prepare(features, max_depth, min_split, min_leaf);
                    j.active_l = !l.candidates.empty();
                    j.active_r = !r.candidates.empty();
                    if (j.active_l || j.active_r) {
                        const int b = bin_cols.feat_to_bin[std::size_t(j.feat)];
                        bin_cols.route_and_partition_ids(
                            ids_in_bank + j.parent_begin, j.parent_size, b, packing.row_mask,
                            route_ptr, ids_out_bank + j.parent_begin,
                            ids_out_bank + j.parent_begin + j.cut, true, j_workers);
                    }
                } else {
                    const int cslot = (n_bin > 0) ? bin_cols.feat_to_cont[std::size_t(j.feat)] : j.feat;
                    const Entry* col = src_bank + std::size_t(j.parent_begin) * std::size_t(col_stride) +
                                       std::size_t(cslot) * std::size_t(j.parent_size);
                    route_children_packed(col, labels.data(), packing, route_ptr, l, r,
                                          features, max_depth, min_split, min_leaf, j_workers);
                    j.active_l = !l.candidates.empty();
                    j.active_r = !r.candidates.empty();
                    if (n_bin > 0 && (j.active_l || j.active_r)) {
                        partition_ids_parallel(ids_in_bank + j.parent_begin, j.parent_size, j.cut,
                                               route_ptr, packing.row_mask,
                                               ids_out_bank + j.parent_begin,
                                               ids_out_bank + j.parent_begin + j.cut, j_workers);
                    }
                }
            };

            if (jobs.size() == 1) {
                route_one(jobs[0], workers);
            } else {
                std::size_t total_route_rows = 0;
                std::vector<int> small_jobs;
                small_jobs.reserve(jobs.size());
                const bool split_huge = int(jobs.size()) < workers;
                for (std::size_t ji = 0; ji < jobs.size(); ++ji) {
                    if (split_huge && jobs[ji].parent_size >= 32768) {
                        route_one(jobs[ji], workers);
                    } else {
                        small_jobs.push_back(int(ji));
                        total_route_rows += std::size_t(jobs[ji].parent_size);
                    }
                }
                if (!small_jobs.empty()) {
                    parallel_for(small_jobs.size(), workers, double(total_route_rows) * 4.,
                        [&](std::size_t idx) { route_one(jobs[std::size_t(small_jobs[idx])], 1); });
                }
            }

            // Collect active jobs, propagate parent-constant markers (cut = -1),
            // build compact active continuous feature lists, and decide no-write mode.
            std::size_t nowrite_children = 0;
            std::size_t total_cont_entries = 0;
            for (int ji = 0; ji < int(jobs.size()); ++ji) {
                auto& j = jobs[std::size_t(ji)];
                if (!j.active_l && !j.active_r) {
                    release_bin(j.parent_bin_id);
                    continue;
                }
                const auto& pcand = plan[std::size_t(j.parent_id)].task.candidates;
                Task& l = plan[std::size_t(j.left_id)].task;
                Task& r = plan[std::size_t(j.right_id)].task;
                j.cont_off = int(active_cont_pool.size());
                for (int c = 0; c < n_cont; ++c) {
                    const int orig_f = c2f ? c2f[c] : c;
                    if (pcand[std::size_t(orig_f)].cut < 0) {
                        if (j.active_l) l.candidates[std::size_t(orig_f)].cut = -1;
                        if (j.active_r) r.candidates[std::size_t(orig_f)].cut = -1;
                    } else {
                        active_cont_pool.push_back(c);
                    }
                }
                j.cont_len = int(active_cont_pool.size()) - j.cont_off;
                total_cont_entries += std::size_t(j.parent_size) * std::size_t(j.cont_len);
                if (j.active_l && l.size >= 32 && is_last_active_level(l, max_depth, min_split, min_leaf))
                    ++nowrite_children;
                if (j.active_r && r.size >= 32 && is_last_active_level(r, max_depth, min_split, min_leaf))
                    ++nowrite_children;
                active_jobs.push_back(ji);
            }

            const bool use_nowrite = (n_cont > 0 && nowrite_children > 0 &&
                                      allow_nowrite_for_classes(nowrite_children));
            if (use_nowrite) {
                for (int ji : active_jobs) {
                    auto& j = jobs[std::size_t(ji)];
                    Task& l = plan[std::size_t(j.left_id)].task;
                    Task& r = plan[std::size_t(j.right_id)].task;
                    if (j.active_l && l.size >= 32 && is_last_active_level(l, max_depth, min_split, min_leaf))
                        init_nowrite(j.l_nw);
                    if (j.active_r && r.size >= 32 && is_last_active_level(r, max_depth, min_split, min_leaf))
                        init_nowrite(j.r_nw);
                }
            }

            // Phase 2: Parallel continuous column partitioning + scoring across the whole wave.
            if (total_cont_entries > 0) {
                slices.clear();
                batches.clear();
                const std::int64_t target = std::clamp<std::int64_t>(
                    std::int64_t(total_cont_entries) / std::max(1, workers * 8), 8192, 131072);
                for (int ji : active_jobs) {
                    const auto& j = jobs[std::size_t(ji)];
                    if (j.cont_len <= 0) continue;
                    const std::int64_t work = std::int64_t(j.parent_size) * j.cont_len;
                    const int ns = int(std::clamp<std::int64_t>(work / target, 1, j.cont_len));
                    for (int s = 0; s < ns; ++s) {
                        const int fb = j.cont_off + int(std::int64_t(s) * j.cont_len / ns);
                        const int fe = j.cont_off + int(std::int64_t(s + 1) * j.cont_len / ns);
                        slices.push_back({ji, fb, fe});
                    }
                }
                std::int64_t acc = 0;
                int bstart = 0;
                for (int si = 0; si < int(slices.size()); ++si) {
                    const auto& sl = slices[std::size_t(si)];
                    const std::int64_t sw = std::int64_t(jobs[std::size_t(sl.job_idx)].parent_size) *
                                            (sl.feat_end - sl.feat_begin);
                    if (acc > 0 && acc + sw > target) {
                        batches.push_back({bstart, si});
                        bstart = si;
                        acc = 0;
                    }
                    acc += sw;
                }
                if (bstart < int(slices.size())) batches.push_back({bstart, int(slices.size())});

                const Index* y_ptr = labels.data();
                const std::uint64_t neg_one_bits = mlx_radius::double_bits(-1.);
                std::unique_ptr<std::atomic<std::uint64_t>[]> shared_bounds;
                const bool use_atomic_bounds = (batches.size() > 1);
                if (use_atomic_bounds) {
                    shared_bounds.reset(new std::atomic<std::uint64_t>[jobs.size() * 2u]);
                    for (int ji : active_jobs) {
                        shared_bounds[std::size_t(ji) * 2u].store(neg_one_bits, std::memory_order_relaxed);
                        shared_bounds[std::size_t(ji) * 2u + 1u].store(neg_one_bits, std::memory_order_relaxed);
                    }
                }
                parallel_for(batches.size(), workers, double(total_cont_entries) * 5.,
                    [&](std::size_t bi) {
                        const auto& bt = batches[bi];
                        for (int si = bt.slice_begin; si < bt.slice_end; ++si) {
                            const auto& sl = slices[std::size_t(si)];
                            auto& j = jobs[std::size_t(sl.job_idx)];
                            Task& l = plan[std::size_t(j.left_id)].task;
                            Task& r = plan[std::size_t(j.right_id)].task;
                            const Entry* p_src = src_bank + std::size_t(j.parent_begin) * std::size_t(col_stride);
                            Entry* l_dst = dst_bank + std::size_t(j.parent_begin) * std::size_t(col_stride);
                            Entry* r_dst = l_dst + std::size_t(col_stride) * std::size_t(l.size);
                            NoWriteScratch* lnw = j.l_nw.enabled ? &j.l_nw : nullptr;
                            NoWriteScratch* rnw = j.r_nw.enabled ? &j.r_nw : nullptr;
                            const bool sync_bounds = use_atomic_bounds &&
                                                     (sl.feat_end - sl.feat_begin < j.cont_len);
                            double l_bound = -1., r_bound = -1.;
                            for (int p = sl.feat_begin; p < sl.feat_end; ++p) {
                                if (sync_bounds) {
                                    l_bound = std::max(l_bound, atomic_load_double(shared_bounds[std::size_t(sl.job_idx) * 2u]));
                                    r_bound = std::max(r_bound, atomic_load_double(shared_bounds[std::size_t(sl.job_idx) * 2u + 1u]));
                                }
                                const double prev_l = l_bound, prev_r = r_bound;
                                const int c = active_cont_pool[std::size_t(p)];
                                const int orig_f = c2f ? c2f[c] : c;
                                const Entry* in = p_src + std::size_t(c) * std::size_t(j.parent_size);
                                Entry* ol = l_dst + std::size_t(c) * std::size_t(l.size);
                                Entry* or_ = r_dst + std::size_t(c) * std::size_t(r.size);
                                partition_and_score_column(in, j.parent_size, route_ptr, y_ptr,
                                                           orig_f, l, ol, lnw, r, or_, rnw,
                                                           &l_bound, &r_bound);
                                if (sync_bounds) {
                                    if (l_bound > prev_l)
                                        atomic_max_double(shared_bounds[std::size_t(sl.job_idx) * 2u], l_bound);
                                    if (r_bound > prev_r)
                                        atomic_max_double(shared_bounds[std::size_t(sl.job_idx) * 2u + 1u], r_bound);
                                }
                            }
                        }
                    });
            }

            // Phase 3: Parallel binary column counting + sibling subtraction + scoring.
            if (n_bin > 0 && !active_jobs.empty()) {
                if (active_jobs.size() == 1) {
                    auto& j = jobs[std::size_t(active_jobs[0])];
                    update_binary_children(j.parent_bin_id, cur_depth + 1,
                                           plan[std::size_t(j.left_id)].task,
                                           plan[std::size_t(j.right_id)].task, workers);
                } else {
                    // Pre-allocate child BinState slots serially so parallel workers are lock-free.
                    struct BinTask {
                        int job_idx;
                        int small_bid;
                        int large_bid;
                        bool left_small;
                    };
                    std::vector<BinTask> btasks;
                    btasks.reserve(active_jobs.size());
                    std::size_t total_small_rows = 0;
                    const std::size_t cells = std::size_t(classes) * std::size_t(n_bin);
                    const int wpr = bin_cols.words_per_row;
                    for (int ji : active_jobs) {
                        auto& j = jobs[std::size_t(ji)];
                        Task& l = plan[std::size_t(j.left_id)].task;
                        Task& r = plan[std::size_t(j.right_id)].task;
                        const bool left_small = (l.size <= r.size);
                        Task& small = left_small ? l : r;
                        Task& large = left_small ? r : l;
                        if (int(active_jobs.size()) < workers && small.size >= 32768) {
                            update_binary_children(j.parent_bin_id, cur_depth + 1, l, r, workers);
                            continue;
                        }
                        const int sbid = !small.candidates.empty() ? alloc_bin() : -1;
                        const int lbid = !large.candidates.empty() ? alloc_bin() : -1;
                        small.bin_id = sbid;
                        large.bin_id = lbid;
                        btasks.push_back({ji, sbid, lbid, left_small});
                        total_small_rows += std::size_t(small.size);
                    }
                    if (!btasks.empty()) {
                        parallel_for(btasks.size(), workers,
                            double(total_small_rows) * (4. + 2. * wpr),
                            [&](std::size_t bi) {
                                const auto& bt = btasks[bi];
                                auto& j = jobs[std::size_t(bt.job_idx)];
                                Task& l = plan[std::size_t(j.left_id)].task;
                                Task& r = plan[std::size_t(j.right_id)].task;
                                Task& small = bt.left_small ? l : r;
                                Task& large = bt.left_small ? r : l;
                                auto& pst = bin_states[std::size_t(j.parent_bin_id)];
                                std::vector<Index> tmp_small;
                                Index* sptr = nullptr;
                                if (bt.small_bid >= 0) {
                                    bin_states[std::size_t(bt.small_bid)].ones.resize(cells);
                                    sptr = bin_states[std::size_t(bt.small_bid)].ones.data();
                                } else {
                                    tmp_small.resize(cells);
                                    sptr = tmp_small.data();
                                }
                                bin_cols.count_ones(ids_out_bank + small.begin, small.size,
                                                    labels.data(), packing, classes, sptr, 1,
                                                    pst.mask.data());
                                if (bt.large_bid >= 0) {
                                    auto& lst = bin_states[std::size_t(bt.large_bid)];
                                    lst.ones = std::move(pst.ones);
                                    BinaryColumns::subtract_ones(lst.ones.data(), sptr, n_bin, classes);
                                    lst.mask.resize(std::size_t(wpr));
                                    bin_cols.score_all(large, classes, lst.ones.data(), min_leaf,
                                                       pst.mask.data(), lst.mask.data());
                                }
                                if (bt.small_bid >= 0) {
                                    auto& sst = bin_states[std::size_t(bt.small_bid)];
                                    sst.mask.resize(std::size_t(wpr));
                                    bin_cols.score_all(small, classes, sptr, min_leaf,
                                                       pst.mask.data(), sst.mask.data());
                                }
                            });
                        for (const auto& bt : btasks) release_bin(jobs[std::size_t(bt.job_idx)].parent_bin_id);
                    }
                }
            }

            // Phase 4: Finalize no-write splits and enqueue next wave.
            for (int ji : active_jobs) {
                auto& j = jobs[std::size_t(ji)];
                Task& l = plan[std::size_t(j.left_id)].task;
                Task& r = plan[std::size_t(j.right_id)].task;
                if (j.l_nw.enabled) {
                    const Index* bones = (l.bin_id >= 0) ? bin_states[std::size_t(l.bin_id)].ones.data() : nullptr;
                    finalize_nowrite(l, j.l_nw, bones);
                } else if (j.active_l) {
                    next.push_back(j.left_id);
                }
                if (j.r_nw.enabled) {
                    const Index* bones = (r.bin_id >= 0) ? bin_states[std::size_t(r.bin_id)].ones.data() : nullptr;
                    finalize_nowrite(r, j.r_nw, bones);
                } else if (j.active_r) {
                    next.push_back(j.right_id);
                }
            }
            wave.swap(next);
        }
    }

    // Standard DFS node split (supports Metal backend, binary columns, and no-write leaf level).
    void split_node_dfs(Task& t, int node, int f, int known, Task& l, Task& r) {
        const int n_bin = bin_cols.n_bin;
        const int n_cont = bin_cols.n_cont;
        const Entry* source = ((t.depth & 1) ? second_bank : first_bank) +
                              std::size_t(t.begin) * std::size_t(col_stride);
        Entry* target = ((t.depth & 1) ? first_bank : second_bank) +
                        std::size_t(t.begin) * std::size_t(col_stride);
        const bool win_is_bin = (!backend && bin_cols.is_binary(f));
        unsigned char* route_ptr = (backend || n_cont > 0) ? goes_left.data() : nullptr;
        nodes[std::size_t(node)].feature = f;

        if (win_is_bin) {
            nodes[std::size_t(node)].threshold = 0.5;
            const int b = bin_cols.feat_to_bin[std::size_t(f)];
            const Index* pones = bin_states[std::size_t(t.bin_id)].ones.data();
            const std::size_t nb = std::size_t(n_bin);
            for (int k = 0; k < classes; ++k) {
                const Index rv = pones[std::size_t(k) * nb + std::size_t(b)];
                const Index pv = r.total[std::size_t(k)];
                r.total[std::size_t(k)] = rv;
                l.total[std::size_t(k)] = pv - rv;
            }
            l.prepare(features, max_depth, min_split, min_leaf);
            r.prepare(features, max_depth, min_split, min_leaf);
            if (!l.candidates.empty() || !r.candidates.empty()) {
                bin_cols.route_and_partition_ids(
                    row_ids[t.depth & 1].data() + t.begin, t.size, b, packing.row_mask, route_ptr,
                    row_ids[(t.depth + 1) & 1].data() + t.begin,
                    row_ids[(t.depth + 1) & 1].data() + t.begin + l.size, true, workers);
            }
        } else {
            const int cslot = (!backend && n_bin > 0) ? bin_cols.feat_to_cont[std::size_t(f)] : f;
            const Entry* chosen = source + std::size_t(cslot) * std::size_t(t.size);
            nodes[std::size_t(node)].threshold =
                (double(chosen[l.size - 1].value) + double(chosen[l.size].value)) * .5;
            route_children_packed(chosen, labels.data(), packing, route_ptr, l, r,
                                  features, max_depth, min_split, min_leaf, workers);
            if (!backend && n_bin > 0 && (!l.candidates.empty() || !r.candidates.empty())) {
                partition_ids_parallel(
                    row_ids[t.depth & 1].data() + t.begin, t.size, l.size, route_ptr, packing.row_mask,
                    row_ids[(t.depth + 1) & 1].data() + t.begin,
                    row_ids[(t.depth + 1) & 1].data() + t.begin + l.size, workers);
            }
        }

        if (l.candidates.empty() && r.candidates.empty()) {
            release_bin(t.bin_id);
            return;
        }

        // Propagate already-known constants so mini-BFS never reads unpartitioned columns.
        if (!backend) {
            for (int i = 0; i < known; ++i) {
                const int cf = order[std::size_t(i)];
                if (!l.candidates.empty()) l.candidates[std::size_t(cf)].cut = -1;
                if (!r.candidates.empty()) r.candidates[std::size_t(cf)].cut = -1;
            }
        }

        const int active = features - known;
        if (backend && backend->handles_children(t.size, active)) {
            backend->partition_and_score(l, r, target, known, order, goes_left.data());
            return;
        }

        NoWriteScratch l_nw, r_nw;
        if (!backend && n_cont > 0 && allow_nowrite_for_classes(2)) {
            if (l.size >= 64 && is_last_active_level(l, max_depth, min_split, min_leaf)) init_nowrite(l_nw);
            if (r.size >= 64 && is_last_active_level(r, max_depth, min_split, min_leaf)) init_nowrite(r_nw);
        }

        const Index* y_ptr = labels.data();
        if (backend || n_bin == 0) {
            constexpr int entries_per_chunk = 8192;
            const auto work = std::int64_t(t.size) * active;
            const int chunks = int(std::clamp<std::int64_t>(work / entries_per_chunk, 1, active));
            NoWriteScratch* lnw = l_nw.enabled ? &l_nw : nullptr;
            NoWriteScratch* rnw = r_nw.enabled ? &r_nw : nullptr;
            parallel_for(std::size_t(chunks), workers, double(work) * 5., [&](std::size_t chunk) {
                const int begin = int(chunk * std::size_t(active) / std::size_t(chunks));
                const int end = int((chunk + 1) * std::size_t(active) / std::size_t(chunks));
                double l_bound = -1., r_bound = -1.;
                for (int j = begin; j < end; ++j) {
                    const int feature = order[std::size_t(known + j)];
                    const Entry* in = source + std::size_t(feature) * std::size_t(t.size);
                    Entry* out_left = target + std::size_t(feature) * std::size_t(l.size);
                    Entry* out_right = target + std::size_t(col_stride) * std::size_t(l.size) +
                                       std::size_t(feature) * std::size_t(r.size);
                    partition_and_score_column(in, t.size, route_ptr, y_ptr, feature,
                                               l, out_left, lnw, r, out_right, rnw,
                                               &l_bound, &r_bound);
                }
            });
        } else {
            if (n_cont > 0) {
                std::vector<int> active_cont;
                active_cont.reserve(std::size_t(n_cont));
                for (int j = 0; j < active; ++j) {
                    const int feat = order[std::size_t(known + j)];
                    if (!bin_cols.is_binary(feat)) active_cont.push_back(feat);
                }
                const int ac = int(active_cont.size());
                if (ac > 0) {
                    constexpr int entries_per_chunk = 8192;
                    const auto work = std::int64_t(t.size) * ac;
                    const int chunks = int(std::clamp<std::int64_t>(work / entries_per_chunk, 1, ac));
                    NoWriteScratch* lnw = l_nw.enabled ? &l_nw : nullptr;
                    NoWriteScratch* rnw = r_nw.enabled ? &r_nw : nullptr;
                    parallel_for(std::size_t(chunks), workers, double(work) * 5., [&](std::size_t chunk) {
                        const int begin = int(chunk * std::size_t(ac) / std::size_t(chunks));
                        const int end = int((chunk + 1) * std::size_t(ac) / std::size_t(chunks));
                        double l_bound = -1., r_bound = -1.;
                        for (int j = begin; j < end; ++j) {
                            const int feat = active_cont[std::size_t(j)];
                            const int c = bin_cols.feat_to_cont[std::size_t(feat)];
                            const Entry* in = source + std::size_t(c) * std::size_t(t.size);
                            Entry* out_left = target + std::size_t(c) * std::size_t(l.size);
                            Entry* out_right = target + std::size_t(col_stride) * std::size_t(l.size) +
                                               std::size_t(c) * std::size_t(r.size);
                            partition_and_score_column(in, t.size, route_ptr, y_ptr, feat,
                                                       l, out_left, lnw, r, out_right, rnw,
                                                       &l_bound, &r_bound);
                        }
                    });
                }
            }
            update_binary_children(t.bin_id, t.depth + 1, l, r, workers);
        }

        if (l_nw.enabled) {
            const Index* bones = (l.bin_id >= 0) ? bin_states[std::size_t(l.bin_id)].ones.data() : nullptr;
            finalize_nowrite(l, l_nw, bones);
        }
        if (r_nw.enabled) {
            const Index* bones = (r.bin_id >= 0) ? bin_states[std::size_t(r.bin_id)].ones.data() : nullptr;
            finalize_nowrite(r, r_nw, bones);
        }
    }

    // Finish a DFS subtree of size <= 4096 (backend == nullptr && n_bin == 0) by
    // renumbering Entry.row to local 0..size-1 fused into the first split, so
    // goes_left is a 4 KB L1D-resident stack array for the entire subtree.
    void finish_small_subtree(Task& root_sub, int root_node, int root_feat, int root_known,
                              const Split& root_split) {
        if (row_map.empty()) row_map.resize(std::size_t(rows));
        Index* __restrict rmap = row_map.data();
        const int sz = root_sub.size;
        const int left = root_split.cut;
        const int right = sz - left;
        const Entry* src0 = ((root_sub.depth & 1) ? second_bank : first_bank) +
                            std::size_t(root_sub.begin) * std::size_t(features);
        Entry* dst0 = ((root_sub.depth & 1) ? first_bank : second_bank) +
                      std::size_t(root_sub.begin) * std::size_t(features);
        const Entry* chosen0 = src0 + std::size_t(root_feat) * std::size_t(sz);
        nodes[std::size_t(root_node)].feature = root_feat;
        nodes[std::size_t(root_node)].threshold =
            (double(chosen0[left - 1].value) + double(chosen0[left].value)) * .5;

        Task l0{root_sub.begin, left, root_sub.depth + 1, root_known, root_node, true,
                std::vector<Index>(std::size_t(classes))};
        Task r0{root_sub.begin + left, right, root_sub.depth + 1, root_known, root_node, false,
                std::move(root_sub.total)};

        std::array<Index, 4096> local_labels_buf;
        const Index* local_y = packing.enabled ? nullptr : local_labels_buf.data();
        const std::uint32_t row_mask = packing.row_mask;
        const std::uint32_t label_mask = ~row_mask;
        const unsigned shift = packing.shift;
        const bool count_left = (left <= right);

        if (packing.enabled) {
            if (count_left) {
                for (int i = 0; i < left; ++i) {
                    const std::uint32_t pid = std::uint32_t(chosen0[i].row);
                    rmap[pid & row_mask] = i;
                    ++l0.total[pid >> shift];
                }
                for (int i = left; i < sz; ++i)
                    rmap[std::uint32_t(chosen0[i].row) & row_mask] = i;
                for (int k = 0; k < classes; ++k) r0.total[std::size_t(k)] -= l0.total[std::size_t(k)];
            } else {
                l0.total.swap(r0.total);
                r0.total.assign(std::size_t(classes), 0);
                for (int i = 0; i < left; ++i)
                    rmap[std::uint32_t(chosen0[i].row) & row_mask] = i;
                for (int i = left; i < sz; ++i) {
                    const std::uint32_t pid = std::uint32_t(chosen0[i].row);
                    rmap[pid & row_mask] = i;
                    ++r0.total[pid >> shift];
                }
                for (int k = 0; k < classes; ++k) l0.total[std::size_t(k)] -= r0.total[std::size_t(k)];
            }
        } else {
            if (count_left) {
                for (int i = 0; i < left; ++i) {
                    const Index gr = chosen0[i].row;
                    const Index lbl = labels[std::size_t(gr)];
                    rmap[gr] = i;
                    local_labels_buf[std::size_t(i)] = lbl;
                    ++l0.total[std::size_t(lbl)];
                }
                for (int i = left; i < sz; ++i) {
                    const Index gr = chosen0[i].row;
                    rmap[gr] = i;
                    local_labels_buf[std::size_t(i)] = labels[std::size_t(gr)];
                }
                for (int k = 0; k < classes; ++k) r0.total[std::size_t(k)] -= l0.total[std::size_t(k)];
            } else {
                l0.total.swap(r0.total);
                r0.total.assign(std::size_t(classes), 0);
                for (int i = 0; i < left; ++i) {
                    const Index gr = chosen0[i].row;
                    rmap[gr] = i;
                    local_labels_buf[std::size_t(i)] = labels[std::size_t(gr)];
                }
                for (int i = left; i < sz; ++i) {
                    const Index gr = chosen0[i].row;
                    const Index lbl = labels[std::size_t(gr)];
                    rmap[gr] = i;
                    local_labels_buf[std::size_t(i)] = lbl;
                    ++r0.total[std::size_t(lbl)];
                }
                for (int k = 0; k < classes; ++k) l0.total[std::size_t(k)] -= r0.total[std::size_t(k)];
            }
        }
        l0.prepare(features, max_depth, min_split, min_leaf);
        r0.prepare(features, max_depth, min_split, min_leaf);

        if (!l0.candidates.empty() || !r0.candidates.empty()) {
            const int active = features - root_known;
            const bool la = !l0.candidates.empty();
            const bool ra = !r0.candidates.empty();
            constexpr int entries_per_chunk = 8192;
            const auto work = std::int64_t(sz) * active;
            const int chunks = int(std::clamp<std::int64_t>(work / entries_per_chunk, 1, active));
            parallel_for(std::size_t(chunks), workers, double(work) * 5., [&](std::size_t chunk) {
                const int begin = int(chunk * std::size_t(active) / std::size_t(chunks));
                const int end = int((chunk + 1) * std::size_t(active) / std::size_t(chunks));
                constexpr int cap = 256;
                Entry buf_l[cap];
                Entry buf_r[cap];
                for (int j = begin; j < end; ++j) {
                    const int feat = order[std::size_t(root_known + j)];
                    const Entry* in = src0 + std::size_t(feat) * std::size_t(sz);
                    Entry* ol = dst0 + std::size_t(feat) * std::size_t(left);
                    Entry* or_ = dst0 + std::size_t(features) * std::size_t(left) +
                                 std::size_t(feat) * std::size_t(right);
                    int lp = 0, rp = 0;
                    for (int i = 0; i < sz; i += cap) {
                        const int cnt = std::min(cap, sz - i);
                        int bl = 0, br = 0;
                        for (int m = 0; m < cnt; ++m) {
                            Entry e = in[i + m];
                            const std::uint32_t raw = std::uint32_t(e.row);
                            const Index lr = rmap[raw & row_mask];
                            const unsigned g = unsigned(lr < left);
                            e.row = static_cast<Index>((raw & label_mask) | std::uint32_t(lr));
                            buf_l[bl] = e;
                            buf_r[br] = e;
                            bl += int(g);
                            br += int(1u - g);
                        }
                        if (la && bl) {
                            std::memcpy(ol + lp, buf_l, std::size_t(bl) * sizeof(Entry));
                            lp += bl;
                        }
                        if (ra && br) {
                            std::memcpy(or_ + rp, buf_r, std::size_t(br) * sizeof(Entry));
                            rp += br;
                        }
                    }
                    if (la) score_feature(l0, feat, ol, local_y);
                    if (ra) score_feature(r0, feat, or_, local_y);
                }
            });
        }

        // L1D-resident 4 KB thread-private routing buffer for the entire subtree.
        unsigned char local_goes_left[4096];
        std::vector<Task> sub_stack;
        sub_stack.reserve(64);
        sub_stack.push_back(std::move(r0));
        sub_stack.push_back(std::move(l0));

        while (!sub_stack.empty()) {
            Task t = std::move(sub_stack.back());
            sub_stack.pop_back();
            const int node = append_node(t);
            if (t.candidates.empty()) {
                release_saved(t.saved_id);
                continue;
            }
            int known = t.known_constants;
            const int f = select_feature(t.candidates, known, order, constants, seed);
            if (f < 0) {
                release_saved(t.saved_id);
                continue;
            }
            const Split sp = t.candidates[std::size_t(f)];
            const int lsz = sp.cut, rsz = t.size - lsz;
            if (split_gain(t, sp, rows) + eps < min_decrease) {
                release_saved(t.saved_id);
                continue;
            }
            if (t.saved_id >= 0) {
                auto splits = std::move(saved_splits[std::size_t(t.saved_id)]);
                release_saved(t.saved_id);
                const SavedSplit* cs = nullptr;
                for (const auto& s : splits) {
                    if (s.feature == f) {
                        cs = &s;
                        break;
                    }
                }
                nodes[std::size_t(node)].feature = f;
                nodes[std::size_t(node)].threshold = cs->threshold;
                Task l{t.begin, lsz, t.depth + 1, known, node, true, cs->left_total};
                Task r{t.begin + lsz, rsz, t.depth + 1, known, node, false, std::move(t.total)};
                for (int k = 0; k < classes; ++k) r.total[std::size_t(k)] -= l.total[std::size_t(k)];
                l.prepare(features, max_depth, min_split, min_leaf);
                r.prepare(features, max_depth, min_split, min_leaf);
                sub_stack.push_back(std::move(r));
                sub_stack.push_back(std::move(l));
                continue;
            }
            const Entry* source = ((t.depth & 1) ? second_bank : first_bank) +
                                  std::size_t(t.begin) * std::size_t(features);
            Entry* target = ((t.depth & 1) ? first_bank : second_bank) +
                            std::size_t(t.begin) * std::size_t(features);
            const Entry* chosen = source + std::size_t(f) * std::size_t(t.size);
            nodes[std::size_t(node)].feature = f;
            nodes[std::size_t(node)].threshold =
                (double(chosen[lsz - 1].value) + double(chosen[lsz].value)) * .5;

            Task l{t.begin, lsz, t.depth + 1, known, node, true, std::vector<Index>(std::size_t(classes))};
            Task r{t.begin + lsz, rsz, t.depth + 1, known, node, false, std::move(t.total)};
            route_children_packed(chosen, local_y, packing, local_goes_left, l, r,
                                  features, max_depth, min_split, min_leaf, 1);

            if (!l.candidates.empty() || !r.candidates.empty()) {
                const int active = features - known;
                NoWriteScratch l_nw, r_nw;
                if (allow_nowrite_for_classes(2)) {
                    if (l.size >= 64 && is_last_active_level(l, max_depth, min_split, min_leaf)) init_nowrite(l_nw);
                    if (r.size >= 64 && is_last_active_level(r, max_depth, min_split, min_leaf)) init_nowrite(r_nw);
                }
                NoWriteScratch* lnw = l_nw.enabled ? &l_nw : nullptr;
                NoWriteScratch* rnw = r_nw.enabled ? &r_nw : nullptr;
                constexpr int entries_per_chunk = 8192;
                const auto work = std::int64_t(t.size) * active;
                const int chunks = int(std::clamp<std::int64_t>(work / entries_per_chunk, 1, active));
                parallel_for(std::size_t(chunks), workers, double(work) * 5., [&](std::size_t chunk) {
                    const int begin = int(chunk * std::size_t(active) / std::size_t(chunks));
                    const int end = int((chunk + 1) * std::size_t(active) / std::size_t(chunks));
                    double l_bound = -1., r_bound = -1.;
                    for (int j = begin; j < end; ++j) {
                        const int feat = order[std::size_t(known + j)];
                        const Entry* in = source + std::size_t(feat) * std::size_t(t.size);
                        Entry* ol = target + std::size_t(feat) * std::size_t(lsz);
                        Entry* or_ = target + std::size_t(features) * std::size_t(lsz) +
                                     std::size_t(feat) * std::size_t(rsz);
                        partition_and_score_column(in, t.size, local_goes_left, local_y, feat,
                                                   l, ol, lnw, r, or_, rnw, &l_bound, &r_bound);
                    }
                });
                if (l_nw.enabled) finalize_nowrite(l, l_nw, nullptr);
                if (r_nw.enabled) finalize_nowrite(r, r_nw, nullptr);
            }
            sub_stack.push_back(std::move(r));
            sub_stack.push_back(std::move(l));
        }
    }

    static bool is_constant(const Entry* data, int size) noexcept {
        return data[size - 1].value <= data[0].value + feature_tolerance;
    }

    const float* x;
    const std::vector<Index> labels;
    int rows, features, classes, max_depth, min_split, min_leaf;
    unsigned seed;
    double min_decrease;
    std::vector<int> order, constants;
    TrainingBackend* backend;
    LabelPacking packing;
    BinaryColumns bin_cols;
    int col_stride = 0;
    Entry* first_bank = nullptr;
    Entry* second_bank = nullptr;
    RawVector<Entry> a, b;
    RawVector<Index> row_ids[2];
    RawVector<unsigned char> goes_left;
    RawVector<Index> row_map;
    std::vector<BinState> bin_states;
    std::vector<int> free_bin_ids;
    std::vector<std::vector<SavedSplit>> saved_splits;
    std::vector<int> free_saved_ids;
    int workers;
};

}  // namespace mlx_tree
#pragma GCC visibility pop
