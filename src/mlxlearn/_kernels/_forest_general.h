// Exact CART forest training for the cases the specialized Gini engines do not
// cover: random thresholds, the entropy (log_loss) criterion, missing values,
// sparse CSC features, multi-output targets and squared-error regression.
//
// Adapted from scikit-learn's splitter, partitioners, criterion and sorting.
// Authors: The scikit-learn developers
// SPDX-License-Identifier: BSD-3-Clause
// See THIRD_PARTY_NOTICES.md for the sources and local adaptations.
//
// The builder follows scikit-learn's DepthFirstTreeBuilder, BestSplitter,
// RandomSplitter (dense and sparse partitioners) and ClassificationCriterion:
//   - the same xorshift feature draws, constant-feature bookkeeping and DFS order;
//   - the same candidate positions (runs merged within FEATURE_THRESHOLD), the
//     same two missing-value search passes, and the same evaluation order, so a
//     strict ">" comparison resolves ties the way scikit-learn does;
//   - the floating-point contractions of scikit-learn's compiled criterion
//     (verified bit for bit against its stored node impurities).
// Integer sample weights (bootstrap counts, unit or uniform weights) reproduce
// scikit-learn's trees exactly: every class sum is an exact integer, whatever
// the order of accumulation. Fractional weights round, so the sums depend on
// the order scikit-learn visits samples, and splits that tie in real arithmetic
// (common at small nodes) are decided by that rounding. For those, fits
// switch to a faithful-order mode that keeps scikit-learn's own `samples` array:
// the same in-place introsort, missing-value swaps and final partition, and the
// criterion's forward-or-reverse update rule (see `evaluate_faithful`).
// Regression always runs in that mode: sums of w * y round for almost every
// target, so scikit-learn's splits, impurities and leaf means all depend on
// the order in which it visits samples.
//
// Speed comes from multithreading across trees, column-major features,
// per-node histograms for features with at most 256 distinct values, LSD radix
// sorts for continuous features, and nonzero-only extraction for sparse columns.
#pragma once
#include "_forest_fast_cpu.h"
#include <type_traits>

#pragma GCC visibility push(hidden)
namespace mlx_forest {
namespace general {

enum : int { kGini = 0, kEntropy = 1, kMSE = 2 };
constexpr std::uint8_t kNanCode = 255u;
constexpr std::size_t kNotCoded = ~std::size_t(0);

// One stored nonzero of a sparse column (value-sorted copy) or row (CSR copy).
struct SpEntry {
    float v;
    std::int32_t at;  // row (column copy) or feature (row copy)
};

// Read-only data shared by every tree of one fit.
struct Dataset {
    int n = 0;
    int d = 0;
    int outputs = 1;
    int kt = 0;      // total classes over all outputs
    int max_k = 0;
    int criterion = kGini;
    bool random_splitter = false;
    bool legacy_zero_tolerance = false;  // sklearn 1.7 treats every distinct float as separable
    float tolerance() const noexcept {
        return legacy_zero_tolerance ? 0.f : feature_tolerance;
    }
    std::vector<int> k_of;
    std::vector<int> k_off;
    std::vector<std::int32_t> lab;  // n * outputs flat class indices (k_off[o] + code)
    // Regression: borrowed n * outputs float64 targets in row order. Each
    // output then counts as one "class" (kt == outputs, max_k == 1), and the
    // per-node sums hold its total of w * y.
    const double* target = nullptr;
    bool regression() const noexcept { return criterion >= kMSE; }

    bool sparse = false;
    // Dense: column-major copy of X.
    RawVector<float> colx;
    FastDsView bins;  // exact byte bins for unweighted, single-output random splits
    // Unit-weight random splits can group rows by class once for the whole
    // forest. Stable partitions retain those groups in both children.
    RawVector<std::int32_t> grouped_rows;
    std::vector<double> root_counts;

    // Sparse: CSC with sorted indices, borrowed from the caller.
    const float* sp_data = nullptr;
    const std::int32_t* sp_idx = nullptr;
    const std::int64_t* sp_ptr = nullptr;
    // Sparse: each column's nonzeros sorted by value (ties in row order), so a
    // column scan yields a node's nonzeros already sorted. vs_pos[f] is the
    // first positive entry of column f. Explicit zeros are dropped.
    RawVector<SpEntry> vs;
    std::vector<std::int64_t> vs_ptr, vs_pos;
    // Sparse: a CSR copy (row -> nonzero features), for small nodes whose
    // nonzeros are cheaper to gather row by row than column by column.
    RawVector<SpEntry> csr;
    std::vector<std::int64_t> csr_ptr;
    double avg_col_nnz = 0.;

    std::vector<std::uint8_t> has_nan;   // dense only
    bool any_nan = false;
    std::vector<std::uint8_t> constant;  // finite and constant over every row
    // Dense features with few distinct values get one-byte codes for histograms.
    std::vector<std::int32_t> n_codes;
    std::vector<std::size_t> code_off;
    std::vector<float> code_vals;  // d * 256 ascending distinct values
    RawVector<std::uint8_t> codes;

    const float* col(int f) const noexcept { return colx.data() + std::size_t(f) * std::size_t(n); }

    void group_by_class() {
        root_counts.assign(std::size_t(kt), 0.);
        for (int y : lab) ++root_counts[y];
        std::vector<int> next(std::size_t(kt), 0);
        for (int k = 1; k < kt; ++k) next[k] = next[k - 1] + int(root_counts[k - 1]);
        grouped_rows.resize(std::size_t(n));
        for (int r = 0; r < n; ++r) grouped_rows[next[lab[r]]++] = r;
    }
};

// Assign one-byte codes to a dense column with at most 256 distinct values
// (255 when NaN needs the reserved code). Returns the number of codes, or 0.
inline int collect_codes(const float* __restrict x, int n, bool nan, float* __restrict vals) noexcept {
    const int limit = nan ? 255 : 256;
    int u = 0;
    for (int i = 0; i < n; ++i) {
        const float v = x[i];
        if (v != v) continue;
        int lo = 0, hi = u;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (vals[mid] < v) lo = mid + 1;
            else hi = mid;
        }
        if (lo < u && vals[lo] == v) continue;
        if (u == limit) return 0;
        for (int j = u; j > lo; --j) vals[j] = vals[j - 1];
        vals[lo] = v;
        ++u;
    }
    return u;
}

inline void build_dense(Dataset& ds, const float* __restrict x, int workers) {
    const int n = ds.n, d = ds.d;
    ds.colx.resize(std::size_t(n) * std::size_t(d));
    float* __restrict colx = ds.colx.data();
    // Blocked transpose: 64-row tiles keep both sides cache resident.
    const int row_tiles = 1 + (n - 1) / 64;
    parallel_for(std::size_t(row_tiles), workers, double(n) * double(d) * 1.5, [&](std::size_t t) {
        const int r0 = int(t) * 64;
        const int r1 = r0 + std::min(n - r0, 64);
        for (int f0 = 0; f0 < d;) {
            const int f1 = f0 + std::min(d - f0, 64);
            for (int r = r0; r < r1; ++r) {
                const float* src = x + std::size_t(r) * std::size_t(d);
                for (int f = f0; f < f1; ++f) colx[std::size_t(f) * std::size_t(n) + std::size_t(r)] = src[f];
            }
            f0 = f1;
        }
    });
    ds.has_nan.assign(std::size_t(d), 0u);
    ds.constant.assign(std::size_t(d), 0u);
    ds.n_codes.assign(std::size_t(d), 0);
    ds.code_off.assign(std::size_t(d), kNotCoded);
    if (!ds.random_splitter) ds.code_vals.assign(std::size_t(d) * 256u, 0.f);
    parallel_for(std::size_t(d), workers, double(n) * double(d) * 4., [&](std::size_t f) {
        const float* c = colx + f * std::size_t(n);
        bool nan = false;
        float lo = std::numeric_limits<float>::infinity();
        float hi = -lo;
        for (int i = 0; i < n; ++i) {
            const float v = c[i];
            if (v != v) { nan = true; continue; }
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
        // A declined byte fit may reach here without a Python finiteness
        // scan. An all-NaN column keeps the opposite pair of infinities.
        if (lo == -std::numeric_limits<float>::infinity() || hi == std::numeric_limits<float>::infinity())
            throw InputError("Input X contains infinity.");
        ds.has_nan[f] = nan ? 1u : 0u;
        ds.constant[f] = (!nan && hi <= lo + ds.tolerance()) ? 1u : 0u;
        if (!ds.random_splitter && !ds.constant[f] && hi >= lo) {
            ds.n_codes[f] = collect_codes(c, n, nan, ds.code_vals.data() + f * 256u);
        }
    });
    for (int f = 0; f < d; ++f) ds.any_nan = ds.any_nan || ds.has_nan[std::size_t(f)] != 0;
    // Regression keeps the distinct-value counts as a hint for sorting, but its
    // order-preserving search never reads the byte codes.
    if (ds.random_splitter || ds.regression()) return;
    std::size_t total = 0;
    for (int f = 0; f < d; ++f) {
        if (ds.n_codes[std::size_t(f)] > 0) {
            ds.code_off[std::size_t(f)] = total;
            total += std::size_t(n);
        }
    }
    ds.codes.resize(std::max<std::size_t>(total, 1u));
    parallel_for(std::size_t(d), workers, double(total) * 8., [&](std::size_t f) {
        if (ds.code_off[f] == kNotCoded) return;
        const float* c = colx + f * std::size_t(n);
        const float* vals = ds.code_vals.data() + f * 256u;
        const int u = ds.n_codes[f];
        std::uint8_t* out = ds.codes.data() + ds.code_off[f];
        for (int i = 0; i < n; ++i) {
            const float v = c[i];
            if (v != v) { out[i] = kNanCode; continue; }
            int lo = 0, hi = u - 1;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (vals[mid] < v) lo = mid + 1;
                else hi = mid;
            }
            out[i] = std::uint8_t(lo);
        }
    });
}

inline void build_sparse(Dataset& ds, int workers) {
    const int d = ds.d;
    ds.has_nan.assign(std::size_t(d), 0u);
    ds.constant.assign(std::size_t(d), 0u);
    ds.n_codes.assign(std::size_t(d), 0);
    ds.code_off.assign(std::size_t(d), kNotCoded);
    parallel_for(std::size_t(d), workers, double(ds.sp_ptr[d]) * 2., [&](std::size_t f) {
        const std::int64_t a = ds.sp_ptr[f], b = ds.sp_ptr[f + 1];
        float lo = std::numeric_limits<float>::infinity();
        float hi = -lo;
        std::int64_t nonzero = 0;
        for (std::int64_t k = a; k < b; ++k) {
            const float v = ds.sp_data[k];
            if (v == 0.f) continue;
            ++nonzero;
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
        if (nonzero < ds.n) {
            lo = std::min(lo, 0.f);
            hi = std::max(hi, 0.f);
        }
        ds.constant[f] = (hi <= lo + ds.tolerance()) ? 1u : 0u;
    });

    // Value-sorted column copies without explicit zeros.
    ds.vs_ptr.assign(std::size_t(d) + 1u, 0);
    ds.vs_pos.assign(std::size_t(d), 0);
    for (int f = 0; f < d; ++f) {
        std::int64_t c = 0;
        for (std::int64_t k = ds.sp_ptr[f]; k < ds.sp_ptr[f + 1]; ++k) c += ds.sp_data[k] != 0.f;
        ds.vs_ptr[std::size_t(f) + 1u] = ds.vs_ptr[std::size_t(f)] + c;
    }
    const std::int64_t stored = ds.vs_ptr[std::size_t(d)];
    ds.vs.resize(std::size_t(std::max<std::int64_t>(stored, 1)));
    ds.avg_col_nnz = double(stored) / double(d);
    parallel_for(std::size_t(d), workers, double(stored) * 30., [&](std::size_t f) {
        SpEntry* out = ds.vs.data() + ds.vs_ptr[f];
        std::int64_t c = 0;
        for (std::int64_t k = ds.sp_ptr[f]; k < ds.sp_ptr[f + 1]; ++k)
            if (ds.sp_data[k] != 0.f) out[c++] = {ds.sp_data[k], ds.sp_idx[k]};
        // Rows arrive ascending, so a stable sort keeps equal values in row order,
        // the order every other extraction path produces.
        std::stable_sort(out, out + c, [](const SpEntry& a, const SpEntry& b) { return a.v < b.v; });
        std::int64_t neg = 0;
        while (neg < c && out[neg].v < 0.f) ++neg;
        ds.vs_pos[f] = ds.vs_ptr[f] + neg;
    });

    // CSR copy: counting transpose of the stored nonzeros.
    const int n = ds.n;
    ds.csr_ptr.assign(std::size_t(n) + 1u, 0);
    for (int f = 0; f < d; ++f)
        for (std::int64_t k = ds.vs_ptr[std::size_t(f)]; k < ds.vs_ptr[std::size_t(f) + 1u]; ++k)
            ++ds.csr_ptr[std::size_t(ds.vs[std::size_t(k)].at) + 1u];
    for (int r = 0; r < n; ++r) ds.csr_ptr[std::size_t(r) + 1u] += ds.csr_ptr[std::size_t(r)];
    ds.csr.resize(std::size_t(std::max<std::int64_t>(stored, 1)));
    {
        std::vector<std::int64_t> fill(ds.csr_ptr.begin(), ds.csr_ptr.end() - 1);
        for (int f = 0; f < d; ++f)
            for (std::int64_t k = ds.vs_ptr[std::size_t(f)]; k < ds.vs_ptr[std::size_t(f) + 1u]; ++k) {
                const SpEntry e = ds.vs[std::size_t(k)];
                ds.csr[std::size_t(fill[std::size_t(e.at)]++)] = {e.v, f};
            }
    }
}

// ---------------------------------------------------------------------------
// Criterion: scikit-learn's ClassificationCriterion arithmetic.
// ---------------------------------------------------------------------------

struct Criterion {
    int outputs = 1;
    int kt = 0;
    int criterion = kGini;
    const int* k_of = nullptr;
    const int* k_off = nullptr;
    double inv_ln2_div = 0.;  // ln(2.0), divided by as in sklearn's log()

    inline double log2s(double x) const noexcept { return std::log(x) / inv_ln2_div; }

    double node_impurity(const double* __restrict t, double w) const noexcept {
        if (criterion == kGini) {
            double g = 0.;
            for (int o = 0; o < outputs; ++o) {
                const double* to = t + k_off[o];
                double sq = 0.;
                for (int c = 0; c < k_of[o]; ++c) sq = std::fma(to[c], to[c], sq);
                g += 1. - sq / (w * w);
            }
            return g / double(outputs);
        }
        double e = 0.;
        for (int c = 0; c < kt; ++c) {
            double p = t[c];
            if (p > 0.) {
                p /= w;
                e = std::fma(-p, log2s(p), e);
            }
        }
        return e / double(outputs);
    }

    void children(const double* __restrict l, const double* __restrict t, double wl, double wr,
                  double& il, double& ir) const noexcept {
        if (criterion == kGini) {
            double gl = 0., gr = 0.;
            for (int o = 0; o < outputs; ++o) {
                const int off = k_off[o];
                double sl = 0., sr = 0.;
                for (int c = off; c < off + k_of[o]; ++c) {
                    const double lc = l[c];
                    const double rc = t[c] - lc;
                    sl = std::fma(lc, lc, sl);
                    sr = std::fma(rc, rc, sr);
                }
                gl += 1. - sl / (wl * wl);
                gr += 1. - sr / (wr * wr);
            }
            il = gl / double(outputs);
            ir = gr / double(outputs);
            return;
        }
        double el = 0., er = 0.;
        for (int c = 0; c < kt; ++c) {
            double p = l[c];
            if (p > 0.) {
                p /= wl;
                el = std::fma(-p, log2s(p), el);
            }
            p = t[c] - l[c];
            if (p > 0.) {
                p /= wr;
                er = std::fma(-p, log2s(p), er);
            }
        }
        il = el / double(outputs);
        ir = er / double(outputs);
    }

    inline double proxy(const double* __restrict l, const double* __restrict t, double wl, double wr) const noexcept {
        double il, ir;
        children(l, t, wl, wr, il, ir);
        return std::fma(-wr, ir, -(wl * il));
    }

    // scikit-learn's MSE criterion. `t` and `l` hold each output's sum of
    // w * y over the node and its left child; `sq` is the node's sum of
    // w * y * y over every output. The contractions below are the ones in
    // scikit-learn's compiled criterion: products that feed a running sum in
    // the same statement are fused, and squared means are not.
    double mse_node_impurity(const double* __restrict t, double sq, double w) const noexcept {
        double impurity = sq / w;
        for (int o = 0; o < outputs; ++o) {
            const double mean = t[o] / w;
            impurity -= mean * mean;
        }
        return impurity / double(outputs);
    }

    void mse_children(const double* __restrict l, const double* __restrict t, double sq_left, double sq,
                      double wl, double wr, double& il, double& ir) const noexcept {
        const double sq_right = sq - sq_left;
        il = sq_left / wl;
        ir = sq_right / wr;
        for (int o = 0; o < outputs; ++o) {
            const double ml = l[o] / wl;
            const double mr = (t[o] - l[o]) / wr;
            il -= ml * ml;
            ir -= mr * mr;
        }
        il /= double(outputs);
        ir /= double(outputs);
    }

    inline double mse_proxy(const double* __restrict l, const double* __restrict t, double wl, double wr) const noexcept {
        double pl = 0., pr = 0.;
        for (int o = 0; o < outputs; ++o) {
            const double sl = l[o];
            const double sr = t[o] - sl;
            pl = std::fma(sl, sl, pl);
            pr = std::fma(sr, sr, pr);
        }
        return pl / wl + pr / wr;
    }
};

// ---------------------------------------------------------------------------
// Per-worker scratch reused across trees.
// ---------------------------------------------------------------------------

struct Sample {
    std::int32_t row;
    std::int32_t y;  // flat class index of a single-output row (0 otherwise)
    double w;
};

struct VItem {
    float v;
    std::int32_t pos;  // node-local sample position; -1 marks the sparse zero block
};

struct Best {
    double proxy = -std::numeric_limits<double>::infinity();
    int feature = -1;
    double threshold = 0.;
    bool missing_left = false;
    int n_left = 0;
    int n_missing = 0;
    bool partitioned = false;  // The final random candidate can already be in place.
};

struct GenTree {
    std::vector<Node> nodes;
    // Class counts per node. When summation can round, the last column
    // stores the independently accumulated node weight (see _ForestTree).
    std::vector<double> counts;
    std::vector<std::uint8_t> missing_left;
    int depth = 0;
};

struct Workspace {
    RawVector<Sample> bank[2];
    RawVector<std::int32_t> rows[2];
    std::vector<float> best_vals;
    RawVector<std::uint8_t> best_bytes;
    std::vector<std::int32_t> features, constant_features, slot;
    RawVector<VItem> items, tmp, neg, pos, orig;
    // Sparse small-node lists: for each feature with a nonzero in the node
    // (stamp == epoch), a singly linked list of its (value, position) entries
    // in ascending position, threaded through list_next from list_head.
    std::vector<std::uint32_t> stamp;
    std::vector<std::int32_t> list_head;
    RawVector<std::int32_t> list_next;
    RawVector<VItem> list_item;
    std::uint32_t epoch = 0;
    std::vector<float> vals;
    RawVector<std::uint8_t> byte_vals;
    std::vector<double> l, t, m, z, hist, hist_w, child;
    std::vector<std::int32_t> hist_n, boot, ties;
    std::vector<double> weights;
    std::vector<std::int32_t> miss, sorted_rows;
    struct Frame {
        int begin, size, depth, parent, known;
        bool left;
        double impurity;
        bool carried;  // class totals stored in frame_t (integer weights only)
    };
    std::vector<Frame> stack;
    // Class totals and total weight of each pending frame, kt + 1 per frame.
    std::vector<double> frame_t;
};

inline std::uint32_t radix_key(float v) noexcept { return float_radix_key(v); }

// Ascending sort of (value, position) items. Order among equal values is
// irrelevant: candidate splits fall only between distinct values.
inline void sort_vitems(VItem* __restrict a, VItem* __restrict tmp, int m) noexcept {
    if (m <= 40) {
        for (int i = 1; i < m; ++i) {
            const VItem x = a[i];
            int j = i - 1;
            while (j >= 0 && a[j].v > x.v) {
                a[j + 1] = a[j];
                --j;
            }
            a[j + 1] = x;
        }
        return;
    }
    std::uint32_t counts[3][2048];
    std::memset(counts, 0, sizeof(counts));
    for (int i = 0; i < m; ++i) {
        const std::uint32_t k = radix_key(a[i].v);
        ++counts[0][k & 2047u];
        ++counts[1][(k >> 11) & 2047u];
        ++counts[2][k >> 22];
    }
    VItem* src = a;
    VItem* dst = tmp;
    const unsigned shifts[3] = {0u, 11u, 22u};
    for (int pass = 0; pass < 3; ++pass) {
        std::uint32_t* c = counts[pass];
        const std::uint32_t first = radix_key(src[0].v);
        const unsigned digit = (first >> shifts[pass]) & 2047u;
        if (c[digit] == std::uint32_t(m)) continue;  // one bucket: pass is a no-op
        std::uint32_t sum = 0;
        for (int b = 0; b < 2048; ++b) {
            const std::uint32_t x = c[b];
            c[b] = sum;
            sum += x;
        }
        for (int i = 0; i < m; ++i) {
            const std::uint32_t k = (radix_key(src[i].v) >> shifts[pass]) & 2047u;
            dst[c[k]++] = src[i];
        }
        std::swap(src, dst);
    }
    if (src != a) std::memcpy(a, src, std::size_t(m) * sizeof(VItem));
}

// ---------------------------------------------------------------------------
// scikit-learn's simultaneous_sort(use_three_way_partition=True), ported line
// for line from sklearn/utils/_sorting.pyx. The order it leaves equal values in
// decides the order the criterion accumulates class weights, so wherever values
// tie the faithful-order mode must use it, not another (stable or faster) sort.
// ---------------------------------------------------------------------------

namespace sksort {

// The algorithm swaps (value, index) pairs and compares values only, so the
// final order is a function of the values alone: sorting compact (value,
// position) items and then permuting the samples gives sklearn's order.
using Item = VItem;

inline void swap2(Item* __restrict a, std::ptrdiff_t i, std::ptrdiff_t j) noexcept { std::swap(a[i], a[j]); }

// Median of three pivot selection, after Bentley and McIlroy (1993).
inline float median3(const Item* a, std::ptrdiff_t n) noexcept {
    const float x = a[0].v, y = a[n / 2].v, z = a[n - 1].v;
    if (x < y) {
        if (y < z) return y;
        if (x < z) return z;
        return x;
    }
    if (y < z) {
        if (x < z) return x;
        return z;
    }
    return y;
}

inline void sift_down(Item* a, std::ptrdiff_t start, std::ptrdiff_t end) noexcept {
    std::ptrdiff_t root = start;
    while (true) {
        const std::ptrdiff_t child = root * 2 + 1;
        std::ptrdiff_t maxind = root;
        if (child < end && a[maxind].v < a[child].v) maxind = child;
        if (child + 1 < end && a[maxind].v < a[child + 1].v) maxind = child + 1;
        if (maxind == root) break;
        swap2(a, root, maxind);
        root = maxind;
    }
}

inline void heapsort(Item* a, std::ptrdiff_t n) noexcept {
    std::ptrdiff_t start = (n - 2) / 2;  // n > 1 here
    std::ptrdiff_t end = n;
    while (true) {
        sift_down(a, start, end);
        if (start == 0) break;
        --start;
    }
    end = n - 1;
    while (end > 0) {
        swap2(a, 0, end);
        sift_down(a, 0, end);
        --end;
    }
}

inline void insertion_sort(Item* a, std::ptrdiff_t n) noexcept {
    for (std::ptrdiff_t i = 1; i < n; ++i) {
        const Item t = a[i];
        std::ptrdiff_t j = i;
        while (j > 0 && a[j - 1].v > t.v) {
            a[j] = a[j - 1];
            --j;
        }
        a[j] = t;
    }
}

inline void introsort_3way(Item* a, std::ptrdiff_t n, std::ptrdiff_t maxd, int cutoff) noexcept {
    while (n > cutoff) {
        if (maxd <= 0) {  // max depth limit exceeded ("gone quadratic")
            heapsort(a, n);
            return;
        }
        --maxd;
        const float pivot = median3(a, n);
        std::ptrdiff_t i = 0, l = 0, r = n;
        while (i < r) {
            const float v = a[i].v;
            if (v < pivot) {
                swap2(a, i, l);
                ++i;
                ++l;
            } else if (v > pivot) {
                --r;
                swap2(a, i, r);
            } else {
                ++i;
            }
        }
        introsort_3way(a, l, maxd, cutoff);
        a += r;
        n -= r;
    }
    insertion_sort(a, n);
}

inline void simultaneous_sort(Item* a, std::ptrdiff_t n, bool legacy) noexcept {
    if (n == 0) return;
    const std::ptrdiff_t maxd = 2 * std::ptrdiff_t(std::log2(double(n)));
    // Before 1.9 sklearn partitioned down to singletons. The newer
    // insertion-sort cutoff changes the order of equal feature values.
    introsort_3way(a, n, maxd, legacy ? 1 : 15);
}

// The same introsort, shortened with an ascending copy of the input (`sorted`)
// and `ties[k]`, the number of j in [1, k] with sorted[j] == sorted[j - 1].
// A three-way partition never separates equal values, so every subarray the
// introsort visits holds exactly the items of one block sorted[S, S + n). When
// that block has no ties, its ascending order is unique and the introsort would
// leave exactly it: copy it instead of sorting.
struct TieIndex {
    const Item* sorted;
    const std::int32_t* ties;
    bool any(std::ptrdiff_t S, std::ptrdiff_t n) const noexcept { return n > 1 && ties[S + n - 1] != ties[S]; }
};

inline void introsort_3way_ties(Item* a, std::ptrdiff_t n, std::ptrdiff_t maxd, const TieIndex& t,
                                std::ptrdiff_t S) noexcept {
    while (n > 15) {
        if (!t.any(S, n)) {
            std::memcpy(a, t.sorted + S, std::size_t(n) * sizeof(Item));
            return;
        }
        if (maxd <= 0) {
            heapsort(a, n);
            return;
        }
        --maxd;
        const float pivot = median3(a, n);
        std::ptrdiff_t i = 0, l = 0, r = n;
        while (i < r) {
            const float v = a[i].v;
            if (v < pivot) {
                swap2(a, i, l);
                ++i;
                ++l;
            } else if (v > pivot) {
                --r;
                swap2(a, i, r);
            } else {
                ++i;
            }
        }
        introsort_3way_ties(a, l, maxd, t, S);
        a += r;
        n -= r;
        S += r;
    }
    if (!t.any(S, n)) {
        std::memcpy(a, t.sorted + S, std::size_t(n) * sizeof(Item));
        return;
    }
    insertion_sort(a, n);
}

inline void simultaneous_sort_ties(Item* a, std::ptrdiff_t n, const TieIndex& t) noexcept {
    if (n == 0) return;
    const std::ptrdiff_t maxd = 2 * std::ptrdiff_t(std::log2(double(n)));
    introsort_3way_ties(a, n, maxd, t, 0);
}

}  // namespace sksort

// ---------------------------------------------------------------------------
// Tree builder
// ---------------------------------------------------------------------------

struct Params {
    int max_depth = 0;
    int min_split = 2;
    int min_leaf = 1;
    int max_features = 1;
    double min_weight_leaf = 0.;
    double min_decrease = 0.;
    // scikit-learn < 1.9 evaluates the split that sends only missing values
    // right after both missing-value passes; 1.9 evaluates it after the first.
    bool legacy_splitter = false;
    // Faithful-order mode: 0 = when weights can round, 1 = always, -1 = never.
    int faithful = 0;
};

class Builder {
public:
    // `xlogx` (k * ln k for k = 0..xlogx_size-1) enables exact candidate
    // screening when every weight is an integer; see `screened`.
    Builder(const Dataset& ds, const Criterion& crit, const Params& p, Workspace& ws,
            const double* xlogx = nullptr, std::size_t xlogx_size = 0)
        : ds_(ds), crit_(crit), p_(p), ws_(ws), xlogx_(xlogx), xlogx_size_(xlogx_size) {}

    void build(const double* __restrict weights, unsigned seed, GenTree& out) {
        const int n = ds_.n, d = ds_.d, kt = ds_.kt;
        seed_ = seed;
        reg_ = ds_.regression();
        const bool grouped = !ds_.grouped_rows.empty();
        if (grouped) {
            for (auto& rows : ws_.rows) rows.resize(std::size_t(n));
            if (ds_.bins.qcol) ws_.best_bytes.resize(std::size_t(n));
            else ws_.best_vals.resize(std::size_t(n));
        } else {
            for (auto& bank : ws_.bank) bank.resize(std::size_t(n));
        }
        ws_.features.resize(std::size_t(d));
        ws_.constant_features.resize(std::size_t(d));
        std::iota(ws_.features.begin(), ws_.features.end(), 0);
        ws_.l.assign(std::size_t(kt), 0.);
        ws_.t.assign(std::size_t(kt), 0.);
        ws_.m.assign(std::size_t(kt), 0.);
        ws_.z.assign(std::size_t(kt), 0.);
        ws_.child.assign(std::size_t(kt), 0.);
        if (ds_.sparse) {
            ws_.slot.assign(std::size_t(n), -1);
            if (ws_.stamp.size() != std::size_t(d)) {
                ws_.stamp.assign(std::size_t(d), 0u);
                ws_.list_head.assign(std::size_t(d), -1);
                ws_.epoch = 0;
            }
        }
        lists_ = false;

        int size = grouped ? n : 0;
        total_w_ = size;
        bool integral = true;
        if (!grouped) {
            Sample* root = ws_.bank[0].data();
            const bool single = ds_.outputs == 1 && !reg_;  // regression rows carry no class
            for (int r = 0; r < n; ++r) {
                const double w = weights[r];
                total_w_ += w;
                integral = integral && w == std::floor(w);
                if (w != 0.) {
                    if (ds_.sparse) ws_.slot[std::size_t(r)] = size;
                    root[size++] = {r, single ? ds_.lab[std::size_t(r)] : 0, w};
                }
            }
        }
        // Integer weights keep every class sum an exact integer, so cheap exact
        // bounds can rule out candidates before the exact sklearn arithmetic.
        screen_ = integral && total_w_ < 9.0e15 &&
                  (crit_.criterion == kGini || (xlogx_ && total_w_ < double(xlogx_size_)));
        // Fractional weights round, so sums must follow scikit-learn's sample
        // order, including the version-specific handling of missing values.
        // Sums of w * y round whatever the weights are.
        faithful_ = reg_ || (p_.faithful >= 0 && (p_.faithful > 0 || !integral || total_w_ >= 9.0e15));
        if (ds_.random_splitter) {
            // The sparse extractor swaps rows in place. The legacy dense NaN
            // range scan also depends on the order left by previous candidates.
            faithful_ = faithful_ || ds_.sparse || (ds_.any_nan && p_.legacy_splitter);
            if (ds_.bins.qcol) ws_.byte_vals.resize(std::size_t(n));
            else if (!ds_.sparse) ws_.vals.resize(std::size_t(n));
            screen_ = false;
        }
        if (faithful_) screen_ = false;

        out.nodes.clear();
        out.counts.clear();
        out.missing_left.clear();
        out.depth = 0;
        // A regression node stores its sums and its weight; their quotient is
        // the node's mean, as scikit-learn computes it.
        const bool store_weight = reg_ || !integral || total_w_ >= 9.0e15;
        const std::size_t value_stride = std::size_t(ds_.outputs) * std::size_t(ds_.max_k) + store_weight;
        ws_.stack.clear();
        ws_.stack.push_back({0, size, 0, -1, 0, false, std::numeric_limits<double>::infinity(), false});
        bool first = true;
        // With integer weights every class sum is exact, so a child's totals
        // follow from its parent's and its sibling's without another pass.
        const bool carry = !reg_ && integral && total_w_ < 9.0e15;
        const std::size_t stride = std::size_t(kt) + 1u;

        while (!ws_.stack.empty()) {
            const std::size_t frame_at = ws_.stack.size() - 1u;
            const Workspace::Frame fr = ws_.stack.back();
            ws_.stack.pop_back();
            if (out.nodes.size() >= std::size_t(std::numeric_limits<std::int32_t>::max()))
                throw InputError("Tree exceeds the supported number of nodes.");
            const int node_id = int(out.nodes.size());
            if (fr.parent >= 0) {
                Node& parent = out.nodes[std::size_t(fr.parent)];
                (fr.left ? parent.left : parent.right) = node_id;
            }
            out.depth = std::max(out.depth, fr.depth);
            // The faithful-order mode permutes one samples array in place, as
            // scikit-learn does; otherwise each depth reads the bank the parent
            // partitioned into.
            Sample* src = grouped ? nullptr : ws_.bank[faithful_ ? 0 : (fr.depth & 1)].data() + fr.begin;
            const int m = fr.size;

            double* __restrict t = ws_.t.data();
            double wt = 0.;
            const int outs = ds_.outputs;
            const std::int32_t* __restrict lab = ds_.lab.data();
            if (fr.carried) {
                const double* stored = ws_.frame_t.data() + frame_at * stride;
                std::copy(stored, stored + kt, t);
                wt = stored[kt];
            } else if (grouped) {
                std::copy(ds_.root_counts.begin(), ds_.root_counts.end(), t);
                wt = n;
            } else if (reg_) {
                wt = node_totals(src, m, t);
            } else {
                std::fill(ws_.t.begin(), ws_.t.end(), 0.);
                for (int i = 0; i < m; ++i) {
                    const double w = src[i].w;
                    const std::int32_t* yl = lab + std::size_t(src[i].row) * std::size_t(outs);
                    for (int o = 0; o < outs; ++o) t[yl[o]] += w;
                    wt += w;
                }
            }

            bool leaf = fr.depth >= p_.max_depth || m < p_.min_split || m / 2 < p_.min_leaf ||
                        wt < 2. * p_.min_weight_leaf;
            double impurity = fr.impurity;
            if (first) {
                // A regression tree whose rows all weigh zero keeps the 0/0
                // impurity scikit-learn stores for it.
                if (reg_) impurity = crit_.mse_node_impurity(t, sq_total_, wt);
                else impurity = m > 0 ? crit_.node_impurity(t, wt) : 0.;
                first = false;
            }
            leaf = leaf || impurity <= eps;

            Best best;
            int known = fr.known;
            double il = 0., ir = 0.;
            if (!leaf) {
                const std::int32_t* rows = nullptr;
                if (grouped) {
                    rows = fr.depth == 0 ? ds_.grouped_rows.data() : ws_.rows[fr.depth & 1].data() + fr.begin;
                }
                known = split_node(src, rows, m, wt, fr.known, fr.begin, best);
                if (best.feature < 0) {
                    leaf = true;
                } else {
                    // Children impurities as sklearn recomputes them after partitioning.
                    double wl = 0.;
                    double sq_left = 0.;  // regression: the left child's sum of w * y * y
                    if (!grouped) std::fill(ws_.child.begin(), ws_.child.end(), 0.);
                    double* __restrict cl = ws_.child.data();
                    if (grouped) {
                        wl = best.n_left;
                    } else if (faithful_ && p_.legacy_splitter && best.n_missing) {
                        wl = partition_legacy_missing(src, m, best, wt, cl, sq_left);
                    } else {
                        const Sample* part = src;
                        if (!faithful_) {
                            partition(fr, best);
                            part = ws_.bank[(fr.depth + 1) & 1].data() + fr.begin;
                        } else if (!best.partitioned) {
                            if (ds_.sparse) {
                                partition_sparse_ordered(src, m, fr.begin, best);
                            } else if (partition_inplace(src, m, best) != best.n_left) {
                                throw std::runtime_error("forest split partition mismatch");
                            }
                        }
                        int pos = 0;
                        update_faithful(part, m, pos, best.n_left, cl, wl, wt);
                        if (reg_) sq_left = sum_squares(part, 0, best.n_left, sq_left);
                    }
                    const double wr = wt - wl;
                    child_w_ = wl;
                    if (reg_) crit_.mse_children(cl, t, sq_left, sq_total_, wl, wr, il, ir);
                    else crit_.children(cl, t, wl, wr, il, ir);
                    double gain = std::fma(-(wr / wt), ir, impurity);
                    gain = std::fma(-(wl / wt), il, gain);
                    gain *= wt / total_w_;
                    if (gain + eps < p_.min_decrease) leaf = true;
                    // The carried class counts are sufficient for terminal children.
                    if (grouped && !leaf && fr.depth + 1 < p_.max_depth && (il > eps || ir > eps)) {
                        auto* dst = ws_.rows[(fr.depth + 1) & 1].data() + fr.begin;
                        if (ds_.bins.qcol) partition_grouped(rows, dst, m, best.n_left, ws_.best_bytes.data());
                        else partition_grouped(rows, dst, m, best.n_left, ws_.best_vals.data());
                    }
                }
            }

            Node node;
            node.samples = m;
            node.impurity = impurity;
            if (!leaf) {
                node.feature = best.feature;
                node.threshold = best.threshold;
            }
            out.nodes.push_back(node);
            out.missing_left.push_back((!leaf && best.missing_left) ? 1u : 0u);
            const std::size_t base = out.counts.size();
            out.counts.resize(base + value_stride, 0.);
            if (store_weight) out.counts.back() = wt;
            for (int o = 0; o < outs; ++o) {
                const int off = ds_.k_off[std::size_t(o)];
                for (int c = 0; c < ds_.k_of[std::size_t(o)]; ++c)
                    out.counts[base + std::size_t(o) * std::size_t(ds_.max_k) + std::size_t(c)] = t[off + c];
            }

            if (!leaf) {
                if (carry) {
                    // Right child at frame_at, left child at frame_at + 1.
                    if (ws_.frame_t.size() < (frame_at + 2u) * stride) ws_.frame_t.resize((frame_at + 2u) * stride);
                    double* right = ws_.frame_t.data() + frame_at * stride;
                    double* left = right + stride;
                    const double* cl = ws_.child.data();
                    double wl = 0.;
                    for (int k = 0; k < kt; ++k) {
                        left[k] = cl[k];
                        right[k] = t[k] - cl[k];
                    }
                    wl = child_w_;
                    left[kt] = wl;
                    right[kt] = wt - wl;
                }
                ws_.stack.push_back({fr.begin + best.n_left, m - best.n_left, fr.depth + 1, node_id,
                                     known, false, ir, carry});
                ws_.stack.push_back({fr.begin, best.n_left, fr.depth + 1, node_id, known, true, il, carry});
            }
        }
    }

private:
    const Dataset& ds_;
    const Criterion& crit_;
    const Params& p_;
    Workspace& ws_;
    const double* xlogx_ = nullptr;
    std::size_t xlogx_size_ = 0;
    unsigned seed_ = 1u;
    double total_w_ = 0.;
    // Candidate screening state (integer weights only). Gini keeps the exact
    // sums of squared class weights of each child; entropy keeps the sums of
    // c * ln c over the children's class weights.
    bool screen_ = false;
    bool faithful_ = false;
    // Regression: targets are real values, and the current node's sum of
    // w * y * y is kept for its children's impurities.
    bool reg_ = false;
    double sq_total_ = 0.;
    double fast_l_ = 0., fast_r_ = 0., margin_ = 0.;
    double child_w_ = 0.;  // left child's weight after the last partition
    float best_cut_ = 0.f;  // inclusive float or byte cut for partitioning grouped rows
    // Sparse: the current node's nonzeros are held in per-feature lists.
    bool lists_ = false;
    // Sparse: sparse_nonzeros left ws_.neg and ws_.pos sorted by value.
    bool nz_sorted_ = false;

    inline double xlogx(double k) const noexcept { return xlogx_[std::size_t(k)]; }

    // Start screening a scan whose left child currently holds ws_.l.
    void fast_init() noexcept {
        if (!screen_) return;
        const double* l = ws_.l.data();
        const double* t = ws_.t.data();
        fast_l_ = fast_r_ = 0.;
        for (int k = 0; k < ds_.kt; ++k) {
            const double r = t[k] - l[k];
            if (crit_.criterion == kGini) {
                fast_l_ += l[k] * l[k];
                fast_r_ += r * r;
            } else {
                fast_l_ += xlogx(l[k]);
                fast_r_ += xlogx(r);
            }
        }
    }

    // Move weight w of flat class k from the right child to the left child.
    inline void fast_move(int k, double w) noexcept {
        const double l = ws_.l[std::size_t(k)];
        const double r = ws_.t[std::size_t(k)] - l;
        if (crit_.criterion == kGini) {
            fast_l_ += (2. * l + w) * w;
            fast_r_ += (w - 2. * r) * w;
        } else {
            fast_l_ += xlogx(l + w) - xlogx(l);
            fast_r_ += xlogx(r - w) - xlogx(r);
        }
    }

    // Upper estimate of sklearn's proxy; within margin_ of its computed value.
    inline double fast_proxy(double wl, double wt) const noexcept {
        const double wr = wt - wl;
        const double outs = double(ds_.outputs);
        if (crit_.criterion == kGini) return (fast_l_ / wl + fast_r_ / wr) / outs - wt;
        return (fast_l_ - outs * xlogx(wl) + fast_r_ - outs * xlogx(wr)) / (outs * crit_.inv_ln2_div);
    }

    void set_margin(double wt) noexcept {
        if (!screen_) return;
        // Both the table estimate and sklearn's own evaluation carry rounding
        // error of a few ulps per class term; this bound is far above both.
        const double terms = double(ds_.kt + 2 * ds_.outputs + 4);
        if (crit_.criterion == kGini) {
            margin_ = 64. * terms * eps * (wt + 1.);
        } else {
            margin_ = 64. * terms * eps * ((xlogx(wt) + wt) / crit_.inv_ln2_div + wt + 1.);
        }
    }

    inline void add_left(const Sample& s, double* __restrict l, double& wl) noexcept {
        const std::int32_t* yl = ds_.lab.data() + std::size_t(s.row) * std::size_t(ds_.outputs);
        for (int o = 0; o < ds_.outputs; ++o) {
            if (screen_) fast_move(yl[o], s.w);
            l[yl[o]] += s.w;
        }
        wl += s.w;
    }

    inline void add_left_block(const double* __restrict h, double w, double* __restrict l, double& wl) noexcept {
        for (int k = 0; k < ds_.kt; ++k) {
            if (h[k] == 0.) continue;
            if (screen_) fast_move(k, h[k]);
            l[k] += h[k];
        }
        wl += w;
    }

    inline std::int64_t rand_int(std::int64_t low, std::int64_t high) noexcept {
        return low + std::int64_t(forest_draw(seed_)) % (high - low);
    }

    // Both splitters use the same feature permutation and constant bookkeeping.
    int split_node(Sample* src, const std::int32_t* rows, int m, double wt, int n_known, int begin, Best& best) {
        set_margin(wt);
        if (ds_.sparse) {
            if (faithful_) ws_.sorted_rows.clear();
            else prepare_sparse_node(src, m, n_known);
        }
        std::int32_t* features = ws_.features.data();
        std::int32_t* constants = ws_.constant_features.data();
        int f_i = ds_.d;
        int n_visited = 0, n_found = 0, n_drawn = 0;
        int n_total = n_known;
        int last_feature = -1;
        while (f_i > n_total && (n_visited < p_.max_features || n_visited <= n_found + n_drawn)) {
            ++n_visited;
            int f_j = int(rand_int(n_drawn, f_i - n_found));
            if (f_j < n_known) {
                std::swap(features[n_drawn], features[f_j]);
                ++n_drawn;
                continue;
            }
            f_j += n_found;
            const int f = features[f_j];
            last_feature = f;
            const bool varies = rows ? evaluate_grouped(f, rows, m, best)
                : ds_.random_splitter ? evaluate_random(f, src, m, wt, begin, best)
                                      : evaluate(f, src, m, wt, begin, best);
            if (!varies) {
                std::swap(features[f_j], features[n_total]);
                ++n_found;
                ++n_total;
                continue;
            }
            --f_i;
            std::swap(features[f_i], features[f_j]);
        }
        best.partitioned = ds_.random_splitter && faithful_ && last_feature == best.feature;
        std::memcpy(features, constants, sizeof(std::int32_t) * std::size_t(n_known));
        std::memcpy(constants + n_known, features + n_known, sizeof(std::int32_t) * std::size_t(n_found));
        return n_total;
    }

    inline void add_sample(const Sample& s, double* __restrict l, double& wl) const noexcept {
        if (ds_.outputs == 1) {
            l[s.y] += s.w;
        } else {
            const std::int32_t* yl = ds_.lab.data() + std::size_t(s.row) * std::size_t(ds_.outputs);
            for (int o = 0; o < ds_.outputs; ++o) l[yl[o]] += s.w;
        }
        wl += s.w;
    }

    double random_threshold(double lo, double hi) noexcept {
        return forest_random_threshold(lo, hi, forest_draw(seed_));
    }

    // The splitter already counted the left child. Scatter in source order
    // without gathering feature values a second time to recount it.
    template<class GoesLeft, class Scatter>
    static void partition_stable(int m, int nl, GoesLeft goes_left, Scatter scatter) {
        int left = 0, right = nl;
        for (int i = 0; i < m; ++i) {
            const bool take = goes_left(i);
            const int at = take ? left : right;
            if (at >= m) throw std::runtime_error("random forest split partition mismatch");
            scatter(i, at);
            left += take;
            right += !take;
        }
        if (left != nl) throw std::runtime_error("random forest split partition mismatch");
    }

    template<class T>
    void partition_grouped(const std::int32_t* __restrict rows, std::int32_t* __restrict dst,
                           int m, int nl, const T* __restrict values) const {
        const T cut = T(best_cut_);
        partition_stable(m, nl, [=](int i) { return values[i] <= cut; },
                         [=](int i, int at) { dst[at] = rows[i]; });
    }

    // Stable partitioning leaves all rows of a class adjacent, so we can
    // count hits with a vector reduction instead of a histogram scatter.
    template<class T, class Vector>
    bool grouped_candidate(int f, const std::int32_t* __restrict rows, int m, Best& best,
                           const T* __restrict col, Vector& scratch, Vector& saved) {
        T* __restrict values = scratch.data();
        T lo = std::numeric_limits<T>::max(), hi = std::numeric_limits<T>::lowest();
        int i = 0;
        if constexpr (std::is_same_v<T, std::uint8_t>) {
            int low = 255, high = 0;
            gather_random_bytes(m, [&](int j) { return col[rows[j]]; }, values, low, high);
            lo = T(low);
            hi = T(high);
            i = m;
        }
#if defined(__aarch64__)
        if constexpr (std::is_same_v<T, float>) {
            auto mn = vdupq_n_f32(lo), mx = vdupq_n_f32(hi);
            for (; i <= m - 4; i += 4) {
                const float32x4_t v = {col[rows[i]], col[rows[i + 1]], col[rows[i + 2]], col[rows[i + 3]]};
                vst1q_f32(values + i, v);
                mn = vminq_f32(mn, v);
                mx = vmaxq_f32(mx, v);
            }
            lo = vminvq_f32(mn);
            hi = vmaxvq_f32(mx);
        }
#endif
        for (; i < m; ++i) {
            const T v = col[rows[i]];
            values[i] = v;
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
        if (hi <= lo + ds_.tolerance()) return false;
        const double threshold = random_threshold(lo, hi);
        T cut = T(threshold);
        if constexpr (std::is_same_v<T, float>) {
            // Largest float <= the original double threshold. Nearest rounding
            // could include the first value on the right of a narrow split.
            if (double(cut) > threshold) cut = std::nextafter(cut, -std::numeric_limits<float>::infinity());
        }
        int nl = 0;
        for (int k = 0; k < ds_.kt; ++k) {
            const int n = int(ws_.t[k]);
            int hits = 0;
            if constexpr (std::is_same_v<T, float>) {
                for (int j = 0; j < n; ++j) hits += values[j] <= cut;
            } else {
                hits = count_bytes_le(values, n, cut);
            }
            ws_.l[k] = hits;
            nl += hits;
            values += n;
        }
        if (nl < p_.min_leaf || m - nl < p_.min_leaf ||
            nl < p_.min_weight_leaf || m - nl < p_.min_weight_leaf) return true;
        const double score = crit_.proxy(ws_.l.data(), ws_.t.data(), nl, m - nl);
        if (score > best.proxy) {
            best = {score, f, threshold, nl > m - nl, nl};
            best_cut_ = cut;
            saved.swap(scratch);
            ws_.child.swap(ws_.l);
        }
        return true;
    }

    bool evaluate_grouped(int f, const std::int32_t* rows, int m, Best& best) {
        if (ds_.bins.qcol) {
            if (ds_.bins.kind[f] == 0) return false;
            return grouped_candidate(f, rows, m, best, ds_.bins.col_q(f), ws_.byte_vals, ws_.best_bytes);
        }
        if (ds_.constant[f]) return false;
        return grouped_candidate(f, rows, m, best, ds_.col(f), ws_.vals, ws_.best_vals);
    }

    // Byte-valued features retain the original levels. Subtract the right
    // child's counts to skip zero-valued pixels.
    bool evaluate_random_bins(int f, const Sample* s, int m, double wt, Best& best) {
        if (ds_.bins.kind[f] == 0) return false;
        const auto* col = ds_.bins.col_q(f);
        auto* values = ws_.byte_vals.data();
        int lo = 255, hi = 0;
        gather_random_bytes(m, [&](int i) { return col[s[i].row]; }, values, lo, hi);
        if (lo == hi) return false;
        const double threshold = random_threshold(lo, hi);
        const auto cut = std::uint8_t(threshold);
        std::copy(ws_.t.begin(), ws_.t.end(), ws_.l.begin());
        double* l = ws_.l.data();
        int nl = m;
        double wl = wt;
        for_each_byte_above(values, m, cut, [&](int i) {
            --nl;
            l[s[i].y] -= s[i].w;
            wl -= s[i].w;
        });
        if (nl < p_.min_leaf || m - nl < p_.min_leaf) return true;
        score_random(f, threshold, m, nl, 0, false, wl, wt, best);
        return true;
    }

    void score_random(int f, double threshold, int m, int nl, int nm, bool ml,
                      double wl, double wt, Best& best) {
        if (wl < p_.min_weight_leaf || wt - wl < p_.min_weight_leaf) return;
        const double score = candidate_proxy(wl, wt - wl);
        if (score > best.proxy) best = {score, f, threshold, nm ? ml : nl > m - nl, nl, nm};
    }

    // ExtraTrees draws one threshold per nonconstant feature, interleaving
    // those draws with the feature draws. A rejected split still consumes
    // its draws and, when weights can round, changes the sample order.
    bool evaluate_random(int f, Sample* s, int m, double wt, int begin, Best& best) {
        if (ds_.bins.qcol) return evaluate_random_bins(f, s, m, wt, best);
        float lo = std::numeric_limits<float>::infinity(), hi = -lo;
        int nm = 0, neg = 0, pos = 0;
        bool gathered = false;  // ws_.vals holds the node's values in sample order
        if (ds_.sparse) {
            std::tie(neg, pos) = extract_sparse_ordered(f, s, m, begin);
            if (neg < pos) lo = hi = 0.f;  // implicit zeros
            for (int i = 0; i < neg; ++i) {
                lo = std::min(lo, ws_.items[i].v);
                hi = std::max(hi, ws_.items[i].v);
            }
            for (int i = pos; i < m; ++i) {
                lo = std::min(lo, ws_.items[i].v);
                hi = std::max(hi, ws_.items[i].v);
            }
        } else {
            if (ds_.constant[f]) return false;
            const float* col = ds_.col(f);
            if (p_.legacy_splitter && ds_.has_nan[f]) {
                // In 1.7/1.8 columns containing NaNs use a separate scan:
                // move missing rows to the end and update at most one bound
                // per sample. The order matters even in a child with no NaNs.
                int i = 0, end = m - 1;
                while (i <= end) {
                    if (std::isnan(col[s[end].row])) { --end; continue; }
                    if (std::isnan(col[s[i].row])) std::swap(s[i], s[end--]);
                    const float v = col[s[i++].row];
                    if (v < lo) lo = v;
                    else if (v > hi) hi = v;
                }
                nm = m - i;
            } else {
                float* __restrict values = ws_.vals.data();
                gathered = true;
                for (int i = 0; i < m; ++i) {
                    const float v = col[s[i].row];
                    values[i] = v;
                    nm += std::isnan(v);
                    lo = std::min(lo, v);
                    hi = std::max(hi, v);
                }
            }
        }
        if (nm == m || ((nm == 0 || ds_.legacy_zero_tolerance) && hi <= lo + ds_.tolerance()))
            return false;

        const double threshold = random_threshold(lo, hi);
        const bool ml = nm != 0 && rand_int(0, 2) != 0;
        const bool legacy_missing = p_.legacy_splitter && nm != 0;
        std::fill(ws_.l.begin(), ws_.l.end(), 0.);
        double* l = ws_.l.data();
        double wl = 0.;
        int nl = 0;
        if (!faithful_) {
            // With exact integer sums, score the candidate directly from the
            // gathered values. Only the winner needs to partition samples.
            const float* values = ws_.vals.data();
            for (int i = 0; i < m; ++i) {
                const float v = values[i];
                if (double(v) <= threshold || (ml && std::isnan(v))) {
                    ++nl;
                    add_sample(s[i], l, wl);
                }
            }
        } else if (ds_.sparse) {
            nl = partition_sparse_range(s, m, begin, neg, pos, threshold);
        } else if (gathered) {
            nl = partition_gathered(s, ws_.vals.data(), m, threshold, ml);
        } else {
            Best candidate;
            candidate.feature = f;
            candidate.threshold = threshold;
            candidate.missing_left = ml;
            nl = partition_inplace(s, legacy_missing ? m - nm : m, candidate);
            if (legacy_missing && ml) nl += nm;
        }
        if (nl < p_.min_leaf || m - nl < p_.min_leaf) return true;
        if (legacy_missing) {
            wl = legacy_left_weight(s, m - nm, m, nl - (ml ? nm : 0), ml, wt, l);
        } else if (faithful_) {
            int prev = 0;
            update_faithful(s, m, prev, nl, l, wl, wt);
        }
        score_random(f, threshold, m, nl, nm, ml, wl, wt, best);
        return true;
    }

    // Proxy of the candidate whose left child currently holds ws_.l.
    inline double candidate_proxy(double wl, double wr) const noexcept {
        return reg_ ? crit_.mse_proxy(ws_.l.data(), ws_.t.data(), wl, wr)
                    : crit_.proxy(ws_.l.data(), ws_.t.data(), wl, wr);
    }

    inline void consider(int f, double v0, double v1, bool inf_threshold, bool pass_left, int nl, int nm,
                         int m, double wl, double wt, Best& best) {
        const double wr = wt - wl;
        const double sc = candidate_proxy(wl, wr);
        if (sc > best.proxy) {
            best.proxy = sc;
            best.feature = f;
            best.threshold = inf_threshold ? std::numeric_limits<double>::infinity() : (v0 / 2. + v1 / 2.);
            best.missing_left = (nm == 0) ? (nl > m - nl) : pass_left;
            best.n_left = nl;
            best.n_missing = nm;
        }
    }

    // Scan an ascending sequence of runs. `add(i)` moves entry i to the left
    // child and returns the number of samples it holds.
    template <class ValueAt, class Add>
    void scan(int f, int len, ValueAt value_at, Add add, int m, int nm, double wt, bool pass_left,
              int nl, double wl, bool missing_only_split, Best& best) {
        const int min_leaf = p_.min_leaf;
        const double mwl = p_.min_weight_leaf;
        for (int i = 0; i + 1 < len; ++i) {
            nl += add(i, wl);
            const float v0 = value_at(i), v1 = value_at(i + 1);
            if (v1 <= v0 + ds_.tolerance()) continue;
            if (nl < min_leaf) continue;
            if (m - nl < min_leaf) return;
            if (wl < mwl) continue;
            if (wt - wl < mwl) return;
            if (screen_ && fast_proxy(wl, wt) + margin_ < best.proxy) continue;
            consider(f, double(v0), double(v1), false, pass_left, nl, nm, m, wl, wt, best);
        }
        if (missing_only_split && len > 0) {
            nl += add(len - 1, wl);
            if (nl >= min_leaf && m - nl >= min_leaf && wl >= mwl && wt - wl >= mwl &&
                !(screen_ && fast_proxy(wl, wt) + margin_ < best.proxy))
                consider(f, 0., 0., true, false, nl, nm, m, wl, wt, best);
        }
    }

    // The split with every non-missing sample left and every missing one right,
    // evaluated after both passes (scikit-learn < 1.9). ws_.m holds the missing block.
    void missing_only_last(int f, int m, int nm, double wm, double wt, Best& best) {
        const int nl = m - nm;
        if (nl < p_.min_leaf || nm < p_.min_leaf) return;
        double* __restrict l = ws_.l.data();
        for (int k = 0; k < ds_.kt; ++k) l[k] = ws_.t[std::size_t(k)] - ws_.m[std::size_t(k)];
        const double wl = wt - wm;
        if (wl < p_.min_weight_leaf || wt - wl < p_.min_weight_leaf) return;
        fast_init();
        if (screen_ && fast_proxy(wl, wt) + margin_ < best.proxy) return;
        consider(f, 0., 0., true, false, nl, nm, m, wl, wt, best);
    }

    // Evaluate feature f on the node. Returns false if sklearn would consider it constant.
    bool evaluate(int f, Sample* src, int m, double wt, int begin, Best& best) {
        // scikit-learn sorts every drawn feature that is not yet known to be
        // constant, and a nearly constant one (within FEATURE_THRESHOLD) can
        // still be reordered, so the faithful mode does not skip them.
        if (faithful_ && ds_.sparse) return evaluate_sparse_ordered(f, src, m, wt, begin, best);
        if (faithful_) return evaluate_faithful(f, src, m, wt, best);
        if (ds_.constant[std::size_t(f)]) return false;
        if (ds_.sparse) return evaluate_sparse(f, src, m, wt, begin, best);
        const int u = ds_.n_codes[std::size_t(f)];
        if (u > 0 && std::size_t(u) * std::size_t(ds_.kt + 2) <= 4u * std::size_t(m))
            return evaluate_hist(f, src, m, wt, best);
        return evaluate_sorted(f, src, m, wt, best);
    }

    bool evaluate_sorted(int f, const Sample* src, int m, double wt, Best& best) {
        const float* __restrict col = ds_.col(f);
        const bool nan = ds_.has_nan[std::size_t(f)] != 0;
        if (int(ws_.items.size()) < m) {
            ws_.items.resize(std::size_t(m));
            ws_.tmp.resize(std::size_t(m));
        }
        VItem* items = ws_.items.data();
        ws_.miss.clear();
        int nn = 0;
        float lo = std::numeric_limits<float>::infinity(), hi = -lo;
        for (int i = 0; i < m; ++i) {
            const float v = col[src[i].row];
            if (nan && v != v) {
                ws_.miss.push_back(i);
                continue;
            }
            lo = std::min(lo, v);
            hi = std::max(hi, v);
            items[nn++] = {v, i};
        }
        const int nm = m - nn;
        if (nn == 0 || (hi <= lo + ds_.tolerance() && nm == 0)) return false;
        sort_vitems(items, ws_.tmp.data(), nn);

        double* __restrict l = ws_.l.data();
        auto value_at = [items](int i) noexcept { return items[i].v; };
        auto add = [this, items, src, l](int i, double& wl) noexcept {
            add_left(src[items[i].pos], l, wl);
            return 1;
        };
        std::fill(ws_.l.begin(), ws_.l.end(), 0.);
        fast_init();
        scan(f, nn, value_at, add, m, nm, wt, false, 0, 0., nm > 0 && !p_.legacy_splitter, best);
        if (nm > 0) {
            std::fill(ws_.m.begin(), ws_.m.end(), 0.);
            double wm = 0.;
            for (int idx : ws_.miss) add_sample(src[idx], ws_.m.data(), wm);
            std::copy(ws_.m.begin(), ws_.m.end(), ws_.l.begin());
            fast_init();
            scan(f, nn, value_at, add, m, nm, wt, true, nm, wm, false, best);
            if (p_.legacy_splitter) missing_only_last(f, m, nm, wm, wt, best);
        }
        return true;
    }

    bool evaluate_hist(int f, const Sample* src, int m, double wt, Best& best) {
        const int u = ds_.n_codes[std::size_t(f)];
        const int kt = ds_.kt;
        const int outs = ds_.outputs;
        const std::uint8_t* __restrict code = ds_.codes.data() + ds_.code_off[std::size_t(f)];
        const float* __restrict vals = ds_.code_vals.data() + std::size_t(f) * 256u;
        const bool nan = ds_.has_nan[std::size_t(f)] != 0;
        ws_.hist.assign(std::size_t(u) * std::size_t(kt), 0.);
        ws_.hist_w.assign(std::size_t(u), 0.);
        ws_.hist_n.assign(std::size_t(u), 0);
        std::fill(ws_.m.begin(), ws_.m.end(), 0.);
        double* __restrict hist = ws_.hist.data();
        double* __restrict hw = ws_.hist_w.data();
        std::int32_t* __restrict hn = ws_.hist_n.data();
        double* __restrict mis = ws_.m.data();
        const std::int32_t* __restrict lab = ds_.lab.data();
        double wm = 0.;
        int nm = 0;
        for (int i = 0; i < m; ++i) {
            const std::int32_t row = src[i].row;
            const std::uint8_t c = code[row];
            const double w = src[i].w;
            const std::int32_t* yl = lab + std::size_t(row) * std::size_t(outs);
            if (nan && c == kNanCode) {
                for (int o = 0; o < outs; ++o) mis[yl[o]] += w;
                wm += w;
                ++nm;
                continue;
            }
            double* h = hist + std::size_t(c) * std::size_t(kt);
            for (int o = 0; o < outs; ++o) h[yl[o]] += w;
            hw[c] += w;
            ++hn[c];
        }
        // Present codes in ascending value order.
        std::int32_t present[256];
        int np = 0;
        for (int c = 0; c < u; ++c)
            if (hn[c] > 0) present[np++] = c;
        const int nn = m - nm;
        if (nn == 0) return false;
        if (vals[present[np - 1]] <= vals[present[0]] + ds_.tolerance() && nm == 0) return false;

        double* __restrict l = ws_.l.data();
        auto value_at = [vals, &present](int i) noexcept { return vals[present[i]]; };
        auto add = [this, hist, hw, hn, kt, l, &present](int i, double& wl) noexcept {
            const int c = present[i];
            add_left_block(hist + std::size_t(c) * std::size_t(kt), hw[c], l, wl);
            return int(hn[c]);
        };
        std::fill(ws_.l.begin(), ws_.l.end(), 0.);
        fast_init();
        scan(f, np, value_at, add, m, nm, wt, false, 0, 0., nm > 0 && !p_.legacy_splitter, best);
        if (nm > 0) {
            std::copy(ws_.m.begin(), ws_.m.end(), ws_.l.begin());
            fast_init();
            scan(f, np, value_at, add, m, nm, wt, true, nm, wm, false, best);
            if (p_.legacy_splitter) missing_only_last(f, m, nm, wm, wt, best);
        }
        return true;
    }

    // Choose how the node's sparse nonzeros are gathered. A column scan costs
    // about one column's stored entries per evaluated feature. Row lists cost
    // the node rows' stored entries once; afterwards a feature without any
    // nonzero in the node is recognized as constant at O(1), which is what
    // small deep nodes mostly draw. Every path yields the same entries in the
    // same order, so the choice affects only speed.
    void prepare_sparse_node(const Sample* src, int m, int n_known) {
        lists_ = false;
        const int d = ds_.d;
        const int unknown = d - n_known;
        if (unknown <= 0) return;
        const double stored = double(ds_.vs_ptr[std::size_t(d)]);
        const double rows_entries = double(m) * stored / double(ds_.n);
        const double col = std::min(ds_.avg_col_nnz, 2. * double(m) * std::log2(ds_.avg_col_nnz + 1.));
        // Share of features with a nonzero among the node's rows, if spread evenly.
        const double active = std::max(1. - std::exp(-rows_entries / double(d)), 1. / double(unknown));
        const double evaluations = std::min(double(unknown), double(p_.max_features) / active);
        // Building the lists costs about twice as much per entry as a column scan
        // (measured: factors from 1 to 3 timed the same within noise).
        if (2. * rows_entries > evaluations * col) return;

        if (++ws_.epoch == 0) {
            std::fill(ws_.stamp.begin(), ws_.stamp.end(), 0u);
            ws_.epoch = 1;
        }
        const std::uint32_t ep = ws_.epoch;
        const std::int64_t* __restrict cp = ds_.csr_ptr.data();
        std::int64_t total = 0;
        for (int i = 0; i < m; ++i) total += cp[src[i].row + 1] - cp[src[i].row];
        if (std::int64_t(ws_.list_next.size()) < total) {
            ws_.list_next.resize(std::size_t(total));
            ws_.list_item.resize(std::size_t(total));
        }
        std::uint32_t* __restrict stamp = ws_.stamp.data();
        std::int32_t* __restrict head = ws_.list_head.data();
        std::int32_t* __restrict next = ws_.list_next.data();
        VItem* __restrict item = ws_.list_item.data();
        const SpEntry* __restrict csr = ds_.csr.data();
        std::int32_t e = 0;
        // Prepending in descending position leaves every list ascending.
        for (int i = m - 1; i >= 0; --i) {
            const std::int32_t r = src[i].row;
            for (std::int64_t k = cp[r]; k < cp[r + 1]; ++k) {
                const SpEntry x = csr[k];
                const std::int32_t f = x.at;
                next[e] = (stamp[f] == ep) ? head[f] : -1;
                stamp[f] = ep;
                head[f] = e;
                item[e] = {x.v, i};
                ++e;
            }
        }
        lists_ = true;
    }

    // Collect (value, position) for the nonzero entries of sparse feature f in
    // the node. Sets nz_sorted_ when both lists come out sorted by value.
    void sparse_nonzeros(int f, const Sample* src, int m, int begin) {
        ws_.neg.clear();
        ws_.pos.clear();
        nz_sorted_ = false;
        if (lists_) {
            if (ws_.stamp[std::size_t(f)] != ws_.epoch) return;
            const std::int32_t* __restrict next = ws_.list_next.data();
            const VItem* __restrict item = ws_.list_item.data();
            for (std::int32_t e = ws_.list_head[std::size_t(f)]; e >= 0; e = next[e]) {
                const VItem it = item[e];
                if (it.v > 0.f) ws_.pos.push_back(it);
                else ws_.neg.push_back(it);
            }
            return;
        }
        const std::int64_t a = ds_.sp_ptr[f], b = ds_.sp_ptr[f + 1];
        const std::int64_t nnz = b - a;
        if (nnz == 0) return;
        const double search = double(m) * std::log2(double(nnz) + 1.);
        if (double(nnz) <= 2. * search) {
            // The value-sorted copy yields each sign's entries already sorted.
            const std::int32_t* __restrict slot = ws_.slot.data();
            const SpEntry* __restrict vs = ds_.vs.data();
            const std::int64_t va = ds_.vs_ptr[std::size_t(f)], vp = ds_.vs_pos[std::size_t(f)],
                               vb = ds_.vs_ptr[std::size_t(f) + 1u];
            ws_.neg.resize(std::size_t(std::min<std::int64_t>(vp - va, m)));
            ws_.pos.resize(std::size_t(std::min<std::int64_t>(vb - vp, m)));
            VItem* __restrict neg = ws_.neg.data();
            VItem* __restrict pos = ws_.pos.data();
            std::size_t nn = 0, np = 0;
            for (std::int64_t k = va; k < vp; ++k) {
                const std::int32_t s = slot[vs[k].at] - begin;
                if (unsigned(s) < unsigned(m)) neg[nn++] = {vs[k].v, s};
            }
            for (std::int64_t k = vp; k < vb; ++k) {
                const std::int32_t s = slot[vs[k].at] - begin;
                if (unsigned(s) < unsigned(m)) pos[np++] = {vs[k].v, s};
            }
            ws_.neg.resize(nn);
            ws_.pos.resize(np);
            nz_sorted_ = true;
        } else {
            const std::int32_t* first = ds_.sp_idx + a;
            const std::int32_t* last = ds_.sp_idx + b;
            for (int i = 0; i < m; ++i) {
                const std::int32_t* it = std::lower_bound(first, last, src[i].row);
                if (it == last || *it != src[i].row) continue;
                const float v = ds_.sp_data[it - ds_.sp_idx];
                if (v > 0.f) ws_.pos.push_back({v, i});
                else if (v < 0.f) ws_.neg.push_back({v, i});
            }
        }
    }

    bool evaluate_sparse(int f, const Sample* src, int m, double wt, int begin, Best& best) {
        sparse_nonzeros(f, src, m, begin);
        const int nneg = int(ws_.neg.size()), npos = int(ws_.pos.size());
        const int nz = m - nneg - npos;
        if (nneg + npos == 0) return false;
        if (!nz_sorted_) {
            if (int(ws_.tmp.size()) < std::max(nneg, npos)) ws_.tmp.resize(std::size_t(std::max(nneg, npos)));
            if (nneg) sort_vitems(ws_.neg.data(), ws_.tmp.data(), nneg);
            if (npos) sort_vitems(ws_.pos.data(), ws_.tmp.data(), npos);
        }
        // Node extremes over the nonzeros plus the implicit zeros, if any.
        const float lo = nneg ? ws_.neg[0].v : (nz > 0 ? 0.f : ws_.pos[0].v);
        const float hi = npos ? ws_.pos[std::size_t(npos - 1)].v : (nz > 0 ? 0.f : ws_.neg[std::size_t(nneg - 1)].v);
        if (hi <= lo + ds_.tolerance()) return false;

        // Zero block sums: node totals minus the nonzero samples.
        double* __restrict zs = ws_.z.data();
        std::copy(ws_.t.begin(), ws_.t.end(), ws_.z.begin());
        double zw = wt;
        if (nz > 0) {
            double nzw = 0.;
            std::fill(ws_.m.begin(), ws_.m.end(), 0.);
            for (const VItem& it : ws_.neg) add_sample(src[it.pos], ws_.m.data(), nzw);
            for (const VItem& it : ws_.pos) add_sample(src[it.pos], ws_.m.data(), nzw);
            for (int k = 0; k < ds_.kt; ++k) zs[k] = ws_.t[std::size_t(k)] - ws_.m[std::size_t(k)];
            zw = wt - nzw;
        }
        const int len = nneg + (nz > 0 ? 1 : 0) + npos;
        if (int(ws_.items.size()) < len) ws_.items.resize(std::size_t(len));
        VItem* items = ws_.items.data();
        std::copy(ws_.neg.begin(), ws_.neg.end(), items);
        int at = nneg;
        if (nz > 0) items[at++] = {0.f, -1};
        std::copy(ws_.pos.begin(), ws_.pos.end(), items + at);

        double* __restrict l = ws_.l.data();
        auto value_at = [items](int i) noexcept { return items[i].v; };
        auto add = [this, items, src, l, zs, zw, nz](int i, double& wl) noexcept {
            const int p = items[i].pos;
            if (p < 0) {
                add_left_block(zs, zw, l, wl);
                return nz;
            }
            add_left(src[p], l, wl);
            return 1;
        };
        std::fill(ws_.l.begin(), ws_.l.end(), 0.);
        fast_init();
        scan(f, len, value_at, add, m, 0, wt, false, 0, 0., false, best);
        return true;
    }

    // ---------------------------------------------------------------------
    // Faithful-order mode: scikit-learn's dense and sparse partitioners and
    // ClassificationCriterion, operation for operation, on its samples array
    // (the node's slice of bank 0, permuted in place like sklearn's).
    // ---------------------------------------------------------------------

    inline void sub_sample(const Sample& s, double* __restrict l, double& wl) const noexcept {
        if (ds_.outputs == 1) {
            l[s.y] -= s.w;
        } else {
            const std::int32_t* yl = ds_.lab.data() + std::size_t(s.row) * std::size_t(ds_.outputs);
            for (int o = 0; o < ds_.outputs; ++o) l[yl[o]] -= s.w;
        }
        wl -= s.w;
    }

    // RegressionCriterion.init: the node's sums of w * y per output, in sample
    // order, and its weight. Each product is rounded before it joins the sum;
    // the sum of w * y * y (kept in sq_total_) takes it fused.
    double node_totals(const Sample* s, int m, double* __restrict t) noexcept {
        const int outs = ds_.outputs;
        const double* __restrict y = ds_.target;
        std::fill_n(t, outs, 0.);
        double sq = 0., wt = 0.;
        for (int i = 0; i < m; ++i) {
            const double w = s[i].w;
            const double* __restrict yr = y + std::size_t(s[i].row) * std::size_t(outs);
            for (int o = 0; o < outs; ++o) {
                const double wy = w * yr[o];
                t[o] += wy;
                sq = std::fma(wy, yr[o], sq);
            }
            wt += w;
        }
        sq_total_ = sq;
        return wt;
    }

    // MSE.children_impurity: add w * y * y of samples [a, b), in order, to `sq`.
    double sum_squares(const Sample* s, int a, int b, double sq) const noexcept {
        const int outs = ds_.outputs;
        const double* __restrict y = ds_.target;
        for (int i = a; i < b; ++i) {
            const double w = s[i].w;
            const double* __restrict yr = y + std::size_t(s[i].row) * std::size_t(outs);
            for (int o = 0; o < outs; ++o) sq = std::fma(w * yr[o], yr[o], sq);
        }
        return sq;
    }

    // RegressionCriterion.update moves one sample with a fused w * y.
    inline void add_target(const Sample& s, double* __restrict l, double& wl) const noexcept {
        const double* __restrict yr = ds_.target + std::size_t(s.row) * std::size_t(ds_.outputs);
        for (int o = 0; o < ds_.outputs; ++o) l[o] = std::fma(s.w, yr[o], l[o]);
        wl += s.w;
    }

    inline void sub_target(const Sample& s, double* __restrict l, double& wl) const noexcept {
        const double* __restrict yr = ds_.target + std::size_t(s.row) * std::size_t(ds_.outputs);
        for (int o = 0; o < ds_.outputs; ++o) l[o] = std::fma(-s.w, yr[o], l[o]);
        wl -= s.w;
    }

    // Criterion.update(new_pos): move samples [pos, new_pos) to the left child,
    // adding from pos forward when that is the shorter walk, or else
    // restarting from the node totals (reverse_reset) and subtracting
    // [new_pos, end) from the end backward. Classification and regression
    // share the rule.
    inline void update_faithful(const Sample* s, int m, int& pos, int new_pos, double* __restrict l,
                                double& wl, double wt, const double* missing_weight = nullptr) const noexcept {
        if (new_pos - pos <= m - new_pos) {
            if (reg_) {
                for (int p = pos; p < new_pos; ++p) add_target(s[p], l, wl);
            } else {
                for (int p = pos; p < new_pos; ++p) add_sample(s[p], l, wl);
            }
        } else {
            if (missing_weight) {
                for (int k = 0; k < ds_.kt; ++k) l[k] = ws_.t[k] - ws_.m[k];
                wl = wt - *missing_weight;
            } else {
                std::copy(ws_.t.begin(), ws_.t.end(), l);
                wl = wt;
            }
            if (reg_) {
                for (int p = m - 1; p >= new_pos; --p) sub_target(s[p], l, wl);
            } else {
                for (int p = m - 1; p >= new_pos; --p) sub_sample(s[p], l, wl);
            }
        }
        pos = new_pos;
    }

    // Leave items[0, n) in the order sklearn's simultaneous_sort would. Distinct
    // values have exactly one ascending order, which any sort finds, so a radix
    // sort serves unless two values compare equal (-0.0 == 0.0 included). Only
    // the introsort's history orders tied values, so it then runs on the
    // original input, copying from the radix result every subarray it reaches
    // that holds no tie.
    void sort_like_sklearn(int f, VItem* items, int n) {
        const int codes = ds_.n_codes[std::size_t(f)];
        if (n <= 64 || (codes > 0 && n > codes)) {  // small, or ties certain
            sksort::simultaneous_sort(items, n, p_.legacy_splitter);
            return;
        }
        // A previous integer-weight tree may have grown items and tmp without
        // using this scratch buffer. Workspaces are reused between trees.
        if (int(ws_.orig.size()) < n) ws_.orig.resize(std::size_t(n));
        VItem* sorted = ws_.orig.data();
        std::memcpy(sorted, items, std::size_t(n) * sizeof(VItem));
        sort_vitems(sorted, ws_.tmp.data(), n);
        if (int(ws_.ties.size()) < n) ws_.ties.resize(std::size_t(n));
        std::int32_t* ties = ws_.ties.data();
        ties[0] = 0;
        for (int i = 1; i < n; ++i) ties[i] = ties[i - 1] + (sorted[i].v == sorted[i - 1].v ? 1 : 0);
        if (ties[n - 1] == 0) {
            std::memcpy(items, sorted, std::size_t(n) * sizeof(VItem));
            return;
        }
        if (p_.legacy_splitter) {
            sksort::simultaneous_sort(items, n, true);
        } else {
            sksort::simultaneous_sort_ties(items, n, sksort::TieIndex{sorted, ties});
        }
    }

    // SparsePartitioner visits nonzeros in row order, swapping negatives
    // toward the front and positives toward the back. Even an implicit zero's
    // position affects fractional sums. Keep slot[] current across features.
    void swap_sparse(Sample* s, int begin, int i, int j) {
        std::swap(s[i], s[j]);
        ws_.slot[s[i].row] = begin + i;
        ws_.slot[s[j].row] = begin + j;
    }

    std::pair<int, int> extract_sparse_ordered(int f, Sample* s, int m, int begin) {
        int neg = 0, pos = m;
        if (int(ws_.items.size()) < m) ws_.items.resize(std::size_t(m));
        auto extract = [&](std::int64_t k) {
            const int i = ws_.slot[ds_.sp_idx[k]] - begin;
            const float v = ds_.sp_data[k];
            if (unsigned(i) >= unsigned(m) || v == 0.f) return;
            const int dest = v < 0.f ? neg++ : --pos;
            swap_sparse(s, begin, i, dest);
            ws_.items[dest] = {v, dest};
        };
        const auto a = ds_.sp_ptr[f], b = ds_.sp_ptr[f + 1];
        if (double(b - a) <= 2. * m * std::log2(double(b - a) + 1.)) {
            for (auto k = a; k < b; ++k) extract(k);
        } else {
            // Small nodes can search only their rows in a long CSC column.
            auto& rows = ws_.sorted_rows;
            if (rows.empty()) {
                for (int i = 0; i < m; ++i) rows.push_back(s[i].row);
                std::sort(rows.begin(), rows.end());
            }
            auto it = ds_.sp_idx + a;
            const auto end = ds_.sp_idx + b;
            for (auto row : rows) {
                it = std::lower_bound(it, end, row);
                if (it == end) break;
                if (*it == row) extract(it - ds_.sp_idx);
            }
        }
        return {neg, pos};
    }

    bool evaluate_sparse_ordered(int f, Sample* s, int m, double wt, int begin, Best& best) {
        const auto [neg, pos] = extract_sparse_ordered(f, s, m, begin);
        if (!neg && pos == m) return false;
        VItem* items = ws_.items.data();
        Sample* scratch = ws_.bank[1].data();
        auto sort_range = [&](int a, int b) {
            if (b - a < 2) return;
            sksort::simultaneous_sort(items + a, b - a, p_.legacy_splitter);
            for (int i = a; i < b; ++i) scratch[i] = s[items[i].pos];
            for (int i = a; i < b; ++i) {
                s[i] = scratch[i];
                ws_.slot[s[i].row] = begin + i;
            }
        };
        sort_range(0, neg);
        sort_range(pos, m);
        // Only the two ends of the zero block can border a candidate split.
        if (neg < pos) items[neg].v = items[pos - 1].v = 0.f;
        if (items[m - 1].v <= items[0].v + ds_.tolerance()) return false;
        std::fill(ws_.l.begin(), ws_.l.end(), 0.);
        double wl = 0.;
        int prev = 0;
        for (int i = 1; i < m; ++i) {
            if (i > neg && i < pos) i = pos;
            if (i == m) break;
            if (items[i].v <= items[i - 1].v + ds_.tolerance()) continue;
            if (i < p_.min_leaf || m - i < p_.min_leaf) continue;
            update_faithful(s, m, prev, i, ws_.l.data(), wl, wt);
            if (wl < p_.min_weight_leaf || wt - wl < p_.min_weight_leaf) continue;
            consider(f, items[i - 1].v, items[i].v, false, false, i, 0, m, wl, wt, best);
        }
        return true;
    }

    int partition_sparse_range(Sample* s, int m, int begin, int neg, int pos, double threshold) {
        int i = threshold < 0. ? 0 : pos;
        int end = threshold < 0. ? neg : (threshold > 0. ? m : pos);
        while (i < end) {
            if (double(ws_.items[i].v) <= threshold) ++i;
            else {
                std::swap(ws_.items[i], ws_.items[--end]);
                swap_sparse(s, begin, i, end);
            }
        }
        return i;
    }

    void partition_sparse_ordered(Sample* s, int m, int begin, const Best& best) {
        const auto [neg, pos] = extract_sparse_ordered(best.feature, s, m, begin);
        if (partition_sparse_range(s, m, begin, neg, pos, best.threshold) != best.n_left)
            throw std::runtime_error("forest sparse split partition mismatch");
    }

    // Before 1.9 both searches left the missing block at the end. Its
    // weights were accumulated separately and assigned to the appropriate
    // side at each forward or reverse reset of the criterion.
    double sum_missing(const Sample* s, int nn, int m) {
        double wm = 0.;
        std::fill(ws_.m.begin(), ws_.m.end(), 0.);
        if (reg_) {
            // RegressionCriterion.init_missing rounds each product first.
            const int outs = ds_.outputs;
            double* __restrict sm = ws_.m.data();
            for (int i = nn; i < m; ++i) {
                const double w = s[i].w;
                const double* __restrict yr = ds_.target + std::size_t(s[i].row) * std::size_t(outs);
                for (int o = 0; o < outs; ++o) sm[o] += w * yr[o];
                wm += w;
            }
            return wm;
        }
        for (int i = nn; i < m; ++i) add_sample(s[i], ws_.m.data(), wm);
        return wm;
    }

    void evaluate_legacy_missing(int f, const Sample* s, int nn, int m, double wt, Best& best) {
        const int nm = m - nn;
        const double wm = sum_missing(s, nn, m);
        const VItem* items = ws_.items.data();
        for (bool left : {false, true}) {
            double* l = ws_.l.data();
            if (left) std::copy(ws_.m.begin(), ws_.m.end(), l);
            else std::fill(ws_.l.begin(), ws_.l.end(), 0.);
            double wl = left ? wm : 0.;
            int pos = 0;
            for (int i = 1; i < nn; ++i) {
                if (items[i].v <= items[i - 1].v + ds_.tolerance()) continue;
                const int nl = i + (left ? nm : 0);
                if (nl < p_.min_leaf || m - nl < p_.min_leaf) continue;
                update_faithful(s, nn, pos, i, l, wl, wt, left ? nullptr : &wm);
                if (wl < p_.min_weight_leaf || wt - wl < p_.min_weight_leaf) continue;
                consider(f, items[i - 1].v, items[i].v, false, left, nl, nm, m, wl, wt, best);
            }
        }
        missing_only_last(f, m, nm, wm, wt, best);
    }

    double legacy_left_weight(const Sample* s, int nn, int m, int split, bool missing_left,
                              double wt, double* cl) {
        const double wm = sum_missing(s, nn, m);
        if (missing_left) std::copy(ws_.m.begin(), ws_.m.end(), cl);
        double wl = missing_left ? wm : 0.;
        int pos = 0;
        update_faithful(s, nn, pos, split, cl, wl, wt, missing_left ? nullptr : &wm);
        return wl;
    }

    // Recompute impurity with the missing rows still at the end, then move
    // them into the left child if needed. These swaps set the child row order.
    // For regression, `sq_left` receives the left child's sum of w * y * y:
    // its non-missing samples first, then the missing block if it goes left.
    double partition_legacy_missing(Sample* s, int m, const Best& best, double wt, double* cl,
                                    double& sq_left) {
        const float* col = ds_.col(best.feature);
        const int nn = m - best.n_missing;
        int end = m - 1, right = nn - 1, i = 0;
        const int split = best.n_left - (best.missing_left ? best.n_missing : 0);
        if (best.partitioned) i = split;
        while (!best.partitioned && i <= right) {
            while (end >= i && std::isnan(col[s[end].row])) --end;
            if (end < i) throw std::runtime_error("random forest missing sample count mismatch");
            if (std::isnan(col[s[i].row])) std::swap(s[i], s[end--]);
            if (double(col[s[i].row]) <= best.threshold) ++i;
            else std::swap(s[i], s[right--]);
        }
        if (i != split) throw std::runtime_error("random forest split partition mismatch");
        const double wl = legacy_left_weight(s, nn, m, split, best.missing_left, wt, cl);
        if (reg_) {
            sq_left = sum_squares(s, 0, split, 0.);
            if (best.missing_left) sq_left = sum_squares(s, nn, m, sq_left);
        }
        if (best.missing_left) {
            for (int j = 0; j < best.n_missing; ++j) std::swap(s[split + j], s[m - 1 - j]);
        }
        return wl;
    }

    bool evaluate_faithful(int f, Sample* s, int m, double wt, Best& best) {
        const float* __restrict col = ds_.col(f);
        if (int(ws_.items.size()) < m) {
            ws_.items.resize(std::size_t(m));
            ws_.tmp.resize(std::size_t(m));
        }
        VItem* items = ws_.items.data();

        // sort_samples_and_feature_values: missing values are swapped to the end
        // (the samples array keeps that order), then the rest is introsorted.
        int n_missing = 0;
        if (ds_.has_nan[std::size_t(f)]) {
            int i = 0, cur_end = m - 1;
            while (i <= cur_end) {
                if (std::isnan(col[s[cur_end].row])) {
                    ++n_missing;
                    --cur_end;
                    continue;
                }
                if (std::isnan(col[s[i].row])) {
                    std::swap(s[i], s[cur_end]);
                    ++n_missing;
                    --cur_end;
                }
                items[i] = {col[s[i].row], std::int32_t(i)};
                ++i;
            }
        } else {
            for (int i = 0; i < m; ++i) items[i] = {col[s[i].row], std::int32_t(i)};
        }
        const int nn = m - n_missing;  // end_non_missing
        sort_like_sklearn(f, items, nn);
        // Apply the sorted order to the samples (bank 1 is free in this mode).
        Sample* scratch = ws_.bank[1].data();
        for (int i = 0; i < nn; ++i) scratch[i] = s[items[i].pos];
        std::memcpy(s, scratch, std::size_t(nn) * sizeof(Sample));
        if (nn == 0 || (items[nn - 1].v <= items[0].v + ds_.tolerance() && n_missing == 0)) return false;

        if (n_missing && p_.legacy_splitter) {
            evaluate_legacy_missing(f, s, nn, m, wt, best);
            return true;
        }
        const int min_leaf = p_.min_leaf;
        const double mwl = p_.min_weight_leaf;
        double* __restrict l = ws_.l.data();
        const int n_searches = n_missing ? 2 : 1;
        for (int pass = 0; pass < n_searches; ++pass) {
            const bool missing_left = pass == 1;
            // feature_values[p] is items[p - off]: in the second pass the
            // non-missing values follow the missing block, which is never read.
            const int off = missing_left ? n_missing : 0;
            if (missing_left) {
                // shift_missing_to_the_left: rotate the missing block to the
                // front, keeping the order inside each block.
                std::rotate(s, s + nn, s + m);
            }
            std::fill(ws_.l.begin(), ws_.l.end(), 0.);  // criterion.reset()
            double wl = 0.;
            int pos = 0;
            const int end_non_missing = missing_left ? m : nn;  // next_p's bound
            int p = 0, p_prev = 0;
            while (p < m) {
                // DensePartitioner.next_p
                if (p == end_non_missing && !missing_left) {
                    p = m;
                    p_prev = m;
                } else {
                    if (missing_left && p == 0) p = n_missing;
                    ++p;
                    while (p < end_non_missing && items[p - off].v <= items[p - 1 - off].v + ds_.tolerance()) ++p;
                    p_prev = p - 1;
                }
                if (p == m) continue;
                const int n_left = p, n_right = m - p;
                if (n_left < min_leaf || n_right < min_leaf) continue;
                update_faithful(s, m, pos, p, l, wl, wt);
                if (wl < mwl || wt - wl < mwl) continue;
                const bool missing_only = p == nn && !missing_left;
                consider(f, items[p_prev - off].v, missing_only ? 0. : items[p - off].v,
                         missing_only, missing_left, n_left, n_missing, m, wl, wt, best);
            }
        }
        return true;
    }

    // partition_inplace for a random candidate whose values were gathered in
    // sample order: the same swaps, applied to the samples and their values
    // together, as scikit-learn's partition_samples does.
    static int partition_gathered(Sample* __restrict s, float* __restrict values, int m, double thr,
                                  bool missing_left) noexcept {
        int ps = 0, pe = m;
        while (ps < pe) {
            const float v = values[ps];
            const bool left = (v != v) ? missing_left : (double(v) <= thr);
            if (left) {
                ++ps;
            } else {
                --pe;
                std::swap(s[ps], s[pe]);
                values[ps] = values[pe];  // positions from pe on are settled
            }
        }
        return ps;
    }

    // partition_samples_final: in-place swaps from both ends of the node.
    int partition_inplace(Sample* s, int m, const Best& best) {
        const float* __restrict col = ds_.col(best.feature);
        const double thr = best.threshold;
        const bool ml = best.missing_left;
        int ps = 0, pe = m;
        while (ps < pe) {
            const float v = col[s[ps].row];
            const bool left = std::isnan(v) ? ml : (double(v) <= thr);
            if (left) {
                ++ps;
            } else {
                --pe;
                std::swap(s[ps], s[pe]);
            }
        }
        return ps;
    }

    // Stable partition of the node into the other bank by the chosen split.
    void partition(const Workspace::Frame& fr, const Best& best) {
        const Sample* src = ws_.bank[fr.depth & 1].data() + fr.begin;
        Sample* dst = ws_.bank[(fr.depth + 1) & 1].data() + fr.begin;
        const int m = fr.size;
        const int f = best.feature;
        const double thr = best.threshold;
        auto scatter = [src, dst](int i, int at) { dst[at] = src[i]; };
        if (ds_.sparse) {
            ws_.vals.assign(std::size_t(m), 0.f);
            sparse_nonzeros(f, src, m, fr.begin);
            for (const VItem& it : ws_.neg) ws_.vals[std::size_t(it.pos)] = it.v;
            for (const VItem& it : ws_.pos) ws_.vals[std::size_t(it.pos)] = it.v;
            const float* values = ws_.vals.data();
            std::int32_t* slot = ws_.slot.data();
            partition_stable(m, best.n_left, [=](int i) { return double(values[i]) <= thr; },
                             [&](int i, int at) {
                                 scatter(i, at);
                                 slot[src[i].row] = fr.begin + at;
                             });
        } else if (ds_.bins.qcol) {
            const auto* col = ds_.bins.col_q(f);
            const auto cut = std::uint8_t(thr);
            partition_stable(m, best.n_left, [=](int i) { return col[src[i].row] <= cut; },
                             scatter);
        } else {
            const float* __restrict col = ds_.col(f);
            const bool ml = best.missing_left;
            auto goes_left = [=](int i) noexcept {
                const float v = col[src[i].row];
                return (v != v) ? ml : (double(v) <= thr);
            };
            partition_stable(m, best.n_left, goes_left, scatter);
        }
    }
};

// ---------------------------------------------------------------------------
// Per-tree sample weights, matching the specialized engines and sklearn.
// ---------------------------------------------------------------------------

struct WeightPlan {
    int n = 0;
    bool bootstrap = true;
    int n_boot = 0;
    bool balanced_subsample = false;
    const double* cdf = nullptr;  // weighted bootstrap sampling (sklearn >= 1.9)
    const double* sw = nullptr;   // bootstrap=False weights
    bool scaled = false;          // sklearn < 1.9: bootstrap tree weight = sw * counts
    bool scaled_f32 = false;      // in-place multiplies round back to the input dtype
};

inline void tree_weights(const Dataset& ds, const WeightPlan& wp, std::uint32_t tree_seed, Workspace& ws) {
    const int n = wp.n;
    ws.weights.resize(std::size_t(n));
    double* w = ws.weights.data();
    if (!wp.bootstrap) {
        for (int i = 0; i < n; ++i) w[i] = wp.sw ? wp.sw[i] : 1.;
        return;
    }
    ws.boot.resize(std::size_t(n));
    generate_bootstrap_counts(tree_seed, n, wp.n_boot, wp.cdf, ws.boot.data());
    for (int i = 0; i < n; ++i) w[i] = double(ws.boot[std::size_t(i)]);
    if (wp.scaled) {
        for (int i = 0; i < n; ++i) w[i] = wp.sw[i] * w[i];
        if (wp.scaled_f32)
            for (int i = 0; i < n; ++i) w[i] = float(w[i]);
    }
    if (!wp.balanced_subsample) return;
    // compute_sample_weight("balanced", y, indices): per output, the balanced
    // weights of the bootstrap draw (zero for classes it misses), multiplied
    // across outputs in order.
    std::vector<double> prod(std::size_t(n), 1.);
    std::vector<std::int64_t> cnt;
    std::vector<double> cw;
    for (int o = 0; o < ds.outputs; ++o) {
        const int k = ds.k_of[std::size_t(o)], off = ds.k_off[std::size_t(o)];
        cnt.assign(std::size_t(k), 0);
        for (int i = 0; i < n; ++i)
            cnt[std::size_t(ds.lab[std::size_t(i) * std::size_t(ds.outputs) + std::size_t(o)] - off)] +=
                ws.boot[std::size_t(i)];
        int present = 0;
        for (int c = 0; c < k; ++c) present += cnt[std::size_t(c)] > 0;
        cw.assign(std::size_t(k), 0.);
        for (int c = 0; c < k; ++c)
            if (cnt[std::size_t(c)] > 0)
                cw[std::size_t(c)] = double(wp.n_boot) / (double(present) * double(cnt[std::size_t(c)]));
        for (int i = 0; i < n; ++i) {
            const double v = cw[std::size_t(ds.lab[std::size_t(i) * std::size_t(ds.outputs) + std::size_t(o)] - off)];
            prod[std::size_t(i)] = (o == 0) ? v : prod[std::size_t(i)] * v;
        }
    }
    for (int i = 0; i < n; ++i) w[i] *= prod[std::size_t(i)];
    if (wp.scaled_f32)
        for (int i = 0; i < n; ++i) w[i] = float(w[i]);
}

}  // namespace general
}  // namespace mlx_forest
#pragma GCC visibility pop
