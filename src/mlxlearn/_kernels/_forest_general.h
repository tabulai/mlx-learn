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
// Regression runs in that mode by default: sums of w * y round for almost
// every target, so scikit-learn's splits, impurities and leaf means all depend
// on the order in which it visits samples. Dataset::order_free lifts it.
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

struct VItem {
    float v;
    std::int32_t pos;  // node-local sample position; -1 marks the sparse zero block (row in presorted lists)
};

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
    // Regression that may ignore scikit-learn's sample order and use the
    // order-free searches (radix sorts without tie replays, histograms,
    // scoring candidates without partitioning). The caller sets it when every
    // sum of w * y and w * y * y is exact, so that any order gives
    // scikit-learn's results, or when the user opted out of exact parity
    // (mlxlearn's exact_parity=False). Rounded sums then depend on the order
    // of this builder instead, which can pick another split where candidates
    // tie within rounding. None of these searches needs exact sums: none
    // compares sums for equality, and every node adds up its own totals
    // instead of deriving them from its parent's.
    bool order_free = false;
    bool keeps_order() const noexcept { return regression() && !order_free; }
    // Order-keeping dense regression with the best splitter: every feature's
    // rows sorted once by value (ties by row, missing values last), d * n
    // entries {value, row}. Each tree keeps its own copy partitioned per node,
    // so a feature with no tied values in a node needs no sort (see
    // Builder::list_order).
    bool presort = false;
    RawVector<VItem> presorted;
    // Features with at most 256 distinct values tie in every node larger than
    // their value count, so they keep scikit-learn's sort and get no list.
    std::vector<std::uint8_t> listed;
    bool presort_order_free() const noexcept { return presort && order_free; }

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
    // Order-keeping regression uses the distinct-value counts only as a hint
    // for sorting and never reads the byte codes.
    if (ds.random_splitter || ds.keeps_order()) return;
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

// Sort every dense feature's rows once by value for the presorted lists:
// ascending float order with -0.0 equal to 0.0, ties by row, missing values last.
// `smallest_node` estimates the smallest node the trees split (see the caller).
inline bool build_presorted(Dataset& ds, int workers, double smallest_node) {
    const int n = ds.n, d = ds.d;
    ds.listed.assign(std::size_t(d), 0u);
    int listed = 0;
    for (int f = 0; f < d; ++f) {
        // Without scikit-learn's order, tied values need no replay, so a
        // feature with few distinct values can use a list too. Order-free
        // searches use histograms for it in every node of at least
        // u * (kt + 2) / 4 rows (see Builder::evaluate), so it gets a list
        // only if the trees split smaller nodes: there reading a list beats
        // sorting, while the lists of shallow trees would only be partitioned.
        const double u = double(ds.n_codes[std::size_t(f)]);
        const bool coded_list = ds.order_free && u * double(ds.kt + 2) > 4. * smallest_node;
        if ((u == 0. || coded_list) && !ds.constant[std::size_t(f)]) {
            ds.listed[std::size_t(f)] = 1u;
            ++listed;
        }
    }
    if (!listed) return false;
    ds.presorted.resize(std::size_t(n) * std::size_t(d));
    parallel_for(std::size_t(d), workers, double(n) * double(listed) * 12., [&](std::size_t f) {
        if (!ds.listed[f]) return;
        const float* __restrict c = ds.col(int(f));
        VItem* __restrict out = ds.presorted.data() + f * std::size_t(n);
        std::vector<std::uint32_t> keys(static_cast<std::size_t>(n)), keys_tmp(static_cast<std::size_t>(n));
        std::vector<VItem> tmp(static_cast<std::size_t>(n));
        for (int r = 0; r < n; ++r) {
            const float v = c[r];
            keys[std::size_t(r)] = (v != v) ? std::numeric_limits<std::uint32_t>::max() : float_radix_key(v);
            out[r] = {v, r};
        }
        // Stable LSD radix sort on 11-bit digits keeps ties in row order.
        VItem* src = out;
        VItem* dst = tmp.data();
        std::uint32_t* ks = keys.data();
        std::uint32_t* kd = keys_tmp.data();
        for (unsigned shift = 0; shift < 33u; shift += 11u) {
            std::uint32_t counts[2048] = {};
            for (int r = 0; r < n; ++r) ++counts[(ks[r] >> shift) & 2047u];
            std::uint32_t sum = 0;
            for (std::uint32_t& c2 : counts) {
                const std::uint32_t x = c2;
                c2 = sum;
                sum += x;
            }
            for (int r = 0; r < n; ++r) {
                const std::uint32_t at = counts[(ks[r] >> shift) & 2047u]++;
                dst[at] = src[r];
                kd[at] = ks[r];
            }
            std::swap(src, dst);
            std::swap(ks, kd);
        }
        if (src != out) std::copy(src, src + n, out);
    });
    return true;
}

// Row-major copy of the stored nonzeros (explicit zeros dropped), for gathering
// a node's nonzeros row by row in the order-keeping sparse search.
inline void build_sparse_rows(Dataset& ds) {
    const int n = ds.n, d = ds.d;
    ds.csr_ptr.assign(std::size_t(n) + 1u, 0);
    for (int f = 0; f < d; ++f)
        for (std::int64_t k = ds.sp_ptr[f]; k < ds.sp_ptr[f + 1]; ++k)
            if (ds.sp_data[k] != 0.f) ++ds.csr_ptr[std::size_t(ds.sp_idx[k]) + 1u];
    for (int r = 0; r < n; ++r) ds.csr_ptr[std::size_t(r) + 1u] += ds.csr_ptr[std::size_t(r)];
    const std::int64_t stored = ds.csr_ptr[std::size_t(n)];
    ds.csr.resize(std::size_t(std::max<std::int64_t>(stored, 1)));
    std::vector<std::int64_t> fill(ds.csr_ptr.begin(), ds.csr_ptr.end() - 1);
    for (int f = 0; f < d; ++f)
        for (std::int64_t k = ds.sp_ptr[f]; k < ds.sp_ptr[f + 1]; ++k)
            if (ds.sp_data[k] != 0.f) ds.csr[std::size_t(fill[std::size_t(ds.sp_idx[k])]++)] = {ds.sp_data[k], f};
    ds.avg_col_nnz = double(stored) / double(d);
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

// Scratch for the exact sort replicas (sksort): reused by one worker's sorts
// and freed with its workspace when the fit ends.
struct SortScratch {
    std::vector<std::uint64_t> v;
    std::ptrdiff_t cap = 0;
};

struct Sample {
    std::int32_t row;
    std::int32_t y;  // flat class index of a single-output row (0 otherwise)
    double w;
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
    SortScratch sort_scratch;  // see sksort::detail::get_ctx
    // Presorted lists of one tree: d segments of the tree's nonzero-weight rows,
    // each node a common range [begin, begin + size) of every segment.
    RawVector<VItem> lists, lists_tmp;
    std::vector<std::uint8_t> goes_left;     // by row, for partitioning the lists
    std::vector<std::uint64_t> frame_ties;   // per stack slot: features with tied values
    std::vector<std::uint64_t> node_ties;    // the node being split
    std::vector<std::int32_t> pos_of_row;    // a row's position in the node's samples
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
    // Order-free regression: the node's w * y per output (output-major, m per
    // output) and w, in the order of its samples (see Builder::node_totals_stored).
    RawVector<double> node_wy, node_w;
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
// scikit-learn's sorts of float32 feature values, reproduced exactly.
//
// scikit-learn sorts (value, sample) pairs with an introsort: median-of-three
// pivot (Bentley and McIlroy), three-way partition, heapsort once the depth
// budget 2 * floor(log2(n)) runs out.
//   - < 1.9 (tree/_partitioner.pyx sort -> introsort) partitions down to
//     single items ("legacy");
//   - 1.9 (utils/_sorting.pyx simultaneous_sort, use_three_way_partition=True,
//     called from tree/_partitioner.pyx) insertion-sorts parts of <= 15 items.
// The order it leaves equal values in decides the order the criterion
// accumulates weights, so the result must be scikit-learn's exactly. The
// algorithm compares values and moves (value, index) pairs, so its result is a
// function of the values alone; among distinct values it is the ascending
// order. This code leaves exactly the same array, faster:
//   - partition_large replaces scikit-learn's sequential loop by branch-free
//     passes over runs (see there); partition_small is the loop itself
//     without branches, for under SKS_LARGE items;
//   - stable_small: insertion sort's result is the stable sort, which sorting
//     networks on (key, index) words give;
//   - small_sort: up to 64 items are sorted by networks; only if two values tie
//     does the introsort run, with the sorted copy as its tie index;
//   - legacy_tiny: the legacy introsort of up to 5 items by table lookup.
// Values are compared as raw float bits with one integer compare per test
// (see CmpPos/CmpNeg/CmpZero); the items never change form.
// ---------------------------------------------------------------------------

#ifndef SKS_LARGE
#define SKS_LARGE 24  // partition_large from this many items on
#endif
#if defined(__clang__)
#define SKS_UNROLL2 _Pragma("clang loop unroll_count(2)")
#define SKS_NOVEC _Pragma("clang loop vectorize(disable)")
#else
#define SKS_UNROLL2
#define SKS_NOVEC
#endif

namespace sksort {

// The algorithm swaps (value, index) pairs and compares values only, so the
// final order is a function of the values alone: sorting compact (value,
// position) items and then permuting the samples gives sklearn's order.
using Item = VItem;

// An ascending copy of the input (`sorted`) and `ties[k]`, the number of j in
// [1, k] with sorted[j] == sorted[j - 1]. A three-way partition never separates
// equal values, so every subarray the introsort visits holds exactly the items
// of one block sorted[S, S + n). When that block has no ties, its ascending
// order is unique and the introsort would leave exactly it: copy it instead.
struct TieIndex {
    const Item* sorted;
    const std::int32_t* ties;
    bool any(std::ptrdiff_t S, std::ptrdiff_t n) const noexcept { return n > 1 && ties[S + n - 1] != ties[S]; }
};

namespace detail {

static_assert(sizeof(Item) == 8 && offsetof(Item, v) == 0 && offsetof(Item, pos) == 4, "VItem layout");

// One item as a 64-bit word: float bits in the low half, position in the high half.
typedef std::uint64_t __attribute__((may_alias)) word;

#include "_forest_sort_networks.h"

inline std::uint32_t fbits(float f) noexcept {
    std::uint32_t b;
    std::memcpy(&b, &f, 4);
    return b;
}
inline float fval(word w) noexcept {
    const std::uint32_t b = std::uint32_t(w);
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}
// A copy the compiler must not turn into a memmove call (short arrays here).
inline word keep(word x) noexcept {
    __asm__("" : "+r"(x));
    return x;
}
// Integer key in float order (no NaN reaches the sort), with -0.0 == +0.0.
inline std::int32_t ckey(std::uint32_t b) noexcept {
    const std::int32_t s = std::int32_t(b);
    return s >= 0 ? s : -std::int32_t(b & 0x7fffffffu);
}

// Comparisons of raw float bits b with a fixed pivot, one integer compare each.
struct CmpPos {  // pivot > 0: signed order is float order for every b
    std::int32_t p;
    bool lt(std::uint32_t b) const noexcept { return std::int32_t(b) < p; }
    bool gt(std::uint32_t b) const noexcept { return std::int32_t(b) > p; }
#if defined(__ARM_NEON) || defined(__aarch64__)
    uint32x4_t vlt(uint32x4_t b) const noexcept { return vcltq_s32(vreinterpretq_s32_u32(b), vdupq_n_s32(p)); }
    uint32x4_t vgt(uint32x4_t b) const noexcept { return vcgtq_s32(vreinterpretq_s32_u32(b), vdupq_n_s32(p)); }
#endif
};
struct CmpNeg {  // pivot < 0: unsigned order reverses float order among negatives
    std::uint32_t p;
    bool lt(std::uint32_t b) const noexcept { return b > p; }
    bool gt(std::uint32_t b) const noexcept { return b < p; }
#if defined(__ARM_NEON) || defined(__aarch64__)
    uint32x4_t vlt(uint32x4_t b) const noexcept { return vcgtq_u32(b, vdupq_n_u32(p)); }
    uint32x4_t vgt(uint32x4_t b) const noexcept { return vcltq_u32(b, vdupq_n_u32(p)); }
#endif
};
struct CmpZero {  // pivot == +-0
    bool lt(std::uint32_t b) const noexcept { return b > 0x80000000u; }
    bool gt(std::uint32_t b) const noexcept { return std::int32_t(b) > 0; }
#if defined(__ARM_NEON) || defined(__aarch64__)
    uint32x4_t vlt(uint32x4_t b) const noexcept { return vcgtq_u32(b, vdupq_n_u32(0x80000000u)); }
    uint32x4_t vgt(uint32x4_t b) const noexcept { return vcgtq_s32(vreinterpretq_s32_u32(b), vdupq_n_s32(0)); }
#endif
};

template <class F>
inline void with_pivot(float pivot, F&& f) {
    const std::uint32_t pb = fbits(pivot);
    if ((pb << 1) == 0u) f(CmpZero{});
    else if (std::int32_t(pb) > 0) f(CmpPos{std::int32_t(pb)});
    else f(CmpNeg{pb});
}

// Median of three pivot selection, after Bentley and McIlroy (1993).
inline float median3(const word* a, std::ptrdiff_t n) noexcept {
    const float x = fval(a[0]), y = fval(a[n / 2]), z = fval(a[n - 1]);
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

inline bool all_equal(const word* a, std::ptrdiff_t n, float pivot) noexcept {
    for (std::ptrdiff_t i = 0; i < n; ++i)
        if (fval(a[i]) != pivot) return false;
    return true;
}

// ---------------------------------------------------------------------------
// Heapsort, exactly scikit-learn's: sift_down's swaps along one root-to-leaf
// path, done by moving the children up into a hole.
inline void sift_down(word* a, std::ptrdiff_t start, std::ptrdiff_t end) noexcept {
    std::ptrdiff_t root = start;
    const word v = a[root];
    const std::int32_t cv = ckey(std::uint32_t(v));
    while (true) {
        const std::ptrdiff_t child = root * 2 + 1;
        std::ptrdiff_t m = root;
        std::int32_t cm = cv;
        if (child < end) {
            const std::int32_t c1 = ckey(std::uint32_t(a[child]));
            if (cm < c1) {
                m = child;
                cm = c1;
            }
        }
        if (child + 1 < end) {
            const std::int32_t c2 = ckey(std::uint32_t(a[child + 1]));
            if (cm < c2) m = child + 1;
        }
        if (m == root) break;
        a[root] = a[m];
        root = m;
    }
    a[root] = v;
}

inline void heapsort_w(word* a, std::ptrdiff_t n) noexcept {
    std::ptrdiff_t start = (n - 2) / 2;
    while (true) {
        sift_down(a, start, n);
        if (start == 0) break;
        --start;
    }
    for (std::ptrdiff_t end = n - 1; end > 0; --end) {
        std::swap(a[0], a[end]);
        sift_down(a, 0, end);
    }
}

// ---------------------------------------------------------------------------
// Sorting networks on (canonical key, index) words: distinct words, so the
// order they sort into is the stable order of the keys.
inline std::uint64_t pack(std::uint32_t b, std::ptrdiff_t i) noexcept {
    return (std::uint64_t(std::uint32_t(ckey(b)) ^ 0x80000000u) << 32) | std::uint64_t(i);
}

// Sorts 2 <= n <= 64 words; K has room for 64.
inline void sort_keys(std::uint64_t* K, std::ptrdiff_t n) noexcept {
    switch (n) {
        case 2: sort_net_2(K); return;
        case 3: sort_net_3(K); return;
        case 4: sort_net_4(K); return;
        case 5: sort_net_5(K); return;
        case 6: sort_net_6(K); return;
        case 7: sort_net_7(K); return;
        case 8: sort_net_8(K); return;
        case 9: sort_net_9(K); return;
        case 10: sort_net_10(K); return;
        case 11: sort_net_11(K); return;
        case 12: sort_net_12(K); return;
        case 13: sort_net_13(K); return;
        case 14: sort_net_14(K); return;
        case 15: sort_net_15(K); return;
        case 16: sort_net_16(K); return;
        default: break;
    }
    const std::ptrdiff_t N = n <= 24 ? 24 : (n + 7) & ~std::ptrdiff_t(7);
    for (std::ptrdiff_t i = n; i < N; ++i) K[i] = ~std::uint64_t(0);  // +inf padding never moves
    switch (N) {
        case 24: sort_net_24(K); break;
        case 32: sort_net_32(K); break;
        case 40: sort_net_40(K); break;
        case 48: sort_net_48(K); break;
        case 56: sort_net_56(K); break;
        default: sort_net_64(K); break;
    }
}

// Swaps x and y if y < x: adjacent swaps on strict inequality keep a sort stable.
inline void exchange_if_less(word& x, word& y) noexcept {
    const bool s = ckey(std::uint32_t(y)) < ckey(std::uint32_t(x));
    const word lo = s ? y : x, hi = s ? x : y;
    x = lo;
    y = hi;
}

// What insertion sort leaves on 2 <= n <= 16 items: the stable order.
inline void stable_small(word* a, std::ptrdiff_t n) noexcept {
    if (n <= 3) {  // bubble sort
        exchange_if_less(a[0], a[1]);
        if (n == 3) {
            exchange_if_less(a[1], a[2]);
            exchange_if_less(a[0], a[1]);
        }
        return;
    }
    std::uint64_t K[16];
    word t[16];
    for (std::ptrdiff_t i = 0; i < n; ++i) {
        t[i] = keep(a[i]);
        K[i] = pack(std::uint32_t(t[i]), i);
    }
    sort_keys(K, n);
    for (std::ptrdiff_t i = 0; i < n; ++i) a[i] = t[std::uint32_t(K[i])];
}

// ---------------------------------------------------------------------------
// The three-way partition, leaving exactly the array scikit-learn's loop leaves:
//     i = l = 0; r = n
//     while i < r:
//         if v[i] < pivot: swap(i, l); i += 1; l += 1
//         elif v[i] > pivot: r -= 1; swap(i, r)
//         else: i += 1

// Scratch for partition_large: back terminators and their positions (also
// the replay tape), front terminators, and pivot-equal values with the count
// of smaller values visited before each.
// partition_large serves parts of up to cap items; larger ones (and all of
// them without scratch) run partition_small, which leaves the same array.
struct Ctx {
    word* bt = nullptr;
    word* fb = nullptr;
    word* eq = nullptr;
    std::ptrdiff_t cap = 0;
};

inline Ctx ctx_from(word* buf, std::ptrdiff_t cap) noexcept {  // buf: 5 * cap + 16 words
    Ctx c;
    c.bt = buf + 2;  // bt[-2, -1]: padding read past the last terminator
    c.fb = c.bt + 2 * cap + 4;
    c.eq = c.fb + cap + 2;
    c.cap = cap;
    return c;
}

// Scratch owned by the caller, one per worker: 40 bytes per item, for parts
// of up to kScratchItems items (10 MiB), so a worker's sorts of a huge node
// do not hold memory proportional to the node.
constexpr std::ptrdiff_t kScratchItems = std::ptrdiff_t(1) << 18;

using Scratch = SortScratch;

inline Ctx get_ctx(std::ptrdiff_t n, Scratch* s) noexcept {
    if (!s) return Ctx{};
    const std::ptrdiff_t want = std::min(n, kScratchItems);
    if (s->cap < want) {
        try {
            s->v.assign(5 * std::size_t(want) + 16, 0);
            s->cap = want;
        } catch (...) {
            std::vector<std::uint64_t>().swap(s->v);
            s->cap = 0;
            return Ctx{};
        }
    }
    return ctx_from(reinterpret_cast<word*>(s->v.data()), s->cap);
}

// Small arrays: the loop itself, without branches. The pivot-equal block
// a[l, i) stays in place; its head is kept in a register so a one-item block
// (the usual case) costs no store-to-load round trip. Unvisited slots
// [i + 1, r) are never written, so values loaded ahead from there stay valid.
template <class C>
inline void partition_small(word* __restrict a, std::ptrdiff_t n, C c, std::ptrdiff_t& lo_out,
                            std::ptrdiff_t& hi_out) noexcept {
    std::ptrdiff_t i = 0, l = 0, r = n;
    word cur = a[0], H = 0;
    if (n >= 4) {
        word A1 = a[1], B1 = a[n - 1];
        while (r - i >= 4) {
            const std::uint32_t b = std::uint32_t(cur);
            const bool lt = c.lt(b), gt = c.gt(b);
            const std::ptrdiff_t E = i - l;
            const word A2 = a[i + 2], B2 = a[r - 2], N = a[l + 1];
            a[i] = (lt && E >= 1) ? H : cur;
            a[lt ? l : (gt ? r - 1 : i)] = cur;
            H = (lt && E >= 2) ? N : (E == 0 ? cur : H);
            const word nc = gt ? B1 : A1;
            A1 = gt ? A1 : A2;
            B1 = gt ? B2 : B1;
            l += lt;
            i += !gt;
            r -= gt;
            cur = nc;
        }
    }
    while (i < r) {
        const std::uint32_t b = std::uint32_t(cur);
        const std::ptrdiff_t E = i - l;
        if (c.lt(b)) {
            if (E >= 1) {
                a[i] = H;
                if (E >= 2) H = a[l + 1];
            }
            a[l] = cur;
            ++l;
            ++i;
            if (i < r) cur = a[i];
        } else if (c.gt(b)) {
            --r;
            const word t = a[r];
            a[r] = cur;
            cur = t;
        } else {
            a[i] = cur;
            if (E == 0) H = cur;
            ++i;
            if (i < r) cur = a[i];
        }
    }
    lo_out = l;
    hi_out = r;
}

// Large arrays, by runs. The loop visits the front until a value above the
// pivot ("gt"), which it swaps to the back; then it visits the back until a
// value not above the pivot. So visits alternate runs F1 B1 F2 B2 ...: front
// run k ends at the k-th gt of the front (an F-terminator), back run k at the
// k-th non-gt of the back counted from the right (a B-terminator). Hence:
//   - the front and back meet at m = p + gt(a[p]), where p = n - (number of gt);
//   - the non-gt values in visit order are the front a[0, m) with its k-th gt
//     replaced by the k-th B-terminator: smaller values keep that order, and
//     pivot-equal ones form a queue that rotates by one place for each
//     smaller value visited after them (the swap(i, l));
//   - the back's gt values each move down one place, and the k-th F-terminator
//     lands on top of back run k (one below the (k - 1)-th B-terminator).
// Each pass below is branch-free and independent of the visit order.

// Replays the queue of q pivot-equal values eq[2j] (pushed after eq[2j + 1]
// smaller values; C smaller values in all) into Q[0, q).
inline void eq_replay(word* __restrict Q, const word* __restrict eq, std::ptrdiff_t q, std::ptrdiff_t C,
                      word* __restrict tape) noexcept {
    if (q == 1) {
        Q[0] = eq[0];
        return;
    }
    // The queue is tape[h, T): a push appends, a rotation appends tape[h++].
    // A queue of j rotated d times is rotated d mod j times, fewer than j, so
    // the source [h, h + d) lies below the destination [T, T + d).
    std::ptrdiff_t h = 0, T = 1;
    tape[0] = eq[0];
    std::ptrdiff_t prev = std::ptrdiff_t(eq[1]);
    for (std::ptrdiff_t j = 1; j < q; ++j) {
        const std::ptrdiff_t cj = std::ptrdiff_t(eq[2 * j + 1]);
        std::ptrdiff_t d = cj - prev;
        prev = cj;
        if (d >= j) d = j >= 2 ? d % j : 0;
        __builtin_memmove(tape + T, tape + h, 8 * sizeof(word));  // the tape has slack for this
        for (std::ptrdiff_t c = 8; c < d; c += 8) __builtin_memmove(tape + T + c, tape + h + c, 8 * sizeof(word));
        h += d;
        T += d;
        tape[T++] = eq[2 * j];
    }
    const std::ptrdiff_t d = (C - prev) % q;
    std::memcpy(Q, tape + h + d, std::size_t(q - d) * sizeof(word));
    std::memcpy(Q + (q - d), tape + h, std::size_t(d) * sizeof(word));
}

// Numbers of values below and above the pivot.
template <class C>
inline void count_lt_gt(const word* a, std::ptrdiff_t n, C c, std::ptrdiff_t& nl, std::ptrdiff_t& ng) noexcept {
    std::ptrdiff_t l = 0, g = 0, i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
    if (n >= 8) {
        const std::uint32_t* p = reinterpret_cast<const std::uint32_t*>(a);
        uint32x4_t l0 = vdupq_n_u32(0), l1 = l0, g0 = l0, g1 = l0;
        for (; i + 8 <= n; i += 8) {
            const uint32x4x4_t x = vld1q_u32_x4(p + 2 * i);
            const uint32x4_t b0 = vuzp1q_u32(x.val[0], x.val[1]);  // float bits of items i .. i + 3
            const uint32x4_t b1 = vuzp1q_u32(x.val[2], x.val[3]);
            l0 = vsubq_u32(l0, c.vlt(b0));
            g0 = vsubq_u32(g0, c.vgt(b0));
            l1 = vsubq_u32(l1, c.vlt(b1));
            g1 = vsubq_u32(g1, c.vgt(b1));
        }
        l = std::ptrdiff_t(vaddvq_u32(vaddq_u32(l0, l1)));
        g = std::ptrdiff_t(vaddvq_u32(vaddq_u32(g0, g1)));
    }
#endif
    SKS_NOVEC
    for (; i < n; ++i) {
        const std::uint32_t b = std::uint32_t(a[i]);
        l += c.lt(b);
        g += c.gt(b);
    }
    nl = l;
    ng = g;
}

template <class C>
inline void partition_large(word* __restrict a, std::ptrdiff_t n, C c, std::ptrdiff_t& lo_out,
                            std::ptrdiff_t& hi_out, const Ctx& cx) noexcept {
    std::ptrdiff_t nl, ng;
    count_lt_gt(a, n, c, nl, ng);
    if (nl == 0 && ng == 0) {  // all equal to the pivot: nothing moves
        lo_out = 0;
        hi_out = n;
        return;
    }
    const std::ptrdiff_t ps = n - ng;
    const bool extra = ps < n && c.gt(std::uint32_t(a[ps]));  // the last front run has no back run
    const std::ptrdiff_t m = ps + extra;
    const word last_front = extra ? a[m - 1] : 0;
    // Back: non-gt values of [m, n) and their positions, left to right, while
    // shifting [m, n) down one place (from m + 1 when slot m - 1 is the front's).
    word* __restrict bt = cx.bt;
    std::ptrdiff_t kb = 0;
    if (m < n) {
        const word x = a[m];
        bt[0] = x;
        bt[1] = word(m);
        kb = !c.gt(std::uint32_t(x));
        if (extra) a[m - 1] = x;
        SKS_UNROLL2
        for (std::ptrdiff_t q = m + 1; q < n; ++q) {
            const word y = a[q];
            bt[2 * kb] = y;
            bt[2 * kb + 1] = word(q);
            kb += !c.gt(std::uint32_t(y));
            a[q - 1] = y;
        }
    }
    // Front: the non-gt values in visit order. B-terminator k >= 1 (from the
    // right) is bterm[-2 * (k - 1)]; its position follows it.
    word* __restrict fb = cx.fb;
    word* __restrict eq = cx.eq;
    const word* bterm = bt + 2 * (kb - 1);
    std::ptrdiff_t k = 0, w = 0, q = 0;
    const std::ptrdiff_t mf = m - extra;
    const std::ptrdiff_t ne = n - nl - ng;
    word single = 0;
    if (ne == 1) {  // the pivot alone equals the pivot (the usual case): no queue to replay
        SKS_UNROLL2
        for (std::ptrdiff_t p = 0; p < mf; ++p) {
            const word x = a[p];
            const bool g = c.gt(std::uint32_t(x));
            const word b = bterm[-2 * k];  // always loaded: keeps the loop branch-free
            const word y = g ? b : x;
            fb[k] = x;
            k += g;
            const bool lt = c.lt(std::uint32_t(y));
            a[w] = y;
            single = lt ? single : y;
            w += lt;
        }
    } else {
        SKS_UNROLL2
        for (std::ptrdiff_t p = 0; p < mf; ++p) {
            const word x = a[p];
            const bool g = c.gt(std::uint32_t(x));
            const word b = bterm[-2 * k];
            const word y = g ? b : x;
            fb[k] = x;
            k += g;
            const bool lt = c.lt(std::uint32_t(y));
            a[w] = y;
            eq[2 * q] = y;
            eq[2 * q + 1] = word(w);
            w += lt;
            q += !lt;
        }
    }
    if (extra) fb[k++] = last_front;
    // F-terminator j goes one below B-terminator j - 1 (from the right); the first to n - 1.
    if (k) a[n - 1] = fb[0];
    for (std::ptrdiff_t j = 1; j < k; ++j) a[std::ptrdiff_t(bterm[-2 * (j - 1) + 1]) - 1] = fb[j];
    // The pivot-equal block; bt is free now and serves as the replay tape.
    if (ne == 1) {
        a[w] = single;
        q = 1;
    } else if (q) {
        eq_replay(a + w, eq, q, w, bt);
    }
    lo_out = w;
    hi_out = w + q;
}

inline void partition3(word* __restrict a, std::ptrdiff_t n, float pivot, std::ptrdiff_t& l, std::ptrdiff_t& r,
                       const Ctx& cx) noexcept {
    if (n < SKS_LARGE || n > cx.cap) with_pivot(pivot, [&](auto c) { partition_small(a, n, c, l, r); });
    else with_pivot(pivot, [&](auto c) { partition_large(a, n, c, l, r, cx); });
}

// ---------------------------------------------------------------------------
// The legacy introsort on 2 to 5 items. Its result depends only on how the
// values compare, so tables indexed by r_i = #{j : v_j < v_i} (base n) give
// the permutation, built once by running scikit-learn's algorithm on every
// pattern. Valid while the depth budget cannot run out: each partition removes
// at least the pivot, so n items take at most n - 1 levels; maxd >= n - 1.
struct LegacyTables {
    std::uint16_t t3[27], t4[256], t5[3125];  // source of each output slot, 3 bits per slot
    LegacyTables() noexcept {
        build(3, t3);
        build(4, t4);
        build(5, t5);
    }
    // scikit-learn < 1.9 tree._partitioner.introsort without the depth limit.
    static void ref_introsort(float* v, int* s, int n) noexcept {
        while (n > 1) {
            const float x = v[0], y = v[n / 2], z = v[n - 1];
            const float pivot = x < y ? (y < z ? y : (x < z ? z : x)) : (y < z ? (x < z ? x : z) : y);
            int i = 0, l = 0, r = n;
            while (i < r) {
                if (v[i] < pivot) {
                    std::swap(v[i], v[l]);
                    std::swap(s[i], s[l]);
                    ++i;
                    ++l;
                } else if (v[i] > pivot) {
                    --r;
                    std::swap(v[i], v[r]);
                    std::swap(s[i], s[r]);
                } else {
                    ++i;
                }
            }
            ref_introsort(v, s, l);
            v += r;
            s += r;
            n -= r;
        }
    }
    static void build(int n, std::uint16_t* tab) noexcept {
        int total = 1;
        for (int i = 0; i < n; ++i) total *= n;
        for (int code = 0; code < total; ++code) {
            float v[5];
            int s[5], c = code;
            for (int i = 0; i < n; ++i) {
                v[i] = float(c % n);
                c /= n;
                s[i] = i;
            }
            int idx = 0, scale = 1;
            for (int i = 0; i < n; ++i) {
                int r = 0;
                for (int j = 0; j < n; ++j) r += v[j] < v[i];
                idx += r * scale;
                scale *= n;
            }
            ref_introsort(v, s, n);
            std::uint16_t packed = 0;
            for (int k = 0; k < n; ++k) packed = std::uint16_t(packed | (s[k] << (3 * k)));
            tab[idx] = packed;
        }
    }
};

inline const LegacyTables& legacy_tables() noexcept {
    static const LegacyTables tables;
    return tables;
}

inline void legacy_tiny(word* a, std::ptrdiff_t n) noexcept {
    std::int32_t ck[5];
    for (std::ptrdiff_t i = 0; i < n; ++i) ck[i] = ckey(std::uint32_t(a[i]));
    if (n == 2) {  // [x, y] ends ascending, equal values in place
        if (ck[0] > ck[1]) std::swap(a[0], a[1]);
        return;
    }
    std::ptrdiff_t idx = 0, scale = 1;
    for (std::ptrdiff_t i = 0; i < n; ++i) {
        std::ptrdiff_t r = 0;
        for (std::ptrdiff_t j = 0; j < n; ++j) r += ck[j] < ck[i];
        idx += r * scale;
        scale *= n;
    }
    const LegacyTables& T = legacy_tables();
    const std::uint32_t perm = n == 3 ? T.t3[idx] : n == 4 ? T.t4[idx] : T.t5[idx];
    word t[5];
    for (std::ptrdiff_t i = 0; i < n; ++i) t[i] = a[i];
    for (std::ptrdiff_t k = 0; k < n; ++k) a[k] = t[(perm >> (3 * k)) & 7u];
}

// ---------------------------------------------------------------------------
template <bool Legacy>
void introsort_ties(word* a, std::ptrdiff_t n, std::ptrdiff_t maxd, const TieIndex& t, std::ptrdiff_t S,
                    const Ctx& cx) noexcept;

// 2 <= n <= 64. Without ties the ascending order is the only possible result,
// so sorting networks finish the job; with ties the introsort runs with the
// sorted copy as its tie index.
template <bool Legacy>
void small_sort(word* a, std::ptrdiff_t n, std::ptrdiff_t maxd, const Ctx& cx) noexcept {
    if (Legacy && n <= 5 && maxd >= n - 1) {
        legacy_tiny(a, n);
        return;
    }
    std::uint64_t K[64];
    word t[64];
    for (std::ptrdiff_t i = 0; i < n; ++i) {
        t[i] = keep(a[i]);
        K[i] = pack(std::uint32_t(t[i]), i);
    }
    sort_keys(K, n);
    std::uint64_t dup = 0;
    for (std::ptrdiff_t i = 1; i < n; ++i) dup |= ((K[i] ^ K[i - 1]) >> 32) == 0;
    if (!dup) {
        for (std::ptrdiff_t i = 0; i < n; ++i) a[i] = t[std::uint32_t(K[i])];
        return;
    }
    Item srt[64];
    std::int32_t tc[64];
    tc[0] = 0;
    for (std::ptrdiff_t i = 0; i < n; ++i) {
        std::memcpy(&srt[i], &t[std::uint32_t(K[i])], sizeof(Item));
        if (i) tc[i] = tc[i - 1] + (((K[i] ^ K[i - 1]) >> 32) == 0);
    }
    introsort_ties<Legacy>(a, n, maxd, TieIndex{srt, tc}, 0, cx);
}

template <bool Legacy>
void introsort(word* a, std::ptrdiff_t n, std::ptrdiff_t maxd, const Ctx& cx) noexcept {
    while (n > (Legacy ? 1 : 15)) {
        if (Legacy && n <= 16) {
            small_sort<true>(a, n, maxd, cx);
            return;
        }
        if (maxd <= 0) {  // max depth limit exceeded ("gone quadratic")
            heapsort_w(a, n);
            return;
        }
        --maxd;
        const float pivot = median3(a, n);
        if (n < SKS_LARGE && all_equal(a, n, pivot)) return;  // nothing would move
        std::ptrdiff_t l, r;
        partition3(a, n, pivot, l, r, cx);  // (partition_large spots that case itself)
        introsort<Legacy>(a, l, maxd, cx);
        a += r;
        n -= r;
    }
    if (!Legacy && n > 1) stable_small(a, n);
}

template <bool Legacy>
void introsort_ties(word* a, std::ptrdiff_t n, std::ptrdiff_t maxd, const TieIndex& t, std::ptrdiff_t S,
                    const Ctx& cx) noexcept {
    while (n > (Legacy ? 1 : 15)) {
        if (!t.any(S, n)) {
            std::memcpy(a, t.sorted + S, std::size_t(n) * sizeof(word));
            return;
        }
        if (Legacy && n <= 5 && maxd >= n - 1) {
            legacy_tiny(a, n);
            return;
        }
        if (maxd <= 0) {
            heapsort_w(a, n);
            return;
        }
        --maxd;
        if (t.sorted[S].v == t.sorted[S + n - 1].v) return;  // all equal: nothing would move
        const float pivot = median3(a, n);
        std::ptrdiff_t l, r;
        partition3(a, n, pivot, l, r, cx);
        introsort_ties<Legacy>(a, l, maxd, t, S, cx);
        a += r;
        n -= r;
        S += r;
    }
    if (n > 1) {
        if (!t.any(S, n)) std::memcpy(a, t.sorted + S, std::size_t(n) * sizeof(word));
        else if (!Legacy) stable_small(a, n);
    }
}

inline std::ptrdiff_t max_depth(std::ptrdiff_t n) noexcept { return 2 * std::ptrdiff_t(std::log2(double(n))); }

constexpr std::ptrdiff_t kSmall = 64;  // up to this many items, sorting networks go first

}  // namespace detail

// scikit-learn's simultaneous_sort(values, indices, n, use_three_way_partition=True)
// (1.9), or tree._partitioner.sort (legacy, < 1.9), on (value, position) items.
// ties_likely (few distinct values, say) skips the attempt to sort small
// inputs as if their values were distinct; the result is the same either way.
inline void simultaneous_sort(Item* a, std::ptrdiff_t n, bool legacy, bool ties_likely,
                              SortScratch* scratch = nullptr) noexcept {
    if (n <= 1) return;
    detail::word* w = reinterpret_cast<detail::word*>(a);
    const std::ptrdiff_t maxd = detail::max_depth(n);
    if (n <= detail::kSmall) {
        if (!legacy && n <= 15) {
            detail::stable_small(w, n);
            return;
        }
        // The scratch starts zeroed, so the padding and slack partition_large
        // reads past its data always hold initialized words.
        detail::Scratch local;
        const detail::Ctx cx = detail::get_ctx(detail::kSmall, scratch ? scratch : &local);
        if (legacy) {
            if (ties_likely) detail::introsort<true>(w, n, maxd, cx);
            else detail::small_sort<true>(w, n, maxd, cx);
        } else {
            if (ties_likely) detail::introsort<false>(w, n, maxd, cx);
            else detail::small_sort<false>(w, n, maxd, cx);
        }
        return;
    }
    const detail::Ctx cx = detail::get_ctx(n, scratch);
    if (legacy) detail::introsort<true>(w, n, maxd, cx);
    else detail::introsort<false>(w, n, maxd, cx);
}

inline void simultaneous_sort(Item* a, std::ptrdiff_t n, bool legacy) noexcept {
    simultaneous_sort(a, n, legacy, false);
}

// The same, given the input's TieIndex (legacy selects the < 1.9 sort).
inline void simultaneous_sort_ties(Item* a, std::ptrdiff_t n, const TieIndex& t, bool legacy = false,
                                   SortScratch* scratch = nullptr) noexcept {
    if (n <= 1) return;
    if (!t.any(0, n)) {
        std::memcpy(a, t.sorted, std::size_t(n) * sizeof(Item));
        return;
    }
    detail::word* w = reinterpret_cast<detail::word*>(a);
    const std::ptrdiff_t maxd = detail::max_depth(n);
    detail::Scratch local;
    const detail::Ctx cx = detail::get_ctx(std::max(n, detail::kSmall), scratch ? scratch : &local);
    if (legacy) detail::introsort_ties<true>(w, n, maxd, t, 0, cx);
    else detail::introsort_ties<false>(w, n, maxd, t, 0, cx);
}

// The previous entry points, with their signatures and results.
inline float median3(const Item* a, std::ptrdiff_t n) noexcept {
    return detail::median3(reinterpret_cast<const detail::word*>(a), n);
}

inline void heapsort(Item* a, std::ptrdiff_t n) noexcept { detail::heapsort_w(reinterpret_cast<detail::word*>(a), n); }

inline void insertion_sort(Item* a, std::ptrdiff_t n) noexcept {
    detail::word* w = reinterpret_cast<detail::word*>(a);
    if (n <= 16) {
        if (n > 1) detail::stable_small(w, n);
        return;
    }
    for (std::ptrdiff_t i = 1; i < n; ++i) {
        const detail::word x = w[i];
        const float v = detail::fval(x);
        std::ptrdiff_t j = i;
        while (j > 0 && detail::fval(w[j - 1]) > v) {
            w[j] = w[j - 1];
            --j;
        }
        w[j] = x;
    }
}

// introsort with an explicit depth budget; cutoff 1 is the legacy sort and
// 15 the 1.9 one (any other cutoff runs the plain loop).
inline void introsort_3way(Item* a, std::ptrdiff_t n, std::ptrdiff_t maxd, int cutoff) noexcept {
    detail::word* w = reinterpret_cast<detail::word*>(a);
    if (cutoff == 1 || cutoff == 15) {
        detail::Scratch scratch;
        const detail::Ctx cx = n >= SKS_LARGE ? detail::get_ctx(n, &scratch) : detail::Ctx{};
        if (cutoff == 1) detail::introsort<true>(w, n, maxd, cx);
        else detail::introsort<false>(w, n, maxd, cx);
        return;
    }
    while (n > cutoff) {
        if (maxd <= 0) {
            heapsort(a, n);
            return;
        }
        --maxd;
        const float pivot = median3(a, n);
        std::ptrdiff_t l, r;
        detail::with_pivot(pivot, [&](auto c) { detail::partition_small(w, n, c, l, r); });
        introsort_3way(a, l, maxd, cutoff);
        a += r;
        w += r;
        n -= r;
    }
    insertion_sort(a, n);
}

inline void introsort_3way_ties(Item* a, std::ptrdiff_t n, std::ptrdiff_t maxd, const TieIndex& t,
                                std::ptrdiff_t S) noexcept {
    detail::Scratch scratch;
    const detail::Ctx cx = n >= SKS_LARGE ? detail::get_ctx(n, &scratch) : detail::Ctx{};
    detail::introsort_ties<false>(reinterpret_cast<detail::word*>(a), n, maxd, t, S, cx);
}

}  // namespace sksort

#undef SKS_UNROLL2
#undef SKS_NOVEC

// scikit-learn's find_min_max: a feature's values in sample order, the number
// of NaNs, and the smallest and largest of the rest, each the first of its
// value met. Equal extremes differ only for zeros (-0.0 == 0.0), so the
// extremes are found in any order and a zero takes the first zero's sign.
inline int gather_min_max(const float* __restrict col, const Sample* __restrict s, float* __restrict values,
                          int m, float& lo_out, float& hi_out) noexcept {
    for (int i = 0; i < m; ++i) values[i] = col[s[i].row];
    float lo = std::numeric_limits<float>::infinity(), hi = -lo;
    int nm = 0, i = 0;
#if defined(__aarch64__)
    if (m >= 8) {
        // FMINNM/FMAXNM skip NaNs; the lanes of a NaN compare count them.
        float32x4_t lo0 = vdupq_n_f32(lo), lo1 = lo0, hi0 = vdupq_n_f32(hi), hi1 = hi0;
        uint32x4_t n0 = vdupq_n_u32(0), n1 = n0;
        for (; i + 8 <= m; i += 8) {
            const float32x4_t a = vld1q_f32(values + i), b = vld1q_f32(values + i + 4);
            lo0 = vminnmq_f32(lo0, a);
            lo1 = vminnmq_f32(lo1, b);
            hi0 = vmaxnmq_f32(hi0, a);
            hi1 = vmaxnmq_f32(hi1, b);
            n0 = vsubq_u32(n0, vmvnq_u32(vceqq_f32(a, a)));
            n1 = vsubq_u32(n1, vmvnq_u32(vceqq_f32(b, b)));
        }
        lo = vminnmvq_f32(vminnmq_f32(lo0, lo1));
        hi = vmaxnmvq_f32(vmaxnmq_f32(hi0, hi1));
        nm = int(vaddvq_u32(vaddq_u32(n0, n1)));
    }
#endif
    for (; i < m; ++i) {
        const float v = values[i];
        nm += std::isnan(v);
        lo = v < lo ? v : lo;
        hi = v > hi ? v : hi;
    }
    if (lo == 0.f || hi == 0.f) {
        for (int k = 0; k < m; ++k) {
            if (values[k] == 0.f) {
                if (lo == 0.f) lo = values[k];
                if (hi == 0.f) hi = values[k];
                break;
            }
        }
    }
    lo_out = lo;
    hi_out = hi;
    return nm;
}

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

// Closed form of scikit-learn's RandomSplitter partition (partition_samples in
// tree/_partitioner.pyx, 1.7.2 / 1.8.0 / 1.9.1; partition_samples_final leaves
// the same order). With a[0, m) the input order, L/R the side each element goes
// to (NaN: L iff missing_go_to_left), nl = #L and b = (nl < m and a[nl] is R):
//
//   holes   p_1 < p_2 < ... < p_q   = positions of R in [0, nl)
//   fillers j_1 > j_2 > ... > j_q   = positions of L in [nl, m)
//   1. a left element of [0, nl) does not move;
//   2. p_r receives a[j_r];
//   3. x in [nl, m - 1) receives a[x + 1] when a[x + 1] is R (shift by one);
//   4. the other right-region slots, m - 1 > j_1 - 1 > j_2 - 1 > ... (j_r > nl),
//      receive a[p_1], a[p_2], ..., and a[nl] itself last when b.
// values (as the loop leaves them): [0, nl) hold the values of the samples now
// there; values[nl] holds the value of the sample now at nl when b and is left
// alone otherwise; values[nl + 1, m) are untouched.
//
// Realised in place as: memmove of samples[nl + 1, m) down by one slot, then
// the chain s[m-1] <- s[p_1] <- s[j_1 - 1] <- s[p_2] <- s[j_2 - 1] <- ... which
// ends with saved a[nl] (to the last gap slot when b, to p_q otherwise).
namespace gathered_partition {

constexpr int kMaxWords = 1024;  // masks of up to 65536 samples on the stack (8 KB)

// Largest float F with double(F) <= thr (thr not NaN). For every float v that is
// not NaN, double(v) <= thr exactly when v <= F (+-0 and infinities included).
inline float float_floor(double thr) noexcept {
    const float f = static_cast<float>(thr);
    std::uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    // One float toward -inf: +-0 -> -denorm_min, negative -> u + 1, positive -> u - 1.
    const std::uint32_t down = (u & 0x7fffffffu) == 0u ? 0x80000001u : (u >> 31) ? u + 1u : u - 1u;
    u = static_cast<double>(f) > thr ? down : u;
    float r;
    std::memcpy(&r, &u, sizeof r);
    return r;
}

// goes left <=> isnan(v) ? ML : double(v) <= thr, i.e. with F = float_floor(thr):
//   ML : right = v > F       (NaN > F is false: left)
//   !ML: right = !(v <= F)   (NaN <= F is false: right)
template <bool ML>
inline bool goes_right(float v, float F) noexcept {
    return ML ? (v > F) : !(v <= F);
}

inline std::uint64_t low_bits(int n) noexcept {  // n in [0, 64]
    return n >= 64 ? ~std::uint64_t(0) : (std::uint64_t(1) << n) - 1;
}

inline std::uint64_t reverse_bits(std::uint64_t x) noexcept {
#if defined(__clang__)
    return __builtin_bitreverse64(x);
#elif defined(__aarch64__)
    std::uint64_t r;
    asm("rbit %0, %1" : "=r"(r) : "r"(x));
    return r;
#else
    x = ((x >> 1) & 0x5555555555555555ull) | ((x & 0x5555555555555555ull) << 1);
    x = ((x >> 2) & 0x3333333333333333ull) | ((x & 0x3333333333333333ull) << 2);
    x = ((x >> 4) & 0x0f0f0f0f0f0f0f0full) | ((x & 0x0f0f0f0f0f0f0f0full) << 4);
    return __builtin_bswap64(x);
#endif
}

#if defined(__aarch64__)
template <bool ML>
inline uint32x4_t right_lanes(float32x4_t x, float32x4_t vf) noexcept {
    return ML ? vcgtq_f32(x, vf) : vmvnq_u32(vcleq_f32(x, vf));
}

// Bit i set iff p[i] goes right, for exactly 64 values.
template <bool ML>
inline std::uint64_t right_bits64(const float* __restrict p, float32x4_t vf) noexcept {
    uint8x16_t b[4];
    for (int k = 0; k < 4; ++k) {
        const float* q = p + 16 * k;
        const uint32x4_t c0 = right_lanes<ML>(vld1q_f32(q), vf);
        const uint32x4_t c1 = right_lanes<ML>(vld1q_f32(q + 4), vf);
        const uint32x4_t c2 = right_lanes<ML>(vld1q_f32(q + 8), vf);
        const uint32x4_t c3 = right_lanes<ML>(vld1q_f32(q + 12), vf);
        const uint16x8_t h0 = vuzp1q_u16(vreinterpretq_u16_u32(c0), vreinterpretq_u16_u32(c1));
        const uint16x8_t h1 = vuzp1q_u16(vreinterpretq_u16_u32(c2), vreinterpretq_u16_u32(c3));
        b[k] = vuzp1q_u8(vreinterpretq_u8_u16(h0), vreinterpretq_u8_u16(h1));
    }
    static const std::uint8_t kWeights[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x16_t w = vld1q_u8(kWeights);
    uint8x16_t s0 = vpaddq_u8(vandq_u8(b[0], w), vandq_u8(b[1], w));
    const uint8x16_t s1 = vpaddq_u8(vandq_u8(b[2], w), vandq_u8(b[3], w));
    s0 = vpaddq_u8(s0, s1);
    s0 = vpaddq_u8(s0, s0);
    return vgetq_lane_u64(vreinterpretq_u64_u8(s0), 0);
}

template <bool ML>
inline unsigned right_bits4(const float* __restrict p, float32x4_t vf) noexcept {
    static const std::uint32_t kWeights[4] = {1, 2, 4, 8};
    return vaddvq_u32(vandq_u32(right_lanes<ML>(vld1q_f32(p), vf), vld1q_u32(kWeights)));
}
#endif

// Bit i set iff v[i] goes right, n <= 64; reads nothing outside v[0, n).
template <bool ML>
inline std::uint64_t right_bits(const float* __restrict v, int n, float F) noexcept {
#if defined(__aarch64__)
    const float32x4_t vf = vdupq_n_f32(F);
    if (n == 64) return right_bits64<ML>(v, vf);
    if (n >= 4) {
        std::uint64_t bits = 0;
        int i = 0;
        for (; i + 4 <= n; i += 4) bits |= std::uint64_t(right_bits4<ML>(v + i, vf)) << i;
        if (i < n) bits |= std::uint64_t(right_bits4<ML>(v + n - 4, vf) >> (4 - (n - i))) << i;
        return bits;
    }
#endif
    std::uint64_t bits = 0;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (int i = 0; i < n; ++i) bits |= std::uint64_t(goes_right<ML>(v[i], F)) << i;
    return bits;
}

template <bool ML>
inline int count_right(const float* __restrict v, int m, float F) noexcept {
    int i = 0, c = 0;
#if defined(__aarch64__)
    const float32x4_t vf = vdupq_n_f32(F);
    uint32x4_t a0 = vdupq_n_u32(0), a1 = a0, a2 = a0, a3 = a0;
    for (; i + 16 <= m; i += 16) {  // subtracting an all-ones lane adds 1
        a0 = vsubq_u32(a0, right_lanes<ML>(vld1q_f32(v + i), vf));
        a1 = vsubq_u32(a1, right_lanes<ML>(vld1q_f32(v + i + 4), vf));
        a2 = vsubq_u32(a2, right_lanes<ML>(vld1q_f32(v + i + 8), vf));
        a3 = vsubq_u32(a3, right_lanes<ML>(vld1q_f32(v + i + 12), vf));
    }
    c = int(vaddvq_u32(vaddq_u32(vaddq_u32(a0, a1), vaddq_u32(a2, a3))));
#endif
    for (; i < m; ++i) c += int(goes_right<ML>(v[i], F));
    return c;
}

// m <= 28: the loop itself, replayed from the side bits. Positions strictly
// between ps and pe still hold original elements, so the next element is read
// from its original slot and its side is a bit of R; the current element
// rides in a register. Exactly m - 1 steps, nothing data-dependent to predict.
template <bool ML>
inline int partition_replay(Sample* __restrict s, float* __restrict values, int m, float F) noexcept {
    static_assert(sizeof(Sample) == 16, "16-byte samples");
    if (m == 0) return 0;
    const std::uint64_t R = right_bits<ML>(values, m, F);
#if defined(__aarch64__)
    auto* const bytes = reinterpret_cast<std::uint8_t*>(s);
    uint8x16_t cur = vld1q_u8(bytes);
#else
    Sample cur = s[0];
#endif
    float cv = values[0];
    long ps = 0, pe = m;
    std::uint64_t r = R & 1;
    for (int t = 0; t < m - 1; ++t) {  // at least two unsettled elements
        const long target = r ? pe - 1 : ps;    // where the current element settles
        const long next = r ? pe - 1 : ps + 1;  // original slot of the next current element
#if defined(__aarch64__)
        const uint8x16_t nxt = vld1q_u8(bytes + 16 * next);
        vst1q_u8(bytes + 16 * target, cur);
#else
        const Sample nxt = s[next];
        s[target] = cur;
#endif
        const float nv = values[next];
        values[ps] = r ? nv : cv;  // the loop's values[ps] = values[pe] (a no-op when left)
        ps += long(1 - r);
        pe -= long(r);
        cur = nxt;
        cv = nv;
        r = (R >> next) & 1;
    }
#if defined(__aarch64__)
    vst1q_u8(bytes + 16 * ps, cur);  // the last element settles where it is
#else
    s[ps] = cur;
#endif
    return int(ps + long(1 - r));
}

// 28 < m <= 64: one mask word; the !b ending is taken out of the loop and
// written with selects.
template <bool ML>
inline int partition_word(Sample* __restrict s, float* __restrict values, int m, float F) noexcept {
    constexpr std::uint64_t kTop = std::uint64_t(1) << 63;
    const std::uint64_t R = right_bits<ML>(values, m, F);
    const int nr = __builtin_popcountll(R);
    const int nl = m - nr;
    if (nr == 0) return m;
    const bool b = (R >> nl) & 1;
    const std::uint64_t holes = R & low_bits(nl);
    const int top = __builtin_clzll(holes | 1);  // the highest hole when !b (there is one then)
    const long p_last = b ? 0 : 63 - top;
    std::uint64_t pairs = b ? holes : holes & ~(kTop >> top);
    std::uint64_t gaps = ~R & low_bits(m) & ~low_bits(nl + 1);
    const Sample saved = s[nl];
    const float vnl = values[nl];
    const bool right_next = ((R >> nl) >> 1) & 1;  // sample nl + 1 went right (bits from m on are 0)
    for (int x = nl; x < m - 1; ++x) s[x] = s[x + 1];
    Sample* dst = s + (m - 1);
    while (pairs) {
        const int p = __builtin_ctzll(pairs);
        pairs &= pairs - 1;
        *dst = s[p];
        const int k = __builtin_clzll(gaps);  // highest gap j = 63 - k, filler now at j - 1
        gaps &= ~(kTop >> k);
        Sample* const g = s + (62 - k);
        s[p] = *g;
        values[p] = values[63 - k];
        dst = g;
    }
    // b: dst <- saved, values[nl] <- values[nl + 1] if that sample went right.
    // !b: the last hole p takes saved: dst <- s[p], s[p] <- saved, values[p] <- vnl.
    Sample scratch;
    const Sample moved = s[b ? long(nl) : p_last];
    *(b ? &scratch : dst) = moved;
    *(b ? dst : s + p_last) = saved;
    const float vv = b ? values[right_next ? nl + 1 : nl] : vnl;
    values[b ? long(nl) : p_last] = vv;
    return nl;
}

// m > 64. word(w) = right bits of [64 w, 64 w + 64) (bits from m on: anything).
template <bool ML, class Word>
__attribute__((always_inline)) inline int partition_chain(Sample* __restrict s, float* __restrict values, int m,
                                                          int nr, float F, Word word) noexcept {
    const int nl = m - nr;
    if (nr == 0) return m;
    const Sample saved = s[nl];
    const float vnl = values[nl];
    const bool b = goes_right<ML>(vnl, F);
    std::memmove(s + nl, s + nl + 1, sizeof(Sample) * std::size_t(m - nl - 1));
    Sample* dst = s + (m - 1);
    const long hw_end = (long(nl) + 63) >> 6;
    const long g_first = (long(nl) + 1) >> 6;
    const long g_last = (long(m) - 1) >> 6;
    long gw = g_last;
    std::uint64_t rg = 0;  // fillers of the current word, bit-reversed: bit k <-> position gtop - k
    long gtop = 0;         // the filler at j = gtop - k now sits at s[j - 1]; its value is values[j]
    for (long hw = 0; hw < hw_end; ++hw) {
        std::uint64_t hbits = word(hw);
        if (hw == hw_end - 1) hbits &= low_bits(nl - int(hw << 6));
        Sample* const hs = s + (hw << 6);
        float* const hv = values + (hw << 6);
        while (hbits) {
            const long kp = __builtin_ctzll(hbits);
            hbits &= hbits - 1;
            *dst = hs[kp];
            if (__builtin_expect(rg == 0, 0)) {
                while (rg == 0 && gw >= g_first) {
                    std::uint64_t bits = ~word(gw);  // left elements of [nl + 1, m)
                    const long gb = gw << 6;
                    if (gw == g_last) bits &= low_bits(m - int(gb));
                    if (gb < nl + 1) bits &= ~low_bits(nl + 1 - int(gb));
                    rg = reverse_bits(bits);
                    gtop = gb + 63;
                    --gw;
                }
                if (rg == 0) {  // !b: the last hole takes the left element saved from nl
                    hs[kp] = saved;
                    hv[kp] = vnl;
                    continue;
                }
            }
            const long j = gtop - __builtin_ctzll(rg);
            rg &= rg - 1;
            hs[kp] = s[j - 1];
            hv[kp] = values[j];
            dst = s + (j - 1);
        }
    }
    if (b) {
        *dst = saved;
        if (nl + 1 < m && goes_right<ML>(values[nl + 1], F)) values[nl] = values[nl + 1];
    }
    return nl;
}

template <bool ML>
inline int partition_large(Sample* __restrict s, float* __restrict values, int m, float F) noexcept {
    if (m <= kMaxWords * 64) {  // masks once, kept on the stack
        std::uint64_t words[kMaxWords];
        int nr = 0;
        for (int w = 0; w * 64 < m; ++w) {
            const int n = std::min(64, m - w * 64);
            words[w] = right_bits<ML>(values + w * 64, n, F);
            nr += __builtin_popcountll(words[w]);
        }
        return partition_chain<ML>(s, values, m, nr, F, [&words](long w) { return words[w]; });
    }
    const int nr = count_right<ML>(values, m, F);  // larger nodes recompute the masks
    return partition_chain<ML>(s, values, m, nr, F, [values, m, F](long w) {
        const long b = w << 6;
        return right_bits<ML>(values + b, int(std::min<long>(64, m - b)), F);
    });
}

template <bool ML>
inline int partition(Sample* __restrict s, float* __restrict values, int m, float F) noexcept {
    if (m <= 28) return partition_replay<ML>(s, values, m, F);
    if (m <= 64) return partition_word<ML>(s, values, m, F);
    return partition_large<ML>(s, values, m, F);
}

}  // namespace gathered_partition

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
        unit_w_ = true;
        if (!grouped) {
            Sample* root = ws_.bank[0].data();
            const bool single = ds_.outputs == 1 && !reg_;  // regression rows carry no class
            for (int r = 0; r < n; ++r) {
                const double w = weights[r];
                total_w_ += w;
                integral = integral && w == std::floor(w);
                unit_w_ = unit_w_ && (w == 0. || w == 1.);
                if (w != 0.) {
                    if (ds_.sparse) ws_.slot[std::size_t(r)] = size;
                    root[size++] = {r, single ? ds_.lab[std::size_t(r)] : 0, w};
                }
            }
        }
        // Integer weights keep every class sum an exact integer, so cheap exact
        // bounds can rule out candidates before the exact sklearn arithmetic.
        screen_ = !reg_ && integral && total_w_ < 9.0e15 &&
                  (crit_.criterion == kGini || (xlogx_ && total_w_ < double(xlogx_size_)));
        // Fractional weights round, so sums must follow scikit-learn's sample
        // order, including the version-specific handling of missing values.
        // Regression sums of w * y round as well, unless the caller has checked
        // that every one is exact or the user gave up exact parity
        // (ds_.order_free). Presorted lists keep this mode's in-place samples
        // array but read the node's order from the lists. Sparse regression
        // keeps this mode in any case: on the sparse regression benchmark its
        // ordered search measured faster than the order-free search over
        // value-sorted columns that sparse classifiers use.
        if (reg_) faithful_ = !ds_.order_free || ds_.presort || ds_.sparse || p_.faithful > 0;
        else faithful_ = p_.faithful >= 0 && (p_.faithful > 0 || !integral || total_w_ >= 9.0e15);
        if (ds_.random_splitter) {
            // The sparse extractor swaps rows in place. The legacy dense NaN
            // range scan also depends on the order left by previous candidates.
            faithful_ = faithful_ || ds_.sparse || (ds_.any_nan && p_.legacy_splitter);
            if (ds_.bins.qcol) ws_.byte_vals.resize(std::size_t(n));
            else if (!ds_.sparse) ws_.vals.resize(std::size_t(n));
            screen_ = false;
        }
        if (faithful_) screen_ = false;
        node_sums_ = !faithful_ && reg_;
        presort_ = faithful_ && reg_ && ds_.presort && !grouped && size > 0;
        if (presort_) init_lists(weights, size);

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
            if (presort_) {
                node_begin_ = fr.begin;
                pending_list_ = -1;
                const std::uint64_t* ties = ws_.frame_ties.data() + frame_at * tie_words_;
                std::copy(ties, ties + tie_words_, ws_.node_ties.begin());
            }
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
                wt = node_sums_ ? node_totals_stored(src, m, t) : node_totals(src, m, t);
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
                if (presort_) settle_order(src, m);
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
                if (presort_) partition_lists(src, m, best.n_left, frame_at, known, fr.depth + 1, il, ir);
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
    static constexpr int kRegisterOutputs = 8;
    bool faithful_ = false;
    // Regression: targets are real values, and the current node's sum of
    // w * y * y is kept for its children's impurities.
    bool reg_ = false;
    double sq_total_ = 0.;
    // Order-free regression outside the faithful mode: each node stores its
    // w * y and w contiguously while it sums its totals (ws_.node_wy,
    // ws_.node_w, in the order of its samples, which nothing permutes until
    // the partition), so candidates read them instead of gathering targets
    // row by row.
    bool node_sums_ = false;
    bool unit_w_ = false;  // every row of the tree weighs 0 or 1
    int node_m_ = 0;       // samples of the node whose sums are stored
    // Presorted lists (order-keeping dense regression, best splitter).
    bool presort_ = false;
    int list_n_ = 0;            // rows of the tree, the length of every feature's segment
    int node_begin_ = 0;        // the node's range start in every segment
    int pending_list_ = -1;     // feature whose list holds the node's order, not yet copied to the samples
    std::size_t tie_words_ = 0;
    const double* tree_w_ = nullptr;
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
        if (reg_) {  // order-free regression: sums of w * y per output
            add_target(s, l, wl);
            return;
        }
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
            if (faithful_) {
                ws_.sorted_rows.clear();
                prepare_sparse_rows(src, m, n_known);
            }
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
        if (reg_) {
            add_target(s, l, wl);
            return;
        }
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

    // Criterion.reset() then update(nl) for regression with up to
    // kRegisterOutputs outputs, with the sums in registers: forward over
    // [0, nl), or reverse_reset and subtract from the end down to nl when that
    // walk is shorter. K is the output count, or 0 for any.
    template <int K>
    void update_registers(const Sample* __restrict s, int m, int nl, double wt, double* __restrict l,
                          double& wl) const noexcept {
        const int outs = K ? K : ds_.outputs;
        const double* __restrict y = ds_.target;
        double sl[kRegisterOutputs];
        double w;
        if (nl <= m - nl) {
            for (int o = 0; o < outs; ++o) sl[o] = 0.;
            w = 0.;
            for (int k = 0; k < nl; ++k) {
                const double wk = s[k].w;
                const double* __restrict yr = y + std::size_t(s[k].row) * std::size_t(outs);
                for (int o = 0; o < outs; ++o) sl[o] = std::fma(wk, yr[o], sl[o]);
                w += wk;
            }
        } else {
            for (int o = 0; o < outs; ++o) sl[o] = ws_.t[std::size_t(o)];
            w = wt;
            for (int k = m - 1; k >= nl; --k) {
                const double wk = s[k].w;
                const double* __restrict yr = y + std::size_t(s[k].row) * std::size_t(outs);
                for (int o = 0; o < outs; ++o) sl[o] = std::fma(-wk, yr[o], sl[o]);
                w -= wk;
            }
        }
        for (int o = 0; o < outs; ++o) l[o] = sl[o];
        wl = w;
    }

    // ExtraTrees draws one threshold per nonconstant feature, interleaving
    // those draws with the feature draws. A rejected split still consumes
    // its draws and, when weights can round, changes the sample order.
    bool evaluate_random(int f, Sample* s, int m, double wt, int begin, Best& best) {
        if (ds_.bins.qcol) return evaluate_random_bins(f, s, m, wt, best);
        if (m == 2 && faithful_ && reg_ && ds_.outputs <= kRegisterOutputs && !ds_.sparse &&
            !(p_.legacy_splitter && ds_.has_nan[f])) {
            // A third of ExtraTrees candidates split two samples. Without
            // missing values the steps below reduce to these, with the same
            // draws, sample order and sums.
            if (ds_.constant[f]) return false;
            const float* col = ds_.col(f);
            const float v0 = col[s[0].row], v1 = col[s[1].row];
            if (v0 == v0 && v1 == v1) {
                const float lo = v1 < v0 ? v1 : v0, hi = v1 > v0 ? v1 : v0;
                if (hi <= lo + ds_.tolerance()) return false;
                const double threshold = random_threshold(lo, hi);
                const bool l0 = double(v0) <= threshold, l1 = double(v1) <= threshold;
                // The two-pointer partition swaps the pair unless the first
                // sample goes left.
                if (!l0) std::swap(s[0], s[1]);
                const int nl = int(l0) + int(l1);
                if (nl < p_.min_leaf || 2 - nl < p_.min_leaf) return true;
                // One sample on the left: update(1) runs forward over it.
                const int outs = ds_.outputs;
                const double* __restrict yr = ds_.target + std::size_t(s[0].row) * std::size_t(outs);
                for (int o = 0; o < outs; ++o) ws_.l[std::size_t(o)] = std::fma(s[0].w, yr[o], 0.);
                score_random(f, threshold, 2, 1, 0, false, s[0].w, wt, best);
                return true;
            }
        }
        if (m == 2 && node_sums_) {
            // The order-free counterpart, with the same draws: the threshold
            // falls in [lo, hi), so the smaller value goes left.
            if (ds_.constant[f]) return false;
            const float* col = ds_.col(f);
            const float v0 = col[s[0].row], v1 = col[s[1].row];
            if (v0 == v0 && v1 == v1) {
                const float lo = v1 < v0 ? v1 : v0, hi = v1 > v0 ? v1 : v0;
                if (hi <= lo + ds_.tolerance()) return false;
                const double threshold = random_threshold(lo, hi);
                if (1 < p_.min_leaf) return true;
                const int left = v1 < v0 ? 1 : 0;
                for (int o = 0; o < ds_.outputs; ++o) ws_.l[std::size_t(o)] = ws_.node_wy[std::size_t(2 * o + left)];
                score_random(f, threshold, 2, 1, 0, false, ws_.node_w[std::size_t(left)], wt, best);
                return true;
            }
        }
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
                gathered = true;
                nm = gather_min_max(col, s, ws_.vals.data(), m, lo, hi);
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
        if (node_sums_) {
            // Order-free regression: masked sums over the node's stored w * y.
            nl = node_left(ws_.vals.data(), m, threshold, ml, l, wl);
        } else if (!faithful_) {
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
        } else if (faithful_ && reg_ && ds_.outputs <= kRegisterOutputs) {
            switch (ds_.outputs) {
                case 1: update_registers<1>(s, m, nl, wt, l, wl); break;
                case 2: update_registers<2>(s, m, nl, wt, l, wl); break;
                case 3: update_registers<3>(s, m, nl, wt, l, wl); break;
                default: update_registers<0>(s, m, nl, wt, l, wl); break;
            }
        } else if (faithful_) {
            int prev = 0;
            update_faithful(s, m, prev, nl, l, wl, wt);
        }
        score_random(f, threshold, m, nl, nm, ml, wl, wt, best);
        return true;
    }

    // Fill the tree's presorted lists from the dataset's: keep the rows the tree
    // weighs, in value order, and flag the features with tied values.
    void init_lists(const double* __restrict weights, int size) {
        const int n = ds_.n, d = ds_.d;
        list_n_ = size;
        tree_w_ = weights;
        tie_words_ = (std::size_t(d) + 63u) / 64u;
        ws_.lists.resize(std::size_t(d) * std::size_t(size));
        ws_.lists_tmp.resize(std::size_t(size));
        ws_.goes_left.resize(std::size_t(n));
        ws_.pos_of_row.resize(std::size_t(n));

        ws_.node_ties.assign(tie_words_, 0u);
        if (ws_.frame_ties.size() < 2u * tie_words_) ws_.frame_ties.resize(2u * tie_words_);
        std::fill(ws_.frame_ties.begin(), ws_.frame_ties.begin() + std::ptrdiff_t(tie_words_), 0u);
        for (int f = 0; f < d; ++f) {
            if (!ds_.listed[std::size_t(f)]) continue;
            const VItem* __restrict src = ds_.presorted.data() + std::size_t(f) * std::size_t(n);
            VItem* __restrict dst = ws_.lists.data() + std::size_t(f) * std::size_t(size);
            int k = 0;
            bool tie = false;
            for (int i = 0; i < n; ++i) {
                const VItem e = src[i];
                if (weights[e.pos] == 0.) continue;
                tie = tie || (k > 0 && e.v == dst[k - 1].v);  // NaN never compares equal
                dst[k++] = e;
            }
            if (tie) ws_.frame_ties[std::size_t(f) >> 6] |= std::uint64_t(1) << (f & 63);
        }
    }

    // scikit-learn sorts the node's samples by f with an unstable sort. When the
    // node holds no missing value and no two equal values of f, every sort gives
    // the one ascending order, which the presorted list already holds.
    // Missing values sit at the end of the list, and only their order needs
    // scikit-learn's swaps (see evaluate_faithful).
    bool list_order(int f) const noexcept {
        if (!ds_.listed[std::size_t(f)]) return false;
        return ds_.order_free || !((ws_.node_ties[std::size_t(f) >> 6] >> (f & 63)) & 1u);
    }

    // The samples and values of a node sorted by f, read from its presorted list
    // (its first m entries: the non-missing ones when missing values follow).
    void fill_from_list(int f, Sample* __restrict s, VItem* __restrict items, int m) const noexcept {
        const VItem* __restrict seg = ws_.lists.data() + std::size_t(f) * std::size_t(list_n_) + node_begin_;
        const double* __restrict w = tree_w_;
        for (int i = 0; i < m; ++i) {
            const VItem e = seg[i];
            s[i] = {e.pos, 0, w[e.pos]};
            items[i] = {e.v, std::int32_t(i)};
        }
    }

    // Write the node's order to the samples if a list still holds it.
    void settle_order(Sample* __restrict s, int m) noexcept {
        if (pending_list_ < 0) return;
        const VItem* __restrict seg = ws_.lists.data() + std::size_t(pending_list_) * std::size_t(list_n_) + node_begin_;
        const double* __restrict w = tree_w_;
        for (int i = 0; i < m; ++i) s[i] = {seg[i].pos, 0, w[seg[i].pos]};
        pending_list_ = -1;
    }

    // Split every feature's list segment stably into the children (left rows
    // first, as `part` holds them) and record which features keep tied values.
    // Features known constant below this node are never read again.
    void partition_lists(const Sample* part, int m, int nl, std::size_t frame_at, int known, int child_depth,
                         double left_impurity, double right_impurity) {
        // Every popped frame reads its slot, so both children's slots exist
        // even when they will be leaves and their lists are left as they are.
        if (ws_.frame_ties.size() < (frame_at + 2u) * tie_words_) ws_.frame_ties.resize((frame_at + 2u) * tie_words_);
        std::uint64_t* right_ties = ws_.frame_ties.data() + frame_at * tie_words_;
        std::uint64_t* left_ties = right_ties + tie_words_;
        std::fill(right_ties, right_ties + 2u * tie_words_, 0u);
        // A child can split only if no size, depth or purity rule makes it a
        // leaf (the build loop's tests; the weight rule depends on its own sums).
        auto can_split = [&](int size, double impurity) {
            return child_depth < p_.max_depth && size >= p_.min_split && size / 2 >= p_.min_leaf && impurity > eps;
        };
        if (!can_split(nl, left_impurity) && !can_split(m - nl, right_impurity)) return;
        std::uint8_t* __restrict left = ws_.goes_left.data();
        for (int i = 0; i < nl; ++i) left[part[i].row] = 1u;
        for (int i = nl; i < m; ++i) left[part[i].row] = 0u;
        VItem* __restrict tmp = ws_.lists_tmp.data();
        const std::int32_t* features = ws_.features.data();
        for (int j = known; j < ds_.d; ++j) {
            const int f = features[j];
            if (!ds_.listed[std::size_t(f)]) continue;
            const std::uint64_t bit = std::uint64_t(1) << (f & 63);
            const std::size_t word = std::size_t(f) >> 6;
            VItem* __restrict seg = ws_.lists.data() + std::size_t(f) * std::size_t(list_n_) + node_begin_;
            if (!(ws_.node_ties[word] & bit)) {
                // No ties in the node: none in either child.
                int a = 0, b = 0;
                for (int i = 0; i < m; ++i) {
                    const VItem e = seg[i];
                    const bool go = left[e.pos] != 0u;
                    seg[a] = e;
                    tmp[b] = e;
                    a += go;
                    b += !go;
                }
                std::memcpy(seg + a, tmp, std::size_t(b) * sizeof(VItem));
                continue;
            }
            int a = 0, b = 0;
            bool tie_l = false, tie_r = false;
            float last_l = std::numeric_limits<float>::quiet_NaN(), last_r = last_l;
            for (int i = 0; i < m; ++i) {
                const VItem e = seg[i];
                if (left[e.pos]) {
                    tie_l = tie_l || e.v == last_l;
                    last_l = e.v;
                    seg[a++] = e;
                } else {
                    tie_r = tie_r || e.v == last_r;
                    last_r = e.v;
                    tmp[b++] = e;
                }
            }
            std::memcpy(seg + a, tmp, std::size_t(b) * sizeof(VItem));
            if (tie_l) left_ties[word] |= bit;
            if (tie_r) right_ties[word] |= bit;
        }
    }

    // Proxy of the candidate whose left child currently holds ws_.l.
    inline double candidate_proxy(double wl, double wr) const noexcept {
        return reg_ ? crit_.mse_proxy(ws_.l.data(), ws_.t.data(), wl, wr)
                    : crit_.proxy(ws_.l.data(), ws_.t.data(), wl, wr);
    }

    // node_totals (the same sums, bit for bit) that also stores the node's
    // w * y per output and w in the order of its samples, for node_sums_.
    double node_totals_stored(const Sample* __restrict s, int m, double* __restrict t) {
        const int outs = ds_.outputs;
        const std::size_t size = std::size_t(m) * std::size_t(outs);
        if (ws_.node_wy.size() < size) ws_.node_wy.resize(size);
        if (ws_.node_w.size() < std::size_t(m)) ws_.node_w.resize(std::size_t(m));
        double* __restrict wy = ws_.node_wy.data();
        double* __restrict w = ws_.node_w.data();
        const double* __restrict y = ds_.target;
        std::fill_n(t, outs, 0.);
        double sq = 0., wt = 0.;
        for (int i = 0; i < m; ++i) {
            const double wi = s[i].w;
            const double* __restrict yr = y + std::size_t(s[i].row) * std::size_t(outs);
            w[i] = wi;
            for (int o = 0; o < outs; ++o) {
                const double p = wi * yr[o];
                wy[std::size_t(o) * std::size_t(m) + std::size_t(i)] = p;
                t[o] += p;
                sq = std::fma(p, yr[o], sq);
            }
            wt += wi;
        }
        sq_total_ = sq;
        node_m_ = m;
        return wt;
    }

    // scan() and consider() for order-free regression on a node without
    // missing values, items sorted by value, with the left child's sums in
    // registers read from the node sums: the same candidates, checks and
    // proxy arithmetic. K is the output count, or 0 for any up to
    // kRegisterOutputs.
    template <int K>
    void scan_node_sorted(int f, const VItem* __restrict items, int m, double wt, Best& best) noexcept {
        const int outs = K ? K : ds_.outputs;
        const double* __restrict wy = ws_.node_wy.data();
        const double* __restrict w = ws_.node_w.data();
        const std::size_t stride = std::size_t(node_m_);
        const float tol = ds_.tolerance();
        const int min_leaf = p_.min_leaf;
        const double mwl = p_.min_weight_leaf;
        double total[kRegisterOutputs], sl[kRegisterOutputs];
        for (int o = 0; o < outs; ++o) {
            total[o] = ws_.t[std::size_t(o)];
            sl[o] = 0.;
        }
        double wl = 0., best_proxy = best.proxy;
        int best_p = -1;
        for (int p = 1; p < m; ++p) {
            const std::size_t q = std::size_t(items[p - 1].pos);
            for (int o = 0; o < outs; ++o) sl[o] += wy[std::size_t(o) * stride + q];
            wl += w[q];
            if (items[p].v <= items[p - 1].v + tol) continue;
            if (p < min_leaf) continue;
            if (m - p < min_leaf) break;
            if (wl < mwl) continue;
            const double wr = wt - wl;
            if (wr < mwl) break;
            double pl = 0., pr = 0.;
            for (int o = 0; o < outs; ++o) {
                const double sr = total[o] - sl[o];
                pl = std::fma(sl[o], sl[o], pl);
                pr = std::fma(sr, sr, pr);
            }
            const double sc = pl / wl + pr / wr;
            if (sc > best_proxy) {
                best_proxy = sc;
                best_p = p;
            }
        }
        if (best_p >= 0) {
            best.proxy = best_proxy;
            best.feature = f;
            best.threshold = double(items[best_p - 1].v) / 2. + double(items[best_p].v) / 2.;
            best.missing_left = best_p > m - best_p;
            best.n_left = best_p;
            best.n_missing = 0;
        }
    }

    // Move the node's sample at position p to the left child (node sums).
    inline void add_node(int p, double* __restrict l, double& wl) const noexcept {
        const double* __restrict wy = ws_.node_wy.data() + p;
        for (int o = 0; o < ds_.outputs; ++o) l[o] += wy[std::size_t(o) * std::size_t(node_m_)];
        wl += ws_.node_w[std::size_t(p)];
    }

#if defined(__aarch64__)
    // Lanes of x that a threshold F sends left: NaN iff ML, otherwise x <= F.
    template <bool ML>
    static inline uint32x4_t left_lanes(float32x4_t x, float32x4_t vf) noexcept {
        return ML ? vmvnq_u32(vcgtq_f32(x, vf)) : vcleq_f32(x, vf);
    }
    static inline float64x2_t masked_load(const double* p, uint64x2_t mask) noexcept {
        return vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(vld1q_f64(p)), mask));
    }
#endif

    // Order-free regression: the sums of w * y per output and of w over the
    // node's samples that F sends left, from the node sums and the feature's
    // values in sample order, with comparison masks instead of branches.
    // Returns the number of left samples. K is the output count (at most
    // kRegisterOutputs), or 0 for any up to that.
    template <bool ML, bool UNIT, int K>
    int node_left_sums(const float* __restrict values, int m, float F, double* __restrict sums,
                       double& weight) const noexcept {
        const int outs = K ? K : ds_.outputs;
        const double* __restrict wy = ws_.node_wy.data();
        const double* __restrict w = ws_.node_w.data();
        double acc[kRegisterOutputs];
        for (int o = 0; o < outs; ++o) acc[o] = 0.;
        double wl = 0.;
        int n = 0, i = 0;
#if defined(__aarch64__)
        {
            const float32x4_t vf = vdupq_n_f32(F);
            const float64x2_t zero = vdupq_n_f64(0.);
            float64x2_t a0[kRegisterOutputs], a1[kRegisterOutputs];
            for (int o = 0; o < outs; ++o) a0[o] = a1[o] = zero;
            float64x2_t w0 = zero, w1 = zero;
            uint32x4_t count = vdupq_n_u32(0);
            for (; i + 4 <= m; i += 4) {
                const uint32x4_t left = left_lanes<ML>(vld1q_f32(values + i), vf);
                count = vsubq_u32(count, left);
                const uint64x2_t lo = vreinterpretq_u64_u32(vzip1q_u32(left, left));
                const uint64x2_t hi = vreinterpretq_u64_u32(vzip2q_u32(left, left));
                for (int o = 0; o < outs; ++o) {
                    const double* p = wy + std::size_t(o) * std::size_t(m) + std::size_t(i);
                    a0[o] = vaddq_f64(a0[o], masked_load(p, lo));
                    a1[o] = vaddq_f64(a1[o], masked_load(p + 2, hi));
                }
                if (!UNIT) {
                    w0 = vaddq_f64(w0, masked_load(w + i, lo));
                    w1 = vaddq_f64(w1, masked_load(w + i + 2, hi));
                }
            }
            for (int o = 0; o < outs; ++o) acc[o] = vaddvq_f64(vaddq_f64(a0[o], a1[o]));
            if (!UNIT) wl = vaddvq_f64(vaddq_f64(w0, w1));
            n = int(vaddvq_u32(count));
        }
#endif
        for (; i < m; ++i) {
            const float v = values[i];
            if ((v != v) ? !ML : !(v <= F)) continue;
            for (int o = 0; o < outs; ++o) acc[o] += wy[std::size_t(o) * std::size_t(m) + std::size_t(i)];
            if (!UNIT) wl += w[i];
            ++n;
        }
        for (int o = 0; o < outs; ++o) sums[o] = acc[o];
        weight = UNIT ? double(n) : wl;
        return n;
    }

    template <int K>
    int node_left_k(const float* values, int m, float F, bool ml, double* sums, double& weight) const noexcept {
        if (ml) return unit_w_ ? node_left_sums<true, true, K>(values, m, F, sums, weight)
                               : node_left_sums<true, false, K>(values, m, F, sums, weight);
        return unit_w_ ? node_left_sums<false, true, K>(values, m, F, sums, weight)
                       : node_left_sums<false, false, K>(values, m, F, sums, weight);
    }

    // node_left_sums for a random threshold: double(v) <= thr exactly when
    // v <= float_floor(thr). Exact sums give the same bits in any order;
    // rounded ones match scikit-learn's to within rounding.
    int node_left(const float* values, int m, double thr, bool ml, double* sums, double& weight) const noexcept {
        if (thr == thr && ds_.outputs <= kRegisterOutputs) {
            const float F = gathered_partition::float_floor(thr);
            switch (ds_.outputs) {
                case 1: return node_left_k<1>(values, m, F, ml, sums, weight);
                case 2: return node_left_k<2>(values, m, F, ml, sums, weight);
                case 3: return node_left_k<3>(values, m, F, ml, sums, weight);
                default: return node_left_k<0>(values, m, F, ml, sums, weight);
            }
        }
        int n = 0;
        weight = 0.;
        for (int i = 0; i < m; ++i) {
            const float v = values[i];
            if ((v != v) ? ml : double(v) <= thr) {
                add_node(i, sums, weight);
                ++n;
            }
        }
        return n;
    }

    inline void consider(int f, double v0, double v1, bool inf_threshold, bool pass_left, int nl, int nm,
                         int m, double wl, double wt, Best& best) {
        const double wr = wt - wl;
        double sc;
        if (reg_) {
            // Double-precision division is pipelined on Apple cores, so the
            // proxy is cheaper computed directly than screened first.
            sc = crit_.mse_proxy(ws_.l.data(), ws_.t.data(), wl, wr);
        } else {
            sc = candidate_proxy(wl, wr);
        }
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
        if (faithful_ && presort_ && ds_.order_free) {
            // Without scikit-learn's order, constant features need no sort,
            // and few-valued ones are cheapest as histograms.
            if (ds_.constant[std::size_t(f)]) return false;
            const int u = ds_.n_codes[std::size_t(f)];
            if (u > 0 && std::size_t(u) * std::size_t(ds_.kt + 2) <= 4u * std::size_t(m))
                return evaluate_hist(f, src, m, wt, best);
        }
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
        if (reg_) sort_any_order(f, items, nn);
        else sort_vitems(items, ws_.tmp.data(), nn);
        if (node_sums_ && nm == 0 && ds_.outputs <= kRegisterOutputs) {
            switch (ds_.outputs) {
                case 1: scan_node_sorted<1>(f, items, m, wt, best); break;
                case 2: scan_node_sorted<2>(f, items, m, wt, best); break;
                case 3: scan_node_sorted<3>(f, items, m, wt, best); break;
                default: scan_node_sorted<0>(f, items, m, wt, best); break;
            }
            return true;
        }

        double* __restrict l = ws_.l.data();
        auto value_at = [items](int i) noexcept { return items[i].v; };
        auto add = [this, items, src, l](int i, double& wl) noexcept {
            if (node_sums_) add_node(items[i].pos, l, wl);
            else add_left(src[items[i].pos], l, wl);
            return 1;
        };
        std::fill(ws_.l.begin(), ws_.l.end(), 0.);
        fast_init();
        scan(f, nn, value_at, add, m, nm, wt, false, 0, 0., nm > 0 && !p_.legacy_splitter, best);
        if (nm > 0) {
            std::fill(ws_.m.begin(), ws_.m.end(), 0.);
            double wm = 0.;
            for (int idx : ws_.miss) {
                if (node_sums_) add_node(idx, ws_.m.data(), wm);
                else add_sample(src[idx], ws_.m.data(), wm);
            }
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
        if (node_sums_) {
            // Order-free regression: each code's sums of the node's w * y.
            const double* __restrict wy = ws_.node_wy.data();
            const double* __restrict w = ws_.node_w.data();
            for (int i = 0; i < m; ++i) {
                const std::uint8_t c = code[src[i].row];
                const bool missing = nan && c == kNanCode;
                double* __restrict h = missing ? mis : hist + std::size_t(c) * std::size_t(kt);
                for (int o = 0; o < outs; ++o) h[o] += wy[std::size_t(o) * std::size_t(m) + std::size_t(i)];
                if (missing) {
                    wm += w[i];
                    ++nm;
                    continue;
                }
                hw[c] += w[i];
                ++hn[c];
            }
        } else if (reg_) {
            // Order-free regression: each code's sums of w * y per output.
            const double* __restrict target = ds_.target;
            for (int i = 0; i < m; ++i) {
                const std::int32_t row = src[i].row;
                const std::uint8_t c = code[row];
                const double w = src[i].w;
                const double* __restrict yr = target + std::size_t(row) * std::size_t(outs);
                double* __restrict h = (nan && c == kNanCode) ? mis : hist + std::size_t(c) * std::size_t(kt);
                for (int o = 0; o < outs; ++o) h[o] = std::fma(w, yr[o], h[o]);
                if (nan && c == kNanCode) {
                    wm += w;
                    ++nm;
                    continue;
                }
                hw[c] += w;
                ++hn[c];
            }
        } else {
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

    // Order-keeping counterpart of prepare_sparse_node: lists of each feature's
    // nonzeros in the node in ascending row order, the order in which
    // scikit-learn's extract_nnz visits them (both of its methods), so the
    // swaps it makes follow unchanged. Items hold {value, row}.
    void prepare_sparse_rows(const Sample* src, int m, int n_known) {
        lists_ = false;
        if (ds_.csr_ptr.empty()) return;
        const int d = ds_.d;
        const int unknown = d - n_known;
        if (unknown <= 0) return;
        const double stored = double(ds_.csr_ptr[std::size_t(ds_.n)]);
        const double rows_entries = double(m) * stored / double(ds_.n);
        const double col = std::min(ds_.avg_col_nnz, 2. * double(m) * std::log2(ds_.avg_col_nnz + 1.));
        const double active = std::max(1. - std::exp(-rows_entries / double(d)), 1. / double(unknown));
        const double evaluations = std::min(double(unknown), double(p_.max_features) / active);
        if (2. * rows_entries + double(m) * std::log2(double(m) + 1.) > evaluations * col) return;

        auto& rows = ws_.sorted_rows;
        rows.resize(std::size_t(m));
        for (int i = 0; i < m; ++i) rows[std::size_t(i)] = src[i].row;
        std::sort(rows.begin(), rows.end());
        if (++ws_.epoch == 0) {
            std::fill(ws_.stamp.begin(), ws_.stamp.end(), 0u);
            ws_.epoch = 1;
        }
        const std::uint32_t ep = ws_.epoch;
        const std::int64_t* __restrict cp = ds_.csr_ptr.data();
        std::int64_t total = 0;
        for (int i = 0; i < m; ++i) total += cp[rows[std::size_t(i)] + 1] - cp[rows[std::size_t(i)]];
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
        // Prepending in descending row order leaves every list ascending.
        for (int i = m - 1; i >= 0; --i) {
            const std::int32_t r = rows[std::size_t(i)];
            for (std::int64_t k = cp[r]; k < cp[r + 1]; ++k) {
                const SpEntry x = csr[k];
                const std::int32_t f = x.at;
                next[e] = (stamp[f] == ep) ? head[f] : -1;
                stamp[f] = ep;
                head[f] = e;
                item[e] = {x.v, r};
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

    // Sort items[0, n) ascending where the order of tied values does not
    // matter (order-free regression): below about 300 items scikit-learn's
    // sort replica is faster than the radix sort's fixed cost.
    void sort_any_order(int f, VItem* items, int n) {
        if (n <= 256) {
            const int codes = ds_.n_codes[std::size_t(f)];
            const bool ties_likely = codes > 0 && std::int64_t(n) * (n - 1) > 2 * std::int64_t(codes);
            sksort::simultaneous_sort(items, n, p_.legacy_splitter, ties_likely, &ws_.sort_scratch);
            return;
        }
        if (int(ws_.tmp.size()) < n) ws_.tmp.resize(std::size_t(n));
        sort_vitems(items, ws_.tmp.data(), n);
    }

    // Leave items[0, n) in the order sklearn's simultaneous_sort would. Distinct
    // values have exactly one ascending order, which any sort finds, so a radix
    // sort serves unless two values compare equal (-0.0 == 0.0 included). Only
    // the introsort's history orders tied values, so it then runs on the
    // original input, copying from the radix result every subarray it reaches
    // that holds no tie.
    // A listed feature whose node values tie (no missing values): scikit-learn's
    // sort orders the tied rows by its history, so replay it, but take the
    // sorted reference (which runs hold no tie) from the list instead of
    // sorting the node again.
    bool evaluate_tied_list(int f, Sample* __restrict s, const VItem* __restrict seg, int m, double wt, Best& best) {
        VItem* items = ws_.items.data();
        std::int32_t* __restrict at = ws_.pos_of_row.data();
        for (int i = 0; i < m; ++i) at[s[i].row] = i;
        // The node's values in its current order, and the list's order in positions.
        for (int k = 0; k < m; ++k) {
            const int i = at[seg[k].pos];
            items[i] = {seg[k].v, std::int32_t(i)};
        }
        if (int(ws_.orig.size()) < m) ws_.orig.resize(std::size_t(m));
        if (int(ws_.ties.size()) < m) ws_.ties.resize(std::size_t(m));
        VItem* __restrict sorted = ws_.orig.data();
        std::int32_t* __restrict ties = ws_.ties.data();
        sorted[0] = {seg[0].v, at[seg[0].pos]};
        ties[0] = 0;
        for (int k = 1; k < m; ++k) {
            sorted[k] = {seg[k].v, at[seg[k].pos]};
            ties[k] = ties[k - 1] + (seg[k].v == seg[k - 1].v ? 1 : 0);
        }
        sksort::simultaneous_sort_ties(items, m, sksort::TieIndex{sorted, ties}, p_.legacy_splitter, &ws_.sort_scratch);
        Sample* scratch = ws_.bank[1].data();
        for (int i = 0; i < m; ++i) scratch[i] = s[items[i].pos];
        std::memcpy(s, scratch, std::size_t(m) * sizeof(Sample));
        if (items[m - 1].v <= items[0].v + ds_.tolerance()) return false;
        return faithful_scan(f, s, m, m, 0, wt, best);
    }

    void sort_like_sklearn(int f, VItem* items, int n) {
        if (ds_.order_free) {
            sort_any_order(f, items, n);
            return;
        }
        const int codes = ds_.n_codes[std::size_t(f)];
        if (n <= 256 || (codes > 0 && n > codes)) {  // small, or ties certain
            // Below about 300 items the replica itself is faster than the radix
            // sort's fixed cost. Few distinct values make ties likely (about
            // n^2 / (2 codes) pairs).
            const bool ties_likely = codes > 0 && std::int64_t(n) * (n - 1) > 2 * std::int64_t(codes);
            sksort::simultaneous_sort(items, n, p_.legacy_splitter, ties_likely, &ws_.sort_scratch);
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
        sksort::simultaneous_sort_ties(items, n, sksort::TieIndex{sorted, ties}, p_.legacy_splitter, &ws_.sort_scratch);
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
        if (lists_) {
            // The node's nonzeros of f, in ascending row order.
            if (ws_.stamp[std::size_t(f)] != ws_.epoch) return {neg, pos};
            const std::int32_t* __restrict next = ws_.list_next.data();
            const VItem* __restrict item = ws_.list_item.data();
            for (std::int32_t e = ws_.list_head[std::size_t(f)]; e >= 0; e = next[e]) {
                const VItem it = item[e];
                const int i = ws_.slot[it.pos] - begin;
                const int dest = it.v < 0.f ? neg++ : --pos;
                swap_sparse(s, begin, i, dest);
                ws_.items[dest] = {it.v, dest};
            }
            return {neg, pos};
        }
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
            sksort::simultaneous_sort(items + a, b - a, p_.legacy_splitter, false, &ws_.sort_scratch);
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
        if (presort_ && list_order(f)) {
            const VItem* seg = ws_.lists.data() + std::size_t(f) * std::size_t(list_n_) + node_begin_;
            if (seg[m - 1].v == seg[m - 1].v) {
                // scikit-learn's samples now follow f's list; write them out
                // only when something reads them.
                pending_list_ = f;
                if (seg[m - 1].v <= seg[0].v + ds_.tolerance()) return false;
                switch (ds_.outputs) {
                case 1: return scan_list<1>(f, seg, m, wt, best);
                case 2: return scan_list<2>(f, seg, m, wt, best);
                case 3: return scan_list<3>(f, seg, m, wt, best);
                default:
                    if (ds_.outputs <= 8) return scan_list<0>(f, seg, m, wt, best);
                }
                settle_order(s, m);
                fill_from_list(f, s, items, m);
                return faithful_scan(f, s, m, m, 0, wt, best);
            }
            settle_order(s, m);
            if (ds_.order_free) {
                // Without scikit-learn's order, any order of the missing
                // block will do.
                fill_from_list(f, s, items, m);
                int nn = m;
                while (nn > 0 && items[nn - 1].v != items[nn - 1].v) --nn;
                if (nn == 0) return false;
                return faithful_scan(f, s, m, nn, m - nn, wt, best);
            }
            // Missing values: scikit-learn swaps them to the end, then sorts the
            // non-missing prefix, which the list holds already. Its swaps pair
            // the k-th missing row before position nn (ascending) with the k-th
            // non-missing slot at or after nn (descending); missing rows already
            // there stay. So the missing block follows from their positions.
            int nn = m;
            while (nn > 0 && seg[nn - 1].v != seg[nn - 1].v) --nn;
            n_missing = m - nn;
            std::int32_t* __restrict at = ws_.pos_of_row.data();
            for (int i = 0; i < m; ++i) at[s[i].row] = i;
            auto& miss = ws_.miss;
            miss.resize(std::size_t(n_missing));
            for (int k = nn; k < m; ++k) miss[std::size_t(k - nn)] = at[seg[k].pos];
            std::sort(miss.begin(), miss.end());
            const int front = int(std::lower_bound(miss.begin(), miss.end(), nn) - miss.begin());
            Sample* __restrict block = ws_.bank[1].data();
            for (int q = m - 1, tail = n_missing - 1, j = 0; q >= nn; --q) {
                if (tail >= front && miss[std::size_t(tail)] == q) {
                    block[q - nn] = s[q];
                    --tail;
                } else {
                    block[q - nn] = s[miss[std::size_t(j++)]];
                }
            }
            std::memcpy(s + nn, block, std::size_t(n_missing) * sizeof(Sample));
            fill_from_list(f, s, items, nn);
            if (nn == 0) return false;
            return faithful_scan(f, s, m, nn, n_missing, wt, best);
        }
        settle_order(s, m);
        if (presort_ && ds_.listed[std::size_t(f)] && !ds_.order_free && m > 64) {
            const VItem* seg = ws_.lists.data() + std::size_t(f) * std::size_t(list_n_) + node_begin_;
            if (seg[m - 1].v == seg[m - 1].v) return evaluate_tied_list(f, s, seg, m, wt, best);
        }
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
        return faithful_scan(f, s, m, nn, n_missing, wt, best);
    }

    // faithful_scan for regression with up to 8 outputs, with the running sums
    // in registers: scikit-learn's next_p candidate positions (both searches
    // when values are missing, as 1.9 does), Criterion.update (forward, or
    // reverse_reset and subtract from the end when that walk is shorter) and
    // MSE proxy, operation for operation. K is the output count, or 0 for any.
    template <int K>
    bool scan_fast(int f, Sample* __restrict s, const VItem* __restrict items, int m, int nn, int n_missing,
                   double wt, Best& best) noexcept {
        constexpr int kMax = 8;
        const int outs = K ? K : ds_.outputs;
        const double* __restrict y = ds_.target;
        const float tol = ds_.tolerance();
        const int min_leaf = p_.min_leaf;
        const double mwl = p_.min_weight_leaf;
        double total[kMax];
        for (int o = 0; o < outs; ++o) total[o] = ws_.t[std::size_t(o)];
        double best_proxy = best.proxy;
        int best_p = -1, best_prev = 0, best_pass = 0;
        const int searches = n_missing ? 2 : 1;
        for (int pass = 0; pass < searches; ++pass) {
            const bool missing_left = pass == 1;
            const int off = missing_left ? n_missing : 0;
            // shift_missing_to_the_left: the missing block moves to the front.
            if (missing_left) std::rotate(s, s + nn, s + m);
            double sl[kMax];
            for (int o = 0; o < outs; ++o) sl[o] = 0.;
            double wl = 0.;
            int pos = 0;
            const int end_non_missing = missing_left ? m : nn;
            for (int p = 0;;) {
                if (!missing_left && p == end_non_missing) break;
                if (missing_left && p == 0) p = n_missing;
                ++p;
                while (p < end_non_missing && items[p - off].v <= items[p - 1 - off].v + tol) ++p;
                const int p_prev = p - 1;
                if (p >= m) break;
                if (p < min_leaf) continue;
                if (m - p < min_leaf) break;  // every later candidate leaves fewer rows on the right
                if (p - pos <= m - p) {
                    for (int k = pos; k < p; ++k) {
                        const double w = s[k].w;
                        const double* __restrict yr = y + std::size_t(s[k].row) * std::size_t(outs);
                        for (int o = 0; o < outs; ++o) sl[o] = std::fma(w, yr[o], sl[o]);
                        wl += w;
                    }
                } else {
                    for (int o = 0; o < outs; ++o) sl[o] = total[o];
                    wl = wt;
                    for (int k = m - 1; k >= p; --k) {
                        const double w = s[k].w;
                        const double* __restrict yr = y + std::size_t(s[k].row) * std::size_t(outs);
                        for (int o = 0; o < outs; ++o) sl[o] = std::fma(-w, yr[o], sl[o]);
                        wl -= w;
                    }
                }
                pos = p;
                const double wr = wt - wl;
                if (wl < mwl || wr < mwl) continue;
                double pl = 0., pr = 0.;
                for (int o = 0; o < outs; ++o) {
                    const double sr = total[o] - sl[o];
                    pl = std::fma(sl[o], sl[o], pl);
                    pr = std::fma(sr, sr, pr);
                }
                const double sc = pl / wl + pr / wr;
                if (sc > best_proxy) {
                    best_proxy = sc;
                    best_p = p;
                    best_prev = p_prev;
                    best_pass = pass;
                }
            }
        }
        if (best_p >= 0) {
            const int off = best_pass ? n_missing : 0;
            const bool missing_only = best_pass == 0 && best_p == nn && n_missing > 0;
            best.proxy = best_proxy;
            best.feature = f;
            best.threshold = missing_only ? std::numeric_limits<double>::infinity()
                                          : double(items[best_prev - off].v) / 2. + double(items[best_p - off].v) / 2.;
            best.missing_left = n_missing == 0 ? best_p > m - best_p : best_pass == 1;
            best.n_left = best_p;
            best.n_missing = n_missing;
        }
        return true;
    }

    // scan_fast for a node whose order is f's presorted list (no missing
    // values), reading rows and values from the list.
    template <int K>
    bool scan_list(int f, const VItem* __restrict seg, int m, double wt, Best& best) noexcept {
        constexpr int kMax = 8;
        const int outs = K ? K : ds_.outputs;
        const double* __restrict y = ds_.target;
        const double* __restrict w = tree_w_;
        const float tol = ds_.tolerance();
        const int min_leaf = p_.min_leaf;
        const double mwl = p_.min_weight_leaf;
        double total[kMax], sl[kMax];
        for (int o = 0; o < outs; ++o) {
            total[o] = ws_.t[std::size_t(o)];
            sl[o] = 0.;
        }
        double wl = 0., best_proxy = best.proxy;
        int pos = 0, best_p = -1;
        for (int p = 0;;) {
            ++p;
            while (p < m && seg[p].v <= seg[p - 1].v + tol) ++p;
            if (p >= m) break;
            if (p < min_leaf) continue;
            if (m - p < min_leaf) break;  // every later candidate leaves fewer rows on the right
            if (p - pos <= m - p) {
                for (int k = pos; k < p; ++k) {
                    const std::int32_t r = seg[k].pos;
                    const double wk = w[r];
                    const double* __restrict yr = y + std::size_t(r) * std::size_t(outs);
                    for (int o = 0; o < outs; ++o) sl[o] = std::fma(wk, yr[o], sl[o]);
                    wl += wk;
                }
            } else {
                for (int o = 0; o < outs; ++o) sl[o] = total[o];
                wl = wt;
                for (int k = m - 1; k >= p; --k) {
                    const std::int32_t r = seg[k].pos;
                    const double wk = w[r];
                    const double* __restrict yr = y + std::size_t(r) * std::size_t(outs);
                    for (int o = 0; o < outs; ++o) sl[o] = std::fma(-wk, yr[o], sl[o]);
                    wl -= wk;
                }
            }
            pos = p;
            const double wr = wt - wl;
            if (wl < mwl || wr < mwl) continue;
            double pl = 0., pr = 0.;
            for (int o = 0; o < outs; ++o) {
                const double sr = total[o] - sl[o];
                pl = std::fma(sl[o], sl[o], pl);
                pr = std::fma(sr, sr, pr);
            }
            const double sc = pl / wl + pr / wr;
            if (sc > best_proxy) {
                best_proxy = sc;
                best_p = p;
            }
        }
        if (best_p >= 0) {
            best.proxy = best_proxy;
            best.feature = f;
            best.threshold = double(seg[best_p - 1].v) / 2. + double(seg[best_p].v) / 2.;
            best.missing_left = best_p > m - best_p;
            best.n_left = best_p;
            best.n_missing = 0;
        }
        return true;
    }

    // Scan a node sorted by f (scikit-learn's samples order, missing values last),
    // with scikit-learn's candidate positions and criterion updates.
    bool faithful_scan(int f, Sample* s, int m, int nn, int n_missing, double wt, Best& best) {
        VItem* items = ws_.items.data();
        if (reg_ && ds_.outputs <= 8 && !(n_missing && p_.legacy_splitter)) {
            switch (ds_.outputs) {
            case 1: return scan_fast<1>(f, s, items, m, nn, n_missing, wt, best);
            case 2: return scan_fast<2>(f, s, items, m, nn, n_missing, wt, best);
            case 3: return scan_fast<3>(f, s, items, m, nn, n_missing, wt, best);
            default: return scan_fast<0>(f, s, items, m, nn, n_missing, wt, best);
            }
        }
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

    // partition_samples' loop, kept for a NaN threshold (finite feature ranges
    // never draw one) and as the reference for the closed form above.
    static int partition_gathered_loop(Sample* __restrict s, float* __restrict values, int m, double thr,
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

    // partition_inplace for a random candidate whose values were gathered in
    // sample order: the permutation scikit-learn's partition_samples leaves,
    // built from its closed form (gathered_partition), samples and values
    // bit-identical to partition_gathered_loop.
    static int partition_gathered(Sample* __restrict s, float* __restrict values, int m, double thr,
                                  bool missing_left) noexcept {
        if (thr != thr) return partition_gathered_loop(s, values, m, thr, missing_left);
        const float F = gathered_partition::float_floor(thr);
        return missing_left ? gathered_partition::partition<true>(s, values, m, F)
                            : gathered_partition::partition<false>(s, values, m, F);
    }

    // partition_samples_final: in-place swaps from both ends of the node.
    // The same loop as partition_gathered, reading the values from the column:
    // gather them, then use its closed form.
    int partition_inplace(Sample* s, int m, const Best& best) {
        const float* __restrict col = ds_.col(best.feature);
        if (ws_.vals.size() < std::size_t(m)) ws_.vals.resize(std::size_t(m));
        float* __restrict values = ws_.vals.data();
        for (int i = 0; i < m; ++i) values[i] = col[s[i].row];
        return partition_gathered(s, values, m, best.threshold, best.missing_left);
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
