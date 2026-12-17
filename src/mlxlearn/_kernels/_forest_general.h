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
#include <memory>
#include <mutex>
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
    bool exact_parity = true;
    bool keeps_order() const noexcept { return regression() && !order_free; }
    bool approx_order() const noexcept { return order_free && !exact_parity; }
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
    std::vector<std::uint8_t> presort_has_ties;
    bool presort_order_free() const noexcept { return presort && order_free; }

    bool sparse = false;
    // Dense: borrowed row-major X (for small-node L1 locality) and column-major copy.
    const float* rowx = nullptr;
    RawVector<float> colx;
    FastDsView bins;  // exact byte bins for unweighted, single-output random splits
    // Order-free regression: 1-byte exact or 256-quantile bins for exact two-stage
    // histogram screening + Cauchy-Schwarz bin refinement + subtraction trick.
    bool has_qbins = false;
    bool all_q_exact = false;
    int max_qbins = 0;
    std::size_t q_total_bins = 0;
    RawVector<std::uint8_t> qbin;        // [d * n], 0..q_nbins[f]-1, or q_nbins[f] for NaN
    RawVector<std::uint8_t> qrow;        // [n * d] row-major copy of qbin for L1 subtraction scatter
    std::vector<int> q_nbins;            // [d], number of finite bins (0 if constant/unbinned)
    std::vector<std::size_t> q_feat_off; // [d], bin offset in per-node histogram slab
    std::vector<std::uint8_t> q_exact;   // [d], 1 iff each bin holds one exact value
    std::vector<float> q_bmin, q_bmax;   // [d * 256], global min/max per finite bin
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
    std::vector<float> col_lo, col_hi;
    std::vector<std::int32_t> col_nm;
    std::vector<std::uint8_t> has_neg_zero;
    std::vector<std::uint8_t> sparse_ties_likely;
    // Low-cardinality sparse columns (<= 32 distinct nonzero values):
    // enables O(nnz) stack histogram AND sparse histogram subtraction slab!
    static constexpr int kSpMaxVals = 32;
    std::vector<std::uint8_t> sp_n_vals;   // [d], 1..32 if <= 32 distinct nonzeros, else 0
    std::vector<std::uint8_t> sp_neg_cnt;  // [d], number of negative distinct values in sp_vals[f]
    std::vector<float> sp_vals;            // [d * 32], sorted ascending distinct nonzeros, padded with +inf
    bool sp_all_coded = false;
    std::size_t sp_total_bins = 0;
    std::vector<std::size_t> sp_feat_off;  // [d], bin offset in sparse histogram slab
    RawVector<std::uint8_t> csr_code;      // parallel to ds.csr: exact bin index 0..sp_n_vals[f]-1
    std::vector<double> sp_root_slab;      // cached root slab for !bootstrap unit-weight sparse forests
    // Cached root histogram slab for !bootstrap && unit-weight exact-code forests (e.g. ET quantized).
    std::vector<double> root_hist_slab;
    FastModTable fm;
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
    ds.col_lo.assign(std::size_t(d), 0.f);
    ds.col_hi.assign(std::size_t(d), 0.f);
    ds.col_nm.assign(std::size_t(d), 0);
    ds.has_neg_zero.assign(std::size_t(d), 0u);
    ds.n_codes.assign(std::size_t(d), 0);
    ds.code_off.assign(std::size_t(d), kNotCoded);
    const bool want_codes = !ds.random_splitter || ds.regression();
    if (want_codes) ds.code_vals.assign(std::size_t(d) * 256u, 0.f);
    parallel_for(std::size_t(d), workers, double(n) * double(d) * 4., [&](std::size_t f) {
        const float* c = colx + f * std::size_t(n);
        int nm = 0;
        bool neg_zero = false;
        float lo = std::numeric_limits<float>::infinity();
        float hi = -lo;
        for (int i = 0; i < n; ++i) {
            const float v = c[i];
            if (v != v) { ++nm; continue; }
            if (v == 0.f && std::signbit(v)) neg_zero = true;
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
        // A declined byte fit may reach here without a Python finiteness
        // scan. An all-NaN column keeps the opposite pair of infinities.
        if (lo == -std::numeric_limits<float>::infinity() || hi == std::numeric_limits<float>::infinity())
            throw InputError("Input X contains infinity.");
        if (lo == 0.f || hi == 0.f) {
            for (int i = 0; i < n; ++i) {
                if (c[i] == 0.f) {
                    if (lo == 0.f) lo = c[i];
                    if (hi == 0.f) hi = c[i];
                    break;
                }
            }
        }
        const bool nan = nm > 0;
        ds.has_nan[f] = nan ? 1u : 0u;
        ds.col_lo[f] = lo;
        ds.col_hi[f] = hi;
        ds.col_nm[f] = nm;
        ds.has_neg_zero[f] = neg_zero ? 1u : 0u;
        ds.constant[f] = (!nan && hi <= lo + ds.tolerance()) ? 1u : 0u;
        if (want_codes && !ds.constant[f] && hi >= lo) {
            ds.n_codes[f] = collect_codes(c, n, nan, ds.code_vals.data() + f * 256u);
        }
    });
    for (int f = 0; f < d; ++f) ds.any_nan = ds.any_nan || ds.has_nan[std::size_t(f)] != 0;
    // Order-keeping best-splitter regression uses distinct-value counts only as
    // a sort hint; random-splitter regression uses 1-byte codes in both modes.
    const bool build_code_bytes = (!ds.random_splitter && !ds.keeps_order()) || (ds.random_splitter && ds.regression());
    if (!build_code_bytes) return;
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
    ds.presort_has_ties.assign(std::size_t(d), 0u);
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
        std::uint8_t has_t = 0u;
        for (int r = 1; r < n; ++r) {
            if (out[r].v == out[r - 1].v) { has_t = 1u; break; }
        }
        ds.presort_has_ties[f] = has_t;
    });
    return true;
}

// Build 1-byte exact or quantile bins for order-free dense regression best-splitter.
// Every adjacent non-empty finite bin pair satisfies lmin[b] > lmax[prev] + tol,
// so inter-bin boundaries are guaranteed valid CART splits and exact bin refinement
// recovers bit-exact CART thresholds. NaN is encoded as q_nbins[f] (<= 255) so
// histogram accumulation needs no NaN branch inside the inner loop.
inline bool build_qbins(Dataset& ds, int workers) {
    const int n = ds.n, d = ds.d;
    if (n < 64) return false;
    ds.qbin.resize(std::size_t(n) * std::size_t(d));
    ds.q_nbins.assign(std::size_t(d), 0);
    ds.q_exact.assign(std::size_t(d), 0u);
    ds.q_bmin.assign(std::size_t(d) * 256u, 0.f);
    ds.q_bmax.assign(std::size_t(d) * 256u, 0.f);
    const float tol = ds.tolerance();
    const float inf_f = std::numeric_limits<float>::infinity();

    parallel_for(std::size_t(d), workers, double(n) * double(d) * 10., [&](std::size_t f_sz) {
        const int f = int(f_sz);
        if (ds.constant[f_sz]) return;
        const bool nan = ds.has_nan[f_sz] != 0;
        const int max_b = nan ? 255 : 256;
        std::uint8_t* __restrict cq = ds.qbin.data() + f_sz * std::size_t(n);
        float* bmin = ds.q_bmin.data() + f_sz * 256u;
        float* bmax = ds.q_bmax.data() + f_sz * 256u;

        // Reuse exact 1-byte codes already built by build_dense.
        if (ds.n_codes[f_sz] > 0 && ds.code_off[f_sz] != kNotCoded) {
            const int u = ds.n_codes[f_sz];
            const std::uint8_t* src = ds.codes.data() + ds.code_off[f_sz];
            const float* vals = ds.code_vals.data() + f_sz * 256u;
            // Verify all adjacent distinct code gaps > tol so inter-bin boundaries are valid.
            // If any gap <= tol, merge adjacent codes within tol? No: exact codes still work
            // in evaluate_hist because scan checks vals[i+1] > vals[i] + tol!
            for (int b = 0; b < u; ++b) bmin[b] = bmax[b] = vals[b];
            if (nan) {
                const std::uint8_t nan_slot = std::uint8_t(u);
                for (int r = 0; r < n; ++r) cq[r] = (src[r] == kNanCode) ? nan_slot : src[r];
            } else {
                std::memcpy(cq, src, std::size_t(n));
            }
            ds.q_nbins[f_sz] = u;
            ds.q_exact[f_sz] = 1u;
            return;
        }

        const float* __restrict cx = ds.col(f);
        auto assign_from_cuts = [&](const float* cuts, int n_cuts) -> bool {
            float cpad[256];
            for (int c = 0; c < n_cuts; ++c) cpad[c] = cuts[c];
            for (int c = n_cuts; c < 256; ++c) cpad[c] = inf_f;
            const int nb = n_cuts + 1;
            float lmin[256], lmax[256];
            std::uint32_t lcnt[256] = {};
            for (int b = 0; b < nb; ++b) { lmin[b] = inf_f; lmax[b] = -inf_f; }
            const std::uint8_t nan_slot = std::uint8_t(nb);
            for (int r = 0; r < n; ++r) {
                float v = cx[r];
                if (v != v) { cq[r] = nan_slot; continue; }
                if (v == 0.f) v = 0.f;
                int b = 0;
                b += (v > cpad[b + 127]) ? 128 : 0;
                b += (v > cpad[b + 63]) ? 64 : 0;
                b += (v > cpad[b + 31]) ? 32 : 0;
                b += (v > cpad[b + 15]) ? 16 : 0;
                b += (v > cpad[b + 7]) ? 8 : 0;
                b += (v > cpad[b + 3]) ? 4 : 0;
                b += (v > cpad[b + 1]) ? 2 : 0;
                b += (v > cpad[b]) ? 1 : 0;
                cq[r] = std::uint8_t(b);
                ++lcnt[b];
                if (v < lmin[b]) lmin[b] = v;
                if (v > lmax[b]) lmax[b] = v;
            }
            // Compact non-empty bins and check strict tolerance gap.
            std::uint8_t remap[256];
            int out_nb = 0;
            bool ok = true;
            for (int b = 0; b < nb; ++b) {
                if (!lcnt[b]) continue;
                if (out_nb > 0 && !(lmin[b] > bmax[out_nb - 1] + tol)) { ok = false; break; }
                bmin[out_nb] = lmin[b];
                bmax[out_nb] = lmax[b];
                remap[b] = std::uint8_t(out_nb);
                ++out_nb;
            }
            if (!ok || out_nb < 2) return false;
            if (out_nb != nb) {
                const std::uint8_t new_nan = std::uint8_t(out_nb);
                for (int r = 0; r < n; ++r) {
                    const std::uint8_t b = cq[r];
                    cq[r] = (b == nan_slot) ? new_nan : remap[b];
                }
            }
            ds.q_nbins[f_sz] = out_nb;
            ds.q_exact[f_sz] = 0u;
            return true;
        };

        // Fast subsample quantile cuts when n >= 4096.
        if (n >= 4096) {
            constexpr int S = 4096;
            float sample[S];
            int ns = 0;
            const double step = double(n) / double(S);
            for (int i = 0; i < S; ++i) {
                float v = cx[int(double(i) * step)];
                if (v != v) continue;
                if (v == 0.f) v = 0.f;
                sample[ns++] = v;
            }
            if (ns >= 256) {
                std::sort(sample, sample + ns);
                int seg_s[S];
                int n_seg = 0;
                for (int i = 1; i < ns; ++i)
                    if (sample[i] > sample[i - 1] + tol) seg_s[n_seg++] = i;
                if (n_seg >= 32) {
                    float cuts[256];
                    int n_cuts = 0, prev_pos = 0;
                    for (int b = 1; b < max_b; ++b) {
                        const int target = (b * ns) / max_b;
                        const auto it = std::lower_bound(seg_s, seg_s + n_seg, std::max(target, prev_pos + 1));
                        if (it == seg_s + n_seg) break;
                        const int pos = *it;
                        const float cut = float((double(sample[pos - 1]) + double(sample[pos])) * .5);
                        if (n_cuts == 0 || cut > cuts[n_cuts - 1] + tol) cuts[n_cuts++] = cut;
                        prev_pos = pos;
                    }
                    if (n_cuts >= 16 && assign_from_cuts(cuts, n_cuts)) return;
                }
            }
        }

        // Exact fallback: sort finite values and partition tolerance-separated runs into <= max_b bins.
        std::vector<float> fv;
        fv.reserve(std::size_t(n));
        for (int r = 0; r < n; ++r) {
            float v = cx[r];
            if (v == v) fv.push_back(v == 0.f ? 0.f : v);
        }
        if (fv.size() < 2) return;
        std::sort(fv.begin(), fv.end());
        std::vector<int> seg;
        seg.reserve(fv.size());
        for (std::size_t i = 1; i < fv.size(); ++i)
            if (fv[i] > fv[i - 1] + tol) seg.push_back(int(i));
        if (seg.empty()) return;
        float cuts[256];
        int n_cuts = 0, prev_pos = 0;
        const int nf = int(fv.size());
        for (int b = 1; b < max_b; ++b) {
            const int target = int((std::int64_t(b) * nf) / max_b);
            const auto it = std::lower_bound(seg.begin(), seg.end(), std::max(target, prev_pos + 1));
            if (it == seg.end()) break;
            const int pos = *it;
            const float cut = float((double(fv[std::size_t(pos - 1)]) + double(fv[std::size_t(pos)])) * .5);
            if (n_cuts == 0 || cut > cuts[n_cuts - 1] + tol) cuts[n_cuts++] = cut;
            prev_pos = pos;
        }
        if (n_cuts >= 1) assign_from_cuts(cuts, n_cuts);
    });

    int binned = 0, max_nb = 0;
    bool all_ex = true;
    std::size_t tot = 0;
    ds.q_feat_off.assign(std::size_t(d), 0u);
    for (int f = 0; f < d; ++f) {
        const std::size_t fs = std::size_t(f);
        if (ds.constant[fs]) continue;
        if (ds.q_nbins[fs] > 0) {
            ds.q_feat_off[fs] = tot;
            tot += std::size_t(ds.q_nbins[fs]) + (ds.has_nan[fs] ? 1u : 0u);
            ++binned;
            max_nb = std::max(max_nb, ds.q_nbins[fs]);
            if (!ds.q_exact[fs]) all_ex = false;
        } else {
            all_ex = false;
        }
    }
    ds.has_qbins = binned > 0;
    ds.all_q_exact = binned > 0 && all_ex;
    ds.max_qbins = max_nb;
    ds.q_total_bins = tot;
    // Build row-major qrow [n * d] for single-pass cache-line histogram subtraction on quantized datasets.
    if (ds.all_q_exact && d <= 128 && std::size_t(n) * std::size_t(d) <= (16u << 20)) {
        ds.qrow.resize(std::size_t(n) * std::size_t(d));
        build_qrow_blocked(ds.qbin.data(), ds.qrow.data(), n, d, workers);
    }
    return ds.has_qbins;
}

// Precompute the shared root histogram slab for !bootstrap unit-weight exact-code forests.
// Uses compact unit-weight stride (outs + 1): [0]=cnt, [1..outs]=swy[o].
inline void build_root_hist_slab(Dataset& ds, int workers) {
    if (!ds.has_qbins || !ds.all_q_exact || ds.q_total_bins == 0) return;
    const int n = ds.n, d = ds.d, outs = ds.outputs;
    const int st = outs + 1;
    ds.root_hist_slab.assign(ds.q_total_bins * std::size_t(st), 0.);
    const double* __restrict y = ds.target;
    parallel_for(std::size_t(d), workers, double(n) * double(d) * 2., [&](std::size_t fs) {
        const int nb = ds.q_nbins[fs];
        if (nb == 0) return;
        const std::uint8_t* __restrict q = ds.qbin.data() + fs * std::size_t(n);
        double* __restrict dst = ds.root_hist_slab.data() + ds.q_feat_off[fs] * std::size_t(st);
        if (outs == 1) {
            for (int r = 0; r < n; ++r) {
                double* __restrict b = dst + std::size_t(q[r]) * 2u;
                b[0] += 1.;
                b[1] += y[r];
            }
        } else {
            for (int r = 0; r < n; ++r) {
                double* __restrict b = dst + std::size_t(q[r]) * std::size_t(st);
                b[0] += 1.;
                const double* __restrict yr = y + std::size_t(r) * std::size_t(outs);
                for (int o = 0; o < outs; ++o) b[1 + o] += yr[o];
            }
        }
    });
}

// Row-major copy of the stored nonzeros (explicit zeros dropped), for gathering
// a node's nonzeros row by row in the order-keeping sparse search.
inline void build_sparse_rows(Dataset& ds) {
    const int n = ds.n, d = ds.d;
    ds.sparse_ties_likely.assign(std::size_t(d), 0u);
    ds.csr_ptr.assign(std::size_t(n) + 1u, 0);
    for (int f = 0; f < d; ++f) {
        const std::int64_t a = ds.sp_ptr[f], b = ds.sp_ptr[f + 1];
        float sample[64];
        int ns = 0;
        for (std::int64_t k = a; k < b; ++k) {
            const float v = ds.sp_data[k];
            if (v != 0.f) {
                ++ds.csr_ptr[std::size_t(ds.sp_idx[k]) + 1u];
                if (ns < 64) sample[ns++] = v;
            }
        }
        if (ns >= 8) {
            std::sort(sample, sample + ns);
            int uniq = 1;
            for (int i = 1; i < ns; ++i) uniq += (sample[i] != sample[i - 1]);
            if (uniq * 2 <= ns) ds.sparse_ties_likely[std::size_t(f)] = 1u;
        }
    }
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
    ds.sp_n_vals.assign(std::size_t(d), 0u);
    ds.sp_neg_cnt.assign(std::size_t(d), 0u);
    ds.sp_vals.assign(std::size_t(d) * std::size_t(Dataset::kSpMaxVals), std::numeric_limits<float>::infinity());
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
        if (c > 64) {
            std::vector<SpEntry> tmp(static_cast<std::size_t>(c));
            std::uint32_t counts[3][2048];
            std::memset(counts, 0, sizeof(counts));
            for (std::int64_t i = 0; i < c; ++i) {
                const std::uint32_t k = float_radix_key(out[i].v);
                ++counts[0][k & 2047u];
                ++counts[1][(k >> 11) & 2047u];
                ++counts[2][k >> 22];
            }
            SpEntry* src = out;
            SpEntry* dst = tmp.data();
            const unsigned shifts[3] = {0u, 11u, 22u};
            for (int pass = 0; pass < 3; ++pass) {
                std::uint32_t* cnt = counts[pass];
                const unsigned digit = (float_radix_key(src[0].v) >> shifts[pass]) & 2047u;
                if (cnt[digit] == std::uint32_t(c)) continue;
                std::uint32_t sum = 0;
                for (int b = 0; b < 2048; ++b) {
                    const std::uint32_t x = cnt[b];
                    cnt[b] = sum;
                    sum += x;
                }
                for (std::int64_t i = 0; i < c; ++i) {
                    const unsigned k = (float_radix_key(src[i].v) >> shifts[pass]) & 2047u;
                    dst[cnt[k]++] = src[i];
                }
                std::swap(src, dst);
            }
            if (src != out) std::memcpy(out, src, std::size_t(c) * sizeof(SpEntry));
        } else {
            std::stable_sort(out, out + c, [](const SpEntry& a, const SpEntry& b) { return a.v < b.v; });
        }
        std::int64_t neg = 0;
        while (neg < c && out[neg].v < 0.f) ++neg;
        ds.vs_pos[f] = ds.vs_ptr[f] + neg;
        // Detect <= 32 distinct nonzero values (signed or unsigned) for sort-free histogram
        // scanning and sparse histogram subtraction slabs!
        if (c > 0) {
            float* sv = ds.sp_vals.data() + f * std::size_t(Dataset::kSpMaxVals);
            int u = 0, n_neg_v = 0;
            float prev = std::numeric_limits<float>::quiet_NaN();
            for (std::int64_t i = 0; i < c; ++i) {
                const float v = out[i].v;
                if (v != prev) {
                    if (u == Dataset::kSpMaxVals) { u = 0; break; }
                    if (v < 0.f) ++n_neg_v;
                    sv[u++] = v;
                    prev = v;
                }
            }
            if (u >= 1) {
                ds.sp_n_vals[f] = std::uint8_t(u);
                ds.sp_neg_cnt[f] = std::uint8_t(n_neg_v);
            }
        }
    });

    // Check whether all non-constant columns have <= 32 distinct nonzeros -> sparse slab engine!
    ds.sp_feat_off.assign(std::size_t(d), 0u);
    std::size_t sp_tot = 0;
    int sp_nonconst = 0;
    bool sp_ok = true;
    for (int f = 0; f < d; ++f) {
        if (ds.constant[std::size_t(f)]) continue;
        ++sp_nonconst;
        const int u = int(ds.sp_n_vals[std::size_t(f)]);
        if (u <= 0) { sp_ok = false; break; }
        ds.sp_feat_off[std::size_t(f)] = sp_tot;
        sp_tot += std::size_t(u);
    }
    ds.sp_all_coded = sp_ok && sp_nonconst > 0 && sp_tot <= 65536u;
    ds.sp_total_bins = ds.sp_all_coded ? sp_tot : 0u;

    // CSR copy: counting transpose of the stored nonzeros (+ 1-byte exact bin code when sp_all_coded).
    const int n = ds.n;
    ds.csr_ptr.assign(std::size_t(n) + 1u, 0);
    for (int f = 0; f < d; ++f)
        for (std::int64_t k = ds.vs_ptr[std::size_t(f)]; k < ds.vs_ptr[std::size_t(f) + 1u]; ++k)
            ++ds.csr_ptr[std::size_t(ds.vs[std::size_t(k)].at) + 1u];
    for (int r = 0; r < n; ++r) ds.csr_ptr[std::size_t(r) + 1u] += ds.csr_ptr[std::size_t(r)];
    ds.csr.resize(std::size_t(std::max<std::int64_t>(stored, 1)));
    if (ds.sp_all_coded) ds.csr_code.resize(std::size_t(std::max<std::int64_t>(stored, 1)));
    {
        std::vector<std::int64_t> fill(ds.csr_ptr.begin(), ds.csr_ptr.end() - 1);
        for (int f = 0; f < d; ++f) {
            const std::int64_t va = ds.vs_ptr[std::size_t(f)], vb = ds.vs_ptr[std::size_t(f) + 1u];
            if (ds.sp_all_coded && !ds.constant[std::size_t(f)] && va < vb) {
                std::uint8_t cur_code = 0;
                float prev_v = ds.vs[std::size_t(va)].v;
                for (std::int64_t k = va; k < vb; ++k) {
                    const SpEntry e = ds.vs[std::size_t(k)];
                    if (e.v != prev_v) { ++cur_code; prev_v = e.v; }
                    const std::size_t dst_i = std::size_t(fill[std::size_t(e.at)]++);
                    ds.csr[dst_i] = {e.v, f};
                    ds.csr_code[dst_i] = cur_code;
                }
            } else {
                for (std::int64_t k = va; k < vb; ++k) {
                    const SpEntry e = ds.vs[std::size_t(k)];
                    const std::size_t dst_i = std::size_t(fill[std::size_t(e.at)]++);
                    ds.csr[dst_i] = {e.v, f};
                    if (ds.sp_all_coded) ds.csr_code[dst_i] = 0u;
                }
            }
        }
    }
}

// Precompute shared root sparse histogram slab for !bootstrap unit-weight sparse forests (ET sparse).
inline void build_sp_root_slab(Dataset& ds) {
    if (!ds.sp_all_coded || ds.sp_total_bins == 0 || ds.outputs != 1) return;
    const int n = ds.n;
    ds.sp_root_slab.assign(ds.sp_total_bins * 2u, 0.);
    double* __restrict slab = ds.sp_root_slab.data();
    const std::int64_t* __restrict cp = ds.csr_ptr.data();
    const SpEntry* __restrict csr = ds.csr.data();
    const std::uint8_t* __restrict ccode = ds.csr_code.data();
    const std::size_t* __restrict foff = ds.sp_feat_off.data();
    const std::uint8_t* __restrict cnst = ds.constant.data();
    const double* __restrict y = ds.target;
    for (int r = 0; r < n; ++r) {
        const double yr = y[r];
        for (std::int64_t k = cp[r]; k < cp[r + 1]; ++k) {
            const int f = csr[k].at;
            if (cnst[f]) continue;
            double* __restrict b = slab + (foff[f] + std::size_t(ccode[k])) * 2u;
            b[0] += 1.;
            b[1] += yr;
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
    // the same statement are fused, except for the proxy below. Squared
    // means are rounded before subtraction.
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

    // In the arm64 scikit-learn wheels, groups of four outputs are
    // multiplied before the ordered reduction. Only the scalar tail
    // contracts multiply and add. The rounding can decide a close split.
    // Keep the original fused reduction in fast mode to preserve its split choices.
    static inline double mse_proxy(const double* __restrict l, const double* __restrict t,
                                   double wl, double wr, int outputs, bool exact_parity) noexcept {
        double pl = 0., pr = 0.;
        const int rounded = exact_parity ? (outputs & ~3) : 0;
        int o = 0;
        for (; o < rounded; ++o) {
            const double sl = l[o], sr = t[o] - sl;
            pl += sl * sl;
            pr += sr * sr;
        }
        for (; o < outputs; ++o) {
            const double sl = l[o], sr = t[o] - sl;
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

struct TreeWY {
    double w;
    double y;
};

struct SpListNode {
    float v;
    std::int32_t pos;
    std::int32_t next;
};

struct SpFeatSum {
    std::uint32_t stamp;
    std::int32_t head;
    std::int32_t nnz;
    float nz_lo;
    float nz_hi;
    double sum_w;
    double sum_wy;
};

struct Workspace {
    SortScratch sort_scratch;  // see sksort::detail::get_ctx
    // Presorted lists of one tree: d segments of the tree's nonzero-weight rows,
    // each node a common range [begin, begin + size) of every segment.
    RawVector<VItem> lists, lists_tmp;
    RawVector<TreeWY> tree_wy;               // packed {w, y} (or {w, w*y} when order_free)
    RawVector<double> tree_wy_mo;            // packed [w, y0..y_{o-1}] (or [w, wy0..]) for multi-output presort
    std::vector<std::uint64_t> goes_left;    // 1-bit bitset by row, for partitioning the lists
    std::vector<std::uint64_t> frame_ties;   // per stack slot: features with tied values
    std::vector<std::uint64_t> node_ties;    // the node being split
    std::vector<std::int32_t> pos_of_row;    // a row's position in the node's samples
    RawVector<Sample> bank[2];
    RawVector<std::int32_t> rows[2];
    std::vector<float> best_vals;
    RawVector<std::uint8_t> best_bytes;
    std::vector<std::int32_t> features, constant_features, slot;
    RawVector<VItem> items, tmp, neg, pos, orig, tied_items;
    // Sparse small-node lists: packed singly-linked list of {v, pos, next} plus
    // L1-resident per-feature summaries (O(1) scoring for uniform/single-nonzero features).
    std::vector<std::uint32_t> stamp;
    std::vector<std::int32_t> list_head;
    RawVector<SpListNode> list_nodes;
    std::vector<SpFeatSum> sp_feat;
    std::vector<std::int32_t> active_feats;  // features with nnz > 0 in current sparse node
    int n_active_feats = 0;
    std::uint32_t epoch = 0;
    // Small-node L1 tile transpose for order-free ExtraTrees (3 <= m <= 32, d <= 256).
    alignas(16) float et_tile[256 * 32];
    float et_lo[256], et_hi[256];
    std::int32_t et_nm[256];
    // L1 mini-ET subtree buffer (up to 64 rows x 256 padded features = 64 KB).
    alignas(16) float mini_et_x[64 * 256];
    // Scratch slab for row-major qrow subtraction when small_slot < 0.
    RawVector<double> sub_slab_tmp;
    // Intra-tree feature-parallel scratch (only allocated when tree_workers_ > 1).
    RawVector<float> par_vals;
    RawVector<std::uint8_t> par_bytes;
    std::vector<float> vals;
    RawVector<std::uint8_t> byte_vals;
    std::vector<double> l, t, m, z, hist, hist_w, child;
    std::vector<std::int32_t> hist_n, boot, ties;
    std::vector<double> weights;
    // Order-free regression: the node's w * y per output (output-major, m per
    // output), w, w * y * y, and contiguous row indices (see Builder::node_totals_stored).
    RawVector<double> node_wy, node_w, node_wy2;
    RawVector<float> node_dy_f, node_w_f;
    RawVector<std::int32_t> node_rows;
    // Histogram subtraction pool & scratch for order-free dense regression.
    RawVector<double> hist_slabs, hist_scratch;
    RawVector<double> sub_wy, sub_w, sub_wy2;
    RawVector<std::int32_t> sub_rows;
    std::vector<int> free_hist_slots;
    // L1-resident mini-presort workspace for m <= kMiniMax subtrees.
    static constexpr int kMiniMax = 128;
    RawVector<VItem> mini_lists;
    RawVector<float> mini_v;
    RawVector<std::uint8_t> mini_id;
    RawVector<float> et_exact_tile;
    RawVector<std::uint64_t> et_slots64, et_rwords;
    VItem mini_tmp[kMiniMax];
    std::vector<std::int32_t> mini_feat_slot;  // feature f -> slot index in mini_lists
    std::vector<std::int32_t> miss, sorted_rows;
    struct Bounds32 {
        alignas(16) float lo[32];
        alignas(16) float hi[32];
        alignas(16) std::int32_t nm[32];
    };
    struct Frame {
        int begin, size, depth, parent, known;
        bool left;
        double impurity;
        bool carried;  // totals stored in frame_t
        int hist_slot = -1;
        int hist_origin = 0;
        bool has_bounds = false;  // per-feature [lo, hi, nm] stored in frame_bounds
    };
    std::vector<Frame> stack;
    // Totals and total weight (plus sq_total for regression) of each pending frame.
    std::vector<double> frame_t;
    std::vector<Bounds32> frame_bounds;
};

inline std::uint32_t radix_key(float v) noexcept { return float_radix_key(v); }

// Ascending sort of (value, position) items. Order among equal values is
// irrelevant: candidate splits fall only between distinct values.
inline void sort_vitems(VItem* __restrict a, VItem* __restrict tmp, int m) noexcept {
    if (m <= 32) {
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
    if (m <= 384) {
        std::sort(a, a + m, [](const VItem& x, const VItem& y) noexcept { return x.v < y.v; });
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
// Fused single-pass gather + NEON min/max avoids re-reading `values`.
template <class LoadFloat>
inline int gather_min_max_impl(LoadFloat load, float* __restrict values, int m,
                               float& lo_out, float& hi_out) noexcept {
    float lo = std::numeric_limits<float>::infinity(), hi = -lo;
    int nm = 0, i = 0;
#if defined(__aarch64__)
    if (m >= 8) {
        float32x4_t lo0 = vdupq_n_f32(lo), lo1 = lo0, hi0 = vdupq_n_f32(hi), hi1 = hi0;
        uint32x4_t n0 = vdupq_n_u32(0), n1 = n0;
        for (; i + 8 <= m; i += 8) {
            const float32x4_t a = {load(i), load(i + 1), load(i + 2), load(i + 3)};
            const float32x4_t b = {load(i + 4), load(i + 5), load(i + 6), load(i + 7)};
            vst1q_f32(values + i, a);
            vst1q_f32(values + i + 4, b);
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
        const float v = load(i);
        values[i] = v;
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

inline int gather_min_max(const float* __restrict col, const Sample* __restrict s, float* __restrict values,
                          int m, float& lo_out, float& hi_out) noexcept {
    return gather_min_max_impl([col, s](int i) noexcept { return col[s[i].row]; }, values, m, lo_out, hi_out);
}

inline int gather_min_max_rows(const float* __restrict col, const std::int32_t* __restrict rows,
                               float* __restrict values, int m, float& lo_out, float& hi_out) noexcept {
    return gather_min_max_impl([col, rows](int i) noexcept { return col[rows[i]]; }, values, m, lo_out, hi_out);
}

inline int gather_min_max_rowx(const float* __restrict rowx_f, std::size_t stride_d,
                               const Sample* __restrict s, float* __restrict values,
                               int m, float& lo_out, float& hi_out) noexcept {
    return gather_min_max_impl(
        [rowx_f, stride_d, s](int i) noexcept { return rowx_f[std::size_t(s[i].row) * stride_d]; },
        values, m, lo_out, hi_out);
}

inline int gather_min_max_rowx_rows(const float* __restrict rowx_f, std::size_t stride_d,
                                    const std::int32_t* __restrict rows, float* __restrict values,
                                    int m, float& lo_out, float& hi_out) noexcept {
    return gather_min_max_impl(
        [rowx_f, stride_d, rows](int i) noexcept { return rowx_f[std::size_t(rows[i]) * stride_d]; },
        values, m, lo_out, hi_out);
}

// Gather 1-byte exact feature codes (0..u-1, or kNanCode=255 for NaN) and find
// [lo_c, hi_c] and missing count nm in one pass with NEON.
template <bool HasNan, class RowAt>
inline int gather_min_max_u8(const std::uint8_t* __restrict code, RowAt row_at,
                             std::uint8_t* __restrict out, int m,
                             std::uint8_t& lo_c, std::uint8_t& hi_c) noexcept {
    std::uint8_t lo = 255u, hi = 0u;
    int nm = 0, i = 0;
#if defined(__aarch64__)
    if (m >= 16) {
        uint8x16_t mn = vdupq_n_u8(255u), mx = vdupq_n_u8(0u);
        const uint8x16_t v255 = vdupq_n_u8(kNanCode);
        for (; i + 16 <= m; i += 16) {
            for (int k = 0; k < 16; ++k) out[i + k] = code[row_at(i + k)];
            const uint8x16_t v = vld1q_u8(out + i);
            mn = vminq_u8(mn, v);  // kNanCode==255 never lowers mn
            if constexpr (HasNan) {
                const uint8x16_t is_nan = vceqq_u8(v, v255);
                mx = vmaxq_u8(mx, vbicq_u8(v, is_nan));
                nm += int(vaddvq_u8(vshrq_n_u8(is_nan, 7)));
            } else {
                mx = vmaxq_u8(mx, v);
            }
        }
        lo = vminvq_u8(mn);
        hi = vmaxvq_u8(mx);
    }
#endif
    for (; i < m; ++i) {
        const std::uint8_t c = code[row_at(i)];
        out[i] = c;
        if constexpr (HasNan) {
            if (c == kNanCode) { ++nm; continue; }
        }
        if (c < lo) lo = c;
        if (c > hi) hi = c;
    }
    lo_c = lo;
    hi_c = hi;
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
// Only the Sample permutation survives a candidate. Its feature values
// are scratch space, completely overwritten on the next gather.
//
// Realised in place as: memmove of samples[nl + 1, m) down by one slot, then
// the chain s[m-1] <- s[p_1] <- s[j_1 - 1] <- s[p_2] <- s[j_2 - 1] <- ... which
// ends with saved a[nl] (to the last gap slot when b, to p_q otherwise).
namespace gathered_partition {

constexpr int kMaxWords = 2048;  // masks of up to 131072 samples on the stack (16 KB)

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

// memmove(a, a + 1, count * sizeof(T)) without a library call. The exact
// partitions shift the tail of a node by one element for every candidate,
// mostly a few dozen bytes, where the call costs more than the copy. Every
// load precedes the store that could overwrite it: the destination trails the
// source, the forward loop stores below what it loads next, and the last
// chunk is loaded before the loop.
template <class T>
__attribute__((always_inline)) inline void shift_down_one(T* a, std::size_t count) noexcept {
    unsigned char* const d = reinterpret_cast<unsigned char*>(a);
    const unsigned char* const s = d + sizeof(T);
    const std::size_t n = count * sizeof(T);
    if (n > 1024) {
        std::memmove(d, s, n);
        return;
    }
#if defined(__aarch64__)
    if (n >= 16) {
        const uint8x16_t last = vld1q_u8(s + n - 16);
        std::size_t i = 0;
        for (; i + 32 <= n; i += 32) {
            const uint8x16_t v0 = vld1q_u8(s + i);
            const uint8x16_t v1 = vld1q_u8(s + i + 16);
            vst1q_u8(d + i, v0);
            vst1q_u8(d + i + 16, v1);
        }
        if (i + 16 <= n) vst1q_u8(d + i, vld1q_u8(s + i));
        vst1q_u8(d + n - 16, last);
        return;
    }
#endif
    if (n >= 8) {
        std::uint64_t lo, hi;
        std::memcpy(&lo, s, 8);
        std::memcpy(&hi, s + n - 8, 8);
        std::memcpy(d, &lo, 8);
        std::memcpy(d + n - 8, &hi, 8);
    } else if (n >= 4) {
        std::uint32_t lo, hi;
        std::memcpy(&lo, s, 4);
        std::memcpy(&hi, s + n - 4, 4);
        std::memcpy(d, &lo, 4);
        std::memcpy(d + n - 4, &hi, 4);
    } else if (n >= 2) {
        std::uint16_t lo;
        const unsigned char hi = s[n - 1];
        std::memcpy(&lo, s, 2);
        std::memcpy(d, &lo, 2);
        d[n - 1] = hi;
    } else if (n == 1) {
        d[0] = s[0];
    }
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
inline int partition_replay(Sample* __restrict s, int m, std::uint64_t R) noexcept {
    static_assert(sizeof(Sample) == 16, "16-byte samples");
    if (m == 0) return 0;
#if defined(__aarch64__)
    auto* const bytes = reinterpret_cast<std::uint8_t*>(s);
    uint8x16_t cur = vld1q_u8(bytes);
#else
    Sample cur = s[0];
#endif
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
        ps += long(1 - r);
        pe -= long(r);
        cur = nxt;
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
inline int partition_word(Sample* __restrict s, int m, std::uint64_t R) noexcept {
    constexpr std::uint64_t kTop = std::uint64_t(1) << 63;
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
        dst = g;
    }
    // b: dst <- saved. Otherwise the last hole takes saved.
    Sample scratch;
    const Sample moved = s[b ? long(nl) : p_last];
    *(b ? &scratch : dst) = moved;
    *(b ? dst : s + p_last) = saved;
    return nl;
}

// m > 64. word(w) = right bits of [64 w, 64 w + 64) (bits from m on: anything).
template <class Word>
__attribute__((always_inline)) inline int partition_chain(Sample* __restrict s, int m, int nr, Word word) noexcept {
    const int nl = m - nr;
    if (nr == 0) return m;
    const Sample saved = s[nl];
    const bool b = (word(nl >> 6) >> (nl & 63)) & 1;
    shift_down_one(s + nl, std::size_t(m - nl - 1));
    Sample* dst = s + (m - 1);
    const long hw_end = (long(nl) + 63) >> 6;
    const long g_first = (long(nl) + 1) >> 6;
    const long g_last = (long(m) - 1) >> 6;
    long gw = g_last;
    std::uint64_t rg = 0;  // fillers of the current word, bit-reversed: bit k <-> position gtop - k
    long gtop = 0;         // the filler at j = gtop - k now sits at s[j - 1]
    for (long hw = 0; hw < hw_end; ++hw) {
        std::uint64_t hbits = word(hw);
        if (hw == hw_end - 1) hbits &= low_bits(nl - int(hw << 6));
        Sample* const hs = s + (hw << 6);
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
                    continue;
                }
            }
            const long j = gtop - __builtin_ctzll(rg);
            rg &= rg - 1;
            hs[kp] = s[j - 1];
            dst = s + (j - 1);
        }
    }
    if (b) *dst = saved;
    return nl;
}

template <bool ML>
inline int partition_large(Sample* __restrict s, const float* __restrict values, int m, float F) noexcept {
    if (m <= kMaxWords * 64) {  // masks once, kept on the stack
        std::uint64_t words[kMaxWords];
        int nr = 0;
        for (int w = 0; w * 64 < m; ++w) {
            const int n = std::min(64, m - w * 64);
            words[w] = right_bits<ML>(values + w * 64, n, F);
            nr += __builtin_popcountll(words[w]);
        }
        return partition_chain(s, m, nr, [&words](long w) { return words[w]; });
    }
    const int nr = count_right<ML>(values, m, F);  // larger nodes recompute the masks
    return partition_chain(s, m, nr, [values, m, F](long w) {
        const long b = w << 6;
        return right_bits<ML>(values + b, int(std::min<long>(64, m - b)), F);
    });
}

template <bool ML>
inline int partition(Sample* __restrict s, const float* __restrict values, int m, float F) noexcept {
    if (m <= 28) return partition_replay(s, m, right_bits<ML>(values, m, F));
    if (m <= 64) return partition_word(s, m, right_bits<ML>(values, m, F));
    return partition_large<ML>(s, values, m, F);
}

// 1-byte exact code counterpart of gathered_partition::partition.
// Produces the bit-identical Sample permutation as partition_gathered on float32.
// With cut < kNanCode (255):
//   !ML: right <=> c > cut          (NaN=255 > cut -> right)
//    ML: right <=> c > cut && c != 255  (NaN=255 -> left)
template <bool ML>
inline bool goes_right_u8(std::uint8_t c, std::uint8_t cut) noexcept {
    return ML ? (c > cut && c != kNanCode) : (c > cut);
}

#if defined(__aarch64__)
template <bool ML>
inline uint8x16_t right_lanes_u8(uint8x16_t x, uint8x16_t vcut) noexcept {
    const uint8x16_t gt = vcgtq_u8(x, vcut);
    if constexpr (ML) return vbicq_u8(gt, vceqq_u8(x, vdupq_n_u8(kNanCode)));
    return gt;
}

template <bool ML>
inline std::uint64_t right_bits64_u8(const std::uint8_t* __restrict p, uint8x16_t vcut) noexcept {
    static const std::uint8_t kWeights[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x16_t w = vld1q_u8(kWeights);
    const uint8x16_t b0 = right_lanes_u8<ML>(vld1q_u8(p), vcut);
    const uint8x16_t b1 = right_lanes_u8<ML>(vld1q_u8(p + 16), vcut);
    const uint8x16_t b2 = right_lanes_u8<ML>(vld1q_u8(p + 32), vcut);
    const uint8x16_t b3 = right_lanes_u8<ML>(vld1q_u8(p + 48), vcut);
    uint8x16_t s0 = vpaddq_u8(vandq_u8(b0, w), vandq_u8(b1, w));
    const uint8x16_t s1 = vpaddq_u8(vandq_u8(b2, w), vandq_u8(b3, w));
    s0 = vpaddq_u8(s0, s1);
    s0 = vpaddq_u8(s0, s0);
    return vgetq_lane_u64(vreinterpretq_u64_u8(s0), 0);
}
#endif

template <bool ML>
inline std::uint64_t right_bits_u8(const std::uint8_t* __restrict bv, int n, std::uint8_t cut) noexcept {
#if defined(__aarch64__)
    if (n == 64) return right_bits64_u8<ML>(bv, vdupq_n_u8(cut));
    if (n >= 16) {
        std::uint8_t pad[64] = {};
        std::memcpy(pad, bv, std::size_t(n));
        return right_bits64_u8<ML>(pad, vdupq_n_u8(cut)) & low_bits(n);
    }
#endif
    std::uint64_t bits = 0;
    for (int i = 0; i < n; ++i) bits |= std::uint64_t(goes_right_u8<ML>(bv[i], cut)) << i;
    return bits;
}

template <bool ML>
inline int count_right_u8(const std::uint8_t* __restrict bv, int m, std::uint8_t cut) noexcept {
    int i = 0, c = 0;
#if defined(__aarch64__)
    const uint8x16_t vcut = vdupq_n_u8(cut);
    for (; i + 64 <= m; i += 64) {
        const uint8x16_t a0 = vshrq_n_u8(right_lanes_u8<ML>(vld1q_u8(bv + i), vcut), 7);
        const uint8x16_t a1 = vshrq_n_u8(right_lanes_u8<ML>(vld1q_u8(bv + i + 16), vcut), 7);
        const uint8x16_t a2 = vshrq_n_u8(right_lanes_u8<ML>(vld1q_u8(bv + i + 32), vcut), 7);
        const uint8x16_t a3 = vshrq_n_u8(right_lanes_u8<ML>(vld1q_u8(bv + i + 48), vcut), 7);
        c += int(vaddvq_u8(vaddq_u8(vaddq_u8(a0, a1), vaddq_u8(a2, a3))));
    }
#endif
    for (; i < m; ++i) c += int(goes_right_u8<ML>(bv[i], cut));
    return c;
}

template <bool ML>
inline int partition_u8(Sample* __restrict s, const std::uint8_t* __restrict bv, int m,
                        std::uint8_t cut) noexcept {
    if (m <= 28) return partition_replay(s, m, right_bits_u8<ML>(bv, m, cut));
    if (m <= 64) return partition_word(s, m, right_bits_u8<ML>(bv, m, cut));
    if (m <= kMaxWords * 64) {
        std::uint64_t words[kMaxWords];
        int nr = 0;
        for (int w = 0; w * 64 < m; ++w) {
            const int n = std::min(64, m - w * 64);
            words[w] = right_bits_u8<ML>(bv + w * 64, n, cut);
            nr += __builtin_popcountll(words[w]);
        }
        return partition_chain(s, m, nr, [&words](long w) { return words[w]; });
    }
    const int nr = count_right_u8<ML>(bv, m, cut);
    return partition_chain(s, m, nr, [bv, m, cut](long w) {
        const long b = w << 6;
        return right_bits_u8<ML>(bv + b, int(std::min<long>(64, m - b)), cut);
    });
}

}  // namespace gathered_partition

#if defined(__aarch64__)
// scikit-learn's partition of a node with at most 16 samples, on an order
// held in one NEON register (lane = position, byte = sample). Each candidate
// split's partition depends on the order the previous one left, so a node's
// partitions form one dependency chain. In memory, each link stores the
// order and loads it back; here a link is a few table lookups. Every
// candidate's decisions are known beforehand as a mask over the samples, and
// the right bits by position are one TBL away.
//
// The partition depends only on which positions go right (R). With
// nl = m - popcount(R), a position below nl keeps its element unless that
// element goes right (a hole); a position from nl on takes the element above
// it. The k-th hole from the bottom takes the k-th left element above nl from
// the top (a gap). The holes' elements fill m - 1 and then the position under
// each gap, in order. The element at nl takes the last of those positions if
// it goes right, and the last hole if it goes left.
namespace small_partition {

struct Tables8 {
    // perm[base(m) + R]: source position of each lane after partitioning m <= 8 lanes.
    std::uint8_t perm[511][8];
    static constexpr int base(int m) noexcept { return (1 << m) - 1; }
    constexpr Tables8() : perm{} {
        for (int m = 0; m <= 8; ++m)
            for (int R = 0; R < (1 << m); ++R) {
                std::uint8_t a[8] = {0, 1, 2, 3, 4, 5, 6, 7};
                int p = 0, e = m;
                while (p < e) {
                    if (((R >> a[p]) & 1) == 0) {
                        ++p;
                    } else {
                        --e;
                        const std::uint8_t t = a[p];
                        a[p] = a[e];
                        a[e] = t;
                    }
                }
                for (int i = 0; i < 8; ++i) perm[base(m) + R][i] = a[i];
            }
    }
};

struct Tables16 {
    std::uint8_t compress[256][8];  // set-bit positions of a byte, ascending, padded with 0
    std::uint8_t rank[256][8];      // rank of each set bit among the set bits, 0xFF for clear bits
    std::uint8_t join[9][9][16];    // lanes [0, a) <- [0, a), [a, a + b) <- [8, 8 + b), the rest 0xFF
    std::uint8_t cnt[256];
    constexpr Tables16() : compress{}, rank{}, join{}, cnt{} {
        for (int v = 0; v < 256; ++v) {
            int c = 0;
            for (int i = 0; i < 8; ++i) rank[v][i] = 0xFF;
            for (int i = 0; i < 8; ++i)
                if ((v >> i) & 1) {
                    compress[v][c] = std::uint8_t(i);
                    rank[v][i] = std::uint8_t(c);
                    ++c;
                }
            cnt[v] = std::uint8_t(c);
        }
        for (int a = 0; a <= 8; ++a)
            for (int b = 0; b <= 8; ++b)
                for (int i = 0; i < 16; ++i)
                    join[a][b][i] = i < a ? std::uint8_t(i) : (i < a + b ? std::uint8_t(8 + i - a) : std::uint8_t(0xFF));
    }
};

// m <= 5: a node's order is one of m! permutations (state 0 = entry order),
// and a partition is one table step: next[state][right samples] -> state.
struct TablesTiny {
    static constexpr int kPermOff[6] = {0, 0, 0, 2, 8, 32};      // states of m = 2, 3, 4, 5
    static constexpr int kNextOff[6] = {0, 0, 0, 8, 56, 440};
    std::uint8_t perm[152][8];  // sample at each position, by state
    std::uint8_t next[4280];
    static constexpr int factorial(int n) noexcept { return n <= 1 ? 1 : n * factorial(n - 1); }
    static constexpr int rank(const std::uint8_t* p, int m) noexcept {  // Lehmer code
        int r = 0;
        for (int i = 0; i < m; ++i) {
            int c = 0;
            for (int j = i + 1; j < m; ++j) c += p[j] < p[i];
            r += c * factorial(m - 1 - i);
        }
        return r;
    }
    constexpr TablesTiny() : perm{}, next{} {
        for (int m = 2; m <= 5; ++m) {
            const int states = factorial(m);
            for (int s = 0; s < states; ++s) {
                std::uint8_t avail[8] = {0, 1, 2, 3, 4, 5, 6, 7};
                int n = m, r = s;
                for (int i = 0; i < m; ++i) {  // unrank
                    const int f = factorial(m - 1 - i), k = r / f;
                    r -= k * f;
                    perm[kPermOff[m] + s][i] = avail[k];
                    for (int j = k; j + 1 < n; ++j) avail[j] = avail[j + 1];
                    --n;
                }
                for (int i = m; i < 8; ++i) perm[kPermOff[m] + s][i] = std::uint8_t(i);
            }
            for (int s = 0; s < states; ++s)
                for (int rm = 0; rm < (1 << m); ++rm) {
                    std::uint8_t a[8] = {};
                    for (int i = 0; i < m; ++i) a[i] = perm[kPermOff[m] + s][i];
                    int p = 0, e = m;
                    while (p < e) {
                        if (((rm >> a[p]) & 1) == 0) {
                            ++p;
                        } else {
                            --e;
                            const std::uint8_t t = a[p];
                            a[p] = a[e];
                            a[e] = t;
                        }
                    }
                    next[kNextOff[m] + (s << m) + rm] = std::uint8_t(rank(a, m));
                }
        }
    }
};

inline constexpr Tables8 kTables8{};
inline constexpr Tables16 kTables16{};
inline constexpr TablesTiny kTablesTiny{};
alignas(16) inline constexpr std::uint8_t kLane[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
alignas(16) inline constexpr std::uint8_t kBit[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};

// Lanes of a sample mask: 0xFF where sample (lane) i has bit i set.
__attribute__((always_inline)) inline uint8x8_t expand8(unsigned mask) noexcept {
    return vtst_u8(vdup_n_u8(std::uint8_t(mask)), vld1_u8(kBit));
}
__attribute__((always_inline)) inline uint8x16_t expand16(unsigned mask) noexcept {
    return vtstq_u8(vcombine_u8(vdup_n_u8(std::uint8_t(mask)), vdup_n_u8(std::uint8_t(mask >> 8))), vld1q_u8(kBit));
}
__attribute__((always_inline)) inline unsigned movemask8(uint8x8_t v) noexcept {
    return vaddv_u8(vand_u8(v, vld1_u8(kBit)));
}
__attribute__((always_inline)) inline unsigned movemask16(uint8x16_t v) noexcept {
    const uint8x16_t t = vandq_u8(v, vld1q_u8(kBit));
    return unsigned(vaddv_u8(vget_low_u8(t))) | (unsigned(vaddv_u8(vget_high_u8(t))) << 8);
}

// Right bits by position of the samples in `ord` whose bit is set in `dec` lanes.
__attribute__((always_inline)) inline unsigned right8(uint8x8_t dec, uint8x8_t ord) noexcept {
    return movemask8(vtbl1_u8(dec, ord));
}
__attribute__((always_inline)) inline unsigned right16(uint8x16_t dec, uint8x16_t ord, unsigned lowm) noexcept {
    return movemask16(vqtbl1q_u8(dec, ord)) & lowm;  // lanes from m on hold stale samples
}

// m <= 8: one table lookup. Lanes from m on stay in place.
__attribute__((always_inline)) inline uint8x8_t partition8(uint8x8_t ord, const std::uint8_t* perm_m,
                                                           unsigned R) noexcept {
    return vtbl1_u8(ord, vld1_u8(perm_m + 8u * R));
}

__attribute__((always_inline)) inline unsigned rbit16(unsigned x) noexcept {
    return __builtin_bitreverse32(x) >> 16;
}
// Set-bit positions of a 16-bit mask, ascending; lanes past the count hold `pad`.
__attribute__((always_inline)) inline uint8x16_t compress16(unsigned mask, std::uint8_t pad) noexcept {
    const unsigned lo = mask & 255u, hi = mask >> 8;
    const uint8x8_t a = vld1_u8(kTables16.compress[lo]);
    const uint8x8_t b = vadd_u8(vld1_u8(kTables16.compress[hi]), vdup_n_u8(8));
    const uint8x16_t j = vld1q_u8(kTables16.join[kTables16.cnt[lo]][kTables16.cnt[hi]]);
    return vqtbx1q_u8(vdupq_n_u8(pad), vcombine_u8(a, b), j);
}
// Each lane's rank among the set lanes of a 16-bit mask; 0xFF (outside TBL range) for clear lanes.
__attribute__((always_inline)) inline uint8x16_t rank16(unsigned mask) noexcept {
    const unsigned lo = mask & 255u, hi = mask >> 8;
    return vcombine_u8(vld1_u8(kTables16.rank[lo]),
                       vqadd_u8(vld1_u8(kTables16.rank[hi]), vdup_n_u8(kTables16.cnt[lo])));
}
__attribute__((always_inline)) inline uint8x16_t reverse16(uint8x16_t v) noexcept {
    const uint8x16_t r = vrev64q_u8(v);
    return vextq_u8(r, r, 8);
}

// m <= 16, R = right bits by position (none from m on), nl = m - popcount(R).
__attribute__((always_inline)) inline uint8x16_t partition16(uint8x16_t ord, unsigned R, int m, int nl) noexcept {
    const uint8x16_t lane = vld1q_u8(kLane);
    const unsigned lowm = (1u << m) - 1u;
    const unsigned holes = R & ((1u << nl) - 1u);
    const unsigned gaps = ~R & lowm & ~((2u << nl) - 1u);
    // Lanes j whose j + 1 is a gap, and m - 1 when anything goes right: they take holes, counting down.
    const unsigned takers = (gaps | (unsigned(R != 0u) << m)) >> 1;
    uint8x16_t idx = vsubq_u8(lane, vcgeq_u8(lane, vdupq_n_u8(std::uint8_t(nl))));  // j + (j >= nl)
    const uint8x16_t gap_down = vsubq_u8(vdupq_n_u8(15), compress16(rbit16(gaps), std::uint8_t(15 - nl)));
    const uint8x16_t hole_up = compress16(holes, std::uint8_t(nl));
    idx = vqtbx1q_u8(idx, gap_down, rank16(holes));
    idx = vqtbx1q_u8(idx, hole_up, reverse16(rank16(rbit16(takers))));
    return vqtbl1q_u8(ord, idx);
}

}  // namespace small_partition
#endif

// The 32nd power of the xorshift32 map, which is linear over GF(2), as XORs
// of four byte-table lookups.
struct DrawJump {
    std::uint32_t t[4][256];
    static constexpr std::uint32_t step(std::uint32_t s) noexcept {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return s;
    }
    constexpr DrawJump() : t{} {
        for (int b = 0; b < 4; ++b)
            for (int v = 0; v < 256; ++v) {
                std::uint32_t s = std::uint32_t(v) << (8 * b);
                for (int i = 0; i < 32; ++i) s = step(s);
                t[b][v] = s;
            }
    }
    std::uint32_t operator()(std::uint32_t s) const noexcept {
        return t[0][s & 255u] ^ t[1][(s >> 8) & 255u] ^ t[2][(s >> 16) & 255u] ^ t[3][s >> 24];
    }
};
inline constexpr DrawJump kDrawJump{};

// scikit-learn's splitter draws come from one xorshift32 state, so inline
// draws form a chain of dependent shift-and-xor steps, and a small node
// spends much of its time waiting on it. The stream does not depend on the
// data, only on how many draws each node takes, so it can be generated ahead:
// eight lanes each produce 32 consecutive states, lane L starting 32 L steps
// on (kDrawJump). Reads then follow the stream with no chain between draws.
struct DrawStream {
    static constexpr int kLanes = 8, kSteps = 32, kSize = kLanes * kSteps;

    alignas(16) std::uint32_t buf[kSize];
    int pos = kSize;
    bool used = false;
    std::uint32_t state;  // raw state after the last generated value

    // forest_draw replaces a zero seed with 1 before its first step.
    explicit DrawStream(std::uint32_t seed) noexcept : state(seed ? seed : 1u) {}

    // Readers take buf[pos++] & 0x7fffffff as the next forest_draw result,
    // calling refill() first when pos reaches kSize.
    void refill() noexcept {
        std::uint32_t lane[kLanes];
        lane[0] = state;
        for (int l = 1; l < kLanes; ++l) lane[l] = kDrawJump(lane[l - 1]);
        for (int i = 0; i < kSteps; ++i)
            for (int l = 0; l < kLanes; ++l) {
                lane[l] = DrawJump::step(lane[l]);
                buf[l * kSteps + i] = lane[l];
            }
        state = lane[kLanes - 1];
        pos = 0;
        used = true;
    }
    // The seed forest_draw would hold after the same draws.
    std::uint32_t seed_after(std::uint32_t seed) const noexcept { return used ? buf[pos - 1] : seed; }
};

class Builder {
public:
    // `xlogx` (k * ln k for k = 0..xlogx_size-1) enables exact candidate
    // screening when every weight is an integer; see `screened`.
    Builder(const Dataset& ds, const Criterion& crit, const Params& p, Workspace& ws,
            const double* xlogx = nullptr, std::size_t xlogx_size = 0, int tree_workers = 1)
        : ds_(ds), crit_(crit), p_(p), ws_(ws), xlogx_(xlogx), xlogx_size_(xlogx_size),
          tree_workers_(tree_workers) {}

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
                ws_.sp_feat.assign(std::size_t(d), SpFeatSum{0u, -1, 0, 0.f, 0.f, 0., 0.});
                ws_.epoch = 0;
            }
        }
        lists_ = false;

        int size = grouped ? n : 0;
        total_w_ = size;
        bool integral = true;
        unit_w_ = true;
        double max_w = 0.;
        if (!grouped) {
            Sample* root = ws_.bank[0].data();
            const bool single = ds_.outputs == 1 && !reg_;  // regression rows carry no class
            for (int r = 0; r < n; ++r) {
                const double w = weights[r];
                total_w_ += w;
                integral = integral && w == std::floor(w);
                unit_w_ = unit_w_ && (w == 0. || w == 1.);
                if (w > max_w) max_w = w;
                if (w != 0.) {
                    if (ds_.sparse) ws_.slot[std::size_t(r)] = size;
                    root[size++] = {r, single ? ds_.lab[std::size_t(r)] : 0, w};
                }
            }
        }
        // Single-output regression with integer weights: pack (row, int32_w, double_y)
        // directly into the 16-byte Sample struct to eliminate random target gathers.
        packed_reg_ = reg_ && ds_.outputs == 1 && !grouped && integral && max_w <= double(INT32_MAX);
        if (packed_reg_) {
            Sample* root = ws_.bank[0].data();
            const double* __restrict y = ds_.target;
            for (int i = 0; i < size; ++i) {
                root[i].y = std::int32_t(root[i].w);
                root[i].w = y[root[i].row];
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
        if (reg_) faithful_ = !ds_.order_free || ds_.presort || p_.faithful > 0;
        else faithful_ = p_.faithful >= 0 && (p_.faithful > 0 || !integral || total_w_ >= 9.0e15);
        if (ds_.random_splitter) {
            // Order-keeping sparse extraction swaps rows in place; order-free
            // regression sparse uses non-mutating node_sums_ instead.
            // The legacy dense NaN range scan also depends on sample order.
            faithful_ = faithful_ || (ds_.sparse && !reg_) || (ds_.any_nan && p_.legacy_splitter);
            if (ds_.bins.qcol || !ds_.codes.empty()) ws_.byte_vals.resize(std::size_t(n));
            if (!ds_.bins.qcol && !ds_.sparse) ws_.vals.resize(std::size_t(n));
            screen_ = false;
        }
        if (faithful_) screen_ = false;
        node_sums_ = !faithful_ && reg_;
        presort_ = faithful_ && reg_ && ds_.presort && !grouped && size > 0;
        root_identity_ = !grouped && !ds_.sparse && size == n;
        cur_is_root_ = false;
        all_listed_ = false;
        if (presort_) {
            init_lists(weights, size);
            all_listed_ = true;
            for (int f = 0; f < d; ++f) {
                if (!ds_.constant[std::size_t(f)] && !ds_.listed[std::size_t(f)]) {
                    all_listed_ = false;
                    break;
                }
            }
        }

        // Configure two-stage quantile histogram engine + subtraction pool for order-free dense RF,
        // exact-code histogram subtraction for order-free quantized ET,
        // OR sparse nonzero histogram subtraction for approx-order discrete sparse RF/ET!
        use_qhist_ = node_sums_ && !ds_.sparse && ds_.has_qbins && (!ds_.random_splitter || ds_.all_q_exact);
        use_sp_hist_ = node_sums_ && ds_.sparse && ds_.approx_order() && ds_.sp_all_coded &&
                       ds_.outputs == 1 && ds_.sp_total_bins > 0 && ds_.d <= 2 * p_.max_features;
#if defined(__aarch64__)
        et_neon4_direct_ = ds_.approx_order() && ds_.random_splitter && node_sums_ && !ds_.sparse &&
                           !use_qhist_ && !ds_.bins.qcol && ds_.rowx != nullptr &&
                           ds_.outputs <= kRegisterOutputs && p_.max_features >= ds_.d &&
                           !p_.legacy_splitter && ds_.d <= 256;
#else
        et_neon4_direct_ = false;
#endif
        carry_bounds_ = false;
        use_hist_sub_ = false;
        unit_bin_ = (use_qhist_ && ds_.all_q_exact && unit_w_) || (use_sp_hist_ && unit_w_);
        if (use_sp_hist_) {
            hist_min_ = 32;
            bin_stride_ = unit_bin_ ? 2 : 3;
            slab_doubles_ = ds_.sp_total_bins * std::size_t(bin_stride_);
            const std::size_t slab_bytes = slab_doubles_ * sizeof(double);
            if (slab_bytes <= (2u << 20)) {
                const int cap_slots = tree_workers_ > 1 ? 48 : 24;
                const std::size_t budget_bytes = tree_workers_ > 1 ? (8u << 20) : (4u << 20);
                const int max_slots =
                    std::clamp(int(budget_bytes / std::max<std::size_t>(slab_bytes, 1u)), 4, cap_slots);
                ws_.hist_slabs.resize(std::size_t(max_slots) * slab_doubles_);
                ws_.free_hist_slots.clear();
                ws_.free_hist_slots.reserve(std::size_t(max_slots));
                for (int s = max_slots - 1; s >= 0; --s) ws_.free_hist_slots.push_back(s);
                use_hist_sub_ = true;
            } else {
                use_sp_hist_ = false;
            }
        } else {
            hist_min_ = ds_.all_q_exact ? std::max(16, ds_.max_qbins) : 128;
            bin_stride_ = ds_.all_q_exact ? (unit_bin_ ? (ds_.outputs + 1) : (ds_.outputs + 2))
                                          : (ds_.outputs + 3);
            slab_doubles_ = ds_.q_total_bins * std::size_t(bin_stride_);
            if (use_qhist_ && slab_doubles_ > 0 && ds_.d <= 2 * p_.max_features) {
                const std::size_t slab_bytes = slab_doubles_ * sizeof(double);
                if (slab_bytes <= (2u << 20)) {
                    const int cap_slots = tree_workers_ > 1 ? 48 : 24;
                    const std::size_t budget_bytes = tree_workers_ > 1 ? (8u << 20) : (4u << 20);
                    const int max_slots =
                        std::clamp(int(budget_bytes / std::max<std::size_t>(slab_bytes, 1u)), 4, cap_slots);
                    ws_.hist_slabs.resize(std::size_t(max_slots) * slab_doubles_);
                    ws_.free_hist_slots.clear();
                    ws_.free_hist_slots.reserve(std::size_t(max_slots));
                    for (int s = max_slots - 1; s >= 0; --s) ws_.free_hist_slots.push_back(s);
                    use_hist_sub_ = true;
                }
            }
            if (use_qhist_) {
                const std::size_t max_feat_doubles = std::size_t(ds_.max_qbins + 1) * std::size_t(bin_stride_);
                if (ws_.hist_scratch.size() < max_feat_doubles) ws_.hist_scratch.resize(max_feat_doubles);
            }
        }

        out.nodes.clear();
        out.counts.clear();
        out.missing_left.clear();
        out.depth = 0;
        // A regression node stores its sums and its weight; their quotient is
        // the node's mean, as scikit-learn computes it.
        const bool store_weight = reg_ || !integral || total_w_ >= 9.0e15;
        const std::size_t value_stride = std::size_t(ds_.outputs) * std::size_t(ds_.max_k) + store_weight;
        // With integer weights every class sum is exact, so a child's totals
        // follow from its parent's and its sibling's without another pass.
        const bool carry = !reg_ && integral && total_w_ < 9.0e15;

        const bool use_par_subtrees =
            tree_workers_ > 1 && ds_.approx_order() && !grouped && reg_ && p_.max_depth >= 4 &&
            size >= 512 && ds_.outputs <= kRegisterOutputs && !p_.legacy_splitter && !ds_.bins.qcol;
        if (use_par_subtrees) {
            build_parallel_subtrees(size, store_weight, value_stride, out);
            return;
        }

        const bool use_par_exact_subtrees =
            tree_workers_ > 1 && faithful_ && !ds_.order_free && !grouped && reg_ &&
            ds_.outputs == 1 && !ds_.sparse && !ds_.any_nan && !p_.legacy_splitter &&
            size >= 1024 && p_.max_depth >= 64 && p_.min_split <= 2 && p_.min_leaf == 1 &&
            p_.min_weight_leaf == 0. && p_.min_decrease == 0. && p_.max_features >= d &&
            ((presort_ && all_listed_) || (ds_.random_splitter && packed_reg_ && ds_.rowx != nullptr));
        if (use_par_exact_subtrees) {
            bool all_clean = true;
            for (int f = 0; f < d; ++f) {
                if (ds_.constant[std::size_t(f)]) { all_clean = false; break; }
            }
            if (all_clean && build_parallel_exact_subtrees(size, store_weight, value_stride, out)) {
                return;
            }
        }

        ws_.stack.clear();
        ws_.stack.push_back({0, size, 0, -1, 0, false, std::numeric_limits<double>::infinity(), false, -1, 0, false});
        bool first = true;
        run_dfs_loop(grouped, carry, store_weight, value_stride, size, first, out);
    }

private:
#if defined(__aarch64__)
    template <int NV, bool HAS_NAN, bool ML>
    static void fused_part_bounds_packed_neon(const Sample* __restrict s_in, Sample* __restrict s_out,
                                              const float* __restrict rx, std::size_t sd, int bf, double thr,
                                              int m, int& left_i, int& right_i,
                                              double& cl0, double& wl, double& sq_l,
                                              double& cr0, double& wr, double& sq_r,
                                              Workspace::Bounds32& lb, Workspace::Bounds32& rb, int d) noexcept {
        const float inf_f = std::numeric_limits<float>::infinity();
        const float32x4_t v_inf = vdupq_n_f32(inf_f);
        const float32x4_t v_ninf = vdupq_n_f32(-inf_f);
        float32x4_t lo_l[NV], hi_l[NV], lo_r[NV], hi_r[NV];
        uint32x4_t nm_l[NV], nm_r[NV];
        for (int g = 0; g < NV; ++g) {
            lo_l[g] = v_inf; hi_l[g] = v_ninf;
            lo_r[g] = v_inf; hi_r[g] = v_ninf;
            if constexpr (HAS_NAN) { nm_l[g] = vdupq_n_u32(0u); nm_r[g] = vdupq_n_u32(0u); }
        }
        const int d4 = NV * 4;
        float t_lo_l[4], t_hi_l[4], t_lo_r[4], t_hi_r[4];
        int t_nm_l[4] = {}, t_nm_r[4] = {};
        for (int f = d4; f < d; ++f) {
            const int k = f - d4;
            t_lo_l[k] = inf_f; t_hi_l[k] = -inf_f;
            t_lo_r[k] = inf_f; t_hi_r[k] = -inf_f;
        }
        double c0 = 0., r0 = 0., wl_s = 0., wr_s = 0., sql = 0., sqr = 0.;
        int li = left_i, ri = right_i;
        for (int i = 0; i < m; ++i) {
            const Sample si = s_in[i];
            const float* __restrict rp = rx + std::size_t(si.row) * sd;
            const float vb = rp[bf];
            const bool take = ML ? !(double(vb) > thr) : (double(vb) <= thr);
            const int at = take ? li : ri;
            s_out[at] = si;
            li += take;
            ri += !take;
            const double wk = double(si.y);
            const double w_l = take ? wk : 0.;
            const double w_r = take ? 0. : wk;
            const double pl = w_l * si.w;
            const double pr = w_r * si.w;
            c0 += pl; sql = std::fma(pl, si.w, sql); wl_s += w_l;
            r0 += pr; sqr = std::fma(pr, si.w, sqr); wr_s += w_r;

            const uint32x4_t m_l = vdupq_n_u32(take ? 0xFFFFFFFFu : 0u);
            for (int g = 0; g < NV; ++g) {
                const float32x4_t v = vld1q_f32(rp + g * 4);
                lo_l[g] = vminnmq_f32(lo_l[g], vbslq_f32(m_l, v, v_inf));
                hi_l[g] = vmaxnmq_f32(hi_l[g], vbslq_f32(m_l, v, v_ninf));
                lo_r[g] = vminnmq_f32(lo_r[g], vbslq_f32(m_l, v_inf, v));
                hi_r[g] = vmaxnmq_f32(hi_r[g], vbslq_f32(m_l, v_ninf, v));
                if constexpr (HAS_NAN) {
                    const uint32x4_t is_nan = vmvnq_u32(vceqq_f32(v, v));
                    nm_l[g] = vsubq_u32(nm_l[g], vandq_u32(is_nan, m_l));
                    nm_r[g] = vsubq_u32(nm_r[g], vbicq_u32(is_nan, m_l));
                }
            }
            for (int f = d4; f < d; ++f) {
                const int k = f - d4;
                const float vf = rp[f];
                if constexpr (HAS_NAN) {
                    if (vf != vf) {
                        t_nm_l[k] += take;
                        t_nm_r[k] += !take;
                        continue;
                    }
                }
                if (take) { if (vf < t_lo_l[k]) t_lo_l[k] = vf; if (vf > t_hi_l[k]) t_hi_l[k] = vf; }
                else { if (vf < t_lo_r[k]) t_lo_r[k] = vf; if (vf > t_hi_r[k]) t_hi_r[k] = vf; }
            }
        }
        left_i = li; right_i = ri;
        cl0 = c0; wl = wl_s; sq_l = sql;
        cr0 = r0; wr = wr_s; sq_r = sqr;
        for (int g = 0; g < NV; ++g) {
            vst1q_f32(lb.lo + g * 4, lo_l[g]); vst1q_f32(lb.hi + g * 4, hi_l[g]);
            vst1q_f32(rb.lo + g * 4, lo_r[g]); vst1q_f32(rb.hi + g * 4, hi_r[g]);
            if constexpr (HAS_NAN) {
                vst1q_s32(lb.nm + g * 4, vreinterpretq_s32_u32(nm_l[g]));
                vst1q_s32(rb.nm + g * 4, vreinterpretq_s32_u32(nm_r[g]));
            } else {
                vst1q_s32(lb.nm + g * 4, vdupq_n_s32(0));
                vst1q_s32(rb.nm + g * 4, vdupq_n_s32(0));
            }
        }
        for (int f = d4; f < d; ++f) {
            const int k = f - d4;
            lb.lo[f] = t_lo_l[k]; lb.hi[f] = t_hi_l[k]; lb.nm[f] = t_nm_l[k];
            rb.lo[f] = t_lo_r[k]; rb.hi[f] = t_hi_r[k]; rb.nm[f] = t_nm_r[k];
        }
    }

    template <int NV, bool HAS_NAN, bool ML>
    static void fused_part_bounds_scatter_neon(const Sample* __restrict s_in, Sample* __restrict s_out,
                                               const float* __restrict rx, std::size_t sd, int bf, double thr,
                                               int m, int& left_i, int& right_i,
                                               Workspace::Bounds32& lb, Workspace::Bounds32& rb, int d) noexcept {
        const float inf_f = std::numeric_limits<float>::infinity();
        const float32x4_t v_inf = vdupq_n_f32(inf_f);
        const float32x4_t v_ninf = vdupq_n_f32(-inf_f);
        float32x4_t lo_l[NV], hi_l[NV], lo_r[NV], hi_r[NV];
        uint32x4_t nm_l[NV], nm_r[NV];
        for (int g = 0; g < NV; ++g) {
            lo_l[g] = v_inf; hi_l[g] = v_ninf;
            lo_r[g] = v_inf; hi_r[g] = v_ninf;
            if constexpr (HAS_NAN) { nm_l[g] = vdupq_n_u32(0u); nm_r[g] = vdupq_n_u32(0u); }
        }
        const int d4 = NV * 4;
        float t_lo_l[4], t_hi_l[4], t_lo_r[4], t_hi_r[4];
        int t_nm_l[4] = {}, t_nm_r[4] = {};
        for (int f = d4; f < d; ++f) {
            const int k = f - d4;
            t_lo_l[k] = inf_f; t_hi_l[k] = -inf_f;
            t_lo_r[k] = inf_f; t_hi_r[k] = -inf_f;
        }
        int li = left_i, ri = right_i;
        for (int i = 0; i < m; ++i) {
            const Sample si = s_in[i];
            const float* __restrict rp = rx + std::size_t(si.row) * sd;
            const float vb = rp[bf];
            const bool take = ML ? !(double(vb) > thr) : (double(vb) <= thr);
            const int at = take ? li : ri;
            s_out[at] = si;
            li += take;
            ri += !take;
            const uint32x4_t m_l = vdupq_n_u32(take ? 0xFFFFFFFFu : 0u);
            for (int g = 0; g < NV; ++g) {
                const float32x4_t v = vld1q_f32(rp + g * 4);
                lo_l[g] = vminnmq_f32(lo_l[g], vbslq_f32(m_l, v, v_inf));
                hi_l[g] = vmaxnmq_f32(hi_l[g], vbslq_f32(m_l, v, v_ninf));
                lo_r[g] = vminnmq_f32(lo_r[g], vbslq_f32(m_l, v_inf, v));
                hi_r[g] = vmaxnmq_f32(hi_r[g], vbslq_f32(m_l, v_ninf, v));
                if constexpr (HAS_NAN) {
                    const uint32x4_t is_nan = vmvnq_u32(vceqq_f32(v, v));
                    nm_l[g] = vsubq_u32(nm_l[g], vandq_u32(is_nan, m_l));
                    nm_r[g] = vsubq_u32(nm_r[g], vbicq_u32(is_nan, m_l));
                }
            }
            for (int f = d4; f < d; ++f) {
                const int k = f - d4;
                const float vf = rp[f];
                if constexpr (HAS_NAN) {
                    if (vf != vf) { t_nm_l[k] += take; t_nm_r[k] += !take; continue; }
                }
                if (take) { if (vf < t_lo_l[k]) t_lo_l[k] = vf; if (vf > t_hi_l[k]) t_hi_l[k] = vf; }
                else { if (vf < t_lo_r[k]) t_lo_r[k] = vf; if (vf > t_hi_r[k]) t_hi_r[k] = vf; }
            }
        }
        left_i = li; right_i = ri;
        for (int g = 0; g < NV; ++g) {
            vst1q_f32(lb.lo + g * 4, lo_l[g]); vst1q_f32(lb.hi + g * 4, hi_l[g]);
            vst1q_f32(rb.lo + g * 4, lo_r[g]); vst1q_f32(rb.hi + g * 4, hi_r[g]);
            if constexpr (HAS_NAN) {
                vst1q_s32(lb.nm + g * 4, vreinterpretq_s32_u32(nm_l[g]));
                vst1q_s32(rb.nm + g * 4, vreinterpretq_s32_u32(nm_r[g]));
            } else {
                vst1q_s32(lb.nm + g * 4, vdupq_n_s32(0));
                vst1q_s32(rb.nm + g * 4, vdupq_n_s32(0));
            }
        }
        for (int f = d4; f < d; ++f) {
            const int k = f - d4;
            lb.lo[f] = t_lo_l[k]; lb.hi[f] = t_hi_l[k]; lb.nm[f] = t_nm_l[k];
            rb.lo[f] = t_lo_r[k]; rb.hi[f] = t_hi_r[k]; rb.nm[f] = t_nm_r[k];
        }
    }
#endif

    // sklearn accumulates from +0 even for one sample. Multiplication
    // alone preserves a negative zero target and changes the leaf bits.
    static double singleton_sum(double w, double y) noexcept {
        return std::fma(w, y, 0.);
    }

    bool process_one_frame(const Workspace::Frame& fr, std::size_t frame_at, bool grouped, bool carry,
                           bool store_weight, std::size_t value_stride, int root_size, bool& first,
                           bool allow_mini, GenTree& out, Workspace::Frame& out_left,
                           Workspace::Frame& out_right) {
        const int n = ds_.n, kt = ds_.kt;
        const std::size_t stride = reg_ ? (std::size_t(kt) + 2u) : (std::size_t(kt) + 1u);
        int cur_hist_slot = fr.hist_slot;
        int cur_hist_origin = fr.hist_origin;
        if (out.nodes.size() >= std::size_t(std::numeric_limits<std::int32_t>::max()))
            throw InputError("Tree exceeds the supported number of nodes.");
        const int node_id = int(out.nodes.size());
        if (fr.parent >= 0) {
            Node& parent = out.nodes[std::size_t(fr.parent)];
            (fr.left ? parent.left : parent.right) = node_id;
        }
        out.depth = std::max(out.depth, fr.depth);
        const int m = fr.size;
        const int outs = ds_.outputs;

        // Ultra-fast carried regression leaf emission (e.g. depth-8 leaves or m==1):
        // emits straight from ws_.frame_t without touching src or node_totals!
        if (fr.carried && reg_ && !grouped && !first) {
            const double* stored = ws_.frame_t.data() + frame_at * stride;
            const double wt_c = stored[kt];
            if (m == 1 || fr.depth >= p_.max_depth || m < p_.min_split || m / 2 < p_.min_leaf ||
                wt_c < 2. * p_.min_weight_leaf || fr.impurity <= eps) {
                if (cur_hist_slot >= 0) release_hist_slot(cur_hist_slot);
                Node node;
                node.samples = m;
                node.impurity = fr.impurity;
                out.nodes.push_back(node);
                out.missing_left.push_back(0u);
                const std::size_t base = out.counts.size();
                out.counts.resize(base + value_stride, 0.);
                for (int o = 0; o < outs; ++o) out.counts[base + std::size_t(o)] = stored[o];
                if (store_weight) out.counts.back() = wt_c;
                return false;
            }
        }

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

        // Fast inline m == 1 regression leaf emission: skips node_totals_stored
        // (eliminates millions of node_wy/node_w/node_rows writes on deep trees).
        if (m == 1 && !grouped && reg_ && !first) {
            if (cur_hist_slot >= 0) release_hist_slot(cur_hist_slot);
            Node node;
            node.samples = 1;
            node.impurity = fr.impurity;
            out.nodes.push_back(node);
            out.missing_left.push_back(0u);
            const std::size_t base = out.counts.size();
            out.counts.resize(base + value_stride, 0.);
            if (packed_reg_) {
                const double w0 = double(src[0].y);
                out.counts[base] = ds_.exact_parity ? singleton_sum(w0, src[0].w) : w0 * src[0].w;
                out.counts.back() = w0;
            } else {
                const double w0 = src[0].w;
                const double* __restrict yr = ds_.target + std::size_t(src[0].row) * std::size_t(ds_.outputs);
                for (int o = 0; o < ds_.outputs; ++o)
                    out.counts[base + std::size_t(o)] = ds_.exact_parity ? singleton_sum(w0, yr[o]) : w0 * yr[o];
                out.counts.back() = w0;
            }
            return false;
        }

        double* __restrict t = ws_.t.data();
        double wt = 0.;
        const std::int32_t* __restrict lab = ds_.lab.data();
        if (fr.carried) {
            const double* stored = ws_.frame_t.data() + frame_at * stride;
            std::copy(stored, stored + kt, t);
            wt = stored[kt];
            if (reg_) sq_total_ = stored[kt + 1];
        } else if (grouped) {
            std::copy(ds_.root_counts.begin(), ds_.root_counts.end(), t);
            wt = n;
        } else if (reg_) {
            wt = (node_sums_ && !et_neon4_direct_) ? node_totals_stored(src, m, t) : node_totals(src, m, t);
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

        // Only pack into L1 mini-subtrees when at least 2 split levels remain (depth < max_depth - 1)
        // so shallow capped trees (e.g. depth-8 at depth 7) don't pay packing cost for a single split.
        const bool multi_levels_left = allow_mini && p_.max_depth >= 2 && fr.depth < p_.max_depth - 1;

        // L1-resident mini-ET subtree builder with centered-f32 vertical NEON for small dense ET nodes
        // (m <= 256 when d <= 64, m <= 128 when d <= 128, else m <= 64; approx_order): keeps rows in L1D,
        // scores 4-16 features simultaneously in float32x4_t, and handles m==1 and m==2 inline!
        const int mini_et_lim = (ds_.d <= 64) ? 256 : ((ds_.d <= 128) ? 128 : 64);
        if (!leaf && multi_levels_left && et_neon4_direct_ && m <= mini_et_lim) {
            if (cur_hist_slot >= 0) release_hist_slot(cur_hist_slot);
            build_mini_et_subtree(fr, src, m, wt, impurity, value_stride, out);
            return false;
        }

        // L1-resident mini-presort subtree builder for approx-order presorted RF nodes (m <= 128):
        // copies already-sorted feature segments into contiguous L1 memory (zero sorting!).
        if (!leaf && multi_levels_left && presort_ && all_listed_ && ds_.approx_order() && !p_.legacy_splitter &&
            m <= Workspace::kMiniMax && ds_.outputs <= kRegisterOutputs && ds_.d <= 2 * p_.max_features) {
            build_mini_presort_subtree(fr, src, m, wt, impurity, value_stride, out);
            return false;
        }

        // L1-resident 100% bit-exact mini-ET subtree builder for exact-parity ET/XT nodes (m <= 256 for d <= 24, else 128):
        // NEON bit-parallel row-major builder (or 4x4 transpose fallback) replaying exact
        // sklearn PRNG draws, 1-byte index partitions, and FMA sums entirely in L1D cache.
        const int et_mini_lim = (ds_.d <= 24) ? 256 : 128;
        if (!leaf && multi_levels_left && ds_.random_splitter && faithful_ && packed_reg_ && !ds_.sparse &&
            ds_.rowx != nullptr && !p_.legacy_splitter && !ds_.any_nan && m <= et_mini_lim &&
            ds_.d <= 128 && p_.max_features * 2 >= ds_.d) {
            build_mini_exact_et_subtree(fr, src, m, wt, impurity, value_stride, out);
            return false;
        }

        // L1-resident 100% bit-exact mini-presort subtree builder for exact-parity RF nodes (m <= 256):
        // packs tie-free, NaN-free active segments into contiguous L1 VItems and replays exact
        // sklearn PRNG draws, feature permutations, two-pointer partitions, and FMA sums in L1.
        const int exact_mini_lim = (ds_.d <= 64) ? 256 : Workspace::kMiniMax;
        if (!leaf && multi_levels_left && presort_ && all_listed_ && !ds_.order_free && !p_.legacy_splitter &&
            !ds_.any_nan && m <= exact_mini_lim && ds_.outputs == 1 && ds_.d <= 2 * p_.max_features) {
            bool all_clean = true;
            const std::int32_t* feats = ws_.features.data();
            for (int j = fr.known; j < ds_.d; ++j) {
                const int f = feats[j];
                if (!ds_.listed[std::size_t(f)] ||
                    ((ws_.node_ties[std::size_t(f) >> 6] >> (f & 63)) & 1u) != 0u) {
                    all_clean = false;
                    break;
                }
            }
            if (all_clean) {
                build_mini_exact_presort_subtree(fr, src, m, wt, impurity, value_stride, out);
                return false;
            }
        }

        // L1-resident mini-presort subtree builder for small continuous RF nodes (m <= 128):
        // sorts each active feature ONCE for the entire mini-subtree and keeps all target
        // sums and presorted lists inside L1 cache.
        if (!leaf && multi_levels_left && use_qhist_ && !ds_.all_q_exact && m <= 128 &&
            ds_.outputs <= kRegisterOutputs && !p_.legacy_splitter && ds_.d <= 2 * p_.max_features) {
            if (cur_hist_slot >= 0) release_hist_slot(cur_hist_slot);
            build_mini_subtree(fr, src, m, wt, impurity, value_stride, out);
            return false;
        }

        Best best;
        int known = fr.known;
        double il = 0., ir = 0.;
        bool reg_carried = false;
        bool bounds_carried = false;
        double cr_arr[kRegisterOutputs] = {};
        double wl_child = 0., wr_child = 0., sq_left_child = 0., sq_right_child = 0.;
        Workspace::Bounds32 left_bounds, right_bounds;
        if (!leaf) {
            const std::int32_t* rows = nullptr;
            if (grouped) {
                rows = fr.depth == 0 ? ds_.grouped_rows.data() : ws_.rows[fr.depth & 1].data() + fr.begin;
            }
            if (et_neon4_direct_) {
                cur_is_root_ = (fr.depth == 0 && root_identity_);
                const Workspace::Bounds32* pre_b =
                    fr.has_bounds ? &ws_.frame_bounds[frame_at] : nullptr;
                known = split_node_et_neon4(src, m, wt, fr.known, pre_b, best);
                cur_is_root_ = false;
            } else if (use_sp_hist_ && (m >= hist_min_ || cur_hist_slot >= 0)) {
                if (cur_hist_slot >= 0 && m * 8 < cur_hist_origin) {
                    release_hist_slot(cur_hist_slot);
                }
                if (cur_hist_slot < 0 && use_hist_sub_ && m >= hist_min_ && fr.depth + 1 < p_.max_depth &&
                    !ws_.free_hist_slots.empty()) {
                    cur_hist_slot = alloc_hist_slot();
                    cur_hist_origin = m;
                    if (fr.depth == 0 && !ds_.sp_root_slab.empty() && unit_bin_ &&
                        root_size == n && ds_.sp_root_slab.size() == slab_doubles_) {
                        std::memcpy(hist_slab_ptr(cur_hist_slot), ds_.sp_root_slab.data(),
                                    slab_doubles_ * sizeof(double));
                    } else {
                        build_sp_slab_all(cur_hist_slot, ws_.node_rows.data(), ws_.node_wy.data(),
                                          ws_.node_w.data(), m);
                    }
                }
                if (cur_hist_slot >= 0) {
                    known = split_node_sp_hist(m, wt, fr.known, cur_hist_slot, best);
                } else {
                    known = split_node(src, rows, m, wt, fr.known, fr.begin, best);
                }
            } else if (use_qhist_ && (m >= hist_min_ || cur_hist_slot >= 0)) {
                // Refresh cached slab if node shrank by > 8x since it was built from scratch.
                if (cur_hist_slot >= 0 && m * 8 < cur_hist_origin) {
                    release_hist_slot(cur_hist_slot);
                }
                if (cur_hist_slot < 0 && use_hist_sub_ && m >= hist_min_ && fr.depth + 1 < p_.max_depth &&
                    !ws_.free_hist_slots.empty()) {
                    cur_hist_slot = alloc_hist_slot();
                    cur_hist_origin = m;
                    if (fr.depth == 0 && root_identity_ && unit_bin_ &&
                        ds_.root_hist_slab.size() == slab_doubles_ && fr.known == 0) {
                        std::memcpy(hist_slab_ptr(cur_hist_slot), ds_.root_hist_slab.data(),
                                    slab_doubles_ * sizeof(double));
                    } else {
                        build_slab_all(cur_hist_slot, fr.known, ws_.node_rows.data(), ws_.node_wy.data(),
                                       ws_.node_w.data(), ws_.node_wy2.data(), m);
                    }
                }
                known = ds_.random_splitter
                            ? split_node_qhist_random(src, m, wt, fr.known, cur_hist_slot, best)
                            : split_node_qhist(src, m, wt, fr.known, cur_hist_slot, best);
            } else {
                cur_is_root_ = (fr.depth == 0 && root_identity_);
                known = split_node(src, rows, m, wt, fr.known, fr.begin, best);
                cur_is_root_ = false;
            }
            const bool presort_direct = presort_ && ds_.order_free && !p_.legacy_splitter &&
                                        best.feature >= 0 && list_order(best.feature);
            if (presort_) {
                if (best.feature < 0 || presort_direct) pending_list_ = -1;
                else settle_order(src, m);
            }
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
                } else if (presort_direct) {
                    // Zero-settle_order / zero-partition_inplace fast path for order-free presorted RF:
                    // best.feature's presorted list ALREADY partitions left and right rows!
                    // In approx_order, also compute fresh right sums to eliminate node_totals in BOTH children
                    // (and skip src writes at max_depth - 1 since children are guaranteed leaves!).
                    const VItem* __restrict bseg =
                        ws_.lists.data() + std::size_t(best.feature) * std::size_t(list_n_) + fr.begin;
                    const int nm = best.n_missing;
                    const int nn = m - nm;
                    const int split_fin = best.n_left - (best.missing_left ? nm : 0);
                    const double* __restrict tw = tree_w_;
                    const double* __restrict y = ds_.target;
                    const bool do_carry = ds_.approx_order() && outs <= kRegisterOutputs;
                    const bool skip_src = do_carry && (fr.depth + 1 >= p_.max_depth);
                    double wr_s = 0., sq_r = 0.;
                    int dst_i = 0;
                    auto emit_left_range = [&](int a, int b) noexcept {
                        if (packed_reg_) {
                            double c0 = cl[0];
                            if (skip_src) {
                                for (int k = a; k < b; ++k) {
                                    const std::int32_t r = bseg[k].pos;
                                    const double wk = tw[r], yk = y[r], p = wk * yk;
                                    c0 += p; sq_left = std::fma(p, yk, sq_left); wl += wk;
                                }
                            } else {
                                for (int k = a; k < b; ++k) {
                                    const std::int32_t r = bseg[k].pos;
                                    const double wk = tw[r], yk = y[r];
                                    src[dst_i++] = {r, std::int32_t(wk), yk};
                                    const double p = wk * yk;
                                    c0 += p; sq_left = std::fma(p, yk, sq_left); wl += wk;
                                }
                            }
                            cl[0] = c0;
                        } else {
                            for (int k = a; k < b; ++k) {
                                const std::int32_t r = bseg[k].pos;
                                const double wk = tw[r];
                                if (!skip_src) src[dst_i++] = {r, 0, wk};
                                const double* __restrict yr = y + std::size_t(r) * std::size_t(outs);
                                for (int o = 0; o < outs; ++o) {
                                    const double p = wk * yr[o];
                                    cl[o] += p;
                                    sq_left = std::fma(p, yr[o], sq_left);
                                }
                                wl += wk;
                            }
                        }
                    };
                    auto emit_right_range = [&](int a, int b) noexcept {
                        if (do_carry) {
                            if (packed_reg_) {
                                double r0 = cr_arr[0];
                                if (skip_src) {
                                    for (int k = a; k < b; ++k) {
                                        const std::int32_t r = bseg[k].pos;
                                        const double wk = tw[r], yk = y[r], p = wk * yk;
                                        r0 += p; sq_r = std::fma(p, yk, sq_r); wr_s += wk;
                                    }
                                } else {
                                    for (int k = a; k < b; ++k) {
                                        const std::int32_t r = bseg[k].pos;
                                        const double wk = tw[r], yk = y[r];
                                        src[dst_i++] = {r, std::int32_t(wk), yk};
                                        const double p = wk * yk;
                                        r0 += p; sq_r = std::fma(p, yk, sq_r); wr_s += wk;
                                    }
                                }
                                cr_arr[0] = r0;
                            } else {
                                for (int k = a; k < b; ++k) {
                                    const std::int32_t r = bseg[k].pos;
                                    const double wk = tw[r];
                                    if (!skip_src) src[dst_i++] = {r, 0, wk};
                                    const double* __restrict yr = y + std::size_t(r) * std::size_t(outs);
                                    for (int o = 0; o < outs; ++o) {
                                        const double p = wk * yr[o];
                                        cr_arr[o] += p;
                                        sq_r = std::fma(p, yr[o], sq_r);
                                    }
                                    wr_s += wk;
                                }
                            }
                        } else if (packed_reg_) {
                            for (int k = a; k < b; ++k) {
                                const std::int32_t r = bseg[k].pos;
                                src[dst_i++] = {r, std::int32_t(tw[r]), y[r]};
                            }
                        } else {
                            for (int k = a; k < b; ++k) {
                                const std::int32_t r = bseg[k].pos;
                                src[dst_i++] = {r, 0, tw[r]};
                            }
                        }
                    };
                    emit_left_range(0, split_fin);
                    if (nm > 0 && best.missing_left) emit_left_range(nn, m);
                    emit_right_range(split_fin, nn);
                    if (nm > 0 && !best.missing_left) emit_right_range(nn, m);
                    if (do_carry) {
                        reg_carried = true;
                        wl_child = wl; wr_child = wr_s;
                        sq_left_child = sq_left; sq_right_child = sq_r;
                    }
                } else if (!faithful_ && reg_ && !ds_.sparse && !ds_.bins.qcol) {
                    // Fused branch-free dense partition + fresh left/right totals & sq + optional child bounds!
                    const Sample* __restrict s_in = src;
                    Sample* __restrict s_out = ws_.bank[(fr.depth + 1) & 1].data() + fr.begin;
                    const float* __restrict col = ds_.col(best.feature);
                    const double thr = best.threshold;
                    const bool ml = best.missing_left;
                    const bool children_are_leaves = et_neon4_direct_ && (fr.depth + 1 >= p_.max_depth);
                    const bool do_bounds = carry_bounds_ && !children_are_leaves;
                    const bool do_carry = et_neon4_direct_;
                    int left_i = 0, right_i = best.n_left;
                    double wr_s = 0., sq_r = 0.;

                    if (children_are_leaves) {
                        // Depth == max_depth - 1: children are guaranteed leaves that read carried totals
                        // from frame_t and never touch s_out -> skip s_out scatter & child bounds completely!
                        if (packed_reg_) {
                            if (tree_workers_ > 1 && m >= 8192) {
                                const int nc = std::min(tree_workers_, std::max(2, m / 2048));
                                struct ChunkSum { int li; double c0, wl, sql, r0, wr, sqr; };
                                std::vector<ChunkSum> cs(static_cast<std::size_t>(nc));
                                parallel_for(std::size_t(nc), tree_workers_, double(m) * 4., [&](std::size_t ci) {
                                    const int a = int(ci) * m / nc, b = (int(ci) + 1) * m / nc;
                                    int li = 0; double c0 = 0., wl0 = 0., sql = 0., r0 = 0., wr0 = 0., sqr = 0.;
                                    for (int i = a; i < b; ++i) {
                                        const Sample si = s_in[i];
                                        const float v = col[si.row];
                                        const bool take = ml ? !(double(v) > thr) : (double(v) <= thr);
                                        li += take;
                                        const double wk = double(si.y);
                                        const double w_l = take ? wk : 0., w_r = take ? 0. : wk;
                                        const double pl = w_l * si.w, pr = w_r * si.w;
                                        c0 += pl; sql = std::fma(pl, si.w, sql); wl0 += w_l;
                                        r0 += pr; sqr = std::fma(pr, si.w, sqr); wr0 += w_r;
                                    }
                                    cs[ci] = {li, c0, wl0, sql, r0, wr0, sqr};
                                });
                                double c0 = 0., r0 = 0.;
                                for (const auto& x : cs) {
                                    left_i += x.li; c0 += x.c0; wl += x.wl; sq_left += x.sql;
                                    r0 += x.r0; wr_s += x.wr; sq_r += x.sqr;
                                }
                                cl[0] = c0; cr_arr[0] = r0;
                            } else {
                                double c0 = 0., r0 = 0.;
                                if (ml) {
                                    for (int i = 0; i < m; ++i) {
                                        const Sample si = s_in[i];
                                        const bool take = !(double(col[si.row]) > thr);
                                        left_i += take;
                                        const double wk = double(si.y);
                                        const double w_l = take ? wk : 0., w_r = take ? 0. : wk;
                                        const double pl = w_l * si.w, pr = w_r * si.w;
                                        c0 += pl; sq_left = std::fma(pl, si.w, sq_left); wl += w_l;
                                        r0 += pr; sq_r = std::fma(pr, si.w, sq_r); wr_s += w_r;
                                    }
                                } else {
                                    for (int i = 0; i < m; ++i) {
                                        const Sample si = s_in[i];
                                        const bool take = double(col[si.row]) <= thr;
                                        left_i += take;
                                        const double wk = double(si.y);
                                        const double w_l = take ? wk : 0., w_r = take ? 0. : wk;
                                        const double pl = w_l * si.w, pr = w_r * si.w;
                                        c0 += pl; sq_left = std::fma(pl, si.w, sq_left); wl += w_l;
                                        r0 += pr; sq_r = std::fma(pr, si.w, sq_r); wr_s += w_r;
                                    }
                                }
                                cl[0] = c0; cr_arr[0] = r0;
                            }
                        } else {
                            const double* __restrict y = ds_.target;
                            for (int i = 0; i < m; ++i) {
                                const Sample si = s_in[i];
                                const float v = col[si.row];
                                const bool take = ml ? !(double(v) > thr) : (double(v) <= thr);
                                left_i += take;
                                const double wk = si.w;
                                const double* __restrict yr = y + std::size_t(si.row) * std::size_t(outs);
                                if (take) {
                                    for (int o = 0; o < outs; ++o) {
                                        const double p = wk * yr[o];
                                        cl[o] += p; sq_left = std::fma(p, yr[o], sq_left);
                                    }
                                    wl += wk;
                                } else {
                                    for (int o = 0; o < outs; ++o) {
                                        const double p = wk * yr[o];
                                        cr_arr[o] += p; sq_r = std::fma(p, yr[o], sq_r);
                                    }
                                    wr_s += wk;
                                }
                            }
                        }
                        reg_carried = true;
                        wl_child = wl; wr_child = wr_s;
                        sq_left_child = sq_left; sq_right_child = sq_r;
                    } else if (do_bounds) {
#if defined(__aarch64__)
                        // Fused partition + fresh child totals + exact child [lo, hi, nm] bounds in ONE pass
                        // over 1 single 128-byte cache line per row (d <= 24) -> eliminates Pass 1 in both children!
                        const float* __restrict rx = ds_.rowx;
                        const int d = ds_.d;
                        const std::size_t sd = std::size_t(d);
                        const int bf = best.feature;
                        const bool has_nan = ds_.any_nan;
                        if (tree_workers_ > 1 && m >= 8192 && packed_reg_) {
                            const int nc = std::min(tree_workers_, std::max(2, m / 2048));
                            std::vector<std::uint8_t> take_f(static_cast<std::size_t>(m));
                            std::vector<int> nl_c(static_cast<std::size_t>(nc), 0);
                            struct CS { double c0, wl, sql, r0, wr, sqr; Workspace::Bounds32 lb, rb; };
                            std::vector<CS> cs(static_cast<std::size_t>(nc));
                            const float inf_f = std::numeric_limits<float>::infinity();
                            parallel_for(std::size_t(nc), tree_workers_, double(m) * double(d) * 2., [&](std::size_t ci) {
                                const int a = int(ci) * m / nc, b = (int(ci) + 1) * m / nc;
                                const int nv = d / 4, d4 = nv * 4;
                                const float32x4_t v_inf = vdupq_n_f32(inf_f), v_ninf = vdupq_n_f32(-inf_f);
                                float32x4_t lo_l[6], hi_l[6], lo_r[6], hi_r[6];
                                uint32x4_t nm_l[6], nm_r[6];
                                for (int g = 0; g < nv; ++g) {
                                    lo_l[g] = v_inf; hi_l[g] = v_ninf; lo_r[g] = v_inf; hi_r[g] = v_ninf;
                                    nm_l[g] = vdupq_n_u32(0u); nm_r[g] = vdupq_n_u32(0u);
                                }
                                float tll[4], thl[4], tlr[4], thr_b[4];
                                int tnl[4] = {}, tnr[4] = {};
                                for (int f = d4; f < d; ++f) {
                                    tll[f - d4] = inf_f; thl[f - d4] = -inf_f;
                                    tlr[f - d4] = inf_f; thr_b[f - d4] = -inf_f;
                                }
                                int li = 0;
                                double c0 = 0., wl0 = 0., sql = 0., r0 = 0., wr0 = 0., sqr = 0.;
                                std::uint8_t* __restrict tf = take_f.data();
                                for (int i = a; i < b; ++i) {
                                    const Sample si = s_in[i];
                                    const float* __restrict rp = rx + std::size_t(si.row) * sd;
                                    const float vb = rp[bf];
                                    const bool take = ml ? !(double(vb) > thr) : (double(vb) <= thr);
                                    tf[i] = take ? 1u : 0u;
                                    li += take;
                                    const double wk = double(si.y);
                                    const double w_l = take ? wk : 0., w_r = take ? 0. : wk;
                                    const double pl = w_l * si.w, pr = w_r * si.w;
                                    c0 += pl; sql = std::fma(pl, si.w, sql); wl0 += w_l;
                                    r0 += pr; sqr = std::fma(pr, si.w, sqr); wr0 += w_r;
                                    const uint32x4_t m_l = vdupq_n_u32(take ? 0xFFFFFFFFu : 0u);
                                    for (int g = 0; g < nv; ++g) {
                                        const float32x4_t v = vld1q_f32(rp + g * 4);
                                        lo_l[g] = vminnmq_f32(lo_l[g], vbslq_f32(m_l, v, v_inf));
                                        hi_l[g] = vmaxnmq_f32(hi_l[g], vbslq_f32(m_l, v, v_ninf));
                                        lo_r[g] = vminnmq_f32(lo_r[g], vbslq_f32(m_l, v_inf, v));
                                        hi_r[g] = vmaxnmq_f32(hi_r[g], vbslq_f32(m_l, v_ninf, v));
                                        if (has_nan) {
                                            const uint32x4_t is_nan = vmvnq_u32(vceqq_f32(v, v));
                                            nm_l[g] = vsubq_u32(nm_l[g], vandq_u32(is_nan, m_l));
                                            nm_r[g] = vsubq_u32(nm_r[g], vbicq_u32(is_nan, m_l));
                                        }
                                    }
                                    for (int f = d4; f < d; ++f) {
                                        const int k = f - d4;
                                        const float vf = rp[f];
                                        if (has_nan && vf != vf) { tnl[k] += take; tnr[k] += !take; continue; }
                                        if (take) { if (vf < tll[k]) tll[k] = vf; if (vf > thl[k]) thl[k] = vf; }
                                        else { if (vf < tlr[k]) tlr[k] = vf; if (vf > thr_b[k]) thr_b[k] = vf; }
                                    }
                                }
                                nl_c[ci] = li;
                                cs[ci].c0 = c0; cs[ci].wl = wl0; cs[ci].sql = sql;
                                cs[ci].r0 = r0; cs[ci].wr = wr0; cs[ci].sqr = sqr;
                                for (int g = 0; g < nv; ++g) {
                                    vst1q_f32(cs[ci].lb.lo + g * 4, lo_l[g]); vst1q_f32(cs[ci].lb.hi + g * 4, hi_l[g]);
                                    vst1q_f32(cs[ci].rb.lo + g * 4, lo_r[g]); vst1q_f32(cs[ci].rb.hi + g * 4, hi_r[g]);
                                    vst1q_s32(cs[ci].lb.nm + g * 4, vreinterpretq_s32_u32(nm_l[g]));
                                    vst1q_s32(cs[ci].rb.nm + g * 4, vreinterpretq_s32_u32(nm_r[g]));
                                }
                                for (int f = d4; f < d; ++f) {
                                    const int k = f - d4;
                                    cs[ci].lb.lo[f] = tll[k]; cs[ci].lb.hi[f] = thl[k]; cs[ci].lb.nm[f] = tnl[k];
                                    cs[ci].rb.lo[f] = tlr[k]; cs[ci].rb.hi[f] = thr_b[k]; cs[ci].rb.nm[f] = tnr[k];
                                }
                            });
                            std::vector<int> l_off(static_cast<std::size_t>(nc));
                            std::vector<int> r_off(static_cast<std::size_t>(nc));
                            int l_acc = 0, r_acc = best.n_left;
                            double c0 = 0., r0 = 0.;
                            for (int f = 0; f < d; ++f) {
                                left_bounds.lo[f] = inf_f; left_bounds.hi[f] = -inf_f; left_bounds.nm[f] = 0;
                                right_bounds.lo[f] = inf_f; right_bounds.hi[f] = -inf_f; right_bounds.nm[f] = 0;
                            }
                            for (int c = 0; c < nc; ++c) {
                                const int a = c * m / nc, b = (c + 1) * m / nc;
                                const int nlc = nl_c[std::size_t(c)], nrc = (b - a) - nlc;
                                l_off[std::size_t(c)] = l_acc; r_off[std::size_t(c)] = r_acc;
                                l_acc += nlc; r_acc += nrc;
                                c0 += cs[std::size_t(c)].c0; wl += cs[std::size_t(c)].wl; sq_left += cs[std::size_t(c)].sql;
                                r0 += cs[std::size_t(c)].r0; wr_s += cs[std::size_t(c)].wr; sq_r += cs[std::size_t(c)].sqr;
                                for (int f = 0; f < d; ++f) {
                                    if (cs[std::size_t(c)].lb.lo[f] < left_bounds.lo[f]) left_bounds.lo[f] = cs[std::size_t(c)].lb.lo[f];
                                    if (cs[std::size_t(c)].lb.hi[f] > left_bounds.hi[f]) left_bounds.hi[f] = cs[std::size_t(c)].lb.hi[f];
                                    left_bounds.nm[f] += cs[std::size_t(c)].lb.nm[f];
                                    if (cs[std::size_t(c)].rb.lo[f] < right_bounds.lo[f]) right_bounds.lo[f] = cs[std::size_t(c)].rb.lo[f];
                                    if (cs[std::size_t(c)].rb.hi[f] > right_bounds.hi[f]) right_bounds.hi[f] = cs[std::size_t(c)].rb.hi[f];
                                    right_bounds.nm[f] += cs[std::size_t(c)].rb.nm[f];
                                }
                            }
                            left_i = l_acc;
                            cl[0] = c0; cr_arr[0] = r0;
                            if (left_i != best.n_left) throw std::runtime_error("random forest split partition mismatch");
                            parallel_for(std::size_t(nc), tree_workers_, double(m) * 2., [&](std::size_t ci) {
                                const int a = int(ci) * m / nc, b = (int(ci) + 1) * m / nc;
                                int li = l_off[ci], ri = r_off[ci];
                                const std::uint8_t* __restrict tf = take_f.data();
                                for (int i = a; i < b; ++i) {
                                    const bool take = tf[i] != 0u;
                                    const int at = take ? li : ri;
                                    s_out[at] = s_in[i];
                                    li += take; ri += !take;
                                }
                            });
                        } else if (packed_reg_) {
                            double c0 = 0., r0 = 0.;
                            const int nv = d / 4;
                            if (nv == 4 && !has_nan && !ml)
                                fused_part_bounds_packed_neon<4, false, false>(s_in, s_out, rx, sd, bf, thr, m, left_i, right_i, c0, wl, sq_left, r0, wr_s, sq_r, left_bounds, right_bounds, d);
                            else if (nv == 4 && has_nan && !ml)
                                fused_part_bounds_packed_neon<4, true, false>(s_in, s_out, rx, sd, bf, thr, m, left_i, right_i, c0, wl, sq_left, r0, wr_s, sq_r, left_bounds, right_bounds, d);
                            else if (nv == 4 && has_nan && ml)
                                fused_part_bounds_packed_neon<4, true, true>(s_in, s_out, rx, sd, bf, thr, m, left_i, right_i, c0, wl, sq_left, r0, wr_s, sq_r, left_bounds, right_bounds, d);
                            else if (nv == 5 && !has_nan && !ml)
                                fused_part_bounds_packed_neon<5, false, false>(s_in, s_out, rx, sd, bf, thr, m, left_i, right_i, c0, wl, sq_left, r0, wr_s, sq_r, left_bounds, right_bounds, d);
                            else if (nv == 5 && has_nan && !ml)
                                fused_part_bounds_packed_neon<5, true, false>(s_in, s_out, rx, sd, bf, thr, m, left_i, right_i, c0, wl, sq_left, r0, wr_s, sq_r, left_bounds, right_bounds, d);
                            else if (nv == 5 && has_nan && ml)
                                fused_part_bounds_packed_neon<5, true, true>(s_in, s_out, rx, sd, bf, thr, m, left_i, right_i, c0, wl, sq_left, r0, wr_s, sq_r, left_bounds, right_bounds, d);
                            else {
                                const float inf_f = std::numeric_limits<float>::infinity();
                                for (int f = 0; f < d; ++f) {
                                    left_bounds.lo[f] = inf_f; left_bounds.hi[f] = -inf_f; left_bounds.nm[f] = 0;
                                    right_bounds.lo[f] = inf_f; right_bounds.hi[f] = -inf_f; right_bounds.nm[f] = 0;
                                }
                                for (int i = 0; i < m; ++i) {
                                    const Sample si = s_in[i];
                                    const float* __restrict rp = rx + std::size_t(si.row) * sd;
                                    const bool take = ml ? !(double(rp[bf]) > thr) : (double(rp[bf]) <= thr);
                                    const int at = take ? left_i : right_i;
                                    s_out[at] = si;
                                    left_i += take; right_i += !take;
                                    const double wk = double(si.y);
                                    const double w_l = take ? wk : 0., w_r = take ? 0. : wk;
                                    const double pl = w_l * si.w, pr = w_r * si.w;
                                    c0 += pl; sq_left = std::fma(pl, si.w, sq_left); wl += w_l;
                                    r0 += pr; sq_r = std::fma(pr, si.w, sq_r); wr_s += w_r;
                                    Workspace::Bounds32& dst_b = take ? left_bounds : right_bounds;
                                    for (int f = 0; f < d; ++f) {
                                        const float vf = rp[f];
                                        if (vf != vf) ++dst_b.nm[f];
                                        else { if (vf < dst_b.lo[f]) dst_b.lo[f] = vf; if (vf > dst_b.hi[f]) dst_b.hi[f] = vf; }
                                    }
                                }
                            }
                            cl[0] = c0; cr_arr[0] = r0;
                        } else {
                            // Multi-output / non-packed: fused scatter + child bounds over rx, then 2 branchless
                            // target-sum passes over s_out[0..nl) and s_out[nl..m) (replaces node_totals in both children!).
                            const int nv = d / 4;
                            if (nv == 5 && !has_nan && !ml)
                                fused_part_bounds_scatter_neon<5, false, false>(s_in, s_out, rx, sd, bf, thr, m, left_i, right_i, left_bounds, right_bounds, d);
                            else if (nv == 4 && !has_nan && !ml)
                                fused_part_bounds_scatter_neon<4, false, false>(s_in, s_out, rx, sd, bf, thr, m, left_i, right_i, left_bounds, right_bounds, d);
                            else if (nv == 5 && has_nan && !ml)
                                fused_part_bounds_scatter_neon<5, true, false>(s_in, s_out, rx, sd, bf, thr, m, left_i, right_i, left_bounds, right_bounds, d);
                            else if (nv == 5 && has_nan && ml)
                                fused_part_bounds_scatter_neon<5, true, true>(s_in, s_out, rx, sd, bf, thr, m, left_i, right_i, left_bounds, right_bounds, d);
                            else {
                                const float inf_f = std::numeric_limits<float>::infinity();
                                for (int f = 0; f < d; ++f) {
                                    left_bounds.lo[f] = inf_f; left_bounds.hi[f] = -inf_f; left_bounds.nm[f] = 0;
                                    right_bounds.lo[f] = inf_f; right_bounds.hi[f] = -inf_f; right_bounds.nm[f] = 0;
                                }
                                for (int i = 0; i < m; ++i) {
                                    const Sample si = s_in[i];
                                    const float* __restrict rp = rx + std::size_t(si.row) * sd;
                                    const bool take = ml ? !(double(rp[bf]) > thr) : (double(rp[bf]) <= thr);
                                    const int at = take ? left_i : right_i;
                                    s_out[at] = si;
                                    left_i += take; right_i += !take;
                                    Workspace::Bounds32& dst_b = take ? left_bounds : right_bounds;
                                    for (int f = 0; f < d; ++f) {
                                        const float vf = rp[f];
                                        if (vf != vf) ++dst_b.nm[f];
                                        else { if (vf < dst_b.lo[f]) dst_b.lo[f] = vf; if (vf > dst_b.hi[f]) dst_b.hi[f] = vf; }
                                    }
                                }
                            }
                            const double* __restrict y = ds_.target;
                            const int nl = left_i;
                            auto sum_range = [&](int a, int b, double* __restrict dst_c, double& dst_w, double& dst_sq) noexcept {
                                if (outs == 1) {
                                    double c0 = 0.;
                                    for (int i = a; i < b; ++i) {
                                        const Sample si = s_out[i];
                                        const double wk = si.w, y0 = y[si.row], p = wk * y0;
                                        c0 += p; dst_sq = std::fma(p, y0, dst_sq); dst_w += wk;
                                    }
                                    dst_c[0] = c0;
                                } else if (outs == 3) {
                                    double c0 = 0., c1 = 0., c2 = 0.;
                                    for (int i = a; i < b; ++i) {
                                        const Sample si = s_out[i];
                                        const double wk = si.w;
                                        const double* __restrict yr = y + std::size_t(si.row) * 3u;
                                        const double p0 = wk * yr[0], p1 = wk * yr[1], p2 = wk * yr[2];
                                        c0 += p0; c1 += p1; c2 += p2;
                                        dst_sq = std::fma(p2, yr[2], std::fma(p1, yr[1], std::fma(p0, yr[0], dst_sq)));
                                        dst_w += wk;
                                    }
                                    dst_c[0] = c0; dst_c[1] = c1; dst_c[2] = c2;
                                } else {
                                    for (int i = a; i < b; ++i) {
                                        const Sample si = s_out[i];
                                        const double wk = si.w;
                                        const double* __restrict yr = y + std::size_t(si.row) * std::size_t(outs);
                                        for (int o = 0; o < outs; ++o) {
                                            const double p = wk * yr[o];
                                            dst_c[o] += p; dst_sq = std::fma(p, yr[o], dst_sq);
                                        }
                                        dst_w += wk;
                                    }
                                }
                            };
                            sum_range(0, nl, cl, wl, sq_left);
                            sum_range(nl, m, cr_arr, wr_s, sq_r);
                        }
                        if (left_i != best.n_left) throw std::runtime_error("random forest split partition mismatch");
                        reg_carried = true;
                        bounds_carried = true;
                        wl_child = wl; wr_child = wr_s;
                        sq_left_child = sq_left; sq_right_child = sq_r;
#endif
                    } else if (packed_reg_) {
                        double c0 = 0., r0 = 0.;
                        if (do_carry) {
                            if (tree_workers_ > 1 && m >= 8192) {
                                const int nc = std::min(tree_workers_, std::max(2, m / 2048));
                                std::vector<std::uint8_t> take_f(static_cast<std::size_t>(m));
                                std::vector<int> nl_c(static_cast<std::size_t>(nc), 0);
                                struct CS { double c0, wl, sql, r0, wr, sqr; };
                                std::vector<CS> cs(static_cast<std::size_t>(nc));
                                parallel_for(std::size_t(nc), tree_workers_, double(m) * 4., [&](std::size_t ci) {
                                    const int a = int(ci) * m / nc, b = (int(ci) + 1) * m / nc;
                                    int li = 0;
                                    double lc0 = 0., lwl = 0., lsql = 0., lr0 = 0., lwr = 0., lsqr = 0.;
                                    std::uint8_t* __restrict tf = take_f.data();
                                    for (int i = a; i < b; ++i) {
                                        const Sample si = s_in[i];
                                        const float v = col[si.row];
                                        const bool take = ml ? !(double(v) > thr) : (double(v) <= thr);
                                        tf[i] = take ? 1u : 0u;
                                        li += take;
                                        const double wk = double(si.y);
                                        const double w_l = take ? wk : 0., w_r = take ? 0. : wk;
                                        const double pl = w_l * si.w, pr = w_r * si.w;
                                        lc0 += pl; lsql = std::fma(pl, si.w, lsql); lwl += w_l;
                                        lr0 += pr; lsqr = std::fma(pr, si.w, lsqr); lwr += w_r;
                                    }
                                    nl_c[ci] = li;
                                    cs[ci] = {lc0, lwl, lsql, lr0, lwr, lsqr};
                                });
                                std::vector<int> l_off(static_cast<std::size_t>(nc));
                                std::vector<int> r_off(static_cast<std::size_t>(nc));
                                int l_acc = 0, r_acc = best.n_left;
                                for (int c = 0; c < nc; ++c) {
                                    const int a = c * m / nc, b = (c + 1) * m / nc;
                                    const int nlc = nl_c[std::size_t(c)], nrc = (b - a) - nlc;
                                    l_off[std::size_t(c)] = l_acc; r_off[std::size_t(c)] = r_acc;
                                    l_acc += nlc; r_acc += nrc;
                                    c0 += cs[std::size_t(c)].c0; wl += cs[std::size_t(c)].wl; sq_left += cs[std::size_t(c)].sql;
                                    r0 += cs[std::size_t(c)].r0; wr_s += cs[std::size_t(c)].wr; sq_r += cs[std::size_t(c)].sqr;
                                }
                                left_i = l_acc;
                                if (left_i != best.n_left) throw std::runtime_error("random forest split partition mismatch");
                                parallel_for(std::size_t(nc), tree_workers_, double(m) * 2., [&](std::size_t ci) {
                                    const int a = int(ci) * m / nc, b = (int(ci) + 1) * m / nc;
                                    int li = l_off[ci], ri = r_off[ci];
                                    const std::uint8_t* __restrict tf = take_f.data();
                                    for (int i = a; i < b; ++i) {
                                        const bool take = tf[i] != 0u;
                                        const int at = take ? li : ri;
                                        s_out[at] = s_in[i];
                                        li += take; ri += !take;
                                    }
                                });
                            } else if (ml) {
                                for (int i = 0; i < m; ++i) {
                                    const Sample si = s_in[i];
                                    const bool take = !(double(col[si.row]) > thr);
                                    const int at = take ? left_i : right_i;
                                    s_out[at] = si;
                                    left_i += take; right_i += !take;
                                    const double wk = double(si.y);
                                    const double w_l = take ? wk : 0., w_r = take ? 0. : wk;
                                    const double pl = w_l * si.w, pr = w_r * si.w;
                                    c0 += pl; sq_left = std::fma(pl, si.w, sq_left); wl += w_l;
                                    r0 += pr; sq_r = std::fma(pr, si.w, sq_r); wr_s += w_r;
                                }
                            } else {
                                for (int i = 0; i < m; ++i) {
                                    const Sample si = s_in[i];
                                    const bool take = double(col[si.row]) <= thr;
                                    const int at = take ? left_i : right_i;
                                    s_out[at] = si;
                                    left_i += take; right_i += !take;
                                    const double wk = double(si.y);
                                    const double w_l = take ? wk : 0., w_r = take ? 0. : wk;
                                    const double pl = w_l * si.w, pr = w_r * si.w;
                                    c0 += pl; sq_left = std::fma(pl, si.w, sq_left); wl += w_l;
                                    r0 += pr; sq_r = std::fma(pr, si.w, sq_r); wr_s += w_r;
                                }
                            }
                            cl[0] = c0; cr_arr[0] = r0;
                            reg_carried = true;
                            wl_child = wl; wr_child = wr_s;
                            sq_left_child = sq_left; sq_right_child = sq_r;
                        } else {
                            if (ml) {
                                for (int i = 0; i < m; ++i) {
                                    const Sample si = s_in[i];
                                    const bool take = !(double(col[si.row]) > thr);
                                    const int at = take ? left_i : right_i;
                                    s_out[at] = si;
                                    left_i += take; right_i += !take;
                                    const double wk = take ? double(si.y) : 0.;
                                    const double p = wk * si.w;
                                    c0 += p; sq_left = std::fma(p, si.w, sq_left); wl += wk;
                                }
                            } else {
                                for (int i = 0; i < m; ++i) {
                                    const Sample si = s_in[i];
                                    const bool take = double(col[si.row]) <= thr;
                                    const int at = take ? left_i : right_i;
                                    s_out[at] = si;
                                    left_i += take; right_i += !take;
                                    const double wk = take ? double(si.y) : 0.;
                                    const double p = wk * si.w;
                                    c0 += p; sq_left = std::fma(p, si.w, sq_left); wl += wk;
                                }
                            }
                            cl[0] = c0;
                        }
                        if (left_i != best.n_left) throw std::runtime_error("random forest split partition mismatch");
                    } else {
                        if (ml) {
                            for (int i = 0; i < m; ++i) {
                                const Sample si = s_in[i];
                                const bool take = !(double(col[si.row]) > thr);
                                const int at = take ? left_i : right_i;
                                s_out[at] = si;
                                left_i += take; right_i += !take;
                            }
                        } else {
                            for (int i = 0; i < m; ++i) {
                                const Sample si = s_in[i];
                                const bool take = double(col[si.row]) <= thr;
                                const int at = take ? left_i : right_i;
                                s_out[at] = si;
                                left_i += take; right_i += !take;
                            }
                        }
                        if (left_i != best.n_left) throw std::runtime_error("random forest split partition mismatch");
                        const double* __restrict y = ds_.target;
                        const int nl = left_i;
                        auto sum_mo = [&](int a, int b, double* __restrict dst_c, double& dst_w, double& dst_sq) noexcept {
                            if (outs == 1) {
                                double c0 = 0.;
                                for (int i = a; i < b; ++i) {
                                    const Sample si = s_out[i];
                                    const double wk = si.w, y0 = y[si.row], p = wk * y0;
                                    c0 += p; dst_sq = std::fma(p, y0, dst_sq); dst_w += wk;
                                }
                                dst_c[0] = c0;
                            } else if (outs == 3) {
                                double c0 = 0., c1 = 0., c2 = 0.;
                                for (int i = a; i < b; ++i) {
                                    const Sample si = s_out[i];
                                    const double wk = si.w;
                                    const double* __restrict yr = y + std::size_t(si.row) * 3u;
                                    const double p0 = wk * yr[0], p1 = wk * yr[1], p2 = wk * yr[2];
                                    c0 += p0; c1 += p1; c2 += p2;
                                    dst_sq = std::fma(p2, yr[2], std::fma(p1, yr[1], std::fma(p0, yr[0], dst_sq)));
                                    dst_w += wk;
                                }
                                dst_c[0] = c0; dst_c[1] = c1; dst_c[2] = c2;
                            } else {
                                for (int i = a; i < b; ++i) {
                                    const Sample si = s_out[i];
                                    const double wk = si.w;
                                    const double* __restrict yr = y + std::size_t(si.row) * std::size_t(outs);
                                    for (int o = 0; o < outs; ++o) {
                                        const double p = wk * yr[o];
                                        dst_c[o] += p; dst_sq = std::fma(p, yr[o], dst_sq);
                                    }
                                    dst_w += wk;
                                }
                            }
                        };
                        sum_mo(0, nl, cl, wl, sq_left);
                        if (do_carry) {
                            sum_mo(nl, m, cr_arr, wr_s, sq_r);
                            reg_carried = true;
                            wl_child = wl; wr_child = wr_s;
                            sq_left_child = sq_left; sq_right_child = sq_r;
                        }
                    }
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
            const bool child_carried = carry || reg_carried;
            if (child_carried) {
                // Right child at frame_at, left child at frame_at + 1.
                if (ws_.frame_t.size() < (frame_at + 2u) * stride) ws_.frame_t.resize((frame_at + 2u) * stride);
                double* right = ws_.frame_t.data() + frame_at * stride;
                double* left = right + stride;
                const double* cl = ws_.child.data();
                if (reg_carried) {
                    for (int o = 0; o < outs; ++o) {
                        left[o] = cl[o];
                        right[o] = cr_arr[o];
                    }
                    left[kt] = wl_child;
                    left[kt + 1] = sq_left_child;
                    right[kt] = wr_child;
                    right[kt + 1] = sq_right_child;
                } else {
                    for (int k = 0; k < kt; ++k) {
                        left[k] = cl[k];
                        right[k] = t[k] - cl[k];
                    }
                    const double wl = child_w_;
                    left[kt] = wl;
                    right[kt] = wt - wl;
                }
            }
            if (bounds_carried) {
                if (ws_.frame_bounds.size() < frame_at + 2u) ws_.frame_bounds.resize(frame_at + 2u);
                ws_.frame_bounds[frame_at] = right_bounds;
                ws_.frame_bounds[frame_at + 1u] = left_bounds;
            }
            int l_slot = -1, r_slot = -1, l_orig = 0, r_orig = 0;
            if (cur_hist_slot >= 0) {
                const int nl = best.n_left, nr = m - nl;
                const int cdepth = fr.depth + 1;
                auto can_split = [&](int sz, double imp) {
                    return cdepth < p_.max_depth && sz >= p_.min_split && sz / 2 >= p_.min_leaf && imp > eps;
                };
                const bool l_can = can_split(nl, il), r_can = can_split(nr, ir);
                const bool l_need = l_can && nl >= hist_min_;
                const bool r_need = r_can && nr >= hist_min_;
                const Sample* part = ws_.bank[(fr.depth + 1) & 1].data() + fr.begin;
                if (l_need || r_need) {
                    const bool left_small = nl <= nr;
                    const Sample* small_p = left_small ? part : (part + nl);
                    const int small_m = left_small ? nl : nr;
                    const bool small_need = left_small ? l_need : r_need;
                    const bool large_need = left_small ? r_need : l_need;
                    if (large_need) {
                        int small_slot = (small_need && !ws_.free_hist_slots.empty()) ? alloc_hist_slot() : -1;
                        if (use_sp_hist_) subtract_sp_hist_slab(cur_hist_slot, small_p, small_m, small_slot);
                        else subtract_hist_slab(cur_hist_slot, small_p, small_m, known, small_slot);
                        if (left_small) {
                            l_slot = small_slot;
                            l_orig = small_m;
                            r_slot = cur_hist_slot;
                            r_orig = cur_hist_origin;
                        } else {
                            r_slot = small_slot;
                            r_orig = small_m;
                            l_slot = cur_hist_slot;
                            l_orig = cur_hist_origin;
                        }
                        cur_hist_slot = -1;
                    } else {
                        release_hist_slot(cur_hist_slot);
                    }
                } else {
                    release_hist_slot(cur_hist_slot);
                }
            }
            if (presort_) partition_lists(src, m, best.n_left, frame_at, known, fr.depth + 1, il, ir, best.feature);
            out_right = {fr.begin + best.n_left, m - best.n_left, fr.depth + 1, node_id,
                         known, false, ir, child_carried, r_slot, r_orig, bounds_carried};
            out_left = {fr.begin, best.n_left, fr.depth + 1, node_id, known, true, il, child_carried,
                        l_slot, l_orig, bounds_carried};
            return true;
        }
        if (cur_hist_slot >= 0) release_hist_slot(cur_hist_slot);
        return false;
    }

    void run_dfs_loop(bool grouped, bool carry, bool store_weight, std::size_t value_stride,
                      int root_size, bool& first, GenTree& out) {
        // A deep regression tree can have one leaf per row. Wait until
        // the tree has reached an eighth of its bound before reserving
        // the rest, so early stops do not allocate a full tree.
        std::size_t capacity = 0;
        if (reg_ && root_size > 0 && p_.min_decrease == 0. && p_.min_weight_leaf == 0.) {
            const std::size_t leaves = std::min<std::size_t>(
                std::max(1, root_size / p_.min_leaf), std::size_t(1) << std::min(31, p_.max_depth));
            capacity = 2 * leaves - 1;
        }
        while (!ws_.stack.empty()) {
            if (capacity && out.nodes.size() >= capacity / 8) {
                out.nodes.reserve(capacity);
                out.counts.reserve(capacity * value_stride);
                out.missing_left.reserve(capacity);
                capacity = 0;
            }
            const std::size_t frame_at = ws_.stack.size() - 1u;
            const Workspace::Frame fr = ws_.stack.back();
            ws_.stack.pop_back();
            Workspace::Frame lc, rc;
            if (process_one_frame(fr, frame_at, grouped, carry, store_weight, value_stride,
                                  root_size, first, /*allow_mini=*/true, out, lc, rc)) {
                ws_.stack.push_back(rc);
                ws_.stack.push_back(lc);
            }
        }
    }

    void build_subtree_from_parent(const Builder& parent, const Workspace::Frame& pfr,
                                   const std::vector<std::int32_t>& feat_order,
                                   const double* carried_t, const Workspace::Bounds32* carried_bounds,
                                   unsigned sub_seed, bool store_weight, std::size_t value_stride,
                                   GenTree& sub_out, unsigned* out_seed = nullptr,
                                   std::vector<std::int32_t>* out_features = nullptr,
                                   const std::uint64_t* init_ties = nullptr) {
        const int n = ds_.n, d = ds_.d, kt = ds_.kt;
        const int sub_m = pfr.size;
        seed_ = sub_seed;
        tree_workers_ = 1;
        total_w_ = parent.total_w_;
        screen_ = false;
        faithful_ = parent.faithful_;
        reg_ = parent.reg_;
        packed_reg_ = parent.packed_reg_;
        node_sums_ = parent.node_sums_;
        use_qhist_ = parent.use_qhist_;
        use_sp_hist_ = parent.use_sp_hist_;
        et_neon4_direct_ = parent.et_neon4_direct_;
        carry_bounds_ = parent.carry_bounds_;
        use_hist_sub_ = parent.use_hist_sub_;
        unit_bin_ = parent.unit_bin_;
        hist_min_ = parent.hist_min_;
        bin_stride_ = parent.bin_stride_;
        slab_doubles_ = parent.slab_doubles_;
        unit_w_ = parent.unit_w_;
        root_identity_ = false;
        cur_is_root_ = false;
        presort_ = parent.presort_;
        all_listed_ = parent.all_listed_;
        tie_words_ = parent.tie_words_;
        tree_w_ = parent.tree_w_;
        tree_wy_ptr_ = parent.tree_wy_ptr_;
        tree_wy_mo_ptr_ = parent.tree_wy_mo_ptr_;
        lists_ = false;
        sp_feat_active_ = false;
        nz_sorted_ = false;
        pending_list_ = -1;

        for (auto& bank : ws_.bank) {
            if (bank.size() < std::size_t(sub_m)) bank.resize(std::size_t(sub_m));
        }
        const int bank_idx = faithful_ ? 0 : (pfr.depth & 1);
        const Sample* __restrict p_src = parent.ws_.bank[bank_idx].data() + pfr.begin;
        Sample* __restrict s_dst = ws_.bank[bank_idx].data();
        std::memcpy(s_dst, p_src, std::size_t(sub_m) * sizeof(Sample));

        ws_.features = feat_order;
        if (ws_.constant_features.size() != std::size_t(d)) ws_.constant_features.resize(std::size_t(d));
        ws_.l.assign(std::size_t(kt), 0.);
        ws_.t.assign(std::size_t(kt), 0.);
        ws_.m.assign(std::size_t(kt), 0.);
        ws_.z.assign(std::size_t(kt), 0.);
        ws_.child.assign(std::size_t(kt), 0.);

        if (ds_.random_splitter) {
            if ((ds_.bins.qcol || !ds_.codes.empty()) && ws_.byte_vals.size() < std::size_t(sub_m))
                ws_.byte_vals.resize(std::size_t(sub_m));
            if (!ds_.bins.qcol && !ds_.sparse && ws_.vals.size() < std::size_t(sub_m))
                ws_.vals.resize(std::size_t(sub_m));
        }

        if (presort_) {
            list_n_ = sub_m;
            const std::size_t need_lists = std::size_t(d) * std::size_t(sub_m) + 1u;
            if (ws_.lists.size() < need_lists) ws_.lists.resize(need_lists);
            if (ws_.lists_tmp.size() < std::size_t(sub_m) + 1u) ws_.lists_tmp.resize(std::size_t(sub_m) + 1u);
            const std::size_t bit_words = (std::size_t(n) + 63u) / 64u;
            if (ws_.goes_left.size() < bit_words) ws_.goes_left.assign(bit_words, 0u);
            if (ws_.pos_of_row.size() < std::size_t(n)) ws_.pos_of_row.resize(std::size_t(n));
            ws_.node_ties.assign(tie_words_, 0u);
            if (ws_.frame_ties.size() < 2u * tie_words_) ws_.frame_ties.resize(2u * tie_words_);
            std::fill(ws_.frame_ties.begin(), ws_.frame_ties.begin() + std::ptrdiff_t(2u * tie_words_), 0u);
            if (init_ties != nullptr) {
                std::memcpy(ws_.frame_ties.data(), init_ties, tie_words_ * sizeof(std::uint64_t));
            }
            for (int j = pfr.known; j < d; ++j) {
                const int f = feat_order[std::size_t(j)];
                if (!ds_.listed[std::size_t(f)]) continue;
                std::memcpy(ws_.lists.data() + std::size_t(f) * std::size_t(sub_m),
                            parent.ws_.lists.data() + std::size_t(f) * std::size_t(parent.list_n_) + pfr.begin,
                            std::size_t(sub_m) * sizeof(VItem));
            }
        }

        if (ds_.sparse) {
            if (ws_.slot.size() != std::size_t(n)) ws_.slot.assign(std::size_t(n), -1);
            for (int i = 0; i < sub_m; ++i) ws_.slot[std::size_t(p_src[i].row)] = i;
            if (ws_.stamp.size() != std::size_t(d)) {
                ws_.stamp.assign(std::size_t(d), 0u);
                ws_.list_head.assign(std::size_t(d), -1);
                ws_.sp_feat.assign(std::size_t(d), SpFeatSum{0u, -1, 0, 0.f, 0.f, 0., 0.});
                ws_.epoch = 0;
            }
        }

        int sub_hist_slot = -1;
        int sub_hist_origin = 0;
        if (use_qhist_ || use_sp_hist_) {
            if (use_hist_sub_ && slab_doubles_ > 0) {
                const std::size_t slab_bytes = slab_doubles_ * sizeof(double);
                const int max_slots =
                    std::clamp(int((4u << 20) / std::max<std::size_t>(slab_bytes, 1u)), 4, 24);
                const std::size_t need = std::size_t(max_slots) * slab_doubles_;
                if (ws_.hist_slabs.size() < need) ws_.hist_slabs.resize(need);
                ws_.free_hist_slots.clear();
                ws_.free_hist_slots.reserve(std::size_t(max_slots));
                for (int s = max_slots - 1; s >= 0; --s) ws_.free_hist_slots.push_back(s);
                if (pfr.hist_slot >= 0) {
                    sub_hist_slot = alloc_hist_slot();
                    sub_hist_origin = pfr.hist_origin;
                    std::memcpy(hist_slab_ptr(sub_hist_slot),
                                parent.ws_.hist_slabs.data() + std::size_t(pfr.hist_slot) * slab_doubles_,
                                slab_doubles_ * sizeof(double));
                }
            }
            if (use_qhist_) {
                const std::size_t max_feat_doubles = std::size_t(ds_.max_qbins + 1) * std::size_t(bin_stride_);
                if (ws_.hist_scratch.size() < max_feat_doubles) ws_.hist_scratch.resize(max_feat_doubles);
            }
        }

        const std::size_t stride = std::size_t(kt) + 2u;
        if (pfr.carried && carried_t != nullptr) {
            if (ws_.frame_t.size() < 2u * stride) ws_.frame_t.resize(2u * stride);
            std::memcpy(ws_.frame_t.data(), carried_t, stride * sizeof(double));
        }
        if (pfr.has_bounds && carried_bounds != nullptr) {
            if (ws_.frame_bounds.size() < 2u) ws_.frame_bounds.resize(2u);
            ws_.frame_bounds[0] = *carried_bounds;
        }

        sub_out.nodes.clear();
        sub_out.counts.clear();
        sub_out.missing_left.clear();
        sub_out.depth = 0;

        ws_.stack.clear();
        ws_.stack.push_back({0, sub_m, pfr.depth, -1, pfr.known, false, pfr.impurity, pfr.carried,
                             sub_hist_slot, sub_hist_origin, pfr.has_bounds});
        bool first = false;
        run_dfs_loop(/*grouped=*/false, /*carry=*/false, store_weight, value_stride, 0, first, sub_out);

        if (ds_.sparse) {
            for (int i = 0; i < sub_m; ++i) ws_.slot[std::size_t(p_src[i].row)] = -1;
        }
        if (out_seed) *out_seed = seed_;
        if (out_features) *out_features = ws_.features;
    }

    // Speculative 100% bit-exact multi-core subtree builder for single DT/XT trees (exact_parity=True).
    // Exploits the fact that in an unbounded continuous tree with max_features == d and zero constant
    // features, a subtree of m distinct samples performs exactly m - 1 internal splits, each consuming
    // a data-independent sequence of d (DT) or 2*d (XT) PRNG draws and Fisher-Yates feature swaps.
    // Phase 1 expands a top frontier of ~24-32 subtrees in exact preorder using predicted (seed, features).
    // Phase 2 builds all frontier subtrees in parallel across all tree_workers_ (LPT-first).
    // Phase 3 validates exact (out_seed[k], out_features[k]) == (pred_seed[k+1], pred_features[k+1]).
    // If all match (99.9%+ on continuous regression), stitches in exact preorder -> 100% bit-exact!
    // On any speculation miss (e.g. duplicate targets causing early pure leaves or constant features),
    // cleanly restores the root state and returns false so the caller runs exact serial DFS.
    bool build_parallel_exact_subtrees(int size, bool store_weight, std::size_t value_stride, GenTree& out) {
        const int d = ds_.d;
        const bool is_et = ds_.random_splitter;
        const unsigned orig_seed = seed_;
        const std::vector<std::int32_t> orig_features = ws_.features;
        std::vector<Sample> orig_bank0(ws_.bank[0].data(), ws_.bank[0].data() + size);

        auto predict_after_splits = [&](unsigned& s, std::vector<std::int32_t>& feats, int n_splits) noexcept {
            if (n_splits <= 0) return;
            std::int32_t* __restrict fp = feats.data();
            unsigned st = s ? s : 1u;
            const bool use_fm = std::uint32_t(d) < ds_.fm.mult.size();
            auto step = [&]() noexcept -> std::uint32_t {
                st ^= st << 13;
                st ^= st >> 17;
                st ^= st << 5;
                return st & 0x7fffffffu;
            };
            if (is_et) {
                for (int sp = 0; sp < n_splits; ++sp) {
                    for (int f_i = d; f_i > 1; --f_i) {
                        const std::uint32_t r = step();
                        const int f_j = use_fm ? int(ds_.fm.mod(r, std::uint32_t(f_i)))
                                               : int(r % std::uint32_t(f_i));
                        (void)step();
                        std::swap(fp[f_i - 1], fp[f_j]);
                    }
                    (void)step();
                    (void)step();
                }
            } else {
                for (int sp = 0; sp < n_splits; ++sp) {
                    for (int f_i = d; f_i > 1; --f_i) {
                        const std::uint32_t r = step();
                        const int f_j = use_fm ? int(ds_.fm.mod(r, std::uint32_t(f_i)))
                                               : int(r % std::uint32_t(f_i));
                        std::swap(fp[f_i - 1], fp[f_j]);
                    }
                    (void)step();
                }
            }
            s = st;
        };

        auto restore_root = [&]() {
            seed_ = orig_seed;
            ws_.features = orig_features;
            std::memcpy(ws_.bank[0].data(), orig_bank0.data(), std::size_t(size) * sizeof(Sample));
            if (presort_) init_lists(tree_w_, size);
            pending_list_ = -1;
            out.nodes.clear();
            out.counts.clear();
            out.missing_left.clear();
            out.depth = 0;
        };

        struct TopNode {
            Node node;
            std::uint8_t miss_left;
            double t0, wt;
            int depth;
            int left_ref, right_ref;  // >= 0: TopNode index; < 0: frontier index (-1 - ref)
        };
        struct ExactFrontier {
            Workspace::Frame fr;
            unsigned pred_seed;
            std::vector<std::int32_t> pred_features;
            std::vector<std::uint64_t> ties;
            int top_parent;
            bool is_left;
        };

        const std::size_t target_frontier = std::size_t(std::clamp(tree_workers_, 12, 16));
        const int min_frontier_split = 256;

        std::vector<TopNode> top_nodes;
        top_nodes.reserve(target_frontier + 2u);
        std::vector<ExactFrontier> frontier;
        frontier.reserve(target_frontier + 2u);
        std::vector<std::uint64_t> root_ties;
        if (presort_) root_ties.assign(ws_.frame_ties.data(), ws_.frame_ties.data() + tie_words_);
        frontier.push_back({{0, size, 0, -1, 0, false, std::numeric_limits<double>::infinity(), false, -1, 0, false},
                            orig_seed, orig_features, std::move(root_ties), -1, true});
        int top_root = -1;
        bool first = true;
        GenTree single_node;

        // Phase 1: Expand largest frontier nodes while preserving exact left-to-right preorder in frontier[].
        while (frontier.size() < target_frontier) {
            int pick = -1;
            int best_sz = -1;
            for (int i = 0; i < int(frontier.size()); ++i) {
                const Workspace::Frame& f = frontier[std::size_t(i)].fr;
                const bool expandable = first || (f.size >= min_frontier_split && f.impurity > eps);
                if (expandable && f.size > best_sz) {
                    best_sz = f.size;
                    pick = i;
                }
            }
            if (pick < 0) break;

            ExactFrontier cur = frontier[std::size_t(pick)];
            seed_ = cur.pred_seed;
            ws_.features = cur.pred_features;
            if (presort_) {
                if (ws_.frame_ties.size() < 2u * tie_words_) ws_.frame_ties.resize(2u * tie_words_);
                std::memcpy(ws_.frame_ties.data(), cur.ties.data(), tie_words_ * sizeof(std::uint64_t));
            }
            single_node.nodes.clear();
            single_node.counts.clear();
            single_node.missing_left.clear();
            single_node.depth = 0;

            Workspace::Frame lc, rc;
            const bool split_ok = process_one_frame(cur.fr, /*frame_at=*/0u, /*grouped=*/false, /*carry=*/false,
                                                    store_weight, value_stride, size, first, /*allow_mini=*/false,
                                                    single_node, lc, rc);
            if (!split_ok || lc.known > 0 || rc.known > 0) {
                restore_root();
                return false;
            }
            const int tid = int(top_nodes.size());
            top_nodes.push_back({single_node.nodes[0], single_node.missing_left[0],
                                 single_node.counts[0], single_node.counts.back(), cur.fr.depth, -1, -1});
            if (cur.top_parent < 0) top_root = tid;
            else if (cur.is_left) top_nodes[std::size_t(cur.top_parent)].left_ref = tid;
            else top_nodes[std::size_t(cur.top_parent)].right_ref = tid;

            lc.parent = -1; rc.parent = -1;
            std::vector<std::uint64_t> l_ties, r_ties;
            if (presort_) {
                r_ties.assign(ws_.frame_ties.data(), ws_.frame_ties.data() + tie_words_);
                l_ties.assign(ws_.frame_ties.data() + tie_words_, ws_.frame_ties.data() + 2u * tie_words_);
            }
            ExactFrontier lef{lc, seed_, ws_.features, std::move(l_ties), tid, true};
            unsigned r_seed = seed_;
            std::vector<std::int32_t> r_feats = ws_.features;
            predict_after_splits(r_seed, r_feats, lc.size - 1);
            ExactFrontier ref{rc, r_seed, std::move(r_feats), std::move(r_ties), tid, false};

            frontier[std::size_t(pick)] = std::move(lef);
            frontier.insert(frontier.begin() + pick + 1, std::move(ref));
        }

        if (top_nodes.empty() || frontier.size() < 2u) {
            restore_root();
            return false;
        }
        for (int k = 0; k < int(frontier.size()); ++k) {
            const ExactFrontier& ef = frontier[std::size_t(k)];
            if (ef.is_left) top_nodes[std::size_t(ef.top_parent)].left_ref = -1 - k;
            else top_nodes[std::size_t(ef.top_parent)].right_ref = -1 - k;
        }

        // Phase 2: Build every frontier subtree independently in parallel (LPT-first by size).
        const std::size_t n_sub = frontier.size();
        std::vector<std::size_t> order(n_sub);
        for (std::size_t k = 0; k < n_sub; ++k) order[k] = k;
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) noexcept {
            return frontier[a].fr.size > frontier[b].fr.size;
        });

        std::vector<GenTree> sub_trees(n_sub);
        std::vector<unsigned> out_seeds(n_sub, 0u);
        std::vector<std::vector<std::int32_t>> out_feats(n_sub);
        std::vector<std::uint8_t> spec_ok(n_sub, 1u);
        std::mutex pool_mu;
        std::vector<std::unique_ptr<Workspace>> ws_pool;
        ws_pool.reserve(std::size_t(tree_workers_));

        parallel_for(n_sub, tree_workers_, double(size) * double(d) * 5., [&](std::size_t oi) {
            const std::size_t k = order[oi];
            std::unique_ptr<Workspace> local_ws;
            {
                std::lock_guard<std::mutex> lk(pool_mu);
                if (!ws_pool.empty()) {
                    local_ws = std::move(ws_pool.back());
                    ws_pool.pop_back();
                }
            }
            if (!local_ws) local_ws = std::make_unique<Workspace>();
            Builder sub_builder(ds_, crit_, p_, *local_ws, xlogx_, xlogx_size_, /*tree_workers=*/1);
            sub_builder.build_subtree_from_parent(*this, frontier[k].fr, frontier[k].pred_features,
                                                  nullptr, nullptr, frontier[k].pred_seed,
                                                  store_weight, value_stride, sub_trees[k],
                                                  &out_seeds[k], &out_feats[k],
                                                  presort_ ? frontier[k].ties.data() : nullptr);
            if (k + 1u < n_sub) {
                unsigned exp_seed = frontier[k].pred_seed;
                std::vector<std::int32_t> exp_feats = frontier[k].pred_features;
                predict_after_splits(exp_seed, exp_feats, frontier[k].fr.size - 1);
                if (out_seeds[k] != exp_seed || out_feats[k] != exp_feats) spec_ok[k] = 0u;
            }
            {
                std::lock_guard<std::mutex> lk(pool_mu);
                ws_pool.push_back(std::move(local_ws));
            }
        });

        // Phase 3: Check parallel structural-induction validation flags.
        for (std::size_t k = 0; k + 1u < n_sub; ++k) {
            if (!spec_ok[k]) {
                restore_root();
                return false;
            }
        }

        // Exact depth-first preorder stitching: 100% bit-for-bit identical node numbering to sklearn!
        std::size_t total_nodes = top_nodes.size();
        for (const GenTree& st : sub_trees) total_nodes += st.nodes.size();
        out.nodes.clear();
        out.counts.clear();
        out.missing_left.clear();
        out.depth = 0;
        out.nodes.reserve(total_nodes);
        out.counts.reserve(total_nodes * value_stride);
        out.missing_left.reserve(total_nodes);

        auto emit_ref = [&](auto&& self, int ref, int parent_nid, bool is_left) -> void {
            const int base_nid = int(out.nodes.size());
            if (parent_nid >= 0) {
                (is_left ? out.nodes[std::size_t(parent_nid)].left
                         : out.nodes[std::size_t(parent_nid)].right) = base_nid;
            }
            if (ref >= 0) {
                const TopNode& tn = top_nodes[std::size_t(ref)];
                out.depth = std::max(out.depth, tn.depth);
                Node nd = tn.node;
                nd.left = -1;
                nd.right = -1;
                out.nodes.push_back(nd);
                out.missing_left.push_back(tn.miss_left);
                const std::size_t base_c = out.counts.size();
                out.counts.resize(base_c + value_stride, 0.);
                out.counts[base_c] = tn.t0;
                out.counts.back() = tn.wt;
                self(self, tn.left_ref, base_nid, true);
                self(self, tn.right_ref, base_nid, false);
            } else {
                const GenTree& st = sub_trees[std::size_t(-1 - ref)];
                out.depth = std::max(out.depth, st.depth);
                for (Node nd : st.nodes) {
                    if (nd.left >= 0) nd.left += base_nid;
                    if (nd.right >= 0) nd.right += base_nid;
                    out.nodes.push_back(nd);
                }
                out.counts.insert(out.counts.end(), st.counts.begin(), st.counts.end());
                out.missing_left.insert(out.missing_left.end(), st.missing_left.begin(), st.missing_left.end());
            }
        };

        emit_ref(emit_ref, top_root, -1, true);
        seed_ = out_seeds.back();
        ws_.features = out_feats.back();
        return true;
    }

    void build_parallel_subtrees(int size, bool store_weight, std::size_t value_stride, GenTree& out) {
        struct FrontierFrame {
            Workspace::Frame fr;
            std::vector<std::int32_t> features;
            double carried_t[kRegisterOutputs + 2];
            Workspace::Bounds32 bounds;
        };
        const std::size_t stride = std::size_t(ds_.kt) + 2u;
        const std::size_t target_frontier = ds_.random_splitter
            ? std::size_t(std::clamp(tree_workers_ + tree_workers_ / 2, 16, 24))
            : std::size_t(std::clamp(tree_workers_ * (size >= 50000 ? 3 : 2), 16, 48));
        const int min_frontier_split = std::max(p_.min_split, 256);

        std::vector<FrontierFrame> frontier;
        frontier.reserve(target_frontier + 2u);
        {
            FrontierFrame root_ff;
            root_ff.fr = {0, size, 0, -1, 0, false, std::numeric_limits<double>::infinity(), false, -1, 0, false};
            root_ff.features = ws_.features;
            frontier.push_back(std::move(root_ff));
        }
        bool first = true;

        // Phase 1: Priority-by-size frontier expansion using tree_workers_ on top splits.
        while (frontier.size() < target_frontier) {
            int pick = -1;
            int best_sz = -1;
            for (int i = 0; i < int(frontier.size()); ++i) {
                const Workspace::Frame& f = frontier[std::size_t(i)].fr;
                const bool expandable =
                    first || (f.depth < p_.max_depth && f.size >= min_frontier_split &&
                              f.size / 2 >= p_.min_leaf && f.impurity > eps);
                if (expandable && f.size > best_sz) {
                    best_sz = f.size;
                    pick = i;
                }
            }
            if (pick < 0) break;
            FrontierFrame cur = std::move(frontier[std::size_t(pick)]);
            if (std::size_t(pick) + 1u < frontier.size()) frontier[std::size_t(pick)] = std::move(frontier.back());
            frontier.pop_back();

            ws_.features = cur.features;
            if (cur.fr.carried) {
                if (ws_.frame_t.size() < 2u * stride) ws_.frame_t.resize(2u * stride);
                std::memcpy(ws_.frame_t.data(), cur.carried_t, stride * sizeof(double));
            }
            if (cur.fr.has_bounds) {
                if (ws_.frame_bounds.size() < 2u) ws_.frame_bounds.resize(2u);
                ws_.frame_bounds[0] = cur.bounds;
            }
            Workspace::Frame lc, rc;
            if (process_one_frame(cur.fr, /*frame_at=*/0u, /*grouped=*/false, /*carry=*/false,
                                  store_weight, value_stride, size, first, /*allow_mini=*/false,
                                  out, lc, rc)) {
                FrontierFrame rff, lff;
                rff.fr = rc; rff.features = ws_.features;
                lff.fr = lc; lff.features = ws_.features;
                if (rc.carried) std::memcpy(rff.carried_t, ws_.frame_t.data(), stride * sizeof(double));
                if (lc.carried) std::memcpy(lff.carried_t, ws_.frame_t.data() + stride, stride * sizeof(double));
                if (rc.has_bounds) rff.bounds = ws_.frame_bounds[0];
                if (lc.has_bounds) lff.bounds = ws_.frame_bounds[1];
                frontier.push_back(std::move(rff));
                frontier.push_back(std::move(lff));
            }
        }

        if (frontier.empty()) return;

        // Sort descending by node size for Longest-Processing-Time-first dynamic load balance!
        std::sort(frontier.begin(), frontier.end(),
                  [](const FrontierFrame& a, const FrontierFrame& b) noexcept {
                      return a.fr.size > b.fr.size;
                  });

        // Phase 2: Build every frontier subtree independently in parallel with zero false sharing.
        const std::size_t n_sub = frontier.size();
        std::vector<GenTree> sub_trees(n_sub);
        std::mutex pool_mu;
        std::vector<std::unique_ptr<Workspace>> ws_pool;
        ws_pool.reserve(std::size_t(tree_workers_));

        parallel_for(n_sub, tree_workers_, double(size) * double(ds_.d) * 5., [&](std::size_t k) {
            std::unique_ptr<Workspace> local_ws;
            {
                std::lock_guard<std::mutex> lk(pool_mu);
                if (!ws_pool.empty()) {
                    local_ws = std::move(ws_pool.back());
                    ws_pool.pop_back();
                }
            }
            if (!local_ws) local_ws = std::make_unique<Workspace>();
            const unsigned sub_seed = seed_ ^ (std::uint32_t(k + 1u) * 0x9e3779b9u);
            Builder sub_builder(ds_, crit_, p_, *local_ws, xlogx_, xlogx_size_, /*tree_workers=*/1);
            sub_builder.build_subtree_from_parent(*this, frontier[k].fr, frontier[k].features,
                                                  frontier[k].fr.carried ? frontier[k].carried_t : nullptr,
                                                  frontier[k].fr.has_bounds ? &frontier[k].bounds : nullptr,
                                                  sub_seed, store_weight, value_stride, sub_trees[k]);
            {
                std::lock_guard<std::mutex> lk(pool_mu);
                ws_pool.push_back(std::move(local_ws));
            }
        });

        for (auto& ff : frontier) {
            if (ff.fr.hist_slot >= 0) release_hist_slot(ff.fr.hist_slot);
        }

        // Phase 3: Linear stitch into `out`, preserving child > parent invariant.
        std::size_t total_nodes = out.nodes.size();
        for (const auto& sub : sub_trees) total_nodes += sub.nodes.size();
        if (total_nodes >= std::size_t(std::numeric_limits<std::int32_t>::max()))
            throw InputError("Tree exceeds the supported number of nodes.");
        out.nodes.reserve(total_nodes);
        out.counts.reserve(total_nodes * value_stride);
        out.missing_left.reserve(total_nodes);
        for (std::size_t k = 0; k < n_sub; ++k) {
            const Workspace::Frame& pfr = frontier[k].fr;
            const GenTree& sub = sub_trees[k];
            if (sub.nodes.empty()) continue;
            const int base_id = int(out.nodes.size());
            if (pfr.parent >= 0) {
                Node& parent = out.nodes[std::size_t(pfr.parent)];
                (pfr.left ? parent.left : parent.right) = base_id;
            }
            out.depth = std::max(out.depth, sub.depth);
            for (Node nd : sub.nodes) {
                if (nd.left >= 0) nd.left += base_id;
                if (nd.right >= 0) nd.right += base_id;
                out.nodes.push_back(nd);
            }
            out.counts.insert(out.counts.end(), sub.counts.begin(), sub.counts.end());
            out.missing_left.insert(out.missing_left.end(), sub.missing_left.begin(), sub.missing_left.end());
        }
    }
    const Dataset& ds_;
    const Criterion& crit_;
    const Params& p_;
    Workspace& ws_;
    const double* xlogx_ = nullptr;
    std::size_t xlogx_size_ = 0;
    int tree_workers_ = 1;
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
    bool packed_reg_ = false;
    double sq_total_ = 0.;
    // Order-free regression outside the faithful mode: each node stores its
    // w * y and w contiguously while it sums its totals (ws_.node_wy,
    // ws_.node_w, in the order of its samples, which nothing permutes until
    // the partition), so candidates read them instead of gathering targets
    // row by row.
    bool node_sums_ = false;
    bool use_qhist_ = false;
    bool use_sp_hist_ = false;
    bool et_neon4_direct_ = false;
    bool carry_bounds_ = false;
    bool use_hist_sub_ = false;
    bool unit_bin_ = false;
    int hist_min_ = 128;
    int bin_stride_ = 4;
    std::size_t slab_doubles_ = 0;
    bool unit_w_ = false;  // every row of the tree weighs 0 or 1
    bool root_identity_ = false;
    bool cur_is_root_ = false;
    bool m2_active_ = false;
    bool m8_exact_active_ = false;
    int m8_m_ = 0;
    const float* m8_rx_[8] = {};
    bool et_tile_active_ = false;
    int et_tile_stride_ = 0;
    std::int32_t m2_row0_ = -1;
    const float* m2_rx_[2] = {nullptr, nullptr};
    double m2_sc_[2] = {0., 0.};
    bool m2_ok_[2] = {false, false};
    int node_m_ = 0;       // samples of the node whose sums are stored
    // Presorted lists (order-keeping dense regression, best splitter).
    bool presort_ = false;
    bool all_listed_ = false;
    int list_n_ = 0;            // rows of the tree, the length of every feature's segment
    int node_begin_ = 0;        // the node's range start in every segment
    int pending_list_ = -1;     // feature whose list holds the node's order, not yet copied to the samples
    std::size_t tie_words_ = 0;
    const double* tree_w_ = nullptr;
    const TreeWY* tree_wy_ptr_ = nullptr;
    const double* tree_wy_mo_ptr_ = nullptr;
    double fast_l_ = 0., fast_r_ = 0., margin_ = 0.;
    double child_w_ = 0.;  // left child's weight after the last partition
    float best_cut_ = 0.f;  // inclusive float or byte cut for partitioning grouped rows
    // Sparse: the current node's nonzeros are held in per-feature lists.
    bool lists_ = false;
    bool sp_feat_active_ = false;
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
        const std::uint32_t span = std::uint32_t(high - low);
        const std::uint32_t r = forest_draw(seed_);
        if (__builtin_expect(span < ds_.fm.mult.size(), 1)) return low + std::int64_t(ds_.fm.mod(r, span));
        return low + std::int64_t(r % span);
    }

    // Transpose m <= 32 rows of row-major ds_.rowx once into L1-resident et_tile[f * m_pad + i]
    // while computing exact per-feature [et_lo[f], et_hi[f], et_nm[f]] via NEON 4x4 transpose.
    void build_et_tile(const std::int32_t* __restrict rows, int m) noexcept {
        const int d = ds_.d;
        const int m_pad = (m + 3) & ~3;
        et_tile_stride_ = m_pad;
        float* __restrict tile = ws_.et_tile;
        float* __restrict lo_a = ws_.et_lo;
        float* __restrict hi_a = ws_.et_hi;
        std::int32_t* __restrict nm_a = ws_.et_nm;
        const float inf_f = std::numeric_limits<float>::infinity();
        for (int f = 0; f < d; ++f) {
            lo_a[f] = inf_f;
            hi_a[f] = -inf_f;
            nm_a[f] = 0;
        }
        const float* __restrict rx = ds_.rowx;
        const std::size_t sd = std::size_t(d);
        int i = 0;
#if defined(__aarch64__)
        for (; i + 4 <= m; i += 4) {
            const float* __restrict r0 = rx + std::size_t(rows[i]) * sd;
            const float* __restrict r1 = rx + std::size_t(rows[i + 1]) * sd;
            const float* __restrict r2 = rx + std::size_t(rows[i + 2]) * sd;
            const float* __restrict r3 = rx + std::size_t(rows[i + 3]) * sd;
            int f = 0;
            for (; f + 4 <= d; f += 4) {
                const float32x4_t a0 = vld1q_f32(r0 + f);
                const float32x4_t a1 = vld1q_f32(r1 + f);
                const float32x4_t a2 = vld1q_f32(r2 + f);
                const float32x4_t a3 = vld1q_f32(r3 + f);
                // Update per-feature min/max/nan-count across the 4 rows directly in row layout!
                const float32x4_t cur_lo = vld1q_f32(lo_a + f);
                const float32x4_t cur_hi = vld1q_f32(hi_a + f);
                const float32x4_t mn01 = vminnmq_f32(a0, a1);
                const float32x4_t mn23 = vminnmq_f32(a2, a3);
                const float32x4_t mx01 = vmaxnmq_f32(a0, a1);
                const float32x4_t mx23 = vmaxnmq_f32(a2, a3);
                vst1q_f32(lo_a + f, vminnmq_f32(cur_lo, vminnmq_f32(mn01, mn23)));
                vst1q_f32(hi_a + f, vmaxnmq_f32(cur_hi, vmaxnmq_f32(mx01, mx23)));
                if (ds_.any_nan) {
                    uint32x4_t nc = vreinterpretq_u32_s32(vld1q_s32(nm_a + f));
                    nc = vsubq_u32(nc, vmvnq_u32(vceqq_f32(a0, a0)));
                    nc = vsubq_u32(nc, vmvnq_u32(vceqq_f32(a1, a1)));
                    nc = vsubq_u32(nc, vmvnq_u32(vceqq_f32(a2, a2)));
                    nc = vsubq_u32(nc, vmvnq_u32(vceqq_f32(a3, a3)));
                    vst1q_s32(nm_a + f, vreinterpretq_s32_u32(nc));
                }
                // 4x4 NEON float transpose -> 4 contiguous feature slices of 4 samples.
                const float32x4_t t0 = vtrn1q_f32(a0, a1);
                const float32x4_t t1 = vtrn2q_f32(a0, a1);
                const float32x4_t t2 = vtrn1q_f32(a2, a3);
                const float32x4_t t3 = vtrn2q_f32(a2, a3);
                const float32x4_t c0 = vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
                const float32x4_t c1 = vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
                const float32x4_t c2 = vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
                const float32x4_t c3 = vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
                vst1q_f32(tile + std::size_t(f) * std::size_t(m_pad) + i, c0);
                vst1q_f32(tile + std::size_t(f + 1) * std::size_t(m_pad) + i, c1);
                vst1q_f32(tile + std::size_t(f + 2) * std::size_t(m_pad) + i, c2);
                vst1q_f32(tile + std::size_t(f + 3) * std::size_t(m_pad) + i, c3);
            }
            for (; f < d; ++f) {
                const float v0 = r0[f], v1 = r1[f], v2 = r2[f], v3 = r3[f];
                float* dst = tile + std::size_t(f) * std::size_t(m_pad) + i;
                dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
                float lo = lo_a[f], hi = hi_a[f];
                int nm = nm_a[f];
                for (float v : {v0, v1, v2, v3}) {
                    if (v != v) ++nm;
                    else { if (v < lo) lo = v; if (v > hi) hi = v; }
                }
                lo_a[f] = lo; hi_a[f] = hi; nm_a[f] = nm;
            }
        }
#endif
        for (; i < m; ++i) {
            const float* __restrict ri = rx + std::size_t(rows[i]) * sd;
            for (int f = 0; f < d; ++f) {
                const float v = ri[f];
                tile[std::size_t(f) * std::size_t(m_pad) + i] = v;
                if (v != v) ++nm_a[f];
                else {
                    if (v < lo_a[f]) lo_a[f] = v;
                    if (v > hi_a[f]) hi_a[f] = v;
                }
            }
        }
    }

#if defined(__aarch64__)
    // Vectorized 4-lane xorshift32 -> 4 float32 thresholds in [lo, hi).
    static inline float32x4_t draw_thr4_neon(uint32x4_t& st, float32x4_t lo, float32x4_t hi) noexcept {
        st = veorq_u32(st, vshlq_n_u32(st, 13));
        st = veorq_u32(st, vshrq_n_u32(st, 17));
        st = veorq_u32(st, vshlq_n_u32(st, 5));
        const float32x4_t u = vmulq_n_f32(vcvtq_f32_u32(vshrq_n_u32(st, 9)), 1.1920928955078125e-7f);
        float32x4_t thr = vaddq_f32(lo, vmulq_f32(u, vsubq_f32(hi, lo)));
        return vbslq_f32(vcgeq_f32(thr, hi), lo, thr);
    }

    inline uint32x4_t init_rng4() noexcept {
        const std::uint32_t s[4] = {
            forest_draw(seed_) | 1u,
            forest_draw(seed_) | 1u,
            forest_draw(seed_) | 1u,
            forest_draw(seed_) | 1u,
        };
        return vld1q_u32(s);
    }

    // Helper: center node targets into float32 (sample-major [m * outs]) with overflow/underflow guard.
    static inline void center_targets_f32(const double* __restrict wy, const double* __restrict w,
                                          const double* __restrict t, double wt, int m, int outs, bool unit,
                                          bool wy_is_output_major, std::size_t wy_stride,
                                          float* __restrict dy_f, float* __restrict w_f,
                                          double& wt_scale) noexcept {
        double mu[kRegisterOutputs];
        for (int o = 0; o < outs; ++o) mu[o] = t[o] / wt;
        double max_abs = 0.;
        if (outs == 1 && unit) {
            const double m0 = mu[0];
            for (int i = 0; i < m; ++i) {
                const double d0 = wy[i] - m0;
                const double a = std::abs(d0);
                if (a > max_abs) max_abs = a;
                dy_f[i] = float(d0);
            }
            if (__builtin_expect(max_abs > 1e15 || (max_abs > 0. && max_abs < 1e-15), 0)) {
                const double inv = 1. / max_abs;
                for (int i = 0; i < m; ++i) dy_f[i] = float((wy[i] - m0) * inv);
            }
            wt_scale = 1.;
            return;
        }
        for (int i = 0; i < m; ++i) {
            const double wi = unit ? 1. : w[i];
            if (!unit) w_f[i] = float(wi);
            for (int o = 0; o < outs; ++o) {
                const double wy_io = wy_is_output_major ? wy[std::size_t(o) * wy_stride + std::size_t(i)]
                                                        : wy[std::size_t(i) * wy_stride + std::size_t(o)];
                const double dv = wy_io - wi * mu[o];
                const double a = std::abs(dv);
                if (a > max_abs) max_abs = a;
                dy_f[std::size_t(i) * std::size_t(outs) + std::size_t(o)] = float(dv);
            }
        }
        if (__builtin_expect(max_abs > 1e15 || (max_abs > 0. && max_abs < 1e-15), 0)) {
            const double inv = 1. / max_abs;
            for (int i = 0; i < m; ++i) {
                const double wi = unit ? 1. : w[i];
                for (int o = 0; o < outs; ++o) {
                    const double wy_io = wy_is_output_major ? wy[std::size_t(o) * wy_stride + std::size_t(i)]
                                                            : wy[std::size_t(i) * wy_stride + std::size_t(o)];
                    dy_f[std::size_t(i) * std::size_t(outs) + std::size_t(o)] = float((wy_io - wi * mu[o]) * inv);
                }
            }
        }
        wt_scale = 1.;
        if (!unit && __builtin_expect(wt > 1e15 || (wt > 0. && wt < 1e-15), 0)) {
            wt_scale = 1. / wt;
            for (int i = 0; i < m; ++i) w_f[i] = float(w[i] * wt_scale);
        }
    }

    // Center targets directly from Sample* s into float32 (sample-major [m * outs])
    // without touching ws_.node_wy / ws_.node_w / ws_.node_rows.
    void center_targets_from_samples_f32(const Sample* __restrict s, const double* __restrict t,
                                         double wt, int m, int outs, bool unit,
                                         float* __restrict dy_f, float* __restrict w_f,
                                         double& wt_scale) const noexcept {
        double mu[kRegisterOutputs];
        for (int o = 0; o < outs; ++o) mu[o] = t[o] / wt;
        double max_abs = 0.;
        if (packed_reg_) {
            const double m0 = mu[0];
            if (unit) {
                for (int i = 0; i < m; ++i) {
                    const double d0 = s[i].w - m0;
                    const double a = std::abs(d0);
                    if (a > max_abs) max_abs = a;
                    dy_f[i] = float(d0);
                }
                if (__builtin_expect(max_abs > 1e12 || (max_abs > 0. && max_abs < 1e-12), 0)) {
                    const double inv = 1. / max_abs;
                    for (int i = 0; i < m; ++i) dy_f[i] = float((s[i].w - m0) * inv);
                }
                wt_scale = 1.;
                return;
            }
            for (int i = 0; i < m; ++i) {
                const double wi = double(s[i].y);
                w_f[i] = float(wi);
                const double d0 = wi * (s[i].w - m0);
                const double a = std::abs(d0);
                if (a > max_abs) max_abs = a;
                dy_f[i] = float(d0);
            }
            if (__builtin_expect(max_abs > 1e12 || (max_abs > 0. && max_abs < 1e-12), 0)) {
                const double inv = 1. / max_abs;
                for (int i = 0; i < m; ++i) dy_f[i] = float(double(s[i].y) * (s[i].w - m0) * inv);
            }
            wt_scale = 1.;
            if (__builtin_expect(wt > 1e12 || (wt > 0. && wt < 1e-12), 0)) {
                wt_scale = 1. / wt;
                for (int i = 0; i < m; ++i) w_f[i] = float(double(s[i].y) * wt_scale);
            }
            return;
        }
        const double* __restrict y = ds_.target;
        if (outs == 3 && unit) {
            const double m0 = mu[0], m1 = mu[1], m2 = mu[2];
            for (int i = 0; i < m; ++i) {
                const double* __restrict yr = y + std::size_t(s[i].row) * 3u;
                const double d0 = yr[0] - m0, d1 = yr[1] - m1, d2 = yr[2] - m2;
                const double a = std::max(std::abs(d0), std::max(std::abs(d1), std::abs(d2)));
                if (a > max_abs) max_abs = a;
                float* __restrict dp = dy_f + std::size_t(i) * 3u;
                dp[0] = float(d0); dp[1] = float(d1); dp[2] = float(d2);
            }
            if (__builtin_expect(max_abs > 1e12 || (max_abs > 0. && max_abs < 1e-12), 0)) {
                const double inv = 1. / max_abs;
                for (int i = 0; i < m; ++i) {
                    const double* __restrict yr = y + std::size_t(s[i].row) * 3u;
                    float* __restrict dp = dy_f + std::size_t(i) * 3u;
                    dp[0] = float((yr[0] - m0) * inv);
                    dp[1] = float((yr[1] - m1) * inv);
                    dp[2] = float((yr[2] - m2) * inv);
                }
            }
            wt_scale = 1.;
            return;
        }
        for (int i = 0; i < m; ++i) {
            const double wi = unit ? 1. : s[i].w;
            if (!unit) w_f[i] = float(wi);
            const double* __restrict yr = y + std::size_t(s[i].row) * std::size_t(outs);
            for (int o = 0; o < outs; ++o) {
                const double dv = wi * (yr[o] - mu[o]);
                const double a = std::abs(dv);
                if (a > max_abs) max_abs = a;
                dy_f[std::size_t(i) * std::size_t(outs) + std::size_t(o)] = float(dv);
            }
        }
        if (__builtin_expect(max_abs > 1e12 || (max_abs > 0. && max_abs < 1e-12), 0)) {
            const double inv = 1. / max_abs;
            for (int i = 0; i < m; ++i) {
                const double wi = unit ? 1. : s[i].w;
                const double* __restrict yr = y + std::size_t(s[i].row) * std::size_t(outs);
                for (int o = 0; o < outs; ++o)
                    dy_f[std::size_t(i) * std::size_t(outs) + std::size_t(o)] = float(wi * (yr[o] - mu[o]) * inv);
            }
        }
        wt_scale = 1.;
        if (!unit && __builtin_expect(wt > 1e12 || (wt > 0. && wt < 1e-12), 0)) {
            wt_scale = 1. / wt;
            for (int i = 0; i < m; ++i) w_f[i] = float(s[i].w * wt_scale);
        }
    }

    // Score up to 20 features in parallel in centered float32x4_t NEON for ExtraTrees (m >= 2).
    // Uses 0 Pass-1 reads when bounds are carried from parent's fused partition or at identity root,
    // and computes dy in-register directly from Sample* s (zero node_wy/node_w/node_rows/node_dy_f)!
    int split_node_et_neon4(const Sample* __restrict s, int m, double wt, int n_known,
                            const Workspace::Bounds32* pre_bounds, Best& best) {
        const int d = ds_.d;
        const int outs = ds_.outputs;
        const float tol = ds_.tolerance();
        const int min_leaf = p_.min_leaf;
        const double mwl = p_.min_weight_leaf;
        const float* __restrict rx = ds_.rowx;
        const std::size_t sd = std::size_t(d);
        const double* __restrict t = ws_.t.data();
        const bool has_nan = ds_.any_nan;
        const bool unit = unit_w_;
        const std::size_t m_sz = std::size_t(m);

        const double mu0 = t[0] / wt;
        const double var0 = std::max(0., sq_total_ / wt - mu0 * mu0);
        const bool direct_y1 = (outs == 1 && packed_reg_ && unit && d <= 24 && var0 > 1e-20 && var0 < 1e20);

        float* __restrict dy_f = nullptr;
        float* __restrict w_f = nullptr;
        double wt_scale = 1.;
        if (!direct_y1) {
            if (ws_.node_dy_f.size() < m_sz * std::size_t(outs)) ws_.node_dy_f.resize(m_sz * std::size_t(outs));
            if (!unit && ws_.node_w_f.size() < m_sz) ws_.node_w_f.resize(m_sz);
            dy_f = ws_.node_dy_f.data();
            w_f = unit ? nullptr : ws_.node_w_f.data();
            center_targets_from_samples_f32(s, t, wt, m, outs, unit, dy_f, w_f, wt_scale);
        }
        const double wt_eff = wt * wt_scale;
        const double mwl_eff = mwl * wt_scale;

        alignas(16) float lo_a[256], hi_a[256], thr_a[256];
        alignas(16) std::int32_t nm_a[256];
        alignas(16) std::uint32_t ml_a[256], valid_a[256];
        const int d4 = (d + 3) & ~3;
        const float inf_f = std::numeric_limits<float>::infinity();

        // Pass 1: per-feature [lo, hi, nm] (O(1) from carried parent bounds or identity root!).
        const bool par_rows = tree_workers_ > 1 && std::int64_t(m) * std::int64_t(d) >= 32768 && m >= 1024;
        const int n_chunks = par_rows ? std::min(tree_workers_, std::max(2, m / 512)) : 1;
        if (pre_bounds != nullptr) {
            for (int f = 0; f < d; ++f) {
                lo_a[f] = pre_bounds->lo[f];
                hi_a[f] = pre_bounds->hi[f];
                nm_a[f] = pre_bounds->nm[f];
            }
            for (int f = d; f < d4; ++f) { lo_a[f] = 0.f; hi_a[f] = 0.f; nm_a[f] = 0; }
        } else if (cur_is_root_) {
            for (int f = 0; f < d; ++f) {
                lo_a[f] = ds_.col_lo[std::size_t(f)];
                hi_a[f] = ds_.col_hi[std::size_t(f)];
                nm_a[f] = ds_.col_nm[std::size_t(f)];
            }
            for (int f = d; f < d4; ++f) { lo_a[f] = 0.f; hi_a[f] = 0.f; nm_a[f] = 0; }
        } else if (par_rows) {
            std::vector<float> lo_c(std::size_t(n_chunks) * std::size_t(d4), inf_f);
            std::vector<float> hi_c(std::size_t(n_chunks) * std::size_t(d4), -inf_f);
            std::vector<std::int32_t> nm_c(std::size_t(n_chunks) * std::size_t(d4), 0);
            parallel_for(std::size_t(n_chunks), tree_workers_, double(m) * double(d) * 2., [&](std::size_t ci) {
                const int r0 = int(ci) * m / n_chunks;
                const int r1 = (int(ci) + 1) * m / n_chunks;
                float* lc = lo_c.data() + ci * std::size_t(d4);
                float* hc = hi_c.data() + ci * std::size_t(d4);
                std::int32_t* nc = nm_c.data() + ci * std::size_t(d4);
                for (int f0 = 0; f0 < d; f0 += 16) {
                    if (f0 + 16 <= d) {
                        float32x4_t lo0 = vdupq_n_f32(inf_f), lo1 = lo0, lo2 = lo0, lo3 = lo0;
                        float32x4_t hi0 = vdupq_n_f32(-inf_f), hi1 = hi0, hi2 = hi0, hi3 = hi0;
                        uint32x4_t nm0 = vdupq_n_u32(0), nm1 = nm0, nm2 = nm0, nm3 = nm0;
                        for (int i = r0; i < r1; ++i) {
                            const float* __restrict rp = rx + std::size_t(s[i].row) * sd + f0;
                            const float32x4_t v0 = vld1q_f32(rp), v1 = vld1q_f32(rp + 4);
                            const float32x4_t v2 = vld1q_f32(rp + 8), v3 = vld1q_f32(rp + 12);
                            lo0 = vminnmq_f32(lo0, v0); hi0 = vmaxnmq_f32(hi0, v0);
                            lo1 = vminnmq_f32(lo1, v1); hi1 = vmaxnmq_f32(hi1, v1);
                            lo2 = vminnmq_f32(lo2, v2); hi2 = vmaxnmq_f32(hi2, v2);
                            lo3 = vminnmq_f32(lo3, v3); hi3 = vmaxnmq_f32(hi3, v3);
                            if (has_nan) {
                                nm0 = vsubq_u32(nm0, vmvnq_u32(vceqq_f32(v0, v0)));
                                nm1 = vsubq_u32(nm1, vmvnq_u32(vceqq_f32(v1, v1)));
                                nm2 = vsubq_u32(nm2, vmvnq_u32(vceqq_f32(v2, v2)));
                                nm3 = vsubq_u32(nm3, vmvnq_u32(vceqq_f32(v3, v3)));
                            }
                        }
                        vst1q_f32(lc + f0, lo0); vst1q_f32(hc + f0, hi0); vst1q_s32(nc + f0, vreinterpretq_s32_u32(nm0));
                        vst1q_f32(lc + f0 + 4, lo1); vst1q_f32(hc + f0 + 4, hi1); vst1q_s32(nc + f0 + 4, vreinterpretq_s32_u32(nm1));
                        vst1q_f32(lc + f0 + 8, lo2); vst1q_f32(hc + f0 + 8, hi2); vst1q_s32(nc + f0 + 8, vreinterpretq_s32_u32(nm2));
                        vst1q_f32(lc + f0 + 12, lo3); vst1q_f32(hc + f0 + 12, hi3); vst1q_s32(nc + f0 + 12, vreinterpretq_s32_u32(nm3));
                    } else {
                        for (int i = r0; i < r1; ++i) {
                            const float* __restrict rp = rx + std::size_t(s[i].row) * sd;
                            for (int f = f0; f < d; ++f) {
                                const float v = rp[f];
                                if (v != v) ++nc[f];
                                else { if (v < lc[f]) lc[f] = v; if (v > hc[f]) hc[f] = v; }
                            }
                        }
                    }
                }
            });
            for (int f = 0; f < d; ++f) {
                float lo = inf_f, hi = -inf_f;
                int nm = 0;
                for (int c = 0; c < n_chunks; ++c) {
                    const std::size_t off = std::size_t(c) * std::size_t(d4) + std::size_t(f);
                    if (lo_c[off] < lo) lo = lo_c[off];
                    if (hi_c[off] > hi) hi = hi_c[off];
                    nm += nm_c[off];
                }
                lo_a[f] = lo; hi_a[f] = hi; nm_a[f] = nm;
            }
            for (int f = d; f < d4; ++f) { lo_a[f] = 0.f; hi_a[f] = 0.f; nm_a[f] = 0; }
        } else {
            for (int f = 0; f < d4; ++f) { lo_a[f] = inf_f; hi_a[f] = -inf_f; nm_a[f] = 0; }
            int f0 = 0;
            for (; d == 20 && f0 + 20 <= d; f0 += 20) {
                float32x4_t lo0 = vdupq_n_f32(inf_f), lo1 = lo0, lo2 = lo0, lo3 = lo0, lo4 = lo0;
                float32x4_t hi0 = vdupq_n_f32(-inf_f), hi1 = hi0, hi2 = hi0, hi3 = hi0, hi4 = hi0;
                uint32x4_t nm0 = vdupq_n_u32(0), nm1 = nm0, nm2 = nm0, nm3 = nm0, nm4 = nm0;
                if (!has_nan) {
                    for (int i = 0; i < m; ++i) {
                        const float* __restrict rp = rx + std::size_t(s[i].row) * sd + f0;
                        const float32x4_t v0 = vld1q_f32(rp), v1 = vld1q_f32(rp + 4);
                        const float32x4_t v2 = vld1q_f32(rp + 8), v3 = vld1q_f32(rp + 12), v4 = vld1q_f32(rp + 16);
                        lo0 = vminnmq_f32(lo0, v0); hi0 = vmaxnmq_f32(hi0, v0);
                        lo1 = vminnmq_f32(lo1, v1); hi1 = vmaxnmq_f32(hi1, v1);
                        lo2 = vminnmq_f32(lo2, v2); hi2 = vmaxnmq_f32(hi2, v2);
                        lo3 = vminnmq_f32(lo3, v3); hi3 = vmaxnmq_f32(hi3, v3);
                        lo4 = vminnmq_f32(lo4, v4); hi4 = vmaxnmq_f32(hi4, v4);
                    }
                } else {
                    for (int i = 0; i < m; ++i) {
                        const float* __restrict rp = rx + std::size_t(s[i].row) * sd + f0;
                        const float32x4_t v0 = vld1q_f32(rp), v1 = vld1q_f32(rp + 4);
                        const float32x4_t v2 = vld1q_f32(rp + 8), v3 = vld1q_f32(rp + 12), v4 = vld1q_f32(rp + 16);
                        lo0 = vminnmq_f32(lo0, v0); hi0 = vmaxnmq_f32(hi0, v0);
                        lo1 = vminnmq_f32(lo1, v1); hi1 = vmaxnmq_f32(hi1, v1);
                        lo2 = vminnmq_f32(lo2, v2); hi2 = vmaxnmq_f32(hi2, v2);
                        lo3 = vminnmq_f32(lo3, v3); hi3 = vmaxnmq_f32(hi3, v3);
                        lo4 = vminnmq_f32(lo4, v4); hi4 = vmaxnmq_f32(hi4, v4);
                        nm0 = vsubq_u32(nm0, vmvnq_u32(vceqq_f32(v0, v0)));
                        nm1 = vsubq_u32(nm1, vmvnq_u32(vceqq_f32(v1, v1)));
                        nm2 = vsubq_u32(nm2, vmvnq_u32(vceqq_f32(v2, v2)));
                        nm3 = vsubq_u32(nm3, vmvnq_u32(vceqq_f32(v3, v3)));
                        nm4 = vsubq_u32(nm4, vmvnq_u32(vceqq_f32(v4, v4)));
                    }
                }
                vst1q_f32(lo_a + f0, lo0); vst1q_f32(hi_a + f0, hi0); vst1q_s32(nm_a + f0, vreinterpretq_s32_u32(nm0));
                vst1q_f32(lo_a + f0 + 4, lo1); vst1q_f32(hi_a + f0 + 4, hi1); vst1q_s32(nm_a + f0 + 4, vreinterpretq_s32_u32(nm1));
                vst1q_f32(lo_a + f0 + 8, lo2); vst1q_f32(hi_a + f0 + 8, hi2); vst1q_s32(nm_a + f0 + 8, vreinterpretq_s32_u32(nm2));
                vst1q_f32(lo_a + f0 + 12, lo3); vst1q_f32(hi_a + f0 + 12, hi3); vst1q_s32(nm_a + f0 + 12, vreinterpretq_s32_u32(nm3));
                vst1q_f32(lo_a + f0 + 16, lo4); vst1q_f32(hi_a + f0 + 16, hi4); vst1q_s32(nm_a + f0 + 16, vreinterpretq_s32_u32(nm4));
            }
            for (; f0 + 16 <= d; f0 += 16) {
                float32x4_t lo0 = vdupq_n_f32(inf_f), lo1 = lo0, lo2 = lo0, lo3 = lo0;
                float32x4_t hi0 = vdupq_n_f32(-inf_f), hi1 = hi0, hi2 = hi0, hi3 = hi0;
                uint32x4_t nm0 = vdupq_n_u32(0), nm1 = nm0, nm2 = nm0, nm3 = nm0;
                if (!has_nan) {
                    for (int i = 0; i < m; ++i) {
                        const float* __restrict rp = rx + std::size_t(s[i].row) * sd + f0;
                        const float32x4_t v0 = vld1q_f32(rp), v1 = vld1q_f32(rp + 4);
                        const float32x4_t v2 = vld1q_f32(rp + 8), v3 = vld1q_f32(rp + 12);
                        lo0 = vminnmq_f32(lo0, v0); hi0 = vmaxnmq_f32(hi0, v0);
                        lo1 = vminnmq_f32(lo1, v1); hi1 = vmaxnmq_f32(hi1, v1);
                        lo2 = vminnmq_f32(lo2, v2); hi2 = vmaxnmq_f32(hi2, v2);
                        lo3 = vminnmq_f32(lo3, v3); hi3 = vmaxnmq_f32(hi3, v3);
                    }
                } else {
                    for (int i = 0; i < m; ++i) {
                        const float* __restrict rp = rx + std::size_t(s[i].row) * sd + f0;
                        const float32x4_t v0 = vld1q_f32(rp), v1 = vld1q_f32(rp + 4);
                        const float32x4_t v2 = vld1q_f32(rp + 8), v3 = vld1q_f32(rp + 12);
                        lo0 = vminnmq_f32(lo0, v0); hi0 = vmaxnmq_f32(hi0, v0);
                        lo1 = vminnmq_f32(lo1, v1); hi1 = vmaxnmq_f32(hi1, v1);
                        lo2 = vminnmq_f32(lo2, v2); hi2 = vmaxnmq_f32(hi2, v2);
                        lo3 = vminnmq_f32(lo3, v3); hi3 = vmaxnmq_f32(hi3, v3);
                        nm0 = vsubq_u32(nm0, vmvnq_u32(vceqq_f32(v0, v0)));
                        nm1 = vsubq_u32(nm1, vmvnq_u32(vceqq_f32(v1, v1)));
                        nm2 = vsubq_u32(nm2, vmvnq_u32(vceqq_f32(v2, v2)));
                        nm3 = vsubq_u32(nm3, vmvnq_u32(vceqq_f32(v3, v3)));
                    }
                }
                vst1q_f32(lo_a + f0, lo0); vst1q_f32(hi_a + f0, hi0); vst1q_s32(nm_a + f0, vreinterpretq_s32_u32(nm0));
                vst1q_f32(lo_a + f0 + 4, lo1); vst1q_f32(hi_a + f0 + 4, hi1); vst1q_s32(nm_a + f0 + 4, vreinterpretq_s32_u32(nm1));
                vst1q_f32(lo_a + f0 + 8, lo2); vst1q_f32(hi_a + f0 + 8, hi2); vst1q_s32(nm_a + f0 + 8, vreinterpretq_s32_u32(nm2));
                vst1q_f32(lo_a + f0 + 12, lo3); vst1q_f32(hi_a + f0 + 12, hi3); vst1q_s32(nm_a + f0 + 12, vreinterpretq_s32_u32(nm3));
            }
            if (f0 < d) {
                for (int i = 0; i < m; ++i) {
                    const float* __restrict rp = rx + std::size_t(s[i].row) * sd;
                    for (int f = f0; f < d; ++f) {
                        const float v = rp[f];
                        if (v != v) ++nm_a[f];
                        else { if (v < lo_a[f]) lo_a[f] = v; if (v > hi_a[f]) hi_a[f] = v; }
                    }
                }
            }
            for (int f = d; f < d4; ++f) { lo_a[f] = 0.f; hi_a[f] = 0.f; nm_a[f] = 0; }
        }

        // Draw thresholds & ml flags in NEON for all valid features.
        uint32x4_t rng4 = init_rng4();
        const std::uint32_t tie_salt = vgetq_lane_u32(rng4, 0) ^ (std::uint32_t(m) * 2654435761u);
        std::uint32_t best_prio = 0xFFFFFFFFu;
        const float32x4_t vtol = vdupq_n_f32(tol);
        const uint32x4_t v1 = vdupq_n_u32(1u);
        for (int f = 0; f < d4; f += 4) {
            const float32x4_t lo = vld1q_f32(lo_a + f);
            const float32x4_t hi = vld1q_f32(hi_a + f);
            const float32x4_t thr = draw_thr4_neon(rng4, lo, hi);
            vst1q_f32(thr_a + f, thr);
            const uint32x4_t mlm = has_nan ? vceqq_u32(vandq_u32(rng4, v1), v1) : vdupq_n_u32(0u);
            vst1q_u32(ml_a + f, mlm);
            uint32x4_t vld = vcgtq_f32(hi, vaddq_f32(lo, vtol));
            if (has_nan) {
                const uint32x4_t nm = vreinterpretq_u32_s32(vld1q_s32(nm_a + f));
                const uint32x4_t not_all_nan = vcltq_u32(nm, vdupq_n_u32(std::uint32_t(m)));
                const uint32x4_t has_some_nan = vcgtq_u32(nm, vdupq_n_u32(0u));
                vld = vandq_u32(not_all_nan, vorrq_u32(vld, has_some_nan));
            }
            vst1q_u32(valid_a + f, vld);
        }
        for (int f = d; f < d4; ++f) valid_a[f] = 0u;
        for (int f = 0; f < d; ++f) if (ds_.constant[std::size_t(f)]) valid_a[f] = 0u;

        // Evaluate 4 centered float32 feature sums in exact float64: score = ||sl_c||^2 / (wl * (wt - wl)).
        const auto eval_group4_f32 = [&](int f0, uint32x4_t nl4, const float32x4_t* s4, float32x4_t w4) noexcept {
            alignas(16) std::uint32_t nls[4];
            alignas(16) float wls_f[4];
            vst1q_u32(nls, nl4);
            if (!unit) vst1q_f32(wls_f, w4);
            alignas(16) float sls[kRegisterOutputs][4];
            for (int o = 0; o < outs; ++o) vst1q_f32(sls[o], s4[o]);
            for (int k = 0; k < 4; ++k) {
                const int f = f0 + k;
                if (f >= d || !valid_a[f]) continue;
                const int nl = int(nls[k]);
                if (nl < min_leaf || m - nl < min_leaf) continue;
                const double wl = unit ? double(nl) : double(wls_f[k]);
                const double wr = wt_eff - wl;
                if (wl < mwl_eff || wr < mwl_eff) continue;
                double pl = 0.;
                for (int o = 0; o < outs; ++o) {
                    const double s_l = double(sls[o][k]);
                    pl = std::fma(s_l, s_l, pl);
                }
                const double sc = pl / (wl * wr);
                if (sc >= best.proxy) {
                    const std::uint32_t prio = (std::uint32_t(f) * 2654435761u) ^ tie_salt;
                    if (sc > best.proxy || prio < best_prio) {
                        best_prio = prio;
                        const int nm = nm_a[f];
                        const bool ml = nm != 0 && ml_a[f] != 0u;
                        best = {sc, f, double(thr_a[f]), nm ? ml : nl > m - nl, nl, nm};
                    }
                }
            }
        };

        // Pass 2: High-throughput streaming vertical float32x4_t NEON scoring (up to 20 features/pass!).
        if (par_rows) {
            std::vector<std::uint32_t> nl_c(std::size_t(n_chunks) * std::size_t(d4), 0u);
            std::vector<float> s_c(std::size_t(n_chunks) * std::size_t(outs) * std::size_t(d4), 0.f);
            std::vector<float> w_c(unit ? 1u : (std::size_t(n_chunks) * std::size_t(d4)), 0.f);
            parallel_for(std::size_t(n_chunks), tree_workers_, double(m) * double(d) * 3., [&](std::size_t ci) {
                const int r0 = int(ci) * m / n_chunks;
                const int r1 = (int(ci) + 1) * m / n_chunks;
                std::uint32_t* nlc = nl_c.data() + ci * std::size_t(d4);
                float* sc = s_c.data() + ci * std::size_t(outs) * std::size_t(d4);
                float* wc = unit ? nullptr : (w_c.data() + ci * std::size_t(d4));
                int fd = 0;
                if (outs == 1 && unit) {
                    for (; d == 20 && fd + 20 <= d; fd += 20) {
                        const float32x4_t F0 = vld1q_f32(thr_a + fd), F1 = vld1q_f32(thr_a + fd + 4);
                        const float32x4_t F2 = vld1q_f32(thr_a + fd + 8), F3 = vld1q_f32(thr_a + fd + 12);
                        const float32x4_t F4 = vld1q_f32(thr_a + fd + 16);
                        const uint32x4_t m0 = vld1q_u32(ml_a + fd), m1 = vld1q_u32(ml_a + fd + 4);
                        const uint32x4_t m2 = vld1q_u32(ml_a + fd + 8), m3 = vld1q_u32(ml_a + fd + 12);
                        const uint32x4_t m4 = vld1q_u32(ml_a + fd + 16);
                        uint32x4_t nl0 = vdupq_n_u32(0), nl1 = nl0, nl2 = nl0, nl3 = nl0, nl4 = nl0;
                        float32x4_t s0 = vdupq_n_f32(0.f), s1 = s0, s2 = s0, s3 = s0, s4 = s0;
                        if (!has_nan) {
                            for (int i = r0; i < r1; ++i) {
                                const Sample si = s[i];
                                const float* __restrict rp = rx + std::size_t(si.row) * sd + fd;
                                const float dyi = direct_y1 ? float(si.w - mu0) : dy_f[i];
                                const uint32x4_t vdy = vreinterpretq_u32_f32(vdupq_n_f32(dyi));
                                const uint32x4_t c0 = vcleq_f32(vld1q_f32(rp), F0);
                                const uint32x4_t c1 = vcleq_f32(vld1q_f32(rp + 4), F1);
                                const uint32x4_t c2 = vcleq_f32(vld1q_f32(rp + 8), F2);
                                const uint32x4_t c3 = vcleq_f32(vld1q_f32(rp + 12), F3);
                                const uint32x4_t c4 = vcleq_f32(vld1q_f32(rp + 16), F4);
                                nl0 = vsubq_u32(nl0, c0); nl1 = vsubq_u32(nl1, c1); nl2 = vsubq_u32(nl2, c2);
                                nl3 = vsubq_u32(nl3, c3); nl4 = vsubq_u32(nl4, c4);
                                s0 = vaddq_f32(s0, vreinterpretq_f32_u32(vandq_u32(vdy, c0)));
                                s1 = vaddq_f32(s1, vreinterpretq_f32_u32(vandq_u32(vdy, c1)));
                                s2 = vaddq_f32(s2, vreinterpretq_f32_u32(vandq_u32(vdy, c2)));
                                s3 = vaddq_f32(s3, vreinterpretq_f32_u32(vandq_u32(vdy, c3)));
                                s4 = vaddq_f32(s4, vreinterpretq_f32_u32(vandq_u32(vdy, c4)));
                            }
                        } else {
                            for (int i = r0; i < r1; ++i) {
                                const Sample si = s[i];
                                const float* __restrict rp = rx + std::size_t(si.row) * sd + fd;
                                const float dyi = direct_y1 ? float(si.w - mu0) : dy_f[i];
                                const uint32x4_t vdy = vreinterpretq_u32_f32(vdupq_n_f32(dyi));
                                const float32x4_t v0 = vld1q_f32(rp), v1 = vld1q_f32(rp + 4);
                                const float32x4_t v2 = vld1q_f32(rp + 8), v3 = vld1q_f32(rp + 12), v4 = vld1q_f32(rp + 16);
                                const uint32x4_t c0 = vorrq_u32(vcleq_f32(v0, F0), vandq_u32(m0, vmvnq_u32(vceqq_f32(v0, v0))));
                                const uint32x4_t c1 = vorrq_u32(vcleq_f32(v1, F1), vandq_u32(m1, vmvnq_u32(vceqq_f32(v1, v1))));
                                const uint32x4_t c2 = vorrq_u32(vcleq_f32(v2, F2), vandq_u32(m2, vmvnq_u32(vceqq_f32(v2, v2))));
                                const uint32x4_t c3 = vorrq_u32(vcleq_f32(v3, F3), vandq_u32(m3, vmvnq_u32(vceqq_f32(v3, v3))));
                                const uint32x4_t c4 = vorrq_u32(vcleq_f32(v4, F4), vandq_u32(m4, vmvnq_u32(vceqq_f32(v4, v4))));
                                nl0 = vsubq_u32(nl0, c0); nl1 = vsubq_u32(nl1, c1); nl2 = vsubq_u32(nl2, c2);
                                nl3 = vsubq_u32(nl3, c3); nl4 = vsubq_u32(nl4, c4);
                                s0 = vaddq_f32(s0, vreinterpretq_f32_u32(vandq_u32(vdy, c0)));
                                s1 = vaddq_f32(s1, vreinterpretq_f32_u32(vandq_u32(vdy, c1)));
                                s2 = vaddq_f32(s2, vreinterpretq_f32_u32(vandq_u32(vdy, c2)));
                                s3 = vaddq_f32(s3, vreinterpretq_f32_u32(vandq_u32(vdy, c3)));
                                s4 = vaddq_f32(s4, vreinterpretq_f32_u32(vandq_u32(vdy, c4)));
                            }
                        }
                        vst1q_u32(nlc + fd, nl0); vst1q_u32(nlc + fd + 4, nl1); vst1q_u32(nlc + fd + 8, nl2);
                        vst1q_u32(nlc + fd + 12, nl3); vst1q_u32(nlc + fd + 16, nl4);
                        vst1q_f32(sc + fd, s0); vst1q_f32(sc + fd + 4, s1); vst1q_f32(sc + fd + 8, s2);
                        vst1q_f32(sc + fd + 12, s3); vst1q_f32(sc + fd + 16, s4);
                    }
                    for (; fd + 16 <= d; fd += 16) {
                        const float32x4_t F0 = vld1q_f32(thr_a + fd), F1 = vld1q_f32(thr_a + fd + 4);
                        const float32x4_t F2 = vld1q_f32(thr_a + fd + 8), F3 = vld1q_f32(thr_a + fd + 12);
                        const uint32x4_t m0 = vld1q_u32(ml_a + fd), m1 = vld1q_u32(ml_a + fd + 4);
                        const uint32x4_t m2 = vld1q_u32(ml_a + fd + 8), m3 = vld1q_u32(ml_a + fd + 12);
                        uint32x4_t nl0 = vdupq_n_u32(0), nl1 = nl0, nl2 = nl0, nl3 = nl0;
                        float32x4_t s0 = vdupq_n_f32(0.f), s1 = s0, s2 = s0, s3 = s0;
                        if (!has_nan) {
                            for (int i = r0; i < r1; ++i) {
                                const Sample si = s[i];
                                const float* __restrict rp = rx + std::size_t(si.row) * sd + fd;
                                const float dyi = direct_y1 ? float(si.w - mu0) : dy_f[i];
                                const uint32x4_t vdy = vreinterpretq_u32_f32(vdupq_n_f32(dyi));
                                const uint32x4_t c0 = vcleq_f32(vld1q_f32(rp), F0);
                                const uint32x4_t c1 = vcleq_f32(vld1q_f32(rp + 4), F1);
                                const uint32x4_t c2 = vcleq_f32(vld1q_f32(rp + 8), F2);
                                const uint32x4_t c3 = vcleq_f32(vld1q_f32(rp + 12), F3);
                                nl0 = vsubq_u32(nl0, c0); nl1 = vsubq_u32(nl1, c1);
                                nl2 = vsubq_u32(nl2, c2); nl3 = vsubq_u32(nl3, c3);
                                s0 = vaddq_f32(s0, vreinterpretq_f32_u32(vandq_u32(vdy, c0)));
                                s1 = vaddq_f32(s1, vreinterpretq_f32_u32(vandq_u32(vdy, c1)));
                                s2 = vaddq_f32(s2, vreinterpretq_f32_u32(vandq_u32(vdy, c2)));
                                s3 = vaddq_f32(s3, vreinterpretq_f32_u32(vandq_u32(vdy, c3)));
                            }
                        } else {
                            for (int i = r0; i < r1; ++i) {
                                const Sample si = s[i];
                                const float* __restrict rp = rx + std::size_t(si.row) * sd + fd;
                                const float dyi = direct_y1 ? float(si.w - mu0) : dy_f[i];
                                const uint32x4_t vdy = vreinterpretq_u32_f32(vdupq_n_f32(dyi));
                                const float32x4_t v0 = vld1q_f32(rp), v1 = vld1q_f32(rp + 4);
                                const float32x4_t v2 = vld1q_f32(rp + 8), v3 = vld1q_f32(rp + 12);
                                const uint32x4_t c0 = vorrq_u32(vcleq_f32(v0, F0), vandq_u32(m0, vmvnq_u32(vceqq_f32(v0, v0))));
                                const uint32x4_t c1 = vorrq_u32(vcleq_f32(v1, F1), vandq_u32(m1, vmvnq_u32(vceqq_f32(v1, v1))));
                                const uint32x4_t c2 = vorrq_u32(vcleq_f32(v2, F2), vandq_u32(m2, vmvnq_u32(vceqq_f32(v2, v2))));
                                const uint32x4_t c3 = vorrq_u32(vcleq_f32(v3, F3), vandq_u32(m3, vmvnq_u32(vceqq_f32(v3, v3))));
                                nl0 = vsubq_u32(nl0, c0); nl1 = vsubq_u32(nl1, c1);
                                nl2 = vsubq_u32(nl2, c2); nl3 = vsubq_u32(nl3, c3);
                                s0 = vaddq_f32(s0, vreinterpretq_f32_u32(vandq_u32(vdy, c0)));
                                s1 = vaddq_f32(s1, vreinterpretq_f32_u32(vandq_u32(vdy, c1)));
                                s2 = vaddq_f32(s2, vreinterpretq_f32_u32(vandq_u32(vdy, c2)));
                                s3 = vaddq_f32(s3, vreinterpretq_f32_u32(vandq_u32(vdy, c3)));
                            }
                        }
                        vst1q_u32(nlc + fd, nl0); vst1q_u32(nlc + fd + 4, nl1);
                        vst1q_u32(nlc + fd + 8, nl2); vst1q_u32(nlc + fd + 12, nl3);
                        vst1q_f32(sc + fd, s0); vst1q_f32(sc + fd + 4, s1);
                        vst1q_f32(sc + fd + 8, s2); vst1q_f32(sc + fd + 12, s3);
                    }
                } else if (outs == 3 && unit && !has_nan) {
                    const float32x4_t zf = vdupq_n_f32(0.f);
                    for (; d == 20 && fd + 20 <= d; fd += 20) {
                        const float32x4_t F0 = vld1q_f32(thr_a + fd), F1 = vld1q_f32(thr_a + fd + 4);
                        const float32x4_t F2 = vld1q_f32(thr_a + fd + 8), F3 = vld1q_f32(thr_a + fd + 12);
                        const float32x4_t F4 = vld1q_f32(thr_a + fd + 16);
                        uint32x4_t nl0 = vdupq_n_u32(0), nl1 = nl0, nl2 = nl0, nl3 = nl0, nl4 = nl0;
                        float32x4_t s0[3] = {zf, zf, zf}, s1[3] = {zf, zf, zf}, s2[3] = {zf, zf, zf};
                        float32x4_t s3[3] = {zf, zf, zf}, s4[3] = {zf, zf, zf};
                        for (int i = r0; i < r1; ++i) {
                            const float* __restrict rp = rx + std::size_t(s[i].row) * sd + fd;
                            const float* __restrict dp = dy_f + std::size_t(i) * 3u;
                            const uint32x4_t d0 = vreinterpretq_u32_f32(vdupq_n_f32(dp[0]));
                            const uint32x4_t d1 = vreinterpretq_u32_f32(vdupq_n_f32(dp[1]));
                            const uint32x4_t d2 = vreinterpretq_u32_f32(vdupq_n_f32(dp[2]));
                            { const uint32x4_t c = vcleq_f32(vld1q_f32(rp), F0); nl0 = vsubq_u32(nl0, c);
                              s0[0] = vaddq_f32(s0[0], vreinterpretq_f32_u32(vandq_u32(d0, c)));
                              s0[1] = vaddq_f32(s0[1], vreinterpretq_f32_u32(vandq_u32(d1, c)));
                              s0[2] = vaddq_f32(s0[2], vreinterpretq_f32_u32(vandq_u32(d2, c))); }
                            { const uint32x4_t c = vcleq_f32(vld1q_f32(rp + 4), F1); nl1 = vsubq_u32(nl1, c);
                              s1[0] = vaddq_f32(s1[0], vreinterpretq_f32_u32(vandq_u32(d0, c)));
                              s1[1] = vaddq_f32(s1[1], vreinterpretq_f32_u32(vandq_u32(d1, c)));
                              s1[2] = vaddq_f32(s1[2], vreinterpretq_f32_u32(vandq_u32(d2, c))); }
                            { const uint32x4_t c = vcleq_f32(vld1q_f32(rp + 8), F2); nl2 = vsubq_u32(nl2, c);
                              s2[0] = vaddq_f32(s2[0], vreinterpretq_f32_u32(vandq_u32(d0, c)));
                              s2[1] = vaddq_f32(s2[1], vreinterpretq_f32_u32(vandq_u32(d1, c)));
                              s2[2] = vaddq_f32(s2[2], vreinterpretq_f32_u32(vandq_u32(d2, c))); }
                            { const uint32x4_t c = vcleq_f32(vld1q_f32(rp + 12), F3); nl3 = vsubq_u32(nl3, c);
                              s3[0] = vaddq_f32(s3[0], vreinterpretq_f32_u32(vandq_u32(d0, c)));
                              s3[1] = vaddq_f32(s3[1], vreinterpretq_f32_u32(vandq_u32(d1, c)));
                              s3[2] = vaddq_f32(s3[2], vreinterpretq_f32_u32(vandq_u32(d2, c))); }
                            { const uint32x4_t c = vcleq_f32(vld1q_f32(rp + 16), F4); nl4 = vsubq_u32(nl4, c);
                              s4[0] = vaddq_f32(s4[0], vreinterpretq_f32_u32(vandq_u32(d0, c)));
                              s4[1] = vaddq_f32(s4[1], vreinterpretq_f32_u32(vandq_u32(d1, c)));
                              s4[2] = vaddq_f32(s4[2], vreinterpretq_f32_u32(vandq_u32(d2, c))); }
                        }
                        vst1q_u32(nlc + fd, nl0); vst1q_u32(nlc + fd + 4, nl1); vst1q_u32(nlc + fd + 8, nl2);
                        vst1q_u32(nlc + fd + 12, nl3); vst1q_u32(nlc + fd + 16, nl4);
                        for (int o = 0; o < 3; ++o) {
                            float* dst = sc + std::size_t(o) * std::size_t(d4) + fd;
                            vst1q_f32(dst, s0[o]); vst1q_f32(dst + 4, s1[o]); vst1q_f32(dst + 8, s2[o]);
                            vst1q_f32(dst + 12, s3[o]); vst1q_f32(dst + 16, s4[o]);
                        }
                    }
                    for (; fd + 16 <= d; fd += 16) {
                        const float32x4_t F0 = vld1q_f32(thr_a + fd), F1 = vld1q_f32(thr_a + fd + 4);
                        const float32x4_t F2 = vld1q_f32(thr_a + fd + 8), F3 = vld1q_f32(thr_a + fd + 12);
                        uint32x4_t nl0 = vdupq_n_u32(0), nl1 = nl0, nl2 = nl0, nl3 = nl0;
                        float32x4_t s0[3] = {zf, zf, zf}, s1[3] = {zf, zf, zf}, s2[3] = {zf, zf, zf}, s3[3] = {zf, zf, zf};
                        for (int i = r0; i < r1; ++i) {
                            const float* __restrict rp = rx + std::size_t(s[i].row) * sd + fd;
                            const float* __restrict dp = dy_f + std::size_t(i) * 3u;
                            const uint32x4_t d0 = vreinterpretq_u32_f32(vdupq_n_f32(dp[0]));
                            const uint32x4_t d1 = vreinterpretq_u32_f32(vdupq_n_f32(dp[1]));
                            const uint32x4_t d2 = vreinterpretq_u32_f32(vdupq_n_f32(dp[2]));
                            { const uint32x4_t c = vcleq_f32(vld1q_f32(rp), F0); nl0 = vsubq_u32(nl0, c);
                              s0[0] = vaddq_f32(s0[0], vreinterpretq_f32_u32(vandq_u32(d0, c)));
                              s0[1] = vaddq_f32(s0[1], vreinterpretq_f32_u32(vandq_u32(d1, c)));
                              s0[2] = vaddq_f32(s0[2], vreinterpretq_f32_u32(vandq_u32(d2, c))); }
                            { const uint32x4_t c = vcleq_f32(vld1q_f32(rp + 4), F1); nl1 = vsubq_u32(nl1, c);
                              s1[0] = vaddq_f32(s1[0], vreinterpretq_f32_u32(vandq_u32(d0, c)));
                              s1[1] = vaddq_f32(s1[1], vreinterpretq_f32_u32(vandq_u32(d1, c)));
                              s1[2] = vaddq_f32(s1[2], vreinterpretq_f32_u32(vandq_u32(d2, c))); }
                            { const uint32x4_t c = vcleq_f32(vld1q_f32(rp + 8), F2); nl2 = vsubq_u32(nl2, c);
                              s2[0] = vaddq_f32(s2[0], vreinterpretq_f32_u32(vandq_u32(d0, c)));
                              s2[1] = vaddq_f32(s2[1], vreinterpretq_f32_u32(vandq_u32(d1, c)));
                              s2[2] = vaddq_f32(s2[2], vreinterpretq_f32_u32(vandq_u32(d2, c))); }
                            { const uint32x4_t c = vcleq_f32(vld1q_f32(rp + 12), F3); nl3 = vsubq_u32(nl3, c);
                              s3[0] = vaddq_f32(s3[0], vreinterpretq_f32_u32(vandq_u32(d0, c)));
                              s3[1] = vaddq_f32(s3[1], vreinterpretq_f32_u32(vandq_u32(d1, c)));
                              s3[2] = vaddq_f32(s3[2], vreinterpretq_f32_u32(vandq_u32(d2, c))); }
                        }
                        vst1q_u32(nlc + fd, nl0); vst1q_u32(nlc + fd + 4, nl1);
                        vst1q_u32(nlc + fd + 8, nl2); vst1q_u32(nlc + fd + 12, nl3);
                        for (int o = 0; o < 3; ++o) {
                            float* dst = sc + std::size_t(o) * std::size_t(d4) + fd;
                            vst1q_f32(dst, s0[o]); vst1q_f32(dst + 4, s1[o]);
                            vst1q_f32(dst + 8, s2[o]); vst1q_f32(dst + 12, s3[o]);
                        }
                    }
                }
                for (; fd + 4 <= d; fd += 4) {
                    if (!(valid_a[fd] | valid_a[fd + 1] | valid_a[fd + 2] | valid_a[fd + 3])) continue;
                    const float32x4_t F = vld1q_f32(thr_a + fd);
                    const uint32x4_t mlm = vld1q_u32(ml_a + fd);
                    uint32x4_t nl4 = vdupq_n_u32(0);
                    float32x4_t s4[kRegisterOutputs];
                    for (int o = 0; o < outs; ++o) s4[o] = vdupq_n_f32(0.f);
                    float32x4_t w4 = vdupq_n_f32(0.f);
                    for (int i = r0; i < r1; ++i) {
                        const Sample si = s[i];
                        const float32x4_t vi = vld1q_f32(rx + std::size_t(si.row) * sd + fd);
                        uint32x4_t c = vcleq_f32(vi, F);
                        if (has_nan) c = vorrq_u32(c, vandq_u32(mlm, vmvnq_u32(vceqq_f32(vi, vi))));
                        nl4 = vsubq_u32(nl4, c);
                        if (direct_y1) {
                            const uint32x4_t vdy = vreinterpretq_u32_f32(vdupq_n_f32(float(si.w - mu0)));
                            s4[0] = vaddq_f32(s4[0], vreinterpretq_f32_u32(vandq_u32(vdy, c)));
                        } else {
                            const float* __restrict dp = dy_f + std::size_t(i) * std::size_t(outs);
                            for (int o = 0; o < outs; ++o) {
                                const uint32x4_t vdy = vreinterpretq_u32_f32(vdupq_n_f32(dp[o]));
                                s4[o] = vaddq_f32(s4[o], vreinterpretq_f32_u32(vandq_u32(vdy, c)));
                            }
                            if (!unit) {
                                const uint32x4_t vw = vreinterpretq_u32_f32(vdupq_n_f32(w_f[i]));
                                w4 = vaddq_f32(w4, vreinterpretq_f32_u32(vandq_u32(vw, c)));
                            }
                        }
                    }
                    vst1q_u32(nlc + fd, nl4);
                    for (int o = 0; o < outs; ++o) vst1q_f32(sc + std::size_t(o) * std::size_t(d4) + fd, s4[o]);
                    if (!unit) vst1q_f32(wc + fd, w4);
                }
                for (int f = fd; f < d; ++f) {
                    if (!valid_a[f]) continue;
                    const float F = thr_a[f];
                    const bool ml = nm_a[f] != 0 && ml_a[f] != 0u;
                    std::uint32_t nl = 0;
                    float sl[kRegisterOutputs] = {}, wl = 0.f;
                    for (int i = r0; i < r1; ++i) {
                        const Sample si = s[i];
                        const float v = rx[std::size_t(si.row) * sd + f];
                        if ((v != v) ? !ml : !(v <= F)) continue;
                        if (direct_y1) {
                            sl[0] += float(si.w - mu0);
                        } else {
                            const float* __restrict dp = dy_f + std::size_t(i) * std::size_t(outs);
                            for (int o = 0; o < outs; ++o) sl[o] += dp[o];
                            if (!unit) wl += w_f[i];
                        }
                        ++nl;
                    }
                    nlc[f] = nl;
                    for (int o = 0; o < outs; ++o) sc[std::size_t(o) * std::size_t(d4) + std::size_t(f)] = sl[o];
                    if (!unit) wc[f] = wl;
                }
            });
            for (int f = 0; f < d; ++f) {
                if (!valid_a[f]) continue;
                int nl = 0;
                double wl = 0., sl[kRegisterOutputs] = {};
                for (int c = 0; c < n_chunks; ++c) {
                    nl += int(nl_c[std::size_t(c) * std::size_t(d4) + std::size_t(f)]);
                    if (!unit) wl += double(w_c[std::size_t(c) * std::size_t(d4) + std::size_t(f)]);
                    for (int o = 0; o < outs; ++o)
                        sl[o] += double(s_c[(std::size_t(c) * std::size_t(outs) + std::size_t(o)) * std::size_t(d4) + std::size_t(f)]);
                }
                if (unit) wl = double(nl);
                if (nl < min_leaf || m - nl < min_leaf) continue;
                const double wr = wt_eff - wl;
                if (wl < mwl_eff || wr < mwl_eff) continue;
                double pl = 0.;
                for (int o = 0; o < outs; ++o) pl = std::fma(sl[o], sl[o], pl);
                const double sc = pl / (wl * wr);
                if (sc >= best.proxy) {
                    const std::uint32_t prio = (std::uint32_t(f) * 2654435761u) ^ tie_salt;
                    if (sc > best.proxy || prio < best_prio) {
                        best_prio = prio;
                        const int nm = nm_a[f];
                        const bool ml = nm != 0 && ml_a[f] != 0u;
                        best = {sc, f, double(thr_a[f]), nm ? ml : nl > m - nl, nl, nm};
                    }
                }
            }
            return n_known;
        }
        int f_done = 0;
        if (outs == 1 && unit) {
            if (!has_nan) {
                // 20 features in 1 single pass when d == 20 (64B-aligned 16-feat passes for wider d).
                for (; d == 20 && f_done + 20 <= d; f_done += 20) {
                    const float32x4_t F0 = vld1q_f32(thr_a + f_done), F1 = vld1q_f32(thr_a + f_done + 4);
                    const float32x4_t F2 = vld1q_f32(thr_a + f_done + 8), F3 = vld1q_f32(thr_a + f_done + 12);
                    const float32x4_t F4 = vld1q_f32(thr_a + f_done + 16);
                    uint32x4_t nl0 = vdupq_n_u32(0), nl1 = nl0, nl2 = nl0, nl3 = nl0, nl4 = nl0;
                    float32x4_t s0 = vdupq_n_f32(0.f), s1 = s0, s2 = s0, s3 = s0, s4 = s0;
                    if (direct_y1) {
                        for (int i = 0; i < m; ++i) {
                            const Sample si = s[i];
                            const float* __restrict rp = rx + std::size_t(si.row) * sd + f_done;
                            const uint32x4_t vdy = vreinterpretq_u32_f32(vdupq_n_f32(float(si.w - mu0)));
                            const uint32x4_t c0 = vcleq_f32(vld1q_f32(rp), F0);
                            const uint32x4_t c1 = vcleq_f32(vld1q_f32(rp + 4), F1);
                            const uint32x4_t c2 = vcleq_f32(vld1q_f32(rp + 8), F2);
                            const uint32x4_t c3 = vcleq_f32(vld1q_f32(rp + 12), F3);
                            const uint32x4_t c4 = vcleq_f32(vld1q_f32(rp + 16), F4);
                            nl0 = vsubq_u32(nl0, c0); nl1 = vsubq_u32(nl1, c1); nl2 = vsubq_u32(nl2, c2);
                            nl3 = vsubq_u32(nl3, c3); nl4 = vsubq_u32(nl4, c4);
                            s0 = vaddq_f32(s0, vreinterpretq_f32_u32(vandq_u32(vdy, c0)));
                            s1 = vaddq_f32(s1, vreinterpretq_f32_u32(vandq_u32(vdy, c1)));
                            s2 = vaddq_f32(s2, vreinterpretq_f32_u32(vandq_u32(vdy, c2)));
                            s3 = vaddq_f32(s3, vreinterpretq_f32_u32(vandq_u32(vdy, c3)));
                            s4 = vaddq_f32(s4, vreinterpretq_f32_u32(vandq_u32(vdy, c4)));
                        }
                    } else {
                        for (int i = 0; i < m; ++i) {
                            const float* __restrict rp = rx + std::size_t(s[i].row) * sd + f_done;
                            const uint32x4_t vdy = vreinterpretq_u32_f32(vdupq_n_f32(dy_f[i]));
                            const uint32x4_t c0 = vcleq_f32(vld1q_f32(rp), F0);
                            const uint32x4_t c1 = vcleq_f32(vld1q_f32(rp + 4), F1);
                            const uint32x4_t c2 = vcleq_f32(vld1q_f32(rp + 8), F2);
                            const uint32x4_t c3 = vcleq_f32(vld1q_f32(rp + 12), F3);
                            const uint32x4_t c4 = vcleq_f32(vld1q_f32(rp + 16), F4);
                            nl0 = vsubq_u32(nl0, c0); nl1 = vsubq_u32(nl1, c1); nl2 = vsubq_u32(nl2, c2);
                            nl3 = vsubq_u32(nl3, c3); nl4 = vsubq_u32(nl4, c4);
                            s0 = vaddq_f32(s0, vreinterpretq_f32_u32(vandq_u32(vdy, c0)));
                            s1 = vaddq_f32(s1, vreinterpretq_f32_u32(vandq_u32(vdy, c1)));
                            s2 = vaddq_f32(s2, vreinterpretq_f32_u32(vandq_u32(vdy, c2)));
                            s3 = vaddq_f32(s3, vreinterpretq_f32_u32(vandq_u32(vdy, c3)));
                            s4 = vaddq_f32(s4, vreinterpretq_f32_u32(vandq_u32(vdy, c4)));
                        }
                    }
                    const float32x4_t z = vdupq_n_f32(0.f);
                    eval_group4_f32(f_done, nl0, &s0, z);
                    eval_group4_f32(f_done + 4, nl1, &s1, z);
                    eval_group4_f32(f_done + 8, nl2, &s2, z);
                    eval_group4_f32(f_done + 12, nl3, &s3, z);
                    eval_group4_f32(f_done + 16, nl4, &s4, z);
                }
                for (; f_done + 16 <= d; f_done += 16) {
                    const float32x4_t F0 = vld1q_f32(thr_a + f_done), F1 = vld1q_f32(thr_a + f_done + 4);
                    const float32x4_t F2 = vld1q_f32(thr_a + f_done + 8), F3 = vld1q_f32(thr_a + f_done + 12);
                    uint32x4_t nl0 = vdupq_n_u32(0), nl1 = nl0, nl2 = nl0, nl3 = nl0;
                    float32x4_t s0 = vdupq_n_f32(0.f), s1 = s0, s2 = s0, s3 = s0;
                    if (direct_y1) {
                        for (int i = 0; i < m; ++i) {
                            const Sample si = s[i];
                            const float* __restrict rp = rx + std::size_t(si.row) * sd + f_done;
                            const uint32x4_t vdy = vreinterpretq_u32_f32(vdupq_n_f32(float(si.w - mu0)));
                            const uint32x4_t c0 = vcleq_f32(vld1q_f32(rp), F0);
                            const uint32x4_t c1 = vcleq_f32(vld1q_f32(rp + 4), F1);
                            const uint32x4_t c2 = vcleq_f32(vld1q_f32(rp + 8), F2);
                            const uint32x4_t c3 = vcleq_f32(vld1q_f32(rp + 12), F3);
                            nl0 = vsubq_u32(nl0, c0); nl1 = vsubq_u32(nl1, c1);
                            nl2 = vsubq_u32(nl2, c2); nl3 = vsubq_u32(nl3, c3);
                            s0 = vaddq_f32(s0, vreinterpretq_f32_u32(vandq_u32(vdy, c0)));
                            s1 = vaddq_f32(s1, vreinterpretq_f32_u32(vandq_u32(vdy, c1)));
                            s2 = vaddq_f32(s2, vreinterpretq_f32_u32(vandq_u32(vdy, c2)));
                            s3 = vaddq_f32(s3, vreinterpretq_f32_u32(vandq_u32(vdy, c3)));
                        }
                    } else {
                        for (int i = 0; i < m; ++i) {
                            const float* __restrict rp = rx + std::size_t(s[i].row) * sd + f_done;
                            const uint32x4_t vdy = vreinterpretq_u32_f32(vdupq_n_f32(dy_f[i]));
                            const uint32x4_t c0 = vcleq_f32(vld1q_f32(rp), F0);
                            const uint32x4_t c1 = vcleq_f32(vld1q_f32(rp + 4), F1);
                            const uint32x4_t c2 = vcleq_f32(vld1q_f32(rp + 8), F2);
                            const uint32x4_t c3 = vcleq_f32(vld1q_f32(rp + 12), F3);
                            nl0 = vsubq_u32(nl0, c0); nl1 = vsubq_u32(nl1, c1);
                            nl2 = vsubq_u32(nl2, c2); nl3 = vsubq_u32(nl3, c3);
                            s0 = vaddq_f32(s0, vreinterpretq_f32_u32(vandq_u32(vdy, c0)));
                            s1 = vaddq_f32(s1, vreinterpretq_f32_u32(vandq_u32(vdy, c1)));
                            s2 = vaddq_f32(s2, vreinterpretq_f32_u32(vandq_u32(vdy, c2)));
                            s3 = vaddq_f32(s3, vreinterpretq_f32_u32(vandq_u32(vdy, c3)));
                        }
                    }
                    const float32x4_t z = vdupq_n_f32(0.f);
                    eval_group4_f32(f_done, nl0, &s0, z);
                    eval_group4_f32(f_done + 4, nl1, &s1, z);
                    eval_group4_f32(f_done + 8, nl2, &s2, z);
                    eval_group4_f32(f_done + 12, nl3, &s3, z);
                }
            } else {
                // 20 features in 1 single pass when d == 20 with NaN support (20 NEON regs, zero spills!).
                for (; d == 20 && f_done + 20 <= d; f_done += 20) {
                    const float32x4_t F0 = vld1q_f32(thr_a + f_done), F1 = vld1q_f32(thr_a + f_done + 4);
                    const float32x4_t F2 = vld1q_f32(thr_a + f_done + 8), F3 = vld1q_f32(thr_a + f_done + 12);
                    const float32x4_t F4 = vld1q_f32(thr_a + f_done + 16);
                    const uint32x4_t m0 = vld1q_u32(ml_a + f_done), m1 = vld1q_u32(ml_a + f_done + 4);
                    const uint32x4_t m2 = vld1q_u32(ml_a + f_done + 8), m3 = vld1q_u32(ml_a + f_done + 12);
                    const uint32x4_t m4 = vld1q_u32(ml_a + f_done + 16);
                    uint32x4_t nl0 = vdupq_n_u32(0), nl1 = nl0, nl2 = nl0, nl3 = nl0, nl4 = nl0;
                    float32x4_t s0 = vdupq_n_f32(0.f), s1 = s0, s2 = s0, s3 = s0, s4 = s0;
                    for (int i = 0; i < m; ++i) {
                        const Sample si = s[i];
                        const float* __restrict rp = rx + std::size_t(si.row) * sd + f_done;
                        const float dyi = direct_y1 ? float(si.w - mu0) : dy_f[i];
                        const uint32x4_t vdy = vreinterpretq_u32_f32(vdupq_n_f32(dyi));
                        const float32x4_t v0 = vld1q_f32(rp), v1 = vld1q_f32(rp + 4);
                        const float32x4_t v2 = vld1q_f32(rp + 8), v3 = vld1q_f32(rp + 12), v4 = vld1q_f32(rp + 16);
                        const uint32x4_t c0 = vorrq_u32(vcleq_f32(v0, F0), vandq_u32(m0, vmvnq_u32(vceqq_f32(v0, v0))));
                        const uint32x4_t c1 = vorrq_u32(vcleq_f32(v1, F1), vandq_u32(m1, vmvnq_u32(vceqq_f32(v1, v1))));
                        const uint32x4_t c2 = vorrq_u32(vcleq_f32(v2, F2), vandq_u32(m2, vmvnq_u32(vceqq_f32(v2, v2))));
                        const uint32x4_t c3 = vorrq_u32(vcleq_f32(v3, F3), vandq_u32(m3, vmvnq_u32(vceqq_f32(v3, v3))));
                        const uint32x4_t c4 = vorrq_u32(vcleq_f32(v4, F4), vandq_u32(m4, vmvnq_u32(vceqq_f32(v4, v4))));
                        nl0 = vsubq_u32(nl0, c0); nl1 = vsubq_u32(nl1, c1); nl2 = vsubq_u32(nl2, c2);
                        nl3 = vsubq_u32(nl3, c3); nl4 = vsubq_u32(nl4, c4);
                        s0 = vaddq_f32(s0, vreinterpretq_f32_u32(vandq_u32(vdy, c0)));
                        s1 = vaddq_f32(s1, vreinterpretq_f32_u32(vandq_u32(vdy, c1)));
                        s2 = vaddq_f32(s2, vreinterpretq_f32_u32(vandq_u32(vdy, c2)));
                        s3 = vaddq_f32(s3, vreinterpretq_f32_u32(vandq_u32(vdy, c3)));
                        s4 = vaddq_f32(s4, vreinterpretq_f32_u32(vandq_u32(vdy, c4)));
                    }
                    const float32x4_t z = vdupq_n_f32(0.f);
                    eval_group4_f32(f_done, nl0, &s0, z);
                    eval_group4_f32(f_done + 4, nl1, &s1, z);
                    eval_group4_f32(f_done + 8, nl2, &s2, z);
                    eval_group4_f32(f_done + 12, nl3, &s3, z);
                    eval_group4_f32(f_done + 16, nl4, &s4, z);
                }
                for (; f_done + 16 <= d; f_done += 16) {
                    const float32x4_t F0 = vld1q_f32(thr_a + f_done), F1 = vld1q_f32(thr_a + f_done + 4);
                    const float32x4_t F2 = vld1q_f32(thr_a + f_done + 8), F3 = vld1q_f32(thr_a + f_done + 12);
                    const uint32x4_t m0 = vld1q_u32(ml_a + f_done), m1 = vld1q_u32(ml_a + f_done + 4);
                    const uint32x4_t m2 = vld1q_u32(ml_a + f_done + 8), m3 = vld1q_u32(ml_a + f_done + 12);
                    uint32x4_t nl0 = vdupq_n_u32(0), nl1 = nl0, nl2 = nl0, nl3 = nl0;
                    float32x4_t s0 = vdupq_n_f32(0.f), s1 = s0, s2 = s0, s3 = s0;
                    for (int i = 0; i < m; ++i) {
                        const Sample si = s[i];
                        const float* __restrict rp = rx + std::size_t(si.row) * sd + f_done;
                        const float dyi = direct_y1 ? float(si.w - mu0) : dy_f[i];
                        const uint32x4_t vdy = vreinterpretq_u32_f32(vdupq_n_f32(dyi));
                        const float32x4_t v0 = vld1q_f32(rp), v1 = vld1q_f32(rp + 4);
                        const float32x4_t v2 = vld1q_f32(rp + 8), v3 = vld1q_f32(rp + 12);
                        const uint32x4_t c0 = vorrq_u32(vcleq_f32(v0, F0), vandq_u32(m0, vmvnq_u32(vceqq_f32(v0, v0))));
                        const uint32x4_t c1 = vorrq_u32(vcleq_f32(v1, F1), vandq_u32(m1, vmvnq_u32(vceqq_f32(v1, v1))));
                        const uint32x4_t c2 = vorrq_u32(vcleq_f32(v2, F2), vandq_u32(m2, vmvnq_u32(vceqq_f32(v2, v2))));
                        const uint32x4_t c3 = vorrq_u32(vcleq_f32(v3, F3), vandq_u32(m3, vmvnq_u32(vceqq_f32(v3, v3))));
                        nl0 = vsubq_u32(nl0, c0); nl1 = vsubq_u32(nl1, c1);
                        nl2 = vsubq_u32(nl2, c2); nl3 = vsubq_u32(nl3, c3);
                        s0 = vaddq_f32(s0, vreinterpretq_f32_u32(vandq_u32(vdy, c0)));
                        s1 = vaddq_f32(s1, vreinterpretq_f32_u32(vandq_u32(vdy, c1)));
                        s2 = vaddq_f32(s2, vreinterpretq_f32_u32(vandq_u32(vdy, c2)));
                        s3 = vaddq_f32(s3, vreinterpretq_f32_u32(vandq_u32(vdy, c3)));
                    }
                    const float32x4_t z = vdupq_n_f32(0.f);
                    eval_group4_f32(f_done, nl0, &s0, z);
                    eval_group4_f32(f_done + 4, nl1, &s1, z);
                    eval_group4_f32(f_done + 8, nl2, &s2, z);
                    eval_group4_f32(f_done + 12, nl3, &s3, z);
                }
            }
        } else if (outs == 3 && unit && !has_nan) {
            // 20 features in 1 single pass when d == 20 for 3-output regression!
            for (; d == 20 && f_done + 20 <= d; f_done += 20) {
                const float32x4_t F0 = vld1q_f32(thr_a + f_done), F1 = vld1q_f32(thr_a + f_done + 4);
                const float32x4_t F2 = vld1q_f32(thr_a + f_done + 8), F3 = vld1q_f32(thr_a + f_done + 12);
                const float32x4_t F4 = vld1q_f32(thr_a + f_done + 16);
                uint32x4_t nl0 = vdupq_n_u32(0), nl1 = nl0, nl2 = nl0, nl3 = nl0, nl4 = nl0;
                const float32x4_t zf = vdupq_n_f32(0.f);
                float32x4_t s0[3] = {zf, zf, zf}, s1[3] = {zf, zf, zf}, s2[3] = {zf, zf, zf};
                float32x4_t s3[3] = {zf, zf, zf}, s4[3] = {zf, zf, zf};
                for (int i = 0; i < m; ++i) {
                    const float* __restrict rp = rx + std::size_t(s[i].row) * sd + f_done;
                    const float* __restrict dp = dy_f + std::size_t(i) * 3u;
                    const uint32x4_t d0 = vreinterpretq_u32_f32(vdupq_n_f32(dp[0]));
                    const uint32x4_t d1 = vreinterpretq_u32_f32(vdupq_n_f32(dp[1]));
                    const uint32x4_t d2 = vreinterpretq_u32_f32(vdupq_n_f32(dp[2]));
                    { const uint32x4_t c = vcleq_f32(vld1q_f32(rp), F0); nl0 = vsubq_u32(nl0, c);
                      s0[0] = vaddq_f32(s0[0], vreinterpretq_f32_u32(vandq_u32(d0, c)));
                      s0[1] = vaddq_f32(s0[1], vreinterpretq_f32_u32(vandq_u32(d1, c)));
                      s0[2] = vaddq_f32(s0[2], vreinterpretq_f32_u32(vandq_u32(d2, c))); }
                    { const uint32x4_t c = vcleq_f32(vld1q_f32(rp + 4), F1); nl1 = vsubq_u32(nl1, c);
                      s1[0] = vaddq_f32(s1[0], vreinterpretq_f32_u32(vandq_u32(d0, c)));
                      s1[1] = vaddq_f32(s1[1], vreinterpretq_f32_u32(vandq_u32(d1, c)));
                      s1[2] = vaddq_f32(s1[2], vreinterpretq_f32_u32(vandq_u32(d2, c))); }
                    { const uint32x4_t c = vcleq_f32(vld1q_f32(rp + 8), F2); nl2 = vsubq_u32(nl2, c);
                      s2[0] = vaddq_f32(s2[0], vreinterpretq_f32_u32(vandq_u32(d0, c)));
                      s2[1] = vaddq_f32(s2[1], vreinterpretq_f32_u32(vandq_u32(d1, c)));
                      s2[2] = vaddq_f32(s2[2], vreinterpretq_f32_u32(vandq_u32(d2, c))); }
                    { const uint32x4_t c = vcleq_f32(vld1q_f32(rp + 12), F3); nl3 = vsubq_u32(nl3, c);
                      s3[0] = vaddq_f32(s3[0], vreinterpretq_f32_u32(vandq_u32(d0, c)));
                      s3[1] = vaddq_f32(s3[1], vreinterpretq_f32_u32(vandq_u32(d1, c)));
                      s3[2] = vaddq_f32(s3[2], vreinterpretq_f32_u32(vandq_u32(d2, c))); }
                    { const uint32x4_t c = vcleq_f32(vld1q_f32(rp + 16), F4); nl4 = vsubq_u32(nl4, c);
                      s4[0] = vaddq_f32(s4[0], vreinterpretq_f32_u32(vandq_u32(d0, c)));
                      s4[1] = vaddq_f32(s4[1], vreinterpretq_f32_u32(vandq_u32(d1, c)));
                      s4[2] = vaddq_f32(s4[2], vreinterpretq_f32_u32(vandq_u32(d2, c))); }
                }
                eval_group4_f32(f_done, nl0, s0, zf);
                eval_group4_f32(f_done + 4, nl1, s1, zf);
                eval_group4_f32(f_done + 8, nl2, s2, zf);
                eval_group4_f32(f_done + 12, nl3, s3, zf);
                eval_group4_f32(f_done + 16, nl4, s4, zf);
            }
            for (; f_done + 16 <= d; f_done += 16) {
                const float32x4_t F0 = vld1q_f32(thr_a + f_done), F1 = vld1q_f32(thr_a + f_done + 4);
                const float32x4_t F2 = vld1q_f32(thr_a + f_done + 8), F3 = vld1q_f32(thr_a + f_done + 12);
                uint32x4_t nl0 = vdupq_n_u32(0), nl1 = nl0, nl2 = nl0, nl3 = nl0;
                const float32x4_t zf = vdupq_n_f32(0.f);
                float32x4_t s0[3] = {zf, zf, zf}, s1[3] = {zf, zf, zf}, s2[3] = {zf, zf, zf}, s3[3] = {zf, zf, zf};
                for (int i = 0; i < m; ++i) {
                    const float* __restrict rp = rx + std::size_t(s[i].row) * sd + f_done;
                    const float* __restrict dp = dy_f + std::size_t(i) * 3u;
                    const uint32x4_t d0 = vreinterpretq_u32_f32(vdupq_n_f32(dp[0]));
                    const uint32x4_t d1 = vreinterpretq_u32_f32(vdupq_n_f32(dp[1]));
                    const uint32x4_t d2 = vreinterpretq_u32_f32(vdupq_n_f32(dp[2]));
                    { const uint32x4_t c = vcleq_f32(vld1q_f32(rp), F0); nl0 = vsubq_u32(nl0, c);
                      s0[0] = vaddq_f32(s0[0], vreinterpretq_f32_u32(vandq_u32(d0, c)));
                      s0[1] = vaddq_f32(s0[1], vreinterpretq_f32_u32(vandq_u32(d1, c)));
                      s0[2] = vaddq_f32(s0[2], vreinterpretq_f32_u32(vandq_u32(d2, c))); }
                    { const uint32x4_t c = vcleq_f32(vld1q_f32(rp + 4), F1); nl1 = vsubq_u32(nl1, c);
                      s1[0] = vaddq_f32(s1[0], vreinterpretq_f32_u32(vandq_u32(d0, c)));
                      s1[1] = vaddq_f32(s1[1], vreinterpretq_f32_u32(vandq_u32(d1, c)));
                      s1[2] = vaddq_f32(s1[2], vreinterpretq_f32_u32(vandq_u32(d2, c))); }
                    { const uint32x4_t c = vcleq_f32(vld1q_f32(rp + 8), F2); nl2 = vsubq_u32(nl2, c);
                      s2[0] = vaddq_f32(s2[0], vreinterpretq_f32_u32(vandq_u32(d0, c)));
                      s2[1] = vaddq_f32(s2[1], vreinterpretq_f32_u32(vandq_u32(d1, c)));
                      s2[2] = vaddq_f32(s2[2], vreinterpretq_f32_u32(vandq_u32(d2, c))); }
                    { const uint32x4_t c = vcleq_f32(vld1q_f32(rp + 12), F3); nl3 = vsubq_u32(nl3, c);
                      s3[0] = vaddq_f32(s3[0], vreinterpretq_f32_u32(vandq_u32(d0, c)));
                      s3[1] = vaddq_f32(s3[1], vreinterpretq_f32_u32(vandq_u32(d1, c)));
                      s3[2] = vaddq_f32(s3[2], vreinterpretq_f32_u32(vandq_u32(d2, c))); }
                }
                eval_group4_f32(f_done, nl0, s0, zf);
                eval_group4_f32(f_done + 4, nl1, s1, zf);
                eval_group4_f32(f_done + 8, nl2, s2, zf);
                eval_group4_f32(f_done + 12, nl3, s3, zf);
            }
            for (; f_done + 8 <= d; f_done += 8) {
                const float32x4_t F0 = vld1q_f32(thr_a + f_done), F1 = vld1q_f32(thr_a + f_done + 4);
                uint32x4_t nl0 = vdupq_n_u32(0), nl1 = nl0;
                const float32x4_t zf = vdupq_n_f32(0.f);
                float32x4_t s0[3] = {zf, zf, zf}, s1[3] = {zf, zf, zf};
                for (int i = 0; i < m; ++i) {
                    const float* __restrict rp = rx + std::size_t(s[i].row) * sd + f_done;
                    const float* __restrict dp = dy_f + std::size_t(i) * 3u;
                    const uint32x4_t c0 = vcleq_f32(vld1q_f32(rp), F0);
                    const uint32x4_t c1 = vcleq_f32(vld1q_f32(rp + 4), F1);
                    nl0 = vsubq_u32(nl0, c0); nl1 = vsubq_u32(nl1, c1);
                    const uint32x4_t d0 = vreinterpretq_u32_f32(vdupq_n_f32(dp[0]));
                    const uint32x4_t d1 = vreinterpretq_u32_f32(vdupq_n_f32(dp[1]));
                    const uint32x4_t d2 = vreinterpretq_u32_f32(vdupq_n_f32(dp[2]));
                    s0[0] = vaddq_f32(s0[0], vreinterpretq_f32_u32(vandq_u32(d0, c0)));
                    s0[1] = vaddq_f32(s0[1], vreinterpretq_f32_u32(vandq_u32(d1, c0)));
                    s0[2] = vaddq_f32(s0[2], vreinterpretq_f32_u32(vandq_u32(d2, c0)));
                    s1[0] = vaddq_f32(s1[0], vreinterpretq_f32_u32(vandq_u32(d0, c1)));
                    s1[1] = vaddq_f32(s1[1], vreinterpretq_f32_u32(vandq_u32(d1, c1)));
                    s1[2] = vaddq_f32(s1[2], vreinterpretq_f32_u32(vandq_u32(d2, c1)));
                }
                eval_group4_f32(f_done, nl0, s0, zf);
                eval_group4_f32(f_done + 4, nl1, s1, zf);
            }
        } else if (outs == 2 && unit && !has_nan) {
            for (; f_done + 8 <= d; f_done += 8) {
                const float32x4_t F0 = vld1q_f32(thr_a + f_done), F1 = vld1q_f32(thr_a + f_done + 4);
                uint32x4_t nl0 = vdupq_n_u32(0), nl1 = nl0;
                float32x4_t s0[2] = {vdupq_n_f32(0.f), vdupq_n_f32(0.f)};
                float32x4_t s1[2] = {vdupq_n_f32(0.f), vdupq_n_f32(0.f)};
                for (int i = 0; i < m; ++i) {
                    const float* __restrict rp = rx + std::size_t(s[i].row) * sd + f_done;
                    const float* __restrict dp = dy_f + std::size_t(i) * 2u;
                    const uint32x4_t c0 = vcleq_f32(vld1q_f32(rp), F0);
                    const uint32x4_t c1 = vcleq_f32(vld1q_f32(rp + 4), F1);
                    nl0 = vsubq_u32(nl0, c0); nl1 = vsubq_u32(nl1, c1);
                    const uint32x4_t d0 = vreinterpretq_u32_f32(vdupq_n_f32(dp[0]));
                    const uint32x4_t d1 = vreinterpretq_u32_f32(vdupq_n_f32(dp[1]));
                    s0[0] = vaddq_f32(s0[0], vreinterpretq_f32_u32(vandq_u32(d0, c0)));
                    s0[1] = vaddq_f32(s0[1], vreinterpretq_f32_u32(vandq_u32(d1, c0)));
                    s1[0] = vaddq_f32(s1[0], vreinterpretq_f32_u32(vandq_u32(d0, c1)));
                    s1[1] = vaddq_f32(s1[1], vreinterpretq_f32_u32(vandq_u32(d1, c1)));
                }
                const float32x4_t z = vdupq_n_f32(0.f);
                eval_group4_f32(f_done, nl0, s0, z);
                eval_group4_f32(f_done + 4, nl1, s1, z);
            }
        }

        // General 4-feature-per-pass centered float32x4_t NEON for remaining features / non-unit / multi-output+NaN.
        for (; f_done + 4 <= d; f_done += 4) {
            if (!(valid_a[f_done] | valid_a[f_done + 1] | valid_a[f_done + 2] | valid_a[f_done + 3])) continue;
            const float32x4_t F = vld1q_f32(thr_a + f_done);
            const uint32x4_t mlm = vld1q_u32(ml_a + f_done);
            uint32x4_t nl4 = vdupq_n_u32(0);
            float32x4_t s4[kRegisterOutputs];
            for (int o = 0; o < outs; ++o) s4[o] = vdupq_n_f32(0.f);
            float32x4_t w4 = vdupq_n_f32(0.f);
            for (int i = 0; i < m; ++i) {
                const Sample si = s[i];
                const float32x4_t vi = vld1q_f32(rx + std::size_t(si.row) * sd + f_done);
                uint32x4_t c = vcleq_f32(vi, F);
                if (has_nan) c = vorrq_u32(c, vandq_u32(mlm, vmvnq_u32(vceqq_f32(vi, vi))));
                nl4 = vsubq_u32(nl4, c);
                if (direct_y1) {
                    const uint32x4_t vdy = vreinterpretq_u32_f32(vdupq_n_f32(float(si.w - mu0)));
                    s4[0] = vaddq_f32(s4[0], vreinterpretq_f32_u32(vandq_u32(vdy, c)));
                } else {
                    const float* __restrict dp = dy_f + std::size_t(i) * std::size_t(outs);
                    for (int o = 0; o < outs; ++o) {
                        const uint32x4_t vdy = vreinterpretq_u32_f32(vdupq_n_f32(dp[o]));
                        s4[o] = vaddq_f32(s4[o], vreinterpretq_f32_u32(vandq_u32(vdy, c)));
                    }
                    if (!unit) {
                        const uint32x4_t vw = vreinterpretq_u32_f32(vdupq_n_f32(w_f[i]));
                        w4 = vaddq_f32(w4, vreinterpretq_f32_u32(vandq_u32(vw, c)));
                    }
                }
            }
            eval_group4_f32(f_done, nl4, s4, w4);
        }
        // Scalar tail using the exact same centered score metric!
        for (int f = f_done; f < d; ++f) {
            if (!valid_a[f]) continue;
            const float F = thr_a[f];
            const int nm = nm_a[f];
            const bool ml = nm != 0 && ml_a[f] != 0u;
            int nl = 0;
            double wl = 0., sl[kRegisterOutputs] = {};
            for (int i = 0; i < m; ++i) {
                const Sample si = s[i];
                const float v = rx[std::size_t(si.row) * sd + f];
                if ((v != v) ? !ml : !(v <= F)) continue;
                if (direct_y1) {
                    sl[0] += double(float(si.w - mu0));
                    wl += 1.;
                } else {
                    const float* __restrict dp = dy_f + std::size_t(i) * std::size_t(outs);
                    for (int o = 0; o < outs; ++o) sl[o] += double(dp[o]);
                    wl += unit ? 1. : double(w_f[i]);
                }
                ++nl;
            }
            if (nl < min_leaf || m - nl < min_leaf) continue;
            const double wr = wt_eff - wl;
            if (wl < mwl_eff || wr < mwl_eff) continue;
            double pl = 0.;
            for (int o = 0; o < outs; ++o) pl = std::fma(sl[o], sl[o], pl);
            const double sc = pl / (wl * wr);
            if (sc >= best.proxy) {
                const std::uint32_t prio = (std::uint32_t(f) * 2654435761u) ^ tie_salt;
                if (sc > best.proxy || prio < best_prio) {
                    best_prio = prio;
                    best = {sc, f, double(F), nm ? ml : nl > m - nl, nl, nm};
                }
            }
        }
        return n_known;
    }

    // L1-resident mini-ET subtree builder for m <= 256 (d <= 64) / m <= 128 (d <= 128) / m <= 64 (d <= 256).
    // Packs rows once into L1D, scores 4-16 features simultaneously in centered float32x4_t NEON,
    // emits m==1 leaves inline, and handles m==2 in 1 random feature draw!
    void build_mini_et_subtree(const Workspace::Frame& root_fr, const Sample* __restrict root_src, int root_m,
                               double root_wt, double root_imp, std::size_t value_stride, GenTree& out) {
        constexpr int kM = 256;
        const int outs = ds_.outputs;
        const int d = ds_.d;
        const int d_pad = (d + 7) & ~7;
        const float tol = ds_.tolerance();
        const int min_leaf = p_.min_leaf;
        const int min_split = p_.min_split;
        const double mwl = p_.min_weight_leaf;
        const bool has_nan = ds_.any_nan;
        const bool unit = unit_w_;

        // Pack root_m rows once into L1-resident mini_et_x [root_m * d_pad] and target arrays.
        double l_w[kM], l_wy2[kM];
        double l_wy[kRegisterOutputs][kM];
        struct Et3 { double wy0, wy1, wy2, w; } l_et3[kM];
        float* __restrict lx = ws_.mini_et_x;
        const float* __restrict rx = ds_.rowx;
        const std::size_t sd = std::size_t(d);
        const std::size_t sp = std::size_t(d_pad);
        const double* __restrict y = ds_.target;
        if (packed_reg_) {
            for (int i = 0; i < root_m; ++i) {
                const std::int32_t r = root_src[i].row;
                float* __restrict dst_row = lx + std::size_t(i) * sp;
                std::memcpy(dst_row, rx + std::size_t(r) * sd, sd * sizeof(float));
                for (int f = d; f < d_pad; ++f) dst_row[f] = 0.f;
                const double wi = double(root_src[i].y);
                const double yi = root_src[i].w;
                l_w[i] = wi;
                const double p = wi * yi;
                l_wy[0][i] = p;
                l_wy2[i] = p * yi;
            }
        } else if (outs == 3) {
            for (int i = 0; i < root_m; ++i) {
                const std::int32_t r = root_src[i].row;
                float* __restrict dst_row = lx + std::size_t(i) * sp;
                std::memcpy(dst_row, rx + std::size_t(r) * sd, sd * sizeof(float));
                for (int f = d; f < d_pad; ++f) dst_row[f] = 0.f;
                const double wi = root_src[i].w;
                const double* __restrict yr = y + std::size_t(r) * 3u;
                const double p0 = wi * yr[0], p1 = wi * yr[1], p2 = wi * yr[2];
                l_w[i] = wi;
                l_et3[i] = {p0, p1, p2, wi};
                l_wy[0][i] = p0; l_wy[1][i] = p1; l_wy[2][i] = p2;
                l_wy2[i] = std::fma(p2, yr[2], std::fma(p1, yr[1], p0 * yr[0]));
            }
        } else {
            for (int i = 0; i < root_m; ++i) {
                const std::int32_t r = root_src[i].row;
                float* __restrict dst_row = lx + std::size_t(i) * sp;
                std::memcpy(dst_row, rx + std::size_t(r) * sd, sd * sizeof(float));
                for (int f = d; f < d_pad; ++f) dst_row[f] = 0.f;
                const double wi = root_src[i].w;
                l_w[i] = wi;
                const double* __restrict yr = y + std::size_t(r) * std::size_t(outs);
                double q = 0.;
                for (int o = 0; o < outs; ++o) {
                    const double p = wi * yr[o];
                    l_wy[o][i] = p;
                    q = std::fma(p, yr[o], q);
                }
                l_wy2[i] = q;
            }
        }

        std::uint8_t idx[kM], idx_tmp[kM];
        for (int i = 0; i < root_m; ++i) idx[i] = std::uint8_t(i);

        struct MiniFrame {
            int begin, size, depth, parent;
            bool left;
            double impurity, wt, sq;
            double t[kRegisterOutputs];
        };
        MiniFrame mstack[kM + 2];
        int mst_sp = 0;
        {
            MiniFrame rf{0, root_m, root_fr.depth, root_fr.parent, root_fr.left,
                         root_imp, root_wt, sq_total_, {}};
            for (int o = 0; o < outs; ++o) rf.t[o] = ws_.t[std::size_t(o)];
            mstack[mst_sp++] = rf;
        }

        uint32x4_t rng4 = init_rng4();
        const float32x4_t vtol = vdupq_n_f32(tol);
        const uint32x4_t v1 = vdupq_n_u32(1u);
        const float inf_f = std::numeric_limits<float>::infinity();

        auto emit_leaf = [&](int parent, bool is_left, int depth, int samples, double imp, double wt,
                             const double* t_arr) {
            const int nid = int(out.nodes.size());
            if (parent >= 0) (is_left ? out.nodes[std::size_t(parent)].left : out.nodes[std::size_t(parent)].right) = nid;
            out.depth = std::max(out.depth, depth);
            Node node;
            node.samples = samples;
            node.impurity = imp;
            out.nodes.push_back(node);
            out.missing_left.push_back(0u);
            const std::size_t base = out.counts.size();
            out.counts.resize(base + value_stride, 0.);
            out.counts.back() = wt;
            for (int o = 0; o < outs; ++o) out.counts[base + std::size_t(o)] = t_arr[o];
        };

        while (mst_sp > 0) {
            const MiniFrame fr = mstack[--mst_sp];
            const int m = fr.size;
            const double wt = fr.wt;
            const double impurity = fr.impurity;

            if (m == 1 || fr.depth >= p_.max_depth || m < min_split || m / 2 < min_leaf ||
                wt < 2. * mwl || impurity <= eps) {
                emit_leaf(fr.parent, fr.left, fr.depth, m, impurity, wt, fr.t);
                continue;
            }

            // Ultra-fast 1-draw m == 2 path (works for ANY weights; emits internal node + BOTH leaves!).
            if (m == 2) {
                const int a = idx[fr.begin], b = idx[fr.begin + 1];
                const double wa = l_w[a], wb = l_w[b];
                if (wa >= mwl && wb >= mwl) {
                    const float* __restrict xa = lx + std::size_t(a) * sp;
                    const float* __restrict xb = lx + std::size_t(b) * sp;
                    const int f_start = int(rand_int(0, d));
                    int win_f = -1;
                    float va = 0.f, vb = 0.f;
                    for (int step = 0; step < d; ++step) {
                        const int f = (f_start + step < d) ? (f_start + step) : (f_start + step - d);
                        if (ds_.constant[std::size_t(f)]) continue;
                        const float x0 = xa[f], x1 = xb[f];
                        if (x0 == x0 && x1 == x1) {
                            const float lo = x0 < x1 ? x0 : x1, hi = x0 < x1 ? x1 : x0;
                            if (hi > lo + tol) { win_f = f; va = x0; vb = x1; break; }
                        } else if (has_nan && (x0 == x0) != (x1 == x1)) {
                            win_f = f; va = x0; vb = x1; break;
                        }
                    }
                    if (win_f >= 0) {
                        double thr;
                        bool ml = false;
                        int left_id, right_id;
                        if (va == va && vb == vb) {
                            const float lo = va < vb ? va : vb, hi = va < vb ? vb : va;
                            thr = random_threshold(lo, hi);
                            left_id = (va <= vb) ? a : b;
                            right_id = (va <= vb) ? b : a;
                        } else {
                            const float vf = (va == va) ? va : vb;
                            thr = double(vf);
                            ml = false;
                            left_id = (va == va) ? a : b;
                            right_id = (va == va) ? b : a;
                        }
                        double cl[kRegisterOutputs], cr[kRegisterOutputs];
                        for (int o = 0; o < outs; ++o) { cl[o] = l_wy[o][left_id]; cr[o] = l_wy[o][right_id]; }
                        const double wl = l_w[left_id], wr = l_w[right_id];
                        double il = 0., ir = 0.;
                        crit_.mse_children(cl, fr.t, l_wy2[left_id], fr.sq, wl, wr, il, ir);
                        double gain = std::fma(-(wr / wt), ir, impurity);
                        gain = std::fma(-(wl / wt), il, gain);
                        gain *= wt / total_w_;
                        if (gain + eps >= p_.min_decrease) {
                            const int nid = int(out.nodes.size());
                            if (fr.parent >= 0)
                                (fr.left ? out.nodes[std::size_t(fr.parent)].left : out.nodes[std::size_t(fr.parent)].right) = nid;
                            out.depth = std::max(out.depth, fr.depth + 1);
                            Node node;
                            node.samples = 2;
                            node.impurity = impurity;
                            node.feature = win_f;
                            node.threshold = thr;
                            out.nodes.push_back(node);
                            out.missing_left.push_back(ml ? 1u : 0u);
                            const std::size_t base = out.counts.size();
                            out.counts.resize(base + value_stride, 0.);
                            out.counts.back() = wt;
                            for (int o = 0; o < outs; ++o) out.counts[base + std::size_t(o)] = fr.t[o];
                            emit_leaf(nid, true, fr.depth + 1, 1, il, wl, cl);
                            emit_leaf(nid, false, fr.depth + 1, 1, ir, wr, cr);
                            continue;
                        }
                    }
                    emit_leaf(fr.parent, fr.left, fr.depth, 2, impurity, wt, fr.t);
                    continue;
                }
                emit_leaf(fr.parent, fr.left, fr.depth, 2, impurity, wt, fr.t);
                continue;
            }

            // General 3 <= m <= 256 centered float32x4_t vertical NEON scan in L1!
            const float* rp[kM];
            float dy_f[kM * kRegisterOutputs];
            float w_f[kM];
            double mu[kRegisterOutputs];
            for (int o = 0; o < outs; ++o) mu[o] = fr.t[o] / wt;
            double max_abs = 0.;
            if (outs == 1 && unit) {
                const double m0 = mu[0];
                for (int i = 0; i < m; ++i) {
                    const int id = idx[fr.begin + i];
                    rp[i] = lx + std::size_t(id) * sp;
                    const double dv = l_wy[0][id] - m0;
                    const double a = std::abs(dv);
                    if (a > max_abs) max_abs = a;
                    dy_f[i] = float(dv);
                }
                if (__builtin_expect(max_abs > 1e12 || (max_abs > 0. && max_abs < 1e-12), 0)) {
                    const double inv = 1. / max_abs;
                    for (int i = 0; i < m; ++i) dy_f[i] = float((l_wy[0][idx[fr.begin + i]] - m0) * inv);
                }
            } else if (outs == 3 && unit) {
                const double m0 = mu[0], m1 = mu[1], m2 = mu[2];
                for (int i = 0; i < m; ++i) {
                    const int id = idx[fr.begin + i];
                    rp[i] = lx + std::size_t(id) * sp;
                    const Et3 e = l_et3[id];
                    const double d0 = e.wy0 - m0, d1 = e.wy1 - m1, d2 = e.wy2 - m2;
                    max_abs = std::max(max_abs, std::max(std::abs(d0), std::max(std::abs(d1), std::abs(d2))));
                    float* dst = dy_f + std::size_t(i) * 3u;
                    dst[0] = float(d0); dst[1] = float(d1); dst[2] = float(d2);
                }
                if (__builtin_expect(max_abs > 1e12 || (max_abs > 0. && max_abs < 1e-12), 0)) {
                    const double inv = 1. / max_abs;
                    for (int i = 0; i < m; ++i) {
                        const Et3 e = l_et3[idx[fr.begin + i]];
                        float* dst = dy_f + std::size_t(i) * 3u;
                        dst[0] = float((e.wy0 - m0) * inv); dst[1] = float((e.wy1 - m1) * inv); dst[2] = float((e.wy2 - m2) * inv);
                    }
                }
            } else {
                for (int i = 0; i < m; ++i) {
                    const int id = idx[fr.begin + i];
                    rp[i] = lx + std::size_t(id) * sp;
                    const double wi = l_w[id];
                    if (!unit) w_f[i] = float(wi);
                    for (int o = 0; o < outs; ++o) {
                        const double dv = l_wy[o][id] - wi * mu[o];
                        const double a = std::abs(dv);
                        if (a > max_abs) max_abs = a;
                        dy_f[std::size_t(i) * std::size_t(outs) + std::size_t(o)] = float(dv);
                    }
                }
                if (__builtin_expect(max_abs > 1e12 || (max_abs > 0. && max_abs < 1e-12), 0)) {
                    const double inv = 1. / max_abs;
                    for (int i = 0; i < m; ++i) {
                        const int id = idx[fr.begin + i];
                        const double wi = l_w[id];
                        for (int o = 0; o < outs; ++o)
                            dy_f[std::size_t(i) * std::size_t(outs) + std::size_t(o)] = float((l_wy[o][id] - wi * mu[o]) * inv);
                    }
                }
            }
            double wt_scale = 1.;
            if (!unit && __builtin_expect(wt > 1e15 || (wt > 0. && wt < 1e-15), 0)) {
                wt_scale = 1. / wt;
                for (int i = 0; i < m; ++i) w_f[i] = float(l_w[idx[fr.begin + i]] * wt_scale);
            }
            const double wt_eff = wt * wt_scale;
            const double mwl_eff = mwl * wt_scale;

            Best best;
            const std::uint32_t tie_salt =
                vgetq_lane_u32(rng4, 0) ^ (std::uint32_t(fr.begin) * 2654435761u) ^ std::uint32_t(m);
            std::uint32_t best_prio = 0xFFFFFFFFu;
            const int eff_min_l = unit && mwl_eff > 0. ? std::max(min_leaf, int(std::ceil(mwl_eff - 1e-12))) : min_leaf;
            const uint32x4_t vmin_l = vdupq_n_u32(std::uint32_t(eff_min_l));
            const uint32x4_t vmax_l = vdupq_n_u32(std::uint32_t(m - eff_min_l));
            const float32x4_t vwt_f = vdupq_n_f32(float(wt_eff));
            const float32x4_t vneg2 = vdupq_n_f32(-2.f);

            // Track one candidate per lane and break ties by the same per-feature
            // priority as the scalar search. Reduce across lanes just once per node.
            float32x4_t scores = vdupq_n_f32(-1.f), thresholds = vdupq_n_f32(0.f);
            uint32x4_t winners = vdupq_n_u32(0u), priorities = vdupq_n_u32(UINT32_MAX);
            uint32x4_t missing = vdupq_n_u32(0u);
            const uint32x4_t offsets = {0u, 1u, 2u, 3u};
            auto finish4_unit = [&](int f0, uint32x4_t ok4, uint32x4_t nl4, uint32x4_t nm4, uint32x4_t mlm,
                                    float32x4_t vF, const float32x4_t* s4) noexcept {
                const uint32x4_t ok = vandq_u32(ok4, vandq_u32(vcgeq_u32(nl4, vmin_l), vcleq_u32(nl4, vmax_l)));
                float32x4_t pl4 = vmulq_f32(s4[0], s4[0]);
                if (outs == 3) {
                    pl4 = vfmaq_f32(vfmaq_f32(pl4, s4[1], s4[1]), s4[2], s4[2]);
                } else {
                    for (int o = 1; o < outs; ++o) pl4 = vfmaq_f32(pl4, s4[o], s4[o]);
                }
                // Invalid lanes, including padding, may have an empty child.
                // Give them a nonzero denominator until their scores are masked.
                const float32x4_t wl4 = vbslq_f32(ok, vcvtq_f32_u32(nl4), vdupq_n_f32(1.f));
                const float32x4_t sc4 = vdivq_f32(pl4, vmulq_f32(wl4, vsubq_f32(vwt_f, wl4)));
                const float32x4_t sc_m = vbslq_f32(ok, sc4, vneg2);
                const uint32x4_t features = vaddq_u32(offsets, vdupq_n_u32(std::uint32_t(f0)));
                const uint32x4_t priority = veorq_u32(vmulq_n_u32(features, 2654435761u), vdupq_n_u32(tie_salt));
                const uint32x4_t better = vorrq_u32(vcgtq_f32(sc_m, scores),
                    vandq_u32(vceqq_f32(sc_m, scores), vcltq_u32(priority, priorities)));
                scores = vbslq_f32(better, sc_m, scores);
                priorities = vbslq_u32(better, priority, priorities);
                winners = vbslq_u32(better, features, winners);
                thresholds = vbslq_f32(better, vF, thresholds);
                if (has_nan) {
                    const uint32x4_t larger = vcgtq_u32(nl4, vdupq_n_u32(std::uint32_t(m / 2)));
                    const uint32x4_t left = vbslq_u32(vceqzq_u32(nm4), larger, mlm);
                    missing = vbslq_u32(better, left, missing);
                }
            };

            if (outs == 1 && unit && !has_nan) {
                // Direct L1D 16-features-per-pass centered float32x4_t NEON (zero vc stack copy!).
                const uint32x4_t z0 = vdupq_n_u32(0u);
                int f0 = 0;
                for (; f0 + 16 <= d_pad; f0 += 16) {
                    float32x4_t lo0 = vdupq_n_f32(inf_f), lo1 = lo0, lo2 = lo0, lo3 = lo0;
                    float32x4_t hi0 = vdupq_n_f32(-inf_f), hi1 = hi0, hi2 = hi0, hi3 = hi0;
                    for (int i = 0; i < m; ++i) {
                        const float* __restrict p = rp[i] + f0;
                        const float32x4_t v0 = vld1q_f32(p), v1 = vld1q_f32(p + 4);
                        const float32x4_t v2 = vld1q_f32(p + 8), v3 = vld1q_f32(p + 12);
                        lo0 = vminnmq_f32(lo0, v0); hi0 = vmaxnmq_f32(hi0, v0);
                        lo1 = vminnmq_f32(lo1, v1); hi1 = vmaxnmq_f32(hi1, v1);
                        lo2 = vminnmq_f32(lo2, v2); hi2 = vmaxnmq_f32(hi2, v2);
                        lo3 = vminnmq_f32(lo3, v3); hi3 = vmaxnmq_f32(hi3, v3);
                    }
                    const uint32x4_t val0 = vcgtq_f32(hi0, vaddq_f32(lo0, vtol));
                    const uint32x4_t val1 = vcgtq_f32(hi1, vaddq_f32(lo1, vtol));
                    const uint32x4_t val2 = vcgtq_f32(hi2, vaddq_f32(lo2, vtol));
                    const uint32x4_t val3 = vcgtq_f32(hi3, vaddq_f32(lo3, vtol));
                    if (vmaxvq_u32(vorrq_u32(vorrq_u32(val0, val1), vorrq_u32(val2, val3))) == 0u) continue;
                    const float32x4_t F0 = draw_thr4_neon(rng4, lo0, hi0);
                    const float32x4_t F1 = draw_thr4_neon(rng4, lo1, hi1);
                    const float32x4_t F2 = draw_thr4_neon(rng4, lo2, hi2);
                    const float32x4_t F3 = draw_thr4_neon(rng4, lo3, hi3);
                    uint32x4_t nl0 = z0, nl1 = z0, nl2 = z0, nl3 = z0;
                    float32x4_t s0 = vdupq_n_f32(0.f), s1 = s0, s2 = s0, s3 = s0;
                    for (int i = 0; i < m; ++i) {
                        const float* __restrict p = rp[i] + f0;
                        const uint32x4_t vdy = vreinterpretq_u32_f32(vdupq_n_f32(dy_f[i]));
                        const uint32x4_t c0 = vcleq_f32(vld1q_f32(p), F0);
                        const uint32x4_t c1 = vcleq_f32(vld1q_f32(p + 4), F1);
                        const uint32x4_t c2 = vcleq_f32(vld1q_f32(p + 8), F2);
                        const uint32x4_t c3 = vcleq_f32(vld1q_f32(p + 12), F3);
                        nl0 = vsubq_u32(nl0, c0); nl1 = vsubq_u32(nl1, c1);
                        nl2 = vsubq_u32(nl2, c2); nl3 = vsubq_u32(nl3, c3);
                        s0 = vaddq_f32(s0, vreinterpretq_f32_u32(vandq_u32(vdy, c0)));
                        s1 = vaddq_f32(s1, vreinterpretq_f32_u32(vandq_u32(vdy, c1)));
                        s2 = vaddq_f32(s2, vreinterpretq_f32_u32(vandq_u32(vdy, c2)));
                        s3 = vaddq_f32(s3, vreinterpretq_f32_u32(vandq_u32(vdy, c3)));
                    }
                    finish4_unit(f0, val0, nl0, z0, z0, F0, &s0);
                    finish4_unit(f0 + 4, val1, nl1, z0, z0, F1, &s1);
                    finish4_unit(f0 + 8, val2, nl2, z0, z0, F2, &s2);
                    finish4_unit(f0 + 12, val3, nl3, z0, z0, F3, &s3);
                }
                for (; f0 < d_pad; f0 += 8) {
                    float32x4_t lo0 = vdupq_n_f32(inf_f), hi0 = vdupq_n_f32(-inf_f);
                    float32x4_t lo1 = lo0, hi1 = hi0;
                    for (int i = 0; i < m; ++i) {
                        const float* __restrict p = rp[i] + f0;
                        const float32x4_t v0 = vld1q_f32(p), v1 = vld1q_f32(p + 4);
                        lo0 = vminnmq_f32(lo0, v0); hi0 = vmaxnmq_f32(hi0, v0);
                        lo1 = vminnmq_f32(lo1, v1); hi1 = vmaxnmq_f32(hi1, v1);
                    }
                    const uint32x4_t val0 = vcgtq_f32(hi0, vaddq_f32(lo0, vtol));
                    const uint32x4_t val1 = vcgtq_f32(hi1, vaddq_f32(lo1, vtol));
                    if (vmaxvq_u32(vorrq_u32(val0, val1)) == 0u) continue;
                    const float32x4_t F0 = draw_thr4_neon(rng4, lo0, hi0);
                    const float32x4_t F1 = draw_thr4_neon(rng4, lo1, hi1);
                    uint32x4_t nl0 = z0, nl1 = z0;
                    float32x4_t s0 = vdupq_n_f32(0.f), s1 = s0;
                    for (int i = 0; i < m; ++i) {
                        const float* __restrict p = rp[i] + f0;
                        const uint32x4_t vdy = vreinterpretq_u32_f32(vdupq_n_f32(dy_f[i]));
                        const uint32x4_t c0 = vcleq_f32(vld1q_f32(p), F0);
                        const uint32x4_t c1 = vcleq_f32(vld1q_f32(p + 4), F1);
                        nl0 = vsubq_u32(nl0, c0); nl1 = vsubq_u32(nl1, c1);
                        s0 = vaddq_f32(s0, vreinterpretq_f32_u32(vandq_u32(vdy, c0)));
                        s1 = vaddq_f32(s1, vreinterpretq_f32_u32(vandq_u32(vdy, c1)));
                    }
                    finish4_unit(f0, val0, nl0, z0, z0, F0, &s0);
                    finish4_unit(f0 + 4, val1, nl1, z0, z0, F1, &s1);
                }
            } else if (outs == 3 && unit && !has_nan) {
                // Direct L1D 16-features-per-pass 3-output centered float32x4_t NEON (25 NEON regs, zero spills!).
                const uint32x4_t z0 = vdupq_n_u32(0u);
                const float32x4_t zf = vdupq_n_f32(0.f);
                int f0 = 0;
                for (; f0 + 16 <= d_pad; f0 += 16) {
                    float32x4_t lo0 = vdupq_n_f32(inf_f), lo1 = lo0, lo2 = lo0, lo3 = lo0;
                    float32x4_t hi0 = vdupq_n_f32(-inf_f), hi1 = hi0, hi2 = hi0, hi3 = hi0;
                    for (int i = 0; i < m; ++i) {
                        const float* __restrict p = rp[i] + f0;
                        const float32x4_t v0 = vld1q_f32(p), v1 = vld1q_f32(p + 4);
                        const float32x4_t v2 = vld1q_f32(p + 8), v3 = vld1q_f32(p + 12);
                        lo0 = vminnmq_f32(lo0, v0); hi0 = vmaxnmq_f32(hi0, v0);
                        lo1 = vminnmq_f32(lo1, v1); hi1 = vmaxnmq_f32(hi1, v1);
                        lo2 = vminnmq_f32(lo2, v2); hi2 = vmaxnmq_f32(hi2, v2);
                        lo3 = vminnmq_f32(lo3, v3); hi3 = vmaxnmq_f32(hi3, v3);
                    }
                    const uint32x4_t val0 = vcgtq_f32(hi0, vaddq_f32(lo0, vtol));
                    const uint32x4_t val1 = vcgtq_f32(hi1, vaddq_f32(lo1, vtol));
                    const uint32x4_t val2 = vcgtq_f32(hi2, vaddq_f32(lo2, vtol));
                    const uint32x4_t val3 = vcgtq_f32(hi3, vaddq_f32(lo3, vtol));
                    if (vmaxvq_u32(vorrq_u32(vorrq_u32(val0, val1), vorrq_u32(val2, val3))) == 0u) continue;
                    const float32x4_t F0 = draw_thr4_neon(rng4, lo0, hi0);
                    const float32x4_t F1 = draw_thr4_neon(rng4, lo1, hi1);
                    const float32x4_t F2 = draw_thr4_neon(rng4, lo2, hi2);
                    const float32x4_t F3 = draw_thr4_neon(rng4, lo3, hi3);
                    uint32x4_t nl0 = z0, nl1 = z0, nl2 = z0, nl3 = z0;
                    float32x4_t s0[3] = {zf, zf, zf}, s1[3] = {zf, zf, zf}, s2[3] = {zf, zf, zf}, s3[3] = {zf, zf, zf};
                    for (int i = 0; i < m; ++i) {
                        const float* __restrict p = rp[i] + f0;
                        const float* __restrict dp = dy_f + std::size_t(i) * 3u;
                        const uint32x4_t d0 = vreinterpretq_u32_f32(vdupq_n_f32(dp[0]));
                        const uint32x4_t d1 = vreinterpretq_u32_f32(vdupq_n_f32(dp[1]));
                        const uint32x4_t d2 = vreinterpretq_u32_f32(vdupq_n_f32(dp[2]));
                        {
                            const uint32x4_t c = vcleq_f32(vld1q_f32(p), F0);
                            nl0 = vsubq_u32(nl0, c);
                            s0[0] = vaddq_f32(s0[0], vreinterpretq_f32_u32(vandq_u32(d0, c)));
                            s0[1] = vaddq_f32(s0[1], vreinterpretq_f32_u32(vandq_u32(d1, c)));
                            s0[2] = vaddq_f32(s0[2], vreinterpretq_f32_u32(vandq_u32(d2, c)));
                        }
                        {
                            const uint32x4_t c = vcleq_f32(vld1q_f32(p + 4), F1);
                            nl1 = vsubq_u32(nl1, c);
                            s1[0] = vaddq_f32(s1[0], vreinterpretq_f32_u32(vandq_u32(d0, c)));
                            s1[1] = vaddq_f32(s1[1], vreinterpretq_f32_u32(vandq_u32(d1, c)));
                            s1[2] = vaddq_f32(s1[2], vreinterpretq_f32_u32(vandq_u32(d2, c)));
                        }
                        {
                            const uint32x4_t c = vcleq_f32(vld1q_f32(p + 8), F2);
                            nl2 = vsubq_u32(nl2, c);
                            s2[0] = vaddq_f32(s2[0], vreinterpretq_f32_u32(vandq_u32(d0, c)));
                            s2[1] = vaddq_f32(s2[1], vreinterpretq_f32_u32(vandq_u32(d1, c)));
                            s2[2] = vaddq_f32(s2[2], vreinterpretq_f32_u32(vandq_u32(d2, c)));
                        }
                        {
                            const uint32x4_t c = vcleq_f32(vld1q_f32(p + 12), F3);
                            nl3 = vsubq_u32(nl3, c);
                            s3[0] = vaddq_f32(s3[0], vreinterpretq_f32_u32(vandq_u32(d0, c)));
                            s3[1] = vaddq_f32(s3[1], vreinterpretq_f32_u32(vandq_u32(d1, c)));
                            s3[2] = vaddq_f32(s3[2], vreinterpretq_f32_u32(vandq_u32(d2, c)));
                        }
                    }
                    finish4_unit(f0, val0, nl0, z0, z0, F0, s0);
                    finish4_unit(f0 + 4, val1, nl1, z0, z0, F1, s1);
                    finish4_unit(f0 + 8, val2, nl2, z0, z0, F2, s2);
                    finish4_unit(f0 + 12, val3, nl3, z0, z0, F3, s3);
                }
                for (; f0 < d_pad; f0 += 8) {
                    float32x4_t lo0 = vdupq_n_f32(inf_f), hi0 = vdupq_n_f32(-inf_f);
                    float32x4_t lo1 = lo0, hi1 = hi0;
                    for (int i = 0; i < m; ++i) {
                        const float* __restrict p = rp[i] + f0;
                        const float32x4_t v0 = vld1q_f32(p), v1 = vld1q_f32(p + 4);
                        lo0 = vminnmq_f32(lo0, v0); hi0 = vmaxnmq_f32(hi0, v0);
                        lo1 = vminnmq_f32(lo1, v1); hi1 = vmaxnmq_f32(hi1, v1);
                    }
                    const uint32x4_t val0 = vcgtq_f32(hi0, vaddq_f32(lo0, vtol));
                    const uint32x4_t val1 = vcgtq_f32(hi1, vaddq_f32(lo1, vtol));
                    if (vmaxvq_u32(vorrq_u32(val0, val1)) == 0u) continue;
                    const float32x4_t F0 = draw_thr4_neon(rng4, lo0, hi0);
                    const float32x4_t F1 = draw_thr4_neon(rng4, lo1, hi1);
                    uint32x4_t nl0 = z0, nl1 = z0;
                    float32x4_t s0[3] = {zf, zf, zf}, s1[3] = {zf, zf, zf};
                    for (int i = 0; i < m; ++i) {
                        const float* __restrict p = rp[i] + f0;
                        const float* __restrict dp = dy_f + std::size_t(i) * 3u;
                        const uint32x4_t c0 = vcleq_f32(vld1q_f32(p), F0);
                        const uint32x4_t c1 = vcleq_f32(vld1q_f32(p + 4), F1);
                        nl0 = vsubq_u32(nl0, c0); nl1 = vsubq_u32(nl1, c1);
                        const uint32x4_t d0 = vreinterpretq_u32_f32(vdupq_n_f32(dp[0]));
                        const uint32x4_t d1 = vreinterpretq_u32_f32(vdupq_n_f32(dp[1]));
                        const uint32x4_t d2 = vreinterpretq_u32_f32(vdupq_n_f32(dp[2]));
                        s0[0] = vaddq_f32(s0[0], vreinterpretq_f32_u32(vandq_u32(d0, c0)));
                        s0[1] = vaddq_f32(s0[1], vreinterpretq_f32_u32(vandq_u32(d1, c0)));
                        s0[2] = vaddq_f32(s0[2], vreinterpretq_f32_u32(vandq_u32(d2, c0)));
                        s1[0] = vaddq_f32(s1[0], vreinterpretq_f32_u32(vandq_u32(d0, c1)));
                        s1[1] = vaddq_f32(s1[1], vreinterpretq_f32_u32(vandq_u32(d1, c1)));
                        s1[2] = vaddq_f32(s1[2], vreinterpretq_f32_u32(vandq_u32(d2, c1)));
                    }
                    finish4_unit(f0, val0, nl0, z0, z0, F0, s0);
                    finish4_unit(f0 + 4, val1, nl1, z0, z0, F1, s1);
                }
            } else if (outs == 1 && unit && has_nan) {
                // Direct L1D 16-features-per-pass NaN-aware path (dynamically skips NaN ops if block has 0 NaNs!).
                const uint32x4_t z0 = vdupq_n_u32(0u);
                const uint32x4_t vm_u = vdupq_n_u32(std::uint32_t(m));
                int f0 = 0;
                for (; f0 + 16 <= d_pad; f0 += 16) {
                    float32x4_t lo0 = vdupq_n_f32(inf_f), lo1 = lo0, lo2 = lo0, lo3 = lo0;
                    float32x4_t hi0 = vdupq_n_f32(-inf_f), hi1 = hi0, hi2 = hi0, hi3 = hi0;
                    uint32x4_t nm0 = z0, nm1 = z0, nm2 = z0, nm3 = z0;
                    for (int i = 0; i < m; ++i) {
                        const float* __restrict p = rp[i] + f0;
                        const float32x4_t v0 = vld1q_f32(p), v1 = vld1q_f32(p + 4);
                        const float32x4_t v2 = vld1q_f32(p + 8), v3 = vld1q_f32(p + 12);
                        lo0 = vminnmq_f32(lo0, v0); hi0 = vmaxnmq_f32(hi0, v0);
                        lo1 = vminnmq_f32(lo1, v1); hi1 = vmaxnmq_f32(hi1, v1);
                        lo2 = vminnmq_f32(lo2, v2); hi2 = vmaxnmq_f32(hi2, v2);
                        lo3 = vminnmq_f32(lo3, v3); hi3 = vmaxnmq_f32(hi3, v3);
                        nm0 = vsubq_u32(nm0, vmvnq_u32(vceqq_f32(v0, v0)));
                        nm1 = vsubq_u32(nm1, vmvnq_u32(vceqq_f32(v1, v1)));
                        nm2 = vsubq_u32(nm2, vmvnq_u32(vceqq_f32(v2, v2)));
                        nm3 = vsubq_u32(nm3, vmvnq_u32(vceqq_f32(v3, v3)));
                    }
                    const uint32x4_t val0 = vandq_u32(vcltq_u32(nm0, vm_u), vorrq_u32(vcgtq_f32(hi0, vaddq_f32(lo0, vtol)), vcgtq_u32(nm0, z0)));
                    const uint32x4_t val1 = vandq_u32(vcltq_u32(nm1, vm_u), vorrq_u32(vcgtq_f32(hi1, vaddq_f32(lo1, vtol)), vcgtq_u32(nm1, z0)));
                    const uint32x4_t val2 = vandq_u32(vcltq_u32(nm2, vm_u), vorrq_u32(vcgtq_f32(hi2, vaddq_f32(lo2, vtol)), vcgtq_u32(nm2, z0)));
                    const uint32x4_t val3 = vandq_u32(vcltq_u32(nm3, vm_u), vorrq_u32(vcgtq_f32(hi3, vaddq_f32(lo3, vtol)), vcgtq_u32(nm3, z0)));
                    if (vmaxvq_u32(vorrq_u32(vorrq_u32(val0, val1), vorrq_u32(val2, val3))) == 0u) continue;
                    const float32x4_t F0 = draw_thr4_neon(rng4, lo0, hi0); const uint32x4_t ml0 = vceqq_u32(vandq_u32(rng4, v1), v1);
                    const float32x4_t F1 = draw_thr4_neon(rng4, lo1, hi1); const uint32x4_t ml1 = vceqq_u32(vandq_u32(rng4, v1), v1);
                    const float32x4_t F2 = draw_thr4_neon(rng4, lo2, hi2); const uint32x4_t ml2 = vceqq_u32(vandq_u32(rng4, v1), v1);
                    const float32x4_t F3 = draw_thr4_neon(rng4, lo3, hi3); const uint32x4_t ml3 = vceqq_u32(vandq_u32(rng4, v1), v1);
                    uint32x4_t nl0 = z0, nl1 = z0, nl2 = z0, nl3 = z0;
                    float32x4_t s0 = vdupq_n_f32(0.f), s1 = s0, s2 = s0, s3 = s0;
                    if (vmaxvq_u32(vorrq_u32(vorrq_u32(nm0, nm1), vorrq_u32(nm2, nm3))) == 0u) {
                        for (int i = 0; i < m; ++i) {
                            const float* __restrict p = rp[i] + f0;
                            const uint32x4_t vdy = vreinterpretq_u32_f32(vdupq_n_f32(dy_f[i]));
                            const uint32x4_t c0 = vcleq_f32(vld1q_f32(p), F0);
                            const uint32x4_t c1 = vcleq_f32(vld1q_f32(p + 4), F1);
                            const uint32x4_t c2 = vcleq_f32(vld1q_f32(p + 8), F2);
                            const uint32x4_t c3 = vcleq_f32(vld1q_f32(p + 12), F3);
                            nl0 = vsubq_u32(nl0, c0); nl1 = vsubq_u32(nl1, c1);
                            nl2 = vsubq_u32(nl2, c2); nl3 = vsubq_u32(nl3, c3);
                            s0 = vaddq_f32(s0, vreinterpretq_f32_u32(vandq_u32(vdy, c0)));
                            s1 = vaddq_f32(s1, vreinterpretq_f32_u32(vandq_u32(vdy, c1)));
                            s2 = vaddq_f32(s2, vreinterpretq_f32_u32(vandq_u32(vdy, c2)));
                            s3 = vaddq_f32(s3, vreinterpretq_f32_u32(vandq_u32(vdy, c3)));
                        }
                    } else {
                        for (int i = 0; i < m; ++i) {
                            const float* __restrict p = rp[i] + f0;
                            const uint32x4_t vdy = vreinterpretq_u32_f32(vdupq_n_f32(dy_f[i]));
                            const float32x4_t v0 = vld1q_f32(p), v1 = vld1q_f32(p + 4);
                            const float32x4_t v2 = vld1q_f32(p + 8), v3 = vld1q_f32(p + 12);
                            const uint32x4_t c0 = vorrq_u32(vcleq_f32(v0, F0), vandq_u32(ml0, vmvnq_u32(vceqq_f32(v0, v0))));
                            const uint32x4_t c1 = vorrq_u32(vcleq_f32(v1, F1), vandq_u32(ml1, vmvnq_u32(vceqq_f32(v1, v1))));
                            const uint32x4_t c2 = vorrq_u32(vcleq_f32(v2, F2), vandq_u32(ml2, vmvnq_u32(vceqq_f32(v2, v2))));
                            const uint32x4_t c3 = vorrq_u32(vcleq_f32(v3, F3), vandq_u32(ml3, vmvnq_u32(vceqq_f32(v3, v3))));
                            nl0 = vsubq_u32(nl0, c0); nl1 = vsubq_u32(nl1, c1);
                            nl2 = vsubq_u32(nl2, c2); nl3 = vsubq_u32(nl3, c3);
                            s0 = vaddq_f32(s0, vreinterpretq_f32_u32(vandq_u32(vdy, c0)));
                            s1 = vaddq_f32(s1, vreinterpretq_f32_u32(vandq_u32(vdy, c1)));
                            s2 = vaddq_f32(s2, vreinterpretq_f32_u32(vandq_u32(vdy, c2)));
                            s3 = vaddq_f32(s3, vreinterpretq_f32_u32(vandq_u32(vdy, c3)));
                        }
                    }
                    finish4_unit(f0, val0, nl0, nm0, ml0, F0, &s0);
                    finish4_unit(f0 + 4, val1, nl1, nm1, ml1, F1, &s1);
                    finish4_unit(f0 + 8, val2, nl2, nm2, ml2, F2, &s2);
                    finish4_unit(f0 + 12, val3, nl3, nm3, ml3, F3, &s3);
                }
                for (; f0 < d_pad; f0 += 8) {
                    float32x4_t lo0 = vdupq_n_f32(inf_f), hi0 = vdupq_n_f32(-inf_f);
                    float32x4_t lo1 = lo0, hi1 = hi0;
                    uint32x4_t nm0 = z0, nm1 = z0;
                    for (int i = 0; i < m; ++i) {
                        const float* __restrict p = rp[i] + f0;
                        const float32x4_t v0 = vld1q_f32(p), v1 = vld1q_f32(p + 4);
                        lo0 = vminnmq_f32(lo0, v0); hi0 = vmaxnmq_f32(hi0, v0);
                        lo1 = vminnmq_f32(lo1, v1); hi1 = vmaxnmq_f32(hi1, v1);
                        nm0 = vsubq_u32(nm0, vmvnq_u32(vceqq_f32(v0, v0)));
                        nm1 = vsubq_u32(nm1, vmvnq_u32(vceqq_f32(v1, v1)));
                    }
                    const uint32x4_t val0 = vandq_u32(vcltq_u32(nm0, vm_u), vorrq_u32(vcgtq_f32(hi0, vaddq_f32(lo0, vtol)), vcgtq_u32(nm0, z0)));
                    const uint32x4_t val1 = vandq_u32(vcltq_u32(nm1, vm_u), vorrq_u32(vcgtq_f32(hi1, vaddq_f32(lo1, vtol)), vcgtq_u32(nm1, z0)));
                    if (vmaxvq_u32(vorrq_u32(val0, val1)) == 0u) continue;
                    const float32x4_t F0 = draw_thr4_neon(rng4, lo0, hi0); const uint32x4_t ml0 = vceqq_u32(vandq_u32(rng4, v1), v1);
                    const float32x4_t F1 = draw_thr4_neon(rng4, lo1, hi1); const uint32x4_t ml1 = vceqq_u32(vandq_u32(rng4, v1), v1);
                    uint32x4_t nl0 = z0, nl1 = z0;
                    float32x4_t s0 = vdupq_n_f32(0.f), s1 = s0;
                    if (vmaxvq_u32(vorrq_u32(nm0, nm1)) == 0u) {
                        for (int i = 0; i < m; ++i) {
                            const float* __restrict p = rp[i] + f0;
                            const uint32x4_t vdy = vreinterpretq_u32_f32(vdupq_n_f32(dy_f[i]));
                            const uint32x4_t c0 = vcleq_f32(vld1q_f32(p), F0);
                            const uint32x4_t c1 = vcleq_f32(vld1q_f32(p + 4), F1);
                            nl0 = vsubq_u32(nl0, c0); nl1 = vsubq_u32(nl1, c1);
                            s0 = vaddq_f32(s0, vreinterpretq_f32_u32(vandq_u32(vdy, c0)));
                            s1 = vaddq_f32(s1, vreinterpretq_f32_u32(vandq_u32(vdy, c1)));
                        }
                    } else {
                        for (int i = 0; i < m; ++i) {
                            const float* __restrict p = rp[i] + f0;
                            const uint32x4_t vdy = vreinterpretq_u32_f32(vdupq_n_f32(dy_f[i]));
                            const float32x4_t v0 = vld1q_f32(p), v1 = vld1q_f32(p + 4);
                            const uint32x4_t c0 = vorrq_u32(vcleq_f32(v0, F0), vandq_u32(ml0, vmvnq_u32(vceqq_f32(v0, v0))));
                            const uint32x4_t c1 = vorrq_u32(vcleq_f32(v1, F1), vandq_u32(ml1, vmvnq_u32(vceqq_f32(v1, v1))));
                            nl0 = vsubq_u32(nl0, c0); nl1 = vsubq_u32(nl1, c1);
                            s0 = vaddq_f32(s0, vreinterpretq_f32_u32(vandq_u32(vdy, c0)));
                            s1 = vaddq_f32(s1, vreinterpretq_f32_u32(vandq_u32(vdy, c1)));
                        }
                    }
                    finish4_unit(f0, val0, nl0, nm0, ml0, F0, &s0);
                    finish4_unit(f0 + 4, val1, nl1, nm1, ml1, F1, &s1);
                }
            } else {
                // General 4-features-at-a-time centered float32x4_t NEON (handles any outs <= 8, !unit, NaNs).
                for (int f0 = 0; f0 < d_pad; f0 += 4) {
                    float32x4_t lo4 = vdupq_n_f32(inf_f), hi4 = vdupq_n_f32(-inf_f);
                    uint32x4_t nm4 = vdupq_n_u32(0);
                    for (int i = 0; i < m; ++i) {
                        const float32x4_t vi = vld1q_f32(rp[i] + f0);
                        lo4 = vminnmq_f32(lo4, vi);
                        hi4 = vmaxnmq_f32(hi4, vi);
                        if (has_nan) nm4 = vsubq_u32(nm4, vmvnq_u32(vceqq_f32(vi, vi)));
                    }
                    uint32x4_t valid = vcgtq_f32(hi4, vaddq_f32(lo4, vtol));
                    if (has_nan) {
                        const uint32x4_t not_all = vcltq_u32(nm4, vdupq_n_u32(std::uint32_t(m)));
                        const uint32x4_t has_any = vcgtq_u32(nm4, vdupq_n_u32(0u));
                        valid = vandq_u32(not_all, vorrq_u32(valid, has_any));
                    }
                    if (vmaxvq_u32(valid) == 0u) continue;

                    const float32x4_t vF = draw_thr4_neon(rng4, lo4, hi4);
                    const uint32x4_t mlm = has_nan ? vceqq_u32(vandq_u32(rng4, v1), v1) : vdupq_n_u32(0u);
                    const bool any_nan_blk = has_nan && (vmaxvq_u32(nm4) != 0u);
                    uint32x4_t nl4 = vdupq_n_u32(0);
                    float32x4_t s4[kRegisterOutputs];
                    for (int o = 0; o < outs; ++o) s4[o] = vdupq_n_f32(0.f);
                    float32x4_t w4 = vdupq_n_f32(0.f);
                    for (int i = 0; i < m; ++i) {
                        const float32x4_t vi = vld1q_f32(rp[i] + f0);
                        uint32x4_t c = vcleq_f32(vi, vF);
                        if (any_nan_blk) c = vorrq_u32(c, vandq_u32(mlm, vmvnq_u32(vceqq_f32(vi, vi))));
                        nl4 = vsubq_u32(nl4, c);
                        const float* __restrict dp = dy_f + std::size_t(i) * std::size_t(outs);
                        for (int o = 0; o < outs; ++o) {
                            const uint32x4_t vdy = vreinterpretq_u32_f32(vdupq_n_f32(dp[o]));
                            s4[o] = vaddq_f32(s4[o], vreinterpretq_f32_u32(vandq_u32(vdy, c)));
                        }
                        if (!unit) {
                            const uint32x4_t vw = vreinterpretq_u32_f32(vdupq_n_f32(w_f[i]));
                            w4 = vaddq_f32(w4, vreinterpretq_f32_u32(vandq_u32(vw, c)));
                        }
                    }
                    if (unit) {
                        finish4_unit(f0, valid, nl4, nm4, mlm, vF, s4);
                    } else {
                        alignas(16) std::uint32_t oks[4], nls[4], nms[4], mls[4];
                        alignas(16) float thrs[4], wls_f[4];
                        alignas(16) float sls[kRegisterOutputs][4];
                        vst1q_u32(oks, valid); vst1q_u32(nls, nl4); vst1q_f32(thrs, vF); vst1q_f32(wls_f, w4);
                        if (has_nan) { vst1q_u32(nms, nm4); vst1q_u32(mls, mlm); }
                        for (int o = 0; o < outs; ++o) vst1q_f32(sls[o], s4[o]);
                        for (int k = 0; k < 4; ++k) {
                            if (!oks[k]) continue;
                            const int nl = int(nls[k]);
                            if (nl < min_leaf || m - nl < min_leaf) continue;
                            const double wl = double(wls_f[k]), wr = wt_eff - wl;
                            if (wl < mwl_eff || wr < mwl_eff) continue;
                            double pl = 0.;
                            for (int o = 0; o < outs; ++o) {
                                const double s_l = double(sls[o][k]);
                                pl = std::fma(s_l, s_l, pl);
                            }
                            const double sc = pl / (wl * wr);
                            if (sc >= best.proxy) {
                                const int f = f0 + k;
                                const std::uint32_t prio = (std::uint32_t(f) * 2654435761u) ^ tie_salt;
                                if (sc > best.proxy || prio < best_prio) {
                                    best_prio = prio;
                                    const int nm = has_nan ? int(nms[k]) : 0;
                                    const bool ml = nm != 0 && mls[k] != 0u;
                                    best = {sc, f, double(thrs[k]), nm ? ml : nl > m - nl, nl, nm};
                                }
                            }
                        }
                    }
                }
            }

            if (unit) {
                float best_sc_f = -1.f;
                for (int k = 0; k < 4; ++k) {
                    if (scores[k] > best_sc_f || (scores[k] == best_sc_f && priorities[k] < best_prio)) {
                        best_sc_f = scores[k];
                        best_prio = priorities[k];
                        best.feature = int(winners[k]);
                        best.threshold = double(thresholds[k]);
                        best.missing_left = missing[k] != 0u;
                    }
                }
            }
            if (best.feature < 0) {
                emit_leaf(fr.parent, fr.left, fr.depth, m, impurity, wt, fr.t);
                continue;
            }

            // 100% branch-free partition of idx[fr.begin .. fr.begin + m) + exact child sums (zero branch mispredicts!).
            const int bf = best.feature;
            const float bthr = float(best.threshold);
            const bool bml = best.missing_left;
            int a = 0, b = 0;
            double cl[kRegisterOutputs] = {}, cr[kRegisterOutputs] = {};
            double wl_s = 0., wr_s = 0., sq_l = 0., sq_r = 0.;
            if (outs == 1) {
                double c0 = 0., r0 = 0.;
                for (int i = 0; i < m; ++i) {
                    const std::uint8_t id = idx[fr.begin + i];
                    const float v = lx[std::size_t(id) * sp + bf];
                    const bool go_l = (v != v) ? bml : (v <= bthr);
                    idx[fr.begin + a] = id;
                    idx_tmp[b] = id;
                    a += go_l;
                    b += !go_l;
                    const double wy0 = l_wy[0][id], wi = l_w[id], q = l_wy2[id];
                    c0 += go_l ? wy0 : 0.;   r0 += go_l ? 0. : wy0;
                    wl_s += go_l ? wi : 0.;  wr_s += go_l ? 0. : wi;
                    sq_l += go_l ? q : 0.;   sq_r += go_l ? 0. : q;
                }
                cl[0] = c0; cr[0] = r0;
            } else if (outs == 3) {
                double c0 = 0., c1 = 0., c2 = 0., r0 = 0., r1 = 0., r2 = 0.;
                for (int i = 0; i < m; ++i) {
                    const std::uint8_t id = idx[fr.begin + i];
                    const float v = lx[std::size_t(id) * sp + bf];
                    const bool go_l = (v != v) ? bml : (v <= bthr);
                    idx[fr.begin + a] = id;
                    idx_tmp[b] = id;
                    a += go_l;
                    b += !go_l;
                    const Et3 e = l_et3[id];
                    const double q = l_wy2[id];
                    c0 += go_l ? e.wy0 : 0.; r0 += go_l ? 0. : e.wy0;
                    c1 += go_l ? e.wy1 : 0.; r1 += go_l ? 0. : e.wy1;
                    c2 += go_l ? e.wy2 : 0.; r2 += go_l ? 0. : e.wy2;
                    wl_s += go_l ? e.w : 0.; wr_s += go_l ? 0. : e.w;
                    sq_l += go_l ? q : 0.;   sq_r += go_l ? 0. : q;
                }
                cl[0] = c0; cl[1] = c1; cl[2] = c2;
                cr[0] = r0; cr[1] = r1; cr[2] = r2;
            } else {
                for (int i = 0; i < m; ++i) {
                    const std::uint8_t id = idx[fr.begin + i];
                    const float v = lx[std::size_t(id) * sp + bf];
                    const bool go_l = (v != v) ? bml : (v <= bthr);
                    idx[fr.begin + a] = id;
                    idx_tmp[b] = id;
                    a += go_l;
                    b += !go_l;
                    const double wi = l_w[id], q = l_wy2[id];
                    wl_s += go_l ? wi : 0.; wr_s += go_l ? 0. : wi;
                    sq_l += go_l ? q : 0.;  sq_r += go_l ? 0. : q;
                    for (int o = 0; o < outs; ++o) {
                        const double wyo = l_wy[o][id];
                        cl[o] += go_l ? wyo : 0.;
                        cr[o] += go_l ? 0. : wyo;
                    }
                }
            }
            std::memcpy(idx + fr.begin + a, idx_tmp, std::size_t(b));

            const double wr = wt - wl_s;
            double il = 0., ir = 0.;
            crit_.mse_children(cl, fr.t, sq_l, fr.sq, wl_s, wr, il, ir);
            double gain = std::fma(-(wr / wt), ir, impurity);
            gain = std::fma(-(wl_s / wt), il, gain);
            gain *= wt / total_w_;
            if (gain + eps < p_.min_decrease) {
                emit_leaf(fr.parent, fr.left, fr.depth, m, impurity, wt, fr.t);
                continue;
            }

            const int nid = int(out.nodes.size());
            if (fr.parent >= 0)
                (fr.left ? out.nodes[std::size_t(fr.parent)].left : out.nodes[std::size_t(fr.parent)].right) = nid;
            out.depth = std::max(out.depth, fr.depth);
            Node node;
            node.samples = m;
            node.impurity = impurity;
            node.feature = bf;
            node.threshold = best.threshold;
            out.nodes.push_back(node);
            // With no NaNs, use the actual child sizes for future missing inputs.
            out.missing_left.push_back(has_nan ? bml : a > b);
            const std::size_t base = out.counts.size();
            out.counts.resize(base + value_stride, 0.);
            out.counts.back() = wt;
            for (int o = 0; o < outs; ++o) out.counts[base + std::size_t(o)] = fr.t[o];

            MiniFrame rfr{fr.begin + a, b, fr.depth + 1, nid, false, ir, wr_s, sq_r, {}};
            MiniFrame lfr{fr.begin, a, fr.depth + 1, nid, true, il, wl_s, sq_l, {}};
            for (int o = 0; o < outs; ++o) { rfr.t[o] = cr[o]; lfr.t[o] = cl[o]; }
            mstack[mst_sp++] = rfr;
            mstack[mst_sp++] = lfr;
        }
    }
#else
    int split_node_et_neon4(const Sample*, int, double, int n_known, const Workspace::Bounds32*, Best&) { return n_known; }
    void build_mini_et_subtree(const Workspace::Frame&, const Sample*, int, double, double, std::size_t, GenTree&) {}
#endif

    // ---------------------------------------------------------------------
    // Sparse Nonzero Histogram Subtraction Engine (approx_order discrete sparse)
    // Eliminates O(m * d) re-scans across deep 98%/2% sparse caterpillar spines!
    // ---------------------------------------------------------------------
    void build_sp_slab_all(int slot, const std::int32_t* __restrict rows, const double* __restrict wy,
                           const double* __restrict w, int m) noexcept {
        double* __restrict slab = hist_slab_ptr(slot);
        std::memset(slab, 0, slab_doubles_ * sizeof(double));
        const std::int64_t* __restrict cp = ds_.csr_ptr.data();
        const SpEntry* __restrict csr = ds_.csr.data();
        const std::uint8_t* __restrict ccode = ds_.csr_code.data();
        const std::size_t* __restrict foff = ds_.sp_feat_off.data();
        const std::uint8_t* __restrict cnst = ds_.constant.data();
        if (unit_bin_) {
            for (int i = 0; i < m; ++i) {
                const std::int32_t r = rows[i];
                const double wyi = wy[i];
                for (std::int64_t k = cp[r]; k < cp[r + 1]; ++k) {
                    const int f = csr[k].at;
                    if (cnst[f]) continue;
                    double* __restrict b = slab + (foff[f] + std::size_t(ccode[k])) * 2u;
                    b[0] += 1.;
                    b[1] += wyi;
                }
            }
        } else {
            for (int i = 0; i < m; ++i) {
                const std::int32_t r = rows[i];
                const double wi = w[i], wyi = wy[i];
                for (std::int64_t k = cp[r]; k < cp[r + 1]; ++k) {
                    const int f = csr[k].at;
                    if (cnst[f]) continue;
                    double* __restrict b = slab + (foff[f] + std::size_t(ccode[k])) * 3u;
                    b[0] += wi;
                    b[1] += 1.;
                    b[2] += wyi;
                }
            }
        }
    }

    // Walk ONLY the small child's CSR nonzeros ONCE, subtracting in-place from the
    // parent slab (-> large child) and optionally populating the small child slab!
    void subtract_sp_hist_slab(int parent_slot, const Sample* __restrict small_p, int small_m,
                               int target_small_slot) noexcept {
        double* __restrict pslab = hist_slab_ptr(parent_slot);
        double* __restrict sslab = target_small_slot >= 0 ? hist_slab_ptr(target_small_slot) : nullptr;
        if (sslab) std::memset(sslab, 0, slab_doubles_ * sizeof(double));
        const std::int64_t* __restrict cp = ds_.csr_ptr.data();
        const SpEntry* __restrict csr = ds_.csr.data();
        const std::uint8_t* __restrict ccode = ds_.csr_code.data();
        const std::size_t* __restrict foff = ds_.sp_feat_off.data();
        const std::uint8_t* __restrict cnst = ds_.constant.data();
        const double* __restrict y = ds_.target;
        if (unit_bin_) {
            for (int i = 0; i < small_m; ++i) {
                const std::int32_t r = small_p[i].row;
                const double wyi = packed_reg_ ? small_p[i].w : y[r];
                for (std::int64_t k = cp[r]; k < cp[r + 1]; ++k) {
                    const int f = csr[k].at;
                    if (cnst[f]) continue;
                    const std::size_t off = (foff[f] + std::size_t(ccode[k])) * 2u;
                    pslab[off] -= 1.;
                    pslab[off + 1] -= wyi;
                    if (sslab) { sslab[off] += 1.; sslab[off + 1] += wyi; }
                }
            }
        } else {
            for (int i = 0; i < small_m; ++i) {
                const std::int32_t r = small_p[i].row;
                const double wi = packed_reg_ ? double(small_p[i].y) : small_p[i].w;
                const double wyi = wi * (packed_reg_ ? small_p[i].w : y[r]);
                for (std::int64_t k = cp[r]; k < cp[r + 1]; ++k) {
                    const int f = csr[k].at;
                    if (cnst[f]) continue;
                    const std::size_t off = (foff[f] + std::size_t(ccode[k])) * 3u;
                    pslab[off] -= wi;
                    pslab[off + 1] -= 1.;
                    pslab[off + 2] -= wyi;
                    if (sslab) { sslab[off] += wi; sslab[off + 1] += 1.; sslab[off + 2] += wyi; }
                }
            }
        }
    }

    // Score all features directly from the L1-resident sparse histogram slab (RF & ET!).
    int split_node_sp_hist(int m, double wt, int n_known, int hist_slot, Best& best) {
        lists_ = false;
        sp_feat_active_ = false;
        const double* __restrict slab = hist_slab_ptr(hist_slot);
        const int d = ds_.d;
        const int st = bin_stride_;
        const std::size_t cnt_off = unit_bin_ ? 0u : 1u;
        const std::size_t wy_off = unit_bin_ ? 1u : 2u;
        const float tol = ds_.tolerance();
        const int min_leaf = p_.min_leaf;
        const double mwl = p_.min_weight_leaf;
        const double tot0 = ws_.t[0];
        const bool is_et = ds_.random_splitter;

        auto eval_one = [&](int f) -> bool {
            const std::size_t fs = std::size_t(f);
            if (ds_.constant[fs]) return false;
            const int u = int(ds_.sp_n_vals[fs]);
            const int n_neg = int(ds_.sp_neg_cnt[fs]);
            const double* __restrict h = slab + ds_.sp_feat_off[fs] * std::size_t(st);
            const float* __restrict vals = ds_.sp_vals.data() + fs * std::size_t(Dataset::kSpMaxVals);

            int nnz = 0;
            int lo_b = -1, hi_b = -1;
            for (int b = 0; b < u; ++b) {
                const int c = int(std::llround(h[std::size_t(b) * std::size_t(st) + cnt_off]));
                if (c > 0) {
                    if (lo_b < 0) lo_b = b;
                    hi_b = b;
                    nnz += c;
                }
            }
            if (nnz == 0) return false;
            const int nz = m - nnz;
            const float lo = (nz > 0 && 0.f < vals[lo_b]) ? 0.f : vals[lo_b];
            const float hi = (nz > 0 && 0.f > vals[hi_b]) ? 0.f : vals[hi_b];
            if (hi <= lo + tol) return false;

            if (is_et) {
                const double thr = random_threshold(lo, hi);
                if (thr >= 0.) {
                    double sr0 = 0., wr = 0.;
                    int nr = 0;
                    for (int b = hi_b; b >= n_neg && double(vals[b]) > thr; --b) {
                        const double* hb = h + std::size_t(b) * std::size_t(st);
                        const int c = int(std::llround(hb[cnt_off]));
                        if (c <= 0) continue;
                        wr += hb[0];
                        sr0 += hb[wy_off];
                        nr += c;
                    }
                    const int nl = m - nr;
                    const double wl = wt - wr;
                    if (nl >= min_leaf && nr >= min_leaf && wl >= mwl && wr >= mwl) {
                        const double sl0 = tot0 - sr0;
                        const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
                        if (sc > best.proxy) best = {sc, f, thr, nl > nr, nl, 0};
                    }
                } else {
                    double sl0 = 0., wl = 0.;
                    int nl = 0;
                    for (int b = lo_b; b < n_neg && double(vals[b]) <= thr; ++b) {
                        const double* hb = h + std::size_t(b) * std::size_t(st);
                        const int c = int(std::llround(hb[cnt_off]));
                        if (c <= 0) continue;
                        wl += hb[0];
                        sl0 += hb[wy_off];
                        nl += c;
                    }
                    const double wr = wt - wl;
                    if (nl >= min_leaf && m - nl >= min_leaf && wl >= mwl && wr >= mwl) {
                        const double sr0 = tot0 - sl0;
                        const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
                        if (sc > best.proxy) best = {sc, f, thr, nl > m - nl, nl, 0};
                    }
                }
                return true;
            }

            // RF exact scan over the u <= 32 nonzero bins in L1D!
            double fbest = best.proxy;
            int fbest_nl = -1;
            double fbest_thr = 0.;
            // Forward scan negative bins [0 .. n_neg)
            if (n_neg > 0 && lo_b < n_neg) {
                int pneg[32], nn_p = 0;
                for (int b = lo_b; b < n_neg; ++b)
                    if (h[std::size_t(b) * std::size_t(st) + cnt_off] > 0.5) pneg[nn_p++] = b;
                double sl0 = 0., wl = 0.;
                int nl = 0;
                const int first_pos = (hi_b >= n_neg) ? [&]() {
                    for (int b = n_neg; b <= hi_b; ++b)
                        if (h[std::size_t(b) * std::size_t(st) + cnt_off] > 0.5) return b;
                    return -1;
                }() : -1;
                for (int j = 0; j < nn_p; ++j) {
                    const int b = pneg[j];
                    const double* hb = h + std::size_t(b) * std::size_t(st);
                    wl += hb[0];
                    sl0 += hb[wy_off];
                    nl += int(std::llround(hb[cnt_off]));
                    float v_next;
                    if (j + 1 < nn_p) v_next = vals[pneg[j + 1]];
                    else if (nz > 0) v_next = 0.f;
                    else if (first_pos >= 0) v_next = vals[first_pos];
                    else break;
                    if (v_next <= vals[b] + tol) continue;
                    if (nl < min_leaf) continue;
                    if (m - nl < min_leaf) break;
                    const double wr = wt - wl;
                    if (wl < mwl) continue;
                    if (wr < mwl) break;
                    const double sr0 = tot0 - sl0;
                    const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
                    if (sc > fbest) { fbest = sc; fbest_nl = nl; fbest_thr = double(vals[b]) / 2. + double(v_next) / 2.; }
                }
            }
            // Backward scan positive bins [n_neg .. hi_b]
            if (hi_b >= n_neg) {
                int ppos[32], np_p = 0;
                for (int b = std::max(lo_b, n_neg); b <= hi_b; ++b)
                    if (h[std::size_t(b) * std::size_t(st) + cnt_off] > 0.5) ppos[np_p++] = b;
                double sr0 = 0., wr = 0.;
                int nr = 0;
                for (int j = np_p - 1; j >= 0; --j) {
                    const int b = ppos[j];
                    const double* hb = h + std::size_t(b) * std::size_t(st);
                    wr += hb[0];
                    sr0 += hb[wy_off];
                    nr += int(std::llround(hb[cnt_off]));
                    float v_prev;
                    if (j > 0) v_prev = vals[ppos[j - 1]];
                    else if (nz > 0) v_prev = 0.f;
                    else break;
                    if (vals[b] <= v_prev + tol) continue;
                    const int nl = m - nr;
                    if (nr < min_leaf) continue;
                    if (nl < min_leaf) break;
                    const double wl = wt - wr;
                    if (wr < mwl) continue;
                    if (wl < mwl) break;
                    const double sl0 = tot0 - sr0;
                    const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
                    if (sc > fbest) { fbest = sc; fbest_nl = nl; fbest_thr = double(v_prev) / 2. + double(vals[b]) / 2.; }
                }
            }
            if (fbest_nl >= 0) best = {fbest, f, fbest_thr, fbest_nl > m - fbest_nl, fbest_nl, 0};
            return true;
        };

        std::int32_t* features = ws_.features.data();
        std::int32_t* constants = ws_.constant_features.data();
        if (p_.max_features >= d) {
            // Unbiased random-offset circular scan of non-known-constant features (1 rand_int/node!).
            const int n_rem = d - n_known;
            if (n_rem <= 0) return n_known;
            const int start = int(rand_int(0, n_rem));
            std::vector<std::uint8_t> is_c;
            std::uint8_t is_c_stack[1024];
            std::uint8_t* is_cp = (n_rem <= 1024) ? is_c_stack : (is_c.resize(std::size_t(n_rem)), is_c.data());
            int n_found = 0;
            for (int step = 0; step < n_rem; ++step) {
                const int off = (start + step < n_rem) ? (start + step) : (start + step - n_rem);
                const bool varies = eval_one(features[n_known + off]);
                is_cp[off] = varies ? 0u : 1u;
                n_found += varies ? 0 : 1;
            }
            if (n_found > 0) {
                int n_total = n_known;
                for (int off = 0; off < n_rem; ++off) {
                    if (is_cp[off]) {
                        std::swap(features[n_known + off], features[n_total]);
                        ++n_total;
                    }
                }
                std::memcpy(constants + n_known, features + n_known, sizeof(std::int32_t) * std::size_t(n_found));
                return n_total;
            }
            return n_known;
        }
        // Subsampled max_features < d: standard draw loop.
        int f_i = d, n_visited = 0, n_found = 0, n_drawn = 0, n_total = n_known;
        while (f_i > n_total && (n_visited < p_.max_features || n_visited <= n_found + n_drawn)) {
            ++n_visited;
            int f_j = int(rand_int(n_drawn, f_i - n_found));
            if (f_j < n_known) { std::swap(features[n_drawn], features[f_j]); ++n_drawn; continue; }
            f_j += n_found;
            const int f = features[f_j];
            if (!eval_one(f)) {
                std::swap(features[f_j], features[n_total]);
                ++n_found; ++n_total;
                continue;
            }
            --f_i;
            std::swap(features[f_i], features[f_j]);
        }
        std::memcpy(features, constants, sizeof(std::int32_t) * std::size_t(n_known));
        std::memcpy(constants + n_known, features + n_known, sizeof(std::int32_t) * std::size_t(n_found));
        return n_total;
    }

    // Small-node sparse active-feature fast path (approx_order, p_.max_features >= ds_.d):
    // loops ONLY over the features that actually have nonzeros in this node (skipping
    // hundreds of empty features with zero rand_int / constant-array churn!).
    int split_node_sparse_active(const Sample* src, int m, double wt, int n_known, int begin, Best& best) {
        const int n_act = ws_.n_active_feats;
        if (n_act == 0) return n_known;
        const std::int32_t* __restrict act = ws_.active_feats.data();
        const SpFeatSum* __restrict sfs = ws_.sp_feat.data();
        const float tol = ds_.tolerance();
        if (ds_.random_splitter && m == 2 && (unit_w_ || ws_.node_w[0] == ws_.node_w[1])) {
            // 1-draw m == 2 fast path for ET fast sparse: pick 1 random varying active feature!
            const int start = int(rand_int(0, n_act));
            for (int step = 0; step < n_act; ++step) {
                const int f = act[(start + step < n_act) ? (start + step) : (start + step - n_act)];
                const std::size_t fs = std::size_t(f);
                if (ds_.constant[fs]) continue;
                const SpFeatSum& sf = sfs[fs];
                const float lo = (sf.nnz < 2 && 0.f < sf.nz_lo) ? 0.f : sf.nz_lo;
                const float hi = (sf.nnz < 2 && 0.f > sf.nz_hi) ? 0.f : sf.nz_hi;
                if (hi <= lo + tol) continue;
                evaluate_random_sparse_fast(f, src, 2, wt, begin, best);
                if (best.feature >= 0) return n_known;
            }
            return n_known;
        }
        const int start = int(rand_int(0, n_act));
        if (ds_.random_splitter) {
            for (int step = 0; step < n_act; ++step) {
                const int k = (start + step < n_act) ? (start + step) : (start + step - n_act);
                evaluate_random_sparse_fast(act[k], src, m, wt, begin, best);
            }
        } else {
            for (int step = 0; step < n_act; ++step) {
                const int k = (start + step < n_act) ? (start + step) : (start + step - n_act);
                evaluate_sparse(act[k], src, m, wt, begin, best);
            }
        }
        return n_known;
    }

    // Feature-parallel presorted scan_list for single trees (tree_workers_ > 1).
    // Preserves 100% bit-exact sklearn RNG draws, tie-breaking, and pending_list_.
    // Returns n_total >= 0 if handled, or -1 to fall back to sequential split_node.
    int split_node_presort_parallel(const Sample* src, int m, double wt, int n_known, Best& best) {
        std::int32_t* features = ws_.features.data();
        std::int32_t* constants = ws_.constant_features.data();
        const int d = ds_.d;
        const float tol = ds_.tolerance();
        const bool allow_miss_par = ds_.order_free && !p_.legacy_splitter;
        for (int j = n_known; j < d; ++j) {
            const int f = features[j];
            const std::size_t fs = std::size_t(f);
            if (ds_.constant[fs]) {
                // A near-constant feature can still reorder the sample sums.
                if (!ds_.order_free && ds_.col_lo[fs] != ds_.col_hi[fs]) return -1;
                continue;
            }
            if (!ds_.listed[fs]) return -1;
            const int u = ds_.n_codes[fs];
            if (ds_.order_free && !(all_listed_ && ds_.approx_order() && !p_.legacy_splitter && ds_.outputs <= 8) &&
                u > 0 && std::size_t(u) * std::size_t(ds_.kt + 2) <= 4u * std::size_t(m))
                return -1;
            const VItem* seg = ws_.lists.data() + fs * std::size_t(list_n_) + node_begin_;
            if (!allow_miss_par && seg[m - 1].v != seg[m - 1].v) return -1;
        }
        int f_i = d;
        int n_visited = 0, n_found = 0, n_drawn = 0;
        int n_total = n_known;
        std::vector<int> drawn;
        drawn.reserve(std::size_t(std::min(p_.max_features, d - n_known)));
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
            const std::size_t fs = std::size_t(f);
            bool varies = false;
            if (!ds_.constant[fs]) {
                VItem* seg = ws_.lists.data() + fs * std::size_t(list_n_) + node_begin_;
                // Resolve the order of tied rows serially, even in a locally
                // constant feature. The score scans below are independent.
                if (!list_order(f)) {
                    order_tied_list(f, src, seg, m);
                    // Parallel scans need separate, stable storage for each column.
                    std::memcpy(seg, ws_.items.data(), std::size_t(m) * sizeof(VItem));
                }
                pending_list_ = f;
                if (seg[m - 1].v == seg[m - 1].v) varies = seg[m - 1].v > seg[0].v + tol;
                else varies = (seg[0].v == seg[0].v);  // at least one non-missing value
            }
            if (!varies) {
                std::swap(features[f_j], features[n_total]);
                ++n_found;
                ++n_total;
                continue;
            }
            drawn.push_back(f);
            --f_i;
            std::swap(features[f_i], features[f_j]);
        }
        std::memcpy(features, constants, sizeof(std::int32_t) * std::size_t(n_known));
        std::memcpy(constants + n_known, features + n_known, sizeof(std::int32_t) * std::size_t(n_found));

        if (!drawn.empty()) {
            std::vector<Best> cands(drawn.size());
            parallel_for(drawn.size(), tree_workers_, double(drawn.size()) * double(m) * 6., [&](std::size_t idx) {
                const int f = drawn[idx];
                const VItem* seg = ws_.lists.data() + std::size_t(f) * std::size_t(list_n_) + node_begin_;
                Best local;
                if (seg[m - 1].v == seg[m - 1].v) {
                    switch (ds_.outputs) {
                        case 1: scan_list<1>(f, seg, m, wt, local); break;
                        case 2: scan_list<2>(f, seg, m, wt, local); break;
                        case 3: scan_list<3>(f, seg, m, wt, local); break;
                        default: scan_list<0>(f, seg, m, wt, local); break;
                    }
                } else {
                    switch (ds_.outputs) {
                        case 1: scan_list_missing_order_free<1>(f, seg, m, wt, local); break;
                        case 2: scan_list_missing_order_free<2>(f, seg, m, wt, local); break;
                        case 3: scan_list_missing_order_free<3>(f, seg, m, wt, local); break;
                        default: scan_list_missing_order_free<0>(f, seg, m, wt, local); break;
                    }
                }
                cands[idx] = local;
            });
            for (const Best& c : cands) {
                if (c.proxy > best.proxy) best = c;
            }
        }
        return n_total;
    }

#if defined(__aarch64__)
    // 100% bit-exact 4-wide NEON presorted scan for m > 256 tie-free NaN-free exact-parity nodes.
    // Overlaps 4 independent L2 tree_wy gathers and 4 FMA dependency chains simultaneously;
    // falls back per-lane to exact scan_list<1> if any close-gap (v[p] <= v[p-1] + tol) is encountered.
    int split_node_presort_exact4(int m, double wt, int n_known, Best& best) {
        std::int32_t* features = ws_.features.data();
        std::int32_t* constants = ws_.constant_features.data();
        const int d = ds_.d;
        const float tol = ds_.tolerance();
        for (int j = n_known; j < d; ++j) {
            const int f = features[j];
            const std::size_t fs = std::size_t(f);
            if (ds_.constant[fs]) {
                // The exact splitter still sorts a column that varies within the
                // tolerance. Skipping it can change the order of the child sums.
                if (!ds_.order_free && ds_.col_lo[fs] != ds_.col_hi[fs]) return -1;
                continue;
            }
            if (!list_order(f)) return -1;
        }
        const double tot0 = ws_.t[0];
        const double mu0 = tot0 / wt;
        const double base_p = (tot0 * tot0) / wt;
        if (!(wt < 1e100) || !std::isfinite(base_p)) return -1;

        int f_i = d;
        int n_visited = 0, n_found = 0, n_drawn = 0;
        int n_total = n_known;
        int last_listed = pending_list_;
        int step_f_stack[256];
        std::vector<int> step_f_vec;
        const int max_k = std::min(p_.max_features, d - n_known);
        int* __restrict step_f = (max_k <= 256)
            ? step_f_stack : (step_f_vec.resize(std::size_t(max_k)), step_f_vec.data());
        int K = 0;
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
            const std::size_t fs = std::size_t(f);
            if (ds_.listed[fs]) last_listed = f;
            bool varies = false;
            if (!ds_.constant[fs]) {
                const VItem* seg = ws_.lists.data() + fs * std::size_t(list_n_) + node_begin_;
                varies = (seg[m - 1].v > seg[0].v + tol);
            }
            if (!varies) {
                std::swap(features[f_j], features[n_total]);
                ++n_found;
                ++n_total;
                continue;
            }
            step_f[K++] = f;
            --f_i;
            std::swap(features[f_i], features[f_j]);
        }
        pending_list_ = last_listed;
        std::memcpy(features, constants, sizeof(std::int32_t) * std::size_t(n_known));
        std::memcpy(constants + n_known, features + n_known, sizeof(std::int32_t) * std::size_t(n_found));

        auto calc_safe_gain = [&](double bp) noexcept -> double {
            if (!(bp < 1e100)) return -1.;
            const double g = (bp - base_p) - 1e-10 * (std::abs(bp) + std::abs(base_p) + 1.0);
            return (g > 1e-100) ? (g / wt) : -1.;
        };

        const VItem* __restrict lists_base = ws_.lists.data();
        const std::size_t ln_sz = std::size_t(list_n_);
        const double* __restrict y = ds_.target;
        const TreeWY* __restrict twy = tree_wy_ptr_;
        const float64x2_t vwt = vdupq_n_f64(wt);
        const float64x2_t vmu = vdupq_n_f64(mu0);
        double safe_gain = calc_safe_gain(best.proxy);

        int t = 0;
        for (; t + 3 < K; t += 4) {
            const VItem* __restrict seg0 = lists_base + std::size_t(step_f[t]) * ln_sz + node_begin_;
            const VItem* __restrict seg1 = lists_base + std::size_t(step_f[t + 1]) * ln_sz + node_begin_;
            const VItem* __restrict seg2 = lists_base + std::size_t(step_f[t + 2]) * ln_sz + node_begin_;
            const VItem* __restrict seg3 = lists_base + std::size_t(step_f[t + 3]) * ln_sz + node_begin_;
            const VItem* seg_p[4] = {seg0, seg1, seg2, seg3};
            double bp[4] = {best.proxy, best.proxy, best.proxy, best.proxy};
            int loc[4] = {-1, -1, -1, -1};
            alignas(16) double sg_arr[4] = {safe_gain, safe_gain, safe_gain, safe_gain};
            float64x2_t vsg01 = vdupq_n_f64(safe_gain);
            float64x2_t vsg23 = vdupq_n_f64(safe_gain);
            float64x2_t vsl01 = vdupq_n_f64(0.), vsl23 = vdupq_n_f64(0.);
            float pv0 = seg0[0].v, pv1 = seg1[0].v, pv2 = seg2[0].v, pv3 = seg3[0].v;
            unsigned bounced = 0u;

            if (unit_w_) {
                double wl = 0.;
                for (int p = 1; p < m; ++p) {
                    const float cv0 = seg0[p].v, cv1 = seg1[p].v, cv2 = seg2[p].v, cv3 = seg3[p].v;
                    if (__builtin_expect((cv0 <= pv0 + tol) | (cv1 <= pv1 + tol) |
                                         (cv2 <= pv2 + tol) | (cv3 <= pv3 + tol), 0)) {
                        if (cv0 <= pv0 + tol) bounced |= 1u;
                        if (cv1 <= pv1 + tol) bounced |= 2u;
                        if (cv2 <= pv2 + tol) bounced |= 4u;
                        if (cv3 <= pv3 + tol) bounced |= 8u;
                        if (bounced == 15u) break;
                    }
                    pv0 = cv0; pv1 = cv1; pv2 = cv2; pv3 = cv3;
                    const float64x2_t vy01 = {y[seg0[p - 1].pos], y[seg1[p - 1].pos]};
                    const float64x2_t vy23 = {y[seg2[p - 1].pos], y[seg3[p - 1].pos]};
                    vsl01 = vaddq_f64(vsl01, vy01);
                    vsl23 = vaddq_f64(vsl23, vy23);
                    wl += 1.;
                    const double wr = wt - wl;
                    const float64x2_t vwl_s = vdupq_n_f64(wl);
                    const float64x2_t vww = vdupq_n_f64(wl * wr);
                    const float64x2_t vd01 = vfmsq_f64(vsl01, vwl_s, vmu);
                    const float64x2_t vd23 = vfmsq_f64(vsl23, vwl_s, vmu);
                    const uint64x2_t ok01 = vcleq_f64(vmulq_f64(vd01, vd01), vmulq_f64(vsg01, vww));
                    const uint64x2_t ok23 = vcleq_f64(vmulq_f64(vd23, vd23), vmulq_f64(vsg23, vww));
                    const uint64x2_t ok_all = vandq_u64(ok01, ok23);
                    if (__builtin_expect(vminvq_u32(vreinterpretq_u32_u64(ok_all)) == 0u, 0)) {
                        alignas(16) double sl_v[4];
                        vst1q_f64(sl_v, vsl01); vst1q_f64(sl_v + 2, vsl23);
                        const std::uint64_t m_arr[4] = {
                            vgetq_lane_u64(ok01, 0), vgetq_lane_u64(ok01, 1),
                            vgetq_lane_u64(ok23, 0), vgetq_lane_u64(ok23, 1)
                        };
                        bool upd = false;
                        for (int ln = 0; ln < 4; ++ln) {
                            if (m_arr[ln] == 0u && !(bounced & (1u << ln))) {
                                const double s = sl_v[ln], sr = tot0 - s;
                                const double sc = (s * s) / wl + (sr * sr) / wr;
                                if (sc > bp[ln]) { bp[ln] = sc; loc[ln] = p; upd = true; }
                            }
                        }
                        if (upd) {
                            double rm = bp[0];
                            sg_arr[0] = calc_safe_gain(rm);
                            for (int ln = 1; ln < 4; ++ln) {
                                if (bp[ln] > rm) rm = bp[ln];
                                sg_arr[ln] = calc_safe_gain(rm);
                            }
                            vsg01 = vld1q_f64(sg_arr);
                            vsg23 = vld1q_f64(sg_arr + 2);
                        }
                    }
                }
            } else {
                float64x2_t vwl01 = vdupq_n_f64(0.), vwl23 = vdupq_n_f64(0.);
                for (int p = 1; p < m; ++p) {
                    const float cv0 = seg0[p].v, cv1 = seg1[p].v, cv2 = seg2[p].v, cv3 = seg3[p].v;
                    if (__builtin_expect((cv0 <= pv0 + tol) | (cv1 <= pv1 + tol) |
                                         (cv2 <= pv2 + tol) | (cv3 <= pv3 + tol), 0)) {
                        if (cv0 <= pv0 + tol) bounced |= 1u;
                        if (cv1 <= pv1 + tol) bounced |= 2u;
                        if (cv2 <= pv2 + tol) bounced |= 4u;
                        if (cv3 <= pv3 + tol) bounced |= 8u;
                        if (bounced == 15u) break;
                    }
                    pv0 = cv0; pv1 = cv1; pv2 = cv2; pv3 = cv3;
                    const float64x2_t q0 = vld1q_f64(&twy[seg0[p - 1].pos].w);
                    const float64x2_t q1 = vld1q_f64(&twy[seg1[p - 1].pos].w);
                    const float64x2_t q2 = vld1q_f64(&twy[seg2[p - 1].pos].w);
                    const float64x2_t q3 = vld1q_f64(&twy[seg3[p - 1].pos].w);
                    const float64x2_t vw01 = vuzp1q_f64(q0, q1);
                    const float64x2_t vy01 = vuzp2q_f64(q0, q1);
                    const float64x2_t vw23 = vuzp1q_f64(q2, q3);
                    const float64x2_t vy23 = vuzp2q_f64(q2, q3);
                    vsl01 = vfmaq_f64(vsl01, vw01, vy01);
                    vsl23 = vfmaq_f64(vsl23, vw23, vy23);
                    vwl01 = vaddq_f64(vwl01, vw01);
                    vwl23 = vaddq_f64(vwl23, vw23);
                    const float64x2_t vwr01 = vsubq_f64(vwt, vwl01);
                    const float64x2_t vwr23 = vsubq_f64(vwt, vwl23);
                    const float64x2_t vd01 = vfmsq_f64(vsl01, vwl01, vmu);
                    const float64x2_t vd23 = vfmsq_f64(vsl23, vwl23, vmu);
                    const uint64x2_t ok01 = vcleq_f64(vmulq_f64(vd01, vd01), vmulq_f64(vsg01, vmulq_f64(vwl01, vwr01)));
                    const uint64x2_t ok23 = vcleq_f64(vmulq_f64(vd23, vd23), vmulq_f64(vsg23, vmulq_f64(vwl23, vwr23)));
                    const uint64x2_t ok_all = vandq_u64(ok01, ok23);
                    if (__builtin_expect(vminvq_u32(vreinterpretq_u32_u64(ok_all)) == 0u, 0)) {
                        alignas(16) double sl_v[4], wl_v[4];
                        vst1q_f64(sl_v, vsl01); vst1q_f64(sl_v + 2, vsl23);
                        vst1q_f64(wl_v, vwl01); vst1q_f64(wl_v + 2, vwl23);
                        const std::uint64_t m_arr[4] = {
                            vgetq_lane_u64(ok01, 0), vgetq_lane_u64(ok01, 1),
                            vgetq_lane_u64(ok23, 0), vgetq_lane_u64(ok23, 1)
                        };
                        bool upd = false;
                        for (int ln = 0; ln < 4; ++ln) {
                            if (m_arr[ln] == 0u && !(bounced & (1u << ln))) {
                                const double s = sl_v[ln], w = wl_v[ln], wr = wt - w;
                                const double sr = tot0 - s;
                                const double sc = (s * s) / w + (sr * sr) / wr;
                                if (sc > bp[ln]) { bp[ln] = sc; loc[ln] = p; upd = true; }
                            }
                        }
                        if (upd) {
                            double rm = bp[0];
                            sg_arr[0] = calc_safe_gain(rm);
                            for (int ln = 1; ln < 4; ++ln) {
                                if (bp[ln] > rm) rm = bp[ln];
                                sg_arr[ln] = calc_safe_gain(rm);
                            }
                            vsg01 = vld1q_f64(sg_arr);
                            vsg23 = vld1q_f64(sg_arr + 2);
                        }
                    }
                }
            }
            // Exact sklearn order reduction (re-scanning any bounced close-gap lane faithfully).
            for (int ln = 0; ln < 4; ++ln) {
                if (__builtin_expect((bounced & (1u << ln)) != 0u, 0)) {
                    scan_list<1>(step_f[t + ln], seg_p[ln], m, wt, best);
                } else if (loc[ln] >= 0 && bp[ln] > best.proxy) {
                    const int p = loc[ln];
                    best.proxy = bp[ln];
                    best.feature = step_f[t + ln];
                    best.threshold = double(seg_p[ln][p - 1].v) / 2. + double(seg_p[ln][p].v) / 2.;
                    best.missing_left = p > m - p;
                    best.n_left = p;
                    best.n_missing = 0;
                }
            }
            safe_gain = calc_safe_gain(best.proxy);
        }
        for (; t < K; ++t) {
            const int f = step_f[t];
            const VItem* seg = lists_base + std::size_t(f) * ln_sz + node_begin_;
            scan_list<1>(f, seg, m, wt, best);
        }
        return n_total;
    }
#endif

    // Feature-parallel dense ExtraTrees split for single order-free trees (tree_workers_ > 1).
    // Preserves 100% exact sklearn RNG draws and feature tie-breaking order.
    int split_node_et_dense_parallel(int m, double wt, int n_known, Best& best) {
        std::int32_t* features = ws_.features.data();
        std::int32_t* constants = ws_.constant_features.data();
        const int d = ds_.d;
        const int n_rem = d - n_known;
        const float tol = ds_.tolerance();

        std::vector<int> rem_feats(static_cast<std::size_t>(n_rem));
        std::vector<int> slot_of(std::size_t(d), -1);
        bool any_coded = false, any_float = false;
        for (int j = 0; j < n_rem; ++j) {
            const int f = features[n_known + j];
            rem_feats[std::size_t(j)] = f;
            slot_of[std::size_t(f)] = j;
            if (!ds_.constant[std::size_t(f)]) {
                if (ds_.code_off[std::size_t(f)] != kNotCoded) any_coded = true;
                else any_float = true;
            }
        }
        if (!cur_is_root_) {
            const std::size_t need = std::size_t(n_rem) * std::size_t(m);
            if (any_float && ws_.par_vals.size() < need) ws_.par_vals.resize(need);
            if (any_coded && ws_.par_bytes.size() < need) ws_.par_bytes.resize(need);
        }

        std::vector<float> lo_a(static_cast<std::size_t>(n_rem)), hi_a(static_cast<std::size_t>(n_rem));
        std::vector<int> nm_a(std::size_t(n_rem), 0);
        std::vector<std::uint8_t> varies_a(std::size_t(n_rem), 0u);
        const std::int32_t* nr = ws_.node_rows.data();

        // Pass 1: Parallel gather + [lo, hi, nm] (or O(1) lookup at identity root).
        if (cur_is_root_) {
            for (int j = 0; j < n_rem; ++j) {
                const std::size_t fs = std::size_t(rem_feats[std::size_t(j)]);
                if (ds_.constant[fs]) continue;
                const float lo = ds_.col_lo[fs], hi = ds_.col_hi[fs];
                const int nm = ds_.col_nm[fs];
                lo_a[std::size_t(j)] = lo;
                hi_a[std::size_t(j)] = hi;
                nm_a[std::size_t(j)] = nm;
                varies_a[std::size_t(j)] =
                    !(nm == m || ((nm == 0 || ds_.legacy_zero_tolerance) && hi <= lo + tol)) ? 1u : 0u;
            }
        } else {
            parallel_for(std::size_t(n_rem), tree_workers_, double(n_rem) * double(m) * 3., [&](std::size_t j) {
                const int f = rem_feats[j];
                const std::size_t fs = std::size_t(f);
                if (ds_.constant[fs]) return;
                float lo, hi;
                int nm;
                if (ds_.code_off[fs] != kNotCoded) {
                    const std::uint8_t* code = ds_.codes.data() + ds_.code_off[fs];
                    const float* vals = ds_.code_vals.data() + fs * 256u;
                    std::uint8_t* dst_b = ws_.par_bytes.data() + j * std::size_t(m);
                    std::uint8_t lo_c = 255u, hi_c = 0u;
                    nm = ds_.has_nan[fs]
                             ? gather_min_max_u8<true>(code, [nr](int i) noexcept { return nr[i]; }, dst_b, m, lo_c, hi_c)
                             : gather_min_max_u8<false>(code, [nr](int i) noexcept { return nr[i]; }, dst_b, m, lo_c, hi_c);
                    lo = (nm == m) ? std::numeric_limits<float>::infinity() : vals[lo_c];
                    hi = (nm == m) ? -std::numeric_limits<float>::infinity() : vals[hi_c];
                } else {
                    float* dst_v = ws_.par_vals.data() + j * std::size_t(m);
                    nm = gather_min_max_rows(ds_.col(f), nr, dst_v, m, lo, hi);
                }
                lo_a[j] = lo;
                hi_a[j] = hi;
                nm_a[j] = nm;
                varies_a[j] = !(nm == m || ((nm == 0 || ds_.legacy_zero_tolerance) && hi <= lo + tol)) ? 1u : 0u;
            });
        }

        // Pass 2: Sequential exact sklearn RNG draws (< 1 us).
        struct ETTask {
            int f;
            int slot;
            double thr;
            bool ml;
            int nm;
        };
        std::vector<ETTask> tasks;
        tasks.reserve(std::size_t(n_rem));
        int f_i = d;
        int n_visited = 0, n_found = 0, n_drawn = 0;
        int n_total = n_known;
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
            const int sl = slot_of[std::size_t(f)];
            if (!varies_a[std::size_t(sl)]) {
                std::swap(features[f_j], features[n_total]);
                ++n_found;
                ++n_total;
                continue;
            }
            const double thr = random_threshold(lo_a[std::size_t(sl)], hi_a[std::size_t(sl)]);
            const int nm = nm_a[std::size_t(sl)];
            const bool ml = nm != 0 && rand_int(0, 2) != 0;
            tasks.push_back({f, sl, thr, ml, nm});
            --f_i;
            std::swap(features[f_i], features[f_j]);
        }
        std::memcpy(features, constants, sizeof(std::int32_t) * std::size_t(n_known));
        std::memcpy(constants + n_known, features + n_known, sizeof(std::int32_t) * std::size_t(n_found));

        // Pass 3: Parallel node_left scoring across all cores.
        if (!tasks.empty()) {
            std::vector<Best> cands(tasks.size());
            const int min_leaf = p_.min_leaf;
            const double mwl = p_.min_weight_leaf;
            parallel_for(tasks.size(), tree_workers_, double(tasks.size()) * double(m) * 4., [&](std::size_t ti) {
                const ETTask& tk = tasks[ti];
                const std::size_t fs = std::size_t(tk.f);
                double sl[kRegisterOutputs];
                double wl = 0.;
                int nl = 0;
                if (ds_.code_off[fs] != kNotCoded) {
                    const int u = ds_.n_codes[fs];
                    const float* vals = ds_.code_vals.data() + fs * 256u;
                    int c_lo = 0, c_hi = u - 1;
                    while (c_lo < c_hi) {
                        const int mid = (c_lo + c_hi + 1) >> 1;
                        if (double(vals[mid]) <= tk.thr) c_lo = mid;
                        else c_hi = mid - 1;
                    }
                    const std::uint8_t* bv = cur_is_root_ ? (ds_.codes.data() + ds_.code_off[fs])
                                                          : (ws_.par_bytes.data() + std::size_t(tk.slot) * std::size_t(m));
                    nl = node_left_u8(bv, m, std::uint8_t(c_lo), tk.ml, sl, wl);
                } else {
                    const float* vp = cur_is_root_ ? ds_.col(tk.f)
                                                   : (ws_.par_vals.data() + std::size_t(tk.slot) * std::size_t(m));
                    nl = node_left(vp, m, tk.thr, tk.ml, sl, wl);
                }
                if (nl < min_leaf || m - nl < min_leaf) return;
                const double wr = wt - wl;
                if (wl < mwl || wr < mwl) return;
                const double sc = Criterion::mse_proxy(sl, ws_.t.data(), wl, wr, ds_.outputs, ds_.exact_parity);
                cands[ti] = {sc, tk.f, tk.thr, tk.nm ? tk.ml : nl > m - nl, nl, tk.nm};
            });
            for (const Best& c : cands) {
                if (c.proxy > best.proxy) best = c;
            }
        }
        return n_total;
    }

    // Thread-safe evaluation of one low-cardinality positive sparse feature (u <= 32 distinct values)
    // using an O(nnz) stack histogram (zero copying, zero sorting!).
    void eval_sparse_u16_hist(int f, const SpFeatSum& sf, int m, double wt, Best& out) const noexcept {
        const std::size_t fs = std::size_t(f);
        const int u = int(ds_.sp_n_vals[fs]);
        const float* __restrict vals = ds_.sp_vals.data() + fs * std::size_t(Dataset::kSpMaxVals);
        const SpListNode* __restrict nodes = ws_.list_nodes.data();
        const double* __restrict wy = ws_.node_wy.data();
        const double* __restrict w = ws_.node_w.data();
        double hw[32] = {}, hwy[32] = {};
        int hn[32] = {};
        for (std::int32_t e = sf.head; e >= 0; ) {
            const SpListNode nd = nodes[e];
            e = nd.next;
            const float v = nd.v;
            int b = 0;
            b += (v > vals[b + 15]) ? 16 : 0;
            b += (v > vals[b + 7]) ? 8 : 0;
            b += (v > vals[b + 3]) ? 4 : 0;
            b += (v > vals[b + 1]) ? 2 : 0;
            b += (v > vals[b]) ? 1 : 0;
            hw[b] += w[nd.pos];
            hwy[b] += wy[nd.pos];
            ++hn[b];
        }
        int present[32];
        int np = 0;
        for (int b = 0; b < u; ++b)
            if (hn[b] > 0) present[np++] = b;
        const int nz = m - sf.nnz;
        const float tol = ds_.tolerance();
        const int min_leaf = p_.min_leaf;
        const double mwl = p_.min_weight_leaf;
        const double tot0 = ws_.t[0];
        double fbest = -std::numeric_limits<double>::infinity();
        int fbest_nl = INT_MAX;
        double fbest_thr = 0.;
        double sr0 = 0., wr = 0.;
        int nr = 0;
        for (int j = np - 1; j >= 0; --j) {
            const int b = present[j];
            sr0 += hwy[b];
            wr += hw[b];
            nr += hn[b];
            float v_prev;
            if (j > 0) v_prev = vals[present[j - 1]];
            else if (nz > 0) v_prev = 0.f;
            else break;
            if (vals[b] <= v_prev + tol) continue;
            const int nl = m - nr;
            if (nr < min_leaf) continue;
            if (nl < min_leaf) break;
            if (wr < mwl) continue;
            const double wl = wt - wr;
            if (wl < mwl) break;
            const double sl0 = tot0 - sr0;
            const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
            if (sc > fbest || (sc == fbest && nl < fbest_nl)) {
                fbest = sc;
                fbest_nl = nl;
                fbest_thr = double(v_prev) / 2. + double(vals[b]) / 2.;
            }
        }
        if (fbest > out.proxy) {
            out = {fbest, f, fbest_thr, fbest_nl > m - fbest_nl, fbest_nl, 0};
        }
    }

    // Feature-parallel sparse RF & ET split for single order-free trees (tree_workers_ > 1).
    int split_node_sparse_parallel(int m, double wt, int n_known, Best& best) {
        std::int32_t* features = ws_.features.data();
        std::int32_t* constants = ws_.constant_features.data();
        const int d = ds_.d;
        const float tol = ds_.tolerance();
        const std::uint32_t ep = ws_.epoch;
        const SpFeatSum* __restrict sfs = ws_.sp_feat.data();
        const bool is_et = ds_.random_splitter;

        struct SpTask {
            int f;
            double thr;
        };
        std::vector<SpTask> tasks;
        tasks.reserve(std::size_t(std::min(p_.max_features, d - n_known)));

        int f_i = d;
        int n_visited = 0, n_found = 0, n_drawn = 0;
        int n_total = n_known;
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
            const std::size_t fs = std::size_t(f);
            bool varies = false;
            float lo = 0.f, hi = 0.f;
            if (!ds_.constant[fs] && sfs[fs].stamp == ep) {
                const SpFeatSum& sf = sfs[fs];
                lo = (sf.nnz < m && 0.f < sf.nz_lo) ? 0.f : sf.nz_lo;
                hi = (sf.nnz < m && 0.f > sf.nz_hi) ? 0.f : sf.nz_hi;
                varies = hi > lo + tol;
            }
            if (!varies) {
                std::swap(features[f_j], features[n_total]);
                ++n_found;
                ++n_total;
                continue;
            }
            const double thr = is_et ? random_threshold(lo, hi) : 0.;
            tasks.push_back({f, thr});
            --f_i;
            std::swap(features[f_i], features[f_j]);
        }
        std::memcpy(features, constants, sizeof(std::int32_t) * std::size_t(n_known));
        std::memcpy(constants + n_known, features + n_known, sizeof(std::int32_t) * std::size_t(n_found));

        if (!tasks.empty()) {
            std::vector<Best> cands(tasks.size());
            const SpListNode* __restrict nodes = ws_.list_nodes.data();
            const double* __restrict wy = ws_.node_wy.data();
            const double* __restrict w = ws_.node_w.data();
            const double tot0 = ws_.t[0];
            const int min_leaf = p_.min_leaf;
            const double mwl = p_.min_weight_leaf;
            const int eff_w = tasks.size() >= 16u ? tree_workers_ : 1;
            parallel_for(tasks.size(), eff_w, double(tasks.size()) * 120., [&](std::size_t ti) {
                const int f = tasks[ti].f;
                const std::size_t fs = std::size_t(f);
                const SpFeatSum& sf = sfs[fs];
                Best local;
                if (is_et) {
                    const double threshold = tasks[ti].thr;
                    if (threshold >= 0.) {
                        int nr = 0;
                        double sr0 = 0., wr = 0.;
                        if (double(sf.nz_lo) > threshold) {
                            nr = sf.nnz; wr = sf.sum_w; sr0 = sf.sum_wy;
                        } else {
                            for (std::int32_t e = sf.head; e >= 0; ) {
                                const SpListNode nd = nodes[e];
                                e = nd.next;
                                if (double(nd.v) > threshold) { sr0 += wy[nd.pos]; wr += w[nd.pos]; ++nr; }
                            }
                        }
                        const int nl = m - nr;
                        const double wl = wt - wr;
                        if (nl >= min_leaf && nr >= min_leaf && wl >= mwl && wr >= mwl) {
                            const double sl0 = tot0 - sr0;
                            local = {(sl0 * sl0) / wl + (sr0 * sr0) / wr, f, threshold, nl > nr, nl, 0};
                        }
                    } else {
                        int nl = 0;
                        double sl0 = 0., wl = 0.;
                        if (double(sf.nz_hi) <= threshold) {
                            nl = sf.nnz; wl = sf.sum_w; sl0 = sf.sum_wy;
                        } else {
                            for (std::int32_t e = sf.head; e >= 0; ) {
                                const SpListNode nd = nodes[e];
                                e = nd.next;
                                if (double(nd.v) <= threshold) { sl0 += wy[nd.pos]; wl += w[nd.pos]; ++nl; }
                            }
                        }
                        const double wr = wt - wl;
                        if (nl >= min_leaf && m - nl >= min_leaf && wl >= mwl && wr >= mwl) {
                            const double sr0 = tot0 - sl0;
                            local = {(sl0 * sl0) / wl + (sr0 * sr0) / wr, f, threshold, nl > m - nl, nl, 0};
                        }
                    }
                    cands[ti] = local;
                    return;
                }
                // RF sparse task:
                if (sf.nz_lo == sf.nz_hi) {
                    const int nl = (sf.nz_lo > 0.f) ? (m - sf.nnz) : sf.nnz;
                    const int nr = m - nl;
                    if (nl >= min_leaf && nr >= min_leaf) {
                        const double wl = (sf.nz_lo > 0.f) ? (wt - sf.sum_w) : sf.sum_w;
                        const double wr = wt - wl;
                        if (wl >= mwl && wr >= mwl) {
                            const double sl0 = (sf.nz_lo > 0.f) ? (tot0 - sf.sum_wy) : sf.sum_wy;
                            const double sr0 = tot0 - sl0;
                            local = {(sl0 * sl0) / wl + (sr0 * sr0) / wr, f, double(sf.nz_lo) * 0.5, nl > nr, nl, 0};
                        }
                    }
                    cands[ti] = local;
                    return;
                }
                if (sf.nz_lo > 0.f && ds_.sp_n_vals[fs] > 0 && sf.nnz >= 6) {
                    eval_sparse_u16_hist(f, sf, m, wt, local);
                    cands[ti] = local;
                    return;
                }
                // General thread-local sparse sort & scan.
                std::vector<VItem> lneg, lpos, ltmp;
                if (sf.nz_lo > 0.f) lpos.reserve(std::size_t(sf.nnz));
                for (std::int32_t e = sf.head; e >= 0; ) {
                    const SpListNode nd = nodes[e];
                    e = nd.next;
                    if (nd.v > 0.f) lpos.push_back({nd.v, nd.pos});
                    else lneg.push_back({nd.v, nd.pos});
                }
                const int nneg = int(lneg.size()), npos = int(lpos.size()), nz = m - nneg - npos;
                if (std::max(nneg, npos) > 384) ltmp.resize(std::size_t(std::max(nneg, npos)));
                if (nneg > 1) sort_vitems(lneg.data(), ltmp.data(), nneg);
                if (npos > 1) sort_vitems(lpos.data(), ltmp.data(), npos);
                double fbest = -std::numeric_limits<double>::infinity();
                int fbest_nl = INT_MAX;
                double fbest_thr = 0.;
                if (nneg > 0) {
                    double sl0 = 0., wl = 0.;
                    for (int j = 0; j < nneg; ++j) {
                        const std::size_t q = std::size_t(lneg[std::size_t(j)].pos);
                        sl0 += wy[q]; wl += w[q];
                        const int nl = j + 1;
                        float v_next = (j + 1 < nneg) ? lneg[std::size_t(j + 1)].v : (nz > 0 ? 0.f : (npos > 0 ? lpos[0].v : -1.f));
                        if (j + 1 == nneg && nz == 0 && npos == 0) break;
                        if (v_next <= lneg[std::size_t(j)].v + tol) continue;
                        if (nl < min_leaf) continue;
                        if (m - nl < min_leaf) break;
                        if (wl < mwl) continue;
                        const double wr = wt - wl;
                        if (wr < mwl) break;
                        const double sr0 = tot0 - sl0;
                        const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
                        if (sc > fbest || (sc == fbest && nl < fbest_nl)) {
                            fbest = sc; fbest_nl = nl;
                            fbest_thr = double(lneg[std::size_t(j)].v) / 2. + double(v_next) / 2.;
                        }
                    }
                }
                if (npos > 0) {
                    double sr0 = 0., wr = 0.;
                    int nr = 0;
                    for (int j = npos - 1; j >= 0; --j) {
                        const std::size_t q = std::size_t(lpos[std::size_t(j)].pos);
                        sr0 += wy[q]; wr += w[q]; ++nr;
                        float v_prev = (j > 0) ? lpos[std::size_t(j - 1)].v : (nz > 0 ? 0.f : -1.f);
                        if (j == 0 && nz == 0) break;
                        if (lpos[std::size_t(j)].v <= v_prev + tol) continue;
                        const int nl = m - nr;
                        if (nr < min_leaf) continue;
                        if (nl < min_leaf) break;
                        if (wr < mwl) continue;
                        const double wl = wt - wr;
                        if (wl < mwl) break;
                        const double sl0 = tot0 - sr0;
                        const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
                        if (sc > fbest || (sc == fbest && nl < fbest_nl)) {
                            fbest = sc; fbest_nl = nl;
                            fbest_thr = double(v_prev) / 2. + double(lpos[std::size_t(j)].v) / 2.;
                        }
                    }
                }
                if (fbest > local.proxy) local = {fbest, f, fbest_thr, fbest_nl > m - fbest_nl, fbest_nl, 0};
                cands[ti] = local;
            });
            for (const Best& c : cands) {
                if (c.proxy > best.proxy) best = c;
            }
        }
        return n_total;
    }

    // Both splitters use the same feature permutation and constant bookkeeping.
    int split_node(Sample* src, const std::int32_t* rows, int m, double wt, int n_known, int begin, Best& best) {
        set_margin(wt);
        m2_active_ = false;
        m8_exact_active_ = false;
        et_tile_active_ = false;
        if (tree_workers_ > 1) {
            if (presort_ && !ds_.random_splitter && ds_.outputs <= 8 &&
                (ds_.d - n_known) >= 4 && std::int64_t(m) * std::int64_t(ds_.d - n_known) >= 32768) {
                int res = split_node_presort_parallel(src, m, wt, n_known, best);
                if (res >= 0) return res;
            }
            if (ds_.random_splitter && node_sums_ && !ds_.sparse && !use_qhist_ && !ds_.bins.qcol &&
                !(p_.legacy_splitter && ds_.any_nan) && ds_.outputs <= kRegisterOutputs &&
                p_.max_features >= ds_.d && (ds_.d - n_known) >= 4 &&
                std::int64_t(m) * std::int64_t(ds_.d - n_known) >= 32768) {
                return split_node_et_dense_parallel(m, wt, n_known, best);
            }
        }
#if defined(__aarch64__)
        // 4-wide NEON exact-parity presorted scan for m > 256 tie-free nodes (overlaps 4 L2 gathers + 4 FMA pipes!).
        if (presort_ && !ds_.random_splitter && !ds_.order_free && !p_.legacy_splitter &&
            ds_.outputs == 1 && !ds_.any_nan && m > 256 && p_.min_leaf == 1 && p_.min_weight_leaf == 0. &&
            (unit_w_ || packed_reg_) && (ds_.d - n_known) >= 4) {
            int res = split_node_presort_exact4(m, wt, n_known, best);
            if (res >= 0) return res;
        }
        // Unit-weight rows need only their global row ID to recover all
        // targets. Leave up to eight rows to the small-node splitter.
        if (ds_.random_splitter && faithful_ && reg_ && unit_w_ && !ds_.sparse && ds_.rowx != nullptr &&
            !p_.legacy_splitter && !ds_.any_nan && (ds_.outputs == 2 || ds_.outputs == 3) &&
            m >= 9 && ds_.d <= 24 && p_.max_features * 2 >= ds_.d) {
            const bool narrow = ds_.d <= 16 && ds_.n <= 65536;
            const int res = ds_.outputs == 2
                                ? (narrow ? split_node_et_exact_bitpar<16, 2, true>(src, m, wt, n_known, best)
                                          : split_node_et_exact_bitpar<24, 2>(src, m, wt, n_known, best))
                                : (narrow ? split_node_et_exact_bitpar<16, 3, true>(src, m, wt, n_known, best)
                                          : split_node_et_exact_bitpar<24, 3>(src, m, wt, n_known, best));
            if (res >= 0) return res;
        }
        // Pack exact Extra Trees decisions in draw order, 32 thresholds per pass.
        // On wide inputs with a byte code for every entry, scanning those
        // codes costs less than gathering the full float rows twice.
        if (ds_.random_splitter && faithful_ && packed_reg_ && !ds_.sparse && ds_.rowx != nullptr &&
            !p_.legacy_splitter && !ds_.any_nan && ds_.outputs == 1 && m > 256 && ds_.d <= 64 &&
            (ds_.d <= 24 || ds_.codes.size() < std::size_t(ds_.n) * ds_.d) &&
            p_.max_features * 2 >= ds_.d) {
            int res = ds_.d <= 16 && m <= 65536 ? split_node_et_exact_bitpar<16, 1, true>(src, m, wt, n_known, best)
                      : ds_.d <= 24           ? split_node_et_exact_bitpar<24>(src, m, wt, n_known, best)
                                              : split_node_et_exact_bitpar<64>(src, m, wt, n_known, best);
            if (res >= 0) return res;
        }
#endif
        // Unbiased random-offset circular presort scan for approx_order RF (1 rand_int/node!).
        if (presort_ && all_listed_ && ds_.approx_order() && !ds_.random_splitter && p_.max_features >= ds_.d &&
            !p_.legacy_splitter && ds_.outputs <= kRegisterOutputs) {
            std::int32_t* features = ws_.features.data();
            std::int32_t* constants = ws_.constant_features.data();
            const int n_rem = ds_.d - n_known;
            if (n_rem <= 0) return n_known;
            const int start = int(rand_int(0, n_rem));
            std::uint8_t is_c_stack[1024];
            std::vector<std::uint8_t> is_c_vec;
            std::uint8_t* is_cp = (n_rem <= 1024) ? is_c_stack : (is_c_vec.resize(std::size_t(n_rem)), is_c_vec.data());
            int n_found = 0;
            for (int step = 0; step < n_rem; ++step) {
                const int off = (start + step < n_rem) ? (start + step) : (start + step - n_rem);
                const bool varies = evaluate(features[n_known + off], src, m, wt, begin, best);
                is_cp[off] = varies ? 0u : 1u;
                n_found += varies ? 0 : 1;
            }
            if (n_found > 0) {
                int n_total = n_known;
                for (int off = 0; off < n_rem; ++off) {
                    if (is_cp[off]) {
                        std::swap(features[n_known + off], features[n_total]);
                        ++n_total;
                    }
                }
                std::memcpy(constants + n_known, features + n_known, sizeof(std::int32_t) * std::size_t(n_found));
                return n_total;
            }
            return n_known;
        }
        if (m == 2 && reg_ && ds_.outputs <= kRegisterOutputs && !ds_.sparse && ds_.rowx != nullptr &&
            (ds_.random_splitter || (ds_.keeps_order() && !ds_.any_nan))) {
            // Precompute the two possible m==2 scores and row-major pointers ONCE per node
            // so the feature loop does zero fdivs and hits only 2-4 L1 cache lines.
            m2_active_ = true;
            m2_row0_ = src[0].row;
            const std::size_t d_sz = std::size_t(ds_.d);
            m2_rx_[0] = ds_.rowx + std::size_t(src[0].row) * d_sz;
            m2_rx_[1] = ds_.rowx + std::size_t(src[1].row) * d_sz;
            const int outs = ds_.outputs;
            for (int k = 0; k < 2; ++k) {
                double wl;
                double s_arr[kRegisterOutputs];
                if (node_sums_) {
                    wl = ws_.node_w[std::size_t(k)];
                    for (int o = 0; o < outs; ++o) s_arr[o] = ws_.node_wy[std::size_t(2 * o + k)];
                } else if (packed_reg_) {
                    wl = double(src[k].y);
                    s_arr[0] = std::fma(wl, src[k].w, 0.);
                } else {
                    wl = src[k].w;
                    const double* __restrict yr = ds_.target + std::size_t(src[k].row) * std::size_t(outs);
                    for (int o = 0; o < outs; ++o) s_arr[o] = std::fma(wl, yr[o], 0.);
                }
                const double wr = wt - wl;
                m2_ok_[k] = (1 >= p_.min_leaf) && (wl >= p_.min_weight_leaf) && (wr >= p_.min_weight_leaf);
                m2_sc_[k] = m2_ok_[k] ? Criterion::mse_proxy(s_arr, ws_.t.data(), wl, wr, ds_.outputs, ds_.exact_parity)
                                      : -std::numeric_limits<double>::infinity();
            }
        } else if (ds_.random_splitter && faithful_ && packed_reg_ && !ds_.sparse && ds_.rowx != nullptr &&
                   m >= 3 && m <= 8 && !(p_.legacy_splitter && ds_.any_nan)) {
            m8_exact_active_ = true;
            m8_m_ = m;
            const std::size_t d_sz = std::size_t(ds_.d);
            for (int i = 0; i < m; ++i) m8_rx_[i] = ds_.rowx + std::size_t(src[i].row) * d_sz;
        } else if (ds_.random_splitter && node_sums_ && !ds_.sparse && ds_.rowx != nullptr &&
                   m >= 3 && m <= 32 && ds_.d >= 8 && ds_.d <= 256 &&
                   (ds_.d - n_known) <= 2 * p_.max_features && (ds_.d - n_known) * 2 >= ds_.d) {
            build_et_tile(ws_.node_rows.data(), m);
            et_tile_active_ = true;
        }
        if (ds_.sparse) {
            if (faithful_) {
                ws_.sorted_rows.clear();
                prepare_sparse_rows(src, m, n_known);
            }
            else prepare_sparse_node(src, m, n_known);
            if (tree_workers_ > 1 && node_sums_ && ds_.outputs == 1 && lists_ && sp_feat_active_ &&
                (ds_.d - n_known) >= 32 && m >= 64) {
                return split_node_sparse_parallel(m, wt, n_known, best);
            }
            if (ds_.approx_order() && node_sums_ && ds_.outputs == 1 && lists_ && sp_feat_active_ &&
                p_.max_features >= ds_.d) {
                return split_node_sparse_active(src, m, wt, n_known, begin, best);
            }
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
        if constexpr (K == 1) {
            if (packed_reg_ && unit_w_) {
                // Only nonzero rows reach the splitter. Multiplication by
                // one is exact. Keep the direction and order of the sum.
                double sum = 0.;
                if (nl <= m - nl) {
                    for (int k = 0; k < nl; ++k) sum += s[k].w;
                } else {
                    sum = ws_.t[0];
                    for (int k = m - 1; k >= nl; --k) sum -= s[k].w;
                }
                l[0] = sum;
                wl = double(nl);
                return;
            }
            if (packed_reg_) {
                double sl0, w;
                if (nl <= m - nl) {
                    sl0 = 0.;
                    w = 0.;
                    for (int k = 0; k < nl; ++k) {
                        const double wk = double(s[k].y);
                        sl0 = std::fma(wk, s[k].w, sl0);
                        w += wk;
                    }
                } else {
                    sl0 = ws_.t[0];
                    w = wt;
                    for (int k = m - 1; k >= nl; --k) {
                        const double wk = double(s[k].y);
                        sl0 = std::fma(-wk, s[k].w, sl0);
                        w -= wk;
                    }
                }
                l[0] = sl0;
                wl = w;
                return;
            }
        }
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
        if (m == 2 && m2_active_) {
            if (faithful_ && !(p_.legacy_splitter && ds_.has_nan[std::size_t(f)])) {
                if (ds_.constant[std::size_t(f)]) return false;
                const int i0 = (s[0].row == m2_row0_) ? 0 : 1;
                const int i1 = 1 - i0;
                const float v0 = m2_rx_[i0][f], v1 = m2_rx_[i1][f];
                if (v0 == v0 && v1 == v1) {
                    const float lo = v1 < v0 ? v1 : v0, hi = v1 > v0 ? v1 : v0;
                    if (hi <= lo + ds_.tolerance()) return false;
                    const double threshold = random_threshold(lo, hi);
                    const bool l0 = double(v0) <= threshold, l1 = double(v1) <= threshold;
                    if (!l0) std::swap(s[0], s[1]);
                    const int nl = int(l0) + int(l1);
                    if (nl < p_.min_leaf || 2 - nl < p_.min_leaf) return true;
                    const int left_idx = l0 ? i0 : i1;
                    if (m2_ok_[left_idx] && m2_sc_[left_idx] > best.proxy) {
                        best = {m2_sc_[left_idx], f, threshold, false, 1, 0};
                    }
                    return true;
                }
            } else if (node_sums_) {
                if (ds_.constant[std::size_t(f)]) return false;
                const float v0 = m2_rx_[0][f], v1 = m2_rx_[1][f];
                if (v0 == v0 && v1 == v1) {
                    const float lo = v1 < v0 ? v1 : v0, hi = v1 > v0 ? v1 : v0;
                    if (hi <= lo + ds_.tolerance()) return false;
                    const double threshold = random_threshold(lo, hi);
                    const int left_idx = v1 < v0 ? 1 : 0;
                    if (m2_ok_[left_idx] && m2_sc_[left_idx] > best.proxy) {
                        best = {m2_sc_[left_idx], f, threshold, false, 1, 0};
                    }
                    return true;
                }
            }
        }
        if (ds_.sparse && node_sums_) return evaluate_random_sparse_fast(f, s, m, wt, begin, best);
        const std::size_t fs = std::size_t(f);
        // Fused exact-parity fast path for 3 <= m <= 8 (packed_reg_): keeps rowx pointers synced
        // with s[0..m-1], eliminating row*d multiplies, ws_.vals writes, and partition_replay calls.
        if (m8_exact_active_) {
            if (ds_.constant[fs]) return false;
            float vals[8];
            float lo = std::numeric_limits<float>::infinity(), hi = -lo;
            int nm = 0;
            for (int i = 0; i < m; ++i) {
                const float v = m8_rx_[i][f];
                vals[i] = v;
                if (v != v) { ++nm; continue; }
                if (v < lo) lo = v;
                if (v > hi) hi = v;
            }
            if (nm == m || ((nm == 0 || ds_.legacy_zero_tolerance) && hi <= lo + ds_.tolerance())) return false;
            const double threshold = random_threshold(lo, hi);
            const bool ml = nm != 0 && rand_int(0, 2) != 0;
            // Exact sklearn two-pointer partition keeping m8_rx_ synced with s.
            int ps = 0, pe = m;
            while (ps < pe) {
                const float v = vals[ps];
                const bool go_l = (v != v) ? ml : (double(v) <= threshold);
                if (go_l) {
                    ++ps;
                } else {
                    --pe;
                    std::swap(s[ps], s[pe]);
                    std::swap(m8_rx_[ps], m8_rx_[pe]);
                    vals[ps] = vals[pe];
                }
            }
            const int nl = ps;
            if (nl < p_.min_leaf || m - nl < p_.min_leaf) return true;
            double sl0, wl;
            const double tot0 = ws_.t[0];
            update_registers<1>(s, m, nl, wt, &sl0, wl);
            const double wr = wt - wl;
            if (wl < p_.min_weight_leaf || wr < p_.min_weight_leaf) return true;
            const double sr0 = tot0 - sl0;
            const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
            if (sc > best.proxy) best = {sc, f, threshold, nm ? ml : nl > m - nl, nl, nm};
            return true;
        }
        // Pre-transposed L1 tile fast path for order-free dense ExtraTrees (3 <= m <= 32).
        if (et_tile_active_) {
            if (ds_.constant[fs]) return false;
            float lo = ws_.et_lo[fs], hi = ws_.et_hi[fs];
            const int nm = ws_.et_nm[fs];
            const float* __restrict tvals = ws_.et_tile + fs * std::size_t(et_tile_stride_);
            if (ds_.has_neg_zero[fs] && (lo == 0.f || hi == 0.f)) {
                for (int k = 0; k < m; ++k) {
                    if (tvals[k] == 0.f) {
                        if (lo == 0.f) lo = tvals[k];
                        if (hi == 0.f) hi = tvals[k];
                        break;
                    }
                }
            }
            if (nm == m || ((nm == 0 || ds_.legacy_zero_tolerance) && hi <= lo + ds_.tolerance())) return false;
            const double threshold = random_threshold(lo, hi);
            const bool ml = nm != 0 && rand_int(0, 2) != 0;
            double* l = ws_.l.data();
            double wl = 0.;
            const int nl = node_left(tvals, m, threshold, ml, l, wl);
            if (nl < p_.min_leaf || m - nl < p_.min_leaf) return true;
            score_random(f, threshold, m, nl, nm, ml, wl, wt, best);
            return true;
        }
        // 1-byte exact code path for quantized/low-cardinality dense regression features
        // (works in BOTH exact-parity and order-free modes!).
        if (!ds_.sparse && ds_.code_off[fs] != kNotCoded &&
            !(p_.legacy_splitter && ds_.has_nan[fs]) && (!faithful_ || !ds_.has_neg_zero[fs])) {
            if (ds_.constant[fs]) return false;
            const int u = ds_.n_codes[fs];
            const std::uint8_t* __restrict code = ds_.codes.data() + ds_.code_off[fs];
            const float* __restrict vals = ds_.code_vals.data() + fs * 256u;
            const bool nan = ds_.has_nan[fs] != 0;
            const std::uint8_t* bv = nullptr;
            float lo, hi;
            int nm = 0;
            if (node_sums_ && cur_is_root_) {
                lo = ds_.col_lo[fs];
                hi = ds_.col_hi[fs];
                nm = ds_.col_nm[fs];
                bv = code;
            } else {
                std::uint8_t* __restrict dst_b = ws_.byte_vals.data();
                std::uint8_t lo_c = 255u, hi_c = 0u;
                if (node_sums_) {
                    const std::int32_t* __restrict nr = ws_.node_rows.data();
                    nm = nan ? gather_min_max_u8<true>(code, [nr](int i) noexcept { return nr[i]; }, dst_b, m, lo_c, hi_c)
                             : gather_min_max_u8<false>(code, [nr](int i) noexcept { return nr[i]; }, dst_b, m, lo_c, hi_c);
                } else {
                    nm = nan ? gather_min_max_u8<true>(code, [s](int i) noexcept { return s[i].row; }, dst_b, m, lo_c, hi_c)
                             : gather_min_max_u8<false>(code, [s](int i) noexcept { return s[i].row; }, dst_b, m, lo_c, hi_c);
                }
                bv = dst_b;
                lo = (nm == m) ? std::numeric_limits<float>::infinity() : vals[lo_c];
                hi = (nm == m) ? -std::numeric_limits<float>::infinity() : vals[hi_c];
            }
            if (nm == m || ((nm == 0 || ds_.legacy_zero_tolerance) && hi <= lo + ds_.tolerance())) return false;
            const double threshold = random_threshold(lo, hi);
            const bool ml = nm != 0 && rand_int(0, 2) != 0;
            int c_lo = 0, c_hi = u - 1;
            while (c_lo < c_hi) {
                const int mid = (c_lo + c_hi + 1) >> 1;
                if (double(vals[mid]) <= threshold) c_lo = mid;
                else c_hi = mid - 1;
            }
            const std::uint8_t cut_c = std::uint8_t(c_lo);
            double* l = ws_.l.data();
            double wl = 0.;
            int nl = 0;
            if (node_sums_) {
                nl = node_left_u8(bv, m, cut_c, ml, l, wl);
                if (nl < p_.min_leaf || m - nl < p_.min_leaf) return true;
                score_random(f, threshold, m, nl, nm, ml, wl, wt, best);
                return true;
            }
            nl = ml ? gathered_partition::partition_u8<true>(s, bv, m, cut_c)
                    : gathered_partition::partition_u8<false>(s, bv, m, cut_c);
            if (nl < p_.min_leaf || m - nl < p_.min_leaf) return true;
            if (reg_ && ds_.outputs <= kRegisterOutputs) {
                switch (ds_.outputs) {
                    case 1: update_registers<1>(s, m, nl, wt, l, wl); break;
                    case 2: update_registers<2>(s, m, nl, wt, l, wl); break;
                    case 3: update_registers<3>(s, m, nl, wt, l, wl); break;
                    default: update_registers<0>(s, m, nl, wt, l, wl); break;
                }
            } else {
                std::fill(ws_.l.begin(), ws_.l.end(), 0.);
                int prev = 0;
                update_faithful(s, m, prev, nl, l, wl, wt);
            }
            score_random(f, threshold, m, nl, nm, ml, wl, wt, best);
            return true;
        }
        float lo = std::numeric_limits<float>::infinity(), hi = -lo;
        int nm = 0, neg = 0, pos = 0;
        bool gathered = false;  // ws_.vals holds the node's values in sample order
        const float* val_ptr = ws_.vals.data();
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
            if (ds_.constant[fs]) return false;
            const float* col = ds_.col(f);
            if (p_.legacy_splitter && ds_.has_nan[fs]) {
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
            } else if (node_sums_ && cur_is_root_) {
                // !bootstrap identity root: reuse precomputed column bounds and read col directly!
                lo = ds_.col_lo[fs];
                hi = ds_.col_hi[fs];
                nm = ds_.col_nm[fs];
                val_ptr = col;
            } else {
                gathered = true;
                const bool use_rowx = ds_.rowx != nullptr && m <= 32 && ds_.d <= 256 && p_.max_features * 2 >= ds_.d;
                if (use_rowx) {
                    const float* rx = ds_.rowx + f;
                    const std::size_t sd = std::size_t(ds_.d);
                    nm = node_sums_ ? gather_min_max_rowx_rows(rx, sd, ws_.node_rows.data(), ws_.vals.data(), m, lo, hi)
                                    : gather_min_max_rowx(rx, sd, s, ws_.vals.data(), m, lo, hi);
                } else {
                    nm = node_sums_ ? gather_min_max_rows(col, ws_.node_rows.data(), ws_.vals.data(), m, lo, hi)
                                    : gather_min_max(col, s, ws_.vals.data(), m, lo, hi);
                }
            }
        }
        if (nm == m || ((nm == 0 || ds_.legacy_zero_tolerance) && hi <= lo + ds_.tolerance()))
            return false;

        const double threshold = random_threshold(lo, hi);
        const bool ml = nm != 0 && rand_int(0, 2) != 0;
        const bool legacy_missing = p_.legacy_splitter && nm != 0;
        double* l = ws_.l.data();
        double wl = 0.;
        int nl = 0;
        if (node_sums_) {
            // Order-free regression: masked sums over the node's stored w * y.
            nl = node_left(val_ptr, m, threshold, ml, l, wl);
        } else if (!faithful_) {
            // With exact integer sums, score the candidate directly from the
            // gathered values. Only the winner needs to partition samples.
            std::fill(ws_.l.begin(), ws_.l.end(), 0.);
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
            std::fill(ws_.l.begin(), ws_.l.end(), 0.);
            wl = legacy_left_weight(s, m - nm, m, nl - (ml ? nm : 0), ml, wt, l);
        } else if (faithful_ && reg_ && ds_.outputs <= kRegisterOutputs) {
            switch (ds_.outputs) {
                case 1: update_registers<1>(s, m, nl, wt, l, wl); break;
                case 2: update_registers<2>(s, m, nl, wt, l, wl); break;
                case 3: update_registers<3>(s, m, nl, wt, l, wl); break;
                default: update_registers<0>(s, m, nl, wt, l, wl); break;
            }
        } else if (faithful_) {
            std::fill(ws_.l.begin(), ws_.l.end(), 0.);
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
        ws_.lists.resize(std::size_t(d) * std::size_t(size) + 1u);
        ws_.lists_tmp.resize(std::size_t(size) + 1u);
        ws_.goes_left.assign((std::size_t(n) + 63u) / 64u, 0u);
        ws_.pos_of_row.resize(std::size_t(n));
        if (ds_.outputs == 1 && !unit_w_) {
            ws_.tree_wy.resize(std::size_t(n));
            const double* __restrict y = ds_.target;
            if (ds_.order_free) {
                for (int r = 0; r < n; ++r) ws_.tree_wy[std::size_t(r)] = {weights[r], weights[r] * y[r]};
            } else {
                for (int r = 0; r < n; ++r) ws_.tree_wy[std::size_t(r)] = {weights[r], y[r]};
            }
            tree_wy_ptr_ = ws_.tree_wy.data();
        } else if (ds_.outputs >= 2 && ds_.outputs <= 8) {
            const int outs = ds_.outputs;
            const int stride = outs + 1;
            ws_.tree_wy_mo.resize(std::size_t(n) * std::size_t(stride));
            double* __restrict dst = ws_.tree_wy_mo.data();
            const double* __restrict y = ds_.target;
            if (ds_.order_free) {
                for (int r = 0; r < n; ++r) {
                    const double w = weights[r];
                    double* __restrict p = dst + std::size_t(r) * std::size_t(stride);
                    const double* __restrict yr = y + std::size_t(r) * std::size_t(outs);
                    p[0] = w;
                    for (int o = 0; o < outs; ++o) p[1 + o] = w * yr[o];
                }
            } else {
                for (int r = 0; r < n; ++r) {
                    double* __restrict p = dst + std::size_t(r) * std::size_t(stride);
                    const double* __restrict yr = y + std::size_t(r) * std::size_t(outs);
                    p[0] = weights[r];
                    for (int o = 0; o < outs; ++o) p[1 + o] = yr[o];
                }
            }
            tree_wy_mo_ptr_ = ws_.tree_wy_mo.data();
        }

        ws_.node_ties.assign(tie_words_, 0u);
        if (ws_.frame_ties.size() < 2u * tie_words_) ws_.frame_ties.resize(2u * tie_words_);
        std::fill(ws_.frame_ties.begin(), ws_.frame_ties.begin() + std::ptrdiff_t(tie_words_), 0u);
        const bool track_ties = !ds_.order_free;
        const bool full_n = (size == n);
        std::uint64_t* __restrict bits = ws_.goes_left.data();
        if (!full_n) {
            for (int r = 0; r < n; ++r) {
                if (weights[r] != 0.) bits[std::uint32_t(r) >> 6] |= (std::uint64_t(1) << (std::uint32_t(r) & 63u));
            }
        }
        auto copy_one = [&](std::size_t f_sz) noexcept -> std::uint8_t {
            if (!ds_.listed[f_sz]) return 0u;
            const VItem* __restrict src = ds_.presorted.data() + f_sz * std::size_t(n);
            VItem* __restrict dst = ws_.lists.data() + f_sz * std::size_t(size);
            const bool need_ties = track_ties && (ds_.presort_has_ties[f_sz] != 0u);
            if (full_n) {
                std::memcpy(dst, src, std::size_t(n) * sizeof(VItem));
                return need_ties ? 1u : 0u;
            }
            if (size <= 0) return 0u;
            int k = 0;
            if (need_ties) {
                unsigned tie = 0u;
                float prev = std::numeric_limits<float>::quiet_NaN();
                for (int i = 0; i < n; ++i) {
                    const VItem e = src[i];
                    const std::uint32_t r = std::uint32_t(e.pos);
                    const bool keep = ((bits[r >> 6] >> (r & 63u)) & 1u) != 0u;
                    dst[k] = e;
                    tie |= unsigned(keep && (e.v == prev));
                    prev = keep ? e.v : prev;
                    k += keep;
                    if (__builtin_expect(k == size, 0)) break;
                }
                return tie ? 1u : 0u;
            }
            for (int i = 0; i < n; ++i) {
                const VItem e = src[i];
                const std::uint32_t r = std::uint32_t(e.pos);
                const bool keep = ((bits[r >> 6] >> (r & 63u)) & 1u) != 0u;
                dst[k] = e;
                k += keep;
                if (__builtin_expect(k == size, 0)) break;
            }
            return 0u;
        };
        if (tree_workers_ > 1 && d >= 4 && n >= 2048) {
            std::vector<std::uint8_t> tie_flags(std::size_t(d), 0u);
            parallel_for(std::size_t(d), tree_workers_, double(n) * double(d) * 3., [&](std::size_t f_sz) {
                tie_flags[f_sz] = copy_one(f_sz);
            });
            if (track_ties) {
                for (int f = 0; f < d; ++f)
                    if (tie_flags[std::size_t(f)]) ws_.frame_ties[std::size_t(f) >> 6] |= std::uint64_t(1) << (f & 63);
            }
            return;
        }
        for (int f = 0; f < d; ++f) {
            if (copy_one(std::size_t(f)))
                ws_.frame_ties[std::size_t(f) >> 6] |= std::uint64_t(1) << (f & 63);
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
        if (packed_reg_) {
            const double* __restrict y = ds_.target;
            for (int i = 0; i < m; ++i) {
                const VItem e = seg[i];
                s[i] = {e.pos, std::int32_t(w[e.pos]), y[e.pos]};
                items[i] = {e.v, std::int32_t(i)};
            }
            return;
        }
        for (int i = 0; i < m; ++i) {
            const VItem e = seg[i];
            s[i] = {e.pos, 0, w[e.pos]};
            items[i] = {e.v, std::int32_t(i)};
        }
    }

    // Write the node's order to the samples if a list (or tied_items) still holds it.
    void settle_order(Sample* __restrict s, int m) noexcept {
        if (pending_list_ == -1) return;
        const VItem* __restrict seg = (pending_list_ == -2)
            ? ws_.tied_items.data()
            : (ws_.lists.data() + std::size_t(pending_list_) * std::size_t(list_n_) + node_begin_);
        const double* __restrict w = tree_w_;
        if (packed_reg_) {
            const double* __restrict y = ds_.target;
            for (int i = 0; i < m; ++i) {
                const std::int32_t r = seg[i].pos;
                s[i] = {r, std::int32_t(w[r]), y[r]};
            }
        } else {
            for (int i = 0; i < m; ++i) s[i] = {seg[i].pos, 0, w[seg[i].pos]};
        }
        pending_list_ = -1;
    }

    // Split every feature's list segment stably into the children (left rows
    // first, as `part` holds them) and record which features keep tied values.
    // Features known constant below this node are never read again.
    void partition_lists(const Sample* part, int m, int nl, std::size_t frame_at, int known, int child_depth,
                         double left_impurity, double right_impurity, int best_feat = -1) {
        if (ws_.frame_ties.size() < (frame_at + 2u) * tie_words_) ws_.frame_ties.resize((frame_at + 2u) * tie_words_);
        std::uint64_t* right_ties = ws_.frame_ties.data() + frame_at * tie_words_;
        std::uint64_t* left_ties = right_ties + tie_words_;
        std::fill(right_ties, right_ties + 2u * tie_words_, 0u);
        // Prepare lists whenever the child can be visited. A NaN impurity
        // from overflow does not meet sklearn's leaf test (impurity <= eps).
        auto can_split = [&](int size, double impurity) {
            return child_depth < p_.max_depth && size >= p_.min_split && size / 2 >= p_.min_leaf && !(impurity <= eps);
        };
        const bool l_can = can_split(nl, left_impurity);
        const bool r_can = can_split(m - nl, right_impurity);
        if (!l_can && !r_can) return;

        // 1-bit bitset (8x smaller than byte array: 2.5 KB for 20k rows, 12.5 KB for 100k rows).
        std::uint64_t* __restrict bits = ws_.goes_left.data();
        for (int i = 0; i < nl; ++i) {
            const std::uint32_t r = std::uint32_t(part[i].row);
            bits[r >> 6] |= (std::uint64_t(1) << (r & 63u));
        }
        for (int i = nl; i < m; ++i) {
            const std::uint32_t r = std::uint32_t(part[i].row);
            bits[r >> 6] &= ~(std::uint64_t(1) << (r & 63u));
        }
        const std::int32_t* features = ws_.features.data();
        const bool track_ties = !ds_.order_free;
        const int n_rem = ds_.d - known;
        if (tree_workers_ > 1 && n_rem >= 4 && std::int64_t(m) * std::int64_t(n_rem) >= 32768) {
            std::vector<std::uint8_t> tl_flags(std::size_t(n_rem), 0u), tr_flags(std::size_t(n_rem), 0u);
            parallel_for(std::size_t(n_rem), tree_workers_, double(m) * double(n_rem) * 4., [&](std::size_t idx) {
                const int f = features[known + int(idx)];
                if (!ds_.listed[std::size_t(f)]) return;
                const std::uint64_t bit = std::uint64_t(1) << (f & 63);
                const std::size_t word = std::size_t(f) >> 6;
                const bool has_ties = track_ties && ((ws_.node_ties[word] & bit) != 0u);
                VItem* __restrict seg = ws_.lists.data() + std::size_t(f) * std::size_t(list_n_) + node_begin_;
                if (f == best_feat && !has_ties && seg[m - 1].v == seg[m - 1].v) return;
                if (!r_can) {
                    int a = 0;
                    if (!has_ties) {
                        for (int i = 0; i < m; ++i) {
                            const VItem e = seg[i];
                            const std::uint32_t r = std::uint32_t(e.pos);
                            const bool go = ((bits[r >> 6] >> (r & 63u)) & 1u) != 0u;
                            seg[a] = e;
                            a += go;
                        }
                    } else {
                        unsigned tie_l = 0;
                        float last_l = std::numeric_limits<float>::quiet_NaN();
                        for (int i = 0; i < m; ++i) {
                            const VItem e = seg[i];
                            const std::uint32_t r = std::uint32_t(e.pos);
                            const bool go = ((bits[r >> 6] >> (r & 63u)) & 1u) != 0u;
                            seg[a] = e;
                            tie_l |= unsigned(go && (e.v == last_l));
                            last_l = go ? e.v : last_l;
                            a += go;
                        }
                        if (tie_l) tl_flags[idx] = 1u;
                    }
                    return;
                }
                if (!l_can) {
                    int dst = m - 1;
                    if (!has_ties) {
                        for (int i = m - 1; i >= 0; --i) {
                            const VItem e = seg[i];
                            const std::uint32_t r = std::uint32_t(e.pos);
                            const bool go_r = ((bits[r >> 6] >> (r & 63u)) & 1u) == 0u;
                            seg[dst] = e;
                            dst -= go_r;
                        }
                    } else {
                        unsigned tie_r = 0;
                        float last_r = std::numeric_limits<float>::quiet_NaN();
                        for (int i = m - 1; i >= 0; --i) {
                            const VItem e = seg[i];
                            const std::uint32_t r = std::uint32_t(e.pos);
                            const bool go_r = ((bits[r >> 6] >> (r & 63u)) & 1u) == 0u;
                            seg[dst] = e;
                            tie_r |= unsigned(go_r && (e.v == last_r));
                            last_r = go_r ? e.v : last_r;
                            dst -= go_r;
                        }
                        if (tie_r) tr_flags[idx] = 1u;
                    }
                    return;
                }
                std::vector<VItem> ltmp(static_cast<std::size_t>(m - nl + 1));
                VItem* __restrict tp = ltmp.data();
                if (!has_ties) {
                    int a = 0, b = 0;
                    for (int i = 0; i < m; ++i) {
                        const VItem e = seg[i];
                        const std::uint32_t r = std::uint32_t(e.pos);
                        const bool go = ((bits[r >> 6] >> (r & 63u)) & 1u) != 0u;
                        seg[a] = e;
                        tp[b] = e;
                        a += go;
                        b += !go;
                    }
                    std::memcpy(seg + a, tp, std::size_t(b) * sizeof(VItem));
                } else {
                    int a = 0, b = 0;
                    unsigned tie_l = 0, tie_r = 0;
                    float last_l = std::numeric_limits<float>::quiet_NaN(), last_r = last_l;
                    for (int i = 0; i < m; ++i) {
                        const VItem e = seg[i];
                        const std::uint32_t r = std::uint32_t(e.pos);
                        const bool go = ((bits[r >> 6] >> (r & 63u)) & 1u) != 0u;
                        seg[a] = e;
                        tp[b] = e;
                        tie_l |= unsigned(go && (e.v == last_l));
                        tie_r |= unsigned(!go && (e.v == last_r));
                        last_l = go ? e.v : last_l;
                        last_r = go ? last_r : e.v;
                        a += go;
                        b += !go;
                    }
                    std::memcpy(seg + a, tp, std::size_t(b) * sizeof(VItem));
                    if (tie_l) tl_flags[idx] = 1u;
                    if (tie_r) tr_flags[idx] = 1u;
                }
            });
            if (track_ties) {
                for (int idx = 0; idx < n_rem; ++idx) {
                    const int f = features[known + idx];
                    const std::uint64_t bit = std::uint64_t(1) << (f & 63);
                    const std::size_t word = std::size_t(f) >> 6;
                    if (tl_flags[std::size_t(idx)]) left_ties[word] |= bit;
                    if (tr_flags[std::size_t(idx)]) right_ties[word] |= bit;
                }
            }
            return;
        }
        VItem* __restrict tmp = ws_.lists_tmp.data();
        for (int j = known; j < ds_.d; ++j) {
            const int f = features[j];
            if (!ds_.listed[std::size_t(f)]) continue;
            const std::uint64_t bit = std::uint64_t(1) << (f & 63);
            const std::size_t word = std::size_t(f) >> 6;
            const bool has_ties = track_ties && ((ws_.node_ties[word] & bit) != 0u);
            VItem* __restrict seg = ws_.lists.data() + std::size_t(f) * std::size_t(list_n_) + node_begin_;
            if (f == best_feat && !has_ties && seg[m - 1].v == seg[m - 1].v) continue;

            if (!r_can) {
                // Right child is a leaf: compact only left items in-place (zero tmp, zero memcpy!).
                int a = 0;
                if (!has_ties) {
                    for (int i = 0; i < m; ++i) {
                        const VItem e = seg[i];
                        const std::uint32_t r = std::uint32_t(e.pos);
                        const bool go = ((bits[r >> 6] >> (r & 63u)) & 1u) != 0u;
                        seg[a] = e;
                        a += go;
                    }
                } else {
                    unsigned tie_l = 0;
                    float last_l = std::numeric_limits<float>::quiet_NaN();
                    for (int i = 0; i < m; ++i) {
                        const VItem e = seg[i];
                        const std::uint32_t r = std::uint32_t(e.pos);
                        const bool go = ((bits[r >> 6] >> (r & 63u)) & 1u) != 0u;
                        seg[a] = e;
                        tie_l |= unsigned(go && (e.v == last_l));
                        last_l = go ? e.v : last_l;
                        a += go;
                    }
                    if (tie_l) left_ties[word] |= bit;
                }
                continue;
            }
            if (!l_can) {
                // Left child is a leaf: compact only right items backward in-place (dst >= i always!).
                int dst = m - 1;
                if (!has_ties) {
                    for (int i = m - 1; i >= 0; --i) {
                        const VItem e = seg[i];
                        const std::uint32_t r = std::uint32_t(e.pos);
                        const bool go_r = ((bits[r >> 6] >> (r & 63u)) & 1u) == 0u;
                        seg[dst] = e;
                        dst -= go_r;
                    }
                } else {
                    unsigned tie_r = 0;
                    float last_r = std::numeric_limits<float>::quiet_NaN();
                    for (int i = m - 1; i >= 0; --i) {
                        const VItem e = seg[i];
                        const std::uint32_t r = std::uint32_t(e.pos);
                        const bool go_r = ((bits[r >> 6] >> (r & 63u)) & 1u) == 0u;
                        seg[dst] = e;
                        tie_r |= unsigned(go_r && (e.v == last_r));
                        last_r = go_r ? e.v : last_r;
                        dst -= go_r;
                    }
                    if (tie_r) right_ties[word] |= bit;
                }
                continue;
            }

            // Both children can split: branch-free partition for both tie-free and tied features!
            if (!has_ties) {
                int a = 0, b = 0;
                for (int i = 0; i < m; ++i) {
                    const VItem e = seg[i];
                    const std::uint32_t r = std::uint32_t(e.pos);
                    const bool go = ((bits[r >> 6] >> (r & 63u)) & 1u) != 0u;
                    seg[a] = e;
                    tmp[b] = e;
                    a += go;
                    b += !go;
                }
                std::memcpy(seg + a, tmp, std::size_t(b) * sizeof(VItem));
            } else {
                int a = 0, b = 0;
                unsigned tie_l = 0, tie_r = 0;
                float last_l = std::numeric_limits<float>::quiet_NaN(), last_r = last_l;
                for (int i = 0; i < m; ++i) {
                    const VItem e = seg[i];
                    const std::uint32_t r = std::uint32_t(e.pos);
                    const bool go = ((bits[r >> 6] >> (r & 63u)) & 1u) != 0u;
                    seg[a] = e;
                    tmp[b] = e;
                    tie_l |= unsigned(go && (e.v == last_l));
                    tie_r |= unsigned(!go && (e.v == last_r));
                    last_l = go ? e.v : last_l;
                    last_r = go ? last_r : e.v;
                    a += go;
                    b += !go;
                }
                std::memcpy(seg + a, tmp, std::size_t(b) * sizeof(VItem));
                if (tie_l) left_ties[word] |= bit;
                if (tie_r) right_ties[word] |= bit;
            }
        }
    }

    // Proxy of the candidate whose left child currently holds ws_.l.
    inline double candidate_proxy(double wl, double wr) const noexcept {
        return reg_ ? Criterion::mse_proxy(ws_.l.data(), ws_.t.data(), wl, wr, ds_.outputs, ds_.exact_parity)
                    : crit_.proxy(ws_.l.data(), ws_.t.data(), wl, wr);
    }

    // node_totals (the same sums, bit for bit) that also stores the node's
    // w * y per output and w in the order of its samples, for node_sums_.
    double node_totals_stored(const Sample* __restrict s, int m, double* __restrict t) {
        const int outs = ds_.outputs;
        const std::size_t size = std::size_t(m) * std::size_t(outs);
        if (ws_.node_wy.size() < size) ws_.node_wy.resize(size);
        if (ws_.node_w.size() < std::size_t(m)) ws_.node_w.resize(std::size_t(m));
        if (ws_.node_rows.size() < std::size_t(m)) ws_.node_rows.resize(std::size_t(m));
        const bool need_wy2 = use_qhist_ && !ds_.all_q_exact;
        if (need_wy2 && ws_.node_wy2.size() < std::size_t(m)) ws_.node_wy2.resize(std::size_t(m));
        double* __restrict wy = ws_.node_wy.data();
        double* __restrict w = ws_.node_w.data();
        double* __restrict wy2 = need_wy2 ? ws_.node_wy2.data() : nullptr;
        std::int32_t* __restrict rows = ws_.node_rows.data();
        const double* __restrict y = ds_.target;
        std::fill_n(t, outs, 0.);
        double sq = 0., wt = 0.;
        if (packed_reg_) {
            double t0 = 0.;
            for (int i = 0; i < m; ++i) {
                const double wi = double(s[i].y);
                const double yi = s[i].w;
                rows[i] = s[i].row;
                w[i] = wi;
                const double p = wi * yi;
                wy[i] = p;
                t0 += p;
                if (need_wy2) wy2[i] = p * yi;
                sq = std::fma(p, yi, sq);
                wt += wi;
            }
            t[0] = t0;
        } else {
            for (int i = 0; i < m; ++i) {
                const double wi = s[i].w;
                const std::int32_t r = s[i].row;
                rows[i] = r;
                const double* __restrict yr = y + std::size_t(r) * std::size_t(outs);
                w[i] = wi;
                double q = 0.;
                for (int o = 0; o < outs; ++o) {
                    const double p = wi * yr[o];
                    wy[std::size_t(o) * std::size_t(m) + std::size_t(i)] = p;
                    t[o] += p;
                    sq = std::fma(p, yr[o], sq);
                    if (need_wy2) q = std::fma(p, yr[o], q);
                }
                if (need_wy2) wy2[i] = q;
                wt += wi;
            }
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
            if constexpr (K == 1) {
                float64x2_t a0 = zero, a1 = zero, a2 = zero, a3 = zero;
                float64x2_t w0 = zero, w1 = zero, w2 = zero, w3 = zero;
                uint32x4_t c0 = vdupq_n_u32(0), c1 = c0;
                for (; i + 8 <= m; i += 8) {
                    const uint32x4_t l0 = left_lanes<ML>(vld1q_f32(values + i), vf);
                    const uint32x4_t l1 = left_lanes<ML>(vld1q_f32(values + i + 4), vf);
                    c0 = vsubq_u32(c0, l0);
                    c1 = vsubq_u32(c1, l1);
                    const uint64x2_t m0 = vreinterpretq_u64_u32(vzip1q_u32(l0, l0));
                    const uint64x2_t m1 = vreinterpretq_u64_u32(vzip2q_u32(l0, l0));
                    const uint64x2_t m2 = vreinterpretq_u64_u32(vzip1q_u32(l1, l1));
                    const uint64x2_t m3 = vreinterpretq_u64_u32(vzip2q_u32(l1, l1));
                    a0 = vaddq_f64(a0, masked_load(wy + i, m0));
                    a1 = vaddq_f64(a1, masked_load(wy + i + 2, m1));
                    a2 = vaddq_f64(a2, masked_load(wy + i + 4, m2));
                    a3 = vaddq_f64(a3, masked_load(wy + i + 6, m3));
                    if (!UNIT) {
                        w0 = vaddq_f64(w0, masked_load(w + i, m0));
                        w1 = vaddq_f64(w1, masked_load(w + i + 2, m1));
                        w2 = vaddq_f64(w2, masked_load(w + i + 4, m2));
                        w3 = vaddq_f64(w3, masked_load(w + i + 6, m3));
                    }
                }
                if (i + 4 <= m) {
                    const uint32x4_t l0 = left_lanes<ML>(vld1q_f32(values + i), vf);
                    c0 = vsubq_u32(c0, l0);
                    const uint64x2_t m0 = vreinterpretq_u64_u32(vzip1q_u32(l0, l0));
                    const uint64x2_t m1 = vreinterpretq_u64_u32(vzip2q_u32(l0, l0));
                    a0 = vaddq_f64(a0, masked_load(wy + i, m0));
                    a1 = vaddq_f64(a1, masked_load(wy + i + 2, m1));
                    if (!UNIT) {
                        w0 = vaddq_f64(w0, masked_load(w + i, m0));
                        w1 = vaddq_f64(w1, masked_load(w + i + 2, m1));
                    }
                    i += 4;
                }
                acc[0] = vaddvq_f64(vaddq_f64(vaddq_f64(a0, a1), vaddq_f64(a2, a3)));
                if (!UNIT) wl = vaddvq_f64(vaddq_f64(vaddq_f64(w0, w1), vaddq_f64(w2, w3)));
                n = int(vaddvq_u32(vaddq_u32(c0, c1)));
            } else {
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

    // 1-byte exact code counterpart of node_left_sums (cut < kNanCode=255).
    template <bool ML, bool UNIT, int K>
    int node_left_sums_u8(const std::uint8_t* __restrict bv, int m, std::uint8_t cut, double* __restrict sums,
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
            const uint8x8_t vcut = vdup_n_u8(cut);
            const uint8x8_t v255 = vdup_n_u8(kNanCode);
            const float64x2_t zero = vdupq_n_f64(0.);
            float64x2_t a0[kRegisterOutputs], a1[kRegisterOutputs], a2[kRegisterOutputs], a3[kRegisterOutputs];
            for (int o = 0; o < outs; ++o) a0[o] = a1[o] = a2[o] = a3[o] = zero;
            float64x2_t w0 = zero, w1 = zero, w2 = zero, w3 = zero;
            int32x4_t count = vdupq_n_s32(0);
            for (; i + 8 <= m; i += 8) {
                const uint8x8_t x = vld1_u8(bv + i);
                const uint8x8_t m8 = ML ? vorr_u8(vcle_u8(x, vcut), vceq_u8(x, v255)) : vcle_u8(x, vcut);
                const int16x8_t s16 = vmovl_s8(vreinterpret_s8_u8(m8));
                const int32x4_t lo32 = vmovl_s16(vget_low_s16(s16));
                const int32x4_t hi32 = vmovl_s16(vget_high_s16(s16));
                count = vsubq_s32(count, vaddq_s32(lo32, hi32));
                const uint64x2_t m0 = vreinterpretq_u64_s64(vmovl_s32(vget_low_s32(lo32)));
                const uint64x2_t m1 = vreinterpretq_u64_s64(vmovl_s32(vget_high_s32(lo32)));
                const uint64x2_t m2 = vreinterpretq_u64_s64(vmovl_s32(vget_low_s32(hi32)));
                const uint64x2_t m3 = vreinterpretq_u64_s64(vmovl_s32(vget_high_s32(hi32)));
                for (int o = 0; o < outs; ++o) {
                    const double* p = wy + std::size_t(o) * std::size_t(m) + std::size_t(i);
                    a0[o] = vaddq_f64(a0[o], masked_load(p, m0));
                    a1[o] = vaddq_f64(a1[o], masked_load(p + 2, m1));
                    a2[o] = vaddq_f64(a2[o], masked_load(p + 4, m2));
                    a3[o] = vaddq_f64(a3[o], masked_load(p + 6, m3));
                }
                if (!UNIT) {
                    w0 = vaddq_f64(w0, masked_load(w + i, m0));
                    w1 = vaddq_f64(w1, masked_load(w + i + 2, m1));
                    w2 = vaddq_f64(w2, masked_load(w + i + 4, m2));
                    w3 = vaddq_f64(w3, masked_load(w + i + 6, m3));
                }
            }
            for (int o = 0; o < outs; ++o) acc[o] = vaddvq_f64(vaddq_f64(vaddq_f64(a0[o], a1[o]), vaddq_f64(a2[o], a3[o])));
            if (!UNIT) wl = vaddvq_f64(vaddq_f64(vaddq_f64(w0, w1), vaddq_f64(w2, w3)));
            n = int(vaddvq_s32(count));
        }
#endif
        for (; i < m; ++i) {
            const std::uint8_t c = bv[i];
            if (ML ? (c > cut && c != kNanCode) : (c > cut)) continue;
            for (int o = 0; o < outs; ++o) acc[o] += wy[std::size_t(o) * std::size_t(m) + std::size_t(i)];
            if (!UNIT) wl += w[i];
            ++n;
        }
        for (int o = 0; o < outs; ++o) sums[o] = acc[o];
        weight = UNIT ? double(n) : wl;
        return n;
    }

    template <int K>
    int node_left_u8_k(const std::uint8_t* bv, int m, std::uint8_t cut, bool ml, double* sums,
                       double& weight) const noexcept {
        if (ml) return unit_w_ ? node_left_sums_u8<true, true, K>(bv, m, cut, sums, weight)
                               : node_left_sums_u8<true, false, K>(bv, m, cut, sums, weight);
        return unit_w_ ? node_left_sums_u8<false, true, K>(bv, m, cut, sums, weight)
                       : node_left_sums_u8<false, false, K>(bv, m, cut, sums, weight);
    }

    int node_left_u8(const std::uint8_t* bv, int m, std::uint8_t cut, bool ml, double* sums,
                     double& weight) const noexcept {
        if (ds_.outputs <= kRegisterOutputs) {
            switch (ds_.outputs) {
                case 1: return node_left_u8_k<1>(bv, m, cut, ml, sums, weight);
                case 2: return node_left_u8_k<2>(bv, m, cut, ml, sums, weight);
                case 3: return node_left_u8_k<3>(bv, m, cut, ml, sums, weight);
                default: return node_left_u8_k<0>(bv, m, cut, ml, sums, weight);
            }
        }
        std::fill_n(sums, ds_.outputs, 0.);
        int n = 0;
        weight = 0.;
        for (int i = 0; i < m; ++i) {
            const std::uint8_t c = bv[i];
            if (ml ? (c <= cut || c == kNanCode) : (c <= cut)) {
                add_node(i, sums, weight);
                ++n;
            }
        }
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
            sc = Criterion::mse_proxy(ws_.l.data(), ws_.t.data(), wl, wr, ds_.outputs, ds_.exact_parity);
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
        // With two finite rows the only possible children are singletons.
        // Their score depends solely on which row goes left. The final
        // partition puts both rows in the winning order.
        if (m2_active_) {
            const float a = m2_rx_[0][f], b = m2_rx_[1][f];
            const int left = b < a;
            const float lo = left ? b : a, hi = left ? a : b;
            if (hi <= lo + ds_.tolerance()) return false;
            if (m2_sc_[left] > best.proxy)
                best = {m2_sc_[left], f, double(lo) / 2. + double(hi) / 2., false, 1, 0};
            return true;
        }
        // A nearly constant feature can still reorder samples in the
        // faithful mode, so only order-free searches skip its sort.
        if (faithful_ && ds_.sparse) return evaluate_sparse_ordered(f, src, m, wt, begin, best);
        if (faithful_ && presort_ && ds_.order_free) {
            // Without scikit-learn's order, constant features need no sort,
            // and few-valued ones are cheapest as histograms (unless all_listed_ approx_order uses 1-div scan_list).
            if (ds_.constant[std::size_t(f)]) return false;
            if (!(all_listed_ && ds_.approx_order() && !p_.legacy_splitter && ds_.outputs <= 8)) {
                const int u = ds_.n_codes[std::size_t(f)];
                if (u > 0 && std::size_t(u) * std::size_t(ds_.kt + 2) <= 4u * std::size_t(m))
                    return evaluate_hist(f, src, m, wt, best);
            }
        }
        if (faithful_) return evaluate_faithful(f, src, m, wt, best);
        if (ds_.constant[std::size_t(f)]) return false;
        if (ds_.sparse) return evaluate_sparse(f, src, m, wt, begin, best);
        const int u = ds_.n_codes[std::size_t(f)];
        if (u > 0 && std::size_t(u) * std::size_t(ds_.kt + 2) <= 4u * std::size_t(m))
            return evaluate_hist(f, src, m, wt, best);
        return evaluate_sorted(f, src, m, wt, best);
    }

    // ---------------------------------------------------------------------
    // Exact two-stage quantile-bin histogram engine + subtraction trick
    // for order-free dense regression (and exact integer-target regression).
    // ---------------------------------------------------------------------

    int alloc_hist_slot() noexcept {
        if (ws_.free_hist_slots.empty()) return -1;
        const int s = ws_.free_hist_slots.back();
        ws_.free_hist_slots.pop_back();
        return s;
    }

    void release_hist_slot(int& s) noexcept {
        if (s >= 0) {
            ws_.free_hist_slots.push_back(s);
            s = -1;
        }
    }

    inline double* hist_slab_ptr(int slot) noexcept {
        return ws_.hist_slabs.data() + std::size_t(slot) * slab_doubles_;
    }

    // Accumulate histogram of feature f for m samples into dst[0 .. nb_tot * bin_stride_).
    // Layout per bin:
    //   all_q_exact && unit_bin_: [0]=cnt (=sw), [1..outs]=swy[o]
    //   all_q_exact && !unit_bin_: [0]=sw, [1]=cnt, [2..2+outs-1]=swy[o]
    //   general:                   [0]=sw, [1]=cnt, [2]=swy2, [3..3+outs-1]=swy[o]
    void build_feature_hist(int f, const std::int32_t* __restrict rows, const double* __restrict wy,
                            const double* __restrict w, const double* __restrict wy2, int m,
                            double* __restrict dst) const noexcept {
        const std::size_t fs = std::size_t(f);
        const int nb_tot = ds_.q_nbins[fs] + (ds_.has_nan[fs] ? 1 : 0);
        const int st = bin_stride_;
        const std::uint8_t* __restrict q = ds_.qbin.data() + fs * std::size_t(ds_.n);
        const int outs = ds_.outputs;
        const bool all_ex = ds_.all_q_exact;
        std::memset(dst, 0, std::size_t(nb_tot) * std::size_t(st) * sizeof(double));

        if (outs == 1 && all_ex && unit_bin_) {
            // st == 2: [0]=cnt (=sw), [1]=swy
            if (nb_tot <= 32 && m >= 64) {
                double h0[32 * 2] = {}, h1[32 * 2] = {}, h2[32 * 2] = {}, h3[32 * 2] = {};
                int i = 0;
                for (; i + 4 <= m; i += 4) {
                    const std::size_t b0 = std::size_t(q[rows[i]]) << 1;
                    const std::size_t b1 = std::size_t(q[rows[i + 1]]) << 1;
                    const std::size_t b2 = std::size_t(q[rows[i + 2]]) << 1;
                    const std::size_t b3 = std::size_t(q[rows[i + 3]]) << 1;
                    h0[b0] += 1.; h0[b0 + 1] += wy[i];
                    h1[b1] += 1.; h1[b1 + 1] += wy[i + 1];
                    h2[b2] += 1.; h2[b2 + 1] += wy[i + 2];
                    h3[b3] += 1.; h3[b3 + 1] += wy[i + 3];
                }
                for (; i < m; ++i) {
                    const std::size_t b = std::size_t(q[rows[i]]) << 1;
                    h0[b] += 1.; h0[b + 1] += wy[i];
                }
                const int len = nb_tot * 2;
                for (int k = 0; k < len; ++k) dst[k] = (h0[k] + h1[k]) + (h2[k] + h3[k]);
                return;
            }
            for (int i = 0; i < m; ++i) {
                double* __restrict b = dst + (std::size_t(q[rows[i]]) << 1);
                b[0] += 1.;
                b[1] += wy[i];
            }
            return;
        }
        if (outs == 1 && all_ex) {
            // st == 3: [0]=sw, [1]=cnt, [2]=swy
            if (nb_tot <= 32 && m >= 64) {
                // 4-way interleaved L1 stack histograms eliminate store-to-load stalls.
                double h0[32 * 3] = {}, h1[32 * 3] = {}, h2[32 * 3] = {}, h3[32 * 3] = {};
                int i = 0;
                for (; i + 4 <= m; i += 4) {
                    const std::size_t b0 = std::size_t(q[rows[i]]) * 3u;
                    const std::size_t b1 = std::size_t(q[rows[i + 1]]) * 3u;
                    const std::size_t b2 = std::size_t(q[rows[i + 2]]) * 3u;
                    const std::size_t b3 = std::size_t(q[rows[i + 3]]) * 3u;
                    h0[b0] += w[i];     h0[b0 + 1] += 1.; h0[b0 + 2] += wy[i];
                    h1[b1] += w[i + 1]; h1[b1 + 1] += 1.; h1[b1 + 2] += wy[i + 1];
                    h2[b2] += w[i + 2]; h2[b2 + 1] += 1.; h2[b2 + 2] += wy[i + 2];
                    h3[b3] += w[i + 3]; h3[b3 + 1] += 1.; h3[b3 + 2] += wy[i + 3];
                }
                for (; i < m; ++i) {
                    const std::size_t b = std::size_t(q[rows[i]]) * 3u;
                    h0[b] += w[i]; h0[b + 1] += 1.; h0[b + 2] += wy[i];
                }
                const int len = nb_tot * 3;
                for (int k = 0; k < len; ++k) dst[k] = (h0[k] + h1[k]) + (h2[k] + h3[k]);
                return;
            }
            for (int i = 0; i < m; ++i) {
                double* __restrict b = dst + std::size_t(q[rows[i]]) * 3u;
                b[0] += w[i];
                b[1] += 1.;
                b[2] += wy[i];
            }
            return;
        }
        if (outs == 1 && !all_ex) {
            // st == 4: [0]=sw, [1]=cnt, [2]=swy2, [3]=swy
            if (nb_tot <= 32 && m >= 64) {
                double h0[32 * 4] = {}, h1[32 * 4] = {}, h2[32 * 4] = {}, h3[32 * 4] = {};
                int i = 0;
                for (; i + 4 <= m; i += 4) {
                    const std::size_t b0 = std::size_t(q[rows[i]]) << 2;
                    const std::size_t b1 = std::size_t(q[rows[i + 1]]) << 2;
                    const std::size_t b2 = std::size_t(q[rows[i + 2]]) << 2;
                    const std::size_t b3 = std::size_t(q[rows[i + 3]]) << 2;
                    h0[b0] += w[i];     h0[b0 + 1] += 1.; h0[b0 + 2] += wy2[i];     h0[b0 + 3] += wy[i];
                    h1[b1] += w[i + 1]; h1[b1 + 1] += 1.; h1[b1 + 2] += wy2[i + 1]; h1[b1 + 3] += wy[i + 1];
                    h2[b2] += w[i + 2]; h2[b2 + 1] += 1.; h2[b2 + 2] += wy2[i + 2]; h2[b2 + 3] += wy[i + 2];
                    h3[b3] += w[i + 3]; h3[b3 + 1] += 1.; h3[b3 + 2] += wy2[i + 3]; h3[b3 + 3] += wy[i + 3];
                }
                for (; i < m; ++i) {
                    const std::size_t b = std::size_t(q[rows[i]]) << 2;
                    h0[b] += w[i]; h0[b + 1] += 1.; h0[b + 2] += wy2[i]; h0[b + 3] += wy[i];
                }
                const int len = nb_tot * 4;
                for (int k = 0; k < len; ++k) dst[k] = (h0[k] + h1[k]) + (h2[k] + h3[k]);
                return;
            }
            for (int i = 0; i < m; ++i) {
                double* __restrict b = dst + (std::size_t(q[rows[i]]) << 2);
                b[0] += w[i];
                b[1] += 1.;
                b[2] += wy2[i];
                b[3] += wy[i];
            }
            return;
        }
        // Multi-output regression.
        const std::size_t wy_off = all_ex ? (unit_bin_ ? 1u : 2u) : 3u;
        const std::size_t m_sz = std::size_t(m);
        for (int i = 0; i < m; ++i) {
            double* __restrict b = dst + std::size_t(q[rows[i]]) * std::size_t(st);
            if (unit_bin_) {
                b[0] += 1.;
            } else {
                b[0] += w[i];
                b[1] += 1.;
                if (!all_ex) b[2] += wy2[i];
            }
            for (int o = 0; o < outs; ++o) b[wy_off + std::size_t(o)] += wy[std::size_t(o) * m_sz + std::size_t(i)];
        }
    }

    // Row-major single-pass scatter into L1-resident exact-code slab (1 cache line per row!).
    void scatter_qrow_slab(double* __restrict dst, const std::int32_t* __restrict rows,
                           const double* __restrict wy, const double* __restrict w, int m) const noexcept {
        std::memset(dst, 0, slab_doubles_ * sizeof(double));
        const int d = ds_.d;
        const std::size_t sd = std::size_t(d);
        const std::uint8_t* __restrict qrow = ds_.qrow.data();
        const std::size_t* __restrict foff = ds_.q_feat_off.data();
        const int* __restrict nb = ds_.q_nbins.data();
        const int outs = ds_.outputs;
        if (outs == 1 && unit_bin_) {
            for (int i = 0; i < m; ++i) {
                const std::uint8_t* __restrict qr = qrow + std::size_t(rows[i]) * sd;
                const double wyi = wy[i];
#if defined(__aarch64__)
                const float64x2_t inc = {1., wyi};
                for (int f = 0; f < d; ++f) {
                    if (!nb[f]) continue;
                    double* __restrict b = dst + ((foff[f] + std::size_t(qr[f])) << 1);
                    vst1q_f64(b, vaddq_f64(vld1q_f64(b), inc));
                }
#else
                for (int f = 0; f < d; ++f) {
                    if (!nb[f]) continue;
                    double* __restrict b = dst + ((foff[f] + std::size_t(qr[f])) << 1);
                    b[0] += 1.;
                    b[1] += wyi;
                }
#endif
            }
            return;
        }
        if (outs == 1 && !unit_bin_) {
            for (int i = 0; i < m; ++i) {
                const std::uint8_t* __restrict qr = qrow + std::size_t(rows[i]) * sd;
                const double wi = w[i], wyi = wy[i];
                for (int f = 0; f < d; ++f) {
                    if (!nb[f]) continue;
                    double* __restrict b = dst + (foff[f] + std::size_t(qr[f])) * 3u;
                    b[0] += wi;
                    b[1] += 1.;
                    b[2] += wyi;
                }
            }
            return;
        }
        const int st = bin_stride_;
        const std::size_t wy_off = unit_bin_ ? 1u : 2u;
        const std::size_t m_sz = std::size_t(m);
        for (int i = 0; i < m; ++i) {
            const std::uint8_t* __restrict qr = qrow + std::size_t(rows[i]) * sd;
            const double wi = w[i];
            for (int f = 0; f < d; ++f) {
                if (!nb[f]) continue;
                double* __restrict b = dst + (foff[f] + std::size_t(qr[f])) * std::size_t(st);
                if (unit_bin_) b[0] += 1.;
                else { b[0] += wi; b[1] += 1.; }
                for (int o = 0; o < outs; ++o) b[wy_off + std::size_t(o)] += wy[std::size_t(o) * m_sz + std::size_t(i)];
            }
        }
    }

    void build_slab_all(int slot, int known, const std::int32_t* rows, const double* wy, const double* w,
                        const double* wy2, int m) noexcept {
        double* slab = hist_slab_ptr(slot);
        const std::int32_t* features = ws_.features.data();
        const int d = ds_.d;
        const std::size_t st = std::size_t(bin_stride_);
        const int n_rem = d - known;
        if (tree_workers_ > 1 && n_rem >= 4 && std::int64_t(m) * std::int64_t(n_rem) >= 32768) {
            parallel_for(std::size_t(n_rem), tree_workers_, double(m) * double(n_rem) * 4., [&](std::size_t idx) {
                const int f = features[known + int(idx)];
                if (ds_.q_nbins[std::size_t(f)] == 0) return;
                build_feature_hist(f, rows, wy, w, wy2, m, slab + ds_.q_feat_off[std::size_t(f)] * st);
            });
            return;
        }
        if (!ds_.qrow.empty() && ds_.all_q_exact && known * 2 <= d &&
            slab_doubles_ * sizeof(double) <= (64u << 10)) {
            scatter_qrow_slab(slab, rows, wy, w, m);
            return;
        }
        for (int j = known; j < d; ++j) {
            const int f = features[j];
            if (ds_.q_nbins[std::size_t(f)] == 0) continue;
            build_feature_hist(f, rows, wy, w, wy2, m, slab + ds_.q_feat_off[std::size_t(f)] * st);
        }
    }

    void subtract_hist_slab(int parent_slot, const Sample* __restrict small_p, int small_m, int known,
                            int target_small_slot) {
        const int outs = ds_.outputs;
        const bool need_wy2 = !ds_.all_q_exact;
        const std::size_t sz = std::size_t(small_m) * std::size_t(outs);
        if (ws_.sub_wy.size() < sz) ws_.sub_wy.resize(sz);
        if (ws_.sub_w.size() < std::size_t(small_m)) ws_.sub_w.resize(std::size_t(small_m));
        if (ws_.sub_rows.size() < std::size_t(small_m)) ws_.sub_rows.resize(std::size_t(small_m));
        if (need_wy2 && ws_.sub_wy2.size() < std::size_t(small_m)) ws_.sub_wy2.resize(std::size_t(small_m));
        double* __restrict swy = ws_.sub_wy.data();
        double* __restrict sw = ws_.sub_w.data();
        double* __restrict swy2 = need_wy2 ? ws_.sub_wy2.data() : nullptr;
        std::int32_t* __restrict srows = ws_.sub_rows.data();
        if (packed_reg_) {
            for (int i = 0; i < small_m; ++i) {
                const double wi = double(small_p[i].y);
                const double yi = small_p[i].w;
                srows[i] = small_p[i].row;
                sw[i] = wi;
                const double p = wi * yi;
                swy[i] = p;
                if (need_wy2) swy2[i] = p * yi;
            }
        } else {
            const double* __restrict y = ds_.target;
            for (int i = 0; i < small_m; ++i) {
                const double wi = small_p[i].w;
                const std::int32_t r = small_p[i].row;
                srows[i] = r;
                sw[i] = wi;
                const double* __restrict yr = y + std::size_t(r) * std::size_t(outs);
                double q = 0.;
                for (int o = 0; o < outs; ++o) {
                    const double p = wi * yr[o];
                    swy[std::size_t(o) * std::size_t(small_m) + std::size_t(i)] = p;
                    if (need_wy2) q = std::fma(p, yr[o], q);
                }
                if (need_wy2) swy2[i] = q;
            }
        }
        double* pslab = hist_slab_ptr(parent_slot);
        double* sslab = target_small_slot >= 0 ? hist_slab_ptr(target_small_slot) : nullptr;
        const std::int32_t* features = ws_.features.data();
        const int d = ds_.d;
        const std::size_t st = std::size_t(bin_stride_);
        const int n_rem = d - known;
        // Single-pass row-major qrow scatter + contiguous NEON slab subtraction (32x fewer cache misses!).
        if (tree_workers_ == 1 && !ds_.qrow.empty() && ds_.all_q_exact && known * 2 <= d &&
            slab_doubles_ * sizeof(double) <= (64u << 10)) {
            if (!sslab && ws_.sub_slab_tmp.size() < slab_doubles_) ws_.sub_slab_tmp.resize(slab_doubles_);
            double* __restrict sdst = sslab ? sslab : ws_.sub_slab_tmp.data();
            scatter_qrow_slab(sdst, srows, swy, sw, small_m);
            std::size_t k = 0;
#if defined(__aarch64__)
            for (; k + 4u <= slab_doubles_; k += 4u) {
                vst1q_f64(pslab + k, vsubq_f64(vld1q_f64(pslab + k), vld1q_f64(sdst + k)));
                vst1q_f64(pslab + k + 2u, vsubq_f64(vld1q_f64(pslab + k + 2u), vld1q_f64(sdst + k + 2u)));
            }
#endif
            for (; k < slab_doubles_; ++k) pslab[k] -= sdst[k];
            return;
        }
        if (tree_workers_ > 1 && n_rem >= 4 && std::int64_t(small_m) * std::int64_t(n_rem) >= 32768) {
            parallel_for(std::size_t(n_rem), tree_workers_, double(small_m) * double(n_rem) * 4., [&](std::size_t idx) {
                const int f = features[known + int(idx)];
                const std::size_t fs = std::size_t(f);
                const int nb = ds_.q_nbins[fs];
                if (nb == 0) return;
                const std::size_t off = ds_.q_feat_off[fs] * st;
                const std::size_t len = (std::size_t(nb) + (ds_.has_nan[fs] ? 1u : 0u)) * st;
                double* __restrict pdst = pslab + off;
                double stack_buf[257 * 4];
                std::vector<double> heap_buf;
                double* __restrict sdst = sslab ? (sslab + off)
                    : (len <= 257u * 4u ? stack_buf : (heap_buf.resize(len), heap_buf.data()));
                build_feature_hist(f, srows, swy, sw, swy2, small_m, sdst);
                std::size_t k = 0;
#if defined(__aarch64__)
                for (; k + 4u <= len; k += 4u) {
                    vst1q_f64(pdst + k, vsubq_f64(vld1q_f64(pdst + k), vld1q_f64(sdst + k)));
                    vst1q_f64(pdst + k + 2u, vsubq_f64(vld1q_f64(pdst + k + 2u), vld1q_f64(sdst + k + 2u)));
                }
#endif
                for (; k < len; ++k) pdst[k] -= sdst[k];
            });
            return;
        }
        for (int j = known; j < d; ++j) {
            const int f = features[j];
            const std::size_t fs = std::size_t(f);
            const int nb = ds_.q_nbins[fs];
            if (nb == 0) continue;
            const std::size_t off = ds_.q_feat_off[fs] * st;
            const std::size_t len = (std::size_t(nb) + (ds_.has_nan[fs] ? 1u : 0u)) * st;
            double* __restrict pdst = pslab + off;
            double* __restrict sdst = sslab ? (sslab + off) : ws_.hist_scratch.data();
            build_feature_hist(f, srows, swy, sw, swy2, small_m, sdst);
            std::size_t k = 0;
#if defined(__aarch64__)
            for (; k + 4u <= len; k += 4u) {
                vst1q_f64(pdst + k, vsubq_f64(vld1q_f64(pdst + k), vld1q_f64(sdst + k)));
                vst1q_f64(pdst + k + 2u, vsubq_f64(vld1q_f64(pdst + k + 2u), vld1q_f64(sdst + k + 2u)));
            }
#endif
            for (; k < len; ++k) pdst[k] -= sdst[k];
        }
    }

    // Exact-code histogram subtraction engine for order-free quantized ExtraTrees.
    // Every feature has exact 1-byte bins (q_exact[f] == 1), so [lo, hi] and left sums
    // are read directly in O(q_nbins[f]) from the subtracted histogram slab!
    int split_node_qhist_random(Sample* /*src*/, int m, double wt, int n_known, int hist_slot, Best& best) {
        const int outs = ds_.outputs;
        const int st = bin_stride_;
        const std::size_t cnt_off = unit_bin_ ? 0u : 1u;
        const std::size_t wy_off = unit_bin_ ? 1u : 2u;
        const int min_leaf = p_.min_leaf;
        const double mwl = p_.min_weight_leaf;
        const float tol = ds_.tolerance();
        const double* __restrict t = ws_.t.data();
        const std::int32_t* __restrict node_rows = ws_.node_rows.data();
        const double* __restrict node_wy = ws_.node_wy.data();
        const double* __restrict node_w = ws_.node_w.data();
        const double* __restrict node_wy2 = ws_.node_wy2.data();

        double sl_arr[kRegisterOutputs];
        std::vector<double> sl_vec;
        double* sl = outs <= kRegisterOutputs ? sl_arr : (sl_vec.resize(std::size_t(outs)), sl_vec.data());

        std::int32_t* features = ws_.features.data();
        std::int32_t* constants = ws_.constant_features.data();
        int f_i = ds_.d;
        int n_visited = 0, n_found = 0, n_drawn = 0;
        int n_total = n_known;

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
            const std::size_t fs = std::size_t(f);

            bool varies = false;
            if (!ds_.constant[fs]) {
                const int nb = ds_.q_nbins[fs];
                const bool nan = ds_.has_nan[fs] != 0;
                const double* h = nullptr;
                if (hist_slot >= 0) {
                    h = hist_slab_ptr(hist_slot) + ds_.q_feat_off[fs] * std::size_t(st);
                } else {
                    build_feature_hist(f, node_rows, node_wy, node_w, node_wy2, m, ws_.hist_scratch.data());
                    h = ws_.hist_scratch.data();
                }
                const int nm = nan ? int(std::llround(h[std::size_t(nb) * std::size_t(st) + cnt_off])) : 0;
                int lo_b = 0;
                while (lo_b < nb && h[std::size_t(lo_b) * std::size_t(st) + cnt_off] <= 0.5) ++lo_b;
                int hi_b = nb - 1;
                while (hi_b >= lo_b && h[std::size_t(hi_b) * std::size_t(st) + cnt_off] <= 0.5) --hi_b;
                if (lo_b <= hi_b) {
                    const float* vals = ds_.q_bmin.data() + fs * 256u;
                    const float lo = vals[lo_b], hi = vals[hi_b];
                    if (nm > 0 || hi > lo + tol) {
                        if (nm == 0 || !ds_.legacy_zero_tolerance || hi > lo + tol) {
                            varies = true;
                            const double threshold = random_threshold(lo, hi);
                            const bool ml = nm != 0 && rand_int(0, 2) != 0;
                            int nl = 0;
                            double wl = 0.;
                            for (int o = 0; o < outs; ++o) sl[o] = 0.;
                            for (int b = lo_b; b <= hi_b && double(vals[b]) <= threshold; ++b) {
                                const double* hb = h + std::size_t(b) * std::size_t(st);
                                if (hb[cnt_off] <= 0.5) continue;
                                wl += hb[0];
                                nl += int(std::llround(hb[cnt_off]));
                                for (int o = 0; o < outs; ++o) sl[o] += hb[wy_off + std::size_t(o)];
                            }
                            if (ml && nm > 0) {
                                const double* hm = h + std::size_t(nb) * std::size_t(st);
                                wl += hm[0];
                                nl += nm;
                                for (int o = 0; o < outs; ++o) sl[o] += hm[wy_off + std::size_t(o)];
                            }
                            if (nl >= min_leaf && m - nl >= min_leaf) {
                                const double wr = wt - wl;
                                if (wl >= mwl && wr >= mwl) {
                                    double pl = 0., pr = 0.;
                                    for (int o = 0; o < outs; ++o) {
                                        const double s_l = sl[o];
                                        const double s_r = t[o] - s_l;
                                        pl = std::fma(s_l, s_l, pl);
                                        pr = std::fma(s_r, s_r, pr);
                                    }
                                    const double sc = pl / wl + pr / wr;
                                    if (sc > best.proxy) {
                                        best = {sc, f, threshold, nm ? ml : nl > m - nl, nl, nm};
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if (!varies) {
                std::swap(features[f_j], features[n_total]);
                ++n_found;
                ++n_total;
                continue;
            }
            --f_i;
            std::swap(features[f_i], features[f_j]);
        }
        std::memcpy(features, constants, sizeof(std::int32_t) * std::size_t(n_known));
        std::memcpy(constants + n_known, features + n_known, sizeof(std::int32_t) * std::size_t(n_found));
        return n_total;
    }

    int split_node_qhist(Sample* src, int m, double wt, int n_known, int hist_slot, Best& best) {
        const int outs = ds_.outputs;
        const int st = bin_stride_;
        const std::size_t cnt_off = unit_bin_ ? 0u : 1u;
        const std::size_t wy_off = ds_.all_q_exact ? (unit_bin_ ? 1u : 2u) : 3u;
        const int min_leaf = p_.min_leaf;
        const double mwl = p_.min_weight_leaf;
        const float tol = ds_.tolerance();
        const double* __restrict t = ws_.t.data();
        const std::int32_t* __restrict node_rows = ws_.node_rows.data();
        const double* __restrict node_wy = ws_.node_wy.data();
        const double* __restrict node_w = ws_.node_w.data();
        const double* __restrict node_wy2 = ws_.node_wy2.data();

        double p_base = 0.;
        for (int o = 0; o < outs; ++o) p_base = std::fma(t[o], t[o], p_base);
        p_base /= wt;

        // Track exact tie-breaking tuple (best.proxy, best_ord, best_pass, best.n_left)
        // so integer-target exact sums produce bit-identical sklearn splits.
        int best_ord = INT_MAX;
        int best_pass = 0;
        bool best_is_interbin = false;
        bool best_missing_only = false;
        int best_bin_prev = -1, best_bin_next = -1;

        auto better = [&](double sc, int ord, int pass, int nl) noexcept -> bool {
            if (sc > best.proxy) return true;
            if (sc < best.proxy) return false;
            if (ord != best_ord) return ord < best_ord;
            if (pass != best_pass) return pass < best_pass;
            return nl < best.n_left;
        };

        auto eval_proxy_arr = [&](const double* __restrict sl, double wl, double wr) noexcept -> double {
            double pl = 0., pr = 0.;
            for (int o = 0; o < outs; ++o) {
                const double s_l = sl[o];
                const double s_r = t[o] - s_l;
                pl = std::fma(s_l, s_l, pl);
                pr = std::fma(s_r, s_r, pr);
            }
            return pl / wl + pr / wr;
        };

        struct DrawnQ {
            int f;
            int ord;
            int nm;
            double max_sc;
            const double* h;  // non-null if pointing into cached hist_slab
        };
        DrawnQ drawn_buf[256];
        std::vector<DrawnQ> drawn_vec;
        int n_drawn_q = 0;
        auto push_drawn = [&](DrawnQ dq) {
            if (ds_.d <= 256) drawn_buf[n_drawn_q++] = dq;
            else drawn_vec.push_back(dq);
        };

        // Stage 1: Draw features in exact sklearn xorshift order, evaluate inter-bin splits.
        std::int32_t* features = ws_.features.data();
        std::int32_t* constants = ws_.constant_features.data();
        int f_i = ds_.d;
        int n_visited = 0, n_found = 0, n_drawn = 0;
        int n_total = n_known;
        int ord_counter = 0;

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
            const std::size_t fs = std::size_t(f);
            const int ord = ord_counter++;

            bool varies = false;
            if (ds_.constant[fs]) {
                varies = false;
            } else if (ds_.q_nbins[fs] == 0) {
                const double prev_p = best.proxy;
                varies = evaluate_sorted(f, src, m, wt, best);
                if (best.proxy > prev_p) {
                    best_ord = ord;
                    best_pass = 0;
                    best_is_interbin = false;
                    best_missing_only = false;
                }
            } else {
                const int nb = ds_.q_nbins[fs];
                const bool nan = ds_.has_nan[fs] != 0;
                const bool exact_f = ds_.q_exact[fs] != 0;
                const double* h = nullptr;
                if (hist_slot >= 0) {
                    h = hist_slab_ptr(hist_slot) + ds_.q_feat_off[fs] * std::size_t(st);
                } else {
                    build_feature_hist(f, node_rows, node_wy, node_w, node_wy2, m, ws_.hist_scratch.data());
                    h = ws_.hist_scratch.data();
                }
                const int nm = nan ? int(std::llround(h[std::size_t(nb) * std::size_t(st) + cnt_off])) : 0;
                int present[256];
                int np = 0;
                for (int b = 0; b < nb; ++b) {
                    if (h[std::size_t(b) * std::size_t(st) + cnt_off] > 0.5) present[np++] = b;
                }
                if (np == 0) {
                    varies = false;
                } else if (np == 1 && nm == 0) {
                    if (exact_f) {
                        varies = false;
                    } else {
                        // All samples fell in one quantile bin: exact sorted check.
                        const double prev_p = best.proxy;
                        varies = evaluate_sorted(f, src, m, wt, best);
                        if (best.proxy > prev_p) {
                            best_ord = ord;
                            best_pass = 0;
                            best_is_interbin = false;
                            best_missing_only = false;
                        }
                    }
                } else {
                    const float* bmin = ds_.q_bmin.data() + fs * 256u;
                    const float* bmax = ds_.q_bmax.data() + fs * 256u;
                    if (exact_f && nm == 0 && bmax[present[np - 1]] <= bmin[present[0]] + tol) {
                        varies = false;
                    } else {
                        varies = true;
                        double feat_best_sc = -std::numeric_limits<double>::infinity();
                        // Inter-bin scan: pass 0 (missing right) and pass 1 (missing left if nm > 0).
                        double wm = 0., sm[kRegisterOutputs] = {};
                        std::vector<double> sm_vec;
                        double* sm_p = outs <= kRegisterOutputs ? sm : (sm_vec.assign(std::size_t(outs), 0.), sm_vec.data());
                        if (nm > 0) {
                            const double* hm = h + std::size_t(nb) * std::size_t(st);
                            wm = hm[0];
                            for (int o = 0; o < outs; ++o) sm_p[o] = hm[wy_off + std::size_t(o)];
                        }
                        double sl_arr[kRegisterOutputs];
                        std::vector<double> sl_vec;
                        double* sl = outs <= kRegisterOutputs ? sl_arr : (sl_vec.resize(std::size_t(outs)), sl_vec.data());

                        const int n_passes = nm > 0 ? 2 : 1;
                        for (int pass = 0; pass < n_passes; ++pass) {
                            const bool ml = pass == 1;
                            int nl = ml ? nm : 0;
                            double wl = ml ? wm : 0.;
                            for (int o = 0; o < outs; ++o) sl[o] = ml ? sm_p[o] : 0.;
                            for (int i = 0; i + 1 < np; ++i) {
                                const int b0 = present[i], b1 = present[i + 1];
                                const double* hb = h + std::size_t(b0) * std::size_t(st);
                                wl += hb[0];
                                nl += int(std::llround(hb[cnt_off]));
                                for (int o = 0; o < outs; ++o) sl[o] += hb[wy_off + std::size_t(o)];
                                if (exact_f && bmin[b1] <= bmax[b0] + tol) continue;
                                if (nl < min_leaf) continue;
                                if (m - nl < min_leaf) break;
                                const double wr = wt - wl;
                                if (wl < mwl) continue;
                                if (wr < mwl) break;
                                const double sc = eval_proxy_arr(sl, wl, wr);
                                if (sc > feat_best_sc) feat_best_sc = sc;
                                if (better(sc, ord, pass, nl)) {
                                    best.proxy = sc;
                                    best.feature = f;
                                    best.threshold = exact_f ? (double(bmax[b0]) / 2. + double(bmin[b1]) / 2.) : 0.;
                                    best.missing_left = (nm == 0) ? (nl > m - nl) : ml;
                                    best.n_left = nl;
                                    best.n_missing = nm;
                                    best_ord = ord;
                                    best_pass = pass;
                                    best_is_interbin = true;
                                    best_missing_only = false;
                                    best_bin_prev = b0;
                                    best_bin_next = b1;
                                }
                            }
                            // Missing-only split (all finite left, all missing right).
                            if (pass == 0 && nm > 0 && !p_.legacy_splitter) {
                                const int nl_mo = m - nm;
                                const double wl_mo = wt - wm;
                                if (nl_mo >= min_leaf && nm >= min_leaf && wl_mo >= mwl && wm >= mwl) {
                                    for (int o = 0; o < outs; ++o) sl[o] = t[o] - sm_p[o];
                                    const double sc = eval_proxy_arr(sl, wl_mo, wm);
                                    if (sc > feat_best_sc) feat_best_sc = sc;
                                    if (better(sc, ord, 0, nl_mo)) {
                                        best.proxy = sc;
                                        best.feature = f;
                                        best.threshold = std::numeric_limits<double>::infinity();
                                        best.missing_left = false;
                                        best.n_left = nl_mo;
                                        best.n_missing = nm;
                                        best_ord = ord;
                                        best_pass = 0;
                                        best_is_interbin = true;
                                        best_missing_only = true;
                                    }
                                }
                            }
                        }
                        if (nm > 0 && p_.legacy_splitter) {
                            const int nl_mo = m - nm;
                            const double wl_mo = wt - wm;
                            if (nl_mo >= min_leaf && nm >= min_leaf && wl_mo >= mwl && wm >= mwl) {
                                for (int o = 0; o < outs; ++o) sl[o] = t[o] - sm_p[o];
                                const double sc = eval_proxy_arr(sl, wl_mo, wm);
                                if (sc > feat_best_sc) feat_best_sc = sc;
                                if (better(sc, ord, 2, nl_mo)) {
                                    best.proxy = sc;
                                    best.feature = f;
                                    best.threshold = std::numeric_limits<double>::infinity();
                                    best.missing_left = false;
                                    best.n_left = nl_mo;
                                    best.n_missing = nm;
                                    best_ord = ord;
                                    best_pass = 2;
                                    best_is_interbin = true;
                                    best_missing_only = true;
                                }
                            }
                        }
                        if (!exact_f) push_drawn({f, ord, nm, feat_best_sc, hist_slot >= 0 ? h : nullptr});
                    }
                }
            }

            if (!varies) {
                std::swap(features[f_j], features[n_total]);
                ++n_found;
                ++n_total;
                continue;
            }
            --f_i;
            std::swap(features[f_i], features[f_j]);
        }
        std::memcpy(features, constants, sizeof(std::int32_t) * std::size_t(n_known));
        std::memcpy(constants + n_known, features + n_known, sizeof(std::int32_t) * std::size_t(n_found));

        // Stage 2: Exact Cauchy-Schwarz upper bound screening + intra-bin refinement
        // for continuous quantile-binned features. Evaluate highest Stage-1 gain
        // features first so best_gain tightens immediately before scanning noise features.
        DrawnQ* dlist = ds_.d <= 256 ? drawn_buf : drawn_vec.data();
        const int dq_count = ds_.d <= 256 ? n_drawn_q : int(drawn_vec.size());
        if (dq_count > 1) {
            std::sort(dlist, dlist + dq_count, [](const DrawnQ& a, const DrawnQ& b) {
                return a.max_sc > b.max_sc;
            });
        }
        if (dq_count > 0) {
            struct SurvBin {
                int b;
                int pass;  // 0 = missing right, 1 = missing left
                int n_before;
                int cnt;
                double w_before;
                double s_before[kRegisterOutputs];
            };
            SurvBin surv[512];
            std::uint8_t want_bin[256];
            int bin_cnt[256], bin_off[256], bin_cur[256];
            std::vector<double> extra_s;

            for (int di = 0; di < dq_count; ++di) {
                const int f = dlist[di].f;
                const int ord = dlist[di].ord;
                const int nm = dlist[di].nm;
                const std::size_t fs = std::size_t(f);
                const int nb = ds_.q_nbins[fs];
                const double* h = dlist[di].h;
                if (!h) {
                    build_feature_hist(f, node_rows, node_wy, node_w, node_wy2, m, ws_.hist_scratch.data());
                    h = ws_.hist_scratch.data();
                }

                double wm = 0., sm[kRegisterOutputs] = {};
                std::vector<double> sm_vec;
                double* sm_p = outs <= kRegisterOutputs ? sm : (sm_vec.assign(std::size_t(outs), 0.), sm_vec.data());
                if (nm > 0) {
                    const double* hm = h + std::size_t(nb) * std::size_t(st);
                    wm = hm[0];
                    for (int o = 0; o < outs; ++o) sm_p[o] = hm[wy_off + std::size_t(o)];
                }

                const double best_gain = (best.feature >= 0 && best.proxy > p_base) ? (best.proxy - p_base) : 0.;
                const double slack_gain = 256. * eps * (sq_total_ + p_base + std::abs(best.proxy));
                int n_surv = 0;
                std::memset(want_bin, 0, std::size_t(nb));
                const int n_passes = nm > 0 ? 2 : 1;

                double sl_arr[kRegisterOutputs];
                std::vector<double> sl_vec;
                double* sl = outs <= kRegisterOutputs ? sl_arr : (sl_vec.resize(std::size_t(outs)), sl_vec.data());

                for (int pass = 0; pass < n_passes; ++pass) {
                    const bool ml = pass == 1;
                    int n_pref = ml ? nm : 0;
                    double w_pref = ml ? wm : 0.;
                    for (int o = 0; o < outs; ++o) sl[o] = ml ? sm_p[o] : 0.;
                    double gain_prev = (w_pref > 0. && wt - w_pref > 0.)
                                           ? std::max(0., eval_proxy_arr(sl, w_pref, wt - w_pref) - p_base)
                                           : 0.;

                    for (int b = 0; b < nb; ++b) {
                        const double* hb = h + std::size_t(b) * std::size_t(st);
                        const int cnt = int(std::llround(hb[1]));
                        if (cnt <= 0) continue;
                        const double wb = hb[0];
                        const double qb = hb[2];
                        const int n_after = n_pref + cnt;
                        const double w_after = w_pref + wb;
                        double s_after[kRegisterOutputs];
                        double sb_sq = 0.;
                        for (int o = 0; o < outs; ++o) {
                            const double sbo = hb[wy_off + std::size_t(o)];
                            sb_sq = std::fma(sbo, sbo, sb_sq);
                            if (outs <= kRegisterOutputs) s_after[o] = sl[o] + sbo;
                            else sl[o] += sbo;
                        }
                        const double* sa_ptr = outs <= kRegisterOutputs ? s_after : sl;
                        const double wr_after = wt - w_after;
                        const double gain_after = (w_after > 0. && wr_after > 0.)
                                                      ? std::max(0., eval_proxy_arr(sa_ptr, w_after, wr_after) - p_base)
                                                      : 0.;

                        if (cnt >= 2 && n_after >= min_leaf && m - n_pref >= min_leaf &&
                            w_after >= mwl && wt - w_pref >= mwl) {
                            bool keep = (best.feature < 0);
                            if (!keep) {
                                const double vb = std::max(0., qb - sb_sq / wb) + 256. * eps * (std::abs(qb) + sq_total_);
                                const double g_edge = std::max(gain_prev, gain_after);
                                const double w_gt = std::max(0., wr_after);
                                // Exact closed-form bound:
                                //   sqrt(gain) <= sqrt(g_edge) + sqrt(wt * wb * vb) / (sqrt((w_pref+wb)*(w_gt+wb)) + sqrt(w_pref*w_gt))
                                // First apply a zero-sqrt, zero-div pre-filter:
                                //   denom^2 >= (w_pref+wb)*(w_gt+wb) + 3*w_pref*w_gt
                                //   (sqrt(best) - sqrt(edge))^2 >= (best - edge)^2 / (4 * best)
                                const double gap = best_gain - g_edge - slack_gain;
                                bool maybe = true;
                                if (gap > 0.) {
                                    const double denom2_lo = (w_pref + wb) * (w_gt + wb) + 3. * w_pref * w_gt;
                                    const double lhs = (wt * wb * vb) * (4. * best_gain) * (1. + 1e-6);
                                    if (lhs < gap * gap * denom2_lo) maybe = false;
                                }
                                if (maybe) {
                                    const double denom = std::sqrt((w_pref + wb) * (w_gt + wb)) + std::sqrt(w_pref * w_gt);
                                    const double delta = (denom > 0.) ? (std::sqrt(wt * wb * vb) / denom) : std::sqrt(wt * vb);
                                    const double ub_s = std::sqrt(g_edge) + delta;
                                    const double ub_g = ub_s * ub_s * (1. + 1e-8) + slack_gain;
                                    keep = (ub_g >= best_gain);
                                }
                            }
                            if (keep) {
                                want_bin[b] = 1u;
                                bin_cnt[b] = cnt;
                                if (outs <= kRegisterOutputs) {
                                    SurvBin sb{b, pass, n_pref, cnt, w_pref, {}};
                                    for (int o = 0; o < outs; ++o) sb.s_before[o] = sl[o];
                                    surv[n_surv++] = sb;
                                } else {
                                    // For > 8 outputs, store s_before in extra_s.
                                    SurvBin sb{b, pass, n_pref, cnt, w_pref, {}};
                                    sb.s_before[0] = double(extra_s.size());
                                    for (int o = 0; o < outs; ++o) extra_s.push_back(sl[o] - hb[wy_off + std::size_t(o)]);
                                    surv[n_surv++] = sb;
                                }
                            }
                        }
                        n_pref = n_after;
                        w_pref = w_after;
                        if (outs <= kRegisterOutputs)
                            for (int o = 0; o < outs; ++o) sl[o] = s_after[o];
                        gain_prev = gain_after;
                    }
                }

                if (n_surv == 0) continue;

                // Gather only rows belonging to surviving bins of feature f.
                int total_gather = 0;
                for (int b = 0; b < nb; ++b) {
                    if (want_bin[b]) {
                        bin_off[b] = total_gather;
                        bin_cur[b] = total_gather;
                        total_gather += bin_cnt[b];
                    }
                }
                if (int(ws_.items.size()) < total_gather) ws_.items.resize(std::size_t(total_gather));
                if (int(ws_.tmp.size()) < total_gather) ws_.tmp.resize(std::size_t(total_gather));
                VItem* __restrict items = ws_.items.data();
                const std::uint8_t* __restrict qf = ds_.qbin.data() + fs * std::size_t(ds_.n);
                const float* __restrict col = ds_.col(f);

                if (n_surv == 1 || (n_surv == 2 && surv[0].b == surv[1].b)) {
                    // Single surviving bin (the common case): tight scalar/branchless gather.
                    const std::uint8_t target_b = std::uint8_t(surv[0].b);
                    int k = 0;
                    for (int i = 0; i < m; ++i) {
                        const std::int32_t r = node_rows[i];
                        if (qf[r] == target_b) items[k++] = {col[r], i};
                    }
                    bin_cur[target_b] = k;
                } else {
                    for (int i = 0; i < m; ++i) {
                        const std::int32_t r = node_rows[i];
                        const std::uint8_t b = qf[r];
                        if (b < nb && want_bin[b]) items[bin_cur[b]++] = {col[r], i};
                    }
                }

                // Sort each unique surviving bin once.
                for (int b = 0; b < nb; ++b) {
                    if (!want_bin[b]) continue;
                    const int cnt = bin_cur[b] - bin_off[b];
                    if (cnt >= 2) sort_any_order(f, items + bin_off[b], cnt);
                }

                // Scan each surviving (bin, pass) with exact prefix sums.
                for (int si = 0; si < n_surv; ++si) {
                    const SurvBin& sb = surv[si];
                    const VItem* __restrict bitems = items + bin_off[sb.b];
                    const int cnt = bin_cur[sb.b] - bin_off[sb.b];
                    if (cnt < 2) continue;
                    int nl = sb.n_before;
                    double wl = sb.w_before;
                    if (outs <= kRegisterOutputs) {
                        for (int o = 0; o < outs; ++o) sl[o] = sb.s_before[o];
                    } else {
                        const std::size_t eoff = std::size_t(sb.s_before[0]);
                        for (int o = 0; o < outs; ++o) sl[o] = extra_s[eoff + std::size_t(o)];
                    }
                    const std::size_t m_sz = std::size_t(m);
                    for (int k = 1; k < cnt; ++k) {
                        const std::size_t qpos = std::size_t(bitems[k - 1].pos);
                        for (int o = 0; o < outs; ++o) sl[o] += node_wy[std::size_t(o) * m_sz + qpos];
                        wl += node_w[qpos];
                        ++nl;
                        if (bitems[k].v <= bitems[k - 1].v + tol) continue;
                        if (nl < min_leaf) continue;
                        if (m - nl < min_leaf) break;
                        const double wr = wt - wl;
                        if (wl < mwl) continue;
                        if (wr < mwl) break;
                        const double sc = eval_proxy_arr(sl, wl, wr);
                        if (better(sc, ord, sb.pass, nl)) {
                            best.proxy = sc;
                            best.feature = f;
                            best.threshold = double(bitems[k - 1].v) / 2. + double(bitems[k].v) / 2.;
                            best.missing_left = (nm == 0) ? (nl > m - nl) : (sb.pass == 1);
                            best.n_left = nl;
                            best.n_missing = nm;
                            best_ord = ord;
                            best_pass = sb.pass;
                            best_is_interbin = false;
                            best_missing_only = false;
                        }
                    }
                }
            }
        }

        // Stage 3: Resolve exact CART midpoint threshold for winning inter-bin quantile split.
        if (best.feature >= 0 && best_is_interbin && !best_missing_only && !ds_.q_exact[std::size_t(best.feature)]) {
            const std::size_t bf = std::size_t(best.feature);
            const std::uint8_t* __restrict qf = ds_.qbin.data() + bf * std::size_t(ds_.n);
            const float* __restrict col = ds_.col(best.feature);
            const std::uint8_t b0 = std::uint8_t(best_bin_prev), b1 = std::uint8_t(best_bin_next);
            float max_l = -std::numeric_limits<float>::infinity();
            float min_r = std::numeric_limits<float>::infinity();
            for (int i = 0; i < m; ++i) {
                const std::int32_t r = node_rows[i];
                const std::uint8_t b = qf[r];
                if (b == b0) {
                    const float v = col[r];
                    if (v > max_l) max_l = v;
                } else if (b == b1) {
                    const float v = col[r];
                    if (v < min_r) min_r = v;
                }
            }
            best.threshold = double(max_l) / 2. + double(min_r) / 2.;
        }

        return n_total;
    }

    // L1-resident presorted DFS for a small order-free continuous subtree (m <= kMiniMax).
    // Uses exact CART arithmetic (and exact tie-breaking for integer targets).
    void build_mini_subtree(const Workspace::Frame& root_fr, const Sample* __restrict root_src, int root_m,
                            double root_wt, double root_imp, std::size_t value_stride, GenTree& out) {
        constexpr int kM = Workspace::kMiniMax;
        const int outs = ds_.outputs;
        const int d = ds_.d;
        const float tol = ds_.tolerance();
        const int min_leaf = p_.min_leaf;
        const int min_split = p_.min_split;
        const double mwl = p_.min_weight_leaf;

        // Pack root_m samples into L1-local arrays indexed by local id 0..root_m-1.
        double l_w[kM], l_wy2[kM];
        double l_wy[kRegisterOutputs][kM];
        std::int32_t l_rows[kM];
        const double* __restrict y = ds_.target;
        if (packed_reg_) {
            for (int i = 0; i < root_m; ++i) {
                const double wi = double(root_src[i].y);
                const double yi = root_src[i].w;
                l_rows[i] = root_src[i].row;
                l_w[i] = wi;
                const double p = wi * yi;
                l_wy[0][i] = p;
                l_wy2[i] = p * yi;
            }
        } else {
            for (int i = 0; i < root_m; ++i) {
                const double wi = root_src[i].w;
                const std::int32_t r = root_src[i].row;
                l_rows[i] = r;
                l_w[i] = wi;
                const double* __restrict yr = y + std::size_t(r) * std::size_t(outs);
                double q = 0.;
                for (int o = 0; o < outs; ++o) {
                    const double p = wi * yr[o];
                    l_wy[o][i] = p;
                    q = std::fma(p, yr[o], q);
                }
                l_wy2[i] = q;
            }
        }

        // Build per-feature presorted mini-lists ONLY for features not yet known constant.
        const int n_act = d - root_fr.known;
        if (int(ws_.mini_feat_slot.size()) < d) ws_.mini_feat_slot.resize(std::size_t(d), -1);
        const std::size_t list_stride = std::size_t(root_m);
        const std::size_t need = std::size_t(n_act) * list_stride;
        if (ws_.mini_lists.size() < need) ws_.mini_lists.resize(need);
        std::int32_t* __restrict features = ws_.features.data();
        std::int32_t* __restrict constants = ws_.constant_features.data();
        const bool use_rowx = (ds_.rowx != nullptr) && root_m <= 64 && d <= 256;

        for (int s = 0; s < n_act; ++s) {
            const int f = features[root_fr.known + s];
            ws_.mini_feat_slot[std::size_t(f)] = s;
            if (ds_.constant[std::size_t(f)]) continue;
            VItem* __restrict seg = ws_.mini_lists.data() + std::size_t(s) * list_stride;
            const bool nan = ds_.has_nan[std::size_t(f)] != 0;
            int nn = 0, nm_pos = root_m;
            if (use_rowx) {
                const float* __restrict rx = ds_.rowx + f;
                const std::size_t sd = std::size_t(d);
                for (int i = 0; i < root_m; ++i) {
                    const float v = rx[std::size_t(l_rows[i]) * sd];
                    if (nan && v != v) seg[--nm_pos] = {v, std::int32_t(i)};
                    else seg[nn++] = {v, std::int32_t(i)};
                }
            } else {
                const float* __restrict col = ds_.col(f);
                for (int i = 0; i < root_m; ++i) {
                    const float v = col[l_rows[i]];
                    if (nan && v != v) seg[--nm_pos] = {v, std::int32_t(i)};
                    else seg[nn++] = {v, std::int32_t(i)};
                }
            }
            if (nn > 1) sort_any_order(f, seg, nn);
        }

        // Local DFS stack (at most kM + 1 pending frames).
        struct MiniFrame {
            int begin, size, depth, parent, known;
            bool left;
            double impurity;
            double wt;
            double sq;
            double t[kRegisterOutputs];
        };
        MiniFrame mstack[kM + 2];
        int sp = 0;
        {
            MiniFrame rf{0, root_m, root_fr.depth, root_fr.parent, root_fr.known, root_fr.left,
                         root_imp, root_wt, sq_total_, {}};
            for (int o = 0; o < outs; ++o) rf.t[o] = ws_.t[std::size_t(o)];
            mstack[sp++] = rf;
        }

        // Local id array [0..root_m) only needed to compute totals if a feature isn't used;
        // we actually carry exact (t, wt, sq) directly from parent to children!
        std::uint8_t goes_left[kM];
        VItem* __restrict mtmp = ws_.mini_tmp;

        while (sp > 0) {
            const MiniFrame fr = mstack[--sp];
            if (out.nodes.size() >= std::size_t(std::numeric_limits<std::int32_t>::max()))
                throw InputError("Tree exceeds the supported number of nodes.");
            const int node_id = int(out.nodes.size());
            if (fr.parent >= 0) {
                Node& parent = out.nodes[std::size_t(fr.parent)];
                (fr.left ? parent.left : parent.right) = node_id;
            }
            out.depth = std::max(out.depth, fr.depth);

            const int m = fr.size;
            const double wt = fr.wt;
            const double impurity = fr.impurity;
            bool leaf = fr.depth >= p_.max_depth || m < min_split || m / 2 < min_leaf ||
                        wt < 2. * mwl || impurity <= eps;

            Best best;
            int known = fr.known;
            double il = 0., ir = 0.;
            double cl[kRegisterOutputs] = {};
            double wl_best = 0., sq_left = 0.;

            if (!leaf) {
                // Draw features in exact sklearn xorshift order and scan mini-lists in L1!
                int f_i = d;
                int n_visited = 0, n_found = 0, n_drawn = 0;
                int n_total = fr.known;
                double best_proxy = -std::numeric_limits<double>::infinity();

                while (f_i > n_total && (n_visited < p_.max_features || n_visited <= n_found + n_drawn)) {
                    ++n_visited;
                    int f_j = int(rand_int(n_drawn, f_i - n_found));
                    if (f_j < fr.known) {
                        std::swap(features[n_drawn], features[f_j]);
                        ++n_drawn;
                        continue;
                    }
                    f_j += n_found;
                    const int f = features[f_j];
                    const std::size_t fs = std::size_t(f);

                    bool varies = false;
                    if (!ds_.constant[fs]) {
                        const VItem* __restrict seg =
                            ws_.mini_lists.data() + std::size_t(ws_.mini_feat_slot[fs]) * list_stride + fr.begin;
                        const bool has_miss = ds_.has_nan[fs] && (seg[m - 1].v != seg[m - 1].v);
                        if (!has_miss) {
                            if (seg[m - 1].v > seg[0].v + tol) {
                                varies = true;
                                if (outs == 1) {
                                    const double tot0 = fr.t[0];
                                    double sl0 = 0., wl = 0.;
                                    int best_p = -1;
                                    for (int p = 1; p < m; ++p) {
                                        const int id = seg[p - 1].pos;
                                        sl0 += l_wy[0][id];
                                        wl += l_w[id];
                                        if (seg[p].v <= seg[p - 1].v + tol) continue;
                                        if (p < min_leaf) continue;
                                        if (m - p < min_leaf) break;
                                        if (wl < mwl) continue;
                                        const double wr = wt - wl;
                                        if (wr < mwl) break;
                                        const double sr0 = tot0 - sl0;
                                        const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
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
                                } else {
                                    double sl[kRegisterOutputs] = {};
                                    double wl = 0.;
                                    int best_p = -1;
                                    for (int p = 1; p < m; ++p) {
                                        const int id = seg[p - 1].pos;
                                        for (int o = 0; o < outs; ++o) sl[o] += l_wy[o][id];
                                        wl += l_w[id];
                                        if (seg[p].v <= seg[p - 1].v + tol) continue;
                                        if (p < min_leaf) continue;
                                        if (m - p < min_leaf) break;
                                        if (wl < mwl) continue;
                                        const double wr = wt - wl;
                                        if (wr < mwl) break;
                                        double pl = 0., pr = 0.;
                                        for (int o = 0; o < outs; ++o) {
                                            const double sr = fr.t[o] - sl[o];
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
                                }
                            }
                        } else {
                            // Missing values sit at the tail [nn .. m).
                            int nn = m;
                            while (nn > 0 && seg[nn - 1].v != seg[nn - 1].v) --nn;
                            const int nm = m - nn;
                            if (nn > 0) {
                                varies = true;
                                double wm = 0., sm[kRegisterOutputs] = {};
                                for (int k = nn; k < m; ++k) {
                                    const int id = seg[k].pos;
                                    for (int o = 0; o < outs; ++o) sm[o] += l_wy[o][id];
                                    wm += l_w[id];
                                }
                                for (int pass = 0; pass < 2; ++pass) {
                                    const bool ml = pass == 1;
                                    double sl[kRegisterOutputs];
                                    for (int o = 0; o < outs; ++o) sl[o] = ml ? sm[o] : 0.;
                                    double wl = ml ? wm : 0.;
                                    int nl = ml ? nm : 0;
                                    for (int k = 1; k < nn; ++k) {
                                        const int id = seg[k - 1].pos;
                                        for (int o = 0; o < outs; ++o) sl[o] += l_wy[o][id];
                                        wl += l_w[id];
                                        ++nl;
                                        if (seg[k].v <= seg[k - 1].v + tol) continue;
                                        if (nl < min_leaf) continue;
                                        if (m - nl < min_leaf) break;
                                        if (wl < mwl) continue;
                                        const double wr = wt - wl;
                                        if (wr < mwl) break;
                                        double pl = 0., pr = 0.;
                                        for (int o = 0; o < outs; ++o) {
                                            const double sr = fr.t[o] - sl[o];
                                            pl = std::fma(sl[o], sl[o], pl);
                                            pr = std::fma(sr, sr, pr);
                                        }
                                        const double sc = pl / wl + pr / wr;
                                        if (sc > best_proxy) {
                                            best_proxy = sc;
                                            best.proxy = sc;
                                            best.feature = f;
                                            best.threshold = double(seg[k - 1].v) / 2. + double(seg[k].v) / 2.;
                                            best.missing_left = ml;
                                            best.n_left = nl;
                                            best.n_missing = nm;
                                        }
                                    }
                                    if (pass == 0) {
                                        const int nl_mo = nn;
                                        const double wl_mo = wt - wm;
                                        if (nl_mo >= min_leaf && nm >= min_leaf && wl_mo >= mwl && wm >= mwl) {
                                            double pl = 0., pr = 0.;
                                            for (int o = 0; o < outs; ++o) {
                                                const double s_l = fr.t[o] - sm[o];
                                                pl = std::fma(s_l, s_l, pl);
                                                pr = std::fma(sm[o], sm[o], pr);
                                            }
                                            const double sc = pl / wl_mo + pr / wm;
                                            if (sc > best_proxy) {
                                                best_proxy = sc;
                                                best.proxy = sc;
                                                best.feature = f;
                                                best.threshold = std::numeric_limits<double>::infinity();
                                                best.missing_left = false;
                                                best.n_left = nl_mo;
                                                best.n_missing = nm;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if (!varies) {
                        std::swap(features[f_j], features[n_total]);
                        ++n_found;
                        ++n_total;
                        continue;
                    }
                    --f_i;
                    std::swap(features[f_i], features[f_j]);
                }
                std::memcpy(features, constants, sizeof(std::int32_t) * std::size_t(fr.known));
                std::memcpy(constants + fr.known, features + fr.known, sizeof(std::int32_t) * std::size_t(n_found));
                known = n_total;

                if (best.feature < 0) {
                    leaf = true;
                } else {
                    // Mark left/right local ids from winning feature's sorted segment and compute exact child stats.
                    const VItem* __restrict bseg =
                        ws_.mini_lists.data() + std::size_t(ws_.mini_feat_slot[std::size_t(best.feature)]) * list_stride +
                        fr.begin;
                    const int nm = best.n_missing;
                    const int nn = m - nm;
                    const int split_fin = best.n_left - (best.missing_left ? nm : 0);
                    double sq_r = 0.;
                    double cr[kRegisterOutputs] = {};
                    double wr_sum = 0.;
                    for (int i = 0; i < split_fin; ++i) {
                        const int id = bseg[i].pos;
                        goes_left[id] = 1u;
                        for (int o = 0; o < outs; ++o) cl[o] += l_wy[o][id];
                        wl_best += l_w[id];
                        sq_left += l_wy2[id];
                    }
                    for (int i = split_fin; i < nn; ++i) {
                        const int id = bseg[i].pos;
                        goes_left[id] = 0u;
                        for (int o = 0; o < outs; ++o) cr[o] += l_wy[o][id];
                        wr_sum += l_w[id];
                        sq_r += l_wy2[id];
                    }
                    if (nm > 0) {
                        if (best.missing_left) {
                            for (int i = nn; i < m; ++i) {
                                const int id = bseg[i].pos;
                                goes_left[id] = 1u;
                                for (int o = 0; o < outs; ++o) cl[o] += l_wy[o][id];
                                wl_best += l_w[id];
                                sq_left += l_wy2[id];
                            }
                        } else {
                            for (int i = nn; i < m; ++i) {
                                const int id = bseg[i].pos;
                                goes_left[id] = 0u;
                                for (int o = 0; o < outs; ++o) cr[o] += l_wy[o][id];
                                wr_sum += l_w[id];
                                sq_r += l_wy2[id];
                            }
                        }
                    }
                    const double wr = wt - wl_best;
                    crit_.mse_children(cl, fr.t, sq_left, fr.sq, wl_best, wr, il, ir);
                    double gain = std::fma(-(wr / wt), ir, impurity);
                    gain = std::fma(-(wl_best / wt), il, gain);
                    gain *= wt / total_w_;
                    if (gain + eps < p_.min_decrease) {
                        leaf = true;
                    } else {
                        // Emit internal node now, partition active mini-lists if either child can split, push children.
                        Node node;
                        node.samples = m;
                        node.impurity = impurity;
                        node.feature = best.feature;
                        node.threshold = best.threshold;
                        out.nodes.push_back(node);
                        out.missing_left.push_back(best.missing_left ? 1u : 0u);
                        const std::size_t base = out.counts.size();
                        out.counts.resize(base + value_stride, 0.);
                        out.counts.back() = wt;
                        for (int o = 0; o < outs; ++o) out.counts[base + std::size_t(o)] = fr.t[o];

                        const int nl = best.n_left, nr = m - nl;
                        const int cdepth = fr.depth + 1;
                        auto can_split = [&](int sz, double imp, double cw) {
                            return cdepth < p_.max_depth && sz >= min_split && sz / 2 >= min_leaf &&
                                   cw >= 2. * mwl && !(imp <= eps);
                        };
                        if (can_split(nl, il, wl_best) || can_split(nr, ir, wr_sum)) {
                            for (int j = known; j < d; ++j) {
                                const int f = features[j];
                                if (ds_.constant[std::size_t(f)]) continue;
                                VItem* __restrict seg =
                                    ws_.mini_lists.data() + std::size_t(ws_.mini_feat_slot[std::size_t(f)]) * list_stride +
                                    fr.begin;
                                int a = 0, b = 0;
                                for (int i = 0; i < m; ++i) {
                                    const VItem e = seg[i];
                                    const bool go = goes_left[e.pos] != 0u;
                                    seg[a] = e;
                                    mtmp[b] = e;
                                    a += go;
                                    b += !go;
                                }
                                std::memcpy(seg + a, mtmp, std::size_t(b) * sizeof(VItem));
                            }
                        }
                        MiniFrame rfr{fr.begin + nl, nr, cdepth, node_id, known, false, ir, wr_sum, sq_r, {}};
                        MiniFrame lfr{fr.begin, nl, cdepth, node_id, known, true, il, wl_best, sq_left, {}};
                        for (int o = 0; o < outs; ++o) {
                            rfr.t[o] = cr[o];
                            lfr.t[o] = cl[o];
                        }
                        mstack[sp++] = rfr;
                        mstack[sp++] = lfr;
                        continue;
                    }
                }
            }

            // Leaf node.
            Node node;
            node.samples = m;
            node.impurity = impurity;
            out.nodes.push_back(node);
            out.missing_left.push_back(0u);
            const std::size_t base = out.counts.size();
            out.counts.resize(base + value_stride, 0.);
            out.counts.back() = wt;
            for (int o = 0; o < outs; ++o) out.counts[base + std::size_t(o)] = fr.t[o];
        }
    }

    // Extract up to 64 right-bits from contiguous uint32_t slots[0..n) at bit position `sh` (bit = 1u << sh).
    // Caller ensures slots has at least ((n + 15) & ~15) readable elements.
    static inline std::uint64_t right_bits_slots_u32(const std::uint32_t* __restrict slots, int n,
                                                     int sh) noexcept {
        const std::uint32_t bit = std::uint32_t(1) << sh;
#if defined(__aarch64__)
        if (n >= 16) {
            const uint32x4_t vbit = vdupq_n_u32(bit);
            static const std::uint8_t kW[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
            const uint8x16_t vw = vld1q_u8(kW);
            auto pack16 = [&](const std::uint32_t* __restrict p) noexcept -> uint8x16_t {
                const uint32x4_t c0 = vtstq_u32(vld1q_u32(p), vbit);
                const uint32x4_t c1 = vtstq_u32(vld1q_u32(p + 4), vbit);
                const uint32x4_t c2 = vtstq_u32(vld1q_u32(p + 8), vbit);
                const uint32x4_t c3 = vtstq_u32(vld1q_u32(p + 12), vbit);
                const uint16x8_t h0 = vuzp1q_u16(vreinterpretq_u16_u32(c0), vreinterpretq_u16_u32(c1));
                const uint16x8_t h1 = vuzp1q_u16(vreinterpretq_u16_u32(c2), vreinterpretq_u16_u32(c3));
                return vuzp1q_u8(vreinterpretq_u8_u16(h0), vreinterpretq_u8_u16(h1));
            };
            const uint8x16_t b0 = pack16(slots);
            const uint8x16_t b1 = (n > 16) ? pack16(slots + 16) : vdupq_n_u8(0);
            const uint8x16_t b2 = (n > 32) ? pack16(slots + 32) : vdupq_n_u8(0);
            const uint8x16_t b3 = (n > 48) ? pack16(slots + 48) : vdupq_n_u8(0);
            uint8x16_t s0 = vpaddq_u8(vandq_u8(b0, vw), vandq_u8(b1, vw));
            const uint8x16_t s1 = vpaddq_u8(vandq_u8(b2, vw), vandq_u8(b3, vw));
            s0 = vpaddq_u8(s0, s1);
            s0 = vpaddq_u8(s0, s0);
            return vgetq_lane_u64(vreinterpretq_u64_u8(s0), 0) & gathered_partition::low_bits(n);
        }
#endif
        std::uint64_t R = 0;
        for (int i = 0; i < n; ++i) R |= std::uint64_t((slots[i] >> sh) & 1u) << i;
        return R;
    }

    // Exact sklearn two-pointer partition on contiguous uint32_t slots[0..m) (m <= 128),
    // where bit `sh` of each slot encodes goes_right. Zero float gathers, zero branch mispredicts!
    static inline int partition_slots_u32(std::uint32_t* __restrict slots, int m, int sh) noexcept {
        if (m <= 8) {
            const std::uint64_t R = right_bits_slots_u32(slots, m, sh);
            std::uint32_t cur = slots[0];
            long ps = 0, pe = m;
            std::uint64_t r = R & 1u;
            for (int t = 0; t < m - 1; ++t) {
                const long target = r ? pe - 1 : ps;
                const long next = r ? pe - 1 : ps + 1;
                const std::uint32_t nxt = slots[next];
                slots[target] = cur;
                ps += long(1 - r);
                pe -= long(r);
                cur = nxt;
                r = (R >> next) & 1u;
            }
            slots[ps] = cur;
            return int(ps + long(1 - r));
        }
        if (m <= 64) {
            constexpr std::uint64_t kTop = std::uint64_t(1) << 63;
            const std::uint64_t R = right_bits_slots_u32(slots, m, sh);
            const int nr = __builtin_popcountll(R);
            const int nl = m - nr;
            if (nr == 0) return m;
            const bool b = (R >> nl) & 1u;
            const std::uint64_t holes = R & gathered_partition::low_bits(nl);
            const int top = __builtin_clzll(holes | 1u);
            const long p_last = b ? 0 : 63 - top;
            std::uint64_t pairs = b ? holes : holes & ~(kTop >> top);
            std::uint64_t gaps = ~R & gathered_partition::low_bits(m) & ~gathered_partition::low_bits(nl + 1);
            const std::uint32_t saved = slots[nl];
            gathered_partition::shift_down_one(slots + nl, std::size_t(m - nl - 1));
            std::uint32_t* dst = slots + (m - 1);
            while (pairs) {
                const int p = __builtin_ctzll(pairs);
                pairs &= pairs - 1;
                *dst = slots[p];
                const int k = __builtin_clzll(gaps);
                gaps &= ~(kTop >> k);
                std::uint32_t* const g = slots + (62 - k);
                slots[p] = *g;
                dst = g;
            }
            std::uint32_t scratch;
            const std::uint32_t moved = slots[b ? long(nl) : p_last];
            *(b ? &scratch : dst) = moved;
            *(b ? dst : slots + p_last) = saved;
            return nl;
        }
        const int nw = (m + 63) >> 6;
        std::uint64_t words[4];
        int nr = 0;
        for (int w = 0; w < nw; ++w) {
            const int cnt = std::min(64, m - (w << 6));
            words[w] = right_bits_slots_u32(slots + (w << 6), cnt, sh);
            nr += __builtin_popcountll(words[w]);
        }
        const int nl = m - nr;
        if (nr == 0) return m;
        const std::uint32_t saved = slots[nl];
        const bool b = ((words[nl >> 6] >> (nl & 63)) & 1u) != 0u;
        gathered_partition::shift_down_one(slots + nl, std::size_t(m - nl - 1));
        std::uint32_t* dst = slots + (m - 1);
        const long hw_end = (long(nl) + 63) >> 6;
        const long g_first = (long(nl) + 1) >> 6;
        const long g_last = (long(m) - 1) >> 6;
        long gw = g_last;
        std::uint64_t rg = 0;
        long gtop = 0;
        for (long hw = 0; hw < hw_end; ++hw) {
            std::uint64_t hbits = words[hw];
            if (hw == hw_end - 1) hbits &= gathered_partition::low_bits(nl - int(hw << 6));
            std::uint32_t* const hs = slots + (hw << 6);
            while (hbits) {
                const long kp = __builtin_ctzll(hbits);
                hbits &= hbits - 1;
                *dst = hs[kp];
                if (__builtin_expect(rg == 0, 0)) {
                    while (rg == 0 && gw >= g_first) {
                        std::uint64_t bits = ~words[gw];
                        const long gb = gw << 6;
                        if (gw == g_last) bits &= gathered_partition::low_bits(m - int(gb));
                        if (gb < nl + 1) bits &= ~gathered_partition::low_bits(nl + 1 - int(gb));
                        rg = gathered_partition::reverse_bits(bits);
                        gtop = gb + 63;
                        --gw;
                    }
                    if (rg == 0) {
                        hs[kp] = saved;
                        continue;
                    }
                }
                const long j = gtop - __builtin_ctzll(rg);
                rg &= rg - 1;
                hs[kp] = slots[j - 1];
                dst = slots + (j - 1);
            }
        }
        if (b) *dst = saved;
        return nl;
    }

    // 1-byte index counterparts of gathered_partition::partition<false> (no NaNs) for L1 exact ET.
    static inline int partition_ord_u8(std::uint8_t* __restrict ord, const float* __restrict vals,
                                       int m, float F) noexcept {
        if (m <= 28) {
            const std::uint64_t R = gathered_partition::right_bits<false>(vals, m, F);
            std::uint8_t cur = ord[0];
            long ps = 0, pe = m;
            std::uint64_t r = R & 1u;
            for (int t = 0; t < m - 1; ++t) {
                const long target = r ? pe - 1 : ps;
                const long next = r ? pe - 1 : ps + 1;
                const std::uint8_t nxt = ord[next];
                ord[target] = cur;
                ps += long(1 - r);
                pe -= long(r);
                cur = nxt;
                r = (R >> next) & 1u;
            }
            ord[ps] = cur;
            return int(ps + long(1 - r));
        }
        if (m <= 64) {
            constexpr std::uint64_t kTop = std::uint64_t(1) << 63;
            const std::uint64_t R = gathered_partition::right_bits<false>(vals, m, F);
            const int nr = __builtin_popcountll(R);
            const int nl = m - nr;
            if (nr == 0) return m;
            const bool b = (R >> nl) & 1u;
            const std::uint64_t holes = R & gathered_partition::low_bits(nl);
            const int top = __builtin_clzll(holes | 1u);
            const long p_last = b ? 0 : 63 - top;
            std::uint64_t pairs = b ? holes : holes & ~(kTop >> top);
            std::uint64_t gaps = ~R & gathered_partition::low_bits(m) & ~gathered_partition::low_bits(nl + 1);
            const std::uint8_t saved = ord[nl];
            gathered_partition::shift_down_one(ord + nl, std::size_t(m - nl - 1));
            std::uint8_t* dst = ord + (m - 1);
            while (pairs) {
                const int p = __builtin_ctzll(pairs);
                pairs &= pairs - 1;
                *dst = ord[p];
                const int k = __builtin_clzll(gaps);
                gaps &= ~(kTop >> k);
                std::uint8_t* const g = ord + (62 - k);
                ord[p] = *g;
                dst = g;
            }
            std::uint8_t scratch;
            const std::uint8_t moved = ord[b ? long(nl) : p_last];
            *(b ? &scratch : dst) = moved;
            *(b ? dst : ord + p_last) = saved;
            return nl;
        }
        // 65 <= m <= 256: exact multi-word chain on 1-byte ord[].
        const int nw = (m + 63) >> 6;
        std::uint64_t words[4];
        int nr = 0;
        for (int w = 0; w < nw; ++w) {
            const int cnt = std::min(64, m - (w << 6));
            words[w] = gathered_partition::right_bits<false>(vals + (w << 6), cnt, F);
            nr += __builtin_popcountll(words[w]);
        }
        const int nl = m - nr;
        if (nr == 0) return m;
        const std::uint8_t saved = ord[nl];
        const bool b = ((words[nl >> 6] >> (nl & 63)) & 1u) != 0u;
        gathered_partition::shift_down_one(ord + nl, std::size_t(m - nl - 1));
        std::uint8_t* dst = ord + (m - 1);
        const long hw_end = (long(nl) + 63) >> 6;
        const long g_first = (long(nl) + 1) >> 6;
        const long g_last = (long(m) - 1) >> 6;
        long gw = g_last;
        std::uint64_t rg = 0;
        long gtop = 0;
        for (long hw = 0; hw < hw_end; ++hw) {
            std::uint64_t hbits = words[hw];
            if (hw == hw_end - 1) hbits &= gathered_partition::low_bits(nl - int(hw << 6));
            std::uint8_t* const ho = ord + (hw << 6);
            while (hbits) {
                const long kp = __builtin_ctzll(hbits);
                hbits &= hbits - 1;
                *dst = ho[kp];
                if (__builtin_expect(rg == 0, 0)) {
                    while (rg == 0 && gw >= g_first) {
                        std::uint64_t bits = ~words[gw];
                        const long gb = gw << 6;
                        if (gw == g_last) bits &= gathered_partition::low_bits(m - int(gb));
                        if (gb < nl + 1) bits &= ~gathered_partition::low_bits(nl + 1 - int(gb));
                        rg = gathered_partition::reverse_bits(bits);
                        gtop = gb + 63;
                        --gw;
                    }
                    if (rg == 0) {
                        ho[kp] = saved;
                        continue;
                    }
                }
                const long j = gtop - __builtin_ctzll(rg);
                rg &= rg - 1;
                ho[kp] = ord[j - 1];
                dst = ord + (j - 1);
            }
        }
        if (b) *dst = saved;
        return nl;
    }

#if defined(__aarch64__)
    static inline std::uint64_t right_bits_slots_u64(const std::uint64_t* __restrict slots, int cnt, int sh) noexcept {
        const std::uint64_t mask = std::uint64_t(1) << sh;
        std::uint64_t bits = 0u;
        int i = 0;
        const uint64x2_t vm = vdupq_n_u64(mask);
        static constexpr std::uint64_t kB01[2] = {1ull, 2ull};
        static constexpr std::uint64_t kB23[2] = {4ull, 8ull};
        static constexpr std::uint64_t kB45[2] = {16ull, 32ull};
        static constexpr std::uint64_t kB67[2] = {64ull, 128ull};
        const uint64x2_t vb0 = vld1q_u64(kB01), vb1 = vld1q_u64(kB23);
        const uint64x2_t vb2 = vld1q_u64(kB45), vb3 = vld1q_u64(kB67);
        for (; i + 8 <= cnt; i += 8) {
            const uint64x2_t t0 = vandq_u64(vtstq_u64(vld1q_u64(slots + i), vm), vb0);
            const uint64x2_t t1 = vandq_u64(vtstq_u64(vld1q_u64(slots + i + 2), vm), vb1);
            const uint64x2_t t2 = vandq_u64(vtstq_u64(vld1q_u64(slots + i + 4), vm), vb2);
            const uint64x2_t t3 = vandq_u64(vtstq_u64(vld1q_u64(slots + i + 6), vm), vb3);
            const uint64x2_t s = vorrq_u64(vorrq_u64(t0, t1), vorrq_u64(t2, t3));
            bits |= (vgetq_lane_u64(s, 0) | vgetq_lane_u64(s, 1)) << i;
        }
        for (; i < cnt; ++i) bits |= ((slots[i] >> sh) & 1ull) << i;
        return bits;
    }

    static inline int partition_slots_u64(std::uint64_t* __restrict slots, int m, int sh,
                                          std::uint64_t* __restrict words) noexcept {
        const int nw = (m + 63) >> 6;
        int nr = 0;
        for (int w = 0; w < nw; ++w) {
            const int cnt = std::min(64, m - (w << 6));
            words[w] = right_bits_slots_u64(slots + (w << 6), cnt, sh);
            nr += __builtin_popcountll(words[w]);
        }
        const int nl = m - nr;
        if (nr == 0) return m;
        const std::uint64_t saved = slots[nl];
        const bool b = ((words[nl >> 6] >> (nl & 63)) & 1u) != 0u;
        gathered_partition::shift_down_one(slots + nl, std::size_t(m - nl - 1));
        std::uint64_t* dst = slots + (m - 1);
        const long hw_end = (long(nl) + 63) >> 6;
        const long g_first = (long(nl) + 1) >> 6;
        const long g_last = (long(m) - 1) >> 6;
        long gw = g_last;
        std::uint64_t rg = 0;
        long gtop = 0;
        for (long hw = 0; hw < hw_end; ++hw) {
            std::uint64_t hbits = words[hw];
            if (hw == hw_end - 1) hbits &= gathered_partition::low_bits(nl - int(hw << 6));
            std::uint64_t* const hs = slots + (hw << 6);
            while (hbits) {
                const long kp = __builtin_ctzll(hbits);
                hbits &= hbits - 1;
                *dst = hs[kp];
                if (__builtin_expect(rg == 0, 0)) {
                    while (rg == 0 && gw >= g_first) {
                        std::uint64_t bits = ~words[gw];
                        const long gb = gw << 6;
                        if (gw == g_last) bits &= gathered_partition::low_bits(m - int(gb));
                        if (gb < nl + 1) bits &= ~gathered_partition::low_bits(nl + 1 - int(gb));
                        rg = gathered_partition::reverse_bits(bits);
                        gtop = gb + 63;
                        --gw;
                    }
                    if (rg == 0) {
                        hs[kp] = saved;
                        continue;
                    }
                }
                const long j = gtop - __builtin_ctzll(rg);
                rg &= rg - 1;
                hs[kp] = slots[j - 1];
                dst = slots + (j - 1);
            }
        }
        if (b) *dst = saved;
        return nl;
    }

    // partition_slots_u64 on 32-bit slots, any m. right_bits_slots_u32 reads
    // up to 15 slots past m, which the slot buffer (sized for 64-bit slots) holds.
    static inline int partition_slots_u32_big(std::uint32_t* __restrict slots, int m, int sh,
                                              std::uint64_t* __restrict words) noexcept {
        const int nw = (m + 63) >> 6;
        int nr = 0;
        for (int w = 0; w < nw; ++w) {
            const int cnt = std::min(64, m - (w << 6));
            words[w] = right_bits_slots_u32(slots + (w << 6), cnt, sh);
            nr += __builtin_popcountll(words[w]);
        }
        const int nl = m - nr;
        if (nr == 0) return m;
        const std::uint32_t saved = slots[nl];
        const bool b = ((words[nl >> 6] >> (nl & 63)) & 1u) != 0u;
        gathered_partition::shift_down_one(slots + nl, std::size_t(m - nl - 1));
        std::uint32_t* dst = slots + (m - 1);
        const long hw_end = (long(nl) + 63) >> 6;
        const long g_first = (long(nl) + 1) >> 6;
        const long g_last = (long(m) - 1) >> 6;
        long gw = g_last;
        std::uint64_t rg = 0;
        long gtop = 0;
        for (long hw = 0; hw < hw_end; ++hw) {
            std::uint64_t hbits = words[hw];
            if (hw == hw_end - 1) hbits &= gathered_partition::low_bits(nl - int(hw << 6));
            std::uint32_t* const hs = slots + (hw << 6);
            while (hbits) {
                const long kp = __builtin_ctzll(hbits);
                hbits &= hbits - 1;
                *dst = hs[kp];
                if (__builtin_expect(rg == 0, 0)) {
                    while (rg == 0 && gw >= g_first) {
                        std::uint64_t bits = ~words[gw];
                        const long gb = gw << 6;
                        if (gw == g_last) bits &= gathered_partition::low_bits(m - int(gb));
                        if (gb < nl + 1) bits &= ~gathered_partition::low_bits(nl + 1 - int(gb));
                        rg = gathered_partition::reverse_bits(bits);
                        gtop = gb + 63;
                        --gw;
                    }
                    if (rg == 0) {
                        hs[kp] = saved;
                        continue;
                    }
                }
                const long j = gtop - __builtin_ctzll(rg);
                rg &= rg - 1;
                hs[kp] = slots[j - 1];
                dst = slots + (j - 1);
            }
        }
        if (b) *dst = saved;
        return nl;
    }
    static inline int partition_slots_big(std::uint64_t* slots, int m, int sh, std::uint64_t* words) noexcept {
        return partition_slots_u64(slots, m, sh, words);
    }
    static inline int partition_slots_big(std::uint32_t* slots, int m, int sh, std::uint64_t* words) noexcept {
        return partition_slots_u32_big(slots, m, sh, words);
    }

    // The low 32 bits hold an index into the current samples, or a global
    // row ID for unit-weight multi-output splits. Refill the high bits
    // in the current sample order after the first 32 candidate draws.
    // Narrow: 32-bit slots, a 16-bit sample index and 16 decisions, for at
    // most 65,536 samples and 16 candidates. Every partition reads and moves
    // half the bytes of the 64-bit layout.
    template <int MaxD, int Outputs = 1, bool Narrow = false>
    int split_node_et_exact_bitpar(Sample* __restrict s, int m, double wt, int n_known, Best& best) {
        // Single-output slots hold an index into the node's samples, multi-output
        // slots a training row (at most 65,536 of them when narrow).
        static_assert(!Narrow || MaxD <= 16, "narrow slots hold 16 decisions");
        using Slot = std::conditional_t<Narrow, std::uint32_t, std::uint64_t>;
        constexpr int kIdBits = Narrow ? 16 : 32;  // decisions start here
        constexpr int kBlock = Narrow ? 16 : 32;   // decisions per pass over the rows
        constexpr std::uint32_t kIdMask = Narrow ? 0xFFFFu : 0xFFFFFFFFu;
        static_assert(Outputs == 1 || MaxD <= 32, "Only local indices support repacking");
        const int d = ds_.d;
        for (int f = 0; f < d; ++f) {
            if (ds_.has_neg_zero[std::size_t(f)] != 0u) return -1;
        }
        const float tol = ds_.tolerance();
        const int min_leaf = p_.min_leaf;
        const double mwl = p_.min_weight_leaf;
        const bool unit = unit_w_;
        const float* __restrict rx = ds_.rowx;
        const std::size_t sd = std::size_t(d);
        const int n_vec = d >> 2;
        const int d_rem = d & ~3;

        // Get feature ranges from the row-major data in one pass.
        alignas(16) float lo_a[MaxD], hi_a[MaxD];
        if (tree_workers_ > 1 && m >= 2048) {
            const int nc = std::min(tree_workers_, std::max(2, m / 1024));
            struct MinMaxChunk { alignas(16) float lo[MaxD], hi[MaxD]; };
            std::vector<MinMaxChunk> chunks(static_cast<std::size_t>(nc));
            parallel_for(std::size_t(nc), tree_workers_, double(m) * double(d) * 2., [&](std::size_t ci) {
                const int a = int(ci) * m / nc, b = (int(ci) + 1) * m / nc;
                const float* __restrict r0 = rx + std::size_t(s[a].row) * sd;
                float32x4_t vlo[MaxD / 4], vhi[MaxD / 4];
                for (int v = 0; v < n_vec; ++v) vlo[v] = vhi[v] = vld1q_f32(r0 + (v << 2));
                float tlo[4], thi[4];
                for (int f = d_rem; f < d; ++f) tlo[f - d_rem] = thi[f - d_rem] = r0[f];
                for (int i = a + 1; i < b; ++i) {
                    const float* __restrict ri = rx + std::size_t(s[i].row) * sd;
                    for (int v = 0; v < n_vec; ++v) {
                        const float32x4_t x = vld1q_f32(ri + (v << 2));
                        vlo[v] = vminq_f32(vlo[v], x);
                        vhi[v] = vmaxq_f32(vhi[v], x);
                    }
                    for (int f = d_rem; f < d; ++f) {
                        const float x = ri[f];
                        if (x < tlo[f - d_rem]) tlo[f - d_rem] = x;
                        if (x > thi[f - d_rem]) thi[f - d_rem] = x;
                    }
                }
                for (int v = 0; v < n_vec; ++v) {
                    vst1q_f32(chunks[ci].lo + (v << 2), vlo[v]);
                    vst1q_f32(chunks[ci].hi + (v << 2), vhi[v]);
                }
                for (int f = d_rem; f < d; ++f) {
                    chunks[ci].lo[f] = tlo[f - d_rem];
                    chunks[ci].hi[f] = thi[f - d_rem];
                }
            });
            for (int f = 0; f < d; ++f) { lo_a[f] = chunks[0].lo[f]; hi_a[f] = chunks[0].hi[f]; }
            for (int c = 1; c < nc; ++c) {
                for (int f = 0; f < d; ++f) {
                    if (chunks[std::size_t(c)].lo[f] < lo_a[f]) lo_a[f] = chunks[std::size_t(c)].lo[f];
                    if (chunks[std::size_t(c)].hi[f] > hi_a[f]) hi_a[f] = chunks[std::size_t(c)].hi[f];
                }
            }
        } else {
            const float* __restrict r0 = rx + std::size_t(s[0].row) * sd;
            float32x4_t vlo[MaxD / 4], vhi[MaxD / 4];
            for (int v = 0; v < n_vec; ++v) vlo[v] = vhi[v] = vld1q_f32(r0 + (v << 2));
            float tlo[4], thi[4];
            for (int f = d_rem; f < d; ++f) tlo[f - d_rem] = thi[f - d_rem] = r0[f];
            for (int i = 1; i < m; ++i) {
                const float* __restrict ri = rx + std::size_t(s[i].row) * sd;
                for (int v = 0; v < n_vec; ++v) {
                    const float32x4_t x = vld1q_f32(ri + (v << 2));
                    vlo[v] = vminq_f32(vlo[v], x);
                    vhi[v] = vmaxq_f32(vhi[v], x);
                }
                for (int f = d_rem; f < d; ++f) {
                    const float x = ri[f];
                    if (x < tlo[f - d_rem]) tlo[f - d_rem] = x;
                    if (x > thi[f - d_rem]) thi[f - d_rem] = x;
                }
            }
            for (int v = 0; v < n_vec; ++v) {
                vst1q_f32(lo_a + (v << 2), vlo[v]);
                vst1q_f32(hi_a + (v << 2), vhi[v]);
            }
            for (int f = d_rem; f < d; ++f) {
                lo_a[f] = tlo[f - d_rem];
                hi_a[f] = thi[f - d_rem];
            }
        }

        // Step 2: Exact sklearn PRNG draw loop + 2-wide NEON float64x2_t thresholds.
        std::int32_t* __restrict features = ws_.features.data();
        std::int32_t* __restrict constants = ws_.constant_features.data();
        int f_i = d, n_visited = 0, n_found = 0, n_drawn = 0;
        int n_total = n_known;
        int last_feature = -1;
        int K = 0;
        int step_f[MaxD];
        double step_lo[MaxD], step_hi[MaxD], step_dr[MaxD], step_thr[MaxD];
        alignas(16) float f_cut[MaxD]{};
        alignas(16) std::uint32_t f_bits[(MaxD + kBlock - 1) / kBlock][MaxD]{};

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
            const std::size_t fs = std::size_t(f);
            last_feature = f;
            if (ds_.constant[fs] || hi_a[f] <= lo_a[f] + tol) {
                std::swap(features[f_j], features[n_total]);
                ++n_found; ++n_total;
                continue;
            }
            step_f[K] = f;
            step_lo[K] = double(lo_a[f]);
            step_hi[K] = double(hi_a[f]);
            step_dr[K] = double(forest_draw(seed_));
            ++K;
            --f_i;
            std::swap(features[f_i], features[f_j]);
        }
        std::memcpy(features, constants, sizeof(std::int32_t) * std::size_t(n_known));
        std::memcpy(constants + n_known, features + n_known, sizeof(std::int32_t) * std::size_t(n_found));

        if (K == 0) return n_total;

        {
            const float64x2_t vinv_den = vdupq_n_f64(2147483647.);
            int k = 0;
            for (; k + 2 <= K; k += 2) {
                const float64x2_t vlo = vld1q_f64(step_lo + k);
                const float64x2_t vhi = vld1q_f64(step_hi + k);
                const float64x2_t vdr = vld1q_f64(step_dr + k);
                float64x2_t vthr = vaddq_f64(vdivq_f64(vmulq_f64(vsubq_f64(vhi, vlo), vdr), vinv_den), vlo);
                vthr = vbslq_f64(vceqq_f64(vthr, vhi), vlo, vthr);
                vst1q_f64(step_thr + k, vthr);
            }
            if (k < K) {
                double thr = (step_hi[k] - step_lo[k]) * step_dr[k] / 2147483647. + step_lo[k];
                step_thr[k] = (thr == step_hi[k]) ? step_lo[k] : thr;
            }
            for (int t = 0; t < K; ++t) {
                const int f = step_f[t];
                f_cut[f] = gathered_partition::float_floor(step_thr[t]);
                f_bits[t / kBlock][f] = std::uint32_t(1) << (t % kBlock);
            }
        }

        // Step 3: Pack decisions for a block of thresholds in one NEON pass.
        if (int(ws_.et_slots64.size()) < m) ws_.et_slots64.resize(std::size_t(m));
        const int nw = (m + 63) >> 6;
        if (int(ws_.et_rwords.size()) < nw) ws_.et_rwords.resize(std::size_t(nw));
        Slot* __restrict slots = reinterpret_cast<Slot*>(ws_.et_slots64.data());
        std::uint64_t* __restrict rwords = ws_.et_rwords.data();

        auto pack_range = [&](int a, int b, int block) noexcept {
            const std::uint32_t* f_bit = f_bits[block];
            float32x4_t vF[MaxD / 4];
            uint32x4_t vB[MaxD / 4];
            for (int v = 0; v < n_vec; ++v) {
                vF[v] = vld1q_f32(f_cut + (v << 2));
                vB[v] = vld1q_u32(f_bit + (v << 2));
            }
            for (int i = a; i < b; ++i) {
                const auto id = block == 0 ? std::uint32_t(i) : std::uint32_t(slots[i]) & kIdMask;
                const float* __restrict ri = rx + std::size_t(s[id].row) * sd;
                std::uint32_t mask = 0u;
                if (n_vec > 0) {
                    uint32x4_t acc = vandq_u32(vcgtq_f32(vld1q_f32(ri), vF[0]), vB[0]);
                    for (int v = 1; v < n_vec; ++v) {
                        acc = vorrq_u32(acc, vandq_u32(vcgtq_f32(vld1q_f32(ri + (v << 2)), vF[v]), vB[v]));
                    }
                    const uint32x2_t p = vorr_u32(vget_low_u32(acc), vget_high_u32(acc));
                    mask = vget_lane_u32(p, 0) | vget_lane_u32(p, 1);
                }
                for (int f = d_rem; f < d; ++f) {
                    if (ri[f] > f_cut[f]) mask |= f_bit[f];
                }
                const auto row = Outputs == 1 ? id : std::uint32_t(s[id].row);
                slots[i] = Slot(row) | (Slot(mask) << kIdBits);
            }
        };
        if (tree_workers_ > 1 && m >= 2048) {
            const int nc = std::min(tree_workers_, std::max(2, m / 1024));
            parallel_for(std::size_t(nc), tree_workers_, double(m) * double(d) * 2., [&](std::size_t ci) {
                pack_range(int(ci) * m / nc, (int(ci) + 1) * m / nc, 0);
            });
        } else {
            pack_range(0, m, 0);
        }

        // Score in draw order. The centered gain screen is single-output only.
        const double t0 = ws_.t[0];
        const double mu0 = t0 / wt;
        const double base_p = (t0 * t0) / wt;
        const bool wt_screen_ok = (wt < 1e100) && std::isfinite(base_p);
        auto calc_safe_gain = [&](double bp) noexcept -> double {
            if (!wt_screen_ok || !(bp < 1e100)) return -1.;
            const double g = (bp - base_p) - 1e-10 * (std::abs(bp) + std::abs(base_p) + 1.0);
            return (g > 1e-100) ? (g / wt) : -1.;
        };
        double best_proxy = best.proxy;
        double safe_gain = calc_safe_gain(best_proxy);
        int best_step = -1, best_nl = 0;
        constexpr int kScreenMin = 32;  // shorter sums are cheaper to take exactly

        for (int t = 0; t < K; ++t) {
            if constexpr (MaxD > 32) {
                if (t == 32) pack_range(0, m, 1);
            }
            const int nl = partition_slots_big(slots, m, kIdBits + t % kBlock, rwords);
            const int nr = m - nl;
            if (nl >= min_leaf && nr >= min_leaf) {
                if constexpr (Outputs > 1) {
                    if (double(nl) < mwl || double(nr) < mwl) continue;
                    // Adding or subtracting a target is an exact replacement
                    // for fma(+/-1, target, sum). Preserve sklearn's walk.
                    const double* total = ws_.t.data();
                    double sums[Outputs]{};
                    auto target = [&](int i) {
                        return ds_.target + std::size_t(std::uint32_t(slots[i]) & kIdMask) * Outputs;
                    };
                    if (nl <= nr) {
                        for (int k = 0; k < nl; ++k) {
                            const double* y = target(k);
                            for (int o = 0; o < Outputs; ++o) sums[o] += y[o];
                        }
                    } else {
                        for (int o = 0; o < Outputs; ++o) sums[o] = total[o];
                        for (int k = m - 1; k >= nl; --k) {
                            const double* y = target(k);
                            for (int o = 0; o < Outputs; ++o) sums[o] -= y[o];
                        }
                    }
                    const double sc = Criterion::mse_proxy(sums, total, nl, nr, Outputs, ds_.exact_parity);
                    if (sc > best_proxy) {
                        best_proxy = sc;
                        best_step = t;
                        best_nl = nl;
                    }
                    continue;
                }
                // sklearn's sum of the smaller child is one chain of dependent
                // additions in sample order. Most candidates cannot beat the
                // best split so far, and the gain screen below proves it from
                // the sum. With unit weights, first bound the sum by adding in
                // four lanes: the error of either order is at most
                // n u sum|terms| (u = 2^-53), so if no value within twice that
                // passes the screen, the exact sum would not pass it either.
                if (unit && safe_gain > 0. && std::min(nl, nr) >= kScreenMin) {
                    double a0 = 0., a1 = 0., a2 = 0., a3 = 0., b0 = 0., b1 = 0., b2 = 0., b3 = 0.;
                    const int lo = nl <= nr ? 0 : nl, hi = nl <= nr ? nl : m;
                    int k = lo;
                    for (; k + 4 <= hi; k += 4) {
                        const double y0 = s[std::uint32_t(slots[k]) & kIdMask].w, y1 = s[std::uint32_t(slots[k + 1]) & kIdMask].w;
                        const double y2 = s[std::uint32_t(slots[k + 2]) & kIdMask].w, y3 = s[std::uint32_t(slots[k + 3]) & kIdMask].w;
                        a0 += y0; a1 += y1; a2 += y2; a3 += y3;
                        b0 += std::abs(y0); b1 += std::abs(y1); b2 += std::abs(y2); b3 += std::abs(y3);
                    }
                    for (; k < hi; ++k) {
                        const double y = s[std::uint32_t(slots[k]) & kIdMask].w;
                        a0 += y;
                        b0 += std::abs(y);
                    }
                    const double part = (a0 + a1) + (a2 + a3);
                    const double mass = (b0 + b1) + (b2 + b3) + (nl <= nr ? 0. : std::abs(t0));
                    const double sa = nl <= nr ? part : t0 - part;
                    const double wl_s = double(nl), wr_s = wt - wl_s;
                    const double da = std::fma(-wl_s, mu0, sa);
                    // |sl0 - sa| <= 2 (n + 4) u mass; d0 adds one rounding of each.
                    const double err = 2.5e-16 * double(m + 8) * mass + 4.5e-16 * std::abs(da);
                    const double bound = (std::abs(da) + err) * (1. + 1e-15);
                    if (wl_s >= mwl && wr_s >= mwl && bound * bound <= safe_gain * (wl_s * wr_s)) continue;
                }
                double sl0, wl;
                if (nl <= nr) {
                    if (unit) {
                        sl0 = 0.;
                        for (int k = 0; k < nl; ++k) sl0 += s[std::uint32_t(slots[k]) & kIdMask].w;
                        wl = double(nl);
                    } else {
                        sl0 = 0.; wl = 0.;
                        for (int k = 0; k < nl; ++k) {
                            const Sample& e = s[std::uint32_t(slots[k]) & kIdMask];
                            const double wk = double(e.y);
                            sl0 = std::fma(wk, e.w, sl0);
                            wl += wk;
                        }
                    }
                } else {
                    sl0 = t0;
                    if (unit) {
                        for (int k = m - 1; k >= nl; --k) sl0 -= s[std::uint32_t(slots[k]) & kIdMask].w;
                        wl = wt - double(nr);
                    } else {
                        wl = wt;
                        for (int k = m - 1; k >= nl; --k) {
                            const Sample& e = s[std::uint32_t(slots[k]) & kIdMask];
                            const double wk = double(e.y);
                            sl0 = std::fma(-wk, e.w, sl0);
                            wl -= wk;
                        }
                    }
                }
                const double wr = wt - wl;
                if (wl >= mwl && wr >= mwl) {
                    if (__builtin_expect(safe_gain > 0., 1)) {
                        const double d0 = std::fma(-wl, mu0, sl0);
                        if (__builtin_expect(!(d0 * d0 <= safe_gain * (wl * wr)), 0)) {
                            const double sr0 = t0 - sl0;
                            const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
                            if (sc > best_proxy) {
                                best_proxy = sc;
                                best_step = t;
                                best_nl = nl;
                                safe_gain = calc_safe_gain(best_proxy);
                            }
                        }
                    } else {
                        const double sr0 = t0 - sl0;
                        const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
                        if (sc > best_proxy) {
                            best_proxy = sc;
                            best_step = t;
                            best_nl = nl;
                            safe_gain = calc_safe_gain(best_proxy);
                        }
                    }
                }
            }
        }

        if (best_step >= 0) {
            if (last_feature != step_f[best_step]) {
                if constexpr (MaxD > 32) {
                    if (K > 32 && best_step < 32) {
                        // Only the winning threshold needs to be restored.
                        const int f = step_f[best_step];
                        for (int i = 0; i < m; ++i) {
                            const auto id = std::uint32_t(slots[i]);
                            const float value = rx[std::size_t(s[id].row) * sd + f];
                            slots[i] = id | (std::uint64_t(value > f_cut[f]) << (32 + best_step));
                        }
                    }
                }
                partition_slots_big(slots, m, kIdBits + best_step % kBlock, rwords);
            }
            if constexpr (Outputs > 1) {
                for (int i = 0; i < m; ++i) s[i] = {std::int32_t(std::uint32_t(slots[i]) & kIdMask), 0, 1.};
            } else {
                if (int(ws_.bank[1].size()) < m) ws_.bank[1].resize(std::size_t(m));
                Sample* __restrict scratch = ws_.bank[1].data();
                for (int i = 0; i < m; ++i) scratch[i] = s[std::uint32_t(slots[i]) & kIdMask];
                std::memcpy(s, scratch, std::size_t(m) * sizeof(Sample));
            }
            best = {best_proxy, step_f[best_step], step_thr[best_step], best_nl > m - best_nl, best_nl, 0, true};
        }
        return n_total;
    }
#endif

    // L1-resident 100% bit-exact DFS for exact-parity ExtraTrees / ExtraTree subtrees (m <= 256).
    // Transposes the m rows of ds_.rowx ONCE into a feature-major L1 tile via NEON 4x4 transpose,
    // then runs the entire subtree on 1-byte ord[] indices and L1 l_wy[] with exact sklearn
    // PRNG draws, exact two-pointer partitions, and exact FMA sums.
    void build_mini_exact_et_subtree(const Workspace::Frame& root_fr, const Sample* __restrict root_src,
                                     int root_m, double root_wt, double root_imp, std::size_t value_stride,
                                     GenTree& out) {
        constexpr int kM = 256;
        const int d = ds_.d;
        const float tol = ds_.tolerance();
        const int min_leaf = p_.min_leaf;
        const int min_split = p_.min_split;
        const double mwl = p_.min_weight_leaf;
        const bool unit = unit_w_;

        struct MiniWY { double w, y; };
        alignas(16) MiniWY l_wy[kM];
        for (int i = 0; i < root_m; ++i) l_wy[i] = {double(root_src[i].y), root_src[i].w};

        // Mini-tree slots use eight bits for the local ID and 24 bits for
        // split decisions. Rescan the row tile between blocks of 24 draws.
        bool any_nz = false;
        for (int f = 0; f < d; ++f) any_nz = any_nz || (ds_.has_neg_zero[std::size_t(f)] != 0u);
#if defined(__aarch64__)
        auto packed_tile = [&](auto width) {
            DrawStream rs(seed_);
            // Copies the compiler can keep in registers: stores through
            // `features` could otherwise alias the captured originals.
            const float tol_ = tol;
            const int min_leaf_ = min_leaf, min_split_ = min_split;
            const double mwl_ = mwl;
            const bool unit_ = unit;
            const int max_features_ = p_.max_features, max_depth_ = p_.max_depth;
            const std::uint8_t* __restrict is_constant_ = ds_.constant.data();
            const std::uint64_t* __restrict fm_mult = ds_.fm.mult.data();
            const std::uint32_t fm_size = std::uint32_t(ds_.fm.mult.size());
            const std::uint32_t* __restrict draws = rs.buf;
            int draw_pos = rs.pos;
            auto next_draw = [&]() __attribute__((always_inline)) -> std::uint32_t {
                if (__builtin_expect(draw_pos == DrawStream::kSize, 0)) {
                    rs.refill();
                    draw_pos = 0;
                }
                return draws[draw_pos++] & 0x7fffffffu;
            };
            // rand_int(low, high) on the next draw (FastModTable::mod).
            auto rand_below = [&](int low, int high) __attribute__((always_inline)) -> int {
                const std::uint32_t span = std::uint32_t(high - low);
                const std::uint32_t r = next_draw();
                if (__builtin_expect(span < fm_size, 1)) {
                    if (span <= 1u) return low;
                    return low + int(r - std::uint32_t((static_cast<unsigned __int128>(r) *
                                                        static_cast<unsigned __int128>(fm_mult[span])) >> 64) * span);
                }
                return low + int(r % span);
            };
            constexpr int MaxD = decltype(width)::value;
            const int d_pad = (d + 3) & ~3;
            alignas(16) float rtile[kM * MaxD];
            const float* __restrict rx = ds_.rowx;
            const std::size_t sd = std::size_t(d);
            for (int i = 0; i < root_m; ++i) {
                const float* __restrict src_r = rx + std::size_t(root_src[i].row) * sd;
                float* __restrict dst_r = rtile + std::size_t(i) * std::size_t(d_pad);
                std::memcpy(dst_r, src_r, std::size_t(d) * sizeof(float));
                for (int f = d; f < d_pad; ++f) dst_r[f] = 0.f;
            }
            const int n_vec = d_pad >> 2;

            std::uint8_t ord[kM];
            for (int i = 0; i < root_m; ++i) ord[i] = std::uint8_t(i);
            alignas(16) std::uint32_t slots[kM + 16];
            std::int32_t* __restrict features = ws_.features.data();
            std::int32_t* __restrict constants = ws_.constant_features.data();

            struct MiniEtFrame {
                int begin, size, depth, parent, known;
                bool left, carried;
                double impurity, wt, sq, t0;
            };
            MiniEtFrame mstack[kM + 2];
            int sp = 0;
            mstack[sp++] = {0, root_m, root_fr.depth, root_fr.parent, root_fr.known,
                            root_fr.left, true, root_imp, root_wt, sq_total_, ws_.t[0]};

            auto emit_leaf = [&](int parent, bool is_left, int depth, int samples, double imp,
                                 double wt_v, double t0_v) {
                const int nid = int(out.nodes.size());
                if (parent >= 0)
                    (is_left ? out.nodes[std::size_t(parent)].left : out.nodes[std::size_t(parent)].right) = nid;
                out.depth = std::max(out.depth, depth);
                Node node;
                node.samples = samples;
                node.impurity = imp;
                out.nodes.push_back(node);
                out.missing_left.push_back(0u);
                const std::size_t base = out.counts.size();
                out.counts.resize(base + value_stride, 0.);
                out.counts[base] = t0_v;
                out.counts.back() = wt_v;
            };

            const float64x2_t vinv_den = vdupq_n_f64(2147483647.);

            while (sp > 0) {
                const MiniEtFrame fr = mstack[--sp];
                const int m = fr.size;
                std::uint8_t* __restrict sub_ord = ord + fr.begin;

                if (m == 1) {
                    const MiniWY e0 = l_wy[sub_ord[0]];
                    emit_leaf(fr.parent, fr.left, fr.depth, 1, fr.impurity, e0.w, singleton_sum(e0.w, e0.y));
                    continue;
                }

                double t0, sq, wt;
                if (fr.carried) {
                    t0 = fr.t0; sq = fr.sq; wt = fr.wt;
                } else if (unit_) {
                    t0 = 0.; sq = 0.;
                    for (int i = 0; i < m; ++i) {
                        const double yi = l_wy[sub_ord[i]].y;
                        t0 += yi;
                        sq = std::fma(yi, yi, sq);
                    }
                    wt = double(m);
                } else {
                    t0 = 0.; sq = 0.; wt = 0.;
                    for (int i = 0; i < m; ++i) {
                        const MiniWY e = l_wy[sub_ord[i]];
                        const double wy = e.w * e.y;
                        t0 += wy;
                        sq = std::fma(wy, e.y, sq);
                        wt += e.w;
                    }
                }

                const double impurity = fr.impurity;
                if (fr.depth >= max_depth_ || m < min_split_ || m / 2 < min_leaf_ ||
                    wt < 2. * mwl_ || impurity <= eps) {
                    emit_leaf(fr.parent, fr.left, fr.depth, m, impurity, wt, t0);
                    continue;
                }

                // Ultra-fast 100% bit-exact branch-free m == 2 path: defers forest_random_threshold fdiv
                // to the winning feature ONLY (1 fdiv instead of 16!) with ZERO swaps & ZERO branch mispredicts!
                if (m == 2) {
                    const std::uint8_t orig0 = sub_ord[0], orig1 = sub_ord[1];
                    const float* __restrict r0 = rtile + std::size_t(orig0) * std::size_t(d_pad);
                    const float* __restrict r1 = rtile + std::size_t(orig1) * std::size_t(d_pad);
                    const MiniWY e0 = l_wy[orig0], e1 = l_wy[orig1];
                    const double wr0 = wt - e0.w, wr1 = wt - e1.w;
                    double sc0 = -std::numeric_limits<double>::infinity();
                    double sc1 = -std::numeric_limits<double>::infinity();
                    if (e0.w >= mwl_ && wr0 >= mwl_) {
                        const double sl = std::fma(e0.w, e0.y, 0.);
                        const double sr = t0 - sl;
                        sc0 = (sl * sl) / e0.w + (sr * sr) / wr0;
                    }
                    if (e1.w >= mwl_ && wr1 >= mwl_) {
                        const double sl = std::fma(e1.w, e1.y, 0.);
                        const double sr = t0 - sl;
                        sc1 = (sl * sl) / e1.w + (sr * sr) / wr1;
                    }
                    int f_i = d, n_visited = 0, n_found = 0, n_drawn = 0;
                    int n_total = fr.known;
                    double best_proxy = -std::numeric_limits<double>::infinity();
                    int best_f = -1;
                    float best_lo = 0.f, best_hi = 0.f;
                    unsigned best_draw = 0u;
                    std::uint8_t best_lid = orig0, best_rid = orig1;

                    while (f_i > n_total && (n_visited < max_features_ || n_visited <= n_found + n_drawn)) {
                        ++n_visited;
                        int f_j = int(rand_below(n_drawn, f_i - n_found));
                        if (f_j < fr.known) {
                            std::swap(features[n_drawn], features[f_j]);
                            ++n_drawn;
                            continue;
                        }
                        f_j += n_found;
                        const int f = features[f_j];
                        if (is_constant_[std::size_t(f)]) {
                            std::swap(features[f_j], features[n_total]);
                            ++n_found; ++n_total;
                            continue;
                        }
                        const float a0 = r0[f], a1 = r1[f];
                        const float lo = a1 < a0 ? a1 : a0, hi = a1 > a0 ? a1 : a0;
                        if (hi <= lo + tol_) {
                            std::swap(features[f_j], features[n_total]);
                            ++n_found; ++n_total;
                            continue;
                        }
                        const unsigned dr = next_draw();
                        // At the inclusive RNG endpoint, cancellation can put the
                        // computed threshold above hi. Reject the empty right child
                        // without changing the draw count or feature permutation.
                        if (__builtin_expect(dr == 2147483647u, 0) &&
                            forest_random_threshold(lo, hi, dr) >= double(hi)) {
                            --f_i;
                            std::swap(features[f_i], features[f_j]);
                            continue;
                        }
                        const bool a0_left = (a0 < a1);
                        const double sc = a0_left ? sc0 : sc1;
                        if (sc > best_proxy) {
                            best_proxy = sc;
                            best_f = f;
                            best_lo = lo;
                            best_hi = hi;
                            best_draw = dr;
                            best_lid = a0_left ? orig0 : orig1;
                            best_rid = a0_left ? orig1 : orig0;
                        }
                        --f_i;
                        std::swap(features[f_i], features[f_j]);
                    }
                    std::memcpy(features, constants, sizeof(std::int32_t) * std::size_t(fr.known));
                    std::memcpy(constants + fr.known, features + fr.known, sizeof(std::int32_t) * std::size_t(n_found));

                    if (best_f >= 0) {
                        const MiniWY el = l_wy[best_lid], er = l_wy[best_rid];
                        const double wl = el.w, wr = wt - wl;
                        const double cl0 = std::fma(wl, el.y, 0.);
                        const double sq_left = std::fma(wl * el.y, el.y, 0.);
                        double il = 0., ir = 0.;
                        crit_.mse_children(&cl0, &t0, sq_left, sq, wl, wr, il, ir);
                        double gain = std::fma(-(wr / wt), ir, impurity);
                        gain = std::fma(-(wl / wt), il, gain);
                        gain *= wt / total_w_;
                        // Match the rejection test even when finite targets overflow the sum of squares.
                        if (!(gain + eps < p_.min_decrease)) {
                            const double best_thr = forest_random_threshold(best_lo, best_hi, best_draw);
                            const int nid = int(out.nodes.size());
                            if (fr.parent >= 0)
                                (fr.left ? out.nodes[std::size_t(fr.parent)].left : out.nodes[std::size_t(fr.parent)].right) = nid;
                            out.depth = std::max(out.depth, fr.depth + 1);
                            Node node;
                            node.samples = 2;
                            node.impurity = impurity;
                            node.feature = best_f;
                            node.threshold = best_thr;
                            out.nodes.push_back(node);
                            out.missing_left.push_back(0u);
                            if (value_stride == 2u) {
                                out.counts.push_back(t0);
                                out.counts.push_back(wt);
                            } else {
                                const std::size_t base = out.counts.size();
                                out.counts.resize(base + value_stride, 0.);
                                out.counts[base] = t0;
                                out.counts.back() = wt;
                            }
                            emit_leaf(nid, true, fr.depth + 1, 1, il, wl, singleton_sum(wl, el.y));
                            emit_leaf(nid, false, fr.depth + 1, 1, ir, er.w, singleton_sum(er.w, er.y));
                            continue;
                        }
                    }
                    emit_leaf(fr.parent, fr.left, fr.depth, 2, impurity, wt, t0);
                    continue;
                }

                // Step 1: Compute [lo[f], hi[f]] for ALL d features in ONE branch-free NEON pass over rtile!
                alignas(16) float lo_a[MaxD], hi_a[MaxD];
                {
                    const float* __restrict r0 = rtile + std::size_t(sub_ord[0]) * std::size_t(d_pad);
                    float32x4_t vlo[MaxD / 4], vhi[MaxD / 4];
                    for (int v = 0; v < n_vec; ++v) {
                        vlo[v] = vhi[v] = vld1q_f32(r0 + (v << 2));
                    }
                    for (int i = 1; i < m; ++i) {
                        const float* __restrict ri = rtile + std::size_t(sub_ord[i]) * std::size_t(d_pad);
                        for (int v = 0; v < n_vec; ++v) {
                            const float32x4_t x = vld1q_f32(ri + (v << 2));
                            vlo[v] = vminq_f32(vlo[v], x);
                            vhi[v] = vmaxq_f32(vhi[v], x);
                        }
                    }
                    for (int v = 0; v < n_vec; ++v) {
                        vst1q_f32(lo_a + (v << 2), vlo[v]);
                        vst1q_f32(hi_a + (v << 2), vhi[v]);
                    }
                }

                // Step 2: Run exact sklearn PRNG feature draw loop once (zero data gathers!).
                int f_i = d, n_visited = 0, n_found = 0, n_drawn = 0;
                int n_total = fr.known;
                int last_feature = -1;
                int K = 0;
                int step_f[MaxD];
                double step_lo[MaxD], step_hi[MaxD], step_dr[MaxD], step_thr[MaxD];
                alignas(16) float f_cut[MaxD]{};
                alignas(16) std::uint32_t f_bits[(MaxD + 23) / 24][MaxD]{};

                while (f_i > n_total && (n_visited < max_features_ || n_visited <= n_found + n_drawn)) {
                    ++n_visited;
                    int f_j = int(rand_below(n_drawn, f_i - n_found));
                    if (f_j < fr.known) {
                        std::swap(features[n_drawn], features[f_j]);
                        ++n_drawn;
                        continue;
                    }
                    f_j += n_found;
                    const int f = features[f_j];
                    const std::size_t fs = std::size_t(f);
                    last_feature = f;
                    if (is_constant_[fs] || hi_a[f] <= lo_a[f] + tol_) {
                        std::swap(features[f_j], features[n_total]);
                        ++n_found; ++n_total;
                        continue;
                    }
                    step_f[K] = f;
                    step_lo[K] = double(lo_a[f]);
                    step_hi[K] = double(hi_a[f]);
                    step_dr[K] = double(next_draw());
                    ++K;
                    --f_i;
                    std::swap(features[f_i], features[f_j]);
                }
                std::memcpy(features, constants, sizeof(std::int32_t) * std::size_t(fr.known));
                std::memcpy(constants + fr.known, features + fr.known, sizeof(std::int32_t) * std::size_t(n_found));

                if (K == 0) {
                    emit_leaf(fr.parent, fr.left, fr.depth, m, impurity, wt, t0);
                    continue;
                }

                // Compute all K thresholds 2-wide in exact IEEE-754 NEON float64x2_t.
                {
                    int k = 0;
                    for (; k + 2 <= K; k += 2) {
                        const float64x2_t vlo = vld1q_f64(step_lo + k);
                        const float64x2_t vhi = vld1q_f64(step_hi + k);
                        const float64x2_t vdr = vld1q_f64(step_dr + k);
                        float64x2_t vthr = vaddq_f64(vdivq_f64(vmulq_f64(vsubq_f64(vhi, vlo), vdr), vinv_den), vlo);
                        vthr = vbslq_f64(vceqq_f64(vthr, vhi), vlo, vthr);
                        vst1q_f64(step_thr + k, vthr);
                    }
                    if (k < K) {
                        double thr = (step_hi[k] - step_lo[k]) * step_dr[k] / 2147483647. + step_lo[k];
                        step_thr[k] = (thr == step_hi[k]) ? step_lo[k] : thr;
                    }
                    for (int t = 0; t < K; ++t) f_cut[step_f[t]] = gathered_partition::float_floor(step_thr[t]);
                    if (m > 16) {
                        for (int t = 0; t < K; ++t) f_bits[t / 24][step_f[t]] = std::uint32_t(1) << (8 + t % 24);
                    }
                }

                // Every candidate is scored on the order its own partition
                // leaves. wy_at(k) is the sample at position k of that order.
                double best_proxy = -std::numeric_limits<double>::infinity();
                int best_step = -1, best_nl = 0;
                // Sums of the best split so far: a candidate with the same sums
                // has the same proxy, which does not replace it.
                double best_sl0 = std::numeric_limits<double>::quiet_NaN(), best_wl = 0.;
                const double mu0 = t0 / wt;
                const double base_p = (t0 * t0) / wt;
                const bool wt_screen_ok = (wt < 1e100) && std::isfinite(base_p);
                auto calc_safe_gain = [&](double bp) noexcept -> double {
                    if (!wt_screen_ok || !(bp < 1e100)) return -1.;
                    const double g = (bp - base_p) - 1e-10 * (std::abs(bp) + std::abs(base_p) + 1.0);
                    return (g > 1e-100) ? (g / wt) : -1.;
                };
                double safe_gain = -1.;
                auto score = [&](int t, int nl, auto&& wy_at) __attribute__((always_inline)) {
                    const int nr = m - nl;
                    if (nl >= min_leaf_ && nr >= min_leaf_) {
                        double sl0, wl;
                        if (nl <= nr) {
                            if (unit_) {
                                sl0 = 0.;
                                for (int k = 0; k < nl; ++k) sl0 += wy_at(k).y;
                                wl = double(nl);
                            } else {
                                sl0 = 0.; wl = 0.;
                                for (int k = 0; k < nl; ++k) {
                                    const MiniWY e = wy_at(k);
                                    sl0 = std::fma(e.w, e.y, sl0);
                                    wl += e.w;
                                }
                            }
                        } else {
                            sl0 = t0;
                            if (unit_) {
                                for (int k = m - 1; k >= nl; --k) sl0 -= wy_at(k).y;
                                wl = wt - double(nr);
                            } else {
                                wl = wt;
                                for (int k = m - 1; k >= nl; --k) {
                                    const MiniWY e = wy_at(k);
                                    sl0 = std::fma(-e.w, e.y, sl0);
                                    wl -= e.w;
                                }
                            }
                        }
                        const double wr = wt - wl;
                        if (wl >= mwl_ && wr >= mwl_ && !(sl0 == best_sl0 && wl == best_wl)) {
                            if (__builtin_expect(safe_gain > 0., 1)) {
                                const double d0 = std::fma(-wl, mu0, sl0);
                                if (__builtin_expect(!(d0 * d0 <= safe_gain * (wl * wr)), 0)) {
                                    const double sr0 = t0 - sl0;
                                    const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
                                    if (sc > best_proxy) {
                                        best_proxy = sc;
                                        best_step = t;
                                        best_nl = nl;
                                        best_sl0 = sl0;
                                        best_wl = wl;
                                        safe_gain = calc_safe_gain(best_proxy);
                                    }
                                }
                            } else {
                                const double sr0 = t0 - sl0;
                                const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
                                if (sc > best_proxy) {
                                    best_proxy = sc;
                                    best_step = t;
                                    best_nl = nl;
                                    best_sl0 = sl0;
                                    best_wl = wl;
                                    safe_gain = calc_safe_gain(best_proxy);
                                }
                            }
                        }
                    }
                };

                if (m <= 16) {
                    // Step 3: which samples each drawn feature sends right, as a
                    // mask over the node's samples in their order at entry.
                    alignas(16) std::uint32_t right_of[MaxD];
                    {
                        float32x4_t vF[MaxD / 4];
                        uint32x4_t acc[MaxD / 4];
                        for (int v = 0; v < n_vec; ++v) {
                            vF[v] = vld1q_f32(f_cut + (v << 2));
                            acc[v] = vdupq_n_u32(0u);
                        }
                        for (int i = 0; i < m; ++i) {
                            const float* __restrict ri = rtile + std::size_t(sub_ord[i]) * std::size_t(d_pad);
                            const uint32x4_t bit = vdupq_n_u32(std::uint32_t(1) << i);
                            for (int v = 0; v < n_vec; ++v)
                                acc[v] = vorrq_u32(acc[v], vandq_u32(vcgtq_f32(vld1q_f32(ri + (v << 2)), vF[v]), bit));
                        }
                        for (int v = 0; v < n_vec; ++v) vst1q_u32(right_of + (v << 2), acc[v]);
                    }
                    std::uint8_t entry_ids[16];
                    MiniWY entry_wy[16];
                    for (int i = 0; i < m; ++i) {
                        entry_ids[i] = sub_ord[i];
                        entry_wy[i] = l_wy[sub_ord[i]];
                    }
                    const unsigned lowm = (1u << m) - 1u;

                    // Step 4: replay the K partitions, then score each candidate
                    // on the order its partition produced.
                    alignas(16) std::uint8_t order_after[MaxD][16];
                    const std::uint8_t* order_of[MaxD];
                    int nl_of[MaxD];
                    if (m <= 5) {
                        // One table step per partition: the order is a state.
                        const std::uint8_t* __restrict next_m =
                            small_partition::kTablesTiny.next + small_partition::TablesTiny::kNextOff[m];
                        const std::uint8_t(*perm_m)[8] =
                            small_partition::kTablesTiny.perm + small_partition::TablesTiny::kPermOff[m];
                        unsigned st = 0u;
                        for (int t = 0; t < K; ++t) {
                            const unsigned rm = right_of[step_f[t]] & lowm;
                            nl_of[t] = m - __builtin_popcount(rm);
                            st = next_m[(st << m) | rm];
                            order_of[t] = perm_m[st];
                        }
                        // The smaller child has one or two samples here. Take both
                        // terms without branches; a missing second term adds -0.0
                        // (as a product for the weighted sums), which changes no sum.
                        for (int t = 0; t < K; ++t) {
                            const std::uint8_t* __restrict o = order_of[t];
                            const int nl = nl_of[t], nr = m - nl;
                            if (nl < min_leaf_ || nr < min_leaf_) continue;
                            const bool fwd = nl <= nr;
                            const bool two = (fwd ? nl : nr) == 2;
                            const MiniWY e0 = entry_wy[fwd ? o[0] : o[m - 1]];
                            const MiniWY e1 = entry_wy[fwd ? o[1] : o[m - 2]];
                            double sl0, wl;
                            if (unit_) {
                                const double y1 = two ? e1.y : 0.;
                                sl0 = fwd ? (0. + e0.y) + (two ? y1 : -0.) : (t0 - e0.y) - y1;
                                wl = fwd ? double(nl) : wt - double(nr);
                            } else {
                                const double w0 = fwd ? e0.w : -e0.w;
                                const double w1 = two ? (fwd ? e1.w : -e1.w) : -0.;
                                sl0 = std::fma(w1, two ? e1.y : 0., std::fma(w0, e0.y, fwd ? 0. : t0));
                                wl = ((fwd ? 0. : wt) + w0) + w1;
                            }
                            const double wr = wt - wl;
                            if (!(wl >= mwl_ && wr >= mwl_)) continue;
                            // Repeats of the best split pass the screen; skip them.
                            if (sl0 == best_sl0 && wl == best_wl) continue;
                            if (__builtin_expect(safe_gain > 0., 1)) {
                                const double d0 = std::fma(-wl, mu0, sl0);
                                if (__builtin_expect(d0 * d0 <= safe_gain * (wl * wr), 1)) continue;
                            }
                            const double sr0 = t0 - sl0;
                            const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
                            if (sc > best_proxy) {
                                best_proxy = sc;
                                best_step = t;
                                best_nl = nl;
                                best_sl0 = sl0;
                                best_wl = wl;
                                safe_gain = calc_safe_gain(best_proxy);
                            }
                        }
                        if (best_step < 0) {
                            emit_leaf(fr.parent, fr.left, fr.depth, m, impurity, wt, t0);
                            continue;
                        }
                        if (last_feature != step_f[best_step])
                            st = next_m[(st << m) | (right_of[step_f[best_step]] & lowm)];
                        for (int i = 0; i < m; ++i) sub_ord[i] = entry_ids[perm_m[st][i]];
                    } else {
                        uint8x16_t ord16;
                        if (m <= 8) {
                            const std::uint8_t* __restrict perm_m =
                                small_partition::kTables8.perm[small_partition::Tables8::base(m)];
                            uint8x8_t ord8 = vld1_u8(small_partition::kLane);
                            for (int t = 0; t < K; ++t) {
                                const unsigned rm = right_of[step_f[t]] & lowm;
                                nl_of[t] = m - __builtin_popcount(rm);
                                const unsigned R = small_partition::right8(small_partition::expand8(rm), ord8);
                                ord8 = small_partition::partition8(ord8, perm_m, R);
                                vst1_u8(order_after[t], ord8);
                            }
                            ord16 = vcombine_u8(ord8, vdup_n_u8(0));
                        } else {
                            ord16 = vld1q_u8(small_partition::kLane);
                            for (int t = 0; t < K; ++t) {
                                const unsigned rm = right_of[step_f[t]] & lowm;
                                const int nl = m - __builtin_popcount(rm);
                                nl_of[t] = nl;
                                const unsigned R = small_partition::right16(small_partition::expand16(rm), ord16, lowm);
                                ord16 = small_partition::partition16(ord16, R, m, nl);
                                vst1q_u8(order_after[t], ord16);
                            }
                        }
                        for (int t = 0; t < K; ++t) {
                            const std::uint8_t* __restrict o = order_after[t];
                            score(t, nl_of[t], [&](int k) -> const MiniWY& { return entry_wy[o[k]]; });
                        }

                        if (best_step < 0) {
                            emit_leaf(fr.parent, fr.left, fr.depth, m, impurity, wt, t0);
                            continue;
                        }
                        if (last_feature != step_f[best_step]) {
                            const unsigned rm = right_of[step_f[best_step]] & lowm;
                            const unsigned R = small_partition::right16(small_partition::expand16(rm), ord16, lowm);
                            ord16 = small_partition::partition16(ord16, R, m, best_nl);
                        }
                        alignas(16) std::uint8_t fin[16];
                        vst1q_u8(fin, ord16);
                        for (int i = 0; i < m; ++i) sub_ord[i] = entry_ids[fin[i]];
                    }
                } else {
                    // Step 3: The first block starts in sub_ord order. Later
                    // blocks keep the permutation left by every preceding draw.
                    auto pack_block = [&](int block) {
                        const std::uint32_t* f_bit = f_bits[block];
                        float32x4_t vF[MaxD / 4];
                        uint32x4_t vB[MaxD / 4];
                        for (int v = 0; v < n_vec; ++v) {
                            vF[v] = vld1q_f32(f_cut + (v << 2));
                            vB[v] = vld1q_u32(f_bit + (v << 2));
                        }
                        for (int i = 0; i < m; ++i) {
                            const auto id = block == 0 ? sub_ord[i] : std::uint8_t(slots[i]);
                            const float* __restrict ri = rtile + std::size_t(id) * std::size_t(d_pad);
                            uint32x4_t acc = vandq_u32(vcgtq_f32(vld1q_f32(ri), vF[0]), vB[0]);
                            for (int v = 1; v < n_vec; ++v) {
                                acc = vorrq_u32(acc, vandq_u32(vcgtq_f32(vld1q_f32(ri + (v << 2)), vF[v]), vB[v]));
                            }
                            const uint32x2_t p = vorr_u32(vget_low_u32(acc), vget_high_u32(acc));
                            const std::uint32_t mask = vget_lane_u32(p, 0) | vget_lane_u32(p, 1);
                            slots[i] = std::uint32_t(id) | mask;
                        }
                    };
                    pack_block(0);

                    // Step 4: Evaluate all K features on contiguous uint32_t slots[].
                    for (int t = 0; t < K; ++t) {
                        if constexpr (MaxD > 24) {
                            if (t && t % 24 == 0) pack_block(t / 24);
                        }
                        const int nl = partition_slots_u32(slots, m, 8 + t % 24);
                        score(t, nl, [&](int k) -> const MiniWY& { return l_wy[slots[k] & 0xFFu]; });
                    }

                    if (best_step < 0) {
                        emit_leaf(fr.parent, fr.left, fr.depth, m, impurity, wt, t0);
                        continue;
                    }

                    if (last_feature != step_f[best_step]) {
                        const int shift = 8 + best_step % 24;
                        if constexpr (MaxD > 24) {
                            if (best_step / 24 != (K - 1) / 24) {
                                const int f = step_f[best_step];
                                for (int i = 0; i < m; ++i) {
                                    const auto id = std::uint8_t(slots[i]);
                                    const float value = rtile[std::size_t(id) * d_pad + f];
                                    slots[i] = id | (std::uint32_t(value > f_cut[f]) << shift);
                                }
                            }
                        }
                        partition_slots_u32(slots, m, shift);
                    }
                    for (int i = 0; i < m; ++i) sub_ord[i] = std::uint8_t(slots[i]);
                }
                const int nl = best_nl, nr = m - nl;

                // Exact sklearn update_faithful + sum_squares on post-partition sub_ord.
                double cl0 = 0., wl = 0., sq_left = 0.;
                if (nl <= nr) {
                    if (unit_) {
                        for (int k = 0; k < nl; ++k) {
                            const double yk = l_wy[sub_ord[k]].y;
                            cl0 += yk;
                            sq_left = std::fma(yk, yk, sq_left);
                        }
                        wl = double(nl);
                    } else {
                        for (int k = 0; k < nl; ++k) {
                            const MiniWY e = l_wy[sub_ord[k]];
                            cl0 = std::fma(e.w, e.y, cl0);
                            sq_left = std::fma(e.w * e.y, e.y, sq_left);
                            wl += e.w;
                        }
                    }
                } else {
                    cl0 = t0;
                    wl = wt;
                    if (unit_) {
                        for (int k = m - 1; k >= nl; --k) cl0 -= l_wy[sub_ord[k]].y;
                        wl -= double(nr);
                        for (int k = 0; k < nl; ++k) {
                            const double yk = l_wy[sub_ord[k]].y;
                            sq_left = std::fma(yk, yk, sq_left);
                        }
                    } else {
                        for (int k = m - 1; k >= nl; --k) {
                            const MiniWY e = l_wy[sub_ord[k]];
                            cl0 = std::fma(-e.w, e.y, cl0);
                            wl -= e.w;
                        }
                        for (int k = 0; k < nl; ++k) {
                            const MiniWY e = l_wy[sub_ord[k]];
                            sq_left = std::fma(e.w * e.y, e.y, sq_left);
                        }
                    }
                }
                const double wr = wt - wl;
                double il = 0., ir = 0.;
                crit_.mse_children(&cl0, &t0, sq_left, sq, wl, wr, il, ir);
                double gain = std::fma(-(wr / wt), ir, impurity);
                gain = std::fma(-(wl / wt), il, gain);
                gain *= wt / total_w_;
                if (gain + eps < p_.min_decrease) {
                    emit_leaf(fr.parent, fr.left, fr.depth, m, impurity, wt, t0);
                    continue;
                }

                const int nid = int(out.nodes.size());
                if (fr.parent >= 0)
                    (fr.left ? out.nodes[std::size_t(fr.parent)].left : out.nodes[std::size_t(fr.parent)].right) = nid;
                out.depth = std::max(out.depth, fr.depth);
                Node node;
                node.samples = m;
                node.impurity = impurity;
                node.feature = step_f[best_step];
                node.threshold = step_thr[best_step];
                out.nodes.push_back(node);
                out.missing_left.push_back((nl > nr) ? 1u : 0u);
                if (value_stride == 2u) {
                    out.counts.push_back(t0);
                    out.counts.push_back(wt);
                } else {
                    const std::size_t base = out.counts.size();
                    out.counts.resize(base + value_stride, 0.);
                    out.counts[base] = t0;
                    out.counts.back() = wt;
                }

                const int cdepth = fr.depth + 1;
                const bool l_carried = unit_ && (nl <= nr);
                mstack[sp++] = {fr.begin + nl, nr, cdepth, nid, n_total, false, false, ir, 0., 0., 0.};
                if (nl == 1) {
                    const MiniWY el0 = l_wy[sub_ord[0]];
                    emit_leaf(nid, true, cdepth, 1, il, el0.w, singleton_sum(el0.w, el0.y));
                } else {
                    mstack[sp++] = {fr.begin, nl, cdepth, nid, n_total, true, l_carried, il, wl, sq_left, cl0};
                }
            }
            rs.pos = draw_pos;
            seed_ = rs.seed_after(seed_);
        };
        if (!any_nz && d <= 64) {
            if (d <= 24) packed_tile(std::integral_constant<int, 24>{});
            else packed_tile(std::integral_constant<int, 64>{});
            return;
        }
#endif

        // NEON 4x4 transpose of root_src[0..root_m-1] from row-major ds_.rowx into L1 tile[f * m_pad + i].
        const int m_pad = (root_m + 3) & ~3;
        const std::size_t tile_need = std::size_t(d) * std::size_t(m_pad);
        if (ws_.et_exact_tile.size() < tile_need) ws_.et_exact_tile.resize(tile_need);
        float* __restrict tile = ws_.et_exact_tile.data();
        const float* __restrict rx = ds_.rowx;
        const std::size_t sd = std::size_t(d);
        const std::size_t mp = std::size_t(m_pad);
        int ri = 0;
#if defined(__aarch64__)
        for (; ri + 4 <= root_m; ri += 4) {
            const float* __restrict r0 = rx + std::size_t(root_src[ri].row) * sd;
            const float* __restrict r1 = rx + std::size_t(root_src[ri + 1].row) * sd;
            const float* __restrict r2 = rx + std::size_t(root_src[ri + 2].row) * sd;
            const float* __restrict r3 = rx + std::size_t(root_src[ri + 3].row) * sd;
            int f = 0;
            for (; f + 4 <= d; f += 4) {
                const float32x4_t a0 = vld1q_f32(r0 + f);
                const float32x4_t a1 = vld1q_f32(r1 + f);
                const float32x4_t a2 = vld1q_f32(r2 + f);
                const float32x4_t a3 = vld1q_f32(r3 + f);
                const float32x4_t t0 = vtrn1q_f32(a0, a1);
                const float32x4_t t1 = vtrn2q_f32(a0, a1);
                const float32x4_t t2 = vtrn1q_f32(a2, a3);
                const float32x4_t t3 = vtrn2q_f32(a2, a3);
                const float32x4_t c0 = vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
                const float32x4_t c1 = vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
                const float32x4_t c2 = vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
                const float32x4_t c3 = vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
                vst1q_f32(tile + std::size_t(f) * mp + ri, c0);
                vst1q_f32(tile + std::size_t(f + 1) * mp + ri, c1);
                vst1q_f32(tile + std::size_t(f + 2) * mp + ri, c2);
                vst1q_f32(tile + std::size_t(f + 3) * mp + ri, c3);
            }
            for (; f < d; ++f) {
                float* dst = tile + std::size_t(f) * mp + ri;
                dst[0] = r0[f]; dst[1] = r1[f]; dst[2] = r2[f]; dst[3] = r3[f];
            }
        }
#endif
        for (; ri < root_m; ++ri) {
            const float* __restrict r = rx + std::size_t(root_src[ri].row) * sd;
            for (int f = 0; f < d; ++f) tile[std::size_t(f) * mp + ri] = r[f];
        }

        std::uint8_t ord[kM];
        for (int i = 0; i < root_m; ++i) ord[i] = std::uint8_t(i);
        alignas(16) float vals[kM + 4];
        std::int32_t* __restrict features = ws_.features.data();
        std::int32_t* __restrict constants = ws_.constant_features.data();

        struct MiniEtFrame {
            int begin, size, depth, parent, known;
            bool left, carried;
            double impurity, wt, sq, t0;
        };
        MiniEtFrame mstack[kM + 2];
        int sp = 0;
        mstack[sp++] = {0, root_m, root_fr.depth, root_fr.parent, root_fr.known,
                        root_fr.left, true, root_imp, root_wt, sq_total_, ws_.t[0]};

        auto emit_leaf = [&](int parent, bool is_left, int depth, int samples, double imp,
                             double wt_v, double t0_v) {
            const int nid = int(out.nodes.size());
            if (parent >= 0)
                (is_left ? out.nodes[std::size_t(parent)].left : out.nodes[std::size_t(parent)].right) = nid;
            out.depth = std::max(out.depth, depth);
            Node node;
            node.samples = samples;
            node.impurity = imp;
            out.nodes.push_back(node);
            out.missing_left.push_back(0u);
            if (value_stride == 2u) {
                out.counts.push_back(t0_v);
                out.counts.push_back(wt_v);
            } else {
                const std::size_t base = out.counts.size();
                out.counts.resize(base + value_stride, 0.);
                out.counts[base] = t0_v;
                out.counts.back() = wt_v;
            }
        };

        while (sp > 0) {
            const MiniEtFrame fr = mstack[--sp];
            const int m = fr.size;
            std::uint8_t* __restrict sub_ord = ord + fr.begin;

            if (m == 1) {
                const MiniWY e0 = l_wy[sub_ord[0]];
                emit_leaf(fr.parent, fr.left, fr.depth, 1, fr.impurity, e0.w, singleton_sum(e0.w, e0.y));
                continue;
            }

            double t0, sq, wt;
            if (fr.carried) {
                t0 = fr.t0;
                sq = fr.sq;
                wt = fr.wt;
            } else if (unit) {
                t0 = 0.; sq = 0.;
                for (int i = 0; i < m; ++i) {
                    const double yi = l_wy[sub_ord[i]].y;
                    t0 += yi;
                    sq = std::fma(yi, yi, sq);
                }
                wt = double(m);
            } else {
                t0 = 0.; sq = 0.; wt = 0.;
                for (int i = 0; i < m; ++i) {
                    const MiniWY e = l_wy[sub_ord[i]];
                    const double wy = e.w * e.y;
                    t0 += wy;
                    sq = std::fma(wy, e.y, sq);
                    wt += e.w;
                }
            }

            const double impurity = fr.impurity;
            if (fr.depth >= p_.max_depth || m < min_split || m / 2 < min_leaf ||
                wt < 2. * mwl || impurity <= eps) {
                emit_leaf(fr.parent, fr.left, fr.depth, m, impurity, wt, t0);
                continue;
            }

            // Ultra-fast 100% bit-exact m == 2 path: register swaps u0/u1, 2 fdiv pairs total,
            // direct 2-leaf emission with zero partition / recursion / stack traffic.
            if (m == 2) {
                const std::uint8_t orig0 = sub_ord[0];
                std::uint8_t u0 = orig0, u1 = sub_ord[1];
                const MiniWY e0 = l_wy[u0], e1 = l_wy[u1];
                const double wr0 = wt - e0.w, wr1 = wt - e1.w;
                double sc0 = -std::numeric_limits<double>::infinity();
                double sc1 = -std::numeric_limits<double>::infinity();
                if (e0.w >= mwl && wr0 >= mwl) {
                    const double sl = std::fma(e0.w, e0.y, 0.);
                    const double sr = t0 - sl;
                    sc0 = (sl * sl) / e0.w + (sr * sr) / wr0;
                }
                if (e1.w >= mwl && wr1 >= mwl) {
                    const double sl = std::fma(e1.w, e1.y, 0.);
                    const double sr = t0 - sl;
                    sc1 = (sl * sl) / e1.w + (sr * sr) / wr1;
                }
                int f_i = d, n_visited = 0, n_found = 0, n_drawn = 0;
                int n_total = fr.known;
                double best_proxy = -std::numeric_limits<double>::infinity();
                int best_f = -1;
                double best_thr = 0.;
                std::uint8_t best_lid = u0, best_rid = u1;

                while (f_i > n_total && (n_visited < p_.max_features || n_visited <= n_found + n_drawn)) {
                    ++n_visited;
                    int f_j = int(rand_int(n_drawn, f_i - n_found));
                    if (f_j < fr.known) {
                        std::swap(features[n_drawn], features[f_j]);
                        ++n_drawn;
                        continue;
                    }
                    f_j += n_found;
                    const int f = features[f_j];
                    const std::size_t fs = std::size_t(f);
                    if (ds_.constant[fs]) {
                        std::swap(features[f_j], features[n_total]);
                        ++n_found;
                        ++n_total;
                        continue;
                    }
                    const float* __restrict tf = tile + fs * mp;
                    const float v0 = tf[u0], v1 = tf[u1];
                    const float lo = v1 < v0 ? v1 : v0, hi = v1 > v0 ? v1 : v0;
                    if (hi <= lo + tol) {
                        std::swap(features[f_j], features[n_total]);
                        ++n_found;
                        ++n_total;
                        continue;
                    }
                    const double thr = random_threshold(lo, hi);
                    const bool l0 = double(v0) <= thr, l1 = double(v1) <= thr;
                    if (!l0) std::swap(u0, u1);
                    if (l0 != l1) {
                        const double sc = (u0 == orig0) ? sc0 : sc1;
                        if (sc > best_proxy) {
                            best_proxy = sc;
                            best_f = f;
                            best_thr = thr;
                            best_lid = u0;
                            best_rid = u1;
                        }
                    }
                    --f_i;
                    std::swap(features[f_i], features[f_j]);
                }
                std::memcpy(features, constants, sizeof(std::int32_t) * std::size_t(fr.known));
                std::memcpy(constants + fr.known, features + fr.known, sizeof(std::int32_t) * std::size_t(n_found));

                if (best_f >= 0) {
                    const MiniWY el = l_wy[best_lid], er = l_wy[best_rid];
                    const double wl = el.w, wr = wt - wl;
                    const double cl0 = std::fma(wl, el.y, 0.);
                    const double sq_left = std::fma(wl * el.y, el.y, 0.);
                    double il = 0., ir = 0.;
                    crit_.mse_children(&cl0, &t0, sq_left, sq, wl, wr, il, ir);
                    double gain = std::fma(-(wr / wt), ir, impurity);
                    gain = std::fma(-(wl / wt), il, gain);
                    gain *= wt / total_w_;
                    if (!(gain + eps < p_.min_decrease)) {
                        const int nid = int(out.nodes.size());
                        if (fr.parent >= 0)
                            (fr.left ? out.nodes[std::size_t(fr.parent)].left : out.nodes[std::size_t(fr.parent)].right) = nid;
                        out.depth = std::max(out.depth, fr.depth + 1);
                        Node node;
                        node.samples = 2;
                        node.impurity = impurity;
                        node.feature = best_f;
                        node.threshold = best_thr;
                        out.nodes.push_back(node);
                        out.missing_left.push_back(0u);
                        const std::size_t base = out.counts.size();
                        out.counts.resize(base + value_stride, 0.);
                        out.counts[base] = t0;
                        out.counts.back() = wt;
                        emit_leaf(nid, true, fr.depth + 1, 1, il, wl, singleton_sum(wl, el.y));
                        emit_leaf(nid, false, fr.depth + 1, 1, ir, er.w, singleton_sum(er.w, er.y));
                        continue;
                    }
                }
                emit_leaf(fr.parent, fr.left, fr.depth, 2, impurity, wt, t0);
                continue;
            }

            // General 3 <= m <= 128 exact feature loop on L1 tile + 1-byte sub_ord[].
            int f_i = d, n_visited = 0, n_found = 0, n_drawn = 0;
            int n_total = fr.known;
            int last_feature = -1;
            double best_proxy = -std::numeric_limits<double>::infinity();
            int best_f = -1, best_nl = 0;
            double best_thr = 0.;
            const bool wt_screen_ok = (wt < 1e100);
            double safe_best = 0.;

            while (f_i > n_total && (n_visited < p_.max_features || n_visited <= n_found + n_drawn)) {
                ++n_visited;
                int f_j = int(rand_int(n_drawn, f_i - n_found));
                if (f_j < fr.known) {
                    std::swap(features[n_drawn], features[f_j]);
                    ++n_drawn;
                    continue;
                }
                f_j += n_found;
                const int f = features[f_j];
                const std::size_t fs = std::size_t(f);
                last_feature = f;
                if (ds_.constant[fs]) {
                    std::swap(features[f_j], features[n_total]);
                    ++n_found;
                    ++n_total;
                    continue;
                }
                const float* __restrict tf = tile + fs * mp;
                float lo = tf[sub_ord[0]], hi = lo;
                vals[0] = lo;
                if (m <= 8) {
                    for (int i = 1; i < m; ++i) {
                        const float v = tf[sub_ord[i]];
                        vals[i] = v;
                        if (v < lo) lo = v;
                        if (v > hi) hi = v;
                    }
                } else {
                    for (int i = 1; i < m; ++i) {
                        const float v = tf[sub_ord[i]];
                        vals[i] = v;
                        if (v < lo) lo = v;
                        else if (v > hi) hi = v;
                    }
                }
                if (hi <= lo + tol) {
                    std::swap(features[f_j], features[n_total]);
                    ++n_found;
                    ++n_total;
                    continue;
                }
                const double thr = random_threshold(lo, hi);
                const float F = gathered_partition::float_floor(thr);
                int nl;
                if (m <= 8) {
                    int ps = 0, pe = m;
                    while (ps < pe) {
                        if (vals[ps] <= F) {
                            ++ps;
                        } else {
                            --pe;
                            std::swap(sub_ord[ps], sub_ord[pe]);
                            vals[ps] = vals[pe];
                        }
                    }
                    nl = ps;
                } else {
                    nl = partition_ord_u8(sub_ord, vals, m, F);
                }
                const int nr = m - nl;
                if (nl >= min_leaf && nr >= min_leaf) {
                    double sl0, wl;
                    if (nl <= nr) {
                        if (unit) {
                            sl0 = 0.;
                            for (int k = 0; k < nl; ++k) sl0 += l_wy[sub_ord[k]].y;
                            wl = double(nl);
                        } else {
                            sl0 = 0.; wl = 0.;
                            for (int k = 0; k < nl; ++k) {
                                const MiniWY e = l_wy[sub_ord[k]];
                                sl0 = std::fma(e.w, e.y, sl0);
                                wl += e.w;
                            }
                        }
                    } else {
                        sl0 = t0;
                        if (unit) {
                            for (int k = m - 1; k >= nl; --k) sl0 -= l_wy[sub_ord[k]].y;
                            wl = wt - double(nr);
                        } else {
                            wl = wt;
                            for (int k = m - 1; k >= nl; --k) {
                                const MiniWY e = l_wy[sub_ord[k]];
                                sl0 = std::fma(-e.w, e.y, sl0);
                                wl -= e.w;
                            }
                        }
                    }
                    const double wr = wt - wl;
                    if (wl >= mwl && wr >= mwl) {
                        const double sr0 = t0 - sl0;
                        const double a = sl0 * sl0, b = sr0 * sr0;
                        if (safe_best > 0.) {
                            const double lhs = std::fma(a, wr, b * wl);
                            const double rhs = safe_best * (wl * wr);
                            if (__builtin_expect(!(lhs <= rhs), 0)) {
                                const double sc = a / wl + b / wr;
                                if (sc > best_proxy) {
                                    best_proxy = sc;
                                    best_f = f;
                                    best_thr = thr;
                                    best_nl = nl;
                                    safe_best = (wt_screen_ok && best_proxy < 1e100) ? best_proxy * (1.0 - 1e-11) : 0.;
                                }
                            }
                        } else {
                            const double sc = a / wl + b / wr;
                            if (sc > best_proxy) {
                                best_proxy = sc;
                                best_f = f;
                                best_thr = thr;
                                best_nl = nl;
                                safe_best = (wt_screen_ok && best_proxy > 1e-100 && best_proxy < 1e100)
                                    ? best_proxy * (1.0 - 1e-11) : 0.;
                            }
                        }
                    }
                }
                --f_i;
                std::swap(features[f_i], features[f_j]);
            }
            std::memcpy(features, constants, sizeof(std::int32_t) * std::size_t(fr.known));
            std::memcpy(constants + fr.known, features + fr.known, sizeof(std::int32_t) * std::size_t(n_found));

            if (best_f < 0) {
                emit_leaf(fr.parent, fr.left, fr.depth, m, impurity, wt, t0);
                continue;
            }

            const int nl = best_nl, nr = m - nl;
            if (last_feature != best_f) {
                const float* __restrict tf = tile + std::size_t(best_f) * mp;
                for (int i = 0; i < m; ++i) vals[i] = tf[sub_ord[i]];
                const float F = gathered_partition::float_floor(best_thr);
                if (m <= 8) {
                    int ps = 0, pe = m;
                    while (ps < pe) {
                        if (vals[ps] <= F) {
                            ++ps;
                        } else {
                            --pe;
                            std::swap(sub_ord[ps], sub_ord[pe]);
                            vals[ps] = vals[pe];
                        }
                    }
                } else {
                    partition_ord_u8(sub_ord, vals, m, F);
                }
            }

            // Exact sklearn update_faithful + sum_squares on post-partition sub_ord.
            double cl0 = 0., wl = 0., sq_left = 0.;
            if (nl <= nr) {
                if (unit) {
                    for (int k = 0; k < nl; ++k) {
                        const double yk = l_wy[sub_ord[k]].y;
                        cl0 += yk;
                        sq_left = std::fma(yk, yk, sq_left);
                    }
                    wl = double(nl);
                } else {
                    for (int k = 0; k < nl; ++k) {
                        const MiniWY e = l_wy[sub_ord[k]];
                        cl0 = std::fma(e.w, e.y, cl0);
                        sq_left = std::fma(e.w * e.y, e.y, sq_left);
                        wl += e.w;
                    }
                }
            } else {
                cl0 = t0;
                wl = wt;
                if (unit) {
                    for (int k = m - 1; k >= nl; --k) cl0 -= l_wy[sub_ord[k]].y;
                    wl -= double(nr);
                    for (int k = 0; k < nl; ++k) {
                        const double yk = l_wy[sub_ord[k]].y;
                        sq_left = std::fma(yk, yk, sq_left);
                    }
                } else {
                    for (int k = m - 1; k >= nl; --k) {
                        const MiniWY e = l_wy[sub_ord[k]];
                        cl0 = std::fma(-e.w, e.y, cl0);
                        wl -= e.w;
                    }
                    for (int k = 0; k < nl; ++k) {
                        const MiniWY e = l_wy[sub_ord[k]];
                        sq_left = std::fma(e.w * e.y, e.y, sq_left);
                    }
                }
            }
            const double wr = wt - wl;
            double il = 0., ir = 0.;
            crit_.mse_children(&cl0, &t0, sq_left, sq, wl, wr, il, ir);
            double gain = std::fma(-(wr / wt), ir, impurity);
            gain = std::fma(-(wl / wt), il, gain);
            gain *= wt / total_w_;
            if (gain + eps < p_.min_decrease) {
                emit_leaf(fr.parent, fr.left, fr.depth, m, impurity, wt, t0);
                continue;
            }

            const int nid = int(out.nodes.size());
            if (fr.parent >= 0)
                (fr.left ? out.nodes[std::size_t(fr.parent)].left : out.nodes[std::size_t(fr.parent)].right) = nid;
            out.depth = std::max(out.depth, fr.depth);
            Node node;
            node.samples = m;
            node.impurity = impurity;
            node.feature = best_f;
            node.threshold = best_thr;
            out.nodes.push_back(node);
            out.missing_left.push_back((nl > nr) ? 1u : 0u);
            const std::size_t base = out.counts.size();
            out.counts.resize(base + value_stride, 0.);
            out.counts[base] = t0;
            out.counts.back() = wt;

            const int cdepth = fr.depth + 1;
            const bool l_carried = unit && (nl <= nr);
            mstack[sp++] = {fr.begin + nl, nr, cdepth, nid, n_total, false, false, ir, 0., 0., 0.};
            if (nl == 1) {
                const MiniWY el0 = l_wy[sub_ord[0]];
                emit_leaf(nid, true, cdepth, 1, il, el0.w, singleton_sum(el0.w, el0.y));
            } else {
                mstack[sp++] = {fr.begin, nl, cdepth, nid, n_total, true, l_carried, il, wl, sq_left, cl0};
            }
        }
    }

    // L1-resident 100% bit-exact presorted DFS for exact-parity RF/DT subtrees (m <= 256).
    // Precondition: outputs == 1, !any_nan, !legacy_splitter, every active feature in
    // features[root_fr.known..d-1] is listed and has zero ties on this node.
    // Key algorithmic speedups (all 100% bit-exact with sklearn):
    // 1. Stores feature values ONCE in L1 l_x[slot][lid] (never partitioned!) and stores sorted
    //    orders as 1-byte uint8_t indices in ping-pong banks (8x smaller than VItem, zero memcpy!).
    // 2. Detects close_gap[slot] (adjacent gap <= tol) ONCE at entry: for the ~99.5% of features
    //    with !close_gap[slot], every adjacent pair in every descendant is strictly > tol apart,
    //    so scan never loads float values, never checks tol, and never branches on pos == p-1!
    // 3. Uses formally exact centered MSE interval screening (d0^2 <= safe_gain * wl * wr)
    //    eliminating >99% of fdivs on features 1..d-1 while computing exact a/wl + b/wr on hits.
    void build_mini_exact_presort_subtree(const Workspace::Frame& root_fr, const Sample* __restrict root_src,
                                          int root_m, double root_wt, double root_imp, std::size_t value_stride,
                                          GenTree& out) {
        constexpr int kM = 256;
        const int d = ds_.d;
        const float tol = ds_.tolerance();
        const int min_leaf = p_.min_leaf;
        const int min_split = p_.min_split;
        const double mwl = p_.min_weight_leaf;
        const bool unit = unit_w_;
        const bool fast_bounds = (min_leaf == 1 && mwl == 0.);
        const bool w_ge_1 = unit || packed_reg_;

        struct MiniWY { double w, y; };
        alignas(16) MiniWY l_wy[kM];
        std::int32_t* __restrict pos_of = ws_.pos_of_row.data();
        const double* __restrict y = ds_.target;
        if (packed_reg_) {
            for (int i = 0; i < root_m; ++i) {
                pos_of[root_src[i].row] = i;
                l_wy[i] = {double(root_src[i].y), root_src[i].w};
            }
        } else {
            for (int i = 0; i < root_m; ++i) {
                const std::int32_t r = root_src[i].row;
                pos_of[r] = i;
                l_wy[i] = {root_src[i].w, y[r]};
            }
        }

        const int n_act = d - root_fr.known;
        if (int(ws_.mini_feat_slot.size()) < d) ws_.mini_feat_slot.resize(std::size_t(d), -1);
        const std::size_t stride = std::size_t(root_m);
        const std::size_t bank_sz = std::size_t(n_act) * stride;
        if (ws_.mini_v.size() < bank_sz) ws_.mini_v.resize(bank_sz);
        if (ws_.mini_id.size() < 2u * bank_sz + 1u) ws_.mini_id.resize(2u * bank_sz + 1u);
        float* __restrict l_x = ws_.mini_v.data();
        std::uint8_t* __restrict mid_bank[2] = {ws_.mini_id.data(), ws_.mini_id.data() + bank_sz};
        std::int32_t* __restrict features = ws_.features.data();
        std::int32_t* __restrict constants = ws_.constant_features.data();

        std::uint8_t close_gap_stack[256];
        std::vector<std::uint8_t> close_gap_vec;
        std::uint8_t* __restrict close_gap = (n_act <= 256)
            ? close_gap_stack : (close_gap_vec.resize(std::size_t(n_act)), close_gap_vec.data());

        const int root_bank = root_fr.depth & 1;
        for (int s = 0; s < n_act; ++s) {
            const int f = features[root_fr.known + s];
            ws_.mini_feat_slot[std::size_t(f)] = s;
            const VItem* __restrict src_seg =
                ws_.lists.data() + std::size_t(f) * std::size_t(list_n_) + root_fr.begin;
            float* __restrict xf = l_x + std::size_t(s) * stride;
            std::uint8_t* __restrict di = mid_bank[root_bank] + std::size_t(s) * stride;
            std::uint8_t cg = 0u;
            {
                const std::uint8_t lid = std::uint8_t(pos_of[src_seg[0].pos]);
                di[0] = lid;
                xf[lid] = src_seg[0].v;
            }
            for (int i = 1; i < root_m; ++i) {
                const float vi = src_seg[i].v;
                const std::uint8_t lid = std::uint8_t(pos_of[src_seg[i].pos]);
                di[i] = lid;
                xf[lid] = vi;
                cg |= std::uint8_t(vi <= src_seg[i - 1].v + tol);
            }
            close_gap[s] = cg;
        }

        std::uint8_t ord[kM];
        for (int i = 0; i < root_m; ++i) ord[i] = std::uint8_t(i);
        std::uint8_t gl[kM];

        struct MiniExactFrame {
            int begin, size, depth, parent, known;
            bool left, carried;
            double impurity, wt, sq, t0;
        };
        MiniExactFrame mstack[kM + 2];
        int sp = 0;
        mstack[sp++] = {0, root_m, root_fr.depth, root_fr.parent, root_fr.known,
                        root_fr.left, true, root_imp, root_wt, sq_total_, ws_.t[0]};

        auto emit_leaf = [&](int parent, bool is_left, int depth, int samples, double imp,
                             double wt_v, double t0_v) {
            const int nid = int(out.nodes.size());
            if (parent >= 0)
                (is_left ? out.nodes[std::size_t(parent)].left : out.nodes[std::size_t(parent)].right) = nid;
            out.depth = std::max(out.depth, depth);
            Node node;
            node.samples = samples;
            node.impurity = imp;
            out.nodes.push_back(node);
            out.missing_left.push_back(0u);
            if (value_stride == 2u) {
                out.counts.push_back(t0_v);
                out.counts.push_back(wt_v);
            } else {
                const std::size_t base = out.counts.size();
                out.counts.resize(base + value_stride, 0.);
                out.counts[base] = t0_v;
                out.counts.back() = wt_v;
            }
        };

        while (sp > 0) {
            const MiniExactFrame fr = mstack[--sp];
            const int m = fr.size;
            std::uint8_t* __restrict sub_ord = ord + fr.begin;

            if (m == 1) {
                const MiniWY e0 = l_wy[sub_ord[0]];
                emit_leaf(fr.parent, fr.left, fr.depth, 1, fr.impurity, e0.w, singleton_sum(e0.w, e0.y));
                continue;
            }

            double t0, sq, wt;
            if (fr.carried) {
                t0 = fr.t0; sq = fr.sq; wt = fr.wt;
            } else if (unit) {
                t0 = 0.; sq = 0.;
                for (int i = 0; i < m; ++i) {
                    const double yi = l_wy[sub_ord[i]].y;
                    t0 += yi;
                    sq = std::fma(yi, yi, sq);
                }
                wt = double(m);
            } else {
                t0 = 0.; sq = 0.; wt = 0.;
                for (int i = 0; i < m; ++i) {
                    const MiniWY e = l_wy[sub_ord[i]];
                    const double wy = e.w * e.y;
                    t0 += wy;
                    sq = std::fma(wy, e.y, sq);
                    wt += e.w;
                }
            }

            const double impurity = fr.impurity;
            if (fr.depth >= p_.max_depth || m < min_split || m / 2 < min_leaf ||
                wt < 2. * mwl || impurity <= eps) {
                emit_leaf(fr.parent, fr.left, fr.depth, m, impurity, wt, t0);
                continue;
            }

            const std::uint8_t* __restrict cur_mid = mid_bank[fr.depth & 1];

            // Ultra-fast 100% bit-exact m == 2 path: precomputes the 2 possible scores once
            // and skips float loads completely when !close_gap[slot] (only reads 2 floats for winner!).
            if (m == 2) {
                const std::uint8_t u0 = sub_ord[0], u1 = sub_ord[1];
                const MiniWY e0 = l_wy[u0], e1 = l_wy[u1];
                const double wr0 = wt - e0.w, wr1 = wt - e1.w;
                double sc0 = -std::numeric_limits<double>::infinity();
                double sc1 = -std::numeric_limits<double>::infinity();
                if (e0.w >= mwl && wr0 >= mwl) {
                    const double sl = std::fma(e0.w, e0.y, 0.);
                    const double sr = t0 - sl;
                    sc0 = (sl * sl) / e0.w + (sr * sr) / wr0;
                }
                if (e1.w >= mwl && wr1 >= mwl) {
                    const double sl = std::fma(e1.w, e1.y, 0.);
                    const double sr = t0 - sl;
                    sc1 = (sl * sl) / e1.w + (sr * sr) / wr1;
                }
                int f_i = d, n_visited = 0, n_found = 0, n_drawn = 0;
                int n_total = fr.known;
                double best_proxy = -std::numeric_limits<double>::infinity();
                int best_f = -1, best_slot = -1;
                std::uint8_t best_lid = u0, best_rid = u1;
                while (f_i > n_total && (n_visited < p_.max_features || n_visited <= n_found + n_drawn)) {
                    ++n_visited;
                    int f_j = int(rand_int(n_drawn, f_i - n_found));
                    if (f_j < fr.known) {
                        std::swap(features[n_drawn], features[f_j]);
                        ++n_drawn;
                        continue;
                    }
                    f_j += n_found;
                    const int f = features[f_j];
                    const int slot = ws_.mini_feat_slot[std::size_t(f)];
                    const std::uint8_t* __restrict fi = cur_mid + std::size_t(slot) * stride + fr.begin;
                    const std::uint8_t lid = fi[0], rid = fi[1];
                    if (__builtin_expect(close_gap[slot] != 0u, 0)) {
                        const float* __restrict xf = l_x + std::size_t(slot) * stride;
                        if (xf[rid] <= xf[lid] + tol) {
                            std::swap(features[f_j], features[n_total]);
                            ++n_found; ++n_total;
                            continue;
                        }
                    }
                    const double sc = (lid == u0) ? sc0 : sc1;
                    if (sc > best_proxy) {
                        best_proxy = sc;
                        best_f = f;
                        best_slot = slot;
                        best_lid = lid;
                        best_rid = rid;
                    }
                    --f_i;
                    std::swap(features[f_i], features[f_j]);
                }
                std::memcpy(features, constants, sizeof(std::int32_t) * std::size_t(fr.known));
                std::memcpy(constants + fr.known, features + fr.known, sizeof(std::int32_t) * std::size_t(n_found));

                if (best_f >= 0) {
                    const MiniWY el = l_wy[best_lid], er = l_wy[best_rid];
                    const double wl = el.w, wr = wt - wl;
                    const double cl0 = std::fma(wl, el.y, 0.);
                    const double sq_left = std::fma(wl * el.y, el.y, 0.);
                    double il = 0., ir = 0.;
                    crit_.mse_children(&cl0, &t0, sq_left, sq, wl, wr, il, ir);
                    double gain = std::fma(-(wr / wt), ir, impurity);
                    gain = std::fma(-(wl / wt), il, gain);
                    gain *= wt / total_w_;
                    if (!(gain + eps < p_.min_decrease)) {
                        const float* __restrict xf = l_x + std::size_t(best_slot) * stride;
                        const double best_thr = double(xf[best_lid]) / 2. + double(xf[best_rid]) / 2.;
                        const int nid = int(out.nodes.size());
                        if (fr.parent >= 0)
                            (fr.left ? out.nodes[std::size_t(fr.parent)].left : out.nodes[std::size_t(fr.parent)].right) = nid;
                        out.depth = std::max(out.depth, fr.depth + 1);
                        Node node;
                        node.samples = 2;
                        node.impurity = impurity;
                        node.feature = best_f;
                        node.threshold = best_thr;
                        out.nodes.push_back(node);
                        out.missing_left.push_back(0u);
                        const std::size_t base = out.counts.size();
                        out.counts.resize(base + value_stride, 0.);
                        out.counts[base] = t0;
                        out.counts.back() = wt;
                        emit_leaf(nid, true, fr.depth + 1, 1, il, wl, singleton_sum(wl, el.y));
                        emit_leaf(nid, false, fr.depth + 1, 1, ir, er.w, singleton_sum(er.w, er.y));
                        continue;
                    }
                }
                emit_leaf(fr.parent, fr.left, fr.depth, 2, impurity, wt, t0);
                continue;
            }

            // Ultra-fast 100% bit-exact m == 3 path: precomputes the 3 left-singleton and
            // 6 ordered-pair scores ONCE (zero fdivs in the feature loop!) and skips float loads
            // when !close_gap[slot].
            if (m == 3 && fast_bounds) {
                const std::uint8_t u0 = sub_ord[0], u1 = sub_ord[1], u2 = sub_ord[2];
                const MiniWY e[3] = {l_wy[u0], l_wy[u1], l_wy[u2]};
                auto idx3 = [u0, u1](std::uint8_t id) noexcept -> int {
                    return (id == u0) ? 0 : ((id == u1) ? 1 : 2);
                };
                double sc1[3], sc2[3][3];
                for (int a = 0; a < 3; ++a) {
                    const double wl = e[a].w, wr = wt - wl;
                    const double sl = std::fma(wl, e[a].y, 0.);
                    const double sr = t0 - sl;
                    sc1[a] = (sl * sl) / wl + (sr * sr) / wr;
                }
                if (unit) {
                    for (int c = 0; c < 3; ++c) {
                        const int a = (c == 0) ? 1 : 0;
                        const int b = 3 - a - c;
                        const double sl = e[a].y + e[b].y;
                        const double wr = wt - 2.;
                        const double sr = t0 - sl;
                        const double sc = (sl * sl) / 2. + (sr * sr) / wr;
                        sc2[a][b] = sc;
                        sc2[b][a] = sc;
                    }
                } else {
                    for (int a = 0; a < 3; ++a) {
                        const double sl_a = std::fma(e[a].w, e[a].y, 0.);
                        for (int b = 0; b < 3; ++b) {
                            if (b == a) continue;
                            const double wl = e[a].w + e[b].w, wr = wt - wl;
                            const double sl = std::fma(e[b].w, e[b].y, sl_a);
                            const double sr = t0 - sl;
                            sc2[a][b] = (sl * sl) / wl + (sr * sr) / wr;
                        }
                    }
                }
                int f_i = d, n_visited = 0, n_found = 0, n_drawn = 0;
                int n_total = fr.known;
                int last_listed = -1;
                double best_proxy = -std::numeric_limits<double>::infinity();
                int best_f = -1, best_slot = -1, best_p = -1;
                while (f_i > n_total && (n_visited < p_.max_features || n_visited <= n_found + n_drawn)) {
                    ++n_visited;
                    int f_j = int(rand_int(n_drawn, f_i - n_found));
                    if (f_j < fr.known) {
                        std::swap(features[n_drawn], features[f_j]);
                        ++n_drawn;
                        continue;
                    }
                    f_j += n_found;
                    const int f = features[f_j];
                    last_listed = f;
                    const int slot = ws_.mini_feat_slot[std::size_t(f)];
                    const std::uint8_t* __restrict fi = cur_mid + std::size_t(slot) * stride + fr.begin;
                    const int a = idx3(fi[0]), b = idx3(fi[1]);
                    if (__builtin_expect(close_gap[slot] == 0u, 1)) {
                        const double s1 = sc1[a];
                        if (s1 > best_proxy) { best_proxy = s1; best_f = f; best_slot = slot; best_p = 1; }
                        const double s2 = sc2[a][b];
                        if (s2 > best_proxy) { best_proxy = s2; best_f = f; best_slot = slot; best_p = 2; }
                    } else {
                        const float* __restrict xf = l_x + std::size_t(slot) * stride;
                        const float v0 = xf[fi[0]], v1 = xf[fi[1]], v2 = xf[fi[2]];
                        if (v2 <= v0 + tol) {
                            std::swap(features[f_j], features[n_total]);
                            ++n_found; ++n_total;
                            continue;
                        }
                        if (v1 > v0 + tol) {
                            const double s1 = sc1[a];
                            if (s1 > best_proxy) { best_proxy = s1; best_f = f; best_slot = slot; best_p = 1; }
                            if (v2 > v1 + tol) {
                                const double s2 = sc2[a][b];
                                if (s2 > best_proxy) { best_proxy = s2; best_f = f; best_slot = slot; best_p = 2; }
                            }
                        } else if (v2 > v1 + tol) {
                            // p == 1 was skipped (pos == 0), so p == 2 takes sklearn's reverse walk!
                            const int c = 3 - a - b;
                            const double sl = std::fma(-e[c].w, e[c].y, t0);
                            const double wl = wt - e[c].w;
                            const double wr = wt - wl;
                            const double sr = t0 - sl;
                            const double s2 = (sl * sl) / wl + (sr * sr) / wr;
                            if (s2 > best_proxy) { best_proxy = s2; best_f = f; best_slot = slot; best_p = 2; }
                        }
                    }
                    --f_i;
                    std::swap(features[f_i], features[f_j]);
                }
                std::memcpy(features, constants, sizeof(std::int32_t) * std::size_t(fr.known));
                std::memcpy(constants + fr.known, features + fr.known, sizeof(std::int32_t) * std::size_t(n_found));

                if (best_f < 0) {
                    emit_leaf(fr.parent, fr.left, fr.depth, 3, impurity, wt, t0);
                    continue;
                }

                const int nl = best_p, nr = 3 - nl;
                const std::uint8_t* __restrict b_fi = cur_mid + std::size_t(best_slot) * stride + fr.begin;
                const float* __restrict b_xf = l_x + std::size_t(best_slot) * stride;
                const double best_thr = double(b_xf[b_fi[nl - 1]]) / 2. + double(b_xf[b_fi[nl]]) / 2.;
                const std::uint8_t solo = (nl == 1) ? b_fi[0] : b_fi[2];

                const std::uint8_t* __restrict l_fi =
                    cur_mid + std::size_t(ws_.mini_feat_slot[std::size_t(last_listed)]) * stride + fr.begin;
                sub_ord[0] = l_fi[0]; sub_ord[1] = l_fi[1]; sub_ord[2] = l_fi[2];
                if (last_listed == best_f) {
                    if (nr == 2) std::swap(sub_ord[1], sub_ord[2]);
                } else {
                    for (int k = 0; k < nl; ++k) gl[b_fi[k]] = 1u;
                    for (int k = nl; k < 3; ++k) gl[b_fi[k]] = 0u;
                    int ps = 0, pe = 3;
                    while (ps < pe) {
                        if (gl[sub_ord[ps]]) ++ps;
                        else { --pe; std::swap(sub_ord[ps], sub_ord[pe]); }
                    }
                }

                double cl0, wl, sq_left;
                if (nl == 1) {
                    const MiniWY el = l_wy[sub_ord[0]];
                    cl0 = std::fma(el.w, el.y, 0.);
                    sq_left = std::fma(el.w * el.y, el.y, 0.);
                    wl = el.w;
                } else {
                    const MiniWY er = l_wy[sub_ord[2]];
                    cl0 = std::fma(-er.w, er.y, t0);
                    wl = wt - er.w;
                    const MiniWY e0_l = l_wy[sub_ord[0]], e1_l = l_wy[sub_ord[1]];
                    sq_left = std::fma(e1_l.w * e1_l.y, e1_l.y, std::fma(e0_l.w * e0_l.y, e0_l.y, 0.));
                }
                const double wr = wt - wl;
                double il = 0., ir = 0.;
                crit_.mse_children(&cl0, &t0, sq_left, sq, wl, wr, il, ir);
                double gain = std::fma(-(wr / wt), ir, impurity);
                gain = std::fma(-(wl / wt), il, gain);
                gain *= wt / total_w_;
                if (gain + eps < p_.min_decrease) {
                    emit_leaf(fr.parent, fr.left, fr.depth, 3, impurity, wt, t0);
                    continue;
                }

                const int nid = int(out.nodes.size());
                if (fr.parent >= 0)
                    (fr.left ? out.nodes[std::size_t(fr.parent)].left : out.nodes[std::size_t(fr.parent)].right) = nid;
                out.depth = std::max(out.depth, fr.depth);
                Node node;
                node.samples = 3;
                node.impurity = impurity;
                node.feature = best_f;
                node.threshold = best_thr;
                out.nodes.push_back(node);
                out.missing_left.push_back((nl > nr) ? 1u : 0u);
                if (value_stride == 2u) {
                    out.counts.push_back(t0);
                    out.counts.push_back(wt);
                } else {
                    const std::size_t base = out.counts.size();
                    out.counts.resize(base + value_stride, 0.);
                    out.counts[base] = t0;
                    out.counts.back() = wt;
                }

                const int cdepth = fr.depth + 1;
                const bool l_can = (nl == 2) && cdepth < p_.max_depth && 2 >= min_split && !(il <= eps);
                const bool r_can = (nr == 2) && cdepth < p_.max_depth && 2 >= min_split && !(ir <= eps);
                if (l_can || r_can) {
                    std::uint8_t* __restrict nxt_mid = mid_bank[cdepth & 1];
                    const int dst_off = l_can ? 0 : 1;
                    for (int j = n_total; j < d; ++j) {
                        const int f = features[j];
                        const std::size_t off = std::size_t(ws_.mini_feat_slot[std::size_t(f)]) * stride + fr.begin;
                        const std::uint8_t* __restrict src_fi = cur_mid + off;
                        std::uint8_t* __restrict dst_fi = nxt_mid + off + dst_off;
                        const std::uint8_t x0 = src_fi[0], x1 = src_fi[1], x2 = src_fi[2];
                        if (x0 == solo) { dst_fi[0] = x1; dst_fi[1] = x2; }
                        else if (x1 == solo) { dst_fi[0] = x0; dst_fi[1] = x2; }
                        else { dst_fi[0] = x0; dst_fi[1] = x1; }
                    }
                }
                mstack[sp++] = {fr.begin + nl, nr, cdepth, nid, n_total, false, false, ir, 0., 0., 0.};
                if (nl == 1) {
                    const MiniWY el0 = l_wy[sub_ord[0]];
                    emit_leaf(nid, true, cdepth, 1, il, el0.w, singleton_sum(el0.w, el0.y));
                } else {
                    mstack[sp++] = {fr.begin, nl, cdepth, nid, n_total, true, false, il, wl, sq_left, cl0};
                }
                continue;
            }

            // General m >= 3 exact feature loop:
            // Step 1: exact sklearn PRNG feature draw loop once -> step_f[0..K-1], step_slot[0..K-1].
            int f_i = d, n_visited = 0, n_found = 0, n_drawn = 0;
            int n_total = fr.known;
            int last_listed = -1;
            int K = 0;
            int step_f_stack[256], step_slot_stack[256];
            std::uint8_t step_ng_stack[256];
            std::vector<int> step_f_vec, step_slot_vec;
            std::vector<std::uint8_t> step_ng_vec;
            const int max_k = std::min(p_.max_features, d - fr.known);
            int* __restrict step_f = (max_k <= 256) ? step_f_stack : (step_f_vec.resize(std::size_t(max_k)), step_f_vec.data());
            int* __restrict step_slot = (max_k <= 256) ? step_slot_stack : (step_slot_vec.resize(std::size_t(max_k)), step_slot_vec.data());
            std::uint8_t* __restrict step_ng = (max_k <= 256) ? step_ng_stack : (step_ng_vec.resize(std::size_t(max_k)), step_ng_vec.data());

            while (f_i > n_total && (n_visited < p_.max_features || n_visited <= n_found + n_drawn)) {
                ++n_visited;
                int f_j = int(rand_int(n_drawn, f_i - n_found));
                if (f_j < fr.known) {
                    std::swap(features[n_drawn], features[f_j]);
                    ++n_drawn;
                    continue;
                }
                f_j += n_found;
                const int f = features[f_j];
                last_listed = f;
                const int slot = ws_.mini_feat_slot[std::size_t(f)];
                const std::uint8_t* __restrict fi = cur_mid + std::size_t(slot) * stride + fr.begin;
                const std::uint8_t no_gap = (close_gap[slot] == 0u) ? 1u : 0u;
                if (!no_gap) {
                    const float* __restrict xf = l_x + std::size_t(slot) * stride;
                    if (xf[fi[m - 1]] <= xf[fi[0]] + tol) {
                        std::swap(features[f_j], features[n_total]);
                        ++n_found; ++n_total;
                        continue;
                    }
                }
                step_f[K] = f;
                step_slot[K] = slot;
                step_ng[K] = no_gap;
                ++K;
                --f_i;
                std::swap(features[f_i], features[f_j]);
            }
            std::memcpy(features, constants, sizeof(std::int32_t) * std::size_t(fr.known));
            std::memcpy(constants + fr.known, features + fr.known, sizeof(std::int32_t) * std::size_t(n_found));

            if (K == 0) {
                emit_leaf(fr.parent, fr.left, fr.depth, m, impurity, wt, t0);
                continue;
            }

            // Step 2: 100% bit-exact feature evaluation using 4-wide / 2-wide NEON float64x2_t
            // simultaneous feature scanning (saturates all 4 Apple Silicon FP/NEON FMA pipes!)
            // with exact per-lane safe_gain interval screening and strict sklearn tie-breaking.
            double best_proxy = -std::numeric_limits<double>::infinity();
            int best_f = -1, best_slot = -1, best_p = -1;
            const double mu0 = t0 / wt;
            const double base_p = (t0 * t0) / wt;
            const bool wt_screen_ok = w_ge_1 && (wt < 1e100) && std::isfinite(base_p);
            auto calc_safe_gain = [&](double bp) noexcept -> double {
                if (!wt_screen_ok || !(bp < 1e100)) return -1.;
                const double g = (bp - base_p) - 1e-10 * (std::abs(bp) + std::abs(base_p) + 1.0);
                return (g > 1e-100) ? (g / wt) : -1.;
            };
            double safe_gain = -1.;

            int t = 0;
            while (t < K) {
#if defined(__aarch64__)
                if (fast_bounds && wt_screen_ok && t + 3 < K &&
                    (step_ng[t] & step_ng[t + 1] & step_ng[t + 2] & step_ng[t + 3]) != 0u) {
                    const std::uint8_t* __restrict f0 = cur_mid + std::size_t(step_slot[t]) * stride + fr.begin;
                    const std::uint8_t* __restrict f1 = cur_mid + std::size_t(step_slot[t + 1]) * stride + fr.begin;
                    const std::uint8_t* __restrict f2 = cur_mid + std::size_t(step_slot[t + 2]) * stride + fr.begin;
                    const std::uint8_t* __restrict f3 = cur_mid + std::size_t(step_slot[t + 3]) * stride + fr.begin;
                    double bp[4] = {best_proxy, best_proxy, best_proxy, best_proxy};
                    int loc[4] = {-1, -1, -1, -1};
                    alignas(16) double sg_arr[4] = {safe_gain, safe_gain, safe_gain, safe_gain};
                    float64x2_t vsg01 = vdupq_n_f64(safe_gain);
                    float64x2_t vsg23 = vdupq_n_f64(safe_gain);
                    float64x2_t vsl01 = vdupq_n_f64(0.), vsl23 = vdupq_n_f64(0.);
                    if (unit) {
                        double wl = 0.;
                        for (int p = 1; p < m; ++p) {
                            const float64x2_t vy01 = {l_wy[f0[p - 1]].y, l_wy[f1[p - 1]].y};
                            const float64x2_t vy23 = {l_wy[f2[p - 1]].y, l_wy[f3[p - 1]].y};
                            vsl01 = vaddq_f64(vsl01, vy01);
                            vsl23 = vaddq_f64(vsl23, vy23);
                            wl += 1.;
                            const double wr = wt - wl;
                            const float64x2_t vwm = vdupq_n_f64(wl * mu0);
                            const float64x2_t vww = vdupq_n_f64(wl * wr);
                            const float64x2_t vd01 = vfmsq_f64(vsl01, vdupq_n_f64(wl), vdupq_n_f64(mu0));
                            const float64x2_t vd23 = vfmsq_f64(vsl23, vdupq_n_f64(wl), vdupq_n_f64(mu0));
                            (void)vwm;
                            const uint64x2_t ok01 = vcleq_f64(vmulq_f64(vd01, vd01), vmulq_f64(vsg01, vww));
                            const uint64x2_t ok23 = vcleq_f64(vmulq_f64(vd23, vd23), vmulq_f64(vsg23, vww));
                            const uint64x2_t ok_all = vandq_u64(ok01, ok23);
                            if (__builtin_expect(vminvq_u32(vreinterpretq_u32_u64(ok_all)) == 0u, 0)) {
                                alignas(16) double sl_v[4];
                                vst1q_f64(sl_v, vsl01);
                                vst1q_f64(sl_v + 2, vsl23);
                                const std::uint64_t m_arr[4] = {
                                    vgetq_lane_u64(ok01, 0), vgetq_lane_u64(ok01, 1),
                                    vgetq_lane_u64(ok23, 0), vgetq_lane_u64(ok23, 1)
                                };
                                bool upd = false;
                                for (int ln = 0; ln < 4; ++ln) {
                                    if (m_arr[ln] == 0u) {
                                        const double s = sl_v[ln], sr = t0 - s;
                                        const double sc = (s * s) / wl + (sr * sr) / wr;
                                        if (sc > bp[ln]) { bp[ln] = sc; loc[ln] = p; upd = true; }
                                    }
                                }
                                if (upd) {
                                    double rm = bp[0];
                                    sg_arr[0] = calc_safe_gain(rm);
                                    for (int ln = 1; ln < 4; ++ln) {
                                        if (bp[ln] > rm) rm = bp[ln];
                                        sg_arr[ln] = calc_safe_gain(rm);
                                    }
                                    vsg01 = vld1q_f64(sg_arr);
                                    vsg23 = vld1q_f64(sg_arr + 2);
                                }
                            }
                        }
                    } else {
                        float64x2_t vwl01 = vdupq_n_f64(0.), vwl23 = vdupq_n_f64(0.);
                        const float64x2_t vwt = vdupq_n_f64(wt);
                        const float64x2_t vmu = vdupq_n_f64(mu0);
                        for (int p = 1; p < m; ++p) {
                            const float64x2_t q0 = vld1q_f64(&l_wy[f0[p - 1]].w);
                            const float64x2_t q1 = vld1q_f64(&l_wy[f1[p - 1]].w);
                            const float64x2_t q2 = vld1q_f64(&l_wy[f2[p - 1]].w);
                            const float64x2_t q3 = vld1q_f64(&l_wy[f3[p - 1]].w);
                            const float64x2_t vw01 = vuzp1q_f64(q0, q1);
                            const float64x2_t vy01 = vuzp2q_f64(q0, q1);
                            const float64x2_t vw23 = vuzp1q_f64(q2, q3);
                            const float64x2_t vy23 = vuzp2q_f64(q2, q3);
                            vsl01 = vfmaq_f64(vsl01, vw01, vy01);
                            vsl23 = vfmaq_f64(vsl23, vw23, vy23);
                            vwl01 = vaddq_f64(vwl01, vw01);
                            vwl23 = vaddq_f64(vwl23, vw23);
                            const float64x2_t vwr01 = vsubq_f64(vwt, vwl01);
                            const float64x2_t vwr23 = vsubq_f64(vwt, vwl23);
                            const float64x2_t vd01 = vfmsq_f64(vsl01, vwl01, vmu);
                            const float64x2_t vd23 = vfmsq_f64(vsl23, vwl23, vmu);
                            const uint64x2_t ok01 = vcleq_f64(vmulq_f64(vd01, vd01), vmulq_f64(vsg01, vmulq_f64(vwl01, vwr01)));
                            const uint64x2_t ok23 = vcleq_f64(vmulq_f64(vd23, vd23), vmulq_f64(vsg23, vmulq_f64(vwl23, vwr23)));
                            const uint64x2_t ok_all = vandq_u64(ok01, ok23);
                            if (__builtin_expect(vminvq_u32(vreinterpretq_u32_u64(ok_all)) == 0u, 0)) {
                                alignas(16) double sl_v[4], wl_v[4];
                                vst1q_f64(sl_v, vsl01);
                                vst1q_f64(sl_v + 2, vsl23);
                                vst1q_f64(wl_v, vwl01);
                                vst1q_f64(wl_v + 2, vwl23);
                                const std::uint64_t m_arr[4] = {
                                    vgetq_lane_u64(ok01, 0), vgetq_lane_u64(ok01, 1),
                                    vgetq_lane_u64(ok23, 0), vgetq_lane_u64(ok23, 1)
                                };
                                bool upd = false;
                                for (int ln = 0; ln < 4; ++ln) {
                                    if (m_arr[ln] == 0u) {
                                        const double s = sl_v[ln], w = wl_v[ln], wr = wt - w;
                                        const double sr = t0 - s;
                                        const double sc = (s * s) / w + (sr * sr) / wr;
                                        if (sc > bp[ln]) { bp[ln] = sc; loc[ln] = p; upd = true; }
                                    }
                                }
                                if (upd) {
                                    double rm = bp[0];
                                    sg_arr[0] = calc_safe_gain(rm);
                                    for (int ln = 1; ln < 4; ++ln) {
                                        if (bp[ln] > rm) rm = bp[ln];
                                        sg_arr[ln] = calc_safe_gain(rm);
                                    }
                                    vsg01 = vld1q_f64(sg_arr);
                                    vsg23 = vld1q_f64(sg_arr + 2);
                                }
                            }
                        }
                    }
                    for (int ln = 0; ln < 4; ++ln) {
                        if (loc[ln] >= 0 && bp[ln] > best_proxy) {
                            best_proxy = bp[ln];
                            best_f = step_f[t + ln];
                            best_slot = step_slot[t + ln];
                            best_p = loc[ln];
                        }
                    }
                    safe_gain = calc_safe_gain(best_proxy);
                    t += 4;
                    continue;
                }
                if (fast_bounds && wt_screen_ok && t + 1 < K && (step_ng[t] & step_ng[t + 1]) != 0u) {
                    const std::uint8_t* __restrict f0 = cur_mid + std::size_t(step_slot[t]) * stride + fr.begin;
                    const std::uint8_t* __restrict f1 = cur_mid + std::size_t(step_slot[t + 1]) * stride + fr.begin;
                    double bp0 = best_proxy, bp1 = best_proxy;
                    int loc0 = -1, loc1 = -1;
                    alignas(16) double sg_arr[2] = {safe_gain, safe_gain};
                    float64x2_t vsg = vdupq_n_f64(safe_gain);
                    float64x2_t vsl = vdupq_n_f64(0.);
                    if (unit) {
                        double wl = 0.;
                        const float64x2_t vmu = vdupq_n_f64(mu0);
                        for (int p = 1; p < m; ++p) {
                            const float64x2_t vy = {l_wy[f0[p - 1]].y, l_wy[f1[p - 1]].y};
                            vsl = vaddq_f64(vsl, vy);
                            wl += 1.;
                            const double wr = wt - wl;
                            const float64x2_t vd = vfmsq_f64(vsl, vdupq_n_f64(wl), vmu);
                            const uint64x2_t ok = vcleq_f64(vmulq_f64(vd, vd), vmulq_f64(vsg, vdupq_n_f64(wl * wr)));
                            if (__builtin_expect(vminvq_u32(vreinterpretq_u32_u64(ok)) == 0u, 0)) {
                                bool upd = false;
                                if (vgetq_lane_u64(ok, 0) == 0u) {
                                    const double s = vgetq_lane_f64(vsl, 0), sr = t0 - s;
                                    const double sc = (s * s) / wl + (sr * sr) / wr;
                                    if (sc > bp0) { bp0 = sc; loc0 = p; upd = true; }
                                }
                                if (vgetq_lane_u64(ok, 1) == 0u) {
                                    const double s = vgetq_lane_f64(vsl, 1), sr = t0 - s;
                                    const double sc = (s * s) / wl + (sr * sr) / wr;
                                    if (sc > bp1) { bp1 = sc; loc1 = p; upd = true; }
                                }
                                if (upd) {
                                    sg_arr[0] = calc_safe_gain(bp0);
                                    sg_arr[1] = calc_safe_gain(bp0 > bp1 ? bp0 : bp1);
                                    vsg = vld1q_f64(sg_arr);
                                }
                            }
                        }
                    } else {
                        float64x2_t vwl = vdupq_n_f64(0.);
                        const float64x2_t vwt = vdupq_n_f64(wt);
                        const float64x2_t vmu = vdupq_n_f64(mu0);
                        for (int p = 1; p < m; ++p) {
                            const float64x2_t q0 = vld1q_f64(&l_wy[f0[p - 1]].w);
                            const float64x2_t q1 = vld1q_f64(&l_wy[f1[p - 1]].w);
                            const float64x2_t vw = vuzp1q_f64(q0, q1);
                            const float64x2_t vy = vuzp2q_f64(q0, q1);
                            vsl = vfmaq_f64(vsl, vw, vy);
                            vwl = vaddq_f64(vwl, vw);
                            const float64x2_t vwr = vsubq_f64(vwt, vwl);
                            const float64x2_t vd = vfmsq_f64(vsl, vwl, vmu);
                            const uint64x2_t ok = vcleq_f64(vmulq_f64(vd, vd), vmulq_f64(vsg, vmulq_f64(vwl, vwr)));
                            if (__builtin_expect(vminvq_u32(vreinterpretq_u32_u64(ok)) == 0u, 0)) {
                                bool upd = false;
                                if (vgetq_lane_u64(ok, 0) == 0u) {
                                    const double s = vgetq_lane_f64(vsl, 0), w = vgetq_lane_f64(vwl, 0);
                                    const double sr = t0 - s, wr = wt - w;
                                    const double sc = (s * s) / w + (sr * sr) / wr;
                                    if (sc > bp0) { bp0 = sc; loc0 = p; upd = true; }
                                }
                                if (vgetq_lane_u64(ok, 1) == 0u) {
                                    const double s = vgetq_lane_f64(vsl, 1), w = vgetq_lane_f64(vwl, 1);
                                    const double sr = t0 - s, wr = wt - w;
                                    const double sc = (s * s) / w + (sr * sr) / wr;
                                    if (sc > bp1) { bp1 = sc; loc1 = p; upd = true; }
                                }
                                if (upd) {
                                    sg_arr[0] = calc_safe_gain(bp0);
                                    sg_arr[1] = calc_safe_gain(bp0 > bp1 ? bp0 : bp1);
                                    vsg = vld1q_f64(sg_arr);
                                }
                            }
                        }
                    }
                    if (loc0 >= 0 && bp0 > best_proxy) {
                        best_proxy = bp0; best_f = step_f[t]; best_slot = step_slot[t]; best_p = loc0;
                    }
                    if (loc1 >= 0 && bp1 > best_proxy) {
                        best_proxy = bp1; best_f = step_f[t + 1]; best_slot = step_slot[t + 1]; best_p = loc1;
                    }
                    safe_gain = calc_safe_gain(best_proxy);
                    t += 2;
                    continue;
                }
#endif
                const int f = step_f[t];
                const int slot = step_slot[t];
                const std::uint8_t* __restrict fi = cur_mid + std::size_t(slot) * stride + fr.begin;
                double sl0 = 0., wl = 0.;
                int local_bp = -1;
                if (__builtin_expect(step_ng[t] != 0u && fast_bounds, 1)) {
                    if (unit) {
                        for (int p = 1; p < m; ++p) {
                            sl0 += l_wy[fi[p - 1]].y;
                            wl += 1.;
                            const double wr = wt - wl;
                            if (__builtin_expect(safe_gain > 0., 1)) {
                                const double d0 = std::fma(-wl, mu0, sl0);
                                if (__builtin_expect(!(d0 * d0 <= safe_gain * (wl * wr)), 0)) {
                                    const double sr0 = t0 - sl0;
                                    const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
                                    if (sc > best_proxy) {
                                        best_proxy = sc;
                                        local_bp = p;
                                        safe_gain = calc_safe_gain(best_proxy);
                                    }
                                }
                            } else {
                                const double sr0 = t0 - sl0;
                                const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
                                if (sc > best_proxy) {
                                    best_proxy = sc;
                                    local_bp = p;
                                    safe_gain = calc_safe_gain(best_proxy);
                                }
                            }
                        }
                    } else {
                        for (int p = 1; p < m; ++p) {
                            const MiniWY e = l_wy[fi[p - 1]];
                            sl0 = std::fma(e.w, e.y, sl0);
                            wl += e.w;
                            const double wr = wt - wl;
                            if (__builtin_expect(safe_gain > 0., 1)) {
                                const double d0 = std::fma(-wl, mu0, sl0);
                                if (__builtin_expect(!(d0 * d0 <= safe_gain * (wl * wr)), 0)) {
                                    const double sr0 = t0 - sl0;
                                    const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
                                    if (sc > best_proxy) {
                                        best_proxy = sc;
                                        local_bp = p;
                                        safe_gain = calc_safe_gain(best_proxy);
                                    }
                                }
                            } else {
                                const double sr0 = t0 - sl0;
                                const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
                                if (sc > best_proxy) {
                                    best_proxy = sc;
                                    local_bp = p;
                                    safe_gain = calc_safe_gain(best_proxy);
                                }
                            }
                        }
                    }
                } else {
                    const float* __restrict xf = l_x + std::size_t(slot) * stride;
                    int pos = 0;
                    for (int p = 0;;) {
                        ++p;
                        while (p < m && xf[fi[p]] <= xf[fi[p - 1]] + tol) ++p;
                        if (p >= m) break;
                        if (p < min_leaf) continue;
                        if (m - p < min_leaf) break;
                        if (__builtin_expect(p == pos + 1, 1)) {
                            const MiniWY e = l_wy[fi[pos]];
                            sl0 = std::fma(e.w, e.y, sl0);
                            wl += e.w;
                        } else if (p - pos <= m - p) {
                            for (int k = pos; k < p; ++k) {
                                const MiniWY e = l_wy[fi[k]];
                                sl0 = std::fma(e.w, e.y, sl0);
                                wl += e.w;
                            }
                        } else {
                            sl0 = t0;
                            wl = wt;
                            for (int k = m - 1; k >= p; --k) {
                                const MiniWY e = l_wy[fi[k]];
                                sl0 = std::fma(-e.w, e.y, sl0);
                                wl -= e.w;
                            }
                        }
                        pos = p;
                        const double wr = wt - wl;
                        if (wl < mwl || wr < mwl) continue;
                        const double sr0 = t0 - sl0;
                        const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
                        if (sc > best_proxy) {
                            best_proxy = sc;
                            local_bp = p;
                            safe_gain = calc_safe_gain(best_proxy);
                        }
                    }
                }
                if (local_bp >= 0) {
                    best_f = f;
                    best_slot = slot;
                    best_p = local_bp;
                }
                ++t;
            }

            if (best_f < 0) {
                emit_leaf(fr.parent, fr.left, fr.depth, m, impurity, wt, t0);
                continue;
            }

            const int nl = best_p, nr = m - nl;
            const std::uint8_t* __restrict b_fi = cur_mid + std::size_t(best_slot) * stride + fr.begin;
            const float* __restrict b_xf = l_x + std::size_t(best_slot) * stride;
            const double best_thr = double(b_xf[b_fi[nl - 1]]) / 2. + double(b_xf[b_fi[nl]]) / 2.;
            for (int k = 0; k < nl; ++k) gl[b_fi[k]] = 1u;
            for (int k = nl; k < m; ++k) gl[b_fi[k]] = 0u;

            const std::uint8_t* __restrict l_fi =
                cur_mid + std::size_t(ws_.mini_feat_slot[std::size_t(last_listed)]) * stride + fr.begin;
            std::memcpy(sub_ord, l_fi, std::size_t(m));
            if (last_listed == best_f) {
                if (nr > 1) {
                    const std::uint8_t first_r = sub_ord[nl];
                    gathered_partition::shift_down_one(sub_ord + nl, std::size_t(nr - 1));
                    sub_ord[m - 1] = first_r;
                }
            } else {
                // 100% bit-exact branch-free two-pointer partition of sub_ord[0..m-1].
                std::uint8_t cur = sub_ord[0];
                int ps = 0, pe = m;
                int r = int(gl[cur] ^ 1u);
                for (int k = 0; k < m - 1; ++k) {
                    const int target = r ? (pe - 1) : ps;
                    const int next = r ? (pe - 1) : (ps + 1);
                    const std::uint8_t nxt = sub_ord[next];
                    sub_ord[target] = cur;
                    ps += (1 - r);
                    pe -= r;
                    cur = nxt;
                    r = int(gl[cur] ^ 1u);
                }
                sub_ord[ps] = cur;
            }

            // Exact sklearn update_faithful + sum_squares on post-partition sub_ord.
            double cl0 = 0., wl = 0., sq_left = 0.;
            if (nl <= nr) {
                if (unit) {
                    for (int k = 0; k < nl; ++k) {
                        const double yk = l_wy[sub_ord[k]].y;
                        cl0 += yk;
                        sq_left = std::fma(yk, yk, sq_left);
                    }
                    wl = double(nl);
                } else {
                    for (int k = 0; k < nl; ++k) {
                        const MiniWY e = l_wy[sub_ord[k]];
                        cl0 = std::fma(e.w, e.y, cl0);
                        sq_left = std::fma(e.w * e.y, e.y, sq_left);
                        wl += e.w;
                    }
                }
            } else {
                cl0 = t0;
                wl = wt;
                if (unit) {
                    for (int k = m - 1; k >= nl; --k) cl0 -= l_wy[sub_ord[k]].y;
                    wl -= double(nr);
                    for (int k = 0; k < nl; ++k) {
                        const double yk = l_wy[sub_ord[k]].y;
                        sq_left = std::fma(yk, yk, sq_left);
                    }
                } else {
                    for (int k = m - 1; k >= nl; --k) {
                        const MiniWY e = l_wy[sub_ord[k]];
                        cl0 = std::fma(-e.w, e.y, cl0);
                        wl -= e.w;
                    }
                    for (int k = 0; k < nl; ++k) {
                        const MiniWY e = l_wy[sub_ord[k]];
                        sq_left = std::fma(e.w * e.y, e.y, sq_left);
                    }
                }
            }
            const double wr = wt - wl;
            double il = 0., ir = 0.;
            crit_.mse_children(&cl0, &t0, sq_left, sq, wl, wr, il, ir);
            double gain = std::fma(-(wr / wt), ir, impurity);
            gain = std::fma(-(wl / wt), il, gain);
            gain *= wt / total_w_;
            if (gain + eps < p_.min_decrease) {
                emit_leaf(fr.parent, fr.left, fr.depth, m, impurity, wt, t0);
                continue;
            }

            const int nid = int(out.nodes.size());
            if (fr.parent >= 0)
                (fr.left ? out.nodes[std::size_t(fr.parent)].left : out.nodes[std::size_t(fr.parent)].right) = nid;
            out.depth = std::max(out.depth, fr.depth);
            Node node;
            node.samples = m;
            node.impurity = impurity;
            node.feature = best_f;
            node.threshold = best_thr;
            out.nodes.push_back(node);
            out.missing_left.push_back((nl > nr) ? 1u : 0u);
            if (value_stride == 2u) {
                out.counts.push_back(t0);
                out.counts.push_back(wt);
            } else {
                const std::size_t base = out.counts.size();
                out.counts.resize(base + value_stride, 0.);
                out.counts[base] = t0;
                out.counts.back() = wt;
            }

            // Single-write 1-byte ping-pong partition (8x smaller than VItem, ZERO memcpy!).
            const int cdepth = fr.depth + 1;
            const bool l_can = cdepth < p_.max_depth && nl >= min_split && nl / 2 >= min_leaf && !(il <= eps);
            const bool r_can = cdepth < p_.max_depth && nr >= min_split && nr / 2 >= min_leaf && !(ir <= eps);
            if (l_can || r_can) {
                std::uint8_t* __restrict nxt_mid = mid_bank[cdepth & 1];
                for (int j = n_total; j < d; ++j) {
                    const int f = features[j];
                    const std::size_t off = std::size_t(ws_.mini_feat_slot[std::size_t(f)]) * stride + fr.begin;
                    const std::uint8_t* __restrict src_fi = cur_mid + off;
                    std::uint8_t* __restrict dst_fi = nxt_mid + off;
                    if (f == best_f) {
                        if (l_can && r_can) std::memcpy(dst_fi, src_fi, std::size_t(m));
                        else if (l_can) std::memcpy(dst_fi, src_fi, std::size_t(nl));
                        else std::memcpy(dst_fi + nl, src_fi + nl, std::size_t(nr));
                        continue;
                    }
                    if (!r_can) {
                        int a = 0;
                        for (int i = 0; i < m; ++i) {
                            const std::uint8_t id = src_fi[i];
                            const std::uint8_t go = gl[id];
                            dst_fi[a] = id;
                            a += go;
                        }
                    } else if (!l_can) {
                        int b = m - 1;
                        for (int i = m - 1; i >= 0; --i) {
                            const std::uint8_t id = src_fi[i];
                            const std::uint8_t go_r = gl[id] ^ 1u;
                            dst_fi[b] = id;
                            b -= go_r;
                        }
                    } else {
                        int a = 0, b = nl;
                        for (int i = 0; i < m; ++i) {
                            const std::uint8_t id = src_fi[i];
                            const std::uint8_t go = gl[id];
                            dst_fi[go ? a : b] = id;
                            a += go;
                            b += (go ^ 1u);
                        }
                    }
                }
            }

            const bool l_carried = unit && (nl <= nr);
            mstack[sp++] = {fr.begin + nl, nr, cdepth, nid, n_total, false, false, ir, 0., 0., 0.};
            if (nl == 1) {
                const MiniWY el0 = l_wy[sub_ord[0]];
                emit_leaf(nid, true, cdepth, 1, il, el0.w, singleton_sum(el0.w, el0.y));
            } else {
                mstack[sp++] = {fr.begin, nl, cdepth, nid, n_total, true, l_carried, il, wl, sq_left, cl0};
            }
        }
        pending_list_ = -1;
    }

    // Single-output, order-free MSE on a sorted column without missing values.
    // Most positions cannot improve the score. Only load adjacent feature values,
    // check leaf constraints and divide for candidates that pass the screen.
    template <class ReadTarget>
    static int scan_centered(const VItem* seg, int m, double wt, double mean, int min_leaf,
                             double min_weight, float tol, double& best_proxy, ReadTarget read) noexcept {
        int best_p = -1;
        double sum = 0., wl = 0.;
        for (int p = 1; p <= m - min_leaf; ++p) {
            const TreeWY e = read(seg[p - 1].pos);
            sum += e.y;
            wl += e.w;
            const double wr = wt - wl;
            const double diff = std::fma(-wl, mean, sum);
            const double num = diff * diff, den = wl * wr;
            if (__builtin_expect(num > best_proxy * den, 0)) {
                if (p < min_leaf || wl < min_weight || wr < min_weight) continue;
                if (seg[p].v <= seg[p - 1].v + tol) continue;
                const double score = num / den;
                if (score > best_proxy) {
                    best_proxy = score;
                    best_p = p;
                }
            }
        }
        return best_p;
    }

    // L1-resident presorted DFS for order-free presorted RF subtrees (m <= kMiniMax).
    // Copies ALREADY-SORTED segments from ws_.lists (zero sorting!), remapping row IDs to
    // 0..root_m-1 so all target sums & feature lists stay 100% inside L1D cache.
    // Preserves 100% bit-exact parity when !ds_.approx_order() (e.g. integer-target exact),
    // and unlocks sequential feature scans + inline 1-draw m==2 when ds_.approx_order().
    void build_mini_presort_subtree(const Workspace::Frame& root_fr, const Sample* __restrict root_src,
                                    int root_m, double root_wt, double root_imp, std::size_t value_stride,
                                    GenTree& out) {
        constexpr int kM = Workspace::kMiniMax;
        const int outs = ds_.outputs;
        const int d = ds_.d;
        const float tol = ds_.tolerance();
        const int min_leaf = p_.min_leaf;
        const int min_split = p_.min_split;
        const double mwl = p_.min_weight_leaf;
        const bool approx = ds_.approx_order();
        const bool unit = unit_w_;

        // Pack root_m samples into L1-local arrays and build global-row -> local-id map.
        double l_w[kM], l_wy2[kM];
        double l_wy[kRegisterOutputs][kM];
        struct Mo3 { double w, y0, y1, y2; } l_mo3[kM];
        struct Mo2 { double w, y0, y1; } l_mo2[kM];
        std::int32_t* __restrict pos_of = ws_.pos_of_row.data();
        const double* __restrict y = ds_.target;
        if (packed_reg_) {
            for (int i = 0; i < root_m; ++i) {
                const std::int32_t r = root_src[i].row;
                pos_of[r] = i;
                const double wi = double(root_src[i].y);
                const double yi = root_src[i].w;
                l_w[i] = wi;
                const double p = wi * yi;
                l_wy[0][i] = p;
                l_wy2[i] = p * yi;
            }
        } else if (outs == 3) {
            for (int i = 0; i < root_m; ++i) {
                const std::int32_t r = root_src[i].row;
                pos_of[r] = i;
                const double wi = root_src[i].w;
                const double* __restrict yr = y + std::size_t(r) * 3u;
                const double p0 = wi * yr[0], p1 = wi * yr[1], p2 = wi * yr[2];
                l_w[i] = wi;
                l_mo3[i] = {wi, p0, p1, p2};
                l_wy[0][i] = p0; l_wy[1][i] = p1; l_wy[2][i] = p2;
                l_wy2[i] = std::fma(p2, yr[2], std::fma(p1, yr[1], p0 * yr[0]));
            }
        } else if (outs == 2) {
            for (int i = 0; i < root_m; ++i) {
                const std::int32_t r = root_src[i].row;
                pos_of[r] = i;
                const double wi = root_src[i].w;
                const double* __restrict yr = y + std::size_t(r) * 2u;
                const double p0 = wi * yr[0], p1 = wi * yr[1];
                l_w[i] = wi;
                l_mo2[i] = {wi, p0, p1};
                l_wy[0][i] = p0; l_wy[1][i] = p1;
                l_wy2[i] = std::fma(p1, yr[1], p0 * yr[0]);
            }
        } else {
            for (int i = 0; i < root_m; ++i) {
                const std::int32_t r = root_src[i].row;
                pos_of[r] = i;
                const double wi = root_src[i].w;
                l_w[i] = wi;
                const double* __restrict yr = y + std::size_t(r) * std::size_t(outs);
                double q = 0.;
                for (int o = 0; o < outs; ++o) {
                    const double p = wi * yr[o];
                    l_wy[o][i] = p;
                    q = std::fma(p, yr[o], q);
                }
                l_wy2[i] = q;
            }
        }

        // Copy already-sorted active segments into contiguous L1 ws_.mini_lists (zero sorting!).
        const int n_act = d - root_fr.known;
        if (int(ws_.mini_feat_slot.size()) < d) ws_.mini_feat_slot.resize(std::size_t(d), -1);
        const std::size_t list_stride = std::size_t(root_m);
        const std::size_t need = std::size_t(n_act) * list_stride;
        if (ws_.mini_lists.size() < need) ws_.mini_lists.resize(need);
        std::int32_t* __restrict features = ws_.features.data();
        std::int32_t* __restrict constants = ws_.constant_features.data();

        for (int s = 0; s < n_act; ++s) {
            const int f = features[root_fr.known + s];
            ws_.mini_feat_slot[std::size_t(f)] = s;
            if (ds_.constant[std::size_t(f)]) continue;
            const VItem* __restrict src_seg =
                ws_.lists.data() + std::size_t(f) * std::size_t(list_n_) + root_fr.begin;
            VItem* __restrict dst_seg = ws_.mini_lists.data() + std::size_t(s) * list_stride;
            for (int i = 0; i < root_m; ++i) dst_seg[i] = {src_seg[i].v, pos_of[src_seg[i].pos]};
        }

        struct MiniFrame {
            int begin, size, depth, parent, known;
            bool left;
            double impurity, wt, sq;
            double t[kRegisterOutputs];
        };
        MiniFrame mstack[kM + 2];
        int sp = 0;
        {
            MiniFrame rf{0, root_m, root_fr.depth, root_fr.parent, root_fr.known, root_fr.left,
                         root_imp, root_wt, sq_total_, {}};
            for (int o = 0; o < outs; ++o) rf.t[o] = ws_.t[std::size_t(o)];
            mstack[sp++] = rf;
        }

        std::uint8_t goes_left[kM];
        VItem* __restrict mtmp = ws_.mini_tmp;

        auto emit_leaf = [&](int parent, bool is_left, int depth, int samples, double imp, double wt,
                             const double* t_arr) {
            const int nid = int(out.nodes.size());
            if (parent >= 0)
                (is_left ? out.nodes[std::size_t(parent)].left : out.nodes[std::size_t(parent)].right) = nid;
            out.depth = std::max(out.depth, depth);
            Node node;
            node.samples = samples;
            node.impurity = imp;
            out.nodes.push_back(node);
            out.missing_left.push_back(0u);
            const std::size_t base = out.counts.size();
            out.counts.resize(base + value_stride, 0.);
            out.counts.back() = wt;
            for (int o = 0; o < outs; ++o) out.counts[base + std::size_t(o)] = t_arr[o];
        };

        while (sp > 0) {
            const MiniFrame fr = mstack[--sp];
            const int m = fr.size;
            const double wt = fr.wt;
            const double impurity = fr.impurity;

            if (m == 1 || fr.depth >= p_.max_depth || m < min_split || m / 2 < min_leaf ||
                wt < 2. * mwl || impurity <= eps) {
                emit_leaf(fr.parent, fr.left, fr.depth, m, impurity, wt, fr.t);
                continue;
            }

            // Fast 1-draw inline m == 2 path (approx_order, max_features >= d, min_leaf == 1):
            // any varying feature produces the exact same 2-leaf split!
            if (approx && m == 2 && p_.max_features >= d && min_leaf == 1) {
                const int n_rem = d - fr.known;
                if (n_rem > 0) {
                    const int start = int(rand_int(0, n_rem));
                    int win_f = -1;
                    double thr = 0.;
                    int lid = -1, rid = -1;
                    for (int step = 0; step < n_rem; ++step) {
                        const int j = fr.known + ((start + step < n_rem) ? (start + step) : (start + step - n_rem));
                        const int f = features[j];
                        const std::size_t fs = std::size_t(f);
                        if (ds_.constant[fs]) continue;
                        const VItem* __restrict seg =
                            ws_.mini_lists.data() + std::size_t(ws_.mini_feat_slot[fs]) * list_stride + fr.begin;
                        const float v0 = seg[0].v, v1 = seg[1].v;
                        if (v1 == v1) {
                            if (v1 > v0 + tol) {
                                win_f = f;
                                thr = double(v0) / 2. + double(v1) / 2.;
                                lid = seg[0].pos;
                                rid = seg[1].pos;
                                break;
                            }
                        } else if (v0 == v0) {
                            win_f = f;
                            thr = std::numeric_limits<double>::infinity();
                            lid = seg[0].pos;
                            rid = seg[1].pos;
                            break;
                        }
                    }
                    if (win_f >= 0) {
                        const double wl = l_w[lid], wr = l_w[rid];
                        if (wl >= mwl && wr >= mwl) {
                            double cl[kRegisterOutputs], cr[kRegisterOutputs];
                            for (int o = 0; o < outs; ++o) { cl[o] = l_wy[o][lid]; cr[o] = l_wy[o][rid]; }
                            double il = 0., ir = 0.;
                            crit_.mse_children(cl, fr.t, l_wy2[lid], fr.sq, wl, wr, il, ir);
                            double gain = std::fma(-(wr / wt), ir, impurity);
                            gain = std::fma(-(wl / wt), il, gain);
                            gain *= wt / total_w_;
                            if (gain + eps >= p_.min_decrease) {
                                const int nid = int(out.nodes.size());
                                if (fr.parent >= 0)
                                    (fr.left ? out.nodes[std::size_t(fr.parent)].left : out.nodes[std::size_t(fr.parent)].right) = nid;
                                out.depth = std::max(out.depth, fr.depth + 1);
                                Node node;
                                node.samples = 2;
                                node.impurity = impurity;
                                node.feature = win_f;
                                node.threshold = thr;
                                out.nodes.push_back(node);
                                out.missing_left.push_back(0u);
                                const std::size_t base = out.counts.size();
                                out.counts.resize(base + value_stride, 0.);
                                out.counts.back() = wt;
                                for (int o = 0; o < outs; ++o) out.counts[base + std::size_t(o)] = fr.t[o];
                                emit_leaf(nid, true, fr.depth + 1, 1, il, wl, cl);
                                emit_leaf(nid, false, fr.depth + 1, 1, ir, wr, cr);
                                continue;
                            }
                        }
                    }
                }
                emit_leaf(fr.parent, fr.left, fr.depth, 2, impurity, wt, fr.t);
                continue;
            }

            Best best;
            double best_proxy = -std::numeric_limits<double>::infinity();
            double mu[kRegisterOutputs];
            for (int o = 0; o < outs; ++o) mu[o] = fr.t[o] / wt;

            auto eval_mini_feat = [&](int f) noexcept -> bool {
                const std::size_t fs = std::size_t(f);
                if (ds_.constant[fs]) return false;
                const VItem* __restrict seg =
                    ws_.mini_lists.data() + std::size_t(ws_.mini_feat_slot[fs]) * list_stride + fr.begin;
                const bool has_miss = ds_.has_nan[fs] && (seg[m - 1].v != seg[m - 1].v);
                if (!has_miss) {
                    if (seg[m - 1].v <= seg[0].v + tol) return false;
                    if (outs == 1) {
                        const double tot0 = fr.t[0], mu0 = mu[0];
                        double sl0 = 0., wl = 0.;
                        int best_p = -1;
                        if (approx) {
                            if (unit) {
                                best_p = scan_centered(seg, m, wt, mu0, min_leaf, mwl, tol, best_proxy,
                                    [&](int id) { return TreeWY{1., l_wy[0][id]}; });
                            } else {
                                best_p = scan_centered(seg, m, wt, mu0, min_leaf, mwl, tol, best_proxy,
                                    [&](int id) { return TreeWY{l_w[id], l_wy[0][id]}; });
                            }
                        } else if (unit) {
                            for (int p = 1; p < m; ++p) {
                                sl0 += l_wy[0][seg[p - 1].pos];
                                wl += 1.;
                                if (seg[p].v <= seg[p - 1].v + tol) continue;
                                if (p < min_leaf) continue;
                                if (m - p < min_leaf) break;
                                const double wr = wt - wl;
                                if (wl < mwl) continue;
                                if (wr < mwl) break;
                                const double sr0 = tot0 - sl0;
                                const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
                                if (sc > best_proxy) { best_proxy = sc; best_p = p; }
                            }
                        } else {
                            for (int p = 1; p < m; ++p) {
                                const int id = seg[p - 1].pos;
                                sl0 += l_wy[0][id];
                                wl += l_w[id];
                                if (seg[p].v <= seg[p - 1].v + tol) continue;
                                if (p < min_leaf) continue;
                                if (m - p < min_leaf) break;
                                const double wr = wt - wl;
                                if (wl < mwl) continue;
                                if (wr < mwl) break;
                                const double sr0 = tot0 - sl0;
                                const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
                                if (sc > best_proxy) { best_proxy = sc; best_p = p; }
                            }
                        }
                        if (best_p >= 0) {
                            best = {best_proxy, f, double(seg[best_p - 1].v) / 2. + double(seg[best_p].v) / 2.,
                                    best_p > m - best_p, best_p, 0};
                        }
                    } else if (outs == 3) {
                        const double mu0 = mu[0], mu1 = mu[1], mu2 = mu[2];
                        const double t0 = fr.t[0], t1 = fr.t[1], t2 = fr.t[2];
                        double s0 = 0., s1 = 0., s2 = 0., wl = 0.;
                        int best_p = -1;
                        if (approx) {
                            for (int p = 1; p < m; ++p) {
                                const Mo3 e = l_mo3[seg[p - 1].pos];
                                s0 += e.y0; s1 += e.y1; s2 += e.y2; wl += e.w;
                                if (seg[p].v <= seg[p - 1].v + tol) continue;
                                if (p < min_leaf) continue;
                                if (m - p < min_leaf) break;
                                const double wr = wt - wl;
                                if (wl < mwl) continue;
                                if (wr < mwl) break;
                                const double d0 = std::fma(-wl, mu0, s0);
                                const double d1 = std::fma(-wl, mu1, s1);
                                const double d2 = std::fma(-wl, mu2, s2);
                                const double num = std::fma(d2, d2, std::fma(d1, d1, d0 * d0));
                                const double den = wl * wr;
                                if (__builtin_expect(num > best_proxy * den, 0)) {
                                    const double sc = num / den;
                                    if (sc > best_proxy) { best_proxy = sc; best_p = p; }
                                }
                            }
                        } else {
                            for (int p = 1; p < m; ++p) {
                                const Mo3 e = l_mo3[seg[p - 1].pos];
                                s0 += e.y0; s1 += e.y1; s2 += e.y2; wl += e.w;
                                if (seg[p].v <= seg[p - 1].v + tol) continue;
                                if (p < min_leaf) continue;
                                if (m - p < min_leaf) break;
                                const double wr = wt - wl;
                                if (wl < mwl) continue;
                                if (wr < mwl) break;
                                const double r0 = t0 - s0, r1 = t1 - s1, r2 = t2 - s2;
                                const double pl = std::fma(s2, s2, std::fma(s1, s1, s0 * s0));
                                const double pr = std::fma(r2, r2, std::fma(r1, r1, r0 * r0));
                                const double sc = pl / wl + pr / wr;
                                if (sc > best_proxy) { best_proxy = sc; best_p = p; }
                            }
                        }
                        if (best_p >= 0) {
                            best = {best_proxy, f, double(seg[best_p - 1].v) / 2. + double(seg[best_p].v) / 2.,
                                    best_p > m - best_p, best_p, 0};
                        }
                    } else if (outs == 2) {
                        const double mu0 = mu[0], mu1 = mu[1];
                        const double t0 = fr.t[0], t1 = fr.t[1];
                        double s0 = 0., s1 = 0., wl = 0.;
                        int best_p = -1;
                        for (int p = 1; p < m; ++p) {
                            const Mo2 e = l_mo2[seg[p - 1].pos];
                            s0 += e.y0; s1 += e.y1; wl += e.w;
                            if (seg[p].v <= seg[p - 1].v + tol) continue;
                            if (p < min_leaf) continue;
                            if (m - p < min_leaf) break;
                            const double wr = wt - wl;
                            if (wl < mwl) continue;
                            if (wr < mwl) break;
                            if (approx) {
                                const double d0 = std::fma(-wl, mu0, s0), d1 = std::fma(-wl, mu1, s1);
                                const double num = std::fma(d1, d1, d0 * d0), den = wl * wr;
                                if (__builtin_expect(num > best_proxy * den, 0)) {
                                    const double sc = num / den;
                                    if (sc > best_proxy) { best_proxy = sc; best_p = p; }
                                }
                            } else {
                                const double r0 = t0 - s0, r1 = t1 - s1;
                                const double sc = std::fma(s1, s1, s0 * s0) / wl + std::fma(r1, r1, r0 * r0) / wr;
                                if (sc > best_proxy) { best_proxy = sc; best_p = p; }
                            }
                        }
                        if (best_p >= 0) {
                            best = {best_proxy, f, double(seg[best_p - 1].v) / 2. + double(seg[best_p].v) / 2.,
                                    best_p > m - best_p, best_p, 0};
                        }
                    } else {
                        double sl[kRegisterOutputs] = {};
                        double wl = 0.;
                        int best_p = -1;
                        for (int p = 1; p < m; ++p) {
                            const int id = seg[p - 1].pos;
                            for (int o = 0; o < outs; ++o) sl[o] += l_wy[o][id];
                            wl += l_w[id];
                            if (seg[p].v <= seg[p - 1].v + tol) continue;
                            if (p < min_leaf) continue;
                            if (m - p < min_leaf) break;
                            const double wr = wt - wl;
                            if (wl < mwl) continue;
                            if (wr < mwl) break;
                            if (approx) {
                                double pl = 0.;
                                for (int o = 0; o < outs; ++o) {
                                    const double dv = std::fma(-wl, mu[o], sl[o]);
                                    pl = std::fma(dv, dv, pl);
                                }
                                const double den = wl * wr;
                                if (__builtin_expect(pl > best_proxy * den, 0)) {
                                    const double sc = pl / den;
                                    if (sc > best_proxy) { best_proxy = sc; best_p = p; }
                                }
                            } else {
                                double pl = 0., pr = 0.;
                                for (int o = 0; o < outs; ++o) {
                                    const double sr = fr.t[o] - sl[o];
                                    pl = std::fma(sl[o], sl[o], pl);
                                    pr = std::fma(sr, sr, pr);
                                }
                                const double sc = pl / wl + pr / wr;
                                if (sc > best_proxy) { best_proxy = sc; best_p = p; }
                            }
                        }
                        if (best_p >= 0) {
                            best = {best_proxy, f, double(seg[best_p - 1].v) / 2. + double(seg[best_p].v) / 2.,
                                    best_p > m - best_p, best_p, 0};
                        }
                    }
                    return true;
                }

                // Single-pass dual-direction missing-value scan inside L1 (exact pass-0 then pass-1 tie order!).
                int nn = m;
                while (nn > 0 && seg[nn - 1].v != seg[nn - 1].v) --nn;
                if (nn == 0) return false;
                const int nm = m - nn;
                double wm = 0., sm[kRegisterOutputs] = {};
                for (int k = nn; k < m; ++k) {
                    const int id = seg[k].pos;
                    for (int o = 0; o < outs; ++o) sm[o] += l_wy[o][id];
                    wm += l_w[id];
                }
                double p0_best = best_proxy, p1_best = best_proxy;
                int p0_k = -1, p1_k = -1;
                if (outs == 1) {
                    const double tot0 = fr.t[0], sm0 = sm[0], mu0 = mu[0];
                    double sl0 = 0., wl_fin = 0.;
                    if (approx) {
                        for (int k = 1; k < nn; ++k) {
                            const int id = seg[k - 1].pos;
                            sl0 += l_wy[0][id];
                            wl_fin += l_w[id];
                            if (seg[k].v <= seg[k - 1].v + tol) continue;
                            if (k >= min_leaf && m - k >= min_leaf) {
                                const double wr0 = wt - wl_fin;
                                if (wl_fin >= mwl && wr0 >= mwl) {
                                    const double d0 = std::fma(-wl_fin, mu0, sl0);
                                    const double num0 = d0 * d0, den0 = wl_fin * wr0;
                                    if (__builtin_expect(num0 > p0_best * den0, 0)) {
                                        const double sc0 = num0 / den0;
                                        if (sc0 > p0_best) { p0_best = sc0; p0_k = k; }
                                    }
                                }
                            }
                            const int nl1 = k + nm;
                            if (nl1 >= min_leaf && m - nl1 >= min_leaf) {
                                const double wl1 = wl_fin + wm, wr1 = wt - wl1;
                                if (wl1 >= mwl && wr1 >= mwl) {
                                    const double d1 = std::fma(-wl1, mu0, sl0 + sm0);
                                    const double num1 = d1 * d1, den1 = wl1 * wr1;
                                    if (__builtin_expect(num1 > p1_best * den1, 0)) {
                                        const double sc1 = num1 / den1;
                                        if (sc1 > p1_best) { p1_best = sc1; p1_k = k; }
                                    }
                                }
                            }
                        }
                        if (nn >= min_leaf && nm >= min_leaf) {
                            const double wl_mo = wt - wm;
                            if (wl_mo >= mwl && wm >= mwl) {
                                const double dm = std::fma(-wm, mu0, sm0);
                                const double sc_mo = (dm * dm) / (wl_mo * wm);
                                if (sc_mo > p0_best) { p0_best = sc_mo; p0_k = nn; }
                            }
                        }
                    } else {
                        for (int k = 1; k < nn; ++k) {
                            const int id = seg[k - 1].pos;
                            sl0 += l_wy[0][id];
                            wl_fin += l_w[id];
                            if (seg[k].v <= seg[k - 1].v + tol) continue;
                            if (k >= min_leaf && m - k >= min_leaf) {
                                const double wr0 = wt - wl_fin;
                                if (wl_fin >= mwl && wr0 >= mwl) {
                                    const double sr0 = tot0 - sl0;
                                    const double sc0 = (sl0 * sl0) / wl_fin + (sr0 * sr0) / wr0;
                                    if (sc0 > p0_best) { p0_best = sc0; p0_k = k; }
                                }
                            }
                            const int nl1 = k + nm;
                            if (nl1 >= min_leaf && m - nl1 >= min_leaf) {
                                const double wl1 = wl_fin + wm, wr1 = wt - wl1;
                                if (wl1 >= mwl && wr1 >= mwl) {
                                    const double sl1 = sl0 + sm0, sr1 = tot0 - sl1;
                                    const double sc1 = (sl1 * sl1) / wl1 + (sr1 * sr1) / wr1;
                                    if (sc1 > p1_best) { p1_best = sc1; p1_k = k; }
                                }
                            }
                        }
                        if (nn >= min_leaf && nm >= min_leaf) {
                            const double wl_mo = wt - wm;
                            if (wl_mo >= mwl && wm >= mwl) {
                                const double sl_mo = tot0 - sm0;
                                const double sc_mo = (sl_mo * sl_mo) / wl_mo + (sm0 * sm0) / wm;
                                if (sc_mo > p0_best) { p0_best = sc_mo; p0_k = nn; }
                            }
                        }
                    }
                } else {
                    double sl_fin[kRegisterOutputs] = {};
                    double wl_fin = 0.;
                    for (int k = 1; k < nn; ++k) {
                        const int id = seg[k - 1].pos;
                        for (int o = 0; o < outs; ++o) sl_fin[o] += l_wy[o][id];
                        wl_fin += l_w[id];
                        if (seg[k].v <= seg[k - 1].v + tol) continue;
                        if (k >= min_leaf && m - k >= min_leaf) {
                            const double wr0 = wt - wl_fin;
                            if (wl_fin >= mwl && wr0 >= mwl) {
                                if (approx) {
                                    double pl = 0.;
                                    for (int o = 0; o < outs; ++o) {
                                        const double dv = std::fma(-wl_fin, mu[o], sl_fin[o]);
                                        pl = std::fma(dv, dv, pl);
                                    }
                                    const double den0 = wl_fin * wr0;
                                    if (__builtin_expect(pl > p0_best * den0, 0)) {
                                        const double sc0 = pl / den0;
                                        if (sc0 > p0_best) { p0_best = sc0; p0_k = k; }
                                    }
                                } else {
                                    double pl = 0., pr = 0.;
                                    for (int o = 0; o < outs; ++o) {
                                        const double sr = fr.t[o] - sl_fin[o];
                                        pl = std::fma(sl_fin[o], sl_fin[o], pl);
                                        pr = std::fma(sr, sr, pr);
                                    }
                                    const double sc0 = pl / wl_fin + pr / wr0;
                                    if (sc0 > p0_best) { p0_best = sc0; p0_k = k; }
                                }
                            }
                        }
                        const int nl1 = k + nm;
                        if (nl1 >= min_leaf && m - nl1 >= min_leaf) {
                            const double wl1 = wl_fin + wm, wr1 = wt - wl1;
                            if (wl1 >= mwl && wr1 >= mwl) {
                                if (approx) {
                                    double pl = 0.;
                                    for (int o = 0; o < outs; ++o) {
                                        const double dv = std::fma(-wl1, mu[o], sl_fin[o] + sm[o]);
                                        pl = std::fma(dv, dv, pl);
                                    }
                                    const double den1 = wl1 * wr1;
                                    if (__builtin_expect(pl > p1_best * den1, 0)) {
                                        const double sc1 = pl / den1;
                                        if (sc1 > p1_best) { p1_best = sc1; p1_k = k; }
                                    }
                                } else {
                                    double pl = 0., pr = 0.;
                                    for (int o = 0; o < outs; ++o) {
                                        const double sl1 = sl_fin[o] + sm[o], sr1 = fr.t[o] - sl1;
                                        pl = std::fma(sl1, sl1, pl);
                                        pr = std::fma(sr1, sr1, pr);
                                    }
                                    const double sc1 = pl / wl1 + pr / wr1;
                                    if (sc1 > p1_best) { p1_best = sc1; p1_k = k; }
                                }
                            }
                        }
                    }
                    if (nn >= min_leaf && nm >= min_leaf) {
                        const double wl_mo = wt - wm;
                        if (wl_mo >= mwl && wm >= mwl) {
                            double sc_mo;
                            if (approx) {
                                double pl = 0.;
                                for (int o = 0; o < outs; ++o) {
                                    const double dv = std::fma(-wm, mu[o], sm[o]);
                                    pl = std::fma(dv, dv, pl);
                                }
                                sc_mo = pl / (wl_mo * wm);
                            } else {
                                double pl = 0., pr = 0.;
                                for (int o = 0; o < outs; ++o) {
                                    const double sl_mo = fr.t[o] - sm[o];
                                    pl = std::fma(sl_mo, sl_mo, pl);
                                    pr = std::fma(sm[o], sm[o], pr);
                                }
                                sc_mo = pl / wl_mo + pr / wm;
                            }
                            if (sc_mo > p0_best) { p0_best = sc_mo; p0_k = nn; }
                        }
                    }
                }
                if (p0_k >= 0 && p0_best > best_proxy) {
                    best_proxy = p0_best;
                    best = {p0_best, f,
                            (p0_k == nn) ? std::numeric_limits<double>::infinity()
                                         : double(seg[p0_k - 1].v) / 2. + double(seg[p0_k].v) / 2.,
                            false, p0_k, nm};
                }
                if (p1_k >= 0 && p1_best > best_proxy) {
                    best_proxy = p1_best;
                    best = {p1_best, f, double(seg[p1_k - 1].v) / 2. + double(seg[p1_k].v) / 2.,
                            true, p1_k + nm, nm};
                }
                return true;
            };

            int known = fr.known;
            if (approx && p_.max_features >= d) {
                // Unbiased random-offset circular scan over non-known-constant features (1 rand_int/node!).
                const int n_rem = d - fr.known;
                if (n_rem > 0) {
                    const int start = int(rand_int(0, n_rem));
                    std::uint8_t is_c_stack[1024];
                    std::vector<std::uint8_t> is_c_vec;
                    std::uint8_t* is_cp = (n_rem <= 1024) ? is_c_stack : (is_c_vec.resize(std::size_t(n_rem)), is_c_vec.data());
                    int n_found = 0;
                    for (int step = 0; step < n_rem; ++step) {
                        const int off = (start + step < n_rem) ? (start + step) : (start + step - n_rem);
                        const bool varies = eval_mini_feat(features[fr.known + off]);
                        is_cp[off] = varies ? 0u : 1u;
                        n_found += varies ? 0 : 1;
                    }
                    if (n_found > 0) {
                        int n_total = fr.known;
                        for (int off = 0; off < n_rem; ++off) {
                            if (is_cp[off]) {
                                std::swap(features[fr.known + off], features[n_total]);
                                ++n_total;
                            }
                        }
                        std::memcpy(constants + fr.known, features + fr.known, sizeof(std::int32_t) * std::size_t(n_found));
                        known = n_total;
                    }
                }
            } else {
                int f_i = d, n_visited = 0, n_found = 0, n_drawn = 0, n_total = fr.known;
                while (f_i > n_total && (n_visited < p_.max_features || n_visited <= n_found + n_drawn)) {
                    ++n_visited;
                    int f_j = int(rand_int(n_drawn, f_i - n_found));
                    if (f_j < fr.known) {
                        std::swap(features[n_drawn], features[f_j]);
                        ++n_drawn;
                        continue;
                    }
                    f_j += n_found;
                    const int f = features[f_j];
                    if (!eval_mini_feat(f)) {
                        std::swap(features[f_j], features[n_total]);
                        ++n_found;
                        ++n_total;
                        continue;
                    }
                    --f_i;
                    std::swap(features[f_i], features[f_j]);
                }
                std::memcpy(features, constants, sizeof(std::int32_t) * std::size_t(fr.known));
                std::memcpy(constants + fr.known, features + fr.known, sizeof(std::int32_t) * std::size_t(n_found));
                known = n_total;
            }

            if (best.feature < 0) {
                emit_leaf(fr.parent, fr.left, fr.depth, m, impurity, wt, fr.t);
                continue;
            }

            const VItem* __restrict bseg =
                ws_.mini_lists.data() + std::size_t(ws_.mini_feat_slot[std::size_t(best.feature)]) * list_stride + fr.begin;
            const int nm = best.n_missing;
            const int nn = m - nm;
            const int split_fin = best.n_left - (best.missing_left ? nm : 0);
            double cl[kRegisterOutputs] = {}, cr[kRegisterOutputs] = {};
            double wl_best = 0., wr_sum = 0., sq_left = 0., sq_r = 0.;
            for (int i = 0; i < split_fin; ++i) {
                const int id = bseg[i].pos;
                goes_left[id] = 1u;
                for (int o = 0; o < outs; ++o) cl[o] += l_wy[o][id];
                wl_best += l_w[id];
                sq_left += l_wy2[id];
            }
            for (int i = split_fin; i < nn; ++i) {
                const int id = bseg[i].pos;
                goes_left[id] = 0u;
                for (int o = 0; o < outs; ++o) cr[o] += l_wy[o][id];
                wr_sum += l_w[id];
                sq_r += l_wy2[id];
            }
            if (nm > 0) {
                if (best.missing_left) {
                    for (int i = nn; i < m; ++i) {
                        const int id = bseg[i].pos;
                        goes_left[id] = 1u;
                        for (int o = 0; o < outs; ++o) cl[o] += l_wy[o][id];
                        wl_best += l_w[id];
                        sq_left += l_wy2[id];
                    }
                } else {
                    for (int i = nn; i < m; ++i) {
                        const int id = bseg[i].pos;
                        goes_left[id] = 0u;
                        for (int o = 0; o < outs; ++o) cr[o] += l_wy[o][id];
                        wr_sum += l_w[id];
                        sq_r += l_wy2[id];
                    }
                }
            }
            const double wr = wt - wl_best;
            double il = 0., ir = 0.;
            crit_.mse_children(cl, fr.t, sq_left, fr.sq, wl_best, wr, il, ir);
            double gain = std::fma(-(wr / wt), ir, impurity);
            gain = std::fma(-(wl_best / wt), il, gain);
            gain *= wt / total_w_;
            if (gain + eps < p_.min_decrease) {
                emit_leaf(fr.parent, fr.left, fr.depth, m, impurity, wt, fr.t);
                continue;
            }

            const int node_id = int(out.nodes.size());
            if (fr.parent >= 0)
                (fr.left ? out.nodes[std::size_t(fr.parent)].left : out.nodes[std::size_t(fr.parent)].right) = node_id;
            out.depth = std::max(out.depth, fr.depth);
            Node node;
            node.samples = m;
            node.impurity = impurity;
            node.feature = best.feature;
            node.threshold = best.threshold;
            out.nodes.push_back(node);
            out.missing_left.push_back(best.missing_left ? 1u : 0u);
            const std::size_t base = out.counts.size();
            out.counts.resize(base + value_stride, 0.);
            out.counts.back() = wt;
            for (int o = 0; o < outs; ++o) out.counts[base + std::size_t(o)] = fr.t[o];

            const int nl = best.n_left, nr = m - nl;
            const int cdepth = fr.depth + 1;
            auto can_split = [&](int sz, double imp, double cw) {
                return cdepth < p_.max_depth && sz >= min_split && sz / 2 >= min_leaf &&
                       cw >= 2. * mwl && !(imp <= eps);
            };
            const bool l_can = can_split(nl, il, wl_best);
            const bool r_can = can_split(nr, ir, wr_sum);
            if (l_can || r_can) {
                for (int j = known; j < d; ++j) {
                    const int f = features[j];
                    if (ds_.constant[std::size_t(f)]) continue;
                    // The winning list is already partitioned unless its trailing NaNs move left.
                    if (f == best.feature && !(best.missing_left && nm)) continue;
                    VItem* __restrict seg =
                        ws_.mini_lists.data() + std::size_t(ws_.mini_feat_slot[std::size_t(f)]) * list_stride + fr.begin;
                    if (!r_can) {
                        int a = 0;
                        for (int i = 0; i < m; ++i) {
                            const VItem e = seg[i];
                            const bool go = goes_left[e.pos] != 0u;
                            seg[a] = e;
                            a += go;
                        }
                    } else if (!l_can) {
                        int dst = m - 1;
                        for (int i = m - 1; i >= 0; --i) {
                            const VItem e = seg[i];
                            const bool go_r = goes_left[e.pos] == 0u;
                            seg[dst] = e;
                            dst -= go_r;
                        }
                    } else {
                        int a = 0, b = 0;
                        for (int i = 0; i < m; ++i) {
                            const VItem e = seg[i];
                            const bool go = goes_left[e.pos] != 0u;
                            seg[a] = e;
                            mtmp[b] = e;
                            a += go;
                            b += !go;
                        }
                        std::memcpy(seg + a, mtmp, std::size_t(b) * sizeof(VItem));
                    }
                }
            }
            MiniFrame rfr{fr.begin + nl, nr, cdepth, node_id, known, false, ir, wr_sum, sq_r, {}};
            MiniFrame lfr{fr.begin, nl, cdepth, node_id, known, true, il, wl_best, sq_left, {}};
            for (int o = 0; o < outs; ++o) { rfr.t[o] = cr[o]; lfr.t[o] = cl[o]; }
            mstack[sp++] = rfr;
            mstack[sp++] = lfr;
        }
    }

    bool evaluate_sorted(int f, const Sample* src, int m, double wt, Best& best) {
        const float* __restrict col = ds_.col(f);
        const bool nan = ds_.has_nan[std::size_t(f)] != 0;
        const bool use_rowx = (ds_.rowx != nullptr) && m <= 32 && ds_.d <= 256 && p_.max_features * 2 >= ds_.d;
        if (int(ws_.items.size()) < m) {
            ws_.items.resize(std::size_t(m));
            ws_.tmp.resize(std::size_t(m));
        }
        VItem* items = ws_.items.data();
        ws_.miss.clear();
        int nn = 0;
        float lo = std::numeric_limits<float>::infinity(), hi = -lo;
        if (use_rowx) {
            const float* __restrict rx = ds_.rowx + f;
            const std::size_t stride_d = std::size_t(ds_.d);
            for (int i = 0; i < m; ++i) {
                const float v = rx[std::size_t(src[i].row) * stride_d];
                if (nan && v != v) {
                    ws_.miss.push_back(i);
                    continue;
                }
                lo = std::min(lo, v);
                hi = std::max(hi, v);
                items[nn++] = {v, i};
            }
        } else {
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
        } else if (packed_reg_) {
            // Exact-sum or order-free single-output regression with packed (y=int_w, w=y0).
            for (int i = 0; i < m; ++i) {
                const std::int32_t row = src[i].row;
                const std::uint8_t c = code[row];
                const double w = double(src[i].y);
                const double y0 = src[i].w;
                double* __restrict h = (nan && c == kNanCode) ? mis : hist + std::size_t(c) * std::size_t(kt);
                h[0] = std::fma(w, y0, h[0]);
                if (nan && c == kNanCode) {
                    wm += w;
                    ++nm;
                    continue;
                }
                hw[c] += w;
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
        sp_feat_active_ = false;
        const int d = ds_.d;
        const int unknown = d - n_known;
        if (unknown <= 0) return;
        const double stored = double(ds_.vs_ptr[std::size_t(d)]);
        const double rows_entries = double(m) * stored / double(ds_.n);
        const double col = std::min(ds_.avg_col_nnz, 2. * double(m) * std::log2(ds_.avg_col_nnz + 1.));
        // Share of features with a nonzero among the node's rows, if spread evenly.
        const double active = std::max(1. - std::exp(-rows_entries / double(d)), 1. / double(unknown));
        const double evaluations = std::min(double(unknown), double(p_.max_features) / active);
        // For random_splitter (ET), lists avoid sorting and O(1) summaries eliminate
        // column scans even on large nodes; for best_splitter (RF), large nodes prefer
        // already value-sorted columns.
        const double list_factor = (ds_.random_splitter && node_sums_) ? 0.9 : 2.0;
        if (list_factor * rows_entries > evaluations * col) return;

        if (++ws_.epoch == 0) {
            std::fill(ws_.stamp.begin(), ws_.stamp.end(), 0u);
            for (auto& sf : ws_.sp_feat) sf.stamp = 0u;
            ws_.epoch = 1;
        }
        const std::uint32_t ep = ws_.epoch;
        const std::int64_t* __restrict cp = ds_.csr_ptr.data();
        std::int64_t total = 0;
        for (int i = 0; i < m; ++i) total += cp[src[i].row + 1] - cp[src[i].row];
        if (std::int64_t(ws_.list_nodes.size()) < total) {
            ws_.list_nodes.resize(std::size_t(total));
        }
        SpListNode* __restrict nodes = ws_.list_nodes.data();
        const SpEntry* __restrict csr = ds_.csr.data();
        std::int32_t e = 0;
        if (node_sums_ && ds_.outputs == 1) {
            // Single-output order-free sparse regression: fuse list building with per-feature
            // [nnz, nz_lo, nz_hi, sum_w, sum_wy] summaries in L1 + active feature list!
            SpFeatSum* __restrict sfs = ws_.sp_feat.data();
            if (int(ws_.active_feats.size()) < d) ws_.active_feats.resize(std::size_t(d));
            std::int32_t* __restrict act = ws_.active_feats.data();
            int n_act = 0;
            const double* __restrict wy = ws_.node_wy.data();
            const double* __restrict w = ws_.node_w.data();
            for (int i = m - 1; i >= 0; --i) {
                const std::int32_t r = src[i].row;
                const double wi = w[i];
                const double wyi = wy[i];
                for (std::int64_t k = cp[r]; k < cp[r + 1]; ++k) {
                    const SpEntry x = csr[k];
                    SpFeatSum& sf = sfs[x.at];
                    if (sf.stamp != ep) {
                        sf.stamp = ep;
                        sf.head = e;
                        sf.nnz = 1;
                        sf.nz_lo = x.v;
                        sf.nz_hi = x.v;
                        sf.sum_w = wi;
                        sf.sum_wy = wyi;
                        nodes[e] = {x.v, i, -1};
                        act[n_act++] = x.at;
                    } else {
                        nodes[e] = {x.v, i, sf.head};
                        sf.head = e;
                        ++sf.nnz;
                        if (x.v < sf.nz_lo) sf.nz_lo = x.v;
                        if (x.v > sf.nz_hi) sf.nz_hi = x.v;
                        sf.sum_w += wi;
                        sf.sum_wy += wyi;
                    }
                    ++e;
                }
            }
            ws_.n_active_feats = n_act;
            sp_feat_active_ = true;
            lists_ = true;
            return;
        }
        std::uint32_t* __restrict stamp = ws_.stamp.data();
        std::int32_t* __restrict head = ws_.list_head.data();
        // Prepending in descending position leaves every list ascending.
        for (int i = m - 1; i >= 0; --i) {
            const std::int32_t r = src[i].row;
            for (std::int64_t k = cp[r]; k < cp[r + 1]; ++k) {
                const SpEntry x = csr[k];
                const std::int32_t f = x.at;
                const std::int32_t nxt = (stamp[f] == ep) ? head[f] : -1;
                stamp[f] = ep;
                head[f] = e;
                nodes[e] = {x.v, i, nxt};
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
        if (std::int64_t(ws_.list_nodes.size()) < total) {
            ws_.list_nodes.resize(std::size_t(total));
        }
        std::uint32_t* __restrict stamp = ws_.stamp.data();
        std::int32_t* __restrict head = ws_.list_head.data();
        SpListNode* __restrict nodes = ws_.list_nodes.data();
        const SpEntry* __restrict csr = ds_.csr.data();
        std::int32_t e = 0;
        // Prepending in descending row order leaves every list ascending.
        for (int i = m - 1; i >= 0; --i) {
            const std::int32_t r = rows[std::size_t(i)];
            for (std::int64_t k = cp[r]; k < cp[r + 1]; ++k) {
                const SpEntry x = csr[k];
                const std::int32_t f = x.at;
                const std::int32_t nxt = (stamp[f] == ep) ? head[f] : -1;
                stamp[f] = ep;
                head[f] = e;
                nodes[e] = {x.v, r, nxt};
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
            std::int32_t head;
            if (sp_feat_active_) {
                const SpFeatSum& sf = ws_.sp_feat[std::size_t(f)];
                if (sf.stamp != ws_.epoch) return;
                head = sf.head;
            } else {
                if (ws_.stamp[std::size_t(f)] != ws_.epoch) return;
                head = ws_.list_head[std::size_t(f)];
            }
            const SpListNode* __restrict nodes = ws_.list_nodes.data();
            for (std::int32_t e = head; e >= 0; ) {
                const SpListNode nd = nodes[e];
                e = nd.next;
                if (nd.v > 0.f) ws_.pos.push_back({nd.v, nd.pos});
                else ws_.neg.push_back({nd.v, nd.pos});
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

    // Single-pass register MSE scan for order-free sparse regression:
    // scans neg forward and pos backward directly from contiguous node_wy/node_w,
    // without summing the implicit zero block or copying into ws_.items.
    template <int K>
    void scan_sparse_order_free(int f, int m, double wt, Best& best) noexcept {
        const int outs = K ? K : ds_.outputs;
        const VItem* __restrict neg = ws_.neg.data();
        const VItem* __restrict pos = ws_.pos.data();
        const int nneg = int(ws_.neg.size()), npos = int(ws_.pos.size());
        const int nz = m - nneg - npos;
        const double* __restrict wy = ws_.node_wy.data();
        const double* __restrict w = ws_.node_w.data();
        const std::size_t stride = std::size_t(node_m_);
        const float tol = ds_.tolerance();
        const int min_leaf = p_.min_leaf;
        const double mwl = p_.min_weight_leaf;
        double total[kRegisterOutputs];
        for (int o = 0; o < outs; ++o) total[o] = ws_.t[std::size_t(o)];

        double fbest = -std::numeric_limits<double>::infinity();
        int fbest_nl = INT_MAX;
        double fbest_thr = 0.;

        if (nneg > 0) {
            double sl[kRegisterOutputs] = {};
            double wl = 0.;
            for (int j = 0; j < nneg; ++j) {
                const std::size_t q = std::size_t(neg[j].pos);
                for (int o = 0; o < outs; ++o) sl[o] += wy[std::size_t(o) * stride + q];
                wl += w[q];
                const int nl = j + 1;
                float v_next;
                if (j + 1 < nneg) v_next = neg[j + 1].v;
                else if (nz > 0) v_next = 0.f;
                else if (npos > 0) v_next = pos[0].v;
                else break;
                if (v_next <= neg[j].v + tol) continue;
                if (nl < min_leaf) continue;
                if (m - nl < min_leaf) break;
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
                if (sc > fbest || (sc == fbest && nl < fbest_nl)) {
                    fbest = sc;
                    fbest_nl = nl;
                    fbest_thr = double(neg[j].v) / 2. + double(v_next) / 2.;
                }
            }
        }
        if (npos > 0) {
            double sr[kRegisterOutputs] = {};
            double wr = 0.;
            int nr = 0;
            for (int j = npos - 1; j >= 0; --j) {
                const std::size_t q = std::size_t(pos[j].pos);
                for (int o = 0; o < outs; ++o) sr[o] += wy[std::size_t(o) * stride + q];
                wr += w[q];
                ++nr;
                float v_prev;
                if (j > 0) v_prev = pos[j - 1].v;
                else if (nz > 0) v_prev = 0.f;
                else break;
                if (pos[j].v <= v_prev + tol) continue;
                const int nl = m - nr;
                if (nr < min_leaf) continue;
                if (nl < min_leaf) break;
                if (wr < mwl) continue;
                const double wl = wt - wr;
                if (wl < mwl) break;
                double pl = 0., pr = 0.;
                for (int o = 0; o < outs; ++o) {
                    const double sl = total[o] - sr[o];
                    pl = std::fma(sl, sl, pl);
                    pr = std::fma(sr[o], sr[o], pr);
                }
                const double sc = pl / wl + pr / wr;
                if (sc > fbest || (sc == fbest && nl < fbest_nl)) {
                    fbest = sc;
                    fbest_nl = nl;
                    fbest_thr = double(v_prev) / 2. + double(pos[j].v) / 2.;
                }
            }
        }
        if (fbest > best.proxy) {
            best = {fbest, f, fbest_thr, fbest_nl > m - fbest_nl, fbest_nl, 0};
        }
    }

    // Order-free ExtraTrees sparse regression: O(nnz_f) non-mutating evaluation
    // directly from node-local packed lists or value-sorted columns.
    bool evaluate_random_sparse_fast(int f, const Sample* src, int m, double wt, int begin, Best& best) {
        const std::size_t fs = std::size_t(f);
        if (ds_.constant[fs]) return false;
        const int outs = ds_.outputs;
        const double* __restrict wy = ws_.node_wy.data();
        const double* __restrict w = ws_.node_w.data();
        const std::size_t stride = std::size_t(node_m_);
        const double* __restrict t = ws_.t.data();

        auto finish_score = [&](double threshold, int nl, double wl, const double* sl) noexcept {
            if (nl < p_.min_leaf || m - nl < p_.min_leaf) return;
            const double wr = wt - wl;
            if (wl < p_.min_weight_leaf || wr < p_.min_weight_leaf) return;
            double pl = 0., pr = 0.;
            for (int o = 0; o < outs; ++o) {
                const double s_l = sl[o];
                const double s_r = t[o] - s_l;
                pl = std::fma(s_l, s_l, pl);
                pr = std::fma(s_r, s_r, pr);
            }
            const double sc = pl / wl + pr / wr;
            if (sc > best.proxy) best = {sc, f, threshold, nl > m - nl, nl, 0};
        };

        if (lists_) {
            if (sp_feat_active_) {
                // Single-output fast path using O(1) per-feature summary!
                const SpFeatSum& sf = ws_.sp_feat[fs];
                if (sf.stamp != ws_.epoch) return false;
                const float lo = (sf.nnz < m && 0.f < sf.nz_lo) ? 0.f : sf.nz_lo;
                const float hi = (sf.nnz < m && 0.f > sf.nz_hi) ? 0.f : sf.nz_hi;
                if (hi <= lo + ds_.tolerance()) return false;
                const double threshold = random_threshold(lo, hi);
                const double tot0 = t[0];
                if (threshold >= 0.) {
                    if (double(sf.nz_lo) > threshold) {
                        // O(1) fast path: ALL nonzeros go right (zero list walk!).
                        const int nl = m - sf.nnz;
                        if (nl < p_.min_leaf || sf.nnz < p_.min_leaf) return true;
                        const double wr = sf.sum_w, wl = wt - wr;
                        if (wl < p_.min_weight_leaf || wr < p_.min_weight_leaf) return true;
                        const double sr0 = sf.sum_wy, sl0 = tot0 - sr0;
                        const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
                        if (sc > best.proxy) best = {sc, f, threshold, nl > sf.nnz, nl, 0};
                        return true;
                    }
                    const SpListNode* __restrict nodes = ws_.list_nodes.data();
                    double sr0 = 0., wr = 0.;
                    int nr = 0;
                    for (std::int32_t e = sf.head; e >= 0; ) {
                        const SpListNode nd = nodes[e];
                        e = nd.next;
                        if (double(nd.v) > threshold) {
                            sr0 += wy[nd.pos];
                            wr += w[nd.pos];
                            ++nr;
                        }
                    }
                    const int nl = m - nr;
                    if (nl < p_.min_leaf || nr < p_.min_leaf) return true;
                    const double wl = wt - wr;
                    if (wl < p_.min_weight_leaf || wr < p_.min_weight_leaf) return true;
                    const double sl0 = tot0 - sr0;
                    const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
                    if (sc > best.proxy) best = {sc, f, threshold, nl > nr, nl, 0};
                    return true;
                } else {
                    if (double(sf.nz_hi) <= threshold) {
                        // O(1) fast path: ALL nonzeros go left (zero list walk!).
                        const int nl = sf.nnz;
                        if (nl < p_.min_leaf || m - nl < p_.min_leaf) return true;
                        const double wl = sf.sum_w, wr = wt - wl;
                        if (wl < p_.min_weight_leaf || wr < p_.min_weight_leaf) return true;
                        const double sl0 = sf.sum_wy, sr0 = tot0 - sl0;
                        const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
                        if (sc > best.proxy) best = {sc, f, threshold, nl > m - nl, nl, 0};
                        return true;
                    }
                    const SpListNode* __restrict nodes = ws_.list_nodes.data();
                    double sl0 = 0., wl = 0.;
                    int nl = 0;
                    for (std::int32_t e = sf.head; e >= 0; ) {
                        const SpListNode nd = nodes[e];
                        e = nd.next;
                        if (double(nd.v) <= threshold) {
                            sl0 += wy[nd.pos];
                            wl += w[nd.pos];
                            ++nl;
                        }
                    }
                    if (nl < p_.min_leaf || m - nl < p_.min_leaf) return true;
                    const double wr = wt - wl;
                    if (wl < p_.min_weight_leaf || wr < p_.min_weight_leaf) return true;
                    const double sr0 = tot0 - sl0;
                    const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
                    if (sc > best.proxy) best = {sc, f, threshold, nl > m - nl, nl, 0};
                    return true;
                }
            }
            if (ws_.stamp[fs] != ws_.epoch) return false;
            const SpListNode* __restrict nodes = ws_.list_nodes.data();
            const std::int32_t head = ws_.list_head[fs];
            float lo = std::numeric_limits<float>::infinity(), hi = -lo;
            int nnz = 0;
            for (std::int32_t e = head; e >= 0; ) {
                const SpListNode nd = nodes[e];
                e = nd.next;
                if (nd.v < lo) lo = nd.v;
                if (nd.v > hi) hi = nd.v;
                ++nnz;
            }
            if (nnz < m) {
                if (0.f < lo) lo = 0.f;
                if (0.f > hi) hi = 0.f;
            }
            if (hi <= lo + ds_.tolerance()) return false;
            const double threshold = random_threshold(lo, hi);
            double sl_arr[kRegisterOutputs];
            double* sl = outs <= kRegisterOutputs ? sl_arr : ws_.l.data();
            if (threshold >= 0.) {
                for (int o = 0; o < outs; ++o) sl[o] = 0.;
                double wr = 0.;
                int nr = 0;
                for (std::int32_t e = head; e >= 0; ) {
                    const SpListNode nd = nodes[e];
                    e = nd.next;
                    if (double(nd.v) > threshold) {
                        const std::size_t q = std::size_t(nd.pos);
                        for (int o = 0; o < outs; ++o) sl[o] += wy[std::size_t(o) * stride + q];
                        wr += w[q];
                        ++nr;
                    }
                }
                for (int o = 0; o < outs; ++o) sl[o] = t[o] - sl[o];
                finish_score(threshold, m - nr, wt - wr, sl);
            } else {
                for (int o = 0; o < outs; ++o) sl[o] = 0.;
                double wl = 0.;
                int nl = 0;
                for (std::int32_t e = head; e >= 0; ) {
                    const SpListNode nd = nodes[e];
                    e = nd.next;
                    if (double(nd.v) <= threshold) {
                        const std::size_t q = std::size_t(nd.pos);
                        for (int o = 0; o < outs; ++o) sl[o] += wy[std::size_t(o) * stride + q];
                        wl += w[q];
                        ++nl;
                    }
                }
                finish_score(threshold, nl, wl, sl);
            }
            return true;
        }

        sparse_nonzeros(f, src, m, begin);
        const int nneg = int(ws_.neg.size()), npos = int(ws_.pos.size());
        if (nneg + npos == 0) return false;
        const int nz = m - nneg - npos;
        float lo, hi;
        if (nz_sorted_) {
            lo = nneg ? ws_.neg[0].v : (nz > 0 ? 0.f : ws_.pos[0].v);
            hi = npos ? ws_.pos[std::size_t(npos - 1)].v : (nz > 0 ? 0.f : ws_.neg[std::size_t(nneg - 1)].v);
        } else {
            lo = nz > 0 ? 0.f : std::numeric_limits<float>::infinity();
            hi = nz > 0 ? 0.f : -std::numeric_limits<float>::infinity();
            for (int i = 0; i < nneg; ++i) { lo = std::min(lo, ws_.neg[i].v); hi = std::max(hi, ws_.neg[i].v); }
            for (int i = 0; i < npos; ++i) { lo = std::min(lo, ws_.pos[i].v); hi = std::max(hi, ws_.pos[i].v); }
        }
        if (hi <= lo + ds_.tolerance()) return false;
        const double threshold = random_threshold(lo, hi);
        double sl_arr[kRegisterOutputs];
        double* sl = outs <= kRegisterOutputs ? sl_arr : ws_.l.data();
        if (threshold >= 0.) {
            for (int o = 0; o < outs; ++o) sl[o] = 0.;
            double wr = 0.;
            int nr = 0;
            const VItem* __restrict pos = ws_.pos.data();
            if (nz_sorted_) {
                for (int j = npos - 1; j >= 0 && double(pos[j].v) > threshold; --j) {
                    const std::size_t q = std::size_t(pos[j].pos);
                    for (int o = 0; o < outs; ++o) sl[o] += wy[std::size_t(o) * stride + q];
                    wr += w[q];
                    ++nr;
                }
            } else {
                for (int j = 0; j < npos; ++j) {
                    if (double(pos[j].v) > threshold) {
                        const std::size_t q = std::size_t(pos[j].pos);
                        for (int o = 0; o < outs; ++o) sl[o] += wy[std::size_t(o) * stride + q];
                        wr += w[q];
                        ++nr;
                    }
                }
            }
            for (int o = 0; o < outs; ++o) sl[o] = t[o] - sl[o];
            finish_score(threshold, m - nr, wt - wr, sl);
        } else {
            for (int o = 0; o < outs; ++o) sl[o] = 0.;
            double wl = 0.;
            int nl = 0;
            const VItem* __restrict neg = ws_.neg.data();
            if (nz_sorted_) {
                for (int j = 0; j < nneg && double(neg[j].v) <= threshold; ++j) {
                    const std::size_t q = std::size_t(neg[j].pos);
                    for (int o = 0; o < outs; ++o) sl[o] += wy[std::size_t(o) * stride + q];
                    wl += w[q];
                    ++nl;
                }
            } else {
                for (int j = 0; j < nneg; ++j) {
                    if (double(neg[j].v) <= threshold) {
                        const std::size_t q = std::size_t(neg[j].pos);
                        for (int o = 0; o < outs; ++o) sl[o] += wy[std::size_t(o) * stride + q];
                        wl += w[q];
                        ++nl;
                    }
                }
            }
            finish_score(threshold, nl, wl, sl);
        }
        return true;
    }

    bool evaluate_sparse(int f, const Sample* src, int m, double wt, int begin, Best& best) {
        if (lists_ && sp_feat_active_) {
            // Single-output order-free sparse RF fast paths using L1 per-feature summary!
            const SpFeatSum& sf = ws_.sp_feat[std::size_t(f)];
            if (sf.stamp != ws_.epoch) return false;
            const float tol = ds_.tolerance();
            const float lo = (sf.nnz < m && 0.f < sf.nz_lo) ? 0.f : sf.nz_lo;
            const float hi = (sf.nnz < m && 0.f > sf.nz_hi) ? 0.f : sf.nz_hi;
            if (hi <= lo + tol) return false;
            const double tot0 = ws_.t[0];
            if (sf.nz_lo == sf.nz_hi) {
                // O(1) fast path: all nonzeros share one value (all nnz==1 + uniform-value columns!).
                const int nl = (sf.nz_lo > 0.f) ? (m - sf.nnz) : sf.nnz;
                const int nr = m - nl;
                if (nl >= p_.min_leaf && nr >= p_.min_leaf) {
                    const double wl = (sf.nz_lo > 0.f) ? (wt - sf.sum_w) : sf.sum_w;
                    const double wr = wt - wl;
                    if (wl >= p_.min_weight_leaf && wr >= p_.min_weight_leaf) {
                        const double sl0 = (sf.nz_lo > 0.f) ? (tot0 - sf.sum_wy) : sf.sum_wy;
                        const double sr0 = tot0 - sl0;
                        const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
                        if (sc > best.proxy) {
                            best = {sc, f, double(sf.nz_lo) * 0.5, nl > nr, nl, 0};
                        }
                    }
                }
                return true;
            }
            if (sf.nnz == 2 && sf.nz_lo > 0.f) {
                // Direct 2-element register scan (no vector copy, no sort!).
                const SpListNode* __restrict nodes = ws_.list_nodes.data();
                const SpListNode a = nodes[sf.head];
                const SpListNode b = nodes[a.next];
                const SpListNode lo_n = (a.v <= b.v) ? a : b;
                const SpListNode hi_n = (a.v <= b.v) ? b : a;
                const double* __restrict wy = ws_.node_wy.data();
                const double* __restrict w = ws_.node_w.data();
                double fbest = -std::numeric_limits<double>::infinity();
                int fbest_nl = INT_MAX;
                double fbest_thr = 0.;
                // Split 1 (smaller nl = m - 2): between 0 and lo_n.v.
                if (m > 2 && lo_n.v > tol) {
                    const int nl = m - 2;
                    if (nl >= p_.min_leaf && 2 >= p_.min_leaf) {
                        const double wr = sf.sum_w, wl = wt - wr;
                        if (wl >= p_.min_weight_leaf && wr >= p_.min_weight_leaf) {
                            const double sr0 = sf.sum_wy, sl0 = tot0 - sr0;
                            const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
                            if (sc > fbest) {
                                fbest = sc;
                                fbest_nl = nl;
                                fbest_thr = double(lo_n.v) * 0.5;
                            }
                        }
                    }
                }
                // Split 2 (nl = m - 1): between lo_n.v and hi_n.v.
                if (hi_n.v > lo_n.v + tol) {
                    const int nl = m - 1;
                    if (nl >= p_.min_leaf && 1 >= p_.min_leaf) {
                        const double wr = w[hi_n.pos], wl = wt - wr;
                        if (wl >= p_.min_weight_leaf && wr >= p_.min_weight_leaf) {
                            const double sr0 = wy[hi_n.pos], sl0 = tot0 - sr0;
                            const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
                            if (sc > fbest) {
                                fbest = sc;
                                fbest_nl = nl;
                                fbest_thr = double(lo_n.v) / 2. + double(hi_n.v) / 2.;
                            }
                        }
                    }
                }
                if (fbest > best.proxy) {
                    best = {fbest, f, fbest_thr, fbest_nl > m - fbest_nl, fbest_nl, 0};
                }
                return true;
            }
            if (sf.nz_lo > 0.f && ds_.sp_n_vals[std::size_t(f)] > 0 && sf.nnz >= 6) {
                // Sort-free O(nnz) stack histogram for low-cardinality positive sparse features (<= 16 levels)!
                eval_sparse_u16_hist(f, sf, m, wt, best);
                return true;
            }
            if (sf.nz_lo > 0.f) {
                // Pure positive nonzeros: direct resize + branchless fill into ws_.pos!
                ws_.neg.clear();
                ws_.pos.resize(std::size_t(sf.nnz));
                VItem* __restrict pos_p = ws_.pos.data();
                const SpListNode* __restrict nodes = ws_.list_nodes.data();
                int k = 0;
                for (std::int32_t e = sf.head; e >= 0; ) {
                    const SpListNode nd = nodes[e];
                    e = nd.next;
                    pos_p[k++] = {nd.v, nd.pos};
                }
                if (int(ws_.tmp.size()) < k) ws_.tmp.resize(std::size_t(k));
                sort_vitems(pos_p, ws_.tmp.data(), k);
                scan_sparse_order_free<1>(f, m, wt, best);
                return true;
            }
        }
        sparse_nonzeros(f, src, m, begin);
        const int nneg = int(ws_.neg.size()), npos = int(ws_.pos.size());
        const int nz = m - nneg - npos;
        if (nneg + npos == 0) return false;
        if (!nz_sorted_) {
            if (int(ws_.tmp.size()) < std::max(nneg, npos)) ws_.tmp.resize(std::size_t(std::max(nneg, npos)));
            if (nneg > 1) sort_vitems(ws_.neg.data(), ws_.tmp.data(), nneg);
            if (npos > 1) sort_vitems(ws_.pos.data(), ws_.tmp.data(), npos);
        }
        // Node extremes over the nonzeros plus the implicit zeros, if any.
        const float lo = nneg ? ws_.neg[0].v : (nz > 0 ? 0.f : ws_.pos[0].v);
        const float hi = npos ? ws_.pos[std::size_t(npos - 1)].v : (nz > 0 ? 0.f : ws_.neg[std::size_t(nneg - 1)].v);
        if (hi <= lo + ds_.tolerance()) return false;

        if (node_sums_ && ds_.outputs <= kRegisterOutputs) {
            switch (ds_.outputs) {
                case 1: scan_sparse_order_free<1>(f, m, wt, best); break;
                case 2: scan_sparse_order_free<2>(f, m, wt, best); break;
                case 3: scan_sparse_order_free<3>(f, m, wt, best); break;
                default: scan_sparse_order_free<0>(f, m, wt, best); break;
            }
            return true;
        }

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
        if (packed_reg_) {
            double t0 = 0., sq = 0., wt = 0.;
            for (int i = 0; i < m; ++i) {
                const double w = double(s[i].y);
                const double y = s[i].w;
                const double wy = w * y;
                t0 += wy;
                sq = std::fma(wy, y, sq);
                wt += w;
            }
            t[0] = t0;
            sq_total_ = sq;
            return wt;
        }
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
        if (packed_reg_) {
            for (int i = a; i < b; ++i) {
                const double w = double(s[i].y);
                const double y = s[i].w;
                sq = std::fma(w * y, y, sq);
            }
            return sq;
        }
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
        if (packed_reg_) {
            const double w = double(s.y);
            l[0] = std::fma(w, s.w, l[0]);
            wl += w;
            return;
        }
        const double* __restrict yr = ds_.target + std::size_t(s.row) * std::size_t(ds_.outputs);
        for (int o = 0; o < ds_.outputs; ++o) l[o] = std::fma(s.w, yr[o], l[o]);
        wl += s.w;
    }

    inline void sub_target(const Sample& s, double* __restrict l, double& wl) const noexcept {
        if (packed_reg_) {
            const double w = double(s.y);
            l[0] = std::fma(-w, s.w, l[0]);
            wl -= w;
            return;
        }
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

    // Replay sklearn's unstable sort in draw order. Only tied runs need
    // reordering, so use the presorted list for the other subranges.
    void order_tied_list(int f, const Sample* s, const VItem* seg, int m) {
        const float* __restrict col = ds_.col(f);
        if (int(ws_.items.size()) < m) ws_.items.resize(std::size_t(m));
        if (int(ws_.ties.size()) < m) ws_.ties.resize(std::size_t(m));
        VItem* __restrict items = ws_.items.data();
        if (pending_list_ >= 0) {
            const VItem* __restrict prev =
                ws_.lists.data() + std::size_t(pending_list_) * std::size_t(list_n_) + node_begin_;
            for (int i = 0; i < m; ++i) {
                const std::int32_t r = prev[i].pos;
                items[i] = {col[r], r};
            }
        } else if (pending_list_ == -2) {
            const VItem* __restrict prev = ws_.tied_items.data();
            for (int i = 0; i < m; ++i) {
                const std::int32_t r = prev[i].pos;
                items[i] = {col[r], r};
            }
        } else {
            for (int i = 0; i < m; ++i) {
                const std::int32_t r = s[i].row;
                items[i] = {col[r], r};
            }
        }
        std::int32_t* __restrict ties = ws_.ties.data();
        ties[0] = 0;
        for (int k = 1; k < m; ++k) ties[k] = ties[k - 1] + (seg[k].v == seg[k - 1].v ? 1 : 0);
        // Pass seg directly as TieIndex::sorted (same {v, row} payload; tie-free subranges copy verbatim!).
        sksort::simultaneous_sort_ties(items, m, sksort::TieIndex{seg, ties}, p_.legacy_splitter, &ws_.sort_scratch);
    }

    bool evaluate_tied_list(int f, Sample* __restrict s, const VItem* __restrict seg, int m, double wt, Best& best) {
        order_tied_list(f, s, seg, m);
        ws_.items.swap(ws_.tied_items);
        pending_list_ = -2;
        const VItem* __restrict sorted_items = ws_.tied_items.data();
        if (sorted_items[m - 1].v <= sorted_items[0].v + ds_.tolerance()) return false;
        switch (ds_.outputs) {
        case 1: return scan_list<1>(f, sorted_items, m, wt, best);
        case 2: return scan_list<2>(f, sorted_items, m, wt, best);
        case 3: return scan_list<3>(f, sorted_items, m, wt, best);
        default:
            if (ds_.outputs <= 8) return scan_list<0>(f, sorted_items, m, wt, best);
        }
        settle_order(s, m);
        if (int(ws_.items.size()) < m) ws_.items.resize(std::size_t(m));
        VItem* __restrict it2 = ws_.items.data();
        for (int i = 0; i < m; ++i) it2[i] = {sorted_items[i].v, std::int32_t(i)};
        return faithful_scan(f, s, m, m, 0, wt, best);
    }

    // Distinct values have exactly one ascending order, which any sort
    // finds. Replay the introsort only for subarrays with equal values
    // (including -0.0 and +0.0).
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
        if (int(ws_.tmp.size()) < n) ws_.tmp.resize(std::size_t(n));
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
            const SpListNode* __restrict nodes = ws_.list_nodes.data();
            for (std::int32_t e = ws_.list_head[std::size_t(f)]; e >= 0; ) {
                const SpListNode nd = nodes[e];
                e = nd.next;
                const int i = ws_.slot[nd.pos] - begin;
                const int dest = nd.v < 0.f ? neg++ : --pos;
                swap_sparse(s, begin, i, dest);
                ws_.items[dest] = {nd.v, dest};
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

    // Register-accumulating exact scan for order-keeping sparse regression.
    // Bit-for-bit identical to the generic update_faithful + consider loop.
    template <int K>
    void scan_sparse_fast(int f, const Sample* __restrict s, const VItem* __restrict items, int m,
                          int neg, int pos, double wt, Best& best) noexcept {
        constexpr int kMax = kRegisterOutputs;
        const int outs = K ? K : ds_.outputs;
        const double* __restrict y = ds_.target;
        const float tol = ds_.tolerance();
        const int min_leaf = p_.min_leaf;
        const double mwl = p_.min_weight_leaf;
        const bool packed = (K == 1) && packed_reg_;
        double total[kMax], sl[kMax];
        for (int o = 0; o < outs; ++o) {
            total[o] = ws_.t[std::size_t(o)];
            sl[o] = 0.;
        }
        double wl = 0., best_proxy = best.proxy;
        int prev = 0, best_i = -1;
        for (int i = 1; i < m; ++i) {
            if (i > neg && i < pos) i = pos;
            if (i == m) break;
            if (items[i].v <= items[i - 1].v + tol) continue;
            if (i < min_leaf) continue;
            if (m - i < min_leaf) break;
            if (i - prev <= m - i) {
                if (packed) {
                    for (int k = prev; k < i; ++k) {
                        const double w = double(s[k].y);
                        sl[0] = std::fma(w, s[k].w, sl[0]);
                        wl += w;
                    }
                } else {
                    for (int k = prev; k < i; ++k) {
                        const double w = s[k].w;
                        const double* __restrict yr = y + std::size_t(s[k].row) * std::size_t(outs);
                        for (int o = 0; o < outs; ++o) sl[o] = std::fma(w, yr[o], sl[o]);
                        wl += w;
                    }
                }
            } else {
                for (int o = 0; o < outs; ++o) sl[o] = total[o];
                wl = wt;
                if (packed) {
                    for (int k = m - 1; k >= i; --k) {
                        const double w = double(s[k].y);
                        sl[0] = std::fma(-w, s[k].w, sl[0]);
                        wl -= w;
                    }
                } else {
                    for (int k = m - 1; k >= i; --k) {
                        const double w = s[k].w;
                        const double* __restrict yr = y + std::size_t(s[k].row) * std::size_t(outs);
                        for (int o = 0; o < outs; ++o) sl[o] = std::fma(-w, yr[o], sl[o]);
                        wl -= w;
                    }
                }
            }
            prev = i;
            const double wr = wt - wl;
            if (wl < mwl || wr < mwl) continue;
            const double sc = Criterion::mse_proxy(sl, total, wl, wr, outs, ds_.exact_parity);
            if (sc > best_proxy) {
                best_proxy = sc;
                best_i = i;
            }
        }
        if (best_i >= 0) {
            best.proxy = best_proxy;
            best.feature = f;
            best.threshold = double(items[best_i - 1].v) / 2. + double(items[best_i].v) / 2.;
            best.missing_left = best_i > m - best_i;
            best.n_left = best_i;
            best.n_missing = 0;
        }
    }

    bool evaluate_sparse_ordered(int f, Sample* s, int m, double wt, int begin, Best& best) {
        const auto [neg, pos] = extract_sparse_ordered(f, s, m, begin);
        if (!neg && pos == m) return false;
        VItem* items = ws_.items.data();
        Sample* scratch = ws_.bank[1].data();
        const bool ties_likely = !ds_.sparse_ties_likely.empty() && ds_.sparse_ties_likely[std::size_t(f)] != 0;
        auto sort_range = [&](int a, int b) {
            if (b - a < 2) return;
            sksort::simultaneous_sort(items + a, b - a, p_.legacy_splitter, ties_likely, &ws_.sort_scratch);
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
        if (reg_ && ds_.outputs <= kRegisterOutputs) {
            switch (ds_.outputs) {
                case 1: scan_sparse_fast<1>(f, s, items, m, neg, pos, wt, best); break;
                case 2: scan_sparse_fast<2>(f, s, items, m, neg, pos, wt, best); break;
                case 3: scan_sparse_fast<3>(f, s, items, m, neg, pos, wt, best); break;
                default: scan_sparse_fast<0>(f, s, items, m, neg, pos, wt, best); break;
            }
            return true;
        }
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
            if (packed_reg_) {
                double sm0 = 0.;
                for (int i = nn; i < m; ++i) {
                    const double w = double(s[i].y);
                    sm0 += w * s[i].w;
                    wm += w;
                }
                ws_.m[0] = sm0;
                return wm;
            }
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
            if (ds_.order_free && !p_.legacy_splitter && ds_.outputs <= 8) {
                pending_list_ = f;
                switch (ds_.outputs) {
                case 1: return scan_list_missing_order_free<1>(f, seg, m, wt, best);
                case 2: return scan_list_missing_order_free<2>(f, seg, m, wt, best);
                case 3: return scan_list_missing_order_free<3>(f, seg, m, wt, best);
                default: return scan_list_missing_order_free<0>(f, seg, m, wt, best);
                }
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
            // sklearn pairs missing prefix rows in ascending order with
            // non-missing tail rows in descending order. We only need to
            // write the tail since the presorted list replaces the prefix.
            int nn = m;
            while (nn > 0 && std::isnan(seg[nn - 1].v)) --nn;
            if (nn == 0) return false;
            n_missing = m - nn;
            int head = 0;
            for (int tail = m - 1; tail >= nn; --tail) {
                if (std::isnan(col[s[tail].row])) continue;
                while (head < nn && !std::isnan(col[s[head].row])) ++head;
                if (head == nn) throw std::runtime_error("inconsistent presorted missing values");
                s[tail] = s[head++];
            }
            fill_from_list(f, s, items, nn);
            return faithful_scan(f, s, m, nn, n_missing, wt, best);
        }
        if (presort_ && ds_.listed[std::size_t(f)] && !ds_.order_free && m > 32) {
            const VItem* seg = ws_.lists.data() + std::size_t(f) * std::size_t(list_n_) + node_begin_;
            if (seg[m - 1].v == seg[m - 1].v) return evaluate_tied_list(f, s, seg, m, wt, best);
        }
        settle_order(s, m);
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
        const bool packed = (K == 1) && packed_reg_;
        double total[kMax];
        for (int o = 0; o < outs; ++o) total[o] = ws_.t[std::size_t(o)];
        double best_proxy = best.proxy;
        int best_p = -1, best_prev = 0, best_pass = 0;
        const int searches = n_missing ? 2 : 1;
        for (int pass = 0; pass < searches; ++pass) {
            const bool missing_left = pass == 1;
            const int off = missing_left ? n_missing : 0;
            // shift_missing_to_the_left: the missing block moves to the front.
            if (missing_left) {
                // The faithful presort path keeps its samples in bank zero.
                // Rotate with a bulk move and the unused bank as scratch.
                if (presort_ && m >= 32) {
                    Sample* tmp = ws_.bank[1].data();
                    std::memcpy(tmp, s + nn, n_missing * sizeof(Sample));
                    std::memmove(s + n_missing, s, nn * sizeof(Sample));
                    std::memcpy(s, tmp, n_missing * sizeof(Sample));
                } else {
                    std::rotate(s, s + nn, s + m);
                }
            }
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
                    if (packed) {
                        for (int k = pos; k < p; ++k) {
                            const double w = double(s[k].y);
                            sl[0] = std::fma(w, s[k].w, sl[0]);
                            wl += w;
                        }
                    } else {
                        for (int k = pos; k < p; ++k) {
                            const double w = s[k].w;
                            const double* __restrict yr = y + std::size_t(s[k].row) * std::size_t(outs);
                            for (int o = 0; o < outs; ++o) sl[o] = std::fma(w, yr[o], sl[o]);
                            wl += w;
                        }
                    }
                } else {
                    for (int o = 0; o < outs; ++o) sl[o] = total[o];
                    wl = wt;
                    if (packed) {
                        for (int k = m - 1; k >= p; --k) {
                            const double w = double(s[k].y);
                            sl[0] = std::fma(-w, s[k].w, sl[0]);
                            wl -= w;
                        }
                    } else {
                        for (int k = m - 1; k >= p; --k) {
                            const double w = s[k].w;
                            const double* __restrict yr = y + std::size_t(s[k].row) * std::size_t(outs);
                            for (int o = 0; o < outs; ++o) sl[o] = std::fma(-w, yr[o], sl[o]);
                            wl -= w;
                        }
                    }
                }
                pos = p;
                const double wr = wt - wl;
                if (wl < mwl || wr < mwl) continue;
                const double sc = Criterion::mse_proxy(sl, total, wl, wr, outs, ds_.exact_parity);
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
        const bool one_div = all_listed_ && ds_.approx_order() && !p_.legacy_splitter && ds_.outputs <= 8;
        if constexpr (K == 1) {
            const double tot0 = total[0];
            const double mu0 = tot0 / wt;
            double sl0 = 0.;
            if (ds_.order_free) {
                // Order-free presort scan: pure forward accumulation, no reverse-walk branch,
                // pre-multiplied w*y in TreeWY (or raw y for unit_w_).
                if (one_div) {
                    if (unit_w_) {
                        best_p = scan_centered(seg, m, wt, mu0, min_leaf, mwl, tol, best_proxy,
                            [y](int id) { return TreeWY{1., y[id]}; });
                    } else {
                        const TreeWY* __restrict twy = tree_wy_ptr_;
                        best_p = scan_centered(seg, m, wt, mu0, min_leaf, mwl, tol, best_proxy,
                            [twy](int id) { return twy[id]; });
                    }
                } else if (unit_w_) {
                    for (int p = 1; p < m; ++p) {
                        sl0 += y[seg[p - 1].pos];
                        wl += 1.;
                        if (seg[p].v <= seg[p - 1].v + tol) continue;
                        if (p < min_leaf) continue;
                        if (m - p < min_leaf) break;
                        const double wr = wt - wl;
                        if (wl < mwl) continue;
                        if (wr < mwl) break;
                        const double sr0 = tot0 - sl0;
                        const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
                        if (sc > best_proxy) {
                            best_proxy = sc;
                            best_p = p;
                        }
                    }
                } else {
                    const TreeWY* __restrict twy = tree_wy_ptr_;
                    for (int p = 1; p < m; ++p) {
                        const TreeWY e = twy[seg[p - 1].pos];
                        sl0 += e.y;  // pre-multiplied w * y
                        wl += e.w;
                        if (seg[p].v <= seg[p - 1].v + tol) continue;
                        if (p < min_leaf) continue;
                        if (m - p < min_leaf) break;
                        const double wr = wt - wl;
                        if (wl < mwl) continue;
                        if (wr < mwl) break;
                        const double sr0 = tot0 - sl0;
                        const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
                        if (sc > best_proxy) {
                            best_proxy = sc;
                            best_p = p;
                        }
                    }
                }
            } else {
                // Exact-parity scan_list<1> with formally proven centered MSE interval screen:
                // avoids >99% of fdivs while computing exact (sl0*sl0)/wl + (sr0*sr0)/wr on hits.
                const double base_p = (tot0 * tot0) / wt;
                const bool w_ge_1 = unit_w_ || packed_reg_;
                const bool wt_screen_ok = w_ge_1 && (wt < 1e100) && std::isfinite(base_p);
                auto calc_safe_gain = [&](double bp) noexcept -> double {
                    if (!wt_screen_ok || !(bp < 1e100)) return -1.;
                    const double g = (bp - base_p) - 1e-10 * (std::abs(bp) + std::abs(base_p) + 1.0);
                    return (g > 1e-100) ? (g / wt) : -1.;
                };
                double safe_gain = calc_safe_gain(best_proxy);
                const bool fast_bounds = (min_leaf == 1 && mwl == 0.);
                if (unit_w_) {
                    if (fast_bounds) {
                        for (int p = 0;;) {
                            ++p;
                            while (p < m && seg[p].v <= seg[p - 1].v + tol) ++p;
                            if (p >= m) break;
                            if (__builtin_expect(p == pos + 1, 1)) {
                                sl0 += y[seg[pos].pos];
                                wl += 1.;
                            } else if (p - pos <= m - p) {
                                for (int k = pos; k < p; ++k) sl0 += y[seg[k].pos];
                                wl += double(p - pos);
                            } else {
                                sl0 = tot0;
                                wl = wt;
                                for (int k = m - 1; k >= p; --k) sl0 -= y[seg[k].pos];
                                wl -= double(m - p);
                            }
                            pos = p;
                            const double wr = wt - wl;
                            if (__builtin_expect(safe_gain > 0., 1)) {
                                const double d0 = std::fma(-wl, mu0, sl0);
                                if (__builtin_expect(!(d0 * d0 <= safe_gain * (wl * wr)), 0)) {
                                    const double sr0 = tot0 - sl0;
                                    const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
                                    if (sc > best_proxy) {
                                        best_proxy = sc;
                                        best_p = p;
                                        safe_gain = calc_safe_gain(best_proxy);
                                    }
                                }
                            } else {
                                const double sr0 = tot0 - sl0;
                                const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
                                if (sc > best_proxy) {
                                    best_proxy = sc;
                                    best_p = p;
                                    safe_gain = calc_safe_gain(best_proxy);
                                }
                            }
                        }
                    } else {
                        for (int p = 0;;) {
                            ++p;
                            while (p < m && seg[p].v <= seg[p - 1].v + tol) ++p;
                            if (p >= m) break;
                            if (p < min_leaf) continue;
                            if (m - p < min_leaf) break;
                            if (__builtin_expect(p == pos + 1, 1)) {
                                sl0 += y[seg[pos].pos];
                                wl += 1.;
                            } else if (p - pos <= m - p) {
                                for (int k = pos; k < p; ++k) sl0 += y[seg[k].pos];
                                wl += double(p - pos);
                            } else {
                                sl0 = tot0;
                                wl = wt;
                                for (int k = m - 1; k >= p; --k) sl0 -= y[seg[k].pos];
                                wl -= double(m - p);
                            }
                            pos = p;
                            const double wr = wt - wl;
                            if (wl < mwl || wr < mwl) continue;
                            if (__builtin_expect(safe_gain > 0., 1)) {
                                const double d0 = std::fma(-wl, mu0, sl0);
                                if (__builtin_expect(!(d0 * d0 <= safe_gain * (wl * wr)), 0)) {
                                    const double sr0 = tot0 - sl0;
                                    const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
                                    if (sc > best_proxy) {
                                        best_proxy = sc;
                                        best_p = p;
                                        safe_gain = calc_safe_gain(best_proxy);
                                    }
                                }
                            } else {
                                const double sr0 = tot0 - sl0;
                                const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
                                if (sc > best_proxy) {
                                    best_proxy = sc;
                                    best_p = p;
                                    safe_gain = calc_safe_gain(best_proxy);
                                }
                            }
                        }
                    }
                } else {
                    const TreeWY* __restrict twy = tree_wy_ptr_;
                    if (fast_bounds) {
                        for (int p = 0;;) {
                            ++p;
                            while (p < m && seg[p].v <= seg[p - 1].v + tol) ++p;
                            if (p >= m) break;
                            if (__builtin_expect(p == pos + 1, 1)) {
                                const TreeWY e = twy[seg[pos].pos];
                                sl0 = std::fma(e.w, e.y, sl0);
                                wl += e.w;
                            } else if (p - pos <= m - p) {
                                for (int k = pos; k < p; ++k) {
                                    const TreeWY e = twy[seg[k].pos];
                                    sl0 = std::fma(e.w, e.y, sl0);
                                    wl += e.w;
                                }
                            } else {
                                sl0 = tot0;
                                wl = wt;
                                for (int k = m - 1; k >= p; --k) {
                                    const TreeWY e = twy[seg[k].pos];
                                    sl0 = std::fma(-e.w, e.y, sl0);
                                    wl -= e.w;
                                }
                            }
                            pos = p;
                            const double wr = wt - wl;
                            if (__builtin_expect(safe_gain > 0., 1)) {
                                const double d0 = std::fma(-wl, mu0, sl0);
                                if (__builtin_expect(!(d0 * d0 <= safe_gain * (wl * wr)), 0)) {
                                    const double sr0 = tot0 - sl0;
                                    const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
                                    if (sc > best_proxy) {
                                        best_proxy = sc;
                                        best_p = p;
                                        safe_gain = calc_safe_gain(best_proxy);
                                    }
                                }
                            } else {
                                const double sr0 = tot0 - sl0;
                                const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
                                if (sc > best_proxy) {
                                    best_proxy = sc;
                                    best_p = p;
                                    safe_gain = calc_safe_gain(best_proxy);
                                }
                            }
                        }
                    } else {
                        for (int p = 0;;) {
                            ++p;
                            while (p < m && seg[p].v <= seg[p - 1].v + tol) ++p;
                            if (p >= m) break;
                            if (p < min_leaf) continue;
                            if (m - p < min_leaf) break;
                            if (__builtin_expect(p == pos + 1, 1)) {
                                const TreeWY e = twy[seg[pos].pos];
                                sl0 = std::fma(e.w, e.y, sl0);
                                wl += e.w;
                            } else if (p - pos <= m - p) {
                                for (int k = pos; k < p; ++k) {
                                    const TreeWY e = twy[seg[k].pos];
                                    sl0 = std::fma(e.w, e.y, sl0);
                                    wl += e.w;
                                }
                            } else {
                                sl0 = tot0;
                                wl = wt;
                                for (int k = m - 1; k >= p; --k) {
                                    const TreeWY e = twy[seg[k].pos];
                                    sl0 = std::fma(-e.w, e.y, sl0);
                                    wl -= e.w;
                                }
                            }
                            pos = p;
                            const double wr = wt - wl;
                            if (wl < mwl || wr < mwl) continue;
                            if (__builtin_expect(safe_gain > 0., 1)) {
                                const double d0 = std::fma(-wl, mu0, sl0);
                                if (__builtin_expect(!(d0 * d0 <= safe_gain * (wl * wr)), 0)) {
                                    const double sr0 = tot0 - sl0;
                                    const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
                                    if (sc > best_proxy) {
                                        best_proxy = sc;
                                        best_p = p;
                                        safe_gain = calc_safe_gain(best_proxy);
                                    }
                                }
                            } else {
                                const double sr0 = tot0 - sl0;
                                const double sc = (sl0 * sl0) / wl + (sr0 * sr0) / wr;
                                if (sc > best_proxy) {
                                    best_proxy = sc;
                                    best_p = p;
                                    safe_gain = calc_safe_gain(best_proxy);
                                }
                            }
                        }
                    }
                }
            }
        } else {
            const int st = outs + 1;
            const double* __restrict mo = tree_wy_mo_ptr_;
            if (ds_.order_free) {
                if (one_div) {
                    double mu[kMax];
                    for (int o = 0; o < outs; ++o) mu[o] = total[o] / wt;
                    for (int p = 1; p < m; ++p) {
                        const double* __restrict e = mo + std::size_t(seg[p - 1].pos) * std::size_t(st);
                        wl += e[0];
                        for (int o = 0; o < outs; ++o) sl[o] += e[1 + o];
                        if (seg[p].v <= seg[p - 1].v + tol) continue;
                        if (p < min_leaf) continue;
                        if (m - p < min_leaf) break;
                        const double wr = wt - wl;
                        if (wl < mwl) continue;
                        if (wr < mwl) break;
                        double pl = 0.;
                        for (int o = 0; o < outs; ++o) {
                            const double dv = std::fma(-wl, mu[o], sl[o]);
                            pl = std::fma(dv, dv, pl);
                        }
                        const double den = wl * wr;
                        if (__builtin_expect(pl > best_proxy * den, 0)) {
                            const double sc = pl / den;
                            if (sc > best_proxy) {
                                best_proxy = sc;
                                best_p = p;
                            }
                        }
                    }
                } else {
                    for (int p = 1; p < m; ++p) {
                        const double* __restrict e = mo + std::size_t(seg[p - 1].pos) * std::size_t(st);
                        wl += e[0];
                        for (int o = 0; o < outs; ++o) sl[o] += e[1 + o];
                        if (seg[p].v <= seg[p - 1].v + tol) continue;
                        if (p < min_leaf) continue;
                        if (m - p < min_leaf) break;
                        const double wr = wt - wl;
                        if (wl < mwl) continue;
                        if (wr < mwl) break;
                        const double sc = Criterion::mse_proxy(sl, total, wl, wr, outs, ds_.exact_parity);
                        if (sc > best_proxy) {
                            best_proxy = sc;
                            best_p = p;
                        }
                    }
                }
            } else {
                for (int p = 0;;) {
                    ++p;
                    while (p < m && seg[p].v <= seg[p - 1].v + tol) ++p;
                    if (p >= m) break;
                    if (p < min_leaf) continue;
                    if (m - p < min_leaf) break;
                    if (__builtin_expect(p == pos + 1, 1)) {
                        const double* __restrict e = mo + std::size_t(seg[pos].pos) * std::size_t(st);
                        const double wk = e[0];
                        for (int o = 0; o < outs; ++o) sl[o] = std::fma(wk, e[1 + o], sl[o]);
                        wl += wk;
                    } else if (p - pos <= m - p) {
                        for (int k = pos; k < p; ++k) {
                            const double* __restrict e = mo + std::size_t(seg[k].pos) * std::size_t(st);
                            const double wk = e[0];
                            for (int o = 0; o < outs; ++o) sl[o] = std::fma(wk, e[1 + o], sl[o]);
                            wl += wk;
                        }
                    } else {
                        for (int o = 0; o < outs; ++o) sl[o] = total[o];
                        wl = wt;
                        for (int k = m - 1; k >= p; --k) {
                            const double* __restrict e = mo + std::size_t(seg[k].pos) * std::size_t(st);
                            const double wk = e[0];
                            for (int o = 0; o < outs; ++o) sl[o] = std::fma(-wk, e[1 + o], sl[o]);
                            wl -= wk;
                        }
                    }
                    pos = p;
                    const double wr = wt - wl;
                    if (wl < mwl || wr < mwl) continue;
                    const double sc = Criterion::mse_proxy(sl, total, wl, wr, outs, ds_.exact_parity);
                    if (sc > best_proxy) {
                        best_proxy = sc;
                        best_p = p;
                    }
                }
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

    // Single-pass dual-direction missing-value scan directly on presorted list (order_free, !legacy_splitter).
    // Evaluates missing-right (pass 0) + missing-left (pass 1) + missing-only in ONE forward pass with zero copies.
    template <int K>
    bool scan_list_missing_order_free(int f, const VItem* __restrict seg, int m, double wt, Best& best) noexcept {
        constexpr int kMax = 8;
        const int outs = K ? K : ds_.outputs;
        int nn = m;
        while (nn > 0 && seg[nn - 1].v != seg[nn - 1].v) --nn;
        if (nn == 0) return false;
        const int nm = m - nn;
        const float tol = ds_.tolerance();
        const int min_leaf = p_.min_leaf;
        const double mwl = p_.min_weight_leaf;

        double total[kMax], sm[kMax];
        for (int o = 0; o < outs; ++o) {
            total[o] = ws_.t[std::size_t(o)];
            sm[o] = 0.;
        }
        double wm = 0.;
        double p0_best = best.proxy, p1_best = best.proxy;
        int p0_k = -1, p1_k = -1;

        const bool one_div = all_listed_ && ds_.approx_order() && !p_.legacy_splitter && ds_.outputs <= 8;
        if constexpr (K == 1) {
            const double tot0 = total[0], mu0 = tot0 / wt;
            double sm0 = 0., sl0 = 0., wl_fin = 0.;
            if (one_div) {
                if (unit_w_) {
                    const double* __restrict y = ds_.target;
                    for (int k = nn; k < m; ++k) sm0 += y[seg[k].pos];
                    wm = double(nm);
                    for (int k = 1; k < nn; ++k) {
                        sl0 += y[seg[k - 1].pos];
                        wl_fin += 1.;
                        if (seg[k].v <= seg[k - 1].v + tol) continue;
                        if (k >= min_leaf && m - k >= min_leaf) {
                            const double wr0 = wt - wl_fin;
                            if (wl_fin >= mwl && wr0 >= mwl) {
                                const double d0 = std::fma(-wl_fin, mu0, sl0);
                                const double num0 = d0 * d0, den0 = wl_fin * wr0;
                                if (__builtin_expect(num0 > p0_best * den0, 0)) {
                                    const double sc0 = num0 / den0;
                                    if (sc0 > p0_best) { p0_best = sc0; p0_k = k; }
                                }
                            }
                        }
                        const int nl1 = k + nm;
                        if (nl1 >= min_leaf && m - nl1 >= min_leaf) {
                            const double wl1 = wl_fin + wm, wr1 = wt - wl1;
                            if (wl1 >= mwl && wr1 >= mwl) {
                                const double d1 = std::fma(-wl1, mu0, sl0 + sm0);
                                const double num1 = d1 * d1, den1 = wl1 * wr1;
                                if (__builtin_expect(num1 > p1_best * den1, 0)) {
                                    const double sc1 = num1 / den1;
                                    if (sc1 > p1_best) { p1_best = sc1; p1_k = k; }
                                }
                            }
                        }
                    }
                } else {
                    const TreeWY* __restrict twy = tree_wy_ptr_;
                    for (int k = nn; k < m; ++k) {
                        const TreeWY e = twy[seg[k].pos];
                        sm0 += e.y; wm += e.w;
                    }
                    for (int k = 1; k < nn; ++k) {
                        const TreeWY e = twy[seg[k - 1].pos];
                        sl0 += e.y; wl_fin += e.w;
                        if (seg[k].v <= seg[k - 1].v + tol) continue;
                        if (k >= min_leaf && m - k >= min_leaf) {
                            const double wr0 = wt - wl_fin;
                            if (wl_fin >= mwl && wr0 >= mwl) {
                                const double d0 = std::fma(-wl_fin, mu0, sl0);
                                const double num0 = d0 * d0, den0 = wl_fin * wr0;
                                if (__builtin_expect(num0 > p0_best * den0, 0)) {
                                    const double sc0 = num0 / den0;
                                    if (sc0 > p0_best) { p0_best = sc0; p0_k = k; }
                                }
                            }
                        }
                        const int nl1 = k + nm;
                        if (nl1 >= min_leaf && m - nl1 >= min_leaf) {
                            const double wl1 = wl_fin + wm, wr1 = wt - wl1;
                            if (wl1 >= mwl && wr1 >= mwl) {
                                const double d1 = std::fma(-wl1, mu0, sl0 + sm0);
                                const double num1 = d1 * d1, den1 = wl1 * wr1;
                                if (__builtin_expect(num1 > p1_best * den1, 0)) {
                                    const double sc1 = num1 / den1;
                                    if (sc1 > p1_best) { p1_best = sc1; p1_k = k; }
                                }
                            }
                        }
                    }
                }
                if (nn >= min_leaf && nm >= min_leaf) {
                    const double wl_mo = wt - wm;
                    if (wl_mo >= mwl && wm >= mwl) {
                        const double dm = std::fma(-wm, mu0, sm0);
                        const double sc_mo = (dm * dm) / (wl_mo * wm);
                        if (sc_mo > p0_best) { p0_best = sc_mo; p0_k = nn; }
                    }
                }
            } else {
                if (unit_w_) {
                    const double* __restrict y = ds_.target;
                    for (int k = nn; k < m; ++k) sm0 += y[seg[k].pos];
                    wm = double(nm);
                    for (int k = 1; k < nn; ++k) {
                        sl0 += y[seg[k - 1].pos];
                        wl_fin += 1.;
                        if (seg[k].v <= seg[k - 1].v + tol) continue;
                        if (k >= min_leaf && m - k >= min_leaf) {
                            const double wr0 = wt - wl_fin;
                            if (wl_fin >= mwl && wr0 >= mwl) {
                                const double sr0 = tot0 - sl0;
                                const double sc0 = (sl0 * sl0) / wl_fin + (sr0 * sr0) / wr0;
                                if (sc0 > p0_best) { p0_best = sc0; p0_k = k; }
                            }
                        }
                        const int nl1 = k + nm;
                        if (nl1 >= min_leaf && m - nl1 >= min_leaf) {
                            const double wl1 = wl_fin + wm, wr1 = wt - wl1;
                            if (wl1 >= mwl && wr1 >= mwl) {
                                const double sl1 = sl0 + sm0, sr1 = tot0 - sl1;
                                const double sc1 = (sl1 * sl1) / wl1 + (sr1 * sr1) / wr1;
                                if (sc1 > p1_best) { p1_best = sc1; p1_k = k; }
                            }
                        }
                    }
                } else {
                    const TreeWY* __restrict twy = tree_wy_ptr_;
                    for (int k = nn; k < m; ++k) {
                        const TreeWY e = twy[seg[k].pos];
                        sm0 += e.y;
                        wm += e.w;
                    }
                    for (int k = 1; k < nn; ++k) {
                        const TreeWY e = twy[seg[k - 1].pos];
                        sl0 += e.y;
                        wl_fin += e.w;
                        if (seg[k].v <= seg[k - 1].v + tol) continue;
                        if (k >= min_leaf && m - k >= min_leaf) {
                            const double wr0 = wt - wl_fin;
                            if (wl_fin >= mwl && wr0 >= mwl) {
                                const double sr0 = tot0 - sl0;
                                const double sc0 = (sl0 * sl0) / wl_fin + (sr0 * sr0) / wr0;
                                if (sc0 > p0_best) { p0_best = sc0; p0_k = k; }
                            }
                        }
                        const int nl1 = k + nm;
                        if (nl1 >= min_leaf && m - nl1 >= min_leaf) {
                            const double wl1 = wl_fin + wm, wr1 = wt - wl1;
                            if (wl1 >= mwl && wr1 >= mwl) {
                                const double sl1 = sl0 + sm0, sr1 = tot0 - sl1;
                                const double sc1 = (sl1 * sl1) / wl1 + (sr1 * sr1) / wr1;
                                if (sc1 > p1_best) { p1_best = sc1; p1_k = k; }
                            }
                        }
                    }
                }
                if (nn >= min_leaf && nm >= min_leaf) {
                    const double wl_mo = wt - wm;
                    if (wl_mo >= mwl && wm >= mwl) {
                        const double sl_mo = tot0 - sm0;
                        const double sc_mo = (sl_mo * sl_mo) / wl_mo + (sm0 * sm0) / wm;
                        if (sc_mo > p0_best) { p0_best = sc_mo; p0_k = nn; }
                    }
                }
            }
        } else {
            const int st = outs + 1;
            const double* __restrict mo = tree_wy_mo_ptr_;
            double mu[kMax];
            for (int o = 0; o < outs; ++o) mu[o] = total[o] / wt;
            for (int k = nn; k < m; ++k) {
                const double* __restrict e = mo + std::size_t(seg[k].pos) * std::size_t(st);
                wm += e[0];
                for (int o = 0; o < outs; ++o) sm[o] += e[1 + o];
            }
            double sl_fin[kMax] = {};
            double wl_fin = 0.;
            for (int k = 1; k < nn; ++k) {
                const double* __restrict e = mo + std::size_t(seg[k - 1].pos) * std::size_t(st);
                wl_fin += e[0];
                for (int o = 0; o < outs; ++o) sl_fin[o] += e[1 + o];
                if (seg[k].v <= seg[k - 1].v + tol) continue;
                if (k >= min_leaf && m - k >= min_leaf) {
                    const double wr0 = wt - wl_fin;
                    if (wl_fin >= mwl && wr0 >= mwl) {
                        if (one_div) {
                            double pl = 0.;
                            for (int o = 0; o < outs; ++o) {
                                const double dv = std::fma(-wl_fin, mu[o], sl_fin[o]);
                                pl = std::fma(dv, dv, pl);
                            }
                            const double den0 = wl_fin * wr0;
                            if (__builtin_expect(pl > p0_best * den0, 0)) {
                                const double sc0 = pl / den0;
                                if (sc0 > p0_best) { p0_best = sc0; p0_k = k; }
                            }
                        } else {
                            double pl = 0., pr = 0.;
                            for (int o = 0; o < outs; ++o) {
                                const double sr = total[o] - sl_fin[o];
                                pl = std::fma(sl_fin[o], sl_fin[o], pl);
                                pr = std::fma(sr, sr, pr);
                            }
                            const double sc0 = pl / wl_fin + pr / wr0;
                            if (sc0 > p0_best) { p0_best = sc0; p0_k = k; }
                        }
                    }
                }
                const int nl1 = k + nm;
                if (nl1 >= min_leaf && m - nl1 >= min_leaf) {
                    const double wl1 = wl_fin + wm, wr1 = wt - wl1;
                    if (wl1 >= mwl && wr1 >= mwl) {
                        if (one_div) {
                            double pl = 0.;
                            for (int o = 0; o < outs; ++o) {
                                const double dv = std::fma(-wl1, mu[o], sl_fin[o] + sm[o]);
                                pl = std::fma(dv, dv, pl);
                            }
                            const double den1 = wl1 * wr1;
                            if (__builtin_expect(pl > p1_best * den1, 0)) {
                                const double sc1 = pl / den1;
                                if (sc1 > p1_best) { p1_best = sc1; p1_k = k; }
                            }
                        } else {
                            double pl = 0., pr = 0.;
                            for (int o = 0; o < outs; ++o) {
                                const double sl1 = sl_fin[o] + sm[o];
                                const double sr1 = total[o] - sl1;
                                pl = std::fma(sl1, sl1, pl);
                                pr = std::fma(sr1, sr1, pr);
                            }
                            const double sc1 = pl / wl1 + pr / wr1;
                            if (sc1 > p1_best) { p1_best = sc1; p1_k = k; }
                        }
                    }
                }
            }
            if (nn >= min_leaf && nm >= min_leaf) {
                const double wl_mo = wt - wm;
                if (wl_mo >= mwl && wm >= mwl) {
                    double sc_mo;
                    if (one_div) {
                        double pl = 0.;
                        for (int o = 0; o < outs; ++o) {
                            const double dv = std::fma(-wm, mu[o], sm[o]);
                            pl = std::fma(dv, dv, pl);
                        }
                        sc_mo = pl / (wl_mo * wm);
                    } else {
                        double pl = 0., pr = 0.;
                        for (int o = 0; o < outs; ++o) {
                            const double sl_mo = total[o] - sm[o];
                            pl = std::fma(sl_mo, sl_mo, pl);
                            pr = std::fma(sm[o], sm[o], pr);
                        }
                        sc_mo = pl / wl_mo + pr / wm;
                    }
                    if (sc_mo > p0_best) { p0_best = sc_mo; p0_k = nn; }
                }
            }
        }

        // Apply pass 0 (missing right) first, then pass 1 (missing left) strictly greater — exact sklearn tie order.
        if (p0_k >= 0 && p0_best > best.proxy) {
            best.proxy = p0_best;
            best.feature = f;
            best.threshold = (p0_k == nn) ? std::numeric_limits<double>::infinity()
                                          : double(seg[p0_k - 1].v) / 2. + double(seg[p0_k].v) / 2.;
            best.missing_left = false;
            best.n_left = p0_k;
            best.n_missing = nm;
        }
        if (p1_k >= 0 && p1_best > best.proxy) {
            best.proxy = p1_best;
            best.feature = f;
            best.threshold = double(seg[p1_k - 1].v) / 2. + double(seg[p1_k].v) / 2.;
            best.missing_left = true;
            best.n_left = p1_k + nm;
            best.n_missing = nm;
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
    // built from its closed form (gathered_partition).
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
