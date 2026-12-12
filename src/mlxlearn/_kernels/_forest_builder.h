// Shared exact dense CART random forest engine for Apple Silicon CPU and Metal.
//
// Builds a single read-only ForestDataset (blocked finite check, column-major
// float32 copy, exact 1-byte unique/quantile binning where every quantile bin
// boundary strictly exceeds CART's 1e-7f feature tolerance), then trains exact
// CART trees with:
//   - Bit-exact NumPy legacy RandomState MT19937 bootstrap & seed generation
//   - Exact scikit-learn xorshift32 max_features sampling and constant tracking
//   - Two-stage multi-feature exact quantile-bin screening + exact coupled
//     alpha/beta convexity upper bounds + exact bin refinement
//   - Fast paths for constant, binary (2-value), exact-binned (<=256 unique),
//     and small L1D-resident nodes
//   - Both exact integer-weight (bootstrap multiplicities / uniform) and native
//     float64-weight builders.
#pragma once
#include "_tree_builder.h"
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#pragma GCC visibility push(hidden)
namespace mlx_forest {

using mlx_radius::Buffer;
using mlx_radius::DType;
using mlx_radius::InputError;
using mlx_radius::RawVector;
using mlx_radius::get_buffer;
using mlx_radius::parallel_for;
using mlx_radius::raise_exception;

using mlx_tree::Entry;
using mlx_tree::Index;
using mlx_tree::Node;
using mlx_tree::bit_width_u32;
using mlx_tree::eps;
using mlx_tree::feature_tolerance;
using mlx_tree::float_radix_key;
using mlx_tree::gini;

// Splitter draws use sklearn's xorshift generator. Keep all 32 state bits
// between draws and mask only the result used for a feature or threshold.
inline unsigned forest_draw(unsigned& seed) noexcept {
    if (!seed) seed = 1u;
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return seed & 0x7fffffffu;
}

// ---------------------------------------------------------------------------
// Bit-exact NumPy legacy RandomState (MT19937) for bootstrap & tree seeding
// ---------------------------------------------------------------------------

struct MT19937 {
    static constexpr int N = 624;
    static constexpr int M = 397;
    std::uint32_t mt[N];
    int idx = N;

    explicit MT19937(std::uint32_t seed) noexcept {
        mt[0] = seed;
        for (int i = 1; i < N; ++i) {
            mt[i] = 1812433253u * (mt[i - 1] ^ (mt[i - 1] >> 30)) + std::uint32_t(i);
        }
        idx = N;
    }

    inline std::uint32_t next_u32() noexcept {
        if (idx >= N) twist();
        std::uint32_t y = mt[idx++];
        y ^= (y >> 11);
        y ^= (y << 7) & 0x9d2c5680u;
        y ^= (y << 15) & 0xefc60000u;
        y ^= (y >> 18);
        return y;
    }

    // Exact match with NumPy RandomState.randint(0, high) for 1 <= high <= 2^31 - 1.
    inline std::uint32_t randint(std::uint32_t high) noexcept {
        if (high <= 1u) return 0u;
        const std::uint32_t rng = high - 1u;
        const std::uint32_t mask = (bit_width_u32(rng) == 32u)
            ? 0xffffffffu
            : ((std::uint32_t(1) << bit_width_u32(rng)) - 1u);
        for (;;) {
            const std::uint32_t val = next_u32() & mask;
            if (val <= rng) return val;
        }
    }

    // Exact match with NumPy RandomState.random_sample() in [0, 1).
    inline double random_sample() noexcept {
        const std::uint32_t a = next_u32() >> 5;
        const std::uint32_t b = next_u32() >> 6;
        return (double(a) * 67108864.0 + double(b)) / 9007199254740992.0;
    }

private:
    void twist() noexcept {
        constexpr std::uint32_t upper = 0x80000000u;
        constexpr std::uint32_t lower = 0x7fffffffu;
        constexpr std::uint32_t mag01[2] = {0u, 0x9908b0dfu};
        int kk = 0;
        for (; kk < N - M; ++kk) {
            const std::uint32_t y = (mt[kk] & upper) | (mt[kk + 1] & lower);
            mt[kk] = mt[kk + M] ^ (y >> 1) ^ mag01[y & 1u];
        }
        for (; kk < N - 1; ++kk) {
            const std::uint32_t y = (mt[kk] & upper) | (mt[kk + 1] & lower);
            mt[kk] = mt[kk + (M - N)] ^ (y >> 1) ^ mag01[y & 1u];
        }
        const std::uint32_t y = (mt[N - 1] & upper) | (mt[0] & lower);
        mt[N - 1] = mt[M - 1] ^ (y >> 1) ^ mag01[y & 1u];
        idx = 0;
    }
};

// ---------------------------------------------------------------------------
// Shared ForestDataset: finite-checked column-major X + 1-byte exact/quantile bins
// ---------------------------------------------------------------------------

enum class FeatKind : std::uint8_t {
    Constant = 0,       // max - min <= feature_tolerance globally
    Binary = 1,         // exactly 2 distinct float32 values with gap > feature_tolerance
    ExactBinned = 2,    // 2..256 exact distinct float32 values (never needs refinement)
    QuantileBinned = 3, // >256 distinct values, <=256 quantile bins with gap > feature_tolerance
};

struct ForestDataset {
    float tolerance = feature_tolerance;  // zero for scikit-learn 1.7
    int rows = 0;
    int features = 0;
    int classes = 0;
    bool use_binning = false;
    bool has_quantile_features = false;

    RawVector<float> x_col;           // [features * rows] column-major float32
    RawVector<std::uint8_t> qbin;     // [features * rows] column-major bin index (when use_binning)
    std::vector<FeatKind> kind;       // [features]
    std::vector<int> n_bins;          // [features]
    std::vector<double> bin_thresh;   // [features] exact threshold for FeatKind::Binary
    std::vector<float> bin_min;       // [features * 256] exact value (ExactBinned) or global min
    std::vector<float> bin_max;       // [features * 256] global max
    std::vector<std::uint8_t> bin_const;  // [features * 256] 1 iff bin_max - bin_min <= tol
    std::vector<std::uint8_t> very_sparse; // [features] 1 iff ExactBinned with bin 0 >= 80% of rows
    std::vector<std::uint8_t> exact_sep;   // [features] 1 iff Binary or ExactBinned with all gaps > tol
    RawVector<std::uint32_t> csc_data;     // [(row << 8) | bin] for sparse ExactBinned columns
    std::vector<std::size_t> csc_off;      // [features + 1]
    std::vector<int> csc_nnz;              // [features] 0 if CSC disabled for column
    bool has_csc = false;

    const float* col_x(int f) const noexcept {
        return x_col.data() + std::size_t(f) * std::size_t(rows);
    }
    const std::uint8_t* col_q(int f) const noexcept {
        return qbin.data() + std::size_t(f) * std::size_t(rows);
    }

    void build(const float* x_row_major, int n_rows, int n_features, int n_classes,
               int workers, bool enable_binning = true) {
        rows = n_rows;
        features = n_features;
        classes = n_classes;
        use_binning = enable_binning && n_rows >= 64;
        has_quantile_features = false;

        const std::size_t n = std::size_t(n_rows);
        const std::size_t d = std::size_t(n_features);
        const std::size_t total_elems = n * d;
        x_col.resize(total_elems);

        // Phase 1: Cache-tiled 16x16 parallel transpose + finite check in one pass over X.
        constexpr std::size_t block_rows = 512;
        parallel_for((n + block_rows - 1) / block_rows, workers, double(total_elems) * 4.,
            [&](std::size_t block) {
                const std::size_t r0 = block * block_rows;
                const std::size_t r1 = std::min(r0 + block_rows, n);
                float tile[16][16];
                for (std::size_t r_base = r0; r_base < r1; r_base += 16u) {
                    const std::size_t rn = std::min<std::size_t>(16u, r1 - r_base);
                    std::size_t f0 = 0;
                    for (; f0 + 16u <= d; f0 += 16u) {
                        for (std::size_t dr = 0; dr < rn; ++dr) {
                            const float* __restrict src = x_row_major + (r_base + dr) * d + f0;
                            for (std::size_t df = 0; df < 16u; ++df) {
                                const float v = src[df];
                                if (!std::isfinite(v)) throw InputError("training features must be finite");
                                tile[df][dr] = v;
                            }
                        }
                        for (std::size_t df = 0; df < 16u; ++df) {
                            std::memcpy(x_col.data() + (f0 + df) * n + r_base, tile[df],
                                        rn * sizeof(float));
                        }
                    }
                    for (; f0 < d; ++f0) {
                        float* __restrict dst = x_col.data() + f0 * n + r_base;
                        for (std::size_t dr = 0; dr < rn; ++dr) {
                            const float v = x_row_major[(r_base + dr) * d + f0];
                            if (!std::isfinite(v)) throw InputError("training features must be finite");
                            dst[dr] = v;
                        }
                    }
                }
            });

        kind.assign(d, FeatKind::QuantileBinned);
        n_bins.assign(d, 0);
        bin_thresh.assign(d, 0.);
        very_sparse.assign(d, 0u);
        exact_sep.assign(d, 0u);
        csc_nnz.assign(d, 0);
        csc_off.clear();
        csc_data.clear();
        has_csc = false;

        if (!use_binning) {
            // Still detect globally constant columns cheaply for small datasets.
            for (int f = 0; f < n_features; ++f) {
                const float* cx = col_x(f);
                float lo = cx[0], hi = cx[0];
                for (int r = 1; r < n_rows; ++r) {
                    if (cx[r] < lo) lo = cx[r];
                    if (cx[r] > hi) hi = cx[r];
                }
                if (hi <= lo + tolerance) kind[std::size_t(f)] = FeatKind::Constant;
            }
            return;
        }

        qbin.resize(total_elems);
        bin_min.assign(d * 256u, 0.f);
        bin_max.assign(d * 256u, 0.f);
        bin_const.assign(d * 256u, 1u);

        std::atomic<bool> any_quantile{false};

        // Phase 2: Parallel per-feature radix sort + exact/quantile 1-byte binning.
        parallel_for(d, workers, double(total_elems) * 18., [&](std::size_t f_sz) {
            const int f = int(f_sz);
            const float* __restrict cx = col_x(f);
            std::uint8_t* __restrict cq = qbin.data() + f_sz * n;
            float* bmin = bin_min.data() + f_sz * 256u;
            float* bmax = bin_max.data() + f_sz * 256u;
            std::uint8_t* bconst = bin_const.data() + f_sz * 256u;

            // Single fused pass over column: min/max + integer [0..255] check + frequency table!
            float lo = cx[0], hi = cx[0];
            std::uint32_t freq[256] = {};
            bool all_u8 = true;
            for (int r = 0; r < n_rows; ++r) {
                const float v = cx[r];
                if (v < lo) lo = v;
                if (v > hi) hi = v;
                if (all_u8) {
                    // Range-check before converting large finite floats to integers.
                    if (v >= 0.f && v <= 255.f && float(int(v)) == v) {
                        ++freq[int(v)];
                    } else {
                        all_u8 = false;
                    }
                }
            }
            if (hi <= lo + tolerance) {
                kind[f_sz] = FeatKind::Constant;
                n_bins[f_sz] = 1;
                bmin[0] = lo;
                bmax[0] = hi;
                bconst[0] = 1u;
                std::memset(cq, 0, n);
                return;
            }

            // Fast path A: Integer values in [0..255] (binary, one-hot, quantized, digits, MNIST).
            // Zero sorting, zero extra scan, 100% sequential write to qbin!
            if (all_u8) {
                std::uint8_t lut[256];
                int n_u = 0;
                std::uint32_t bin0_freq = 0u;
                for (int v = 0; v < 256; ++v) {
                    if (freq[v]) {
                        if (n_u == 0) bin0_freq = freq[v];
                        lut[v] = std::uint8_t(n_u);
                        bmin[n_u] = bmax[n_u] = float(v);
                        bconst[n_u] = 1u;
                        ++n_u;
                    }
                }
                exact_sep[f_sz] = 1u;
                if (n_u == 2) {
                    kind[f_sz] = FeatKind::Binary;
                    n_bins[f_sz] = 2;
                    bin_thresh[f_sz] = (double(bmin[0]) + double(bmin[1])) * .5;
                    for (int r = 0; r < n_rows; ++r) cq[r] = (cx[r] == hi) ? 1u : 0u;
                } else {
                    kind[f_sz] = FeatKind::ExactBinned;
                    n_bins[f_sz] = n_u;
                    const int nnz = n_rows - int(bin0_freq);
                    if (std::uint64_t(nnz) * 100u <= std::uint64_t(n_rows) * 20u) {
                        very_sparse[f_sz] = 1u;
                    }
                    if (n_rows <= 262144 && nnz > 0 &&
                        std::uint64_t(nnz) * 100u <= std::uint64_t(n_rows) * 50u) {
                        csc_nnz[f_sz] = nnz;
                    }
                    for (int r = 0; r < n_rows; ++r) cq[r] = lut[int(cx[r])];
                }
                return;
            }

            // Fast path B: Exact binary {lo, hi} arbitrary float values without sorting!
            bool is_two_val = true;
            for (int r = 0; r < n_rows; ++r) {
                const float v = cx[r];
                if (v != lo && v != hi) {
                    is_two_val = false;
                    break;
                }
            }
            if (is_two_val) {
                kind[f_sz] = FeatKind::Binary;
                n_bins[f_sz] = 2;
                exact_sep[f_sz] = 1u;
                bin_thresh[f_sz] = (double(lo) + double(hi)) * .5;
                bmin[0] = bmax[0] = lo;
                bmin[1] = bmax[1] = hi;
                bconst[0] = bconst[1] = 1u;
                for (int r = 0; r < n_rows; ++r) cq[r] = (cx[r] == hi) ? 1u : 0u;
                return;
            }

            // Fast path C: Subsample-quantile + branchless 8-step binary search for continuous columns!
            // Avoids O(N) radix sort completely; verifies every adjacent non-empty bin gap > tol
            // on ALL N rows, falling back to exact radix sort only on pathological tolerance clusters.
            if (n_rows >= 4096) {
                constexpr int S = 4096;
                float sample[S];
                const double step = double(n_rows) / double(S);
                for (int i = 0; i < S; ++i) {
                    float v = cx[int(double(i) * step)];
                    if (v == 0.f) v = 0.f;
                    sample[i] = v;
                }
                std::sort(sample, sample + S);
                // Extract tolerance-separated unique values from the subsample.
                int seg_s[S];
                int n_seg_s = 0;
                for (int i = 1; i < S; ++i) {
                    if (sample[i] > sample[i - 1] + tolerance) seg_s[n_seg_s++] = i;
                }
                if (n_seg_s >= 256) {
                    float cuts[256];
                    // Pick 255 evenly spaced midpoints across the sorted subsample.
                    int n_cuts = 0;
                    int prev_pos = 0;
                    for (int b = 1; b < 256; ++b) {
                        const int target = (b * S) / 256;
                        // Find first segment boundary >= target that advances past prev_pos.
                        const auto it = std::lower_bound(seg_s, seg_s + n_seg_s, std::max(target, prev_pos + 1));
                        if (it == seg_s + n_seg_s) break;
                        const int pos = *it;
                        const float cut = float((double(sample[pos - 1]) + double(sample[pos])) * .5);
                        if (n_cuts == 0 || cut > cuts[n_cuts - 1] + tolerance) {
                            cuts[n_cuts++] = cut;
                        }
                        prev_pos = pos;
                    }
                    if (n_cuts >= 64) {
                        const float inf_f = std::numeric_limits<float>::infinity();
                        for (int c = n_cuts; c < 256; ++c) cuts[c] = inf_f;
                        const int nb = n_cuts + 1;
                        float lmin[256], lmax[256];
                        std::uint32_t lcnt[256] = {};
                        for (int b = 0; b < nb; ++b) {
                            lmin[b] = inf_f;
                            lmax[b] = -inf_f;
                        }
                        for (int r = 0; r < n_rows; ++r) {
                            float v = cx[r];
                            if (v == 0.f) v = 0.f;
                            int b = 0;
                            b += (v > cuts[b + 127]) ? 128 : 0;
                            b += (v > cuts[b + 63]) ? 64 : 0;
                            b += (v > cuts[b + 31]) ? 32 : 0;
                            b += (v > cuts[b + 15]) ? 16 : 0;
                            b += (v > cuts[b + 7]) ? 8 : 0;
                            b += (v > cuts[b + 3]) ? 4 : 0;
                            b += (v > cuts[b + 1]) ? 2 : 0;
                            b += (v > cuts[b]) ? 1 : 0;
                            cq[r] = std::uint8_t(b);
                            ++lcnt[b];
                            if (v < lmin[b]) lmin[b] = v;
                            if (v > lmax[b]) lmax[b] = v;
                        }
                        // Verify EVERY adjacent non-empty bin pair satisfies strict tolerance gap!
                        bool gaps_ok = true;
                        int prev_ne = -1;
                        bool all_const_bins = true;
                        for (int b = 0; b < nb; ++b) {
                            if (!lcnt[b]) {
                                bmin[b] = bmax[b] = 0.f;
                                bconst[b] = 1u;
                                continue;
                            }
                            if (prev_ne >= 0 && !(lmin[b] > lmax[prev_ne] + tolerance)) {
                                gaps_ok = false;
                                break;
                            }
                            bmin[b] = lmin[b];
                            bmax[b] = lmax[b];
                            bconst[b] = (lmax[b] <= lmin[b] + tolerance) ? 1u : 0u;
                            if (!bconst[b]) all_const_bins = false;
                            prev_ne = b;
                        }
                        if (gaps_ok) {
                            if (all_const_bins) {
                                kind[f_sz] = FeatKind::ExactBinned;
                            } else {
                                any_quantile.store(true, std::memory_order_relaxed);
                                kind[f_sz] = FeatKind::QuantileBinned;
                            }
                            n_bins[f_sz] = nb;
                            return;
                        }
                    }
                }
            }

            // Sort (value, row) once using radix sort (or std::sort for small n_rows).
            RawVector<Entry> col(n);
            if (n_rows < 1024) {
                for (int r = 0; r < n_rows; ++r) {
                    float v = cx[r];
                    if (v == 0.f) v = 0.f;
                    col[std::size_t(r)] = {v, r};
                }
                std::sort(col.data(), col.data() + n_rows,
                          [](Entry a, Entry b) { return a.value < b.value; });
            } else {
                RawVector<Entry> scratch(n);
                constexpr int rbins = 1 << 11;
                std::array<std::array<int, rbins>, 3> counts{};
                for (int r = 0; r < n_rows; ++r) {
                    float v = cx[r];
                    if (v == 0.f) v = 0.f;
                    const std::uint32_t k = float_radix_key(v);
                    ++counts[0][k & (rbins - 1)];
                    ++counts[1][(k >> 11) & (rbins - 1)];
                    ++counts[2][k >> 22];
                    scratch[std::size_t(r)] = {v, r};
                }
                const std::uint32_t k0 = float_radix_key(scratch[0].value);
                unsigned active[3];
                int n_active = 0;
                for (unsigned pass = 0; pass < 3; ++pass) {
                    const std::uint32_t d0 = (k0 >> (pass * 11u)) & std::uint32_t(rbins - 1);
                    if (counts[pass][d0] != n_rows) active[n_active++] = pass;
                }
                Entry* in = scratch.data();
                Entry* out = col.data();
                for (int ai = 0; ai < n_active; ++ai) {
                    const unsigned pass = active[ai];
                    auto& hist = counts[pass];
                    const int nb = (pass == 2u) ? (1 << 10) : rbins;
                    int prefix = 0;
                    for (int b = 0; b < nb; ++b) {
                        const int freq = hist[b];
                        hist[b] = prefix;
                        prefix += freq;
                    }
                    const unsigned sh = pass * 11u;
                    for (int i = 0; i < n_rows; ++i) {
                        const Entry e = in[i];
                        const auto digit = (float_radix_key(e.value) >> sh) & std::uint32_t(rbins - 1);
                        out[hist[digit]++] = e;
                    }
                    std::swap(in, out);
                }
                if (in != col.data()) std::memcpy(col.data(), in, n * sizeof(Entry));
            }

            // Count exact distinct float32 values (up to 257 to check ExactBinned eligibility).
            int unique_starts[258];
            int n_unique = 1;
            unique_starts[0] = 0;
            float prev_v = col[0].value;
            for (int i = 1; i < n_rows; ++i) {
                const float v = col[std::size_t(i)].value;
                if (v != prev_v) {
                    if (n_unique <= 256) unique_starts[n_unique] = i;
                    ++n_unique;
                    prev_v = v;
                    if (n_unique > 256) break;
                }
            }

            if (n_unique <= 256) {
                unique_starts[n_unique] = n_rows;
                kind[f_sz] = FeatKind::ExactBinned;
                n_bins[f_sz] = n_unique;
                bool all_sep = true;
                for (int b = 0; b < n_unique; ++b) {
                    const int s0 = unique_starts[b], s1 = unique_starts[b + 1];
                    const float bv = col[std::size_t(s0)].value;
                    bmin[b] = bmax[b] = bv;
                    bconst[b] = 1u;
                    if (b > 0 && !(bv > bmin[b - 1] + tolerance)) all_sep = false;
                    for (int i = s0; i < s1; ++i) cq[col[std::size_t(i)].row] = std::uint8_t(b);
                }
                exact_sep[f_sz] = all_sep ? 1u : 0u;
                const int nnz = n_rows - unique_starts[1];
                if (std::uint64_t(nnz) * 100u <= std::uint64_t(n_rows) * 20u) {
                    very_sparse[f_sz] = 1u;
                }
                if (n_rows <= 262144 && nnz > 0 &&
                    std::uint64_t(nnz) * 100u <= std::uint64_t(n_rows) * 50u) {
                    csc_nnz[f_sz] = nnz;
                }
                return;
            }

            // QuantileBinned: partition into tolerance-separated segments first so
            // EVERY bin boundary strictly satisfies bin_min[b] > bin_max[b-1] + tol.
            any_quantile.store(true, std::memory_order_relaxed);
            std::vector<int> seg_ends;
            seg_ends.reserve(std::size_t(std::min(n_rows, 4096)));
            for (int i = 1; i < n_rows; ++i) {
                if (col[std::size_t(i)].value > col[std::size_t(i - 1)].value + tolerance) {
                    seg_ends.push_back(i);
                }
            }
            seg_ends.push_back(n_rows);
            const int n_segs = int(seg_ends.size());

            kind[f_sz] = FeatKind::QuantileBinned;
            if (n_segs <= 256) {
                n_bins[f_sz] = n_segs;
                int s0 = 0;
                for (int b = 0; b < n_segs; ++b) {
                    const int s1 = seg_ends[std::size_t(b)];
                    const float mn = col[std::size_t(s0)].value;
                    const float mx = col[std::size_t(s1 - 1)].value;
                    bmin[b] = mn;
                    bmax[b] = mx;
                    bconst[b] = (mx <= mn + tolerance) ? 1u : 0u;
                    for (int i = s0; i < s1; ++i) cq[col[std::size_t(i)].row] = std::uint8_t(b);
                    s0 = s1;
                }
                return;
            }

            // Greedily merge segments into <= 256 equal-frequency bins while isolating
            // large constant mass points so they never starve remaining bins.
            int b = 0;
            int seg_idx = 0;
            int pos = 0;
            while (seg_idx < n_segs && b < 256) {
                const int rem_rows = n_rows - pos;
                const int rem_bins = 256 - b;
                const int target = std::max(1, rem_rows / rem_bins);
                const int bin_start = pos;
                int bin_end = seg_ends[std::size_t(seg_idx++)];
                if (b == 255) {
                    bin_end = n_rows;
                    seg_idx = n_segs;
                } else {
                    while (seg_idx < n_segs && (n_segs - seg_idx) >= (255 - b)) {
                        const int next_end = seg_ends[std::size_t(seg_idx)];
                        const int cur_len = bin_end - bin_start;
                        const int next_len = next_end - bin_start;
                        // Stop before absorbing a large segment that blows past target.
                        if (cur_len >= target) break;
                        if (next_len > target && (next_len - target) > (target - cur_len)) break;
                        bin_end = next_end;
                        ++seg_idx;
                    }
                }
                const float mn = col[std::size_t(bin_start)].value;
                const float mx = col[std::size_t(bin_end - 1)].value;
                bmin[b] = mn;
                bmax[b] = mx;
                bconst[b] = (mx <= mn + tolerance) ? 1u : 0u;
                for (int i = bin_start; i < bin_end; ++i) {
                    cq[col[std::size_t(i)].row] = std::uint8_t(b);
                }
                pos = bin_end;
                ++b;
            }
            n_bins[f_sz] = b;
        });

        has_quantile_features = any_quantile.load(std::memory_order_relaxed);

        // Phase 3: Build compact CSC non-zero index for sparse ExactBinned columns (>=50% bin 0).
        csc_off.resize(d + 1u);
        std::size_t total_csc = 0;
        for (std::size_t f_sz = 0; f_sz < d; ++f_sz) {
            csc_off[f_sz] = total_csc;
            total_csc += std::size_t(csc_nnz[f_sz]);
        }
        csc_off[d] = total_csc;
        if (total_csc > 0u) {
            has_csc = true;
            csc_data.resize(total_csc);
            parallel_for(d, workers, double(total_elems) * 3., [&](std::size_t f_sz) {
                if (csc_nnz[f_sz] == 0) return;
                const std::uint8_t* __restrict cq = qbin.data() + f_sz * n;
                std::uint32_t* __restrict out = csc_data.data() + csc_off[f_sz];
                std::size_t pos = 0;
                for (int r = 0; r < n_rows; ++r) {
                    const std::uint32_t b = cq[r];
                    if (b) out[pos++] = (std::uint32_t(r) << 8) | b;
                }
            });
        }
    }
};

// ---------------------------------------------------------------------------
// Built single tree result (matches DecisionTreeClassifier Tree layout)
// ---------------------------------------------------------------------------

struct BuiltTree {
    std::vector<Node> nodes;
    std::vector<Index> counts_i32;   // used when !weighted_f64
    std::vector<double> counts_f64;  // used when weighted_f64
    bool weighted_f64 = false;
    int depth = 0;

    void scale_counts(double weight) {
        counts_f64.resize(counts_i32.size());
        for (std::size_t i = 0; i < counts_i32.size(); ++i)
            counts_f64[i] = double(counts_i32[i]) * weight;
        counts_i32.clear();
        weighted_f64 = true;
    }
};

struct ForestParams {
    int max_depth = 0;
    int min_split = 2;
    int min_leaf = 1;
    int max_features = 1;
    double min_weight_leaf = 0.;
    double min_decrease = 0.;
    bool bootstrap = true;
    int n_samples_bootstrap = 0;
    int balanced_subsample = 0;  // 1 if class_weight == "balanced_subsample" && bootstrap
};

// ---------------------------------------------------------------------------
// Fast inline sorting helpers for L1D small nodes & surviving bin refinement
// ---------------------------------------------------------------------------

template <class Item>
inline void insertion_sort_items(Item* __restrict data, int n) noexcept {
    if (n <= 1) return;
    if (n == 2) {
        if (data[0].value > data[1].value) std::swap(data[0], data[1]);
        return;
    }
    if (n == 3) {
        if (data[0].value > data[1].value) std::swap(data[0], data[1]);
        if (data[1].value > data[2].value) std::swap(data[1], data[2]);
        if (data[0].value > data[1].value) std::swap(data[0], data[1]);
        return;
    }
    if (n == 4) {
        if (data[0].value > data[1].value) std::swap(data[0], data[1]);
        if (data[2].value > data[3].value) std::swap(data[2], data[3]);
        if (data[0].value > data[2].value) std::swap(data[0], data[2]);
        if (data[1].value > data[3].value) std::swap(data[1], data[3]);
        if (data[1].value > data[2].value) std::swap(data[1], data[2]);
        return;
    }
    for (int i = 1; i < n; ++i) {
        const Item key = data[i];
        int j = i - 1;
        while (j >= 0 && data[j].value > key.value) {
            data[j + 1] = data[j];
            --j;
        }
        data[j + 1] = key;
    }
}

template <class Item>
inline Item* sort_items_range(Item* __restrict in, Item* __restrict tmp, int n,
                              float lo, float hi) noexcept {
    if (n <= 20) {
        insertion_sort_items(in, n);
        return in;
    }
    const double range = double(hi) - double(lo);
    if (n <= 1024 && range > 0. && std::isfinite(range)) {
        const int B = (n <= 48) ? 32 : ((n <= 160) ? 64 : 128);
        std::uint16_t cnt[128];
        std::memset(cnt, 0, std::size_t(B) * sizeof(std::uint16_t));
        std::uint8_t bkt[1024];
        const float rf = hi - lo;
        if (rf > 1e-30f && std::isfinite(rf)) {
            const float sf = float(B - 1) / rf;
            const int bm1 = B - 1;
            for (int i = 0; i < n; ++i) {
                int b = int((in[i].value - lo) * sf);
                b = b < 0 ? 0 : (b > bm1 ? bm1 : b);
                bkt[i] = std::uint8_t(b);
                ++cnt[b];
            }
        } else {
            const double scale = double(B - 1) / range;
            const double dlo = double(lo);
            const int bm1 = B - 1;
            for (int i = 0; i < n; ++i) {
                int b = int((double(in[i].value) - dlo) * scale);
                b = b < 0 ? 0 : (b > bm1 ? bm1 : b);
                bkt[i] = std::uint8_t(b);
                ++cnt[b];
            }
        }
        std::uint16_t off[129];
        std::uint16_t pos[128];
        std::uint16_t acc = 0;
        for (int b = 0; b < B; ++b) {
            off[b] = acc;
            pos[b] = acc;
            acc = std::uint16_t(acc + cnt[b]);
        }
        off[B] = acc;
        for (int i = 0; i < n; ++i) {
            tmp[pos[bkt[i]]++] = in[i];
        }
        for (int b = 0; b < B; ++b) {
            const int c = cnt[b];
            if (c <= 1) continue;
            Item* p = tmp + off[b];
            if (c <= 24) {
                insertion_sort_items(p, c);
            } else {
                std::sort(p, p + c, [](const Item& a, const Item& b) { return a.value < b.value; });
            }
        }
        return tmp;
    }
    std::sort(in, in + n, [](const Item& a, const Item& b) { return a.value < b.value; });
    return in;
}

template <class Item>
inline void sort_items(Item* __restrict data, int n) noexcept {
    if (n <= 20) {
        insertion_sort_items(data, n);
        return;
    }
    if (n <= 1024) {
        float lo = data[0].value, hi = lo;
        for (int i = 1; i < n; ++i) {
            const float v = data[i].value;
            if (v < lo) lo = v;
            if (v > hi) hi = v;
        }
        Item tmp[1024];
        Item* sorted = sort_items_range(data, tmp, n, lo, hi);
        if (sorted != data) std::memcpy(data, sorted, std::size_t(n) * sizeof(Item));
        return;
    }
    std::sort(data, data + n, [](const Item& a, const Item& b) { return a.value < b.value; });
}

// ---------------------------------------------------------------------------
// Exact Gini helper for float64 or int64 class weight vectors
// ---------------------------------------------------------------------------

inline double gini_i64(std::int64_t sum_sq, std::int64_t w_tot) noexcept {
    const double dw = double(w_tot);
    return 1. - double(sum_sq) / (dw * dw);
}

inline double gini_f64(const double* __restrict w, int k, double w_tot) noexcept {
    if (w_tot <= 0.) return 0.;
    if (w_tot < 1e-145 || w_tot > 1e145) {
        double sq = 0.;
        for (int c = 0; c < k; ++c) {
            const double p = w[c] / w_tot;
            sq += p * p;
        }
        return 1. - sq;
    }
    double sq = 0.;
    for (int c = 0; c < k; ++c) sq += w[c] * w[c];
    return 1. - sq / (w_tot * w_tot);
}

// ---------------------------------------------------------------------------
// Exact coupled alpha/beta upper bound on f(L + u) + f(R + H - u) - W
// over 0 <= u_k <= H_k. Proven mathematically sound for every K >= 2.
// ---------------------------------------------------------------------------

inline double bin_upper_bound_binary(double l0, double l1, double r0, double r1,
                                     double h0, double h1, double W) noexcept {
    // Four box vertices (0,0), (h0,h1), (h0,0), (0,h1).
    auto f2 = [](double a, double b) noexcept -> double {
        const double s = a + b;
        return s > 0. ? (a * a + b * b) / s : 0.;
    };
    const double v00 = f2(l0, l1) + f2(r0 + h0, r1 + h1);
    const double v11 = f2(l0 + h0, l1 + h1) + f2(r0, r1);
    const double v10 = f2(l0 + h0, l1) + f2(r0, r1 + h1);
    const double v01 = f2(l0, l1 + h1) + f2(r0 + h0, r1);
    const double m = std::max(std::max(v00, v11), std::max(v10, v01));
    return m - W;
}

template <class W1, class W2>
inline double bin_upper_bound_multi(const W1* __restrict L, const W1* __restrict R,
                                    const W2* __restrict H, int classes,
                                    double WL, double WR, double WH, double pL, double pR,
                                    double W) noexcept {
    if (WL > 0. && WR > 0.) {
        const double inv_wl = 1. / WL;
        const double inv_wlh = 1. / (WL + WH);
        const double inv_wr = 1. / WR;
        const double inv_wrh = 1. / (WR + WH);
        double delta = 0.;
        for (int c = 0; c < classes; ++c) {
            const double hc = double(H[c]);
            if (hc == 0.) continue;
            const double cL = 2. * double(L[c]) + hc - pL;
            const double cR = 2. * double(R[c]) + hc - pR;
            const double a = (cL >= 0.) ? (cL * inv_wl) : (cL * inv_wlh);
            const double b = (cR >= 0.) ? (cR * inv_wr) : (cR * inv_wrh);
            delta += std::max(a, b) * hc;
        }
        return std::min(pL + pR + WH, pL + pR + delta) - W;
    }
    // Boundary bin (WL == 0 or WR == 0): exact fallback bound.
    double max_cL = 0., dot_L = 0., max_cR = 0., dot_R = 0.;
    for (int c = 0; c < classes; ++c) {
        const double hc = double(H[c]);
        if (hc == 0.) continue;
        const double cL = std::max(0., 2. * double(L[c]) + hc - pL);
        const double cR = std::max(0., 2. * double(R[c]) + hc - pR);
        if (cL > max_cL) max_cL = cL;
        if (cR > max_cR) max_cR = cR;
        dot_L += cL * hc;
        dot_R += cR * hc;
    }
    double dL = max_cL * (WH / (WL + WH));
    if (WL > 0.) dL = std::min(dL, dot_L / WL);
    double dR = max_cR * (WH / (WR + WH));
    if (WR > 0.) dR = std::min(dR, dot_R / WR);
    return std::min(pL + pR + WH, pL + pR + dL + dR) - W;
}

// ---------------------------------------------------------------------------
// Fast exact integer-weight tree builder (bootstrap multiplicities & uniform)
// ---------------------------------------------------------------------------

struct TreeSample {
    std::uint32_t row;
    std::uint32_t wl;  // (label << w_bits) | weight
};

struct SortSampleInt {
    float value;
    std::uint32_t wl;
};

struct IntBestSplit {
    double score = -std::numeric_limits<double>::infinity();
    int feature = -1;
    int order_idx = INT_MAX;
    bool by_bin = false;
    int bin_cut = -1;      // left iff qbin <= bin_cut
    int bin_cut_lo = -1;   // lowest fine bin in left boundary group (== bin_cut for fine, cb<<2 for coarse)
    int bin_next = -1;     // lowest fine bin in right boundary group
    int bin_next_hi = -1;  // highest fine bin in right boundary group (== bin_next for fine)
    float v_lo = 0.f;      // exact float32 split left-max (when !by_bin)
    float v_hi = 0.f;      // exact float32 split right-min (when !by_bin)
    double threshold = 0.;
    double left_gini = 0., right_gini = 0.;
    std::int64_t left_w = 0, right_w = 0;
};

template <class BestT, class WeightT>
inline bool split_is_better(double sc, int order_idx, WeightT lw, const BestT& best) noexcept {
    if (sc > best.score) return true;
    if (sc == best.score) {
        if (order_idx != best.order_idx) return order_idx < best.order_idx;
        return lw < best.left_w;
    }
    return false;
}

// Score a sorted array of SortSampleInt starting from prefix (init_n, init_w[k], init_wtot).
// Used both for small direct nodes (init=0) and for exact surviving-bin refinement!
inline void scan_sorted_int(float tolerance, const SortSampleInt* __restrict items, int count,
                            int classes, unsigned w_bits, std::uint32_t w_mask,
                            int total_n, std::int64_t total_w,
                            const std::int64_t* __restrict total_cw,
                            int init_n, std::int64_t init_w,
                            const std::int64_t* __restrict init_cw,
                            int min_leaf, double min_weight_leaf,
                            int feature, int order_idx,
                            IntBestSplit& best) noexcept {
    if (count <= 1) return;
    if (classes == 2) {
        const std::int64_t t0 = total_cw[0], t1 = total_cw[1];
        std::int64_t l0 = init_cw ? init_cw[0] : 0;
        std::int64_t lw = init_w;
        int ln = init_n;
        double bound = -1.;
        const double dW = double(total_w);
        const double err = 64. * eps * dW * dW;
        if (std::isfinite(best.score)) {
            // Convert canonical score -> binary determinant proxy lower bound.
            // score = (l0^2 + l1^2)/lw + (r0^2 + r1^2)/rw - W
            //       = (t0^2 + t1^2)/W - W + 2*D^2 / (W * lw * rw), where D = W*l0 - lw*t0.
            const double parent_f = (double(t0) * double(t0) + double(t1) * double(t1)) / dW;
            const double diff = best.score + dW - parent_f;
            if (diff > 0.) bound = 0.5 * dW * diff - err;
        }
        const int max_ln = total_n - min_leaf;
        for (int i = 0; i < count - 1; ++i) {
            const std::uint32_t wl = items[i].wl;
            const std::int64_t w = std::int64_t(wl & w_mask);
            const bool is0 = (wl >> w_bits) == 0u;
            ++ln;
            lw += w;
            if (is0) l0 += w;
            if (ln < min_leaf) continue;
            if (ln > max_ln) break;
            const std::int64_t rw = total_w - lw;
            if (double(lw) < min_weight_leaf) continue;
            if (double(rw) < min_weight_leaf) break;
            const double det = double(total_w) * double(l0) - double(lw) * double(t0);
            const double sq = det * det;
            const double den = double(lw) * double(rw);
            if (__builtin_expect(sq >= bound * den, 0)) {
                const float v0 = items[i].value, v1 = items[i + 1].value;
                if (v1 <= v0 + tolerance) continue;
                const std::int64_t l1 = lw - l0, r0 = t0 - l0, r1 = t1 - l1;
                const double lg = gini_i64(l0 * l0 + l1 * l1, lw);
                const double rg = gini_i64(r0 * r0 + r1 * r1, rw);
                const double sc = std::fma(-double(rw), rg, -double(lw) * lg);
                if (split_is_better(sc, order_idx, lw, best)) {
                    best.score = sc;
                    best.feature = feature;
                    best.order_idx = order_idx;
                    best.by_bin = false;
                    best.v_lo = v0;
                    best.v_hi = v1;
                    best.threshold = (double(v0) + double(v1)) * .5;
                    best.left_gini = lg;
                    best.right_gini = rg;
                    best.left_w = lw;
                    best.right_w = rw;
                    const double nb = sq / den - err;
                    if (nb > bound) bound = nb;
                }
            }
        }
        return;
    }

    std::int64_t lw_arr[32];
    std::vector<std::int64_t> lw_extra;
    std::int64_t* __restrict lcw = lw_arr;
    if (classes > 32) {
        lw_extra.resize(std::size_t(classes));
        lcw = lw_extra.data();
    }
    std::int64_t lsq = 0, rsq = 0;
    for (int c = 0; c < classes; ++c) {
        const std::int64_t lc = init_cw ? init_cw[c] : 0;
        const std::int64_t rc = total_cw[c] - lc;
        lcw[c] = lc;
        lsq += lc * lc;
        rsq += rc * rc;
    }
    std::int64_t lw = init_w;
    int ln = init_n;
    const double dW = double(total_w);
    const double err = 64. * eps * dW;
    double bound = std::isfinite(best.score) ? (best.score + dW - err) : -1.;
    const int max_ln = total_n - min_leaf;

    for (int i = 0; i < count - 1; ++i) {
        const std::uint32_t wl = items[i].wl;
        const std::int64_t w = std::int64_t(wl & w_mask);
        const int c = int(wl >> w_bits);
        const std::int64_t old_l = lcw[c];
        const std::int64_t new_l = old_l + w;
        const std::int64_t old_r = total_cw[c] - old_l;
        const std::int64_t new_r = old_r - w;
        lcw[c] = new_l;
        lsq += new_l * new_l - old_l * old_l;
        rsq += new_r * new_r - old_r * old_r;
        ++ln;
        lw += w;
        if (ln < min_leaf) continue;
        if (ln > max_ln) break;
        const std::int64_t rw = total_w - lw;
        if (double(lw) < min_weight_leaf) continue;
        if (double(rw) < min_weight_leaf) break;
        const double dlw = double(lw), drw = double(rw);
        const double num = std::fma(drw, double(lsq), dlw * double(rsq));
        const double den = dlw * drw;
        if (__builtin_expect(num >= bound * den, 0)) {
            const float v0 = items[i].value, v1 = items[i + 1].value;
            if (v1 <= v0 + tolerance) continue;
            const double lg = gini_i64(lsq, lw);
            const double rg = gini_i64(rsq, rw);
            const double sc = std::fma(-drw, rg, -dlw * lg);
            if (split_is_better(sc, order_idx, lw, best)) {
                best.score = sc;
                best.feature = feature;
                best.order_idx = order_idx;
                best.by_bin = false;
                best.v_lo = v0;
                best.v_hi = v1;
                best.threshold = (double(v0) + double(v1)) * .5;
                best.left_gini = lg;
                best.right_gini = rg;
                best.left_w = lw;
                best.right_w = rw;
                const double nb = num / den - err;
                if (nb > bound) bound = nb;
            }
        }
    }
}

// Zero-heap-allocation class weight vector for K <= 16, seamless vector fallback for K > 16.
struct SmallCw {
    std::int64_t buf[16];
    std::vector<std::int64_t> extra;
    int len = 0;

    void init_zero(int k) {
        len = k;
        if (k <= 16) std::memset(buf, 0, std::size_t(k) * sizeof(std::int64_t));
        else extra.assign(std::size_t(k), 0);
    }
    void resize_uninit(int k) {
        len = k;
        if (k > 16) extra.resize(std::size_t(k));
    }
    std::int64_t* data() noexcept { return len <= 16 ? buf : extra.data(); }
    const std::int64_t* data() const noexcept { return len <= 16 ? buf : extra.data(); }
    std::int64_t& operator[](int c) noexcept { return data()[c]; }
    std::int64_t operator[](int c) const noexcept { return data()[c]; }
};

// Reusable per-worker scratch for building integer-weight CART trees.
struct IntTreeWorkspace {
    RawVector<TreeSample> bank[2];
    RawVector<TreeSample> part_right;
    std::vector<int> order;
    std::vector<int> constants;
    std::vector<SortSampleInt> sort_buf;
    std::vector<SortSampleInt> sort_tmp;
    std::vector<std::uint32_t> cand_hists;   // [max_cand * 256 * K]
    std::vector<std::uint32_t> cand_cnts;    // [max_cand * 256]
    std::vector<int> cand_feats;
    std::vector<int> cand_order_idx;
    std::vector<int> cand_mode;              // 0 = quantile refine, 1 = single-bin direct
    std::vector<std::uint32_t> scratch_w;    // [256 * K]
    std::vector<std::uint32_t> scratch_cnt;  // [256]
    std::vector<std::uint32_t> sparse_w;     // [256 * max(K,4)] maintained zeroed for ExactBinned
    std::vector<std::uint32_t> sparse_w2;    // [256 * max(K,4)] 2nd bank, maintained zeroed
    std::vector<std::uint32_t> sparse_cnt;   // [256] maintained zeroed for ExactBinned
    std::vector<std::uint8_t> node_wl8;      // [N] maintained zeroed for CSC
    std::vector<std::uint16_t> node_wl16;    // [N] maintained zeroed for CSC
    alignas(16) std::uint8_t seen[256] = {}; // maintained zeroed for NEON bitmask pack
    std::vector<std::int64_t> prefix_cw;     // [S * K]
    std::vector<std::int64_t> prefix_w;      // [S]
    std::vector<int> prefix_n;               // [S]
    std::vector<SortSampleInt> multi_buf;
    std::vector<int> multi_off;
    std::vector<int> multi_pos;

    struct Frame {
        int begin;
        int size;
        int depth;
        int known_constants;
        int parent;
        bool left_child;
        std::int64_t total_w;
        std::int64_t squares;
        SmallCw cw;
    };
    std::vector<Frame> stack;

    void prepare(int max_n, int d, int k, int max_features) {
        if (int(bank[0].size()) < max_n) {
            bank[0].resize(std::size_t(max_n));
            bank[1].resize(std::size_t(max_n));
            part_right.resize(std::size_t(max_n));
        }
        order.resize(std::size_t(d));
        constants.resize(std::size_t(d));
        if (sort_tmp.size() < 1024u) sort_tmp.resize(1024u);
        const int cap_cand = std::min(d, std::max(max_features, 1));
        const std::size_t hist_stride = 256u * std::size_t(k);
        if (cand_hists.size() < std::size_t(cap_cand) * hist_stride)
            cand_hists.resize(std::size_t(cap_cand) * hist_stride);
        if (cand_cnts.size() < std::size_t(cap_cand) * 256u)
            cand_cnts.resize(std::size_t(cap_cand) * 256u);
        if (scratch_w.size() < hist_stride) scratch_w.resize(hist_stride);
        if (scratch_cnt.size() < 256u) scratch_cnt.resize(256u);
        const std::size_t sparse_stride = 256u * std::size_t(std::max(k, 4));
        if (sparse_w.size() < sparse_stride) sparse_w.assign(sparse_stride, 0u);
        if (sparse_w2.size() < sparse_stride) sparse_w2.assign(sparse_stride, 0u);
        if (sparse_cnt.size() < 256u) sparse_cnt.assign(256u, 0u);
        cand_feats.clear();
        cand_order_idx.clear();
        cand_mode.clear();
        stack.clear();
    }
};

// Build a single exact integer-weight histogram for (samples[0..m-1], feature f).
// BinShift = 0 uses 256 fine bins; BinShift = 2 uses 64 coarse bins (qbin >> 2).
template <unsigned BinShift = 0>
inline void build_int_histogram(const ForestDataset& ds, int f,
                                const TreeSample* __restrict s, int m,
                                int n_bins, int classes,
                                unsigned w_bits, std::uint32_t w_mask,
                                bool need_cnt,
                                std::uint32_t* __restrict hw,
                                std::uint32_t* __restrict hcnt) noexcept {
    const std::uint8_t* __restrict qb = ds.col_q(f);
    std::memset(hw, 0, std::size_t(n_bins) * std::size_t(classes) * sizeof(std::uint32_t));
    if (need_cnt) std::memset(hcnt, 0, std::size_t(n_bins) * sizeof(std::uint32_t));

    if (classes == 2 && !need_cnt) {
        int i = 0;
        for (; i + 4 <= m; i += 4) {
            const std::uint32_t b0 = std::uint32_t(qb[s[i + 0].row]) >> BinShift, wl0 = s[i + 0].wl;
            const std::uint32_t b1 = std::uint32_t(qb[s[i + 1].row]) >> BinShift, wl1 = s[i + 1].wl;
            const std::uint32_t b2 = std::uint32_t(qb[s[i + 2].row]) >> BinShift, wl2 = s[i + 2].wl;
            const std::uint32_t b3 = std::uint32_t(qb[s[i + 3].row]) >> BinShift, wl3 = s[i + 3].wl;
            hw[(b0 << 1) | (wl0 >> w_bits)] += (wl0 & w_mask);
            hw[(b1 << 1) | (wl1 >> w_bits)] += (wl1 & w_mask);
            hw[(b2 << 1) | (wl2 >> w_bits)] += (wl2 & w_mask);
            hw[(b3 << 1) | (wl3 >> w_bits)] += (wl3 & w_mask);
        }
        for (; i < m; ++i) {
            const std::uint32_t b = std::uint32_t(qb[s[i].row]) >> BinShift, wl = s[i].wl;
            hw[(b << 1) | (wl >> w_bits)] += (wl & w_mask);
        }
        return;
    }

    if (classes == 2) {
        int i = 0;
        for (; i + 4 <= m; i += 4) {
            const std::uint32_t b0 = std::uint32_t(qb[s[i + 0].row]) >> BinShift, wl0 = s[i + 0].wl;
            const std::uint32_t b1 = std::uint32_t(qb[s[i + 1].row]) >> BinShift, wl1 = s[i + 1].wl;
            const std::uint32_t b2 = std::uint32_t(qb[s[i + 2].row]) >> BinShift, wl2 = s[i + 2].wl;
            const std::uint32_t b3 = std::uint32_t(qb[s[i + 3].row]) >> BinShift, wl3 = s[i + 3].wl;
            ++hcnt[b0]; hw[(b0 << 1) | (wl0 >> w_bits)] += (wl0 & w_mask);
            ++hcnt[b1]; hw[(b1 << 1) | (wl1 >> w_bits)] += (wl1 & w_mask);
            ++hcnt[b2]; hw[(b2 << 1) | (wl2 >> w_bits)] += (wl2 & w_mask);
            ++hcnt[b3]; hw[(b3 << 1) | (wl3 >> w_bits)] += (wl3 & w_mask);
        }
        for (; i < m; ++i) {
            const std::uint32_t b = std::uint32_t(qb[s[i].row]) >> BinShift, wl = s[i].wl;
            ++hcnt[b];
            hw[(b << 1) | (wl >> w_bits)] += (wl & w_mask);
        }
        return;
    }

    const std::uint32_t k = std::uint32_t(classes);
    if (!need_cnt) {
        int i = 0;
        for (; i + 4 <= m; i += 4) {
            const std::uint32_t b0 = std::uint32_t(qb[s[i + 0].row]) >> BinShift, wl0 = s[i + 0].wl;
            const std::uint32_t b1 = std::uint32_t(qb[s[i + 1].row]) >> BinShift, wl1 = s[i + 1].wl;
            const std::uint32_t b2 = std::uint32_t(qb[s[i + 2].row]) >> BinShift, wl2 = s[i + 2].wl;
            const std::uint32_t b3 = std::uint32_t(qb[s[i + 3].row]) >> BinShift, wl3 = s[i + 3].wl;
            hw[b0 * k + (wl0 >> w_bits)] += (wl0 & w_mask);
            hw[b1 * k + (wl1 >> w_bits)] += (wl1 & w_mask);
            hw[b2 * k + (wl2 >> w_bits)] += (wl2 & w_mask);
            hw[b3 * k + (wl3 >> w_bits)] += (wl3 & w_mask);
        }
        for (; i < m; ++i) {
            const std::uint32_t b = std::uint32_t(qb[s[i].row]) >> BinShift, wl = s[i].wl;
            hw[b * k + (wl >> w_bits)] += (wl & w_mask);
        }
    } else {
        for (int i = 0; i < m; ++i) {
            const std::uint32_t b = std::uint32_t(qb[s[i].row]) >> BinShift, wl = s[i].wl;
            ++hcnt[b];
            hw[b * k + (wl >> w_bits)] += (wl & w_mask);
        }
    }
}

// Scan bin boundaries of a histogram for exact CART scores (branchless & division-free).
template <unsigned BinShift = 0>
inline int scan_int_histogram_boundaries(const ForestDataset& ds, int f,
                                         int m, int classes,
                                         std::int64_t total_w,
                                         const std::int64_t* __restrict total_cw,
                                         const std::uint32_t* __restrict hw,
                                         const std::uint32_t* __restrict hcnt,
                                         bool need_cnt, int min_leaf, double min_weight_leaf,
                                         int order_idx, IntBestSplit& best) noexcept {
    const int fine_nb = ds.n_bins[std::size_t(f)];
    const int nb = (BinShift == 0u) ? fine_nb : ((fine_nb + ((1 << BinShift) - 1)) >> BinShift);
    const bool is_exact = (BinShift == 0u) && (ds.kind[std::size_t(f)] == FeatKind::ExactBinned);
    const float* bmin = ds.bin_min.data() + std::size_t(f) * 256u;
    const std::uint8_t* bconst = ds.bin_const.data() + std::size_t(f) * 256u;
    const int max_ln = m - min_leaf;
    const double dW = double(total_w);

    auto record_bin_split = [&](int prev_b, int b, double sc, double lg, double rg,
                                std::int64_t lw, std::int64_t rw) noexcept {
        best.score = sc;
        best.feature = f;
        best.order_idx = order_idx;
        best.by_bin = true;
        if constexpr (BinShift == 0u) {
            best.bin_cut = prev_b;
            best.bin_cut_lo = prev_b;
            best.bin_next = b;
            best.bin_next_hi = b;
            best.threshold = is_exact ? (double(bmin[prev_b]) + double(bmin[b])) * .5 : 0.;
        } else {
            best.bin_cut_lo = prev_b << BinShift;
            best.bin_cut = std::min(fine_nb - 1, best.bin_cut_lo + ((1 << BinShift) - 1));
            best.bin_next = b << BinShift;
            best.bin_next_hi = std::min(fine_nb - 1, best.bin_next + ((1 << BinShift) - 1));
            best.threshold = 0.;
        }
        best.left_gini = lg;
        best.right_gini = rg;
        best.left_w = lw;
        best.right_w = rw;
    };

    if (classes == 2) {
        const std::int64_t t0 = total_cw[0], t1 = total_cw[1];
        double bound = -1.;
        const double err = 64. * eps * dW * dW;
        if (std::isfinite(best.score)) {
            const double parent_f = (double(t0) * double(t0) + double(t1) * double(t1)) / dW;
            const double diff = best.score + dW - parent_f;
            if (diff > 0.) bound = 0.5 * dW * diff - err;
        }
        int first_b = -1, prev_b = -1;
        std::int64_t l0 = 0, lw = 0;
        int ln = 0;
        for (int b = 0; b < nb; ++b) {
            const std::int64_t h0 = hw[b * 2], h1 = hw[b * 2 + 1];
            const std::int64_t bw = h0 + h1;
            if (bw == 0) continue;
            if (first_b < 0) {
                first_b = prev_b = b;
                l0 = h0;
                lw = bw;
                if (need_cnt) ln = int(hcnt[b]);
                continue;
            }
            const bool gap_ok = !is_exact || (bmin[b] > bmin[prev_b] + ds.tolerance);
            if (gap_ok) {
                const bool cnt_ok = !need_cnt || (ln >= min_leaf && ln <= max_ln);
                const std::int64_t rw = total_w - lw;
                if (cnt_ok && double(lw) >= min_weight_leaf && double(rw) >= min_weight_leaf) {
                    const double det = dW * double(l0) - double(lw) * double(t0);
                    const double sq = det * det;
                    const double den = double(lw) * double(rw);
                    if (__builtin_expect(sq >= bound * den, 0)) {
                        const std::int64_t l1 = lw - l0, r0 = t0 - l0, r1 = t1 - l1;
                        const double lg = gini_i64(l0 * l0 + l1 * l1, lw);
                        const double rg = gini_i64(r0 * r0 + r1 * r1, rw);
                        const double sc = std::fma(-double(rw), rg, -double(lw) * lg);
                        if (split_is_better(sc, order_idx, lw, best)) {
                            record_bin_split(prev_b, b, sc, lg, rg, lw, rw);
                            const double nbnd = sq / den - err;
                            if (nbnd > bound) bound = nbnd;
                        }
                    }
                }
            }
            l0 += h0;
            lw += bw;
            if (need_cnt) ln += int(hcnt[b]);
            prev_b = b;
        }
        if (first_b < 0 || first_b == prev_b) {
            if (first_b < 0 || is_exact || (BinShift == 0u && bconst[first_b])) return -1;
            return 0;
        }
        if (is_exact && bmin[prev_b] <= bmin[first_b] + ds.tolerance) return -1;
        return 1;
    }

    std::int64_t lcw_stack[32];
    std::vector<std::int64_t> lcw_extra;
    std::int64_t* __restrict lcw = lcw_stack;
    if (classes > 32) {
        lcw_extra.resize(std::size_t(classes));
        lcw = lcw_extra.data();
    }
    const double err = 64. * eps * dW;
    double bound = std::isfinite(best.score) ? (best.score + dW - err) : -1.;

    int first_b = -1, prev_b = -1;
    std::int64_t lw = 0, lsq = 0, rsq = 0;
    int ln = 0;

    for (int b = 0; b < nb; ++b) {
        const std::uint32_t* __restrict row = hw + std::size_t(b) * std::size_t(classes);
        std::int64_t bw = 0;
        for (int c = 0; c < classes; ++c) bw += row[c];
        if (bw == 0) continue;

        if (first_b < 0) {
            first_b = prev_b = b;
            for (int c = 0; c < classes; ++c) {
                const std::int64_t lc = row[c];
                const std::int64_t rc = total_cw[c] - lc;
                lcw[c] = lc;
                lsq += lc * lc;
                rsq += rc * rc;
            }
            lw = bw;
            if (need_cnt) ln = int(hcnt[b]);
            continue;
        }

        const bool gap_ok = !is_exact || (bmin[b] > bmin[prev_b] + ds.tolerance);
        if (gap_ok) {
            const bool cnt_ok = !need_cnt || (ln >= min_leaf && ln <= max_ln);
            const std::int64_t rw = total_w - lw;
            if (cnt_ok && double(lw) >= min_weight_leaf && double(rw) >= min_weight_leaf) {
                const double dlw = double(lw), drw = double(rw);
                const double num = std::fma(drw, double(lsq), dlw * double(rsq));
                const double den = dlw * drw;
                if (__builtin_expect(num >= bound * den, 0)) {
                    const double lg = gini_i64(lsq, lw);
                    const double rg = gini_i64(rsq, rw);
                    const double sc = std::fma(-drw, rg, -dlw * lg);
                    if (split_is_better(sc, order_idx, lw, best)) {
                        record_bin_split(prev_b, b, sc, lg, rg, lw, rw);
                        const double nbnd = num / den - err;
                        if (nbnd > bound) bound = nbnd;
                    }
                }
            }
        }
        // Branchless O(K) incremental lsq/rsq update (zero mispredicted branches!).
        for (int c = 0; c < classes; ++c) {
            const std::int64_t hc = row[c];
            const std::int64_t ol = lcw[c];
            const std::int64_t or_ = total_cw[c] - ol;
            lcw[c] = ol + hc;
            lsq += hc * (2 * ol + hc);
            rsq -= hc * (2 * or_ - hc);
        }
        lw += bw;
        if (need_cnt) ln += int(hcnt[b]);
        prev_b = b;
    }
    if (first_b < 0 || first_b == prev_b) {
        if (first_b < 0 || is_exact || (BinShift == 0u && bconst[first_b])) return -1;
        return 0;
    }
    if (is_exact && bmin[prev_b] <= bmin[first_b] + ds.tolerance) return -1;
    return 1;
}

// Stage 2: Exact zero-division coarse screen + exact convexity upper-bound + surviving-bin refine.
template <unsigned BinShift = 0>
inline void refine_int_quantile_feature(const ForestDataset& ds, int f, int order_idx,
                                        const TreeSample* __restrict s, int m,
                                        int classes, unsigned w_bits, std::uint32_t w_mask,
                                        std::int64_t total_w,
                                        const std::int64_t* __restrict total_cw,
                                        const std::uint32_t* __restrict hw,
                                        const std::uint32_t* __restrict hcnt,
                                        bool need_cnt, int min_leaf, double min_weight_leaf,
                                        IntTreeWorkspace& ws, IntBestSplit& best) {
    const int fine_nb = ds.n_bins[std::size_t(f)];
    const int nb = (BinShift == 0u) ? fine_nb : ((fine_nb + ((1 << BinShift) - 1)) >> BinShift);
    const std::uint8_t* bconst = ds.bin_const.data() + std::size_t(f) * 256u;
    const float* bmin = ds.bin_min.data() + std::size_t(f) * 256u;
    const float* bmax = ds.bin_max.data() + std::size_t(f) * 256u;
    const double dW = double(total_w);
    const double margin = 64. * eps * dW;
    const bool has_best = std::isfinite(best.score);
    const double coarse_target = has_best ? (best.score + dW - 2. * margin) : -1.;

    int surv_bins[256];
    int surv_bw[256];
    int n_surv = 0;
    std::int8_t bin_to_slot[256];
    std::memset(bin_to_slot, -1, std::size_t(nb));

    ws.prefix_cw.clear();
    ws.prefix_w.clear();
    ws.prefix_n.clear();

    if (classes == 2) {
        const std::int64_t t0 = total_cw[0], t1 = total_cw[1];
        std::int64_t l0 = 0, l1 = 0, lw = 0;
        int ln = 0;
        for (int b = 0; b < nb; ++b) {
            const std::int64_t h0 = hw[b * 2], h1 = hw[b * 2 + 1];
            const std::int64_t bw = h0 + h1;
            if (bw == 0) continue;
            const int bc = need_cnt ? int(hcnt[b]) : 0;
            const std::int64_t rw_after = total_w - lw - bw;
            const int rn_after = need_cnt ? (m - ln - bc) : 0;

            bool can_beat = (BinShift != 0u) || !bconst[b];
            if (can_beat && need_cnt) {
                if (bc < 2 || ln + bc - 1 < min_leaf || rn_after + bc - 1 < min_leaf) can_beat = false;
            }
            if (can_beat && min_weight_leaf > 0.) {
                if (double(lw + bw) < min_weight_leaf || double(rw_after + bw) < min_weight_leaf)
                    can_beat = false;
            }
            if (can_beat && (h0 == 0 || h1 == 0)) {
                const bool left_feas = (!need_cnt ? (lw > 0) : (ln >= min_leaf)) &&
                                       (double(lw) >= min_weight_leaf);
                const bool right_feas = (!need_cnt ? (rw_after > 0) : (rn_after >= min_leaf)) &&
                                        (double(rw_after) >= min_weight_leaf);
                if (left_feas && right_feas) can_beat = false;
            }
            if (can_beat && has_best) {
                const std::int64_t r0 = t0 - l0 - h0, r1 = t1 - l1 - h1;
                if (lw > 0 && rw_after > 0) {
                    const double lsq = double(l0 * l0 + l1 * l1);
                    const double rsq = double(r0 * r0 + r1 * r1);
                    const double dlw = double(lw), drw = double(rw_after);
                    if (std::fma(drw, lsq, dlw * rsq) < (coarse_target - double(bw)) * dlw * drw) {
                        can_beat = false;
                    }
                }
                if (can_beat) {
                    const double ub = bin_upper_bound_binary(
                        double(l0), double(l1), double(r0), double(r1),
                        double(h0), double(h1), dW);
                    if (ub + margin < best.score) can_beat = false;
                }
            }
            if (can_beat) {
                const int slot = n_surv++;
                surv_bins[slot] = b;
                surv_bw[slot] = int(std::min<std::int64_t>(bw, m));
                bin_to_slot[b] = std::int8_t(slot);
                ws.prefix_w.push_back(lw);
                ws.prefix_n.push_back(ln);
                ws.prefix_cw.push_back(l0);
                ws.prefix_cw.push_back(l1);
            }
            l0 += h0;
            l1 += h1;
            lw += bw;
            if (need_cnt) ln += bc;
        }
    } else {
        std::int64_t lcw_stack[32];
        std::int64_t rcw_stack[32];
        std::vector<std::int64_t> lcw_extra, rcw_extra;
        std::int64_t* __restrict lcw = lcw_stack;
        std::int64_t* __restrict rcw = rcw_stack;
        if (classes > 32) {
            lcw_extra.resize(std::size_t(classes));
            rcw_extra.resize(std::size_t(classes));
            lcw = lcw_extra.data();
            rcw = rcw_extra.data();
        }
        std::int64_t lsq = 0, rsq = 0;
        for (int c = 0; c < classes; ++c) {
            lcw[c] = 0;
            rcw[c] = total_cw[c];
            rsq += total_cw[c] * total_cw[c];
        }
        std::int64_t lw = 0;
        int ln = 0;

        for (int b = 0; b < nb; ++b) {
            const std::uint32_t* __restrict hrow = hw + std::size_t(b) * std::size_t(classes);
            // Single fused branchless loop: bw, nonzero_k, and rcw/rsq removal!
            std::int64_t bw = 0;
            int nonzero_k = 0;
            std::int64_t drsq = 0;
            for (int c = 0; c < classes; ++c) {
                const std::int64_t hc = hrow[c];
                bw += hc;
                nonzero_k += int(hc != 0);
                const std::int64_t old_r = rcw[c];
                rcw[c] = old_r - hc;
                drsq += hc * (2 * old_r - hc);
            }
            if (bw == 0) continue;
            rsq -= drsq;

            const int bc = need_cnt ? int(hcnt[b]) : 0;
            const std::int64_t rw_after = total_w - lw - bw;
            const int rn_after = need_cnt ? (m - ln - bc) : 0;

            bool can_beat = (BinShift != 0u) || !bconst[b];
            if (can_beat && need_cnt) {
                if (bc < 2 || ln + bc - 1 < min_leaf || rn_after + bc - 1 < min_leaf) can_beat = false;
            }
            if (can_beat && min_weight_leaf > 0.) {
                if (double(lw + bw) < min_weight_leaf || double(rw_after + bw) < min_weight_leaf)
                    can_beat = false;
            }
            if (can_beat && nonzero_k <= 1) {
                const bool left_feas = (!need_cnt ? (lw > 0) : (ln >= min_leaf)) &&
                                       (double(lw) >= min_weight_leaf);
                const bool right_feas = (!need_cnt ? (rw_after > 0) : (rn_after >= min_leaf)) &&
                                        (double(rw_after) >= min_weight_leaf);
                if (left_feas && right_feas) can_beat = false;
            }
            if (can_beat && has_best) {
                if (lw > 0 && rw_after > 0) {
                    const double dlw = double(lw), drw = double(rw_after);
                    if (std::fma(drw, double(lsq), dlw * double(rsq)) <
                        (coarse_target - double(bw)) * dlw * drw) {
                        can_beat = false;
                    }
                }
                if (can_beat) {
                    const double pL = lw > 0 ? double(lsq) / double(lw) : 0.;
                    const double pR = rw_after > 0 ? double(rsq) / double(rw_after) : 0.;
                    const double ub = bin_upper_bound_multi(
                        lcw, rcw, hrow, classes,
                        double(lw), double(rw_after), double(bw), pL, pR, dW);
                    if (ub + margin < best.score) can_beat = false;
                }
            }
            if (can_beat) {
                const int slot = n_surv++;
                surv_bins[slot] = b;
                surv_bw[slot] = int(std::min<std::int64_t>(bw, m));
                bin_to_slot[b] = std::int8_t(slot);
                ws.prefix_w.push_back(lw);
                ws.prefix_n.push_back(ln);
                for (int c = 0; c < classes; ++c) ws.prefix_cw.push_back(lcw[c]);
            }
            // Branchless lcw/lsq update!
            for (int c = 0; c < classes; ++c) {
                const std::int64_t hc = hrow[c];
                const std::int64_t old_l = lcw[c];
                lcw[c] = old_l + hc;
                lsq += hc * (2 * old_l + hc);
            }
            lw += bw;
            if (need_cnt) ln += bc;
        }
    }

    if (n_surv == 0) return;

    const std::uint8_t* __restrict qb = ds.col_q(f);
    const float* __restrict cx = ds.col_x(f);

    if (n_surv == 1) {
        const int sb = surv_bins[0];
        const std::uint8_t target = std::uint8_t(sb);
        const int cap_sb = need_cnt ? int(hcnt[sb]) : surv_bw[0];
        if (int(ws.sort_buf.size()) < cap_sb) ws.sort_buf.resize(std::size_t(cap_sb));
        SortSampleInt* __restrict dst_sb = ws.sort_buf.data();
        int cnt = 0;
        float lo = std::numeric_limits<float>::infinity();
        float hi = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < m; ++i) {
            const std::uint32_t r = s[i].row;
            if ((std::uint32_t(qb[r]) >> BinShift) == target) {
                const float v = cx[r];
                if constexpr (BinShift != 0u) {
                    if (v < lo) lo = v;
                    if (v > hi) hi = v;
                }
                dst_sb[cnt++] = {v, s[i].wl};
            }
        }
        if (cnt > 1) {
            if constexpr (BinShift == 0u) { lo = bmin[sb]; hi = bmax[sb]; }
            if (int(ws.sort_tmp.size()) < cnt) ws.sort_tmp.resize(std::size_t(cnt));
            SortSampleInt* sorted = sort_items_range(dst_sb, ws.sort_tmp.data(), cnt, lo, hi);
            scan_sorted_int(ds.tolerance, sorted, cnt, classes, w_bits, w_mask,
                            m, total_w, total_cw,
                            ws.prefix_n[0], ws.prefix_w[0], ws.prefix_cw.data(),
                            min_leaf, min_weight_leaf, f, order_idx, best);
        }
        return;
    }

    // Multiple surviving bins: ONE SINGLE PASS gather using exact hcnt (or upper bound surv_bw,
    // since every active row has integer weight >= 1 so count <= bw)!
    ws.multi_off.resize(std::size_t(n_surv + 1));
    int tot = 0;
    for (int sl = 0; sl < n_surv; ++sl) {
        ws.multi_off[std::size_t(sl)] = tot;
        tot += need_cnt ? int(hcnt[surv_bins[sl]]) : surv_bw[sl];
    }
    ws.multi_off[std::size_t(n_surv)] = tot;
    if (int(ws.multi_buf.size()) < tot) ws.multi_buf.resize(std::size_t(tot));
    ws.multi_pos.assign(ws.multi_off.begin(), ws.multi_off.begin() + n_surv);
    SortSampleInt* __restrict mbuf = ws.multi_buf.data();
    int* __restrict mpos = ws.multi_pos.data();
    for (int i = 0; i < m; ++i) {
        const std::uint32_t r = s[i].row;
        const std::int8_t sl = bin_to_slot[std::uint32_t(qb[r]) >> BinShift];
        if (sl >= 0) {
            mbuf[mpos[sl]++] = {cx[r], s[i].wl};
        }
    }

    for (int sl = 0; sl < n_surv; ++sl) {
        const int off = ws.multi_off[std::size_t(sl)];
        const int cnt = mpos[sl] - off;
        if (cnt <= 1) continue;
        SortSampleInt* ptr = ws.multi_buf.data() + off;
        float lo, hi;
        if constexpr (BinShift == 0u) {
            const int sb = surv_bins[sl];
            lo = bmin[sb];
            hi = bmax[sb];
        } else {
            lo = hi = ptr[0].value;
            for (int i = 1; i < cnt; ++i) {
                const float v = ptr[i].value;
                if (v < lo) lo = v;
                if (v > hi) hi = v;
            }
        }
        if (int(ws.sort_tmp.size()) < cnt) ws.sort_tmp.resize(std::size_t(cnt));
        SortSampleInt* sorted = sort_items_range(ptr, ws.sort_tmp.data(), cnt, lo, hi);
        scan_sorted_int(ds.tolerance, sorted, cnt, classes, w_bits, w_mask,
                        m, total_w, total_cw,
                        ws.prefix_n[std::size_t(sl)], ws.prefix_w[std::size_t(sl)],
                        ws.prefix_cw.data() + std::size_t(sl) * std::size_t(classes),
                        min_leaf, min_weight_leaf, f, order_idx, best);
    }
}

// Evaluate a single feature directly by gathering X_col[f] and linear range-bucket sorting in L1D.
// Returns false if feature is constant on this node, true otherwise.
inline bool eval_direct_int(const ForestDataset& ds, int f, int order_idx,
                            const TreeSample* __restrict s, int m,
                            int classes, unsigned w_bits, std::uint32_t w_mask,
                            std::int64_t total_w,
                            const std::int64_t* __restrict total_cw,
                            int min_leaf, double min_weight_leaf,
                            IntTreeWorkspace& ws, IntBestSplit& best) {
    const float* __restrict cx = ds.col_x(f);
    ws.sort_buf.resize(std::size_t(m));
    float lo = cx[s[0].row], hi = lo;
    ws.sort_buf[0] = {lo, s[0].wl};
    for (int i = 1; i < m; ++i) {
        const float v = cx[s[i].row];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
        ws.sort_buf[std::size_t(i)] = {v, s[i].wl};
    }
    if (hi <= lo + ds.tolerance) return false;
    if (int(ws.sort_tmp.size()) < m) ws.sort_tmp.resize(std::size_t(m));
    SortSampleInt* sorted = sort_items_range(ws.sort_buf.data(), ws.sort_tmp.data(), m, lo, hi);
    scan_sorted_int(ds.tolerance, sorted, m, classes, w_bits, w_mask,
                    m, total_w, total_cw, 0, 0, nullptr,
                    min_leaf, min_weight_leaf, f, order_idx, best);
    return true;
}

// Fast register-only evaluation for a Binary (2-value) feature.
// Returns false if constant on this node.
inline bool eval_binary_int(const ForestDataset& ds, int f, int order_idx,
                            const TreeSample* __restrict s, int m,
                            int classes, unsigned w_bits, std::uint32_t w_mask,
                            std::int64_t total_w,
                            const std::int64_t* __restrict total_cw,
                            int min_leaf, double min_weight_leaf,
                            IntBestSplit& best) noexcept {
    const std::uint8_t* __restrict qb = ds.col_q(f);
    int ones_n = 0;
    if (classes == 2) {
        std::int64_t r0 = 0, r1 = 0;
        for (int i = 0; i < m; ++i) {
            if (qb[s[i].row]) {
                ++ones_n;
                const std::uint32_t wl = s[i].wl;
                const std::int64_t w = std::int64_t(wl & w_mask);
                if ((wl >> w_bits) == 0u) r0 += w;
                else r1 += w;
            }
        }
        if (ones_n == 0 || ones_n == m) return false;
        const int ln = m - ones_n;
        const std::int64_t rw = r0 + r1, lw = total_w - rw;
        if (ln >= min_leaf && ones_n >= min_leaf &&
            double(lw) >= min_weight_leaf && double(rw) >= min_weight_leaf) {
            const std::int64_t l0 = total_cw[0] - r0, l1 = total_cw[1] - r1;
            const double lg = gini_i64(l0 * l0 + l1 * l1, lw);
            const double rg = gini_i64(r0 * r0 + r1 * r1, rw);
            const double sc = std::fma(-double(rw), rg, -double(lw) * lg);
            if (split_is_better(sc, order_idx, lw, best)) {
                best.score = sc;
                best.feature = f;
                best.order_idx = order_idx;
                best.by_bin = true;
                best.bin_cut = 0;
                best.bin_next = 1;
                best.threshold = ds.bin_thresh[std::size_t(f)];
                best.left_gini = lg;
                best.right_gini = rg;
                best.left_w = lw;
                best.right_w = rw;
            }
        }
        return true;
    }

    std::int64_t rcw_stack[32];
    std::vector<std::int64_t> rcw_extra;
    std::int64_t* __restrict rcw = rcw_stack;
    if (classes > 32) {
        rcw_extra.assign(std::size_t(classes), 0);
        rcw = rcw_extra.data();
    } else {
        std::fill_n(rcw, classes, 0);
    }
    std::int64_t rw = 0;
    for (int i = 0; i < m; ++i) {
        if (qb[s[i].row]) {
            ++ones_n;
            const std::uint32_t wl = s[i].wl;
            const std::int64_t w = std::int64_t(wl & w_mask);
            rcw[wl >> w_bits] += w;
            rw += w;
        }
    }
    if (ones_n == 0 || ones_n == m) return false;
    const int ln = m - ones_n;
    const std::int64_t lw = total_w - rw;
    if (ln >= min_leaf && ones_n >= min_leaf &&
        double(lw) >= min_weight_leaf && double(rw) >= min_weight_leaf) {
        std::int64_t lsq = 0, rsq = 0;
        for (int c = 0; c < classes; ++c) {
            const std::int64_t r = rcw[c], l = total_cw[c] - r;
            lsq += l * l;
            rsq += r * r;
        }
        const double lg = gini_i64(lsq, lw);
        const double rg = gini_i64(rsq, rw);
        const double sc = std::fma(-double(rw), rg, -double(lw) * lg);
        if (split_is_better(sc, order_idx, lw, best)) {
            best.score = sc;
            best.feature = f;
            best.order_idx = order_idx;
            best.by_bin = true;
            best.bin_cut = 0;
            best.bin_next = 1;
            best.threshold = ds.bin_thresh[std::size_t(f)];
            best.left_gini = lg;
            best.right_gini = rg;
            best.left_w = lw;
            best.right_w = rw;
        }
    }
    return true;
}

// Pack a 256-byte {0,1} seen array into a 4x64-bit bitmask and clear seen[0..255] to 0.
inline void pack_and_clear_seen256(std::uint8_t* __restrict seen, std::uint64_t mask[4]) noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
    static constexpr std::uint8_t kBitWeights[16] = {
        1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128
    };
    const uint8x16_t w = vld1q_u8(kBitWeights);
    const uint8x16_t zero = vdupq_n_u8(0);
    for (int g = 0; g < 4; ++g) {
        std::uint8_t* p = seen + g * 64;
        const uint8x16_t v0 = vmulq_u8(vld1q_u8(p + 0), w);
        const uint8x16_t v1 = vmulq_u8(vld1q_u8(p + 16), w);
        const uint8x16_t v2 = vmulq_u8(vld1q_u8(p + 32), w);
        const uint8x16_t v3 = vmulq_u8(vld1q_u8(p + 48), w);
        vst1q_u8(p + 0, zero);
        vst1q_u8(p + 16, zero);
        vst1q_u8(p + 32, zero);
        vst1q_u8(p + 48, zero);
        const uint8x16_t p01 = vpaddq_u8(v0, v1);
        const uint8x16_t p23 = vpaddq_u8(v2, v3);
        const uint8x16_t q0 = vpaddq_u8(p01, p23);
        const uint8x16_t r = vpaddq_u8(q0, q0);
        mask[g] = vgetq_lane_u64(vreinterpretq_u64_u8(r), 0);
    }
#else
    for (int g = 0; g < 4; ++g) {
        std::uint64_t bits = 0ULL;
        std::uint8_t* p = seen + g * 64;
        for (int i = 0; i < 64; ++i) {
            bits |= (std::uint64_t(p[i]) << i);
            p[i] = 0u;
        }
        mask[g] = bits;
    }
#endif
}

// Per-node active-class compression metadata (computed once per non-leaf node in ~5 ns).
struct NodeActiveClasses {
    int ak = 0;
    int stride = 0;
    int c0_ak2 = 0;
    bool compressed = false;
    std::uint8_t cmap[32];
    std::int64_t acw_buf[32];
    const std::int64_t* acw = nullptr;

    void init(const std::int64_t* __restrict cw, int k) noexcept {
        if (k <= 32) {
            ak = 0;
            c0_ak2 = 0;
            for (int c = 0; c < k; ++c) {
                if (cw[c] > 0) {
                    cmap[c] = std::uint8_t(ak);
                    acw_buf[ak] = cw[c];
                    if (ak == 0) c0_ak2 = c;
                    ++ak;
                } else {
                    cmap[c] = 0u;
                }
            }
            if (ak == 3) acw_buf[3] = 0;
            stride = (ak == 2) ? 2 : ((ak <= 4) ? 4 : ak);
            compressed = (ak < k);
            acw = acw_buf;
        } else {
            ak = k;
            stride = k;
            c0_ak2 = 0;
            compressed = false;
            acw = cw;
        }
    }
};

template <bool TwoBank, bool NeedCnt>
inline void clear_mask_bins(const std::uint64_t mask[4], int stride,
                            std::uint32_t* __restrict hw,
                            std::uint32_t* __restrict hw2,
                            std::uint32_t* __restrict hcnt) noexcept {
    const std::size_t bytes = std::size_t(stride) * sizeof(std::uint32_t);
    for (int w = 0; w < 4; ++w) {
        std::uint64_t bits = mask[w];
        while (bits) {
            const int b = (w << 6) + __builtin_ctzll(bits);
            bits &= bits - 1ULL;
            std::memset(hw + std::size_t(b) * std::size_t(stride), 0, bytes);
            if constexpr (TwoBank) {
                std::memset(hw2 + std::size_t(b) * std::size_t(stride), 0, bytes);
            }
            if constexpr (NeedCnt) hcnt[b] = 0u;
        }
    }
}

template <bool TwoBank, bool NeedCnt>
inline bool scan_zero_exact_ak2(
    const ForestDataset& ds, int f, int order_idx, int m,
    std::int64_t total_w, std::int64_t t0, std::int64_t t1,
    std::int64_t nz0, std::int64_t nz1, bool has_zero_prefix, int total_nz,
    const std::uint64_t mask[4],
    std::uint32_t* __restrict hw, std::uint32_t* __restrict hw2,
    std::uint32_t* __restrict hcnt,
    int min_leaf, double min_weight_leaf, IntBestSplit& best) noexcept {

    const std::uint64_t any = mask[0] | mask[1] | mask[2] | mask[3];
    if (!any) return false;
    const int n_pop = __builtin_popcountll(mask[0]) + __builtin_popcountll(mask[1]) +
                      __builtin_popcountll(mask[2]) + __builtin_popcountll(mask[3]);
    if (!has_zero_prefix && n_pop == 1) {
        for (int w = 0; w < 4; ++w) {
            if (mask[w]) {
                const int b = (w << 6) + __builtin_ctzll(mask[w]);
                hw[b * 2] = 0u;
                hw[b * 2 + 1] = 0u;
                if constexpr (TwoBank) {
                    hw2[b * 2] = 0u;
                    hw2[b * 2 + 1] = 0u;
                }
                if constexpr (NeedCnt) hcnt[b] = 0u;
                break;
            }
        }
        return false;
    }

    const float* bmin = ds.bin_min.data() + std::size_t(f) * 256u;
    const bool sep = ds.exact_sep[std::size_t(f)] != 0u;
    if (!sep) {
        int lo_b = 0, hi_b = 0;
        if (!has_zero_prefix) {
            for (int w = 0; w < 4; ++w) {
                if (mask[w]) { lo_b = (w << 6) + __builtin_ctzll(mask[w]); break; }
            }
        }
        for (int w = 3; w >= 0; --w) {
            if (mask[w]) { hi_b = (w << 6) + (63 - __builtin_clzll(mask[w])); break; }
        }
        if (!(bmin[hi_b] > bmin[lo_b] + ds.tolerance)) {
            clear_mask_bins<TwoBank, NeedCnt>(mask, 2, hw, hw2, hcnt);
            return false;
        }
    }

    const int max_ln = m - min_leaf;
    const double dW = double(total_w);
    double bound = -1.;
    const double err = 64. * eps * dW * dW;
    if (std::isfinite(best.score)) {
        const double parent_f = (double(t0) * double(t0) + double(t1) * double(t1)) / dW;
        const double diff = best.score + dW - parent_f;
        if (diff > 0.) bound = 0.5 * dW * diff - err;
    }
    std::int64_t l0 = has_zero_prefix ? (t0 - nz0) : 0;
    std::int64_t lw = has_zero_prefix ? (total_w - nz0 - nz1) : 0;
    int ln = has_zero_prefix ? (m - total_nz) : 0;
    int prev_b = has_zero_prefix ? 0 : -1;

    for (int w = 0; w < 4; ++w) {
        std::uint64_t bits = mask[w];
        while (bits) {
            const int b = (w << 6) + __builtin_ctzll(bits);
            bits &= bits - 1ULL;
            std::uint32_t* __restrict row = hw + (b << 1);
            std::int64_t h0 = row[0], h1 = row[1];
            row[0] = 0u;
            row[1] = 0u;
            if constexpr (TwoBank) {
                std::uint32_t* __restrict r2 = hw2 + (b << 1);
                h0 += r2[0];
                h1 += r2[1];
                r2[0] = 0u;
                r2[1] = 0u;
            }
            const int bc = NeedCnt ? int(hcnt[b]) : 0;
            if constexpr (NeedCnt) hcnt[b] = 0u;
            if (prev_b < 0) {
                prev_b = b;
                l0 = h0;
                lw = h0 + h1;
                ln = bc;
                continue;
            }
            if (sep || bmin[b] > bmin[prev_b] + ds.tolerance) {
                const bool cnt_ok = !NeedCnt || (ln >= min_leaf && ln <= max_ln);
                const std::int64_t rw = total_w - lw;
                if (cnt_ok && double(lw) >= min_weight_leaf && double(rw) >= min_weight_leaf) {
                    const double det = dW * double(l0) - double(lw) * double(t0);
                    const double sq = det * det;
                    const double den = double(lw) * double(rw);
                    if (__builtin_expect(sq >= bound * den, 0)) {
                        const std::int64_t l1 = lw - l0, r0 = t0 - l0, r1 = t1 - l1;
                        const double lg = gini_i64(l0 * l0 + l1 * l1, lw);
                        const double rg = gini_i64(r0 * r0 + r1 * r1, rw);
                        const double sc = std::fma(-double(rw), rg, -double(lw) * lg);
                        if (split_is_better(sc, order_idx, lw, best)) {
                            best.score = sc;
                            best.feature = f;
                            best.order_idx = order_idx;
                            best.by_bin = true;
                            best.bin_cut = prev_b;
                            best.bin_cut_lo = prev_b;
                            best.bin_next = b;
                            best.bin_next_hi = b;
                            best.threshold = (double(bmin[prev_b]) + double(bmin[b])) * .5;
                            best.left_gini = lg;
                            best.right_gini = rg;
                            best.left_w = lw;
                            best.right_w = rw;
                            const double nbnd = sq / den - err;
                            if (nbnd > bound) bound = nbnd;
                        }
                    }
                }
            }
            l0 += h0;
            lw += h0 + h1;
            if constexpr (NeedCnt) ln += bc;
            prev_b = b;
        }
    }
    return true;
}

template <bool TwoBank, bool NeedCnt>
inline bool scan_zero_exact_ak4(
    const ForestDataset& ds, int f, int order_idx, int m,
    std::int64_t total_w, const std::int64_t acw[4],
    const std::int64_t nz_cw[4], bool has_zero_prefix, int total_nz,
    const std::uint64_t mask[4],
    std::uint32_t* __restrict hw, std::uint32_t* __restrict hw2,
    std::uint32_t* __restrict hcnt,
    int min_leaf, double min_weight_leaf, IntBestSplit& best) noexcept {

    const std::uint64_t any = mask[0] | mask[1] | mask[2] | mask[3];
    if (!any) return false;
    const int n_pop = __builtin_popcountll(mask[0]) + __builtin_popcountll(mask[1]) +
                      __builtin_popcountll(mask[2]) + __builtin_popcountll(mask[3]);
    if (!has_zero_prefix && n_pop == 1) {
        for (int w = 0; w < 4; ++w) {
            if (mask[w]) {
                const int b = (w << 6) + __builtin_ctzll(mask[w]);
                std::uint32_t* r = hw + (b << 2);
                r[0] = r[1] = r[2] = r[3] = 0u;
                if constexpr (TwoBank) {
                    std::uint32_t* r2 = hw2 + (b << 2);
                    r2[0] = r2[1] = r2[2] = r2[3] = 0u;
                }
                if constexpr (NeedCnt) hcnt[b] = 0u;
                break;
            }
        }
        return false;
    }

    const float* bmin = ds.bin_min.data() + std::size_t(f) * 256u;
    const bool sep = ds.exact_sep[std::size_t(f)] != 0u;
    if (!sep) {
        int lo_b = 0, hi_b = 0;
        if (!has_zero_prefix) {
            for (int w = 0; w < 4; ++w) {
                if (mask[w]) { lo_b = (w << 6) + __builtin_ctzll(mask[w]); break; }
            }
        }
        for (int w = 3; w >= 0; --w) {
            if (mask[w]) { hi_b = (w << 6) + (63 - __builtin_clzll(mask[w])); break; }
        }
        if (!(bmin[hi_b] > bmin[lo_b] + ds.tolerance)) {
            clear_mask_bins<TwoBank, NeedCnt>(mask, 4, hw, hw2, hcnt);
            return false;
        }
    }

    const int max_ln = m - min_leaf;
    const double dW = double(total_w);
    const double err = 64. * eps * dW;
    double bound = std::isfinite(best.score) ? (best.score + dW - err) : -1.;
    const std::int64_t t0 = acw[0], t1 = acw[1], t2 = acw[2], t3 = acw[3];
    std::int64_t l0 = 0, l1 = 0, l2 = 0, l3 = 0, lw = 0, lsq = 0, rsq = 0;
    int ln = 0;
    int prev_b = -1;
    if (has_zero_prefix) {
        prev_b = 0;
        ln = m - total_nz;
        l0 = t0 - nz_cw[0];
        l1 = t1 - nz_cw[1];
        l2 = t2 - nz_cw[2];
        l3 = t3 - nz_cw[3];
        lw = l0 + l1 + l2 + l3;
        lsq = l0 * l0 + l1 * l1 + l2 * l2 + l3 * l3;
        rsq = nz_cw[0] * nz_cw[0] + nz_cw[1] * nz_cw[1] +
              nz_cw[2] * nz_cw[2] + nz_cw[3] * nz_cw[3];
    }

    for (int w = 0; w < 4; ++w) {
        std::uint64_t bits = mask[w];
        while (bits) {
            const int b = (w << 6) + __builtin_ctzll(bits);
            bits &= bits - 1ULL;
            std::uint32_t* __restrict row = hw + (b << 2);
            std::int64_t h0 = row[0], h1 = row[1], h2 = row[2], h3 = row[3];
            row[0] = 0u; row[1] = 0u; row[2] = 0u; row[3] = 0u;
            if constexpr (TwoBank) {
                std::uint32_t* __restrict r2 = hw2 + (b << 2);
                h0 += r2[0]; h1 += r2[1]; h2 += r2[2]; h3 += r2[3];
                r2[0] = 0u; r2[1] = 0u; r2[2] = 0u; r2[3] = 0u;
            }
            const int bc = NeedCnt ? int(hcnt[b]) : 0;
            if constexpr (NeedCnt) hcnt[b] = 0u;
            if (prev_b < 0) {
                prev_b = b;
                l0 = h0; l1 = h1; l2 = h2; l3 = h3;
                lw = h0 + h1 + h2 + h3;
                lsq = l0 * l0 + l1 * l1 + l2 * l2 + l3 * l3;
                const std::int64_t r0 = t0 - l0, r1 = t1 - l1, r2_ = t2 - l2, r3 = t3 - l3;
                rsq = r0 * r0 + r1 * r1 + r2_ * r2_ + r3 * r3;
                ln = bc;
                continue;
            }
            if (sep || bmin[b] > bmin[prev_b] + ds.tolerance) {
                const bool cnt_ok = !NeedCnt || (ln >= min_leaf && ln <= max_ln);
                const std::int64_t rw = total_w - lw;
                if (cnt_ok && double(lw) >= min_weight_leaf && double(rw) >= min_weight_leaf) {
                    const double dlw = double(lw), drw = double(rw);
                    const double num = std::fma(drw, double(lsq), dlw * double(rsq));
                    const double den = dlw * drw;
                    if (__builtin_expect(num >= bound * den, 0)) {
                        const double lg = gini_i64(lsq, lw);
                        const double rg = gini_i64(rsq, rw);
                        const double sc = std::fma(-drw, rg, -dlw * lg);
                        if (split_is_better(sc, order_idx, lw, best)) {
                            best.score = sc;
                            best.feature = f;
                            best.order_idx = order_idx;
                            best.by_bin = true;
                            best.bin_cut = prev_b;
                            best.bin_cut_lo = prev_b;
                            best.bin_next = b;
                            best.bin_next_hi = b;
                            best.threshold = (double(bmin[prev_b]) + double(bmin[b])) * .5;
                            best.left_gini = lg;
                            best.right_gini = rg;
                            best.left_w = lw;
                            best.right_w = rw;
                            const double nbnd = num / den - err;
                            if (nbnd > bound) bound = nbnd;
                        }
                    }
                }
            }
            lsq += h0 * (2 * l0 + h0) + h1 * (2 * l1 + h1) +
                   h2 * (2 * l2 + h2) + h3 * (2 * l3 + h3);
            rsq -= h0 * (2 * (t0 - l0) - h0) + h1 * (2 * (t1 - l1) - h1) +
                   h2 * (2 * (t2 - l2) - h2) + h3 * (2 * (t3 - l3) - h3);
            l0 += h0; l1 += h1; l2 += h2; l3 += h3;
            lw += h0 + h1 + h2 + h3;
            if constexpr (NeedCnt) ln += bc;
            prev_b = b;
        }
    }
    return true;
}

template <bool TwoBank, bool NeedCnt>
inline bool scan_zero_exact_gen(
    const ForestDataset& ds, int f, int order_idx, int m, int ak,
    std::int64_t total_w, const std::int64_t* __restrict acw,
    const std::int64_t* __restrict nz_cw, bool has_zero_prefix, int total_nz,
    const std::uint64_t mask[4],
    std::uint32_t* __restrict hw, std::uint32_t* __restrict hw2,
    std::uint32_t* __restrict hcnt,
    int min_leaf, double min_weight_leaf, IntBestSplit& best) noexcept {

    const std::uint64_t any = mask[0] | mask[1] | mask[2] | mask[3];
    if (!any) return false;
    const int n_pop = __builtin_popcountll(mask[0]) + __builtin_popcountll(mask[1]) +
                      __builtin_popcountll(mask[2]) + __builtin_popcountll(mask[3]);
    if (!has_zero_prefix && n_pop == 1) {
        for (int w = 0; w < 4; ++w) {
            if (mask[w]) {
                const int b = (w << 6) + __builtin_ctzll(mask[w]);
                const std::size_t bytes = std::size_t(ak) * sizeof(std::uint32_t);
                std::memset(hw + std::size_t(b) * std::size_t(ak), 0, bytes);
                if constexpr (TwoBank) {
                    std::memset(hw2 + std::size_t(b) * std::size_t(ak), 0, bytes);
                }
                if constexpr (NeedCnt) hcnt[b] = 0u;
                break;
            }
        }
        return false;
    }

    const float* bmin = ds.bin_min.data() + std::size_t(f) * 256u;
    const bool sep = ds.exact_sep[std::size_t(f)] != 0u;
    if (!sep) {
        int lo_b = 0, hi_b = 0;
        if (!has_zero_prefix) {
            for (int w = 0; w < 4; ++w) {
                if (mask[w]) { lo_b = (w << 6) + __builtin_ctzll(mask[w]); break; }
            }
        }
        for (int w = 3; w >= 0; --w) {
            if (mask[w]) { hi_b = (w << 6) + (63 - __builtin_clzll(mask[w])); break; }
        }
        if (!(bmin[hi_b] > bmin[lo_b] + ds.tolerance)) {
            clear_mask_bins<TwoBank, NeedCnt>(mask, ak, hw, hw2, hcnt);
            return false;
        }
    }

    std::int64_t lcw_stack[32];
    std::vector<std::int64_t> lcw_extra;
    std::int64_t* __restrict lcw = lcw_stack;
    if (ak > 32) {
        lcw_extra.resize(std::size_t(ak));
        lcw = lcw_extra.data();
    }
    const int max_ln = m - min_leaf;
    const double dW = double(total_w);
    const double err = 64. * eps * dW;
    double bound = std::isfinite(best.score) ? (best.score + dW - err) : -1.;
    std::int64_t lw = 0, lsq = 0, rsq = 0;
    int ln = 0;
    int prev_b = -1;
    if (has_zero_prefix) {
        prev_b = 0;
        ln = m - total_nz;
        for (int c = 0; c < ak; ++c) {
            const std::int64_t rc = nz_cw[c];
            const std::int64_t lc = acw[c] - rc;
            lcw[c] = lc;
            lw += lc;
            lsq += lc * lc;
            rsq += rc * rc;
        }
    }

    for (int w = 0; w < 4; ++w) {
        std::uint64_t bits = mask[w];
        while (bits) {
            const int b = (w << 6) + __builtin_ctzll(bits);
            bits &= bits - 1ULL;
            std::uint32_t* __restrict row = hw + std::size_t(b) * std::size_t(ak);
            std::uint32_t* __restrict r2 = TwoBank ? (hw2 + std::size_t(b) * std::size_t(ak)) : nullptr;
            const int bc = NeedCnt ? int(hcnt[b]) : 0;
            if constexpr (NeedCnt) hcnt[b] = 0u;
            if (prev_b < 0) {
                prev_b = b;
                for (int c = 0; c < ak; ++c) {
                    std::int64_t lc = row[c];
                    row[c] = 0u;
                    if constexpr (TwoBank) { lc += r2[c]; r2[c] = 0u; }
                    const std::int64_t rc = acw[c] - lc;
                    lcw[c] = lc;
                    lw += lc;
                    lsq += lc * lc;
                    rsq += rc * rc;
                }
                ln = bc;
                continue;
            }
            if (sep || bmin[b] > bmin[prev_b] + ds.tolerance) {
                const bool cnt_ok = !NeedCnt || (ln >= min_leaf && ln <= max_ln);
                const std::int64_t rw = total_w - lw;
                if (cnt_ok && double(lw) >= min_weight_leaf && double(rw) >= min_weight_leaf) {
                    const double dlw = double(lw), drw = double(rw);
                    const double num = std::fma(drw, double(lsq), dlw * double(rsq));
                    const double den = dlw * drw;
                    if (__builtin_expect(num >= bound * den, 0)) {
                        const double lg = gini_i64(lsq, lw);
                        const double rg = gini_i64(rsq, rw);
                        const double sc = std::fma(-drw, rg, -dlw * lg);
                        if (split_is_better(sc, order_idx, lw, best)) {
                            best.score = sc;
                            best.feature = f;
                            best.order_idx = order_idx;
                            best.by_bin = true;
                            best.bin_cut = prev_b;
                            best.bin_cut_lo = prev_b;
                            best.bin_next = b;
                            best.bin_next_hi = b;
                            best.threshold = (double(bmin[prev_b]) + double(bmin[b])) * .5;
                            best.left_gini = lg;
                            best.right_gini = rg;
                            best.left_w = lw;
                            best.right_w = rw;
                            const double nbnd = num / den - err;
                            if (nbnd > bound) bound = nbnd;
                        }
                    }
                }
            }
            for (int c = 0; c < ak; ++c) {
                std::int64_t hc = row[c];
                row[c] = 0u;
                if constexpr (TwoBank) { hc += r2[c]; r2[c] = 0u; }
                const std::int64_t ol = lcw[c];
                const std::int64_t or_ = acw[c] - ol;
                lcw[c] = ol + hc;
                lw += hc;
                lsq += hc * (2 * ol + hc);
                rsq -= hc * (2 * or_ - hc);
            }
            if constexpr (NeedCnt) ln += bc;
            prev_b = b;
        }
    }
    return true;
}

template <typename NodeWlT>
inline void accumulate_exact_csc(
    const ForestDataset& ds, int f, int m, int stride,
    unsigned w_bits, std::uint32_t w_mask, bool need_cnt,
    const NodeWlT* __restrict nw,
    std::uint32_t* __restrict hw, std::uint32_t* __restrict hcnt,
    std::int64_t* __restrict nz_cw, std::uint8_t* __restrict seen,
    std::uint64_t mask[4], int& total_nz_out) noexcept {

    const std::uint32_t* __restrict csc = ds.csc_data.data() + ds.csc_off[std::size_t(f)];
    const int nnz = ds.csc_nnz[std::size_t(f)];
    const std::uint32_t st = std::uint32_t(stride);
    int total_nz = 0;

    if (m * 8 >= ds.rows) {
        // Dense node membership (>12.5% of dataset): 100% branchless sequential CSC scan!
        for (int p = 0; p < nnz; ++p) {
            const std::uint32_t e = csc[p];
            const std::uint32_t wl = std::uint32_t(nw[e >> 8]);
            const std::uint32_t nz = (wl != 0u);
            const std::uint32_t b = e & 255u;
            const std::uint32_t c = wl >> w_bits;
            const std::uint32_t w = wl & w_mask;
            hw[b * st + c] += w;
            nz_cw[c] += std::int64_t(w);
            seen[b] |= std::uint8_t(nz);
            total_nz += int(nz);
            if (need_cnt) hcnt[b] += nz;
        }
        if (total_nz > 0) pack_and_clear_seen256(seen, mask);
    } else {
        // Sparse node membership (<12.5% of dataset): 4x-unrolled skip!
        auto hit = [&](std::uint32_t e, std::uint32_t wl) noexcept {
            const std::uint32_t b = e & 255u;
            const std::uint32_t c = wl >> w_bits;
            const std::uint32_t w = wl & w_mask;
            hw[b * st + c] += w;
            nz_cw[c] += std::int64_t(w);
            seen[b] = 1u;
            ++total_nz;
            if (need_cnt) ++hcnt[b];
        };
        int p = 0;
        for (; p + 4 <= nnz; p += 4) {
            const std::uint32_t e0 = csc[p + 0], e1 = csc[p + 1], e2 = csc[p + 2], e3 = csc[p + 3];
            const std::uint32_t w0 = nw[e0 >> 8], w1 = nw[e1 >> 8], w2 = nw[e2 >> 8], w3 = nw[e3 >> 8];
            if ((w0 | w1 | w2 | w3) == 0u) continue;
            if (w0) hit(e0, w0);
            if (w1) hit(e1, w1);
            if (w2) hit(e2, w2);
            if (w3) hit(e3, w3);
        }
        for (; p < nnz; ++p) {
            const std::uint32_t e = csc[p];
            const std::uint32_t wl = nw[e >> 8];
            if (wl) hit(e, wl);
        }
        if (total_nz > 0) pack_and_clear_seen256(seen, mask);
    }
    total_nz_out = total_nz;
}

// Unified ExactBinned evaluator (works for ANY node size m >= 3, dense or sparse!):
//   - Active-class compression (specialized ak==2, ak<=4 stride-4, and generic ak)
//   - Adaptive branchless CSC + L1D node_wl when csc_nnz[f] < 0.75 * m
//   - 4x-unrolled bin-0 skipping when >= 80% zeros
//   - 2-bank branchless accumulation + write-only seen[256] + 16-op NEON bitmask pack
//   - On-the-fly zeroing of populated bins only (zero memset, zero std::sort!)
inline bool eval_exact_binned_int(
    const ForestDataset& ds, int f, int order_idx,
    const TreeSample* __restrict s, int m, int classes,
    const NodeActiveClasses& act,
    unsigned w_bits, std::uint32_t w_mask,
    std::int64_t total_w, bool need_cnt, int min_leaf, double min_weight_leaf,
    bool can_csc8, bool can_csc16, bool& nwl_ready,
    IntTreeWorkspace& ws, IntBestSplit& best) noexcept {

    const int ak = act.ak;
    const int stride = act.stride;
    std::uint32_t* __restrict hw = ws.sparse_w.data();
    std::uint32_t* __restrict hw2 = ws.sparse_w2.data();
    std::uint32_t* __restrict hcnt = ws.sparse_cnt.data();
    std::uint8_t* __restrict seen = ws.seen;

    std::uint64_t mask[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    std::int64_t nz_cw_stack[32];
    std::vector<std::int64_t> nz_cw_extra;
    std::int64_t* __restrict nz_cw = nz_cw_stack;
    int total_nz = 0;
    bool has_zero_pref = false;
    bool used_two_bank = false;

    const int cnnz = ds.csc_nnz[std::size_t(f)];
    const bool use_csc = (can_csc8 || can_csc16) && m >= 128 && cnnz > 0 && (cnnz * 4 < m * 3);

    if (use_csc || ds.very_sparse[std::size_t(f)]) {
        if (ak > 32) {
            nz_cw_extra.assign(std::size_t(ak), 0);
            nz_cw = nz_cw_extra.data();
        } else {
            std::fill_n(nz_cw, stride, 0);
        }
    }

    if (use_csc) {
        if (!nwl_ready) {
            if (can_csc8) {
                std::uint8_t* __restrict nw = ws.node_wl8.data();
                if (!act.compressed) {
                    for (int i = 0; i < m; ++i) nw[s[i].row] = std::uint8_t(s[i].wl);
                } else {
                    for (int i = 0; i < m; ++i) {
                        const std::uint32_t wl = s[i].wl;
                        nw[s[i].row] = std::uint8_t(
                            (std::uint32_t(act.cmap[wl >> w_bits]) << w_bits) | (wl & w_mask));
                    }
                }
            } else {
                std::uint16_t* __restrict nw = ws.node_wl16.data();
                if (!act.compressed) {
                    for (int i = 0; i < m; ++i) nw[s[i].row] = std::uint16_t(s[i].wl);
                } else {
                    for (int i = 0; i < m; ++i) {
                        const std::uint32_t wl = s[i].wl;
                        nw[s[i].row] = std::uint16_t(
                            (std::uint32_t(act.cmap[wl >> w_bits]) << w_bits) | (wl & w_mask));
                    }
                }
            }
            nwl_ready = true;
        }
        if (can_csc8) {
            accumulate_exact_csc(ds, f, m, stride, w_bits, w_mask, need_cnt,
                                 ws.node_wl8.data(), hw, hcnt, nz_cw, seen, mask, total_nz);
        } else {
            accumulate_exact_csc(ds, f, m, stride, w_bits, w_mask, need_cnt,
                                 ws.node_wl16.data(), hw, hcnt, nz_cw, seen, mask, total_nz);
        }
        if (total_nz == 0) return false;
        has_zero_pref = (total_nz < m);
    } else if (ds.very_sparse[std::size_t(f)]) {
        const std::uint8_t* __restrict qb = ds.col_q(f);
        const std::uint32_t st = std::uint32_t(stride);
        const std::uint32_t u0 = std::uint32_t(act.c0_ak2);
        const bool use_seen = (m >= 32);
        auto add = [&](std::uint32_t b, std::uint32_t wl) noexcept {
            const std::uint32_t c =
                (ak == 2) ? std::uint32_t((wl >> w_bits) != u0)
                          : (act.compressed ? std::uint32_t(act.cmap[wl >> w_bits]) : (wl >> w_bits));
            const std::uint32_t w = wl & w_mask;
            hw[b * st + c] += w;
            nz_cw[c] += std::int64_t(w);
            if (use_seen) seen[b] = 1u;
            else mask[b >> 6] |= (1ULL << (b & 63u));
            ++total_nz;
            if (need_cnt) ++hcnt[b];
        };
        int i = 0;
        for (; i + 4 <= m; i += 4) {
            const std::uint32_t b0 = qb[s[i + 0].row];
            const std::uint32_t b1 = qb[s[i + 1].row];
            const std::uint32_t b2 = qb[s[i + 2].row];
            const std::uint32_t b3 = qb[s[i + 3].row];
            if ((b0 | b1 | b2 | b3) == 0u) continue;
            if (b0) add(b0, s[i + 0].wl);
            if (b1) add(b1, s[i + 1].wl);
            if (b2) add(b2, s[i + 2].wl);
            if (b3) add(b3, s[i + 3].wl);
        }
        for (; i < m; ++i) {
            const std::uint32_t b = qb[s[i].row];
            if (b) add(b, s[i].wl);
        }
        if (total_nz == 0) return false;
        if (use_seen) pack_and_clear_seen256(seen, mask);
        has_zero_pref = (total_nz < m);
    } else {
        const std::uint8_t* __restrict qb = ds.col_q(f);
        const std::uint32_t u0 = std::uint32_t(act.c0_ak2);
        if (m >= 128 && !need_cnt) {
            used_two_bank = true;
            if (ak == 2) {
                int i = 0;
                for (; i + 4 <= m; i += 4) {
                    const std::uint32_t b0 = qb[s[i + 0].row], b1 = qb[s[i + 1].row];
                    const std::uint32_t b2 = qb[s[i + 2].row], b3 = qb[s[i + 3].row];
                    const std::uint32_t wl0 = s[i + 0].wl, wl1 = s[i + 1].wl;
                    const std::uint32_t wl2 = s[i + 2].wl, wl3 = s[i + 3].wl;
                    hw[(b0 << 1) + ((wl0 >> w_bits) != u0)] += (wl0 & w_mask); seen[b0] = 1u;
                    hw2[(b1 << 1) + ((wl1 >> w_bits) != u0)] += (wl1 & w_mask); seen[b1] = 1u;
                    hw[(b2 << 1) + ((wl2 >> w_bits) != u0)] += (wl2 & w_mask); seen[b2] = 1u;
                    hw2[(b3 << 1) + ((wl3 >> w_bits) != u0)] += (wl3 & w_mask); seen[b3] = 1u;
                }
                for (; i < m; ++i) {
                    const std::uint32_t b = qb[s[i].row], wl = s[i].wl;
                    hw[(b << 1) + ((wl >> w_bits) != u0)] += (wl & w_mask);
                    seen[b] = 1u;
                }
            } else if (ak <= 4) {
                int i = 0;
                for (; i + 4 <= m; i += 4) {
                    const std::uint32_t b0 = qb[s[i + 0].row], b1 = qb[s[i + 1].row];
                    const std::uint32_t b2 = qb[s[i + 2].row], b3 = qb[s[i + 3].row];
                    const std::uint32_t wl0 = s[i + 0].wl, wl1 = s[i + 1].wl;
                    const std::uint32_t wl2 = s[i + 2].wl, wl3 = s[i + 3].wl;
                    hw[(b0 << 2) + act.cmap[wl0 >> w_bits]] += (wl0 & w_mask); seen[b0] = 1u;
                    hw2[(b1 << 2) + act.cmap[wl1 >> w_bits]] += (wl1 & w_mask); seen[b1] = 1u;
                    hw[(b2 << 2) + act.cmap[wl2 >> w_bits]] += (wl2 & w_mask); seen[b2] = 1u;
                    hw2[(b3 << 2) + act.cmap[wl3 >> w_bits]] += (wl3 & w_mask); seen[b3] = 1u;
                }
                for (; i < m; ++i) {
                    const std::uint32_t b = qb[s[i].row], wl = s[i].wl;
                    hw[(b << 2) + act.cmap[wl >> w_bits]] += (wl & w_mask);
                    seen[b] = 1u;
                }
            } else if (!act.compressed) {
                const std::uint32_t ku = std::uint32_t(classes);
                int i = 0;
                for (; i + 4 <= m; i += 4) {
                    const std::uint32_t b0 = qb[s[i + 0].row], b1 = qb[s[i + 1].row];
                    const std::uint32_t b2 = qb[s[i + 2].row], b3 = qb[s[i + 3].row];
                    const std::uint32_t wl0 = s[i + 0].wl, wl1 = s[i + 1].wl;
                    const std::uint32_t wl2 = s[i + 2].wl, wl3 = s[i + 3].wl;
                    hw[b0 * ku + (wl0 >> w_bits)] += (wl0 & w_mask); seen[b0] = 1u;
                    hw2[b1 * ku + (wl1 >> w_bits)] += (wl1 & w_mask); seen[b1] = 1u;
                    hw[b2 * ku + (wl2 >> w_bits)] += (wl2 & w_mask); seen[b2] = 1u;
                    hw2[b3 * ku + (wl3 >> w_bits)] += (wl3 & w_mask); seen[b3] = 1u;
                }
                for (; i < m; ++i) {
                    const std::uint32_t b = qb[s[i].row], wl = s[i].wl;
                    hw[b * ku + (wl >> w_bits)] += (wl & w_mask);
                    seen[b] = 1u;
                }
            } else {
                const std::uint32_t aku = std::uint32_t(ak);
                int i = 0;
                for (; i + 4 <= m; i += 4) {
                    const std::uint32_t b0 = qb[s[i + 0].row], b1 = qb[s[i + 1].row];
                    const std::uint32_t b2 = qb[s[i + 2].row], b3 = qb[s[i + 3].row];
                    const std::uint32_t wl0 = s[i + 0].wl, wl1 = s[i + 1].wl;
                    const std::uint32_t wl2 = s[i + 2].wl, wl3 = s[i + 3].wl;
                    hw[b0 * aku + act.cmap[wl0 >> w_bits]] += (wl0 & w_mask); seen[b0] = 1u;
                    hw2[b1 * aku + act.cmap[wl1 >> w_bits]] += (wl1 & w_mask); seen[b1] = 1u;
                    hw[b2 * aku + act.cmap[wl2 >> w_bits]] += (wl2 & w_mask); seen[b2] = 1u;
                    hw2[b3 * aku + act.cmap[wl3 >> w_bits]] += (wl3 & w_mask); seen[b3] = 1u;
                }
                for (; i < m; ++i) {
                    const std::uint32_t b = qb[s[i].row], wl = s[i].wl;
                    hw[b * aku + act.cmap[wl >> w_bits]] += (wl & w_mask);
                    seen[b] = 1u;
                }
            }
            pack_and_clear_seen256(seen, mask);
        } else if (m >= 16 && !need_cnt) {
            if (ak == 2) {
                int i = 0;
                for (; i + 4 <= m; i += 4) {
                    const std::uint32_t b0 = qb[s[i + 0].row], b1 = qb[s[i + 1].row];
                    const std::uint32_t b2 = qb[s[i + 2].row], b3 = qb[s[i + 3].row];
                    const std::uint32_t wl0 = s[i + 0].wl, wl1 = s[i + 1].wl;
                    const std::uint32_t wl2 = s[i + 2].wl, wl3 = s[i + 3].wl;
                    hw[(b0 << 1) + ((wl0 >> w_bits) != u0)] += (wl0 & w_mask); seen[b0] = 1u;
                    hw[(b1 << 1) + ((wl1 >> w_bits) != u0)] += (wl1 & w_mask); seen[b1] = 1u;
                    hw[(b2 << 1) + ((wl2 >> w_bits) != u0)] += (wl2 & w_mask); seen[b2] = 1u;
                    hw[(b3 << 1) + ((wl3 >> w_bits) != u0)] += (wl3 & w_mask); seen[b3] = 1u;
                }
                for (; i < m; ++i) {
                    const std::uint32_t b = qb[s[i].row], wl = s[i].wl;
                    hw[(b << 1) + ((wl >> w_bits) != u0)] += (wl & w_mask);
                    seen[b] = 1u;
                }
            } else if (ak <= 4) {
                int i = 0;
                for (; i + 4 <= m; i += 4) {
                    const std::uint32_t b0 = qb[s[i + 0].row], b1 = qb[s[i + 1].row];
                    const std::uint32_t b2 = qb[s[i + 2].row], b3 = qb[s[i + 3].row];
                    const std::uint32_t wl0 = s[i + 0].wl, wl1 = s[i + 1].wl;
                    const std::uint32_t wl2 = s[i + 2].wl, wl3 = s[i + 3].wl;
                    hw[(b0 << 2) + act.cmap[wl0 >> w_bits]] += (wl0 & w_mask); seen[b0] = 1u;
                    hw[(b1 << 2) + act.cmap[wl1 >> w_bits]] += (wl1 & w_mask); seen[b1] = 1u;
                    hw[(b2 << 2) + act.cmap[wl2 >> w_bits]] += (wl2 & w_mask); seen[b2] = 1u;
                    hw[(b3 << 2) + act.cmap[wl3 >> w_bits]] += (wl3 & w_mask); seen[b3] = 1u;
                }
                for (; i < m; ++i) {
                    const std::uint32_t b = qb[s[i].row], wl = s[i].wl;
                    hw[(b << 2) + act.cmap[wl >> w_bits]] += (wl & w_mask);
                    seen[b] = 1u;
                }
            } else if (!act.compressed) {
                const std::uint32_t ku = std::uint32_t(classes);
                for (int i = 0; i < m; ++i) {
                    const std::uint32_t b = qb[s[i].row], wl = s[i].wl;
                    hw[b * ku + (wl >> w_bits)] += (wl & w_mask);
                    seen[b] = 1u;
                }
            } else {
                const std::uint32_t aku = std::uint32_t(ak);
                for (int i = 0; i < m; ++i) {
                    const std::uint32_t b = qb[s[i].row], wl = s[i].wl;
                    hw[b * aku + act.cmap[wl >> w_bits]] += (wl & w_mask);
                    seen[b] = 1u;
                }
            }
            pack_and_clear_seen256(seen, mask);
        } else {
            const std::uint32_t st = std::uint32_t(stride);
            for (int i = 0; i < m; ++i) {
                const std::uint32_t b = qb[s[i].row];
                const std::uint32_t wl = s[i].wl;
                const std::uint32_t c =
                    (ak == 2) ? std::uint32_t((wl >> w_bits) != u0)
                              : (act.compressed ? std::uint32_t(act.cmap[wl >> w_bits]) : (wl >> w_bits));
                hw[b * st + c] += (wl & w_mask);
                mask[b >> 6] |= (1ULL << (b & 63u));
                if (need_cnt) ++hcnt[b];
            }
        }
        total_nz = m;
        has_zero_pref = false;
    }

    if (used_two_bank) {
        if (ak == 2) {
            return scan_zero_exact_ak2<true, false>(
                ds, f, order_idx, m, total_w, act.acw[0], act.acw[1],
                nz_cw[0], nz_cw[1], has_zero_pref, total_nz, mask, hw, hw2, hcnt,
                min_leaf, min_weight_leaf, best);
        }
        if (ak <= 4) {
            return scan_zero_exact_ak4<true, false>(
                ds, f, order_idx, m, total_w, act.acw, nz_cw,
                has_zero_pref, total_nz, mask, hw, hw2, hcnt,
                min_leaf, min_weight_leaf, best);
        }
        return scan_zero_exact_gen<true, false>(
            ds, f, order_idx, m, ak, total_w, act.acw, nz_cw,
            has_zero_pref, total_nz, mask, hw, hw2, hcnt,
            min_leaf, min_weight_leaf, best);
    }

    if (!need_cnt) {
        if (ak == 2) {
            return scan_zero_exact_ak2<false, false>(
                ds, f, order_idx, m, total_w, act.acw[0], act.acw[1],
                nz_cw[0], nz_cw[1], has_zero_pref, total_nz, mask, hw, nullptr, hcnt,
                min_leaf, min_weight_leaf, best);
        }
        if (ak <= 4) {
            return scan_zero_exact_ak4<false, false>(
                ds, f, order_idx, m, total_w, act.acw, nz_cw,
                has_zero_pref, total_nz, mask, hw, nullptr, hcnt,
                min_leaf, min_weight_leaf, best);
        }
        return scan_zero_exact_gen<false, false>(
            ds, f, order_idx, m, ak, total_w, act.acw, nz_cw,
            has_zero_pref, total_nz, mask, hw, nullptr, hcnt,
            min_leaf, min_weight_leaf, best);
    }

    if (ak == 2) {
        return scan_zero_exact_ak2<false, true>(
            ds, f, order_idx, m, total_w, act.acw[0], act.acw[1],
            nz_cw[0], nz_cw[1], has_zero_pref, total_nz, mask, hw, nullptr, hcnt,
            min_leaf, min_weight_leaf, best);
    }
    if (ak <= 4) {
        return scan_zero_exact_ak4<false, true>(
            ds, f, order_idx, m, total_w, act.acw, nz_cw,
            has_zero_pref, total_nz, mask, hw, nullptr, hcnt,
            min_leaf, min_weight_leaf, best);
    }
    return scan_zero_exact_gen<false, true>(
        ds, f, order_idx, m, ak, total_w, act.acw, nz_cw,
        has_zero_pref, total_nz, mask, hw, nullptr, hcnt,
        min_leaf, min_weight_leaf, best);
}

// Single-pass branchless stable partition preserving strictly increasing row order
// without any pre-count scan or heap allocation! Writes left to dst[0..lp-1], right to
// tmp_r[0..rp-1], copies tmp_r into dst[lp..m-1], and computes exact threshold + child cw.
inline void partition_samples_int(const ForestDataset& ds, const IntBestSplit& best,
                                  const TreeSample* __restrict in, int m,
                                  TreeSample* __restrict dst, TreeSample* __restrict tmp_r,
                                  int classes, unsigned w_bits, std::uint32_t w_mask,
                                  const std::int64_t* __restrict parent_cw,
                                  int& left_n_out,
                                  SmallCw& left_cw,
                                  SmallCw& right_cw,
                                  double& threshold_out) noexcept {
    const int f = best.feature;
    constexpr int cap = 256;
    TreeSample buf_l[cap];
    TreeSample buf_r[cap];
    int lp = 0, rp = 0;

    if (best.by_bin) {
        const std::uint8_t* __restrict qb = ds.col_q(f);
        const std::uint8_t cut = std::uint8_t(best.bin_cut);
        const bool need_thr = (ds.kind[std::size_t(f)] == FeatKind::QuantileBinned);
        const std::uint8_t cut_lo = std::uint8_t(best.bin_cut_lo >= 0 ? best.bin_cut_lo : best.bin_cut);
        const std::uint8_t next_hi = std::uint8_t(best.bin_next_hi >= 0 ? best.bin_next_hi : best.bin_next);
        const float* __restrict cx = need_thr ? ds.col_x(f) : nullptr;
        float max_l = -std::numeric_limits<float>::infinity();
        float min_r = std::numeric_limits<float>::infinity();

        for (int i = 0; i < m; i += cap) {
            const int cnt = std::min(cap, m - i);
            int bl = 0, br = 0;
            for (int j = 0; j < cnt; ++j) {
                const TreeSample ts = in[i + j];
                const std::uint8_t b = qb[ts.row];
                const unsigned g = unsigned(b <= cut);
                if (need_thr) {
                    if (g) {
                        if (b >= cut_lo) {
                            const float v = cx[ts.row];
                            if (v > max_l) max_l = v;
                        }
                    } else if (b <= next_hi) {
                        const float v = cx[ts.row];
                        if (v < min_r) min_r = v;
                    }
                }
                buf_l[bl] = ts;
                buf_r[br] = ts;
                bl += int(g);
                br += int(1u - g);
            }
            if (bl) {
                std::memcpy(dst + lp, buf_l, std::size_t(bl) * sizeof(TreeSample));
                lp += bl;
            }
            if (br) {
                std::memcpy(tmp_r + rp, buf_r, std::size_t(br) * sizeof(TreeSample));
                rp += br;
            }
        }
        threshold_out = need_thr ? (double(max_l) + double(min_r)) * .5 : best.threshold;
    } else {
        const float* __restrict cx = ds.col_x(f);
        const float vlo = best.v_lo;
        for (int i = 0; i < m; i += cap) {
            const int cnt = std::min(cap, m - i);
            int bl = 0, br = 0;
            for (int j = 0; j < cnt; ++j) {
                const TreeSample ts = in[i + j];
                const unsigned g = unsigned(cx[ts.row] <= vlo);
                buf_l[bl] = ts;
                buf_r[br] = ts;
                bl += int(g);
                br += int(1u - g);
            }
            if (bl) {
                std::memcpy(dst + lp, buf_l, std::size_t(bl) * sizeof(TreeSample));
                lp += bl;
            }
            if (br) {
                std::memcpy(tmp_r + rp, buf_r, std::size_t(br) * sizeof(TreeSample));
                rp += br;
            }
        }
        threshold_out = best.threshold;
    }

    if (rp) std::memcpy(dst + lp, tmp_r, std::size_t(rp) * sizeof(TreeSample));
    left_n_out = lp;

    // Count only the smaller child and subtract from parent!
    if (lp <= rp) {
        left_cw.init_zero(classes);
        right_cw.resize_uninit(classes);
        std::int64_t* __restrict lc = left_cw.data();
        std::int64_t* __restrict rc = right_cw.data();
        for (int i = 0; i < lp; ++i) {
            const std::uint32_t wl = dst[i].wl;
            lc[wl >> w_bits] += std::int64_t(wl & w_mask);
        }
        for (int c = 0; c < classes; ++c) rc[c] = parent_cw[c] - lc[c];
    } else {
        right_cw.init_zero(classes);
        left_cw.resize_uninit(classes);
        std::int64_t* __restrict lc = left_cw.data();
        std::int64_t* __restrict rc = right_cw.data();
        const TreeSample* __restrict out_r = dst + lp;
        for (int i = 0; i < rp; ++i) {
            const std::uint32_t wl = out_r[i].wl;
            rc[wl >> w_bits] += std::int64_t(wl & w_mask);
        }
        for (int c = 0; c < classes; ++c) lc[c] = parent_cw[c] - rc[c];
    }
}

// Build one complete exact CART tree with integer sample weights (e.g. bootstrap counts or all-1s).
inline void build_tree_int(const ForestDataset& ds, const Index* __restrict labels,
                           const std::int32_t* __restrict sample_counts,
                           const ForestParams& params, unsigned splitter_seed,
                           IntTreeWorkspace& ws, BuiltTree& out) {
    const int n = ds.rows;
    const int d = ds.features;
    const int k = ds.classes;
    const bool use_bin = ds.use_binning;

    // Collect active rows (weight > 0) in strictly increasing row order.
    std::int32_t max_w = 1;
    int n_active = 0;
    std::int64_t root_w = 0;
    SmallCw root_cw;
    root_cw.init_zero(k);

    if (sample_counts) {
        for (int r = 0; r < n; ++r) {
            const std::int32_t w = sample_counts[r];
            if (w > 0) {
                ++n_active;
                if (w > max_w) max_w = w;
            }
        }
    } else {
        n_active = n;
    }

    ws.prepare(std::max(1, n_active), d, k, params.max_features);
    const unsigned w_bits = std::max(1u, bit_width_u32(std::uint32_t(max_w)));
    const std::uint32_t w_mask = (w_bits == 32u) ? 0xffffffffu : ((std::uint32_t(1) << w_bits) - 1u);

    TreeSample* bank0 = ws.bank[0].data();
    int pos = 0;
    if (sample_counts) {
        for (int r = 0; r < n; ++r) {
            const std::int32_t w = sample_counts[r];
            if (w > 0) {
                const std::uint32_t c = std::uint32_t(labels[r]);
                bank0[pos++] = {std::uint32_t(r), (c << w_bits) | std::uint32_t(w)};
                root_cw[c] += w;
                root_w += w;
            }
        }
    } else {
        for (int r = 0; r < n; ++r) {
            const std::uint32_t c = std::uint32_t(labels[r]);
            bank0[pos++] = {std::uint32_t(r), (c << w_bits) | 1u};
            ++root_cw[c];
        }
        root_w = n;
    }

    std::int64_t root_sq = 0;
    for (int c = 0; c < k; ++c) root_sq += root_cw[c] * root_cw[c];

    out.nodes.clear();
    out.counts_i32.clear();
    out.counts_f64.clear();
    out.weighted_f64 = false;
    out.depth = 0;

    if (n_active == 0) {
        out.nodes.push_back({-1, -1, -2, 0, -2., 0.});
        out.counts_i32.assign(std::size_t(k), 0);
        return;
    }

    const double root_w_d = double(root_w);
    const double min_weight_leaf = params.min_weight_leaf;
    const int min_leaf = params.min_leaf;
    const int min_split = params.min_split;
    const int max_depth = params.max_depth;
    const int max_features = params.max_features;
    const double min_decrease = params.min_decrease;
    const bool need_cnt = (min_leaf > 1);
    const std::size_t hist_stride = 256u * std::size_t(k);

    // Direct-vs-histogram crossover: 64-bin coarse mode lets medium nodes (96..2047)
    // avoid O(m log m) sorting and 256-bin scans with 4x smaller L1D histograms!
    const int direct_limit = (k <= 4) ? 96 : ((k <= 8) ? 128 : 192);
    // The exclusive bound can be 2^32 even though every packed sample fits.
    const std::uint64_t packed_limit = std::uint64_t(k) << w_bits;
    const bool can_csc8 = use_bin && ds.has_csc && packed_limit <= 256u;
    const bool can_csc16 = use_bin && ds.has_csc && !can_csc8 && packed_limit <= 65536u;
    if (can_csc8 && int(ws.node_wl8.size()) < n) ws.node_wl8.resize(std::size_t(n), 0u);
    if (can_csc16 && int(ws.node_wl16.size()) < n) ws.node_wl16.resize(std::size_t(n), 0u);

    std::iota(ws.order.begin(), ws.order.end(), 0);
    std::iota(ws.constants.begin(), ws.constants.end(), 0);
    unsigned seed = splitter_seed;

    ws.stack.push_back({0, n_active, 0, 0, -1, false, root_w, root_sq, std::move(root_cw)});

    while (!ws.stack.empty()) {
        IntTreeWorkspace::Frame t = std::move(ws.stack.back());
        ws.stack.pop_back();

        const int node_id = int(out.nodes.size());
        if (t.parent >= 0) {
            (t.left_child ? out.nodes[std::size_t(t.parent)].left
                          : out.nodes[std::size_t(t.parent)].right) = node_id;
        }
        if (t.depth > out.depth) out.depth = t.depth;
        const double impurity = gini_i64(t.squares, t.total_w);
        out.nodes.push_back({-1, -1, -2, t.size, -2., impurity});
        for (int c = 0; c < k; ++c) out.counts_i32.push_back(Index(t.cw[c]));

        if (t.depth >= max_depth || t.size < min_split || t.size / 2 < min_leaf ||
            impurity <= eps || double(t.total_w) < 2. * min_weight_leaf) {
            continue;
        }

        const TreeSample* src = ws.bank[t.depth & 1].data() + t.begin;
        IntBestSplit best;
        const int known = t.known_constants;
        int f_i = d;
        int f_j = known;
        int n_drawn = 0;
        int n_visited = 0;
        int n_sampled = 0;

        const bool use_hist_stage = use_bin && (t.size >= direct_limit);
        NodeActiveClasses act;
        if (use_bin) act.init(t.cw.data(), k);
        bool nwl_ready = false;

        // After a perfect split we still need to detect constants to preserve
        // sklearn's feature permutation and RNG state in subsequent nodes.
        auto is_non_const_fast = [&](int f) noexcept -> bool {
            if (use_bin && ds.exact_sep[std::size_t(f)]) {
                const std::uint8_t* __restrict qb = ds.col_q(f);
                const std::uint8_t b0 = qb[src[0].row];
                for (int i = 1; i < t.size; ++i) {
                    if (qb[src[i].row] != b0) return true;
                }
                return false;
            }
            const float* __restrict cx = ds.col_x(f);
            const float v0 = cx[src[0].row];
            float lo = v0, hi = v0;
            for (int i = 1; i < t.size; ++i) {
                const float v = cx[src[i].row];
                if (v < lo) lo = v;
                if (v > hi) hi = v;
                // Match the full splitter's float32 rounding. A one-ULP
                // gap can exceed the tolerance yet round to lo + tolerance.
                if (hi > lo + ds.tolerance) return true;
            }
            return false;
        };

        if (!use_hist_stage) {
            while (f_i > f_j && (n_visited < max_features || n_sampled == 0)) {
                ++n_visited;
                int j = n_drawn + int(forest_draw(seed) % std::uint32_t(f_i - f_j + known - n_drawn));
                if (j < known) {
                    std::swap(ws.order[std::size_t(n_drawn++)], ws.order[std::size_t(j)]);
                    continue;
                }
                j += f_j - known;
                const int f = ws.order[std::size_t(j)];
                const FeatKind fk = ds.kind[std::size_t(f)];
                if (fk == FeatKind::Constant) {
                    std::swap(ws.order[std::size_t(f_j++)], ws.order[std::size_t(j)]);
                    continue;
                }
                bool non_const;
                if (best.feature >= 0 && best.left_gini == 0. && best.right_gini == 0.) {
                    non_const = is_non_const_fast(f);
                } else if (t.size == 2 && min_leaf == 1) {
                    if (use_bin && ds.exact_sep[std::size_t(f)]) {
                        const std::uint8_t* __restrict qb = ds.col_q(f);
                        std::uint8_t b0 = qb[src[0].row], b1 = qb[src[1].row];
                        std::int64_t w0 = std::int64_t(src[0].wl & w_mask);
                        std::int64_t w1 = std::int64_t(src[1].wl & w_mask);
                        if (b0 == b1) {
                            non_const = false;
                        } else {
                            if (b0 > b1) { std::swap(b0, b1); std::swap(w0, w1); }
                            non_const = true;
                            if (double(w0) >= min_weight_leaf && double(w1) >= min_weight_leaf) {
                                const float* bmin = ds.bin_min.data() + std::size_t(f) * 256u;
                                best.score = 0.;
                                best.feature = f;
                                best.order_idx = n_sampled;
                                best.by_bin = true;
                                best.bin_cut = b0;
                                best.bin_cut_lo = b0;
                                best.bin_next = b1;
                                best.bin_next_hi = b1;
                                best.threshold = (double(bmin[b0]) + double(bmin[b1])) * .5;
                                best.left_gini = 0.;
                                best.right_gini = 0.;
                                best.left_w = w0;
                                best.right_w = w1;
                            }
                        }
                    } else {
                        const float* __restrict cx = ds.col_x(f);
                        float v0 = cx[src[0].row], v1 = cx[src[1].row];
                        std::int64_t w0 = std::int64_t(src[0].wl & w_mask);
                        std::int64_t w1 = std::int64_t(src[1].wl & w_mask);
                        if (v0 > v1) { std::swap(v0, v1); std::swap(w0, w1); }
                        if (v1 <= v0 + ds.tolerance) {
                            non_const = false;
                        } else {
                            non_const = true;
                            if (double(w0) >= min_weight_leaf && double(w1) >= min_weight_leaf) {
                                best.score = 0.;
                                best.feature = f;
                                best.order_idx = n_sampled;
                                best.by_bin = false;
                                best.v_lo = v0;
                                best.v_hi = v1;
                                best.threshold = (double(v0) + double(v1)) * .5;
                                best.left_gini = 0.;
                                best.right_gini = 0.;
                                best.left_w = w0;
                                best.right_w = w1;
                            }
                        }
                    }
                } else if (use_bin && fk == FeatKind::Binary) {
                    non_const = eval_binary_int(ds, f, n_sampled, src, t.size, k, w_bits, w_mask,
                                                t.total_w, t.cw.data(), min_leaf, min_weight_leaf, best);
                } else if (use_bin && fk == FeatKind::ExactBinned) {
                    non_const = eval_exact_binned_int(ds, f, n_sampled, src, t.size, k, act,
                                                      w_bits, w_mask, t.total_w, need_cnt, min_leaf,
                                                      min_weight_leaf, can_csc8, can_csc16, nwl_ready,
                                                      ws, best);
                } else {
                    non_const = eval_direct_int(ds, f, n_sampled, src, t.size, k, w_bits, w_mask,
                                                t.total_w, t.cw.data(), min_leaf, min_weight_leaf,
                                                ws, best);
                }
                if (!non_const) {
                    std::swap(ws.order[std::size_t(f_j++)], ws.order[std::size_t(j)]);
                    continue;
                }
                ++n_sampled;
                std::swap(ws.order[std::size_t(--f_i)], ws.order[std::size_t(j)]);
            }
        } else {
            // Two-stage exact quantile-bin screening + exact refinement.
            ws.cand_feats.clear();
            ws.cand_order_idx.clear();
            ws.cand_mode.clear();

            while (f_i > f_j && (n_visited < max_features || n_sampled == 0)) {
                ++n_visited;
                int j = n_drawn + int(forest_draw(seed) % std::uint32_t(f_i - f_j + known - n_drawn));
                if (j < known) {
                    std::swap(ws.order[std::size_t(n_drawn++)], ws.order[std::size_t(j)]);
                    continue;
                }
                j += f_j - known;
                const int f = ws.order[std::size_t(j)];
                const FeatKind fk = ds.kind[std::size_t(f)];
                if (fk == FeatKind::Constant) {
                    std::swap(ws.order[std::size_t(f_j++)], ws.order[std::size_t(j)]);
                    continue;
                }
                if (best.feature >= 0 && best.left_gini == 0. && best.right_gini == 0.) {
                    if (!is_non_const_fast(f)) {
                        std::swap(ws.order[std::size_t(f_j++)], ws.order[std::size_t(j)]);
                        continue;
                    }
                    ++n_sampled;
                    std::swap(ws.order[std::size_t(--f_i)], ws.order[std::size_t(j)]);
                    continue;
                }
                if (fk == FeatKind::Binary) {
                    if (!eval_binary_int(ds, f, n_sampled, src, t.size, k, w_bits, w_mask,
                                         t.total_w, t.cw.data(), min_leaf, min_weight_leaf, best)) {
                        std::swap(ws.order[std::size_t(f_j++)], ws.order[std::size_t(j)]);
                        continue;
                    }
                    ++n_sampled;
                    std::swap(ws.order[std::size_t(--f_i)], ws.order[std::size_t(j)]);
                    continue;
                }
                if (fk == FeatKind::ExactBinned) {
                    if (!eval_exact_binned_int(ds, f, n_sampled, src, t.size, k, act,
                                               w_bits, w_mask, t.total_w, need_cnt, min_leaf,
                                               min_weight_leaf, can_csc8, can_csc16, nwl_ready,
                                               ws, best)) {
                        std::swap(ws.order[std::size_t(f_j++)], ws.order[std::size_t(j)]);
                        continue;
                    }
                    ++n_sampled;
                    std::swap(ws.order[std::size_t(--f_i)], ws.order[std::size_t(j)]);
                    continue;
                }
                const int nb = ds.n_bins[std::size_t(f)];
                const int slot = int(ws.cand_feats.size());
                std::uint32_t* hw;
                std::uint32_t* hcnt;
                if (fk == FeatKind::QuantileBinned) {
                    if (ws.cand_hists.size() < std::size_t(slot + 1) * hist_stride) {
                        ws.cand_hists.resize(std::size_t(slot + 1) * hist_stride);
                        ws.cand_cnts.resize(std::size_t(slot + 1) * 256u);
                    }
                    hw = ws.cand_hists.data() + std::size_t(slot) * hist_stride;
                    hcnt = ws.cand_cnts.data() + std::size_t(slot) * 256u;
                } else {
                    hw = ws.scratch_w.data();
                    hcnt = ws.scratch_cnt.data();
                }

                const bool use_coarse = (fk == FeatKind::QuantileBinned && nb > 64 && t.size < 2048);
                int status;
                if (use_coarse) {
                    const int cnb = (nb + 3) >> 2;
                    build_int_histogram<2>(ds, f, src, t.size, cnb, k, w_bits, w_mask, need_cnt, hw, hcnt);
                    status = scan_int_histogram_boundaries<2>(
                        ds, f, t.size, k, t.total_w, t.cw.data(), hw, hcnt, need_cnt,
                        min_leaf, min_weight_leaf, n_sampled, best);
                } else {
                    build_int_histogram<0>(ds, f, src, t.size, nb, k, w_bits, w_mask, need_cnt, hw, hcnt);
                    status = scan_int_histogram_boundaries<0>(
                        ds, f, t.size, k, t.total_w, t.cw.data(), hw, hcnt, need_cnt,
                        min_leaf, min_weight_leaf, n_sampled, best);
                }
                if (status == -1) {
                    std::swap(ws.order[std::size_t(f_j++)], ws.order[std::size_t(j)]);
                    continue;
                }
                if (status == 0) {
                    // Single non-constant quantile bin: verify non-constant on X_col immediately!
                    const float* __restrict cx = ds.col_x(f);
                    float lo = cx[src[0].row], hi = lo;
                    for (int i = 1; i < t.size; ++i) {
                        const float v = cx[src[i].row];
                        if (v < lo) lo = v;
                        if (v > hi) hi = v;
                    }
                    if (hi <= lo + ds.tolerance) {
                        std::swap(ws.order[std::size_t(f_j++)], ws.order[std::size_t(j)]);
                        continue;
                    }
                    ws.cand_feats.push_back(f);
                    ws.cand_order_idx.push_back(n_sampled);
                    ws.cand_mode.push_back(1);
                    ++n_sampled;
                    std::swap(ws.order[std::size_t(--f_i)], ws.order[std::size_t(j)]);
                    continue;
                }
                // status == 1
                if (fk == FeatKind::QuantileBinned) {
                    ws.cand_feats.push_back(f);
                    ws.cand_order_idx.push_back(n_sampled);
                    ws.cand_mode.push_back(use_coarse ? 2 : 0);
                }
                ++n_sampled;
                std::swap(ws.order[std::size_t(--f_i)], ws.order[std::size_t(j)]);
            }

            // Stage 2: Refine the Stage-1 winning feature FIRST so best.score jumps immediately!
            const int n_cand = int(ws.cand_feats.size());
            int first_ci = -1;
            if (best.feature >= 0) {
                for (int ci = 0; ci < n_cand; ++ci) {
                    if (ws.cand_feats[std::size_t(ci)] == best.feature) {
                        first_ci = ci;
                        break;
                    }
                }
            }
            auto run_cand = [&](int ci) {
                const int f = ws.cand_feats[std::size_t(ci)];
                const int oidx = ws.cand_order_idx[std::size_t(ci)];
                if (best.feature >= 0 && best.left_gini == 0. && best.right_gini == 0. &&
                    oidx > best.order_idx) {
                    return;
                }
                const int mode = ws.cand_mode[std::size_t(ci)];
                if (mode == 1) {
                    eval_direct_int(ds, f, oidx, src, t.size, k, w_bits, w_mask,
                                    t.total_w, t.cw.data(), min_leaf, min_weight_leaf, ws, best);
                } else {
                    const std::uint32_t* hw = ws.cand_hists.data() + std::size_t(ci) * hist_stride;
                    const std::uint32_t* hcnt = ws.cand_cnts.data() + std::size_t(ci) * 256u;
                    if (mode == 2) {
                        refine_int_quantile_feature<2>(ds, f, oidx, src, t.size, k, w_bits, w_mask,
                                                       t.total_w, t.cw.data(), hw, hcnt, need_cnt,
                                                       min_leaf, min_weight_leaf, ws, best);
                    } else {
                        refine_int_quantile_feature<0>(ds, f, oidx, src, t.size, k, w_bits, w_mask,
                                                       t.total_w, t.cw.data(), hw, hcnt, need_cnt,
                                                       min_leaf, min_weight_leaf, ws, best);
                    }
                }
            };
            if (first_ci >= 0) run_cand(first_ci);
            for (int ci = 0; ci < n_cand; ++ci) {
                if (ci != first_ci) run_cand(ci);
            }
        }

        if (nwl_ready) {
            if (can_csc8) {
                std::uint8_t* __restrict nw = ws.node_wl8.data();
                for (int i = 0; i < t.size; ++i) nw[src[i].row] = 0u;
            } else {
                std::uint16_t* __restrict nw = ws.node_wl16.data();
                for (int i = 0; i < t.size; ++i) nw[src[i].row] = 0u;
            }
        }

        // Restore constant prefix exactly as in sklearn.
        std::copy_n(ws.constants.begin(), known, ws.order.begin());
        std::copy(ws.order.begin() + known, ws.order.begin() + f_j, ws.constants.begin() + known);
        const int new_known = f_j;

        if (best.feature < 0) continue;

        const double tw_d = double(t.total_w);
        const double gain = (tw_d / root_w_d) * std::fma(
            -double(best.left_w) / tw_d, best.left_gini,
            std::fma(-double(best.right_w) / tw_d, best.right_gini, impurity));
        if (gain + eps < min_decrease) continue;

        TreeSample* dst = ws.bank[(t.depth + 1) & 1].data() + t.begin;
        int left_n = 0;
        SmallCw lcw, rcw;
        double threshold = 0.;
        partition_samples_int(ds, best, src, t.size, dst, ws.part_right.data(),
                              k, w_bits, w_mask, t.cw.data(),
                              left_n, lcw, rcw, threshold);
        const int right_n = t.size - left_n;

        out.nodes[std::size_t(node_id)].feature = best.feature;
        out.nodes[std::size_t(node_id)].threshold = threshold;

        std::int64_t lsq = 0, rsq = 0;
        for (int c = 0; c < k; ++c) {
            lsq += lcw[c] * lcw[c];
            rsq += rcw[c] * rcw[c];
        }

        ws.stack.push_back({t.begin + left_n, right_n, t.depth + 1, new_known,
                            node_id, false, best.right_w, rsq, std::move(rcw)});
        ws.stack.push_back({t.begin, left_n, t.depth + 1, new_known,
                            node_id, true, best.left_w, lsq, std::move(lcw)});
    }
}

// ---------------------------------------------------------------------------
// Native exact float64-weight tree builder (weighted bootstrap=False, balanced_subsample)
// ---------------------------------------------------------------------------

struct WeightedSample {
    std::uint32_t row;
    std::uint32_t label;
    double weight;
};

struct SortSampleF64 {
    float value;
    std::uint32_t label;
    double weight;
};

struct F64BestSplit {
    double score = -std::numeric_limits<double>::infinity();
    int feature = -1;
    int order_idx = INT_MAX;
    bool by_bin = false;
    int bin_cut = -1;
    int bin_next = -1;
    float v_lo = 0.f;
    float v_hi = 0.f;
    double threshold = 0.;
    double left_gini = 0., right_gini = 0.;
    double left_w = 0., right_w = 0.;
};

struct F64TreeWorkspace {
    RawVector<WeightedSample> bank[2];
    std::vector<int> order;
    std::vector<int> constants;
    std::vector<SortSampleF64> sort_buf;
    std::vector<double> cand_hists;
    std::vector<std::uint32_t> cand_cnts;
    std::vector<int> cand_feats;
    std::vector<int> cand_order_idx;
    std::vector<int> cand_mode;
    std::vector<double> scratch_w;
    std::vector<std::uint32_t> scratch_cnt;
    std::vector<double> prefix_cw;
    std::vector<double> prefix_w;
    std::vector<int> prefix_n;
    std::vector<SortSampleF64> multi_buf;
    std::vector<int> multi_off;
    std::vector<int> multi_pos;

    struct Frame {
        int begin;
        int size;
        int depth;
        int known_constants;
        int parent;
        bool left_child;
        double total_w;
        std::vector<double> cw;
    };
    std::vector<Frame> stack;

    void prepare(int max_n, int d, int k, int max_features) {
        if (int(bank[0].size()) < max_n) {
            bank[0].resize(std::size_t(max_n));
            bank[1].resize(std::size_t(max_n));
        }
        order.resize(std::size_t(d));
        constants.resize(std::size_t(d));
        const int cap_cand = std::min(d, std::max(max_features, 1));
        const std::size_t hist_stride = 256u * std::size_t(k);
        if (cand_hists.size() < std::size_t(cap_cand) * hist_stride)
            cand_hists.resize(std::size_t(cap_cand) * hist_stride);
        if (cand_cnts.size() < std::size_t(cap_cand) * 256u)
            cand_cnts.resize(std::size_t(cap_cand) * 256u);
        if (scratch_w.size() < hist_stride) scratch_w.resize(hist_stride);
        if (scratch_cnt.size() < 256u) scratch_cnt.resize(256u);
        cand_feats.clear();
        cand_order_idx.clear();
        cand_mode.clear();
        stack.clear();
    }
};

inline void scan_sorted_f64(float tolerance, const SortSampleF64* __restrict items, int count,
                            int classes, int total_n, double total_w,
                            const double* __restrict total_cw,
                            int init_n, double init_w,
                            const double* __restrict init_cw,
                            int min_leaf, double min_weight_leaf,
                            int feature, int order_idx,
                            F64BestSplit& best) noexcept {
    if (count <= 1) return;
    double lcw_stack[32], rcw_stack[32];
    std::vector<double> lcw_extra, rcw_extra;
    double* __restrict lcw = lcw_stack;
    double* __restrict rcw = rcw_stack;
    if (classes > 32) {
        lcw_extra.resize(std::size_t(classes));
        rcw_extra.resize(std::size_t(classes));
        lcw = lcw_extra.data();
        rcw = rcw_extra.data();
    }
    for (int c = 0; c < classes; ++c) {
        const double lc = init_cw ? init_cw[c] : 0.;
        lcw[c] = lc;
        rcw[c] = std::max(0., total_cw[c] - lc);
    }
    double lw = init_w;
    int ln = init_n;
    const int max_ln = total_n - min_leaf;

    for (int i = 0; i < count - 1; ++i) {
        const double w = items[i].weight;
        const int c = int(items[i].label);
        lcw[c] += w;
        rcw[c] = std::max(0., total_cw[c] - lcw[c]);
        ++ln;
        lw += w;
        if (ln < min_leaf) continue;
        if (ln > max_ln) break;
        const double rw = total_w - lw;
        if (lw < min_weight_leaf || lw <= 0.) continue;
        if (rw < min_weight_leaf || rw <= 0.) break;
        const float v0 = items[i].value, v1 = items[i + 1].value;
        if (v1 <= v0 + tolerance) continue;
        const double lg = gini_f64(lcw, classes, lw);
        const double rg = gini_f64(rcw, classes, rw);
        const double sc = std::fma(-rw, rg, -lw * lg);
        if (split_is_better(sc, order_idx, lw, best)) {
            best.score = sc;
            best.feature = feature;
            best.order_idx = order_idx;
            best.by_bin = false;
            best.v_lo = v0;
            best.v_hi = v1;
            best.threshold = (double(v0) + double(v1)) * .5;
            best.left_gini = lg;
            best.right_gini = rg;
            best.left_w = lw;
            best.right_w = rw;
        }
    }
}

inline void build_tree_f64(const ForestDataset& ds, const Index* __restrict labels,
                           const double* __restrict weights,
                           const ForestParams& params, unsigned splitter_seed,
                           F64TreeWorkspace& ws, BuiltTree& out) {
    const int n = ds.rows;
    const int d = ds.features;
    const int k = ds.classes;
    const bool use_bin = ds.use_binning;

    int n_active = 0;
    for (int r = 0; r < n; ++r)
        if (weights[r] > 0.) ++n_active;

    ws.prepare(std::max(1, n_active), d, k, params.max_features);
    WeightedSample* bank0 = ws.bank[0].data();
    double root_w = 0.;
    std::vector<double> root_cw(std::size_t(k), 0.);
    int pos = 0;
    for (int r = 0; r < n; ++r) {
        const double w = weights[r];
        if (w > 0.) {
            const std::uint32_t c = std::uint32_t(labels[r]);
            bank0[pos++] = {std::uint32_t(r), c, w};
            root_cw[c] += w;
            root_w += w;
        }
    }

    out.nodes.clear();
    out.counts_i32.clear();
    out.counts_f64.clear();
    out.weighted_f64 = true;
    out.depth = 0;

    if (n_active == 0) {
        out.nodes.push_back({-1, -1, -2, 0, -2., 0.});
        out.counts_f64.assign(std::size_t(k), 0.);
        return;
    }

    const double min_weight_leaf = params.min_weight_leaf;
    const int min_leaf = params.min_leaf;
    const int min_split = params.min_split;
    const int max_depth = params.max_depth;
    const int max_features = params.max_features;
    const double min_decrease = params.min_decrease;
    const int direct_limit = (k <= 4) ? 192 : 256;
    const std::size_t hist_stride = 256u * std::size_t(k);

    std::iota(ws.order.begin(), ws.order.end(), 0);
    std::iota(ws.constants.begin(), ws.constants.end(), 0);
    unsigned seed = splitter_seed;

    ws.stack.push_back({0, n_active, 0, 0, -1, false, root_w, std::move(root_cw)});

    while (!ws.stack.empty()) {
        F64TreeWorkspace::Frame t = std::move(ws.stack.back());
        ws.stack.pop_back();

        const int node_id = int(out.nodes.size());
        if (t.parent >= 0) {
            (t.left_child ? out.nodes[std::size_t(t.parent)].left
                          : out.nodes[std::size_t(t.parent)].right) = node_id;
        }
        if (t.depth > out.depth) out.depth = t.depth;
        const double impurity = gini_f64(t.cw.data(), k, t.total_w);
        out.nodes.push_back({-1, -1, -2, t.size, -2., impurity});
        out.counts_f64.insert(out.counts_f64.end(), t.cw.begin(), t.cw.end());

        if (t.depth >= max_depth || t.size < min_split || t.size / 2 < min_leaf ||
            impurity <= eps || t.total_w < 2. * min_weight_leaf) {
            continue;
        }

        const WeightedSample* src = ws.bank[t.depth & 1].data() + t.begin;
        F64BestSplit best;
        const int known = t.known_constants;
        int f_i = d;
        int f_j = known;
        int n_drawn = 0;
        int n_visited = 0;
        int n_sampled = 0;

        // Avoid quantile-bin screening when weights are extreme (near under/overflow)
        // to preserve exact rescaling in gini_f64.
        const bool extreme_w = (t.total_w < 1e-100 || t.total_w > 1e100);
        const bool use_hist = use_bin && !extreme_w && (t.size >= direct_limit);

        auto eval_direct = [&](int f, int oidx) -> bool {
            const float* __restrict cx = ds.col_x(f);
            ws.sort_buf.resize(std::size_t(t.size));
            float lo = cx[src[0].row], hi = lo;
            ws.sort_buf[0] = {lo, src[0].label, src[0].weight};
            for (int i = 1; i < t.size; ++i) {
                const float v = cx[src[i].row];
                if (v < lo) lo = v;
                if (v > hi) hi = v;
                ws.sort_buf[std::size_t(i)] = {v, src[i].label, src[i].weight};
            }
            if (hi <= lo + ds.tolerance) return false;
            sort_items(ws.sort_buf.data(), t.size);
            scan_sorted_f64(ds.tolerance, ws.sort_buf.data(), t.size, k, t.size, t.total_w, t.cw.data(),
                            0, 0., nullptr, min_leaf, min_weight_leaf, f, oidx, best);
            return true;
        };

        ws.cand_feats.clear();
        ws.cand_order_idx.clear();
        ws.cand_mode.clear();

        while (f_i > f_j && (n_visited < max_features || n_sampled == 0)) {
            ++n_visited;
            int j = n_drawn + int(forest_draw(seed) % std::uint32_t(f_i - f_j + known - n_drawn));
            if (j < known) {
                std::swap(ws.order[std::size_t(n_drawn++)], ws.order[std::size_t(j)]);
                continue;
            }
            j += f_j - known;
            const int f = ws.order[std::size_t(j)];
            const FeatKind fk = ds.kind[std::size_t(f)];
            if (fk == FeatKind::Constant) {
                std::swap(ws.order[std::size_t(f_j++)], ws.order[std::size_t(j)]);
                continue;
            }
            if (!use_hist) {
                if (!eval_direct(f, n_sampled)) {
                    std::swap(ws.order[std::size_t(f_j++)], ws.order[std::size_t(j)]);
                    continue;
                }
                ++n_sampled;
                std::swap(ws.order[std::size_t(--f_i)], ws.order[std::size_t(j)]);
                continue;
            }

            if (fk == FeatKind::Binary) {
                const std::uint8_t* __restrict qb = ds.col_q(f);
                std::vector<double> rcw(std::size_t(k), 0.);
                double rw = 0.;
                int ones_n = 0;
                for (int i = 0; i < t.size; ++i) {
                    if (qb[src[i].row]) {
                        ++ones_n;
                        rcw[src[i].label] += src[i].weight;
                        rw += src[i].weight;
                    }
                }
                if (ones_n == 0 || ones_n == t.size) {
                    std::swap(ws.order[std::size_t(f_j++)], ws.order[std::size_t(j)]);
                    continue;
                }
                const int ln = t.size - ones_n;
                const double lw = t.total_w - rw;
                if (ln >= min_leaf && ones_n >= min_leaf &&
                    lw >= min_weight_leaf && rw >= min_weight_leaf && lw > 0. && rw > 0.) {
                    std::vector<double> lcw(static_cast<std::size_t>(k));
                    for (int c = 0; c < k; ++c) lcw[c] = std::max(0., t.cw[c] - rcw[c]);
                    const double lg = gini_f64(lcw.data(), k, lw);
                    const double rg = gini_f64(rcw.data(), k, rw);
                    const double sc = std::fma(-rw, rg, -lw * lg);
                    if (split_is_better(sc, n_sampled, lw, best)) {
                        best.score = sc;
                        best.feature = f;
                        best.order_idx = n_sampled;
                        best.by_bin = true;
                        best.bin_cut = 0;
                        best.bin_next = 1;
                        best.threshold = ds.bin_thresh[std::size_t(f)];
                        best.left_gini = lg;
                        best.right_gini = rg;
                        best.left_w = lw;
                        best.right_w = rw;
                    }
                }
                ++n_sampled;
                std::swap(ws.order[std::size_t(--f_i)], ws.order[std::size_t(j)]);
                continue;
            }

            const int nb = ds.n_bins[std::size_t(f)];
            const int slot = int(ws.cand_feats.size());
            double* hw;
            std::uint32_t* hcnt;
            if (fk == FeatKind::QuantileBinned) {
                if (ws.cand_hists.size() < std::size_t(slot + 1) * hist_stride) {
                    ws.cand_hists.resize(std::size_t(slot + 1) * hist_stride);
                    ws.cand_cnts.resize(std::size_t(slot + 1) * 256u);
                }
                hw = ws.cand_hists.data() + std::size_t(slot) * hist_stride;
                hcnt = ws.cand_cnts.data() + std::size_t(slot) * 256u;
            } else {
                hw = ws.scratch_w.data();
                hcnt = ws.scratch_cnt.data();
            }

            std::fill_n(hw, std::size_t(nb) * std::size_t(k), 0.);
            std::memset(hcnt, 0, std::size_t(nb) * sizeof(std::uint32_t));
            const std::uint8_t* __restrict qb = ds.col_q(f);
            for (int i = 0; i < t.size; ++i) {
                const std::uint32_t b = qb[src[i].row];
                ++hcnt[b];
                hw[std::size_t(b) * std::size_t(k) + src[i].label] += src[i].weight;
            }

            int first_b = -1, last_b = -1;
            for (int b = 0; b < nb; ++b) if (hcnt[b]) { first_b = b; break; }
            for (int b = nb - 1; b >= first_b; --b) if (hcnt[b]) { last_b = b; break; }
            const bool is_exact = (fk == FeatKind::ExactBinned);
            const float* bmin = ds.bin_min.data() + std::size_t(f) * 256u;
            const std::uint8_t* bconst = ds.bin_const.data() + std::size_t(f) * 256u;

            if (first_b < 0 || first_b == last_b) {
                if (first_b < 0 || is_exact || bconst[first_b]) {
                    std::swap(ws.order[std::size_t(f_j++)], ws.order[std::size_t(j)]);
                    continue;
                }
                const float* __restrict cx = ds.col_x(f);
                float lo = cx[src[0].row], hi = lo;
                for (int i = 1; i < t.size; ++i) {
                    const float v = cx[src[i].row];
                    if (v < lo) lo = v;
                    if (v > hi) hi = v;
                }
                if (hi <= lo + ds.tolerance) {
                    std::swap(ws.order[std::size_t(f_j++)], ws.order[std::size_t(j)]);
                    continue;
                }
                ws.cand_feats.push_back(f);
                ws.cand_order_idx.push_back(n_sampled);
                ws.cand_mode.push_back(1);
                ++n_sampled;
                std::swap(ws.order[std::size_t(--f_i)], ws.order[std::size_t(j)]);
                continue;
            }
            if (is_exact && bmin[last_b] <= bmin[first_b] + ds.tolerance) {
                std::swap(ws.order[std::size_t(f_j++)], ws.order[std::size_t(j)]);
                continue;
            }

            // Scan bin boundaries.
            std::vector<double> lcw(std::size_t(k), 0.), rcw(std::size_t(k), 0.);
            double lw = 0.;
            int ln = int(hcnt[first_b]);
            for (int c = 0; c < k; ++c) {
                lcw[c] = hw[std::size_t(first_b) * std::size_t(k) + std::size_t(c)];
                lw += lcw[c];
            }
            int prev_b = first_b;
            const int max_ln = t.size - min_leaf;
            for (int b = first_b + 1; b <= last_b; ++b) {
                if (!hcnt[b]) continue;
                const bool gap_ok = !is_exact || (bmin[b] > bmin[prev_b] + ds.tolerance);
                if (gap_ok && ln >= min_leaf && ln <= max_ln) {
                    const double rw = t.total_w - lw;
                    if (lw >= min_weight_leaf && rw >= min_weight_leaf && lw > 0. && rw > 0.) {
                        for (int c = 0; c < k; ++c) rcw[c] = std::max(0., t.cw[c] - lcw[c]);
                        const double lg = gini_f64(lcw.data(), k, lw);
                        const double rg = gini_f64(rcw.data(), k, rw);
                        const double sc = std::fma(-rw, rg, -lw * lg);
                        if (split_is_better(sc, n_sampled, lw, best)) {
                            best.score = sc;
                            best.feature = f;
                            best.order_idx = n_sampled;
                            best.by_bin = true;
                            best.bin_cut = prev_b;
                            best.bin_next = b;
                            best.threshold = is_exact ? (double(bmin[prev_b]) + double(bmin[b])) * .5 : 0.;
                            best.left_gini = lg;
                            best.right_gini = rg;
                            best.left_w = lw;
                            best.right_w = rw;
                        }
                    }
                }
                const double* hrow = hw + std::size_t(b) * std::size_t(k);
                for (int c = 0; c < k; ++c) {
                    lcw[c] += hrow[c];
                    lw += hrow[c];
                }
                ln += int(hcnt[b]);
                prev_b = b;
            }

            if (fk == FeatKind::QuantileBinned) {
                ws.cand_feats.push_back(f);
                ws.cand_order_idx.push_back(n_sampled);
                ws.cand_mode.push_back(0);
            }
            ++n_sampled;
            std::swap(ws.order[std::size_t(--f_i)], ws.order[std::size_t(j)]);
        }

        // Stage 2 refinement for QuantileBinned float64 candidates.
        const double margin = 128. * eps * t.total_w;
        for (int ci = 0; ci < int(ws.cand_feats.size()); ++ci) {
            const int f = ws.cand_feats[std::size_t(ci)];
            const int oidx = ws.cand_order_idx[std::size_t(ci)];
            if (ws.cand_mode[std::size_t(ci)] == 1) {
                eval_direct(f, oidx);
                continue;
            }
            const int nb = ds.n_bins[std::size_t(f)];
            const double* hw = ws.cand_hists.data() + std::size_t(ci) * hist_stride;
            const std::uint32_t* hcnt = ws.cand_cnts.data() + std::size_t(ci) * 256u;
            const std::uint8_t* bconst = ds.bin_const.data() + std::size_t(f) * 256u;

            std::vector<double> lcw(std::size_t(k), 0.), rcw(std::size_t(k), 0.);
            double lw = 0.;
            int ln = 0;
            int surv_bins[256];
            int n_surv = 0;
            std::int8_t bin_to_slot[256];
            std::memset(bin_to_slot, -1, std::size_t(nb));
            ws.prefix_cw.clear();
            ws.prefix_w.clear();
            ws.prefix_n.clear();

            for (int b = 0; b < nb; ++b) {
                const int bc = int(hcnt[b]);
                if (!bc) continue;
                const double* hrow = hw + std::size_t(b) * std::size_t(k);
                double bw = 0.;
                int nz = 0;
                for (int c = 0; c < k; ++c) {
                    bw += hrow[c];
                    nz += int(hrow[c] > 0.);
                }
                const double rw_after = std::max(0., t.total_w - lw - bw);
                const int rn_after = t.size - ln - bc;
                bool can_beat = !bconst[b] && bc >= 2 &&
                                ln + bc - 1 >= min_leaf && rn_after + bc - 1 >= min_leaf &&
                                lw + bw >= min_weight_leaf && rw_after + bw >= min_weight_leaf;
                if (can_beat && nz <= 1 && ln >= min_leaf && rn_after >= min_leaf &&
                    lw >= min_weight_leaf && rw_after >= min_weight_leaf) {
                    can_beat = false;
                }
                if (can_beat && std::isfinite(best.score)) {
                    double ub;
                    if (k == 2) {
                        const double r0 = std::max(0., t.cw[0] - lcw[0] - hrow[0]);
                        const double r1 = std::max(0., t.cw[1] - lcw[1] - hrow[1]);
                        ub = bin_upper_bound_binary(lcw[0], lcw[1], r0, r1, hrow[0], hrow[1], t.total_w);
                    } else {
                        double lsq = 0., rsq = 0.;
                        for (int c = 0; c < k; ++c) {
                            rcw[c] = std::max(0., t.cw[c] - lcw[c] - hrow[c]);
                            lsq += lcw[c] * lcw[c];
                            rsq += rcw[c] * rcw[c];
                        }
                        const double pL = lw > 0. ? lsq / lw : 0.;
                        const double pR = rw_after > 0. ? rsq / rw_after : 0.;
                        ub = bin_upper_bound_multi(lcw.data(), rcw.data(), hrow, k,
                                                   lw, rw_after, bw, pL, pR, t.total_w);
                    }
                    if (ub + margin < best.score) can_beat = false;
                }
                if (can_beat) {
                    const int sl = n_surv++;
                    surv_bins[sl] = b;
                    bin_to_slot[b] = std::int8_t(sl);
                    ws.prefix_w.push_back(lw);
                    ws.prefix_n.push_back(ln);
                    for (int c = 0; c < k; ++c) ws.prefix_cw.push_back(lcw[c]);
                }
                for (int c = 0; c < k; ++c) lcw[c] += hrow[c];
                lw += bw;
                ln += bc;
            }

            if (n_surv == 0) continue;
            const std::uint8_t* __restrict qb = ds.col_q(f);
            const float* __restrict cx = ds.col_x(f);
            ws.multi_off.assign(std::size_t(n_surv + 1), 0);
            int tot = 0;
            for (int sl = 0; sl < n_surv; ++sl) {
                ws.multi_off[std::size_t(sl)] = tot;
                tot += int(hcnt[surv_bins[sl]]);
            }
            ws.multi_off[std::size_t(n_surv)] = tot;
            ws.multi_buf.resize(std::size_t(tot));
            ws.multi_pos.assign(ws.multi_off.begin(), ws.multi_off.begin() + n_surv);
            for (int i = 0; i < t.size; ++i) {
                const std::uint32_t r = src[i].row;
                const std::int8_t sl = bin_to_slot[qb[r]];
                if (sl >= 0) {
                    ws.multi_buf[std::size_t(ws.multi_pos[std::size_t(sl)]++)] =
                        {cx[r], src[i].label, src[i].weight};
                }
            }
            for (int sl = 0; sl < n_surv; ++sl) {
                const int off = ws.multi_off[std::size_t(sl)];
                const int cnt = ws.multi_off[std::size_t(sl + 1)] - off;
                if (cnt <= 1) continue;
                SortSampleF64* ptr = ws.multi_buf.data() + off;
                sort_items(ptr, cnt);
                scan_sorted_f64(ds.tolerance, ptr, cnt, k, t.size, t.total_w, t.cw.data(),
                                ws.prefix_n[std::size_t(sl)], ws.prefix_w[std::size_t(sl)],
                                ws.prefix_cw.data() + std::size_t(sl) * std::size_t(k),
                                min_leaf, min_weight_leaf, f, oidx, best);
            }
        }

        std::copy_n(ws.constants.begin(), known, ws.order.begin());
        std::copy(ws.order.begin() + known, ws.order.begin() + f_j, ws.constants.begin() + known);
        const int new_known = f_j;

        if (best.feature < 0) continue;
        const double gain = (t.total_w / root_w) * std::fma(
            -best.left_w / t.total_w, best.left_gini,
            std::fma(-best.right_w / t.total_w, best.right_gini, impurity));
        if (gain + eps < min_decrease) continue;

        int left_n = 0;
        if (best.by_bin) {
            const std::uint8_t* __restrict qb = ds.col_q(best.feature);
            const std::uint8_t cut = std::uint8_t(best.bin_cut);
            for (int i = 0; i < t.size; ++i) left_n += int(qb[src[i].row] <= cut);
        } else {
            const float* __restrict cx = ds.col_x(best.feature);
            const float vlo = best.v_lo;
            for (int i = 0; i < t.size; ++i) left_n += int(cx[src[i].row] <= vlo);
        }
        const int right_n = t.size - left_n;

        WeightedSample* dst = ws.bank[(t.depth + 1) & 1].data() + t.begin;
        WeightedSample* out_l = dst;
        WeightedSample* out_r = dst + left_n;
        int lp = 0, rp = 0;
        double threshold = best.threshold;
        if (best.by_bin) {
            const std::uint8_t* __restrict qb = ds.col_q(best.feature);
            const std::uint8_t cut = std::uint8_t(best.bin_cut);
            const bool need_thr = (ds.kind[std::size_t(best.feature)] == FeatKind::QuantileBinned);
            const std::uint8_t next_b = std::uint8_t(best.bin_next);
            const float* __restrict cx = need_thr ? ds.col_x(best.feature) : nullptr;
            float max_l = -std::numeric_limits<float>::infinity();
            float min_r = std::numeric_limits<float>::infinity();
            for (int i = 0; i < t.size; ++i) {
                const WeightedSample s = src[i];
                const std::uint8_t b = qb[s.row];
                if (b <= cut) {
                    out_l[lp++] = s;
                    if (need_thr && b == cut) {
                        const float v = cx[s.row];
                        if (v > max_l) max_l = v;
                    }
                } else {
                    out_r[rp++] = s;
                    if (need_thr && b == next_b) {
                        const float v = cx[s.row];
                        if (v < min_r) min_r = v;
                    }
                }
            }
            if (need_thr) threshold = (double(max_l) + double(min_r)) * .5;
        } else {
            const float* __restrict cx = ds.col_x(best.feature);
            const float vlo = best.v_lo;
            for (int i = 0; i < t.size; ++i) {
                const WeightedSample s = src[i];
                if (cx[s.row] <= vlo) out_l[lp++] = s;
                else out_r[rp++] = s;
            }
        }

        out.nodes[std::size_t(node_id)].feature = best.feature;
        out.nodes[std::size_t(node_id)].threshold = threshold;

        std::vector<double> lcw(std::size_t(k), 0.), rcw(std::size_t(k), 0.);
        double lw_sum = 0., rw_sum = 0.;
        for (int i = 0; i < left_n; ++i) {
            lcw[out_l[i].label] += out_l[i].weight;
            lw_sum += out_l[i].weight;
        }
        for (int i = 0; i < right_n; ++i) {
            rcw[out_r[i].label] += out_r[i].weight;
            rw_sum += out_r[i].weight;
        }

        ws.stack.push_back({t.begin + left_n, right_n, t.depth + 1, new_known,
                            node_id, false, rw_sum, std::move(rcw)});
        ws.stack.push_back({t.begin, left_n, t.depth + 1, new_known,
                            node_id, true, lw_sum, std::move(lcw)});
    }
}

// ---------------------------------------------------------------------------
// Bootstrap generation matching sklearn's _generate_sample_indices exactly
// ---------------------------------------------------------------------------

// Share the same normalization order between fit, estimators_samples_ and
// OOB scoring. Accumulating w / sum(w) before normalizing the final CDF
// matches NumPy's RandomState.choice, including rounding at bin edges.
struct SampleWeights {
    double constant = 1.;
    bool uniform = true;
    std::vector<double> cdf;

    SampleWeights(const double* sw, std::size_t n, bool weighted_draw) {
        if (!sw) return;
        constant = sw[0];
        double total = 0.;
        for (std::size_t i = 0; i < n; ++i) {
            if (!std::isfinite(sw[i]) || sw[i] < 0.)
                throw InputError("sample_weight must be finite and non-negative");
            total += sw[i];
            if (sw[i] != constant) uniform = false;
        }
        if (!(total > 0. && std::isfinite(total)))
            throw InputError("sample_weight must have finite positive sum");
        if (!weighted_draw) return;
        cdf.resize(n);
        double acc = 0.;
        for (std::size_t i = 0; i < n; ++i) {
            acc += sw[i] / total;
            cdf[i] = acc;
        }
        for (double& c : cdf) c /= acc;
    }

    const double* cdf_ptr() const noexcept { return cdf.empty() ? nullptr : cdf.data(); }
};

template <typename Visit>
inline void for_each_bootstrap_sample(std::uint32_t seed, std::uint32_t rows, int draws,
                                      const double* cdf, Visit visit) noexcept {
    MT19937 rng(seed);
    if (!cdf) {
        for (int i = 0; i < draws; ++i) visit(rng.randint(rows));
    } else {
        for (int i = 0; i < draws; ++i) {
            const auto* it = std::upper_bound(cdf, cdf + rows, rng.random_sample());
            visit(std::min(std::uint32_t(it - cdf), rows - 1u));
        }
    }
}

inline void generate_bootstrap_counts(std::uint32_t tree_seed, int n_samples,
                                      int n_samples_bootstrap,
                                      const double* __restrict cdf,
                                      std::int32_t* __restrict counts,
                                      const std::int32_t* __restrict mult = nullptr) noexcept {
    std::memset(counts, 0, std::size_t(n_samples) * sizeof(std::int32_t));
    for_each_bootstrap_sample(tree_seed, n_samples, n_samples_bootstrap, cdf,
                              [&](std::uint32_t row) { ++counts[row]; });
    if (mult) {
        for (int i = 0; i < n_samples; ++i) counts[i] *= mult[i];
    }
}

// How a bootstrap fit with sample_weight turns into per-tree weights.
//
// sklearn >= 1.9 draws rows in proportion to sample_weight and fits each tree
// on the draw counts. sklearn < 1.9 draws uniformly and fits each tree on
// sample_weight * counts (times the balanced_subsample weights). The older
// rule stays on the exact integer engines when every weight is the same
// (scale the integer tree by that constant afterwards, as for bootstrap=False)
// or a non-negative integer (multiply the counts); anything else needs float64
// tree weights.
struct BootstrapWeights : SampleWeights {
    bool scaled;  // sklearn < 1.9: tree weight = sample_weight * counts
    std::vector<std::int32_t> mult;
    std::int64_t total_bound;

    const std::int32_t* mult_ptr() const noexcept { return mult.empty() ? nullptr : mult.data(); }
    bool integer() const noexcept { return uniform || !cdf.empty() || !mult.empty(); }
    bool scale_counts() const noexcept { return uniform && constant != 1. && cdf.empty(); }

    BootstrapWeights(bool bootstrap, const double* sw, int n, int n_boot, bool draw_by_weight)
        : SampleWeights(sw, n, bootstrap && draw_by_weight),
          scaled(bootstrap && sw && !draw_by_weight),
          total_bound(bootstrap ? n_boot : n) {
        if (!scaled || uniform) return;
        double max_w = 0.;
        for (int i = 0; i < n; ++i) {
            if (sw[i] != std::floor(sw[i])) return;
            max_w = std::max(max_w, sw[i]);
        }
        // Below 2**24 total weight every integer engine packs (weight, class)
        // into 32 bits; mlxlearn.ensemble._forest mirrors this bound.
        if (max_w * double(n_boot) >= double(1 << 24)) return;
        mult.resize(std::size_t(n));
        for (int i = 0; i < n; ++i) mult[std::size_t(i)] = std::int32_t(sw[i]);
        total_bound = std::int64_t(n_boot) * std::int64_t(max_w);
    }
};

inline unsigned derive_splitter_seed(std::uint32_t tree_seed) noexcept {
    MT19937 rng(tree_seed);
    return unsigned(rng.randint(2147483647u));
}

}  // namespace mlx_forest
#pragma GCC visibility pop
