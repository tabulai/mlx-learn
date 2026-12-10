#pragma once

// Fast exact ARM64 NEON uint16 histogram CART builder, zero-copy dataset view,
// GPU->CPU DFS handoff resume engine, and parallel PyBytes tree serializer.
// Guarantees bit-for-bit parity with build_tree_int and scikit-learn.

#include "_forest_builder.h"

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace mlx_forest {

// Exact bitwise check matching decode_u8_bits in _forest_train_shaders.h.
inline bool decode_u8_f32_bits(float v, std::uint32_t& iv) noexcept {
    std::uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    if ((bits & 0x7fffffffu) == 0u) {
        iv = 0u;
        return true;
    }
    if ((bits & 0x80000000u) != 0u) return false;
    const std::uint32_t exp = bits >> 23u;
    if (exp < 127u || exp > 134u) return false;
    const std::uint32_t sh = 150u - exp;
    const std::uint32_t frac_mask = (1u << sh) - 1u;
    if ((bits & frac_mask) != 0u) return false;
    iv = (0x00800000u | (bits & 0x007fffffu)) >> sh;
    return true;
}

inline bool is_u8_f32_bits(float v) noexcept {
    std::uint32_t iv = 0u;
    return decode_u8_f32_bits(v, iv);
}

// Fast 50ns precheck on sampled entries of X to avoid GPU dispatch on clearly
// continuous float32 datasets (exhaustive check still runs on all elements).
inline bool precheck_u8_sample(const float* x, std::size_t total) noexcept {
    if (total == 0u) return false;
    const std::size_t step = std::max<std::size_t>(1u, total / 64u);
    for (std::size_t i = 0; i < total; i += step) {
        if (!is_u8_f32_bits(x[i])) return false;
    }
    return is_u8_f32_bits(x[total - 1u]);
}

// Cache-tiled 16x16 parallel transpose of column-major qcol[d][n] -> row-major qrow[n][d].
inline void build_qrow_blocked(const std::uint8_t* __restrict qcol,
                               std::uint8_t* __restrict qrow,
                               int n_rows, int n_features, int workers) {
    const std::size_t n = std::size_t(n_rows);
    const std::size_t d = std::size_t(n_features);
    constexpr std::size_t block_rows = 256u;
    parallel_for((n + block_rows - 1u) / block_rows, workers, double(n) * double(d) * 2.,
        [&](std::size_t blk) {
            const std::size_t r0 = blk * block_rows;
            const std::size_t r1 = std::min(r0 + block_rows, n);
            alignas(16) std::uint8_t tile[16][16];
            for (std::size_t rb = r0; rb < r1; rb += 16u) {
                const std::size_t rn = std::min<std::size_t>(16u, r1 - rb);
                std::size_t f0 = 0u;
                for (; f0 + 16u <= d; f0 += 16u) {
                    for (std::size_t df = 0u; df < 16u; ++df) {
                        const std::uint8_t* src = qcol + (f0 + df) * n + rb;
                        for (std::size_t dr = 0u; dr < rn; ++dr) tile[dr][df] = src[dr];
                    }
                    for (std::size_t dr = 0u; dr < rn; ++dr) {
                        std::memcpy(qrow + (rb + dr) * d + f0, tile[dr], 16u);
                    }
                }
                for (; f0 < d; ++f0) {
                    const std::uint8_t* src = qcol + f0 * n + rb;
                    for (std::size_t dr = 0u; dr < rn; ++dr) qrow[(rb + dr) * d + f0] = src[dr];
                }
            }
        });
}

// Zero-copy view over column-major + row-major 1-byte exact bins + optional CSC.
struct FastDsView {
    int rows = 0;
    int features = 0;
    int classes = 0;
    const std::uint8_t* qcol = nullptr;
    const std::uint8_t* qrow = nullptr;
    const float* bmin = nullptr;
    const std::uint8_t* kind = nullptr;
    const std::uint8_t* very_sparse = nullptr;
    const int* csc_nnz = nullptr;
    const std::size_t* csc_off = nullptr;
    const std::uint32_t* csc_data = nullptr;
    bool has_csc = false;

    inline const std::uint8_t* col_q(int f) const noexcept {
        return qcol + std::size_t(f) * std::size_t(rows);
    }
};

// Reusable CPU backing store for direct uint8-domain dataset quantization
// (eliminates the 188 MB column-major float32 transpose in ForestDataset::build).
struct FastU8CpuDataset {
    RawVector<std::uint8_t> qcol;
    RawVector<std::uint8_t> qrow;
    RawVector<float> bmin;
    RawVector<std::uint8_t> v2b;
    RawVector<std::uint8_t> kind;
    RawVector<std::uint8_t> very_sparse;
    RawVector<int> csc_nnz;
    RawVector<std::size_t> csc_off;
    RawVector<std::uint32_t> csc_data;
    std::size_t tot_csc = 0u;

    bool build(const float* __restrict x, int n_rows, int n_features, int workers) {
        const std::size_t n = std::size_t(n_rows);
        const std::size_t d = std::size_t(n_features);
        const std::size_t nd = n * d;
        if (!precheck_u8_sample(x, nd)) return false;

        // Pass 1: Parallel row-major scan for exact bitwise u8 verification,
        // 256-bit presence masks, and non-zero counts (zero transpose!).
        const int n_chunks = std::max(1, std::min({workers, 32, (n_rows + 511) / 512}));
        std::vector<std::uint64_t> chunk_masks(std::size_t(n_chunks) * d * 4u, 0ULL);
        std::vector<std::uint32_t> chunk_nz(std::size_t(n_chunks) * d, 0u);
        std::atomic<bool> failed{false};

        parallel_for(std::size_t(n_chunks), n_chunks, double(nd) * 2., [&](std::size_t ci) {
            const std::size_t r0 = (ci * n) / std::size_t(n_chunks);
            const std::size_t r1 = ((ci + 1u) * n) / std::size_t(n_chunks);
            std::uint64_t* __restrict lm = chunk_masks.data() + ci * d * 4u;
            std::uint32_t* __restrict lnz = chunk_nz.data() + ci * d;
            for (std::size_t r = r0; r < r1; ++r) {
                if ((r & 63u) == 0u && failed.load(std::memory_order_relaxed)) return;
                const float* __restrict row = x + r * d;
                for (std::size_t f = 0u; f < d; ++f) {
                    std::uint32_t iv = 0u;
                    if (!decode_u8_f32_bits(row[f], iv)) {
                        failed.store(true, std::memory_order_relaxed);
                        return;
                    }
                    lm[(f << 2u) + (iv >> 6u)] |= (1ULL << (iv & 63u));
                    lnz[f] += (iv != 0u);
                }
            }
        });
        if (failed.load(std::memory_order_relaxed)) return false;

        if (v2b.size() < d * 256u) v2b.resize(d * 256u);
        if (bmin.size() < d * 256u) bmin.resize(d * 256u);
        if (kind.size() < d) kind.resize(d);
        if (very_sparse.size() < d) very_sparse.resize(d);
        if (csc_nnz.size() < d) csc_nnz.resize(d);
        if (csc_off.size() < d + 1u) csc_off.resize(d + 1u);

        tot_csc = 0u;
        for (std::size_t f = 0u; f < d; ++f) {
            std::uint64_t m[4] = {0ULL, 0ULL, 0ULL, 0ULL};
            std::uint32_t nz = 0u;
            for (int ci = 0; ci < n_chunks; ++ci) {
                const std::uint64_t* cm = chunk_masks.data() + (std::size_t(ci) * d + f) * 4u;
                m[0] |= cm[0]; m[1] |= cm[1]; m[2] |= cm[2]; m[3] |= cm[3];
                nz += chunk_nz[std::size_t(ci) * d + f];
            }
            std::uint8_t* v2b_f = v2b.data() + f * 256u;
            float* bm_f = bmin.data() + f * 256u;
            std::uint32_t b = 0u, first_val = 256u;
            for (int w = 0; w < 4; ++w) {
                std::uint64_t bits = m[w];
                while (bits) {
                    const std::uint32_t bit = std::uint32_t(__builtin_ctzll(bits));
                    bits &= bits - 1ULL;
                    const std::uint32_t val = (std::uint32_t(w) << 6u) + bit;
                    if (first_val == 256u) first_val = val;
                    v2b_f[val] = std::uint8_t(b);
                    bm_f[b] = float(val);
                    ++b;
                }
            }
            kind[f] = (b <= 1u) ? 0u : ((b == 2u) ? 1u : 2u);
            const std::uint32_t eff_nz = (first_val == 0u) ? nz : std::uint32_t(n);
            very_sparse[f] = (eff_nz * 5u <= std::uint32_t(n)) ? 1u : 0u;
            const bool want_csc = (kind[f] == 2u) && (eff_nz > 0u) &&
                                  (eff_nz * 20u <= std::uint32_t(n) * 7u);
            csc_nnz[f] = want_csc ? int(eff_nz) : 0;
            csc_off[f] = tot_csc;
            tot_csc += std::size_t(csc_nnz[f]);
        }
        csc_off[d] = tot_csc;

        // Pass 2: Cache-tiled 32x32 single-pass quantization writing both qrow and qcol.
        if (qcol.size() < nd) qcol.resize(nd);
        if (qrow.size() < nd) qrow.resize(nd);
        constexpr std::size_t block_rows = 256u;
        const std::size_t n_rblk = (n + block_rows - 1u) / block_rows;
        const std::uint8_t* __restrict v2b_p = v2b.data();
        std::uint8_t* __restrict qcol_p = qcol.data();
        std::uint8_t* __restrict qrow_p = qrow.data();

        parallel_for(n_rblk, workers, double(nd) * 3., [&](std::size_t blk) {
            const std::size_t r0 = blk * block_rows;
            const std::size_t r1 = std::min(r0 + block_rows, n);
            alignas(32) std::uint8_t tile[32][32];
            for (std::size_t rb = r0; rb < r1; rb += 32u) {
                const std::size_t rn = std::min<std::size_t>(32u, r1 - rb);
                std::size_t f0 = 0u;
                for (; f0 + 32u <= d; f0 += 32u) {
                    for (std::size_t dr = 0u; dr < rn; ++dr) {
                        const float* __restrict xr = x + (rb + dr) * d + f0;
                        std::uint8_t* __restrict qr = qrow_p + (rb + dr) * d + f0;
                        for (std::size_t df = 0u; df < 32u; ++df) {
                            const std::uint32_t iv = std::uint32_t(int(xr[df])) & 255u;
                            const std::uint8_t bv = v2b_p[(f0 + df) * 256u + iv];
                            qr[df] = bv;
                            tile[df][dr] = bv;
                        }
                    }
                    for (std::size_t df = 0u; df < 32u; ++df) {
                        std::memcpy(qcol_p + (f0 + df) * n + rb, tile[df], rn);
                    }
                }
                for (; f0 < d; ++f0) {
                    const std::uint8_t* __restrict v2b_f = v2b_p + f0 * 256u;
                    std::uint8_t* __restrict qc = qcol_p + f0 * n + rb;
                    for (std::size_t dr = 0u; dr < rn; ++dr) {
                        const std::uint32_t iv = std::uint32_t(int(x[(rb + dr) * d + f0])) & 255u;
                        const std::uint8_t bv = v2b_f[iv];
                        qrow_p[(rb + dr) * d + f0] = bv;
                        qc[dr] = bv;
                    }
                }
            }
        });

        // Pass 3: Parallel sparse CSC extraction from column-major qcol.
        if (csc_data.size() < tot_csc) csc_data.resize(tot_csc);
        if (tot_csc > 0u) {
            parallel_for(d, workers, double(nd) * 2., [&](std::size_t f) {
                if (csc_nnz[f] == 0) return;
                std::uint32_t* out_c = csc_data.data() + csc_off[f];
                const std::uint8_t* col = qcol_p + f * n;
                int pos = 0;
                for (int r = 0; r < n_rows; ++r) {
                    if (col[r]) out_c[pos++] = (std::uint32_t(r) << 8u) | std::uint32_t(col[r]);
                }
                csc_nnz[f] = pos;
            });
        }
        return true;
    }

    FastDsView view(int n_rows, int n_features, int n_classes) const noexcept {
        FastDsView v;
        v.rows = n_rows;
        v.features = n_features;
        v.classes = n_classes;
        v.qcol = qcol.data();
        v.qrow = qrow.data();
        v.bmin = bmin.data();
        v.kind = kind.data();
        v.very_sparse = very_sparse.data();
        v.csc_nnz = csc_nnz.data();
        v.csc_off = csc_off.data();
        v.csc_data = tot_csc > 0u ? csc_data.data() : nullptr;
        v.has_csc = (tot_csc > 0u);
        return v;
    }
};

// Exact Lemire-style 64-bit reciprocal modulo table for fast feature drawing.
struct FastModTable {
    std::vector<std::uint64_t> mult;
    void init(int max_d) {
        mult.resize(std::size_t(max_d) + 1u, 0ULL);
        for (int d = 2; d <= max_d; ++d) {
            mult[std::size_t(d)] = (std::uint64_t(-1) / std::uint64_t(d)) + 1ULL;
        }
    }
    inline std::uint32_t mod(std::uint32_t x, std::uint32_t d) const noexcept {
        if (d <= 1u) return 0u;
        return x - std::uint32_t((static_cast<unsigned __int128>(x) *
                                  static_cast<unsigned __int128>(mult[d])) >> 64) * d;
    }
};

// Wire-compatible structs matching _forest_train_shaders.h exactly.
struct GpuNodeHost {
    int l, r, f, s;
    float tlo, thi;
    std::uint32_t slo, shi, tw, coff;
};
static_assert(sizeof(GpuNodeHost) == 40);

struct GpuTreeMetaHost {
    std::uint32_t sb, na, seed, rw, ncap, nbase;
    std::uint32_t on, od, osp, oseed, odone, owork;
};
static_assert(sizeof(GpuTreeMetaHost) == 48);

struct FrameGpuHost {
    std::uint32_t beg, sz, dep, kc;
    int par;
    std::uint32_t lc, tw;
    std::uint32_t cw[16];
};
static_assert(sizeof(FrameGpuHost) == 92);

struct FastFrame {
    int begin, size, depth, known_constants, parent;
    bool left_child;
    std::int64_t total_w, squares;
    std::int64_t cw[16];
};

// Compact 32-bit sample word:
//   bits [0..15]  : row index in [0..65535]
//   bits [16..23] : class index in [0..15]
//   bits [24..31] : sample weight in [1..255]
using CompactSample = std::uint32_t;

inline CompactSample pack_compact_sample(std::uint32_t row, std::uint32_t cls, std::uint32_t w) noexcept {
    return (row & 0xffffu) | ((cls & 0xffu) << 16u) | ((w & 0xffu) << 24u);
}

struct FastCpuWS {
    alignas(64) std::uint16_t h16[4][256 * 12] = {};
    alignas(64) std::uint8_t seen[256] = {};
    std::vector<CompactSample> big_rsw, right_buf;
    std::vector<std::uint8_t> node_wl8;
    std::vector<std::int32_t> boot_cnt;
    std::vector<std::uint16_t> ord_heap;
    std::vector<FastFrame> stk_vec;
};

struct FastBestSplit : IntBestSplit {
    std::uint32_t lcw[12] = {};
};

// ---------------------------------------------------------------------------
// ARM64 NEON uint16 histogram scanners (ak = 2, <=4, <=8, <=12; total_w <= 65535)
// ---------------------------------------------------------------------------

template <int Banks>
inline bool scan_fast_ak2(const FastDsView& ds, int f, int order_idx,
                          std::int64_t total_w, std::int64_t t0, std::int64_t t1,
                          std::int64_t nz0, std::int64_t nz1, bool hz,
                          const std::uint64_t mask[4],
                          std::uint16_t* __restrict h0, std::uint16_t* __restrict h1,
                          std::uint16_t* __restrict h2, std::uint16_t* __restrict h3,
                          FastBestSplit& best) noexcept {
    if (!(mask[0] | mask[1] | mask[2] | mask[3])) return false;
    const int npop = __builtin_popcountll(mask[0]) + __builtin_popcountll(mask[1]) +
                     __builtin_popcountll(mask[2]) + __builtin_popcountll(mask[3]);
    if (!hz && npop == 1) {
        for (int w = 0; w < 4; ++w) {
            if (mask[w]) {
                const int b = (w << 6) + __builtin_ctzll(mask[w]);
                std::memset(h0 + (b << 1), 0, 4);
                if constexpr (Banks >= 2) std::memset(h1 + (b << 1), 0, 4);
                if constexpr (Banks >= 4) {
                    std::memset(h2 + (b << 1), 0, 4);
                    std::memset(h3 + (b << 1), 0, 4);
                }
                break;
            }
        }
        return false;
    }
    const float* bmin = ds.bmin + std::size_t(f) * 256u;
    const double dW = double(total_w), err = 64. * eps * dW * dW;
    double bound = -1.;
    if (std::isfinite(best.score)) {
        const double df = best.score + dW - (double(t0) * t0 + double(t1) * t1) / dW;
        if (df > 0.) bound = 0.5 * dW * df - err;
    }
    std::int64_t l0 = 0, lw = 0;
    int prev_b = -1;
    if (hz) {
        prev_b = 0;
        l0 = t0 - nz0;
        lw = l0 + (t1 - nz1);
    }
    for (int w = 0; w < 4; ++w) {
        std::uint64_t bits = mask[w];
        while (bits) {
            const int b = (w << 6) + __builtin_ctzll(bits);
            bits &= bits - 1ULL;
            std::int64_t c0 = h0[b * 2], c1 = h0[b * 2 + 1];
            std::memset(h0 + b * 2, 0, 4);
            if constexpr (Banks >= 2) {
                c0 += h1[b * 2]; c1 += h1[b * 2 + 1];
                std::memset(h1 + b * 2, 0, 4);
            }
            if constexpr (Banks >= 4) {
                c0 += h2[b * 2] + h3[b * 2];
                c1 += h2[b * 2 + 1] + h3[b * 2 + 1];
                std::memset(h2 + b * 2, 0, 4);
                std::memset(h3 + b * 2, 0, 4);
            }
            if (prev_b < 0) { prev_b = b; l0 = c0; lw = c0 + c1; continue; }
            const std::int64_t rw = total_w - lw;
            const double det = dW * double(l0) - double(lw) * double(t0);
            if (__builtin_expect(det * det >= bound * (double(lw) * double(rw)), 0)) {
                const std::int64_t l1 = lw - l0, r0 = t0 - l0, r1 = t1 - l1;
                const double lg = gini_i64(l0 * l0 + l1 * l1, lw);
                const double rg = gini_i64(r0 * r0 + r1 * r1, rw);
                const double sc = std::fma(-double(rw), rg, -double(lw) * lg);
                if (split_is_better(sc, order_idx, lw, best)) {
                    best.score = sc; best.feature = f; best.order_idx = order_idx;
                    best.by_bin = true; best.bin_cut = prev_b; best.bin_cut_lo = prev_b;
                    best.bin_next = b; best.bin_next_hi = b;
                    best.threshold = (double(bmin[prev_b]) + double(bmin[b])) * 0.5;
                    best.left_gini = lg; best.right_gini = rg;
                    best.left_w = lw; best.right_w = rw;
                    best.lcw[0] = std::uint32_t(l0); best.lcw[1] = std::uint32_t(l1);
                    const double df = sc + dW - (double(t0) * t0 + double(t1) * t1) / dW;
                    if (df > 0.) {
                        const double nb = 0.5 * dW * df - err;
                        if (nb > bound) bound = nb;
                    }
                }
            }
            l0 += c0; lw += c0 + c1; prev_b = b;
        }
    }
    return true;
}

#if defined(__ARM_NEON) || defined(__aarch64__)

template <int Banks>
inline bool scan_fast_ak4(const FastDsView& ds, int f, int order_idx,
                          std::int64_t total_w, const std::int64_t* __restrict acw,
                          const std::int64_t* __restrict nz_cw, bool hz,
                          const std::uint64_t mask[4],
                          std::uint16_t* __restrict h0, std::uint16_t* __restrict h1,
                          std::uint16_t* __restrict h2, std::uint16_t* __restrict h3,
                          FastBestSplit& best) noexcept {
    if (!(mask[0] | mask[1] | mask[2] | mask[3])) return false;
    const int npop = __builtin_popcountll(mask[0]) + __builtin_popcountll(mask[1]) +
                     __builtin_popcountll(mask[2]) + __builtin_popcountll(mask[3]);
    const uint16x4_t z4 = vdup_n_u16(0);
    if (!hz && npop == 1) {
        for (int w = 0; w < 4; ++w) {
            if (mask[w]) {
                const std::size_t off = std::size_t((w << 6) + __builtin_ctzll(mask[w])) << 2;
                vst1_u16(h0 + off, z4);
                if constexpr (Banks >= 2) vst1_u16(h1 + off, z4);
                if constexpr (Banks >= 4) { vst1_u16(h2 + off, z4); vst1_u16(h3 + off, z4); }
                break;
            }
        }
        return false;
    }
    const float* bmin = ds.bmin + std::size_t(f) * 256u;
    const double dW = double(total_w), err = 64. * eps * dW;
    double bound = std::isfinite(best.score) ? (best.score + dW - err) : -1.;
    const std::uint32_t atmp[4] = {
        std::uint32_t(acw[0]), std::uint32_t(acw[1]),
        std::uint32_t(acw[2]), std::uint32_t(acw[3])
    };
    uint32x4_t v_acw = vld1q_u32(atmp), v_l = vdupq_n_u32(0), v_r = v_acw;
    std::int64_t lw = 0;
    std::uint32_t lsq = 0, rsq = 0;
    int prev_b = -1;
    if (hz) {
        prev_b = 0;
        const std::uint32_t nzt[4] = {
            std::uint32_t(nz_cw[0]), std::uint32_t(nz_cw[1]),
            std::uint32_t(nz_cw[2]), std::uint32_t(nz_cw[3])
        };
        v_r = vld1q_u32(nzt);
        v_l = vsubq_u32(v_acw, v_r);
        lw = std::int64_t(vaddvq_u32(v_l));
        lsq = vaddvq_u32(vmulq_u32(v_l, v_l));
        rsq = vaddvq_u32(vmulq_u32(v_r, v_r));
    }
    for (int w = 0; w < 4; ++w) {
        std::uint64_t bits = mask[w];
        while (bits) {
            const int b = (w << 6) + __builtin_ctzll(bits);
            bits &= bits - 1ULL;
            const std::size_t off = std::size_t(b) << 2;
            uint16x4_t c = vld1_u16(h0 + off); vst1_u16(h0 + off, z4);
            if constexpr (Banks >= 2) { c = vadd_u16(c, vld1_u16(h1 + off)); vst1_u16(h1 + off, z4); }
            if constexpr (Banks >= 4) {
                c = vadd_u16(c, vadd_u16(vld1_u16(h2 + off), vld1_u16(h3 + off)));
                vst1_u16(h2 + off, z4); vst1_u16(h3 + off, z4);
            }
            const uint32x4_t vh = vmovl_u16(c);
            if (prev_b < 0) {
                prev_b = b; v_l = vh; v_r = vsubq_u32(v_acw, vh);
                lw = std::int64_t(vaddlv_u16(c));
                lsq = vaddvq_u32(vmulq_u32(v_l, v_l));
                rsq = vaddvq_u32(vmulq_u32(v_r, v_r));
                continue;
            }
            const std::int64_t rw = total_w - lw;
            const double dlw = double(lw), drw = double(rw);
            const double num = std::fma(drw, double(lsq), dlw * double(rsq));
            const double den = dlw * drw;
            if (__builtin_expect(num >= bound * den, 0)) {
                const double lg = gini_i64(std::int64_t(lsq), lw);
                const double rg = gini_i64(std::int64_t(rsq), rw);
                const double sc = std::fma(-drw, rg, -dlw * lg);
                if (split_is_better(sc, order_idx, lw, best)) {
                    best.score = sc; best.feature = f; best.order_idx = order_idx;
                    best.by_bin = true; best.bin_cut = prev_b; best.bin_cut_lo = prev_b;
                    best.bin_next = b; best.bin_next_hi = b;
                    best.threshold = (double(bmin[prev_b]) + double(bmin[b])) * 0.5;
                    best.left_gini = lg; best.right_gini = rg;
                    best.left_w = lw; best.right_w = rw;
                    vst1q_u32(best.lcw, v_l);
                    const double nb = num / den - err;
                    if (nb > bound) bound = nb;
                }
            }
            v_l = vaddq_u32(v_l, vh); v_r = vsubq_u32(v_r, vh);
            lw += std::int64_t(vaddlv_u16(c));
            lsq = vaddvq_u32(vmulq_u32(v_l, v_l));
            rsq = vaddvq_u32(vmulq_u32(v_r, v_r));
            prev_b = b;
        }
    }
    return true;
}

template <int Banks>
inline bool scan_fast_ak8(const FastDsView& ds, int f, int order_idx,
                          std::int64_t total_w, const std::int64_t* __restrict acw,
                          const std::int64_t* __restrict nz_cw, bool hz,
                          const std::uint64_t mask[4],
                          std::uint16_t* __restrict h0, std::uint16_t* __restrict h1,
                          std::uint16_t* __restrict h2, std::uint16_t* __restrict h3,
                          FastBestSplit& best) noexcept {
    if (!(mask[0] | mask[1] | mask[2] | mask[3])) return false;
    const int npop = __builtin_popcountll(mask[0]) + __builtin_popcountll(mask[1]) +
                     __builtin_popcountll(mask[2]) + __builtin_popcountll(mask[3]);
    const uint16x8_t z8 = vdupq_n_u16(0);
    if (!hz && npop == 1) {
        for (int w = 0; w < 4; ++w) {
            if (mask[w]) {
                const std::size_t off = std::size_t((w << 6) + __builtin_ctzll(mask[w])) << 3;
                vst1q_u16(h0 + off, z8);
                if constexpr (Banks >= 2) vst1q_u16(h1 + off, z8);
                if constexpr (Banks >= 4) { vst1q_u16(h2 + off, z8); vst1q_u16(h3 + off, z8); }
                break;
            }
        }
        return false;
    }
    const float* bmin = ds.bmin + std::size_t(f) * 256u;
    const double dW = double(total_w), err = 64. * eps * dW;
    double bound = std::isfinite(best.score) ? (best.score + dW - err) : -1.;
    std::uint32_t atmp[8];
    for (int c = 0; c < 8; ++c) atmp[c] = std::uint32_t(acw[c]);
    uint32x4_t a0 = vld1q_u32(atmp), a1 = vld1q_u32(atmp + 4);
    uint32x4_t l0 = vdupq_n_u32(0), l1 = vdupq_n_u32(0), r0 = a0, r1 = a1;
    std::int64_t lw = 0;
    std::uint32_t lsq = 0, rsq = 0;
    int prev_b = -1;
    if (hz) {
        prev_b = 0;
        std::uint32_t nzt[8];
        for (int c = 0; c < 8; ++c) nzt[c] = std::uint32_t(nz_cw[c]);
        r0 = vld1q_u32(nzt); r1 = vld1q_u32(nzt + 4);
        l0 = vsubq_u32(a0, r0); l1 = vsubq_u32(a1, r1);
        lw = std::int64_t(vaddvq_u32(vaddq_u32(l0, l1)));
        lsq = vaddvq_u32(vmlaq_u32(vmulq_u32(l0, l0), l1, l1));
        rsq = vaddvq_u32(vmlaq_u32(vmulq_u32(r0, r0), r1, r1));
    }
    for (int w = 0; w < 4; ++w) {
        std::uint64_t bits = mask[w];
        while (bits) {
            const int b = (w << 6) + __builtin_ctzll(bits);
            bits &= bits - 1ULL;
            const std::size_t off = std::size_t(b) << 3;
            uint16x8_t c = vld1q_u16(h0 + off); vst1q_u16(h0 + off, z8);
            if constexpr (Banks >= 2) { c = vaddq_u16(c, vld1q_u16(h1 + off)); vst1q_u16(h1 + off, z8); }
            if constexpr (Banks >= 4) {
                c = vaddq_u16(c, vaddq_u16(vld1q_u16(h2 + off), vld1q_u16(h3 + off)));
                vst1q_u16(h2 + off, z8); vst1q_u16(h3 + off, z8);
            }
            const uint32x4_t vh0 = vmovl_u16(vget_low_u16(c));
            const uint32x4_t vh1 = vmovl_u16(vget_high_u16(c));
            if (prev_b < 0) {
                prev_b = b; l0 = vh0; l1 = vh1;
                r0 = vsubq_u32(a0, vh0); r1 = vsubq_u32(a1, vh1);
                lw = std::int64_t(vaddlvq_u16(c));
                lsq = vaddvq_u32(vmlaq_u32(vmulq_u32(l0, l0), l1, l1));
                rsq = vaddvq_u32(vmlaq_u32(vmulq_u32(r0, r0), r1, r1));
                continue;
            }
            const std::int64_t rw = total_w - lw;
            const double dlw = double(lw), drw = double(rw);
            const double num = std::fma(drw, double(lsq), dlw * double(rsq));
            const double den = dlw * drw;
            if (__builtin_expect(num >= bound * den, 0)) {
                const double lg = gini_i64(std::int64_t(lsq), lw);
                const double rg = gini_i64(std::int64_t(rsq), rw);
                const double sc = std::fma(-drw, rg, -dlw * lg);
                if (split_is_better(sc, order_idx, lw, best)) {
                    best.score = sc; best.feature = f; best.order_idx = order_idx;
                    best.by_bin = true; best.bin_cut = prev_b; best.bin_cut_lo = prev_b;
                    best.bin_next = b; best.bin_next_hi = b;
                    best.threshold = (double(bmin[prev_b]) + double(bmin[b])) * 0.5;
                    best.left_gini = lg; best.right_gini = rg;
                    best.left_w = lw; best.right_w = rw;
                    vst1q_u32(best.lcw, l0); vst1q_u32(best.lcw + 4, l1);
                    const double nb = num / den - err;
                    if (nb > bound) bound = nb;
                }
            }
            l0 = vaddq_u32(l0, vh0); l1 = vaddq_u32(l1, vh1);
            r0 = vsubq_u32(r0, vh0); r1 = vsubq_u32(r1, vh1);
            lw += std::int64_t(vaddlvq_u16(c));
            lsq = vaddvq_u32(vmlaq_u32(vmulq_u32(l0, l0), l1, l1));
            rsq = vaddvq_u32(vmlaq_u32(vmulq_u32(r0, r0), r1, r1));
            prev_b = b;
        }
    }
    return true;
}

template <int Banks>
inline bool scan_fast_ak12(const FastDsView& ds, int f, int order_idx,
                           std::int64_t total_w, const std::int64_t* __restrict acw,
                           const std::int64_t* __restrict nz_cw, bool hz,
                           const std::uint64_t mask[4],
                           std::uint16_t* __restrict h0, std::uint16_t* __restrict h1,
                           std::uint16_t* __restrict h2, std::uint16_t* __restrict h3,
                           FastBestSplit& best) noexcept {
    if (!(mask[0] | mask[1] | mask[2] | mask[3])) return false;
    const int npop = __builtin_popcountll(mask[0]) + __builtin_popcountll(mask[1]) +
                     __builtin_popcountll(mask[2]) + __builtin_popcountll(mask[3]);
    const uint16x8_t z8 = vdupq_n_u16(0);
    const uint16x4_t z4 = vdup_n_u16(0);
    if (!hz && npop == 1) {
        for (int w = 0; w < 4; ++w) {
            if (mask[w]) {
                const std::size_t off = std::size_t((w << 6) + __builtin_ctzll(mask[w])) * 12u;
                vst1q_u16(h0 + off, z8); vst1_u16(h0 + off + 8, z4);
                if constexpr (Banks >= 2) { vst1q_u16(h1 + off, z8); vst1_u16(h1 + off + 8, z4); }
                if constexpr (Banks >= 4) {
                    vst1q_u16(h2 + off, z8); vst1_u16(h2 + off + 8, z4);
                    vst1q_u16(h3 + off, z8); vst1_u16(h3 + off + 8, z4);
                }
                break;
            }
        }
        return false;
    }
    const float* bmin = ds.bmin + std::size_t(f) * 256u;
    const double dW = double(total_w), err = 64. * eps * dW;
    double bound = std::isfinite(best.score) ? (best.score + dW - err) : -1.;
    std::uint32_t atmp[12] = {};
    for (int c = 0; c < 12; ++c) atmp[c] = std::uint32_t(acw[c]);
    uint32x4_t a0 = vld1q_u32(atmp), a1 = vld1q_u32(atmp + 4), a2 = vld1q_u32(atmp + 8);
    uint32x4_t l0 = vdupq_n_u32(0), l1 = vdupq_n_u32(0), l2 = vdupq_n_u32(0);
    uint32x4_t r0 = a0, r1 = a1, r2 = a2;
    std::int64_t lw = 0;
    std::uint32_t lsq = 0, rsq = 0;
    int prev_b = -1;
    if (hz) {
        prev_b = 0;
        std::uint32_t nzt[12] = {};
        for (int c = 0; c < 12; ++c) nzt[c] = std::uint32_t(nz_cw[c]);
        r0 = vld1q_u32(nzt); r1 = vld1q_u32(nzt + 4); r2 = vld1q_u32(nzt + 8);
        l0 = vsubq_u32(a0, r0); l1 = vsubq_u32(a1, r1); l2 = vsubq_u32(a2, r2);
        lw = std::int64_t(vaddvq_u32(vaddq_u32(vaddq_u32(l0, l1), l2)));
        lsq = vaddvq_u32(vmlaq_u32(vmlaq_u32(vmulq_u32(l0, l0), l1, l1), l2, l2));
        rsq = vaddvq_u32(vmlaq_u32(vmlaq_u32(vmulq_u32(r0, r0), r1, r1), r2, r2));
    }
    for (int w = 0; w < 4; ++w) {
        std::uint64_t bits = mask[w];
        while (bits) {
            const int b = (w << 6) + __builtin_ctzll(bits);
            bits &= bits - 1ULL;
            const std::size_t off = std::size_t(b) * 12u;
            uint16x8_t ca = vld1q_u16(h0 + off);
            uint16x4_t cb = vld1_u16(h0 + off + 8);
            vst1q_u16(h0 + off, z8); vst1_u16(h0 + off + 8, z4);
            if constexpr (Banks >= 2) {
                ca = vaddq_u16(ca, vld1q_u16(h1 + off));
                cb = vadd_u16(cb, vld1_u16(h1 + off + 8));
                vst1q_u16(h1 + off, z8); vst1_u16(h1 + off + 8, z4);
            }
            if constexpr (Banks >= 4) {
                ca = vaddq_u16(ca, vaddq_u16(vld1q_u16(h2 + off), vld1q_u16(h3 + off)));
                cb = vadd_u16(cb, vadd_u16(vld1_u16(h2 + off + 8), vld1_u16(h3 + off + 8)));
                vst1q_u16(h2 + off, z8); vst1_u16(h2 + off + 8, z4);
                vst1q_u16(h3 + off, z8); vst1_u16(h3 + off + 8, z4);
            }
            const uint32x4_t vh0 = vmovl_u16(vget_low_u16(ca));
            const uint32x4_t vh1 = vmovl_u16(vget_high_u16(ca));
            const uint32x4_t vh2 = vmovl_u16(cb);
            const std::uint32_t bw = vaddlvq_u16(ca) + vaddlv_u16(cb);
            if (prev_b < 0) {
                prev_b = b; l0 = vh0; l1 = vh1; l2 = vh2;
                r0 = vsubq_u32(a0, vh0); r1 = vsubq_u32(a1, vh1); r2 = vsubq_u32(a2, vh2);
                lw = std::int64_t(bw);
                lsq = vaddvq_u32(vmlaq_u32(vmlaq_u32(vmulq_u32(l0, l0), l1, l1), l2, l2));
                rsq = vaddvq_u32(vmlaq_u32(vmlaq_u32(vmulq_u32(r0, r0), r1, r1), r2, r2));
                continue;
            }
            const std::int64_t rw = total_w - lw;
            const double dlw = double(lw), drw = double(rw);
            const double num = std::fma(drw, double(lsq), dlw * double(rsq));
            const double den = dlw * drw;
            if (__builtin_expect(num >= bound * den, 0)) {
                const double lg = gini_i64(std::int64_t(lsq), lw);
                const double rg = gini_i64(std::int64_t(rsq), rw);
                const double sc = std::fma(-drw, rg, -dlw * lg);
                if (split_is_better(sc, order_idx, lw, best)) {
                    best.score = sc; best.feature = f; best.order_idx = order_idx;
                    best.by_bin = true; best.bin_cut = prev_b; best.bin_cut_lo = prev_b;
                    best.bin_next = b; best.bin_next_hi = b;
                    best.threshold = (double(bmin[prev_b]) + double(bmin[b])) * 0.5;
                    best.left_gini = lg; best.right_gini = rg;
                    best.left_w = lw; best.right_w = rw;
                    vst1q_u32(best.lcw, l0); vst1q_u32(best.lcw + 4, l1); vst1q_u32(best.lcw + 8, l2);
                    const double nb = num / den - err;
                    if (nb > bound) bound = nb;
                }
            }
            l0 = vaddq_u32(l0, vh0); l1 = vaddq_u32(l1, vh1); l2 = vaddq_u32(l2, vh2);
            r0 = vsubq_u32(r0, vh0); r1 = vsubq_u32(r1, vh1); r2 = vsubq_u32(r2, vh2);
            lw += std::int64_t(bw);
            lsq = vaddvq_u32(vmlaq_u32(vmlaq_u32(vmulq_u32(l0, l0), l1, l1), l2, l2));
            rsq = vaddvq_u32(vmlaq_u32(vmlaq_u32(vmulq_u32(r0, r0), r1, r1), r2, r2));
            prev_b = b;
        }
    }
    return true;
}

#else  // Portable scalar fallback when compiled without ARM NEON

template <int Banks, int ST>
inline bool scan_fast_scalar(const FastDsView& ds, int f, int order_idx,
                             std::int64_t total_w, const std::int64_t* __restrict acw,
                             const std::int64_t* __restrict nz_cw, bool hz,
                             const std::uint64_t mask[4],
                             std::uint16_t* __restrict h0, std::uint16_t* __restrict h1,
                             std::uint16_t* __restrict h2, std::uint16_t* __restrict h3,
                             FastBestSplit& best) noexcept {
    if (!(mask[0] | mask[1] | mask[2] | mask[3])) return false;
    const int npop = __builtin_popcountll(mask[0]) + __builtin_popcountll(mask[1]) +
                     __builtin_popcountll(mask[2]) + __builtin_popcountll(mask[3]);
    if (!hz && npop == 1) {
        for (int w = 0; w < 4; ++w) if (mask[w]) {
            const std::size_t off = std::size_t((w << 6) + __builtin_ctzll(mask[w])) * ST;
            std::memset(h0 + off, 0, ST * 2u);
            if constexpr (Banks >= 2) std::memset(h1 + off, 0, ST * 2u);
            if constexpr (Banks >= 4) { std::memset(h2 + off, 0, ST * 2u); std::memset(h3 + off, 0, ST * 2u); }
            break;
        }
        return false;
    }
    const float* bmin = ds.bmin + std::size_t(f) * 256u;
    const double dW = double(total_w), err = 64. * eps * dW;
    double bound = std::isfinite(best.score) ? (best.score + dW - err) : -1.;
    std::int64_t lc[ST] = {}, lw = 0, lsq = 0, rsq = 0;
    int prev_b = -1;
    if (hz) {
        prev_b = 0;
        for (int c = 0; c < ST; ++c) {
            const std::int64_t lv = acw[c] - nz_cw[c], rv = nz_cw[c];
            lc[c] = lv; lw += lv; lsq += lv * lv; rsq += rv * rv;
        }
    }
    for (int w = 0; w < 4; ++w) {
        std::uint64_t bits = mask[w];
        while (bits) {
            const int b = (w << 6) + __builtin_ctzll(bits); bits &= bits - 1ULL;
            const std::size_t off = std::size_t(b) * ST;
            std::int64_t hv[ST];
            for (int c = 0; c < ST; ++c) {
                std::int64_t v = h0[off + c]; h0[off + c] = 0;
                if constexpr (Banks >= 2) { v += h1[off + c]; h1[off + c] = 0; }
                if constexpr (Banks >= 4) { v += h2[off + c] + h3[off + c]; h2[off + c] = 0; h3[off + c] = 0; }
                hv[c] = v;
            }
            if (prev_b < 0) {
                prev_b = b; lsq = 0; rsq = 0; lw = 0;
                for (int c = 0; c < ST; ++c) {
                    lc[c] = hv[c]; const std::int64_t rv = acw[c] - hv[c];
                    lw += hv[c]; lsq += hv[c] * hv[c]; rsq += rv * rv;
                }
                continue;
            }
            const std::int64_t rw = total_w - lw;
            const double dlw = double(lw), drw = double(rw);
            const double num = std::fma(drw, double(lsq), dlw * double(rsq)), den = dlw * drw;
            if (__builtin_expect(num >= bound * den, 0)) {
                const double lg = gini_i64(lsq, lw), rg = gini_i64(rsq, rw);
                const double sc = std::fma(-drw, rg, -dlw * lg);
                if (split_is_better(sc, order_idx, lw, best)) {
                    best.score = sc; best.feature = f; best.order_idx = order_idx;
                    best.by_bin = true; best.bin_cut = prev_b; best.bin_cut_lo = prev_b;
                    best.bin_next = b; best.bin_next_hi = b;
                    best.threshold = (double(bmin[prev_b]) + double(bmin[b])) * 0.5;
                    best.left_gini = lg; best.right_gini = rg; best.left_w = lw; best.right_w = rw;
                    for (int cc = 0; cc < ST; ++cc) best.lcw[cc] = std::uint32_t(lc[cc]);
                    const double nb = num / den - err; if (nb > bound) bound = nb;
                }
            }
            lsq = 0; rsq = 0;
            for (int c = 0; c < ST; ++c) {
                lc[c] += hv[c]; lw += hv[c];
                const std::int64_t rv = acw[c] - lc[c];
                lsq += lc[c] * lc[c]; rsq += rv * rv;
            }
            prev_b = b;
        }
    }
    return true;
}

template <int Banks>
inline bool scan_fast_ak4(const FastDsView& ds, int f, int oi, std::int64_t tw,
                          const std::int64_t* a, const std::int64_t* nz, bool hz,
                          const std::uint64_t m[4], std::uint16_t* h0, std::uint16_t* h1,
                          std::uint16_t* h2, std::uint16_t* h3, FastBestSplit& best) noexcept {
    return scan_fast_scalar<Banks, 4>(ds, f, oi, tw, a, nz, hz, m, h0, h1, h2, h3, best);
}
template <int Banks>
inline bool scan_fast_ak8(const FastDsView& ds, int f, int oi, std::int64_t tw,
                          const std::int64_t* a, const std::int64_t* nz, bool hz,
                          const std::uint64_t m[4], std::uint16_t* h0, std::uint16_t* h1,
                          std::uint16_t* h2, std::uint16_t* h3, FastBestSplit& best) noexcept {
    return scan_fast_scalar<Banks, 8>(ds, f, oi, tw, a, nz, hz, m, h0, h1, h2, h3, best);
}
template <int Banks>
inline bool scan_fast_ak12(const FastDsView& ds, int f, int oi, std::int64_t tw,
                           const std::int64_t* a, const std::int64_t* nz, bool hz,
                           const std::uint64_t m[4], std::uint16_t* h0, std::uint16_t* h1,
                           std::uint16_t* h2, std::uint16_t* h3, FastBestSplit& best) noexcept {
    return scan_fast_scalar<Banks, 12>(ds, f, oi, tw, a, nz, hz, m, h0, h1, h2, h3, best);
}
#endif

template <int Banks>
inline bool dispatch_fast_scan(const FastDsView& ds, int f, int order_idx, int ak,
                               std::int64_t total_w, const std::int64_t* acw,
                               const std::int64_t* nz_cw, bool hz,
                               const std::uint64_t mask[4],
                               std::uint16_t* h0, std::uint16_t* h1,
                               std::uint16_t* h2, std::uint16_t* h3,
                               FastBestSplit& best) noexcept {
    if (ak == 2) {
        return scan_fast_ak2<Banks>(ds, f, order_idx, total_w, acw[0], acw[1],
                                    nz_cw ? nz_cw[0] : 0, nz_cw ? nz_cw[1] : 0,
                                    hz, mask, h0, h1, h2, h3, best);
    }
    if (ak <= 4) return scan_fast_ak4<Banks>(ds, f, order_idx, total_w, acw, nz_cw, hz, mask, h0, h1, h2, h3, best);
    if (ak <= 8) return scan_fast_ak8<Banks>(ds, f, order_idx, total_w, acw, nz_cw, hz, mask, h0, h1, h2, h3, best);
    return scan_fast_ak12<Banks>(ds, f, order_idx, total_w, acw, nz_cw, hz, mask, h0, h1, h2, h3, best);
}

// ---------------------------------------------------------------------------
// 4-bank 8x-unrolled / sparse / CSC uint16 histogram accumulators
// ---------------------------------------------------------------------------

template <int ST>
inline void accum_qr_4bank_sw(const std::uint8_t* const* __restrict rptr,
                              const std::uint16_t* __restrict s_sw, int f, int m,
                              std::uint16_t* __restrict h0, std::uint16_t* __restrict h1,
                              std::uint16_t* __restrict h2, std::uint16_t* __restrict h3,
                              std::uint8_t* __restrict seen) noexcept {
    int i = 0;
    for (; i + 8 <= m; i += 8) {
        const std::uint32_t b0 = rptr[i][f], b1 = rptr[i + 1][f];
        const std::uint32_t b2 = rptr[i + 2][f], b3 = rptr[i + 3][f];
        const std::uint32_t b4 = rptr[i + 4][f], b5 = rptr[i + 5][f];
        const std::uint32_t b6 = rptr[i + 6][f], b7 = rptr[i + 7][f];
        const std::uint32_t sw0 = s_sw[i], sw1 = s_sw[i + 1];
        const std::uint32_t sw2 = s_sw[i + 2], sw3 = s_sw[i + 3];
        const std::uint32_t sw4 = s_sw[i + 4], sw5 = s_sw[i + 5];
        const std::uint32_t sw6 = s_sw[i + 6], sw7 = s_sw[i + 7];
        h0[b0 * ST + (sw0 & 0xffu)] += std::uint16_t(sw0 >> 8u); seen[b0] = 1;
        h1[b1 * ST + (sw1 & 0xffu)] += std::uint16_t(sw1 >> 8u); seen[b1] = 1;
        h2[b2 * ST + (sw2 & 0xffu)] += std::uint16_t(sw2 >> 8u); seen[b2] = 1;
        h3[b3 * ST + (sw3 & 0xffu)] += std::uint16_t(sw3 >> 8u); seen[b3] = 1;
        h0[b4 * ST + (sw4 & 0xffu)] += std::uint16_t(sw4 >> 8u); seen[b4] = 1;
        h1[b5 * ST + (sw5 & 0xffu)] += std::uint16_t(sw5 >> 8u); seen[b5] = 1;
        h2[b6 * ST + (sw6 & 0xffu)] += std::uint16_t(sw6 >> 8u); seen[b6] = 1;
        h3[b7 * ST + (sw7 & 0xffu)] += std::uint16_t(sw7 >> 8u); seen[b7] = 1;
    }
    for (; i < m; ++i) {
        const std::uint32_t b = rptr[i][f], sw = s_sw[i];
        h0[b * ST + (sw & 0xffu)] += std::uint16_t(sw >> 8u); seen[b] = 1;
    }
}

template <int ST>
inline void accum_col_4bank_rsw(const std::uint8_t* __restrict qb,
                                const CompactSample* __restrict rsw, int m,
                                std::uint16_t* __restrict h0, std::uint16_t* __restrict h1,
                                std::uint16_t* __restrict h2, std::uint16_t* __restrict h3,
                                std::uint8_t* __restrict seen) noexcept {
    int i = 0;
    for (; i + 8 <= m; i += 8) {
        const std::uint32_t x0 = rsw[i], x1 = rsw[i + 1], x2 = rsw[i + 2], x3 = rsw[i + 3];
        const std::uint32_t x4 = rsw[i + 4], x5 = rsw[i + 5], x6 = rsw[i + 6], x7 = rsw[i + 7];
        const std::uint32_t b0 = qb[x0 & 0xffffu], b1 = qb[x1 & 0xffffu];
        const std::uint32_t b2 = qb[x2 & 0xffffu], b3 = qb[x3 & 0xffffu];
        const std::uint32_t b4 = qb[x4 & 0xffffu], b5 = qb[x5 & 0xffffu];
        const std::uint32_t b6 = qb[x6 & 0xffffu], b7 = qb[x7 & 0xffffu];
        h0[b0 * ST + ((x0 >> 16u) & 0xffu)] += std::uint16_t(x0 >> 24u); seen[b0] = 1;
        h1[b1 * ST + ((x1 >> 16u) & 0xffu)] += std::uint16_t(x1 >> 24u); seen[b1] = 1;
        h2[b2 * ST + ((x2 >> 16u) & 0xffu)] += std::uint16_t(x2 >> 24u); seen[b2] = 1;
        h3[b3 * ST + ((x3 >> 16u) & 0xffu)] += std::uint16_t(x3 >> 24u); seen[b3] = 1;
        h0[b4 * ST + ((x4 >> 16u) & 0xffu)] += std::uint16_t(x4 >> 24u); seen[b4] = 1;
        h1[b5 * ST + ((x5 >> 16u) & 0xffu)] += std::uint16_t(x5 >> 24u); seen[b5] = 1;
        h2[b6 * ST + ((x6 >> 16u) & 0xffu)] += std::uint16_t(x6 >> 24u); seen[b6] = 1;
        h3[b7 * ST + ((x7 >> 16u) & 0xffu)] += std::uint16_t(x7 >> 24u); seen[b7] = 1;
    }
    for (; i < m; ++i) {
        const std::uint32_t x = rsw[i];
        const std::uint32_t b = qb[x & 0xffffu];
        h0[b * ST + ((x >> 16u) & 0xffu)] += std::uint16_t(x >> 24u); seen[b] = 1;
    }
}

template <int ST>
inline int accum_qr_sp_mask_sw(const std::uint8_t* const* __restrict rptr,
                               const std::uint16_t* __restrict s_sw, int f, int m,
                               std::uint16_t* __restrict h0, std::int64_t* __restrict nz_cw,
                               std::uint64_t mask[4]) noexcept {
    int tnz = 0;
    auto add = [&](std::uint32_t b, int idx) {
        const std::uint32_t sw = s_sw[idx];
        const std::uint32_t c = sw & 0xffu;
        const std::uint16_t w = std::uint16_t(sw >> 8u);
        h0[b * ST + c] += w;
        nz_cw[c] += w;
        mask[b >> 6] |= (1ULL << (b & 63u));
        ++tnz;
    };
    int i = 0;
    for (; i + 8 <= m; i += 8) {
        const std::uint32_t b0 = rptr[i][f], b1 = rptr[i + 1][f];
        const std::uint32_t b2 = rptr[i + 2][f], b3 = rptr[i + 3][f];
        const std::uint32_t b4 = rptr[i + 4][f], b5 = rptr[i + 5][f];
        const std::uint32_t b6 = rptr[i + 6][f], b7 = rptr[i + 7][f];
        if ((b0 | b1 | b2 | b3 | b4 | b5 | b6 | b7) == 0u) continue;
        if (b0) add(b0, i);     if (b1) add(b1, i + 1);
        if (b2) add(b2, i + 2); if (b3) add(b3, i + 3);
        if (b4) add(b4, i + 4); if (b5) add(b5, i + 5);
        if (b6) add(b6, i + 6); if (b7) add(b7, i + 7);
    }
    for (; i < m; ++i) {
        const std::uint32_t b = rptr[i][f];
        if (b) add(b, i);
    }
    return tnz;
}

template <int ST>
inline int accum_col_sp_rsw(const std::uint8_t* __restrict qb,
                            const CompactSample* __restrict rsw, int m,
                            std::uint16_t* __restrict h0, std::int64_t* __restrict nz_cw,
                            std::uint8_t* __restrict seen) noexcept {
    int tnz = 0;
    auto add = [&](std::uint32_t b, std::uint32_t x) {
        const std::uint32_t c = (x >> 16u) & 0xffu;
        const std::uint16_t w = std::uint16_t(x >> 24u);
        h0[b * ST + c] += w;
        nz_cw[c] += w;
        seen[b] = 1;
        ++tnz;
    };
    int i = 0;
    for (; i + 8 <= m; i += 8) {
        const std::uint32_t x0 = rsw[i], x1 = rsw[i + 1], x2 = rsw[i + 2], x3 = rsw[i + 3];
        const std::uint32_t x4 = rsw[i + 4], x5 = rsw[i + 5], x6 = rsw[i + 6], x7 = rsw[i + 7];
        const std::uint32_t b0 = qb[x0 & 0xffffu], b1 = qb[x1 & 0xffffu];
        const std::uint32_t b2 = qb[x2 & 0xffffu], b3 = qb[x3 & 0xffffu];
        const std::uint32_t b4 = qb[x4 & 0xffffu], b5 = qb[x5 & 0xffffu];
        const std::uint32_t b6 = qb[x6 & 0xffffu], b7 = qb[x7 & 0xffffu];
        if ((b0 | b1 | b2 | b3 | b4 | b5 | b6 | b7) == 0u) continue;
        if (b0) add(b0, x0); if (b1) add(b1, x1);
        if (b2) add(b2, x2); if (b3) add(b3, x3);
        if (b4) add(b4, x4); if (b5) add(b5, x5);
        if (b6) add(b6, x6); if (b7) add(b7, x7);
    }
    for (; i < m; ++i) {
        const std::uint32_t x = rsw[i];
        const std::uint32_t b = qb[x & 0xffffu];
        if (b) add(b, x);
    }
    return tnz;
}

template <int ST>
inline int accum_csc_h(const FastDsView& ds, int f, int m, unsigned wb, std::uint32_t wm,
                       const std::uint8_t* __restrict nw,
                       std::uint16_t* __restrict h0, std::uint16_t* __restrict h1,
                       std::int64_t* __restrict nz_cw, std::uint8_t* __restrict seen,
                       std::uint64_t mask[4], bool& used_tb, bool& used_mask) noexcept {
    const std::uint32_t* __restrict csc = ds.csc_data + ds.csc_off[std::size_t(f)];
    const int nnz = ds.csc_nnz[std::size_t(f)];
    int tnz = 0;
    used_tb = false;
    used_mask = false;
    if (m * 4 >= ds.rows) {
        used_tb = true;
        std::int64_t nz2[12] = {};
        int p = 0;
        for (; p + 2 <= nnz; p += 2) {
            const std::uint32_t e0 = csc[p], e1 = csc[p + 1];
            const std::uint32_t wl0 = nw[e0 >> 8], wl1 = nw[e1 >> 8];
            const std::uint32_t b0 = e0 & 255u, b1 = e1 & 255u;
            const std::uint32_t c0 = wl0 >> wb, c1 = wl1 >> wb;
            const std::uint16_t w0 = std::uint16_t(wl0 & wm), w1 = std::uint16_t(wl1 & wm);
            h0[b0 * ST + c0] += w0; nz_cw[c0] += w0; seen[b0] |= std::uint8_t(wl0 != 0u); tnz += int(wl0 != 0u);
            h1[b1 * ST + c1] += w1; nz2[c1] += w1;   seen[b1] |= std::uint8_t(wl1 != 0u); tnz += int(wl1 != 0u);
        }
        for (; p < nnz; ++p) {
            const std::uint32_t e = csc[p], wl = nw[e >> 8];
            const std::uint16_t w = std::uint16_t(wl & wm);
            h0[(e & 255u) * ST + (wl >> wb)] += w;
            nz_cw[wl >> wb] += w;
            seen[e & 255u] |= std::uint8_t(wl != 0u);
            tnz += int(wl != 0u);
        }
        for (int c = 0; c < ST; ++c) nz_cw[c] += nz2[c];
    } else if (m <= 1024) {
        used_mask = true;
        auto hit = [&](std::uint32_t e, std::uint32_t wl) {
            const std::uint32_t b = e & 255u, c = wl >> wb;
            const std::uint16_t w = std::uint16_t(wl & wm);
            h0[b * ST + c] += w;
            nz_cw[c] += w;
            mask[b >> 6] |= (1ULL << (b & 63u));
            ++tnz;
        };
        int p = 0;
        for (; p + 4 <= nnz; p += 4) {
            const std::uint32_t e0 = csc[p], e1 = csc[p + 1], e2 = csc[p + 2], e3 = csc[p + 3];
            const std::uint32_t w0 = nw[e0 >> 8], w1 = nw[e1 >> 8], w2 = nw[e2 >> 8], w3 = nw[e3 >> 8];
            if ((w0 | w1 | w2 | w3) == 0u) continue;
            if (w0) hit(e0, w0); if (w1) hit(e1, w1);
            if (w2) hit(e2, w2); if (w3) hit(e3, w3);
        }
        for (; p < nnz; ++p) {
            const std::uint32_t e = csc[p], wl = nw[e >> 8];
            if (wl) hit(e, wl);
        }
    } else {
        auto hit = [&](std::uint32_t e, std::uint32_t wl) {
            const std::uint32_t b = e & 255u, c = wl >> wb;
            const std::uint16_t w = std::uint16_t(wl & wm);
            h0[b * ST + c] += w;
            nz_cw[c] += w;
            seen[b] = 1;
            ++tnz;
        };
        int p = 0;
        for (; p + 4 <= nnz; p += 4) {
            const std::uint32_t e0 = csc[p], e1 = csc[p + 1], e2 = csc[p + 2], e3 = csc[p + 3];
            const std::uint32_t w0 = nw[e0 >> 8], w1 = nw[e1 >> 8], w2 = nw[e2 >> 8], w3 = nw[e3 >> 8];
            if ((w0 | w1 | w2 | w3) == 0u) continue;
            if (w0) hit(e0, w0); if (w1) hit(e1, w1);
            if (w2) hit(e2, w2); if (w3) hit(e3, w3);
        }
        for (; p < nnz; ++p) {
            const std::uint32_t e = csc[p], wl = nw[e >> 8];
            if (wl) hit(e, wl);
        }
    }
    return tnz;
}

// ---------------------------------------------------------------------------
// Fast exact DFS CART builder (k <= 12, total_w <= 65535, max_w <= 255, min_leaf == 1)
// ---------------------------------------------------------------------------

inline void run_dfs_cpu_v8(const FastDsView& ds, const FastModTable& fm,
                           const ForestParams& params, unsigned wb, std::uint32_t wm,
                           int max_w, CompactSample* bank0, CompactSample* bank1, int n_active,
                           std::uint16_t* order, std::vector<FastFrame>& stk,
                           unsigned seed, FastCpuWS& cws, BuiltTree& out) {
    const int n = ds.rows, d = ds.features, k = ds.classes;
    if (int(cws.right_buf.size()) < n_active + 4) {
        cws.right_buf.resize(static_cast<std::size_t>(n_active) + 4u);
        cws.big_rsw.resize(static_cast<std::size_t>(n_active) + 4u);
    }
    const bool can8 = ds.has_csc && ((std::uint32_t(k) << wb) <= 255u) && (std::uint32_t(max_w) <= wm);
    if (can8 && int(cws.node_wl8.size()) < n) cws.node_wl8.resize(static_cast<std::size_t>(n), 0u);

    const std::uint8_t* qrow = ds.qrow;
    const std::uint8_t* rptr[1024];
    std::uint16_t s_sw_loc[1024];

    // Fast stack array for depth <= 60 (99.9999% of trees), spilling to stk vector only if deeper.
    FastFrame stk_arr[64];
    int sp = 0;
    while (!stk.empty() && sp < 62) {
        stk_arr[sp++] = stk.back();
        stk.pop_back();
    }
    for (int a = 0, b = sp - 1; a < b; ++a, --b) std::swap(stk_arr[a], stk_arr[b]);

    while (sp > 0 || !stk.empty()) {
        FastFrame t;
        if (sp > 0) {
            t = stk_arr[--sp];
        } else {
            t = stk.back();
            stk.pop_back();
        }
        const int nid = int(out.nodes.size());
        if (t.parent >= 0) {
            (t.left_child ? out.nodes[std::size_t(t.parent)].left
                          : out.nodes[std::size_t(t.parent)].right) = nid;
        }
        if (t.depth > out.depth) out.depth = t.depth;
        const double imp = gini_i64(t.squares, t.total_w);
        out.nodes.push_back({-1, -1, -2, t.size, -2., imp});
        Index ctmp[16];
        for (int c = 0; c < k; ++c) ctmp[c] = Index(t.cw[c]);
        out.counts_i32.insert(out.counts_i32.end(), ctmp, ctmp + k);

        if (t.depth >= params.max_depth || t.size < params.min_split || imp <= eps) continue;

        const CompactSample* src = ((t.depth & 1) ? bank1 : bank0) + t.begin;
        std::int64_t acw[12] = {};
        std::uint8_t cmap[16] = {}, acls[12] = {};
        int ak = 0, c0_ak2 = 0;
        for (int c = 0; c < k; ++c) {
            if (t.cw[c] > 0) {
                if (ak == 0) c0_ak2 = c;
                cmap[c] = std::uint8_t(ak);
                acls[ak] = std::uint8_t(c);
                acw[ak++] = t.cw[c];
            }
        }
        const bool compressed = (ak < k);
        bool nwl_ready = false, big_rsw_ready = false;
        const bool use_qr = (t.size <= 1024) && (qrow != nullptr);
        const CompactSample* rsw_ptr = src;

        auto ensure_nwl = [&]() {
            if (nwl_ready) return;
            std::uint8_t* __restrict nw = cws.node_wl8.data();
            if (!compressed) {
                for (int i = 0; i < t.size; ++i) {
                    const std::uint32_t s = src[i];
                    nw[s & 0xffffu] = std::uint8_t((((s >> 16u) & 0xffu) << wb) | (s >> 24u));
                }
            } else {
                for (int i = 0; i < t.size; ++i) {
                    const std::uint32_t s = src[i];
                    nw[s & 0xffffu] = std::uint8_t((std::uint32_t(cmap[(s >> 16u) & 0xffu]) << wb) | (s >> 24u));
                }
            }
            nwl_ready = true;
        };
        auto ensure_rsw = [&]() {
            if (!compressed || big_rsw_ready) return;
            CompactSample* __restrict dst_rsw = cws.big_rsw.data();
            const std::uint32_t u0 = std::uint32_t(c0_ak2);
            if (ak == 2) {
                for (int i = 0; i < t.size; ++i) {
                    const std::uint32_t s = src[i];
                    dst_rsw[i] = (s & 0xff00ffffu) | (std::uint32_t(((s >> 16u) & 0xffu) != u0) << 16u);
                }
            } else {
                for (int i = 0; i < t.size; ++i) {
                    const std::uint32_t s = src[i];
                    dst_rsw[i] = (s & 0xff00ffffu) | (std::uint32_t(cmap[(s >> 16u) & 0xffu]) << 16u);
                }
            }
            rsw_ptr = dst_rsw;
            big_rsw_ready = true;
        };

        std::uint32_t s_sw_tiny[16];
        int s2_sl0 = 0;
        std::int64_t s2_w0 = 0, s2_w1 = 0;
        if (use_qr) {
            const std::uint32_t u0 = std::uint32_t(c0_ak2);
            if (t.size == 2) {
                rptr[0] = qrow + std::size_t(src[0] & 0xffffu) * std::size_t(d);
                rptr[1] = qrow + std::size_t(src[1] & 0xffffu) * std::size_t(d);
                s2_sl0 = int(((src[0] >> 16u) & 0xffu) != u0);
                s2_w0 = std::int64_t(src[0] >> 24u);
                s2_w1 = std::int64_t(src[1] >> 24u);
            } else if (t.size <= 16) {
                if (ak == 2) {
                    for (int i = 0; i < t.size; ++i) {
                        const std::uint32_t s = src[i];
                        rptr[i] = qrow + std::size_t(s & 0xffffu) * std::size_t(d);
                        s_sw_tiny[i] = (std::uint32_t(((s >> 16u) & 0xffu) != u0) << 8u) | (s >> 24u);
                    }
                } else if (compressed) {
                    for (int i = 0; i < t.size; ++i) {
                        const std::uint32_t s = src[i];
                        rptr[i] = qrow + std::size_t(s & 0xffffu) * std::size_t(d);
                        s_sw_tiny[i] = (std::uint32_t(cmap[(s >> 16u) & 0xffu]) << 8u) | (s >> 24u);
                    }
                } else {
                    for (int i = 0; i < t.size; ++i) {
                        const std::uint32_t s = src[i];
                        rptr[i] = qrow + std::size_t(s & 0xffffu) * std::size_t(d);
                        s_sw_tiny[i] = ((s >> 8u) & 0xff00u) | (s >> 24u);
                    }
                }
            } else {
                if (ak == 2) {
                    for (int i = 0; i < t.size; ++i) {
                        const std::uint32_t s = src[i];
                        rptr[i] = qrow + std::size_t(s & 0xffffu) * std::size_t(d);
                        s_sw_loc[i] = std::uint16_t(((s >> 16u) & 0xff00u) | std::uint32_t(((s >> 16u) & 0xffu) != u0));
                    }
                } else if (compressed) {
                    for (int i = 0; i < t.size; ++i) {
                        const std::uint32_t s = src[i];
                        rptr[i] = qrow + std::size_t(s & 0xffffu) * std::size_t(d);
                        s_sw_loc[i] = std::uint16_t(((s >> 16u) & 0xff00u) | std::uint32_t(cmap[(s >> 16u) & 0xffu]));
                    }
                } else {
                    for (int i = 0; i < t.size; ++i) {
                        const std::uint32_t s = src[i];
                        rptr[i] = qrow + std::size_t(s & 0xffffu) * std::size_t(d);
                        s_sw_loc[i] = std::uint16_t(s >> 16u);
                    }
                }
            }
        }

        FastBestSplit best;
        const int known = t.known_constants;
        int f_i = d, f_j = known, n_drawn = 0, n_vis = 0, n_samp = 0;

        while (f_i > f_j && (n_vis < params.max_features || n_samp == 0)) {
            ++n_vis;
            if (!seed) seed = 1u;
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            int j = n_drawn + int(fm.mod(seed & 0x7fffffffu, std::uint32_t(f_i - f_j + known - n_drawn)));
            if (j < known) { ++n_drawn; continue; }
            j += f_j - known;
            const int f = int(order[j]);
            if (ds.kind[f] == 0u) { std::swap(order[f_j++], order[j]); continue; }

            bool ok = false;
            if (best.feature >= 0 && best.left_gini == 0. && best.right_gini == 0.) {
                if (use_qr) {
                    const std::uint8_t b0 = rptr[0][f];
                    for (int i = 1; i < t.size; ++i) if (rptr[i][f] != b0) { ok = true; break; }
                } else {
                    const std::uint8_t* qb = ds.col_q(f);
                    const std::uint8_t b0 = qb[src[0] & 0xffffu];
                    for (int i = 1; i < t.size; ++i) if (qb[src[i] & 0xffffu] != b0) { ok = true; break; }
                }
            } else if (use_qr && t.size == 2) {
                std::uint8_t b0 = rptr[0][f], b1 = rptr[1][f];
                if (b0 != b1) {
                    std::int64_t w0 = s2_w0, w1 = s2_w1;
                    int sl0 = s2_sl0;
                    if (b0 > b1) { std::swap(b0, b1); std::swap(w0, w1); sl0 ^= 1; }
                    ok = true;
                    best.score = 0.; best.feature = f; best.order_idx = n_samp;
                    best.by_bin = true; best.bin_cut = b0; best.bin_cut_lo = b0;
                    best.bin_next = b1; best.bin_next_hi = b1;
                    best.threshold = (double(ds.bmin[f * 256 + b0]) + double(ds.bmin[f * 256 + b1])) * 0.5;
                    best.left_gini = 0.; best.right_gini = 0.;
                    best.left_w = w0; best.right_w = w1;
                    best.lcw[0] = (sl0 == 0) ? std::uint32_t(w0) : 0u;
                    best.lcw[1] = (sl0 == 1) ? std::uint32_t(w0) : 0u;
                }
            } else if (use_qr && t.size <= 16) {
                // O(tnz) branchless sparse-only gather + sort + reverse scan.
                std::uint32_t keys[17];
                int tnz = 0;
                for (int i = 0; i < t.size; ++i) {
                    const std::uint32_t b = rptr[i][f];
                    keys[tnz] = (b << 16u) | s_sw_tiny[i];
                    tnz += int(b != 0u);
                }
                if (tnz > 0) {
                    const bool has_z = (tnz < t.size);
                    if (tnz == 1) {
                        if (has_z) {
                            ok = true;
                            const std::uint32_t k0 = keys[0];
                            const std::int64_t rw2 = k0 & 0xffu;
                            const std::uint32_t c = (k0 >> 8u) & 0xffu;
                            const std::int64_t lw = t.total_w - rw2;
                            const std::int64_t lsq = t.squares - rw2 * (2 * acw[c] - rw2);
                            const double lg = gini_i64(lsq, lw);
                            const double sc = -double(lw) * lg;
                            if (split_is_better(sc, n_samp, lw, best)) {
                                const std::uint32_t bn = k0 >> 16u;
                                const float* bmin = ds.bmin + std::size_t(f) * 256u;
                                best.score = sc; best.feature = f; best.order_idx = n_samp;
                                best.by_bin = true; best.bin_cut = 0; best.bin_cut_lo = 0;
                                best.bin_next = int(bn); best.bin_next_hi = int(bn);
                                best.threshold = (double(bmin[0]) + double(bmin[bn])) * 0.5;
                                best.left_gini = lg; best.right_gini = 0.;
                                best.left_w = lw; best.right_w = rw2;
                                for (int cc = 0; cc < ak; ++cc) best.lcw[cc] = std::uint32_t(acw[cc]);
                                best.lcw[c] -= std::uint32_t(rw2);
                            }
                        }
                    } else {
                        auto cs = [](std::uint32_t& a, std::uint32_t& b) {
                            const std::uint32_t lo = a < b ? a : b, hi = a < b ? b : a;
                            a = lo; b = hi;
                        };
                        if (tnz == 2) {
                            cs(keys[0], keys[1]);
                        } else if (tnz == 3) {
                            cs(keys[0], keys[1]); cs(keys[1], keys[2]); cs(keys[0], keys[1]);
                        } else if (tnz == 4) {
                            cs(keys[0], keys[1]); cs(keys[2], keys[3]);
                            cs(keys[0], keys[2]); cs(keys[1], keys[3]); cs(keys[1], keys[2]);
                        } else {
                            for (int i = 1; i < tnz; ++i) {
                                const std::uint32_t key = keys[i];
                                int jj = i - 1;
                                while (jj >= 0 && keys[jj] > key) { keys[jj + 1] = keys[jj]; --jj; }
                                keys[jj + 1] = key;
                            }
                        }
                        if (has_z || ((keys[0] >> 16u) != (keys[tnz - 1] >> 16u))) {
                            ok = true;
                            const float* bmin = ds.bmin + std::size_t(f) * 256u;
                            const double dW = double(t.total_w);
                            if (ak == 2) {
                                const std::int64_t t0 = acw[0], t1 = acw[1];
                                std::int64_t r0 = 0, rw2 = 0;
                                double bound = -1.;
                                const double err = 64. * eps * dW * dW;
                                if (std::isfinite(best.score)) {
                                    const double df = best.score + dW - (double(t0) * t0 + double(t1) * t1) / dW;
                                    if (df > 0.) bound = 0.5 * dW * df - err;
                                }
                                for (int i = tnz - 1; i >= 0; --i) {
                                    const std::uint32_t k_i = keys[i];
                                    const std::int64_t w = k_i & 0xffu;
                                    rw2 += w;
                                    if (((k_i >> 8u) & 0xffu) == 0u) r0 += w;
                                    const std::uint32_t bn = k_i >> 16u;
                                    std::uint32_t bc;
                                    if (i > 0) {
                                        bc = keys[i - 1] >> 16u;
                                        if (bc == bn) continue;
                                    } else {
                                        if (!has_z) break;
                                        bc = 0u;
                                    }
                                    const std::int64_t lw = t.total_w - rw2;
                                    const std::int64_t l0 = t0 - r0;
                                    const double det = dW * double(l0) - double(lw) * double(t0);
                                    if (__builtin_expect(det * det >= bound * (double(lw) * double(rw2)), 0)) {
                                        const std::int64_t l1 = lw - l0, r1 = rw2 - r0;
                                        const double lg = gini_i64(l0 * l0 + l1 * l1, lw);
                                        const double rg = gini_i64(r0 * r0 + r1 * r1, rw2);
                                        const double sc = std::fma(-double(rw2), rg, -double(lw) * lg);
                                        if (split_is_better(sc, n_samp, lw, best)) {
                                            best.score = sc; best.feature = f; best.order_idx = n_samp;
                                            best.by_bin = true; best.bin_cut = int(bc); best.bin_cut_lo = int(bc);
                                            best.bin_next = int(bn); best.bin_next_hi = int(bn);
                                            best.threshold = (double(bmin[bc]) + double(bmin[bn])) * 0.5;
                                            best.left_gini = lg; best.right_gini = rg;
                                            best.left_w = lw; best.right_w = rw2;
                                            best.lcw[0] = std::uint32_t(l0); best.lcw[1] = std::uint32_t(l1);
                                            const double df = sc + dW - (double(t0) * t0 + double(t1) * t1) / dW;
                                            if (df > 0.) bound = 0.5 * dW * df - err;
                                        }
                                    }
                                }
                            } else {
                                std::int64_t rcw[12] = {};
                                std::int64_t rw2 = 0, rsq2 = 0, lsq = t.squares;
                                const double err = 64. * eps * dW;
                                double bound = std::isfinite(best.score) ? (best.score + dW - err) : -1.;
                                for (int i = tnz - 1; i >= 0; --i) {
                                    const std::uint32_t k_i = keys[i];
                                    const std::int64_t w = k_i & 0xffu;
                                    const std::uint32_t c = (k_i >> 8u) & 0xffu;
                                    const std::int64_t or_ = rcw[c], ol = acw[c] - or_;
                                    rcw[c] = or_ + w;
                                    rw2 += w;
                                    rsq2 += w * (2 * or_ + w);
                                    lsq -= w * (2 * ol - w);
                                    const std::uint32_t bn = k_i >> 16u;
                                    std::uint32_t bc;
                                    if (i > 0) {
                                        bc = keys[i - 1] >> 16u;
                                        if (bc == bn) continue;
                                    } else {
                                        if (!has_z) break;
                                        bc = 0u;
                                    }
                                    const std::int64_t lw = t.total_w - rw2;
                                    const double dlw = double(lw), drw = double(rw2);
                                    const double num = std::fma(drw, double(lsq), dlw * double(rsq2));
                                    const double den = dlw * drw;
                                    if (__builtin_expect(num >= bound * den, 0)) {
                                        const double lg = gini_i64(lsq, lw), rg = gini_i64(rsq2, rw2);
                                        const double sc = std::fma(-drw, rg, -dlw * lg);
                                        if (split_is_better(sc, n_samp, lw, best)) {
                                            best.score = sc; best.feature = f; best.order_idx = n_samp;
                                            best.by_bin = true; best.bin_cut = int(bc); best.bin_cut_lo = int(bc);
                                            best.bin_next = int(bn); best.bin_next_hi = int(bn);
                                            best.threshold = (double(bmin[bc]) + double(bmin[bn])) * 0.5;
                                            best.left_gini = lg; best.right_gini = rg;
                                            best.left_w = lw; best.right_w = rw2;
                                            for (int cc = 0; cc < ak; ++cc) best.lcw[cc] = std::uint32_t(acw[cc] - rcw[cc]);
                                            const double nb = num / den - err;
                                            if (nb > bound) bound = nb;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                std::uint16_t *h0 = cws.h16[0], *h1 = cws.h16[1], *h2 = cws.h16[2], *h3 = cws.h16[3];
                std::uint64_t mask[4] = {};
                const int cnnz = ds.has_csc ? ds.csc_nnz[std::size_t(f)] : 0;
                const bool use_csc = can8 && cnnz > 0 &&
                    (use_qr ? (t.size >= 128 && cnnz * 3 < t.size * 2) : (cnnz * 4 < t.size * 3));
                if (use_csc) {
                    ensure_nwl();
                    std::int64_t nz_cw[12] = {};
                    int tnz = 0;
                    bool used_tb = false, used_mask = false;
                    if (ak == 2) tnz = accum_csc_h<2>(ds, f, t.size, wb, wm, cws.node_wl8.data(), h0, h1, nz_cw, cws.seen, mask, used_tb, used_mask);
                    else if (ak <= 4) tnz = accum_csc_h<4>(ds, f, t.size, wb, wm, cws.node_wl8.data(), h0, h1, nz_cw, cws.seen, mask, used_tb, used_mask);
                    else if (ak <= 8) tnz = accum_csc_h<8>(ds, f, t.size, wb, wm, cws.node_wl8.data(), h0, h1, nz_cw, cws.seen, mask, used_tb, used_mask);
                    else tnz = accum_csc_h<12>(ds, f, t.size, wb, wm, cws.node_wl8.data(), h0, h1, nz_cw, cws.seen, mask, used_tb, used_mask);
                    if (tnz > 0) {
                        if (!used_mask) pack_and_clear_seen256(cws.seen, mask);
                        if (used_tb) ok = dispatch_fast_scan<2>(ds, f, n_samp, ak, t.total_w, acw, nz_cw, tnz < t.size, mask, h0, h1, nullptr, nullptr, best);
                        else ok = dispatch_fast_scan<1>(ds, f, n_samp, ak, t.total_w, acw, nz_cw, tnz < t.size, mask, h0, nullptr, nullptr, nullptr, best);
                    }
                } else if (use_qr) {
                    if (ds.very_sparse[f]) {
                        std::int64_t nz_cw[12] = {};
                        int tnz = 0;
                        if (ak == 2) tnz = accum_qr_sp_mask_sw<2>(rptr, s_sw_loc, f, t.size, h0, nz_cw, mask);
                        else if (ak <= 4) tnz = accum_qr_sp_mask_sw<4>(rptr, s_sw_loc, f, t.size, h0, nz_cw, mask);
                        else if (ak <= 8) tnz = accum_qr_sp_mask_sw<8>(rptr, s_sw_loc, f, t.size, h0, nz_cw, mask);
                        else tnz = accum_qr_sp_mask_sw<12>(rptr, s_sw_loc, f, t.size, h0, nz_cw, mask);
                        if (tnz > 0) ok = dispatch_fast_scan<1>(ds, f, n_samp, ak, t.total_w, acw, nz_cw, tnz < t.size, mask, h0, nullptr, nullptr, nullptr, best);
                    } else {
                        if (ak == 2) accum_qr_4bank_sw<2>(rptr, s_sw_loc, f, t.size, h0, h1, h2, h3, cws.seen);
                        else if (ak <= 4) accum_qr_4bank_sw<4>(rptr, s_sw_loc, f, t.size, h0, h1, h2, h3, cws.seen);
                        else if (ak <= 8) accum_qr_4bank_sw<8>(rptr, s_sw_loc, f, t.size, h0, h1, h2, h3, cws.seen);
                        else accum_qr_4bank_sw<12>(rptr, s_sw_loc, f, t.size, h0, h1, h2, h3, cws.seen);
                        pack_and_clear_seen256(cws.seen, mask);
                        ok = dispatch_fast_scan<4>(ds, f, n_samp, ak, t.total_w, acw, nullptr, false, mask, h0, h1, h2, h3, best);
                    }
                } else {
                    ensure_rsw();
                    const std::uint8_t* qb = ds.col_q(f);
                    if (ds.very_sparse[f]) {
                        std::int64_t nz_cw[12] = {};
                        int tnz = 0;
                        if (ak == 2) tnz = accum_col_sp_rsw<2>(qb, rsw_ptr, t.size, h0, nz_cw, cws.seen);
                        else if (ak <= 4) tnz = accum_col_sp_rsw<4>(qb, rsw_ptr, t.size, h0, nz_cw, cws.seen);
                        else if (ak <= 8) tnz = accum_col_sp_rsw<8>(qb, rsw_ptr, t.size, h0, nz_cw, cws.seen);
                        else tnz = accum_col_sp_rsw<12>(qb, rsw_ptr, t.size, h0, nz_cw, cws.seen);
                        if (tnz > 0) {
                            pack_and_clear_seen256(cws.seen, mask);
                            ok = dispatch_fast_scan<1>(ds, f, n_samp, ak, t.total_w, acw, nz_cw, tnz < t.size, mask, h0, nullptr, nullptr, nullptr, best);
                        }
                    } else {
                        if (ak == 2) accum_col_4bank_rsw<2>(qb, rsw_ptr, t.size, h0, h1, h2, h3, cws.seen);
                        else if (ak <= 4) accum_col_4bank_rsw<4>(qb, rsw_ptr, t.size, h0, h1, h2, h3, cws.seen);
                        else if (ak <= 8) accum_col_4bank_rsw<8>(qb, rsw_ptr, t.size, h0, h1, h2, h3, cws.seen);
                        else accum_col_4bank_rsw<12>(qb, rsw_ptr, t.size, h0, h1, h2, h3, cws.seen);
                        pack_and_clear_seen256(cws.seen, mask);
                        ok = dispatch_fast_scan<4>(ds, f, n_samp, ak, t.total_w, acw, nullptr, false, mask, h0, h1, h2, h3, best);
                    }
                }
            }
            if (!ok) std::swap(order[f_j++], order[j]);
            else { ++n_samp; std::swap(order[--f_i], order[j]); }
        }
        if (nwl_ready) {
            for (int i = 0; i < t.size; ++i) cws.node_wl8[src[i] & 0xffffu] = 0u;
        }
        if (best.feature < 0) continue;

        // Zero-lcw 2x-unrolled branchless two-sided partition (best.lcw saved during scan).
        // Safe in-bounds because min_leaf >= 1 guarantees ln <= t.size - 1 and rn <= t.size - 1.
        CompactSample* dst = ((t.depth & 1) ? bank0 : bank1) + t.begin;
        const int bf_win = best.feature;
        const std::uint8_t bcut = std::uint8_t(best.bin_cut);
        CompactSample* rtmp = cws.right_buf.data();
        int ln = 0, rn = 0;
        if (use_qr) {
            int i = 0;
            for (; i + 2 <= t.size; i += 2) {
                const CompactSample s0 = src[i], s1 = src[i + 1];
                const std::uint32_t g0 = (rptr[i][bf_win] <= bcut);
                const std::uint32_t g1 = (rptr[i + 1][bf_win] <= bcut);
                dst[ln] = s0; rtmp[rn] = s0; ln += int(g0); rn += int(g0 ^ 1u);
                dst[ln] = s1; rtmp[rn] = s1; ln += int(g1); rn += int(g1 ^ 1u);
            }
            if (i < t.size) {
                const CompactSample s = src[i];
                const std::uint32_t g = (rptr[i][bf_win] <= bcut);
                dst[ln] = s; rtmp[rn] = s; ln += int(g); rn += int(g ^ 1u);
            }
        } else {
            const std::uint8_t* qb = ds.col_q(bf_win);
            int i = 0;
            for (; i + 2 <= t.size; i += 2) {
                const CompactSample s0 = src[i], s1 = src[i + 1];
                const std::uint32_t g0 = (qb[s0 & 0xffffu] <= bcut);
                const std::uint32_t g1 = (qb[s1 & 0xffffu] <= bcut);
                dst[ln] = s0; rtmp[rn] = s0; ln += int(g0); rn += int(g0 ^ 1u);
                dst[ln] = s1; rtmp[rn] = s1; ln += int(g1); rn += int(g1 ^ 1u);
            }
            if (i < t.size) {
                const CompactSample s = src[i];
                const std::uint32_t g = (qb[s & 0xffffu] <= bcut);
                dst[ln] = s; rtmp[rn] = s; ln += int(g); rn += int(g ^ 1u);
            }
        }
        if (rn > 0) std::memcpy(dst + ln, rtmp, std::size_t(rn) * sizeof(CompactSample));

        out.nodes[std::size_t(nid)].feature = bf_win;
        out.nodes[std::size_t(nid)].threshold = best.threshold;
        FastFrame rf{t.begin + ln, t.size - ln, t.depth + 1, f_j, nid, false, best.right_w, 0, {}};
        FastFrame lf{t.begin, ln, t.depth + 1, f_j, nid, true, best.left_w, 0, {}};
        std::int64_t lsq = 0, rsq2 = 0;
        for (int ai = 0; ai < ak; ++ai) {
            const int c = acls[ai];
            const std::int64_t lc = std::int64_t(best.lcw[ai]), rc = acw[ai] - lc;
            lf.cw[c] = lc; rf.cw[c] = rc;
            lsq += lc * lc; rsq2 += rc * rc;
        }
        lf.squares = lsq; rf.squares = rsq2;
        if (__builtin_expect(sp <= 62, 1)) {
            stk_arr[sp++] = rf;
            stk_arr[sp++] = lf;
        } else {
            for (int si = 0; si < 32; ++si) stk.push_back(stk_arr[si]);
            for (int si = 32; si < sp; ++si) stk_arr[si - 32] = stk_arr[si];
            sp -= 32;
            stk_arr[sp++] = rf;
            stk_arr[sp++] = lf;
        }
    }
}

// Exact fallback DFS resume for 13 <= k <= 16 (rare case where pure-GPU tree
// hits node_cap or stack depth 62 with 13..16 classes).
inline void run_dfs_cpu_k16(const FastDsView& ds, const FastModTable& fm,
                            const ForestParams& params,
                            CompactSample* bank0, CompactSample* bank1, int n_active,
                            std::uint16_t* order, std::vector<FastFrame>& stk,
                            unsigned seed, FastCpuWS& cws, BuiltTree& out) {
    const int d = ds.features, k = ds.classes;
    if (int(cws.right_buf.size()) < n_active + 4) cws.right_buf.resize(static_cast<std::size_t>(n_active) + 4u);
    std::uint32_t hist[256 * 16] = {};
    std::uint8_t seen[256] = {};

    while (!stk.empty()) {
        const FastFrame t = stk.back();
        stk.pop_back();
        const int nid = int(out.nodes.size());
        if (t.parent >= 0) {
            (t.left_child ? out.nodes[std::size_t(t.parent)].left
                          : out.nodes[std::size_t(t.parent)].right) = nid;
        }
        if (t.depth > out.depth) out.depth = t.depth;
        const double imp = gini_i64(t.squares, t.total_w);
        out.nodes.push_back({-1, -1, -2, t.size, -2., imp});
        Index ctmp[16];
        for (int c = 0; c < k; ++c) ctmp[c] = Index(t.cw[c]);
        out.counts_i32.insert(out.counts_i32.end(), ctmp, ctmp + k);
        if (t.depth >= params.max_depth || t.size < params.min_split || imp <= eps) continue;

        const CompactSample* src = ((t.depth & 1) ? bank1 : bank0) + t.begin;
        IntBestSplit best;
        const int known = t.known_constants;
        int f_i = d, f_j = known, n_drawn = 0, n_vis = 0, n_samp = 0;

        while (f_i > f_j && (n_vis < params.max_features || n_samp == 0)) {
            ++n_vis;
            if (!seed) seed = 1u;
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            int j = n_drawn + int(fm.mod(seed & 0x7fffffffu, std::uint32_t(f_i - f_j + known - n_drawn)));
            if (j < known) { ++n_drawn; continue; }
            j += f_j - known;
            const int f = int(order[j]);
            if (ds.kind[f] == 0u) { std::swap(order[f_j++], order[j]); continue; }

            const std::uint8_t* qb = ds.col_q(f);
            for (int i = 0; i < t.size; ++i) {
                const std::uint32_t s = src[i];
                const std::uint32_t b = qb[s & 0xffffu];
                const std::uint32_t c = (s >> 16u) & 0xffu;
                const std::uint32_t w = s >> 24u;
                hist[b * 16u + c] += w;
                seen[b] = 1u;
            }
            std::uint64_t mask[4] = {};
            pack_and_clear_seen256(seen, mask);
            const int npop = __builtin_popcountll(mask[0]) + __builtin_popcountll(mask[1]) +
                             __builtin_popcountll(mask[2]) + __builtin_popcountll(mask[3]);
            if (npop <= 1) {
                for (int w = 0; w < 4; ++w) if (mask[w]) {
                    const int b = (w << 6) + __builtin_ctzll(mask[w]);
                    std::memset(hist + b * 16, 0, 16u * sizeof(std::uint32_t));
                    break;
                }
                std::swap(order[f_j++], order[j]);
                continue;
            }
            const float* bmin = ds.bmin + std::size_t(f) * 256u;
            std::int64_t lcw[16] = {}, lw = 0;
            int prev_b = -1;
            for (int w = 0; w < 4; ++w) {
                std::uint64_t bits = mask[w];
                while (bits) {
                    const int b = (w << 6) + __builtin_ctzll(bits);
                    bits &= bits - 1ULL;
                    if (prev_b >= 0) {
                        const std::int64_t rw = t.total_w - lw;
                        std::int64_t lsq = 0, rsq = 0;
                        for (int c = 0; c < k; ++c) {
                            const std::int64_t lc = lcw[c], rc = t.cw[c] - lc;
                            lsq += lc * lc; rsq += rc * rc;
                        }
                        const double lg = gini_i64(lsq, lw), rg = gini_i64(rsq, rw);
                        const double sc = std::fma(-double(rw), rg, -double(lw) * lg);
                        if (split_is_better(sc, n_samp, lw, best)) {
                            best.score = sc; best.feature = f; best.order_idx = n_samp;
                            best.by_bin = true; best.bin_cut = prev_b; best.bin_cut_lo = prev_b;
                            best.bin_next = b; best.bin_next_hi = b;
                            best.threshold = (double(bmin[prev_b]) + double(bmin[b])) * 0.5;
                            best.left_gini = lg; best.right_gini = rg;
                            best.left_w = lw; best.right_w = rw;
                        }
                    }
                    for (int c = 0; c < k; ++c) {
                        const std::uint32_t v = hist[b * 16 + c];
                        hist[b * 16 + c] = 0u;
                        lcw[c] += v;
                        lw += v;
                    }
                    prev_b = b;
                }
            }
            ++n_samp;
            std::swap(order[--f_i], order[j]);
        }

        if (best.feature < 0) continue;
        CompactSample* dst = ((t.depth & 1) ? bank0 : bank1) + t.begin;
        std::int64_t lcw[16] = {};
        const int bf_win = best.feature;
        const std::uint8_t bcut = std::uint8_t(best.bin_cut);
        const std::uint8_t* qb = ds.col_q(bf_win);
        CompactSample* rtmp = cws.right_buf.data();
        int ln = 0, rn = 0;
        for (int i = 0; i < t.size; ++i) {
            const CompactSample s = src[i];
            const std::uint32_t go_l = (qb[s & 0xffffu] <= bcut);
            dst[ln] = s;
            rtmp[rn] = s;
            ln += int(go_l);
            rn += int(go_l ^ 1u);
            lcw[(s >> 16u) & 0xffu] += go_l ? (s >> 24u) : 0u;
        }
        if (rn > 0) std::memcpy(dst + ln, rtmp, std::size_t(rn) * sizeof(CompactSample));

        out.nodes[std::size_t(nid)].feature = bf_win;
        out.nodes[std::size_t(nid)].threshold = best.threshold;
        FastFrame rf{t.begin + ln, t.size - ln, t.depth + 1, f_j, nid, false, best.right_w, 0, {}};
        FastFrame lf{t.begin, ln, t.depth + 1, f_j, nid, true, best.left_w, 0, {}};
        std::int64_t lsq = 0, rsq2 = 0;
        for (int c = 0; c < k; ++c) {
            const std::int64_t lc = lcw[c], rc = t.cw[c] - lc;
            lf.cw[c] = lc; rf.cw[c] = rc;
            lsq += lc * lc; rsq2 += rc * rc;
        }
        lf.squares = lsq; rf.squares = rsq2;
        stk.push_back(rf);
        stk.push_back(lf);
    }
}

inline void unpack_and_resume_gpu_tree(
    int t, const FastDsView& ds, const FastModTable& fm, const ForestParams& params,
    unsigned wb, std::uint32_t wm, int max_w,
    const GpuTreeMetaHost& meta, const GpuNodeHost* all_gn, const std::uint32_t* all_gc,
    const FrameGpuHost* all_stk, const std::uint16_t* all_ord,
    CompactSample* all_b0, CompactSample* all_b1, FastCpuWS& cws, BuiltTree& out) {
    const int k = ds.classes, d = ds.features;
    const std::uint32_t on = meta.on;
    out.nodes.clear();
    out.counts_i32.clear();
    out.counts_f64.clear();
    out.weighted_f64 = false;
    const std::size_t est_nodes = (meta.osp == 0u)
        ? std::size_t(on)
        : std::max<std::size_t>(
              std::size_t(on) + 256u,
              (params.max_depth <= 10)
                  ? std::size_t(1u << (params.max_depth + 1))
                  : std::size_t(std::min(ds.rows * 2, 14000)));
    if (out.nodes.capacity() < est_nodes) out.nodes.reserve(est_nodes);
    if (out.counts_i32.capacity() < out.nodes.capacity() * std::size_t(k)) {
        out.counts_i32.reserve(out.nodes.capacity() * std::size_t(k));
    }
    out.depth = int(meta.od);

    const GpuNodeHost* gn = all_gn + meta.nbase;
    const std::uint32_t* gc = all_gc + std::size_t(meta.nbase) * std::size_t(k);
    for (std::uint32_t i = 0; i < on; ++i) {
        const std::uint64_t sq = std::uint64_t(gn[i].slo) | (std::uint64_t(gn[i].shi) << 32u);
        const double thr = (gn[i].f >= 0) ? (double(gn[i].tlo) + double(gn[i].thi)) * 0.5 : -2.0;
        const double imp = (gn[i].tw > 0u) ? gini_i64(std::int64_t(sq), std::int64_t(gn[i].tw)) : 0.0;
        out.nodes.push_back({gn[i].l, gn[i].r, gn[i].f, gn[i].s, thr, imp});
    }
    if (on > 0u) {
        const auto* gc_idx = reinterpret_cast<const Index*>(gc);
        out.counts_i32.insert(out.counts_i32.end(), gc_idx, gc_idx + std::size_t(on) * std::size_t(k));
    }
    if (meta.osp == 0u) return;

    std::uint16_t ord_stack[1024];
    std::uint16_t* order = ord_stack;
    if (d > 1024) {
        if (int(cws.ord_heap.size()) < d) cws.ord_heap.resize(std::size_t(d));
        order = cws.ord_heap.data();
    }
    std::memcpy(order, all_ord + std::size_t(t) * std::size_t(d), std::size_t(d) * sizeof(std::uint16_t));

    cws.stk_vec.clear();
    cws.stk_vec.reserve(64u);
    const FrameGpuHost* gs = all_stk + std::size_t(t) * 64u;
    for (std::uint32_t s = 0; s < meta.osp; ++s) {
        FastFrame ff{int(gs[s].beg), int(gs[s].sz), int(gs[s].dep), int(gs[s].kc),
                     gs[s].par, gs[s].lc != 0u, std::int64_t(gs[s].tw), 0, {}};
        std::int64_t sq = 0;
        for (int c = 0; c < k; ++c) {
            ff.cw[c] = std::int64_t(gs[s].cw[c]);
            sq += ff.cw[c] * ff.cw[c];
        }
        ff.squares = sq;
        cws.stk_vec.push_back(ff);
    }

    if (k <= 12 && max_w <= 255) {
        run_dfs_cpu_v8(ds, fm, params, wb, wm, max_w, all_b0 + meta.sb, all_b1 + meta.sb,
                       int(meta.na), order, cws.stk_vec, meta.oseed, cws, out);
    } else {
        run_dfs_cpu_k16(ds, fm, params, all_b0 + meta.sb, all_b1 + meta.sb,
                        int(meta.na), order, cws.stk_vec, meta.oseed, cws, out);
    }
}

// ---------------------------------------------------------------------------
// Parallel PyBytes serializer (allocates uninitialized PyBytes under GIL,
// copies tree node/count buffers in parallel across CPU workers without GIL).
// ---------------------------------------------------------------------------

inline PyObject* pack_trees_to_python(const std::vector<BuiltTree>& trees,
                                      int n_estimators, int workers) {
    PyObject* packed_list = PyList_New(n_estimators);
    PyObject* counts_list = PyList_New(n_estimators);
    PyObject* depths_list = PyList_New(n_estimators);
    PyObject* f64_flags = PyList_New(n_estimators);
    if (!packed_list || !counts_list || !depths_list || !f64_flags) {
        Py_XDECREF(packed_list); Py_XDECREF(counts_list);
        Py_XDECREF(depths_list); Py_XDECREF(f64_flags);
        return nullptr;
    }

    struct CopyJob {
        char* p_dst;
        char* c_dst;
        std::size_t p_bytes;
        std::size_t c_bytes;
    };
    std::vector<CopyJob> jobs(static_cast<std::size_t>(n_estimators));
    std::size_t total_bytes = 0u;

    for (int i = 0; i < n_estimators; ++i) {
        const auto& bt = trees[std::size_t(i)];
        const std::size_t p_bytes = bt.nodes.size() * sizeof(Node);
        const std::size_t c_bytes = bt.weighted_f64
            ? (bt.counts_f64.size() * sizeof(double))
            : (bt.counts_i32.size() * sizeof(Index));
        PyObject* p_obj = PyBytes_FromStringAndSize(nullptr, Py_ssize_t(p_bytes));
        PyObject* c_obj = PyBytes_FromStringAndSize(nullptr, Py_ssize_t(c_bytes));
        PyObject* d_obj = PyLong_FromLong(bt.depth);
        PyObject* f_obj = PyBool_FromLong(bt.weighted_f64 ? 1 : 0);
        if (!p_obj || !c_obj || !d_obj || !f_obj) {
            Py_XDECREF(p_obj); Py_XDECREF(c_obj); Py_XDECREF(d_obj); Py_XDECREF(f_obj);
            Py_DECREF(packed_list); Py_DECREF(counts_list);
            Py_DECREF(depths_list); Py_DECREF(f64_flags);
            return nullptr;
        }
        jobs[std::size_t(i)] = {
            p_bytes ? PyBytes_AS_STRING(p_obj) : nullptr,
            c_bytes ? PyBytes_AS_STRING(c_obj) : nullptr,
            p_bytes, c_bytes
        };
        total_bytes += p_bytes + c_bytes;
        PyList_SET_ITEM(packed_list, i, p_obj);
        PyList_SET_ITEM(counts_list, i, c_obj);
        PyList_SET_ITEM(depths_list, i, d_obj);
        PyList_SET_ITEM(f64_flags, i, f_obj);
    }

    if (total_bytes >= (2u << 20) && workers > 1 && n_estimators > 1) {
        Py_BEGIN_ALLOW_THREADS
        parallel_for(std::size_t(n_estimators), std::min(workers, n_estimators),
                     double(total_bytes) * 0.5, [&](std::size_t i) {
            const auto& bt = trees[i];
            const auto& jb = jobs[i];
            if (jb.p_bytes) std::memcpy(jb.p_dst, bt.nodes.data(), jb.p_bytes);
            if (jb.c_bytes) {
                const void* c_src = bt.weighted_f64
                    ? static_cast<const void*>(bt.counts_f64.data())
                    : static_cast<const void*>(bt.counts_i32.data());
                std::memcpy(jb.c_dst, c_src, jb.c_bytes);
            }
        });
        Py_END_ALLOW_THREADS
    } else {
        for (int i = 0; i < n_estimators; ++i) {
            const auto& bt = trees[std::size_t(i)];
            const auto& jb = jobs[std::size_t(i)];
            if (jb.p_bytes) std::memcpy(jb.p_dst, bt.nodes.data(), jb.p_bytes);
            if (jb.c_bytes) {
                const void* c_src = bt.weighted_f64
                    ? static_cast<const void*>(bt.counts_f64.data())
                    : static_cast<const void*>(bt.counts_i32.data());
                std::memcpy(jb.c_dst, c_src, jb.c_bytes);
            }
        }
    }

    PyObject* ret = PyTuple_New(4);
    if (!ret) {
        Py_DECREF(packed_list); Py_DECREF(counts_list);
        Py_DECREF(depths_list); Py_DECREF(f64_flags);
        return nullptr;
    }
    PyTuple_SET_ITEM(ret, 0, packed_list);
    PyTuple_SET_ITEM(ret, 1, counts_list);
    PyTuple_SET_ITEM(ret, 2, depths_list);
    PyTuple_SET_ITEM(ret, 3, f64_flags);
    return ret;
}

}  // namespace mlx_forest
