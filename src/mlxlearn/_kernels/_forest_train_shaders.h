#pragma once

// Metal Shading Language kernels for fast uint8-domain dataset quantization
// and persistent single-pass / work-budgeted exact CART Random Forest training
// with exact 3-tier Gini scoring (float32 -> exact 128-bit rational -> integer
// IEEE-754 float64 emulation).
//
// Compiled with Metal fast-math enabled so float32 fast-path division runs at
// native hardware speed; every near-tie and every non-u8 / NaN / Inf check uses
// exact integer bitwise arithmetic and is 100% immune to fast-math.

namespace mlx_forest {

inline constexpr const char* forest_train_metal_msl = R"FOREST_TRAIN(
#include <metal_stdlib>
using namespace metal;

struct DsCfg {
    uint n;
    uint d;
};

// Compact 32-bit sample word:
//   bits [0..15]  : row index in [0..65535]
//   bits [16..23] : class index in [0..15]
//   bits [24..31] : sample weight in [1..255]
struct Frame {
    uint begin;
    uint size;
    uint depth;
    uint known_constants;
    int parent;
    uint left_child;
    uint total_w;
    uint cw[16];
};

struct GpuNode {
    int left;
    int right;
    int feature;
    int n_samples;
    float thr_lo;
    float thr_hi;
    uint sq_lo;
    uint sq_hi;
    uint total_w;
    uint count_off;
};

struct GpuTreeMeta {
    uint sample_base;
    uint n_active;
    uint seed;
    uint total_w;
    uint node_cap;
    uint node_base;
    uint out_nodes;
    uint out_depth;
    uint out_sp;
    uint out_seed;
    uint out_done;
    uint out_work;
};

struct ForestGpuCfg {
    uint n_rows;
    uint n_features;
    uint classes;
    uint max_depth;
    uint min_split;
    uint min_leaf;
    uint max_features;
    uint w_bits;
    uint w_mask;
    uint n_trees;
    uint qr_max;
    uint hist_words;
    uint work_budget;
    uint tree_offset;
    uint small_wt;
    uint pad1;
};

// Bitwise IEEE-754 check for exact integer values in [0..255] (handles -0.0f as 0,
// rejects NaN, +/-Inf, negatives, subnormals, non-integers, and values >= 256).
// 100% immune to Metal fast-math optimizations.
static inline bool decode_u8_bits(float v, thread uint& iv) {
    const uint bits = as_type<uint>(v);
    if ((bits & 0x7fffffffu) == 0u) {
        iv = 0u;
        return true;
    }
    if ((bits & 0x80000000u) != 0u) return false;
    const uint exp = bits >> 23u;
    if (exp < 127u || exp > 134u) return false;
    const uint sh = 150u - exp;
    const uint frac_mask = (1u << sh) - 1u;
    if ((bits & frac_mask) != 0u) return false;
    iv = (0x00800000u | (bits & 0x007fffffu)) >> sh;
    return true;
}

// One threadgroup (256 threads) per feature f: register-local 256-bit presence
// bitmask (zero atomics in inner loop!), exact bitwise u8/finite check,
// val2bin LUT, bin_min table, feat_kind (0=Const, 1=Bin, 2=Exact), and nnz.
kernel void ds_scan_u8(
    device const float* X [[buffer(0)]],
    device uchar* feat_kind [[buffer(1)]],
    device uchar* val2bin [[buffer(2)]],
    device float* bin_min [[buffer(3)]],
    device uint* nnz_out [[buffer(4)]],
    device atomic_uint* non_u8_flag [[buffer(5)]],
    constant DsCfg& cfg [[buffer(6)]],
    uint f [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (f >= cfg.d) return;
    const uint n = cfg.n, d = cfg.d;
    threadgroup atomic_uint mask[8];
    threadgroup atomic_uint nz_cnt;
    threadgroup uint tg_nonu8;
    if (tid < 8u) atomic_store_explicit(mask + tid, 0u, memory_order_relaxed);
    if (tid == 0u) {
        atomic_store_explicit(&nz_cnt, 0u, memory_order_relaxed);
        tg_nonu8 = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lm[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    uint lnz = 0u, bad = 0u;
    for (uint r = tid; r < n; r += 256u) {
        uint iv = 0u;
        if (decode_u8_bits(X[ulong(r) * d + f], iv)) {
            lm[iv >> 5u] |= (1u << (iv & 31u));
            if (iv != 0u) ++lnz;
        } else {
            bad = 1u;
            break;
        }
    }
    const uint lane = tid & 31u;
    for (uint w = 0u; w < 8u; ++w) {
        const uint om = simd_or(lm[w]);
        if (lane == 0u && om) atomic_fetch_or_explicit(mask + w, om, memory_order_relaxed);
    }
    const uint snz = simd_sum(lnz);
    if (lane == 0u && snz) atomic_fetch_add_explicit(&nz_cnt, snz, memory_order_relaxed);
    if (simd_any(bad != 0u)) tg_nonu8 = 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg_nonu8 != 0u) {
        if (tid == 0u) atomic_store_explicit(non_u8_flag, 1u, memory_order_relaxed);
        return;
    }
    if (tid == 0u) {
        uint b = 0u, first_val = 256u;
        device uchar* v2b = val2bin + ulong(f) * 256ul;
        device float* bm = bin_min + ulong(f) * 256ul;
        for (uint w = 0u; w < 8u; ++w) {
            uint bits = atomic_load_explicit(mask + w, memory_order_relaxed);
            while (bits) {
                const uint bit = ctz(bits);
                bits &= bits - 1u;
                const uint val = (w << 5u) + bit;
                if (first_val == 256u) first_val = val;
                v2b[val] = uchar(b);
                bm[b] = float(val);
                ++b;
            }
        }
        feat_kind[f] = (b <= 1u) ? uchar(0u) : ((b == 2u) ? uchar(1u) : uchar(2u));
        nnz_out[f] = (first_val == 0u) ? atomic_load_explicit(&nz_cnt, memory_order_relaxed) : n;
    }
}

// 32x32 tiled single-pass quantization writing both column-major qbin_col and
// row-major qbin_row in unified memory.
kernel void ds_quantize_u8(
    device const float* X [[buffer(0)]],
    device const uchar* val2bin [[buffer(1)]],
    device uchar* qbin_col [[buffer(2)]],
    device uchar* qbin_row [[buffer(3)]],
    constant DsCfg& cfg [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    threadgroup uchar tile[32][33];
    const uint f_base = gid.x * 32u, r_base = gid.y * 32u;
    const uint f = f_base + lid.x, r = r_base + lid.y;
    const uint n = cfg.n, d = cfg.d;
    uchar bv = 0u;
    if (r < n && f < d) {
        uint iv = 0u;
        if (decode_u8_bits(X[ulong(r) * d + f], iv)) {
            bv = val2bin[ulong(f) * 256ul + iv];
        }
        qbin_row[ulong(r) * d + f] = bv;
    }
    tile[lid.y][lid.x] = bv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint ft = f_base + lid.y, rt = r_base + lid.x;
    if (ft < d && rt < n) {
        qbin_col[ulong(ft) * n + rt] = tile[lid.x][lid.y];
    }
}

// ---------------------------------------------------------------------------
// Exact 3-tier Gini split comparator (fast-math immune; total_w <= 65535 so
// sum-of-squares lsq/rsq <= 65535^2 = 4,294,836,225 < 2^32 - 1 fits in uint!)
// ---------------------------------------------------------------------------

__attribute__((noinline))
static ulong f64_div_u64_le1(ulong num, ulong den) {
    if (num == 0ul || den == 0ul) return 0ul;
    if (num >= den) return 0x3ff0000000000000ul;
    const uint norm = (clz(den) >= 1u) ? (clz(den) - 1u) : 0u;
    const ulong d_norm = den << norm;
    ulong n_norm = num << norm;
    int e = 1023;
    while (n_norm < d_norm) { n_norm <<= 1u; --e; }
    ulong rem = n_norm - d_norm, mant = 1ul;
    for (int i = 0; i < 52; ++i) {
        rem <<= 1u;
        mant <<= 1u;
        if (rem >= d_norm) { rem -= d_norm; mant |= 1ul; }
    }
    rem <<= 1u;
    if (rem > d_norm || (rem == d_norm && (mant & 1ul))) {
        mant += 1ul;
        if (mant >= (1ul << 53u)) { mant >>= 1u; e += 1; }
    }
    return (ulong(e) << 52u) | (mant & 0x000ffffffffffffful);
}

__attribute__((noinline))
static ulong f64_one_minus(ulong x_bits) {
    if (x_bits == 0ul) return 0x3ff0000000000000ul;
    if (x_bits == 0x3ff0000000000000ul) return 0ul;
    const int diff = 1023 - int(x_bits >> 52u);
    if (diff > 54) return 0x3ff0000000000000ul;
    const ulong xm = (1ul << 52u) | (x_bits & 0x000ffffffffffffful);
    if (diff <= 11) {
        const ulong res = (1ul << uint(52 + diff)) - xm;
        int e = 1023 - diff;
        const int sh = (64 - int(clz(res))) - 53;
        e += sh;
        ulong mant;
        if (sh > 0) {
            ulong base = res >> uint(sh);
            const ulong r = res & ((1ul << uint(sh)) - 1ul);
            const ulong hb = 1ul << uint(sh - 1);
            if (r > hb || (r == hb && (base & 1ul))) base += 1ul;
            if (base >= (1ul << 53u)) { base >>= 1u; e += 1; }
            mant = base;
        } else {
            mant = res << uint(-sh);
        }
        return (ulong(e) << 52u) | (mant & 0x000ffffffffffffful);
    } else {
        const ulong sub_hi = xm >> uint(diff);
        const ulong sub_lo = (diff < 64) ? (xm << uint(64 - diff)) : 0ul;
        const ulong r_lo = 0ul - sub_lo;
        const ulong r_hi = (1ul << 52u) - sub_hi - (sub_lo != 0ul ? 1ul : 0ul);
        ulong mant = (r_hi << 1u) | (r_lo >> 63u);
        const ulong rem_lo = r_lo << 1u;
        const ulong hb = 1ul << 63u;
        int e = 1022;
        if (rem_lo > hb || (rem_lo == hb && (mant & 1ul))) {
            mant += 1ul;
            if (mant >= (1ul << 53u)) { mant >>= 1u; e += 1; }
        }
        return (ulong(e) << 52u) | (mant & 0x000ffffffffffffful);
    }
}

static inline void mul_w_g(uint w, ulong g, thread ulong& hi, thread ulong& lo, thread int& eo) {
    if (g == 0ul || w == 0u) { hi = 0ul; lo = 0ul; eo = -10000; return; }
    const int ge = int(g >> 52u) - 1023;
    const ulong gm = (1ul << 52u) | (g & 0x000ffffffffffffful);
    hi = mulhi(ulong(w), gm);
    lo = ulong(w) * gm;
    eo = ge - 52;
}

static inline void norm125(thread ulong& hi, thread ulong& lo, thread int& eo) {
    if (hi == 0ul && lo == 0ul) return;
    const int bp = (hi != 0ul) ? (127 - int(clz(hi))) : (63 - int(clz(lo)));
    const int ls = 125 - bp;
    if (ls >= 64) { hi = lo << uint(ls - 64); lo = 0ul; }
    else if (ls > 0) { hi = (hi << uint(ls)) | (lo >> uint(64 - ls)); lo <<= uint(ls); }
    eo -= ls;
}

// Bit-exact IEEE-754 float64 emulation of std::fma(rw, rg, lw * lg).
__attribute__((noinline))
static ulong exact_neg_score_f64_bits(uint lsq32, uint lw, uint rsq32, uint rw) {
    const ulong lg = f64_one_minus(f64_div_u64_le1(ulong(lsq32), ulong(lw) * ulong(lw)));
    const ulong rg = f64_one_minus(f64_div_u64_le1(ulong(rsq32), ulong(rw) * ulong(rw)));
    if (lg == 0ul && rg == 0ul) return 0ul;
    ulong hL, lL, hR, lR;
    int eL, eR;
    mul_w_g(lw, lg, hL, lL, eL);
    mul_w_g(rw, rg, hR, lR, eR);
    if (hL != 0ul || lL != 0ul) {
        const int bpL = (hL != 0ul) ? (127 - int(clz(hL))) : (63 - int(clz(lL)));
        const int shL = bpL - 52;
        if (shL > 0) {
            ulong mL, rbL, stL = 0ul;
            if (shL >= 64) {
                const uint s2 = uint(shL - 64);
                mL = hL >> s2;
                if (s2 > 0u) {
                    rbL = (hL >> (s2 - 1u)) & 1ul;
                    if (s2 > 1u && (hL & ((1ul << (s2 - 1u)) - 1ul)) != 0ul) stL = 1ul;
                    if (lL != 0ul) stL = 1ul;
                } else {
                    rbL = lL >> 63u;
                    if ((lL & 0x7ffffffffffffffful) != 0ul) stL = 1ul;
                }
            } else {
                const uint su = uint(shL);
                mL = (hL << (64u - su)) | (lL >> su);
                rbL = (lL >> (su - 1u)) & 1ul;
                if (su > 1u && (lL & ((1ul << (su - 1u)) - 1ul)) != 0ul) stL = 1ul;
            }
            if (rbL && (stL || (mL & 1ul))) mL += 1ul;
            hL = 0ul; lL = mL; eL += shL;
        }
    }
    norm125(hL, lL, eL);
    norm125(hR, lR, eR);
    if (eL < eR) {
        ulong th = hL, tl = lL; int te = eL;
        hL = hR; lL = lR; eL = eR;
        hR = th; lR = tl; eR = te;
    }
    ulong sticky = 0ul;
    if (hR != 0ul || lR != 0ul) {
        const int diff = eL - eR;
        if (diff >= 128) { sticky = 1ul; hR = 0ul; lR = 0ul; }
        else if (diff >= 64) {
            const uint sh = uint(diff - 64);
            sticky = (lR != 0ul) || (sh > 0u && (hR & ((1ul << sh) - 1ul)) != 0ul) ? 1ul : 0ul;
            lR = (sh == 0u) ? hR : (hR >> sh);
            hR = 0ul;
        } else if (diff > 0) {
            const uint sh = uint(diff);
            sticky = ((lR & ((1ul << sh) - 1ul)) != 0ul) ? 1ul : 0ul;
            lR = (lR >> sh) | (hR << (64u - sh));
            hR >>= sh;
        }
    }
    const ulong sL = lL + lR;
    const ulong sH = hL + hR + (sL < lL ? 1ul : 0ul);
    if (sH == 0ul && sL == 0ul) return 0ul;
    const int bp = 127 - int(clz(sH));
    int exp = eL + bp + 1023;
    const uint s2 = uint(bp - 52 - 64);
    ulong mant = sH >> s2;
    const ulong rb = (sH >> (s2 - 1u)) & 1ul;
    const ulong st = sticky | (sL != 0ul ? 1ul : 0ul) |
                     ((s2 > 1u && (sH & ((1ul << (s2 - 1u)) - 1ul)) != 0ul) ? 1ul : 0ul);
    if (rb && (st || (mant & 1ul))) {
        mant += 1ul;
        if (mant >= (1ul << 53u)) { mant >>= 1u; exp += 1; }
    }
    return (ulong(exp) << 52u) | (mant & 0x000ffffffffffffful);
}

static inline int rat_cmp_safe(uint lsq_a, uint lw_a, uint rsq_a, uint rw_a,
                               uint lsq_b, uint lw_b, uint rsq_b, uint rw_b) {
    const ulong na = ulong(rw_a) * ulong(lsq_a) + ulong(lw_a) * ulong(rsq_a);
    const ulong da = ulong(lw_a) * ulong(rw_a);
    const ulong nb = ulong(rw_b) * ulong(lsq_b) + ulong(lw_b) * ulong(rsq_b);
    const ulong db = ulong(lw_b) * ulong(rw_b);
    const ulong ah = mulhi(na, db), al = na * db;
    const ulong bh = mulhi(nb, da), bl = nb * da;
    if (ah == bh && al == bl) return 0;
    const bool agt = (ah > bh) || (ah == bh && al > bl);
    ulong dh, dl;
    if (agt) { dl = al - bl; dh = ah - bh - (al < bl ? 1ul : 0ul); }
    else { dl = bl - al; dh = bh - ah - (bl < al ? 1ul : 0ul); }
    const ulong mh = agt ? ah : bh, ml = agt ? al : bl;
    const int mb = (mh != 0ul) ? (127 - int(clz(mh))) : (63 - int(clz(ml)));
    const int db_pos = (dh != 0ul) ? (127 - int(clz(dh))) : (63 - int(clz(dl)));
    if (mb - db_pos >= 44) return 0;
    return agt ? 2 : -2;
}

static inline bool exact_better_3tier(
    float sc_a, uint lsq_a, uint lw_a, uint rsq_a, uint rw_a,
    float sc_b, uint lsq_b, uint lw_b, uint rsq_b, uint rw_b,
    float f32_tol, bool tie_prefer_lower_lw)
{
    if (sc_a > sc_b + f32_tol) return true;
    if (sc_b > sc_a + f32_tol) return false;
    if (lsq_a == lsq_b && lw_a == lw_b && rsq_a == rsq_b && rw_a == rw_b) {
        return tie_prefer_lower_lw && (lw_a < lw_b);
    }
    const int rc = rat_cmp_safe(lsq_a, lw_a, rsq_a, rw_a, lsq_b, lw_b, rsq_b, rw_b);
    if (rc != 0) return (rc > 0);
    const ulong na = exact_neg_score_f64_bits(lsq_a, lw_a, rsq_a, rw_a);
    const ulong nb = exact_neg_score_f64_bits(lsq_b, lw_b, rsq_b, rw_b);
    return (na < nb) || (tie_prefer_lower_lw && na == nb && lw_a < lw_b);
}

static inline uint find_next_bin_mask(threadgroup const uint* ne_mask, uint b) {
    const uint g = b >> 5u, bit = b & 31u;
    const uint m = (bit < 31u) ? (ne_mask[g] & (~0u << (bit + 1u))) : 0u;
    if (m != 0u) return (g << 5u) + ctz(m);
    for (uint gg = g + 1u; gg < 8u; ++gg) {
        if (ne_mask[gg] != 0u) return (gg << 5u) + ctz(ne_mask[gg]);
    }
    return 256u;
}

static inline uint draw_next_tg(
    uint known, uint max_features,
    threadgroup ushort* order, threadgroup const uchar* feat_kind,
    threadgroup uint& tg_fi, threadgroup uint& tg_fj, threadgroup uint& tg_ndrawn,
    threadgroup uint& tg_nvis, threadgroup uint& tg_nsamp, threadgroup uint& tg_seed,
    threadgroup int& tg_draw_f, threadgroup int& tg_draw_j)
{
    while (tg_fi > tg_fj && (tg_nvis < max_features || tg_nsamp == 0u)) {
        ++tg_nvis;
        if (tg_seed == 0u) tg_seed = 1u;
        tg_seed ^= tg_seed << 13u;
        tg_seed ^= tg_seed >> 17u;
        tg_seed ^= tg_seed << 5u;
        uint j = tg_ndrawn + ((tg_seed & 0x7fffffffu) % (tg_fi - tg_fj + known - tg_ndrawn));
        if (j < known) { ++tg_ndrawn; continue; }
        j += tg_fj - known;
        const ushort f = order[j];
        if (feat_kind[f] == 0u) {
            order[j] = order[tg_fj];
            order[tg_fj] = f;
            ++tg_fj;
            continue;
        }
        tg_draw_f = int(f);
        tg_draw_j = int(j);
        return 1u;
    }
    return 0u;
}

// Persistent per-tree exact DFS builder with work-budgeted CPU handoff.
// 1 threadgroup (256 threads) per tree; exact sklearn DFS order & RNG parity.
// Uses compact 32-bit sample words: row = s & 0xffff, c = (s >> 16) & 0xff, w = s >> 24.
kernel void persistent_rf_handoff(
    device const uchar* qbin_col [[buffer(0)]],
    device const uchar* qbin_row [[buffer(1)]],
    device const uchar* feat_kind_dev [[buffer(2)]],
    device const float* bin_min [[buffer(3)]],
    device uint* bank0 [[buffer(4)]],
    device uint* bank1 [[buffer(5)]],
    device GpuTreeMeta* metas [[buffer(6)]],
    device Frame* stack_buf [[buffer(7)]],
    device GpuNode* nodes_out [[buffer(8)]],
    device uint* counts_out [[buffer(9)]],
    device ushort* order_out [[buffer(10)]],
    constant ForestGpuCfg& cfg [[buffer(11)]],
    threadgroup uint* tg_mem [[threadgroup(0)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    if (tg_id >= cfg.n_trees) return;
    const uint tree_idx = cfg.tree_offset + tg_id;
    const uint n = cfg.n_rows, d = cfg.n_features, k = cfg.classes;

    device GpuTreeMeta& meta = metas[tree_idx];
    device Frame* stack = stack_buf + ulong(tree_idx) * 64ul;
    device GpuNode* my_nodes = nodes_out + meta.node_base;
    device uint* my_counts = counts_out + ulong(meta.node_base) * k;

    const uint hw = cfg.hist_words;
    const uint d_u32 = (d + 1u) >> 1u;
    threadgroup ushort* order = reinterpret_cast<threadgroup ushort*>(tg_mem + hw);
    threadgroup uchar* feat_kind = reinterpret_cast<threadgroup uchar*>(tg_mem + hw + d_u32);

    for (uint i = tid; i < hw; i += 256u) tg_mem[i] = 0u;
    for (uint i = tid; i < d; i += 256u) {
        order[i] = ushort(i);
        feat_kind[i] = feat_kind_dev[i];
    }

    threadgroup int tg_sp, tg_entry_sp;
    threadgroup uint tg_node_cnt, tg_max_depth, tg_seed, tg_ak, tg_c0_ak2, tg_work, tg_stop;
    threadgroup Frame tg_cur;
    threadgroup uchar tg_cmap[16], tg_active_c[16];
    threadgroup uint tg_acw[16];
    threadgroup atomic_uint tg_lcw[16];

    threadgroup float tg_best_sc;
    threadgroup uint tg_best_lsq, tg_best_rsq;
    threadgroup int tg_best_feat;
    threadgroup uint tg_best_cut, tg_best_next, tg_best_lw, tg_best_rw, tg_best_pure;

    threadgroup uint tg_fi, tg_fj, tg_ndrawn, tg_nvis, tg_nsamp;
    threadgroup int tg_draw_f, tg_draw_j;
    threadgroup uint tg_draw_action;

    threadgroup uint sg_totals[8 * 16];
    threadgroup uint ne_mask[8];
    threadgroup float sg_sc[8];
    threadgroup uint sg_lsq[8], sg_rsq[8], sg_b[8], sg_lw[8], sg_pure[8];
    threadgroup uint tie_cnt;
    threadgroup uint tie_lsq[16], tie_rsq[16], tie_b[16], tie_lw[16], tie_pure[16];
    threadgroup uint part_sg_l[16], part_sg_r[16];

    if (tid == 0u) {
        tg_sp = 1;
        tg_node_cnt = 0u;
        tg_max_depth = 0u;
        tg_seed = meta.seed;
        tg_work = 0u;
        tg_stop = 0u;
        if (meta.n_active == 0u) {
            my_nodes[0] = {-1, -1, -2, 0, -2.0f, -2.0f, 0u, 0u, 0u, 0u};
            for (uint c = 0u; c < k; ++c) my_counts[c] = 0u;
            tg_node_cnt = 1u;
            tg_sp = 0;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sm_w = (cfg.small_wt > 0u) ? cfg.small_wt : 25u;

    while (true) {
        // Outer pop loop drains consecutive leaves in tid==0 without barriers.
        if (tid == 0u) {
            uint found_work = 0u;
            while (tg_sp > 0) {
                if ((cfg.work_budget > 0u && tg_work >= cfg.work_budget) ||
                    tg_node_cnt + 2u >= meta.node_cap || tg_sp >= 62) {
                    tg_stop = 1u;
                    break;
                }
                tg_sp -= 1;
                tg_cur = stack[tg_sp];
                const uint nid = tg_node_cnt++;
                if (tg_cur.parent >= 0) {
                    if (tg_cur.left_child) my_nodes[tg_cur.parent].left = int(nid);
                    else my_nodes[tg_cur.parent].right = int(nid);
                }
                if (tg_cur.depth > tg_max_depth) tg_max_depth = tg_cur.depth;
                uint sq = 0u, ak = 0u, c0 = 0u;
                for (uint c = 0u; c < k; ++c) {
                    const uint cc = tg_cur.cw[c];
                    my_counts[ulong(nid) * k + c] = cc;
                    sq += cc * cc;
                    if (cc > 0u) {
                        tg_cmap[c] = uchar(ak);
                        tg_active_c[ak] = uchar(c);
                        tg_acw[ak] = cc;
                        if (ak == 0u) c0 = c;
                        ++ak;
                    } else {
                        tg_cmap[c] = 0u;
                    }
                }
                tg_ak = ak;
                tg_c0_ak2 = c0;
                my_nodes[nid] = {
                    -1, -1, -2, int(tg_cur.size), -2.0f, -2.0f,
                    sq, 0u, tg_cur.total_w, nid * k
                };
                if (tg_cur.depth >= cfg.max_depth ||
                    tg_cur.size < cfg.min_split ||
                    tg_cur.size < 2u * cfg.min_leaf ||
                    ak <= 1u) {
                    continue;
                }
                tg_work += (tg_cur.size <= 32u) ? sm_w
                         : ((tg_cur.size <= 256u) ? 65u : (70u + (tg_cur.size >> 4u)));
                tg_entry_sp = tg_sp;
                found_work = 1u;
                if (tg_cur.size > 32u) {
                    tg_best_sc = -INFINITY;
                    tg_best_lsq = 0u;
                    tg_best_rsq = 0u;
                    tg_best_feat = -1;
                    tg_best_cut = 0u;
                    tg_best_next = 0u;
                    tg_best_lw = 0u;
                    tg_best_rw = 0u;
                    tg_best_pure = 0u;
                    tg_fi = d;
                    tg_fj = tg_cur.known_constants;
                    tg_ndrawn = 0u;
                    tg_nvis = 0u;
                    tg_nsamp = 0u;
                    tg_draw_action = draw_next_tg(
                        tg_cur.known_constants, cfg.max_features, order, feat_kind,
                        tg_fi, tg_fj, tg_ndrawn, tg_nvis, tg_nsamp, tg_seed, tg_draw_f, tg_draw_j);
                }
                break;
            }
            if (!found_work) tg_stop = 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tg_stop) break;

        // Path A: m <= 32 — barrier-free single-SIMDgroup subtree drain with
        // zero-sort 2-value shortcut and lockstep bitonic sort + exact 3-tier scan.
        if (tg_cur.size <= 32u) {
            if (simd_id == 0u) {
                const int entry_sp = tg_entry_sp;
                while (true) {
                    const uint m = tg_cur.size, depth = tg_cur.depth, total_w = tg_cur.total_w;
                    const uint ak = tg_ak, c0_ak2 = tg_c0_ak2, known = tg_cur.known_constants;
                    const float f32_tol = 4e-6f * float(total_w);
                    device const uint* src = ((depth & 1u) ? bank1 : bank0) + meta.sample_base + tg_cur.begin;
                    device uint* dst = ((depth & 1u) ? bank0 : bank1) + meta.sample_base + tg_cur.begin;

                    const bool active = (simd_lane < m);
                    const uint my_s = active ? src[simd_lane] : 0u;
                    const uint my_row = my_s & 0xffffu;
                    const uint my_c_raw = (my_s >> 16u) & 0xffu;
                    const uint my_w = active ? (my_s >> 24u) : 0u;
                    const uint my_slot = (ak == 2u) ? uint(my_c_raw != c0_ak2) : uint(tg_cmap[my_c_raw]);
                    const uint my_sw = (my_slot << 8u) | my_w;
                    device const uchar* my_qrow = active ? (qbin_row + ulong(my_row) * d) : nullptr;
                    const uint sort_lim = (m <= 4u) ? 4u : ((m <= 8u) ? 8u : ((m <= 16u) ? 16u : 32u));

                    uint seed = tg_seed;
                    uint f_i = d, f_j = known, n_drawn = 0u, n_vis = 0u, n_samp = 0u;
                    float best_sc = -INFINITY;
                    uint best_lsq = 0u, best_rsq = 0u;
                    int best_f = -1;
                    uint best_cut = 0u, best_next = 0u, best_lw = 0u, best_rw = 0u, best_pure = 0u;

                    while (true) {
                        int f = -1, j_sel = -1;
                        if (simd_lane == 0u) {
                            while (f_i > f_j && (n_vis < cfg.max_features || n_samp == 0u)) {
                                ++n_vis;
                                if (seed == 0u) seed = 1u;
                                seed ^= seed << 13u; seed ^= seed >> 17u; seed ^= seed << 5u;
                                uint j = n_drawn + ((seed & 0x7fffffffu) % (f_i - f_j + known - n_drawn));
                                if (j < known) { ++n_drawn; continue; }
                                j += f_j - known;
                                const ushort cf = order[j];
                                if (feat_kind[cf] == 0u) { order[j] = order[f_j]; order[f_j] = cf; ++f_j; continue; }
                                f = int(cf); j_sel = int(j); break;
                            }
                        }
                        f = simd_broadcast_first(f);
                        if (f < 0) break;

                        const uint b = active ? uint(my_qrow[f]) : 256u;
                        const uint b0 = simd_broadcast_first(b);
                        const uint diff_m = uint(simd_vote::vote_t(simd_ballot(active && (b != b0))));
                        if (diff_m == 0u) {
                            if (simd_lane == 0u) { ushort t = order[f_j]; order[f_j] = order[j_sel]; order[j_sel] = t; ++f_j; }
                            continue;
                        }
                        if (best_pure) {
                            if (simd_lane == 0u) { ++n_samp; --f_i; ushort t = order[f_i]; order[f_i] = order[j_sel]; order[j_sel] = t; }
                            continue;
                        }
                        if (m == 2u) {
                            const uint b1 = simd_shuffle(b, 1u);
                            const uint w0 = simd_broadcast_first(my_w), w1 = simd_shuffle(my_w, 1u);
                            const uint lo_b = min(b0, b1), hi_b = max(b0, b1);
                            const uint lw2 = (b0 < b1) ? w0 : w1;
                            best_sc = float(total_w);
                            best_f = f; best_cut = lo_b; best_next = hi_b;
                            best_lw = lw2; best_rw = total_w - lw2; best_pure = 1u;
                            best_lsq = lw2 * lw2; best_rsq = best_rw * best_rw;
                        } else {
                            const uint b_other = simd_shuffle(b, ctz(diff_m));
                            if (!simd_any(active && (b != b0) && (b != b_other))) {
                                const uint lo_b = min(b0, b_other), hi_b = max(b0, b_other);
                                const bool in_lo = active && (b == lo_b);
                                const uint lw2 = simd_sum(in_lo ? my_w : 0u);
                                const uint rw2 = total_w - lw2;
                                uint lsq2 = 0u, rsq2 = 0u;
                                if (ak == 2u) {
                                    const uint l0 = simd_sum((in_lo && my_slot == 0u) ? my_w : 0u);
                                    const uint l1 = lw2 - l0;
                                    const uint r0 = tg_acw[0] - l0, r1 = tg_acw[1] - l1;
                                    lsq2 = l0 * l0 + l1 * l1;
                                    rsq2 = r0 * r0 + r1 * r1;
                                } else {
                                    for (uint c = 0u; c < ak; ++c) {
                                        const uint lc = simd_sum((in_lo && my_slot == c) ? my_w : 0u);
                                        const uint rc = tg_acw[c] - lc;
                                        lsq2 += lc * lc;
                                        rsq2 += rc * rc;
                                    }
                                }
                                if (simd_lane == 0u) {
                                    const float sc2 = float(lsq2) / float(lw2) + float(rsq2) / float(rw2);
                                    const uint pure2 = (lsq2 == lw2 * lw2 && rsq2 == rw2 * rw2) ? 1u : 0u;
                                    const bool better = (best_f < 0) || exact_better_3tier(
                                        sc2, lsq2, lw2, rsq2, rw2,
                                        best_sc, best_lsq, best_lw, best_rsq, best_rw, f32_tol, false);
                                    if (better) {
                                        best_sc = sc2; best_lsq = lsq2; best_rsq = rsq2;
                                        best_f = f; best_cut = lo_b; best_next = hi_b;
                                        best_lw = lw2; best_rw = rw2; best_pure = pure2;
                                    }
                                }
                                best_pure = simd_broadcast_first(best_pure);
                            } else {
                                uint key = (b << 16u) | my_sw;
                                for (uint sz = 2u; sz <= sort_lim; sz <<= 1u) {
                                    const bool asc = ((simd_lane & sz) == 0u);
                                    for (uint st = sz >> 1u; st > 0u; st >>= 1u) {
                                        const uint other = simd_shuffle_xor(key, st);
                                        key = (asc == ((simd_lane & st) != 0u)) ? max(key, other) : min(key, other);
                                    }
                                }
                                const uint sb = key >> 16u, sw_slot = (key >> 8u) & 0xffu;
                                const uint sw_w = active ? (key & 0xffu) : 0u;
                                const uint next_sb = simd_shuffle_down(sb, 1u);
                                const bool is_cut = (simd_lane + 1u < m) && (sb != next_sb);
                                const uint lw = simd_prefix_inclusive_sum(sw_w);
                                uint lsq = 0u, rsq = 0u;
                                if (ak == 2u) {
                                    const uint l0 = simd_prefix_inclusive_sum((sw_slot == 0u) ? sw_w : 0u);
                                    const uint l1 = lw - l0;
                                    const uint r0 = tg_acw[0] - l0, r1 = tg_acw[1] - l1;
                                    lsq = l0 * l0 + l1 * l1;
                                    rsq = r0 * r0 + r1 * r1;
                                } else {
                                    for (uint c = 0u; c < ak; ++c) {
                                        const uint lc = simd_prefix_inclusive_sum((sw_slot == c) ? sw_w : 0u);
                                        const uint rc = tg_acw[c] - lc;
                                        lsq += lc * lc;
                                        rsq += rc * rc;
                                    }
                                }
                                const uint rw = total_w - lw;
                                float sc = -INFINITY;
                                uint pure = 0u;
                                if (is_cut && lw > 0u && rw > 0u) {
                                    sc = float(lsq) / float(lw) + float(rsq) / float(rw);
                                    pure = (lsq == lw * lw && rsq == rw * rw) ? 1u : 0u;
                                }
                                const float fmax = simd_max(sc);
                                const uint tm = uint(simd_vote::vote_t(simd_ballot(is_cut && (sc >= fmax - f32_tol))));
                                uint wl = (tm != 0u) ? ctz(tm) : 0u;
                                uint tie_m = 0u;
                                if (popcount(tm) > 1u) {
                                    const bool in_t = is_cut && (sc >= fmax - f32_tol);
                                    uint blsq = in_t ? lsq : 0u, brsq = in_t ? rsq : 0u;
                                    uint blw = in_t ? lw : 0u, bl = simd_lane;
                                    bool seen_eq = false;
                                    for (uint off = 16u; off > 0u; off >>= 1u) {
                                        const uint olsq = simd_shuffle_down(blsq, off);
                                        const uint orsq = simd_shuffle_down(brsq, off);
                                        const uint olw = simd_shuffle_down(blw, off);
                                        const uint ol = simd_shuffle_down(bl, off);
                                        bool take = false;
                                        if (olw > 0u) {
                                            if (blw == 0u) take = true;
                                            else {
                                                const int rc = rat_cmp_safe(olsq, olw, orsq, total_w - olw,
                                                                            blsq, blw, brsq, total_w - blw);
                                                if (rc == 0) seen_eq = true;
                                                take = (rc > 0) || (rc == 0 && olw < blw);
                                            }
                                        }
                                        if (take) { blsq = olsq; brsq = orsq; blw = olw; bl = ol; }
                                    }
                                    wl = simd_broadcast_first(bl);
                                    if (simd_any(seen_eq)) {
                                        const uint wlsq = simd_shuffle(lsq, wl);
                                        const uint wrsq = simd_shuffle(rsq, wl);
                                        const uint wlw = simd_shuffle(lw, wl);
                                        const bool is_tied = in_t && (rat_cmp_safe(lsq, lw, rsq, total_w - lw,
                                                                                   wlsq, wlw, wrsq, total_w - wlw) == 0);
                                        tie_m = uint(simd_vote::vote_t(simd_ballot(is_tied)));
                                        if (popcount(tie_m) <= 1u) tie_m = 0u;
                                        else if (is_tied) {
                                            const uint idx = popcount(tie_m & ((1u << simd_lane) - 1u));
                                            if (idx < 16u) {
                                                tie_lsq[idx] = lsq; tie_rsq[idx] = rsq;
                                                tie_b[idx] = (sb << 16u) | next_sb;
                                                tie_lw[idx] = lw; tie_pure[idx] = pure;
                                            }
                                        }
                                    }
                                }
                                simdgroup_barrier(mem_flags::mem_threadgroup);
                                const float fb_sc = simd_shuffle(sc, wl);
                                uint fb_cut = simd_shuffle(sb, wl), fb_nxt = simd_shuffle(next_sb, wl);
                                uint fb_lw = simd_shuffle(lw, wl), fb_pure = simd_shuffle(pure, wl);
                                uint fb_lsq = simd_shuffle(lsq, wl), fb_rsq = simd_shuffle(rsq, wl);

                                if (simd_lane == 0u && fb_sc > -INFINITY) {
                                    if (tie_m != 0u) {
                                        const uint tc = min(16u, popcount(tie_m));
                                        ulong best_nb = ~0ul;
                                        for (uint ti = 0u; ti < tc; ++ti) {
                                            const uint tlw = tie_lw[ti];
                                            const ulong nb = exact_neg_score_f64_bits(
                                                tie_lsq[ti], tlw, tie_rsq[ti], total_w - tlw);
                                            if (nb < best_nb || (nb == best_nb && tlw < fb_lw)) {
                                                best_nb = nb; fb_lsq = tie_lsq[ti]; fb_rsq = tie_rsq[ti];
                                                fb_cut = tie_b[ti] >> 16u; fb_nxt = tie_b[ti] & 0xffffu;
                                                fb_lw = tlw; fb_pure = tie_pure[ti];
                                            }
                                        }
                                    }
                                    const bool better = (best_f < 0) || exact_better_3tier(
                                        fb_sc, fb_lsq, fb_lw, fb_rsq, total_w - fb_lw,
                                        best_sc, best_lsq, best_lw, best_rsq, best_rw, f32_tol, false);
                                    if (better) {
                                        best_sc = fb_sc; best_lsq = fb_lsq; best_rsq = fb_rsq;
                                        best_f = f; best_cut = fb_cut; best_next = fb_nxt;
                                        best_lw = fb_lw; best_rw = total_w - fb_lw; best_pure = fb_pure;
                                    }
                                }
                                best_pure = simd_broadcast_first(best_pure);
                            }
                        }
                        if (simd_lane == 0u) {
                            ++n_samp; --f_i;
                            ushort t = order[f_i]; order[f_i] = order[j_sel]; order[j_sel] = t;
                        }
                    }

                    if (simd_lane == 0u) tg_seed = seed;
                    best_f = simd_broadcast_first(best_f);
                    best_cut = simd_broadcast_first(best_cut);
                    best_next = simd_broadcast_first(best_next);
                    if (best_f >= 0) {
                        const bool go_l = active && (uint(my_qrow[best_f]) <= best_cut);
                        const uint li = simd_prefix_exclusive_sum(uint(go_l));
                        const uint ri = simd_prefix_exclusive_sum(uint(active && !go_l));
                        const uint ln = simd_sum(uint(go_l));
                        if (active) dst[go_l ? li : (ln + ri)] = my_s;
                        const int sp_r = tg_sp, sp_l = tg_sp + 1;
                        if (simd_lane == 0u) {
                            const uint nid = tg_node_cnt - 1u;
                            my_nodes[nid].feature = best_f;
                            my_nodes[nid].thr_lo = bin_min[ulong(best_f) * 256ul + best_cut];
                            my_nodes[nid].thr_hi = bin_min[ulong(best_f) * 256ul + best_next];
                            stack[sp_r].begin = tg_cur.begin + ln;
                            stack[sp_r].size = m - ln;
                            stack[sp_r].depth = depth + 1u;
                            stack[sp_r].known_constants = f_j;
                            stack[sp_r].parent = int(nid);
                            stack[sp_r].left_child = 0u;
                            stack[sp_r].total_w = total_w - best_lw;
                            stack[sp_l].begin = tg_cur.begin;
                            stack[sp_l].size = ln;
                            stack[sp_l].depth = depth + 1u;
                            stack[sp_l].known_constants = f_j;
                            stack[sp_l].parent = int(nid);
                            stack[sp_l].left_child = 1u;
                            stack[sp_l].total_w = best_lw;
                            tg_sp = sp_l + 1;
                        }
                        for (uint c = 0u; c < k; ++c) {
                            const uint lc = simd_sum((go_l && my_c_raw == c) ? my_w : 0u);
                            if (simd_lane == 0u) {
                                stack[sp_l].cw[c] = lc;
                                stack[sp_r].cw[c] = tg_cur.cw[c] - lc;
                            }
                        }
                    }

                    uint cont = 0u;
                    if (simd_lane == 0u) {
                        while (tg_sp > entry_sp) {
                            if ((cfg.work_budget > 0u && tg_work >= cfg.work_budget) ||
                                tg_node_cnt + 2u >= meta.node_cap || tg_sp >= 62) {
                                tg_stop = 1u;
                                break;
                            }
                            tg_sp -= 1;
                            tg_cur = stack[tg_sp];
                            const uint nid = tg_node_cnt++;
                            if (tg_cur.parent >= 0) {
                                if (tg_cur.left_child) my_nodes[tg_cur.parent].left = int(nid);
                                else my_nodes[tg_cur.parent].right = int(nid);
                            }
                            if (tg_cur.depth > tg_max_depth) tg_max_depth = tg_cur.depth;
                            uint sq = 0u, ak_n = 0u, c0_n = 0u;
                            for (uint c = 0u; c < k; ++c) {
                                const uint cc = tg_cur.cw[c];
                                my_counts[ulong(nid) * k + c] = cc;
                                sq += cc * cc;
                                if (cc > 0u) {
                                    tg_cmap[c] = uchar(ak_n);
                                    tg_active_c[ak_n] = uchar(c);
                                    tg_acw[ak_n] = cc;
                                    if (ak_n == 0u) c0_n = c;
                                    ++ak_n;
                                } else {
                                    tg_cmap[c] = 0u;
                                }
                            }
                            tg_ak = ak_n;
                            tg_c0_ak2 = c0_n;
                            my_nodes[nid] = {
                                -1, -1, -2, int(tg_cur.size), -2.0f, -2.0f,
                                sq, 0u, tg_cur.total_w, nid * k
                            };
                            if (tg_cur.depth >= cfg.max_depth ||
                                tg_cur.size < cfg.min_split ||
                                tg_cur.size < 2u * cfg.min_leaf ||
                                ak_n <= 1u) {
                                continue;
                            }
                            tg_work += sm_w;
                            cont = 1u;
                            break;
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    if (simd_broadcast_first(cont) == 0u) break;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tg_stop) break;
            continue;
        }

        // Path B: m > 32 — hoisted m <= 256 registers + register-kept prefix sums + 32-bit lsq/rsq.
        const uint m = tg_cur.size, depth = tg_cur.depth, total_w = tg_cur.total_w;
        const uint ak = tg_ak, c0_ak2 = tg_c0_ak2, known = tg_cur.known_constants;
        const float f32_tol = 4e-6f * float(total_w);
        device const uint* src = ((depth & 1u) ? bank1 : bank0) + meta.sample_base + tg_cur.begin;
        device uint* dst = ((depth & 1u) ? bank0 : bank1) + meta.sample_base + tg_cur.begin;
        threadgroup atomic_uint* h = reinterpret_cast<threadgroup atomic_uint*>(tg_mem);
        const bool use_qr = (m <= cfg.qr_max);
        const bool single_item = (m <= 256u);
        const uint n_pairs = (ak + 1u) >> 1u;

        const bool h_act = single_item && (tid < m);
        const uint h_s = h_act ? src[tid] : 0u;
        const uint h_row = h_s & 0xffffu;
        const uint h_c_raw = (h_s >> 16u) & 0xffu;
        const uint h_w = h_act ? (h_s >> 24u) : 0u;
        device const uchar* h_qrow = (h_act && use_qr) ? (qbin_row + ulong(h_row) * d) : nullptr;
        const uint h_sl = h_act ? ((ak == 2u) ? uint(h_c_raw != c0_ak2) : uint(tg_cmap[h_c_raw])) : 0u;
        const uint h_pw = h_sl >> 1u;
        const uint h_pa = h_w << ((h_sl & 1u) << 4u);

        while (tg_draw_action != 0u) {
            const uint f = uint(tg_draw_f);
            device const uchar* cq = qbin_col + ulong(f) * n;

            if (tg_best_pure) {
                const uint r0 = src[0] & 0xffffu;
                const uint b0 = use_qr ? uint(qbin_row[ulong(r0) * d + f]) : uint(cq[r0]);
                uint diff = 0u;
                if (single_item) {
                    if (h_act) {
                        const uint b = use_qr ? uint(h_qrow[f]) : uint(cq[h_row]);
                        if (b != b0) diff = 1u;
                    }
                } else {
                    for (uint i = tid; i < m; i += 256u) {
                        const uint r = src[i] & 0xffffu;
                        const uint b = use_qr ? uint(qbin_row[ulong(r) * d + f]) : uint(cq[r]);
                        if (b != b0) { diff = 1u; break; }
                    }
                }
                const uint ad = simd_any(diff != 0u) ? 1u : 0u;
                if (simd_lane == 0u) ne_mask[simd_id] = ad;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    const uint td = ne_mask[0] | ne_mask[1] | ne_mask[2] | ne_mask[3] |
                                    ne_mask[4] | ne_mask[5] | ne_mask[6] | ne_mask[7];
                    if (!td) {
                        ushort t = order[tg_fj]; order[tg_fj] = order[tg_draw_j]; order[tg_draw_j] = t;
                        ++tg_fj;
                    } else {
                        ++tg_nsamp; --tg_fi;
                        ushort t = order[tg_fi]; order[tg_fi] = order[tg_draw_j]; order[tg_draw_j] = t;
                    }
                    tg_draw_action = draw_next_tg(
                        known, cfg.max_features, order, feat_kind,
                        tg_fi, tg_fj, tg_ndrawn, tg_nvis, tg_nsamp, tg_seed, tg_draw_f, tg_draw_j);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                continue;
            }

            uint my_nz = 0u;
            if (single_item) {
                if (h_act) {
                    const uint b = use_qr ? uint(h_qrow[f]) : uint(cq[h_row]);
                    if (b != 0u) {
                        my_nz = 1u;
                        atomic_fetch_add_explicit(h + b * n_pairs + h_pw, h_pa, memory_order_relaxed);
                    }
                }
            } else if (!use_qr && ak == 2u) {
                uint i = tid;
                for (; i + 768u < m; i += 1024u) {
                    const uint s0 = src[i], s1 = src[i + 256u], s2 = src[i + 512u], s3 = src[i + 768u];
                    const uint b0 = uint(cq[s0 & 0xffffu]), b1 = uint(cq[s1 & 0xffffu]);
                    const uint b2 = uint(cq[s2 & 0xffffu]), b3 = uint(cq[s3 & 0xffffu]);
                    if ((b0 | b1 | b2 | b3) != 0u) {
                        my_nz = 1u;
                        if (b0) atomic_fetch_add_explicit(
                            h + b0, (s0 >> 24u) << (uint(((s0 >> 16u) & 0xffu) != c0_ak2) << 4u),
                            memory_order_relaxed);
                        if (b1) atomic_fetch_add_explicit(
                            h + b1, (s1 >> 24u) << (uint(((s1 >> 16u) & 0xffu) != c0_ak2) << 4u),
                            memory_order_relaxed);
                        if (b2) atomic_fetch_add_explicit(
                            h + b2, (s2 >> 24u) << (uint(((s2 >> 16u) & 0xffu) != c0_ak2) << 4u),
                            memory_order_relaxed);
                        if (b3) atomic_fetch_add_explicit(
                            h + b3, (s3 >> 24u) << (uint(((s3 >> 16u) & 0xffu) != c0_ak2) << 4u),
                            memory_order_relaxed);
                    }
                }
                for (; i < m; i += 256u) {
                    const uint s = src[i];
                    const uint b = uint(cq[s & 0xffffu]);
                    if (b != 0u) {
                        my_nz = 1u;
                        atomic_fetch_add_explicit(
                            h + b, (s >> 24u) << (uint(((s >> 16u) & 0xffu) != c0_ak2) << 4u),
                            memory_order_relaxed);
                    }
                }
            } else if (!use_qr && ak == k) {
                uint i = tid;
                for (; i + 768u < m; i += 1024u) {
                    const uint s0 = src[i], s1 = src[i + 256u], s2 = src[i + 512u], s3 = src[i + 768u];
                    const uint b0 = uint(cq[s0 & 0xffffu]), b1 = uint(cq[s1 & 0xffffu]);
                    const uint b2 = uint(cq[s2 & 0xffffu]), b3 = uint(cq[s3 & 0xffffu]);
                    if ((b0 | b1 | b2 | b3) != 0u) {
                        my_nz = 1u;
                        if (b0) {
                            const uint sl = (s0 >> 16u) & 0xffu;
                            atomic_fetch_add_explicit(h + b0 * n_pairs + (sl >> 1u),
                                                      (s0 >> 24u) << ((sl & 1u) << 4u),
                                                      memory_order_relaxed);
                        }
                        if (b1) {
                            const uint sl = (s1 >> 16u) & 0xffu;
                            atomic_fetch_add_explicit(h + b1 * n_pairs + (sl >> 1u),
                                                      (s1 >> 24u) << ((sl & 1u) << 4u),
                                                      memory_order_relaxed);
                        }
                        if (b2) {
                            const uint sl = (s2 >> 16u) & 0xffu;
                            atomic_fetch_add_explicit(h + b2 * n_pairs + (sl >> 1u),
                                                      (s2 >> 24u) << ((sl & 1u) << 4u),
                                                      memory_order_relaxed);
                        }
                        if (b3) {
                            const uint sl = (s3 >> 16u) & 0xffu;
                            atomic_fetch_add_explicit(h + b3 * n_pairs + (sl >> 1u),
                                                      (s3 >> 24u) << ((sl & 1u) << 4u),
                                                      memory_order_relaxed);
                        }
                    }
                }
                for (; i < m; i += 256u) {
                    const uint s = src[i];
                    const uint b = uint(cq[s & 0xffffu]);
                    if (b != 0u) {
                        my_nz = 1u;
                        const uint sl = (s >> 16u) & 0xffu;
                        atomic_fetch_add_explicit(h + b * n_pairs + (sl >> 1u),
                                                  (s >> 24u) << ((sl & 1u) << 4u),
                                                  memory_order_relaxed);
                    }
                }
            } else if (!use_qr) {
                uint i = tid;
                for (; i + 768u < m; i += 1024u) {
                    const uint s0 = src[i], s1 = src[i + 256u], s2 = src[i + 512u], s3 = src[i + 768u];
                    const uint b0 = uint(cq[s0 & 0xffffu]), b1 = uint(cq[s1 & 0xffffu]);
                    const uint b2 = uint(cq[s2 & 0xffffu]), b3 = uint(cq[s3 & 0xffffu]);
                    if ((b0 | b1 | b2 | b3) != 0u) {
                        my_nz = 1u;
                        if (b0) {
                            const uint sl = uint(tg_cmap[(s0 >> 16u) & 0xffu]);
                            atomic_fetch_add_explicit(h + b0 * n_pairs + (sl >> 1u),
                                                      (s0 >> 24u) << ((sl & 1u) << 4u),
                                                      memory_order_relaxed);
                        }
                        if (b1) {
                            const uint sl = uint(tg_cmap[(s1 >> 16u) & 0xffu]);
                            atomic_fetch_add_explicit(h + b1 * n_pairs + (sl >> 1u),
                                                      (s1 >> 24u) << ((sl & 1u) << 4u),
                                                      memory_order_relaxed);
                        }
                        if (b2) {
                            const uint sl = uint(tg_cmap[(s2 >> 16u) & 0xffu]);
                            atomic_fetch_add_explicit(h + b2 * n_pairs + (sl >> 1u),
                                                      (s2 >> 24u) << ((sl & 1u) << 4u),
                                                      memory_order_relaxed);
                        }
                        if (b3) {
                            const uint sl = uint(tg_cmap[(s3 >> 16u) & 0xffu]);
                            atomic_fetch_add_explicit(h + b3 * n_pairs + (sl >> 1u),
                                                      (s3 >> 24u) << ((sl & 1u) << 4u),
                                                      memory_order_relaxed);
                        }
                    }
                }
                for (; i < m; i += 256u) {
                    const uint s = src[i];
                    const uint b = uint(cq[s & 0xffffu]);
                    if (b != 0u) {
                        my_nz = 1u;
                        const uint sl = uint(tg_cmap[(s >> 16u) & 0xffu]);
                        atomic_fetch_add_explicit(h + b * n_pairs + (sl >> 1u),
                                                  (s >> 24u) << ((sl & 1u) << 4u),
                                                  memory_order_relaxed);
                    }
                }
            } else {
                for (uint i = tid; i < m; i += 256u) {
                    const uint s = src[i];
                    const uint b = uint(qbin_row[ulong(s & 0xffffu) * d + f]);
                    if (b != 0u) {
                        my_nz = 1u;
                        const uint sl = uint(tg_cmap[(s >> 16u) & 0xffu]);
                        atomic_fetch_add_explicit(
                            h + b * n_pairs + (sl >> 1u), (s >> 24u) << ((sl & 1u) << 4u),
                            memory_order_relaxed);
                    }
                }
            }
            const uint sg_nz = simd_any(my_nz != 0u) ? 1u : 0u;
            if (simd_lane == 0u) ne_mask[simd_id] = sg_nz;
            if (tid == 0u) tie_cnt = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if ((ne_mask[0] | ne_mask[1] | ne_mask[2] | ne_mask[3] |
                 ne_mask[4] | ne_mask[5] | ne_mask[6] | ne_mask[7]) == 0u) {
                if (tid == 0u) {
                    ushort t = order[tg_fj]; order[tg_fj] = order[tg_draw_j]; order[tg_draw_j] = t;
                    ++tg_fj;
                    tg_draw_action = draw_next_tg(
                        known, cfg.max_features, order, feat_kind,
                        tg_fi, tg_fj, tg_ndrawn, tg_nvis, tg_nsamp, tg_seed, tg_draw_f, tg_draw_j);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                continue;
            }

            uint lw = 0u, lsq = 0u, rsq = 0u;
            bool non_empty = false;
            if (ak == 2u) {
                const uint pk = (tid == 0u) ? 0u : tg_mem[tid];
                if (tid != 0u && pk != 0u) tg_mem[tid] = 0u;
                const uint p0 = simd_prefix_inclusive_sum(pk & 0xffffu);
                const uint p1 = simd_prefix_inclusive_sum(pk >> 16u);
                if (simd_lane == 31u) { sg_totals[simd_id * 2u] = p0; sg_totals[simd_id * 2u + 1u] = p1; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint c0 = 0u, nz0 = 0u, c1 = 0u, nz1 = 0u;
                for (uint g = 0u; g < 8u; ++g) {
                    const uint g0 = sg_totals[g * 2u], g1 = sg_totals[g * 2u + 1u];
                    if (g < simd_id) { c0 += g0; c1 += g1; }
                    nz0 += g0; nz1 += g1;
                }
                const uint t0 = tg_acw[0], t1 = tg_acw[1];
                const uint b00 = t0 - nz0, b01 = t1 - nz1;
                const uint l0 = b00 + c0 + p0, r0 = t0 - l0;
                const uint l1 = b01 + c1 + p1, r1 = t1 - l1;
                lw = l0 + l1;
                lsq = l0 * l0 + l1 * l1;
                rsq = r0 * r0 + r1 * r1;
                non_empty = (tid == 0u) ? ((b00 + b01) > 0u) : (pk != 0u);
            } else if (ak <= 4u) {
                const uint pk0 = (tid == 0u) ? 0u : tg_mem[tid * 2u];
                const uint pk1 = (tid == 0u) ? 0u : tg_mem[tid * 2u + 1u];
                if (tid != 0u) {
                    if (pk0) tg_mem[tid * 2u] = 0u;
                    if (pk1) tg_mem[tid * 2u + 1u] = 0u;
                }
                const uint p0 = simd_prefix_inclusive_sum(pk0 & 0xffffu);
                const uint p1 = simd_prefix_inclusive_sum(pk0 >> 16u);
                const uint p2 = simd_prefix_inclusive_sum(pk1 & 0xffffu);
                const uint p3 = (ak == 4u) ? simd_prefix_inclusive_sum(pk1 >> 16u) : 0u;
                if (simd_lane == 31u) {
                    sg_totals[simd_id * 4u] = p0; sg_totals[simd_id * 4u + 1u] = p1;
                    sg_totals[simd_id * 4u + 2u] = p2; sg_totals[simd_id * 4u + 3u] = p3;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint c0 = 0u, n0 = 0u, c1 = 0u, n1 = 0u, c2 = 0u, n2 = 0u, c3 = 0u, n3 = 0u;
                for (uint g = 0u; g < 8u; ++g) {
                    const uint g0 = sg_totals[g * 4u], g1 = sg_totals[g * 4u + 1u];
                    const uint g2 = sg_totals[g * 4u + 2u], g3 = sg_totals[g * 4u + 3u];
                    if (g < simd_id) { c0 += g0; c1 += g1; c2 += g2; c3 += g3; }
                    n0 += g0; n1 += g1; n2 += g2; n3 += g3;
                }
                const uint b00 = tg_acw[0] - n0, b01 = tg_acw[1] - n1;
                const uint b02 = tg_acw[2] - n2, b03 = (ak == 4u) ? (tg_acw[3] - n3) : 0u;
                const uint l0 = b00 + c0 + p0, r0 = tg_acw[0] - l0;
                const uint l1 = b01 + c1 + p1, r1 = tg_acw[1] - l1;
                const uint l2 = b02 + c2 + p2, r2 = tg_acw[2] - l2;
                lw = l0 + l1 + l2;
                lsq = l0 * l0 + l1 * l1 + l2 * l2;
                rsq = r0 * r0 + r1 * r1 + r2 * r2;
                if (ak == 4u) {
                    const uint l3 = b03 + c3 + p3, r3 = tg_acw[3] - l3;
                    lw += l3; lsq += l3 * l3; rsq += r3 * r3;
                }
                non_empty = (tid == 0u) ? ((b00 + b01 + b02 + b03) > 0u) : ((pk0 | pk1) != 0u);
            } else {
                uint pref[8];
                uint my_bw = 0u;
                for (uint p = 0u; p < n_pairs; ++p) {
                    const uint pk = (tid == 0u) ? 0u : tg_mem[tid * n_pairs + p];
                    if (tid != 0u && pk != 0u) tg_mem[tid * n_pairs + p] = 0u;
                    my_bw |= pk;
                    const uint c0 = p << 1u;
                    const uint s0 = simd_prefix_inclusive_sum(pk & 0xffffu);
                    if (simd_lane == 31u) sg_totals[simd_id * 16u + c0] = s0;
                    uint s1 = 0u;
                    if (c0 + 1u < ak) {
                        s1 = simd_prefix_inclusive_sum(pk >> 16u);
                        if (simd_lane == 31u) sg_totals[simd_id * 16u + c0 + 1u] = s1;
                    }
                    pref[p] = (s1 << 16u) | s0;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint bin0_w = 0u;
                for (uint p = 0u; p < n_pairs; ++p) {
                    const uint spk = (tid == 0u) ? 0u : pref[p];
                    const uint c0 = p << 1u;
                    uint carry0 = 0u, nz0 = 0u;
                    for (uint g = 0u; g < 8u; ++g) {
                        const uint gv = sg_totals[g * 16u + c0];
                        if (g < simd_id) carry0 += gv;
                        nz0 += gv;
                    }
                    const uint tc0 = tg_acw[c0], b00 = tc0 - nz0;
                    bin0_w += b00;
                    const uint l0 = b00 + carry0 + (spk & 0xffffu), r0 = tc0 - l0;
                    lw += l0; lsq += l0 * l0; rsq += r0 * r0;
                    if (c0 + 1u < ak) {
                        uint carry1 = 0u, nz1 = 0u;
                        for (uint g = 0u; g < 8u; ++g) {
                            const uint gv = sg_totals[g * 16u + c0 + 1u];
                            if (g < simd_id) carry1 += gv;
                            nz1 += gv;
                        }
                        const uint tc1 = tg_acw[c0 + 1u], b01 = tc1 - nz1;
                        bin0_w += b01;
                        const uint l1 = b01 + carry1 + (spk >> 16u), r1 = tc1 - l1;
                        lw += l1; lsq += l1 * l1; rsq += r1 * r1;
                    }
                }
                non_empty = (tid == 0u) ? (bin0_w > 0u) : (my_bw != 0u);
            }

            const uint rw = total_w - lw;
            const bool valid = non_empty && (lw > 0u) && (rw > 0u);
            float my_sc = -INFINITY;
            uint my_pure = 0u;
            if (valid) {
                my_sc = float(lsq) / float(lw) + float(rsq) / float(rw);
                my_pure = (lsq == lw * lw && rsq == rw * rw) ? 1u : 0u;
            }
            const uint bm = uint(simd_vote::vote_t(simd_ballot(non_empty)));
            const float smax = simd_max(my_sc);
            const uint tm = uint(simd_vote::vote_t(simd_ballot(valid && (my_sc >= smax - f32_tol))));
            uint wl = (tm != 0u) ? ctz(tm) : 0u;
            if (popcount(tm) > 1u) {
                const bool in_t = valid && (my_sc >= smax - f32_tol);
                uint blsq = in_t ? lsq : 0u, brsq = in_t ? rsq : 0u;
                uint blw = in_t ? lw : 0u, bl = simd_lane;
                bool seen_eq = false;
                for (uint off = 16u; off > 0u; off >>= 1u) {
                    const uint olsq = simd_shuffle_down(blsq, off);
                    const uint orsq = simd_shuffle_down(brsq, off);
                    const uint olw = simd_shuffle_down(blw, off);
                    const uint ol = simd_shuffle_down(bl, off);
                    bool take = false;
                    if (olw > 0u) {
                        if (blw == 0u) take = true;
                        else {
                            const int rc = rat_cmp_safe(olsq, olw, orsq, total_w - olw,
                                                        blsq, blw, brsq, total_w - blw);
                            if (rc == 0) seen_eq = true;
                            take = (rc > 0) || (rc == 0 && olw < blw);
                        }
                    }
                    if (take) { blsq = olsq; brsq = orsq; blw = olw; bl = ol; }
                }
                wl = simd_broadcast_first(bl);
                if (simd_any(seen_eq)) {
                    const uint wlsq = simd_shuffle(lsq, wl);
                    const uint wrsq = simd_shuffle(rsq, wl);
                    const uint wlw = simd_shuffle(lw, wl);
                    const bool is_tied = in_t && (simd_lane != wl) &&
                        (rat_cmp_safe(lsq, lw, rsq, total_w - lw, wlsq, wlw, wrsq, total_w - wlw) == 0);
                    if (is_tied) {
                        const uint idx = atomic_fetch_add_explicit(
                            reinterpret_cast<threadgroup atomic_uint*>(&tie_cnt), 1u, memory_order_relaxed);
                        if (idx < 16u) {
                            tie_lsq[idx] = lsq; tie_rsq[idx] = rsq;
                            tie_b[idx] = tid; tie_lw[idx] = lw; tie_pure[idx] = my_pure;
                        }
                    }
                }
            }
            const float b_sc = simd_shuffle(my_sc, wl);
            const uint b_cut = simd_shuffle(tid, wl);
            const uint b_lw = simd_shuffle(lw, wl), b_pure = simd_shuffle(my_pure, wl);
            const uint b_lsq = simd_shuffle(lsq, wl), b_rsq = simd_shuffle(rsq, wl);
            if (simd_lane == 0u) {
                ne_mask[simd_id] = bm;
                sg_sc[simd_id] = (tm != 0u) ? b_sc : -INFINITY;
                sg_b[simd_id] = b_cut; sg_lw[simd_id] = b_lw; sg_pure[simd_id] = b_pure;
                sg_lsq[simd_id] = b_lsq; sg_rsq[simd_id] = b_rsq;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint pop = 0u;
                for (uint g = 0u; g < 8u; ++g) pop += popcount(ne_mask[g]);
                if (pop <= 1u) {
                    ushort t = order[tg_fj]; order[tg_fj] = order[tg_draw_j]; order[tg_draw_j] = t;
                    ++tg_fj;
                } else {
                    float gs = sg_sc[0];
                    uint gb = sg_b[0], glw = sg_lw[0], gp = sg_pure[0], glsq = sg_lsq[0], grsq = sg_rsq[0];
                    for (uint g = 1u; g < 8u; ++g) {
                        const float os = sg_sc[g];
                        if (os > -INFINITY && (gs == -INFINITY || exact_better_3tier(
                                os, sg_lsq[g], sg_lw[g], sg_rsq[g], total_w - sg_lw[g],
                                gs, glsq, glw, grsq, total_w - glw, f32_tol, true))) {
                            gs = os; gb = sg_b[g]; glw = sg_lw[g]; gp = sg_pure[g];
                            glsq = sg_lsq[g]; grsq = sg_rsq[g];
                        }
                    }
                    const uint tc = min(16u, tie_cnt);
                    for (uint ti = 0u; ti < tc; ++ti) {
                        const uint tlw = tie_lw[ti];
                        const float tsc = float(tie_lsq[ti]) / float(tlw) +
                                          float(tie_rsq[ti]) / float(total_w - tlw);
                        if (exact_better_3tier(tsc, tie_lsq[ti], tlw, tie_rsq[ti], total_w - tlw,
                                               gs, glsq, glw, grsq, total_w - glw, f32_tol, true)) {
                            gs = tsc; gb = tie_b[ti]; glw = tlw; gp = tie_pure[ti];
                            glsq = tie_lsq[ti]; grsq = tie_rsq[ti];
                        }
                    }
                    if (!tg_best_pure && gs > -INFINITY) {
                        const bool better = (tg_best_feat < 0) || exact_better_3tier(
                            gs, glsq, glw, grsq, total_w - glw,
                            tg_best_sc, tg_best_lsq, tg_best_lw, tg_best_rsq, tg_best_rw, f32_tol, false);
                        if (better) {
                            tg_best_sc = gs; tg_best_lsq = glsq; tg_best_rsq = grsq;
                            tg_best_feat = int(f); tg_best_cut = gb;
                            tg_best_next = find_next_bin_mask(ne_mask, gb);
                            tg_best_lw = glw; tg_best_rw = total_w - glw; tg_best_pure = gp;
                        }
                    }
                    ++tg_nsamp; --tg_fi;
                    ushort t = order[tg_fi]; order[tg_fi] = order[tg_draw_j]; order[tg_draw_j] = t;
                }
                tg_draw_action = draw_next_tg(
                    known, cfg.max_features, order, feat_kind,
                    tg_fi, tg_fj, tg_ndrawn, tg_nvis, tg_nsamp, tg_seed, tg_draw_f, tg_draw_j);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint new_known = tg_fj;
        if (tid < k) atomic_store_explicit(tg_lcw + tid, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tg_best_feat < 0) continue;

        const uint bf = uint(tg_best_feat), bcut = tg_best_cut;
        device const uchar* bcq = qbin_col + ulong(bf) * n;
        uint cur_l = 0u, cur_r = m;
        if (single_item) {
            const uint bv = h_act ? (use_qr ? uint(h_qrow[bf]) : uint(bcq[h_row])) : 0u;
            const bool go_l = h_act && (bv <= bcut);
            const bool go_r = h_act && !go_l;
            const uint my_w_p = go_l ? h_w : 0u;
            if (ak == 2u) {
                const uint s0 = simd_sum((h_c_raw == c0_ak2) ? my_w_p : 0u);
                const uint s1 = simd_sum((h_c_raw != c0_ak2) ? my_w_p : 0u);
                if (simd_lane == 0u) {
                    if (s0) atomic_fetch_add_explicit(tg_lcw + c0_ak2, s0, memory_order_relaxed);
                    if (s1) atomic_fetch_add_explicit(tg_lcw + uint(tg_active_c[1]), s1, memory_order_relaxed);
                }
            } else {
                for (uint c = 0u; c < ak; ++c) {
                    const uint cc = uint(tg_active_c[c]);
                    const uint sc_sum = simd_sum((h_c_raw == cc) ? my_w_p : 0u);
                    if (simd_lane == 0u && sc_sum) {
                        atomic_fetch_add_explicit(tg_lcw + cc, sc_sum, memory_order_relaxed);
                    }
                }
            }
            const uint lp = simd_prefix_exclusive_sum(uint(go_l));
            const uint rp = simd_prefix_exclusive_sum(uint(go_r));
            const uint ls = simd_sum(uint(go_l)), rs = simd_sum(uint(go_r));
            if (simd_lane == 0u) { part_sg_l[simd_id] = ls; part_sg_r[simd_id] = rs; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint loff = 0u, roff = m;
            for (uint g = 0u; g < simd_id; ++g) { loff += part_sg_l[g]; roff -= part_sg_r[g]; }
            if (go_l) dst[loff + lp] = h_s;
            else if (go_r) dst[roff - 1u - rp] = h_s;
            for (uint g = 0u; g < 8u; ++g) cur_l += part_sg_l[g];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            uint pb = 0u;
            for (uint base = 0u; base < m; base += 1024u) {
                const uint i0 = base + tid, i1 = i0 + 256u, i2 = i0 + 512u, i3 = i0 + 768u;
                const bool a0 = (i0 < m), a1 = (i1 < m), a2 = (i2 < m), a3 = (i3 < m);
                const uint s0 = a0 ? src[i0] : 0u, s1 = a1 ? src[i1] : 0u;
                const uint s2 = a2 ? src[i2] : 0u, s3 = a3 ? src[i3] : 0u;
                const uint b0 = a0 ? (use_qr ? uint(qbin_row[ulong(s0 & 0xffffu) * d + bf]) : uint(bcq[s0 & 0xffffu])) : 0u;
                const uint b1 = a1 ? (use_qr ? uint(qbin_row[ulong(s1 & 0xffffu) * d + bf]) : uint(bcq[s1 & 0xffffu])) : 0u;
                const uint b2 = a2 ? (use_qr ? uint(qbin_row[ulong(s2 & 0xffffu) * d + bf]) : uint(bcq[s2 & 0xffffu])) : 0u;
                const uint b3 = a3 ? (use_qr ? uint(qbin_row[ulong(s3 & 0xffffu) * d + bf]) : uint(bcq[s3 & 0xffffu])) : 0u;
                const bool gl0 = a0 && (b0 <= bcut), gr0 = a0 && !gl0;
                const bool gl1 = a1 && (b1 <= bcut), gr1 = a1 && !gl1;
                const bool gl2 = a2 && (b2 <= bcut), gr2 = a2 && !gl2;
                const bool gl3 = a3 && (b3 <= bcut), gr3 = a3 && !gl3;
                const uint c0 = (s0 >> 16u) & 0xffu, w0 = gl0 ? (s0 >> 24u) : 0u;
                const uint c1 = (s1 >> 16u) & 0xffu, w1 = gl1 ? (s1 >> 24u) : 0u;
                const uint c2 = (s2 >> 16u) & 0xffu, w2 = gl2 ? (s2 >> 24u) : 0u;
                const uint c3 = (s3 >> 16u) & 0xffu, w3 = gl3 ? (s3 >> 24u) : 0u;
                if (ak == 2u) {
                    const uint v0 = ((c0 == c0_ak2) ? w0 : 0u) + ((c1 == c0_ak2) ? w1 : 0u) +
                                    ((c2 == c0_ak2) ? w2 : 0u) + ((c3 == c0_ak2) ? w3 : 0u);
                    const uint v1 = ((c0 != c0_ak2) ? w0 : 0u) + ((c1 != c0_ak2) ? w1 : 0u) +
                                    ((c2 != c0_ak2) ? w2 : 0u) + ((c3 != c0_ak2) ? w3 : 0u);
                    const uint su0 = simd_sum(v0), su1 = simd_sum(v1);
                    if (simd_lane == 0u) {
                        if (su0) atomic_fetch_add_explicit(tg_lcw + c0_ak2, su0, memory_order_relaxed);
                        if (su1) atomic_fetch_add_explicit(tg_lcw + uint(tg_active_c[1]), su1, memory_order_relaxed);
                    }
                } else {
                    for (uint c = 0u; c < ak; ++c) {
                        const uint cc = uint(tg_active_c[c]);
                        const uint vc = ((c0 == cc) ? w0 : 0u) + ((c1 == cc) ? w1 : 0u) +
                                        ((c2 == cc) ? w2 : 0u) + ((c3 == cc) ? w3 : 0u);
                        const uint sc_sum = simd_sum(vc);
                        if (simd_lane == 0u && sc_sum) {
                            atomic_fetch_add_explicit(tg_lcw + cc, sc_sum, memory_order_relaxed);
                        }
                    }
                }
                const uint nl = uint(gl0) + uint(gl1) + uint(gl2) + uint(gl3);
                const uint nr = uint(gr0) + uint(gr1) + uint(gr2) + uint(gr3);
                const uint lp = simd_prefix_exclusive_sum(nl);
                const uint rp = simd_prefix_exclusive_sum(nr);
                const uint ls = simd_sum(nl), rs = simd_sum(nr);
                const uint po = pb * 8u;
                if (simd_lane == 0u) { part_sg_l[po + simd_id] = ls; part_sg_r[po + simd_id] = rs; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint loff = cur_l + lp, roff = cur_r - rp;
                for (uint g = 0u; g < simd_id; ++g) { loff += part_sg_l[po + g]; roff -= part_sg_r[po + g]; }
                if (gl0) dst[loff++] = s0; else if (gr0) dst[--roff] = s0;
                if (gl1) dst[loff++] = s1; else if (gr1) dst[--roff] = s1;
                if (gl2) dst[loff++] = s2; else if (gr2) dst[--roff] = s2;
                if (gl3) dst[loff++] = s3; else if (gr3) dst[--roff] = s3;
                uint bl = 0u, br = 0u;
                for (uint g = 0u; g < 8u; ++g) { bl += part_sg_l[po + g]; br += part_sg_r[po + g]; }
                cur_l += bl;
                cur_r -= br;
                pb ^= 1u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            const uint nid = tg_node_cnt - 1u;
            my_nodes[nid].feature = int(bf);
            my_nodes[nid].thr_lo = bin_min[ulong(bf) * 256ul + bcut];
            my_nodes[nid].thr_hi = bin_min[ulong(bf) * 256ul + tg_best_next];
            const int sp_r = tg_sp, sp_l = tg_sp + 1;
            stack[sp_r].begin = tg_cur.begin + cur_l;
            stack[sp_r].size = m - cur_l;
            stack[sp_r].depth = depth + 1u;
            stack[sp_r].known_constants = new_known;
            stack[sp_r].parent = int(nid);
            stack[sp_r].left_child = 0u;
            stack[sp_r].total_w = total_w - tg_best_lw;
            stack[sp_l].begin = tg_cur.begin;
            stack[sp_l].size = cur_l;
            stack[sp_l].depth = depth + 1u;
            stack[sp_l].known_constants = new_known;
            stack[sp_l].parent = int(nid);
            stack[sp_l].left_child = 1u;
            stack[sp_l].total_w = tg_best_lw;
            for (uint c = 0u; c < k; ++c) {
                const uint lc = atomic_load_explicit(tg_lcw + c, memory_order_relaxed);
                stack[sp_l].cw[c] = lc;
                stack[sp_r].cw[c] = tg_cur.cw[c] - lc;
            }
            tg_sp = sp_l + 1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tg_sp > 0) {
        device ushort* my_ord = order_out + ulong(tree_idx) * d;
        for (uint i = tid; i < d; i += 256u) my_ord[i] = order[i];
    }
    if (tid == 0u) {
        meta.out_nodes = tg_node_cnt;
        meta.out_depth = tg_max_depth;
        meta.out_sp = uint(tg_sp);
        meta.out_seed = tg_seed;
        meta.out_done = (tg_sp == 0) ? 1u : 0u;
        meta.out_work = tg_work;
    }
}
)FOREST_TRAIN";

}  // namespace mlx_forest
