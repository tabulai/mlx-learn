// Single-pass fused partition and centered exact-integer Gini screening.
// Each column tracks its top-two distinct cuts in float32 using the exact
// centered proxy sum_c (n * L_c - p * T_c)^2 / (p * (n - p)). Unambiguous
// winners return exact left class counts and boundary values for O(1) float64
// certification on the host; ambiguous columns fall back to exact host scans.
static const char* tree_fit_msl = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct Entry {
    float value;
    uint row;
};

struct Family {
    uint base;
    uint left;
    uint right;
    uint flags;  // bit 0: activeL, bit 1: activeR, bit 2: writeL, bit 3: writeR
    uint totalL[16];
    uint totalR[16];
};

struct ColTask {
    uint family;
    uint slot;
};

struct FrontierConfig {
    uint stride;
    uint classes;
    uint minleaf;
    uint shift;     // < 32 when class label is packed into high bits of Entry.row
    uint row_mask;
    uint num_cols;
    uint out_offset;
    uint any_gap;   // split any distinct values (scikit-learn 1.7)
};

struct BestCut {
    uint cut;
    uint flags;  // bit 0: ambiguous
    float v_lo;
    float v_hi;
};

inline uint order_key(float v) {
    uint b = as_type<uint>(v);
    if ((b << 1u) == 0u) b = 0u;
    return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
}

// Keys compare subnormal values that shader arithmetic would flush to zero.
inline bool valid_gap(float lo, float hi, uint any_gap) {
    return order_key(hi) > (any_gap ? order_key(lo) : order_key(lo + 1.e-7f));
}

inline float ambiguity_margin(float best1, uint k, uint n) {
    float fn = float(n);
    return float(8u * (k + 4u)) * 1.1920929e-7f * best1 + 1.0e-13f * fn * fn;
}

inline float centered_diff(uint n, uint lc, uint cut, uint tc) {
    if (n <= 65535u) {
        return float(as_type<int>(n * lc - cut * tc));
    }
    return float(long(n) * long(lc) - long(cut) * long(tc));
}

// ---------------------------------------------------------------------------
// Tier A: frontier_simd<K> — 1 SIMD group (32 threads) per (family, feature)
// Buffered 64-entry staging flushes full 32-lane scoring batches in one pass
// over src with zero device re-reads of dst. Single flush call-site per side
// keeps the embedded universal binary archive compact.
// ---------------------------------------------------------------------------

struct SimdSideState {
    uint prefix;
    uint buf_n;
    float first_v;
    float prev_v;
    float best1;
    float best2;
    uint best_cut;
    float best_lo;
    float best_hi;
    uint any_gap;
};

template <uint K>
struct SimdShared {
    float valL[4][64];
    float valR[4][64];
    uchar labL[4][64];
    uchar labR[4][64];
    uint savedL[4][(K > 2u) ? (K - 1u) : 1u];
    uint savedR[4][(K > 2u) ? (K - 1u) : 1u];
};

template <uint K, bool Full>
inline void simd_flush_one(thread SimdSideState& st,
                           thread uint* carry,
                           threadgroup float* vals,
                           threadgroup uchar* labs,
                           threadgroup uint* saved,
                           device const uint* total,
                           thread const uint* tot_reg,
                           uint n, uint k, uint minleaf,
                           uint cnt, uint lane, uint below) {
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (st.prefix == 0u) st.first_v = vals[0];
    const uint eff_cnt = Full ? 32u : cnt;
    const bool ok = Full ? true : (lane < eff_cnt);
    const float v_cur = ok ? vals[lane] : 0.f;
    const float v_prev = (lane == 0u) ? st.prev_v : vals[lane - 1u];
    const uint l_cur = ok ? uint(labs[lane]) : k;
    const uint cut = st.prefix + lane;
    float s = -INFINITY;

    if (K == 2u) {
        const uint votes0 = uint(ulong(simd_ballot(l_cur == 0u)));
        const uint l0 = carry[0] + popcount(votes0 & below);
        carry[0] += popcount(votes0);
        if (ok && cut >= minleaf && n - cut >= minleaf && valid_gap(v_prev, v_cur, st.any_gap)) {
            const float fd = float(as_type<int>(n * l0 - cut * tot_reg[0]));
            s = (fd * fd) / (float(cut) * float(n - cut));
        }
        const float fmax = simd_max(s);
        if (fmax > st.best1) {
            const uint win = ctz(uint(ulong(simd_ballot(s == fmax))));
            const float fmax2 = simd_max(lane == win ? -INFINITY : s);
            st.best2 = max(st.best1, fmax2);
            st.best1 = fmax;
            st.best_cut = simd_broadcast(cut, win);
            st.best_lo = simd_broadcast(v_prev, win);
            st.best_hi = simd_broadcast(v_cur, win);
            if (!lane) {
                const uint wbelow = (1u << win) - 1u;
                saved[0] = carry[0] - popcount(votes0 & ~wbelow);
            }
        } else if (fmax > st.best2) {
            st.best2 = fmax;
        }
    } else {
        uint remain = cut;
        float sum_d2 = 0.f;
        for (uint c = 0u; c < K; ++c) {
            if (c >= k) break;
            uint lc = remain;
            if (c + 1u < k) {
                const uint votes = uint(ulong(simd_ballot(l_cur == c)));
                lc = carry[c] + popcount(votes & below);
                carry[c] += popcount(votes);
            }
            remain -= lc;
            const uint tc = (K <= 4u) ? tot_reg[c] : total[c];
            const float fd = float(as_type<int>(n * lc - cut * tc));
            sum_d2 = fma(fd, fd, sum_d2);
        }
        if (ok && cut >= minleaf && n - cut >= minleaf && valid_gap(v_prev, v_cur, st.any_gap)) {
            s = sum_d2 / (float(cut) * float(n - cut));
        }
        const float fmax = simd_max(s);
        if (fmax > st.best1) {
            const uint win = ctz(uint(ulong(simd_ballot(s == fmax))));
            const float fmax2 = simd_max(lane == win ? -INFINITY : s);
            st.best2 = max(st.best1, fmax2);
            st.best1 = fmax;
            st.best_cut = simd_broadcast(cut, win);
            st.best_lo = simd_broadcast(v_prev, win);
            st.best_hi = simd_broadcast(v_cur, win);
            const uint wnot = ~((1u << win) - 1u);
            for (uint c = 0u; c + 1u < K; ++c) {
                if (c + 1u >= k) break;
                const uint votes = uint(ulong(simd_ballot(l_cur == c)));
                if (!lane) saved[c] = carry[c] - popcount(votes & wnot);
            }
        } else if (fmax > st.best2) {
            st.best2 = fmax;
        }
    }

    st.prev_v = vals[eff_cnt - 1u];
    st.prefix += eff_cnt;
    if (Full) {
        const uint rem = st.buf_n - 32u;
        st.buf_n = rem;
        if (rem > 0u) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < rem) {
                vals[lane] = vals[32u + lane];
                labs[lane] = labs[32u + lane];
            }
        }
    } else {
        st.buf_n = 0u;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

inline float simd_emit(thread const SimdSideState& st,
                       threadgroup const uint* saved,
                       device BestCut* best_out,
                       device uint* counts_out,
                       uint side_slot, uint k, uint n) {
    if (!valid_gap(st.first_v, st.prev_v, st.any_gap)) {
        return as_type<float>(0x7fc00000u);
    }
    if (isfinite(st.best1)) {
        const bool amb = st.best2 >= (st.best1 - ambiguity_margin(st.best1, k, n));
        best_out[side_slot] = {st.best_cut, amb ? 1u : 0u, st.best_lo, st.best_hi};
        if (!amb) {
            const uint km1 = k - 1u;
            device uint* dst_c = counts_out + ulong(side_slot) * km1;
            for (uint c = 0u; c < km1; ++c) dst_c[c] = saved[c];
        }
    }
    return st.best1;
}

template <uint K>
inline void frontier_simd_impl(device const Entry* src,
                               device Entry* dst,
                               device const uchar* side,
                               device const int* labels,
                               device const Family* families,
                               device const ColTask* tasks,
                               device float2* scores_out,
                               device BestCut* best_out,
                               device uint* counts_out,
                               constant FrontierConfig& cfg,
                               threadgroup SimdShared<K>& sh,
                               uint tg_id, uint simd, uint lane) {
    constexpr uint CM = (K > 2u) ? (K - 1u) : 1u;
    const uint col_idx = tg_id * 4u + simd;
    if (col_idx >= cfg.num_cols) return;

    const ColTask task = tasks[col_idx];
    device const Family& fam = families[task.family];
    const uint left_n = fam.left;
    const uint right_n = fam.right;
    const uint size = left_n + right_n;
    const bool activeL = (fam.flags & 1u) != 0u;
    const bool activeR = (fam.flags & 2u) != 0u;
    const bool writeL = (fam.flags & 4u) != 0u;
    const bool writeR = (fam.flags & 8u) != 0u;
    const uint k = cfg.classes;
    const uint minleaf = cfg.minleaf;
    const bool packed = cfg.shift < 32u;
    const uint below = (1u << lane) - 1u;
    constexpr uint TR = (K <= 4u) ? K : 1u;
    uint totL[TR] = {};
    uint totR[TR] = {};
    if (K == 2u) {
        totL[0] = fam.totalL[0];
        totR[0] = fam.totalR[0];
    } else if (K <= 4u) {
        for (uint c = 0u; c < K; ++c) {
            if (c < k) {
                totL[c] = fam.totalL[c];
                totR[c] = fam.totalR[c];
            }
        }
    }

    device const Entry* in = src + ulong(fam.base) + ulong(task.slot) * size;
    device Entry* dstL = dst + ulong(fam.base) + ulong(task.slot) * left_n;
    device Entry* dstR = dst + ulong(fam.base) + ulong(cfg.stride) * left_n + ulong(task.slot) * right_n;

    uint carryL[CM] = {};
    uint carryR[CM] = {};
    SimdSideState stL = {0u, 0u, 0.f, 0.f, -INFINITY, -INFINITY, 0u, 0.f, 0.f, cfg.any_gap};
    SimdSideState stR = {0u, 0u, 0.f, 0.f, -INFINITY, -INFINITY, 0u, 0.f, 0.f, cfg.any_gap};
    uint woffL = 0u, woffR = 0u;

    threadgroup float* vL = sh.valL[simd];
    threadgroup float* vR = sh.valR[simd];
    threadgroup uchar* lL = sh.labL[simd];
    threadgroup uchar* lR = sh.labR[simd];

    for (uint at = 0u; at < size; at += 32u) {
        const uint i = at + lane;
        const bool in_b = i < size;
        Entry e = {0.f, 0u};
        uint lab = 0u;
        bool go_l = false;
        if (in_b) {
            e = in[i];
            const uint row = e.row & cfg.row_mask;
            lab = packed ? (e.row >> cfg.shift) : uint(labels[row]);
            go_l = side[row] != 0u;
        }
        const bool go_r = in_b && !go_l;
        const uint maskL = uint(ulong(simd_ballot(go_l)));
        const uint maskR = uint(ulong(simd_ballot(go_r)));
        const uint posL = popcount(maskL & below);
        const uint posR = popcount(maskR & below);
        const uint nl = popcount(maskL);
        const uint nr = popcount(maskR);

        if (go_l) {
            if (writeL) dstL[woffL + posL] = e;
            if (activeL) {
                vL[stL.buf_n + posL] = e.value;
                lL[stL.buf_n + posL] = uchar(lab);
            }
        }
        if (go_r) {
            if (writeR) dstR[woffR + posR] = e;
            if (activeR) {
                vR[stR.buf_n + posR] = e.value;
                lR[stR.buf_n + posR] = uchar(lab);
            }
        }
        woffL += nl;
        woffR += nr;
        if (activeL) {
            stL.buf_n += nl;
            if (stL.buf_n >= 32u) {
                simd_flush_one<K, true>(stL, carryL, vL, lL, sh.savedL[simd], fam.totalL, totL,
                                        left_n, k, minleaf, 32u, lane, below);
            }
        }
        if (activeR) {
            stR.buf_n += nr;
            if (stR.buf_n >= 32u) {
                simd_flush_one<K, true>(stR, carryR, vR, lR, sh.savedR[simd], fam.totalR, totR,
                                        right_n, k, minleaf, 32u, lane, below);
            }
        }
    }
    if (activeL && stL.buf_n > 0u) {
        simd_flush_one<K, false>(stL, carryL, vL, lL, sh.savedL[simd], fam.totalL, totL,
                                 left_n, k, minleaf, stL.buf_n, lane, below);
    }
    if (activeR && stR.buf_n > 0u) {
        simd_flush_one<K, false>(stR, carryR, vR, lR, sh.savedR[simd], fam.totalR, totR,
                                 right_n, k, minleaf, stR.buf_n, lane, below);
    }

    if (!lane) {
        const uint out_col = cfg.out_offset + col_idx;
        float2 res = float2(-INFINITY);
        if (activeL) res.x = simd_emit(stL, sh.savedL[simd], best_out, counts_out, out_col * 2u, k, left_n);
        if (activeR) res.y = simd_emit(stR, sh.savedR[simd], best_out, counts_out, out_col * 2u + 1u, k, right_n);
        scores_out[out_col] = res;
    }
}

// ---------------------------------------------------------------------------
// Tier B: frontier_tg<K> — 1 threadgroup (128 threads = 4 SIMD groups) per
// (family, feature) column for medium-large parents (> simd_max_size).
// ---------------------------------------------------------------------------

struct TgSideState {
    uint prefix;
    uint buf_n;
    float first_v;
    float prev_v;
    float best1;
    float best2;
    uint any_gap;
};

struct TgWinner {
    uint cut;
    float vlo;
    float vhi;
};

template <uint K>
struct TgShared {
    float valL[256];
    float valR[256];
    uchar labL[256];
    uchar labR[256];
    uint sg_nl[4];
    uint sg_nr[4];
    uint sg_counts[4][(K > 2u) ? (K - 1u) : 1u];
    float sg_b1[4];
    float sg_b2[4];
    uint sg_wl[4];
    TgWinner winL, winR;
    uint savedL[(K > 2u) ? (K - 1u) : 1u];
    uint savedR[(K > 2u) ? (K - 1u) : 1u];
};

template <uint K, bool Full>
inline void tg_flush_one(thread TgSideState& st,
                         thread uint* carry,
                         threadgroup float* vals,
                         threadgroup uchar* labs,
                         threadgroup uint (*sg_counts)[(K > 2u) ? (K - 1u) : 1u],
                         threadgroup float* sg_b1,
                         threadgroup float* sg_b2,
                         threadgroup uint* sg_wl,
                         threadgroup TgWinner& winner,
                         threadgroup uint* saved,
                         device const uint* total,
                         thread const uint* tot_reg,
                         uint n, uint k, uint minleaf,
                         uint cnt, uint tid, uint simd, uint lane, uint below) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (st.prefix == 0u) st.first_v = vals[0];
    const uint eff_cnt = Full ? 128u : cnt;
    const bool ok = Full ? true : (tid < eff_cnt);
    const float v_cur = ok ? vals[tid] : 0.f;
    const float v_prev = (tid == 0u) ? st.prev_v : vals[tid - 1u];
    const uint l_cur = ok ? uint(labs[tid]) : k;
    const uint cut = st.prefix + tid;
    float s = -INFINITY;

    if (K == 2u) {
        const uint votes0 = uint(ulong(simd_ballot(l_cur == 0u)));
        if (!lane) sg_counts[simd][0] = popcount(votes0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint c0 = sg_counts[0][0], c1 = sg_counts[1][0], c2 = sg_counts[2][0], c3 = sg_counts[3][0];
        const uint sg_pre = (simd > 0u ? c0 : 0u) + (simd > 1u ? c1 : 0u) + (simd > 2u ? c2 : 0u);
        const uint l0 = carry[0] + sg_pre + popcount(votes0 & below);
        carry[0] += c0 + c1 + c2 + c3;
        if (ok && cut >= minleaf && n - cut >= minleaf && valid_gap(v_prev, v_cur, st.any_gap)) {
            const float fd = centered_diff(n, l0, cut, tot_reg[0]);
            s = (fd * fd) / (float(cut) * float(n - cut));
        }
        const float sm1 = simd_max(s);
        const uint wl = isfinite(sm1) ? ctz(uint(ulong(simd_ballot(s == sm1)))) : 0u;
        const float sm2 = simd_max(lane == wl ? -INFINITY : s);
        if (!lane) {
            sg_b1[simd] = sm1;
            sg_b2[simd] = sm2;
            sg_wl[simd] = wl;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float b0 = sg_b1[0], b1 = sg_b1[1], b2 = sg_b1[2], b3 = sg_b1[3];
        const float fmax = max(max(b0, b1), max(b2, b3));
        if (fmax > st.best1) {
            const uint win_s = (b0 == fmax) ? 0u : ((b1 == fmax) ? 1u : ((b2 == fmax) ? 2u : 3u));
            const float r0 = (win_s == 0u) ? sg_b2[0] : b0;
            const float r1 = (win_s == 1u) ? sg_b2[1] : b1;
            const float r2 = (win_s == 2u) ? sg_b2[2] : b2;
            const float r3 = (win_s == 3u) ? sg_b2[3] : b3;
            st.best2 = max(st.best1, max(max(r0, r1), max(r2, r3)));
            st.best1 = fmax;
            if (simd == win_s && lane == sg_wl[win_s]) {
                winner = {cut, v_prev, v_cur};
                saved[0] = l0;
            }
        } else if (fmax > st.best2) {
            st.best2 = fmax;
        }
    } else {
        uint v_cache[K <= 4u ? 3 : 1];
        for (uint c = 0u; c + 1u < K; ++c) {
            if (c + 1u >= k) break;
            const uint votes = uint(ulong(simd_ballot(l_cur == c)));
            if (K <= 4u) v_cache[c] = votes;
            if (!lane) sg_counts[simd][c] = popcount(votes);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint remain = cut;
        float sum_d2 = 0.f;
        for (uint c = 0u; c < K; ++c) {
            if (c >= k) break;
            uint lc = remain;
            if (c + 1u < k) {
                const uint votes = (K <= 4u) ? v_cache[c] : uint(ulong(simd_ballot(l_cur == c)));
                const uint c0 = sg_counts[0][c], c1 = sg_counts[1][c], c2 = sg_counts[2][c], c3 = sg_counts[3][c];
                const uint sg_pre = (simd > 0u ? c0 : 0u) + (simd > 1u ? c1 : 0u) + (simd > 2u ? c2 : 0u);
                lc = carry[c] + sg_pre + popcount(votes & below);
                carry[c] += c0 + c1 + c2 + c3;
            }
            remain -= lc;
            const uint tc = (K <= 4u) ? tot_reg[c] : total[c];
            const float fd = centered_diff(n, lc, cut, tc);
            sum_d2 = fma(fd, fd, sum_d2);
        }
        if (ok && cut >= minleaf && n - cut >= minleaf && valid_gap(v_prev, v_cur, st.any_gap)) {
            s = sum_d2 / (float(cut) * float(n - cut));
        }
        const float sm1 = simd_max(s);
        const uint wl = isfinite(sm1) ? ctz(uint(ulong(simd_ballot(s == sm1)))) : 0u;
        const float sm2 = simd_max(lane == wl ? -INFINITY : s);
        if (!lane) {
            sg_b1[simd] = sm1;
            sg_b2[simd] = sm2;
            sg_wl[simd] = wl;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float b0 = sg_b1[0], b1 = sg_b1[1], b2 = sg_b1[2], b3 = sg_b1[3];
        const float fmax = max(max(b0, b1), max(b2, b3));
        if (fmax > st.best1) {
            const uint win_s = (b0 == fmax) ? 0u : ((b1 == fmax) ? 1u : ((b2 == fmax) ? 2u : 3u));
            const float r0 = (win_s == 0u) ? sg_b2[0] : b0;
            const float r1 = (win_s == 1u) ? sg_b2[1] : b1;
            const float r2 = (win_s == 2u) ? sg_b2[2] : b2;
            const float r3 = (win_s == 3u) ? sg_b2[3] : b3;
            st.best2 = max(st.best1, max(max(r0, r1), max(r2, r3)));
            st.best1 = fmax;
            if (simd == win_s) {
                const uint wlane = sg_wl[win_s];
                const uint wbelow = (1u << wlane) - 1u;
                if (lane == wlane) winner = {cut, v_prev, v_cur};
                for (uint c = 0u; c + 1u < K; ++c) {
                    if (c + 1u >= k) break;
                    const uint votes = (K <= 4u) ? v_cache[c] : uint(ulong(simd_ballot(l_cur == c)));
                    if (!lane) {
                        const uint c0 = sg_counts[0][c], c1 = sg_counts[1][c], c2 = sg_counts[2][c], c3 = sg_counts[3][c];
                        const uint sg_pre = (simd > 0u ? c0 : 0u) + (simd > 1u ? c1 : 0u) + (simd > 2u ? c2 : 0u);
                        const uint stripe_tot = c0 + c1 + c2 + c3;
                        saved[c] = (carry[c] - stripe_tot) + sg_pre + popcount(votes & wbelow);
                    }
                }
            }
        } else if (fmax > st.best2) {
            st.best2 = fmax;
        }
    }

    st.prev_v = vals[eff_cnt - 1u];
    st.prefix += eff_cnt;
    if (Full) {
        const uint rem = st.buf_n - 128u;
        st.buf_n = rem;
        if (rem > 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < rem) {
                vals[tid] = vals[128u + tid];
                labs[tid] = labs[128u + tid];
            }
        }
    } else {
        st.buf_n = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline float tg_emit(thread const TgSideState& st,
                     threadgroup const TgWinner& winner,
                     threadgroup const uint* saved,
                     device BestCut* best_out,
                     device uint* counts_out,
                     uint side_slot, uint k, uint n) {
    if (!valid_gap(st.first_v, st.prev_v, st.any_gap)) {
        return as_type<float>(0x7fc00000u);
    }
    if (isfinite(st.best1)) {
        const bool amb = st.best2 >= (st.best1 - ambiguity_margin(st.best1, k, n));
        best_out[side_slot] = {winner.cut, amb ? 1u : 0u, winner.vlo, winner.vhi};
        if (!amb) {
            const uint km1 = k - 1u;
            device uint* dst_c = counts_out + ulong(side_slot) * km1;
            for (uint c = 0u; c < km1; ++c) dst_c[c] = saved[c];
        }
    }
    return st.best1;
}

template <uint K>
inline void frontier_tg_impl(device const Entry* src,
                             device Entry* dst,
                             device const uchar* side,
                             device const int* labels,
                             device const Family* families,
                             device const ColTask* tasks,
                             device float2* scores_out,
                             device BestCut* best_out,
                             device uint* counts_out,
                             constant FrontierConfig& cfg,
                             threadgroup TgShared<K>& sh,
                             uint tg_id, uint tid, uint simd, uint lane) {
    constexpr uint CM = (K > 2u) ? (K - 1u) : 1u;
    if (tg_id >= cfg.num_cols) return;

    const ColTask task = tasks[tg_id];
    device const Family& fam = families[task.family];
    const uint left_n = fam.left;
    const uint right_n = fam.right;
    const uint size = left_n + right_n;
    const bool activeL = (fam.flags & 1u) != 0u;
    const bool activeR = (fam.flags & 2u) != 0u;
    const bool writeL = (fam.flags & 4u) != 0u;
    const bool writeR = (fam.flags & 8u) != 0u;
    const uint k = cfg.classes;
    const uint minleaf = cfg.minleaf;
    const bool packed = cfg.shift < 32u;
    const uint below = (1u << lane) - 1u;
    constexpr uint TR = (K <= 4u) ? K : 1u;
    uint totL[TR] = {};
    uint totR[TR] = {};
    if (K == 2u) {
        totL[0] = fam.totalL[0];
        totR[0] = fam.totalR[0];
    } else if (K <= 4u) {
        for (uint c = 0u; c < K; ++c) {
            if (c < k) {
                totL[c] = fam.totalL[c];
                totR[c] = fam.totalR[c];
            }
        }
    }

    device const Entry* in = src + ulong(fam.base) + ulong(task.slot) * size;
    device Entry* dstL = dst + ulong(fam.base) + ulong(task.slot) * left_n;
    device Entry* dstR = dst + ulong(fam.base) + ulong(cfg.stride) * left_n + ulong(task.slot) * right_n;

    uint carryL[CM] = {};
    uint carryR[CM] = {};
    TgSideState stL = {0u, 0u, 0.f, 0.f, -INFINITY, -INFINITY, cfg.any_gap};
    TgSideState stR = {0u, 0u, 0.f, 0.f, -INFINITY, -INFINITY, cfg.any_gap};
    uint woffL = 0u, woffR = 0u;

    for (uint at = 0u; at < size; at += 128u) {
        const uint i = at + tid;
        const bool in_b = i < size;
        Entry e = {0.f, 0u};
        uint lab = 0u;
        bool go_l = false;
        if (in_b) {
            e = in[i];
            const uint row = e.row & cfg.row_mask;
            lab = packed ? (e.row >> cfg.shift) : uint(labels[row]);
            go_l = side[row] != 0u;
        }
        const bool go_r = in_b && !go_l;
        const uint maskL = uint(ulong(simd_ballot(go_l)));
        const uint maskR = uint(ulong(simd_ballot(go_r)));
        if (!lane) {
            sh.sg_nl[simd] = popcount(maskL);
            sh.sg_nr[simd] = popcount(maskR);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint l0 = sh.sg_nl[0], l1 = sh.sg_nl[1], l2 = sh.sg_nl[2], l3 = sh.sg_nl[3];
        const uint r0 = sh.sg_nr[0], r1 = sh.sg_nr[1], r2 = sh.sg_nr[2], r3 = sh.sg_nr[3];
        const uint baseL = (simd > 0u ? l0 : 0u) + (simd > 1u ? l1 : 0u) + (simd > 2u ? l2 : 0u);
        const uint baseR = (simd > 0u ? r0 : 0u) + (simd > 1u ? r1 : 0u) + (simd > 2u ? r2 : 0u);
        const uint tot_nl = l0 + l1 + l2 + l3;
        const uint tot_nr = r0 + r1 + r2 + r3;
        const uint posL = baseL + popcount(maskL & below);
        const uint posR = baseR + popcount(maskR & below);

        if (go_l) {
            if (writeL) dstL[woffL + posL] = e;
            if (activeL) {
                sh.valL[stL.buf_n + posL] = e.value;
                sh.labL[stL.buf_n + posL] = uchar(lab);
            }
        }
        if (go_r) {
            if (writeR) dstR[woffR + posR] = e;
            if (activeR) {
                sh.valR[stR.buf_n + posR] = e.value;
                sh.labR[stR.buf_n + posR] = uchar(lab);
            }
        }
        woffL += tot_nl;
        woffR += tot_nr;
        bool flushed = false;
        if (activeL) {
            stL.buf_n += tot_nl;
            if (stL.buf_n >= 128u) {
                tg_flush_one<K, true>(stL, carryL, sh.valL, sh.labL, sh.sg_counts, sh.sg_b1, sh.sg_b2, sh.sg_wl,
                                      sh.winL, sh.savedL, fam.totalL, totL, left_n, k, minleaf,
                                      128u, tid, simd, lane, below);
                flushed = true;
            }
        }
        if (activeR) {
            stR.buf_n += tot_nr;
            if (stR.buf_n >= 128u) {
                tg_flush_one<K, true>(stR, carryR, sh.valR, sh.labR, sh.sg_counts, sh.sg_b1, sh.sg_b2, sh.sg_wl,
                                      sh.winR, sh.savedR, fam.totalR, totR, right_n, k, minleaf,
                                      128u, tid, simd, lane, below);
                flushed = true;
            }
        }
        if (!flushed) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (activeL && stL.buf_n > 0u) {
        tg_flush_one<K, false>(stL, carryL, sh.valL, sh.labL, sh.sg_counts, sh.sg_b1, sh.sg_b2, sh.sg_wl,
                               sh.winL, sh.savedL, fam.totalL, totL, left_n, k, minleaf,
                               stL.buf_n, tid, simd, lane, below);
    }
    if (activeR && stR.buf_n > 0u) {
        tg_flush_one<K, false>(stR, carryR, sh.valR, sh.labR, sh.sg_counts, sh.sg_b1, sh.sg_b2, sh.sg_wl,
                               sh.winR, sh.savedR, fam.totalR, totR, right_n, k, minleaf,
                               stR.buf_n, tid, simd, lane, below);
    }

    if (!tid) {
        const uint out_col = cfg.out_offset + tg_id;
        float2 res = float2(-INFINITY);
        if (activeL) res.x = tg_emit(stL, sh.winL, sh.savedL, best_out, counts_out, out_col * 2u, k, left_n);
        if (activeR) res.y = tg_emit(stR, sh.winR, sh.savedR, best_out, counts_out, out_col * 2u + 1u, k, right_n);
        scores_out[out_col] = res;
    }
}

#define FRONTIER_SIMD(NAME, K) \
kernel void NAME(device const Entry* src [[buffer(0)]], \
                 device Entry* dst [[buffer(1)]], \
                 device const uchar* side [[buffer(2)]], \
                 device const int* labels [[buffer(3)]], \
                 device const Family* families [[buffer(4)]], \
                 device const ColTask* tasks [[buffer(5)]], \
                 device float2* scores [[buffer(6)]], \
                 device BestCut* best [[buffer(7)]], \
                 device uint* counts [[buffer(8)]], \
                 constant FrontierConfig& cfg [[buffer(9)]], \
                 uint tg_id [[threadgroup_position_in_grid]], \
                 uint simd [[simdgroup_index_in_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup SimdShared<K> sh; \
    frontier_simd_impl<K>(src, dst, side, labels, families, tasks, scores, best, counts, cfg, sh, tg_id, simd, lane); \
}

#define FRONTIER_TG(NAME, K) \
kernel void NAME(device const Entry* src [[buffer(0)]], \
                 device Entry* dst [[buffer(1)]], \
                 device const uchar* side [[buffer(2)]], \
                 device const int* labels [[buffer(3)]], \
                 device const Family* families [[buffer(4)]], \
                 device const ColTask* tasks [[buffer(5)]], \
                 device float2* scores [[buffer(6)]], \
                 device BestCut* best [[buffer(7)]], \
                 device uint* counts [[buffer(8)]], \
                 constant FrontierConfig& cfg [[buffer(9)]], \
                 uint tg_id [[threadgroup_position_in_grid]], \
                 uint tid [[thread_index_in_threadgroup]], \
                 uint simd [[simdgroup_index_in_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup TgShared<K> sh; \
    frontier_tg_impl<K>(src, dst, side, labels, families, tasks, scores, best, counts, cfg, sh, tg_id, tid, simd, lane); \
}

FRONTIER_SIMD(frontier_simd_binary, 2u)
FRONTIER_SIMD(frontier_simd_four, 4u)
FRONTIER_SIMD(frontier_simd_other, 16u)
FRONTIER_TG(frontier_tg_binary, 2u)
FRONTIER_TG(frontier_tg_four, 4u)
FRONTIER_TG(frontier_tg_other, 16u)
)METAL";
