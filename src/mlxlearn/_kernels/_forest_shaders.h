// Metal shaders for exact dense CART Random Forest histogram batches and flat
// BFS forest inference on Apple Silicon unified memory.
#pragma once

static const char* forest_metal_msl = R"FOREST(
#include <metal_stdlib>
using namespace metal;

struct TreeSample {
    uint row;
    uint wl;
};

struct HistTask {
    uint sample_offset;
    uint count;
    uint feature;
    uint out_idx;
};

struct HistConfig {
    uint n_rows;
    uint classes;
    uint w_bits;
    uint w_mask;
    uint need_cnt;
    uint replicas;
    uint num_tasks;
    uint pad;
};

template <bool AtomicOut>
inline void forest_hist_core(device const uchar* qbin,
                             device const TreeSample* samples,
                             device const HistTask* tasks,
                             device atomic_uint* out_hist_atomic,
                             device uint* out_hist_direct,
                             device atomic_uint* out_cnt_atomic,
                             device uint* out_cnt_direct,
                             constant HistConfig& cfg,
                             threadgroup atomic_uint* local,
                             uint tg_id,
                             uint tid,
                             uint simd) {
    if (tg_id >= cfg.num_tasks) return;
    const HistTask task = tasks[tg_id];
    const uint k = cfg.classes;
    const uint hist_cells = 256u * k;
    const uint rep_total = cfg.replicas * hist_cells;
    const uint total_local = rep_total + (cfg.need_cnt ? 256u : 0u);

    for (uint i = tid; i < total_local; i += 256u) {
        atomic_store_explicit(local + i, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint rep = simd & (cfg.replicas - 1u);
    threadgroup atomic_uint* my_hist = local + rep * hist_cells;
    threadgroup atomic_uint* my_cnt = local + rep_total;
    device const uchar* col_q = qbin + ulong(task.feature) * ulong(cfg.n_rows);
    device const TreeSample* sptr = samples + ulong(task.sample_offset);
    const uint cnt = task.count;
    const uint w_bits = cfg.w_bits;
    const uint w_mask = cfg.w_mask;

    if (k == 2u && !cfg.need_cnt) {
        for (uint i = tid; i < cnt; i += 256u) {
            const TreeSample s = sptr[i];
            const uint b = uint(col_q[s.row]);
            const uint c = s.wl >> w_bits;
            const uint w = s.wl & w_mask;
            atomic_fetch_add_explicit(my_hist + ((b << 1u) | c), w, memory_order_relaxed);
        }
    } else if (!cfg.need_cnt) {
        for (uint i = tid; i < cnt; i += 256u) {
            const TreeSample s = sptr[i];
            const uint b = uint(col_q[s.row]);
            const uint c = s.wl >> w_bits;
            const uint w = s.wl & w_mask;
            atomic_fetch_add_explicit(my_hist + b * k + c, w, memory_order_relaxed);
        }
    } else {
        for (uint i = tid; i < cnt; i += 256u) {
            const TreeSample s = sptr[i];
            const uint b = uint(col_q[s.row]);
            const uint c = s.wl >> w_bits;
            const uint w = s.wl & w_mask;
            atomic_fetch_add_explicit(my_hist + b * k + c, w, memory_order_relaxed);
            atomic_fetch_add_explicit(my_cnt + b, 1u, memory_order_relaxed);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong base_h = ulong(task.out_idx) * ulong(hist_cells);
    if (cfg.replicas == 1u) {
        for (uint i = tid; i < hist_cells; i += 256u) {
            const uint sum = atomic_load_explicit(local + i, memory_order_relaxed);
            if (AtomicOut) {
                if (sum) atomic_fetch_add_explicit(out_hist_atomic + base_h + i, sum, memory_order_relaxed);
            } else {
                out_hist_direct[base_h + i] = sum;
            }
        }
    } else {
        for (uint i = tid; i < hist_cells; i += 256u) {
            uint sum = 0u;
            for (uint r = 0u; r < cfg.replicas; ++r) {
                sum += atomic_load_explicit(local + r * hist_cells + i, memory_order_relaxed);
            }
            if (AtomicOut) {
                if (sum) atomic_fetch_add_explicit(out_hist_atomic + base_h + i, sum, memory_order_relaxed);
            } else {
                out_hist_direct[base_h + i] = sum;
            }
        }
    }

    if (cfg.need_cnt) {
        const ulong base_c = ulong(task.out_idx) * 256ul;
        const uint csum = atomic_load_explicit(my_cnt + tid, memory_order_relaxed);
        if (AtomicOut) {
            if (csum) atomic_fetch_add_explicit(out_cnt_atomic + base_c + tid, csum, memory_order_relaxed);
        } else {
            out_cnt_direct[base_c + tid] = csum;
        }
    }
}

kernel void forest_hist_single(device const uchar* qbin [[buffer(0)]],
                               device const TreeSample* samples [[buffer(1)]],
                               device const HistTask* tasks [[buffer(2)]],
                               device uint* out_hist [[buffer(3)]],
                               device uint* out_cnt [[buffer(4)]],
                               constant HistConfig& cfg [[buffer(5)]],
                               threadgroup atomic_uint* local [[threadgroup(0)]],
                               uint tg_id [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint simd [[simdgroup_index_in_threadgroup]]) {
    forest_hist_core<false>(qbin, samples, tasks, nullptr, out_hist, nullptr, out_cnt,
                            cfg, local, tg_id, tid, simd);
}

kernel void forest_hist_tiled(device const uchar* qbin [[buffer(0)]],
                              device const TreeSample* samples [[buffer(1)]],
                              device const HistTask* tasks [[buffer(2)]],
                              device atomic_uint* out_hist [[buffer(3)]],
                              device atomic_uint* out_cnt [[buffer(4)]],
                              constant HistConfig& cfg [[buffer(5)]],
                              threadgroup atomic_uint* local [[threadgroup(0)]],
                              uint tg_id [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint simd [[simdgroup_index_in_threadgroup]]) {
    forest_hist_core<true>(qbin, samples, tasks, out_hist, nullptr, out_cnt, nullptr,
                           cfg, local, tg_id, tid, simd);
}

// ---------------------------------------------------------------------------
// Flat BFS forest inference kernels (f32 and f64 with exact f32 rounding)
// ---------------------------------------------------------------------------

struct ForestQueryNode {
    uint column;  // bit 31 = leaf; low 31 bits = raw leaf id (leaf) or feature (branch)
    uint child;   // branch: bit 31 = nan_right, low 31 bits = left BFS idx; leaf(K>2): prob idx
    uint lo;      // branch: ordered f32 / low32(f64 cutoff); leaf(K<=2): bits of p0.hi
    uint hi;      // branch: high32(f64 cutoff); leaf(K<=2): bits of p0.lo
};

struct ForestQueryParams {
    uint rows;
    uint cols;
    uint n_trees;
    uint n_classes;
    uint mode;     // 0 = proba (float2 hi/lo per class), 1 = predict, 2 = apply
    uint width;    // payload width in bytes for mode==1 (0 => int64 class idx)
    uint checked;
    uint align;
};

inline uint q_ordered(uint v) {
    if ((v << 1u) == 0u) v = 0u;
    return v ^ ((v >> 31u) ? 0xffffffffu : 0x80000000u);
}
inline ulong q_ordered(ulong v) {
    if ((v << 1u) == 0ul) v = 0ul;
    return v ^ ((v >> 63u) ? ~0ul : (1ul << 63u));
}
inline bool q_invalid(uint v) { return (v & 0x7fffffffu) >= 0x7f800000u; }
inline bool q_invalid(ulong v) { return (v & 0x7ffffffffffffffful) >= 0x47effffff0000000ul; }
inline bool q_nanbits(uint v) { return (v & 0x7fffffffu) > 0x7f800000u; }
inline bool q_nanbits(ulong v) { return (v & 0x7ffffffffffffffful) > 0x7ff0000000000000ul; }
inline bool q_right_of(uint v, ForestQueryNode n) { return q_ordered(v) > n.lo; }
inline bool q_right_of(ulong v, ForestQueryNode n) { return q_ordered(v) > ((ulong(n.hi) << 32u) | n.lo); }

inline bool q_check_finite(device const uint* x, ulong start, ulong count, uint align, uint lane, uint lanes) {
    bool bad = false;
    ulong head = min(ulong((4u - ((align + uint(start)) & 3u)) & 3u), count);
    for (ulong i = lane; i < head; i += lanes) bad |= q_invalid(x[start + i]);
    ulong vecs = (count - head) >> 2u;
    device const uint4* vx = reinterpret_cast<device const uint4*>(x + start + head);
    uint4 mx(0u);
    for (ulong slot = lane; slot < vecs; slot += lanes) mx = max(mx, vx[slot] & 0x7fffffffu);
    bad |= any(mx >= 0x7f800000u);
    for (ulong i = head + (vecs << 2u) + lane; i < count; i += lanes) bad |= q_invalid(x[start + i]);
    return bad;
}

inline bool q_check_finite(device const ulong* x, ulong start, ulong count, uint align, uint lane, uint lanes) {
    bool bad = false;
    ulong head = min(ulong((2u - ((align + uint(start)) & 1u)) & 1u), count);
    for (ulong i = lane; i < head; i += lanes) bad |= q_invalid(x[start + i]);
    ulong vecs = (count - head) >> 1u;
    device const ulong2* vx = reinterpret_cast<device const ulong2*>(x + start + head);
    ulong2 mx(0ul);
    for (ulong slot = lane; slot < vecs; slot += lanes) mx = max(mx, vx[slot] & 0x7ffffffffffffffful);
    bad |= any(mx >= 0x47effffff0000000ul);
    for (ulong i = head + (vecs << 1u) + lane; i < count; i += lanes) bad |= q_invalid(x[start + i]);
    return bad;
}

// Exact Dekker double-float (hi, lo) two-sum addition (~48 bits precision).
inline float2 df_add(float2 a, float2 b) {
    float s = a.x + b.x;
    float v = s - a.x;
    float e = (a.x - (s - v)) + (b.x - v) + a.y + b.y;
    float hi = s + e;
    float lo = e - (hi - s);
    return float2(hi, lo);
}

inline bool df_gt(float2 a, float2 b) {
    return (a.x > b.x) || (a.x == b.x && a.y > b.y);
}

template <typename T>
inline void forest_query_core(device const T* x,
                              device const ForestQueryNode* nodes,
                              device const uint* tree_offsets,
                              device const float2* leaf_probs,
                              device const uchar* payload,
                              device uchar* out,
                              device atomic_uint* error,
                              constant ForestQueryParams& p,
                              uint group, uint lane, uint lanes) {
    const uint base = group * lanes;
    if (p.checked) {
        const ulong start = ulong(base) * p.cols;
        const ulong count = ulong(min(lanes, p.rows - base)) * p.cols;
        const bool bad = q_check_finite(x, start, count, p.align, lane, lanes);
        if (simd_any(bad) && simd_is_first()) atomic_store_explicit(error, 1u, memory_order_relaxed);
    }
    const uint row = base + lane;
    if (row >= p.rows) return;

    device const T* obs = x + ulong(row) * p.cols;

    if (p.mode == 2u) {
        device ulong* dst = reinterpret_cast<device ulong*>(out) + ulong(row) * p.n_trees;
        for (uint t = 0u; t < p.n_trees; ++t) {
            device const ForestQueryNode* qn = nodes + tree_offsets[t];
            ForestQueryNode n = qn[0];
            while (!(n.column & 0x80000000u)) {
                const T v = obs[n.column];
                bool go_r = q_right_of(v, n);
                if (!p.checked && q_nanbits(v)) go_r = (n.child >> 31u) != 0u;
                n = qn[(n.child & 0x7fffffffu) + uint(go_r)];
            }
            dst[t] = ulong(n.column & 0x7fffffffu);
        }
        return;
    }

    if (p.n_classes == 2u) {
        float2 acc0 = float2(0.f, 0.f);
        float2 acc1 = float2(0.f, 0.f);
        for (uint t = 0u; t < p.n_trees; ++t) {
            device const ForestQueryNode* qn = nodes + tree_offsets[t];
            ForestQueryNode n = qn[0];
            while (!(n.column & 0x80000000u)) {
                const T v = obs[n.column];
                bool go_r = q_right_of(v, n);
                if (!p.checked && q_nanbits(v)) go_r = (n.child >> 31u) != 0u;
                n = qn[(n.child & 0x7fffffffu) + uint(go_r)];
            }
            const float2 p0 = float2(as_type<float>(n.lo), as_type<float>(n.hi));
            const float2 p1 = n.child ? leaf_probs[n.child - 1u]
                                      : df_add(float2(1.f, 0.f), float2(-p0.x, -p0.y));
            acc0 = df_add(acc0, p0);
            acc1 = df_add(acc1, p1);
        }
        if (p.mode == 0u) {
            device float2* dst = reinterpret_cast<device float2*>(out) + ulong(row) * 2ul;
            dst[0] = acc0;
            dst[1] = acc1;
        } else {
            const uint cls = df_gt(acc1, acc0) ? 1u : 0u;
            if (p.width == 0u) {
                reinterpret_cast<device ulong*>(out)[row] = ulong(cls);
            } else {
                const ulong dst_off = ulong(row) * p.width;
                const ulong src_off = ulong(cls) * p.width;
                for (uint b = 0u; b < p.width; ++b) out[dst_off + b] = payload[src_off + b];
            }
        }
        return;
    }

    if (p.n_classes == 1u) {
        if (p.mode == 0u) {
            reinterpret_cast<device float2*>(out)[row] = float2(float(p.n_trees), 0.f);
        } else if (p.width == 0u) {
            reinterpret_cast<device ulong*>(out)[row] = 0ul;
        } else {
            const ulong dst_off = ulong(row) * p.width;
            for (uint b = 0u; b < p.width; ++b) out[dst_off + b] = payload[b];
        }
        return;
    }

    // General multiclass K >= 3.
    const uint k = p.n_classes;
    if (k <= 16u) {
        float2 acc[16];
        for (uint c = 0u; c < k; ++c) acc[c] = float2(0.f, 0.f);
        for (uint t = 0u; t < p.n_trees; ++t) {
            device const ForestQueryNode* qn = nodes + tree_offsets[t];
            ForestQueryNode n = qn[0];
            while (!(n.column & 0x80000000u)) {
                const T v = obs[n.column];
                bool go_r = q_right_of(v, n);
                if (!p.checked && q_nanbits(v)) go_r = (n.child >> 31u) != 0u;
                n = qn[(n.child & 0x7fffffffu) + uint(go_r)];
            }
            device const float2* lp = leaf_probs + ulong(n.child) * k;
            for (uint c = 0u; c < k; ++c) acc[c] = df_add(acc[c], lp[c]);
        }
        if (p.mode == 0u) {
            device float2* dst = reinterpret_cast<device float2*>(out) + ulong(row) * k;
            for (uint c = 0u; c < k; ++c) dst[c] = acc[c];
        } else {
            uint best_c = 0u;
            float2 best_v = acc[0];
            for (uint c = 1u; c < k; ++c) {
                if (df_gt(acc[c], best_v)) { best_v = acc[c]; best_c = c; }
            }
            if (p.width == 0u) {
                reinterpret_cast<device ulong*>(out)[row] = ulong(best_c);
            } else {
                const ulong dst_off = ulong(row) * p.width;
                const ulong src_off = ulong(best_c) * p.width;
                for (uint b = 0u; b < p.width; ++b) out[dst_off + b] = payload[src_off + b];
            }
        }
    } else {
        // K > 16: accumulate directly in out (mode == 0) or chunked passes (mode == 1).
        if (p.mode == 0u) {
            device float2* dst = reinterpret_cast<device float2*>(out) + ulong(row) * k;
            for (uint c = 0u; c < k; ++c) dst[c] = float2(0.f, 0.f);
            for (uint t = 0u; t < p.n_trees; ++t) {
                device const ForestQueryNode* qn = nodes + tree_offsets[t];
                ForestQueryNode n = qn[0];
                while (!(n.column & 0x80000000u)) {
                    const T v = obs[n.column];
                    bool go_r = q_right_of(v, n);
                    if (!p.checked && q_nanbits(v)) go_r = (n.child >> 31u) != 0u;
                    n = qn[(n.child & 0x7fffffffu) + uint(go_r)];
                }
                device const float2* lp = leaf_probs + ulong(n.child) * k;
                for (uint c = 0u; c < k; ++c) dst[c] = df_add(dst[c], lp[c]);
            }
        } else {
            uint best_c = 0u;
            float2 best_v = float2(-INFINITY, 0.f);
            for (uint c0 = 0u; c0 < k; c0 += 16u) {
                const uint lim = min(16u, k - c0);
                float2 acc[16];
                for (uint j = 0u; j < lim; ++j) acc[j] = float2(0.f, 0.f);
                for (uint t = 0u; t < p.n_trees; ++t) {
                    device const ForestQueryNode* qn = nodes + tree_offsets[t];
                    ForestQueryNode n = qn[0];
                    while (!(n.column & 0x80000000u)) {
                        const T v = obs[n.column];
                        bool go_r = q_right_of(v, n);
                        if (!p.checked && q_nanbits(v)) go_r = (n.child >> 31u) != 0u;
                        n = qn[(n.child & 0x7fffffffu) + uint(go_r)];
                    }
                    device const float2* lp = leaf_probs + ulong(n.child) * k + c0;
                    for (uint j = 0u; j < lim; ++j) acc[j] = df_add(acc[j], lp[j]);
                }
                for (uint j = 0u; j < lim; ++j) {
                    if (df_gt(acc[j], best_v)) { best_v = acc[j]; best_c = c0 + j; }
                }
            }
            if (p.width == 0u) {
                reinterpret_cast<device ulong*>(out)[row] = ulong(best_c);
            } else {
                const ulong dst_off = ulong(row) * p.width;
                const ulong src_off = ulong(best_c) * p.width;
                for (uint b = 0u; b < p.width; ++b) out[dst_off + b] = payload[src_off + b];
            }
        }
    }
}

#define FOREST_QUERY(NAME, T) kernel void NAME( \
    device const T* x [[buffer(0)]], \
    device const ForestQueryNode* nodes [[buffer(1)]], \
    device const uint* tree_offsets [[buffer(2)]], \
    device const float2* leaf_probs [[buffer(3)]], \
    device const uchar* payload [[buffer(4)]], \
    device uchar* out [[buffer(5)]], \
    device atomic_uint* error [[buffer(6)]], \
    constant ForestQueryParams& p [[buffer(7)]], \
    uint group [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_threadgroup]], \
    uint lanes [[threads_per_threadgroup]]) { \
    forest_query_core(x, nodes, tree_offsets, leaf_probs, payload, out, error, p, group, lane, lanes); \
}

FOREST_QUERY(forest_query_f32, uint)
FOREST_QUERY(forest_query_f64, ulong)
)FOREST";
