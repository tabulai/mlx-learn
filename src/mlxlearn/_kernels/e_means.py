"""Metal primitives for e-means on Apple Silicon.

Assignment uses MLX's Metal GEMM followed by SIMD argmin, or streams score
tiles through SIMD-group registers for large FP32 assignments on M4 Max. Few
centroids or features use a direct distance kernel. Sums are accumulated in
fixed point, and centroids are float32. Float32 GEMMs keep binary32
products on M5-generation GPUs, where MLX would use TF32 operands (see
``mlxlearn_device._binary32``).
"""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import mlx.core as mx
import numpy as np

from mlxlearn_device._binary32 import matmul
from mlxlearn_device._mlx_release import gpu_info, metal_kernel

from .e_means_bf16 import (
    _UINT32_MAX,
    _merge_second_kernel,
    assign_bf16,
    prepare_centers,
    streaming_tile,
)

_METAL_GRID_MAX = 2**31 - 1  # threads per dimension that MLX passes to Metal
_GROUPED_TOTALS = 2048  # cluster coordinates a threadgroup totals in its own memory
_DIRECT_WORK = 2**35  # row, centroid and feature triples of one direct search dispatch


# Exact sums, whatever the order in which threads arrive. An addend is a value
# times its feature's scale, rounded to an integer below 2**62 / rows. Two
# 32-bit counters hold each two's complement total. They start at 2**31, which
# makes carries out of the low one rare. The totals of a kernel are one uint32
# array of shape (2, k, d + 1), the low counters and then the high ones.
FIXED_POINT = r"""
// ``high`` is the distance from the low counters to the high ones.
template <typename Counters>
inline void fixed_add(Counters totals, ulong high, uint at, long addend) {
    const uint word = uint(addend);
    const uint before = atomic_fetch_add_explicit(&totals[at], word, memory_order_relaxed);
    const uint carried = uint(addend >> 32) + (before + word < before ? 1u : 0u);
    if (carried != 0u) atomic_fetch_add_explicit(&totals[high + at], carried, memory_order_relaxed);
}
inline long fixed_point(float value, float limit) {
    return long(metal::rint(metal::clamp(value, -limit, limit)));
}
inline long fixed_sum(uint low, uint high) {
    return long(ulong(high - 0x80000000u) << 32) + long(low) - 0x80000000L;
}
"""

# THREADS consecutive threads share a row: a single one, a SIMD group, or several
# SIMD groups that combine their ``parts`` in a thread group of their own.
TEAMS = r"""
template <uint THREADS>
inline float team_sum(float part, uint lane, threadgroup float* parts) {
    if (THREADS >= 32) part = metal::simd_sum(part);
    if (THREADS <= 32) return part;
    if (lane % 32 == 0) parts[lane / 32] = part;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    part = 0;
    for (uint i = 0; i < THREADS / 32; ++i) part += parts[i];
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    return part;
}
template <uint THREADS>
inline float team_max(float part, uint lane, threadgroup float* parts) {
    if (THREADS >= 32) part = metal::simd_max(part);
    if (THREADS <= 32) return part;
    if (lane % 32 == 0) parts[lane / 32] = part;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (uint i = 0; i < THREADS / 32; ++i) part = metal::max(part, parts[i]);
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    return part;
}
"""

# The walk of a closing row down the later splits of its centroid, shared by
# the routing kernels of e-means and o-means. On entry ``own`` is the row's
# centroid and ``after`` the time it was assigned; ``VALUE`` reads coordinate
# ``f`` of the row. A centroid's splits are listed in time order. The row
# takes the first one later than ``after``: it goes to the nearer of its
# centroid and the one that took the other half, and from there on follows
# the splits of the centroid it is at that are later than the one it took.
# ``after`` grows with every split taken, so the walk ends. The two squared
# distances are formed alike, so that centroids at one position are told
# apart by their index whatever the rounding; at equal distance the lower
# index wins, as in the assignment. Every lane of the SIMD group decides on
# the group's sums and so takes the same turns.
LINEAGE_WALK = r"""
            uint event = uint(offsets[own]), last = uint(offsets[own + 1]);
            while (true) {
                while (event < last && int(times[event]) <= after) ++event;
                if (event >= last) break;
                const uint other = uint(children[event]);
                after = int(times[event]);
                float near = 0, far = 0;
                for (uint f = lane; f < D; f += 32) {
                    const float value = VALUE;
                    const float a = value - centers[own * D + f];
                    const float b = value - centers[other * D + f];
                    near += a * a;
                    far += b * b;
                }
                near = metal::simd_sum(near);
                far = metal::simd_sum(far);
                if (far < near || (far == near && other < own)) {
                    own = other;
                    event = uint(offsets[own]);
                    last = uint(offsets[own + 1]);
                }
            }
"""


class Splits(NamedTuple):
    """The splits of every centroid that closing rows follow, by centroid and time."""
    offsets: mx.array   # (k + 1,) uint32: where each centroid's splits start in the lists
    times: mx.array     # int32: closing rows assigned before each split, ascending per centroid
    children: mx.array  # uint32: the centroid that took the other half


def split_table(k, donors, children, times):
    """List splits by donor and time for the routing kernels.

    ``donors[i]`` was split when ``times[i]`` closing rows had been assigned,
    and ``children[i]`` took the other half. A centroid is split once at a
    time at most. The arrays are padded to eight entries: MLX binds shorter
    inputs in another way, and the size of the table must not change the
    kernels' source.
    """
    donors, children, times = (np.asarray(values, dtype=np.int64) for values in (donors, children, times))
    if not (donors.shape == children.shape == times.shape and donors.ndim == 1):
        raise ValueError("donors, children and times must be vectors of one length")
    if donors.size and (min(donors.min(), children.min(), times.min()) < 0
                        or max(donors.max(), children.max()) >= k or times.max() >= 2**31):
        raise ValueError("splits must name centroids from 0 to k - 1 and times from 0 to 2**31 - 1")
    ahead = np.diff(donors)
    if not ((ahead > 0) | ((ahead == 0) & (np.diff(times) > 0))).all():
        # Splits read back check by check arrive in this order already.
        by = np.lexsort((times, donors))
        donors, children, times = donors[by], children[by], times[by]
    offsets = np.zeros(max(k + 1, 8), np.uint32)
    offsets[1:k + 1] = np.cumsum(np.bincount(donors, minlength=k))
    listed_times, listed_children = np.zeros(max(len(times), 8), np.int32), np.zeros(max(len(times), 8), np.uint32)
    listed_times[:len(times)], listed_children[:len(times)] = times, children
    return Splits(mx.array(offsets), mx.array(listed_times), mx.array(listed_children))


@lru_cache(None)
def _kernel(name):
    if name == "gather_bf16":
        return metal_kernel(
            name="emeans_gather_cast_bf16", input_names=["data", "order"],
            output_names=["batch"], source=r"""
            const uint B = uint(order_shape[0]);
            uint i = thread_position_in_grid.x * 4;
            if (i >= B * D) return;
            if constexpr (D % 4 == 0) {
                uint row = i / D, feature = i % D;
                metal::float4 values = emeans_gather_load4(data + ulong(order[row]) * D + feature);
                *reinterpret_cast<device metal::vec<bfloat16_t,4>*>(batch + i) =
                    metal::vec<bfloat16_t,4>(values);
            } else {
                for (uint j = 0; j < 4 && i + j < B * D; ++j) {
                    uint row = (i + j) / D, feature = (i + j) % D;
                    batch[i + j] = bfloat16_t(data[ulong(order[row]) * D + feature]);
                }
            }
            """, header=r"""
            metal::float4 emeans_gather_load4(const device float* pointer) {
                return *reinterpret_cast<const device metal::float4*>(pointer);
            }
            metal::float4 emeans_gather_load4(const constant float* pointer) {
                return *reinterpret_cast<const constant metal::float4*>(pointer);
            }
            """)
    if name == "argmin":
        # SHORT: at most 32 centroids, one per lane, so the loop needs no second round.
        return metal_kernel(
            name="emeans_argmin", input_names=["scores", "norms"],
            output_names=["labels"], source=r"""
            const uint N = uint(scores_shape[0]), K = uint(scores_shape[1]);
            const uint row = thread_position_in_grid.x / 32;
            const uint lane = thread_index_in_simdgroup;
            if (row >= N) return;
            float best = INFINITY;
            // Keep a valid index even if unsupported inputs overflow every score.
            // The public estimator rejects unsafe magnitudes before dispatch.
            uint index = 0;
            for (uint j = lane; j < K; j += 32) {
                float v = SPHERICAL ? -float(scores[row * K + j])
                                    : norms[j] - 2.0f * float(scores[row * K + j]);
                if (v < best || (v == best && j < index)) {best = v; index = j;}
                if (SHORT) break;
            }
            float v = metal::simd_min(best);
            uint i = metal::simd_min(best == v ? index : 0xffffffff);
            if (lane == 0) labels[row] = i;
            """)
    if name == "argmin_second":
        # ``argmin`` that also returns the winning score and the smallest
        # score among the other centroids (equal to the winner's on a tie).
        return metal_kernel(
            name="emeans_argmin_second", input_names=["scores", "norms"],
            output_names=["labels", "best_scores", "second_scores"], source=r"""
            const uint N = uint(scores_shape[0]), K = uint(scores_shape[1]);
            const uint row = thread_position_in_grid.x / 32;
            const uint lane = thread_index_in_simdgroup;
            if (row >= N) return;
            float best = INFINITY, second = INFINITY;
            uint index = 0;
            for (uint j = lane; j < K; j += 32) {
                float v = SPHERICAL ? -float(scores[row * K + j])
                                    : norms[j] - 2.0f * float(scores[row * K + j]);
                bool wins = v < best || (v == best && j < index);
                second = metal::min(second, wins ? best : v);
                if (wins) {best = v; index = j;}
                if (SHORT) break;
            }
            float v = metal::simd_min(best);
            uint i = metal::simd_min(best == v ? index : 0xffffffff);
            // The winner's lane offers its second score, every other lane its best.
            float other = metal::simd_min(best == v && index == i ? second : best);
            if (lane == 0) {labels[row] = i; best_scores[row] = v; second_scores[row] = other;}
            """)
    if name == "distances":
        return metal_kernel(
            name="emeans_distances", input_names=["x", "centers", "labels"],
            output_names=["distances"], source=r"""
            const uint N = uint(x_shape[0]);
            const uint row = thread_position_in_grid.x / 32;
            const uint lane = thread_index_in_simdgroup;
            if (row >= N) return;
            float sum = 0;
            for (uint j = lane; j < D; j += 32) {
                float a = x[row * D + j], b = centers[labels[row] * D + j];
                float delta = a - b;
                sum += SPHERICAL ? a * b : delta * delta;
            }
            sum = metal::simd_sum(sum);
            if (lane == 0) distances[row] = SPHERICAL ? 2.0f - 2.0f * sum : sum;
            """)
    if name == "center_distances":
        return metal_kernel(
            name="emeans_center_distances", input_names=["x", "centers"],
            output_names=["distances"], header=r"""
            // Compensated: as accurate for many features as for few.
            inline void add_square(float delta, thread float& sum, thread float& excess) {
                const float square = metal::fma(delta, delta, -excess), next = sum + square;
                excess = (next - sum) - square;
                sum = next;
            }
            """, source=r"""
            // One thread per pair, or the 32 lanes of a SIMD group.
            const uint K = uint(centers_shape[0]), at = thread_position_in_grid.x / LANES;
            const uint c = LANES > 1 ? at % K : at, row = LANES > 1 ? at / K : thread_position_in_grid.y;
            const uint lane = LANES > 1 ? thread_index_in_simdgroup : 0;
            const auto a = x + ulong(row) * D;
            const auto b = centers + c * D;
            float sum = 0, excess = 0;
            for (uint start = 8 * lane; start < D; start += 8 * LANES) {
                if (start + 8 <= D)  // a loop of fixed length is unrolled
                    for (uint f = start; f < start + 8; ++f) add_square(a[f] - b[f], sum, excess);
                else
                    for (uint f = start; f < D; ++f) add_square(a[f] - b[f], sum, excess);
            }
            if (LANES > 1) sum = metal::simd_sum(sum);
            if (lane == 0) distances[ulong(row) * K + c] = metal::sqrt(sum);
            """)
    if name == "stats":
        # One thread per coordinate. The last column counts the rows.
        return metal_kernel(
            name="emeans_exact_stats", input_names=["x", "labels", "offset", "scale", "shape"],
            output_names=["totals"], atomic_outputs=True, header=FIXED_POINT, source=r"""
            const uint f = thread_position_in_grid.x, row = thread_position_in_grid.y;
            const uint entry = uint(labels[row]) * (D + 1);
            const float value = (float(x[ulong(row) * D + f]) - offset[f]) * scale[f];
            fixed_add(totals, ulong(shape[0]) * (D + 1), entry + f, long(metal::rint(value)));
            if (f == 0) atomic_fetch_add_explicit(&totals[entry + D], 1u, memory_order_relaxed);
            """)
    if name == "stats_grouped":
        # Each threadgroup totals its rows in its own memory before it touches
        # the shared counters, for which few clusters contend. Its threads
        # start at different features, so that they do not contend either.
        return metal_kernel(
            name="emeans_exact_stats_grouped", input_names=["x", "labels", "offset", "scale", "shape"],
            output_names=["totals"], atomic_outputs=True, header=FIXED_POINT, source=r"""
            threadgroup metal::atomic_uint sums[2 * TOTALS], members[TOTALS / D + 1];
            const uint tid = thread_index_in_threadgroup, k = shape[0];
            for (uint i = tid; i < k * D; i += 256) {
                atomic_store_explicit(&sums[i], 0x80000000u, memory_order_relaxed);
                atomic_store_explicit(&sums[TOTALS + i], 0x80000000u, memory_order_relaxed);
            }
            for (uint i = tid; i < k; i += 256) atomic_store_explicit(&members[i], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint first = threadgroup_position_in_grid.x * shape[1];
            const uint last = metal::min(first + shape[1], uint(x_shape[0]));
            for (uint row = first + tid; row < last; row += 256) {
                const uint cluster = uint(labels[row]);
                uint f = tid % D;
                for (uint i = 0; i < D; ++i) {
                    const float value = (float(x[ulong(row) * D + f]) - offset[f]) * scale[f];
                    fixed_add(sums, TOTALS, cluster * D + f, long(metal::rint(value)));
                    if (++f == D) f = 0;
                }
                atomic_fetch_add_explicit(&members[cluster], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < k * D; i += 256)
                fixed_add(totals, k * (D + 1), i + i / D,
                          fixed_sum(atomic_load_explicit(&sums[i], memory_order_relaxed),
                                    atomic_load_explicit(&sums[TOTALS + i], memory_order_relaxed)));
            for (uint i = tid; i < k; i += 256) {
                const uint rows = atomic_load_explicit(&members[i], memory_order_relaxed);
                if (rows != 0u) atomic_fetch_add_explicit(&totals[i * (D + 1) + D], rows, memory_order_relaxed);
            }
            """.replace("TOTALS", str(_GROUPED_TOTALS)))
    if name in ("direct", "direct_second"):
        # One thread per row compares it with every centroid by its squared
        # distance; the smaller index wins a tie. A centroid that coincides with
        # the row up to the rounding of a mean of equal rows keeps it. Otherwise
        # centroids that share a repeated row take turns in owning it, so that
        # neither runs empty and a fit does not settle.
        second = name == "direct_second"
        return metal_kernel(
            name="emeans_" + name, input_names=["x", "centers", "offset"],
            output_names=["labels", "distances"] + ["margins"] * second, source=r"""
            const uint row = thread_position_in_grid.x, k = uint(centers_shape[0]);
            float v[D], norm = 0;
            for (uint f = 0; f < D; ++f) {v[f] = x[ulong(row) * D + f] - offset[f]; norm = metal::fma(v[f], v[f], norm);}
            const float coincident = norm * 0x1p-46f;
            float best = INFINITY, second = INFINITY;
            uint index = 0;
            for (uint c = 0; c < k; ++c) {
                float sum = 0;
                for (uint f = 0; f < D; ++f) {
                    const float delta = v[f] - centers[c * D + f];
                    sum = metal::fma(delta, delta, sum);
                }
                if (sum < best && best > coincident) {second = best; best = sum; index = c;}
                else second = metal::min(second, sum);
            }
            // Rounded sums cannot order the centroids for a row that is far from all
            // of them. The differences of its squared distances can.
            if (!(second - best > float(D + 4) * 0x1p-23f * best)) {
                float size = 0;
                for (uint f = 0; f < D; ++f) size = metal::fma(centers[index * D + f], centers[index * D + f], size);
                for (uint c = 0; c < k && norm >= 64 * size; ++c) {
                    float nearer = 0;
                    for (uint f = 0; f < D; ++f) {
                        const float a = centers[index * D + f], b = centers[c * D + f];
                        nearer = metal::fma(a - b, (v[f] - a) + (v[f] - b), nearer);
                    }
                    if (nearer < 0 || (nearer == 0 && c < index)) index = c;
                }
            }
            labels[row] = index;
            distances[row] = best;
            """ + ("margins[row] = metal::max(second - best, 0.0f);" if second else ""))
    if name == "shifted_centers":
        return metal_kernel(
            name="emeans_shifted_centers", input_names=["centers", "offset"],
            output_names=["shifted", "norms"], header=TEAMS, source=r"""
            threadgroup float parts[8];
            const uint c = thread_position_in_grid.x / THREADS, lane = thread_position_in_grid.x % THREADS;
            float sum = 0;
            for (uint f = lane; f < D; f += THREADS) {
                const float value = centers[c * D + f] - offset[f];
                shifted[c * D + f] = value;
                sum += value * value;
            }
            sum = team_sum<THREADS>(sum, lane, parts);
            if (lane == 0) norms[c] = sum;
            """)
    if name == "values":
        # COUNTED: the last column counts rows, and ``scale`` has no entry for it.
        return metal_kernel(
            name="emeans_fixed_values", input_names=["totals", "scale"],
            output_names=["sums", "last"], header=FIXED_POINT, source=r"""
            const uint f = thread_position_in_grid.x, c = thread_position_in_grid.y, at = c * (D + 1) + f;
            const float value = float(fixed_sum(totals[at], totals[ulong(totals_shape[1]) * (D + 1) + at]));
            if (f < D) sums[c * D + f] = value * scale[(COUNTED ? D : D + 1) + f];
            else last[c] = COUNTED ? value : value * scale[2 * D + 1];
            """)
    if name == "add_totals":
        return metal_kernel(
            name="emeans_add_totals", input_names=["sums", "counts", "totals", "scale", "weight"],
            output_names=["new_sums", "new_counts"], header=FIXED_POINT, source=r"""
            const uint f = thread_position_in_grid.x, c = thread_position_in_grid.y, row = c * (D + 1);
            const ulong high = ulong(totals_shape[1]) * (D + 1);
            const float hit = float(totals[row + D] - 0x80000000u);
            if (f == D) {
                new_counts[c] = counts[c] + weight[0] * hit;
            } else {
                const float sum = hit > 0 ? float(fixed_sum(totals[row + f], totals[high + row + f])) * scale[D + f] : 0;
                new_sums[c * D + f] = sums[c * D + f] + weight[0] * sum;
            }
            """)
    if name in ("ema", "ema_totals"):
        # "ema_totals" takes the values of a batch from its fixed-point totals.
        exact = name == "ema_totals"
        return metal_kernel(
            name="emeans_" + name, header=FIXED_POINT if exact else "",
            input_names=["centers", "counts", *(["totals", "scale"] if exact else ["sums", "hits"]), "alpha"],
            output_names=["new_centers", "new_counts"], source=r"""
            const uint i = thread_position_in_grid.x, c = i / D, f = i % D;
            if (i >= uint(centers_shape[0]) * D) return;
            """ + ("""
            const uint row = c * (D + 1);
            const ulong high = ulong(totals_shape[1]) * (D + 1);
            const float hit = float(totals[row + D] - 0x80000000u);
            const float sum = hit > 0 ? float(fixed_sum(totals[row + f], totals[high + row + f])) * scale[D + f] : 0;
            """ if exact else "const float hit = hits[c], sum = sums[i];") + r"""
            const float old_weight = (INDEPENDENT_DECAY ? alpha[1] : (1.0f - alpha[0])) * counts[c];
            const float count = old_weight + alpha[0] * hit;
            // alpha=1 with no hits must preserve the position, avoiding 0/0.
            if (INDEPENDENT_DECAY && count > 0 && hit > 0) {
                const float mean = sum / hit;
                const float weight = (alpha[0] * hit) / count;
                new_centers[i] = weight == 1.0f ? mean : centers[i] + weight * (mean - centers[i]);
            } else {
                new_centers[i] = count > 0 && hit > 0 ? (old_weight * centers[i] + alpha[0] * sum) / count : centers[i];
            }
            if (f == 0) new_counts[c] = count;
            """)
    if name == "removal_stats":
        # THREADS threads per row. With y = x - c for the row's centroid c and
        # p = <y, axis>, add p * y to the centroid's axis sums and the row's
        # margin to its removal cost, the last column. A margin that is not
        # finite (a single centroid, or overflowing operands) adds nothing.
        return metal_kernel(
            name="emeans_exact_removal_stats",
            input_names=["x", "labels", "margins", "centers", "axes", "scale"],
            output_names=["totals"], atomic_outputs=True, header=FIXED_POINT + TEAMS, source=r"""
            threadgroup float parts[8];
            const uint N = uint(x_shape[0]);
            const ulong high = ulong(centers_shape[0]) * (D + 1);
            const float limit = 0x1p62f / float(N);
            const uint row = thread_position_in_grid.x / THREADS, lane = thread_position_in_grid.x % THREADS;
            if (row >= N) return;
            const uint base = uint(labels[row]) * D, entry = uint(labels[row]) * (D + 1);
            float projection = 0;
            for (uint f = lane; f < D; f += THREADS) {
                float y = float(x[row * D + f]) - centers[base + f];
                projection += y * axes[base + f];
            }
            projection = team_sum<THREADS>(projection, lane, parts);
            for (uint f = lane; f < D; f += THREADS) {
                float y = float(x[row * D + f]) - centers[base + f];
                fixed_add(totals, high, entry + f, fixed_point(projection * y * scale[f], limit));
            }
            if (lane == 0) {
                const float margin = margins[row];
                if ((as_type<uint>(margin) & 0x7f800000u) != 0x7f800000u)
                    fixed_add(totals, high, entry + D, fixed_point(margin * scale[D], limit));
            }
            """)
    if name in ("removal_update", "removal_update_totals"):
        # THREADS threads per centroid: the EMA of its axis sums and removal
        # cost, the length of the new axis sum and its direction. The length
        # is formed from components scaled by the largest one, so that it
        # cannot overflow where the length itself is representable. A sum
        # whose largest component is below the normal float32 range counts as
        # zero and keeps the previous direction: the GPU flushes such numbers,
        # and dividing by one would overflow. "removal_update_totals" takes the
        # values of a batch from its fixed-point totals.
        exact = name == "removal_update_totals"
        axis_sum = "axis_sums[c * D + f]", "float(fixed_sum(totals[row + f], totals[high + row + f])) * scale[D + 1 + f]"
        cost = "costs[c]", "float(fixed_sum(totals[row + D], totals[high + row + D])) * scale[2 * D + 1]"
        return metal_kernel(
            name="emeans_" + name, header=TEAMS + FIXED_POINT if exact else TEAMS,
            input_names=["long_axis", "removal", *(["totals", "scale"] if exact else ["axis_sums", "costs"]),
                         "axes", "rate"],
            output_names=["new_long_axis", "new_removal", "new_axes", "lengths"], source=r"""
            threadgroup float parts[8];
            const uint c = thread_position_in_grid.x / THREADS, lane = thread_position_in_grid.x % THREADS;
            if (c >= uint(long_axis_shape[0])) return;
            """ + """
            const uint row = c * (D + 1);
            const ulong high = ulong(long_axis_shape[0]) * (D + 1);
            """ * exact + r"""
            float peak = 0;
            for (uint f = lane; f < D; f += THREADS) {
                float u = rate[1] * long_axis[c * D + f] + rate[0] * (""" + axis_sum[exact] + r""");
                new_long_axis[c * D + f] = u;
                peak = metal::max(peak, metal::abs(u));
            }
            peak = team_max<THREADS>(peak, lane, parts);
            const bool usable = peak >= 1.17549435e-38f;
            float squares = 0;
            if (usable) {
                for (uint f = lane; f < D; f += THREADS) {
                    float u = new_long_axis[c * D + f] / peak;
                    squares += u * u;
                }
            }
            squares = team_sum<THREADS>(squares, lane, parts);
            // At least one scaled component is one, so the ratio is at least one.
            const float ratio = usable ? metal::sqrt(squares) : 1.0f;
            const float length = usable ? peak * ratio : 0.0f;
            for (uint f = lane; f < D; f += THREADS)
                new_axes[c * D + f] = usable ? (new_long_axis[c * D + f] / peak) / ratio
                                             : axes[c * D + f];
            if (lane == 0) {
                lengths[c] = length;
                new_removal[c] = rate[1] * removal[c] + rate[0] * (""" + cost[exact] + """);
            }
            """)
    if name == "lineage_route":
        # One SIMD group per row walks the later splits of the row's centroid.
        return metal_kernel(
            name="emeans_lineage_route",
            input_names=["x", "labels", "since", "offsets", "times", "children", "centers", "shape"],
            output_names=["routed"], source=r"""
            const uint N = uint(x_shape[0]);
            const uint row = thread_position_in_grid.x / 32;
            const uint lane = thread_index_in_simdgroup;
            if (row >= uint(shape[0])) return;
            uint own = uint(labels[row]);
            int after = int(since[row]);
            """ + LINEAGE_WALK.replace("VALUE", "float(x[row * D + f])") + r"""
            if (lane == 0) routed[row] = own;
            """)
    raise ValueError(name)


_FUSED = r"""
    const uint N = uint(x_shape[0]);
    // One threadgroup evaluates a 32 by 64 pair tile, with eight SIMD groups.
    threadgroup T xt[32 * 32];
    threadgroup T ct[32 * 64];
    threadgroup float dots[32 * 64];
    uint tid = thread_index_in_threadgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint r0 = threadgroup_position_in_grid.x * 32;
    uint c0 = threadgroup_position_in_grid.y * 64;
    uint rr = (sg / 4) * 16;
    uint cc = (sg % 4) * 16;
    metal::simdgroup_float8x8 a00(0), a01(0), a10(0), a11(0);
    for (uint f0 = 0; f0 < D; f0 += 32) {
        for (uint i = tid; i < 32 * 32; i += 256) {
            uint row = r0 + i / 32, f = f0 + i % 32;
            xt[i] = row < N && f < D ? T(x[row * D + f]) : T(0);
        }
        for (uint i = tid; i < 32 * 64; i += 256) {
            uint col = c0 + i % 64, f = f0 + i / 64;
            ct[i] = col < K && f < D ? T(centers[col * D + f]) : T(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint f = 0; f < 32; f += 8) {
            metal::simdgroup_matrix<T, 8, 8> x0, x1, c0m, c1m;
            metal::simdgroup_load(x0, xt + rr * 32 + f, 32);
            metal::simdgroup_load(x1, xt + (rr + 8) * 32 + f, 32);
            metal::simdgroup_load(c0m, ct + f * 64 + cc, 64);
            metal::simdgroup_load(c1m, ct + f * 64 + cc + 8, 64);
            metal::simdgroup_multiply_accumulate(a00, x0, c0m, a00);
            metal::simdgroup_multiply_accumulate(a01, x0, c1m, a01);
            metal::simdgroup_multiply_accumulate(a10, x1, c0m, a10);
            metal::simdgroup_multiply_accumulate(a11, x1, c1m, a11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    metal::simdgroup_store(a00, dots + rr * 64 + cc, 64);
    metal::simdgroup_store(a01, dots + rr * 64 + cc + 8, 64);
    metal::simdgroup_store(a10, dots + (rr + 8) * 64 + cc, 64);
    metal::simdgroup_store(a11, dots + (rr + 8) * 64 + cc + 8, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Eight SIMD groups cooperatively reduce four rows each.
    uint lane = thread_index_in_simdgroup;
    for (uint r = sg; r < 32; r += 8) {
        uint row = r0 + r;
        if (row >= N) continue;
        float best = INFINITY;
        uint index = c0;
        for (uint c = lane; c < 64; c += 32) {
            uint col = c0 + c;
            if (col < K) {
                float v = SPHERICAL ? -dots[r * 64 + c]
                                    : norms[col] - 2.0f * dots[r * 64 + c];
                if (v < best || (v == best && col < index)) {best = v; index = col;}
            }
        }
        float v = metal::simd_min(best);
        uint idx = metal::simd_min(best == v ? index : 0xffffffff);
        if (lane == 0) {
            uint address = row * PARTS + threadgroup_position_in_grid.y;
            partial_scores[address] = v;
            partial_labels[address] = idx;
        }
    }
"""


# The reduction of ``_FUSED`` starts at this line; the variant below replaces
# it and also keeps each row's second-smallest score of the tile.
_FUSED_REDUCTION = "    // Eight SIMD groups cooperatively reduce four rows each.\n"
_FUSED_SECOND = _FUSED[:_FUSED.index(_FUSED_REDUCTION)] + r"""    // Eight SIMD groups cooperatively reduce four rows each.
    uint lane = thread_index_in_simdgroup;
    for (uint r = sg; r < 32; r += 8) {
        uint row = r0 + r;
        if (row >= N) continue;
        float best = INFINITY, second = INFINITY;
        uint index = c0;
        for (uint c = lane; c < 64; c += 32) {
            uint col = c0 + c;
            if (col < K) {
                float v = SPHERICAL ? -dots[r * 64 + c]
                                    : norms[col] - 2.0f * dots[r * 64 + c];
                bool wins = v < best || (v == best && col < index);
                second = metal::min(second, wins ? best : v);
                if (wins) {best = v; index = col;}
            }
        }
        float v = metal::simd_min(best);
        uint idx = metal::simd_min(best == v ? index : 0xffffffff);
        // The winner's lane offers its second score, every other lane its best.
        float other = metal::simd_min(best == v && index == idx ? second : best);
        if (lane == 0) {
            uint address = row * PARTS + threadgroup_position_in_grid.y;
            partial_scores[address] = v;
            partial_seconds[address] = other;
            partial_labels[address] = idx;
        }
    }
"""


@lru_cache(None)
def _fused_second_kernel():
    return metal_kernel(
        name="emeans_tiled_assign_second", input_names=["x", "centers", "norms"],
        output_names=["partial_scores", "partial_seconds", "partial_labels"],
        source=_FUSED_SECOND, header="#include <metal_simdgroup_matrix>\n")


@lru_cache(None)
def _fused_kernels():
    tiled = metal_kernel(
        name="emeans_tiled_assign", input_names=["x", "centers", "norms"],
        output_names=["partial_scores", "partial_labels"], source=_FUSED,
        header="#include <metal_simdgroup_matrix>\n")
    merge = metal_kernel(
        name="emeans_merge", input_names=["scores", "indices"],
        output_names=["labels"], source=r"""
        const uint N = uint(scores_shape[0]);
        uint row = thread_position_in_grid.x / 32;
        uint lane = thread_index_in_simdgroup;
        if (row >= N) return;
        float best = INFINITY;
        uint index = 0;
        for (uint p = lane; p < PARTS; p += 32) {
            float v = scores[row * PARTS + p];
            uint i = indices[row * PARTS + p];
            if (v < best || (v == best && i < index)) {best = v; index = i;}
        }
        float v = metal::simd_min(best);
        uint i = metal::simd_min(best == v ? index : 0xffffffff);
        if (lane == 0) labels[row] = i;
        """)
    return tiled, merge


def selected_distances(x, centers, labels, *, spherical=False):
    """Compute squared residuals directly, avoiding Gram cancellation in MSE."""
    n, d = x.shape
    return _kernel("distances")(
        inputs=[x, centers, labels], template=[("D", d), ("SPHERICAL", spherical)],
        grid=(n * 32, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(n,)], output_dtypes=[mx.float32], stream=mx.gpu)[0]


def center_distances(x, centers):
    """Euclidean distances from every row to every center, formed from their differences."""
    n, d = x.shape
    k = centers.shape[0]
    # Few long sums, one per thread, leave most of the GPU idle.
    shared = d > 128 and n * k <= (4096 if d < 512 else 8192)
    width = min(k, 32)
    return _kernel("center_distances")(
        inputs=[x, centers], template=[("D", d), ("LANES", 32 if shared else 1)],
        grid=(32 * n * k, 1, 1) if shared else (k, n, 1),
        threadgroup=(256, 1, 1) if shared else (width, 256 // width, 1),
        output_shapes=[(n, k)], output_dtypes=[mx.float32], stream=mx.gpu)[0]


@lru_cache(None)
def _scratch_budget():
    """Use larger GEMM tiles on unified-memory Macs with sufficient memory."""
    info = gpu_info()
    recommended = info["max_recommended_working_set_size"]
    return min(1024 << 20, max(32 << 20, recommended // 64))


@lru_cache(maxsize=1)
def _streaming_fp32_device():
    info = gpu_info()
    return info.get("device_name") == "Apple M4 Max"


def _row_threads(rows, d):
    """Threads that share a row of ``d`` features. Few take long for wide rows, and few rows leave the GPU idle."""
    return 256 if d >= 1024 else 128 if d >= 256 and rows <= 2 * d else 32


def _row_grid(rows, threads):
    return {"grid": (threads * rows, 1, 1), "threadgroup": (128 if threads == 128 else 256, 1, 1)}


def shifted_centers(centers, offset):
    """``centers - offset`` and the squared lengths of its rows, in one pass over the centroids."""
    k, d = centers.shape
    threads = 1 if d <= 64 else _row_threads(k, d)
    return tuple(_kernel("shifted_centers")(
        inputs=[centers, offset], template=[("D", d), ("THREADS", threads)], **_row_grid(k, threads),
        output_shapes=[(k, d), (k,)], output_dtypes=[mx.float32] * 2, stream=mx.gpu))


def direct_search(k, d, rows, queued=False):
    """Whether one thread per row beats matrix products (paired M4 Max measurements).

    One thread per row leaves most of the GPU idle until a dispatch has some ten
    thousand rows. Below that, products win unless a row has little work, because
    they also split the centroids among threads. They take several kernels, which
    costs more in a ``queued`` series of dispatches than in a single one.
    """
    if not (d <= 24 or d <= 64 and k <= 32):
        return False
    least = 2**13 if k * d <= 2**12 else 1024 * min(max(d, 8), 16)
    limit = 5500 if queued else 1600 if d <= 48 else 1200
    return k * (d + 10) <= limit or min(rows, direct_rows(k, d)) >= least


def direct_rows(k, d):
    """Rows of one direct search dispatch, which stays far below Metal's time limit."""
    return max(1, min(2**26, _DIRECT_WORK // (k * d)))


def assign(x, centers, *, batch_size=None, spherical=False, method="auto", precision="float32",
           second=False, offset=None, norms=None, queued=False):
    """Assign rows to centers with bounded scratch memory on the GPU.

    ``float16`` only reduces assignment operands; state, accumulation, scores,
    and residual scoring remain float32. This is an Apple-specific precision
    option, not the paper's BF16/FP8 representations. It is approximate and is
    never selected implicitly. Reduced-precision assignment always uses the
    fused kernel: a half-precision GEMM output would round/overflow the scores.
    ``bfloat16`` rounds both assignment operands, accumulates scores in FP32,
    and reports residuals between the represented operands. Its ``auto`` and
    ``fused`` paths use native BF16 matrix tiles with register argmin; ``gemm``
    widens the BF16 values before FP32 GEMM to avoid BF16 score rounding.
    Float32 ``auto`` streams large M4 Max score tiles directly into argmin and
    uses tuned GEMM for the other shapes. ``fused`` exposes the older matrix tiles.

    ``second`` adds a third result: each row's margin, the distance to its
    second-nearest centroid minus the distance to its nearest one, in the
    units of the returned distances. It comes from the assignment scores of
    the same search, so it is zero on a tie and infinite when there is only
    one centroid. Labels and distances are those of the plain call.

    ``offset`` is subtracted from the rows as they are read; ``centers`` are
    in the shifted coordinates. No shifted copy of ``x`` is made. ``norms``
    are the squared lengths of float32 ``centers`` where they are known, as
    from :func:`shifted_centers`.

    ``queued`` tells ``auto`` that many such searches are submitted together.
    """
    if method not in {"auto", "gemm", "fused"}:
        raise ValueError("method must be auto, gemm, or fused")
    if precision not in {"float32", "float16", "bfloat16"}:
        raise ValueError("precision must be float32, float16, or bfloat16")
    n, d = x.shape
    k = centers.shape[0]
    if k < 1 or centers.shape[1] != d:
        raise ValueError("centers must be nonempty and have the same feature dimension")
    if d < 1 or k * d > _UINT32_MAX:
        raise ValueError("centroid matrix exceeds Metal kernel indexing capacity")
    if n == 0:
        empty = (mx.zeros((0,), mx.uint32), mx.zeros((0,), mx.float32))
        return empty + (mx.zeros((0,), mx.float32),) if second else empty
    if batch_size is not None and int(batch_size) < 1:
        raise ValueError("batch_size must be positive")
    if (method == "auto" and precision == "float32" and not spherical
            and direct_search(k, d, n if batch_size is None else min(n, int(batch_size)), queued)
            and x.dtype == centers.dtype == mx.float32):
        kernel = _kernel("direct_second" if second else "direct")
        origin = mx.zeros((d,), mx.float32) if offset is None else offset

        def search(xb):
            rows = xb.shape[0]
            return tuple(kernel(
                inputs=[xb, centers, origin], template=[("D", d)],
                grid=(rows, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(rows,)] * (3 if second else 2),
                output_dtypes=[mx.uint32] + [mx.float32] * (2 if second else 1), stream=mx.gpu))

        return _assign_blocks(search, x, direct_rows(k, d) if batch_size is None else int(batch_size))
    dtype = {"float32": mx.float32, "float16": mx.float16, "bfloat16": mx.bfloat16}[precision]
    if precision == "float16":
        method = "fused"
    # Bound one GEMM tile to at most 1 GiB (less on smaller Macs). This bounds lazy graphs via
    # evaluation inside the loop, important for full-dataset predict/score.
    native_bf16 = precision == "bfloat16" and method in {"auto", "fused"}
    scratch_per_row = (12 if second else 8) * ((k + 63) // 64) if native_bf16 else 4 * k
    budget = min(256 << 20, _scratch_budget()) if native_bf16 else _scratch_budget()
    block = max(1, budget // scratch_per_row) if batch_size is None else int(batch_size)
    if batch_size is None and block < n:
        # Two blocks are in flight, each with its shifted or rounded rows.
        copied = 4 * d if offset is not None else 2 * d if precision == "bfloat16" and x.dtype != dtype else 0
        block = max(1, budget // (2 * (scratch_per_row + copied)))
    # Kernels dispatch 32 threads per row.
    block = min(block, _UINT32_MAX // k, _UINT32_MAX // d, _METAL_GRID_MAX // 32)
    if precision == "bfloat16":
        center_mirror, norms = prepare_centers(centers)
        represented_centers = center_mirror.astype(mx.float32)
    else:
        center_mirror = centers.astype(dtype)
        represented_centers = center_mirror.astype(mx.float32)
        if norms is None or dtype != mx.float32:
            norms = mx.sum(represented_centers * represented_centers, axis=1)
    # BF16 GEMM outputs would round scores to BF16. Widen the represented
    # operands for the baseline so both implementations accumulate/output FP32.
    gemm_centers = represented_centers if precision == "bfloat16" else centers.astype(dtype)
    ct = gemm_centers.T
    # Spherical scores are -x.c and distances 2 - 2 x.c; Euclidean scores
    # differ from squared distances by the row's own norm only.
    margin_scale = 2.0 if spherical else 1.0

    def search(xb):
        if offset is not None:
            xb = xb - offset
        if precision == "bfloat16":
            xb = xb.astype(dtype)  # one copy for the search and the residuals
        rows = xb.shape[0]
        best = other = None
        if native_bf16:
            if second:
                labels, best, other = assign_bf16(xb, center_mirror, norms=norms,
                                                  spherical=spherical, second=True)
            else:
                labels, _ = assign_bf16(xb, center_mirror, norms=norms, spherical=spherical)
        elif (method == "auto" and precision == "float32" and rows >= 128
              and k >= 4096 and 64 <= d <= 512 and _streaming_fp32_device()):
            # 64 centers per tile: keep one score and index per row in place
            # of 64 GEMM outputs. Keep the original batching, including GEMV
            # for singleton tails, whose dot reduction is different.
            if second:
                labels, best, other = streaming_tile(
                    xb.astype(mx.float32), gemm_centers, norms, spherical=spherical,
                    bm=64, bk=16, pad=4, coalesced=True, second=True,
                )
            else:
                labels, _ = streaming_tile(
                    xb.astype(mx.float32), gemm_centers, norms, spherical=spherical,
                    bm=64, bk=16, pad=4, coalesced=True,
                )
        elif method == "fused":
            parts = (k + 63) // 64
            template = [("T", dtype), ("K", k), ("D", d),
                        ("PARTS", parts), ("SPHERICAL", spherical)]
            grid = (((rows + 31) // 32) * 256, parts, 1)
            if second:
                partials = _fused_second_kernel()(
                    inputs=[xb, centers, norms], template=template, grid=grid,
                    threadgroup=(256, 1, 1), output_shapes=[(rows, parts)] * 3,
                    output_dtypes=[mx.float32, mx.float32, mx.uint32], stream=mx.gpu)
                labels, best, other = _merge_second_kernel()(
                    inputs=list(partials), template=[("PARTS", parts)],
                    grid=(rows * 32, 1, 1), threadgroup=(256, 1, 1),
                    output_shapes=[(rows,)] * 3,
                    output_dtypes=[mx.uint32, mx.float32, mx.float32], stream=mx.gpu)
            else:
                tile, merge = _fused_kernels()
                scores, indices = tile(
                    inputs=[xb, centers, norms], template=template, grid=grid,
                    threadgroup=(256, 1, 1),
                    output_shapes=[(rows, parts), (rows, parts)],
                    output_dtypes=[mx.float32, mx.uint32], stream=mx.gpu)
                labels = merge(
                    inputs=[scores, indices], template=[("PARTS", parts)],
                    grid=(rows * 32, 1, 1), threadgroup=(256, 1, 1),
                    output_shapes=[(rows,)], output_dtypes=[mx.uint32], stream=mx.gpu)[0]
        else:
            operands = xb.astype(dtype)
            if precision == "bfloat16":
                # BF16 values are exact in TF32, so MLX's accelerator GEMM on
                # M5-class GPUs still forms these products exactly.
                scores = operands.astype(mx.float32) @ ct
            else:
                # Float32 scores need binary32 products on every GPU.
                scores = matmul(operands, gemm_centers, transpose_b=True)
            template = [("SPHERICAL", spherical), ("SHORT", k <= 32)]
            if second:
                labels, best, other = _kernel("argmin_second")(
                    inputs=[scores, norms], template=template,
                    grid=(rows * 32, 1, 1), threadgroup=(256, 1, 1),
                    output_shapes=[(rows,)] * 3,
                    output_dtypes=[mx.uint32, mx.float32, mx.float32], stream=mx.gpu)
            else:
                labels = _kernel("argmin")(
                    inputs=[scores, norms], template=template,
                    grid=(rows * 32, 1, 1), threadgroup=(256, 1, 1),
                    output_shapes=[(rows,)], output_dtypes=[mx.uint32], stream=mx.gpu)[0]
        distance_centers = center_mirror if precision == "bfloat16" else centers
        distances = selected_distances(xb, distance_centers, labels, spherical=spherical)
        if not second:
            return labels, distances
        return labels, distances, (other - best) * margin_scale if margin_scale != 1.0 else other - best

    return _assign_blocks(search, x, block)


def _assign_blocks(search, x, block):
    """Results of ``search`` for blocks of rows, with at most two blocks in flight."""
    n = x.shape[0]
    if n <= block:
        return search(x)
    chunks = []
    for start in range(0, n, block):
        chunks.append(search(x[start:start + block]))
        mx.async_eval(*chunks[-1])
        if len(chunks) > 1:
            mx.eval(*chunks[-2])
    return tuple(mx.concatenate(pieces) for pieces in zip(*chunks, strict=True))


def gather_bf16(data, order):
    """Gather validated permutation rows directly into their BF16 batch.

    This preserves ``data[order].astype(bfloat16)`` without its FP32 batch
    intermediate. The caller supplies in-range nonnegative permutation indices;
    no host read or index scan is performed in the training loop. Source offsets
    use 64 bits, so a full resident input may exceed 2**32 elements.
    """
    if data.ndim != 2 or data.dtype != mx.float32 or data.shape[1] < 1:
        raise ValueError("gather data must be a float32 matrix with nonzero dimension")
    if order.ndim != 1 or order.dtype not in (mx.int32, mx.uint32):
        raise ValueError("gather order must be a 32-bit integer vector")
    b, d = order.size, data.shape[1]
    if b * d > _UINT32_MAX:
        raise ValueError("gather batch exceeds Metal uint32 indexing capacity")
    if b == 0:
        return mx.zeros((0, d), mx.bfloat16)
    return _kernel("gather_bf16")(
        inputs=[data, order], template=[("D", d)],
        grid=((b * d + 3) // 4, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(b, d)], output_dtypes=[mx.bfloat16], stream=mx.gpu)[0]


def statistics_scale(peak, rows):
    """Powers of two that map features of magnitude ``peak`` to exact integers.

    Returns the (d,) factors followed by their reciprocals. Sums of ``rows``
    scaled values stay below 2**62; the resolution is 2**-46 of the largest
    value for up to 65,536 rows and 2**-38 for 2**24 rows.
    """
    bits = min(46, 62 - (rows - 1).bit_length())
    exponent = (peak.view(mx.uint32) >> 23).astype(mx.int32)  # peak < 2**(exponent - 126)
    power = mx.clip(bits + 126 - exponent, -126, 126)
    return (((mx.concatenate([power, -power]) + 127).astype(mx.uint32)) << 23).view(mx.float32)


def batch_totals(x, labels, k, scale, offset=None):
    """Exact totals of a batch: per cluster its coordinate sums and, in the last column, its rows.

    :func:`total_values` and :func:`ema_totals` read them. ``scale`` comes from
    :func:`statistics_scale` for a bound on the magnitude of each feature;
    ``offset`` is subtracted from the rows as they are read.
    """
    n, d = x.shape
    if n > 2**24:
        raise ValueError("a statistics batch must not exceed 2**24 rows for exact float32 counts")
    if n * d > _UINT32_MAX or k * (d + 1) > _UINT32_MAX:
        raise ValueError("statistics matrix exceeds Metal kernel indexing capacity")
    if offset is None:
        offset = mx.zeros((d,), mx.float32)
    # Few clusters contend for the counters: groups of threads add up their rows first.
    grouped = k * d <= _GROUPED_TOTALS and d <= 128 and (d <= 32 or n >= 2**14)
    rows = 256 if n <= 2**16 else 1024
    width = min(d, 32)
    return _kernel("stats_grouped" if grouped else "stats")(
        inputs=[x, labels, offset, scale, mx.array([k, rows] + [0] * 6, mx.uint32)], template=[("D", d)],
        grid=(-(-n // rows) * 256, 1, 1) if grouped else (d, n, 1),
        threadgroup=(256, 1, 1) if grouped else (width, 256 // width, 1),
        output_shapes=[(2, k, d + 1)], output_dtypes=[mx.uint32], init_value=2**31, stream=mx.gpu)[0]


def total_values(totals, scale, *, counted=True):
    """Float32 ``(k, d)`` sums and ``(k,)`` last column of fixed-point ``totals``.

    ``scale`` is the one the totals were taken with. It has no entry for a
    last column that counts rows (``counted``).
    """
    _, k, columns = totals.shape
    width = min(columns, 32)
    return tuple(_kernel("values")(
        inputs=[totals, scale], template=[("D", columns - 1), ("COUNTED", counted)],
        grid=(columns, k, 1), threadgroup=(width, 256 // width, 1),
        output_shapes=[(k, columns - 1), (k,)], output_dtypes=[mx.float32] * 2, stream=mx.gpu))


def total_counts(totals):
    """Rows per cluster of :func:`batch_totals`, as float32."""
    return (totals[0, :, -1] - mx.array(2**31, mx.uint32)).astype(mx.float32)


def add_totals(sums, counts, totals, scale, weight=1.0):
    """Running float32 sums and counts plus ``weight`` times those of :func:`batch_totals`."""
    k, d = sums.shape
    width = min(d + 1, 32)
    return tuple(_kernel("add_totals")(
        inputs=[sums, counts, totals, scale, mx.array([weight], mx.float32)], template=[("D", d)],
        grid=(d + 1, k, 1), threadgroup=(width, 256 // width, 1),
        output_shapes=[(k, d), (k,)], output_dtypes=[mx.float32] * 2, stream=mx.gpu))


def batch_stats(x, labels, k, *, scale=None, offset=None):
    """Coordinate sums and row counts of every cluster, fused in Metal.

    Sums are accumulated exactly in fixed point and rounded once to float32,
    so they do not depend on the order in which GPU threads run. Without a
    ``scale`` (see :func:`batch_totals`) the batch itself is scanned.
    """
    n, d = x.shape
    if n == 0:
        return mx.zeros((k, d), mx.float32), mx.zeros((k,), mx.float32)
    if scale is None:
        peak = mx.max(mx.abs(x), axis=0).astype(mx.float32)
        scale = statistics_scale(peak if offset is None else peak + mx.abs(offset), n)
    return total_values(batch_totals(x, labels, k, scale, offset), scale)


def coordinate_reach(x, centers):
    """Bound on ``|x - center|`` for every feature, by scanning both matrices."""
    return mx.max(mx.abs(x), axis=0).astype(mx.float32) + mx.max(mx.abs(centers), axis=0)


def removal_scale(reach, rows):
    """Scale of :func:`removal_totals` for rows whose coordinates are within ``reach`` of any centroid's."""
    length = mx.sqrt(mx.sum(reach * reach))
    return statistics_scale(mx.concatenate([reach * length, (length * length)[None]]), rows)


def removal_stats(x, labels, margins, centers, axes, *, scale=None):
    """Batch statistics of cost-based revival: float32 ``(k, d)`` axis sums and ``(k,)`` costs.

    See :func:`removal_totals`. Without a ``scale`` the batch and the
    centroids are scanned.
    """
    if scale is None:
        scale = removal_scale(coordinate_reach(x, centers), max(len(x), 1))
    return total_values(removal_totals(x, labels, margins, centers, axes, scale), scale, counted=False)


def removal_totals(x, labels, margins, centers, axes, scale):
    """Batch statistics of cost-based revival, fused in Metal, in fixed point as in :func:`batch_totals`.

    For each row, with ``y = x - centers[label]`` and ``p = <y, axes[label]>``,
    adds ``p * y`` to the centroid's axis sums and the row's margin to its
    removal cost; a margin that is not finite adds nothing. ``centers`` are
    the centroids the rows were assigned to, in the coordinates of ``x``, and
    ``axes`` their float32 unit directions. ``scale`` comes from
    :func:`removal_scale`. :func:`total_values` and
    :func:`removal_update_totals` read the result.
    """
    n, d = x.shape
    k = centers.shape[0]
    if centers.shape != (k, d) or axes.shape != (k, d):
        raise ValueError("centers and axes must be matrices with one row per centroid")
    if labels.shape != (n,) or margins.shape != (n,):
        raise ValueError("labels and margins must have one entry per row")
    if n * max(d, 32) > _UINT32_MAX or n * 32 > _METAL_GRID_MAX or k * (d + 1) > _UINT32_MAX:
        raise ValueError("statistics matrix exceeds Metal kernel indexing capacity")
    if n == 0:
        return mx.full((2, k, d + 1), 2**31, mx.uint32)
    threads = _row_threads(n, d)
    return _kernel("removal_stats")(
        inputs=[x, labels, margins, centers, axes, scale], template=[("D", d), ("THREADS", threads)],
        **_row_grid(n, threads),
        output_shapes=[(2, k, d + 1)], output_dtypes=[mx.uint32], init_value=2**31, stream=mx.gpu)[0]


def removal_update(long_axis, removal, axis_sums, costs, axes, alpha):
    """EMA of the cost-based revival statistics and the unit long axes.

    ``long_axis`` and ``removal`` decay by ``1 - alpha`` and gain ``alpha``
    times the batch's ``axis_sums`` and ``costs``. Returns the new long-axis
    sums, the new removal costs, their unit directions (the previous
    direction where the sum is zero) and the lengths of the sums.
    """
    return _removal_update("removal_update", long_axis, removal, (axis_sums, costs), axes, alpha)


def removal_update_totals(long_axis, removal, totals, scale, axes, alpha):
    """:func:`removal_update` with the values of :func:`removal_totals`, in one kernel less."""
    return _removal_update("removal_update_totals", long_axis, removal, (totals, scale), axes, alpha)


def _removal_update(name, long_axis, removal, batch, axes, alpha):
    k, d = long_axis.shape
    if k * max(d, 32) > _UINT32_MAX:
        raise ValueError("centroid matrix exceeds Metal kernel indexing capacity")
    threads = _row_threads(k, d)
    return tuple(_kernel(name)(
        inputs=[long_axis, removal, *batch, axes, mx.array([alpha, 1.0 - alpha], mx.float32)],
        template=[("D", d), ("THREADS", threads)],
        **_row_grid(k, threads),
        output_shapes=[(k, d), (k,), (k, d), (k,)],
        output_dtypes=[mx.float32] * 4, stream=mx.gpu))


def lineage_route(x, labels, since, splits, centers):
    """Send each row down the later splits of its centroid.

    ``splits`` lists, for every centroid, the times at which it was split and
    the centroid that took the other half each time (:func:`split_table`). A
    row follows the splits of its centroid that are later than its entry of
    ``since``: at the first one it goes to the nearer of its centroid and the
    other half, and then follows the splits of the centroid it is at that are
    later than the one it took, until none is left. A row whose entry of
    ``since`` is no earlier than every split keeps its label. Distances are
    float32 sums of squared differences between the row as given, in the
    precision of its batch, and the two float32 ``centers`` rows; at equal
    distance the lower index wins, as in the assignment. Returns uint32
    labels.
    """
    n, d = x.shape
    k = centers.shape[0]
    if centers.shape != (k, d):
        raise ValueError("centers must be a matrix with one row per centroid")
    if labels.shape != (n,) or since.shape != (n,):
        raise ValueError("labels and since must have one entry per row")
    if labels.dtype != mx.uint32 or since.dtype != mx.int32 or centers.dtype != mx.float32:
        raise ValueError("labels must be uint32, since int32 and centers float32")
    _check_splits(splits, k)
    if n * max(d, 32) > _UINT32_MAX or k * d > _UINT32_MAX or n * 32 >= 2**31:
        raise ValueError("routing matrix exceeds Metal kernel indexing capacity")
    if n == 0:
        return mx.zeros((0,), mx.uint32)
    return _kernel("lineage_route")(
        inputs=[x, labels, since, *splits, centers, mx.array([n] + [0] * 7, mx.int32)], template=[("D", d)],
        grid=(n * 32, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(n,)], output_dtypes=[mx.uint32], stream=mx.gpu)[0]


def _check_splits(splits, k):
    offsets, times, children = splits
    if offsets.dtype != mx.uint32 or times.dtype != mx.int32 or children.dtype != mx.uint32:
        raise ValueError("splits must hold uint32 offsets, int32 times and uint32 children")
    if offsets.ndim != 1 or offsets.shape[0] < max(k + 1, 8) or times.ndim != 1 or times.shape != children.shape \
            or times.shape[0] < 8:
        raise ValueError("splits must list one offset per centroid and one more, and a time for every child")


def ema_update(centers, counts, batch_sums, batch_counts, alpha, *, decay=None):
    """Fused EMA with one thread per centroid coordinate, no host transfer."""
    return _ema("ema", centers, counts, (batch_sums, batch_counts), alpha, decay)


def ema_totals(centers, counts, totals, scale, alpha, *, decay=None):
    """:func:`ema_update` with the values of :func:`batch_totals`, in one kernel less."""
    return _ema("ema_totals", centers, counts, (totals, scale), alpha, decay)


def _ema(name, centers, counts, batch, alpha, decay):
    k, d = centers.shape
    if k * d > _UINT32_MAX:
        raise ValueError("centroid matrix exceeds Metal kernel indexing capacity")
    return tuple(_kernel(name)(
        inputs=[centers, counts, *batch, mx.array([alpha, 1.0 - alpha if decay is None else decay], mx.float32)],
        template=[("D", d), ("INDEPENDENT_DECAY", decay is not None)],
        grid=(k * d, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(k, d), (k,)], output_dtypes=[mx.float32, mx.float32], stream=mx.gpu))
