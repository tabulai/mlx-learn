"""Metal screens for k-means++ seeding.

Each k-means++ step compares every row with a few candidate centers, but only
rows nearer to a candidate than to their current center change anything. The
screens prove most (candidate, row) pairs unchanged in float32 and evaluate the
others in double-float arithmetic. Only pairs whose reference value that cannot
settle are left for the host's float64 arithmetic.

:func:`candidate_screen` reads every row. :func:`projected_screen` first
bounds each distance from below in a low-dimensional image of the rows and
reads full rows only for the pairs that bound cannot settle.
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

from mlxlearn_device._mlx_release import metal_kernel

# A pair is proved unchanged when
#
#     s - slack >= high,    slack = s*e1 + (|x|^2 + |c|^2)*e2 + tiny,
#
# where ``s`` is the float32 sum of squared differences and ``high`` an upper
# bound of the row's closest distance. ``e1`` bounds the relative error of
# ``s``: the terms are nonnegative, each a rounded square of a rounded
# difference followed by at most D rounded additions, so the error is below
# (D + 3) * 2^-24; the bound doubles that with a margin for the slack
# arithmetic itself. ``e2`` bounds the error of the host's float64 expansion
# |x|^2 - 2 x.c + |c|^2, at most 2 (D + 2) 2^-53 (|x|^2 + |c|^2), doubled; the
# norm inputs are upper bounds. ``tiny`` covers products lost to underflow.
# Other pairs are summed again as double-float numbers (``kpp_bracket``), which
# brackets the reference's float32 distance, nearly always by equal ends.
_HEADER = r"""
inline float kpp_expansion(uint D) { return float(4 * (D + 2)) * 0x1p-53f; }
inline float kpp_tiny(uint D) { return float(4 * (D + 16)) * FLT_MIN; }
inline float kpp_slack(float s, float norms, uint D) {
    return s * (float(2 * (D + 16)) * 0x1p-24f) + norms * kpp_expansion(D) + kpp_tiny(D);
}
// The sum over LANES neighboring threads; all of them get the same bits.
template <uint LANES>
inline float kpp_total(float s) {
    for (ushort step = LANES / 2; step > 0; step /= 2) s += simd_shuffle_xor(s, step);
    return s;
}
inline float4 kpp_load(const device float* p) { return float4(*(const device packed_float4*)p); }

// Adds the squares of four differences a - b to four double-float sums.
// Every step below is an error-free transformation except the products of
// low parts, so each term and each addition errs by less than 2^-44 of the sum.
inline void kpp_accumulate(float4 a, float4 b, thread float4& high, thread float4& low) {
    const float4 h = a - b, bb = h - a;
    const float4 l = (a - (h - bb)) - (b + bb);
    const float4 p = h * h;
    const float4 e = fma(h, h, -p) + 2.0f * h * l;
    const float4 s = high + p, v = s - high;
    const float4 r = low + (((high - (s - v)) + (p - v)) + e);
    high = s + r;
    low = r - (high - s);
}
// Sum of two double-float numbers, normalized.
inline float2 kpp_add(float2 a, float2 b) {
    const float s = a.x + b.x, v = s - a.x;
    const float r = ((a.x - (s - v)) + (b.x - v)) + a.y + b.y;
    const float x = s + r;
    return float2(x, r - (x - s));
}
// Bounds of the reference's float32 distance between two rows. They are equal
// unless a rounding boundary lies within the error of the double-float sum and
// of the reference's float64 expansion. LANES neighboring threads of a SIMD group
// share the features, four at a time, and all return the same bounds.
template <uint LANES>
inline float2 kpp_bracket(const device float* row, const device float* other, float norms, uint D, ushort thread_id) {
    float4 high = float4(0.0f), low = float4(0.0f);
    const ushort lane = thread_id % LANES;
    uint f = 4 * lane;
    for (; f + 4 <= D; f += 4 * LANES) kpp_accumulate(kpp_load(row + f), kpp_load(other + f), high, low);
    if (f < D) {
        float4 a = float4(0.0f), b = float4(0.0f);
        for (uint j = 0; f + j < D; ++j) { a[j] = row[f + j]; b[j] = other[f + j]; }
        kpp_accumulate(a, b, high, low);
    }
    float2 sum = kpp_add(kpp_add(float2(high.x, low.x), float2(high.y, low.y)),
                         kpp_add(float2(high.z, low.z), float2(high.w, low.w)));
    for (ushort step = LANES / 2; step > 0; step /= 2) sum = kpp_add(sum, simd_shuffle_xor(sum, step));
    if (LANES > 1) sum = simd_shuffle(sum, ushort(thread_id - lane));
    const float error = sum.x * (float(D + 16) * 0x1p-44f) + norms * kpp_expansion(D) + kpp_tiny(D);
    return float2(sum.x + (sum.y - error), sum.x + (sum.y + error));
}
"""

# One thread per row, or eight for a wide one, accumulate the direct differences
# to every candidate, so the input is read once per step. Unproved
# pairs store their bracket, capped by the row's bounds. If its ends differ, the
# pair is open and sets the candidate's bit in the row's mask; ``touched`` flags
# rows with any open pair, as bytes NumPy scans quickly.
_SCREEN = r"""
    const uint N = shape[0], D = shape[1];
    const uint i = thread_position_in_grid.x / LANES;
    if (i >= N) return;
    const uint lane = thread_index_in_simdgroup % LANES;
    const device float* row = x + size_t(i) * D;
    float4 wide[T];
    float narrow[T];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < T; ++t) { wide[t] = float4(0.0f); narrow[t] = 0.0f; }
    uint f = 4 * lane;
    for (; f + 4 <= D; f += 4 * LANES) {
        const float4 value = kpp_load(row + f);
        #pragma clang loop unroll(full)
        for (uint t = 0; t < T; ++t) {
            const float4 delta = value - kpp_load(x + size_t(ids[t]) * D + f);
            wide[t] += delta * delta;
        }
    }
    for (; f < D; ++f) {
        #pragma clang loop unroll(full)
        for (uint t = 0; t < T; ++t) {
            const float delta = row[f] - x[size_t(ids[t]) * D + f];
            narrow[t] += delta * delta;
        }
    }
    const float below = low[i], above = high[i];
    uint open = 0;
    #pragma clang loop unroll(full)
    for (uint t = 0; t < T; ++t) {
        const float s = kpp_total<LANES>((wide[t].x + wide[t].y) + (wide[t].z + wide[t].w) + narrow[t]);
        const float slack = kpp_slack(s, norms[i] + norms[ids[t]], D);
        bool unchanged = s - slack >= above, settled = unchanged;
        float2 bracket = float2(0.0f);
        if (!unchanged) {
            bracket = kpp_bracket<LANES>(row, x + size_t(ids[t]) * D, norms[i] + norms[ids[t]], D,
                                         thread_index_in_simdgroup);
            unchanged = bracket.x >= above;
            settled = unchanged || bracket.x == bracket.y;
        }
        open |= settled ? 0u : (1u << t);
        if (lane > 0) continue;
        const size_t at = size_t(t) * N + i;
        table[at] = unchanged ? below : min(below, max(bracket.x, 0.0f));
        table[size_t(T) * N + at] = unchanged ? above : min(above, bracket.y);
    }
    if (lane > 0) return;
    mask[i] = open;
    touched[i] = open != 0u;
"""

# The projected rows z are float32 images of the rows under a linear map of
# spectral norm at most sigma, each within eps of its exact image. Then
#
#     |x - c| >= (|z_x - z_c| - eps_x - eps_c) / sigma,
#
# and the reference leaves the row unchanged when |x - c|^2 >= limit, with
# limit = high + (|x|^2 + |c|^2)*e2 + tiny as above. The first test compares
# the float32 sum q of squared image differences, reduced by its own relative
# error, with (sqrt(limit)*(1 + 2^-19) + eps_x + eps_c)^2. The factor on the
# root covers its rounding and sigma, which the host keeps below 1 + 2^-22.
#
# Pairs that fail it need the full rows. Each thread group of G rows packs its
# failed pairs into one list, shares them out evenly among teams of eight
# threads, and settles them as the dense screen does, storing their table
# entries. A
# group's work thus follows its number of failed pairs: with none left, only
# the images are read, and with all of them the kernel does the dense screen's
# work.
_PROJECTED = r"""
    const uint N = shape[0], D = shape[1], M = shape[2];
    const uint tid = thread_index_in_threadgroup;
    const uint first = threadgroup_position_in_grid.x * G;
    const uint i = first + tid;
    const bool valid = i < N;
    threadgroup ushort counts[G];
    threadgroup ushort list[G * T];
    threadgroup uchar verdict[G * T];
    uint failed = 0;
    if (valid) {
        const device float* row = z + size_t(i) * M;
        float4 sums[T];
        float largest = 0.0f;
        #pragma clang loop unroll(full)
        for (uint t = 0; t < T; ++t) {
            sums[t] = float4(0.0f);
            largest = max(largest, norms[ids[t]]);
        }
        for (uint f = 0; f < M; f += 4) {
            const float4 value = kpp_load(row + f);
            #pragma clang loop unroll(full)
            for (uint t = 0; t < T; ++t) {
                const float4 delta = value - kpp_load(z + size_t(ids[t]) * M + f);
                sums[t] += delta * delta;
            }
        }
        const float limit = high[i] + (norms[i] + largest) * kpp_expansion(D) + kpp_tiny(D);
        const float reach = sqrt(limit) * (1.0f + 0x1p-19f) + eps[i];
        const float shrink = 1.0f - float(2 * (M + 16)) * 0x1p-24f;
        #pragma clang loop unroll(full)
        for (uint t = 0; t < T; ++t) {
            const float q = ((sums[t].x + sums[t].y) + (sums[t].z + sums[t].w)) * shrink;
            const float bound = (reach + eps[ids[t]]) * (1.0f + 0x1p-21f);
            failed |= q >= bound * bound ? 0u : (1u << t);
        }
    }
    counts[tid] = ushort(popcount(failed));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint offset = 0, total = 0;
    for (uint u = 0; u < G; ++u) {
        const uint c = counts[u];
        offset += u < tid ? c : 0u;
        total += c;
    }
    if (tid == 0) settled[threadgroup_position_in_grid.x] = total;
    uint at = offset;
    for (uint t = 0; t < T; ++t)
        if ((failed >> t) & 1u) list[at++] = ushort((tid << 5) | t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint lane = thread_index_in_simdgroup % LANES;
    for (uint p = (simdgroup_index_in_threadgroup * 32 + thread_index_in_simdgroup) / LANES; p < total; p += G / LANES) {
        const uint pair = list[p];
        const uint r = first + (pair >> 5), t = pair & 31u;
        const device float* row = x + size_t(r) * D;
        const device float* other = x + size_t(ids[t]) * D;
        float4 wide = float4(0.0f), second = float4(0.0f);
        uint f = 8 * lane;
        for (; f + 8 <= D; f += 8 * LANES) {
            const float4 a = kpp_load(row + f) - kpp_load(other + f);
            const float4 b = kpp_load(row + f + 4) - kpp_load(other + f + 4);
            wide += a * a;
            second += b * b;
        }
        float narrow = 0.0f;
        for (; f < D; ++f) {
            const float delta = row[f] - other[f];
            narrow += delta * delta;
        }
        wide += second;
        const float s = kpp_total<LANES>((wide.x + wide.y) + (wide.z + wide.w) + narrow);
        const float slack = kpp_slack(s, norms[r] + norms[ids[t]], D);
        const float below = low[r], above = high[r];
        bool unchanged = s - slack >= above, settled = unchanged;
        float2 bracket = float2(0.0f);
        if (!unchanged) {
            bracket = kpp_bracket<LANES>(row, other, norms[r] + norms[ids[t]], D, thread_index_in_simdgroup);
            unchanged = bracket.x >= above;
            settled = unchanged || bracket.x == bracket.y;
        }
        if (lane > 0) continue;
        const size_t entry = size_t(t) * N + r;
        table[entry] = unchanged ? below : min(below, max(bracket.x, 0.0f));
        table[size_t(T) * N + entry] = unchanged ? above : min(above, bracket.y);
        verdict[p] = settled ? uchar(0) : uchar(1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!valid) return;
    const float below = low[i], above = high[i];
    uint open = 0;
    at = offset;
    #pragma clang loop unroll(full)
    for (uint t = 0; t < T; ++t) {
        if ((failed >> t) & 1u) {
            // Settled above, by the threads that also stored its table entries.
            open |= verdict[at++] == uchar(0) ? 0u : (1u << t);
        } else {
            const size_t entry = size_t(t) * N + i;
            table[entry] = below;
            table[size_t(T) * N + entry] = above;
        }
    }
    mask[i] = open;
    touched[i] = open != 0u;
"""

_GROUP = 256


@lru_cache(None)
def _kernel(name):
    if name == "screen":
        return metal_kernel(
            name="kmeans_plusplus_screen_df", input_names=["x", "low", "high", "norms", "ids", "shape"],
            output_names=["table", "mask", "touched"], source=_SCREEN, header=_HEADER)
    if name == "projected":
        return metal_kernel(
            name="kmeans_plusplus_projected_df",
            input_names=["x", "z", "eps", "low", "high", "norms", "ids", "shape"],
            output_names=["table", "mask", "touched", "settled"], source=_PROJECTED,
            header=_HEADER)
    raise ValueError(name)


def screen_supported(n, d, trials):
    """Whether the screens cover this problem."""
    # Inputs shorter than eight elements are bound in another address space.
    return n >= 8 and trials <= 32 and n <= 2**32 - 1


def candidate_ids(ids):
    """Candidate row indices as the screens read them: uint32, at least eight."""
    padded = [int(i) for i in ids] + [0] * max(0, 8 - len(ids))
    return mx.array(padded, mx.uint32)


def _shape(*values):
    return mx.array([*values, *([0] * (8 - len(values)))], mx.uint32)


def candidate_screen(x, low, high, norms, ids, trials):
    """Screen every (candidate, row) pair against the row's closest distance.

    ``x`` is the resident (n, d) float32 input and ``ids`` the ``trials``
    candidates' row indices from :func:`candidate_ids`. ``low`` and ``high``
    bound each row's squared distance to its nearest chosen center, and
    ``norms`` are upper bounds of the squared row norms.

    Returns ``table`` (2, trials, n), ``mask`` (n,) and ``touched`` (n,).
    ``table[0, t, i]`` and ``table[1, t, i]`` bound row ``i``'s closest
    distance once candidate ``t`` is added. Where the candidate provably
    leaves the row unchanged they are ``low[i]`` and ``high[i]``; otherwise
    they bracket the smaller of the row's bounds and the reference's float32
    distance to the candidate. Bit ``t`` of ``mask[i]`` is set where that
    distance is not settled, so that the host has to evaluate it.
    ``touched[i]`` is 1 where ``mask[i]`` is nonzero.
    """
    n, d = x.shape
    # A thread per row leaves most of the GPU idle when rows are few and wide.
    # Lanes read the candidates more often, which costs more with many rows.
    lanes = 8 if d >= 64 and n * trials <= 3000 * d else 1
    return _kernel("screen")(
        inputs=[x, low, high, norms, ids, _shape(n, d)], template=[("T", trials), ("LANES", lanes)],
        grid=(-(-n * lanes // 64) * 64, 1, 1), threadgroup=(64, 1, 1),
        output_shapes=[(2, trials, n), (n,), (n,)],
        output_dtypes=[mx.float32, mx.uint32, mx.uint8], stream=mx.gpu)


def projected_screen(x, z, eps, low, high, norms, ids, trials):
    """Screen as :func:`candidate_screen`, reading full rows only where needed.

    ``z`` (n, m) holds float32 images of the rows under a linear map whose
    spectral norm is at most 1 + 2^-22, and ``eps`` (n,) bounds each image's
    distance from its exact value; ``m`` is a multiple of four. The first
    three outputs have the meaning of :func:`candidate_screen`'s: a pair is
    left open only if the full rows cannot settle it either. The fourth,
    ``settled``, counts per thread group the pairs that needed the full rows.
    """
    n, d = x.shape
    groups = -(-n // _GROUP)
    return _kernel("projected")(
        inputs=[x, z, eps, low, high, norms, ids, _shape(n, d, z.shape[1])],
        template=[("T", trials), ("G", _GROUP), ("LANES", 8)],
        grid=(groups * _GROUP, 1, 1), threadgroup=(_GROUP, 1, 1),
        output_shapes=[(2, trials, n), (n,), (n,), (groups,)],
        output_dtypes=[mx.float32, mx.uint32, mx.uint8, mx.uint32], stream=mx.gpu)
