"""Fused design preparation for single-target Ridge CG on Apple GPUs."""

from functools import cache

import numpy as np


def _import_array(values):
    import mlx.core as mx

    # DLPack lets MLX borrow compatible unified memory. NumPy cannot export
    # a read-only allocation, and older supported MLX versions lack this API.
    if (hasattr(mx, "from_dlpack") and values.flags.writeable
            and values.flags.c_contiguous and values.flags.aligned):
        return mx.from_dlpack(values)
    # MLX rejects DLPack arrays with negative strides. Normalize the layout
    # for the copying path as well as for fused kernels requiring row order.
    return mx.array(np.ascontiguousarray(values))


DOUBLE_NARROW_HEADER = """
    // Decode an IEEE binary64 value from its little-endian words.
    // The common normal-range conversion rounds to nearest, ties even.
    inline float ridge_f32(uint lo, uint hi) {
        uint ex = (hi >> 20) & 2047u;
        uint sign = hi & 0x80000000u;
        if (ex >= 897u && ex <= 1150u) {
            uint keep = ((hi & 0xfffffu) << 3) | (lo >> 29);
            uint tail = lo & 0x1fffffffu;
            uint round = (tail > 0x10000000u ||
                          (tail == 0x10000000u && (keep & 1u)));
            return as_type<float>(sign | (((ex-896u) << 23) + keep + round));
        }
        if (ex == 2047u) return as_type<float>(sign | 0x7f800000u |
            (((hi & 0xfffffu) | lo) ? 0x00400000u : 0u));
        ulong m = (ulong(hi & 0xfffffu) << 32) | lo;
        if (ex) m |= 1ul << 52;
        return ldexp(sign ? -float(m) : float(m), int(max(1u,ex))-1075);
    }
    inline float ridge_center(uint xl, uint xh, uint ml, uint mh) {
        int ex = int((xh >> 20) & 2047u);
        int em = int((mh >> 20) & 2047u);
        int xe = max(1, ex), me = max(1, em);
        // Subtract overlapping significands before conversion. This is
        // exact through 54 bits when subtracting nearly equal doubles.
        if (ex < 2047 && em < 2047 && ((xh ^ mh) >> 31) == 0 &&
            abs(xe-me) <= 1) {
            ulong a = (ulong(xh & 0xfffffu) << 32) | xl;
            ulong b = (ulong(mh & 0xfffffu) << 32) | ml;
            if (ex) a |= 1ul << 52;
            if (em) b |= 1ul << 52;
            int e = min(xe, me);
            long delta = long(a << (xe-e)) - long(b << (me-e));
            return ldexp(float((xh >> 31) ? -delta : delta), e-1075);
        }
        return ridge_f32(xl, xh) - ridge_f32(ml, mh);
    }
"""


_PREPARE_HEADER = DOUBLE_NARROW_HEADER + """
    template <bool Wide, bool Center, typename T>
    inline float ridge_unpack(const device T* data, size_t index, uint off_lo, uint off_hi) {
        if constexpr (Wide) {
            const device uint* words = (const device uint*)data;
            uint lo = words[2*index], hi = words[2*index+1];
            if constexpr (Center) return ridge_center(lo, hi, off_lo, off_hi);
            return ridge_f32(lo, hi);
        } else {
            float value = ((const device float*)data)[index];
            if constexpr (Center) {
                float high = as_type<float>(off_lo), low = as_type<float>(off_hi);
                return (value - high) - low;
            }
            return value;
        }
    }
"""


@cache
def _prepare_kernel(dual):
    from mlxlearn_device._mlx_release import metal_kernel

    # Primal: a lane owns a feature through a row panel; the same register
    # feeds the resident design, Jacobi diagonal, and right-hand side.
    primal_source = """
        const uint j = thread_position_in_grid.x, block = threadgroup_position_in_grid.y;
        if (j >= D) return;
        const uint n = data_shape[0], blocks = threadgroups_per_grid.y;
        const uint lo = CENTER ? mean[2*j] : 0u, hi = CENTER ? mean[2*j+1] : 0u;
        float diag = 0, rhs = 0;
        for (uint row = block*ROWS; row < min(n, (block+1)*ROWS); ++row) {
            size_t offset = size_t(row)*D + j;
            float val = ridge_unpack<WIDE,CENTER>(data, offset, lo, hi);
            if (WEIGHTED) val *= weight[row];
            if (STORE) design[offset] = val;
            diag = fma(val, val, diag);
            rhs = fma(val, target[row], rhs);
        }
        partial[size_t(block)*D+j] = diag;
        partial[(size_t(blocks)+block)*D+j] = rhs;
    """
    # Dual: transpose a 32-by-64 tile through padded shared memory. Each
    # observation has its squared norm reduced in its own SIMD group, so
    # preparing a fit never needs a row-major copy of the device design.
    dual_source = """
        const uint n = data_shape[0];
        uint tid = thread_position_in_threadgroup.x, lane = tid % 32, simd = tid / 32;
        uint row0 = 32 * threadgroup_position_in_grid.y;
        uint col0 = 64 * threadgroup_position_in_grid.x;
        threadgroup float tile[32][65];
        for (uint i = simd; i < 32; i += 8) {
            uint row = row0+i;
            float norm = 0;
            for (uint h = 0; h < 2; ++h) {
                uint c = lane+h*32, col = col0+c;
                float val = 0;
                if (row < n && col < D) {
                    uint lo = CENTER ? mean[2*col] : 0u, hi = CENTER ? mean[2*col+1] : 0u;
                    val = ridge_unpack<WIDE,CENTER>(data, size_t(row)*D+col, lo, hi);
                    if (WEIGHTED) val *= weight[row];
                }
                tile[i][c] = val;
                norm = fma(val,val,norm);
            }
            norm = simd_sum(norm);
            if (lane == 0 && row < n) partial[size_t(col0/64)*n+row] = norm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint row = row0+lane;
        for (uint j = simd; j < 64; j += 8) {
            uint col = col0+j;
            if (col < D && row < n) design[size_t(col)*n+row] = tile[lane][j];
        }
    """
    return metal_kernel(
        name="mlxlearn_ridge_pack_dual" if dual else "mlxlearn_ridge_pack_primal",
        input_names=["data", "mean", "weight", "target"],
        output_names=["design", "partial"],
        header=_PREPARE_HEADER,
        source=dual_source if dual else primal_source,
    )


def prepare_cg(X, y, x_offset, weight, dual):
    """Build the observation-contiguous HVP design and initial statistics in one pass."""
    import mlx.core as mx

    n, d = X.shape
    if (y.shape[1] != 1 or X.dtype not in (np.float32, np.float64) or not np.little_endian
            or not X.flags.c_contiguous or not X.flags.aligned or X.size >= 2**32
            or min(n, d) < 256 or min(n, d) > 16384 or X.size < 1 << 20):
        return None
    wide = X.dtype == np.float64
    data = _import_array(X.view(np.uint32) if wide else X)
    if x_offset is None:
        mean = mx.array([0], dtype=mx.uint32)
    elif wide:
        mean = mx.array(np.ascontiguousarray(x_offset, dtype=np.float64).view(np.uint32))
    else:
        offset = np.asarray(x_offset, dtype=np.float64)
        high = offset.astype(np.float32)
        pair = np.column_stack((high, (offset-high).astype(np.float32)))
        mean = mx.array(pair.view(np.uint32))
    has_weight = weight is not None
    if not has_weight:
        weight = mx.array([1], dtype=mx.float32)
    template = [("D", d), ("WIDE", wide), ("CENTER", x_offset is not None),
                ("WEIGHTED", has_weight)]
    if dual:
        blocks = (d+63)//64
        grid, group = (blocks*256, (n+31)//32, 1), (256, 1, 1)
        shapes = [(d,n), (blocks,n)]
    else:
        rows = 64
        blocks = (n+rows-1)//rows
        # With no transforms, retain the original float32 Metal buffer. This
        # pass forms only the moments and has no design-sized output.
        store_design = wide or x_offset is not None or has_weight
        template += [("ROWS", rows), ("STORE", store_design)]
        grid, group = (((d+127)//128)*128, blocks, 1), (128, 1, 1)
        shapes = [(n,d) if store_design else (1,), (2,blocks,d)]
    design, partial = _prepare_kernel(dual)(
        inputs=[data, mean, weight, y],
        template=template,
        grid=grid,
        threadgroup=group,
        output_shapes=shapes,
        output_dtypes=[mx.float32, mx.float32],
        stream=mx.gpu,
    )
    if dual:
        return design, mx.sum(partial, axis=0), y
    moments = mx.sum(partial, axis=1)
    return design if store_design else data, moments[0], moments[1, :, None]
