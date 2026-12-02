"""Metal sufficient statistics and a matrix-free candidate for dense ridge.

The normal-equation solver owns the accuracy decision. A binary32 candidate
can be inexpensive on a tall design while losing an important direction on
a nearly singular one. Its residual must be checked against the original
host data before accepting coefficients.
"""

from __future__ import annotations

from functools import cache

import numpy as np

from .ridge_cg_fast import DOUBLE_NARROW_HEADER, _import_array, prepare_cg

__all__ = ["ridge_cg", "ridge_cg_system", "ridge_gram", "ridge_gram_depth"]


@cache
def _narrow_kernel():
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="mlxlearn_ridge_center_double",
        input_names=["words", "offset", "weight", "features"],
        output_names=["out"],
        header=DOUBLE_NARROW_HEADER,
        source="""
            size_t i = thread_position_in_grid.x;
            int d = features[0];
            uint lo = words[2*i], hi = words[2*i+1];
            float value;
            if (CENTER) {
                int k = 2*(i % d);
                value = ridge_center(lo,hi,offset[k],offset[k+1]);
            } else {
                value = ridge_f32(lo,hi);
            }
            out[i] = WEIGHT ? value*weight[i/d] : value;
        """,
    )


def _on_device(values, offset, sqrt_weight):
    """Center before narrowing, including a nonrepresentable binary32 mean."""
    import mlx.core as mx

    values = np.asarray(values)
    if values.dtype == np.float32:
        result = _import_array(values)
        if offset is not None:
            offset = np.asarray(offset, dtype=np.float64)
            high = offset.astype(np.float32)
            low = (offset - high).astype(np.float32)
            # x - high is exact for nearby representable operands. Preserve the
            # center's remaining bits separately on designs with a large shift.
            result = (result - mx.array(high)) - mx.array(low)
    elif (values.dtype == np.float64 and values.flags.c_contiguous and values.flags.aligned
          and np.little_endian and values.size < 2**32):
        # Read the double bits on the GPU instead of scanning the full design
        # on the CPU just to cast it and then copying that temporary to Metal.
        words = _import_array(values.view(np.uint32))
        offsets = (mx.array(np.ascontiguousarray(offset, dtype=np.float64).view(np.uint32))
                   if offset is not None else mx.array([0], dtype=mx.uint32))
        weight = sqrt_weight if sqrt_weight is not None else mx.array([1], dtype=mx.float32)
        return _narrow_kernel()(
            inputs=[words, offsets, weight, mx.array([values.shape[1]], dtype=mx.int32)],
            template=[("CENTER", offset is not None), ("WEIGHT", sqrt_weight is not None)],
            grid=(values.size, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[values.shape],
            output_dtypes=[mx.float32],
            stream=mx.gpu,
        )[0]
    elif offset is None:
        result = mx.array(np.asarray(values, dtype=np.float32, order="C"))
    else:
        centered = np.empty(values.shape, dtype=np.float32)
        np.subtract(values, offset, dtype=np.float64, out=centered)
        result = mx.array(centered)
    if sqrt_weight is not None:
        result = mx.multiply(result, sqrt_weight)
    return result


def _weights(sqrt_weight):
    import mlx.core as mx

    if sqrt_weight is None:
        return None
    return mx.array(np.asarray(sqrt_weight, dtype=np.float32).reshape(-1, 1))


@cache
def _syrk_kernel():
    import mlx.core as mx

    from mlxlearn_device._binary32 import GEMM_TILE_HEADER, GEMM_TILE_SOURCE

    # The existing binary32 matrix kernel accepts both stored orientations.
    # Every lower-triangular tile writes itself and its transposed partner.
    # Only the lower triangle of a diagonal tile writes, avoiding racing stores.
    return mx.fast.metal_kernel(
        name="mlxlearn_ridge_symmetric_gram",
        input_names=["a", "shape"],
        output_names=["out"],
        header=GEMM_TILE_HEADER,
        source="""
            if (threadgroup_position_in_grid.x > threadgroup_position_in_grid.y) return;
            auto b = a;
        """ + GEMM_TILE_SOURCE + """
            device float* tile = out + size_t(threadgroup_position_in_grid.z) * M * M;
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                int r = row0 + sm + 8*i + fm;
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) {
                    int c = col0 + sn + 8*j + fn;
                    auto values = acc[i][j].thread_elements();
                    #pragma clang loop unroll(full)
                    for (int t = 0; t < 2; ++t) {
                        if (r < M && c+t <= r) {
                            tile[size_t(r)*M+c+t] = values[t];
                            if (c+t != r) tile[size_t(c+t)*M+r] = values[t];
                        }
                    }
                }
            }
        """,
    )


def _gram_layout(n, d, dual, *, block_solve=False):
    extent, depth = (n, d) if dual else (d, n)
    blocks = (extent + 63) // 64
    # A large block solve also consumes each tile on the GPU, and benefits
    # from a second wave of concurrent partials at moderate Gram widths.
    # Keep the original transfer/staging limit for direct host Grams.
    waves = 2 if block_solve and extent >= 1024 else 1
    parts = min(max(1, depth // 256), max(1, (2048 * waves) // (blocks * (blocks + 1) // 2)),
                max(1, (32 * 1024**2 * waves) // (extent * extent * 4)))
    if extent <= 256 and depth >= 32768:
        parts = min(parts, 128)
    span = ((depth + parts * 16 - 1) // (parts * 16)) * 16
    parts = (depth + span - 1) // span
    return extent, depth, blocks, span, parts


def _reduce_on_device(extent, depth):
    # For these tall, narrow products, transferring every K-slice to NumPy
    # can take longer than a full gradient pass over the training data.
    return extent <= 1024 and depth >= 32768


def ridge_gram_depth(n, d, *, dual=False):
    """Depth for a binary32 rounding budget, allowing for operand preparation.

    Applies to normal finite arithmetic. Add a separate underflow allowance
    or decline inputs outside the representable range. Each tile partial uses
    at most min(depth, span) actual products. The 32-operation allowance covers
    both operands' centering, narrowing, weighting and tile arithmetic.
    """
    extent, depth, _, span, parts = _gram_layout(n, d, dual)
    reduction = parts if _reduce_on_device(extent, depth) else 0
    return min(depth, span) + reduction + 32


def _gram_parts(x, dual, *, block_solve=False):
    import mlx.core as mx

    extent, depth, blocks, span, parts = _gram_layout(*x.shape, dual, block_solve=block_solve)
    aligned = x.shape[1] % 4 == 0
    return _syrk_kernel()(
        inputs=[x, mx.array([extent, extent, depth, span], dtype=mx.int32)],
        template=[("TA", not dual), ("TB", dual), ("VA", aligned), ("VB", aligned)],
        grid=(blocks * 128, blocks, parts),
        threadgroup=(128, 1, 1),
        output_shapes=[(parts, extent, extent)],
        output_dtypes=[mx.float32],
        stream=mx.gpu,
    )[0]


@cache
def _skinny_cross_kernel():
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="mlxlearn_ridge_skinny_cross",
        input_names=["x", "y"],
        output_names=["partial"],
        source="""
            uint j = thread_position_in_grid.x;
            uint block = threadgroup_position_in_grid.y;
            if (j >= D) return;
            float total = 0.0f;
            for (uint i = block * 128; i < min(uint(N), (block + 1) * 128u); ++i)
                total = fma(x[ulong(i)*D+j], y[i], total);
            partial[ulong(block)*D+j] = total;
        """,
    )


def _skinny_cross(x, y):
    import mlx.core as mx

    n, d = x.shape
    groups = (n + 127) // 128
    width = ((d + 31) // 32) * 32
    p = _skinny_cross_kernel()(
        inputs=[x, y],
        template=[("N", n), ("D", d)],
        grid=(width, groups, 1),
        threadgroup=(width, 1, 1),
        output_shapes=[(groups, d)],
        output_dtypes=[mx.float32],
        stream=mx.gpu,
    )[0]
    return mx.sum(p, axis=0)[:, None]


def precompiled_gram_layout(x, y):
    n, d = x.shape
    return (32768 <= n <= 262144 and 128 <= d <= 1024 and d % 8 == 0
            and y.size == n and x.flags.c_contiguous and x.flags.aligned
            and x.dtype in (np.float32, np.float64))


def precompiled_primal_gram(x, y, *, x_offset=None, y_offset=None, sqrt_weight=None):
    """Try the native split-K product before initializing the MLX runtime."""
    n, d = x.shape
    if not precompiled_gram_layout(x, y):
        return None, None
    from .ridge_aot import _runtime

    runtime = _runtime()
    if runtime is None:
        return None, None
    native, path = runtime
    if not hasattr(native, "gram"):
        return None, None

    def vector(a):
        return None if a is None else np.ascontiguousarray(a, dtype=np.float64).reshape(-1)

    span = _gram_layout(n, d, False)[3]
    out = native.gram(x, np.ascontiguousarray(y).reshape(-1), vector(x_offset),
                      vector(y_offset), vector(sqrt_weight), span, path)
    if out is None:
        return None, None
    gram, rhs = (np.frombuffer(raw, dtype=np.float32).astype(np.float64) for raw in out)
    return gram.reshape(d, d), rhs.reshape(d, 1)


def ridge_gram(X, Y=None, *, dual=False, x_offset=None, y_offset=None, sqrt_weight=None):
    """Form a symmetric Gram, and optionally the primal cross moment, on Metal.

    With offsets and square-root weights, the effective matrices are
    sqrt_weight * (X - x_offset) and sqrt_weight * (Y - y_offset). Omit the
    transforms for already-preprocessed matrices. The dual Gram is X @ X.T
    and returns no cross moment. Tall, narrow Grams reduce on the GPU;
    other partial Grams accumulate in host float64.
    """
    import mlx.core as mx

    with mx.stream(mx.gpu), np.errstate(over="ignore", invalid="ignore"):
        parts, cross, device_reduced = _device_moments(X, Y, dual, x_offset, y_offset, sqrt_weight)
        return _host_moments(parts, cross, device_reduced)


def _device_moments(X, Y, dual, x_offset, y_offset, sqrt_weight, *, block_solve=False):
    import mlx.core as mx

    from mlxlearn_device._binary32 import matmul

    weight = _weights(sqrt_weight)
    x = _on_device(X, x_offset, weight)
    extent, depth = x.shape if dual else x.shape[::-1]
    device_reduced = _reduce_on_device(extent, depth)
    parts = _gram_parts(x, dual, block_solve=block_solve)
    if device_reduced:
        # ridge_gram_depth accounts for this final binary32 reduction.
        parts = mx.sum(parts, axis=0)
    cross = None
    if Y is not None and not dual:
        y = _on_device(np.asarray(Y).reshape(len(X), -1), y_offset, weight)
        cross = (_skinny_cross(x, y) if device_reduced and extent <= 256 and y.shape[1] == 1
                 else matmul(x, y, transpose_a=True, stream=mx.gpu))
    return parts, cross, device_reduced


def _host_moments(parts, cross, device_reduced):
    import mlx.core as mx

    if cross is not None:
        mx.eval(parts, cross)
        cross = np.asarray(cross, dtype=np.float64)
    gram = (np.asarray(parts, dtype=np.float64) if device_reduced else
            np.asarray(parts).sum(axis=0, dtype=np.float64))
    return gram, cross


def ridge_block_system(X, Y, alpha, *, dual, iterations, x_offset, y_offset, sqrt_weight):
    """Retain one Gram on Metal for shifted iterations and later refinement.

    The direct solver can request the original (host-accumulated) moments if
    iteration fails its independent accuracy checks. Both paths reuse the
    already-computed Gram tiles.
    """
    import mlx.core as mx

    from .ridge_gram_fast import shifted_gram_solver

    with mx.stream(mx.gpu), np.errstate(over="ignore", invalid="ignore"):
        parts, cross, device_reduced = _device_moments(
            X, Y, dual, x_offset, y_offset, sqrt_weight, block_solve=len(alpha) >= 32)
        g = parts if device_reduced else (parts[0] if parts.shape[0] == 1 else mx.sum(parts, axis=0))
        solve = shifted_gram_solver(g, alpha, iterations)
        trace = float(mx.sum(mx.diagonal(g))) if dual else None

    def direct_moments():
        # Opposite overflowing tile sums may cancel to NaN. The solver
        # rejects nonfinite moments and recomputes them in double precision.
        with np.errstate(over="ignore", invalid="ignore"):
            return _host_moments(parts, cross, device_reduced)

    return solve, cross, trace, direct_moments


@cache
def _wide_hvp_kernel():
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="mlxlearn_ridge_wide_hvp",
        input_names=["design", "direction"],
        output_names=["parts"],
        source=r"""
            // Each threadgroup handles consecutive observations. Keep each
            // loaded feature tile in registers until its row dot is available
            // so the adjoint product needs no second pass over the design.
            uint tid = thread_position_in_threadgroup.x;
            uint group = threadgroup_position_in_grid.x;
            constexpr uint stride = THREADS;
            constexpr uint width = D / 4;
            constexpr uint tiles = (width + stride - 1) / stride;
            const device float4* rows = (const device float4*)design;
            const device float4* v = (const device float4*)direction;
            threadgroup float partial_dot[THREADS / 32];
            float4 acc[tiles];
            for (uint t = 0; t < tiles; ++t) acc[t] = 0.0f;

            for (uint r = 0; r < ROWS; ++r) {
                uint row = group * ROWS + r;
                float4 values[tiles];
                float dotp = 0.0f;
                for (uint t = 0; t < tiles; ++t) {
                    uint j = tid + t * stride;
                    values[t] = (row < N && j < width) ? rows[ulong(row)*width + j] : float4(0);
                    if (j < width) dotp += dot(values[t], v[j]);
                }
                dotp = simd_sum(dotp);
                if (tid % 32 == 0) partial_dot[tid / 32] = dotp;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float total = 0.0f;
                for (uint k = 0; k < THREADS/32; ++k) total += partial_dot[k];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint t = 0; t < tiles; ++t) acc[t] = fma(values[t], total, acc[t]);
            }
            for (uint t = 0; t < tiles; ++t) {
                uint j = tid + t * stride;
                if (j < width) ((device float4*)parts)[ulong(group)*width + j] = acc[t];
            }
        """,
    )


def _wide_hvp(design, direction, penalty):
    import mlx.core as mx

    n, d = design.shape
    threads = 128 if d <= 4096 else 256
    rows = (16 if d <= 1024 else 32) if d <= 4096 else 64
    blocks = (n + rows - 1) // rows
    parts = _wide_hvp_kernel()(
        inputs=[design, direction],
        template=[("N", n), ("D", d), ("ROWS", rows), ("THREADS", threads)],
        grid=(blocks * threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(blocks, d)],
        output_dtypes=[mx.float32],
        stream=mx.gpu,
    )[0]
    return mx.sum(parts, axis=0)[:, None] + penalty * direction


@cache
def _cg_step():
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="mlxlearn_ridge_pcg_step",
        input_names=["x", "r", "p", "hp", "precond", "rr", "threshold", "shape"],
        output_names=["x_next", "r_next", "p_next", "rr_next"],
        header="""
            inline float ridge_reduce(float v, uint lane, uint group,
                                      threadgroup float *scratch) {
                v = simd_sum(v);
                if (lane == 0) scratch[group] = v;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                v = scratch[0] + scratch[1] + scratch[2] + scratch[3]
                  + scratch[4] + scratch[5] + scratch[6] + scratch[7];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                return v;
            }
        """,
        source="""
            const uint tid = thread_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup, group = simdgroup_index_in_threadgroup;
            const int n = shape[0], targets = shape[1], target = threadgroup_position_in_grid.y;
            threadgroup float scratch[8];
            float denominator = 0;
            for (int i = tid; i < n; i += 256) {
                const size_t j = size_t(i)*targets+target;
                denominator = fma(p[j], hp[j], denominator);
            }
            denominator = ridge_reduce(denominator, lane, group, scratch);
            const float energy = rr[target];
            const bool active = energy > threshold[target] && denominator > 0;
            const float step = active ? energy/denominator : 0;
            float update = 0;
            for (int i = tid; i < n; i += 256) {
                const size_t j = size_t(i)*targets+target;
                const float residual = active ? fma(-step,hp[j],r[j]) : r[j];
                x_next[j] = active ? fma(step,p[j],x[j]) : x[j];
                r_next[j] = residual;
                p_next[j] = residual*precond[j];
                update = fma(residual,p_next[j],update);
            }
            update = ridge_reduce(update, lane, group, scratch);
            if (tid == 0) rr_next[target] = active ? update : 0;
            const float beta = active ? update/energy : 0;
            for (int i = tid; i < n; i += 256) {
                const size_t j = size_t(i)*targets+target;
                p_next[j] = active ? fma(beta,p[j],p_next[j]) : 0;
            }
        """,
    )


def _cg_iterations(rhs, inv_diagonal, apply, iterations):
    import mlx.core as mx

    size, targets = rhs.shape
    shape = mx.array([size, targets], dtype=mx.int32)
    direction = rhs * inv_diagonal
    energy = mx.sum(rhs * direction, axis=0)
    threshold = energy * 1e-15
    solution = mx.zeros_like(rhs)
    residual = rhs
    for _ in range(iterations):
        product = apply(direction)
        solution, residual, direction, energy = _cg_step()(
            inputs=[solution, residual, direction, product, inv_diagonal, energy, threshold, shape],
            grid=(256, targets, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[rhs.shape, rhs.shape, rhs.shape, (targets,)],
            output_dtypes=[mx.float32] * 4,
            stream=mx.gpu,
        )
    return solution


def _nystrom_basis(x, rank, shift):
    """Approximate the dominant eigenspace of X.T @ X by a row-driven sketch."""
    import mlx.core as mx
    from scipy import linalg

    from mlxlearn_device._binary32 import matmul

    def whiten(gram, cutoff):
        gram = np.asarray(gram, dtype=np.float64)
        if not np.isfinite(gram).all():
            return None, None
        eig, vectors = linalg.eigh(gram, check_finite=False)
        keep = eig > max(0.0, cutoff * eig[-1])
        if not np.any(keep):
            return None, None
        eig = eig[keep]
        return mx.array((vectors[:, keep] / np.sqrt(eig)).astype(np.float32)), eig

    indices = np.random.default_rng(7301).choice(x.shape[0], rank, replace=False)
    omega = mx.take(x, mx.array(indices.astype(np.int32)), axis=0)
    projected = matmul(x, omega, transpose_b=True)
    normal = matmul(x, projected, transpose_a=True)
    try:
        rotation, _ = whiten(matmul(projected, projected, transpose_a=True), 1e-6)
        if rotation is None:
            return None
        h = matmul(normal, rotation)
        rotation, eig = whiten(matmul(h, h, transpose_a=True), 1e-8)
    except linalg.LinAlgError:
        return None
    if rotation is None:
        return None
    # I - B B.T approximates the shifted inverse up to a constant.
    # Matching the trailing retained eigenvalue avoids damping its neighbors.
    scale = np.sqrt((eig - eig[0]) / (eig + shift))
    return matmul(h, rotation) * mx.array(scale.astype(np.float32))


def _sketched_iterations(rhs, basis, apply, iterations):
    import mlx.core as mx

    def precondition(r):
        return r - basis @ (basis.T @ r)

    solution = mx.zeros_like(rhs)
    residual = rhs
    direction = precondition(residual)
    energy = mx.sum(direction * residual)
    threshold = energy * 1e-15
    for _ in range(iterations):
        product = apply(direction)
        denominator = mx.sum(product * direction)
        active = (energy > threshold) & (denominator > 0)
        step = mx.where(active, energy / denominator, 0)
        solution = solution + step * direction
        residual = residual - step * product
        p = precondition(residual)
        updated = mx.sum(p * residual)
        beta = mx.where(active, updated / energy, 0)
        direction = mx.where(active, p + beta * direction, 0)
        energy = mx.where(active, updated, 0)
    return solution


def _cg_system(X, Y, penalties, dual, x_offset, y_offset, sqrt_weight, iterations,
               to_features, sketch_rank=0):
    import mlx.core as mx

    from mlxlearn_device._binary32 import matmul
    from mlxlearn_device._hessian_vector import _fused_hvp

    with mx.stream(mx.gpu), np.errstate(over="ignore", invalid="ignore"):
        weight = _weights(sqrt_weight)
        y = _on_device(np.asarray(Y).reshape(len(X), -1), y_offset, weight)
        prepared = prepare_cg(np.asarray(X), y, x_offset, weight, dual)
        if prepared is None:
            x = _on_device(X, x_offset, weight)
            rhs = y if dual else matmul(x, y, transpose_a=True, stream=mx.gpu)
            unshifted = mx.sum(mx.square(x), axis=1 if dual else 0)
        else:
            design, unshifted, rhs = prepared
            x = design.T if dual else design
        penalty = mx.array(np.asarray(penalties, dtype=np.float32).reshape(1, -1))
        trace = mx.sum(unshifted)
        diagonal = unshifted[:, None] + penalty
        inv_diagonal = mx.broadcast_to(mx.where(diagonal > 0, 1 / diagonal, 0), rhs.shape)
        size, targets = rhs.shape
        if targets == 1 and 512 <= size <= 16384 and size % 4 == 0:
            design = mx.contiguous(x.T if dual else x)

            def apply(direction):
                return _wide_hvp(design, direction, penalty)
        elif targets == 1 and size <= 4096:
            # The logistic one-pass Hessian kernel reduces X_i (X_i p)
            # directly from registers after each row dot. Unit curvature
            # specializes that operator to the ridge normal equations.
            design = mx.contiguous(x.T if dual else x)
            curvature = mx.ones((design.shape[0],), dtype=mx.float32)
            regularizer = mx.broadcast_to(penalty.reshape(-1), (size,))

            def apply(direction):
                return _fused_hvp(design, curvature, direction.reshape(-1), regularizer)[:, None]
        else:
            def apply(direction):
                projection = matmul(x, direction, transpose_a=dual, stream=mx.gpu)
                return matmul(x, projection, transpose_a=not dual, stream=mx.gpu) + penalty * direction

        basis = None
        if sketch_rank and not dual and targets == 1:
            rank = min(sketch_rank, *x.shape)
            basis = _nystrom_basis(x, rank, float(np.asarray(penalties).ravel()[0]))

        def solve_device(v, steps):
            if basis is not None:
                return _sketched_iterations(v, basis, apply, steps)
            return _cg_iterations(v, inv_diagonal, apply, steps)

        scale = mx.max(mx.abs(rhs), axis=0)
        rhs = rhs / mx.where(scale > 0, scale, 1)
        solution = solve_device(rhs, iterations) * scale
        if dual and to_features:
            solution = matmul(x, solution, transpose_a=True, stream=mx.gpu)
        mx.eval(solution, trace)
        result = np.asarray(solution, dtype=np.float64)
    if not np.isfinite(result).all():
        return None, None

    def solve_rhs(residual, *, iterations=iterations):
        # Residuals come from the original higher precision equations.
        # Normalize *before* converting so small corrections remain resolvable.
        residual = np.asarray(residual, dtype=np.float64).reshape(size, targets)
        scale = np.max(np.abs(residual), axis=0)
        with mx.stream(mx.gpu):
            normalized = mx.array((residual / np.where(scale > 0, scale, 1)).astype(np.float32))
            correction = solve_device(normalized, iterations)
            correction = np.asarray(correction, dtype=np.float64) * scale
        return correction if np.isfinite(correction).all() else None

    if sketch_rank:
        solve_rhs.initial_scale = np.asarray(scale, dtype=np.float64)
    solve_rhs.gram_trace = float(trace)
    return result, solve_rhs


def ridge_cg_system(X, Y, penalties, *, dual=False, x_offset=None, y_offset=None,
                    sqrt_weight=None, iterations=12, sketch_rank=0, runtime_ready=None):
    """Return (system coordinates, reusable inverse operation) or (None, None).

    The solve routine accepts a fresh RHS and an optional iteration budget.
    It reuses the resident design and diagonal preconditioner. All coordinates
    have shape (n_features, targets) for primal and (n_samples, targets) for
    dual systems. For dual refinement, project accepted coordinates back into
    feature space using the original high-precision design.
    """
    from .ridge_aot import single_system

    options = {"sketch_rank": sketch_rank} if sketch_rank else {}
    system = single_system(X, Y, penalties, dual, x_offset, y_offset, sqrt_weight, iterations, **options)
    if system is not None:
        return system
    if runtime_ready is not None and not runtime_ready():
        return None, None
    return _cg_system(X, Y, penalties, dual, x_offset, y_offset, sqrt_weight, iterations,
                      False, sketch_rank)


def ridge_cg(X, Y, penalties, *, dual=False, x_offset=None, y_offset=None,
             sqrt_weight=None, iterations=12):
    """Return approximate feature-major coefficients, forming no dense Gram."""
    coef, _ = _cg_system(X, Y, penalties, dual, x_offset, y_offset, sqrt_weight, iterations, True)
    return coef
