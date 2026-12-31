"""Batched shifted Ridge systems on a shared, GPU-resident binary32 Gram."""

from functools import cache

import numpy as np

from .._common.device import use_device


@cache
def _shifted_step():
    from mlxlearn_device._mlx_release import metal_kernel

    return metal_kernel(
        name="mlxlearn_ridge_shifted_gram_step",
        input_names=["x", "r", "p", "gp", "invdiag", "shifts", "rr", "stop", "size"],
        output_names=["x_next", "r_next", "p_next", "rr_next"],
        header="""
            inline float block_sum(float value, uint tid, threadgroup float *scratch) {
                value = simd_sum(value);
                if ((tid & 31u) == 0) scratch[tid / 32] = value;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                value = scratch[0] + scratch[1] + scratch[2] + scratch[3]
                      + scratch[4] + scratch[5] + scratch[6] + scratch[7];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                return value;
            }
        """,
        source="""
            // One contiguous row of all state arrays belongs to one target.
            // Fuse its diagonal shift, curvature reduction, solution update,
            // residual, Jacobi preconditioner and direction recurrence.
            const uint tid = thread_index_in_threadgroup;
            const uint target = threadgroup_position_in_grid.x;
            const uint n = size[0];
            const size_t begin = size_t(target) * n;
            const float alpha = shifts[target];
            threadgroup float scratch[8];
            float pap = 0;
            for (uint j = tid; j < n; j += 256) {
                size_t i = begin+j;
                pap = fma(p[i], fma(alpha, p[i], gp[i]), pap);
            }
            pap = block_sum(pap, tid, scratch);
            const bool active = rr[target] > stop[target] && pap > 0;
            const float step = active ? rr[target]/pap : 0;
            float rho = 0;
            for (uint j = tid; j < n; j += 256) {
                size_t i = begin+j;
                float residual = active ? fma(-step, fma(alpha, p[i], gp[i]), r[i]) : r[i];
                x_next[i] = active ? fma(step, p[i], x[i]) : x[i];
                r_next[i] = residual;
                p_next[i] = residual * invdiag[i];
                rho = fma(residual, p_next[i], rho);
            }
            rho = block_sum(rho, tid, scratch);
            if (tid == 0) rr_next[target] = active ? rho : 0.0f;
            const float beta = active ? rho/rr[target] : 0;
            for (uint j = tid; j < n; j += 256) {
                size_t i = begin+j;
                p_next[i] = active ? fma(beta, p[i], p_next[i]) : 0.0f;
            }
        """,
    )


def shifted_gram_solver(gram, alpha, iterations):
    """Return an approximate inverse for a block of right-hand sides.

    The initial cross moment can stay on Metal. Corrections and returned
    coefficients use host double precision.
    Normalizing each right-hand side before narrowing preserves corrections
    that are too small to represent in the units of the original system.
    """
    import mlx.core as mx

    from mlxlearn_device._binary32 import matmul

    side = gram.shape[0]
    k = len(alpha)
    shifts = mx.array(np.ascontiguousarray(alpha, dtype=np.float32))
    diagonals = mx.diagonal(gram)[None, :] + shifts[:, None]
    invdiag = mx.where(diagonals > 0, 1 / diagonals, 0)
    size = mx.array([side], dtype=mx.uint32)

    def solve(rhs, *, steps=iterations):
        with use_device("gpu"), np.errstate(under="ignore", over="ignore", invalid="ignore"):
            if isinstance(rhs, mx.array):
                # Keep the initial cross moment in the same command stream as
                # the iterations. A nonfinite scale propagates to the returned
                # candidate and the host independently recomputes the fit.
                scale = mx.max(mx.abs(rhs), axis=0)
                scale = mx.where(scale == 0, 1, scale)
                residual = mx.contiguous((rhs / scale).T)
            else:
                scale = np.max(np.abs(rhs), axis=0)
                if not np.isfinite(scale).all():
                    return np.full_like(rhs, np.nan)
                scale = np.where(scale > 0, scale, 1)
                residual = mx.array(np.ascontiguousarray((rhs / scale).T, dtype=np.float32))
            solution = mx.zeros_like(residual)
            direction = residual * invdiag
            rr = mx.sum(residual * direction, axis=1)
            stop = rr * 1e-15
            for _ in range(steps):
                product = matmul(direction, gram, stream=mx.gpu)
                solution, residual, direction, rr = _shifted_step()(
                    inputs=[solution, residual, direction, product, invdiag, shifts, rr, stop, size],
                    grid=(256*k, 1, 1), threadgroup=(256, 1, 1),
                    output_shapes=[residual.shape] * 3 + [(k,)],
                    output_dtypes=[mx.float32] * 4, stream=mx.gpu,
                )
            if isinstance(scale, mx.array):
                mx.eval(solution, scale)
                scale = np.asarray(scale)
            return np.asarray(solution, dtype=np.float64).T * scale

    return solve
