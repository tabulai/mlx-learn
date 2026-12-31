"""Single-pass Metal kernel for PCA input validation, column means, and total variance."""

from __future__ import annotations

import mlx.core as mx

from mlxlearn_device._mlx_release import compiled, metal_kernel

__all__ = ["pca_stats"]

# The sizes are data, not template values: a template value is part of the
# compiled kernel, so every new (n, d) would cost a 0.25-0.3 s Metal compile.
_pca_stats_kernel = metal_kernel(
    name="mlxlearn_pca_stats",
    input_names=["X", "shape"],
    output_names=["parts_sum", "parts_sq", "flags", "anchors"],
    source=r"""
const uint N=shape[0],D=shape[1],ROWS_PER_BLOCK=shape[2],COL_BLOCKS=shape[3];
const float inverse_n=1.0f/float(N);
uint t=thread_position_in_threadgroup.x,lane=t%32,sg=t/32;
uint cb=threadgroup_position_in_grid.x,j=cb*32+lane;
uint b=threadgroup_position_in_grid.y;
// Deviations are taken from a typical row, the median of three. Measured from an
// outlier (a corrupt first record, or data sorted by a skewed column), the two
// large terms of the variance formula cancel and only a few digits survive.
float anchor=0.0f;
if(j<D){
 const float first=X[j],middle=X[ulong(N/2)*D+j],last=X[ulong(N-1)*D+j];
 anchor=max(min(first,middle),min(max(first,middle),last))*.25f;
}
float acc_sum=0.0f,acc_sq=0.0f;
bool finite=true;
if(j<D){
 ulong r0=ulong(b)*ROWS_PER_BLOCK+sg;
 ulong r1=min(ulong(N),(ulong(b)+1)*ROWS_PER_BLOCK);
 const ulong step=ulong(D)*4;
 ulong at=r0*D+j;
 for(ulong row=r0;row<r1;row+=4,at+=step){
  float val=X[at];
  finite=finite && isfinite(val);
  float diff=val*.25f-anchor;
  acc_sum+=diff*inverse_n;
  acc_sq+=diff*diff;
 }
}
threadgroup float sums[128],sqs[128];
threadgroup uint valid[4];
sums[t]=acc_sum;
sqs[t]=acc_sq;
bool good=simd_all(finite);
if(lane==0)valid[sg]=uint(good);
threadgroup_barrier(mem_flags::mem_threadgroup);
if(sg==0 && j<D){
 parts_sum[ulong(b)*D+j]=(sums[lane]+sums[lane+32])+(sums[lane+64]+sums[lane+96]);
 parts_sq[ulong(b)*D+j]=(sqs[lane]+sqs[lane+32])+(sqs[lane+64]+sqs[lane+96]);
}
if(sg==0 && b==0 && j<D)anchors[j]=anchor;
if(t==0)flags[ulong(b)*COL_BLOCKS+cb]=valid[0]&valid[1]&valid[2]&valid[3];
""",
)


@compiled
def _run_pca_stats(
    X: mx.array, sizes: mx.array, rows: mx.array, nb: int, cols: int
) -> tuple[mx.array, mx.array, mx.array]:
    # ``rows`` is an input for the same reason: MLX writes Python numbers into the
    # source of the kernels it fuses.
    d = X.shape[1]
    parts_sum, parts_sq, flags, anchors = _pca_stats_kernel(
        inputs=[X, sizes],
        grid=(cols * 128, nb, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(nb, d), (nb, d), (nb, cols), (d,)],
        output_dtypes=[mx.float32, mx.float32, mx.uint32, mx.float32],
        stream=mx.gpu,
    )
    mean_diff = mx.sum(parts_sum, axis=0)
    bound = 3.4028234663852886e38 * 0.25
    mean = mx.clip(anchors + mean_diff, -bound, bound) * 4.0
    col_ss = mx.maximum((mx.sum(parts_sq, axis=0) - rows * (mean_diff * mean_diff)) * 16.0, 0.0)
    return mean, col_ss, mx.all(flags != 0)


def pca_stats(X: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    """Compute column mean, per-column centered sum of squares, and finiteness in one GPU pass.

    Parameters
    ----------
    X : mx.array
        Nonempty 2D float32 array of shape ``(n_samples, n_features)``.

    Returns
    -------
    mean : mx.array of shape ``(n_features,)``
    col_ss : mx.array of shape ``(n_features,)``
        Per-column sum of squared deviations from ``mean``.
    finite : mx.array of shape ``()``, dtype bool
        True if and only if every element of ``X`` is finite.
    """
    if X.ndim != 2 or min(X.shape) == 0 or X.dtype != mx.float32:
        raise ValueError("pca_stats requires a nonempty 2D float32 array")
    n, d = X.shape
    rows_per_block = 256 if n <= 262_144 else 1024
    cols = (d + 31) // 32
    sizes = mx.array([n, d, rows_per_block, cols], dtype=mx.uint32)
    return _run_pca_stats(X, sizes, mx.array(float(n)), -(-n // rows_per_block), cols)
