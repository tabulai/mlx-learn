"""SVM kernels: ``linear``, ``poly``, ``rbf`` and ``sigmoid``.

Nothing here knows what an estimator is; everything takes and returns arrays and
frozen plain-data objects. A solver receives float32 kernel values from one of two
sources.

**The host** (``backend="cpu"``) evaluates them as LIBSVM does: products, distances
and transforms in float64, rounded once (:mod:`mlxlearn._kernels.svc_cpu`).

**The GPU** (``backend="mlx"``) has float32 only. The squared distance inside the RBF
kernel comes from the expanded identity ``‖a‖² + ‖b‖² − 2⟨a, b⟩``, which cancels for
data far from the origin (``docs/fp32_policy.md`` §2.1). Distances are
translation-invariant, so both matrices are first translated by a common ``center``,
which keeps the cancellation at the variance scale instead of the coordinate scale.
The other kernels read the raw inner product, and shifting it would compute a
different kernel. :func:`fits_float32` tells whether that arithmetic is accurate
enough for given data; if not, the host serves the fit.

Neither source requires a full Gram. :class:`KernelRows` answers "give me these
rows", and :func:`kernel_matrix` is for callers whose row cache already permits
holding every row.
"""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass

import numpy as np

from .._common.arrays import NUMPY_FLOAT
from .._common.config import get_tuning
from .._common.device import use_device
from .._common.validation import FLOAT32_MAX
from ..exceptions import UnsupportedParameterError
from . import svc_cpu

__all__ = [
    "SUPPORTED_KERNELS",
    "KernelSpec",
    "KernelRows",
    "build_kernel_rows",
    "fits_float32",
    "kernel_diagonal",
    "kernel_matrix",
    "kernel_overflows",
    "largest_squared_norm",
    "offset_from_origin",
    "resolve_gamma",
]

#: The kernels mlxlearn evaluates. ``"precomputed"`` and callables are absent on
#: purpose: they are not slower here, they are simply not this module's job, and a
#: caller must be told so rather than handed a different kernel's answer.
SUPPORTED_KERNELS = ("linear", "poly", "rbf", "sigmoid")

#: Largest float32 error allowed in the argument of an exponential or tanh. In 6,600
#: RBF fits the solver met ``tol`` with errors up to about 1e-5 and missed it in more
#: than a third of the fits with errors around 1e-3.
_LARGEST_ARGUMENT_ERROR = 2.0**-15

#: Largest error of that argument from rounding the coordinates before they are centered.
#: It moves the solution by about as much but does not keep the solver from ``tol``.
_LARGEST_OFFSET_ERROR = 2.0**-10

#: Rows evaluated together by :meth:`KernelRows.rows`; smaller requests are padded.
ROW_BATCH = 64


@dataclass(frozen=True, slots=True)
class KernelSpec:
    """A fully resolved kernel: no ``"scale"``, no ``"auto"``, no estimator.

    Attributes
    ----------
    kernel : {"linear", "poly", "rbf", "sigmoid"}
    gamma : float
        Already resolved by :func:`resolve_gamma`. Unused by ``"linear"``.
    degree : int
        Integer polynomial degree. Unused unless ``kernel="poly"``.
    coef0 : float
        Independent term. Unused by ``"linear"`` and ``"rbf"``.
    """

    kernel: str
    gamma: float = 1.0
    degree: int = 3
    coef0: float = 0.0

    def __post_init__(self) -> None:
        if self.kernel not in SUPPORTED_KERNELS:
            raise UnsupportedParameterError(
                f"kernel={self.kernel!r} is not evaluated by mlxlearn. Supported "
                f"kernels are: {', '.join(repr(k) for k in SUPPORTED_KERNELS)}.",
                parameter="kernel",
                value=self.kernel,
            )
        if int(self.degree) < 0:
            raise ValueError(f"degree must be non-negative, got {self.degree!r}")

    @property
    def uses_center(self) -> bool:
        """Whether a common translation may be applied before evaluation.

        True only for ``"rbf"``, whose squared-distance argument is
        translation-invariant. Translating the inputs of any other kernel here
        would silently evaluate a different kernel.
        """
        return self.kernel == "rbf"


def resolve_gamma(gamma, X: np.ndarray) -> float:
    """Resolve ``gamma`` the way scikit-learn resolves it.

    Parameters
    ----------
    gamma : {"scale", "auto"} or float
    X : ndarray of shape (n_samples, n_features)
        The validated training matrix, float64. The variance is taken over *all*
        entries — ``X.var()``, not a per-feature variance — because that is what
        scikit-learn does and ``gamma`` has to mean the same number here.

    Returns
    -------
    float

    Notes
    -----
    ``"scale"`` is ``1 / (n_features * X.var())``, or ``1.0`` when the variance is
    exactly zero. Any other cutoff would silently ignore data in small units, such
    as wavelengths in metres. ``"auto"`` is ``1 / n_features``.

    The variance is computed on the float64 validated matrix, not on the float32
    copy mlxlearn computes with. A float32 variance differs in the ninth
    significant digit, and that difference would propagate into every kernel entry
    of every fit — a systematic offset from scikit-learn bought for nothing.

    Examples
    --------
    >>> import numpy as np
    >>> from mlxlearn._kernels.kernels import resolve_gamma
    >>> X = np.array([[0.0, 1.0], [2.0, 3.0]])
    >>> resolve_gamma("auto", X)
    0.5
    >>> resolve_gamma(0.25, X)
    0.25
    """
    if isinstance(gamma, str):
        if gamma == "scale":
            variance = svc_cpu.variance(X)
            return 1.0 / (X.shape[1] * variance) if variance != 0.0 else 1.0
        if gamma == "auto":
            return 1.0 / X.shape[1]
        raise UnsupportedParameterError(
            f"gamma={gamma!r} is not a value mlxlearn resolves. Use 'scale', 'auto', "
            "or a positive float.",
            parameter="gamma",
            value=gamma,
        )
    value = float(gamma)
    if value <= 0.0:
        # scikit-learn's constraint is Interval(Real, 0.0, None, closed="left"),
        # so gamma=0.0 is legal there and produces a degenerate but well-defined
        # model. mlxlearn's kernels do not implement it — and because
        # scikit-learn *can* serve the request, this must be a CapabilityError so
        # that patched mode falls back instead of raising. A plain ValueError here
        # propagated straight through mlx_guard and broke Layer 2 too.
        raise UnsupportedParameterError(
            f"mlxlearn does not implement gamma={value!r}; the MLX kernels require a "
            "strictly positive gamma. scikit-learn accepts it, so under "
            "patch_sklearn() this falls back rather than failing.",
            parameter="gamma",
            value=value,
        )
    return value


def kernel_diagonal(spec: KernelSpec, X: np.ndarray, squared=None) -> np.ndarray:
    """``K(x, x)`` for every row, computed in closed form, float64.

    ``squared`` holds the squared norms of the rows if they are known.

    Reading the diagonal off a materialized Gram would force one to exist; the
    closed forms do not. They are also what LIBSVM uses, and it evaluates them in
    double while holding the cached kernel rows in single — the same split mlxlearn
    uses, which is why the two agree on the working-set quadratic coefficient to
    better than the tolerance the solver stops on.
    """
    if spec.kernel == "rbf":
        # ‖x − x‖² = 0 exactly, so exp(0) = 1 exactly. Computing it would only
        # introduce a rounding error the analytic value does not have.
        return np.ones(X.shape[0], dtype=np.float64)
    if squared is None:
        squared = np.einsum("ij,ij->i", X, X, dtype=np.float64)
    return svc_cpu.from_products(spec, squared)


# --------------------------------------------------------------------------------------
# limits of float32
# --------------------------------------------------------------------------------------


def _in_float32_range(value: float) -> bool:
    """Whether float32 represents ``value`` and moderate multiples of it."""
    return 1e-30 < value < 1e30


def offset_from_origin(X: np.ndarray) -> np.ndarray | None:
    """Column offsets to subtract before taking inner products, or ``None`` for none.

    The means, rounded to a power of two that is small against the range of the
    column, and to integers for columns of integers. float32 often holds products of
    integers exactly, and a solver that meets its first rounded entry with exact
    duplicates in the data can stall. A column whose range float64 cannot express
    keeps its origin.
    """
    with np.errstate(all="ignore"):
        spread = X.max(axis=0) - X.min(axis=0)
        unit = np.exp2(np.frexp(spread)[1] - 6.0)
        whole = np.arange(X.shape[1])
        step = max(64, 2**16 // X.shape[1])  # blocks: copying a wide matrix is slow
        for start in range(0, len(X), step):
            rows = X[start:start + step]
            if len(whole) < X.shape[1]:
                rows = rows[:, whole]
            whole = whole[(rows == np.rint(rows)).all(axis=0)]
            if not len(whole):
                break
        unit[whole] = np.maximum(unit[whole], 1.0)
        offset = np.where(spread > 0, np.rint(svc_cpu.column_mean(X) / unit) * unit, X[0])
    offset[~np.isfinite(offset)] = 0.0
    return offset if offset.any() else None


def largest_squared_norm(X: np.ndarray, center: np.ndarray | None = None) -> float:
    """``max ‖x − center‖²``, summed in float32 unless that overflows or vanishes."""
    largest = 0.0
    for dtype in (NUMPY_FLOAT, np.float64):
        largest = 0.0
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            for start in range(0, len(X), 4096):
                rows = np.asarray(X[start:start + 4096], dtype=dtype)
                if center is not None:
                    rows = np.subtract(rows, center, dtype=dtype)
                largest = max(largest, float(np.einsum("ij,ij->i", rows, rows).max()))
        if _in_float32_range(largest):
            break
    return largest


def fits_float32(spec: KernelSpec, largest: float, center: np.ndarray | None = None) -> bool:
    """Whether the GPU evaluates ``spec`` accurately for rows up to this squared norm.

    An inner product or a squared distance rounds by about four units of the largest
    squared norm, and ``gamma`` multiplies that error inside the exponential or tanh.
    Rows are rounded to float32 before the GPU subtracts ``center``, so a large center
    costs accuracy as well.
    A query much farther out than every training row does not matter for ``rbf``,
    because its kernel values vanish.
    """
    if not _in_float32_range(largest) or int(spec.degree) >= 2**64:
        return False
    if spec.kernel == "linear":
        return True
    if spec.kernel == "poly":
        return _in_float32_range(spec.gamma)
    unit = spec.gamma * 2.0**-22
    offset = 0.0 if center is None else float(np.abs(center).max())
    return (spec.gamma > 1e-30 and unit * largest <= _LARGEST_ARGUMENT_ERROR
            and unit * math.sqrt(largest) * offset <= _LARGEST_OFFSET_ERROR)


def kernel_overflows(spec: KernelSpec, largest: float) -> bool:
    """Whether kernel values between rows up to this squared norm can exceed float32.

    The value of the longest row with itself bounds all of them. RBF and sigmoid
    values cannot overflow.
    """
    if spec.kernel == "poly":
        inner = spec.gamma * largest + abs(spec.coef0)
        return inner > 1.0 and int(spec.degree) * math.log2(inner) >= 128
    return spec.kernel == "linear" and largest > FLOAT32_MAX


# --------------------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------------------


def _block_rows(n_rows: int, n_cols: int, block_rows: int | None) -> int:
    """How many rows of the left operand the GPU evaluates at once.

    Derived from the same byte budget the distance kernel uses, halved because a
    block needs both the inner-product tile and the transformed tile alive at the
    same time. A fixed constant would be wrong by an order of magnitude on both an
    8 GB laptop and a 128 GB desktop.
    """
    if block_rows is None:
        block_rows = get_tuning().distance_block_bytes // max(8 * n_cols, 1)
    return max(1, min(n_rows, int(block_rows)))


def device_array(mx, spec: KernelSpec, data, center):
    """Upload float32 rows, translated for the kernels that permit it."""
    out = mx.array(np.ascontiguousarray(data, dtype=NUMPY_FLOAT))
    if center is not None and spec.uses_center:
        out = out - mx.array(center, dtype=mx.float32)
    return out


def device_tile(spec: KernelSpec, a, a_sq, b, b_sq):
    """The lazy float32 tile ``K(a, b)`` from device rows and their squared norms."""
    from mlxlearn_device._binary32 import matmul

    from .svc_fused import transform

    return transform(spec, matmul(a, b, transpose_b=True), a_sq, b_sq)


def kernel_matrix(
    spec: KernelSpec,
    X: np.ndarray,
    *,
    backend: str = "cpu",
    center: np.ndarray | None = None,
    block_rows: int | None = None,
) -> np.ndarray:
    """The dense kernel matrix ``K(X, X)``, float32.

    Parameters
    ----------
    spec : KernelSpec
    X : ndarray of shape (n_samples, n_features)
    backend : {"mlx", "cpu"}, default="cpu"
    center : ndarray of shape (n_features,), optional
        Common translation. Only the GPU uses it, and only for ``kernel="rbf"``.
    block_rows : int, optional
        Rows per GPU block. Defaults to a memory-derived size.

    Returns
    -------
    ndarray of shape (n_samples, n_samples), float32

    Notes
    -----
    Callers who cannot afford the full matrix should use :class:`KernelRows`
    instead. The *evaluation* is still blocked: the device never holds more than
    one block at a time regardless of the output size.
    """
    if backend == "cpu":
        return svc_cpu.kernel(X, None, spec)
    import mlx.core as mx

    n_samples = X.shape[0]
    if n_samples == 0:
        return np.empty((0, 0), dtype=NUMPY_FLOAT)
    rows = _block_rows(n_samples, n_samples, block_rows)
    # A single block is returned as the evaluated array's own host view.
    out = np.empty((n_samples, n_samples), dtype=NUMPY_FLOAT) if rows < n_samples else None
    with use_device("gpu"):
        data = device_array(mx, spec, X, center)
        norms = mx.sum(data * data, axis=1)
        for start in range(0, n_samples, rows):
            end = min(start + rows, n_samples)
            tile = device_tile(spec, data[start:end], norms[start:end], data, norms)
            mx.eval(tile)
            if out is None:
                return np.asarray(tile)
            out[start:end] = np.asarray(tile)
    return out


@dataclass(slots=True)
class KernelRows:
    """Training data that answers kernel-row queries.

    Owned by whoever built it and released with it. Deliberately not a
    module-level cache keyed on the identity of the caller's array: an SMO fit
    that silently reused another fit's device tensors would produce a wrong model
    that no test distinguishes from a right one.

    Attributes
    ----------
    X : ndarray of shape (n_samples, n_features)
        Owned C-ordered copy of the original coordinates, float64 for the host and
        float32 for the GPU.
    spec : KernelSpec
    backend : {"mlx", "cpu"}

    Notes
    -----
    Computing rows on demand keeps large decomposition problems within the cache
    budget.
    """

    X: np.ndarray
    spec: KernelSpec
    backend: str
    center: np.ndarray | None = None
    _data: object = None  # mx.array of shape (n, d) on the GPU
    _norms: object = None  # squared row norms

    def __post_init__(self) -> None:
        if self.backend == "cpu":
            self._norms = np.einsum("ij,ij->i", self.X, self.X)
            return
        import mlx.core as mx

        with use_device("gpu"):
            self._data = device_array(mx, self.spec, self.X, self.center)
            self._norms = mx.sum(self._data * self._data, axis=1)
            mx.eval(self._data, self._norms)

    @property
    def n_samples(self) -> int:
        return int(self.X.shape[0])

    def row(self, index: int) -> np.ndarray:
        """``K(X[index], X)`` as a float32 array of length ``n_samples``.

        On the GPU one launch sums the products, or squared differences, of the row
        and transforms them. The pair solver asks for single rows only and the
        working-set solver for batches only, so one fit never mixes the two formulas.
        """
        if self.backend == "cpu":
            return self.rows([index])[0]
        import mlx.core as mx

        from .svc_fused import row

        with use_device("gpu"):
            out = row(self.spec, self._data, index)
            mx.eval(out)
            return np.asarray(out, dtype=NUMPY_FLOAT)

    def rows(self, indices) -> np.ndarray:
        """Evaluate a working set together and synchronize once for the batch.

        A device batch always has the same shape: float32 matrix products round
        differently for different row counts, and a solver that sees two versions
        of one row can drift without converging.
        """
        ids = [operator.index(index) for index in indices]
        if any(index < 0 or index >= self.n_samples for index in ids):
            raise IndexError("kernel row index out of bounds")
        if not ids:
            return np.empty((0, self.n_samples), dtype=NUMPY_FLOAT)
        if self.backend == "cpu":
            # Rounded once from float64, entries practically never depend on the batch.
            return svc_cpu.kernel(self.X[ids], self.X, self.spec, self._norms)
        import mlx.core as mx

        padded = ids + [ids[0]] * (-len(ids) % ROW_BATCH)
        with use_device("gpu"):
            selected = mx.array(padded, dtype=mx.int32)
            out = device_tile(self.spec, self._data[selected], self._norms[selected],
                              self._data, self._norms)[:len(ids)]
            mx.eval(out)
            return np.asarray(out, dtype=NUMPY_FLOAT)


def build_kernel_rows(
    X: np.ndarray,
    spec: KernelSpec,
    *,
    backend: str,
    center: np.ndarray | None = None,
) -> KernelRows:
    """Build a :class:`KernelRows` over an owned copy of ``X``.

    The copy is forced rather than incidental: a conversion returns its argument
    unchanged when the dtype and order already match, so without it a row source
    could alias the caller's buffer and change its own answers when the caller
    mutated their array, mid-fit.
    """
    owned = np.array(X, dtype=np.float64 if backend == "cpu" else NUMPY_FLOAT, order="C", copy=True)
    return KernelRows(X=owned, spec=spec, backend=backend, center=center)
