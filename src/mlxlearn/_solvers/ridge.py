"""Dense Ridge with matrix-free Metal iterations and shared shifted factorizations.

The public estimator validates the inputs. Targets are columns internally. All
intercepts use weighted means and the fit never mutates the caller's arrays.
"""

from __future__ import annotations

import numpy as np
from scipy import linalg
from scipy.linalg import lapack

from .._common.threads import check_process
from .._kernels.ridge_host import (
    adjoint_product,
    block_product,
    forward_product,
    primal_moments,
    single_gradient,
)
from ._centering import _mean, _units_differ, _working
from .ridge_direct import _factor, format_solution, host_method
from .ridge_small import RidgeSolution

__all__ = ["RidgeSolution", "solve_ridge"]


def _svd(a, y, alpha):
    from .ols import (
        _LEAF_MAX_COLUMNS,
        _LEAF_MIN_COLUMNS,
        _LEAF_MIN_EXTRA_ROWS,
        _thread_count,
        _tiled_r,
    )

    # The SVD works on the actual centred design, avoiding loss of small
    # singular directions through a squared condition number.
    long = max(a.shape)
    n, d = a.shape
    columns = d + y.shape[1]
    if _LEAF_MIN_COLUMNS <= columns <= _LEAF_MAX_COLUMNS and n >= max(4 * columns, columns + _LEAF_MIN_EXTRA_ROWS):
        # Q cancels from the solution, so a triangular factor of [a | y] stands
        # in for a tall design at a fraction of the cost.
        r = _tiled_r(np.column_stack((a, y)), _thread_count(n * columns, 0))
        a, y = r[:d, :d], r[:d, d:]
    u, s, vt = linalg.svd(a, full_matrices=False, check_finite=False, lapack_driver="gesdd")
    # A positive penalty can regularize a small, genuine direction even when
    # it is below a rank-revealing least-squares cutoff. Apply that cutoff
    # only to the unregularized targets, whose solution is a pseudoinverse.
    cutoff = np.finfo(np.float64).eps * long * s[0]
    nz = s > 0
    s = s[nz, None]
    with np.errstate(over="ignore", divide="ignore"):
        gains = 1.0 / (s + alpha[None, :] / s)
    gains[(s <= cutoff) & (alpha == 0)] = 0
    return vt[nz].T @ (gains * (u[:, nz].T @ y))


def _certified(grad, b, curvature, tolerance):
    # Strong convexity gives ||b-b*|| <= ||gradient|| / alpha separately
    # for each target, even for singular features. Evaluate the gradient on
    # the original weighted data in float64, independently of the Metal Gram.
    # dnrm2 scales before squaring. An underflowed float32 candidate of zero
    # must not pass even if its true coefficients are of order 10^-200.
    for col, floor in enumerate(curvature):
        gb = linalg.blas.dnrm2(grad[:, col])
        bn = linalg.blas.dnrm2(b[:, col])
        if not (np.isfinite(gb) and np.isfinite(bn) and gb <= (tolerance * floor) * bn):
            return False
    return True


def _subset_certifies(x, xoff, defect, coef, alpha, tolerance, trace):
    """Use an actual row subset to establish enough curvature for this residual.

    The remaining rows contribute a positive semidefinite Gram. A successful
    shifted Cholesky of the subset therefore bounds the full system from below.
    This is useful when a double-precision fit would otherwise need another
    full design pass for a residual just above the regularization-only bound.
    """
    n, d = x.shape
    norm = linalg.blas.dnrm2(coef[:, 0])
    residual = linalg.blas.dnrm2(defect[:, 0])
    if not (norm > 0 and np.isfinite(trace) and trace > 0):
        return False
    needed = residual / norm / tolerance - alpha
    # Sample only if its expected curvature comfortably exceeds the requested
    # shift. This estimate controls work; Cholesky decides acceptance.
    if not 0 < needed < 0.08 * (trace / n):
        return False
    size = 2*d
    start = (n-size)//2
    a = _working(x[start:start+size], xoff, None)
    gram = linalg.blas.dsyrk(1.0, a.T, lower=1)
    energy = gram.trace()
    if not np.isfinite(energy) or energy <= 0:
        return False
    # A dot product of length size and a d-dimensional Cholesky each have
    # spectral backward error bounded by gamma times the squared Frobenius
    # norm. Include centering, diagonal subtraction and underflow as well.
    fp = np.finfo(np.float64)
    margin = 16*(size+d+4)*fp.eps*energy + (size*d+d*d)*fp.tiny
    gram.flat[::d+1] -= needed + margin
    _, info = lapack.dpotrf(gram, lower=1, clean=0, overwrite_a=True)
    return info == 0


def _correction_steps(defect, coef, floors, tol, budget, log_rate):
    """Estimate matvecs needed to reach the existing coefficient-error bound."""
    worst = 0.0
    for column, floor in enumerate(floors):
        residual = linalg.blas.dnrm2(defect[:, column])
        norm = linalg.blas.dnrm2(coef[:, column])
        if not norm > 0 or not np.isfinite(residual):
            return budget
        if residual > 0:
            # Logs avoid overflow for tiny relative targets or regularizers.
            worst = max(worst, np.log(residual) - np.log(norm) - np.log(floor) - np.log(tol))
    return min(budget, max(4, 2 + int(np.ceil(worst / log_rate))))


def _sketch_budget(x, offset, weights, alpha):
    """Estimate mean squared cosine between centered rows in a small fixed sample.

    Independent isotropic rows have squared cosines about 1 / n_features,
    while a design concentrated in a few directions gives much larger values.
    Use this estimate only to choose a preconditioner, never to truncate a fit.
    """
    n = len(x)
    rows = np.random.default_rng(99117).choice(n, size=min(40, n), replace=False)
    if weights is not None:
        rows = rows[weights[rows] > 0]
    if len(rows) < 2:
        return 0
    sample = x[rows].astype(np.float64)
    if offset is not None:
        sample -= offset
    # Normalize first so the scale of an individual example cannot overflow
    # its Gram. Constant rows contribute no directions to the sample.
    scale = np.max(np.abs(sample), axis=1)
    sample = sample[scale > 0] / scale[scale > 0, None]
    count = len(sample)
    if count < 2:
        return 0
    norms = np.linalg.norm(sample, axis=1)
    sample /= norms[:, None]
    cosines = sample @ sample.T
    np.fill_diagonal(cosines, 0.0)
    coherence = np.sum(cosines * cosines) / (count * (count - 1))
    if coherence <= max(0.025, 8 / x.shape[1]):
        return 0
    # With many energetic directions compared with alpha, deflating just the
    # leading 128 cannot resolve the remaining bulk cheaply. Form the Gram
    # directly rather than spending a matrix-free iteration budget first.
    with np.errstate(over="ignore"):
        energies = np.square(norms * scale[scale > 0])
        if weights is not None:
            energies *= weights[rows][scale > 0]
        if np.mean(energies) * (n / x.shape[1]) > 100 * alpha:
            return None
    return 128


def _gram_floor(g, n, d):
    """Lower-bound the primal curvature using the Metal Gram and a shifted factor.

    The worst-case binary32 dot error in spectral norm is bounded by a
    gamma factor times ||A||_F². Obtain an upper bound on that trace from
    the rounded diagonals themselves. A successful double Cholesky of the
    shifted approximate Gram gives the remaining positive-definiteness test.
    For a Gram dominated by rounding error, return the unconditional zero
    lower bound and let regularization alone bound the coefficient error.
    """
    from .._kernels.ridge_gram import ridge_gram_depth

    step = ridge_gram_depth(n, d) * (2.0 ** -24)
    if step >= 0.25 or np.min(np.diag(g)) <= 0:
        return 0.0
    gamma = step / (1.0 - step)
    trace = np.trace(g)
    if not (np.isfinite(trace) and trace > np.finfo(np.float32).tiny * max(n, d)):
        return 0.0
    err = ((gamma / (1.0 - gamma) + 16 * d * np.finfo(np.float64).eps) * trace
           + 8 * n * d * np.finfo(np.float32).tiny)
    shift = np.min(np.diag(g)) * 0.4
    if shift <= err:
        return 0.0
    shifted = np.array(g, order="F")
    shifted.flat[::d + 1] -= shift
    _, info = lapack.dpotrf(shifted, lower=1, overwrite_a=1, clean=0)
    return max(0.0, shift - err) if info == 0 else 0.0


def solve_ridge(X, y, *, alpha, fit_intercept=True, sample_weight=None, backend, allow_iterative=True,
                x_center=None, moments_rejected=False, deferred_device=False, force_gpu=False,
                gpu_eligible=None):
    """Solve weighted dense Ridge, returning target-major coefficients and intercepts."""
    check_process("Ridge")
    X = np.asarray(X)
    dtype = np.float32 if X.dtype == np.float32 else np.float64
    x = np.asarray(X, dtype=dtype)
    n, d = x.shape
    target = np.asarray(y, dtype=dtype).reshape(n, -1)
    k = target.shape[1]
    alpha = np.broadcast_to(np.asarray(alpha, dtype=np.float64).ravel(), (k,))
    if np.any(~np.isfinite(alpha)) or np.any(alpha < 0):
        raise ValueError("Ridge penalties must be finite and nonnegative")
    weights = None
    if sample_weight is not None:
        weights = np.broadcast_to(np.asarray(sample_weight, dtype=np.float64), (n,))
        if not (np.all(np.isfinite(weights)) and np.all(weights >= 0)):
            raise ValueError("Sample weights must be finite and nonnegative with a positive total")
        if not np.any(weights > 0):
            if fit_intercept:
                raise ValueError("A weighted intercept requires a positive total weight")
            return RidgeSolution(np.zeros((k, d), dtype=dtype), np.zeros(k, dtype=dtype),
                                 "cpu", "cholesky")
        if fit_intercept and np.count_nonzero(weights) == 1:
            return RidgeSolution(np.zeros((k, d), dtype=dtype), target[np.argmax(weights)].copy(),
                                 "cpu", "cholesky")
    # Scaling each response by a power of two leaves both the minimizer's
    # relative error and the regularization strength unchanged. Do it only
    # outside the normal working range so even float64 cross moments/defects
    # cannot underflow just because the target unit is microscopic.
    exponent = None
    magnitude = np.max(np.abs(target), axis=0).astype(np.float64)
    extreme = (magnitude > 1e70) | ((magnitude != 0) & (magnitude < 1e-70))
    if np.any(extreme):
        exponent = np.where(extreme, np.frexp(magnitude)[1], 0)
        target = np.ldexp(np.asarray(target, dtype=np.float64), -exponent)
    xoff = yoff = xanchor = yanchor = None

    def result(b, device, method):
        return format_solution(b, device, method, dtype, fit_intercept, xoff, yoff, xanchor, yanchor, exponent)

    if fit_intercept:
        x, xoff, xanchor = x_center if x_center is not None else _mean(x, weights)
        target, yoff, yanchor = _mean(target, weights)
    else:
        xoff = yoff = xanchor = yanchor = None
    root = np.sqrt(weights) if weights is not None else None

    dual = d > n
    side = min(n, d)
    # A single-target fit may already have checked both penalty and feature
    # scales on this exact design before starting native device creation.
    use_gpu = backend == "mlx" and gpu_eligible is not False
    if use_gpu and gpu_eligible is None and not dual and not force_gpu and _units_differ(x, xoff, np.min(alpha)):
        use_gpu = False
    a = None
    yw = _working(target, yoff, root)

    def design():
        nonlocal a
        if a is None:
            a = _working(x, xoff, root)
        return a

    def gradient(b):
        g = (single_gradient(x, target, b, xoff, yoff, weights) if k == 1 else
             block_product(x, b, xoff, weights, target=target, yoff=yoff))
        if g is None:
            mat = design()
            g = mat.T @ (yw - mat @ b)
        return g - alpha * b

    def adjoint(z):
        b = (adjoint_product(x, z, xoff, root) if k == 1 else
             block_product(x, z, xoff, root, transpose=True))
        return design().T @ z if b is None else b

    def forward(b):
        projection = (forward_product(x, b, xoff, root) if k == 1 else
                      block_product(x, b, xoff, root))
        return design() @ b if projection is None else projection

    def remove_intercept(z):
        # Centered training features have sqrt(weight) as a left null vector.
        # Tiny GPU errors in that component otherwise get amplified by 1/alpha,
        # without conveying any information about the primal coefficients.
        if not fit_intercept:
            return z
        if root is None:
            return z - z.mean(axis=0)
        return z - root[:, None] * ((root @ z) / np.sum(weights))

    def dual_ok(defect, z, b, trace, tol):
        # If b is rounded when reconstructing A.T @ z, a bound on that
        # projection error must be added to the dual defect certificate.
        # Use the independent primal gradient if cancellation can matter.
        if not _certified(defect, b, 2 * np.sqrt(alpha), tol / 2):
            return False
        if trace is not None and np.isfinite(trace) and trace > np.finfo(np.float32).tiny * n * d:
            scale = 4 * np.finfo(np.float64).eps * (n + 4) * np.sqrt(trace)
            if all(scale * linalg.blas.dnrm2(z[:, c]) <= (tol / 2) * linalg.blas.dnrm2(b[:, c])
                   for c in range(k)):
                return True
        return _certified(gradient(b), b, alpha, tol)

    tol = 1e-5 if dtype == np.float32 else 2e-9
    aspect = max(n, d) / side

    def refine_gram(z, solve, curvature, trace, steps, cg_budget=None):
        for step in range(steps):
            if not np.all(np.isfinite(z)):
                break
            if dual:
                z = remove_intercept(z)
                b = adjoint(z)
                defect = yw - forward(b) - alpha * z
                good = dual_ok(defect, z, b, trace, tol)
                defect = remove_intercept(defect)
            else:
                b = z
                defect = gradient(b)
                good = _certified(defect, b, curvature, tol)
            if good:
                return b
            if step + 1 < steps:
                if cg_budget is None:
                    correction = solve(defect)
                else:
                    floors = np.sqrt(alpha) if dual else curvature
                    remaining = _correction_steps(defect, b, floors, tol, cg_budget, np.log(aspect)/2)
                    correction = solve(defect, steps=remaining)
                z = z + correction
        return None

    if not use_gpu and allow_iterative and k >= 8:
        from .._kernels.ridge_shift_host import compact_shifts, shifted_cholesky

        if compact_shifts(x.shape, alpha):
            preconditioner = shifted_cholesky(x, xoff, root, alpha)
            if preconditioner is not None:
                solve, trace_bound = preconditioner
                rhs = yw if dual else adjoint(yw)
                b = refine_gram(solve(rhs), solve, alpha, trace_bound, 4)
                if b is not None:
                    return result(b, "cpu", "mixed-cholesky")

    if use_gpu and (gpu_eligible or (np.min(alpha) >= np.finfo(np.float32).tiny
                                     and np.max(alpha) <= np.finfo(np.float32).max)):
        from .._kernels.ridge_gram import precompiled_primal_gram, ridge_cg_system, ridge_gram

        def runtime_ready():
            if not deferred_device:
                return True
            from .._common.device import gpu_available

            return gpu_available()

        offsets = {"x_offset": xoff, "y_offset": yoff, "sqrt_weight": root}
        # At moderate width a tall float32 fit can form its Gram in fewer
        # passes than matrix-free iteration and certify the first solution.
        tall_gram = not dual and dtype == np.float32 and d <= 512 and aspect >= 96 and k == 1
        if (allow_iterative and not tall_gram and side >= 256
                and aspect >= (2 if side >= 1024 else 8) and k <= 8):
            # sqrt(side/long) is the CG contraction for the limiting
            # isotropic spectrum. This is a work budget, never an accuracy
            # decision: every result is checked on the original data.
            iters = min(48, max(4, int(np.ceil(2 * np.log(2e6) / np.log(aspect)))))
            sketch = 0
            if not dual and k == 1 and d >= 512:
                sketch = _sketch_budget(x, xoff, weights, alpha[0])
            z = None
            if sketch is not None:
                options = {"sketch_rank": sketch} if sketch else {}
                if sketch:
                    iters = 22
                z, solve_rhs = ridge_cg_system(x, target, alpha, dual=dual, iterations=iters,
                                               runtime_ready=runtime_ready, **offsets, **options)
            if z is not None:
                previous = None
                log_rate = np.log(aspect) / 2
                for step in range(3):
                    if dual:
                        z = remove_intercept(z)
                        b = adjoint(z)
                        defect = yw - forward(b) - alpha * z
                        # b=A.T z is in the row space to double precision.
                        # ||A.T (A A.T + alpha I)^-1|| <= 1/(2 sqrt(alpha)),
                        # also for a singular centered dual system.
                        good = dual_ok(defect, z, b, getattr(solve_rhs, "gram_trace", None), tol)
                        defect = remove_intercept(defect)
                    else:
                        b = z
                        defect = gradient(b)
                        good = _certified(defect, b, alpha, tol)
                        if (not good and step == 1 and not sketch and dtype == np.float64
                                and k == 1 and d <= 768 and aspect >= 32 and weights is None):
                            good = _subset_certifies(x, xoff, defect, b, alpha[0], tol,
                                                     getattr(solve_rhs, "gram_trace", 0.0))
                    if good:
                        return result(b, "mlx", "metal-nystrom-cg" if sketch else "metal-cg")
                    if step < 2:
                        magnitude = np.max(np.abs(defect), axis=0)
                        if previous is not None and np.any(magnitude > 0.5 * previous):
                            break
                        previous = magnitude
                        # Only the work budget depends on the convergence estimate.
                        # Verify each correction against the original data as before.
                        if sketch and step == 0:
                            initial = getattr(solve_rhs, "initial_scale", None)
                            if initial is None or not (initial[0] > magnitude[0] > 0):
                                log_rate = 0.1
                            else:
                                log_rate = max(0.1, (np.log(initial[0]) - np.log(magnitude[0])) / iters)
                        floors = np.sqrt(alpha) if dual else alpha
                        remaining = _correction_steps(defect, b, floors, tol, iters, log_rate)
                        correction = solve_rhs(defect, iterations=remaining)
                        if correction is None:
                            break
                        z = z + correction
        direct_moments = None
        if allow_iterative and 8 <= k <= 256 and side >= 512 and aspect >= 2:
            # All target directions share one GPU-resident symmetric matrix.
            # With little aspect advantage the iterations can be expensive,
            # so leave those cases to the direct factorization below.
            from .._kernels.ridge_gram import ridge_block_system

            iterations = min(42, max(6, int(np.ceil(2 * np.log(2e6) / np.log(aspect)))))
            if runtime_ready():
                solve, rhs, trace, direct_moments = ridge_block_system(
                    x, None if dual else target, alpha, dual=dual, iterations=iterations, **offsets)
                z = solve(yw if dual else rhs)
                b = refine_gram(z, solve, alpha, trace, 3, cg_budget=iterations)
                if b is not None:
                    return result(b, "mlx", "metal-block-cg")

        gram = rhs = None
        if direct_moments is not None:
            gram, rhs = direct_moments()
        elif not dual and k == 1:
            gram, rhs = precompiled_primal_gram(x, target, **offsets)
        if gram is None and direct_moments is None and runtime_ready():
            gram, rhs = ridge_gram(x, None if dual else target, dual=dual, **offsets)
        if gram is not None and np.all(np.isfinite(gram)):
            try:
                z, solve = _factor(gram, yw if dual else rhs, alpha, allow_iterative, exact=False)
                normal_weights = root is None or np.all((root == 0) | ((root >= 1e-15) & (root <= 1e15)))
                curvature = alpha if dual or not normal_weights else alpha + _gram_floor(gram, n, d)
                b = refine_gram(z, solve, curvature, np.trace(gram), 5)
                if b is not None:
                    return result(b, "mlx", "metal-gram")
            except linalg.LinAlgError:
                pass
    # The estimator's moments, when present, already failed the checks in _factor.
    if not moments_rejected:
        # Row panels center the data as they go. One product over all rows needs a
        # centered copy first, but nothing else if there is no offset or weight.
        panels = n >= (8 if xoff is not None or weights is not None else 32) * d
        moments = None if dual else primal_moments(x, target, xoff, yoff, weights, wide=panels)
        if moments is not None:
            gram, rhs = moments
        else:
            a = design()
            # Accelerate GEMM can set floating-point flags even when every
            # returned moment is finite. Inspect the actual arrays in _factor.
            with np.errstate(all="ignore"):
                gram = a @ a.T if dual else a.T @ a
                rhs = yw if dual else a.T @ yw
        centered_dual = dual and fit_intercept
        try:
            try:
                z, _ = _factor(gram, rhs, alpha, allow_iterative, scaled=not centered_dual)
            except linalg.LinAlgError:
                if not centered_dual:
                    raise
                # Centering leaves one known null direction, orthogonal to the
                # targets. Raise its eigenvalue from alpha to the mean so that it
                # does not decide the condition of the system.
                with np.errstate(all="ignore"):
                    mean = gram.trace() / n
                    gram += mean / n if root is None else np.outer(root, root * (mean / (root @ root)))
                z, _ = _factor(gram, rhs, alpha, allow_iterative, plain=False)
            return result(adjoint(z) if dual else z, "cpu", host_method(alpha, side, allow_iterative))
        except linalg.LinAlgError:
            pass
    return result(_svd(design(), yw, alpha), "cpu", "svd")
