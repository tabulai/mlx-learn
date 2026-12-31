"""Direct Ridge solves from sufficient statistics.

A fit that already formed its Gram and cross product during validation
can finish here without loading the SVD, iterative and GPU solver paths.
"""

import numpy as np
from scipy import linalg
from scipy.linalg import lapack

from .ridge_small import RidgeSolution


def _shifted_tridiagonal(g, rhs, alpha):
    """One O(d³) reduction, then an O(d) solve per distinct target penalty.

    The lower SYTRD Householder vectors consist of a fixed first coordinate
    followed by a QR-style packed reflector matrix. Apply just these vectors
    to the target block in each direction, without materializing Q.
    """
    n = len(g)
    work, info = lapack.dsytrd_lwork(n, lower=1)
    if info:
        raise linalg.LinAlgError("Could not size the tridiagonal reduction")
    packed, diag, off, tau, info = lapack.dsytrd(g, lower=1, lwork=int(work))
    if info:
        raise linalg.LinAlgError("Tridiagonal reduction did not converge")
    bottom = linalg.eigvalsh_tridiagonal(diag, off, select="i", select_range=(0, 0),
                                         check_finite=False)[0]
    scale = np.max(np.abs(diag)) + 2 * np.max(np.abs(off))
    if bottom + np.min(alpha) <= 1e-8 * scale:
        raise linalg.LinAlgError("Shifted normal matrix is poorly conditioned")
    reflectors = np.asfortranarray(packed[1:, :-1])

    def apply_q(c, trans):
        _, work, info = lapack.dormqr("L", trans, reflectors, tau, c, lwork=-1)
        if info:
            raise linalg.LinAlgError("Could not size the orthogonal transform")
        res, _, info = lapack.dormqr("L", trans, reflectors, tau, c, lwork=int(work[0]))
        if info:
            raise linalg.LinAlgError("Could not apply the orthogonal transform")
        return res

    def solve(c):
        c = np.array(c, order="F", copy=True)
        c[1:] = apply_q(c[1:], "T")
        for shift in np.unique(alpha):
            mask = alpha == shift
            _, _, cols, info = lapack.dptsv(diag + shift, off, c[:, mask])
            if info:
                raise linalg.LinAlgError("Positive tridiagonal solve failed")
            c[:, mask] = cols
        c[1:] = apply_q(c[1:], "N")
        return c

    return solve(rhs), solve


def _common_shift(g, rhs, alpha):
    """Solve several shifted systems with one Cholesky preconditioner.

    If G+aI = LL.T, the remaining systems in Cholesky coordinates are
    (I+(alpha_j-a)L^-1 L^-T)u_j = L^-1 c_j. For penalties small against the
    resolved spectrum, these systems have eigenvalues clustered near one.
    Each iteration uses block triangular solves across all right-hand sides.
    Fall through to the direct tridiagonal reduction for a difficult spectrum.
    """
    shift = np.min(alpha)
    matrix = np.array(g, order="F", copy=True)
    matrix.flat[::len(g) + 1] += shift
    norm = np.linalg.norm(matrix, 1)
    factor = linalg.cholesky(matrix, lower=True, check_finite=False, overwrite_a=True)
    rcond, info = lapack.dpocon(factor, norm, uplo="L")
    if info or not (rcond > 1e-8):
        raise linalg.LinAlgError("Shared Cholesky preconditioner is poorly conditioned")
    delta = alpha - shift

    def triangular(v, trans):
        return linalg.solve_triangular(factor, v, lower=True, trans=trans, check_finite=False)

    def solve(c):
        scale = np.max(np.abs(c), axis=0)
        scale[scale == 0] = 1
        u = triangular(c / scale, "N")
        rhs_norm2 = np.sum(u * u, axis=0)
        r = -delta * triangular(triangular(u, "T"), "N")
        p = r.copy()
        norm2 = np.sum(r * r, axis=0)
        for _ in range(12):
            if np.all(norm2 <= 1e-26 * rhs_norm2):
                return triangular(u, "T") * scale
            hp = p + delta * triangular(triangular(p, "T"), "N")
            curvature = np.sum(p * hp, axis=0)
            step = np.divide(norm2, curvature, out=np.zeros_like(norm2), where=curvature > 0)
            u += step * p
            r -= step * hp
            new_norm2 = np.sum(r * r, axis=0)
            beta = np.divide(new_norm2, norm2, out=np.zeros_like(norm2), where=norm2 > 0)
            p = r + beta * p
            norm2 = new_norm2
        return _shifted_tridiagonal(g, c, alpha)[0]

    return solve(rhs), solve


def _unit_free_rcond(g, factor, shift):
    """Condition of the shifted system after scaling its diagonal to one.

    Features in different units (dollars beside a rate) make a normal matrix
    look nearly singular. The rounding of Cholesky, its solves and the moments
    themselves does not depend on those units: with G + shift I = D H D, the
    error of D x is bounded by the condition of H (Higham, Accuracy and
    Stability, section 10.1). Scaling the rows of the factor gives H's factor.
    """
    diagonal = g.diagonal() + shift
    if not np.min(diagonal) > 0:
        return 0.0, 0
    scale = 1 / np.sqrt(diagonal)
    norm = np.max(scale * (np.abs(g) @ scale + shift * scale))
    return lapack.dpocon(factor * scale[:, None], norm, uplo="L")


def _factor(g, rhs, alpha, allow_iterative, *, exact=True, plain=True, scaled=True):
    """Solve the shifted systems, or raise ``LinAlgError`` if one is too close to singular.

    A system passes if its own condition (``plain``) is acceptable or the one after
    scaling its diagonal (``scaled``). ``exact`` moments are rounded to binary64 only.
    """
    with np.errstate(all="ignore"):  # NumPy 2.2 with Accelerate reports errors that did not happen
        norm = np.max(np.abs(g) @ np.ones(len(g)))  # finite only if every entry is
    if not ((np.isfinite(norm) or np.all(np.isfinite(g))) and np.all(np.isfinite(rhs))):
        raise linalg.LinAlgError("Ridge moments exceed the working precision")
    shifts = alpha if alpha.shape == (1,) else np.unique(alpha)
    if shifts.size >= 4 and len(g) >= 48:
        shared = _common_shift if allow_iterative and len(g) >= 128 else _shifted_tridiagonal
        try:
            return shared(g, rhs, alpha)
        except linalg.LinAlgError:
            pass  # Judge each shift by itself: only its Cholesky is free of the features' units.
    factors = []
    for shift in shifts:
        # g is symmetric. Its transpose is in column order already.
        work = np.array(g.T if g.flags.c_contiguous else g, dtype=np.float64, order="F", copy=True)
        work.flat[::len(g) + 1] += shift
        factor = linalg.cholesky(work, lower=True, check_finite=False, overwrite_a=True)
        # No eigenvalue is below the shift, but for the rounding of g. That settles most
        # systems, and estimating the condition takes longer than the factorization.
        good = exact and shift > 2e-8 * np.sqrt(len(g)) * (norm + shift)
        if not good and plain:
            rcond, info = lapack.dpocon(factor, norm + shift, uplo="L")
            good = not info and rcond > 1e-8
        if not good and scaled and shift > 0:
            # Without a penalty the solution is a pseudoinverse's: a column that is
            # constant up to rounding must meet the cutoff in _svd, not be scaled up.
            rcond, info = _unit_free_rcond(g, factor, shift)
            good = not info and rcond > 1e-8
        if not good:
            raise linalg.LinAlgError("Shifted normal matrix is poorly conditioned")
        factors.append((alpha == shift, factor))

    def solve(c):
        if len(factors) == 1:
            return linalg.cho_solve((factors[0][1], True), c, check_finite=False)
        result = np.empty_like(c, dtype=np.float64)
        for mask, factor in factors:
            result[:, mask] = linalg.cho_solve((factor, True), c[:, mask], check_finite=False)
        return result

    return solve(rhs), solve


def format_solution(b, device, method, dtype, fit_intercept, xoff, yoff, xanchor, yanchor, exponent=None):
    """Undo centering and response scaling, then restore the public fit dtype."""
    if fit_intercept:
        bias = yoff - xoff @ b
        if yanchor is not None:
            bias += yanchor
        if xanchor is not None:
            bias -= xanchor @ b
    else:
        bias = np.zeros(b.shape[1])
    if exponent is not None:
        b = np.ldexp(b, exponent)
        bias = np.ldexp(bias, exponent)
    coef = np.ascontiguousarray(b.T, dtype=dtype)
    if not coef.flags.writeable:  # A native kernel's bytes; callers may edit coef_ in place.
        coef = coef.copy()
    return RidgeSolution(coef, bias.astype(dtype), device, method)


def host_method(alpha, side, allow_iterative):
    """Name the factorization selected by the host solver."""
    if alpha.size >= 4 and side >= 48 and len(np.unique(alpha)) >= 4:
        return "shared-cholesky" if allow_iterative and side >= 128 else "tridiagonal"
    return "cholesky"


def try_moments(moments, penalties, dtype, fit_intercept, allow_iterative, weights):
    """Solve the validated primal system, or defer to the full design."""
    # The general solver handles a single active row without factorization.
    if fit_intercept and weights is not None and np.count_nonzero(weights) == 1:
        return None
    gram, rhs, xoff, yoff, xanchor, yanchor = moments
    alpha = np.broadcast_to(np.asarray(penalties, dtype=np.float64).ravel(), (rhs.shape[1],))
    try:
        coef, _ = _factor(gram, rhs, alpha, allow_iterative)
    except linalg.LinAlgError:
        return None
    method = host_method(alpha, len(gram), allow_iterative)
    return format_solution(coef, "cpu", method, dtype, fit_intercept, xoff, yoff, xanchor, yanchor)
