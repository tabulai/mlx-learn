"""Dense Lasso and elastic net with certified mixed-precision Gram proposals."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from scipy import linalg
from scipy.linalg import blas

from .._kernels.ridge_host import (
    adjoint_product,
    collect_coordinate_gram,
    coordinate_sweeps,
    host_coordinate_gram,
    native_sweeps,
    primal_moments,
    residual_statistics,
    row_major,
)
from ._centering import _mean, _working


class CoordinateResult(NamedTuple):
    coef: np.ndarray
    intercept: np.ndarray
    gaps: np.ndarray
    iterations: list[int]
    converged: list[bool]
    backend: str
    method: str


def _rounding(squares, energy):
    """Size of rounding errors in the gradient, from the squared norms of the features and the target."""
    return 8 * np.finfo(np.float64).eps * math.sqrt(energy) * np.sqrt(np.maximum(squares, 0.))


def _dual_gap(coef, gradient, residual_energy, l1, l2, positive, noise=0.):
    """Gap for the centered problem with penalties scaled by the sample count.

    Gradients up to ``noise``, per feature, may be nothing but rounding errors.
    """
    shifted = gradient - l2 * coef
    if l1 == 0:
        projected = np.maximum(gradient, 0) if positive else gradient
        error = projected - l2 * coef
        gap = (error @ error) / (2 * l2) + coef @ (projected - gradient)
    else:
        # The ridge penalty is equivalent to augmenting the design with
        # sqrt(l2) I and the target with zeros. Scale the augmented residual
        # until it is dual feasible for the L1 constraint.
        size = shifted if positive else np.abs(shifted)
        scale = l1 / np.max(size, initial=l1, where=~(size <= l1 + noise))
        energy = residual_energy + l2 * (coef @ coef)
        slack = np.maximum(l1 * np.abs(coef) - scale * coef * shifted, 0.)
        gap = .5 * (1. - scale)**2 * energy + slack.sum()
    return float(gap) if math.isfinite(gap) else math.inf


def _newton(matrix, rhs, coef, gradient, l1, l2, positive):
    """Move to the solution for the nonzero coordinates of a Gram system.

    With an L1 penalty or a bound, coordinates that would change sign stop at
    zero, and a step gets shorter until the objective falls. Repeat without
    those that reached zero.
    """
    def objective(coef, gradient):
        return l1 * np.abs(coef).sum() + .5 * (coef @ (l2*coef - rhs - gradient))

    support = np.flatnonzero(coef)
    while len(support):
        old = coef[support]
        system = matrix[np.ix_(support, support)]
        # The small shift copes with dependent features.
        system.flat[::len(support)+1] += l2 + 1e-10*matrix.diagonal()[support]
        # Units of the features must not look like an ill-conditioned system.
        scale = 1 / np.sqrt(system.diagonal())
        system *= scale
        system *= scale[:, None]
        try:
            step = scale * linalg.solve(system, scale * (gradient[support] - l2*old - l1*np.sign(old)),
                                        assume_a="pos", check_finite=False, overwrite_a=True)
        except linalg.LinAlgError:
            break
        crossing = np.full(len(support), np.inf)
        if l1 > 0 or positive:
            stops = old * (old+step) <= 0
            crossing[stops] = -old[stops] / step[stops]
        shortest = min(1., crossing.min())
        length, best, found = 1., objective(coef, gradient), None
        while True:
            trial = coef.copy()
            trial[support] = np.where(crossing <= length, 0., old + length*step)
            left = rhs - matrix @ trial
            value = objective(trial, left)
            if value < best:
                best, found = value, (trial, left)
            elif found is not None:
                break
            if length <= shortest:
                break
            length = max(shortest, .25*length)
        if found is None:
            break
        coef, gradient = found
        if shortest == 1.:
            break
        support = np.flatnonzero(coef)
    return coef, gradient


def _solve(matrix, rhs, initial, l1, l2, tol, energy, max_iter, positive, gram):
    """Use the native solver when built, and otherwise plain passes in NumPy."""
    result = coordinate_sweeps(matrix, rhs, initial, l1, l2, tol, energy, max_iter, positive, gram)
    if result is not None:
        return result
    coef = initial.copy()
    residual = rhs - coef @ matrix
    diagonal = matrix.diagonal() if gram else np.einsum("ij,ij->i", matrix, matrix)
    noise = _rounding(diagonal, energy)
    for step in range(1, max_iter+1):
        for j, column in enumerate(matrix):
            old = coef[j]
            rho = (residual[j] if gram else column @ residual) + diagonal[j] * old
            value = max(0., rho - l1) if positive else np.copysign(max(0., abs(rho) - l1), rho)
            coef[j] = value / (diagonal[j] + l2) if diagonal[j]+l2 > 0 else 0.
            if coef[j] != old:
                residual -= (coef[j] - old) * column
        gradient = residual if gram else matrix @ residual
        norm = max(0., energy - coef @ (rhs + residual)) if gram else residual @ residual
        if _dual_gap(coef, gradient, norm, l1, l2, positive, noise) <= tol * energy:
            break
        if gram and step > 1 and max_iter >= 20:
            coef, residual = _newton(matrix, rhs, coef, residual, l1, l2, positive)
    return coef, step


def _correlations(X, z, xoff, root, accurate=False):
    """Multiply the transposed design by a vector. Also tells whether float64 was used."""
    if accurate or (X.shape[1] <= 256 and X.nbytes >= 40_000_000):
        products = adjoint_product(X, z, xoff, root)  # on more threads than BLAS uses
        if products is not None:
            return products[:, 0], True
    z = (z if root is None else z * root).astype(X.dtype)
    products = np.dot(z, X).astype(np.float64)
    if xoff is not None:
        products -= xoff * z.sum(dtype=np.float64)
    return products, X.dtype == np.float64


def _gram(design):
    # Feed the column-major design directly to BLAS. Passing its transposed
    # view selects a slower path and can copy the entire design.
    k = design.shape[1]
    if k < 32:
        # Accelerate has a slow path for the SYRK of so few columns, which a
        # general product that adds to a matrix avoids.
        return blas.dgemm(1., design, design, trans_a=1, beta=1., c=np.zeros((k, k), order="F"), overwrite_c=1)
    product = blas.dsyrk(1., design, trans=1, lower=1)
    return product + np.tril(product, -1).T


def solve_coordinate_descent(
    X, y, weights, initial, *, alpha, l1_ratio, fit_intercept, positive,
    precompute, tol, max_iter, use_metal, force_metal, x_center=None, dense_metal=False, first_fit=None,
):
    """Fit each target with an independent ℓ1/ℓ2 objective."""
    n, d = X.shape
    dtype = X.dtype
    target = y.reshape(n, -1)
    k = target.shape[1]
    l1, l2 = (alpha*l1_ratio)*n, (alpha*(1.-l1_ratio))*n
    if not (np.isfinite(l1+l2) and l1+l2 > 0.):
        raise ValueError("Scaled penalties are outside the floating-point range.")
    weights = None if weights is None else np.asarray(weights, dtype=np.float64)
    if weights is not None:
        total = weights.sum()
        if not (np.isfinite(total) and total > 0):
            raise ValueError("Sample weights must have a finite positive sum.")
        weights = (weights / total) * n
    root = None if weights is None else np.sqrt(weights)
    xoff = yoff = xanchor = yanchor = None
    if fit_intercept:
        X, xoff, xanchor = x_center if x_center is not None else _mean(X, weights)
        target, yoff, yanchor = _mean(target, weights)
    work_target = _working(target, yoff, root)
    energy = np.einsum("ij,ij->j", work_target, work_target)
    if not np.isfinite(energy).all():
        raise ValueError("The squared target norm is outside the floating-point range.")
    designs = {}

    def working_design(kind=np.float64):
        if kind not in designs:
            # Sweeps read whole features. Transpose rows in parallel first;
            # the elementwise passes below then run in memory order.
            columns = row_major(X.T).T
            if xoff is None and root is None:
                designs[kind] = np.asfortranarray(columns, dtype=kind)
                return designs[kind]
            owned = columns.dtype == kind and not np.may_share_memory(columns, X)
            design = columns if owned else np.empty(X.shape, dtype=kind, order="F")
            np.subtract(columns, kind(0) if xoff is None else xoff.astype(kind), out=design, dtype=kind)
            if root is not None:
                design *= root.astype(kind)[:, None]
            designs[kind] = design
        return designs[kind]

    def measure(coef, column):
        """Gradient and squared norm of the residual."""
        offset = None if yoff is None else yoff[column:column+1]
        stats = None
        if np.float64 not in designs or X.size >= 1 << 21:
            stats = residual_statistics(X, target[:, column], coef, xoff, offset, weights, minimum=0)
        if stats is None:
            a = working_design()
            residual = work_target[:, column] - a @ coef
            stats = a.T @ residual, residual @ residual
        return stats

    def check(coef, column, last=True):
        # Certify the coefficients in the precision actually exposed by fit.
        rounded = coef.astype(dtype).astype(np.float64, copy=False)
        gradient, norm = measure(rounded, column)
        gap = _dual_gap(rounded, gradient, norm, l1, l2, positive)
        if last and l1 > 0 and tol*energy[column] < gap < np.inf:
            # The rounding of the coefficients or of the products may hide that
            # they solve the problem. The dual solution from before the rounding
            # proves as much, apart from the change of the objective.
            squares = np.einsum("i,ij,ij->j", np.ones(n) if weights is None else weights, X, X, dtype=np.float64)
            noise = _rounding(squares if xoff is None else squares - n*xoff**2, energy[column])
            pull, left = measure(coef, column)
            before = _dual_gap(coef, pull, left, l1, l2, positive, noise)
            penalty = [l1*np.abs(w).sum() + .5*l2*(w @ w) for w in (rounded, coef)]
            gap = min(gap, before + max(0., .5*(norm-left) + penalty[0]-penalty[1]))
        return rounded, gradient, gap

    tighter = tol/8
    coef = np.empty((k, d), dtype=dtype)
    passes = []
    gaps = []
    converged = []
    backend, method = "cpu", "coordinate-descent"
    gram = cross = None
    original_rhs = None

    if first_fit is not None:
        from .._kernels.ridge_aot import cancel_coordinate_statistics, coordinate_statistics

        host, metal = first_fit
        if X.dtype == np.float32 and yanchor is None:
            original_rhs = adjoint_product(X, work_target, xoff)
            proposal = collect_coordinate_gram(host, X, xoff)
            if (original_rhs is not None and np.isfinite(original_rhs).all() and np.isfinite(proposal).all()
                    and np.min(proposal.diagonal()) >= 0):
                values, count = _solve(proposal, original_rhs.ravel(), initial[0], l1, l2, tighter,
                                        energy[0], min(24, max_iter), positive, True)
                rounded = values.astype(dtype)
                # Bound the uncentered dot-product scale before using the
                # compensated GPU residual to check a centered problem.
                signal = energy[0]/n
                trace = np.trace(proposal)/n + (0. if xoff is None else xoff @ xoff)
                shifted_y = 0. if yoff is None else abs(yoff[0])
                if (1e-24 <= signal <= 1e24 and np.isfinite(rounded).all()
                        and (values @ values)*trace <= 4096*signal and shifted_y <= 64*np.sqrt(signal)):
                    stats = coordinate_statistics(metal, X, target, rounded, xoff, yoff)
                    if stats is not None:
                        gap = _dual_gap(rounded.astype(np.float64), *stats, l1, l2, positive)
                        if gap <= .25*tol*energy[0]:
                            coef[0] = rounded
                            passes, gaps, converged = [count], [gap/n], [True]
                            backend, method = "mlx", "metal-verified-gram"
        if not passes:
            cancel_coordinate_statistics(metal)

    if use_metal and dense_metal and k == 1 and weights is None and not precompute and not np.any(initial):
        from .._kernels.ridge_aot import proximal_solution

        proposal = proximal_solution(X, target, l1, l2, xoff, yoff, tol, max_iter, positive)
        if proposal is not None:
            values, count = proposal
            rounded, _, gap = check(values, 0)
            if gap <= .5*tol*energy[0]:
                coef[0] = rounded
                passes, gaps, converged = [count], [gap/n], [True]
                backend, method = "mlx", "metal-proximal"

    # A tall design is replaced by its Gram matrix. With more features, sweeps
    # over the few that matter cost less, and even less in binary32. The check
    # needs no other copy of the design.
    single = native_sweeps and dtype == np.float32 and tol >= 1e-5 and max_iter >= 100
    most = 1024 if k > 1 or not native_sweeps else 320 if single else 768
    tall = d <= most and n >= 8*d and max_iter >= 20
    squared = tall or (d <= 256 and n >= 4*d)

    # Try a restricted CPU solve when a single response has only a few
    # significant features. Full gradients can put omitted features back.
    if (not passes and k == 1 and d >= 96 and X.size >= 1 << 17 and l1 > 0 and not force_metal
            and not precompute and max_iter >= 20 and not np.any(initial)):
        # The fastest products will do to choose features, but not to rule all of them out.
        with np.errstate(all="ignore"):
            for accurate in (False, True):
                scores, reliable = _correlations(X, work_target[:, 0], xoff, root, accurate)
                if not positive:
                    scores = np.abs(scores)
                if reliable or scores.max() > 1.02*l1:
                    break
        active = scores > l1
        capacity = min(d//2, 256)
        if n < d and (candidates := np.count_nonzero(active)) > capacity:
            # A few strong predictors can give many other columns marginal
            # correlations with the target. The energy test alone misses
            # this when several predictors share the signal. Also try a
            # small solve if L1 screens at least half the columns and the
            # strongest scores stand out. Keep ridge-dominated fits out.
            peak = scores.max()
            if l1*peak > l2*energy[0] or (l1 >= l2 and candidates <= d//2
                                         and np.count_nonzero(scores >= .5*peak) <= 32):
                keep = np.argpartition(scores, -32)[-32:]
                active.fill(False)
                active[keep] = True
        if reliable and scores.max() <= l1:  # false for NaN
            # No coefficient leaves zero, and nothing is left to check.
            coef[0] = 0
            passes, gaps, converged = [1], [0.], [True]
            method = "working-set"
        remaining = max_iter
        guess = initial[0].copy()
        for _ in range(0 if passes else 3):
            features = np.flatnonzero(active)
            if features.size > capacity or remaining <= 0:
                break
            if features.size:
                moments = primal_moments(X, target, xoff, yoff, weights, features=features)
                if moments is None:
                    selected = _working(X[:, features], None if xoff is None else xoff[features], root)
                    moments = _gram(selected), selected.T @ work_target
                guess[features], used = _solve(moments[0], moments[1][:, 0], guess[features], l1, l2, tighter,
                                               energy[0], remaining, positive, True)
                remaining -= used
            exact = guess
            guess, gradient, gap = check(exact, 0, last=False)
            missing = ((gradient if positive else np.abs(gradient)) > l1) & ~active
            if not np.any(missing):
                if gap > tol*energy[0]:
                    gap = check(exact, 0)[2]
                if gap <= tol*energy[0]:
                    coef[0] = guess
                    passes, gaps, converged = [max(1, max_iter-remaining)], [gap/n], [True]
                    method = "working-set"
                break
            active |= missing

    if (not passes and k == 1 and weights is None and not precompute and max_iter >= 20 and tol >= 1e-5
            and 32768 <= n <= 131072 and 384 <= d < 768 and X.dtype == np.float32
            and X.flags.c_contiguous and X.flags.aligned):
        if original_rhs is None:
            original_rhs = adjoint_product(X, work_target, xoff)
        fast_gram = None if force_metal else host_coordinate_gram(X, xoff)
        route = "host-gram"
        if fast_gram is None and use_metal and (dense_metal or force_metal) and d % 32 == 0:
            from .._kernels.ridge_aot import coordinate_gram

            fast_gram = coordinate_gram(X, xoff)
            route = "metal-hybrid-gram"
        if (fast_gram is not None and original_rhs is not None and np.isfinite(original_rhs).all()
                and np.isfinite(fast_gram).all() and np.min(fast_gram.diagonal()) >= 0):
            # For manageable coupling, a few direct sweeps can solve the
            # proposal without factoring successive active orthants.
            values, count = _solve(fast_gram, original_rhs.ravel(), initial[0], l1, l2, tighter,
                                    energy[0], min(24, max_iter), positive, True)
            rounded, _, gap = check(values, 0)
            if gap <= tol*energy[0]:
                coef[0] = rounded
                passes, gaps, converged = [count], [gap/n], [True]
                backend, method = ("cpu" if route == "host-gram" else "mlx"), route

    if (not passes and use_metal and k == 1 and max_iter >= 20 and tol > 0
            and (128 if force_metal else 384) <= d <= min(1024, n)):
        from .._kernels.ridge_gram import precompiled_primal_gram, ridge_gram

        offsets = {"x_offset": xoff, "y_offset": yoff, "sqrt_weight": root}
        gpu_gram, gpu_rhs = precompiled_primal_gram(X, target, **offsets)
        if gpu_gram is None and force_metal and n >= 2048:
            from .._common.device import gpu_available

            if gpu_available():
                gpu_gram, gpu_rhs = ridge_gram(X, target, **offsets)
        if (gpu_gram is not None and np.isfinite(gpu_gram).all() and np.isfinite(gpu_rhs).all()
                and np.min(gpu_gram.diagonal()) >= 0):
            rhs = gpu_rhs.ravel()
            guess = initial[0]
            remaining = max_iter
            for _ in range(3):
                guess, used = _solve(gpu_gram, rhs, guess, l1, l2, tighter, energy[0],
                                     remaining, positive, True)
                remaining -= used
                guess, gradient, gap = check(guess, 0, last=False)
                if gap <= tol*energy[0]:
                    coef[0] = guess
                    passes, gaps, converged = [max(1, max_iter-remaining)], [gap/n], [True]
                    backend, method = "mlx", "metal-gram"
                    break
                if remaining <= 0 or not np.isfinite(gradient).all():
                    break
                # Pin the approximate model's gradient to the true gradient
                # at the current iterate. Coordinate descent can change signs
                # and support in the next solve.
                rhs = gpu_gram @ guess + gradient

    if not passes:
        if squared:
            moments = primal_moments(X, target, xoff, yoff, weights, wide=tall)
            if moments is not None:
                gram, cross = moments
        if gram is None and ((precompute and d <= 2048) or (tall and (k > 1 or not native_sweeps))):
            a = working_design()
            gram, cross = _gram(a), a.T @ work_target
        if gram is not None and (not np.isfinite(gram).all() or not np.isfinite(cross).all()):
            gram = None
        single = single and gram is None
        if gram is None:
            matrix = working_design(np.float32 if single else np.float64).T
            targets = work_target
        else:
            matrix = np.ascontiguousarray(gram)
            targets = cross
            method = "gram-coordinate-descent"
        for column in range(k):
            values, count = _solve(matrix, targets[:, column], initial[column], l1, l2, tighter,
                                   energy[column], max_iter, positive, gram is not None)
            rounded, _, gap = check(values, column)
            if (single or gram is not None) and gap > tol*energy[column] and count < max_iter:
                values, extra = _solve(
                    working_design().T, work_target[:, column],
                    rounded if np.isfinite(gap) else initial[column], l1, l2,
                    tighter, energy[column], max_iter-count, positive, False,
                )
                count += extra
                rounded, _, gap = check(values, column)
            coef[column] = rounded
            passes.append(count)
            gaps.append(gap/n)
            converged.append(gap <= tol*energy[column])

    intercept = np.zeros(k)
    if fit_intercept:
        intercept = yoff - coef @ xoff
        if yanchor is not None:
            intercept += yanchor
        if xanchor is not None:
            intercept -= coef @ xanchor
    if not (np.isfinite(coef).all() and np.isfinite(intercept.astype(dtype)).all()):
        raise ValueError("Coordinate descent returned non-finite coefficients or intercept.")
    return CoordinateResult(coef, intercept.astype(dtype), np.asarray(gaps, dtype=dtype),
                            passes, converged, backend, method)
