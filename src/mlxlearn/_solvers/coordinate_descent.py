"""Dense Lasso and elastic net with certified mixed-precision Gram proposals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import linalg
from scipy.linalg import blas

from .._kernels.ridge_host import (
    adjoint_product,
    collect_coordinate_gram,
    coordinate_sweeps,
    host_coordinate_gram,
    primal_moments,
    residual_statistics,
)
from .ridge import _mean, _working


@dataclass(frozen=True, slots=True)
class CoordinateResult:
    coef: np.ndarray
    intercept: np.ndarray
    gaps: np.ndarray
    iterations: list[int]
    converged: list[bool]
    backend: str
    method: str


def _dual_gap(coef, gradient, residual_energy, l1, l2, positive):
    """Gap for the centered problem with penalties scaled by the sample count."""
    shifted = gradient - l2 * coef
    if l1 == 0:
        projected = np.maximum(gradient, 0) if positive else gradient
        error = projected - l2 * coef
        gap = (error @ error) / (2 * l2) + coef @ (projected - gradient)
    else:
        # The ridge penalty is equivalent to augmenting the design with
        # sqrt(l2) I and the target with zeros. Scale the augmented residual
        # until it is dual feasible for the L1 constraint.
        norm = np.max(shifted if positive else np.abs(shifted))
        scale = l1 / norm if norm > l1 else 1.
        energy = residual_energy + l2 * (coef @ coef)
        slack = np.maximum(l1 * np.abs(coef) - scale * coef * shifted, 0.)
        gap = .5 * (1. - scale)**2 * energy + slack.sum()
    return float(gap) if np.isfinite(gap) else np.inf


def _sweeps(matrix, rhs, initial, l1, l2, tol, energy, max_iter, positive, gram):
    """Use the native sweep when built, with the same updates in NumPy otherwise."""
    result = coordinate_sweeps(matrix, rhs, initial, l1, l2, tol, energy, max_iter, positive, gram)
    if result is not None:
        return result
    coef = initial.copy()
    residual = rhs - coef @ matrix
    diagonal = matrix.diagonal() if gram else np.einsum("ij,ij->i", matrix, matrix)
    for _step in range(max_iter):
        change = 0.
        for j, column in enumerate(matrix):
            old = coef[j]
            rho = (residual[j] if gram else column @ residual) + diagonal[j] * old
            value = max(0., rho - l1) if positive else np.copysign(max(0., abs(rho) - l1), rho)
            coef[j] = value / (diagonal[j] + l2) if diagonal[j]+l2 > 0 else 0.
            delta = coef[j] - old
            if delta:
                residual -= delta * column
                change = max(change, abs(delta))
        if change <= tol * np.max(np.abs(coef)):
            gradient = residual if gram else matrix @ residual
            norm = max(0., energy - coef @ (rhs + residual)) if gram else residual @ residual
            if _dual_gap(coef, gradient, norm, l1, l2, positive) <= tol * energy:
                break
    return coef, _step + 1


def _fit_gram(matrix, rhs, initial, l1, l2, tol, energy, max_iter, positive):
    """Solve a proposed orthant, with coordinate sweeps for uncertain support."""
    diagonal = matrix.diagonal()
    diagonal_energy = diagonal @ diagonal
    coupling = np.einsum("ij,ij->", matrix, matrix) - diagonal_energy
    if max_iter < 20 or (len(diagonal) > 96 and l1 > 0 and coupling < .08*diagonal_energy):
        return _sweeps(matrix, rhs, initial, l1, l2, tol, energy, max_iter, positive, True)
    coef = initial
    passes = 0
    for _ in range(5):
        scores = rhs - matrix @ coef + diagonal * coef
        support = (scores if positive else np.abs(scores)) > l1
        if not support.any():
            candidate = np.zeros_like(coef)
        else:
            sign = np.sign(scores[support])
            system = np.array(matrix[np.ix_(support, support)], order="F")
            system.flat[::len(system)+1] += l2
            try:
                factor = linalg.cho_factor(system, lower=True, check_finite=False, overwrite_a=True)
            except linalg.LinAlgError:
                break
            values = linalg.cho_solve(factor, rhs[support]-l1*sign, check_finite=False)
            candidate = np.zeros_like(coef)
            candidate[support] = np.where(values*sign > 0., values, 0.)
        passes += 1
        gradient = rhs - matrix @ candidate
        norm = max(0., energy - candidate @ (rhs + gradient))
        if _dual_gap(candidate, gradient, norm, l1, l2, positive) <= tol*energy:
            return candidate, passes
        if np.array_equal(candidate, coef):
            break
        coef = candidate
    coef, sweeps = _sweeps(matrix, rhs, coef, l1, l2, tol, energy, max_iter-passes, positive, True)
    return coef, passes+sweeps


def _gram(design):
    # Feed the column-major design directly to SYRK. Passing its transposed
    # view selects a slower BLAS path and can copy the entire design.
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
    design = None

    def working_design():
        nonlocal design
        if design is None:
            if xoff is None and root is None:
                design = np.asfortranarray(X, dtype=np.float64)
            else:
                design = np.empty(X.shape, dtype=np.float64, order="F")
                np.subtract(X, 0. if xoff is None else xoff, out=design, dtype=np.float64)
                if root is not None:
                    design *= root[:, None]
        return design

    def check(coef, column):
        # Certify the coefficients in the precision actually exposed by fit.
        coef = coef.astype(dtype).astype(np.float64, copy=False)
        offset = None if yoff is None else yoff[column:column+1]
        stats = residual_statistics(X, target[:, column], coef, xoff, offset, weights)
        if stats is None:
            a = working_design()
            residual = work_target[:, column] - a @ coef
            stats = a.T @ residual, residual @ residual
        gradient, norm = stats
        return coef, gradient, _dual_gap(coef, gradient, norm, l1, l2, positive)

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
                values, count = _sweeps(proposal, original_rhs.ravel(), initial[0], l1, l2, tighter,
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

    # Try a restricted CPU solve when a single response has only a few
    # significant features. Full gradients can put omitted features back.
    if (not passes and k == 1 and d >= 96 and X.size >= 1 << 20 and l1 > 0 and not force_metal
            and not precompute and max_iter >= 20 and not np.any(initial)):
        original_rhs = adjoint_product(X, work_target, xoff, root)
        if original_rhs is not None:
            rhs = original_rhs.ravel()
            scores = rhs if positive else np.abs(rhs)
            active = scores > l1
            capacity = min(d//4, 96)
            if n < d and np.count_nonzero(active) > capacity:
                # A wide design can have many marginal correlations even
                # when the optimal support is small. Start with the strongest.
                keep = np.argpartition(scores, -32)[-32:]
                active.fill(False)
                active[keep] = True
            remaining = max_iter
            guess = initial[0].copy()
            for _ in range(3):
                if not np.any(active):
                    coef.fill(0.)
                    passes, gaps, converged = [1], [0.], [True]
                    method = "working-set"
                    break
                if np.count_nonzero(active) > capacity or remaining <= 0:
                    break
                offsets = None if xoff is None else xoff[active]
                selected = _working(X[:, active], offsets, root)
                values, used = _fit_gram(_gram(selected), rhs[active], guess[active],
                                         l1, l2, tighter, energy[0], remaining, positive)
                remaining -= used
                guess[active] = values
                guess, gradient, gap = check(guess, 0)
                required = (gradient if positive else np.abs(gradient)) > l1
                if gap <= tol*energy[0] and not np.any(required & ~active):
                    coef[0] = guess
                    passes, gaps, converged = [max_iter-remaining], [gap/n], [True]
                    method = "working-set"
                    break
                if not np.any(required & ~active):
                    break
                active |= required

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
            values, count = _sweeps(fast_gram, original_rhs.ravel(), initial[0], l1, l2, tighter,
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
                guess, used = _fit_gram(gpu_gram, rhs, guess, l1, l2, tighter, energy[0],
                                        remaining, positive)
                remaining -= used
                guess, gradient, gap = check(guess, 0)
                if gap <= tol*energy[0]:
                    coef[0] = guess
                    passes, gaps, converged = [max_iter-remaining], [gap/n], [True]
                    backend, method = "mlx", "metal-gram"
                    break
                if remaining <= 0 or not np.isfinite(gradient).all():
                    break
                # Pin the approximate model's gradient to the true gradient
                # at the current iterate. Coordinate descent can change signs
                # and support in the next solve.
                rhs = gpu_gram @ guess + gradient

    if not passes:
        tall = d <= 1024 and n >= 8*d and max_iter >= 20
        if (d <= 256 and n >= 4*d) or tall:
            moments = primal_moments(X, target, xoff, yoff, weights, coordinate=tall)
            if moments is not None:
                gram, cross = moments
        if gram is None and ((precompute and d <= 2048) or tall):
            a = working_design()
            gram, cross = _gram(a), a.T @ work_target
        if gram is not None and (not np.isfinite(gram).all() or not np.isfinite(cross).all()):
            gram = None
        if gram is None:
            matrix = working_design().T
            targets = work_target
        else:
            matrix = np.ascontiguousarray(gram)
            targets = cross
            method = "gram-coordinate-descent"
        for column in range(k):
            args = (matrix, targets[:, column], initial[column], l1, l2, tighter,
                    energy[column], max_iter, positive)
            values, count = (_sweeps(*args, False) if gram is None else _fit_gram(*args))
            rounded, _, gap = check(values, column)
            if gram is not None and gap > tol*energy[column] and count < max_iter:
                values, extra = _sweeps(
                    working_design().T, work_target[:, column], rounded, l1, l2,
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
