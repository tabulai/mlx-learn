"""Numerical and public-API regressions for dense Ridge on CPU and Metal."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import linalg, sparse
from sklearn.base import clone
from sklearn.linear_model import Ridge as SkRidge

from mlxlearn import config_context, gpu_available, patch_sklearn, unpatch_sklearn
from mlxlearn.linear_model import Ridge


@pytest.fixture(params=["cpu", "gpu"])
def device(request):
    if request.param == "gpu" and not gpu_available():
        pytest.skip("Metal unavailable")
    with config_context(device=request.param):
        yield request.param


def _reference(X, y, Q, alpha, *, intercept=True, weights=None):
    """Independent float64 augmented least squares, without forming any Gram matrix."""
    x = np.asarray(X, dtype=np.float64)
    q = np.asarray(Q, dtype=np.float64)
    targets = np.asarray(y, dtype=np.float64).reshape(len(x), -1)
    if weights is None:
        weights = np.ones(len(x))
    if intercept:
        # Removing an anchor before computing the mean retains small differences on
        # heavily translated inputs; evaluate predictions in those same coordinates.
        anchor = x[0].copy()
        x = x - anchor
        q = q - anchor
        center = np.average(x, axis=0, weights=weights)
        x = x - center
        q = q - center
        y_mean = np.average(targets, axis=0, weights=weights)
    else:
        y_mean = np.zeros(targets.shape[1])
    root = np.sqrt(weights)[:, None]
    weighted_x = root * x
    weighted_y = root * (targets - y_mean)
    penalties = np.broadcast_to(alpha, (targets.shape[1],))
    coefs = []
    for target, penalty in enumerate(penalties):
        design = np.vstack((weighted_x, np.sqrt(penalty) * np.eye(x.shape[1])))
        rhs = np.concatenate((weighted_y[:, target], np.zeros(x.shape[1])))
        coef = linalg.lstsq(design, rhs, cond=max(design.shape)*np.finfo(float).eps,
                            lapack_driver="gelss")[0]
        coefs.append(coef)
    coefs = np.array(coefs)
    predictions = q @ coefs.T + y_mean
    if np.ndim(y) == 1:
        return coefs[0], predictions[:, 0]
    return coefs, predictions


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape, intercept, weighted", [
    ((341, 63), True, True),
    ((51, 79), False, True),
    ((23, 71), True, False),
])
def test_multioutput_primal_and_dual_against_weighted_reference(rng, device, dtype, shape, intercept, weighted):
    n, p = shape
    X = rng.standard_normal(shape).astype(dtype)
    Q = rng.standard_normal((17, p)).astype(dtype)
    Y = (X @ rng.standard_normal((p, 5)) + rng.normal(size=(n, 5)) + 4).astype(dtype)
    penalties = np.array([0.125, 6.0, 0.5, 1.0, 0.125], dtype=dtype)
    weights = rng.uniform(0.1, 2.5, n).astype(dtype) if weighted else None
    if weighted:
        weights[::7] = 0
        # These points must contribute neither to the mean nor to the solve.
        X[::7] += 750
        Y[::7] -= 2000
    X.setflags(write=False)
    coefs, predictions = _reference(X, Y, Q, penalties, intercept=intercept, weights=weights)
    model = Ridge(alpha=penalties, fit_intercept=intercept).fit(X, Y.tolist(), sample_weight=weights)
    assert model.coef_.dtype == dtype
    assert model.predict(Q).dtype == dtype
    assert model.n_features_in_ == p
    tol = 1e-4 if dtype == np.float32 else 1e-7
    np.testing.assert_allclose(model.coef_, coefs, atol=tol, rtol=tol)
    np.testing.assert_allclose(model.predict(Q), predictions, atol=tol*3, rtol=tol)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_well_conditioned_forced_device_really_used(rng, device, dtype):
    X = rng.standard_normal((8192, 128)).astype(dtype)
    Q = rng.standard_normal((37, 128)).astype(dtype)
    y = (X @ rng.normal(size=128) + rng.normal(size=len(X)) + 1).astype(dtype)
    model = Ridge(alpha=9.0).fit(X, y)
    assert model.execution_backend_ == ("mlx" if device == "gpu" else "cpu")
    ref = SkRidge(alpha=9.0, solver="cholesky").fit(X.astype(np.float64), y.astype(np.float64))
    tol = 7e-5 if dtype == np.float32 else 1e-7
    np.testing.assert_allclose(model.coef_, ref.coef_, atol=tol, rtol=tol)
    np.testing.assert_allclose(model.predict(Q), ref.predict(Q.astype(np.float64)), atol=tol*5, rtol=tol)


def test_large_centered_metal_fit_matches_closed_form_without_reference_factorization(rng):
    if not gpu_available():
        pytest.skip("Metal unavailable")
    # Orthogonal columns with distinct scales and a known multi-target Ridge
    # solution. 4096 x 256 is large enough to exercise a matrix-free fit.
    pattern = linalg.hadamard(512, dtype=np.float64)[:, 1:257]
    X = np.tile(pattern, (8, 1)) * np.linspace(0.5, 1.5, 256)
    beta = rng.normal(size=(256, 3))
    penalties = np.array([0.25, 19.0, 1300.0])
    Y = X @ beta + np.array([1.0, 2.0, -4.0])
    with config_context(device="gpu"):
        model = Ridge(alpha=penalties).fit(X, Y)
    assert model.execution_backend_ == "mlx"
    norms = (len(X) * np.square(X[0]))[:, None]
    expected = (beta * norms / (norms + penalties)).T
    np.testing.assert_allclose(model.coef_, expected, atol=1e-7, rtol=1e-7)
    Q = rng.normal(size=(23, 256))
    np.testing.assert_allclose(model.predict(Q), Q @ expected.T + [1, 2, -4], atol=1e-6, rtol=1e-7)


def test_large_shifted_weighted_weak_direction_on_metal(rng):
    if not gpu_available():
        pytest.skip("Metal unavailable")
    # The Gram of the nearly repeated columns loses its weak direction in
    # float32 even after the common offset is safely removed. Orthogonal
    # signed rows give an exact weighted solution in sum/difference coordinates.
    n, d = 4096, 256
    pattern = linalg.hadamard(512, dtype=np.float64)[:, 1:d+1]
    H = np.tile(pattern, (8, 1))
    weights = np.repeat([0., 1., 2., 3., 1., 1., 2., 1.], len(pattern))
    delta = 2.0**-13
    centered = H.copy()
    centered[:, 0] = H[:, 0] + delta*H[:, 1]
    centered[:, 1] = H[:, 0] - delta*H[:, 1]
    offset = 2.0**24
    X = centered + offset
    y = 1.5*H[:, 0] - 0.75*H[:, 1] + 0.5*H[:, 2] + 2.0
    assert X.shape == (n, d)
    alpha = 2.0**-16
    mass = weights.sum()
    common = 1.5*mass / (2*mass + alpha)
    weak = -0.75*mass*delta / (2*mass*delta**2 + alpha)
    expected = np.zeros(d)
    expected[:3] = [common+weak, common-weak, 0.5*mass/(mass+alpha)]
    with config_context(device="gpu"):
        model = Ridge(alpha=alpha).fit(X, y, sample_weight=weights)
    np.testing.assert_allclose(model.coef_, expected, rtol=1e-7, atol=1e-6)
    # Distinct held-out combinations probe the two weak coordinates without
    # exposing the reference to cancellation from the feature offset.
    Q = rng.choice([-1., 1.], size=(32, d))
    u, v = Q[:, 0].copy(), Q[:, 1].copy()
    Q[:, 0], Q[:, 1] = u + delta*v, u - delta*v
    np.testing.assert_allclose(model.predict(Q + offset), Q @ expected + 2.0, atol=2e-4, rtol=1e-7)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_translated_design_survives_float32_gpu_upload(rng, device, dtype):
    # Each float64 column would become constant if converted to float32 before
    # centering. float32 retains the small variation at its own smaller offset.
    shift = 2.0**12 if dtype == np.float32 else 2.0**36
    X = (shift + rng.normal(scale=0.25, size=(2001, 12))).astype(dtype)
    Q = (shift + rng.normal(scale=0.25, size=(33, 12))).astype(dtype)
    beta = rng.normal(size=X.shape[1])
    y = ((X.astype(np.float64)-shift) @ beta + 2).astype(dtype)
    weights = rng.uniform(0.25, 2.0, len(X)).astype(dtype)
    weights[::11] = 0
    model = Ridge(alpha=0.2).fit(X, y, sample_weight=weights)
    coef, predictions = _reference(X, y, Q, 0.2, weights=weights)
    np.testing.assert_allclose(model.coef_, coef, atol=1e-4, rtol=1e-4)
    # Residual cancellation in X @ coef + intercept is visible at these offsets
    # even with accurate coefficients and a correctly rounded intercept.
    tolerance = 0.02 if dtype == np.float32 else 5e-4
    np.testing.assert_allclose(model.predict(Q), predictions, atol=tolerance, rtol=1e-4)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_small_penalty_preserves_nearly_collinear_direction(rng, device, dtype):
    X = rng.normal(size=(1800, 22)).astype(dtype)
    Q = rng.normal(size=(49, 22)).astype(dtype)
    for points in (X, Q):
        points[:, 1] = points[:, 0] + 4e-4 * points[:, 1]
    y = ((X[:, 1].astype(float) - X[:, 0].astype(float)) / 4e-4 + 3).astype(dtype)
    alpha = 3e-5
    model = Ridge(alpha=alpha).fit(X, y)
    coef, predictions = _reference(X, y, Q, alpha)
    np.testing.assert_allclose(model.coef_, coef, rtol=2e-4, atol=2e-4)
    np.testing.assert_allclose(model.predict(Q), predictions, rtol=2e-4, atol=2e-3)


@pytest.mark.parametrize("n,p", [(144, 4), (8, 36)])
def test_rank_deficiency_and_zero_or_tiny_target_penalties(device, n, p):
    t = np.tile([-1., 1.], n//2)
    X = np.zeros((n, p))
    X[:, 0] = X[:, 1] = t
    slopes = np.array([2., -3., 4.])
    biases = np.array([1., 8., -4.])
    y = t[:, None] * slopes + biases
    penalties = np.array([0., 1e-12, 3.])
    model = Ridge(alpha=penalties).fit(X, y)
    # The equal columns split their joint coefficient equally in both the
    # regularized solution and the minimum-norm zero-penalty limit.
    expected = np.zeros((len(slopes), p))
    expected[:, :2] = (slopes*n/(2*n + penalties))[:, None]
    np.testing.assert_allclose(model.coef_, expected, rtol=2e-7, atol=2e-7)
    np.testing.assert_allclose(model.intercept_, biases, atol=1e-9)
    np.testing.assert_allclose(model.predict(X[:3]), X[:3] @ expected.T + biases, atol=1e-8)
    zero = Ridge(alpha=0.).fit(X, y[:, 0])
    np.testing.assert_allclose(zero.coef_, expected[0], atol=2e-7)


def test_strictly_positive_penalty_preserves_small_nonzero_singular_direction(device):
    # A numerical-rank cutoff for the zero-alpha pseudoinverse would discard
    # the second column, although the regularized optimum is exactly one half.
    t = 2.0**-55
    X = np.array([[1., 0.], [-1., 0.], [0., t], [0., -t]])
    model = Ridge(alpha=2*t*t, fit_intercept=False).fit(X, X[:, 1].copy())
    np.testing.assert_allclose(model.coef_, [0., 0.5], atol=1e-14)


def test_float64_small_targets_survive_mixed_precision_certificate(device):
    X = np.tile([1., -1.], 32).reshape(-1, 1)
    # Binary32 loses both small targets entirely. For the tiniest one even
    # squaring a float64 residual to compute its L2 norm underflows.
    scales = np.array([1., 1e-50, 1e-200])
    Y = X * scales
    model = Ridge(fit_intercept=False).fit(X, Y)
    np.testing.assert_allclose(model.coef_[:, 0] / scales, 64/65, rtol=1e-8)


def test_single_effective_row_centers_to_zero_design(rng, device):
    X = rng.normal(size=(40, 11))
    y = rng.normal(size=(40, 2))
    weights = np.zeros(len(X))
    weights[4] = 3.0
    for alpha in (np.zeros(2), np.array([0.0, 7.0])):
        model = Ridge(alpha=alpha).fit(X, y, sample_weight=weights)
        np.testing.assert_allclose(model.coef_, 0.0, atol=1e-12)
        np.testing.assert_allclose(model.predict(X[:3]), np.broadcast_to(y[4], (3, 2)), atol=1e-12)


@pytest.mark.parametrize("intercept", [False, True])
def test_all_zero_weights_follow_installed_sklearn(intercept):
    X = np.arange(12.).reshape(6, 2)
    y = np.arange(6.)
    weights = np.zeros(len(y))
    try:
        stock = SkRidge(fit_intercept=intercept).fit(X, y, sample_weight=weights)
    except (ValueError, ZeroDivisionError) as exc:
        with pytest.raises(type(exc)):
            Ridge(fit_intercept=intercept).fit(X, y, sample_weight=weights)
    else:
        model = Ridge(fit_intercept=intercept).fit(X, y, sample_weight=weights)
        np.testing.assert_array_equal(model.coef_, stock.coef_)
        np.testing.assert_array_equal(model.predict(X), stock.predict(X))


def test_finite_float64_design_with_gram_beyond_float32(rng, device):
    X = rng.normal(size=(500, 24)) * 1e20
    Q = rng.normal(size=(20, 24)) * 1e20
    y = X @ (rng.normal(size=24) * 1e-20)
    alpha = 1e40
    model = Ridge(alpha=alpha).fit(X, y)
    coef, predictions = _reference(X, y, Q, alpha)
    np.testing.assert_allclose(model.coef_*1e20, coef*1e20, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(model.predict(Q), predictions, rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize("column", [False, True])
def test_single_target_public_shapes_follow_installed_sklearn(rng, column):
    X = rng.normal(size=(70, 9))
    y = rng.normal(size=(70, 1) if column else 70)
    model = clone(Ridge(solver="cholesky")).fit(X, y, sample_weight=1.5)
    stock = SkRidge(solver="cholesky").fit(X, y, sample_weight=1.5)
    for result, expected in [(model.coef_, stock.coef_), (model.intercept_, stock.intercept_),
                             (model.predict(X[:4]), stock.predict(X[:4]))]:
        assert np.shape(result) == np.shape(expected)
        np.testing.assert_allclose(result, expected, atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize("kind", ["sparse", "positive", "lsqr"])
def test_patch_delegates_unsupported_calls_and_unpatches(rng, kind):
    import sklearn.linear_model as linear

    X = rng.normal(size=(60, 5))
    y = rng.normal(size=len(X))
    if kind == "sparse":
        X = sparse.csr_matrix(X)
    params = {"positive": kind == "positive", "solver": "lsqr" if kind == "lsqr" else "auto"}
    stock = SkRidge(**params).fit(X, y)
    patch_sklearn(["Ridge"])
    assert linear.Ridge is not SkRidge
    model = linear.Ridge(**params).fit(X, y)
    assert model.execution_backend_ == "sklearn"
    np.testing.assert_allclose(model.predict(X), stock.predict(X), rtol=1e-10, atol=1e-10)
    unpatch_sklearn(["Ridge"])
    assert linear.Ridge is SkRidge


def test_refit_after_stock_delegation_uses_new_settings(rng):
    import sklearn.linear_model as linear

    X = rng.normal(size=(120, 4))
    y = X @ np.array([-1., 2., -0.5, 0.1])
    patch_sklearn(["Ridge"])
    model = linear.Ridge(positive=True).fit(X, y)
    assert model.execution_backend_ == "sklearn"
    model.set_params(positive=False, alpha=0.2)
    with config_context(device="cpu"):
        model.fit(X, y)
    ref = SkRidge(alpha=0.2).fit(X, y)
    np.testing.assert_allclose(model.predict(X[:6]), ref.predict(X[:6]), atol=1e-9)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("weighted, centered", [(False, False), (True, True)])
def test_native_column_means_and_single_target_gradients(rng, dtype, weighted, centered):
    pytest.importorskip("mlxlearn._kernels._ridge_cpu_native")
    from mlxlearn._kernels.ridge_host import column_mean, single_gradient

    # The native column accumulators and the dot products have different SIMD
    # widths. An odd feature count exercises both scalar tails.
    X = rng.normal(size=(1057, 129)).astype(dtype)
    target = rng.normal(size=len(X)).astype(dtype)
    b = rng.normal(size=X.shape[1])
    weights = None
    if weighted:
        weights = rng.uniform(0.25, 2.0, len(X))
        weights[::9] = 0
    x64 = X.astype(np.float64)
    mean = np.average(x64, axis=0, weights=weights)
    np.testing.assert_allclose(column_mean(X, weights), mean, rtol=1e-13, atol=2e-15)
    xoff = mean if centered else None
    yoff = np.average(target.astype(float), weights=weights) if centered else None
    xc = x64 - xoff if centered else x64
    for y in (target, None):
        residual = -(xc @ b)
        if y is not None:
            residual += y.astype(float) - (yoff if centered else 0)
        if weighted:
            residual *= weights
        expected = xc.T @ residual
        got = single_gradient(X, y, b, xoff=xoff, yoff=yoff, weights=weights)
        assert got.shape == (X.shape[1], 1)
        np.testing.assert_allclose(got[:, 0], expected, rtol=1e-12, atol=8e-12)


@pytest.mark.parametrize("shape, dual", [((1091, 73), False), ((73, 1077), True)])
def test_metal_gram_preserves_translated_strided_inputs_and_edge_tiles(rng, shape, dual):
    if not gpu_available():
        pytest.skip("Metal unavailable")
    from mlxlearn._kernels.ridge_gram import ridge_gram

    n, d = shape
    anchor = np.where(np.arange(d) % 2, 1e16, -1e16)
    X = (anchor + 2*rng.integers(-16, 17, size=shape))[::-1, ::-1]
    X.setflags(write=False)
    offset = anchor[::-1]
    yoff = np.array([-1e16, 1e16])
    Y = (yoff + 2*rng.integers(-16, 17, size=(n, 2)))[::-1]
    root_weights = rng.choice([0., 0.5, 1., 2.], size=n)
    # The centered, weighted values and all their partial dot products are
    # exactly representable in binary32. Both off-diagonal tiles and the tail
    # on the diagonal must agree with the direct result, including bit symmetry.
    a = (X - offset) * root_weights[:, None]
    t = (Y - yoff) * root_weights[:, None]
    gram, rhs = ridge_gram(X, Y, dual=dual, x_offset=offset, y_offset=yoff, sqrt_weight=root_weights)
    np.testing.assert_array_equal(gram, a @ a.T if dual else a.T @ a)
    if dual:
        assert rhs is None
    else:
        np.testing.assert_array_equal(rhs, a.T @ t)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_native_weighted_primal_moments_with_offsets_and_multiple_targets(rng, dtype):
    pytest.importorskip("mlxlearn._kernels._ridge_cpu_native")
    from mlxlearn._kernels.ridge_host import primal_moments

    n, d = 1093, 129
    X = (rng.normal(size=(n, d)) + 135.25).astype(dtype)
    Y = (rng.normal(size=(n, 3)) + [-40., 20., 100.]).astype(dtype)
    weights = rng.uniform(0.125, 3., n)
    weights[::15] = 0.
    xoff = np.average(X.astype(float), axis=0, weights=weights)
    yoff = np.average(Y.astype(float), axis=0, weights=weights)
    a = (X.astype(float)-xoff) * np.sqrt(weights[:, None])
    b = (Y.astype(float)-yoff) * np.sqrt(weights[:, None])
    gram, rhs = primal_moments(X, Y, xoff, yoff, weights)
    np.testing.assert_allclose(gram, a.T @ a, rtol=5e-13, atol=4e-12)
    np.testing.assert_allclose(rhs, a.T @ b, rtol=5e-13, atol=4e-12)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("center", [True, False])
def test_small_direct_solve_preserves_precision_and_output_mutability(rng, dtype, center, monkeypatch):
    pytest.importorskip("mlxlearn._kernels._ridge_cpu_native")
    from mlxlearn._solvers import ridge

    # The generic solve must be unnecessary for this well-conditioned problem.
    monkeypatch.setattr(ridge, "solve_ridge", lambda *a, **kw: pytest.fail("Unexpected fallback"))
    anchor = 32. if dtype == np.float32 else 2.**29
    X = rng.normal(size=(175, 17)).astype(dtype)
    if center:
        X += anchor * np.where(np.arange(X.shape[1]) % 2, 1., -1.)
    y = rng.normal(size=(len(X), 1)).astype(dtype)
    X.setflags(write=False)
    y.setflags(write=False)
    coef, pred = _reference(X, y, X[:8], 0.5, intercept=center)
    with config_context(device="cpu"):
        model = Ridge(alpha=0.5, fit_intercept=center).fit(X, y)
    assert model.coef_.dtype == dtype
    np.testing.assert_allclose(model.coef_, coef[0], rtol=1e-6, atol=2e-8)
    np.testing.assert_allclose(model.predict(X[:8]), pred[:, 0], rtol=1e-6, atol=3e-6)
    model.coef_[0] += 1
    if center:
        model.intercept_[0] += 1


def test_small_direct_solve_defers_ill_conditioned_systems(rng):
    pytest.importorskip("mlxlearn._kernels._ridge_cpu_native")
    from mlxlearn._solvers.ridge_small import try_small_ridge

    X = rng.normal(size=(200, 7))
    X[:, -1] = X[:, 0] + 1e-5*rng.normal(size=len(X))
    y = X @ rng.normal(size=X.shape[1])
    alpha = 1e-10
    assert try_small_ridge(X, y, alpha) is None
    expected, _ = _reference(X, y, X[:2], alpha)
    with config_context(device="cpu"):
        model = Ridge(alpha=alpha).fit(X, y)
    np.testing.assert_allclose(model.coef_, expected, rtol=1e-8, atol=1e-8)


def test_translation_excludes_zero_weight_outlier_from_centering(device):
    X = np.array([[1e20, 1.], [0., 1.], [1., 1.], [2., 1.]])
    y = np.array([0., 0., 1., 2.])
    model = Ridge().fit(X, y, sample_weight=[0., 1., 1., 1.])
    np.testing.assert_allclose(model.coef_, [2/3, 0.], rtol=1e-10, atol=1e-10)
    assert model.intercept_ == pytest.approx(1/3)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_native_forward_adjoint_and_finite_validation(rng, dtype):
    pytest.importorskip("mlxlearn._kernels._ridge_cpu_native")
    from mlxlearn._kernels.ridge_host import adjoint_product, checked_dense_arrays, forward_product

    X = (23. + rng.normal(size=(1033, 129))).astype(dtype)
    off = np.mean(X, axis=0, dtype=np.float64)
    scales = rng.choice([0., 0.25, 1.5], len(X))
    design = (X.astype(float) - off) * scales[:, None]
    z = rng.normal(size=(len(X), 1))
    b = rng.normal(size=(X.shape[1], 1))
    np.testing.assert_allclose(forward_product(X, b, off, scales), design @ b, atol=2e-12, rtol=1e-12)
    np.testing.assert_allclose(adjoint_product(X, z, off, scales), design.T @ z, atol=2e-12, rtol=1e-12)

    y = z.astype(dtype)
    assert checked_dense_arrays(X, y)
    for i, j, bad in [(0, 0, np.inf), (518, 64, -np.inf), (1032, 128, np.nan)]:
        original = X[i, j]
        X[i, j] = bad
        assert not checked_dense_arrays(X, y)
        X[i, j] = original
    y[-1] = np.nan
    assert not checked_dense_arrays(X, y)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_wide_host_reductions_preserve_row_and_simd_tails(rng, dtype):
    pytest.importorskip("mlxlearn._kernels._ridge_cpu_native")
    from mlxlearn._kernels.ridge_host import adjoint_product, forward_product, single_gradient

    x = rng.normal(size=(133, 4099)).astype(dtype)
    offset = x.mean(axis=0, dtype=np.float64)
    centered = x.astype(np.float64) - offset
    b = rng.normal(size=(x.shape[1], 1))
    y = rng.normal(size=(len(x), 1))
    weight = rng.uniform(0.2, 1.0, size=(len(x), 1))
    weight[::7] = 0.
    expected = centered @ b
    gradient = single_gradient(x, y, b, offset, 0.5, weight)
    np.testing.assert_allclose(gradient, centered.T @ (weight * (y - 0.5 - expected)), atol=2e-10)
    np.testing.assert_allclose(forward_product(x, b, offset, weight), weight * expected, atol=2e-12)
    np.testing.assert_allclose(adjoint_product(x, y, offset, weight), centered.T @ (weight * y), atol=2e-12)


def test_metal_wide_hessian_vector_product_on_tail_tiles(rng):
    if not gpu_available():
        pytest.skip("Metal unavailable")
    import mlx.core as mx

    from mlxlearn._kernels.ridge_gram import _wide_hvp

    X = rng.normal(size=(131, 4100)).astype(np.float32)
    b = rng.normal(size=(4100, 1)).astype(np.float32)
    alpha = 0.625
    x64 = X.astype(float)
    expected = x64.T @ (x64 @ b) + alpha*b.astype(float)
    result = np.asarray(_wide_hvp(mx.array(X), mx.array(b), mx.array([[alpha]])))
    assert result.shape == expected.shape
    assert np.linalg.norm(result - expected) < 2e-6*np.linalg.norm(expected)


def test_metal_tall_narrow_gram_and_single_target_reduction(rng):
    if not gpu_available():
        pytest.skip("Metal unavailable")
    from mlxlearn._kernels.ridge_gram import ridge_gram

    n, d = 32_769, 9
    X = (rng.integers(-4, 5, size=(n, d)) + 10).astype(np.float32)
    Y = (rng.integers(-4, 5, size=(n, 1)) - 20).astype(np.float32)
    weights = rng.choice([0., 0.5, 1.], size=n)
    xoff = np.full(d, 10.)
    yoff = np.array([-20.])
    # Integer inputs and binary weights make all partial sums exactly
    # representable. The final partial holds one extra observation.
    a = (X-xoff) * weights[:, None]
    t = (Y-yoff) * weights[:, None]
    gram, rhs = ridge_gram(X, Y, x_offset=xoff, y_offset=yoff, sqrt_weight=weights)
    np.testing.assert_array_equal(gram, a.T @ a)
    np.testing.assert_array_equal(rhs, a.T @ t)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_metal_nystrom_preconditioner_for_correlated_rows(rng, dtype):
    if not gpu_available():
        pytest.skip("Metal unavailable")
    n, d, rank = 4096, 512, 12
    basis, _ = np.linalg.qr(rng.normal(size=(d, rank)))
    X = (8./np.sqrt(n) * (rng.normal(size=(n, rank)) @ basis.T)
         + 0.003*rng.normal(size=(n, d))).astype(dtype)
    y = (X @ rng.normal(size=d) + 0.01*rng.normal(size=n) + 2.).astype(dtype)
    with config_context(device="gpu"):
        model = Ridge().fit(X, y)
    assert model.execution_backend_ == "mlx"
    assert model.ridge_method_ == "metal-nystrom-cg"
    # Positive shift bounds the conditioned system away from singularity.
    # A direct float64 solve checks the sketched iterations independently.
    xc = X.astype(float) - X.mean(axis=0, dtype=float)
    yc = y.astype(float) - y.mean(dtype=float)
    expected = linalg.solve(xc.T @ xc + np.eye(d), xc.T @ yc, assume_a="pos")
    tol = 1e-5 if dtype == np.float32 else 2e-9
    assert np.linalg.norm(model.coef_ - expected) < tol*np.linalg.norm(expected)


def test_automatic_narrow_fit_avoids_metal_discovery(rng, monkeypatch):
    from mlxlearn._common import base

    def unexpected_device_probe(*args):
        pytest.fail("narrow automatic Ridge fits can select the CPU before probing Metal")

    monkeypatch.setattr(base, "resolve_device", unexpected_device_probe)
    x = rng.standard_normal((16_384, 128), dtype=np.float32)
    model = Ridge().fit(x, x[:, 1] + x[:, 2])
    assert model.execution_backend_ == "cpu"
