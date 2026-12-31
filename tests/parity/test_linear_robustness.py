"""Ridge, Lasso and ElasticNet on the kinds of data where their fast routes can fail."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from sklearn import linear_model as stock
from sklearn.utils._param_validation import InvalidParameterError

from mlxlearn import config_context
from mlxlearn import linear_model as ours
from mlxlearn._solvers.ridge import _factor
from mlxlearn.exceptions import MLXLearnFallbackWarning
from mlxlearn.patching import _estimators as patched

PENALIZED = ["Ridge", "Lasso", "ElasticNet"]


def _dependent(kind, rows=20000):
    """Columns with exact linear dependencies, and a target that uses them."""
    rng = np.random.default_rng(11)
    base = rng.normal(size=(rows, 12))
    if kind == "one-hot":  # with an intercept, each block of dummies sums to a constant
        X = np.hstack([np.eye(9)[rng.integers(0, 9, rows)], np.eye(7)[rng.integers(0, 7, rows)], base[:, :4]])
    elif kind == "sum":
        X = np.column_stack([base, base.sum(axis=1)])
    elif kind == "affine":
        X = np.hstack([base, 3.0 * base[:, :5] + 7.0])
    else:  # low rank
        X = base[:, :5] @ rng.normal(size=(5, 20))
    return X, X @ rng.normal(size=X.shape[1]) / X.shape[1] + rng.normal(size=rows)


def _objective(name, model, X, y):
    residual = y.astype(np.float64) - X.astype(np.float64) @ np.asarray(model.coef_, np.float64) - model.intercept_
    w, alpha = np.asarray(model.coef_, np.float64), model.alpha
    if name == "Ridge":
        return residual @ residual + alpha * w @ w
    ratio = 1.0 if name == "Lasso" else model.l1_ratio
    return residual @ residual / (2 * len(y)) + alpha * (ratio * np.abs(w).sum() + (1 - ratio) / 2 * w @ w)


@pytest.mark.parametrize("name", PENALIZED)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("kind", ["one-hot", "sum", "affine", "low rank"])
def test_dependent_columns_reach_scikit_learns_objective(name, dtype, kind):
    X, y = _dependent(kind)
    X, y = X.astype(dtype), y.astype(dtype)
    for alpha in (1e-3, 0.03, 1.0):
        options = {"alpha": alpha} if name == "Ridge" else {"alpha": alpha, "tol": 1e-6, "max_iter": 5000}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # scikit-learn's own convergence warnings
            reference = _objective(name, getattr(stock, name)(**options).fit(X, y), X, y)
        for module in (ours, patched):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = getattr(module, name)(**options).fit(X, y)
            assert _objective(name, model, X, y) <= reference * (1 + (2e-6 if dtype == np.float32 else 1e-8))


@pytest.mark.parametrize("kind", ["scales", "timestamp"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_ridge_keeps_its_fast_route_for_columns_in_different_units(kind, dtype):
    rng = np.random.default_rng(12)
    X = rng.normal(size=(20000, 30))
    y = X @ rng.normal(size=30) + rng.normal(size=20000)
    if kind == "scales":
        X = X * np.logspace(-6, 6, 30)
    else:
        X[:, 0] = 1.7e9 + rng.integers(0, 86400 * 365, 20000)
    X, y = X.astype(dtype), y.astype(dtype)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = ours.Ridge(alpha=1.0).fit(X, y)
    assert model.ridge_method_ != "svd"  # which takes several times as long
    # Reference in float64 with every column on the same scale.
    centered = X - X.mean(axis=0, dtype=np.float64)
    size = np.linalg.norm(centered, axis=0)
    scaled = centered / size
    exact = np.linalg.solve(scaled.T @ scaled + np.diag(1.0 / size**2),
                            scaled.T @ (y - y.mean(dtype=np.float64))) / size
    tolerance = 2e-3 if dtype == np.float32 else 1e-8
    np.testing.assert_allclose(model.coef_ * size, exact * size, rtol=0,
                               atol=tolerance * np.abs(exact * size).max())


@pytest.mark.parametrize("name", ["LinearRegression", *PENALIZED])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_layout_and_container_do_not_change_the_fit(name, dtype):
    pandas = pytest.importorskip("pandas")
    rng = np.random.default_rng(13)
    X = rng.normal(size=(20000, 40)).astype(dtype)
    y = (X[:, :5].sum(axis=1) + rng.normal(size=20000)).astype(dtype)
    options = {} if name == "LinearRegression" else {"alpha": 0.1}
    reference = getattr(ours, name)(**options).fit(X, y)
    padded = np.zeros((20000, 43), dtype)
    padded[:, :40] = X
    for other in (np.asfortranarray(X), padded[:, :40], pandas.DataFrame(X)):
        model = getattr(ours, name)(**options).fit(other, y)
        np.testing.assert_allclose(model.coef_, reference.coef_, rtol=0,
                                   atol=2e-5 if dtype == np.float32 else 1e-9)
        assert getattr(model, "ridge_method_", None) == getattr(reference, "ridge_method_", None)


@pytest.mark.parametrize("shape", [(60, 5), (300, 3000), (20000, 40)])
@pytest.mark.parametrize("name", ["LinearRegression", *PENALIZED])
def test_coefficients_are_writable_and_longdouble_is_accepted(name, shape):
    rng = np.random.default_rng(14)
    X = rng.normal(size=shape)
    y = X[:, 0] + rng.normal(size=len(X))
    options = {} if name == "LinearRegression" else {"alpha": 0.1}
    model = getattr(patched, name)(**options).fit(X, y)
    before = model.coef_.copy()
    model.coef_ *= 2
    np.testing.assert_array_equal(model.coef_, 2 * before)
    wide = getattr(patched, name)(**options).fit(X.astype(np.longdouble), y.astype(np.longdouble))
    np.testing.assert_allclose(wide.coef_, before, rtol=0, atol=1e-7)


@pytest.mark.parametrize("columns", [60, 200])
def test_ridge_reports_a_solver_name_of_scikit_learn(columns):
    rng = np.random.default_rng(15)
    X, Y = rng.normal(size=(4000, columns)), rng.normal(size=(4000, 8))
    model = patched.Ridge(alpha=np.logspace(-1, 2, 8)).fit(X, Y)
    assert model.solver_ in {"auto", "svd", "cholesky", "lsqr", "sparse_cg", "sag", "saga", "lbfgs", "cg"}
    np.testing.assert_allclose(model.coef_, stock.Ridge(alpha=np.logspace(-1, 2, 8)).fit(X, Y).coef_, atol=1e-9)


@pytest.mark.parametrize("shape", [(200, 5), (3000, 40), (20000, 40)])
@pytest.mark.parametrize("alpha", [0.0, 0, np.array([0.0, 1e-9])], ids=["float", "int", "per target"])
@pytest.mark.parametrize("module", [ours, patched], ids=["direct", "patched"])
def test_zero_penalty_drops_a_column_that_is_constant_up_to_rounding(module, shape, alpha):
    rng = np.random.default_rng(21)
    shares = rng.dirichlet(np.ones(4), size=shape[0])
    X = np.column_stack([rng.normal(size=shape), shares.sum(axis=1)])  # 1 + a few rounding errors
    y = X[:, :3].sum(axis=1) + rng.normal(size=shape[0])
    y = np.column_stack([y, y]) if np.ndim(alpha) else y
    reference = np.linalg.lstsq(X[:, :-1] - X[:, :-1].mean(axis=0), y - y.mean(axis=0))[0].T
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = module.Ridge(alpha=alpha).fit(X, y)
    assert np.abs(np.atleast_2d(model.coef_)[:, -1]).max() < 1.0
    np.testing.assert_allclose(np.atleast_2d(model.coef_)[:, :-1], np.atleast_2d(reference), atol=1e-9)


@pytest.mark.gpu
@pytest.mark.parametrize("shape", [(8000, 1000), (1000, 8000)])
@pytest.mark.parametrize("case", ["weights", "numpy penalty", "no intercept"])
@pytest.mark.parametrize("module", [ours, patched], ids=["direct", "patched"])
def test_float32_ridge_options_keep_the_certified_solver(module, shape, case):
    rng = np.random.default_rng(22)
    X = rng.normal(size=shape).astype(np.float32)
    y = (X[:, :9].sum(axis=1) + rng.normal(size=shape[0])).astype(np.float32)
    options = {"numpy penalty": {"alpha": np.float64(1.0)}, "no intercept": {"fit_intercept": False}}.get(case, {})
    weights = rng.uniform(0.1, 1.0, shape[0]).astype(np.float32) if case == "weights" else None
    assert module.Ridge(**options).fit(X, y, sample_weight=weights).execution_backend_ == "mlx"


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("units", ["one column", "all columns"])
def test_metal_solves_wide_designs_in_moderately_different_units(dtype, units):
    rng = np.random.default_rng(23)
    X = rng.normal(size=(20000, 1024))
    y = X[:, :9].sum(axis=1) + rng.normal(size=20000)
    scale = np.logspace(-2, 2, 1024) if units == "all columns" else np.r_[2000.0, np.ones(1023)]
    model = ours.Ridge().fit((X * scale).astype(dtype), y.astype(dtype))
    assert model.ridge_method_.startswith("metal")
    host = X * scale - (X * scale).mean(axis=0)
    exact = np.linalg.solve(host.T @ host + np.eye(1024), host.T @ (y - y.mean()))
    np.testing.assert_allclose(model.coef_ * scale, exact * scale, atol=2e-5 if dtype == np.float32 else 1e-7)


@pytest.mark.gpu
def test_an_explicit_gpu_choice_runs_metal_on_columns_in_different_units():
    rng = np.random.default_rng(24)
    X = rng.normal(size=(40000, 64)) * np.r_[2000.0, np.ones(63)]
    y = X[:, 1] + rng.normal(size=40000)
    with config_context(device="gpu"):
        assert ours.Ridge().fit(X, y).ridge_method_.startswith("metal")


@pytest.mark.parametrize("name", ["Lasso", "ElasticNet"])
@pytest.mark.parametrize("options", [{"selection": "foo"}, {"precompute": "auto"}, {"copy_X": 0},
                                     {"selection": "random", "random_state": "a"}], ids=str)
def test_invalid_parameters_are_reported_before_unsupported_ones(name, options):
    X = np.random.default_rng(25).normal(size=(60, 4))
    for policy in ("warn", "raise"):
        with config_context(fallback_policy=policy), warnings.catch_warnings():
            warnings.simplefilter("error", MLXLearnFallbackWarning)
            with pytest.raises(InvalidParameterError):
                getattr(patched, name)(**options).fit(X, X[:, 0])


def test_ridge_near_the_float64_range_does_not_warn():
    rng = np.random.default_rng(26)
    X = rng.normal(size=(50000, 300)) * 1e149
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isfinite(ours.Ridge().fit(X, X[:, 0] / 1e149).coef_).all()


@pytest.mark.parametrize("name", ["LinearRegression", *PENALIZED])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "shape", [(300, 12), (2048, 32), (2049, 33), (3000, 40), (400, 330), (30000, 24), (900, 300), (200, 1500)]
)
@pytest.mark.parametrize("module", [ours, patched], ids=["direct", "patched"])
def test_memory_order_does_not_matter(module, name, dtype, shape):
    rng = np.random.default_rng(27)
    X = (rng.normal(size=shape) + 3).astype(dtype)
    y = (X[:, :4].sum(axis=1) + rng.normal(size=shape[0])).astype(dtype)
    weights = rng.uniform(0.5, 2, shape[0]).astype(dtype)
    # Centering a wide design leaves a singular value of rounding errors, near the cutoff of scikit-learn 1.9.
    options = {"fit_intercept": shape[0] > shape[1]} if name == "LinearRegression" else {"alpha": 0.05}
    spaced = np.repeat(X, 2, axis=1)[:, ::2]
    for sample_weight in (None, weights):
        expected = getattr(module, name)(**options).fit(X, y, sample_weight)
        for other in (np.asfortranarray(X), spaced, X[::-1][::-1]):
            before = other.copy()
            model = getattr(module, name)(**options).fit(other, y, sample_weight)
            np.testing.assert_allclose(model.coef_, expected.coef_, atol=2e-4 if dtype == np.float32 else 1e-6)
            np.testing.assert_allclose(model.intercept_, expected.intercept_, atol=5e-3 if dtype == np.float32 else 1e-5)
            np.testing.assert_array_equal(other, before)


@pytest.mark.parametrize("columns", [1, 3, 40, 200])
@pytest.mark.parametrize("decades", [0, 3, 6, 9])
def test_a_sufficient_penalty_needs_no_condition_estimate(columns, decades):
    """The shortcut accepts no system that the estimate would reject, and does not change the solution."""
    rng = np.random.default_rng(31)
    design = rng.normal(size=(2 * columns, columns)) * np.logspace(0, -decades, columns)
    gram, rhs = design.T @ design, rng.normal(size=(columns, 2))
    outcomes = set()
    for alpha in 10.0 ** np.arange(-16, 3):
        results = []
        for exact in (True, False):
            try:
                results.append(_factor(gram, rhs, np.full(2, alpha), False, exact=exact)[0])
            except np.linalg.LinAlgError:
                results.append(None)
        outcomes.add(results[0] is None)
        assert (results[0] is None) == (results[1] is None), alpha
        if results[0] is not None:
            np.testing.assert_array_equal(*results)
            np.testing.assert_allclose((gram + alpha * np.eye(columns)) @ results[0], rhs, atol=1e-6)
    assert False in outcomes


@pytest.mark.parametrize("name", PENALIZED)
@pytest.mark.parametrize("shape", [(50, 3), (3000, 40)])
def test_missing_values_in_an_object_target_are_rejected(name, shape):
    X = np.random.default_rng(0).normal(size=shape)
    y = X[:, 0].astype(object)
    y[3] = None
    with pytest.raises((TypeError, ValueError)) as expected:
        getattr(stock, name)().fit(X, y)
    with pytest.raises(expected.type):
        getattr(ours, name)().fit(X, y)


@pytest.mark.parametrize("name", ["Lasso", "ElasticNet"])
@pytest.mark.parametrize("policy", ["warn", "raise"])
@pytest.mark.parametrize("wrong", [
    {"selection": "cycling"}, {"precompute": "yes"}, {"copy_X": 0}, {"selection": np.array(["cyclic", "random"])},
], ids=str)
def test_patched_classes_report_invalid_settings_as_errors(name, policy, wrong):
    X = np.random.default_rng(0).normal(size=(60, 4))
    with warnings.catch_warnings(), config_context(fallback_policy=policy):
        warnings.simplefilter("error", MLXLearnFallbackWarning)
        with pytest.raises(InvalidParameterError):
            getattr(patched, name)(**wrong).fit(X, X[:, 0])


@pytest.mark.parametrize("name", ["LinearRegression", *PENALIZED])
def test_targets_and_weights_need_no_alignment(name):
    rng = np.random.default_rng(0)
    X = np.asfortranarray(rng.normal(size=(40_000, 4)))
    y, weights = X.sum(axis=1), rng.random(40_000) + 0.1

    def shifted(values):
        return np.ndarray(values.shape, values.dtype, b"\0" + values.tobytes(), 1)  # as numpy.memmap with an odd offset

    expected = getattr(ours, name)().fit(X, y, sample_weight=weights).coef_
    for target, weight in ((shifted(y), weights), (y, shifted(weights)), (shifted(y), shifted(weights))):
        assert not (target.flags.aligned and weight.flags.aligned)
        coef = getattr(ours, name)().fit(X, target, sample_weight=weight).coef_
        np.testing.assert_allclose(coef, expected, rtol=1e-9)
