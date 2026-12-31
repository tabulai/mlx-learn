"""The host solver of Lasso and ElasticNet, on designs that plain passes find easy and hard."""

import warnings

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet as StockElasticNet

from mlxlearn import config_context
from mlxlearn._kernels import ridge_host
from mlxlearn._solvers import coordinate_descent
from mlxlearn.linear_model import ElasticNet, Lasso

native = pytest.mark.skipif(not ridge_host.native_sweeps, reason="needs the native extension")
KINDS = ["independent", "correlated", "chain", "duplicated", "low rank", "units", "constant"]


@pytest.fixture(autouse=True)
def host():
    with config_context(device="cpu"):
        yield


def problem(kind, rows, features, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(rows, features))
    if kind == "correlated":
        X += 2 * rng.normal(size=(rows, 1))
    elif kind == "chain":
        for j in range(1, features):
            X[:, j] = 0.98 * X[:, j - 1] + 0.2 * X[:, j]
    elif kind == "duplicated":
        X[:, features // 2 :] = X[:, : features - features // 2]
    elif kind == "low rank":
        X = rng.normal(size=(rows, 12)) @ rng.normal(size=(12, features))
    elif kind == "units":
        X *= 10.0 ** rng.uniform(-3, 3, features)
    elif kind == "constant":
        X[:, ::3] = 1.5
        X[:, 1] = 0
    used = X[:, X.std(axis=0) > 1e-9][:, ::7]
    y = used @ (rng.normal(size=used.shape[1]) / used.std(axis=0)) + rng.normal(size=rows)
    return X, y


def highest_penalty(X, y):
    return np.abs((X - X.mean(axis=0)).T @ (y - y.mean())).max() / len(y)


def measure(X, y, coef, alpha, l1_ratio=1.0, positive=False, weights=None, sharp=False):
    """Return the objective and the duality gap for centered data, per row, in float64.

    The gap is the one that scikit-learn reports. It says little about small L1 penalties. A sharp one is the better
    of two bounds.
    """
    X, y, coef = (np.asarray(a, dtype=np.float64) for a in (X, y, coef))
    n = len(y)
    weights = np.ones(n) if weights is None else weights * n / weights.sum()
    X, y = np.sqrt(weights)[:, None] * (X - weights @ X / n), np.sqrt(weights) * (y - weights @ y / n)
    l1, l2 = alpha * l1_ratio * n, alpha * (1 - l1_ratio) * n
    residual = y - X @ coef
    objective = 0.5 * residual @ residual + l1 * np.abs(coef).sum() + 0.5 * l2 * coef @ coef
    products = X.T @ residual
    correlation = products - l2 * coef
    largest = max(0.0, (correlation if positive else np.abs(correlation)).max())
    scale = l1 / largest if largest > l1 else 1.0
    dual = scale * residual @ y - 0.5 * scale**2 * (residual @ residual + l2 * coef @ coef)
    if sharp:  # let the ridge penalty pay for what exceeds the L1 bound instead of scaling the residual
        excess = np.maximum((products if positive else np.abs(products)) - l1, 0)
        dual = max(dual, residual @ y - 0.5 * (residual @ residual + excess @ excess / l2))
    return objective / n, (objective - dual) / n


@pytest.mark.parametrize("shape", [(240, 90), (90, 240), (1500, 60)])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("dtype,order", [("float64", "C"), ("float64", "F"), ("float32", "F")])
def test_solution_is_certified_without_a_warning(kind, shape, dtype, order):
    X, y = problem(kind, *shape)
    X, y = np.asarray(X, dtype=dtype, order=order), y.astype(dtype)
    tol = 1e-8 if dtype == "float64" else 1e-4
    for share in (0.5, 0.05, 0.002):
        for l1_ratio, positive in ((1.0, False), (0.4, False), (1.0, True)):
            alpha = share * highest_penalty(X.astype(np.float64), y.astype(np.float64))
            options = {"alpha": alpha, "l1_ratio": l1_ratio, "positive": positive, "tol": tol}
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                model = ElasticNet(**options, max_iter=2000).fit(X, y)
            objective, gap = measure(X, y, model.coef_, alpha, l1_ratio, positive)
            energy = np.var(y.astype(np.float64))
            assert gap <= 1.01 * tol * energy + 1e-13 * energy
            assert model.dual_gap_ == pytest.approx(gap, rel=0.02, abs=1e-10 * energy)
            assert not positive or model.coef_.min() >= 0
            assert 1 <= model.n_iter_ <= 2000
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                stock = StockElasticNet(**options, max_iter=2000).fit(X, y)
            assert objective <= measure(X, y, stock.coef_, alpha, l1_ratio, positive)[0] + 1.01 * tol * energy


@native
@pytest.mark.parametrize("kind", ["correlated", "low rank"])
def test_hard_designs_converge_where_plain_passes_do_not(kind):
    X, y = problem(kind, 400, 300, seed=3)
    alpha = 1e-3 * highest_penalty(X, y)
    with pytest.warns(ConvergenceWarning):
        StockElasticNet(alpha=alpha, l1_ratio=1.0, tol=1e-7).fit(X, y)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = Lasso(alpha=alpha, tol=1e-7).fit(X, y)
    assert model.n_iter_ < 300
    assert measure(X, y, model.coef_, alpha)[1] <= 1.01e-7 * np.var(y)


@native
@pytest.mark.parametrize("kind", ["independent", "correlated", "chain"])
@pytest.mark.parametrize("shape", [(300, 40), (300, 200), (4000, 120)])
def test_default_tolerance_gives_accurate_coefficients(kind, shape):
    X, y = problem(kind, *shape, seed=5)
    alpha = 0.05 * highest_penalty(X, y)
    exact = Lasso(alpha=alpha, tol=1e-13, max_iter=5000).fit(X, y).coef_
    coef = Lasso(alpha=alpha).fit(X, y).coef_
    np.testing.assert_allclose(coef, exact, atol=1e-4 * np.abs(exact).max())
    np.testing.assert_array_equal(coef != 0, exact != 0)


@pytest.mark.parametrize("shape", [(33, 14), (400, 3), (80, 500), (1100, 40)])
@pytest.mark.parametrize("kind", ["independent", "correlated", "chain", "low rank"])
def test_single_precision_coefficients_meet_a_tolerance_near_their_rounding(kind, shape):
    """The gradient at the rounded coefficients alone would not prove that they do."""
    X, y = (a.astype(np.float32) for a in problem(kind, *shape))
    for share in (0.2, 0.01, 1e-6):
        alpha = share * highest_penalty(X.astype(np.float64), y.astype(np.float64))
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            fit = Lasso(alpha=alpha, tol=1e-7, max_iter=5000).fit(X, y)
        assert fit.coef_.dtype == np.float32
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            exact = Lasso(alpha=alpha, tol=1e-12, max_iter=5000).fit(X.astype(np.float64), y.astype(np.float64))
        excess = measure(X, y, fit.coef_, alpha)[0] - measure(X, y, exact.coef_, alpha)[0]
        assert max(excess, fit.dual_gap_) <= 1.01e-7 * np.var(y.astype(np.float64))


def test_dependent_columns_in_small_tables():
    """The Newton step along such columns is so long that only the rounding of its slope is left at the end."""
    tables = [(np.array([[4.0, 1, 5], [0, 3, 4], [5, 3, 5]]), np.array([-3.0, 5, 4]), 0.1)]
    for seed in range(60):
        rng = np.random.default_rng(seed)
        A = rng.normal(size=(20, 3))
        X = np.column_stack([A, A[:, 0] - A[:, 1], A[:, 1] - A[:, 2], A[:, 0] - A[:, 2]])
        tables.append((X, X[:, 0] - X[:, 1] + 0.5 * rng.normal(size=20), 0.05))
    for X, y, alpha in tables:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model = Lasso(alpha=alpha).fit(X, y)
        assert measure(X, y, model.coef_, alpha)[1] <= 1.01e-4 * np.var(y)


@native
@pytest.mark.parametrize("noise", [0.0, 1e-6, 1e-4])
def test_repeated_measurements_with_a_tight_tolerance(noise):
    """Near the solution the objective no longer shows the progress of a Newton step, but the gap does."""
    rng = np.random.default_rng(0)
    A = rng.normal(size=(400, 5))
    X = np.column_stack([A, A + noise * rng.normal(size=A.shape)])
    for _ in range(20):
        y = X @ rng.normal(size=10) + rng.normal(size=400)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model = ElasticNet(alpha=0.01, l1_ratio=0.5, tol=1e-12).fit(X, y)
        assert model.n_iter_ <= 60


def test_wide_elastic_net_with_few_strong_predictors_uses_a_certified_working_set():
    rng = np.random.default_rng(2718)
    X = rng.normal(size=(256, 1536))
    y = X[:, :4] @ [1.5, -1.1, 0.8, -0.7] + 0.04 * rng.normal(size=len(X))
    scores = np.abs(X.T @ (y - y.mean())) / len(y)
    assert 256 < np.count_nonzero(scores > 0.25 * 0.55) < X.shape[1] // 2
    model = ElasticNet(alpha=0.25, l1_ratio=0.55, tol=1e-8).fit(X, y)
    assert model.coordinate_method_ == "working-set"
    _, gap = measure(X, y, model.coef_, model.alpha, model.l1_ratio)
    assert gap <= model.tol * np.var(y)
    assert model.dual_gap_ == pytest.approx(gap, abs=1e-10)


@native
@pytest.mark.parametrize("alpha,l1_ratio", [(0.005, 0.5), (0.5, 0.001)])
def test_wide_elastic_net_with_little_screening_skips_restricted_gram(monkeypatch, alpha, l1_ratio):
    X, y = problem("independent", 256, 1536)

    def unexpected(*args, **kwargs):
        pytest.fail("A dense wide fit should skip the restricted Gram proposal")

    monkeypatch.setattr(coordinate_descent, "primal_moments", unexpected)
    model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio).fit(X, y)
    assert model.coordinate_method_ == "coordinate-descent"
    _, gap = measure(X, y, model.coef_, alpha, l1_ratio, sharp=True)
    assert gap <= model.tol * np.var(y)


@native
@pytest.mark.parametrize("dtype,tol", [("f8", 1e-10), ("f4", 1e-4)])
@pytest.mark.parametrize("l1_ratio", [0.0, 1e-8, 0.02, 0.3])
@pytest.mark.parametrize("kind", ["independent", "correlated", "low rank", "duplicated"])
def test_a_strong_ridge_penalty_keeps_more_features_than_rows(kind, l1_ratio, dtype, tol):
    X, y = (a.astype(dtype) for a in problem(kind, 60, 900))
    weights = np.random.default_rng(1).uniform(0.2, 2, len(y))
    for share in (0.2, 0.002):
        alpha = float(share * highest_penalty(X, y) / max(l1_ratio, 0.1))
        for positive, sample_weight in ((False, None), (True, None), (False, weights)):
            model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, positive=positive, tol=tol)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                model.fit(X, y, sample_weight)
            gap = measure(X, y, model.coef_, alpha, l1_ratio, positive, sample_weight, sharp=True)[1]
            energy = np.cov(y, aweights=sample_weight, ddof=0)
            assert gap <= 1.01 * tol * energy
            assert model.n_iter_ <= 100


@native
@pytest.mark.parametrize("dtype", ["f8", "f4"])
@pytest.mark.parametrize("share", [1.0, 1e-3, 1e-6, 1e-9])
def test_a_pure_ridge_penalty_on_wide_data(share, dtype):
    X, y = (a.astype(dtype) for a in problem("independent", 40, 800))
    alpha = float(share * highest_penalty(X, y))
    design, target = X - X.mean(axis=0, dtype="f8"), y - y.mean(dtype="f8")
    exact = design.T @ np.linalg.solve(design @ design.T + alpha * len(y) * np.eye(len(y)), target)
    model = ElasticNet(alpha=alpha, l1_ratio=0.0, tol=1e-10 if dtype == "f8" else 1e-4).fit(X, y)
    np.testing.assert_allclose(model.coef_, exact, atol=(1e-6 if dtype == "f8" else 1e-4) * np.abs(exact).max())


@native
@pytest.mark.parametrize("l1_ratio", [1e-8, 0.02, 0.2])
@pytest.mark.parametrize("kind", ["independent", "low rank", "chain"])
def test_wide_data_continues_from_a_warm_start(kind, l1_ratio):
    X, y = problem(kind, 100, 1200)
    alpha = 0.01 * highest_penalty(X, y) / max(l1_ratio, 0.01)
    model = ElasticNet(alpha=8 * alpha, l1_ratio=l1_ratio, warm_start=True, tol=1e-9)
    for factor in (8, 4, 2, 1, 1, 6):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model.set_params(alpha=factor * alpha).fit(X, y)
        gap, energy = measure(X, y, model.coef_, model.alpha, l1_ratio, sharp=True)[1], np.var(y)
        assert gap <= 1.01e-9 * energy


@native
@pytest.mark.parametrize("dtype", ["f8", "f4"])
@pytest.mark.parametrize("l1_ratio", [0.0, 1e-4, 0.1, 0.5])
@pytest.mark.parametrize("kind", ["independent", "correlated", "duplicated", "constant"])
def test_tiny_penalties_on_wide_data_need_few_passes(kind, l1_ratio, dtype):
    """Almost every fit of the target will do, and passes soon find one."""
    for shape in ((4, 900), (60, 200), (60, 900)):
        X, y = (a.astype(dtype) for a in problem(kind, *shape))
        alpha = float(1e-6 * highest_penalty(X, y))
        model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model.fit(X, y)
        gap, energy = measure(X, y, model.coef_, alpha, l1_ratio, sharp=True)[1], np.var(y.astype(np.float64))
        assert gap <= 1.01e-4 * energy
        assert model.n_iter_ <= 40


@pytest.mark.parametrize("compiled", [pytest.param(True, marks=native), False])
@pytest.mark.parametrize("shape", [(60, 5), (700, 2), (3000, 20)])
@pytest.mark.parametrize("dtype,shares", [("f8", (1e-12, 1e-13, 1e-14, 1e-18)), ("f4", (1e-5, 1e-7, 1e-10))])
def test_penalties_below_the_rounding_errors_of_the_gradient(monkeypatch, dtype, shares, shape, compiled):
    """The gradient of an exact solution then exceeds the penalty, which must not look like a lack of convergence."""
    if not compiled:
        monkeypatch.setattr(ridge_host, "_native", None)
        monkeypatch.setattr(coordinate_descent, "native_sweeps", False)
    for seed in range(4):
        X, y = problem("units", *shape, seed)
        X, y = X.astype(dtype), (1e9 * y).astype(dtype)
        Xc, yc = (a.astype(np.float64) - a.mean(axis=0, dtype=np.float64) for a in (X, y))
        scale = Xc.std(axis=0)
        for share in shares:
            alpha = share * highest_penalty(Xc, yc)
            for l1_ratio, tol in ((1.0, 1e-4), (1.0, 1e-6), (0.5, 1e-4)):
                model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, tol=tol)
                with warnings.catch_warnings():
                    warnings.simplefilter("error", ConvergenceWarning)
                    model.fit(X, y)
                assert model.n_iter_ < 200
                ridge = np.diag(np.sqrt(alpha * (1 - l1_ratio) * len(y)) / scale)
                exact = np.linalg.lstsq(np.vstack([Xc / scale, ridge]), np.append(yc, 0 * scale))[0] / scale
                values = [measure(X, y, coef, alpha, l1_ratio)[0] for coef in (model.coef_, exact)]
                assert values[0] - values[1] <= tol * np.var(yc)


@native
@pytest.mark.parametrize("positive", [False, True])
@pytest.mark.parametrize("l1,l2", [(30.0, 0.0), (30.0, 12.0), (0.0, 25.0)])
@pytest.mark.parametrize("kind", ["independent", "correlated", "duplicated", "constant"])
def test_sweeps_over_a_design_and_over_its_gram_matrix_agree(kind, l1, l2, positive):
    X, y = problem(kind, 260, 70, seed=2)
    X, y = X - X.mean(axis=0), y - y.mean()
    arguments = np.zeros(70), l1, l2, 1e-13, float(y @ y), 3000, positive
    design, _ = ridge_host.coordinate_sweeps(X.T, y, *arguments, False)
    gram, _ = ridge_host.coordinate_sweeps(X.T @ X, X.T @ y, *arguments, True)
    single, _ = ridge_host.coordinate_sweeps(X.T.astype(np.float32), y, *arguments, False)
    np.testing.assert_allclose(X @ gram, X @ design, atol=1e-5)
    np.testing.assert_allclose(X @ single, X @ design, atol=1e-3)
    if kind == "independent":
        np.testing.assert_allclose(gram, design, atol=1e-7)


@pytest.mark.parametrize("limit", [1, 2, 7, 19, 20, 40, 99])
@pytest.mark.parametrize("shape", [(200, 60), (3000, 60), (60, 200)])
def test_small_iteration_limits_are_kept_and_reported(limit, shape):
    X, y = problem("chain", *shape, seed=1)
    alpha = 1e-4 * highest_penalty(X, y)
    before = np.inf
    for most in (limit, 2 * limit):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = Lasso(alpha=alpha, tol=1e-12, max_iter=most).fit(X, y)
        objective, gap = measure(X, y, model.coef_, alpha)
        assert 1 <= model.n_iter_ <= most
        assert model.dual_gap_ == pytest.approx(gap, rel=1e-6, abs=1e-9)
        assert bool(caught) == (model.dual_gap_ > 1e-12 * np.var(y))
        assert objective <= before + 1e-9
        before = objective


@pytest.mark.parametrize("warm_start", [False, True])
@pytest.mark.parametrize("shape", [(50, 20), (3000, 120), (20, 50)])
def test_zero_target_and_a_penalty_above_the_highest(shape, warm_start):
    X, y = problem("independent", *shape)
    for target, alpha in ((np.zeros(len(y)), 0.1), (y, 1.01 * highest_penalty(X, y))):
        model = Lasso(alpha=alpha, warm_start=warm_start)
        for _ in range(2):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                model.fit(X, target)
            np.testing.assert_array_equal(model.coef_, np.zeros(shape[1]))
            assert model.n_iter_ >= 1
            assert model.intercept_ == pytest.approx(target.mean())


def test_warm_start_continues_from_the_last_solution():
    X, y = problem("chain", 500, 80)
    alpha = 0.01 * highest_penalty(X, y)
    model = Lasso(alpha=2 * alpha, warm_start=True, tol=1e-10).fit(X, y)
    model.set_params(alpha=alpha).fit(X, y)
    np.testing.assert_allclose(X @ model.coef_, X @ Lasso(alpha=alpha, tol=1e-10).fit(X, y).coef_, atol=1e-3)
    first = model.coef_
    model.fit(X, y)
    np.testing.assert_allclose(model.coef_, first, atol=1e-6)
    assert model.n_iter_ <= 3


def test_targets_are_solved_one_by_one():
    X, y = problem("correlated", 700, 50)
    Y = np.column_stack([y, np.zeros(len(y)), X[:, 3], -2 * y])
    together = Lasso(alpha=0.05, tol=1e-10).fit(X, Y)
    assert len(together.n_iter_) == 4
    for k in range(4):
        alone = Lasso(alpha=0.05, tol=1e-10).fit(X, Y[:, k])
        np.testing.assert_allclose(together.coef_[k], alone.coef_, atol=1e-7)


def test_values_that_overflow_in_single_precision_products():
    X, y = problem("independent", 400, 30)
    scale = np.float32(1e18)  # sums of squares of the target exceed float32 when multiplied by the design
    X, y = (X * scale).astype(np.float32), (y * scale).astype(np.float32)
    alpha = float(0.1 * highest_penalty(X.astype(np.float64), y.astype(np.float64)))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = Lasso(alpha=alpha).fit(X, y)
    reference = Lasso(alpha=0.1 * highest_penalty(X / 1e18, y / 1e18)).fit(X / 1e18, y / 1e18)
    np.testing.assert_allclose(model.coef_, reference.coef_, atol=1e-4)


@native
@pytest.mark.parametrize("dtype,offset", [("f4", 0.0), ("f4", 3e5), ("f8", 0.0), ("f8", 1e9)])
def test_only_the_highest_penalty_rules_every_coefficient_out(dtype, offset):
    """Sums of products in the precision of the data cannot tell this for columns far from zero."""
    for seed in range(12):
        rng = np.random.default_rng(seed)
        X = (rng.normal(size=(1500, 120)) * 4 + offset).astype(dtype)
        y = rng.normal(size=1500).astype(dtype)
        highest = highest_penalty(X.astype(np.float64), y.astype(np.float64))
        for share, used in ((1.0001, 0), (0.9995, 1)):
            fit = Lasso(alpha=share * highest, tol=1e-9).fit(X, y)
            assert np.count_nonzero(fit.coef_) == used
            assert measure(X, y, fit.coef_, share * highest)[1] <= 1.01e-9 * np.var(y, dtype=np.float64)


def test_a_large_offset_without_an_intercept():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(600, 8)) + 1e4
    y = X @ np.arange(8.0) + rng.normal(size=600)
    options = {"alpha": 0.01, "l1_ratio": 1.0, "fit_intercept": False, "tol": 1e-13, "max_iter": 5000}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model, stock = (kind(**options).fit(X, y) for kind in (ElasticNet, StockElasticNet))
    losses = [np.mean((y - X @ m.coef_) ** 2) / 2 + 0.01 * np.abs(m.coef_).sum() for m in (model, stock)]
    assert losses[0] <= losses[1] + 1e-6


@native
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("kind", ["independent", "correlated"])
def test_solution_without_the_native_extension(monkeypatch, kind, weighted):
    X, y = problem(kind, 2200, 100)
    weights = np.random.default_rng(1).uniform(0.2, 2, len(y)) if weighted else None
    alpha = 0.1 * highest_penalty(X, y)
    expected = Lasso(alpha=alpha, tol=1e-9).fit(X, y, weights)
    monkeypatch.setattr(ridge_host, "_native", None)
    monkeypatch.setattr(coordinate_descent, "native_sweeps", False)
    model = Lasso(alpha=alpha, tol=1e-9).fit(X, y, weights)
    np.testing.assert_allclose(model.coef_, expected.coef_, atol=1e-6)


@native
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("count", [1, 2, 3, 7, 8, 9, 31, 32, 40])
def test_moments_of_chosen_features(dtype, count):
    rng = np.random.default_rng(count)
    X = (rng.normal(size=(5000, 60)) + 4).astype(dtype)
    y, weights = rng.normal(size=(5000, 1)), rng.uniform(0.1, 3, 5000)
    features = rng.permutation(60)[:count]  # in any order
    xoff, yoff = X.mean(axis=0, dtype=np.float64), y.mean(axis=0)
    for root in (None, weights):
        for offset, center in ((None, None), (xoff, yoff)):
            A = X[:, features].astype(np.float64) - (0 if offset is None else offset[features])
            b = y - (0 if center is None else center)
            w = np.ones(5000) if root is None else root
            for values in (X, np.asfortranarray(X)):
                gram, cross = ridge_host.primal_moments(values, y, offset, center, root, features=features)
                np.testing.assert_allclose(gram, (A * w[:, None]).T @ A, rtol=1e-10, atol=1e-7)
                np.testing.assert_allclose(cross, (A * w[:, None]).T @ b, rtol=1e-10, atol=1e-7)


@native
@pytest.mark.parametrize("features", [[], [60], [-1], [[1, 2]], [1.0]])
def test_moments_reject_features_that_do_not_exist(features):
    X, y = np.ones((5000, 60)), np.ones((5000, 1))
    features = np.array(features, dtype=None if features else np.int64)
    with pytest.raises(ValueError, match="feature numbers"):
        ridge_host._native.moments(X, y, None, None, None, features)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("alpha,compiled", [pytest.param(0.01, True, marks=native), (0.1, True), (0.1, False)])
def test_a_time_stamp_does_not_hide_the_other_features(monkeypatch, alpha, dtype, compiled):
    """The rounding errors in its gradient are larger than the gradients of all other features."""
    if not compiled:
        monkeypatch.setattr(ridge_host, "_native", None)
        monkeypatch.setattr(coordinate_descent, "native_sweeps", False)
    X, y = problem("chain", 1000, 300)
    seconds = np.sort(np.random.default_rng(0).integers(0, 31_536_000, len(y)))
    X = np.column_stack([1.7e18 + seconds * 1e9, X]).astype(dtype)  # nanoseconds since 1970
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = Lasso(alpha=alpha).fit(X, y.astype(dtype))
    stock = StockElasticNet(alpha=alpha, l1_ratio=1.0).fit(X.astype(np.float64), y)
    best = measure(X, y, stock.coef_, alpha)[0]
    assert measure(X, y, model.coef_, alpha)[0] <= best + 1.01e-4 * np.var(y)


@pytest.mark.parametrize("compiled", [pytest.param(True, marks=native), False])
@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("rows,unit", [(2000, 1e13), (20000, 1e10), (20000, 1e12)])
def test_a_column_in_large_units_needs_few_passes(monkeypatch, rows, unit, dtype, compiled):
    """The rounding errors of a Gram matrix differ from those of the gradient that ends the fit."""
    if not compiled:
        monkeypatch.setattr(ridge_host, "_native", None)
        monkeypatch.setattr(coordinate_descent, "native_sweeps", False)
    for seed in range(6):
        rng = np.random.default_rng(seed)
        X = rng.integers(0, 10, (rows, 5)).astype(np.float64)
        y = X @ rng.normal(size=5) + rng.normal(size=rows)
        X[:, 0] *= unit
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model = Lasso(alpha=0.01).fit(X.astype(dtype), y.astype(dtype))
        assert model.n_iter_ < 100


def test_a_pure_ridge_penalty_with_a_time_stamp():
    for seed in range(12):
        rng = np.random.default_rng(seed)
        X = rng.integers(0, 10, (20000, 5)).astype(np.float64)
        y = X @ rng.normal(size=5) + rng.normal(size=len(X))
        X[:, 0] = 1.7e15 + 1e6 * rng.integers(0, 31_536_000, len(X))  # microseconds since 1970
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ElasticNet(alpha=0.01, l1_ratio=0).fit(X, y)


@pytest.mark.parametrize("design,target", [(1e80, 1e80), (1e140, 1e20)])
def test_squared_norms_whose_product_overflows(design, target):
    X, y = problem("chain", 200, 300)
    alpha = 0.01 * highest_penalty(X, y)
    model = Lasso(alpha=alpha * design * target).fit(X * design, y * target)
    best = measure(X, y, StockElasticNet(alpha=alpha, l1_ratio=1.0).fit(X, y).coef_, alpha)[0]
    assert measure(X, y, model.coef_ * (design / target), alpha)[0] <= best + 1.01e-4 * np.var(y)


@pytest.mark.parametrize("shape", [(60, 5), (700, 30), (6000, 330), (50, 400), (300, 700)])
def test_unaligned_columns_without_an_intercept(shape):
    X, y = problem("independent", *shape)
    unaligned = np.ndarray(shape, X.dtype, bytearray(X.nbytes + 1), offset=1, order="F")
    unaligned[:] = X
    assert not unaligned.flags.aligned
    options = {"alpha": 0.05, "l1_ratio": 0.5, "fit_intercept": False, "tol": 1e-8}
    expected, model = (ElasticNet(**options).fit(values, y) for values in (X, unaligned))
    np.testing.assert_allclose(model.coef_, expected.coef_, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(unaligned, X)


@native
@pytest.mark.parametrize("dtype", ["f8", "f4"])
@pytest.mark.parametrize("shape", [(32, 256), (128, 128), (128, 1024), (512, 1024)])
def test_a_newton_step_that_hits_the_solution_ends_the_fit(shape, dtype):
    X = np.ones((1, 1))
    while len(X) < shape[1]:
        X = np.block([[X, X], [X, -X]])
    X = X[: shape[0]].astype(dtype)  # orthogonal rows and a penalty that make every number a small binary fraction
    y = np.random.default_rng(0).integers(-8, 9, len(X)).astype(dtype)
    model = ElasticNet(alpha=shape[1] / shape[0], l1_ratio=0.0, fit_intercept=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # scikit-learn's advice to use Ridge instead
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(X, y)
    np.testing.assert_array_equal(model.coef_, X.T @ y / (2 * shape[1]))
    assert model.n_iter_ == 1


@native
@pytest.mark.parametrize("kind,rows,features,share", [("chain", 85, 868, 2e-7), ("correlated", 110, 900, 1e-6)])
def test_a_higher_iteration_limit_alone_does_not_change_a_fit(kind, rows, features, share):
    """It must not buy steps that cost a hundred times as much as the passes to the solution."""
    X, y = problem(kind, rows, features)
    alpha = share * highest_penalty(X, y)
    fits = [Lasso(alpha=alpha, max_iter=limit).fit(X, y) for limit in (1000, 20_000, 1_000_000)]
    assert fits[0].n_iter_ < 1000
    for fit in fits[1:]:
        assert fit.n_iter_ == fits[0].n_iter_
        np.testing.assert_array_equal(fit.coef_, fits[0].coef_)
