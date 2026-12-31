"""A solution is judged by a gradient recomputed from alpha, whose rounding has limits."""

import warnings

import numpy as np
import pytest
from sklearn.svm import SVC as SkSVC

from mlxlearn._solvers import block_smo, native_smo
from mlxlearn._solvers.smo import SMOConfig
from mlxlearn.svm import SVC

pytestmark = pytest.mark.skipif(
    not (block_smo.available() and native_smo.available()), reason="native SVC solvers not built")


def solve(solver, y, bound, gram, fetch=None, **config):
    n = len(y)
    config = SMOConfig(shrinking=True, **config)
    diagonal, bounds = np.diag(gram).astype(np.float64), np.full(n, bound)
    given = gram if fetch is None else None
    if solver == "pair":
        return native_smo.solve_c_svc(y, bounds, diagonal, fetch, config, gram=given)
    return block_smo.solve_c_svc(y, bounds, diagonal, fetch, config, gram=given, working_set_size=16)


def years(n):
    """Values near 2000 with noisy labels, as a table with a year column has them."""
    rng = np.random.default_rng(n)
    x = rng.integers(1950, 2024, n).astype(np.float64)
    return x, np.where(x + 20 * rng.normal(size=n) > 1987, 1.0, -1.0)


@pytest.mark.parametrize("solver", ["pair", "block"])
def test_a_gap_that_rounding_explains_ends_the_fit(solver):
    # The kernel is about 1.6e13, so that recomputed gradients are good to about 1e-3.
    # Certifying 1e-5 failed again after every further step, up to the budget.
    x, y = years(1000)
    state = solve(solver, y, 0.024, (np.outer(x, x) ** 2).astype(np.float32), tol=1e-5, max_iter=400_000)
    assert state.converged and state.n_iter < 400_000
    assert state.max_kkt_violation < 0.1


def test_a_gap_that_rounding_does_not_explain_is_given_up_on():
    # Rows that differ between requests make every recomputed gradient inconsistent.
    rng = np.random.default_rng(4)
    X = rng.normal(size=(60, 3))
    y = np.where(X[:, 0] + rng.normal(size=60) > 0, 1.0, -1.0)
    gram = np.exp(-0.3 * ((X[:, None] - X[None]) ** 2).sum(axis=2)).astype(np.float32)

    def noisy(index):
        rows = gram[index]
        return rows + 0.01 * rng.normal(size=rows.shape).astype(np.float32)

    state = solve("block", y, 1.0, gram, noisy, tol=1e-6, max_iter=500_000, cache_rows=32)
    assert not state.converged and state.n_iter < 500_000
    assert state.max_kkt_violation > 1e-6


@pytest.mark.parametrize("n", [100, 1153])
def test_estimator_ends_on_a_year_column(n):
    x, y = years(n)
    options = {"kernel": "poly", "degree": 2, "gamma": "auto", "C": 0.024, "tol": 1e-5}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = SVC(max_iter=2_000_000, **options).fit(x[:, None], y)
    assert model.fit_status_ == 0
    # float32 kernel values this large leave both solutions far from the optimum.
    assert model.score(x[:, None], y) > SkSVC(**options).fit(x[:, None], y).score(x[:, None], y) - 0.05
