"""Predictions that skip scikit-learn's input validation: the same values and the same errors."""

import numpy as np
import pytest
from sklearn.decomposition import PCA as StockPCA
from sklearn.linear_model import LinearRegression as StockLinearRegression
from sklearn.linear_model import LogisticRegression as StockLogisticRegression

from mlxlearn import linear_model
from mlxlearn._common.arrays import apply_row, row_products
from mlxlearn._common.validation import plain_product, reaches_product
from mlxlearn.decomposition import PCA
from mlxlearn.linear_model import LinearRegression, LogisticRegression


@pytest.mark.parametrize("ufunc", [np.add, np.subtract, np.divide])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_row_is_applied_to_every_row(rng, ufunc, dtype):
    for rows in (0, 1, 999, 1000, 1027, 2049):
        for columns in (1, 2, 3, 7, 32, 33):
            for order in "CF":
                matrix = np.asarray(rng.normal(size=(rows, columns)), dtype, order=order)
                row = rng.normal(size=columns).astype(dtype)
                expected = ufunc(matrix, row)
                np.testing.assert_array_equal(apply_row(ufunc, matrix.copy(order), row), expected)
    # Numbers and other types follow NumPy's own rules.
    matrix = np.ones((2000, 3), dtype)
    for row in (1.5, np.arange(3), np.arange(3.0, dtype=np.float64), [1.0, 2.0, 3.0]):
        expected = ufunc(matrix, row)
        result = apply_row(ufunc, matrix.copy(), row)
        assert result.dtype == expected.dtype
        np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("values", [1_900_000, 2_300_000, 4_700_000, 6_600_000])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_blocks_of_rows_give_the_whole_product(rng, values, dtype):
    columns = 20
    X = rng.normal(size=(values // columns, columns)).astype(dtype)
    for outputs in (2, 7, 12):
        weights = rng.normal(size=(outputs, columns))
        product = row_products(X, weights)
        assert product.shape == (len(X), outputs)
        np.testing.assert_allclose(product, X @ weights.T, rtol=1e-12, atol=1e-12)
        # The rows of a block belong to the rows of X, up to the last one.
        np.testing.assert_allclose(product[-3:], X[-3:] @ weights.T, rtol=1e-12, atol=1e-12)


def test_which_weights_pass_invalid_values_on():
    assert reaches_product(np.array([1.0, -2.0]))
    assert not reaches_product(np.array([1.0, 0.0]))
    assert reaches_product(np.array([[1.0, 2.0], [0.0, 2.0]]))
    assert not reaches_product(np.array([[1.0, 0.0], [3.0, 0.0]]))
    assert not reaches_product(np.empty((0, 2)))


def _models(rng, columns, with_zeros):
    X = rng.normal(size=(200, columns))
    y = X[:, :3] + rng.normal(size=(200, 3))
    for direct, stock, target, name in (
        (LinearRegression(), StockLinearRegression(), y, "coef_"),
        (LinearRegression(), StockLinearRegression(), y[:, 0], "coef_"),
        (LogisticRegression(), StockLogisticRegression(), y.argmax(axis=1), "coef_"),
        (PCA(3, svd_solver="full"), StockPCA(3, svd_solver="full"), None, "components_"),
    ):
        stock.fit(X, target)
        direct.fit(X, target)
        weights = getattr(stock, name).copy()
        if with_zeros:
            weights[..., 1] = 0.0
        setattr(stock, name, weights)
        setattr(direct, name, weights.copy())
        for attribute in ("intercept_", "mean_"):
            if hasattr(stock, attribute):
                setattr(direct, attribute, getattr(stock, attribute))
        yield direct, stock, "transform" if target is None else "predict"


@pytest.mark.parametrize("with_zeros", [False, True])
@pytest.mark.parametrize("rows", [50, 3000, 250_000])
def test_large_and_small_queries_agree_with_scikit_learn(rng, rows, with_zeros):
    columns = 6
    query = rng.normal(size=(rows, columns))
    for direct, stock, method in _models(rng, columns, with_zeros):
        expected = getattr(stock, method)(query)
        np.testing.assert_allclose(np.abs(getattr(direct, method)(query)), np.abs(expected), rtol=1e-9, atol=1e-9)
        for value in (np.nan, np.inf, -np.inf):
            for dtype in (np.float64, np.float32):
                bad = query.astype(dtype)
                bad[rows // 2, 1] = value  # the column whose weights may all be zero
                with pytest.raises(ValueError) as stock_error:
                    getattr(stock, method)(bad)
                with pytest.raises(ValueError) as direct_error:
                    getattr(direct, method)(bad)
                assert str(direct_error.value) == str(stock_error.value)


def test_a_product_that_overflows_is_left_to_scikit_learn(rng):
    model = LinearRegression().fit(rng.normal(size=(50, 4)), rng.normal(size=50))
    query = np.full((5000, 4), 1e300)
    assert plain_product(model, query, np.full(4, 1e10)) is None
    assert plain_product(model, query, np.full(4, 1e-10)) is not None


@pytest.mark.parametrize("name", ["LinearRegression", "Ridge", "Lasso"])
@pytest.mark.parametrize("rows", [100, 20_000])
def test_attributes_restored_as_other_kinds_of_arrays(rng, name, rows):
    X = rng.normal(size=(200, 4))
    query = rng.normal(size=(rows, 4))
    model = getattr(linear_model, name)().fit(X, X.sum(axis=1) + rng.normal(size=200))
    expected = model.predict(query)
    model.intercept_ = np.array(model.intercept_)  # as numpy.savez and numpy.load return it
    np.testing.assert_allclose(model.predict(query), expected, rtol=1e-12)
    model.coef_ = model.coef_.astype(object)
    np.testing.assert_allclose(np.asarray(model.predict(query), np.float64), expected, rtol=1e-12)
