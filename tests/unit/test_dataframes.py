"""DataFrames go through the same conversion as matrices and keep their column names."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from mlxlearn import config_context
from mlxlearn._common.config import tuning_context
from mlxlearn._common.preparation import prepare_float32
from mlxlearn._common.validation import plain_values
from mlxlearn.cluster import KMeans
from mlxlearn.decomposition import PCA
from mlxlearn.exceptions import UnsupportedInputError
from mlxlearn.linear_model import ElasticNet, LinearRegression, LogisticRegression, Ridge
from mlxlearn.neighbors import (
    KNeighborsClassifier,
    KNeighborsRegressor,
    NearestNeighbors,
    RadiusNeighborsClassifier,
)

pd = pytest.importorskip("pandas")


@pytest.fixture(scope="module")
def data():
    X = np.random.default_rng(0).normal(size=(4000, 9)) * np.linspace(3, 1, 9)
    return X, (X[:, 0] + X[:, 1] > 0).astype(int)


def _frame(X, kind):
    names = [f"c{i}" for i in range(X.shape[1])]
    if kind == "float32":
        return pd.DataFrame(X.astype(np.float32), columns=names)
    frame = pd.DataFrame(X, columns=names)
    if kind == "mixed":  # integer and float columns, stored in several blocks
        frame["c1"] = np.arange(len(X)) % 7
        frame["c2"] = frame["c2"].astype(np.float32)
    elif kind == "nullable":
        frame = frame.convert_dtypes()
    elif kind == "boolean":
        frame["c1"] = frame["c1"] > 0
    return frame


@pytest.mark.parametrize("kind", ["float64", "float32", "mixed", "nullable", "boolean"])
@pytest.mark.parametrize("device", ["cpu", "auto"])
@pytest.mark.parametrize("model", [
    KNeighborsClassifier(), KNeighborsRegressor(), RadiusNeighborsClassifier(radius=3.0, outlier_label=0),
    LogisticRegression(), PCA(3, svd_solver="covariance_eigh"), KMeans(3, max_iter=5, random_state=0),
    PCA(3, svd_solver="full"), LinearRegression(), Ridge(), ElasticNet(0.01),
], ids=lambda model: type(model).__name__ + getattr(model, "svd_solver", ""))
def test_a_frame_gives_the_result_of_its_matrix(data, model, kind, device):
    from sklearn.base import clone

    X, y = data
    frame = _frame(X, kind)
    matrix = np.ascontiguousarray(frame.to_numpy(dtype=np.float32 if kind == "float32" else np.float64))
    infer = "transform" if isinstance(model, PCA) else "predict"
    with config_context(device=device), warnings.catch_warnings():
        warnings.simplefilter("error")
        fitted = clone(model).fit(frame, y)
        expected = clone(model).fit(matrix, y)
        got, want = getattr(fitted, infer)(frame[:500]), getattr(expected, infer)(matrix[:500])
    if hasattr(fitted, "feature_names_in_"):
        assert list(fitted.feature_names_in_) == list(frame.columns)
    assert not hasattr(expected, "feature_names_in_")
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("model", [
    KNeighborsClassifier(), LogisticRegression(), NearestNeighbors(), PCA(2), LinearRegression(), Ridge(), ElasticNet(0.01),
], ids=lambda model: type(model).__name__)
def test_column_names_are_checked_as_scikit_learn_checks_them(data, model):
    X, y = data
    frame = _frame(X, "float64")
    query = getattr(model, {"NearestNeighbors": "kneighbors", "PCA": "transform"}.get(type(model).__name__, "predict"))
    model.fit(frame, y)
    assert list(model.feature_names_in_) == list(frame.columns)
    with pytest.raises(ValueError, match="feature names should match"):
        query(frame.rename(columns={"c0": "other"}))
    with pytest.raises(ValueError, match="feature"):
        query(frame.iloc[:, :-1])
    with pytest.warns(UserWarning, match="does not have valid feature names"):
        query(X)
    model.fit(X, y)
    assert not hasattr(model, "feature_names_in_")
    with pytest.warns(UserWarning, match="was fitted without feature names"):
        query(frame)
    with pytest.raises(TypeError, match="string names"):
        model.fit(frame.rename(columns={"c0": 0}), y)


@pytest.mark.parametrize("model", [KNeighborsClassifier(), LogisticRegression(), PCA(2)], ids=lambda m: type(m).__name__)
def test_invalid_values_raise_the_usual_errors(data, model):
    X, y = data
    frame = _frame(X, "float64")
    for value, error, message in ((np.nan, ValueError, "NaN"), (np.inf, ValueError, "infinity"),
                                  (1e300, UnsupportedInputError, "infinite in float32")):
        bad = frame.copy()
        bad.iloc[3999, 8] = value
        with tuning_context(force_backend="cpu"), pytest.raises(error, match=message):
            model.fit(bad, y)
    with pytest.raises(ValueError, match="0 sample"):
        model.fit(frame[:0], y[:0])


def test_which_containers_are_read_directly(data):
    X, _ = data
    frame = _frame(X, "float64")
    np.testing.assert_array_equal(plain_values(frame), X)
    np.testing.assert_array_equal(plain_values(frame["c0"]), X[:, 0])
    assert plain_values(X) is X
    assert plain_values(_frame(X, "mixed")).dtype == np.float64
    assert plain_values(frame.astype(int)).dtype == np.int64
    for other in (_frame(X, "nullable"), _frame(X, "boolean"), X.tolist(), frame.astype(str), frame[[]],
                  frame.astype({"c3": "category"}), frame["c1"] > 0, None):
        assert plain_values(other) is other
    before = frame.copy()
    prepared, finite = prepare_float32(frame)
    assert finite and prepared.flags.c_contiguous
    prepared[:] = 0
    pd.testing.assert_frame_equal(frame, before)


@pytest.mark.parametrize("model", [LinearRegression(), Ridge(), ElasticNet(0.01), KNeighborsRegressor()],
                         ids=lambda model: type(model).__name__)
@pytest.mark.parametrize("kind", ["float64", "float32", "int64", "Float64", "object"])
@pytest.mark.parametrize("columns", [None, 1, 2])
def test_pandas_targets_give_the_result_of_their_values(data, model, kind, columns):
    """A Series, and frames of one and two columns."""
    from sklearn.base import clone

    if columns == 2 and isinstance(model, KNeighborsRegressor):
        pytest.skip("takes one target")
    X, _ = data
    values = np.round(10 * X[:, :columns or 1])
    target = pd.DataFrame(values, columns=[f"t{i}" for i in range(values.shape[1])]).astype(kind)
    target = target if columns else target["t0"]
    matrix = values.astype(np.float32 if kind == "float32" else np.float64)
    fitted = clone(model).fit(X, target)
    expected = clone(model).fit(X, matrix if columns else matrix[:, 0])
    got, want = fitted.predict(X[:50]), expected.predict(X[:50])
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("kind", ["int64", "category", "string", "bool"])
@pytest.mark.parametrize("model", [KNeighborsClassifier(), LogisticRegression()], ids=lambda m: type(m).__name__)
def test_pandas_labels_give_the_result_of_their_values(data, model, kind):
    from sklearn.base import clone

    X, y = data
    labels = pd.Series(np.array(["b", "a"])[y] if kind in ("category", "string") else y).astype(kind)
    fitted, expected = clone(model).fit(X, labels), clone(model).fit(X, np.asarray(labels))
    np.testing.assert_array_equal(fitted.classes_, expected.classes_)
    np.testing.assert_array_equal(fitted.predict(X[:100]), expected.predict(X[:100]))
