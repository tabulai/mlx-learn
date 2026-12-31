"""Small plain queries skip scikit-learn's input validation; the answers must stay its own."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn import decomposition, linear_model

from mlxlearn import config_context
from mlxlearn.patching import _estimators as patched

MODELS = {
    "LinearRegression": (linear_model, {}, ["predict"]),
    "Ridge": (linear_model, {}, ["predict"]),
    "Lasso": (linear_model, {"alpha": 0.01}, ["predict"]),
    "ElasticNet": (linear_model, {"alpha": 0.01}, ["predict"]),
    "LogisticRegression": (linear_model, {}, ["predict", "predict_proba", "decision_function"]),
    "PCA": (decomposition, {"n_components": 2}, ["transform"]),
    "PCA whitened": (decomposition, {"n_components": 2, "whiten": True}, ["transform"]),
}
QUERIES = {
    "float64": lambda Q: Q,
    "float32": lambda Q: Q.astype(np.float32),
    "one row": lambda Q: Q[:1],
    "fortran": np.asfortranarray,
    "strided": lambda Q: np.repeat(Q, 2, axis=1)[::2, ::2],
    "swapped bytes": lambda Q: Q.astype(">f8"),
    "integers": lambda Q: Q.astype(np.int64),
    "list": lambda Q: Q.tolist(),
}
INVALID = {
    "nan": lambda Q: np.where(np.arange(5) == 2, np.nan, Q),
    "infinity": lambda Q: np.where(np.arange(5) == 2, np.inf, Q),
    "too narrow": lambda Q: Q[:, :4],
    "one dimension": lambda Q: Q[0],
    "no rows": lambda Q: Q[:0],
}


@pytest.fixture(autouse=True)
def silent_fallbacks():
    with config_context(fallback_policy="silent"):
        yield


def _pair(name, dtype=np.float64):
    """A patched model and a scikit-learn model with the same fitted attributes."""
    module, params, methods = MODELS[name]
    rng = np.random.default_rng(5)
    X = rng.normal(size=(200, 5)).astype(dtype)
    y = X[:, 0] - X[:, 1] + 0.1 * rng.normal(size=200)
    if name == "LogisticRegression":
        y = np.digitize(y, [-0.5, 0.5])
    ours, theirs = (getattr(m, name.split()[0])(**params).fit(X, y) for m in (patched, module))
    vars(theirs).update({k: v for k, v in vars(ours).items() if k.endswith("_") and k[0] != "_"})
    return ours, theirs, methods, 3 * rng.normal(size=(30, 5))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("name", MODELS)
def test_small_queries_give_scikit_learns_answers(name, dtype):
    ours, theirs, methods, Q = _pair(name, dtype)
    for kind, convert in QUERIES.items():
        for method in methods:
            query = convert(Q)
            got, expected = getattr(ours, method)(query), getattr(theirs, method)(query)
            assert (type(got), got.dtype, got.shape) == (type(expected), expected.dtype, expected.shape), kind
            np.testing.assert_array_equal(got, expected, err_msg=f"{kind} {method}")


@pytest.mark.parametrize("name", MODELS)
def test_small_queries_raise_scikit_learns_errors(name):
    ours, theirs, methods, Q = _pair(name)
    for kind, convert in INVALID.items():
        for method in methods:
            with pytest.raises(ValueError) as expected:
                getattr(theirs, method)(convert(Q))
            with pytest.raises(ValueError) as got:
                getattr(ours, method)(convert(Q))
            assert str(got.value) == str(expected.value), kind


@pytest.mark.parametrize("name", MODELS)
def test_small_queries_keep_the_warning_about_feature_names(name):
    ours, _, methods, Q = _pair(name)
    ours.feature_names_in_ = np.array(list("abcde"), dtype=object)  # as after a fit on a DataFrame
    for method in methods:
        with pytest.warns(UserWarning, match="valid feature names"):
            getattr(ours, method)(Q)


def test_small_projections_keep_the_requested_container():
    pytest.importorskip("pandas")
    ours, theirs, _, Q = _pair("PCA")
    got, expected = (model.set_output(transform="pandas").transform(Q) for model in (ours, theirs))
    assert list(got.columns) == list(expected.columns)
    np.testing.assert_array_equal(got.to_numpy(), expected.to_numpy())
