"""Containers, labels, weights and reports of LogisticRegression that are easy to get almost right."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import warnings
from decimal import Decimal
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression as SkLogisticRegression

from mlxlearn._common.config import config_context, tuning_context
from mlxlearn._common.labels import encode_labels
from mlxlearn._common.validation import check_float32_range
from mlxlearn._solvers.logistic import _needs_float64_certificate
from mlxlearn.exceptions import MLXLearnError, UnsupportedInputError
from mlxlearn.linear_model import LogisticRegression, Ridge
from mlxlearn.patching._estimators import LogisticRegression as PatchedLogisticRegression

RNG = np.random.default_rng(1)
YEARS = RNG.normal(size=(400, 4)) * [10, 1, 1, 1] + [2000, 0, 0, 0]
LABELS = ((YEARS - YEARS.mean(0)) / YEARS.std(0) @ [1, 1, -1, 0.5] + RNG.logistic(size=400) > 0).astype(int)


def exact_gradient(model, X, y):
    """Largest entry of the float64 gradient of the mean objective, for two classes."""
    raw = X @ model.coef_[0] + model.intercept_[0]
    residual = 1 / (1 + np.exp(-np.clip(raw, -700, 700))) - (y == model.classes_[1])
    gradient = residual @ X / len(y) + model.coef_[0] / (model.C * len(y))
    return max(np.abs(gradient).max(), abs(residual.mean()))


@pytest.mark.parametrize("dtype", ["e", "f", "d", "g"])
@pytest.mark.parametrize("container", [list, tuple])
def test_rows_in_a_list_are_fitted_in_float64(container, dtype):
    """scikit-learn converts containers without a dtype to float64, whatever the rows hold."""
    rows = container(YEARS.astype(dtype))
    model, stock = PatchedLogisticRegression(max_iter=1000), SkLogisticRegression(max_iter=1000)
    np.testing.assert_array_equal(model.fit(rows, LABELS).coef_, stock.fit(rows, LABELS).coef_)
    assert model.coef_.dtype == stock.coef_.dtype == np.float64
    np.testing.assert_array_equal(model.predict_proba(rows), stock.predict_proba(rows))


def test_the_range_check_creates_no_objects_for_a_dataframe(monkeypatch):
    """pandas.get_dummies returns boolean columns beside the numeric ones."""
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(YEARS, columns=list("abcd")).assign(city=YEARS[:, 1] > 0)
    beyond = frame.assign(a=np.where(frame.a > 2000, 1e300, frame.a))

    def convert(self, *args, **kwargs):
        raise AssertionError("np.asarray makes an object array of this table")

    monkeypatch.setattr(pd.DataFrame, "__array__", convert)
    check_float32_range(frame)
    check_float32_range(frame.astype({"a": "Float64"}))
    with pytest.raises(UnsupportedInputError, match="infinite in float32"):
        check_float32_range(beyond)


def test_float16_labels_need_no_comparison_beyond_float16():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        classes, codes = encode_labels(LABELS.astype(np.float16), dtype=np.int32)
    assert classes.dtype == np.float16 and classes.tolist() == [0, 1]
    np.testing.assert_array_equal(codes, LABELS)


@pytest.mark.parametrize("weights", [
    lambda w: w, lambda w: w.astype(object), lambda w: [Decimal(value) for value in w.tolist()],
], ids=["float64", "object", "Decimal"])
def test_negative_weights_of_any_type_fall_back(weights):
    signed = np.where(np.arange(400) == 7, -0.5, 1.0)
    large = {"logreg_min_samples": 1, "logreg_min_work": 1, "logreg_tall_min_samples": 1, "logreg_tall_min_work": 1}
    X = YEARS - [2000, 0, 0, 0]
    with config_context(fallback_policy="silent"), tuning_context(**large):
        model = PatchedLogisticRegression().fit(X, LABELS, weights(signed))
    np.testing.assert_array_equal(model.coef_, SkLogisticRegression().fit(X, LABELS, signed).coef_)
    with pytest.raises(UnsupportedInputError, match="negative"):
        LogisticRegression().fit(X, LABELS, weights(signed))


@pytest.mark.parametrize("estimator", [LogisticRegression, PatchedLogisticRegression])
def test_a_failed_refit_does_not_mix_two_fits(estimator):
    """classes_ belongs to the refit already while coef_ still belongs to the first fit."""
    X = YEARS - [2000, 0, 0, 0]
    names, others = np.array(["bad", "good"])[LABELS], np.array(["ant", "zebra"])[LABELS]
    model = estimator().fit(X, names)
    with pytest.raises(ValueError):
        model.fit(X, others, sample_weight=np.full(400, np.nan))
    for method in (model.predict, model.predict_proba, model.decision_function):
        with pytest.raises(MLXLearnError, match="did not complete"):
            method(X)
    ridge = Ridge().fit(X, LABELS)
    with pytest.raises(ValueError):
        ridge.fit(np.full((400, 4), np.nan), LABELS)
    ridge.predict(X)  # a regressor has no classes_ and follows scikit-learn


@pytest.mark.skipif(not mx.metal.is_available(), reason="needs a GPU")
def test_the_reported_gradient_is_the_gradient_of_the_data():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(20_000, 6))
    y = (Z @ [1, -1, 0.5, 0.3, 1, 0.2] + rng.logistic(size=20_000) > 0).astype(int)
    X = Z * 0.1 + 1e6
    with tuning_context(force_backend="mlx"), pytest.warns(ConvergenceWarning, match="max_iter") as caught:
        model = LogisticRegression(max_iter=100).fit(X, y)
    reported = float(re.search(r"max\|gradient\| is (\S+) against", str(caught[0].message)).group(1))
    assert reported == pytest.approx(exact_gradient(model, X, y), rel=0.1)


@pytest.mark.parametrize("container", ["array", "list", "DataFrame"])
def test_convergence_is_checked_on_every_container(container):
    """float32 cannot hold these columns well enough for the tolerance."""
    rng = np.random.default_rng(6)
    Z = rng.normal(size=(60, 2))
    X = Z * 0.03 + [2660.0, 1200.0]
    y = (Z @ [1.5, -1] + rng.logistic(size=60) > 0).astype(int)
    data = {"array": lambda: X, "list": X.tolist, "DataFrame": lambda: pytest.importorskip("pandas").DataFrame(X)}
    with warnings.catch_warnings(record=True) as caught, config_context(device="cpu"):
        warnings.simplefilter("always")
        model = LogisticRegression(C=100.0, tol=0.01, max_iter=1000).fit(data[container](), y)
    assert exact_gradient(model, X, y) <= 0.01 or [w.category for w in caught] == [ConvergenceWarning]


def test_offsets_amplify_the_rounding_of_the_data():
    """The same rounding errors matter more the farther the columns are from zero, and less with more rows."""
    state, coef = SimpleNamespace(grad_max_abs=0.0), np.array([[1.0]])

    def risky(offset, rows):
        X = np.zeros((rows, 1)) + offset
        return _needs_float64_certificate(state, np.array([offset]), 1e-2, X + 1e-5, X.astype(np.float32), coef)

    assert risky(4096.0, 100) and not risky(4.0, 100) and not risky(4096.0, 10_000_000)


FORK = """
import os, signal, warnings
import numpy as np
warnings.simplefilter("ignore")
from mlxlearn import config_context
from mlxlearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)
X, Q = rng.normal(size=(2000, 400)), rng.normal(size=(60000, 400))
model = LogisticRegression(max_iter=5).fit(X, X[:, 0] > 0)
expected = model.predict_proba(Q)  # threaded BLAS
for diagnostics in (True, False):
    child = os.fork()
    if not child:
        signal.alarm(60)
        with config_context(diagnostics=diagnostics):
            os._exit(0 if np.allclose(model.predict_proba(Q), expected) else 3)
    print(diagnostics, os.waitpid(child, 0)[1])
"""


@pytest.mark.skipif(sys.platform != "darwin" or not hasattr(os, "fork"), reason="macOS forks")
def test_a_forked_child_predicts_without_diagnostics_too():
    result = subprocess.run([sys.executable, "-W", "ignore", "-c", FORK], capture_output=True, text=True, timeout=240)
    assert result.stdout.split() == ["True", "0", "False", "0"], result.stderr[-2000:]
