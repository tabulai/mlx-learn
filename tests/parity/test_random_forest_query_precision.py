"""Regression tests for probability rounding and ties in forest traversal."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.ensemble import RandomForestClassifier as SkRandomForestClassifier

from mlxlearn import config_context, gpu_available
from mlxlearn.ensemble import RandomForestClassifier


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("classes,seed", [(2, 44), (2, 6), (3, 20)])
def test_predict_breaks_ties_on_averaged_probabilities(device, classes, seed):
    if device == "gpu":
        pytest.importorskip("mlxlearn._kernels._forest_metal")
        if not gpu_available():
            pytest.skip("Metal device unavailable")

    # Each tree is a stump. The bootstrap gives fractions in thirds and the
    # class totals differ by at most one rounding step after averaging.
    X = np.zeros((3, 1), dtype=np.float32)
    y = np.arange(3) % classes
    params = {"n_estimators": 6, "n_jobs": 1, "random_state": seed}
    ref = SkRandomForestClassifier(**params).fit(X, y)
    with config_context(device=device):
        model = RandomForestClassifier(**params).fit(X, y)

    dense = np.zeros((17, 1), dtype=np.float64)
    for query in (dense, csr_matrix(dense)):
        proba = model.predict_proba(query)
        np.testing.assert_array_equal(proba, ref.predict_proba(query))
        predicted = model.predict(query)
        np.testing.assert_array_equal(predicted, ref.predict(query))
        np.testing.assert_array_equal(predicted, model.classes_[proba.argmax(axis=1)])


def test_small_binary_probability_survives_plan_compilation():
    # A small positive p1 can coexist with p0 rounded to exactly 1.
    X = np.zeros((2, 1), dtype=np.float32)
    with config_context(device="cpu"):
        model = RandomForestClassifier(n_estimators=1, bootstrap=False, random_state=0)
        model.fit(X, [0, 1], sample_weight=[1.0, 1e-22])
    expected = model.estimators_[0].predict_proba(X)
    assert expected[0, 1] > 0
    for query in (X, csr_matrix(X)):
        np.testing.assert_array_equal(model.predict_proba(query), expected)


@pytest.mark.parametrize("classes", [2, 3])
def test_parallel_oob_sums_in_tree_order(classes):
    X = np.zeros((523, 1), dtype=np.float32)
    y = np.arange(len(X)) % classes
    params = {"n_estimators": 41, "random_state": 123, "oob_score": True}
    ref = SkRandomForestClassifier(**params, n_jobs=1).fit(X, y)
    with config_context(device="cpu"):
        model = RandomForestClassifier(**params, n_jobs=3).fit(X, y)
    np.testing.assert_array_equal(model.oob_decision_function_, ref.oob_decision_function_)
    assert model.oob_score_ == ref.oob_score_
