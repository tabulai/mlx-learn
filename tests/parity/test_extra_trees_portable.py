"""ExtraTreesClassifier when the native forest extension is absent."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.ensemble import ExtraTreesClassifier as SkExtraTreesClassifier

from mlxlearn import config_context, get_last_backend_event
from mlxlearn.ensemble import ExtraTreesClassifier, _forest


def test_portable_extra_trees_near_constant_feature(monkeypatch):
    monkeypatch.setattr(_forest, "_cpu_native", None)
    X = np.array([[0.0], [1e-9]], dtype=np.float32)
    params = {"n_estimators": 1, "random_state": 42}
    ref = SkExtraTreesClassifier(**params).fit(X, [0, 1])
    with config_context(device="cpu"):
        model = ExtraTreesClassifier(**params).fit(X, [0, 1])
    np.testing.assert_array_equal(
        model.estimators_[0].tree_.threshold, ref.estimators_[0].tree_.threshold
    )


@pytest.mark.parametrize(
    "options, weighted",
    [
        ({"max_features": 1}, False),
        ({"bootstrap": True, "max_samples": 0.75, "min_samples_leaf": 3}, True),
        ({"max_features": None, "min_weight_fraction_leaf": 0.04}, True),
    ],
)
def test_portable_extra_trees(monkeypatch, options, weighted):
    monkeypatch.setattr(_forest, "_cpu_native", None)
    rng = np.random.RandomState(53)
    X = rng.normal(size=(120, 6)).astype(np.float32)
    # Constant features consume a feature draw but no threshold draw.
    X[:, 0] = 1
    X[:, 3] = X[:, 3] > 0
    X[:, 5] = 0
    y = rng.randint(0, 3, size=len(X))
    weights = rng.uniform(0.1, 2.0, size=len(X)) if weighted else None
    params = dict(n_estimators=7, max_depth=5, random_state=13, **options)
    ref = SkExtraTreesClassifier(**params).fit(X, y, sample_weight=weights)
    with config_context(device="cpu"):
        model = ExtraTreesClassifier(**params).fit(X, y, sample_weight=weights)
    assert get_last_backend_event().extra["solver"] == "numpy"
    for actual, expected in zip(model.estimators_, ref.estimators_, strict=True):
        np.testing.assert_array_equal(actual.tree_.feature, expected.tree_.feature)
        np.testing.assert_array_equal(actual.tree_.threshold, expected.tree_.threshold)
        np.testing.assert_array_equal(actual.tree_.n_node_samples, expected.tree_.n_node_samples)
        np.testing.assert_array_equal(
            actual.tree_.weighted_n_node_samples, expected.tree_.weighted_n_node_samples
        )
    np.testing.assert_array_equal(model.apply(X), ref.apply(X))
    np.testing.assert_array_equal(model.predict(X), ref.predict(X))
    np.testing.assert_array_equal(model.predict_proba(X), ref.predict_proba(X))
