"""The small automatic fit shortcut preserves validation and owned state."""

from __future__ import annotations

import contextlib
import gc
import weakref

import numpy as np
import pytest

from mlxlearn._common.config import tuning_context
from mlxlearn._common.preparation import prepare_float32
from mlxlearn.exceptions import UnsupportedInputError
from mlxlearn.neighbors import KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors, _base


@pytest.fixture(autouse=True)
def _cpu_only_auto(monkeypatch):
    from mlxlearn._common import base

    monkeypatch.setattr(base, "resolve_device", lambda requested: "cpu")


def _observe_validation(monkeypatch):
    calls = []
    original = _base.validate_data

    def observe(estimator, X, *args, **kwargs):
        calls.append((X, kwargs))
        return original(estimator, X, *args, **kwargs)

    monkeypatch.setattr(_base, "validate_data", observe)
    return calls


def _ordinary_fit(model, X):
    prepared, finite = prepare_float32(X, scan=True)
    return _base.validate_data(
        model, prepared, accept_sparse=False, dtype=np.float32, order="C",
        ensure_min_samples=1, ensure_all_finite=not finite, reset=True,
    )


@pytest.mark.parametrize("readonly", [False, True])
def test_small_canonical_fit_skips_redundant_validation_and_owns_source(monkeypatch, readonly):
    source = np.arange(64, dtype=np.float32).reshape(16, 4).copy()
    X = source.view()
    X.setflags(write=not readonly)
    expected = X.copy()
    calls = _observe_validation(monkeypatch)
    model = NearestNeighbors(n_neighbors=1).fit(X)
    assert len(calls) == 1 and calls[0][0] is X
    assert calls[0][1] == {"skip_check_array": True, "reset": True}
    assert model.n_features_in_ == 4 and model.n_samples_fit_ == 16
    assert X.flags.writeable is (not readonly)
    assert not np.shares_memory(model._index_.training_data, source)
    source.fill(-100)
    model._fit_X.fill(1000)
    np.testing.assert_array_equal(model._index_.training_data, expected)
    np.testing.assert_array_equal(model.kneighbors(expected[[3]], return_distance=False), [[3]])


def test_small_canonical_refit_resets_dataframe_feature_names_and_feature_count(monkeypatch):
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(np.zeros((8, 4), dtype=np.float32), columns=list("abcd"))
    model = NearestNeighbors(n_neighbors=1).fit(frame)
    np.testing.assert_array_equal(model.feature_names_in_, list("abcd"))
    X = np.arange(30, dtype=np.float32).reshape(10, 3)
    calls = _observe_validation(monkeypatch)
    model.fit(X)
    assert calls[0][1] == {"skip_check_array": True, "reset": True}
    assert model.n_features_in_ == 3 and model.n_samples_fit_ == 10
    assert not hasattr(model, "feature_names_in_")
    with pytest.raises(ValueError, match="features"):
        model.kneighbors(np.zeros((1, 4), dtype=np.float32))


def test_small_fit_preserves_extremes_subnormals_and_signed_zero():
    info = np.finfo(np.float32)
    X = np.array([
        [info.max, -info.max, info.tiny, -info.tiny],
        [np.nextafter(np.float32(0), np.float32(1)), 0.0, -0.0, 1.0],
    ], dtype=np.float32)
    expected_bits = X.view(np.uint32).copy()
    with np.errstate(over="raise", invalid="raise"):
        model = NearestNeighbors(n_neighbors=1).fit(X)
    np.testing.assert_array_equal(model._index_.training_data.view(np.uint32), expected_bits)
    np.testing.assert_array_equal(X.view(np.uint32), expected_bits)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_small_fit_uses_ordinary_validation_errors(monkeypatch, bad):
    X = np.zeros((8, 4), dtype=np.float32)
    X[-1, -1] = bad
    with pytest.raises(ValueError) as expected:
        _ordinary_fit(NearestNeighbors(), X)
    calls = _observe_validation(monkeypatch)
    with pytest.raises(type(expected.value)) as actual:
        NearestNeighbors().fit(X)
    assert str(actual.value) == str(expected.value)
    assert len(calls) == 1 and not calls[0][1].get("skip_check_array", False)


@pytest.mark.parametrize("X", [
    np.empty((0, 4), dtype=np.float32),
    np.empty((3, 0), dtype=np.float32),
    np.zeros(4, dtype=np.float32),
    np.zeros((1, 2, 4), dtype=np.float32),
    np.array(2, dtype=np.float32),
], ids=["no_rows", "no_features", "one_dimension", "three_dimensions", "scalar"])
def test_malformed_small_fits_preserve_error_type_and_message(monkeypatch, X):
    with pytest.raises((ValueError, TypeError)) as expected:
        _ordinary_fit(NearestNeighbors(), X)
    calls = _observe_validation(monkeypatch)
    with pytest.raises(type(expected.value)) as actual:
        NearestNeighbors().fit(X)
    assert str(actual.value) == str(expected.value)
    assert len(calls) == 1 and not calls[0][1].get("skip_check_array", False)


@pytest.mark.parametrize("kind", [
    "fortran", "strided", "negative_stride", "integer", "list", "subclass",
    "non_native", "dtype_metadata",
])
def test_noncanonical_small_fits_keep_ordinary_conversion(monkeypatch, kind):
    class ArraySubclass(np.ndarray):
        pass

    values = np.arange(48, dtype=np.float32).reshape(12, 4)
    variants = {
        "fortran": np.asfortranarray(values),
        "strided": values[::2],
        "negative_stride": values[::-1],
        "integer": values.astype(np.int64),
        "list": values.tolist(),
        "subclass": values.view(ArraySubclass),
        "non_native": values.astype(values.dtype.newbyteorder("S")),
        "dtype_metadata": values.view(np.dtype(np.float32, metadata={"unit": "meters"})),
    }
    X = variants[kind]
    expected = _ordinary_fit(NearestNeighbors(), X)
    calls = _observe_validation(monkeypatch)
    model = NearestNeighbors(n_neighbors=1).fit(X)
    assert len(calls) == 1 and not calls[0][1].get("skip_check_array", False)
    stored = model._index_.training_data
    assert type(stored) is np.ndarray and stored.dtype == np.float32
    assert stored.dtype.metadata is None and stored.flags.c_contiguous
    np.testing.assert_array_equal(stored, expected)


def test_validated_float64_cast_remains_owned_after_small_fit():
    X = np.arange(64, dtype=np.float64).reshape(16, 4).copy()
    expected = X.astype(np.float32)
    model = NearestNeighbors(n_neighbors=1).fit(X)
    assert not np.shares_memory(model._index_.training_data, X)
    X.fill(-100)
    np.testing.assert_array_equal(model._index_.training_data, expected)


@pytest.mark.parametrize("shape", [(2049, 4), (16, 65), (50000, 32), (4096, 128)])
def test_large_and_wide_fits_are_scanned_once(monkeypatch, shape):
    X = np.random.default_rng(594).normal(size=shape).astype(np.float32)
    original, scans = np.isfinite, []

    def count(values, *args, **kwargs):
        scans.append(np.size(values))
        return original(values, *args, **kwargs)

    calls = _observe_validation(monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(np, "isfinite", count)
        model = NearestNeighbors(n_neighbors=1).fit(X)
    assert [size for size in scans if size > 1] == [X.size]
    assert len(calls) == 1 and calls[0][1] == {"skip_check_array": True, "reset": True}
    assert model.n_features_in_ == shape[1] and model.n_samples_fit_ == shape[0]


def _outcome(call):
    try:
        value = call()
    except Exception as error:
        return type(error), str(error)
    return value.dtype, value.tolist()


_ROWS = 16
_TARGETS = {
    "integers": np.arange(_ROWS) % 3,
    "booleans": np.arange(_ROWS) % 2 == 0,
    "float32": np.arange(_ROWS, dtype=np.float32) % 3,
    "float64": np.arange(_ROWS, dtype=np.float64) % 3,
    "float16": np.arange(_ROWS, dtype=np.float16) % 3,
    "strided": (np.arange(2 * _ROWS) % 3)[::2],
    "swapped": (np.arange(_ROWS) % 3).astype(np.dtype(np.int64).newbyteorder("S")),
    "column": (np.arange(_ROWS) % 3)[:, None],
    "list": (np.arange(_ROWS) % 3).tolist(),
    "objects": (np.arange(_ROWS) % 3).astype(object),
    "strings": np.array(["a", "b"])[np.arange(_ROWS) % 2],
    "continuous": np.linspace(0, 1, _ROWS),
    "short": np.arange(_ROWS - 1) % 3,
    "nan": np.where(np.arange(_ROWS) == 5, np.nan, 1.0),
    "infinite": np.where(np.arange(_ROWS) == 5, np.inf, 1.0),
    "complex": np.ones(_ROWS, dtype=complex),
    "scalar": np.array(1.0),
    "missing": None,
}


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("target", _TARGETS)
@pytest.mark.parametrize("estimator", [KNeighborsClassifier, KNeighborsRegressor])
def test_supervised_fits_treat_targets_as_ordinary_validation_does(monkeypatch, estimator, target):
    X, y = np.arange(4 * _ROWS, dtype=np.float32).reshape(_ROWS, 4), _TARGETS[target]
    classifier = estimator is KNeighborsClassifier

    def fitted():
        model = estimator(n_neighbors=1).fit(X, y)
        return model.classes_[model._y] if classifier else model._y

    outcome = _outcome(fitted)
    monkeypatch.setattr(_base, "_plain_target", lambda y, rows: False)
    calls = _observe_validation(monkeypatch)
    assert _outcome(fitted) == outcome
    assert len(calls) == 1 and not calls[0][1].get("skip_check_array", False)


def test_supervised_fits_of_plain_arrays_skip_redundant_validation(monkeypatch):
    X, y = np.arange(4 * _ROWS, dtype=np.float32).reshape(_ROWS, 4), np.arange(_ROWS) % 2
    calls = _observe_validation(monkeypatch)
    models = [estimator(n_neighbors=1).fit(X, y) for estimator in (KNeighborsClassifier, KNeighborsRegressor)]
    assert [options for _, options in calls] == [{"skip_check_array": True, "reset": True}] * 2
    for model in models:
        np.testing.assert_array_equal(model.predict(X), y)


def test_explicit_cpu_fits_take_the_same_shortcut(monkeypatch):
    X = np.arange(64, dtype=np.float32).reshape(16, 4)
    calls = _observe_validation(monkeypatch)
    with tuning_context(force_backend="cpu"):
        model = NearestNeighbors(n_neighbors=1).fit(X)
    assert model.execution_policy_ == "fixed"
    assert len(calls) == 1 and calls[0][1] == {"skip_check_array": True, "reset": True}


@pytest.mark.parametrize("estimator, method", [
    (KNeighborsClassifier, "predict"), (KNeighborsClassifier, "predict_proba"), (KNeighborsRegressor, "predict"),
    (NearestNeighbors, "kneighbors"),
])
def test_a_rejected_query_is_released(estimator, method):
    """The traceback of an error refers to the query, so no frame in it may refer to the error."""
    X = np.random.default_rng(0).normal(size=(200, 4))
    model, query = estimator().fit(X, X[:, 0] > 0), X[:50].copy()
    query[3, 1] = 1e300  # beyond float32
    released = weakref.ref(query)
    gc.disable()
    try:
        with contextlib.suppress(UnsupportedInputError):
            getattr(model, method)(query)
            pytest.fail("the query was accepted")
        del query
        assert released() is None
    finally:
        gc.enable()
