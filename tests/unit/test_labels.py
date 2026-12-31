"""The shared label encoder returns what sorting every label would."""

import warnings

import numpy as np
import pytest
from sklearn.utils.class_weight import compute_class_weight
from sklearn.utils.multiclass import check_classification_targets

from mlxlearn._common import labels as module
from mlxlearn._common.labels import encode_labels, encoded_class_weight
from mlxlearn.tree._structure import native_encode_labels

_WORDS = np.array(["zebra", "ant", "fox", "Ant", "", "\u00e9t\u00e9", "ant "])
_PICKS = np.random.default_rng(0).integers(0, 7, 300)
_INTEGERS = [np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64]


def _targets():
    for dtype in _INTEGERS:
        info = np.iinfo(dtype)
        yield f"{dtype.__name__}", (_PICKS * 3).astype(dtype)
        yield f"{dtype.__name__} extremes", np.array([info.max, info.min, info.max, 5], dtype=dtype)
        yield f"{dtype.__name__} top", np.array([info.max, info.max - 1, info.max], dtype=dtype)
        yield f"{dtype.__name__} top three", np.array([info.max, info.max - 1, info.max - 2] * 2, dtype=dtype)
    yield "negative", _PICKS - 3
    yield "wide span", _PICKS * 10**12
    yield "strided", np.repeat(_PICKS, 2)[::2]
    yield "big endian", _PICKS.astype(">i4")
    yield "bool", _PICKS > 3
    yield "one class", np.zeros(40, dtype=np.int64)
    for dtype in (np.float16, np.float32, np.float64, np.longdouble):
        yield f"{dtype.__name__}", (_PICKS - 2).astype(dtype)
    yield "negative zero", np.where(_PICKS > 3, 1.0, -0.0)
    yield "negative zero of three", np.where(_PICKS > 3, _PICKS * 1.0, -0.0)
    yield "two late classes", np.repeat([0, 1, 5], [100, 100, 1])
    yield "one late class", np.repeat([0.0, 3.0], [100, 1])
    yield "large floats", np.array([2.0**60, 1.0, 2.0**60, -(2.0**60)])
    yield "unicode", _WORDS[_PICKS]
    yield "one string", np.array(["a"] * 30)
    yield "late string", np.repeat(["b", "c", "a"], [200, 200, 1])
    yield "many strings", np.char.add("k", (_PICKS + 7 * np.arange(300) % 40).astype(str))
    yield "objects", _WORDS.astype(object)[_PICKS]
    yield "numpy strings", np.array([np.str_(word) for word in _WORDS[_PICKS]], dtype=object)


@pytest.mark.parametrize("dtype", [np.int32, np.intp])
@pytest.mark.parametrize("native", [None, native_encode_labels], ids=["numpy", "native"])
@pytest.mark.parametrize("name, y", list(_targets()), ids=lambda value: value if isinstance(value, str) else "")
def test_encoding_matches_sorting(name, y, native, dtype):
    before = y.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.simplefilter("ignore", UserWarning)
        classes, codes = encode_labels(y, dtype=dtype, native=native)
    expected, inverse = np.unique(y, return_inverse=True)
    np.testing.assert_array_equal(classes, expected)
    np.testing.assert_array_equal(codes, inverse)
    np.testing.assert_array_equal(y, before)
    assert classes.dtype == y.dtype
    assert codes.shape == y.shape and codes.dtype == dtype
    if y.dtype.kind == "f":
        np.testing.assert_array_equal(np.signbit(classes), np.signbit(expected))
    if y.dtype.kind == "O":
        assert [type(label) for label in classes] == [type(label) for label in expected]


@pytest.mark.parametrize(
    "y",
    [
        np.array([0.5, 1.5, 0.5]),
        np.array([1.0, 2.0, 2.5] * 20),
        np.array([1, 2, 3], dtype=object),
        np.array(["a", 1, "b"], dtype=object),
        np.array([None, "a", "b"], dtype=object),
        np.array([[1], "a", "b"], dtype=object),
    ],
    ids=["halves", "mixed", "object integers", "object mixture", "none", "unhashable"],
)
def test_targets_that_are_not_labels_raise_like_scikit_learn(y):
    outcome = []
    for encode in (check_classification_targets, encode_labels):
        try:
            encode(y)
            outcome.append(None)
        except (TypeError, ValueError) as error:
            outcome.append((type(error), str(error)))
    if outcome[0] is None:  # scikit-learn sorts these labels itself, and that is what fails
        with pytest.raises(TypeError):
            np.unique(y, return_inverse=True)
    else:
        assert outcome[1] == outcome[0]


@pytest.mark.parametrize("y", [np.arange(60), np.arange(60.0), np.arange(60).astype(str)])
def test_the_warning_about_too_many_classes_is_kept(y):
    def messages(call):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            call(y)
        return [str(warning.message) for warning in caught]

    assert messages(encode_labels) == messages(check_classification_targets)


@pytest.mark.parametrize("y", [_PICKS, _PICKS.astype(float), _WORDS[_PICKS], _WORDS.astype(object)[_PICKS]])
def test_ordinary_targets_are_not_sorted(y, monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("sorted every label")

    monkeypatch.setattr(np, "unique", unexpected)
    monkeypatch.setattr(module, "check_classification_targets", unexpected)
    encode_labels(y)


@pytest.mark.parametrize("class_weight", [None, "balanced", {"ant": 3.0}, {"ant": 0.5, "fox": 2.0, "Ant": 0.0}], ids=str)
@pytest.mark.parametrize("weighted", [False, True])
def test_encoded_class_weight_matches_scikit_learn(class_weight, weighted):
    y = np.array(["fox", "ant", "Ant"])[np.random.default_rng(3).choice(3, 200, p=[0.7, 0.2, 0.1])]
    weights = np.random.default_rng(4).uniform(0, 3, 200) if weighted else None
    classes, codes = encode_labels(y)
    expected = compute_class_weight(class_weight, classes=classes, y=y, sample_weight=weights) if weighted else (
        compute_class_weight(class_weight, classes=classes, y=y))
    np.testing.assert_allclose(encoded_class_weight(class_weight, classes, codes, weights), expected, rtol=1e-14)


@pytest.mark.parametrize("class_weight", ["balance", {"bee": 2.0}], ids=str)
def test_encoded_class_weight_rejects_what_scikit_learn_rejects(class_weight):
    y = np.array(["fox", "ant", "fox"])
    classes, codes = encode_labels(y)
    with pytest.raises(ValueError) as expected:
        compute_class_weight(class_weight, classes=classes, y=y)
    with pytest.raises(ValueError) as actual:
        encoded_class_weight(class_weight, classes, codes)
    assert str(actual.value) == str(expected.value)
