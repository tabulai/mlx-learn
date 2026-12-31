"""Sorted classes and integer codes of a classification target.

Every classifier needs what ``np.unique(y, return_inverse=True)`` returns. Sorting
all labels for it is the slowest step of many fits, although there are usually
only a few distinct values.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from .validation import check_classification_targets, compute_class_weight

__all__ = ["encode_labels", "encoded_class_weight"]

#: Integers up to this magnitude are exact in float64.
_EXACT_FLOAT = 2.0**53


def encode_labels(
    y: np.ndarray,
    *,
    dtype: type[np.signedinteger] = np.intp,
    native: Callable[[np.ndarray], Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the sorted classes of a one-dimensional target and the code of each label.

    The result equals ``np.unique(y, return_inverse=True)`` with codes of ``dtype``.
    Regression targets raise scikit-learn's error, and its warning about nearly as
    many classes as samples is kept. ``native`` is an optional compiled encoder for
    integer labels.
    """
    kind = y.dtype.kind
    encoded = None
    if y.size:
        if kind in "biuf":
            encoded = _number_codes(y, dtype, native if kind != "f" else None)
        elif kind in "OU":
            encoded = _string_codes(y, dtype)
    # Integers, booleans and strings are class labels whatever their values.
    discrete = encoded is not None or kind in "biuU"
    if not discrete:
        check_classification_targets(y)
    classes, codes = np.unique(y, return_inverse=True) if encoded is None else encoded
    if discrete and classes.size * 2 > y.size:
        check_classification_targets(y)
    return classes, codes.astype(dtype, copy=False)


def encoded_class_weight(
    class_weight: Any,
    classes: np.ndarray,
    codes: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> np.ndarray:
    """scikit-learn's ``compute_class_weight`` for labels that are already encoded.

    Only "balanced" depends on the labels, and then only on the weight of each class,
    so scikit-learn does not have to sort them again.
    """
    if not (isinstance(class_weight, str) and class_weight == "balanced"):
        return compute_class_weight(class_weight, classes=classes, y=classes)
    each = np.arange(classes.size)
    totals = np.bincount(codes, weights=sample_weight, minlength=classes.size)
    return compute_class_weight(class_weight, classes=each, y=each, sample_weight=totals.astype(np.float64))


def _number_codes(y, dtype, native):
    if native is not None and y.dtype.isnative and y.flags.c_contiguous and y.flags.aligned:
        encoded = native(y)
        if encoded is not None:
            classes, codes, _ = encoded
            return np.frombuffer(classes, dtype=y.dtype).copy(), np.frombuffer(codes, dtype=np.int32)
    low, high = y.min(), y.max()
    # float16 cannot hold the bound, so the comparison takes place in float64.
    if y.dtype.kind == "f" and not (
        -_EXACT_FLOAT <= float(low) and float(high) <= _EXACT_FLOAT and low % 1 == 0 and high % 1 == 0
    ):
        return None
    # Two classes are the most common case and need one comparison per label.
    head = y[:64]
    if np.all((head == low) | (head == high)):
        positive = y == high
        if np.all(positive | (y == low)):
            if low == high:
                return np.array([low], dtype=y.dtype), np.zeros(y.size, dtype)
            return np.array([low, high], dtype=y.dtype), positive.astype(dtype)
    first, span = int(low), int(high) - int(low) + 1
    if span > max(1024, y.size) or int(high) >= 2**63:
        return None
    offsets = y.astype(np.intp, copy=False)
    if y.dtype.kind == "f" and not np.array_equal(offsets, y):
        return None
    if first:
        offsets = offsets - first
    present = np.zeros(span, dtype=bool)
    present[offsets] = True
    values = np.flatnonzero(present)
    table = np.empty(span, dtype=dtype)
    table[values] = np.arange(values.size)
    codes = table[offsets]
    classes = (values + first).astype(y.dtype)
    if y.dtype.kind == "f":
        classes[codes] = y  # keeps the sign of a zero label
    return classes, codes


def _string_codes(y, dtype):
    if y.dtype.kind == "U":
        # Comparing a fixed-width array with each of a few classes creates no strings.
        few = sorted(set(y[:256].tolist()))
        if len(few) <= 8:
            codes, matched = np.zeros(y.size, dtype), 0
            for code, label in enumerate(few):
                equal = y == label
                matched += np.count_nonzero(equal)
                if code:
                    codes[equal] = code
            if matched == y.size:
                return np.array(few, dtype=y.dtype), codes
    labels = y.tolist()
    try:
        found = set(labels)
    except TypeError:
        return None
    if not all(type(label) is str for label in found):
        return None
    found = sorted(found)
    position = {label: code for code, label in enumerate(found)}
    codes = np.fromiter(map(position.__getitem__, labels), dtype=dtype, count=len(labels))
    return np.array(found, dtype=y.dtype), codes
