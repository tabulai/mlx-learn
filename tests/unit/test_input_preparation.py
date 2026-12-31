"""Input conversion retains NumPy's rounding, ownership and error policy."""

from __future__ import annotations

import gc
import weakref

import numpy as np
import pytest

from mlxlearn._common import preparation
from mlxlearn._common.preparation import cast_float32_checked
from mlxlearn._kernels import ridge_host

LARGE = preparation._NATIVE_MIN_SIZE
native = pytest.mark.skipif(not ridge_host.native_sweeps, reason="needs the native extension")


@pytest.fixture(params=["native", "NumPy"], autouse=True)
def route(request, monkeypatch):
    if request.param == "NumPy":
        monkeypatch.setattr(ridge_host, "_native", None)
    return request.param


def _numpy_bits(X):
    with np.errstate(over="ignore", invalid="ignore"):
        return X.astype(np.float32, order="C").view(np.uint32)


def test_random_float64_bits_match_numpy_exactly():
    rng = np.random.default_rng(723)
    X = rng.integers(0, 2**64 - 1, 131_073, dtype=np.uint64).view(np.float64)
    before = X.view(np.uint64).copy()
    prepared, finite = cast_float32_checked(X)
    np.testing.assert_array_equal(prepared.view(np.uint32), _numpy_bits(X))
    np.testing.assert_array_equal(X.view(np.uint64), before)
    assert finite is False


def test_rounding_ties_subnormals_signed_zero_and_nan_payloads():
    values = [0.0, -0.0, np.inf, -np.inf, np.nan]
    for exponent in range(-150, 128):
        for significand in (1.0, 1.0 + 2**-23, 2.0 - 2**-23):
            value = np.ldexp(significand, exponent)
            halfway = value + np.ldexp(1.0, exponent - 24)
            for item in (value, halfway, np.nextafter(halfway, -np.inf),
                         np.nextafter(halfway, np.inf)):
                values.extend((item, -item))
    X = np.array(values, dtype=np.float64)
    # Include signaling NaNs and payloads too small to survive truncation.
    payloads = np.array([0x7FF0000000000001, 0xFFF123456789ABCD], dtype=np.uint64)
    X = np.resize(np.concatenate((X, payloads.view(np.float64))), LARGE + 5)
    prepared, finite = cast_float32_checked(X)
    np.testing.assert_array_equal(prepared.view(np.uint32), _numpy_bits(X))
    assert finite is False


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf, 1e300, -1e300])
def test_one_nonfinite_or_overflowing_value_is_reported(order, bad_value):
    X = np.ones((7001, 11), order=order)
    for place in ((0, 0), (3500, 5), (7000, 10)):
        X[place] = bad_value
        with np.errstate(over="raise", invalid="raise"):
            prepared, finite = cast_float32_checked(X)
        assert finite is False
        np.testing.assert_array_equal(prepared.view(np.uint32), _numpy_bits(X))
        X[place] = 1.0
    assert cast_float32_checked(X)[1] is True


@pytest.mark.parametrize("dtype", ["f8", "f4"])
@pytest.mark.parametrize("shape", [(20_000, 1), (1, 20_000), (4000, 7), (4097, 8), (3000, 16), (1000, 33),
                                   (70, 1000), (9, 40_000), (100_003, 19)])
@pytest.mark.parametrize("serial", [False, True])
def test_layouts(monkeypatch, dtype, shape, serial):
    """Column order gives the same matrix, also on the one thread a forked process has."""
    monkeypatch.setattr(ridge_host, "dispatch_lost", lambda: serial)
    X = np.random.default_rng(0).normal(size=shape).astype(dtype)
    for values in (X, np.asfortranarray(X), np.asfortranarray(X)[:, ::-1], X[::-1]):
        prepared, finite = cast_float32_checked(values)
        assert finite is True
        assert prepared.flags.c_contiguous and prepared.dtype == np.float32
        np.testing.assert_array_equal(prepared, values.astype(np.float32))
        if not (values.dtype == np.float32 and values.flags.c_contiguous):
            assert not np.shares_memory(prepared, values)


def test_readonly_input_has_owned_output():
    X = np.linspace(-3, 3, LARGE + 3)
    X.setflags(write=False)
    expected = X.astype(np.float32)
    prepared, finite = cast_float32_checked(X)
    assert finite is True
    assert prepared.flags.c_contiguous
    assert prepared.flags.writeable
    assert not X.flags.writeable
    assert not np.shares_memory(prepared, X)
    np.testing.assert_array_equal(prepared, expected)
    prepared.fill(0)
    np.testing.assert_array_equal(X, np.linspace(-3, 3, LARGE + 3))


@pytest.mark.parametrize("layout", ["small", "strided", "big-endian", "scalar", "empty", "unaligned"])
def test_other_layouts_convert_as_numpy_does(layout):
    X = np.linspace(-2, 2, 1 << 16).reshape(256, 256)
    if layout == "small":
        X = X[:2].copy()
    elif layout == "strided":
        X = X[:, ::2]
    elif layout == "big-endian":
        X = X.astype(">f8")
    elif layout == "scalar":
        X = np.array(0.1, dtype=np.float64)
    elif layout == "empty":
        X = X[:0]
    else:
        storage = np.zeros(X.nbytes + 1, np.uint8)[1:]
        unaligned = storage.view(np.float64).reshape(X.shape)
        unaligned[:] = X
        X = unaligned
    prepared, finite = cast_float32_checked(X)
    assert prepared.shape == X.shape
    assert prepared.flags.c_contiguous
    assert not np.shares_memory(prepared, X)
    assert finite is True
    np.testing.assert_array_equal(prepared.view(np.uint32), _numpy_bits(X))


@pytest.mark.parametrize("size", [17, LARGE + 1])
def test_underflow_raise_policy_is_preserved(size):
    X = np.ones(size)
    X[-1] = 1e-320
    with np.errstate(under="raise"):
        before = np.geterr()
        with pytest.raises(FloatingPointError, match="underflow"):
            cast_float32_checked(X)
        assert np.geterr() == before


@pytest.mark.parametrize("policy", ["ignore", "warn", "call", "log", "print"])
def test_underflow_policies_and_callbacks_are_preserved(policy, capfd):
    X = np.ones(LARGE + 1)
    X[-1] = 1e-320
    events = []

    class Log:
        def write(self, text):
            events.append(text)

    callback = Log() if policy == "log" else lambda message, flag: events.append((message, flag))
    with np.errstate(under=policy, call=callback):
        before = np.geterr()
        if policy == "warn":
            with pytest.warns(RuntimeWarning, match="underflow"):
                prepared, finite = cast_float32_checked(X)
        else:
            prepared, finite = cast_float32_checked(X)
        assert np.geterr() == before
        assert np.geterrcall() is callback
    assert finite is True
    assert prepared[-1] == 0
    if policy in ("call", "log"):
        assert events and "underflow" in str(events)
    if policy == "print":
        assert "underflow" in capfd.readouterr().err


def test_no_source_is_retained():
    references = []
    for offset in range(4):
        X = np.arange(LARGE, dtype=np.float64) + offset
        references.append(weakref.ref(X))
        prepared, finite = cast_float32_checked(X)
        assert finite is True
        np.testing.assert_array_equal(prepared, X.astype(np.float32))
        del X, prepared
    gc.collect()
    assert all(reference() is None for reference in references)


@native
def test_the_native_copy_rejects_what_it_cannot_read(route):
    if route == "NumPy":
        return
    copy, x = ridge_host._native.copy_rows, np.ones((4, 3))
    for source, target in ((x, np.empty((3, 4))), (x, np.empty((4, 3), np.int32)), (x.astype("i8"), np.empty((4, 3))),
                           (np.ones((4, 3), np.float32), np.empty((4, 3))), (x, np.empty(12)),
                           (np.ones((2, 3, 4), order="F"), np.empty((2, 3, 4))), (x[:0], np.empty((0, 3)))):
        with pytest.raises(ValueError, match="row-major copy"):
            copy(source, target, False)
    for source, target in ((x[:, ::2], np.empty((4, 2))), (x, np.empty((4, 3), order="F"))):
        with pytest.raises((ValueError, BufferError)):
            copy(source, target, False)
