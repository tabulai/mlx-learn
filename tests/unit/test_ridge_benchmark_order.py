"""Warm Ridge timings should expose each provider to the same incoming work."""

from collections import Counter
from itertools import product
from random import Random

import pytest
from benchmarks.ridge_compare import balanced_orders


@pytest.mark.parametrize("size", [3, 4])
def test_warm_order_balances_predecessor_and_timing_position(size):
    providers = list(range(size))
    repeats = 2 if size % 2 else 1
    rows = list(balanced_orders(providers, size * repeats, Random(87)))
    incoming, positions = Counter(), Counter()
    for row in rows:
        assert sorted(row) == providers
        # The harness primes the first provider immediately before its timing.
        incoming.update(zip([row[0], *row[:-1]], row, strict=True))
        positions.update(enumerate(row))
    expected = dict.fromkeys(product(providers, repeat=2), repeats)
    assert incoming == positions == expected
