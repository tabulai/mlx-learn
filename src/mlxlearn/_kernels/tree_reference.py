"""Dense NumPy CART for weighted fits and installations without the native kernel."""

from __future__ import annotations

import numpy as np
import sklearn

try:
    from math import fma
except ImportError:  # Python < 3.13
    def fma(x, y, z):
        return x * y + z


_FEATURE_TOLERANCE = np.float32(1e-7)
# In sklearn 1.7 even adjacent floats can draw a random threshold.
_RANDOM_TOLERANCE = (
    np.float32(0) if tuple(map(int, sklearn.__version__.split(".")[:2])) < (1, 8) else _FEATURE_TOLERANCE
)
_EPS = np.finfo(np.float64).eps


def _best_threshold(values, codes, weights, min_leaf, min_weight_leaf):
    order = np.argsort(values, kind="stable")
    values = values[order]
    cuts = np.flatnonzero(values[1:] > values[:-1] + _FEATURE_TOLERANCE) + 1
    cuts = cuts[(cuts >= min_leaf) & (values.size - cuts >= min_leaf)]
    if not cuts.size:
        return None

    weights = weights[order]
    # Sum each child from its own end so that small weights in one child
    # survive even when the other child has a much larger total weight.
    left = np.cumsum(weights)[cuts - 1]
    right = np.cumsum(weights[::-1])[values.size - cuts - 1]
    keep = (left >= min_weight_leaf) & (right >= min_weight_leaf)
    cuts, left, right = cuts[keep], left[keep], right[keep]
    if not cuts.size:
        return None

    # Scan one class at a time to keep peak space linear in the node size.
    codes = codes[order]
    left_sq = np.zeros(cuts.size)
    right_sq = np.zeros(cuts.size)
    # Normalize first if squaring a child's total weight would under/overflow.
    extreme = min(left.min(), right.min()) < 1e-145 or max(left.max(), right.max()) > 1e145
    for label in np.unique(codes):
        mass = np.where(codes == label, weights, 0.0)
        left_class = np.cumsum(mass)[cuts - 1]
        right_class = np.cumsum(mass[::-1])[values.size - cuts - 1]
        if extreme:
            left_class /= left
            right_class /= right
        left_sq += left_class * left_class
        right_sq += right_class * right_class
    if not extreme:
        left_sq /= left * left
        right_sq /= right * right
    left_gini, right_gini = 1.0 - left_sq, 1.0 - right_sq
    scores = -right * right_gini - left * left_gini
    best = np.argmax(scores)
    cut = cuts[best]
    threshold = (float(values[cut - 1]) + float(values[cut])) * 0.5
    return scores[best], threshold, left[best], right[best], left_gini[best], right_gini[best]


# Authors: The scikit-learn developers
# SPDX-License-Identifier: BSD-3-Clause
# Adapted from sklearn/tree/_splitter.pyx, _partitioner.pyx, _criterion.pyx
# and utils/_random.pxd for seeded feature and threshold draws in NumPy.
def _next_seed(seed):
    seed = seed or 1
    seed ^= (seed << 13) & 0xFFFFFFFF
    seed ^= seed >> 17
    seed ^= (seed << 5) & 0xFFFFFFFF
    return seed


def _gini(mass, weight):
    if weight < 1e-145 or weight > 1e145:
        mass = mass / weight
        weight = 1.0
    squares = 0.0
    for value in mass:
        squares = fma(value, value, squares)
    return 1.0 - squares / (weight * weight)


def _random_candidate(
    rows, values, threshold, codes, weights, mass, weight, min_leaf=1, min_weight_leaf=0.0
):
    # Even a rejected draw permutes the samples used by the next feature.
    # Compare in float64 to preserve thresholds between adjacent float32 values.
    goes_left = values.astype(np.float64) <= threshold
    cut, end = 0, len(rows)
    while cut < end:
        if goes_left[cut]:
            cut += 1
        else:
            end -= 1
            rows[cut], rows[end] = rows[end], rows[cut]
            goes_left[cut] = goes_left[end]
    if min(cut, len(rows) - cut) < min_leaf:
        return None

    # Match ClassificationCriterion.update's shorter walk, including the
    # subtraction order when fractional weights are removed from the parent.
    if cut <= len(rows) - cut:
        indices = rows[:cut]
        left_mass = np.bincount(codes[indices], weights=weights[indices], minlength=len(mass))
        left = np.cumsum(weights[indices], dtype=np.float64)[-1]
    else:
        indices = rows[cut:][::-1]
        left_mass = mass.copy()
        np.subtract.at(left_mass, codes[indices], weights[indices])
        left = np.subtract.accumulate(np.r_[weight, weights[indices]])[-1]
    right = weight - left
    if min(left, right) < min_weight_leaf or min(left, right) <= 0:
        return None
    left_gini = _gini(left_mass, left)
    right_gini = _gini(mass - left_mass, right)
    score = fma(-right, right_gini, -(left * left_gini))
    return score, threshold, left, right, left_gini, right_gini


def _split(
    X, rows, codes, weights, min_leaf, min_weight_leaf, features, constants, seed,
    max_features, random_splitter, mass, weight,
):
    if not random_splitter:
        codes, weights = codes[rows], weights[rows]
    tolerance = _RANDOM_TOLERANCE if random_splitter else _FEATURE_TOLERANCE
    known, end = len(constants), len(features)
    fixed, drawn = known, 0
    n_visited, n_sampled = 0, 0
    best = None
    while end > fixed and (n_visited < max_features or n_sampled == 0):
        n_visited += 1
        seed = _next_seed(seed)
        index = drawn + (seed & 0x7FFFFFFF) % (end - fixed + known - drawn)
        if index < known:
            features[index], features[drawn] = features[drawn], features[index]
            drawn += 1
            continue
        index += fixed - known
        feature = features[index]
        values = X[rows, feature]
        lo, hi = values.min(), values.max()
        if hi <= lo + tolerance:
            features[index], features[fixed] = features[fixed], feature
            fixed += 1
            continue
        n_sampled += 1
        end -= 1
        features[index], features[end] = features[end], feature
        if random_splitter:
            seed = _next_seed(seed)
            # sklearn's rand_uniform multiplies before dividing by RAND_R_MAX.
            threshold = (float(hi) - float(lo)) * (seed & 0x7FFFFFFF) / 0x7FFFFFFF + float(lo)
            if threshold == float(hi):
                threshold = float(lo)
            candidate = _random_candidate(
                rows, values, threshold, codes, weights, mass, weight, min_leaf, min_weight_leaf
            )
        else:
            candidate = _best_threshold(values, codes, weights, min_leaf, min_weight_leaf)
        if candidate is not None and (best is None or candidate[0] > best[0]):
            best = (*candidate, feature)
    if random_splitter and best is not None and feature != best[-1]:
        # Restore the winning partition and recompute the child impurities in
        # its final row order, which need not match the order during scoring.
        feature = best[-1]
        candidate = _random_candidate(
            rows, X[rows, feature], best[1], codes, weights, mass, weight
        )
        best = (*candidate, feature) if candidate is not None else None
    features[:known] = constants
    return best, tuple(features[:fixed]), seed


def fit_reference(
    X,
    codes,
    n_classes,
    max_depth,
    min_split,
    min_leaf,
    seed,
    min_impurity_decrease,
    weights,
    min_weight_leaf,
    max_features=None,
    *,
    random_splitter=False,
):
    """Return preorder nodes, class masses per node, and maximum depth.

    For random splits with inexact weights, append each node's independently
    summed weight to its class masses, as in the native forest builder.
    """
    if weights is None:
        weights = np.ones(len(codes), dtype=np.float64)
    if max_features is None:
        max_features = X.shape[1]
    root = np.flatnonzero(weights)
    if not len(root):
        return [(-1, -1, -2, 0, -2.0, 0.0)], [np.zeros(n_classes, dtype=np.float64)], 0
    total_weight = (
        np.cumsum(weights[root], dtype=np.float64)[-1] if random_splitter else weights[root].sum()
    )
    store_weight = random_splitter and (
        total_weight >= 9e15 or not np.array_equal(weights, np.floor(weights))
    )
    features = list(range(X.shape[1]))
    nodes, counts = [], []
    tree_depth = 0
    stack = [(root, 0, (), -1, 0, None)]
    while stack:
        rows, depth, constants, parent, side, impurity = stack.pop()
        node_id = len(nodes)
        if parent >= 0:
            nodes[parent][side] = node_id
        tree_depth = max(tree_depth, depth)
        y, w = codes[rows], weights[rows]
        mass = np.bincount(y, weights=w, minlength=n_classes)
        weight = np.cumsum(w, dtype=np.float64)[-1] if store_weight else mass.sum()
        counts.append(np.append(mass, weight) if store_weight else mass)
        if random_splitter:
            if impurity is None:
                impurity = _gini(mass, weight)
        elif weight < 1e-145 or weight > 1e145:
            fractions = mass / weight
            impurity = 1.0 - np.dot(fractions, fractions)
        else:
            impurity = 1.0 - np.dot(mass, mass) / (weight * weight)
        nodes.append([-1, -1, -2, len(rows), -2.0, impurity])
        if (
            depth >= max_depth
            or len(rows) < max(min_split, 2 * min_leaf)
            or impurity <= _EPS
            or weight < 2 * min_weight_leaf
        ):
            continue
        split, constants, seed = _split(
            X, rows, codes, weights, min_leaf, min_weight_leaf, features, constants, seed,
            max_features, random_splitter, mass, weight,
        )
        if split is None:
            continue
        _, threshold, left, right, left_gini, right_gini, feature = split
        if random_splitter:
            gain = fma(-right / weight, right_gini, impurity)
            gain = (weight / total_weight) * fma(-left / weight, left_gini, gain)
        else:
            gain = (weight / total_weight) * (
                impurity - (right / weight) * right_gini - (left / weight) * left_gini
            )
        if gain + _EPS < min_impurity_decrease:
            continue
        nodes[-1][2] = feature
        nodes[-1][4] = threshold
        mask = X[rows, feature].astype(np.float64) <= threshold
        stack.append((rows[~mask], depth + 1, constants, node_id, 1, right_gini))
        stack.append((rows[mask], depth + 1, constants, node_id, 0, left_gini))
    return list(map(tuple, nodes)), counts, tree_depth
