"""Dense NumPy CART for weighted fits and installations without the native kernel."""

from __future__ import annotations

import numpy as np

_FEATURE_TOLERANCE = np.float32(1e-7)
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
# Adapted 2026-12-01 from sklearn/tree/_splitter.pyx and utils/_random.pxd to
# apply seeded feature ordering to NumPy's weighted split candidates.
def _split(X, rows, codes, weights, min_leaf, min_weight_leaf, features, constants, seed, max_features):
    known, end = len(constants), len(features)
    fixed, drawn = known, 0
    n_visited, n_sampled = 0, 0
    best = None
    while end > fixed and (n_visited < max_features or n_sampled == 0):
        n_visited += 1
        seed = seed or 1
        seed ^= (seed << 13) & 0xFFFFFFFF
        seed ^= seed >> 17
        seed ^= (seed << 5) & 0xFFFFFFFF
        index = drawn + (seed & 0x7FFFFFFF) % (end - fixed + known - drawn)
        if index < known:
            features[index], features[drawn] = features[drawn], features[index]
            drawn += 1
            continue
        index += fixed - known
        feature = features[index]
        values = X[rows, feature]
        if values.max() <= values.min() + _FEATURE_TOLERANCE:
            features[index], features[fixed] = features[fixed], feature
            fixed += 1
            continue
        n_sampled += 1
        end -= 1
        features[index], features[end] = features[end], feature
        candidate = _best_threshold(values, codes, weights, min_leaf, min_weight_leaf)
        if candidate is not None and (best is None or candidate[0] > best[0]):
            best = (*candidate, feature)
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
):
    """Return preorder nodes, class masses per node, and maximum depth."""
    if weights is None:
        weights = np.ones(len(codes), dtype=np.float64)
    if max_features is None:
        max_features = X.shape[1]
    root = np.flatnonzero(weights)
    if not len(root):
        return [(-1, -1, -2, 0, -2.0, 0.0)], [np.zeros(n_classes, dtype=np.float64)], 0
    total_weight = weights[root].sum()
    features = list(range(X.shape[1]))
    nodes, counts = [], []
    tree_depth = 0
    stack = [(root, 0, (), -1, 0)]
    while stack:
        rows, depth, constants, parent, side = stack.pop()
        node_id = len(nodes)
        if parent >= 0:
            nodes[parent][side] = node_id
        tree_depth = max(tree_depth, depth)
        y, w = codes[rows], weights[rows]
        mass = np.bincount(y, weights=w, minlength=n_classes)
        counts.append(mass)
        weight = mass.sum()
        if weight < 1e-145 or weight > 1e145:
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
            X, rows, y, w, min_leaf, min_weight_leaf, features, constants, seed, max_features
        )
        if split is None:
            continue
        _, threshold, left, right, left_gini, right_gini, feature = split
        gain = (weight / total_weight) * (
            impurity - (right / weight) * right_gini - (left / weight) * left_gini
        )
        if gain + _EPS < min_impurity_decrease:
            continue
        nodes[-1][2] = feature
        nodes[-1][4] = threshold
        mask = X[rows, feature].astype(np.float64) <= threshold
        stack.append((rows[~mask], depth + 1, constants, node_id, 1))
        stack.append((rows[mask], depth + 1, constants, node_id, 0))
    return list(map(tuple, nodes)), counts, tree_depth
