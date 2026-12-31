"""Packed CART nodes shared by the native and NumPy implementations."""

from __future__ import annotations

import numpy as np
import sklearn
from scipy.sparse import csr_matrix
from scipy.sparse import hstack as sparse_hstack

from .._common.native import load_extension
from .._common.threads import check_process, dispatch_lost
from ..exceptions import DeviceError

_tree_cpu_native = load_extension("mlxlearn._kernels._tree_cpu_native", 2)
forest_cpu_native = load_extension("mlxlearn._kernels._forest_cpu_native", 2)

# Each is None where its extension was not built.
native_apply = getattr(_tree_cpu_native, "apply", None)
native_fit = getattr(_tree_cpu_native, "fit", None)
native_predict = getattr(_tree_cpu_native, "predict", None)
native_encode_labels = getattr(_tree_cpu_native, "encode_labels", None)
native_prepare_query = getattr(_tree_cpu_native, "prepare_query", None)
native_prepare_regression_query = getattr(_tree_cpu_native, "prepare_regression_query", native_prepare_query)
host_cpu_ticks = getattr(_tree_cpu_native, "host_cpu_ticks", None)
native_prune = getattr(forest_cpu_native, "prune_trees", None)
native_paths = getattr(forest_cpu_native, "decision_paths", None)
native_decreases = getattr(forest_cpu_native, "impurity_decreases", None)

# In scikit-learn 1.7 both splitters separate even adjacent float32 values.
LEGACY_ZERO_TOLERANCE = tuple(int(p) for p in sklearn.__version__.split(".")[:2]) < (1, 8)

NODE_DTYPE = np.dtype([
    ("left", "i4"), ("right", "i4"), ("feature", "i4"), ("samples", "i4"),
    ("threshold", "f8"), ("impurity", "f8"),
])


def native_floats(X):
    """Whether compiled code reads ``X`` as it is.

    On Apple silicon ``longdouble`` compares equal to float64 but has another type code.
    """
    return X.dtype.char in "fd" and X.dtype.isnative and X.flags.c_contiguous and X.flags.aligned


def metal_extension(name, required, kind="tree"):
    """Return the Metal extension ``name``, or None where an automatic choice stays on the CPU."""
    if dispatch_lost():  # Metal does not work in a fork of a process that used it
        if required:
            check_process(f"Metal {kind} execution")
        return None
    module = load_extension(f"mlxlearn._kernels.{name}", 2)
    if module is None and required:
        raise DeviceError(f"The Metal {kind} extension {name} is unavailable. Rebuild mlx-learn.")
    return module


class Tree:
    """Single-output tree with scikit-learn's node numbering and value layout."""

    n_outputs = 1
    _missing_left = None  # training saw no missing values
    # Plans of the tree's own queries, made by the first of each kind. They belong to the
    # tree, so another ``tree_`` brings its own and no query changes the estimator.
    _plan = _leaf_plans = _metal_plan = None

    def __init__(self, packed, counts, max_depth, n_features):
        self._packed = packed
        self.max_depth = max_depth
        self.n_features = n_features
        self.max_n_classes = counts.shape[1]
        self.n_classes = np.array([self.max_n_classes], dtype=np.intp)
        self.weighted_n_node_samples = np.sum(counts, axis=1, dtype=np.float64)
        self.value = (counts / self.weighted_n_node_samples[:, None])[:, None, :]

    def __getstate__(self):
        plans = ("_plan", "_leaf_plans", "_metal_plan")
        return {name: value for name, value in self.__dict__.items() if name not in plans}

    @property
    def nodes(self):
        return np.frombuffer(self._packed, dtype=NODE_DTYPE)

    @property
    def children_left(self):
        return self.nodes["left"]

    @property
    def children_right(self):
        return self.nodes["right"]

    @property
    def feature(self):
        return self.nodes["feature"]

    @property
    def n_node_samples(self):
        return self.nodes["samples"]

    @property
    def threshold(self):
        return self.nodes["threshold"]

    @property
    def impurity(self):
        return self.nodes["impurity"]

    @property
    def node_count(self):
        return len(self._packed) // NODE_DTYPE.itemsize

    @property
    def capacity(self):
        return self.node_count

    @property
    def n_leaves(self):
        return (self.node_count + 1) // 2

    @property
    def missing_go_to_left(self):
        """Direction of missing values at each split: training saw none, so they follow the larger child."""
        left, right, samples = self.children_left, self.children_right, self.n_node_samples
        direction = np.zeros(self.node_count, dtype=np.uint8)
        branch = left != -1
        direction[branch] = samples[left[branch]] > samples[right[branch]]
        return direction

    def apply(self, X):
        if native_apply is not None:
            return np.frombuffer(native_apply(X, self._packed), dtype=np.intp)
        nodes = self.nodes
        current = np.zeros(len(X), dtype=np.intp)
        rows = np.arange(len(X))
        while rows.size:
            rows = rows[nodes["left"][current[rows]] != -1]
            branch = nodes[current[rows]]
            current[rows] = np.where(
                X[rows, branch["feature"]] <= branch["threshold"],
                branch["left"], branch["right"],
            )
        return current

    def predict(self, X):
        return self.value[self.apply(X), 0, :]

    def compute_node_depths(self):
        depths = np.ones(self.node_count, dtype=np.intp)
        left, right = self.children_left, self.children_right
        for node in np.flatnonzero(left != -1):
            depths[left[node]] = depths[right[node]] = depths[node] + 1
        return depths

    def decision_path(self, X):
        return self.decision_path_from_leaves(self.apply(X))

    def decision_path_from_leaves(self, leaves):
        return decision_paths([self], leaves[:, None])[0]

    def _path_indicator(self, leaves):
        """NumPy version of ``decision_paths`` for one tree."""
        parents = self._parents()
        lengths = self.compute_node_depths()[leaves]
        indptr = np.append(0, np.cumsum(lengths))
        indices = np.empty(indptr[-1], dtype=np.intp)
        offsets = indptr[1:] - 1
        current = leaves
        while current.size:
            indices[offsets] = current
            has_parent = current != 0
            offsets = offsets[has_parent] - 1
            current = parents[current[has_parent]]
        return csr_matrix(
            (np.ones(indices.size, dtype=np.intp), indices, indptr),
            shape=(len(leaves), self.node_count),
        )

    def _parents(self):
        left, right = self.children_left, self.children_right
        parents = np.full(self.node_count, -1, dtype=np.intp)
        branches = np.flatnonzero(left != -1)
        parents[left[branches]] = parents[right[branches]] = branches
        return parents

    def compute_feature_importances(self, normalize=True):
        return tree_importances([self], self.n_features, normalize=normalize)[0]

    def _impurity_decreases(self):
        branches = np.flatnonzero(self.children_left != -1)
        risk = self.weighted_n_node_samples * self.impurity
        decrease = risk[branches] - risk[self.children_left[branches]] - risk[self.children_right[branches]]
        result = np.bincount(self.feature[branches], decrease, minlength=self.n_features)
        return result.astype(np.float64, copy=False) / self.weighted_n_node_samples[0]

    def _compact_nodes(self, keep):
        """Hook for subclasses that store extra per-node arrays to drop pruned nodes."""

    def _node_weights(self):
        """Weights for ``impurity_decreases`` and the code of their layout."""
        return np.ascontiguousarray(self.weighted_n_node_samples, dtype=np.float64).tobytes(), 2

    def pruning_path(self):
        """Return the effective alphas and total leaf impurities of all cuts."""
        alphas, impurities = _weakest_links([self], None, 1)[0]
        return np.frombuffer(alphas).copy(), np.frombuffer(impurities).copy()

    def _keep_nodes(self, packed, keep, max_depth):
        keep = np.frombuffer(keep, dtype=bool)
        value, weighted = self.value[keep], self.weighted_n_node_samples[keep]
        self._compact_nodes(keep)
        self._packed, self.max_depth = packed, max_depth
        self._plan = self._leaf_plans = self._metal_plan = None
        self.value, self.weighted_n_node_samples = value, weighted

    def _weakest_links(self, max_alpha):
        """NumPy version of the native ``prune_trees`` for one tree.

        The float64 arithmetic follows scikit-learn's ``_cost_complexity_prune``
        operation for operation, so near-tied weakest links resolve the same way.
        """
        nodes = self.nodes
        left, right = nodes["left"], nodes["right"]
        active = left != -1
        weighted = self.weighted_n_node_samples
        risk = weighted * self.impurity / weighted[0]
        leaves = np.ones(self.node_count, dtype=np.intp)
        end = np.arange(1, self.node_count + 1)
        for i in np.flatnonzero(active)[::-1]:
            leaves[i] = leaves[left[i]] + leaves[right[i]]
            end[i] = end[right[i]]
        parents = self._parents()

        # A branch's risk is the sum of its leaves' risks, added to every
        # ancestor in leaf index order, as scikit-learn does.
        risk_list, parent_list = risk.tolist(), parents.tolist()
        branch_risk = [0.0] * self.node_count
        for leaf in np.flatnonzero(~active).tolist():
            leaf_risk = risk_list[leaf]
            branch_risk[leaf] = leaf_risk
            node = parent_list[leaf]
            while node >= 0:
                branch_risk[node] += leaf_risk
                node = parent_list[node]
        subtree_risk = np.array(branch_risk, dtype=np.float64)

        alphas, impurities = [0.0], [subtree_risk[0]]
        keep = np.ones(self.node_count, dtype=bool)
        while active[0]:
            branches = np.flatnonzero(active)
            candidates = (risk[branches] - subtree_risk[branches]) / (leaves[branches] - 1)
            pos = np.argmin(candidates)  # first minimal node, as scikit-learn's strict <
            i, alpha = branches[pos], candidates[pos]
            if max_alpha is not None and alpha > max_alpha:
                break
            active[i:end[i]] = False
            keep[i + 1:end[i]] = False
            extra_risk = risk[i] - subtree_risk[i]
            removed = leaves[i] - 1
            leaves[i] = 1
            subtree_risk[i] = risk[i]
            i = parents[i]
            while i >= 0:
                leaves[i] -= removed
                subtree_risk[i] += extra_risk
                i = parents[i]
            alphas.append(alpha)
            impurities.append(subtree_risk[0])

        if max_alpha is None:
            return np.array(alphas).tobytes(), np.array(impurities).tobytes()
        if np.all(keep):
            return None
        compact = nodes[keep]
        surviving = active[keep]
        new_ids = np.cumsum(keep) - 1
        for field in ("left", "right"):
            compact[field][surviving] = new_ids[compact[field][surviving]]
            compact[field][~surviving] = -1
        compact["feature"][~surviving] = -2
        compact["threshold"][~surviving] = -2
        return compact.tobytes(), keep.tobytes(), int(self.compute_node_depths()[keep].max() - 1)


def _weakest_links(trees, max_alpha, n_threads):
    if native_prune is None:
        return [tree._weakest_links(max_alpha) for tree in trees]
    weights = [np.ascontiguousarray(tree.weighted_n_node_samples) for tree in trees]
    return native_prune([tree._packed for tree in trees], weights, max_alpha, n_threads)


def prune_trees(trees, max_alpha, n_threads=1):
    """Cut every tree back to its minimal cost-complexity subtree for ``max_alpha``."""
    for tree, kept in zip(trees, _weakest_links(trees, max_alpha, n_threads), strict=True):
        if kept is not None:
            tree._keep_nodes(*kept)


def decision_paths(trees, leaves, n_threads=1):
    """Return a CSR indicator of the nodes each row visits and each tree's first column."""
    offsets = np.append(0, np.cumsum([tree.node_count for tree in trees])).astype(np.intp)
    if native_paths is None:
        paths = [tree._path_indicator(leaves[:, t]) for t, tree in enumerate(trees)]
        return (paths[0] if len(paths) == 1 else sparse_hstack(paths).tocsr()), offsets
    indptr, indices = native_paths(
        [tree._packed for tree in trees], np.ascontiguousarray(leaves), n_threads
    )
    index = np.int32 if len(indptr) == 4 * (len(leaves) + 1) else np.int64
    indices = np.frombuffer(indices, dtype=index)
    path = csr_matrix(
        (np.ones(indices.size, dtype=np.intp), indices, np.frombuffer(indptr, dtype=index)),
        shape=(len(leaves), int(offsets[-1])),
    )
    return path, offsets


def tree_importances(trees, n_features, n_threads=1, normalize=True):
    """Return the impurity-based feature importances of each tree, one row per tree."""
    if not all(isinstance(tree, Tree) for tree in trees):  # members replaced by the user
        return np.array([tree.compute_feature_importances(normalize) for tree in trees])
    if native_decreases is None:
        result = np.array([tree._impurity_decreases() for tree in trees])
    else:
        weights, layouts = zip(*(tree._node_weights() for tree in trees), strict=True)
        classes = int(trees[0].n_classes.max())
        sums, roots = native_decreases(
            [tree._packed for tree in trees], list(weights), list(layouts),
            trees[0].n_outputs * classes, classes, n_features, n_threads,
        )
        result = np.frombuffer(sums).reshape(len(trees), n_features)
        result /= np.frombuffer(roots)[:, None]
    if normalize:
        for row in result:
            total = row.sum()
            if total > 0:
                row /= total
    return result
