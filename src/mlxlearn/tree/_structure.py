"""Packed CART nodes shared by the native and NumPy implementations."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

try:
    from .._kernels._tree_cpu_native import apply as native_apply
    from .._kernels._tree_cpu_native import fit as native_fit
except ModuleNotFoundError as exc:
    if exc.name != "mlxlearn._kernels._tree_cpu_native":
        raise
    native_apply = native_fit = None

if native_apply is None:
    native_predict = None
    native_encode_labels = None
    native_prepare_query = None
    host_cpu_ticks = None
else:
    from .._kernels import _tree_cpu_native

    # Editable source installs can still have the previous extension loaded.
    native_predict = getattr(_tree_cpu_native, "predict", None)
    native_encode_labels = getattr(_tree_cpu_native, "encode_labels", None)
    native_prepare_query = getattr(_tree_cpu_native, "prepare_query", None)
    host_cpu_ticks = getattr(_tree_cpu_native, "host_cpu_ticks", None)

NODE_DTYPE = np.dtype([
    ("left", "i4"), ("right", "i4"), ("feature", "i4"), ("samples", "i4"),
    ("threshold", "f8"), ("impurity", "f8"),
])


class Tree:
    """Single-output tree with scikit-learn's node numbering and value layout."""

    n_outputs = 1

    def __init__(self, packed, counts, max_depth, n_features):
        self._packed = packed
        self.max_depth = max_depth
        self.n_features = n_features
        self.n_classes = np.array([counts.shape[1]], dtype=np.intp)
        self.weighted_n_node_samples = np.sum(counts, axis=1, dtype=np.float64)
        self.value = (counts / self.weighted_n_node_samples[:, None])[:, None, :]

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
    def n_leaves(self):
        return (self.node_count + 1) // 2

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
        branches = np.flatnonzero(self.children_left != -1)
        risk = self.weighted_n_node_samples * self.impurity
        decrease = risk[branches] - risk[self.children_left[branches]] - risk[self.children_right[branches]]
        result = np.bincount(self.feature[branches], decrease, minlength=self.n_features)
        result = result.astype(np.float64, copy=False) / self.weighted_n_node_samples[0]
        if normalize and result.sum() > 0:
            result /= result.sum()
        return result

    def _compact_nodes(self, keep):
        """Hook for subclasses that store extra per-node arrays to drop pruned nodes."""

    def prune(self, max_alpha):
        """Find weakest links, updating their ancestors after each cut.

        A limit of None records the full pruning path. Otherwise compact the
        surviving preorder nodes and return the subtree for that alpha.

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
            return np.asarray(alphas), np.asarray(impurities)
        if np.all(keep):
            return self
        self._compact_nodes(keep)
        compact = nodes[keep]
        surviving = active[keep]
        new_ids = np.cumsum(keep) - 1
        for field in ("left", "right"):
            compact[field][surviving] = new_ids[compact[field][surviving]]
            compact[field][~surviving] = -1
        compact["feature"][~surviving] = -2
        compact["threshold"][~surviving] = -2
        self.max_depth = int(self.compute_node_depths()[keep].max() - 1)
        self._packed = compact.tobytes()
        self.value = self.value[keep]
        self.weighted_n_node_samples = self.weighted_n_node_samples[keep]
        return self
