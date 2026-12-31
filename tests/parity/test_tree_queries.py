"""Every way in which rows go down trees: few and many rows, even, uneven and lopsided trees, first and later queries."""

import copy
import warnings
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest
import scipy.sparse
import sklearn
import sklearn.ensemble
import sklearn.tree

import mlxlearn.ensemble
import mlxlearn.tree
from mlxlearn.ensemble import _forest
from mlxlearn.tree import _structure
from mlxlearn.tree._structure import NODE_DTYPE

pytestmark = pytest.mark.skipif(
    _forest._cpu_native is None or _structure.native_predict is None, reason="requires the native tree modules"
)

SKLEARN = tuple(int(part) for part in sklearn.__version__.split(".")[:2])
SHAPES = {
    "even": {"max_depth": 3},
    "uneven": {},
    "lopsided": {"max_features": 0.5},
}


def _data(shape, outputs, n=600, queries=300, seed=5):
    rng = np.random.default_rng(seed)
    d = 60 if shape == "lopsided" else 7
    X = rng.normal(size=(n + queries, d))
    if shape == "lopsided":  # rare values, which split off a few rows at a time
        X = np.where(rng.random(X.shape) < 0.96, 0.0, rng.integers(1, 4, X.shape))
    y = X @ rng.normal(size=(d, outputs)) + 0.5 * rng.normal(size=(len(X), outputs))
    return X[:n].astype(np.float32), y[:n], X[n:]


def _labels(y, classes):
    edges = np.quantile(y, np.linspace(0, 1, classes + 1)[1:-1])
    return np.searchsorted(edges, y)


def _on_thresholds(tree, X):
    """For each split, a row that comes by with its value moved onto the threshold, or just above or below it."""
    paths = tree.decision_path(X).tocsc()
    rows = []
    for node in np.flatnonzero((tree.tree_.feature >= 0) & np.isfinite(tree.tree_.threshold)):
        visitors = paths.indices[paths.indptr[node] : paths.indptr[node + 1]]
        if len(visitors):
            rows.append(X[visitors[0]].copy())
            value = X.dtype.type(tree.tree_.threshold[node])
            side = (value, np.inf, -np.inf)[node % 3]
            rows[-1][tree.tree_.feature[node]] = np.nextafter(value, X.dtype.type(side))
    return np.array(rows, dtype=X.dtype).reshape(-1, X.shape[1])


def _assert_same_answers(model, reference, X):
    """Compare all rows, and the first ones as queries of their own."""
    X = np.vstack([X, *(_on_thresholds(tree, X) for tree in reference.estimators_[:3])])
    for name in ("predict", "apply", "predict_proba"):
        if not hasattr(reference, name):
            continue
        expected = getattr(reference, name)(X)
        np.testing.assert_array_equal(getattr(model, name)(X), expected, err_msg=name)
        for rows in (1, 2, 15, 16, 17, 33):
            np.testing.assert_array_equal(getattr(model, name)(X[:rows]), expected[:rows], err_msg=f"{name} {rows}")


@pytest.fixture(params=["siblings", "preorder"])
def layout(request, monkeypatch):
    """Ask for one of the two layouts of a plan instead of the faster one."""
    monkeypatch.setattr(_forest, "_LAYOUT_AUTO", ["siblings", "preorder"].index(request.param))
    return request.param


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("classes", [1, 2, 3, 16, 17])
def test_classification_forests(classes, shape, dtype, layout):
    X, y, queries = _data(shape, 1)
    y = _labels(y[:, 0], classes)
    params = {"n_estimators": 35, "random_state": 2, **SHAPES[shape]}
    model = mlxlearn.ensemble.RandomForestClassifier(**params).fit(X, y)
    reference = sklearn.ensemble.RandomForestClassifier(**params).fit(X, y)
    _assert_same_answers(model, reference, queries.astype(dtype))
    info = _forest._cpu_native.forest_plan_info(model._ensure_cpu_plan())
    assert info["preorder"] == (layout == "preorder")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("outputs", [1, 3])
def test_regression_forests(outputs, shape, dtype, layout):
    X, y, queries = _data(shape, outputs)
    y = y[:, 0] if outputs == 1 else y
    params = {"n_estimators": 20, "random_state": 2, **SHAPES[shape]}
    model = mlxlearn.ensemble.ExtraTreesRegressor(**params).fit(X, y)
    reference = sklearn.ensemble.ExtraTreesRegressor(**params).fit(X, y)
    _assert_same_answers(model, reference, queries.astype(dtype))


@pytest.mark.parametrize("trained", [True, False], ids=["learned", "larger-child"])
@pytest.mark.parametrize("name", ["RandomForestClassifier", "RandomForestRegressor"])
def test_missing_values_in_forests(name, trained, layout):
    if trained and SKLEARN < (1, 8):
        pytest.skip("scikit-learn 1.7 treats missing values in training differently")
    X, y, queries = _data("uneven", 1)
    y = _labels(y[:, 0], 3) if "Classifier" in name else y[:, 0]
    rng = np.random.default_rng(1)
    if trained:
        X[rng.random(X.shape) < 0.1] = np.nan
    queries[rng.random(queries.shape) < 0.3] = np.nan
    model = getattr(mlxlearn.ensemble, name)(n_estimators=20, random_state=0).fit(X, y)
    reference = getattr(sklearn.ensemble, name)(n_estimators=20, random_state=0).fit(X, y)
    _assert_same_answers(model, reference, queries)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("name", ["DecisionTreeClassifier", "DecisionTreeRegressor"])
def test_first_and_later_queries_of_a_tree(name, shape, dtype):
    X, y, queries = _data(shape, 1)
    queries = queries.astype(dtype)
    params = {"random_state": 1, **SHAPES[shape]}
    if "Classifier" in name:
        y = _labels(y[:, 0], 5)
        params.pop("max_features", None)  # the classifier supports only all features
    else:
        y = y[:, 0]
    reference = getattr(sklearn.tree, name)(**params).fit(X, y)
    queries = np.vstack([_on_thresholds(reference, queries), queries])
    expected = reference.predict(queries), reference.apply(queries)
    # The first few rows go down the tree as it was built. More rows make it worthwhile to arrange its nodes first.
    for step in (1, 5, 8, 11, 300):
        model = getattr(mlxlearn.tree, name)(**params).fit(X, y)
        for first in range(0, len(queries), step):
            rows = slice(first, first + step)
            np.testing.assert_array_equal(model.predict(queries[rows]), expected[0][rows])
            np.testing.assert_array_equal(model.apply(queries[rows]), expected[1][rows])


@pytest.mark.parametrize("labels", [bool, np.int8, np.uint16, np.float32, np.int64, "U1", "U3", "U4", object])
def test_labels_of_every_width(labels):
    X, y, queries = _data("uneven", 1)
    y = _labels(y[:, 0], 2)
    y = y.astype("U1").astype(object) if labels is object else y.astype(labels)
    for name in ("DecisionTreeClassifier", "RandomForestClassifier"):
        module = "tree" if "Decision" in name else "ensemble"
        model = getattr(getattr(mlxlearn, module), name)(random_state=0).fit(X, y)
        reference = getattr(getattr(sklearn, module), name)(random_state=0).fit(X, y)
        for rows in (1, 7, 16, 300):
            expected = reference.predict(queries[:rows])
            predicted = model.predict(queries[:rows])
            assert predicted.dtype == expected.dtype
            np.testing.assert_array_equal(predicted, expected)


@pytest.mark.parametrize("name", ["RandomForestClassifier", "RandomForestRegressor", "ExtraTreesRegressor"])
def test_members_of_a_forest_are_queried_alone(name):
    X, y, queries = _data("uneven", 1)
    y = _labels(y[:, 0], 3) if "Classifier" in name else y[:, 0]
    model = getattr(mlxlearn.ensemble, name)(n_estimators=4, random_state=3).fit(X, y)
    reference = getattr(sklearn.ensemble, name)(n_estimators=4, random_state=3).fit(X, y)
    for rows in (1, 9, 300, 300):  # the last query finds the nodes arranged by the one before
        for member, expected in zip(model.estimators_, reference.estimators_, strict=True):
            np.testing.assert_array_equal(member.predict(queries[:rows]), expected.predict(queries[:rows]))
            np.testing.assert_array_equal(member.apply(queries[:rows]), expected.apply(queries[:rows]))
    np.testing.assert_array_equal(model.predict(queries), reference.predict(queries))


@pytest.mark.parametrize("name", ["RandomForestClassifier", "RandomForestRegressor"])
def test_forests_of_single_leaves(name, layout):
    X, y, queries = _data("uneven", 1, n=40)
    y = _labels(y[:, 0], 3) if "Classifier" in name else y[:, 0]
    params = {"n_estimators": 20, "min_samples_leaf": 25, "random_state": 0, "bootstrap": True, "oob_score": True}
    model = getattr(mlxlearn.ensemble, name)(**params).fit(X, y)
    reference = getattr(sklearn.ensemble, name)(**params).fit(X, y)
    assert {tree.tree_.node_count for tree in model.estimators_} == {1}
    _assert_same_answers(model, reference, queries)
    np.testing.assert_array_equal(model.oob_score_, reference.oob_score_)


@pytest.mark.parametrize("name", ["RandomForestClassifier", "ExtraTreesRegressor"])
@pytest.mark.parametrize("shape", ["even", "lopsided"])
def test_sparse_queries(name, shape, layout):
    X, y, queries = _data(shape, 1)
    y = _labels(y[:, 0], 3) if "Classifier" in name else y[:, 0]
    queries[7] = 0
    params = {"n_estimators": 20, "random_state": 2, **SHAPES[shape]}
    model = getattr(mlxlearn.ensemble, name)(**params).fit(X, y)
    reference = getattr(sklearn.ensemble, name)(**params).fit(X, y)
    for convert in (scipy.sparse.csr_matrix, scipy.sparse.csc_matrix):
        for rows in (1, 5, 16, 40, 300):
            query = convert(queries[:rows])
            for operation in ("predict", "apply"):
                np.testing.assert_array_equal(getattr(model, operation)(query), getattr(reference, operation)(query))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_unchecked_missing_values_take_one_route(dtype):
    X, y, queries = _data("uneven", 1)
    y = _labels(y[:, 0], 3)
    queries = queries.astype(dtype)
    queries[::3, 0] = np.nan
    queries[1::4] = np.nan
    model = mlxlearn.tree.DecisionTreeClassifier(random_state=0).fit(X, y)
    leaves = np.concatenate([model.apply(queries[i : i + 9], check_input=False) for i in range(0, 45, 9)])
    np.testing.assert_array_equal(leaves, model.apply(queries, check_input=False)[:45])
    # Without a route from training they follow the child with more samples.
    tree = model.tree_
    node = 0
    while tree.children_left[node] != -1:
        left, right = tree.children_left[node], tree.children_right[node]
        node = left if tree.n_node_samples[left] > tree.n_node_samples[right] else right
    assert set(leaves[1::4]) == {node}


@pytest.mark.parametrize("name", ["RandomForestClassifier", "ExtraTreesRegressor", "DecisionTreeClassifier"])
def test_threads_share_a_first_query(name):
    X, y, queries = _data("uneven", 1, queries=4000)
    y = y[:, 0] if "Regressor" in name else _labels(y[:, 0], 4)
    module = mlxlearn.tree if "Decision" in name else mlxlearn.ensemble
    model = getattr(module, name)(random_state=0).fit(X, y)
    expected = getattr(module, name)(random_state=0).fit(X, y).apply(queries)
    threads = 6
    for _ in range(5):
        model.fit(X, y)
        start = Barrier(threads)

        def query(_, start=start):
            start.wait()
            return model.apply(queries)

        with ThreadPoolExecutor(threads) as pool:
            for leaves in pool.map(query, range(threads)):
                np.testing.assert_array_equal(leaves, expected)


def _broken_trees():
    nodes = np.zeros(5, dtype=NODE_DTYPE)
    nodes["left"], nodes["right"] = [1, 3, -1, -1, -1], [2, 4, -1, -1, -1]
    nodes["feature"], nodes["threshold"], nodes["samples"] = [0, 1, -2, -2, -2], [0.0, 0.0, -2, -2, -2], [9, 6, 3, 4, 2]
    yield "valid", nodes
    for field, values in {
        "left": [(0, 0), (0, 5), (0, -2), (1, 0), (1, 1), (1, 4), (0, 3)],
        "right": [(0, 0), (0, 5), (0, -1), (1, 1), (0, 1), (2, 1)],
        "feature": [(0, -1), (1, 2)],
        "threshold": [(0, np.nan), (1, -np.inf), (0, 1e39)],
    }.items():
        for node, value in values:
            broken = nodes.copy()
            broken[field][node] = value
            yield f"{field} of {node} is {value}", broken
    shared = nodes[:4].copy()
    shared["left"][1], shared["right"][1] = 2, 3
    yield "two parents", shared


@pytest.mark.parametrize("name, nodes", list(_broken_trees()), ids=lambda value: value if isinstance(value, str) else "")
def test_native_queries_reject_broken_trees(name, nodes):
    X = np.random.default_rng(0).normal(size=(40, 2)).astype(np.float32)
    leaves = np.where(X[:, 0] <= 0, np.where(X[:, 1] <= 0, 3, 4), 2)
    packed = nodes.tobytes()

    def query(rows):
        plan = _structure.native_prepare_query(packed, 2)
        return np.frombuffer(_structure.native_predict(rows, packed, None, True, False, plan), dtype=np.intp)

    for row in range(len(X)):  # a single row meets only the nodes on its path, and must not go in circles
        try:
            leaf = query(X[row : row + 1])
        except ValueError as error:
            assert name != "valid" and "invalid tree node" in str(error)
        else:
            assert 0 <= leaf < len(nodes)
    if name == "valid":
        np.testing.assert_array_equal(query(X), leaves)
        return
    with pytest.raises(ValueError, match="tree|leaf"):
        query(X)
    values = np.full((len(nodes), 2), 0.5)
    for plan_layout in (0, 1):
        with pytest.raises(ValueError, match="tree|leaf"):
            _forest._cpu_native.prepare_query([packed], [values], 2, 2, False, None, 1, None, plan_layout)


def test_a_plan_serves_only_its_own_tree():
    X, y, queries = _data("uneven", 1)
    trees = [mlxlearn.tree.DecisionTreeRegressor(random_state=0, max_depth=depth).fit(X, y[:, 0]).tree_ for depth in (3, 9)]
    rows = queries.astype(np.float32)
    for tree in trees:
        for other in trees:
            plan = _structure.native_prepare_query(other._packed, X.shape[1])
            for _ in range(2):  # a plan places its nodes only when it has seen some rows
                leaves = np.frombuffer(_structure.native_predict(rows, tree._packed, None, True, False, plan), np.intp)
                np.testing.assert_array_equal(leaves, tree.apply(rows))


@pytest.mark.parametrize("edit", ["replace the tree", "fit again"])
@pytest.mark.parametrize("name", [
    "DecisionTreeClassifier", "DecisionTreeRegressor", "ExtraTreesClassifier", "ExtraTreesRegressor",
    "RandomForestClassifier", "RandomForestRegressor",
])
def test_answers_follow_the_present_trees(name, edit):
    X, y, queries = _data("uneven", 1)
    X2, y2, _ = _data("uneven", 1, n=400, seed=6)
    y, y2, single = y[:, 0], y2[:, 0], name.startswith("DecisionTree")
    if name.endswith("Classifier"):
        y, y2 = _labels(y, 3), _labels(y2, 3)
    kinds = [queries, queries.astype(np.float32), queries[:3]]
    missing = np.where(queries > 1, np.nan, queries)
    if name != "DecisionTreeClassifier":  # which takes neither missing values nor sparse rows
        kinds += [missing, scipy.sparse.csr_matrix(np.maximum(queries, 0))]

    def answers(library):
        estimator = getattr(library.tree if single else library.ensemble, name)
        model = estimator(random_state=0, **({} if single else {"n_estimators": 3})).fit(X, y)
        member = model if single else model.estimators_[1]
        # Fitted before the first answer, because the fit of a member ends the plans of every forest.
        other = type(member)(random_state=5, max_depth=3).fit(X2, y2).tree_
        for edited in (False, True):
            if edited and edit == "fit again":
                member.set_params(random_state=7).fit(X2, y2)
            elif edited:
                member.tree_ = other
            for asked in {id(m): m for m in (model, member)}.values():
                for method in ("predict", "apply", "decision_path", "predict_proba"):
                    for rows in kinds if hasattr(asked, method) else ():
                        if rows is missing and method == "decision_path" and SKLEARN < (1, 8):
                            continue  # scikit-learn 1.7 sends missing values to the right, unlike its own apply
                        answer = getattr(asked, method)(rows)
                        answer = answer[0] if type(answer) is tuple else answer
                        yield f"{method} {edited=}", answer.toarray() if scipy.sparse.issparse(answer) else answer

    for (where, answer), (_, expected) in zip(answers(mlxlearn), answers(sklearn), strict=True):
        np.testing.assert_allclose(answer, expected, rtol=1e-14, err_msg=where)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("name", ["RandomForestClassifier", "RandomForestRegressor"])
def test_a_single_tree_among_the_members(name, weighted):
    """A forest also notices when such a tree is fitted again."""
    X, y, queries = _data("uneven", 1)
    X2, y2, _ = _data("uneven", 1, n=400, seed=6)
    y, y2 = y[:, 0], y2[:, 0]
    if name.endswith("Classifier"):
        y, y2 = _labels(y, 3), _labels(y2, 3)

    def answers(library):
        forest = getattr(library.ensemble, name)(n_estimators=4, random_state=0).fit(X, y)
        forest.estimators_[2] = tree = getattr(library.tree, name.replace("RandomForest", "DecisionTree"))(random_state=1)
        for data, target in ((X, y), (X2, y2), (X, y)):
            tree.fit(data, target, sample_weight=np.arange(len(data)) % 3 + 0.5 if weighted else None)
            for _ in range(2):  # the second time with the plan of the first
                yield getattr(forest, "predict_proba", forest.predict)(queries)
            yield forest.apply(queries[:3])
            yield forest.feature_importances_

    for answer, expected in zip(answers(mlxlearn), answers(sklearn), strict=True):
        np.testing.assert_allclose(answer, expected, rtol=1e-14)


class _Container(np.ndarray):
    """An array that native code does not take for one."""


@pytest.mark.parametrize("labels", [
    np.array(["low", "middle", "high"]), np.array([0.5, 1.5, 2.5]), np.array([2, 1, 0]), np.array([7, 8, 9, 10]),
    np.array([[1, 2], [3, 4], [5, 6]]), np.array(["a", 1, None], dtype=object), np.array([1, 2, 4]).view(_Container),
], ids=["strings", "floats", "integers", "more-than-needed", "rows", "objects", "container"])
@pytest.mark.parametrize("name", ["DecisionTreeClassifier", "ExtraTreesClassifier", "RandomForestClassifier"])
def test_labels_follow_the_present_classes(name, labels):
    """Assigning ``classes_`` is a common way to decode the answers of a model that was fitted on codes."""
    X, y, queries = _data("uneven", 1)
    kinds = [queries, queries.astype(np.float32), queries[:3]]
    if name != "DecisionTreeClassifier":
        kinds += [np.where(queries > 1, np.nan, queries), scipy.sparse.csr_matrix(np.maximum(queries, 0))]

    def answers(library):
        single = name.startswith("DecisionTree")
        estimator = getattr(library.tree if single else library.ensemble, name)
        model = estimator(random_state=0, **({} if single else {"n_estimators": 3})).fit(X, _labels(y[:, 0], 3))
        for classes in (model.classes_, labels, model.classes_):
            model.classes_ = classes
            yield from (model.predict(rows) for rows in kinds)
        model.classes_ = labels.tolist()  # no array: only the labels need one
        yield from (model.predict_proba(rows) for rows in kinds)
        with pytest.raises(AttributeError, match="'list' object has no attribute 'take'"):
            model.predict(queries)

    for answer, expected in zip(answers(mlxlearn), answers(sklearn), strict=True):
        np.testing.assert_array_equal(answer, expected)
        assert answer.dtype == expected.dtype


@pytest.mark.parametrize("estimator", [mlxlearn.tree.DecisionTreeClassifier, mlxlearn.ensemble.RandomForestClassifier])
def test_a_query_looks_at_the_classes_once(estimator):
    """Another thread may assign them during the query, which must not mix the old labels with the new ones."""
    X, y, queries = _data("uneven", 1)
    names, numbers = np.array(["low", "middle", "high"]), np.array([5, 6, 7])

    class Restless(estimator):
        looks = 0

        @property
        def classes_(self):
            self.looks += 1
            return names if self.looks % 2 else numbers

        @classes_.setter
        def classes_(self, value):
            pass

    codes = estimator(random_state=0).fit(X, _labels(y[:, 0], 3)).predict(queries)
    model = Restless(random_state=0).fit(X, _labels(y[:, 0], 3))
    for _ in range(4):
        answer = model.predict(queries)
        np.testing.assert_array_equal(answer, (names if answer.dtype == names.dtype else numbers)[codes])


@pytest.mark.parametrize("name,device", [
    ("DecisionTreeClassifier", "cpu"), ("DecisionTreeRegressor", "cpu"), ("RandomForestClassifier", "cpu"),
    ("ExtraTreesClassifier", "cpu"), ("RandomForestRegressor", "cpu"), ("ExtraTreesRegressor", "cpu"),
    ("DecisionTreeClassifier", "gpu"), ("RandomForestClassifier", "gpu"),
])
def test_queries_leave_the_attributes_alone(name, device):
    """What a query prepares belongs to the trees. The compliance suite checks this with scikit-learn's own test."""
    X, y, queries = _data("uneven", 1)
    single = name.startswith("DecisionTree")
    y = y[:, 0] if name.endswith("Regressor") else np.array(["low", "middle", "high"])[_labels(y[:, 0], 3)]
    with mlxlearn.config_context(device=device):
        estimator = getattr(mlxlearn.tree if single else mlxlearn.ensemble, name)
        model = estimator(random_state=0, **({} if single else {"n_estimators": 3})).fit(X, y)
        before = dict(model.__dict__)
        for method in ("predict", "predict_proba", "apply", "decision_path"):
            if hasattr(model, method):
                getattr(model, method)(queries)
    assert model.__dict__.keys() == before.keys()
    assert all(model.__dict__[key] is before[key] for key in before)


def test_equal_classes_keep_the_node_labels():
    """A property may hand out a new copy each time, which is no reason to label all nodes again."""
    X, y, queries = _data("uneven", 1)

    class Guarded(mlxlearn.tree.DecisionTreeClassifier):
        @property
        def classes_(self):
            return self.own.copy()

        @classes_.setter
        def classes_(self, value):
            self.own = value

    model = Guarded(random_state=0).fit(X, _labels(y[:, 0], 3))
    expected, labels = model.predict(queries), model._tree_labels[-1]
    np.testing.assert_array_equal(model.predict(queries), expected)
    assert model._tree_labels[-1] is labels


@pytest.mark.parametrize("name", [
    "ExtraTreesClassifier", "ExtraTreesRegressor", "RandomForestClassifier", "RandomForestRegressor",
])
def test_an_edit_during_a_query_does_not_outlast_it(name):
    """Another thread may shorten ``estimators_`` while a query is under way and restore it afterwards."""
    X, y, queries = _data("uneven", 1)
    y = _labels(y[:, 0], 3) if name.endswith("Classifier") else y[:, 0]
    model = getattr(mlxlearn.ensemble, name)(n_estimators=8, random_state=0).fit(X, y)
    expected, whole = model.apply(queries), model.estimators_

    class Queries:
        def __array__(self, dtype=None, copy=None):
            model.estimators_ = whole[:3]
            return np.array(queries, dtype=dtype)

    model._plan_cache.clear()  # so that the query compiles the trees
    model.predict(Queries())
    model.estimators_ = whole
    np.testing.assert_array_equal(model.apply(queries), expected)


@pytest.mark.parametrize("name", ["RandomForestClassifier", "RandomForestRegressor", "ExtraTreesClassifier", "ExtraTreesRegressor"])
def test_out_of_bag_scores_of_the_first_trees(name):
    """Shallow copies share the query plan of the forest, whose own answers must not change."""
    X, y, queries = _data("uneven", 1)
    y = _labels(y[:, 0], 3) if name.endswith("Classifier") else y[:, 0]

    def scores(library):
        forest = getattr(library.ensemble, name)(n_estimators=8, bootstrap=True, warm_start=True, random_state=0).fit(X, y)
        for trees in (3, 5, 8):
            part = copy.copy(forest)
            part.estimators_ = forest.estimators_[:trees]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)  # no new trees, and some rows without a score
                yield part.set_params(n_estimators=trees, oob_score=True).fit(X, y).oob_score_
        yield getattr(forest, "predict_proba", forest.predict)(queries)

    for answer, expected in zip(scores(mlxlearn), scores(sklearn), strict=True):
        np.testing.assert_allclose(answer, expected, rtol=1e-12)
