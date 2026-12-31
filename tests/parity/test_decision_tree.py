"""Check exact CART splits and public tree traversal against scikit-learn."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier as SkDecisionTreeClassifier

from mlxlearn import clear_backend_diagnostics, get_backend_diagnostics
from mlxlearn.tree import DecisionTreeClassifier, _classification, _structure


@pytest.fixture
def multiclass_data():
    # Duplicate feature values and noisy labels give impure leaves. The
    # nonconstant feature has an unambiguous best split at every interior node.
    positions = np.repeat([-3, -1, 1, 3], [12, 10, 8, 6])
    X = np.asfortranarray(np.column_stack([np.ones(len(positions)), positions]))
    y = np.array(
        ["plum"] * 11 + ["lime"] * 11 + ["pear"] * 7 + ["plum"] + ["lime"] * 4 + ["pear"] * 2
    )
    grid = np.array([[-4, v] for v in [-5, -3, -2, -1, 0, 1, 2, 3, 5]], dtype=np.float32)
    return X, y, grid


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"max_depth": 1},
        {"min_samples_split": 16},
        {"min_samples_leaf": 7},
        {"min_samples_leaf": 0.2, "min_samples_split": 0.4},
        {"min_impurity_decrease": 0.18},
    ],
)
def test_multiclass_tree_matches_stock_on_unique_splits(params, multiclass_data):
    X, y, grid = multiclass_data
    model = DecisionTreeClassifier(random_state=0, **params).fit(X, y)
    ref = SkDecisionTreeClassifier(random_state=0, **params).fit(X, y)

    assert model.execution_backend_ == "cpu"
    np.testing.assert_array_equal(model.classes_, ref.classes_)
    np.testing.assert_array_equal(model.predict(grid), ref.predict(grid))
    np.testing.assert_allclose(model.predict_proba(grid), ref.predict_proba(grid))
    np.testing.assert_allclose(model.feature_importances_, ref.feature_importances_)
    assert model.get_depth() == ref.get_depth()
    assert model.get_n_leaves() == ref.get_n_leaves()

    # Node IDs need only be consistent within each fitted tree.
    leaves = model.apply(grid)
    paths = model.decision_path(grid).tocsr()
    assert paths.shape == (len(grid), model.tree_.node_count)
    np.testing.assert_array_equal(np.diff(paths.indptr), np.diff(ref.decision_path(grid).indptr))
    for i, leaf in enumerate(leaves):
        nodes = paths.indices[paths.indptr[i] : paths.indptr[i + 1]]
        assert 0 in nodes and leaf in nodes
        assert model.tree_.children_left[leaf] == model.tree_.children_right[leaf] == -1


def test_zero_gain_can_split_xor_and_refit_can_collapse_to_one_node():
    grid = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
    y = np.array([10, 90, 90, 10])
    model = DecisionTreeClassifier(random_state=1).fit(grid, y)
    np.testing.assert_array_equal(model.predict(grid), y)
    assert model.get_depth() == 2

    X = np.ones((4, 1))
    model.fit(X, ["z", "a", "z", "a"])
    np.testing.assert_array_equal(model.predict(X), ["a"] * 4)
    np.testing.assert_array_equal(model.predict_proba(X), np.full((4, 2), 0.5))
    np.testing.assert_array_equal(model.feature_importances_, [0])
    assert model.n_features_in_ == 1
    assert model.get_depth() == 0 and model.get_n_leaves() == 1


def test_weighted_gini_and_leaf_probabilities_match_repeated_samples():
    X = np.array([-8, -4, -2, 0, 2, 4, 8], dtype=np.float32)[:, None]
    y = np.array([1, 0, 0, 1, 0, 1, 1])
    weights = np.array([0, 1, 4, 3, 1, 5, 2])
    model = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, y, sample_weight=weights)
    ref = SkDecisionTreeClassifier(max_depth=1, random_state=0).fit(
        np.repeat(X, weights, axis=0), np.repeat(y, weights)
    )
    query = np.arange(-10, 11, dtype=np.float32)[:, None]
    np.testing.assert_allclose(model.predict_proba(query), ref.predict_proba(query))
    np.testing.assert_array_equal(model.predict(query), ref.predict(query))
    assert model.tree_.n_node_samples[0] == np.count_nonzero(weights)
    assert model.tree_.weighted_n_node_samples[0] == weights.sum()


@pytest.mark.parametrize("constant", [1.0, 2.5])
@pytest.mark.parametrize("scalar", [True, False], ids=["scalar", "array"])
def test_constant_weights_preserve_seeded_splits_and_scale_node_mass(constant, scalar):
    rng = np.random.RandomState(3)
    X = rng.randn(80, 5).astype(np.float32)
    y = rng.randint(3, size=80)
    query = rng.randn(300, 5).astype(np.float32)
    baseline = DecisionTreeClassifier(max_depth=8, random_state=3).fit(X, y)
    weights = constant if scalar else np.full(len(X), constant)
    weighted = DecisionTreeClassifier(max_depth=8, random_state=3).fit(X, y, sample_weight=weights)
    np.testing.assert_array_equal(weighted.tree_.feature, baseline.tree_.feature)
    np.testing.assert_array_equal(weighted.tree_.threshold, baseline.tree_.threshold)
    np.testing.assert_allclose(weighted.tree_.weighted_n_node_samples, constant * baseline.tree_.n_node_samples)
    np.testing.assert_array_equal(weighted.predict(query), baseline.predict(query))


@pytest.mark.parametrize("weights", [None, [1, 2, 1, 2]], ids=["unweighted", "weighted"])
def test_midpoint_of_adjacent_float32_values_and_readonly_queries(weights):
    # The split threshold between these values is representable only in float64.
    left = float(2**24 + 2)
    right = float(2**24 + 4)
    midpoint = (left + right) / 2
    X = np.array([[left], [left], [right], [right]])
    X.flags.writeable = False
    query = np.array([np.nextafter(midpoint, left), midpoint, np.nextafter(midpoint, right)])[:, None]
    query.flags.writeable = False

    model = DecisionTreeClassifier(max_depth=1, random_state=0).fit(
        X, [0, 0, 1, 1], sample_weight=weights
    )
    assert model.tree_.threshold[0] == midpoint
    np.testing.assert_array_equal(model.predict(query), [0, 1, 1])


def test_fit_finds_exact_split_in_high_cardinality_strided_feature():
    rng = np.random.default_rng(42)
    data = rng.normal(size=(8192, 4)).astype(np.float32)
    data[:, 2] = rng.permutation(len(data))
    X = data[:, ::2]
    y = X[:, 1] > 4026
    model = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, y)
    assert model.tree_.feature[0] == 1
    assert model.tree_.threshold[0] == 4026.5
    np.testing.assert_array_equal(model.predict(X[::-1]), y[::-1])


def test_cost_complexity_path_and_pruned_tree_with_class_and_sample_weights(multiclass_data):
    X, y, grid = multiclass_data
    weights = np.linspace(0.3, 1.2, len(y))
    params = {
        "ccp_alpha": 0.15,
        "min_weight_fraction_leaf": 0.1,
        "random_state": 0,
        "class_weight": {"pear": 0.7, "plum": 1.3, "lime": 1.2},
    }
    model = DecisionTreeClassifier(**params).fit(X, y, sample_weight=weights)
    ref = SkDecisionTreeClassifier(**params).fit(X, y, sample_weight=weights)
    path = model.cost_complexity_pruning_path(X, y, sample_weight=weights)
    expected = ref.cost_complexity_pruning_path(X, y, sample_weight=weights)
    np.testing.assert_allclose(path.ccp_alphas, expected.ccp_alphas)
    np.testing.assert_allclose(path.impurities, expected.impurities)
    assert model.get_depth() == ref.get_depth() == 1
    assert model.get_n_leaves() == ref.get_n_leaves() == 2
    np.testing.assert_allclose(model.predict_proba(grid), ref.predict_proba(grid))


def test_tree_fit_and_traversal_without_native_extension(monkeypatch, multiclass_data):
    X, y, grid = multiclass_data
    monkeypatch.setattr(_classification, "native_fit", None)
    monkeypatch.setattr(_classification, "native_predict", None)
    monkeypatch.setattr(_structure, "native_apply", None)
    model = DecisionTreeClassifier(random_state=1).fit(X, y)
    ref = SkDecisionTreeClassifier(random_state=1).fit(X, y)
    np.testing.assert_array_equal(model.predict(grid), ref.predict(grid))
    np.testing.assert_allclose(model.predict_proba(grid), ref.predict_proba(grid))
    np.testing.assert_array_equal(model.decision_path(grid).toarray(), ref.decision_path(grid).toarray())


@pytest.mark.parametrize("dtype", [np.uint8, ">i8", np.float32, "U19", object])
def test_fused_predict_emits_original_label_dtype(dtype):
    X = np.arange(12, dtype=np.float32)[:, None]
    classes = ["αlpha", "βeta", "γamma"] if dtype in ("U19", object) else [2, 7, 19]
    y = np.repeat(np.array(classes, dtype=dtype), 4)
    model = DecisionTreeClassifier(random_state=7).fit(X, y)
    query = np.tile(X, (113, 1)).astype(np.float64)
    query.flags.writeable = False
    pred = model.predict(query)
    np.testing.assert_array_equal(pred, np.tile(y, 113))
    assert pred.dtype == model.classes_.dtype
    # Prediction must produce an independent array even when it emits a label
    # directly from the node or uses a Python object reference.
    pred[0] = y[-1]
    assert model.predict(query)[0] == y[0]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_fused_validation_checks_unused_features_and_last_row(dtype):
    X = np.zeros((16, 13), dtype=dtype)
    X[:, 0] = np.arange(len(X))
    y = X[:, 0] > 8
    model = DecisionTreeClassifier(random_state=0).fit(X, y)
    query = np.tile(X, (129, 1))
    for invalid in (np.nan, np.inf, -np.inf):
        query[-1, -1] = invalid
        for operation in (model.predict, model.predict_proba, model.apply, model.decision_path):
            with pytest.raises(ValueError, match="NaN|infinity"):
                operation(query)
        np.testing.assert_array_equal(model.predict(query, check_input=False), np.tile(y, 129))
    with pytest.raises(ValueError, match="infinity"):
        # Even a pure root must validate every training coordinate.
        model.fit(query, np.ones(len(query)))


def test_fused_float64_validation_uses_float32_rounding():
    X = np.array([[0, 0], [1, 0]], dtype=np.float32)
    model = DecisionTreeClassifier().fit(X, [0, 1])
    query = X.astype(np.float64)
    largest = float(np.finfo(np.float32).max)
    # Slightly above float32 max still rounds back to that finite number.
    query[:, 1] = np.nextafter(largest, np.inf)
    np.testing.assert_array_equal(model.predict(query), [0, 1])
    query[0, 1] = 2 * largest
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="infinity"):
        model.predict(query)


@pytest.mark.parametrize("direction", [-1, 1])
def test_fused_partitions_keep_pure_sibling_counts(direction):
    # Unequal class sizes peel off one pure leaf at each split. Flipping the
    # feature exchanges the growing and terminal child throughout the tree.
    y = np.repeat(np.arange(37), np.arange(3, 40))
    rng = np.random.default_rng(177)
    signal = direction * (y + rng.uniform(-0.1, 0.1, len(y)))
    X = np.column_stack([signal, np.ones((len(y), 4))]).astype(np.float32)
    order = rng.permutation(len(y))
    model = DecisionTreeClassifier(random_state=3).fit(X[order], y[order])
    ref = SkDecisionTreeClassifier(random_state=3).fit(X[order], y[order])
    assert model.get_depth() == 36
    np.testing.assert_array_equal(model.tree_.threshold, ref.tree_.threshold)
    np.testing.assert_array_equal(model.tree_.n_node_samples, ref.tree_.n_node_samples)
    np.testing.assert_allclose(model.tree_.value, ref.tree_.value)


def _fit_numpy_reference(monkeypatch, X, y, **params):
    with monkeypatch.context() as m:
        m.setattr(_classification, "native_fit", None)
        return DecisionTreeClassifier(**params).fit(X, y)


@pytest.mark.parametrize("n_classes", [1, 2, 3, 4, 7, 8, 16, 17, 33])
def test_inline_label_packing_matches_reference_across_class_counts(monkeypatch, n_classes):
    rng = np.random.default_rng(100 + n_classes)
    n = max(160, n_classes * 6)
    X = rng.standard_normal((n, 5), dtype=np.float32)
    y = rng.integers(n_classes, size=n, dtype=np.int32)
    y[:n_classes] = np.arange(n_classes, dtype=np.int32)
    query = rng.standard_normal((96, 5), dtype=np.float32)
    params = {"max_depth": 6, "min_samples_leaf": 2, "random_state": 5}
    model = DecisionTreeClassifier(**params).fit(X, y)
    ref = _fit_numpy_reference(monkeypatch, X, y, **params)
    sk = SkDecisionTreeClassifier(**params).fit(X, y)
    assert model.tree_._packed == ref.tree_._packed
    np.testing.assert_array_equal(model.tree_.value, ref.tree_.value)
    np.testing.assert_array_equal(model.classes_, sk.classes_)
    np.testing.assert_array_equal(model.predict(query), sk.predict(query))
    np.testing.assert_allclose(model.predict_proba(query), sk.predict_proba(query))


def test_binary_columns_pure_mixed_negative_zero_subnormal_and_nonfinite(monkeypatch):
    rng = np.random.default_rng(314)
    # Pure binary (>64 cols to exercise multi-word packing) with constant cols and -0.0f.
    X_bin = rng.integers(0, 2, size=(256, 66)).astype(np.float32)
    X_bin[:, 0] = 0.0
    X_bin[:, 1] = 1.0
    X_bin[::2, 2] = np.float32(-0.0)
    y_bin = (X_bin[:, 2].astype(int) ^ X_bin[:, 65].astype(int) ^ (rng.random(256) < 0.15)).astype(np.int32)
    params = {"max_depth": 5, "min_samples_leaf": 2, "random_state": 11}
    m_bin = DecisionTreeClassifier(**params).fit(X_bin, y_bin)
    r_bin = _fit_numpy_reference(monkeypatch, X_bin, y_bin, **params)
    assert m_bin.tree_._packed == r_bin.tree_._packed
    np.testing.assert_array_equal(m_bin.tree_.value, r_bin.tree_.value)

    # Mixed 44 binary + 10 continuous features (covertype layout) with constant binary cols & -0.0f.
    b44 = rng.integers(0, 2, size=(320, 44)).astype(np.float32)
    b44[:, 5] = 0.0
    b44[:, 12] = 1.0
    b44[b44[:, 7] == 0.0, 7] = np.float32(-0.0)
    c10 = rng.standard_normal((320, 10), dtype=np.float32)
    X_mix = np.ascontiguousarray(np.hstack([c10, b44]))
    y_mix = ((c10[:, 0] > 0).astype(int) + 2 * b44[:, 7].astype(int) + (c10[:, 3] > 0.5).astype(int)).astype(np.int32)
    m_mix = DecisionTreeClassifier(**params).fit(X_mix, y_mix)
    r_mix = _fit_numpy_reference(monkeypatch, X_mix, y_mix, **params)
    assert m_mix.tree_._packed == r_mix.tree_._packed
    np.testing.assert_array_equal(m_mix.tree_.value, r_mix.tree_.value)

    # Subnormal 1e-40 must neither split from 0.0f within CART tolerance nor be packed as bit 1.
    X_sub = np.zeros((32, 3), dtype=np.float32)
    X_sub[10:20, 0] = np.float32(1e-40)
    X_sub[20:, 0] = np.float32(1.0)
    X_sub[::2, 1] = 1.0
    y_sub = np.array([0] * 20 + [1] * 12, dtype=np.int32)
    m_sub = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X_sub, y_sub)
    sk_sub = SkDecisionTreeClassifier(max_depth=1, random_state=0).fit(X_sub, y_sub)
    assert m_sub.tree_.feature[0] == sk_sub.tree_.feature[0] == 0
    assert m_sub.tree_.threshold[0] == sk_sub.tree_.threshold[0]
    np.testing.assert_array_equal(m_sub.tree_.n_node_samples, [32, 20, 12])
    np.testing.assert_array_equal(m_sub.predict(X_sub), y_sub)

    X_sub_only = np.zeros((32, 1), dtype=np.float32)
    X_sub_only[16:, 0] = np.float32(1e-40)
    y_sub_only = np.arange(32) >= 16
    # scikit-learn 1.7 has no tolerance and splits here; later releases do not.
    stock_depth = SkDecisionTreeClassifier(random_state=0).fit(X_sub_only, y_sub_only).get_depth()
    assert DecisionTreeClassifier(random_state=0).fit(X_sub_only, y_sub_only).get_depth() == stock_depth

    # Non-finite entries in an otherwise {0, 1} column must be rejected.
    for bad in (np.nan, np.inf, -np.inf):
        X_bad = X_bin[:32, :8].copy()
        X_bad[17, 3] = bad
        with pytest.raises(ValueError, match="NaN|infinity"):
            DecisionTreeClassifier(random_state=0).fit(X_bad, y_bin[:32])


def test_trivial_radix_pass_skip_and_negative_zero_ordering(monkeypatch):
    rng = np.random.default_rng(271)
    n = 240
    eps = np.finfo(np.float32).eps
    # 0 active passes (constant + signed zeros), 1 pass (low mantissa, top exponent/sign),
    # 2 passes (signed coarse values with cleared low mantissa bits), 3 passes (full floats).
    signed_zero = np.where(np.arange(n) % 2 == 0, np.float32(-0.0), np.float32(0.0))
    low_bits = np.float32(1.0) + rng.integers(0, 64, size=n).astype(np.float32) * eps
    mid_bits = np.frombuffer(
        (0x3f800000 | (rng.integers(0, 64, size=n, dtype=np.uint32) << 11)).tobytes(),
        dtype=np.float32,
    ).copy()
    exponents = np.where(rng.random(n) < 0.5, -1.0, 1.0).astype(np.float32) * np.ldexp(
        np.float32(1.0), rng.integers(-6, 7, size=n)
    )
    two_pass = np.frombuffer(
        (rng.standard_normal(n, dtype=np.float32).view(np.uint32) & np.uint32(0xfffff800)).tobytes(),
        dtype=np.float32,
    ).copy()
    three_pass = rng.standard_normal(n, dtype=np.float32) * np.float32(12.5)
    three_pass[:6] = np.float32(-0.0)
    three_pass[6:12] = np.float32(0.0)
    X = np.ascontiguousarray(np.column_stack([
        np.full(n, 3.5, dtype=np.float32), signed_zero, low_bits, mid_bits, exponents, two_pass, three_pass,
    ]))
    y = ((low_bits > np.median(low_bits)).astype(int) + (exponents > 0).astype(int)
         + (three_pass > 0).astype(int)).astype(np.int32)
    params = {"max_depth": 6, "min_samples_leaf": 2, "random_state": 9}
    model = DecisionTreeClassifier(**params).fit(X, y)
    ref = _fit_numpy_reference(monkeypatch, X, y, **params)
    assert model.tree_._packed == ref.tree_._packed
    np.testing.assert_array_equal(model.tree_.value, ref.tree_.value)

    # Signed zeros alone cannot split.
    z = signed_zero[:, None].copy()
    stump = DecisionTreeClassifier(random_state=0).fit(z, np.arange(n) % 2)
    assert stump.get_depth() == 0 and stump.get_n_leaves() == 1


@pytest.mark.parametrize("seed", [0, 17, 99])
def test_seeded_tie_breaking_mini_bfs_and_local_renumbering(monkeypatch, seed):
    rng = np.random.default_rng(613)
    # 512 <= 4096 exercises local row renumbering and mini-BFS re-entry on tied nodes (size >= 128).
    base = rng.standard_normal((512, 4), dtype=np.float32)
    X = np.ascontiguousarray(np.repeat(base, 2, axis=1))
    y = ((base[:, 0] > 0) ^ (base[:, 1] > 0) ^ (rng.random(512) < 0.2)).astype(np.int32)
    params = {"max_depth": 6, "min_samples_leaf": 2, "random_state": seed}
    model = DecisionTreeClassifier(**params).fit(X, y)
    ref = _fit_numpy_reference(monkeypatch, X, y, **params)
    assert model.tree_._packed == ref.tree_._packed
    np.testing.assert_array_equal(model.tree_.value, ref.tree_.value)

    # Also cross the 4096 boundary from outer wave BFS down into local-renumbered subtrees.
    if seed == 17:
        base_lg = rng.standard_normal((4300, 3), dtype=np.float32)
        X_lg = np.ascontiguousarray(np.repeat(base_lg, 2, axis=1))
        y_lg = ((base_lg[:, 0] > 0) ^ (base_lg[:, 1] > 0)).astype(np.int32)
        params_lg = {"max_depth": 4, "min_samples_leaf": 2, "random_state": seed}
        m_lg = DecisionTreeClassifier(**params_lg).fit(X_lg, y_lg)
        r_lg = _fit_numpy_reference(monkeypatch, X_lg, y_lg, **params_lg)
        assert m_lg.tree_._packed == r_lg.tree_._packed
        np.testing.assert_array_equal(m_lg.tree_.value, r_lg.tree_.value)


def test_compact_cpu_plan_nan_routing_float64_overflow_and_lifecycle(monkeypatch):
    import pickle

    if _structure.native_prepare_query is None:
        pytest.skip("native prepare_query unavailable")

    rng = np.random.default_rng(809)
    X = rng.standard_normal((256, 8), dtype=np.float32)
    y = rng.integers(3, size=256, dtype=np.int32)
    model = DecisionTreeClassifier(max_depth=6, random_state=4).fit(X, y)
    assert model.tree_.node_count >= 16
    assert model.tree_._plan is None

    # Trigger lazy _cpu_plan via predict_proba (payload=None), then reuse across predict/apply/path.
    q32 = rng.standard_normal((131, 8), dtype=np.float32)
    q64 = q32.astype(np.float64)
    proba = model.predict_proba(q32)
    assert model.tree_._plan is not None
    plan = model.tree_._plan
    pred32 = model.predict(q32)
    pred64 = model.predict(q64)
    leaves64 = model.apply(q64)
    assert model.tree_._plan is plan

    # NaN routing with check_input=False across >8 rows (8-lane ILP loop + scalar tail).
    q32_nan = q32.copy()
    q32_nan[::3, :] = np.nan
    q32_nan[1::5, 0] = np.nan
    q64_nan = q32_nan.astype(np.float64)
    nan_pred32 = model.predict(q32_nan, check_input=False)
    nan_pred64 = model.predict(q64_nan, check_input=False)
    nan_leaves32 = model.apply(q32_nan, check_input=False)
    nan_leaves64 = model.apply(q64_nan, check_input=False)

    with monkeypatch.context() as m:
        m.setattr(_classification, "native_prepare_query", None)
        np.testing.assert_array_equal(proba, model.predict_proba(q32))
        np.testing.assert_array_equal(pred32, model.predict(q32))
        np.testing.assert_array_equal(pred64, model.predict(q64))
        np.testing.assert_array_equal(leaves64, model.apply(q64))
        np.testing.assert_array_equal(nan_pred32, model.predict(q32_nan, check_input=False))
        np.testing.assert_array_equal(nan_pred64, model.predict(q64_nan, check_input=False))
        np.testing.assert_array_equal(nan_leaves32, model.apply(q32_nan, check_input=False))
        np.testing.assert_array_equal(nan_leaves64, model.apply(q64_nan, check_input=False))

    # Exact float64 -> float32 overflow boundary on the compact plan (including unused feature/tail).
    max_finite_f64 = np.uint64(0x47efffffefffffff).view(np.float64)
    min_overflow_f64 = np.uint64(0x47effffff0000000).view(np.float64)
    q_edge = q64.copy()
    q_edge[-1, -1] = max_finite_f64
    _ = model.predict(q_edge)
    q_edge[-1, -1] = min_overflow_f64
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="infinity"):
        model.predict(q_edge)

    # Pickle and refit both drop the unpicklable capsule.
    restored = pickle.loads(pickle.dumps(model))
    assert restored.tree_._plan is None
    np.testing.assert_array_equal(restored.predict(q32), pred32)
    model.fit(X, y)
    assert model.tree_._plan is None


def test_native_encode_labels_dtypes_gaps_and_fallbacks():
    encode = _structure.native_encode_labels
    if encode is None:
        pytest.skip("native encode_labels unavailable")

    samples = [
        np.array([True, False, True, False], dtype=bool),
        np.array([-128, 0, -5, 127, -128, 0], dtype=np.int8),
        np.array([-300, 17, 0, -300, 512], dtype=np.int16),
        np.array([-1000, -3, 0, 17, 500, -3], dtype=np.int32),
        np.array([-(1 << 63), -(1 << 63) + 7, -(1 << 63) + 2, -(1 << 63)], dtype=np.int64),
        np.array([255, 0, 42, 255, 7], dtype=np.uint8),
        np.array([4000, 10, 4000, 99], dtype=np.uint16),
        np.array([1_000_000, 1_000_050, 1_000_003], dtype=np.uint32),
        np.array([(1 << 64) - 1, (1 << 64) - 6, (1 << 64) - 2, (1 << 64) - 1], dtype=np.uint64),
    ]
    for y in samples:
        encoded = encode(y)
        assert encoded is not None, y.dtype
        raw_classes, raw_codes, n_classes = encoded
        classes = np.frombuffer(raw_classes, dtype=y.dtype).copy()
        codes = np.frombuffer(raw_codes, dtype=np.int32)
        exp_classes, exp_codes = np.unique(y, return_inverse=True)
        assert n_classes == len(exp_classes)
        assert classes.dtype == y.dtype
        np.testing.assert_array_equal(classes, exp_classes)
        np.testing.assert_array_equal(codes, exp_codes)

    # Exact span boundary: <= max(4096, n) encodes natively; > max(4096, n) returns None.
    assert encode(np.array([0, 4096, 0, 12], dtype=np.int32)) is not None
    assert encode(np.array([0, 4097, 0, 12], dtype=np.int32)) is None
    assert encode(np.array([-(1 << 63), (1 << 63) - 1], dtype=np.int64)) is None
    assert encode(np.array([0, (1 << 64) - 1], dtype=np.uint64)) is None

    # Unsupported dtypes return None and fit() falls back cleanly via np.unique.
    X = np.arange(16, dtype=np.float32).reshape(8, 2)
    for y_fb in (
        np.array(["pear", "plum"] * 4, dtype="U8"),
        np.array([1.0, 2.0] * 4, dtype=np.float32),
        np.array([1.0, 2.0] * 4, dtype=np.float64),
        np.array([0, 10_000] * 4, dtype=np.int64),
        np.array([2, 9] * 4, dtype=">i8"),
    ):
        assert encode(y_fb) is None
        clf = DecisionTreeClassifier(random_state=0).fit(X, y_fb)
        exp_classes = np.unique(y_fb)
        assert clf.classes_.dtype == exp_classes.dtype
        np.testing.assert_array_equal(clf.classes_, exp_classes)


def _assert_same_tree(ours, stock):
    for name in ("children_left", "children_right", "feature", "threshold", "impurity",
                 "n_node_samples", "weighted_n_node_samples", "value"):
        np.testing.assert_array_equal(getattr(ours, name), getattr(stock, name), err_msg=name)


@pytest.mark.parametrize("params", [
    {},
    {"max_depth": 4, "min_samples_leaf": 3},
    {"class_weight": "balanced"},
    {"min_weight_fraction_leaf": 0.02},
    {"ccp_alpha": 0.002},
])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_uneven_sample_weights_give_the_same_tree_as_stock(params, dtype):
    # The order in which scikit-learn adds up weights decides near-ties.
    rng = np.random.default_rng(7)
    X = np.round(rng.normal(size=(400, 6)), 1).astype(dtype)
    y = rng.integers(0, 3, 400)
    weights = rng.uniform(0.1, 3, 400)
    weights[::9] = 0
    for seed in range(5):
        model = DecisionTreeClassifier(random_state=seed, **params).fit(X, y, sample_weight=weights)
        ref = SkDecisionTreeClassifier(random_state=seed, **params).fit(X, y, sample_weight=weights)
        _assert_same_tree(model.tree_, ref.tree_)
        np.testing.assert_array_equal(model.predict_proba(X), ref.predict_proba(X))
        assert model.max_features_ == ref.max_features_ and model.n_outputs_ == ref.n_outputs_


def test_uneven_weights_without_the_forest_extension(monkeypatch, multiclass_data):
    X, y, grid = multiclass_data
    weights = np.linspace(0.5, 2, len(X))
    monkeypatch.setattr(_classification, "_forest_engine_available", lambda: False)
    model = DecisionTreeClassifier(random_state=0).fit(X, y, sample_weight=weights)
    ref = SkDecisionTreeClassifier(random_state=0).fit(X, y, sample_weight=weights)
    np.testing.assert_array_equal(model.predict(grid), ref.predict(grid))
    np.testing.assert_allclose(model.predict_proba(grid), ref.predict_proba(grid))


@pytest.mark.parametrize("weights", [None, "equal", "uneven"])
def test_random_state_instances_are_consumed_like_stock(weights):
    rng = np.random.default_rng(3)
    X, y = rng.integers(0, 4, (200, 6)).astype(float), rng.integers(0, 3, 200)
    sample_weight = {None: None, "equal": np.full(200, 2.0), "uneven": rng.uniform(0.5, 2, 200)}[weights]
    ours, stock = np.random.RandomState(5), np.random.RandomState(5)
    for _ in range(3):
        model = DecisionTreeClassifier(random_state=ours).fit(X, y, sample_weight=sample_weight)
        ref = SkDecisionTreeClassifier(random_state=stock).fit(X, y, sample_weight=sample_weight)
        np.testing.assert_array_equal(model.tree_.feature, ref.tree_.feature)
    assert ours.randint(2**31) == stock.randint(2**31)


def test_weighted_fit_records_one_event_under_the_estimators_name(multiclass_data):
    X, y, _ = multiclass_data
    clear_backend_diagnostics()
    DecisionTreeClassifier().fit(X, y, sample_weight=np.linspace(0.5, 2, len(X)))
    assert [(e.estimator, e.operation) for e in get_backend_diagnostics()] == [
        ("DecisionTreeClassifier", "fit")
    ]
