"""The patching contract.

Everything asserted here is a promise the README makes, including the one about
what patching *cannot* do.
"""

from __future__ import annotations

import importlib
import pickle
import subprocess
import sys
import textwrap
import warnings

import numpy as np
import pytest
import sklearn.linear_model
import sklearn.neighbors
import sklearn.svm
from sklearn.exceptions import NotFittedError

import mlxlearn
from mlxlearn.exceptions import MLXLearnFallbackWarning, MLXLearnPatchWarning
from mlxlearn.patching import (
    ESTIMATOR_REGISTRY,
    get_patch_map,
    is_patched,
    patch_names,
    patched_estimators,
)

# ----------------------------------------------------------------------------------
# the locked two-liner
# ----------------------------------------------------------------------------------


def test_locked_two_liner_runs_verbatim():
    """The exact script the refactoring plan locks. It runs in CI too."""
    script = textwrap.dedent(
        """
        from mlxlearn import patch_sklearn
        patch_sklearn()
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stderr


def test_patching_is_quiet_by_default(capsys):
    """A library that prints on import corrupts someone's piped output."""
    mlxlearn.patch_sklearn()
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_verbose_reports_to_stderr(capsys):
    mlxlearn.patch_sklearn(verbose=True)
    assert "mlxlearn" in capsys.readouterr().err


# ----------------------------------------------------------------------------------
# module attribute replacement
# ----------------------------------------------------------------------------------


def test_attribute_access_resolves_to_mlxlearn_after_patching():
    original = sklearn.svm.SVC
    mlxlearn.patch_sklearn()
    assert sklearn.svm.SVC is not original
    assert sklearn.svm.SVC.__module__.startswith("mlxlearn")


def test_import_before_patch_still_sees_the_patched_class():
    """`import sklearn.svm` first, then patch: attribute lookup happens at access."""
    import sklearn.svm as svm_module

    mlxlearn.patch_sklearn()
    assert svm_module.SVC.__module__.startswith("mlxlearn")


def test_symbols_bound_before_patching_cannot_be_rebound():
    """Documented Python semantics, asserted so the docs cannot drift from reality.

    ``from sklearn.svm import SVC`` creates a binding in *this* namespace. Nothing
    mlxlearn does can reach it. The README says the supported pattern is
    patch-first; this is the test that keeps that honest.
    """
    from sklearn.svm import SVC as captured_before

    mlxlearn.patch_sklearn()
    assert not captured_before.__module__.startswith("mlxlearn")
    assert sklearn.svm.SVC.__module__.startswith("mlxlearn")


def test_patch_then_import_gets_the_accelerated_class():
    mlxlearn.patch_sklearn()
    from sklearn.svm import SVC as captured_after

    assert captured_after.__module__.startswith("mlxlearn")


# ----------------------------------------------------------------------------------
# idempotence and reversibility
# ----------------------------------------------------------------------------------


def test_double_patch_is_a_no_op():
    """Crucially, the second patch must not record mlxlearn's class as the original."""
    original = sklearn.svm.SVC
    mlxlearn.patch_sklearn()
    patched = sklearn.svm.SVC
    mlxlearn.patch_sklearn()
    assert sklearn.svm.SVC is patched

    mlxlearn.unpatch_sklearn()
    assert sklearn.svm.SVC is original


def test_unpatch_restores_every_estimator():
    originals = {
        name: getattr(sys.modules[spec["module"]], str(spec["attribute"]))
        for name, spec in get_patch_map().items()
    }
    mlxlearn.patch_sklearn()
    mlxlearn.unpatch_sklearn()
    for name, spec in get_patch_map().items():
        assert getattr(sys.modules[spec["module"]], str(spec["attribute"])) is originals[name]


def test_double_unpatch_is_a_no_op():
    mlxlearn.patch_sklearn()
    mlxlearn.unpatch_sklearn()
    mlxlearn.unpatch_sklearn()
    assert not is_patched()


def test_selective_patching():
    mlxlearn.patch_sklearn("SVC")
    assert sklearn.svm.SVC.__module__.startswith("mlxlearn")
    assert not sklearn.neighbors.KNeighborsClassifier.__module__.startswith("mlxlearn")


def test_patching_one_estimator_patches_only_that_estimator():
    """The ancestor appended five config and parallelism hooks to every request.

    ``patch_sklearn("SVC")`` there also replaced ``sklearn.set_config``, which is
    a surprising amount of global state to change on behalf of one class.
    """
    original_set_config = sklearn.set_config
    mlxlearn.patch_sklearn("SVC")
    assert sklearn.set_config is original_set_config
    assert patched_estimators() == ["sklearn.svm.SVC"]


def test_dotted_and_bare_names_both_resolve():
    mlxlearn.patch_sklearn("sklearn.svm.SVC")
    assert is_patched("SVC")
    assert is_patched("sklearn.svm.SVC")


@pytest.mark.parametrize("action", ["patch", "unpatch"])
def test_unknown_name_raises_in_both_directions(action):
    """Symmetry. The ancestor raised on patch and returned silently on unpatch, so
    a typo left the process patched with nothing to indicate it."""
    call = mlxlearn.patch_sklearn if action == "patch" else mlxlearn.unpatch_sklearn
    with pytest.raises(ValueError, match="no accelerated implementation"):
        call("RandomForestClassifier")


def test_third_party_patch_is_not_clobbered():
    class Impostor:
        pass

    mlxlearn.patch_sklearn("SVC")
    sklearn.svm.SVC = Impostor
    try:
        with pytest.warns(MLXLearnPatchWarning, match="no longer the class mlxlearn installed"):
            mlxlearn.unpatch_sklearn("SVC")
        assert sklearn.svm.SVC is Impostor
    finally:
        # Restore by hand: mlxlearn deliberately refused to.
        import importlib

        importlib.reload(sklearn.svm)


def test_is_patched_uses_identity_not_a_module_string():
    """The ancestor substring-matched its own package name against ``__module__``."""

    class PretendMlxlearn:
        pass

    PretendMlxlearn.__module__ = "mlxlearn.patching._estimators"
    sklearn.svm.SVC = PretendMlxlearn
    try:
        assert not is_patched("SVC")
    finally:
        import importlib

        importlib.reload(sklearn.svm)


# ----------------------------------------------------------------------------------
# registry
# ----------------------------------------------------------------------------------


def test_registry_contains_only_gated_estimators():
    """Nothing gets a registry entry before it passes the gates."""
    assert set(patch_names()) == {
        "sklearn.neighbors.NearestNeighbors",
        "sklearn.neighbors.KNeighborsClassifier",
        "sklearn.neighbors.KNeighborsRegressor",
        "sklearn.neighbors.RadiusNeighborsClassifier",
        "sklearn.neighbors.RadiusNeighborsRegressor",
        "sklearn.linear_model.ElasticNet",
        "sklearn.linear_model.Lasso",
        "sklearn.linear_model.LinearRegression",
        "sklearn.linear_model.LogisticRegression",
        "sklearn.linear_model.Ridge",
        "sklearn.decomposition.PCA",
        "sklearn.svm.SVC",
    }


def test_registry_names_the_release_that_first_patched_each_estimator():
    since = {name.rsplit(".", 1)[1]: entry["since"] for name, entry in get_patch_map().items()}
    first = ["NearestNeighbors", "KNeighborsClassifier", "KNeighborsRegressor", "LogisticRegression", "SVC"]
    assert since == {
        **dict.fromkeys(first, "0.1.0"),
        "PCA": "0.1.2",
        **dict.fromkeys(["RadiusNeighborsClassifier", "RadiusNeighborsRegressor", "LinearRegression"], "0.1.7"),
        **dict.fromkeys(["ElasticNet", "Lasso", "Ridge"], "0.1.9"),
    }


@pytest.mark.parametrize(
    "name", ["SVR", "NuSVR", "NuSVC", "RandomForestClassifier", "ExtraTreesClassifier", "KMeans"]
)
def test_direct_only_and_deferred_estimators_are_not_registered(name):
    """``SVR`` and ``NuSVR`` stay unregistered until they implement the true objective.

    The ancestor patched them with a ridge surrogate, so ``sklearn.svm.SVR`` solved
    a different optimization problem than its name promises.
    """
    assert name not in {n.rsplit(".", 1)[1] for n in patch_names()}


def test_patch_map_reports_state():
    before = get_patch_map()
    assert all(entry["patched"] is False for entry in before.values())
    mlxlearn.patch_sklearn()
    after = get_patch_map()
    assert all(entry["patched"] is True for entry in after.values())
    assert all(entry["original"] is not None for entry in after.values())


# ----------------------------------------------------------------------------------
# patched estimators behave
# ----------------------------------------------------------------------------------


def test_patched_estimator_falls_back_for_capability_mismatch(small_classification_data, recwarn):
    """Layer 2 falls back where Layer 1 raises; the diagnostics record says so."""
    X, y = small_classification_data
    mlxlearn.patch_sklearn()

    model = sklearn.neighbors.KNeighborsClassifier(n_neighbors=3, algorithm="kd_tree").fit(X, y)
    assert model.execution_backend_ == "sklearn"

    event = mlxlearn.get_last_backend_event()
    assert event is not None
    events = [e for e in mlxlearn.get_backend_diagnostics() if e.fallback]
    assert any("algorithm" in e.reason for e in events)


@pytest.mark.parametrize("X", [
    ["ab", "a", "c", "cd", "ba", "d"],
    [[1, 2, 3], [1, 2], [4], [4, 5], [1], [5]],
    [[1.0, 2.0], [2.0, 1.0], [3.0, 4.0], [4.0, 3.0], [1.0, 1.0], [3.0, 3.0]],
], ids=["strings", "ragged", "numbers"])
def test_a_callable_kernel_gets_the_samples_of_the_caller(X, recwarn):
    """scikit-learn hands any sequence to such a kernel, whatever its samples are."""
    mlxlearn.patch_sklearn()
    seen = set()

    def shared(a, b):
        seen.update(map(type, (a, b, a[0], b[0])))
        return np.array([[float(len(set(p) & set(q))) for q in b] for p in a])

    y = [1, 1, 0, 0, 1, 0]
    model = sklearn.svm.SVC(kernel=shared).fit(X, y)
    assert model.predict(X).tolist() == y
    assert seen == {list, type(X[0])}


def test_layer1_raises_where_layer2_falls_back(small_classification_data):
    from mlxlearn.exceptions import UnsupportedParameterError
    from mlxlearn.neighbors import KNeighborsClassifier as StrictKNN

    X, y = small_classification_data
    with pytest.raises(UnsupportedParameterError):
        StrictKNN(n_neighbors=3, algorithm="kd_tree").fit(X, y)


def test_fallback_policy_raise_turns_a_fallback_into_an_error(small_classification_data):
    from mlxlearn.exceptions import CapabilityError

    X, y = small_classification_data
    mlxlearn.patch_sklearn()
    with mlxlearn.config_context(fallback_policy="raise"):
        with pytest.raises(CapabilityError, match="fallback_policy='raise'"):
            sklearn.neighbors.KNeighborsClassifier(n_neighbors=3, algorithm="kd_tree").fit(X, y)


def test_fallback_policy_silent_still_records(small_classification_data):
    X, y = small_classification_data
    mlxlearn.patch_sklearn()
    with mlxlearn.config_context(fallback_policy="silent"):
        sklearn.neighbors.KNeighborsClassifier(n_neighbors=3, algorithm="kd_tree").fit(X, y)
    assert any(e.fallback for e in mlxlearn.get_backend_diagnostics())


def test_fallback_warns_once_per_estimator_and_reason(small_classification_data):
    X, y = small_classification_data
    mlxlearn.patch_sklearn()
    with pytest.warns(mlxlearn.MLXLearnFallbackWarning):
        sklearn.neighbors.KNeighborsClassifier(n_neighbors=3, algorithm="kd_tree").fit(X, y)

    import warnings

    with warnings.catch_warnings(record=True) as second:
        warnings.simplefilter("always")
        sklearn.neighbors.KNeighborsClassifier(n_neighbors=3, algorithm="kd_tree").fit(X, y)
    assert not [w for w in second if issubclass(w.category, mlxlearn.MLXLearnFallbackWarning)]


def test_patched_estimator_pickles(classification_data):
    X, y = classification_data
    mlxlearn.patch_sklearn()
    model = sklearn.neighbors.KNeighborsClassifier(n_neighbors=5).fit(X, y)
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(model.predict(X[:20]), restored.predict(X[:20]))


def test_patched_class_reprs_with_the_sklearn_name():
    mlxlearn.patch_sklearn()
    assert repr(sklearn.svm.SVC()).startswith("SVC(")


def test_instances_survive_unpatching(classification_data):
    """Unpatching changes what a name resolves to, not what existing objects are."""
    X, y = classification_data
    mlxlearn.patch_sklearn()
    model = sklearn.neighbors.KNeighborsClassifier(n_neighbors=5).fit(X, y)
    mlxlearn.unpatch_sklearn()
    assert model.predict(X[:5]).shape == (5,)


def test_isinstance_against_the_sklearn_class_still_holds():
    """Meta-estimators and user code do this; subclassing is what keeps it true."""
    mlxlearn.patch_sklearn()
    model = sklearn.neighbors.KNeighborsClassifier()
    assert isinstance(model, sklearn.neighbors.KNeighborsClassifier)


def test_patched_estimator_works_in_a_pipeline(classification_data):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X, y = classification_data
    mlxlearn.patch_sklearn()
    pipeline = make_pipeline(
        StandardScaler(), sklearn.neighbors.KNeighborsClassifier(n_neighbors=5)
    ).fit(X, y)
    assert pipeline.predict(X[:10]).shape == (10,)


def test_patched_estimator_works_in_grid_search(classification_data):
    from sklearn.model_selection import GridSearchCV

    X, y = classification_data
    mlxlearn.patch_sklearn()
    search = GridSearchCV(
        sklearn.neighbors.KNeighborsClassifier(),
        {"n_neighbors": [3, 5]},
        cv=2,
    ).fit(X[:1500], y[:1500])
    assert search.best_params_["n_neighbors"] in (3, 5)


def test_targeted_linear_patch_loads_only_its_estimator_family():
    import subprocess
    import sys

    subprocess.run([sys.executable, "-c", """
import sys
from mlxlearn import patch_sklearn, unpatch_sklearn
from sklearn import linear_model

originals = linear_model.Lasso, linear_model.ElasticNet
patch_sklearn(["Lasso", "ElasticNet"])
assert all(cls.__module__.startswith("mlxlearn") for cls in (linear_model.Lasso, linear_model.ElasticNet))
assert not {"mlx.core", "mlxlearn.neighbors", "mlxlearn.decomposition", "mlxlearn.svm"} & sys.modules.keys()
unpatch_sklearn(["Lasso", "ElasticNet"])
assert (linear_model.Lasso, linear_model.ElasticNet) == originals
"""], check=True)


def test_patched_linear_classes_resolve_from_the_previous_pickle_module():
    import pickle

    from mlxlearn.patching._linear import ElasticNet, Lasso

    assert pickle.loads(b"cmlxlearn.patching._estimators\nLasso\n.") is Lasso
    assert pickle.loads(b"cmlxlearn.patching._estimators\nElasticNet\n.") is ElasticNet


@pytest.mark.parametrize(
    "name, estimator, tuning",
    [("svm", "SVC", "svc"), ("linear_model", "LogisticRegression", "logreg")],
)
def test_negative_sample_weights_are_left_to_stock(small_classification_data, name, estimator, tuning):
    """The dual of a negatively weighted SVC has an infeasible box, and stock drops such rows."""
    import importlib

    from mlxlearn._common.config import tuning_context

    module = importlib.import_module(f"sklearn.{name}")
    X, y = small_classification_data
    weights = np.ones(len(X))
    weights[::5] = -1.0
    expected = getattr(module, estimator)().fit(X, y, sample_weight=weights).decision_function(X)
    mlxlearn.patch_sklearn(estimator)

    def fit():
        return getattr(module, estimator)().fit(X, y, sample_weight=weights)

    # A small fit is scikit-learn's anyway, so there is nothing to report.
    with warnings.catch_warnings(), mlxlearn.config_context(fallback_policy="raise"):
        warnings.simplefilter("error", mlxlearn.MLXLearnFallbackWarning)
        small = fit()
    with tuning_context(**{f"{tuning}_min_samples": 1, f"{tuning}_min_work": 1}):
        with pytest.warns(mlxlearn.MLXLearnFallbackWarning, match="negative"):
            large = fit()
        with mlxlearn.config_context(fallback_policy="raise"), pytest.raises(
            mlxlearn.CapabilityError, match="negative"
        ):
            fit()
    for model in (small, large):
        assert model.execution_backend_ == "sklearn"
        np.testing.assert_allclose(model.decision_function(X), expected)


@pytest.mark.parametrize(
    "name, params, calls",
    [
        ("linear_model.LogisticRegression", {}, ("predict", "decision_function", "predict_proba")),
        ("linear_model.Ridge", {}, ("predict",)),
        ("linear_model.Lasso", {"alpha": 0.01}, ("predict",)),
        ("decomposition.PCA", {"n_components": 3}, ("transform", "score_samples")),
        ("svm.SVC", {}, ("predict", "decision_function")),
        ("neighbors.KNeighborsClassifier", {}, ("predict", "predict_proba", "kneighbors")),
        ("neighbors.RadiusNeighborsRegressor", {"radius": 9.0}, ("predict", "radius_neighbors")),
    ],
)
def test_attributes_set_by_hand_predict_as_in_stock(small_classification_data, name, params, calls):
    """Loading saved coefficients into a fresh estimator, as federated training does."""
    import importlib

    module_name, estimator = name.split(".")
    module = importlib.import_module(f"sklearn.{module_name}")
    X, y = small_classification_data
    fitted = getattr(module, estimator)(**params).fit(X, y)
    mlxlearn.patch_sklearn(estimator)
    model = getattr(module, estimator)(**params)
    with pytest.raises(NotFittedError):
        getattr(model, calls[0])(X)
    for attribute, value in vars(fitted).items():
        if attribute not in params:
            setattr(model, attribute, value)
    for call in calls:
        actual, expected = getattr(model, call)(X[:20]), getattr(fitted, call)(X[:20])
        if not isinstance(expected, tuple):
            actual, expected = (actual,), (expected,)
        for ours, stock in zip(actual, expected, strict=True):
            for our_row, stock_row in zip(ours, stock, strict=True):
                np.testing.assert_array_equal(our_row, stock_row)


@pytest.mark.parametrize(
    "spec", [spec for spec in ESTIMATOR_REGISTRY if not spec.name.endswith("SVC")], ids=lambda spec: spec.name
)
def test_tables_with_only_sparse_columns(spec):
    """scikit-learn converts such a table, like pandas.get_dummies(sparse=True) gives, to a sparse matrix.

    Only its SVC then fails on it.
    """
    pd = pytest.importorskip("pandas")
    module, name = spec.name.rsplit(".", 1)
    rng = np.random.default_rng(0)
    raw = pd.DataFrame({"a": rng.choice(list("abcdefghijkl"), 900), "b": rng.integers(0, 40, 900).astype(str)})
    table = pd.get_dummies(raw, sparse=True, dtype=float)
    y = table.to_numpy() @ rng.normal(size=table.shape[1])
    y = (y > 0).astype(int) if name.endswith("Classifier") or name == "LogisticRegression" else y
    options = {"radius": 2.0} if name.startswith("Radius") else {}

    def run():
        model = getattr(importlib.import_module(module), name)(**options).fit(table, y)
        if name == "NearestNeighbors":
            return model.kneighbors(table[:30])[0]
        return model.transform(table[:30]) if name == "PCA" else model.predict(table[:30])

    expected = run()
    mlxlearn.patch_sklearn(name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MLXLearnFallbackWarning)
        np.testing.assert_allclose(run(), expected, atol=1e-6)
