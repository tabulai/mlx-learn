"""PCA inputs and uses that ordinary parity data does not reach."""

from __future__ import annotations

import copy
import threading

import numpy as np
import pytest
import scipy.linalg
import scipy.sparse as sp
from sklearn.decomposition import PCA as StockPCA
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mlxlearn._common.config import config_context, tuning_context
from mlxlearn._kernels import pca_input
from mlxlearn._solvers import pca as solver
from mlxlearn.decomposition import PCA
from mlxlearn.exceptions import SparseInputError
from mlxlearn.patching._estimators import PCA as PatchedPCA


def _gpu_model(cls=PCA, **params):
    X = np.random.default_rng(0).standard_normal((3000, 40), dtype=np.float32)
    X = X * np.linspace(3, 1, 40, dtype=np.float32) + 0.5
    with tuning_context(force_backend="mlx"):
        model = cls(4, svd_solver="covariance_eigh", **params).fit(X)
    assert model.execution_backend_ == "mlx"
    return model, X


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(602, 250), (1000, 300), (5000, 40), (60, 20), (20, 60), (700, 700)])
def test_basis_never_calls_the_blocked_householder_routine(shape, dtype, monkeypatch):
    """Accelerate's blocked ``geqrf`` writes past its buffer for some of these shapes."""

    def unsafe(*args, **kwargs):
        raise AssertionError("scipy.linalg.qr must not be used here")

    monkeypatch.setattr(scipy.linalg, "qr", unsafe)
    rng = np.random.default_rng(1)
    Y = rng.standard_normal(shape).astype(dtype)
    Q = solver._orthonormal_basis(Y)
    rank = min(shape)
    eps = np.finfo(dtype).eps
    assert Q.dtype == dtype and Q.shape == (shape[0], rank)
    np.testing.assert_allclose(Q.T @ Q, np.eye(rank), atol=200 * eps)
    np.testing.assert_allclose(Q @ (Q.T @ Y), Y, atol=2000 * eps)


def test_basis_of_nearly_dependent_columns_stays_orthonormal():
    rng = np.random.default_rng(2)
    base = rng.standard_normal((3000, 30))
    Y = np.hstack([base, base + 1e-9 * rng.standard_normal(base.shape)])
    Q = solver._orthonormal_basis(Y)
    np.testing.assert_allclose(Q.T @ Q, np.eye(60), atol=1e-12)
    np.testing.assert_allclose(Q @ (Q.T @ Y), Y, atol=1e-11)


def test_fit_with_many_components_on_a_tall_block(monkeypatch):
    """The default solver once corrupted the heap for this shape.

    scikit-learn's still does, inside Accelerate's ``geqrf``, so it gets another basis here.
    """
    X = np.random.default_rng(3).standard_normal((602, 500))
    model = PCA(240, random_state=0).fit(X)
    monkeypatch.setattr(scipy.linalg, "qr", lambda a, **_: (np.linalg.svd(a, full_matrices=False)[0], None))
    stock = StockPCA(240, random_state=0).fit(X)
    np.testing.assert_allclose(model.explained_variance_, stock.explained_variance_, rtol=1e-9)


def test_statistics_kernel_is_not_specialized_on_the_shape(monkeypatch):
    """A size in the template costs a Metal compilation for every new batch."""
    import mlx.core as mx

    seen = []
    kernel = pca_input._pca_stats_kernel

    def spy(**kwargs):
        seen.append(kwargs.get("template"))
        return kernel(**kwargs)

    monkeypatch.setattr(pca_input, "_pca_stats_kernel", spy)
    rng = np.random.default_rng(4)
    for shape in ((301, 33), (1507, 5), (257, 129)):
        X = rng.standard_normal(shape, dtype=np.float32) + 3
        mean, col_ss, finite = pca_input.pca_stats(mx.array(X))
        np.testing.assert_allclose(np.asarray(mean), X.mean(0, dtype=np.float64), rtol=1e-6)
        np.testing.assert_allclose(
            np.asarray(col_ss), ((X - X.mean(0, dtype=np.float64)) ** 2).sum(0), rtol=1e-5
        )
        assert finite.item()
    assert seen == [None] * 3


def test_statistics_do_not_depend_on_an_outlying_first_row():
    X = np.random.default_rng(5).standard_normal((4000, 24), dtype=np.float32)
    X[0] = 1e4
    exact = X.astype(np.float64)
    variance = exact.var(axis=0, ddof=1)
    with tuning_context(force_backend="mlx"):
        model = PCA(3, svd_solver="randomized", random_state=0).fit(X)
    assert model.execution_backend_ == "mlx"
    np.testing.assert_allclose(model.mean_, exact.mean(axis=0), rtol=1e-5)
    np.testing.assert_allclose(
        model.explained_variance_ratio_.sum(), model.explained_variance_.sum() / variance.sum(), rtol=1e-5
    )


@pytest.mark.usefixtures("pca_gpu_inference")
@pytest.mark.parametrize("cls", [PCA, PatchedPCA])
@pytest.mark.parametrize(
    "edit",
    [
        lambda m: setattr(m, "components_", -m.components_),
        lambda m: m.components_.__imul__(-1),
        lambda m: setattr(m, "components_", m.components_[:2]),
        lambda m: setattr(m, "mean_", np.zeros_like(m.mean_)),
    ],
    ids=["replace", "in-place", "truncate", "mean"],
)
def test_edited_attributes_are_used_after_a_gpu_fit(cls, edit):
    model, X = _gpu_model(cls)
    stock = StockPCA(4)
    for name in ("mean_", "components_", "explained_variance_", "n_features_in_"):
        setattr(stock, name, copy.copy(getattr(model, name)))
    edit(model)
    edit(stock)
    np.testing.assert_allclose(model.transform(X), stock.transform(X), atol=1e-4)
    Z = stock.transform(X)
    np.testing.assert_allclose(model.inverse_transform(Z), stock.inverse_transform(Z), atol=1e-4)


@pytest.mark.parametrize("cls", [PCA, PatchedPCA])
def test_output_containers_are_configurable(cls):
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(np.random.default_rng(6).standard_normal((60, 4)), columns=list("abcd"))
    out = cls(2).set_output(transform="pandas").fit_transform(frame)
    assert list(out.columns) == [f"{cls.__name__.lower()}0", f"{cls.__name__.lower()}1"]
    piped = make_pipeline(StandardScaler(), cls(2)).set_output(transform="pandas").fit_transform(frame)
    assert isinstance(piped, pd.DataFrame)


@pytest.mark.parametrize("cls", [PCA, PatchedPCA])
def test_transform_methods_carry_scikit_learns_output_wrapper(cls):
    for name in ("transform", "fit_transform"):
        assert hasattr(getattr(cls, name), "__wrapped__"), name


def test_small_inference_leaves_the_default_device_alone(monkeypatch):
    """MLX's default device belongs to the process, so a host call must not touch it."""
    import mlx.core as mx

    model, X = _gpu_model(PatchedPCA)
    before = mx.default_device()
    changed = []
    stop = threading.Event()

    def watch():
        while not stop.is_set():
            if mx.default_device() != before:
                changed.append(mx.default_device())
                return

    watcher = threading.Thread(target=watch)
    watcher.start()

    def serve():
        for start in range(200):
            Z = model.transform(X[start : start + 20])
            model.inverse_transform(Z)
            model.score_samples(X[start : start + 20])

    workers = [threading.Thread(target=serve) for _ in range(3)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    stop.set()
    watcher.join()
    assert changed == []
    assert mx.default_device() == before


@pytest.mark.parametrize("solver_name", ["covariance_eigh", "full"])
def test_deterministic_solvers_leave_the_callers_random_state_alone(solver_name):
    X = np.random.default_rng(7).standard_normal((200, 6))
    state = np.random.RandomState(3)
    PCA(2, svd_solver=solver_name, random_state=state).fit(X)
    assert state.randint(2**31) == np.random.RandomState(3).randint(2**31)


def test_scores_beyond_the_rank_of_the_data_are_defined():
    """Some kept variances then lie at the noise level, where stock inverts a singular matrix."""
    rng = np.random.default_rng(8)
    X = (rng.standard_normal((2000, 20)) @ rng.standard_normal((20, 100))).astype(np.float32)
    with tuning_context(force_backend="mlx"):
        model = PCA(30, svd_solver="randomized", random_state=1).fit(X)
    assert not np.all(model.explained_variance_ > model.noise_variance_)
    scores = model.score_samples(X)
    assert scores.shape == (2000,) and not np.isnan(scores).any()


def test_one_sample_randomized_fit_matches_stock():
    X = np.random.default_rng(9).standard_normal((1, 5))
    with np.errstate(all="ignore"):
        model = PCA(1, svd_solver="randomized", random_state=0).fit(X)
        stock = StockPCA(1, svd_solver="randomized", random_state=0).fit(X)
    np.testing.assert_array_equal(model.explained_variance_, stock.explained_variance_)


def test_host_solver_errors_are_not_reported_as_mlx_failures():
    X = np.repeat(np.random.default_rng(12).standard_normal((1, 20)), 2, axis=0)
    with pytest.raises(Exception) as stock, np.errstate(all="ignore"):
        StockPCA(1, svd_solver="arpack", random_state=0).fit(X)
    with pytest.raises(type(stock.value)), np.errstate(all="ignore"):
        PCA(1, svd_solver="arpack", random_state=0).fit(X)


def test_sparse_queries_of_a_gpu_fitted_model():
    patched, X = _gpu_model(PatchedPCA)
    direct, _ = _gpu_model(PCA)
    query = sp.csr_matrix(X[:20])
    np.testing.assert_allclose(patched.transform(query), patched.transform(X[:20]), atol=1e-5)
    with pytest.raises(SparseInputError):
        direct.transform(query)


def _reference_log_likelihood(spectrum, rank, n_samples):
    """The definition scikit-learn uses, one rank at a time."""
    from math import lgamma, log, pi

    n_features = spectrum.shape[0]
    eps = 1e-15
    if spectrum[rank - 1] < eps:
        return -np.inf
    pu = -rank * log(2.0)
    for i in range(1, rank + 1):
        pu += lgamma((n_features - i + 1) / 2.0) - log(pi) * (n_features - i + 1) / 2.0
    pl = -np.sum(np.log(spectrum[:rank])) * n_samples / 2.0
    v = max(eps, np.sum(spectrum[rank:]) / (n_features - rank))
    pv = -np.log(v) * n_samples * (n_features - rank) / 2.0
    m = n_features * rank - rank * (rank + 1.0) / 2.0
    pp = log(2.0 * pi) * (m + rank) / 2.0
    tail = spectrum.copy()
    tail[rank:] = v
    pa = 0.0
    for i in range(rank):
        for j in range(i + 1, n_features):
            term = (spectrum[i] - spectrum[j]) * (1.0 / tail[j] - 1.0 / tail[i])
            pa += log(term if term > eps else eps) + log(n_samples)
    return pu + pl + pv + pp - pa / 2.0 - rank * log(n_samples) / 2.0


@pytest.mark.parametrize("kind", ["distinct", "ties", "zeros", "flat"])
def test_vectorized_likelihood_matches_the_definition(kind):
    rng = np.random.default_rng(10)
    spectrum = np.sort(rng.exponential(size=12))[::-1]
    if kind == "ties":
        spectrum[3:6] = spectrum[3]
        spectrum[8:] = spectrum[8]
    elif kind == "zeros":
        spectrum[9:] = 0.0
    elif kind == "flat":
        spectrum[:] = 1.5
    got = solver._rank_log_likelihoods(spectrum, 500)
    expected = [-np.inf] + [_reference_log_likelihood(spectrum, rank, 500) for rank in range(1, 12)]
    np.testing.assert_allclose(got, expected, rtol=1e-10)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_fit_of_few_components_matches_stock(dtype):
    """Few components use a partial eigensolve; the rest of the spectrum is only summed."""
    rng = np.random.default_rng(11)
    X = (rng.standard_normal((1500, 10)) @ rng.standard_normal((10, 90)) + rng.standard_normal((1500, 90))).astype(dtype)
    few, stock = PCA(4).fit(X), StockPCA(4).fit(X)
    assert few._fit_svd_solver == "covariance_eigh"
    rtol = 2e-4 if dtype == np.float32 else 1e-9
    for name in ("explained_variance_", "explained_variance_ratio_", "singular_values_", "noise_variance_"):
        np.testing.assert_allclose(getattr(few, name), getattr(stock, name), rtol=rtol, err_msg=name)
    np.testing.assert_allclose(few.components_, stock.components_, atol=100 * rtol)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(("d", "repeats", "k"), [(28, 21, 1), (128, 20, 6), (200, 20, 10), (212, 13, 8)])
def test_few_components_of_columns_with_equal_variances(d, repeats, k, dtype):
    # LAPACK's index selection finds too few pairs when the last wanted eigenvalue is a repeated one.
    X = np.eye(d, dtype=dtype)[np.arange(repeats * d) % d]
    model = PCA(n_components=k, svd_solver="covariance_eigh").fit(X)
    assert model.components_.shape == (k, d)
    assert model.transform(X[:3]).shape == (3, k)
    np.testing.assert_allclose(model.components_ @ model.components_.T, np.eye(k), atol=1e-4)
    variance = X.var(axis=0, ddof=1, dtype=np.float64).sum() / (d - 1)
    np.testing.assert_allclose(model.explained_variance_, variance, rtol=1e-4)
    np.testing.assert_allclose(model.noise_variance_, variance * (d - 1 - k) / (d - k), rtol=1e-3)


def _covariances():
    rng = np.random.default_rng(0)
    for n in (16, 57, 130):
        Z = rng.standard_normal((3 * n, n))
        yield np.eye(n)
        yield np.eye(n) - 1 / n
        yield np.zeros((n, n))
        yield np.diag(rng.integers(0, 3, n).astype(float))
        yield Z.T @ Z
        yield Z[:, :3] @ Z[:, :3].T
        yield 1e-30 * Z.T @ Z
        yield 1e30 * Z.T @ Z


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_leading_eigenpairs_match_the_full_decomposition(dtype, monkeypatch):
    eigh = scipy.linalg.eigh

    def checked(*args, **kwargs):
        assert not {"subset_by_index", "subset_by_value"} & set(kwargs), "stebz can write in front of its workspace"
        return eigh(*args, **kwargs)

    monkeypatch.setattr(scipy.linalg, "eigh", checked)
    for gram in _covariances():
        gram = gram.astype(dtype)
        for k in sorted({1, max(1, len(gram) // 16)}):
            w, V, rest = solver._leading_eigh(gram.copy(), k)
            full = np.maximum(np.linalg.eigvalsh(gram.astype(np.float64))[::-1], 0.0)
            top, eps = full[0] or 1.0, 200 * np.finfo(dtype).eps
            assert w.shape == (k,) and V.shape == (len(gram), k)
            np.testing.assert_allclose(w / top, full[:k] / top, atol=eps)
            np.testing.assert_allclose(rest / top, full[k:].sum() / top, atol=len(gram) * eps)
            np.testing.assert_allclose(V.T @ V, np.eye(k), atol=eps)
            np.testing.assert_allclose((gram / top) @ V, V * (w / top), atol=eps)


@pytest.mark.parametrize("failure", ["info", "nan"])
def test_leading_eigenpairs_survive_a_failed_inverse_iteration(failure, monkeypatch):
    functions = scipy.linalg.get_lapack_funcs

    def patched(names, arrays):
        found = dict(zip(names, functions(names, arrays), strict=True))
        stein = found["stein"]
        found["stein"] = lambda *args: (stein(*args)[0], 1) if failure == "info" else (stein(*args)[0] * np.nan, 0)
        return [found[name] for name in names]

    monkeypatch.setattr(scipy.linalg, "get_lapack_funcs", patched)
    Z = np.random.default_rng(0).standard_normal((200, 40))
    w, V, rest = solver._leading_eigh(Z.T @ Z, 2)
    full, basis = np.linalg.eigh(Z.T @ Z)
    np.testing.assert_allclose(w, full[:-3:-1])
    np.testing.assert_allclose(np.abs(np.sum(V * basis[:, :-3:-1], axis=0)), 1.0)
    np.testing.assert_allclose(rest, full[:-2].sum())


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_few_components_of_rank_deficient_data_keep_a_noise_variance(dtype):
    rng = np.random.default_rng(0)
    x = (rng.integers(-3, 4, (1000, 2)) @ rng.integers(-3, 4, (2, 32))).astype(dtype)
    model, reference = PCA(2).fit(x), StockPCA(2).fit(x)
    assert model._fit_svd_solver == reference._fit_svd_solver == "covariance_eigh"
    assert 0 < model.noise_variance_ < 1e-5
    assert np.isfinite(model.score(x)) and np.isfinite(model.get_precision()).all()


def test_mle_of_a_spectrum_out_of_order_by_rounding():
    """Singular values refined one by one: an undefined likelihood once won."""
    for seed in range(20):
        rng = np.random.default_rng(seed)
        spectrum = np.concatenate([[7.0, 4.0, 2.0], 0.1 + 1e-9 * rng.standard_normal(9)])
        assert solver._infer_dimension(spectrum, 500) == solver._infer_dimension(np.sort(spectrum)[::-1], 500)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_the_householder_fallback_asks_for_the_minimal_workspace(monkeypatch, dtype):
    """The blocked path of ``geqrf``, taken with a larger workspace, overruns the heap."""
    asked = []
    real = scipy.linalg.get_lapack_funcs

    def spy(names, arrays):
        found = real(names, arrays)

        def geqrf(a, *args, **kwargs):
            asked.append((args, {key: value for key, value in kwargs.items() if key == "lwork"}))
            return found[0](a, *args, **kwargs)
        return geqrf, found[1]

    monkeypatch.setattr(scipy.linalg, "get_lapack_funcs", spy)
    rng = np.random.default_rng(0)
    y = (rng.standard_normal((600, 5)) @ rng.standard_normal((5, 250))).astype(dtype)  # too ill-conditioned for Cholesky
    solver._orthonormal_basis(y)
    assert asked == [((), {})]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(400, 230), (230, 400)])
def test_arpack_never_reaches_the_blocked_householder_routine(shape, dtype, monkeypatch):
    # svds orthonormalizes with np.linalg.qr, whose blocked LAPACK routine overruns the heap for some shapes.
    qr = np.linalg.qr

    def checked(a, *args, **kwargs):
        assert min(a.shape) <= 128, a.shape
        return qr(a, *args, **kwargs)

    monkeypatch.setattr(np.linalg, "qr", checked)
    X = (np.random.default_rng(0).standard_normal(shape) * np.linspace(3, 1, shape[1])).astype(dtype)
    model = PCA(n_components=200, svd_solver="arpack", random_state=0).fit(X)
    exact = StockPCA(n_components=200, svd_solver="full").fit(X.astype(np.float64))
    tolerance = 1e-4 if dtype == np.float32 else 1e-9
    np.testing.assert_allclose(model.explained_variance_, exact.explained_variance_, rtol=tolerance)
    np.testing.assert_allclose(model.noise_variance_, exact.noise_variance_, rtol=100 * tolerance)
    np.testing.assert_allclose(np.abs(np.sum(model.components_ * exact.components_, axis=1)), 1.0, atol=1e-2)
    np.testing.assert_allclose(model.components_ @ model.components_.T, np.eye(200), atol=10 * tolerance)


@pytest.mark.parametrize("cls", [PCA, PatchedPCA])
@pytest.mark.parametrize("device", ["auto", "cpu"])
@pytest.mark.parametrize("params, damage", [({}, "missing value"), ({}, "no rows"), ({"n_components": 9}, None)])
def test_a_model_whose_only_fit_failed_is_not_fitted(cls, device, params, damage):
    X = np.random.default_rng(0).normal(size=(400, 5))
    bad = X[:0] if damage == "no rows" else X.copy()
    if damage == "missing value":
        bad[3, 2] = np.nan
    model = cls(**params)
    with config_context(device=device):
        with pytest.raises(ValueError):
            model.fit(bad)
        for method in ("transform", "score_samples", "inverse_transform"):
            with pytest.raises(NotFittedError):
                getattr(model, method)(X)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(3000, 5), (3000, 24), (400, 60), (60, 400)])
@pytest.mark.parametrize("solver_name", ["covariance_eigh", "full", "randomized"])
def test_the_memory_order_does_not_change_a_model(solver_name, shape, dtype):
    rng = np.random.default_rng(1)
    X = (rng.normal(size=shape) * np.linspace(4, 1, shape[1]) + 3).astype(dtype)
    wide = np.zeros((shape[0] * 2, shape[1] + 3), dtype)
    wide[::2, 3:] = X
    options = {"n_components": 3, "svd_solver": solver_name, "random_state": 0}
    expected = PCA(**options).fit(X)
    rtol = 1e-3 if dtype == np.float32 else 1e-8
    for other in (np.asfortranarray(X), wide[::2, 3:], X[::-1].copy()[::-1]):
        before = other.copy()
        model = PCA(**options).fit(other)
        np.testing.assert_array_equal(other, before)
        np.testing.assert_allclose(model.explained_variance_, expected.explained_variance_, rtol=rtol)
        np.testing.assert_allclose(np.abs(np.sum(model.components_ * expected.components_, axis=1)), 1, atol=rtol)
        np.testing.assert_allclose(model.transform(other[:50]), expected.transform(X[:50]), atol=30 * rtol)
