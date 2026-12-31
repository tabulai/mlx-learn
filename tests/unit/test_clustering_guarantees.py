"""Guarantees the three clustering estimators share: repeatable fits, exact sums, bounded dispatches."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from mlxlearn.cluster import EMeans, KMeans, OMeans
from mlxlearn.cluster import _k_means as k_means
from mlxlearn.cluster import _orders as orders


@pytest.fixture
def metal():
    import mlx.core as mx

    if not mx.metal.is_available():
        pytest.skip("requires Apple Silicon Metal")
    return mx


def _mixture(n, d, modes, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.normal(size=(modes, d))[rng.integers(0, modes, n)] * 2 + rng.normal(size=(n, d))).astype(np.float32)


# --- Repeatable fits ---------------------------------------------------------

@pytest.mark.gpu
@pytest.mark.parametrize("offset", [0, 1000])
@pytest.mark.parametrize("make", [
    pytest.param(lambda: KMeans(12, random_state=1, max_iter=30), id="KMeans"),
    pytest.param(lambda: KMeans(12, init="random", n_init=3, random_state=1), id="KMeans-random"),
    pytest.param(lambda: EMeans(60, random_state=1, batch_size=1024), id="EMeans"),
    pytest.param(lambda: EMeans(60, random_state=1, batch_size=1024, revival="cost"), id="EMeans-cost"),
    pytest.param(lambda: EMeans(60, random_state=1, batch_size=1024, precision="bfloat16"), id="EMeans-bf16"),
    pytest.param(lambda: EMeans(60, random_state=1, batch_size=1024, spherical=True, revival="cost"),
                 id="EMeans-spherical-cost"),
    pytest.param(lambda: OMeans(200, random_state=1, batch_size=2048), id="OMeans"),
    pytest.param(lambda: OMeans(200, random_state=1, batch_size=2048, revival="cost", max_iter=1.5),
                 id="OMeans-cost"),
])
def test_a_seed_repeats_a_fit_bit_for_bit(metal, make, offset):
    x = _mixture(20_000, 12, 40) + np.float32(offset)
    first, *others = (make().fit(x) for _ in range(4))
    for other in others:
        np.testing.assert_array_equal(other.cluster_centers_, first.cluster_centers_)
        np.testing.assert_array_equal(other.labels_, first.labels_)
        assert other.inertia_ == first.inertia_


@pytest.mark.gpu
@pytest.mark.parametrize("make", [
    pytest.param(lambda: EMeans(8, random_state=1), id="EMeans"),
    pytest.param(lambda: EMeans(8, random_state=1, revival="cost"), id="EMeans-cost"),
    pytest.param(lambda: OMeans(30, random_state=1, revival="cost"), id="OMeans-cost"),
])
@pytest.mark.parametrize("n,d", [(300, 1500), (2_000, 300)])
def test_a_seed_repeats_a_fit_of_wide_rows(metal, make, n, d):
    # Several SIMD groups work on one row or centroid.
    x = _mixture(n, d, 6)
    first, *others = (make().fit(x) for _ in range(3))
    for other in others:
        np.testing.assert_array_equal(other.cluster_centers_, first.cluster_centers_)
        np.testing.assert_array_equal(other.labels_, first.labels_)
        assert other.inertia_ == first.inertia_


# --- Exact sums --------------------------------------------------------------

@pytest.mark.gpu
@pytest.mark.parametrize("n,d,k,kind", [
    (1_000_000, 2, 3, "equal"),       # float32 atomics round equal addends the same way each time
    (300_000, 8, 5, "offset"),
    (70_000, 33, 40, "scales"),       # columns from 1e-20 to 1e15
    (5_000, 130, 700, "scales"),      # too many totals for the memory of a threadgroup
    (1, 3, 2, "offset"),
])
def test_cluster_sums_are_exact_to_one_float32_rounding(metal, n, d, k, kind):
    from mlxlearn._kernels.e_means import batch_stats, statistics_scale

    rng = np.random.default_rng(n + d)
    x = {"equal": lambda: np.full((n, d), 0.1),
         "offset": lambda: 1000 + rng.normal(size=(n, d)),
         "scales": lambda: rng.normal(size=(n, d)) * 10.0 ** rng.integers(-20, 16, d)}[kind]().astype(np.float32)
    labels = rng.integers(0, k, n).astype(np.uint32)
    exact = np.zeros((k, d))
    np.add.at(exact, labels, x.astype(np.float64))
    peak = np.abs(x).max(axis=0)
    bits = min(46, 62 - int(n - 1).bit_length())
    tolerance = 1.001 * 2.0**-24 * np.abs(exact) + n * 2.0**-bits * peak
    data = metal.array(x)
    for scale in (None, statistics_scale(metal.array(peak), n)):
        sums, counts = batch_stats(data, metal.array(labels), k, scale=scale)
        assert (np.abs(np.asarray(sums, np.float64) - exact) <= tolerance).all()
        np.testing.assert_array_equal(np.asarray(counts), np.bincount(labels, minlength=k))


@pytest.mark.gpu
def test_sums_of_shifted_rows_match_the_shifted_oracle(metal):
    from mlxlearn._kernels.e_means import batch_stats

    x = (1000 + np.random.default_rng(3).normal(size=(50_000, 7))).astype(np.float32)
    labels, offset = np.arange(len(x), dtype=np.uint32) % 9, x.mean(axis=0)
    shifted = (x - offset).astype(np.float32).astype(np.float64)
    exact = np.array([shifted[labels == j].sum(axis=0) for j in range(9)])
    sums, _ = batch_stats(metal.array(x), metal.array(labels), 9, offset=metal.array(offset))
    np.testing.assert_allclose(np.asarray(sums), exact, rtol=2.0**-23, atol=1e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("n,d,k", [(200_000, 10, 4), (400, 256, 3), (5_000, 300, 3), (40, 1024, 5), (300, 3001, 70)])
def test_removal_statistics_are_exact(metal, n, d, k):
    from mlxlearn._kernels.e_means import removal_stats

    rng = np.random.default_rng(5)
    centers = rng.normal(size=(k, d)).astype(np.float32)
    axes = rng.normal(size=(k, d))
    axes = (axes / np.linalg.norm(axes, axis=1, keepdims=True)).astype(np.float32)
    labels = rng.integers(0, k, n).astype(np.uint32)
    x = (centers[labels] + rng.normal(size=(n, d))).astype(np.float32)
    margins = rng.random(n).astype(np.float32) * 9
    margins[::1000] = np.inf  # a margin that is not finite adds nothing
    sums, costs = removal_stats(*(metal.array(v) for v in (x, labels, margins, centers, axes)))
    offsets = x.astype(np.float64) - centers[labels]
    projected = offsets * np.einsum("ij,ij->i", offsets, axes[labels])[:, None]
    exact = np.array([projected[labels == j].sum(axis=0) for j in range(k)])
    # Each addend carries a few float32 roundings; their sum must add none.
    np.testing.assert_allclose(np.asarray(sums), exact, rtol=1e-5, atol=1e-6 * np.abs(exact).max())
    finite = np.where(np.isfinite(margins), margins, 0).astype(np.float64)
    np.testing.assert_allclose(np.asarray(costs), np.bincount(labels, finite, k), rtol=2.0**-23)


@pytest.mark.gpu
@pytest.mark.parametrize("n,d,k", [(3_000, 5, 40), (60, 255, 3), (60, 256, 9), (2_000, 300, 700), (16, 1024, 8), (70, 3001, 90)])
def test_updates_read_the_fixed_point_totals(metal, n, d, k):
    """The kernels that read totals give the bits of the two steps they replace, also for empty clusters."""
    from mlxlearn._kernels import e_means as kernels

    rng = np.random.default_rng(n + d)
    draw = lambda *shape: metal.array(rng.normal(size=shape).astype(np.float32))  # noqa: E731
    x, centers, axes, axis = draw(n, d), draw(k, d), draw(k, d), draw(k, d)
    axes = axes / metal.linalg.norm(axes, axis=1, keepdims=True)
    masses, costs = metal.abs(draw(k)), metal.abs(draw(k))
    labels = metal.array(rng.integers(0, k, n).astype(np.uint32))

    def equal(left, right):
        for a, b in zip(left, right, strict=True):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    scale = kernels.statistics_scale(metal.max(metal.abs(x), axis=0), n)
    totals = kernels.batch_totals(x, labels, k, scale)
    sums, counts = kernels.total_values(totals, scale)
    equal([counts, counts], [kernels.total_counts(totals), np.bincount(np.asarray(labels), minlength=k)])
    equal(kernels.ema_totals(centers, masses, totals, scale, 0.3), kernels.ema_update(centers, masses, sums, counts, 0.3))
    added = kernels.add_totals(centers, masses, totals, scale, 0.75)
    for new, old, values in zip(added, (centers, masses), (sums, counts), strict=True):
        old, values = np.asarray(old, np.float64), np.asarray(values, np.float64)
        assert (np.abs(np.asarray(new) - (old + 0.75 * values)) <= 2.0**-23 * (np.abs(old) + np.abs(values))).all()

    scale = kernels.removal_scale(kernels.coordinate_reach(x, centers), n)
    totals = kernels.removal_totals(x, labels, metal.abs(draw(n)), centers, axes, scale)
    equal(kernels.removal_update_totals(axis, costs, totals, scale, axes, 0.3),
          kernels.removal_update(axis, costs, *kernels.total_values(totals, scale, counted=False), axes, 0.3))


@pytest.mark.gpu
@pytest.mark.parametrize("d", [10, 300, 1_100])
def test_long_axes_of_any_scale_keep_their_direction(metal, d):
    # The square of the largest coordinate overflows, wherever that one is.
    from mlxlearn._kernels.e_means import removal_update

    places = np.linspace(0, d - 1, 9).astype(int)
    axis = np.random.default_rng(d).normal(size=(9, d)).astype(np.float32)
    axis[range(9), places] = 1e30
    none = metal.zeros((9, d)), metal.zeros((9,))
    _, _, directions, lengths = removal_update(metal.array(axis), none[1], *none, none[0], 0.0)
    np.testing.assert_allclose(np.asarray(directions), np.eye(d)[places], atol=1e-6)
    np.testing.assert_allclose(np.asarray(lengths), 1e30, rtol=1e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("k", [1, 5, 2_100])
@pytest.mark.parametrize("d", [1, 33, 64, 65, 255, 256, 1023, 1024, 3001])
def test_centers_are_shifted_and_measured_in_one_pass(metal, k, d):
    # One thread, one SIMD group or several of them work on a center.
    from mlxlearn._kernels.e_means import shifted_centers

    rng = np.random.default_rng(d)
    centers, offset = rng.normal(size=(k, d)).astype(np.float32), rng.normal(size=d).astype(np.float32)
    shifted, norms = shifted_centers(metal.array(centers), metal.array(offset))
    np.testing.assert_array_equal(np.asarray(shifted), centers - offset)
    exact = ((centers - offset).astype(np.float64)**2).sum(axis=1)
    np.testing.assert_allclose(np.asarray(norms), exact, rtol=3e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("value, fits", [(-70_000, False), (70_000, False), (-60_000, True), (60_000, True)])
def test_float16_fits_check_both_ends_of_every_feature(metal, value, fits):
    x = _mixture(1_000, 3, 4)
    x[17, 1] = value
    model = EMeans(4, precision="float16", revival="cost", max_iter=1, random_state=0)
    if fits:
        assert np.isfinite(model.fit(x).cluster_centers_).all()
    else:
        with pytest.raises(ValueError, match="float16 range"):
            model.fit(x)


def _exact_lloyd(rows, weights, centers, iterations):
    """Lloyd on distinct integer rows with rational centers and smallest-index ties."""
    centers = [[Fraction(int(v)) for v in center] for center in centers]

    def assign():
        distances = [[sum((int(a) - b) ** 2 for a, b in zip(row, center, strict=True)) for center in centers]
                     for row in rows]
        return [min(range(len(centers)), key=lambda j, row=row: (row[j], j)) for row in distances], distances

    previous = None
    for _ in range(iterations):
        labels, _ = assign()
        if labels == previous:
            break
        for j in range(len(centers)):
            members = [i for i, label in enumerate(labels) if label == j]
            total = sum(int(weights[i]) for i in members)
            centers[j] = [Fraction(sum(int(weights[i]) * int(rows[i][f]) for i in members), total)
                          for f in range(len(rows[0]))]
        previous = labels
    labels, distances = assign()
    return labels, float(sum(int(w) * row[j] for w, row, j in zip(weights, distances, labels, strict=True)))


@pytest.mark.gpu
@pytest.mark.parametrize("seed", range(3))
def test_lloyd_on_binary_rows_matches_exact_arithmetic(metal, seed):
    rng = np.random.default_rng(seed)
    x = (rng.random((100_000, 6)) < .3).astype(np.float32)
    initial = np.unique(x[:100], axis=0)[:4].copy()
    rows, inverse, weights = np.unique(x, axis=0, return_inverse=True, return_counts=True)
    labels, inertia = _exact_lloyd(rows, weights, initial, 3)
    model = KMeans(4, init=initial, n_init=1, max_iter=3, tol=0).fit(x)
    assert model.inertia_ == pytest.approx(inertia, rel=1e-6)
    # Rows at exactly equal distances may go either way after rounding.
    assert np.mean(model.labels_ == np.asarray(labels)[inverse.ravel()]) > .95


# --- Bounded dispatches and memory -------------------------------------------

@pytest.mark.gpu
@pytest.mark.parametrize("work", [40_000, 2**35])
@pytest.mark.parametrize("grid", [4_000, 2**31 - 1])
def test_results_do_not_depend_on_the_dispatch_limits(metal, monkeypatch, work, grid):
    from mlxlearn._kernels import e_means as kernels

    x = _mixture(3_000, 4, 6)
    expected = KMeans(5, random_state=0, max_iter=8).fit(x)
    sizes, original = [], kernels._kernel

    def recording(name):
        kernel = original(name)

        def call(**arguments):
            sizes.append((name, max(arguments["grid"])))
            return kernel(**arguments)
        return call

    monkeypatch.setattr(kernels, "_kernel", recording)
    monkeypatch.setattr(kernels, "_DIRECT_WORK", work)
    monkeypatch.setattr(kernels, "_METAL_GRID_MAX", grid)
    model = KMeans(5, random_state=0, max_iter=8).fit(x)
    np.testing.assert_array_equal(model.labels_, expected.labels_)
    # The float32 sums of separate tiles are added up, which rounds once more.
    np.testing.assert_allclose(model.cluster_centers_, expected.cluster_centers_, rtol=0, atol=2e-6)
    np.testing.assert_array_equal(model.predict(x), expected.labels_)
    searched = [size for name, size in sizes if name.startswith("direct")]
    assert searched and max(searched) <= max(1, work // 20)
    assert max(size for _, size in sizes) <= max(grid, 3_000)


@pytest.mark.gpu
def test_inference_memory_stays_near_the_input(metal, monkeypatch):
    from mlxlearn._kernels import e_means as kernels

    monkeypatch.setattr(kernels, "_scratch_budget", lambda: 2**25)  # that of the smallest Macs
    x = np.random.default_rng(0).normal(size=(400_000, 128)).astype(np.float32)
    model = KMeans(200, init=x[:200].copy(), n_init=1, max_iter=1).fit(x)
    model.predict(x[:1000])
    metal.clear_cache()
    metal.reset_peak_memory()
    start = metal.get_active_memory()
    model.predict(x)
    # The rows, their labels and distances, and two blocks of scores; all scores need 320 MB.
    assert metal.get_peak_memory() - start < x.nbytes + 2**27


# --- Distances to all centers --------------------------------------------------

@pytest.mark.gpu
@pytest.mark.parametrize("d", [1, 3, 4, 17, 700])
@pytest.mark.parametrize("estimator", [KMeans, EMeans, OMeans])
def test_transform_gives_exact_distances_in_tiles_of_any_size(metal, monkeypatch, estimator, d):
    from mlxlearn._kernels import e_means as kernels

    x = _mixture(900, d, 4, seed=d) + np.float32(100)
    model = estimator(6, random_state=0).fit(x)
    whole = model.transform(x)
    exact = np.sqrt(((x[:, None].astype(np.float64) - model.cluster_centers_) ** 2).sum(axis=2))
    np.testing.assert_allclose(whole, exact, rtol=5e-7, atol=1e-30)
    assert whole.dtype == np.float32 and whole.flags.owndata and whole.flags.writeable
    monkeypatch.setattr(kernels, "_DIRECT_WORK", 7 * 6 * d)  # tiles of seven rows
    if estimator is not KMeans:
        model.assignment_batch_size = 7
    np.testing.assert_array_equal(model.transform(x), whole)
    np.testing.assert_array_equal(model.transform(x[:1]), whole[:1])


@pytest.mark.gpu
@pytest.mark.parametrize("d", [129, 136, 300, 1003])
def test_distances_of_few_and_many_wide_rows_are_equally_accurate(metal, d):
    from mlxlearn._kernels.e_means import center_distances

    # Few pairs are summed by 32 threads each, many pairs by one.
    x, centers = _mixture(2_000, d, 5, seed=d), _mixture(7, d, 5, seed=d + 1)
    exact = np.sqrt(((x[:, None].astype(np.float64) - centers) ** 2).sum(axis=2))
    for rows in (1, 3, 2_000):
        distances = np.asarray(center_distances(metal.array(x[:rows]), metal.array(centers)))
        np.testing.assert_allclose(distances, exact[:rows], rtol=5e-7)


@pytest.mark.gpu
def test_e_means_distances_agree_between_differences_and_products(metal):
    x = _mixture(2_000, 90, 30)
    model = EMeans(500, random_state=0).fit(x)
    exact = np.sqrt(((x[:, None].astype(np.float64) - model.cluster_centers_) ** 2).sum(axis=2))
    # Products cancel where a row is a center: the error is that of the squares.
    np.testing.assert_allclose(model.transform(x)**2, exact**2, rtol=1e-5, atol=1e-3)
    np.testing.assert_allclose(model.transform(x[:900]), exact[:900], rtol=5e-7)  # differences


# --- Training steps per submission ---------------------------------------------

@pytest.mark.gpu
@pytest.mark.parametrize("options", [
    {}, {"revival": "cost"}, {"precision": "bfloat16"}, {"max_iter": 2.5, "batch_size": 100}], ids=str)
@pytest.mark.parametrize("module, estimator", [("_e_means", EMeans), ("_o_means", OMeans)])
def test_steps_per_submission_do_not_change_a_fit(metal, monkeypatch, module, estimator, options):
    import importlib

    x = _mixture(5_000, 9, 20, seed=2)
    fits = []
    for steps in (1, 3, 8, 1000):
        monkeypatch.setattr(importlib.import_module(f"mlxlearn.cluster.{module}"), "steps_per_submission",
                            lambda *shape, steps=steps: steps)
        fits.append(estimator(30, random_state=0, **options).fit(x))
    for fit in fits[1:]:
        np.testing.assert_array_equal(fit.cluster_centers_, fits[0].cluster_centers_)
        np.testing.assert_array_equal(fit.labels_, fits[0].labels_)
        assert fit.inertia_ == fits[0].inertia_


# --- Lloyd iterations in flight ----------------------------------------------

@pytest.mark.gpu
@pytest.mark.parametrize("case", ["labels", "tolerance", "max_iter", "empty"])
def test_looking_ahead_does_not_change_a_fit(metal, monkeypatch, case):
    x = _mixture(2_000, 5, 7, seed=4)
    options = {"labels": {"tol": 0}, "tolerance": {"tol": 1e-2}, "max_iter": {"tol": 0, "max_iter": 6},
               "empty": {"tol": 0}}[case]
    initial = x[:9].copy()
    if case == "empty":
        initial[3:6] = 1e4 + np.arange(3)[:, None]  # no row is nearest to these
    models = []
    for work in (0, k_means._LOOKAHEAD_WORK):
        monkeypatch.setattr(k_means, "_LOOKAHEAD_WORK", work)
        models.append(KMeans(9, init=initial, n_init=1, **options).fit(x))
    one, many = models
    np.testing.assert_array_equal(one.cluster_centers_, many.cluster_centers_)
    np.testing.assert_array_equal(one.labels_, many.labels_)
    assert (one.inertia_, one.n_iter_, one.convergence_reason_) == (many.inertia_, many.n_iter_, many.convergence_reason_)
    history = [[{key: value for key, value in step.items() if key != "seconds"} for step in model.iteration_stats_]
               for model in models]
    assert history[0] == history[1] and len(history[0]) == one.n_iter_
    assert one.convergence_reason_ == ("labels" if case == "empty" else case)
    assert (max(step["empty_clusters"] for step in history[0]) > 0) == (case == "empty")


# --- Row orders --------------------------------------------------------------

@pytest.mark.parametrize("n", [*range(1, 18), 31, 32, 33, 255, 256, 257, 1000, 65_536, 65_537, 200_001])
def test_native_row_orders_equal_numpy(n):
    if orders._native_permutation() is None:
        pytest.skip("the native extension is not built")
    for seed in (0, 1, 12345, 2**32 - 1):
        np.testing.assert_array_equal(orders.row_order(seed, n), np.random.RandomState(seed).permutation(n))


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("passes", [1, 2, 5])
def test_pass_orders_draw_one_order_per_seed(monkeypatch, native, passes):
    if not native:
        monkeypatch.setattr(orders, "_native_permutation", lambda: None)
    seeds = [7 * i for i in range(passes)]
    drawn = [np.array(order) for order in orders.pass_orders(seeds, 1000)]
    assert len(drawn) == passes
    for seed, order in zip(seeds, drawn, strict=True):
        assert order.dtype == np.int32
        np.testing.assert_array_equal(order, np.random.RandomState(seed).permutation(1000))


# --- scikit-learn's transformer contract -------------------------------------

@pytest.mark.gpu
@pytest.mark.parametrize("estimator", [KMeans, EMeans, OMeans])
def test_transformed_columns_are_named(metal, estimator):
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    x = _mixture(400, 4, 3)
    model = estimator(3, random_state=0).fit(x)
    names = [f"{estimator.__name__.lower()}{i}" for i in range(3)]
    assert list(model.get_feature_names_out()) == names
    pipeline = make_pipeline(StandardScaler(), estimator(3, random_state=0)).fit(x)
    assert list(pipeline.get_feature_names_out()) == names
    columns = ColumnTransformer([("clusters", estimator(3, random_state=0), [0, 1]), ("rest", "passthrough", [2, 3])])
    assert columns.fit_transform(x).shape == (400, 5)
    assert list(columns.get_feature_names_out())[:3] == [f"clusters__{name}" for name in names]


@pytest.mark.gpu
@pytest.mark.parametrize("estimator", [KMeans, EMeans, OMeans])
def test_set_output_returns_a_frame(metal, estimator):
    pandas = pytest.importorskip("pandas")
    x = _mixture(300, 4, 3)
    frame = estimator(3, random_state=0).set_output(transform="pandas").fit_transform(x)
    assert isinstance(frame, pandas.DataFrame)
    assert list(frame.columns) == [f"{estimator.__name__.lower()}{i}" for i in range(3)]


# --- Duplicates, relocations and restarts --------------------------------------

@pytest.mark.gpu
@pytest.mark.parametrize("levels, k", [(6, 8), (20, 25)])
@pytest.mark.parametrize("seed", range(4))
def test_more_clusters_than_distinct_rows_converge(metal, levels, k, seed):
    """Centroids that share a repeated row once took turns in owning it until ``max_iter``."""
    rng = np.random.default_rng(seed)
    rows = np.eye(levels) if levels == 6 else rng.standard_normal((levels, 8))
    x = rows[rng.integers(0, levels, 3000)].astype(np.float32)
    with pytest.warns(match="distinct clusters"):
        model = KMeans(k, init="random", n_init=1, tol=0, random_state=seed).fit(x)
    assert model.convergence_reason_ == "labels" and model.n_iter_ < 50


@pytest.mark.gpu
@pytest.mark.parametrize("estimator", [EMeans, OMeans])
def test_repeated_rows_do_not_keep_twin_centroids(metal, estimator):
    """There are as many centroids as distinct rows, and each has to find its own.

    Distances from matrix products left some rows without one, 0.035 away in each coordinate on average.
    """
    errors = []
    for seed in range(8):
        rng = np.random.default_rng(seed)
        x = rng.standard_normal((400, 16)).astype(np.float32)[rng.integers(0, 400, 3600)]
        errors.append(-estimator(400, random_state=seed).fit(x).score(x) / x.size)
    assert np.mean(errors) < 0.041


@pytest.mark.gpu
def test_a_relocation_inside_a_look_ahead_round_discards_the_later_steps(metal, monkeypatch):
    late = 0
    for seed in (3, 6, 7, 9, 11, 17):
        rng = np.random.default_rng(seed)
        x = rng.standard_normal((40, 2)).astype(np.float32)
        initial = (rng.standard_normal((12, 2)) * 2).astype(np.float32)
        models = []
        for work in (0, 2**24):
            monkeypatch.setattr(k_means, "_LOOKAHEAD_WORK", work)
            models.append(KMeans(12, init=initial, n_init=1, tol=0).fit(x))
        one, many = models
        late += any(step["empty_clusters"] for step in one.iteration_stats_ if step["iteration"] == 2)
        np.testing.assert_array_equal(one.cluster_centers_, many.cluster_centers_)
        assert one.n_iter_ == many.n_iter_
    assert late  # iteration 2 is the first of a round of two


@pytest.mark.gpu
def test_the_best_restart_is_returned(metal):
    x = np.random.default_rng(0).standard_normal((300, 3)).astype(np.float32)
    ranks = set()
    for seed in range(5):
        model = KMeans(9, init="random", n_init=6, random_state=seed).fit(x)
        inertias = model.fit_result_.restart_inertias
        assert model.inertia_ == min(inertias) and inertias[model.best_restart_] == model.inertia_
        ranks.add(model.best_restart_)
    assert len(ranks) > 1


@pytest.mark.gpu
@pytest.mark.parametrize("estimator", [KMeans, EMeans, OMeans])
@pytest.mark.parametrize("scale", [1.0, 1e6, 1e10])
def test_rows_far_from_all_centers_get_the_nearest_one(metal, estimator, scale):
    """The rounded squared distances of such a row to different centers can be equal."""
    rng = np.random.default_rng(3)
    model = estimator(8, random_state=0).fit(rng.normal(size=(4000, 16)))
    rows = (rng.normal(size=(60, 16)) * scale).astype(np.float32).astype(np.float64)
    centers = model.cluster_centers_.astype(np.float64)
    scores = np.sum(centers**2, axis=1) - 2 * rows @ centers.T  # without |row|^2, which all centers share
    np.testing.assert_array_equal(model.predict(rows), scores.argmin(axis=1))
