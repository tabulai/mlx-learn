// CPU training and inference for the random forest and extra-trees classifiers
// and regressors.
#include "_forest_builder.h"
#include "_forest_fast_cpu.h"
#include "_forest_general.h"
#include "_forest_query.h"
#include <cstdio>
#include <functional>
#include <string>

namespace {
using namespace mlx_forest;

const char* const forest_query_capsule = "mlxlearn.forest.cpu_query";

// Keep scratch storage local to one worker for the duration of a fit.
// A shared cursor balances uneven tree sizes without locking a workspace
// pool for every tree. Each job writes to its own estimator index.
template <class Workspace, class Train>
void parallel_trees(int trees, int workers, double estimated_ns, Train train) {
    const int tasks = std::min(trees, std::max(1, workers));
    const auto count = std::size_t(trees);
    std::atomic<std::size_t> next{0};
    parallel_for(std::size_t(tasks), tasks, estimated_ns, [&](std::size_t) {
        auto t = next.fetch_add(1, std::memory_order_relaxed);
        if (t >= count) return;
        auto ws = std::make_unique<Workspace>();
        do {
            train(*ws, t);
            t = next.fetch_add(1, std::memory_order_relaxed);
        } while (t < count);
    });
}

// Work of building `trees` trees for parallel_for. Nine in ten small fits (30 to 1,000 rows) take between an eighth of it
// and all of it, usually about half.
double forest_ns(std::size_t trees, int rows, int max_features, int max_depth) noexcept {
    const double levels = std::min(double(max_depth), std::log2(double(rows) + 1.));
    return double(trees) * (4e3 + 6. * double(rows) * double(max_features + 1) * levels);
}

// ---------------------------------------------------------------------------
// General engine driver, shared by fit_forest_general and the float-weight
// fits of fit_forest.
// ---------------------------------------------------------------------------

// sklearn sets the absolute minimum leaf mass with np.sum on the full
// float64 weight array, including zeroes. Match NumPy's contiguous pairwise
// reduction (loops_utils.h.src). The splitter itself still sums in row order.
double pairwise_weight_sum(const double* w, int n) noexcept {
    if (n > 128) {
        const int mid = (n / 2) & ~7;
        return pairwise_weight_sum(w, mid) + pairwise_weight_sum(w + mid, n - mid);
    }
    int i = 0;
    double total = 0.;
    if (n >= 8) {
        double lane[8];
        std::copy_n(w, 8, lane);
        for (i = 8; i <= n - 8; i += 8)
            for (int j = 0; j < 8; ++j) lane[j] += w[i + j];
        total = ((lane[0] + lane[1]) + (lane[2] + lane[3])) +
                ((lane[4] + lane[5]) + (lane[6] + lane[7]));
    }
    for (; i < n; ++i) total += w[i];
    return total;
}

double weight_sum(const double* weights, int n, int buffer_size) noexcept {
    if (buffer_size <= 0 || n <= buffer_size) return pairwise_weight_sum(weights, n);
    // NumPy before 2.3 reduces one buffer at a time, then sums those totals.
    double total = 0.;
    while (n > 0) {
        const int count = std::min(n, buffer_size);
        total += pairwise_weight_sum(weights, count);
        weights += count;
        n -= count;
    }
    return total;
}

struct GeneralFit {
    general::Params params;
    // The absolute minimum leaf weight depends on each tree's sample.
    double min_weight_fraction_leaf = 0.;
    int weight_sum_buffer = 0;
    bool seed_is_splitter = false;
};

void run_general_trees(const general::Dataset& ds, const general::Criterion& crit, const general::WeightPlan& wp,
                       const GeneralFit& gf, const std::int32_t* seed_ptr, int n_estimators, int workers,
                       std::vector<general::GenTree>& trees) {
    // k * ln k for every integer class weight a tree can hold, for exact
    // entropy candidate screening (skipped above 4M, where it costs more
    // memory than it saves).
    std::vector<double> xlogx;
    if (ds.criterion == general::kEntropy && !ds.random_splitter) {
        double max_total = wp.bootstrap ? double(wp.n_boot) : double(wp.n);
        if (!wp.bootstrap && wp.sw) {
            max_total = 0.;
            for (int i = 0; i < wp.n; ++i) max_total += wp.sw[i];
        }
        if (wp.scaled) {
            max_total *= *std::max_element(wp.sw, wp.sw + wp.n);
        }
        if (max_total < double(1 << 22)) {
            xlogx.resize(std::size_t(max_total) + 2u);
            xlogx[0] = 0.;
            for (std::size_t k = 1; k < xlogx.size(); ++k) xlogx[k] = double(k) * std::log(double(k));
        }
    }

    // Only scaled or class-balanced draws can change the total between trees.
    const double fraction = gf.min_weight_fraction_leaf;
    const bool sum_draws = fraction > 0. && wp.bootstrap && (wp.scaled || wp.balanced_subsample);
    double total = wp.bootstrap ? wp.n_boot : wp.n;
    if (fraction > 0. && !wp.bootstrap && wp.sw) total = weight_sum(wp.sw, wp.n, gf.weight_sum_buffer);

    trees.resize(std::size_t(n_estimators));
    const int tree_workers = (n_estimators == 1) ? workers : 1;
    const double est_ns = forest_ns(std::size_t(n_estimators), ds.n, gf.params.max_features, gf.params.max_depth);
    parallel_trees<general::Workspace>(n_estimators, workers, est_ns, [&](auto& ws, std::size_t ti) {
        const std::uint32_t tseed = std::uint32_t(seed_ptr[ti]);
        if (ds.grouped_rows.empty()) general::tree_weights(ds, wp, tseed, ws);
        auto params = gf.params;
        const double leaf_weight_total = sum_draws
            ? weight_sum(ws.weights.data(), wp.n, gf.weight_sum_buffer) : total;
        params.min_weight_leaf = fraction * leaf_weight_total;
        general::Builder builder(ds, crit, params, ws, xlogx.empty() ? nullptr : xlogx.data(), xlogx.size(), tree_workers);
        const unsigned seed = gf.seed_is_splitter ? tseed : derive_splitter_seed(tseed);
        // Keep the vector sizes private while appending nodes. Adjacent
        // output slots can share a cache line across tree workers.
        general::GenTree tree;
        builder.build(ws.weights.data(), seed, tree);
        trees[ti] = std::move(tree);
    });
}

inline general::Criterion general_criterion(const general::Dataset& ds) {
    general::Criterion crit;
    crit.outputs = ds.outputs;
    crit.kt = ds.kt;
    crit.criterion = ds.criterion;
    crit.k_of = ds.k_of.data();
    crit.k_off = ds.k_off.data();
    crit.inv_ln2_div = std::log(2.0);
    return crit;
}

// Gini fits with fractional weights (sample or class weights without bootstrap,
// and "balanced_subsample") train on the general engine: its faithful-order
// mode keeps scikit-learn's sample order, so class sums round exactly as
// scikit-learn's do and near-tied splits resolve the same way.
void fit_float_weight_forest(const float* x, int n, int d, const Index* y, int classes,
                             const ForestParams& bp, double min_weight_fraction_leaf, const std::int32_t* seed_ptr,
                             int n_estimators, const double* cdf, const double* sw, int workers, int faithful, bool scaled,
                             bool legacy_splitter, bool legacy_zero_tolerance, int weight_sum_buffer,
                             std::vector<BuiltTree>& out) {
    // The specialized engines reject nonfinite coordinates; the caller routes
    // NaN to fit_forest_general on that error.
    const int row_tiles = (n + 255) / 256;
    std::atomic<bool> nonfinite{false};
    parallel_for(std::size_t(row_tiles), workers, double(n) * double(d) * .3, [&](std::size_t t) {
        const std::size_t a = t * 256u * std::size_t(d);
        const std::size_t b = std::min(std::size_t(n), (t + 1u) * 256u) * std::size_t(d);
        bool bad = false;
        for (std::size_t i = a; i < b; ++i) bad |= !std::isfinite(x[i]);
        if (bad) nonfinite.store(true, std::memory_order_relaxed);
    });
    if (nonfinite.load()) throw InputError("training features must be finite");

    general::Dataset ds;
    ds.legacy_zero_tolerance = legacy_zero_tolerance;
    ds.n = n;
    ds.d = d;
    ds.outputs = 1;
    ds.criterion = general::kGini;
    ds.k_of.assign(1u, classes);
    ds.k_off.assign(1u, 0);
    ds.kt = classes;
    ds.max_k = classes;
    ds.lab.assign(y, y + n);
    general::build_dense(ds, x, workers);
    const general::Criterion crit = general_criterion(ds);

    general::WeightPlan wp;
    wp.n = n;
    wp.bootstrap = bp.bootstrap;
    wp.n_boot = bp.n_samples_bootstrap;
    wp.balanced_subsample = bp.bootstrap && bp.balanced_subsample != 0;
    wp.cdf = cdf;
    wp.sw = sw;
    wp.scaled = scaled;

    GeneralFit gf;
    gf.params.max_depth = bp.max_depth;
    gf.params.min_split = bp.min_split;
    gf.params.min_leaf = bp.min_leaf;
    gf.params.max_features = bp.max_features;
    gf.params.min_decrease = bp.min_decrease;
    gf.params.faithful = faithful;
    gf.params.legacy_splitter = legacy_splitter;
    gf.min_weight_fraction_leaf = min_weight_fraction_leaf;
    gf.weight_sum_buffer = weight_sum_buffer;

    std::vector<general::GenTree> trees;
    run_general_trees(ds, crit, wp, gf, seed_ptr, n_estimators, workers, trees);
    out.resize(std::size_t(n_estimators));
    for (int i = 0; i < n_estimators; ++i) {
        general::GenTree& gt = trees[std::size_t(i)];
        BuiltTree& bt = out[std::size_t(i)];
        bt.nodes = std::move(gt.nodes);
        bt.counts_i32.clear();
        bt.counts_f64 = std::move(gt.counts);
        bt.weighted_f64 = true;
        bt.depth = gt.depth;
    }
}

struct CompactWorkspace {
    FastCpuWS dfs;
    RawVector<CompactSample> bank0, bank1;
    RawVector<std::int32_t> counts;
    IntTreeWorkspace overflow;
};

// Byte-valued data and exactly binned floats share the same tree builder.
// A draw count wider than 8 bits needs the full integer dataset. If only
// bytes are available, decline so the caller can invoke the right splitter.
bool fit_compact_trees(const FastDsView& ds, const ForestDataset* fallback,
                       const Index* y, const ForestParams& params, const BootstrapWeights& weights,
                       const std::int32_t* seeds, int workers, bool random_splitter,
                       const CompactSample* root_samples, const FastFrame& root,
                       std::vector<BuiltTree>& trees) {
    const int n = ds.rows;
    FastModTable fm;
    fm.init(ds.features);
    std::atomic<bool> overflow{false};
    const double work = forest_ns(trees.size(), n, params.max_features, params.max_depth);
    parallel_trees<CompactWorkspace>(int(trees.size()), workers, work, [&](auto& ws, std::size_t t) {
        if (overflow.load(std::memory_order_relaxed)) return;
        const auto tree_seed = std::uint32_t(seeds[t]);
        const unsigned seed = derive_splitter_seed(tree_seed);
        ws.bank0.resize(n);
        ws.bank1.resize(n);
        FastFrame frame = root;
        int max_w = 1;
        if (params.bootstrap) {
            ws.counts.resize(n);
            generate_bootstrap_counts(tree_seed, n, params.n_samples_bootstrap, weights.cdf_ptr(),
                                      ws.counts.data(), weights.mult_ptr());
            max_w = init_compact_root(n, ds.classes, y, ws.counts.data(), ws.bank0.data(),
                                      frame.cw, frame.total_w, frame.size);
        } else {
            std::copy_n(root_samples, n, ws.bank0.data());
        }
        auto& out = trees[t];
        if (max_w <= 255) {
            build_compact_tree(ds, fm, params, max_w, frame, ws.bank0.data(), ws.bank1.data(),
                               seed, ws.dfs, out, random_splitter);
        } else if (fallback) {
            build_tree_int(*fallback, y, ws.counts.data(), params, seed, ws.overflow, out);
        } else {
            overflow.store(true, std::memory_order_relaxed);
            return;
        }
        if (weights.scale_counts()) out.scale_counts(weights.constant);
    });
    return !overflow.load(std::memory_order_relaxed);
}

struct IntegerWorkspace {
    IntTreeWorkspace integer;
    RawVector<std::int32_t> counts;
};

// RandomForest fallback for continuous features, larger datasets, and
// constraints unsupported by the compact histogram builder. Declines a forest
// in which a class index and a draw count cannot share a 32-bit sample word.
bool fit_integer_trees(const ForestDataset& ds, const Index* y, const ForestParams& base,
                       const BootstrapWeights& weights, double min_weight_fraction_leaf,
                       const std::int32_t* seeds, int workers, std::vector<BuiltTree>& trees) {
    const int n = ds.rows;
    const unsigned class_bits = bit_width_u32(std::uint32_t(ds.classes - 1));
    const double work = forest_ns(trees.size(), n, base.max_features, base.max_depth);
    std::atomic<bool> declined{false};
    parallel_trees<IntegerWorkspace>(int(trees.size()), workers, work, [&](auto& ws, std::size_t t) {
        const auto tree_seed = std::uint32_t(seeds[t]);
        const unsigned seed = derive_splitter_seed(tree_seed);
        auto params = base;
        std::int64_t total = n;
        std::int32_t max_w = 1;
        const std::int32_t* counts = nullptr;
        if (base.bootstrap) {
            ws.counts.resize(n);
            generate_bootstrap_counts(tree_seed, n, base.n_samples_bootstrap, weights.cdf_ptr(),
                                      ws.counts.data(), weights.mult_ptr());
            counts = ws.counts.data();
            total = 0;
            for (int i = 0; i < n; ++i) {
                total += counts[i];
                max_w = std::max(max_w, counts[i]);
            }
        }
        const unsigned weight_bits = bit_width_u32(std::uint32_t(max_w));
        if (weight_bits + class_bits > 32u || total > INT32_MAX) {
            declined.store(true, std::memory_order_relaxed);
            return;
        }
        params.min_weight_leaf = min_weight_fraction_leaf * double(total);
        build_tree_int(ds, y, counts, params, seed, ws.integer, trees[t]);
        if (weights.scale_counts()) trees[t].scale_counts(weights.constant);
    });
    return !declined.load(std::memory_order_relaxed);
}

bool fit_dense_trees(const float* x, int n, int d, const Index* y, int classes,
                     const ForestParams& params, const BootstrapWeights& weights,
                     double min_weight_fraction_leaf, const std::int32_t* seeds,
                     int workers, bool random_splitter, bool legacy_zero_tolerance,
                     std::vector<BuiltTree>& trees) {
    // The compact builder stores each feature index in a uint16, including
    // when the byte precheck declines and we bin arbitrary floats instead.
    const bool compact = n >= 64 && n <= 65535 && d <= 65536 && classes >= 2 && classes <= 12 &&
                         params.min_leaf == 1 && min_weight_fraction_leaf == 0. &&
                         params.min_decrease == 0. && weights.total_bound <= 65535 &&
                         std::size_t(n) * d <= (128u << 20);
    FastFrame root{0, 0, 0, 0, -1, false, 0, 0, {}};
    RawVector<CompactSample> samples;
    RawVector<std::uint16_t> row_order;
    if (compact && !params.bootstrap) {
        samples.resize(n);
        if (random_splitter && d <= 2048) {
            row_order.resize(n);
            group_compact_root(n, classes, y, root.cw, row_order.data(), samples.data());
            root.size = n;
            root.total_w = n;
        } else {
            init_compact_root(n, classes, y, nullptr, samples.data(), root.cw, root.total_w, root.size);
        }
    }

    if (compact && d <= 2048) {
        FastU8CpuDataset bytes;
        const auto* order = row_order.empty() ? nullptr : row_order.data();
        if (bytes.build(x, n, d, workers, false, order)) {
            auto view = bytes.view(n, d, classes);
            view.grouped_rows = order != nullptr;
            if (fit_compact_trees(view, nullptr, y, params, weights, seeds, workers,
                                  random_splitter, samples.data(), root, trees)) return true;
        }
    }
    // ExtraTrees must fall back to the general random splitter.
    if (random_splitter) return false;

    ForestDataset ds;
    if (legacy_zero_tolerance) ds.tolerance = 0.f;
    ds.build(x, n, d, classes, workers, n >= 64);
    bool exact = compact && ds.use_binning && !ds.has_quantile_features;
    for (int f = 0; exact && f < d; ++f)
        exact = ds.kind[f] == FeatKind::Constant || ds.exact_sep[f] != 0u;
    if (exact) {
        RawVector<std::uint8_t> rows(std::size_t(n) * d);
        build_qrow_blocked(ds.qbin.data(), rows.data(), n, d, workers);
        FastDsView view;
        view.rows = n;
        view.features = d;
        view.classes = classes;
        view.qcol = ds.qbin.data();
        view.qrow = rows.data();
        view.bmin = ds.bin_min.data();
        view.kind = reinterpret_cast<const std::uint8_t*>(ds.kind.data());
        view.very_sparse = ds.very_sparse.data();
        view.csc_nnz = ds.csc_nnz.data();
        view.csc_off = ds.csc_off.data();
        view.csc_data = ds.has_csc ? ds.csc_data.data() : nullptr;
        view.has_csc = ds.has_csc;
        return fit_compact_trees(view, &ds, y, params, weights, seeds, workers, false,
                                 samples.data(), root, trees);
    }
    return fit_integer_trees(ds, y, params, weights, min_weight_fraction_leaf, seeds, workers, trees);
}

// ---------------------------------------------------------------------------
// Training entry point: fit_forest
// ---------------------------------------------------------------------------

PyObject* fit_forest(PyObject*, PyObject* args) {
    PyObject *x_obj, *y_obj, *seeds_obj, *sw_obj;
    int classes, n_estimators, max_depth, min_split, min_leaf, max_features;
    double min_weight_fraction_leaf, min_decrease;
    int bootstrap, n_samples_bootstrap, balanced_subsample, n_threads;
    int faithful = 0, draw_by_weight = 1, random_splitter = 0, legacy_zero_tolerance = 0;

    int weight_sum_buffer = 0;
    if (!PyArg_ParseTuple(args, "OOiiiiiiddpiOOpi|ipppi",
                          &x_obj, &y_obj, &classes, &n_estimators,
                          &max_depth, &min_split, &min_leaf, &max_features,
                          &min_weight_fraction_leaf, &min_decrease,
                          &bootstrap, &n_samples_bootstrap,
                          &seeds_obj, &sw_obj, &balanced_subsample, &n_threads, &faithful, &draw_by_weight,
                          &random_splitter, &legacy_zero_tolerance, &weight_sum_buffer)) {
        return nullptr;
    }

    Buffer x, y, seeds;
    if (!get_buffer(x_obj, x, false, "X", DType::f32, 2) ||
        !get_buffer(y_obj, y, false, "y", DType::i32, 1) ||
        !get_buffer(seeds_obj, seeds, false, "tree_seeds", DType::i32, 1)) {
        return nullptr;
    }

    Buffer sw;
    const bool has_sw = (sw_obj != Py_None);
    if (has_sw && !get_buffer(sw_obj, sw, false, "sample_weight", DType::f64, 1)) {
        return nullptr;
    }

    const int n = int(x.dim(0));
    const int d = int(x.dim(1));
    if (n <= 0 || x.dim(0) > INT_MAX || d <= 0 || x.dim(1) > INT_MAX ||
        y.dim(0) != x.dim(0) || classes < 1 || classes > n ||
        n_estimators < 1 || seeds.dim(0) != n_estimators ||
        max_depth < 0 || min_split < 2 || min_leaf < 1 ||
        max_features < 1 || max_features > d ||
        !(min_weight_fraction_leaf >= 0. && min_weight_fraction_leaf <= 0.5) ||
        !(min_decrease >= 0.) ||
        (has_sw && sw.dim(0) != x.dim(0)) ||
        (bootstrap && n_samples_bootstrap < 1)) {
        PyErr_SetString(PyExc_ValueError, "invalid random forest dimensions or parameters");
        return nullptr;
    }

    const int workers = thread_limit(n_threads);

    ForestParams base_params{};
    base_params.max_depth = max_depth;
    base_params.min_split = min_split;
    base_params.min_leaf = min_leaf;
    base_params.max_features = max_features;
    base_params.min_decrease = min_decrease;
    base_params.bootstrap = (bootstrap != 0);
    base_params.n_samples_bootstrap = n_samples_bootstrap;
    base_params.balanced_subsample = (balanced_subsample != 0 && bootstrap != 0) ? 1 : 0;

    // A declined ExtraTrees fit must go to the general random splitter,
    // never to the best-threshold fallbacks below.
    if (random_splitter && (has_sw || balanced_subsample || faithful)) Py_RETURN_NONE;
    bool declined = false;
    std::vector<BuiltTree> trees(static_cast<std::size_t>(n_estimators));
    std::exception_ptr error;

    Py_BEGIN_ALLOW_THREADS
    try {
        const Index* y_ptr = y.data<const Index>();
        for (int i = 0; i < n; ++i) {
            if (y_ptr[i] < 0 || y_ptr[i] >= classes) throw InputError("invalid class index");
        }

        const auto* sw_ptr = has_sw ? sw.data<const double>() : nullptr;
        const auto* seed_ptr = seeds.data<const std::int32_t>();
        const BootstrapWeights weights(bootstrap, sw_ptr, n, n_samples_bootstrap, draw_by_weight);
        if (!weights.integer() || base_params.balanced_subsample) {
            fit_float_weight_forest(x.data<const float>(), n, d, y_ptr, classes, base_params,
                                    min_weight_fraction_leaf, seed_ptr, n_estimators, weights.cdf_ptr(),
                                    sw_ptr, workers, faithful, weights.scaled, !draw_by_weight,
                                    legacy_zero_tolerance, weight_sum_buffer, trees);
        } else {
            declined = !fit_dense_trees(x.data<const float>(), n, d, y_ptr, classes, base_params,
                                        weights, min_weight_fraction_leaf, seed_ptr, workers,
                                        random_splitter, legacy_zero_tolerance, trees);
        }
    } catch (...) {
        error = std::current_exception();
    }
    Py_END_ALLOW_THREADS

    if (error) return raise_exception(error);

    if (declined) Py_RETURN_NONE;
    return pack_trees_to_python(trees, n_estimators, workers);
}


// ---------------------------------------------------------------------------
// General entry point: random thresholds, entropy, missing values, sparse CSC and multi-output.
// ---------------------------------------------------------------------------

PyObject* fit_forest_general(PyObject*, PyObject* args) {
    PyObject *x_obj, *data_obj, *idx_obj, *ptr_obj, *y_obj, *k_obj, *seeds_obj, *sw_obj;
    int n_rows, n_features, criterion, n_estimators, max_depth, min_split, min_leaf, max_features;
    double min_weight_fraction_leaf, min_decrease;
    int bootstrap, n_samples_bootstrap, balanced_subsample, n_threads;
    int legacy_splitter = 0, scaled_f32 = 0;
    int faithful = 0, draw_by_weight = 1;
    int random_splitter = 0, legacy_zero_tolerance = 0, seed_is_splitter = 0;
    int weight_sum_buffer = 0;
    int order_free = 0;
    int exact_parity = 1;
    if (!PyArg_ParseTuple(args, "OOOOiiOOiiiiiiddpiOOpi|pipppppipp", &x_obj, &data_obj, &idx_obj, &ptr_obj,
                          &n_rows, &n_features, &y_obj, &k_obj, &criterion, &n_estimators,
                          &max_depth, &min_split, &min_leaf, &max_features,
                          &min_weight_fraction_leaf, &min_decrease, &bootstrap,
                          &n_samples_bootstrap, &seeds_obj, &sw_obj, &balanced_subsample,
                          &n_threads, &legacy_splitter, &faithful, &draw_by_weight, &scaled_f32,
                          &random_splitter, &legacy_zero_tolerance, &seed_is_splitter, &weight_sum_buffer,
                          &order_free, &exact_parity)) {
        return nullptr;
    }
    const bool sparse = (x_obj == Py_None);
    Buffer x, sp_data, sp_idx, sp_ptr, y, kbuf, seeds, sw;
    if (sparse) {
        if (!get_buffer(data_obj, sp_data, false, "X.data", DType::f32, 1) ||
            !get_buffer(idx_obj, sp_idx, false, "X.indices", DType::i32, 1) ||
            !get_buffer(ptr_obj, sp_ptr, false, "X.indptr", DType::i64, 1)) {
            return nullptr;
        }
    } else if (!get_buffer(x_obj, x, false, "X", DType::f32, 2)) {
        return nullptr;
    }
    // Regression takes float64 targets and no class counts.
    const bool regression = criterion == general::kMSE;
    if (!get_buffer(y_obj, y, false, "y", regression ? DType::f64 : DType::i32, 2) ||
        (!regression && !get_buffer(k_obj, kbuf, false, "n_classes", DType::i32, 1)) ||
        !get_buffer(seeds_obj, seeds, false, "tree_seeds", DType::i32, 1)) {
        return nullptr;
    }
    const bool has_sw = (sw_obj != Py_None);
    if (has_sw && !get_buffer(sw_obj, sw, false, "sample_weight", DType::f64, 1)) return nullptr;

    const int outputs = int(y.dim(1));
    bool ok = n_rows > 0 && n_features > 0 && y.dim(0) == n_rows && y.dim(1) == outputs && outputs >= 1 &&
              (regression || kbuf.dim(0) == outputs) && n_estimators >= 1 && seeds.dim(0) == n_estimators &&
              // Class balancing reads class labels, which regression does not have.
              !(regression && balanced_subsample) &&
              criterion >= 0 && criterion <= general::kMSE && max_depth >= 0 && min_split >= 2 && min_leaf >= 1 &&
              max_features >= 1 && max_features <= n_features &&
              min_weight_fraction_leaf >= 0. && min_weight_fraction_leaf <= 0.5 && min_decrease >= 0. &&
              (!has_sw || sw.dim(0) == n_rows) && (!bootstrap || n_samples_bootstrap >= 1);
    if (ok && sparse) {
        ok = sp_ptr.dim(0) == Py_ssize_t(n_features) + 1 && sp_data.dim(0) == sp_idx.dim(0);
    } else if (ok) {
        ok = x.dim(0) == n_rows && x.dim(1) == n_features;
    }
    if (!ok) {
        PyErr_SetString(PyExc_ValueError, "invalid random forest dimensions or parameters");
        return nullptr;
    }

    const int workers = thread_limit(n_threads);

    general::Dataset ds;
    ds.n = n_rows;
    ds.d = n_features;
    ds.outputs = outputs;
    ds.criterion = criterion;
    ds.sparse = sparse;
    ds.random_splitter = random_splitter != 0;
    ds.legacy_zero_tolerance = legacy_zero_tolerance != 0;
    // The caller sets order_free for regression whose sums are all exact, and
    // for every regression fit under mlxlearn's exact_parity=False.
    ds.order_free = regression && order_free != 0;
    ds.exact_parity = exact_parity != 0;
    ds.fm.init(std::max(n_features, 2));
    FastU8CpuDataset byte_data;
    std::vector<general::GenTree> trees(static_cast<std::size_t>(n_estimators));
    std::exception_ptr error;

    Py_BEGIN_ALLOW_THREADS
    try {
        ds.k_of.resize(std::size_t(outputs));
        ds.k_off.resize(std::size_t(outputs));
        if (regression) {
            // One sum per output, stored where a class count would be.
            for (int o = 0; o < outputs; ++o) {
                ds.k_of[std::size_t(o)] = 1;
                ds.k_off[std::size_t(o)] = o;
            }
            ds.kt = outputs;
            ds.max_k = 1;
            ds.target = y.data<const double>();
            if (ds.exact_parity) {
                const std::size_t n_tot = std::size_t(n_rows) * std::size_t(outputs);
                double mx = 0., sq = 0.;
                for (std::size_t i = 0; i < n_tot; ++i) {
                    const double a = std::abs(ds.target[i]);
                    if (!(a <= mx)) mx = a;
                    sq += a * a;
                }
                ds.y_max_abs = mx;
                ds.target_unit = std::min(1., sq / double(n_tot));
            }
        } else {
            const std::int32_t* kp = kbuf.data<const std::int32_t>();
            for (int o = 0; o < outputs; ++o) {
                if (kp[o] < 1 || kp[o] > n_rows || kp[o] > std::numeric_limits<int>::max() - ds.kt)
                    throw InputError("invalid class count");
                ds.k_of[std::size_t(o)] = kp[o];
                ds.k_off[std::size_t(o)] = ds.kt;
                ds.kt += kp[o];
                ds.max_k = std::max(ds.max_k, int(kp[o]));
            }
            const std::int32_t* yp = y.data<const std::int32_t>();
            ds.lab.resize(std::size_t(n_rows) * std::size_t(outputs));
            for (std::size_t i = 0; i < ds.lab.size(); ++i) {
                const int o = int(i % std::size_t(outputs));
                if (yp[i] < 0 || yp[i] >= kp[o]) throw InputError("invalid class index");
                ds.lab[i] = ds.k_off[std::size_t(o)] + yp[i];
            }
        }
        if (sparse) {
            ds.sp_data = sp_data.data<const float>();
            ds.sp_idx = sp_idx.data<const std::int32_t>();
            ds.sp_ptr = sp_ptr.data<const std::int64_t>();
            const std::int64_t nnz = ds.sp_ptr[n_features];
            if (ds.sp_ptr[0] != 0 || nnz != std::int64_t(sp_data.dim(0))) throw InputError("invalid CSC matrix");
            for (int f = 0; f < n_features; ++f) {
                const std::int64_t a = ds.sp_ptr[f], b = ds.sp_ptr[f + 1];
                if (b < a || b > nnz) throw InputError("invalid CSC matrix");
                for (std::int64_t k = a; k < b; ++k) {
                    const std::int32_t r = ds.sp_idx[k];
                    if (r < 0 || r >= n_rows || (k > a && r <= ds.sp_idx[k - 1]))
                        throw InputError("CSC indices must be sorted, unique and in range");
                    if (!std::isfinite(ds.sp_data[k])) throw InputError("Input X contains NaN or infinity.");
                }
            }
            // Where sample order does not matter (classifiers and order-free regression),
            // build value-sorted columns and CSR copy for non-mutating O(nnz) search.
            const bool sparse_order_free = regression && ds.order_free && faithful <= 0;
            if ((!ds.random_splitter && !regression) || sparse_order_free) {
                general::build_sparse(ds, workers);
                if (sparse_order_free && !bootstrap && !has_sw && ds.sp_all_coded && ds.approx_order() &&
                    outputs == 1) {
                    general::build_sp_root_slab(ds);
                }
            }
            // Otherwise a row-major copy, from which each node's entries are
            // listed in the ascending row order scikit-learn visits them in.
            else general::build_sparse_rows(ds);
        } else if (ds.random_splitter && !regression && !has_sw && !balanced_subsample && faithful == 0 &&
                   outputs == 1 && n_rows >= 64 && n_features <= 2048 &&
                   byte_data.build(x.data<const float>(), n_rows, n_features, workers,
                                   /*columns_only=*/true)) {
            ds.bins = byte_data.view(n_rows, n_features, ds.kt);
        } else {
            ds.rowx = x.data<const float>();
            general::build_dense(ds, x.data<const float>(), workers);
            // Presorted lists for regression with the best splitter, within a
            // memory budget: the dataset's copy plus one per worker, 8 bytes per
            // entry. Every split partitions the lists of all features, while
            // they save the sorts of only the max_features drawn ones. Features
            // with few distinct values are not sorted in either case.
            const double entries = double(n_rows) * double(n_features);
            const auto coded = std::count_if(ds.n_codes.begin(), ds.n_codes.end(), [](int u) { return u > 0; });
            const double most = ds.order_free || coded * 4 <= n_features ? 6. : 3.;
            const bool lists_pay = double(n_features) <= most * double(max_features);
            double smallest_node = std::max(double(min_split), 2. * double(min_leaf));
            if (max_depth < 64) smallest_node = std::max(smallest_node, std::ldexp(double(n_rows), 1 - max_depth));
            const bool presort_fits = lists_pay && entries * double(workers + 1) * 8. <= 4294967296.;
            bool all_coded = false;
            {
                int non_const = 0;
                bool ok = true;
                for (int f = 0; f < n_features; ++f) {
                    if (ds.constant[std::size_t(f)]) continue;
                    ++non_const;
                    if (ds.n_codes[std::size_t(f)] <= 0 || ds.code_off[std::size_t(f)] == general::kNotCoded) {
                        ok = false;
                        break;
                    }
                }
                all_coded = (non_const > 0) && ok;
            }
            if (regression && ds.order_free && n_rows >= 64) {
                if (!ds.random_splitter) {
                    // Quantile histograms of continuous features only beat the presorted lists once
                    // the dataset and the nodes are large (256 bins per node, plus their refinement).
                    const bool want_qhist = all_coded || !presort_fits || n_rows >= 262144 ||
                                            (n_rows >= 16384 && double(n_rows) * smallest_node >= 1.2e7);
                    if (want_qhist) general::build_qbins(ds, workers);
                } else if (all_coded && !(legacy_splitter && ds.any_nan)) {
                    general::build_qbins(ds, workers);
                }
            }
            if (!bootstrap && !has_sw && ds.has_qbins && ds.all_q_exact) {
                general::build_root_hist_slab(ds, workers);
            }
            if (regression && !ds.random_splitter && !ds.has_qbins && presort_fits)
                ds.presort = general::build_presorted(ds, workers, smallest_node);

#if defined(__aarch64__)
            // Exact sums may use either order. For continuous dense RF,
            // prefer the ordered presort scans. Exact-sum ExtraTrees now has its
            // own order-free NEON exact-sum kernel (zero candidate partitions!).
            if (ds.exact_parity && ds.order_free && regression && outputs == 1 &&
                !legacy_splitter && !ds.any_nan && n_features <= 2. * max_features &&
                ds.presort &&
                std::none_of(ds.n_codes.begin(), ds.n_codes.end(), [](int u) { return u != 0; }))
                ds.order_free = false;
#endif
        }
        if (ds.random_splitter && !regression && !sparse && !ds.any_nan && !bootstrap &&
            !has_sw && outputs == 1 && faithful == 0) {
            ds.group_by_class();
        }

        const double* sw_ptr = has_sw ? sw.data<const double>() : nullptr;
        const SampleWeights weights(sw_ptr, n_rows, bootstrap && draw_by_weight);
        const general::Criterion crit = general_criterion(ds);

        general::WeightPlan wp;
        wp.n = n_rows;
        wp.bootstrap = bootstrap != 0;
        wp.n_boot = n_samples_bootstrap;
        wp.balanced_subsample = bootstrap != 0 && balanced_subsample != 0;
        wp.cdf = weights.cdf_ptr();
        wp.sw = sw_ptr;
        wp.scaled = bootstrap != 0 && has_sw && !draw_by_weight;
        wp.scaled_f32 = wp.scaled && scaled_f32 != 0;

        GeneralFit gf;
        gf.params.max_depth = max_depth;
        gf.params.min_split = min_split;
        gf.params.min_leaf = min_leaf;
        gf.params.max_features = max_features;
        gf.params.min_decrease = min_decrease;
        gf.params.legacy_splitter = legacy_splitter != 0;
        gf.params.faithful = faithful;
        gf.min_weight_fraction_leaf = min_weight_fraction_leaf;
        gf.seed_is_splitter = seed_is_splitter != 0;
        gf.weight_sum_buffer = weight_sum_buffer;
        run_general_trees(ds, crit, wp, gf, seeds.data<const std::int32_t>(), n_estimators, workers, trees);
    } catch (...) {
        error = std::current_exception();
    }
    Py_END_ALLOW_THREADS

    if (error) return raise_exception(error);

    // Allocate Python-owned destinations under the GIL, then fill disjoint
    // trees in parallel for large regression forests.
    struct Buffers { char* nodes; char* counts; char* missing; };
    std::vector<Buffers> buffers;
    std::size_t bytes = 0;
    if (regression && workers > 1 && n_estimators > 1) {
        for (const auto& t : trees)
            bytes += t.nodes.size() * sizeof(Node) + t.counts.size() * sizeof(double) + t.missing_left.size();
    }
    const bool parallel = bytes >= (2u << 20);
    if (parallel) {
        try {
            buffers.resize(trees.size());
        } catch (...) {
            return raise_exception(std::current_exception());
        }
    }

    PyObject* result = PyTuple_New(4);
    PyObject* lists[4] = {PyList_New(n_estimators), PyList_New(n_estimators), PyList_New(n_estimators),
                          PyList_New(n_estimators)};
    if (!result || !lists[0] || !lists[1] || !lists[2] || !lists[3]) {
        Py_XDECREF(result);
        for (PyObject* l : lists) Py_XDECREF(l);
        return nullptr;
    }
    for (int i = 0; i < 4; ++i) PyTuple_SET_ITEM(result, i, lists[i]);
    for (int i = 0; i < n_estimators; ++i) {
        const auto& t = trees[std::size_t(i)];
        PyObject* p = PyBytes_FromStringAndSize(parallel ? nullptr : reinterpret_cast<const char*>(t.nodes.data()),
                                                Py_ssize_t(t.nodes.size() * sizeof(Node)));
        PyObject* c = PyBytes_FromStringAndSize(parallel ? nullptr : reinterpret_cast<const char*>(t.counts.data()),
                                                Py_ssize_t(t.counts.size() * sizeof(double)));
        PyObject* dpt = PyLong_FromLong(t.depth);
        PyObject* ml = PyBytes_FromStringAndSize(parallel ? nullptr : reinterpret_cast<const char*>(t.missing_left.data()),
                                                 Py_ssize_t(t.missing_left.size()));
        if (!p || !c || !dpt || !ml) {
            Py_XDECREF(p); Py_XDECREF(c); Py_XDECREF(dpt); Py_XDECREF(ml);
            Py_DECREF(result);
            return nullptr;
        }
        if (parallel) buffers[std::size_t(i)] = {PyBytes_AS_STRING(p), PyBytes_AS_STRING(c), PyBytes_AS_STRING(ml)};
        PyList_SET_ITEM(lists[0], i, p);
        PyList_SET_ITEM(lists[1], i, c);
        PyList_SET_ITEM(lists[2], i, dpt);
        PyList_SET_ITEM(lists[3], i, ml);
    }
    if (parallel) {
        Py_BEGIN_ALLOW_THREADS
        try {
            parallel_for(trees.size(), std::min(workers, n_estimators), double(bytes) * .1, [&](std::size_t i) {
                const auto& t = trees[i];
                std::memcpy(buffers[i].nodes, t.nodes.data(), t.nodes.size() * sizeof(Node));
                std::memcpy(buffers[i].counts, t.counts.data(), t.counts.size() * sizeof(double));
                std::memcpy(buffers[i].missing, t.missing_left.data(), t.missing_left.size());
            });
        } catch (...) {
            error = std::current_exception();
        }
        Py_END_ALLOW_THREADS
        if (error) {
            Py_DECREF(result);
            return raise_exception(error);
        }
    }
    return result;
}

// ---------------------------------------------------------------------------
// Exact bootstrap indices helper (for estimators_samples_)
// ---------------------------------------------------------------------------

PyObject* bootstrap_indices(PyObject*, PyObject* args) {
    unsigned tree_seed;
    int n_samples, n_samples_bootstrap;
    PyObject* sw_obj;
    if (!PyArg_ParseTuple(args, "IiiO", &tree_seed, &n_samples, &n_samples_bootstrap, &sw_obj))
        return nullptr;
    if (n_samples <= 0 || n_samples_bootstrap < 0) {
        PyErr_SetString(PyExc_ValueError, "invalid bootstrap sizes");
        return nullptr;
    }
    Buffer sw;
    const bool has_sw = (sw_obj != Py_None);
    if (has_sw && !get_buffer(sw_obj, sw, false, "sample_weight", DType::f64, 1)) return nullptr;
    if (has_sw && sw.dim(0) != n_samples) {
        PyErr_SetString(PyExc_ValueError, "sample_weight length mismatch");
        return nullptr;
    }
    PyObject* out = PyByteArray_FromStringAndSize(
        nullptr, Py_ssize_t(n_samples_bootstrap) * Py_ssize_t(sizeof(std::int32_t)));
    if (!out) return nullptr;
    auto* dst = reinterpret_cast<std::int32_t*>(PyByteArray_AS_STRING(out));

    std::exception_ptr error;
    Py_BEGIN_ALLOW_THREADS
    try {
        const SampleWeights weights(has_sw ? sw.data<const double>() : nullptr, n_samples, true);
        for_each_bootstrap_sample(tree_seed, n_samples, n_samples_bootstrap, weights.cdf_ptr(),
                                  [&](std::uint32_t row) { *dst++ = std::int32_t(row); });
    } catch (...) {
        error = std::current_exception();
    }
    Py_END_ALLOW_THREADS
    if (error) {
        Py_DECREF(out);
        return raise_exception(error);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Queries (_forest_query.h)
// ---------------------------------------------------------------------------

void destroy_forest_plan(PyObject* capsule) {
    auto* plan = static_cast<ForestCpuPlan*>(PyCapsule_GetPointer(capsule, forest_query_capsule));
    if (!plan) {
        PyErr_Clear();
        return;
    }
    Py_XDECREF(plan->trees);
    delete plan;
}

const ForestCpuPlan* plan_of(PyObject* capsule) {
    return static_cast<const ForestCpuPlan*>(PyCapsule_GetPointer(capsule, forest_query_capsule));
}

// Adds a list or tuple of packed trees to `forest`. Sets an exception and returns false if one is malformed.
bool read_packed(PyObject* trees, PackedForest& forest) {
    const Py_ssize_t count = PySequence_Fast_GET_SIZE(trees);
    for (Py_ssize_t t = 0; t < count; ++t) {
        PyObject* tree = PySequence_Fast_GET_ITEM(trees, t);
        const Py_ssize_t bytes = PyBytes_Check(tree) ? PyBytes_GET_SIZE(tree) : 0;
        if (bytes <= 0 || bytes % Py_ssize_t(sizeof(Node)) != 0) {
            PyErr_SetString(PyExc_ValueError, "packed tree must be bytes of whole nodes");
            return false;
        }
        forest.nodes.push_back(PyBytes_AS_STRING(tree));
        forest.counts.push_back(std::size_t(bytes) / sizeof(Node));
    }
    return true;
}

PyObject* prepare_query(PyObject*, PyObject* args) {
    PyObject *packed_list, *values_list;
    PyObject *doubles_list = Py_None, *missing_list = Py_None;
    int n_features, n_classes, is_counts = 0, n_threads = 0, layout = kLayoutSiblings, regression = 0;
    if (!PyArg_ParseTuple(args, "O!O!ii|pOiOip", &PyList_Type, &packed_list, &PyList_Type, &values_list, &n_features,
                          &n_classes, &is_counts, &doubles_list, &n_threads, &missing_list, &layout, &regression)) {
        return nullptr;
    }
    const auto invalid = [](const char* message) -> PyObject* {
        PyErr_SetString(PyExc_ValueError, message);
        return nullptr;
    };
    if (layout < kLayoutSiblings || layout > kLayoutAuto) return invalid("invalid forest plan layout");
    const Py_ssize_t n_trees = PyList_GET_SIZE(packed_list);
    if (n_trees <= 0 || PyList_GET_SIZE(values_list) != n_trees || n_features <= 0 || n_classes <= 0)
        return invalid("invalid forest query plan inputs");
    for (PyObject* list : {doubles_list, missing_list})
        if (list != Py_None && (!PyList_Check(list) || PyList_GET_SIZE(list) != n_trees))
            return invalid("expected one entry per tree");

    auto plan = std::make_unique<ForestCpuPlan>();
    PackedForest forest;
    if (!read_packed(packed_list, forest)) return nullptr;
    const auto trees = std::size_t(n_trees), k = std::size_t(n_classes);
    forest.values.resize(trees);
    forest.sums.resize(trees);
    forest.samples.resize(trees);
    forest.missing.resize(trees);
    std::vector<Buffer> buffers(trees);
    std::size_t total_nodes = 0;
    for (std::size_t t = 0; t < trees; ++t) {
        const std::size_t count = forest.counts[t];
        total_nodes += count;
        PyObject* values = PyList_GET_ITEM(values_list, Py_ssize_t(t));
        if (is_counts) {
            const bool doubles = doubles_list != Py_None && PyObject_IsTrue(PyList_GET_ITEM(doubles_list, Py_ssize_t(t)));
            if (regression && !doubles) return invalid("regression raw counts must be float64");
            const std::size_t width = (regression ? k + 1 : k) * (doubles ? sizeof(double) : sizeof(std::int32_t));
            if (!PyBytes_Check(values) || std::size_t(PyBytes_GET_SIZE(values)) != count * width)
                return invalid("raw counts must be bytes with one row per node");
            const char* data = PyBytes_AS_STRING(values);
            if (doubles) forest.sums[t] = reinterpret_cast<const double*>(data);
            else forest.samples[t] = reinterpret_cast<const std::int32_t*>(data);
        } else {
            if (!get_buffer(values, buffers[t], false, "tree.value", DType::f64, 0)) return nullptr;
            if (std::size_t(buffers[t].count()) != count * k) return invalid("tree.value size mismatch");
            forest.values[t] = buffers[t].data<const double>();
        }
        if (missing_list == Py_None) continue;
        PyObject* missing = PyList_GET_ITEM(missing_list, Py_ssize_t(t));
        if (missing == Py_None) continue;
        if (!PyBytes_Check(missing) || std::size_t(PyBytes_GET_SIZE(missing)) != count)
            return invalid("missing-value directions size mismatch");
        forest.missing[t] = reinterpret_cast<const std::uint8_t*>(PyBytes_AS_STRING(missing));
    }
    if (total_nodes > std::size_t(INT32_MAX)) return PyErr_NoMemory();

    plan->n_trees = std::uint32_t(n_trees);
    plan->n_features = std::uint32_t(n_features);
    plan->n_classes = std::uint32_t(n_classes);
    plan->regression = regression != 0;
    std::exception_ptr error;
    Py_BEGIN_ALLOW_THREADS
    try {
        build_plan(*plan, forest, layout, thread_limit(n_threads));
        plan->packed = std::move(forest.nodes);
        plan->counts = std::move(forest.counts);
    } catch (...) {
        error = std::current_exception();
    }
    Py_END_ALLOW_THREADS
    if (error) return raise_exception(error);
    plan->trees = PyList_AsTuple(packed_list);
    if (!plan->trees) return nullptr;
    PyObject* capsule = PyCapsule_New(plan.get(), forest_query_capsule, destroy_forest_plan);
    if (capsule) plan.release();
    else Py_DECREF(plan->trees);
    return capsule;
}

PyObject* stats_dict(const PathStats& stats, bool preorder) {
    return Py_BuildValue("{s:O,s:d,s:d,s:d}", "preorder", preorder ? Py_True : Py_False, "path_depth", stats.depth,
                         "minority_share", stats.minority_share, "depth_cv", stats.depth_cv);
}

// Path statistics and the automatic layout choice for packed trees, without
// building a plan (used to keep deep forests that query fastest on the CPU
// off the Metal traversal).
PyObject* forest_path_stats(PyObject*, PyObject* args) {
    PyObject* packed_list;
    int n_threads = 0;
    if (!PyArg_ParseTuple(args, "O!i", &PyList_Type, &packed_list, &n_threads)) return nullptr;
    PackedForest forest;
    if (!read_packed(packed_list, forest)) return nullptr;
    if (forest.nodes.empty()) {
        PyErr_SetString(PyExc_ValueError, "invalid forest");
        return nullptr;
    }
    PathStats stats;
    std::exception_ptr error;
    Py_BEGIN_ALLOW_THREADS
    try {
        stats = mlx_query::path_stats(forest.nodes, forest.counts, thread_limit(n_threads));
    } catch (...) {
        error = std::current_exception();
    }
    Py_END_ALLOW_THREADS
    if (error) return raise_exception(error);
    return stats_dict(stats, preorder_pays(stats));
}

PyObject* forest_plan_info(PyObject*, PyObject* capsule) {
    const ForestCpuPlan* plan = plan_of(capsule);
    return plan ? stats_dict(plan->stats, plan->preorder) : nullptr;
}

// Creates the result of a query of `rows` rows and points `out` to it.
PyObject* query_result(const ForestCpuPlan& plan, Py_ssize_t rows, int mode, PyObject* labels, ForestOutput& out) {
    if (rows <= 0 || mode < 0 || mode > 2) {
        PyErr_SetString(PyExc_ValueError, "invalid forest query shape or mode");
        return nullptr;
    }
    out = {mode, nullptr, 0, nullptr};
    std::size_t row_bytes = sizeof(Py_ssize_t);
    if (mode == 0) row_bytes = plan.n_classes * sizeof(double);
    if (mode == 2) row_bytes = plan.n_trees * sizeof(Py_ssize_t);
    if (mode == 1 && labels != Py_None) {
        const std::size_t size = PyBytes_Check(labels) ? std::size_t(PyBytes_GET_SIZE(labels)) : 0;
        if (size == 0 || size % plan.n_classes != 0) {
            PyErr_SetString(PyExc_ValueError, "invalid class label payload");
            return nullptr;
        }
        out.labels = PyBytes_AS_STRING(labels);
        out.width = row_bytes = size / plan.n_classes;
    }
    if (rows > PY_SSIZE_T_MAX / Py_ssize_t(row_bytes)) return PyErr_NoMemory();
    PyObject* result = PyByteArray_FromStringAndSize(nullptr, rows * Py_ssize_t(row_bytes));
    if (result) out.data = PyByteArray_AS_STRING(result);
    return result;
}

PyObject* predict_forest(PyObject*, PyObject* args) {
    PyObject *plan_obj, *x_obj, *labels;
    int mode, check_finite, doubles, n_threads;
    if (!PyArg_ParseTuple(args, "OOiOppi", &plan_obj, &x_obj, &mode, &labels, &check_finite, &doubles, &n_threads))
        return nullptr;
    const ForestCpuPlan* plan = plan_of(plan_obj);
    if (!plan) return nullptr;
    Buffer x;
    if (!get_buffer(x_obj, x, false, "X", doubles ? DType::f64 : DType::f32, 2)) return nullptr;
    const Py_ssize_t rows = x.dim(1) == Py_ssize_t(plan->n_features) ? x.dim(0) : 0;
    ForestOutput out;
    PyObject* result = query_result(*plan, rows, mode, labels, out);
    if (!result) return nullptr;
    std::exception_ptr error;
    bool valid = true;
    Py_BEGIN_ALLOW_THREADS
    try {
        const auto query = [&](const auto* data) {
            const int workers = thread_limit(n_threads);
            return check_finite ? query_dense<true>(*plan, data, rows, out, workers)
                                : query_dense<false>(*plan, data, rows, out, workers);
        };
        valid = doubles ? query(x.data<const double>()) : query(x.data<const float>());
    } catch (...) {
        error = std::current_exception();
    }
    Py_END_ALLOW_THREADS
    if (error || !valid) Py_DECREF(result);
    if (error) return raise_exception(error);
    if (!valid) Py_RETURN_NONE;
    return result;
}

PyObject* predict_forest_csr(PyObject*, PyObject* args) {
    PyObject *plan_obj, *data_obj, *indices_obj, *indptr_obj, *labels;
    Py_ssize_t rows;
    int mode, n_threads;
    if (!PyArg_ParseTuple(args, "OOOOniOi", &plan_obj, &data_obj, &indices_obj, &indptr_obj, &rows, &mode, &labels,
                          &n_threads)) {
        return nullptr;
    }
    const ForestCpuPlan* plan = plan_of(plan_obj);
    if (!plan) return nullptr;
    if (!plan->preorder) {
        PyErr_SetString(PyExc_ValueError, "sparse queries need a preorder forest plan");
        return nullptr;
    }
    Buffer data, indices, indptr;
    if (!get_buffer(data_obj, data, false, "X.data", DType::f32, 1) ||
        !get_buffer(indices_obj, indices, false, "X.indices", DType::i32, 1) ||
        !get_buffer(indptr_obj, indptr, false, "X.indptr", DType::i64, 1)) {
        return nullptr;
    }
    const auto* starts = indptr.data<const std::int64_t>();
    const auto* columns = indices.data<const std::int32_t>();
    bool canonical = rows > 0 && indptr.dim(0) == rows + 1 && data.dim(0) == indices.dim(0) && starts[0] == 0 &&
                     starts[rows] == std::int64_t(data.dim(0));
    for (Py_ssize_t row = 0; canonical && row < rows; ++row) {
        canonical = starts[row + 1] >= starts[row] && starts[row + 1] <= starts[rows];
        for (std::int64_t j = starts[row]; canonical && j < starts[row + 1]; ++j)
            canonical = columns[j] >= 0 && std::uint32_t(columns[j]) < plan->n_features &&
                        (j == starts[row] || columns[j] > columns[j - 1]);
    }
    if (!canonical) {
        PyErr_SetString(PyExc_ValueError, "invalid CSR matrix: column indices must be sorted, unique and in range");
        return nullptr;
    }
    ForestOutput out;
    PyObject* result = query_result(*plan, rows, mode, labels, out);
    if (!result) return nullptr;
    std::exception_ptr error;
    Py_BEGIN_ALLOW_THREADS
    try {
        query_sparse(*plan, data.data<const float>(), columns, starts, rows, out, thread_limit(n_threads));
    } catch (...) {
        error = std::current_exception();
    }
    Py_END_ALLOW_THREADS
    if (error) {
        Py_DECREF(result);
        return raise_exception(error);
    }
    return result;
}

// ---------------------------------------------------------------------------
// Partial dependence of one regression tree (scikit-learn's "recursion"
// method, Tree.compute_partial_dependence): a split on a target feature sends
// the grid point to one child; any other split visits both, each weighted by
// its share of the node's training weight. The visiting order and arithmetic
// follow scikit-learn's, so the sums added to `out` round the same way.
// ---------------------------------------------------------------------------

PyObject* tree_partial_dependence(PyObject*, PyObject* args) {
    PyObject *packed_obj, *value_obj, *weight_obj, *grid_obj, *features_obj, *out_obj;
    if (!PyArg_ParseTuple(args, "SOOOOO", &packed_obj, &value_obj, &weight_obj, &grid_obj,
                          &features_obj, &out_obj)) {
        return nullptr;
    }
    Buffer value, weight, grid, features, out;
    if (!get_buffer(value_obj, value, false, "value", DType::f64, 1) ||
        !get_buffer(weight_obj, weight, false, "weighted_n_node_samples", DType::f64, 1) ||
        !get_buffer(grid_obj, grid, false, "grid", DType::f32, 2) ||
        !get_buffer(features_obj, features, false, "target_features", DType::i64, 1) ||
        !get_buffer(out_obj, out, true, "out", DType::f64, 1)) {
        return nullptr;
    }
    const Py_ssize_t nbytes = PyBytes_GET_SIZE(packed_obj);
    const std::size_t count = std::size_t(nbytes) / sizeof(Node);
    const Py_ssize_t rows = grid.dim(0);
    const Py_ssize_t n_targets = grid.dim(1);
    if (nbytes <= 0 || (nbytes % Py_ssize_t(sizeof(Node))) != 0 || count > std::size_t(INT32_MAX) ||
        std::size_t(value.dim(0)) != count || std::size_t(weight.dim(0)) != count ||
        features.dim(0) != n_targets || out.dim(0) != rows) {
        PyErr_SetString(PyExc_ValueError, "invalid partial dependence inputs");
        return nullptr;
    }
    const char* bytes = PyBytes_AS_STRING(packed_obj);
    const double* values = value.data<const double>();
    const double* weights = weight.data<const double>();
    const float* x = grid.data<const float>();
    const std::int64_t* targets = features.data<const std::int64_t>();
    double* result = out.data<double>();

    bool malformed = false;
    Py_ssize_t bad_row = -1;
    double bad_total = 0.;
    std::exception_ptr error;
    Py_BEGIN_ALLOW_THREADS
    try {
        for (std::size_t id = 0; id < count && !malformed; ++id) {
            const Node p = load_node(bytes, std::size_t(id));
            if (p.left == -1) continue;
            malformed = p.left <= Index(id) || p.right <= Index(id) || std::size_t(p.left) >= count ||
                        std::size_t(p.right) >= count;
        }
        // A path pushes at most one extra node per level.
        std::vector<Index> node_stack(count + 1u);
        std::vector<double> weight_stack(count + 1u);
        for (Py_ssize_t r = 0; r < rows && !malformed && bad_row < 0; ++r) {
            std::size_t size = 1;
            node_stack[0] = 0;
            weight_stack[0] = 1.;
            double total = 0.;
            while (size > 0) {
                --size;
                const Index id = node_stack[size];
                const Node node = load_node(bytes, std::size_t(id));
                if (node.left == -1) {
                    // Fused, as in scikit-learn's compiled traversal.
                    result[r] = std::fma(weight_stack[size], values[id], result[r]);
                    total += weight_stack[size];
                    continue;
                }
                Py_ssize_t at = 0;
                while (at < n_targets && targets[at] != node.feature) ++at;
                if (at < n_targets) {
                    // The slot keeps the weight of the node just popped.
                    node_stack[size] = double(x[r * n_targets + at]) <= node.threshold ? node.left : node.right;
                    ++size;
                } else {
                    const double fraction = weights[node.left] / weights[id];
                    const double current = weight_stack[size];
                    node_stack[size] = node.left;
                    weight_stack[size] = current * fraction;
                    ++size;
                    node_stack[size] = node.right;
                    weight_stack[size] = current * (1 - fraction);
                    ++size;
                }
            }
            if (!(0.999 < total && total < 1.001)) {
                bad_row = r;
                bad_total = total;
            }
        }
    } catch (...) {
        error = std::current_exception();
    }
    Py_END_ALLOW_THREADS
    if (error) return raise_exception(error);
    if (malformed) {
        PyErr_SetString(PyExc_ValueError, "invalid packed tree");
        return nullptr;
    }
    if (bad_row >= 0) {
        char message[80];
        std::snprintf(message, sizeof(message), "Total weight should be 1.0 but was %.9f", bad_total);
        PyErr_SetString(PyExc_ValueError, message);
        return nullptr;
    }
    Py_RETURN_NONE;
}

// ---------------------------------------------------------------------------
// Fast parallel native OOB evaluation (zero Python loop, zero X sub-copies)
// ---------------------------------------------------------------------------

PyObject* oob_predict(PyObject*, PyObject* args) {
    PyObject *plan_obj, *x_obj, *seeds_obj, *sw_obj;
    int n_samples_bootstrap, n_threads;
    int allow_nan = 0;
    if (!PyArg_ParseTuple(args, "OOOiOi|p", &plan_obj, &x_obj, &seeds_obj,
                          &n_samples_bootstrap, &sw_obj, &n_threads, &allow_nan)) {
        return nullptr;
    }
    const ForestCpuPlan* plan = plan_of(plan_obj);
    if (!plan) return nullptr;
    Buffer x, seeds;
    if (!get_buffer(x_obj, x, false, "X", DType::f32, 2) ||
        !get_buffer(seeds_obj, seeds, false, "tree_seeds", DType::i32, 1)) {
        return nullptr;
    }
    Buffer sw;
    const bool has_sw = (sw_obj != Py_None);
    if (has_sw && !get_buffer(sw_obj, sw, false, "sample_weight", DType::f64, 1)) return nullptr;

    const Py_ssize_t rows = x.dim(0);
    if (rows <= 0 || rows > UINT32_MAX || n_samples_bootstrap <= 0 ||
        x.dim(1) != plan->n_features || seeds.dim(0) != plan->n_trees ||
        (has_sw && sw.dim(0) != rows)) {
        PyErr_SetString(PyExc_ValueError, "invalid OOB inputs");
        return nullptr;
    }

    const std::size_t k = std::size_t(plan->n_classes);
    if (rows > PY_SSIZE_T_MAX / Py_ssize_t(k * sizeof(double))) return PyErr_NoMemory();
    PyObject* pred_obj = PyByteArray_FromStringAndSize(nullptr, rows * Py_ssize_t(k * sizeof(double)));
    PyObject* cnt_obj = PyByteArray_FromStringAndSize(nullptr, rows * Py_ssize_t(sizeof(std::int64_t)));
    if (!pred_obj || !cnt_obj) {
        Py_XDECREF(pred_obj);
        Py_XDECREF(cnt_obj);
        return nullptr;
    }
    auto* pred_out = reinterpret_cast<double*>(PyByteArray_AS_STRING(pred_obj));
    auto* cnt_out = reinterpret_cast<std::int64_t*>(PyByteArray_AS_STRING(cnt_obj));
    std::memset(pred_out, 0, std::size_t(rows) * k * sizeof(double));
    std::memset(cnt_out, 0, std::size_t(rows) * sizeof(std::int64_t));

    const int workers = thread_limit(n_threads);
    std::exception_ptr error;
    Py_BEGIN_ALLOW_THREADS
    try {
        const SampleWeights weights(has_sw ? sw.data<const double>() : nullptr, rows, true);
        const float* data = x.data<const float>();
        const Py_ssize_t features = Py_ssize_t(plan->n_features);
        const std::int32_t* seed_ptr = seeds.data<const std::int32_t>();

        // Generate each batch's masks in parallel, then partition the rows.
        // Every row sums trees in estimator order, independent of n_jobs.
        // Scratch space is one byte per row per worker, independent of k.
        const std::size_t n_trees = plan->n_trees;
        const std::size_t batch = std::min(std::size_t(workers), n_trees);
        std::vector<std::uint8_t> masks(batch * std::size_t(rows));
        constexpr Py_ssize_t block = 256;
        for (std::size_t first = 0; first < n_trees; first += batch) {
            const std::size_t count = std::min(batch, n_trees - first);
            parallel_for(count, workers, double(count) * double(n_samples_bootstrap) * 8.,
                         [&](std::size_t j) {
                auto* sampled = masks.data() + j * std::size_t(rows);
                std::memset(sampled, 0, std::size_t(rows));
                for_each_bootstrap_sample(std::uint32_t(seed_ptr[first + j]), std::uint32_t(rows),
                                          n_samples_bootstrap, weights.cdf_ptr(),
                                          [&](std::uint32_t row) { sampled[row] = 1u; });
            });
            const auto rows_of_block = [&](std::size_t task, auto finite, auto width) {
                const Py_ssize_t r0 = Py_ssize_t(task) * block, r1 = std::min(rows, r0 + block);
                const LeafSums<width> sums(*plan, pred_out);
                const auto add = [=](std::ptrdiff_t row, std::uint32_t, const auto& node) {
                    ++cnt_out[row];
                    sums(row, node);
                };
                each_leaf_of<finite>(*plan, add, [&](auto& walk) {
                    for (std::size_t j = 0; j < count; ++j) {
                        const auto* sampled = masks.data() + j * std::size_t(rows);
                        for (Py_ssize_t r = r0; r < r1; ++r)
                            if (!sampled[r]) walk(data + r * features, r, std::uint32_t(first + j));
                    }
                });
            };
            parallel_for(std::size_t((rows + block - 1) / block), workers,
                         double(rows) * double(count) * 30., [&](std::size_t task) {
                with_width(plan->n_classes, [&](auto width) {
                    if (allow_nan) rows_of_block(task, std::false_type{}, width);
                    else rows_of_block(task, std::true_type{}, width);
                });
            });
        }
    } catch (...) {
        error = std::current_exception();
    }
    Py_END_ALLOW_THREADS

    if (error) {
        Py_DECREF(pred_obj);
        Py_DECREF(cnt_obj);
        return raise_exception(error);
    }
    PyObject* tup = PyTuple_New(2);
    if (!tup) {
        Py_DECREF(pred_obj);
        Py_DECREF(cnt_obj);
        return nullptr;
    }
    PyTuple_SET_ITEM(tup, 0, pred_obj);
    PyTuple_SET_ITEM(tup, 1, cnt_obj);
    return tup;
}

// ---------------------------------------------------------------------------
// Row orders of mini-batch training
// ---------------------------------------------------------------------------

// Shuffle 0..n-1 as NumPy's legacy RandomState(seed) does: swap each position,
// from the last one down, with a masked draw that does not exceed it. Draws
// are accepted without a branch, which the processor would mispredict often,
// and collected ahead of their swaps, so that the swapped rows are cached.
void legacy_shuffle(std::uint32_t seed, std::uint32_t n, std::int32_t* order) noexcept {
    constexpr std::uint32_t ahead = 64;
    std::iota(order, order + n, 0);
    MT19937 rng(seed);
    std::uint32_t drawn[ahead + 1];
    for (std::uint32_t last = n ? n - 1u : 0u; last > 0u;) {
        const std::uint32_t mask = 0xffffffffu >> __builtin_clz(last);
        const std::uint32_t stop = std::max(mask >> 1, last > ahead ? last - ahead : 0u);
        std::uint32_t count = 0;
        for (std::uint32_t limit = last; limit > stop;) {
            const std::uint32_t value = rng.next_u32() & mask;
            const std::uint32_t kept = value <= limit;
            drawn[count] = value;
            count += kept;
            limit -= kept;
        }
        for (std::uint32_t i = 0; i < count; ++i) __builtin_prefetch(order + drawn[i], 1);
        for (std::uint32_t i = 0; i < count; ++i) std::swap(order[last - i], order[drawn[i]]);
        last -= count;
    }
}

PyObject* legacy_permutation(PyObject*, PyObject* args) {
    unsigned seed;
    int n;
    if (!PyArg_ParseTuple(args, "Ii", &seed, &n)) return nullptr;
    if (n < 0) {
        PyErr_SetString(PyExc_ValueError, "n must not be negative");
        return nullptr;
    }
    PyObject* out = PyByteArray_FromStringAndSize(nullptr, Py_ssize_t(n) * Py_ssize_t(sizeof(std::int32_t)));
    if (!out) return nullptr;
    auto* order = reinterpret_cast<std::int32_t*>(PyByteArray_AS_STRING(out));
    Py_BEGIN_ALLOW_THREADS
    legacy_shuffle(seed, std::uint32_t(n), order);
    Py_END_ALLOW_THREADS
    return out;
}

// ---------------------------------------------------------------------------
// Minimal cost-complexity pruning
// ---------------------------------------------------------------------------

struct PruneResult {
    std::vector<double> alphas, impurities;  // the full path only
    RawVector<Node> nodes;                   // surviving nodes, empty when nothing was cut
    std::string keep;                        // 1 for the old nodes that survive
    int max_depth = 0;
};

// scikit-learn's _cost_complexity_prune, operation for operation: every cut takes
// the first branch with the least effective alpha. A lazy heap replaces its scan
// over all nodes. A cut never lowers an ancestor's alpha except by rounding, so a
// queued alpha is a lower bound, which is refreshed when it reaches the top.
void prune_tree(const char* packed, const double* weighted, std::size_t count, bool full_path,
                double max_alpha, PruneResult& out) {
    const int n = int(count);
    std::vector<int> parent(count, -1), leaves(count, 1), end(count);
    std::vector<double> risk(count), sub(count, 0.), key(count);
    std::string branch(count, '\0');
    const double total = weighted[0];
    for (int i = n - 1; i >= 0; --i) {
        const Node node = load_node(packed, std::size_t(i));
        risk[i] = weighted[i] * node.impurity / total;
        end[i] = i + 1;
        if (node.left == -1) continue;
        // A subtree must be the contiguous range [i, end[i]).
        if (node.left != i + 1 || node.left >= n || node.right != end[node.left] || node.right >= n)
            throw InputError("tree nodes are not numbered depth first");
        branch[i] = '\1';
        parent[node.left] = parent[node.right] = i;
        leaves[i] = leaves[node.left] + leaves[node.right];
        end[i] = end[node.right];
    }
    // A branch's risk is the sum over its leaves in index order.
    for (int i = 0; i < n; ++i) {
        if (branch[i]) continue;
        sub[i] = risk[i];
        for (int p = parent[i]; p >= 0; p = parent[p]) sub[p] += risk[i];
    }
    if (full_path) {
        out.alphas.push_back(0.);
        out.impurities.push_back(sub[0]);
    }
    // Impurities that overflowed to NaN never compare as the least alpha.
    const auto alpha = [&](int i) {
        const double a = (risk[i] - sub[i]) / double(leaves[i] - 1);
        return std::isnan(a) ? std::numeric_limits<double>::infinity() : a;
    };
    std::vector<std::pair<double, int>> heap;
    for (int i = 0; i < n; ++i)
        if (branch[i]) heap.emplace_back(key[i] = alpha(i), i);
    std::make_heap(heap.begin(), heap.end(), std::greater<>{});
    const auto push = [&](int i, double a) {
        heap.emplace_back(key[i] = a, i);
        std::push_heap(heap.begin(), heap.end(), std::greater<>{});
    };
    out.keep.assign(count, '\1');
    bool pruned = false;
    while (branch[0]) {
        const auto [cut, i] = heap.front();
        std::pop_heap(heap.begin(), heap.end(), std::greater<>{});
        heap.pop_back();
        if (!branch[i] || key[i] != cut) continue;  // removed with an ancestor, or queued again lower
        if (const double now = alpha(i); now != cut) {
            push(i, now);
            continue;
        }
        if (!full_path && cut > max_alpha) break;
        pruned = true;
        std::fill(branch.begin() + i, branch.begin() + end[i], '\0');
        std::fill(out.keep.begin() + i + 1, out.keep.begin() + end[i], '\0');
        const double extra = risk[i] - sub[i];
        const int removed = leaves[i] - 1;
        leaves[i] = 1;
        sub[i] = risk[i];
        for (int p = parent[i]; p >= 0; p = parent[p]) {
            leaves[p] -= removed;
            sub[p] += extra;
            if (const double now = alpha(p); now < key[p]) push(p, now);
        }
        if (full_path) {
            out.alphas.push_back(cut);
            out.impurities.push_back(sub[0]);
        }
    }
    if (full_path || !pruned) return;

    // Renumber the survivors, which stay in preorder. Cut branches become leaves.
    std::vector<Index> new_id(count), depth(count, 0);
    Index kept = 0;
    for (int i = 0; i < n; ++i) new_id[i] = out.keep[i] ? kept++ : -1;
    out.nodes.resize(std::size_t(kept));
    for (int i = 0; i < n; ++i) {
        if (!out.keep[i]) continue;
        Node node = load_node(packed, std::size_t(i));
        if (parent[i] >= 0) depth[i] = depth[parent[i]] + 1;
        out.max_depth = std::max(out.max_depth, int(depth[i]));
        if (branch[i]) {
            node.left = new_id[node.left];
            node.right = new_id[node.right];
        } else {
            node.left = node.right = -1;
            node.feature = -2;
            node.threshold = -2.;
        }
        out.nodes[std::size_t(new_id[i])] = node;
    }
}

// With an alpha: per tree, None when nothing is cut or (packed nodes, kept old
// nodes, depth). With None: per tree, the (alphas, impurities) of the full path.
PyObject* prune_trees(PyObject*, PyObject* args) {
    PyObject *packed_list, *weight_list, *alpha_obj;
    int n_threads = 0;
    if (!PyArg_ParseTuple(args, "O!O!O|i", &PyList_Type, &packed_list, &PyList_Type, &weight_list,
                          &alpha_obj, &n_threads)) return nullptr;
    const bool full_path = alpha_obj == Py_None;
    const double max_alpha = full_path ? 0. : PyFloat_AsDouble(alpha_obj);
    if (!full_path && PyErr_Occurred()) return nullptr;
    const Py_ssize_t n_trees = PyList_GET_SIZE(packed_list);
    if (PyList_GET_SIZE(weight_list) != n_trees) {
        PyErr_SetString(PyExc_ValueError, "one weight array per tree is required");
        return nullptr;
    }
    std::vector<Buffer> weights(static_cast<std::size_t>(n_trees));
    std::vector<const char*> packed(static_cast<std::size_t>(n_trees));
    std::vector<std::size_t> counts(static_cast<std::size_t>(n_trees));
    double work = 0.;
    for (Py_ssize_t t = 0; t < n_trees; ++t) {
        PyObject* p = PyList_GET_ITEM(packed_list, t);
        if (!PyBytes_Check(p) || PyBytes_GET_SIZE(p) <= 0 || PyBytes_GET_SIZE(p) % Py_ssize_t(sizeof(Node))) {
            PyErr_SetString(PyExc_ValueError, "invalid packed tree");
            return nullptr;
        }
        if (!get_buffer(PyList_GET_ITEM(weight_list, t), weights[t], false, "weighted_n_node_samples", DType::f64, 1)) return nullptr;
        packed[t] = PyBytes_AS_STRING(p);
        counts[t] = std::size_t(PyBytes_GET_SIZE(p)) / sizeof(Node);
        if (std::size_t(weights[t].count()) != counts[t] || counts[t] > std::size_t(INT32_MAX / 2)) {
            PyErr_SetString(PyExc_ValueError, "invalid weighted_n_node_samples length");
            return nullptr;
        }
        work += double(counts[t]) * 120.;
    }
    std::vector<PruneResult> results(static_cast<std::size_t>(n_trees));
    const int workers = thread_limit(n_threads);
    std::exception_ptr error;
    Py_BEGIN_ALLOW_THREADS
    try {
        mlx_radius::parallel_for(std::size_t(n_trees), workers, work, [&](std::size_t t) {
            prune_tree(packed[t], weights[t].data<const double>(), counts[t], full_path, max_alpha, results[t]);
        });
    } catch (...) {
        error = std::current_exception();
    }
    Py_END_ALLOW_THREADS
    if (error) return raise_exception(error);
    PyObject* list = PyList_New(n_trees);
    if (!list) return nullptr;
    for (Py_ssize_t t = 0; t < n_trees; ++t) {
        const auto& r = results[std::size_t(t)];
        PyObject* item;
        if (full_path)
            item = Py_BuildValue("y#y#", reinterpret_cast<const char*>(r.alphas.data()),
                                 Py_ssize_t(r.alphas.size() * sizeof(double)),
                                 reinterpret_cast<const char*>(r.impurities.data()),
                                 Py_ssize_t(r.impurities.size() * sizeof(double)));
        else if (r.nodes.empty())
            item = Py_NewRef(Py_None);
        else
            item = Py_BuildValue("y#y#i", reinterpret_cast<const char*>(r.nodes.data()),
                                 Py_ssize_t(r.nodes.size() * sizeof(Node)), r.keep.data(),
                                 Py_ssize_t(r.keep.size()), r.max_depth);
        if (!item) { Py_DECREF(list); return nullptr; }
        PyList_SET_ITEM(list, t, item);
    }
    return list;
}

// ---------------------------------------------------------------------------
// Decision paths of a whole forest as one CSR indicator
// ---------------------------------------------------------------------------

template <class Out>
PyObject* write_paths(const std::int64_t* leaves, std::size_t rows, std::size_t n_trees,
                      const std::vector<std::size_t>& base, const std::vector<Index>& parent,
                      const std::vector<Index>& depth, const std::vector<std::int64_t>& start,
                      int workers) {
    // Byte arrays keep the SciPy matrix writable.
    PyObject* indices = PyByteArray_FromStringAndSize(nullptr, Py_ssize_t(start[rows] * sizeof(Out)));
    PyObject* indptr = PyByteArray_FromStringAndSize(nullptr, Py_ssize_t((rows + 1) * sizeof(Out)));
    if (!indices || !indptr) { Py_XDECREF(indices); Py_XDECREF(indptr); return nullptr; }
    Out* idx = reinterpret_cast<Out*>(PyByteArray_AS_STRING(indices));
    Out* ptr = reinterpret_cast<Out*>(PyByteArray_AS_STRING(indptr));
    std::exception_ptr error;
    Py_BEGIN_ALLOW_THREADS
    try {
        constexpr std::size_t block = 64;
        mlx_radius::parallel_for((rows + block - 1) / block, workers, double(start[rows]) * 2., [&](std::size_t b) {
            for (std::size_t r = b * block; r < std::min(rows, (b + 1) * block); ++r) {
                ptr[r] = Out(start[r]);
                Out* at = idx + start[r];
                for (std::size_t t = 0; t < n_trees; ++t) {
                    const std::size_t off = base[t];
                    Index node = Index(leaves[r * n_trees + t]);
                    const Index len = depth[off + std::size_t(node)];
                    for (Index j = len - 1; j >= 0; --j) {
                        at[j] = Out(off + std::size_t(node));
                        node = parent[off + std::size_t(node)];
                    }
                    at += len;
                }
            }
        });
        ptr[rows] = Out(start[rows]);
    } catch (...) {
        error = std::current_exception();
    }
    Py_END_ALLOW_THREADS
    if (error) { Py_DECREF(indices); Py_DECREF(indptr); return raise_exception(error); }
    return Py_BuildValue("NN", indptr, indices);
}

PyObject* decision_paths(PyObject*, PyObject* args) {
    PyObject *packed_list, *leaves_obj;
    int n_threads = 0;
    if (!PyArg_ParseTuple(args, "O!O|i", &PyList_Type, &packed_list, &leaves_obj, &n_threads)) return nullptr;
    Buffer leaves;
    if (!get_buffer(leaves_obj, leaves, false, "leaves", DType::i64, 2)) return nullptr;
    const std::size_t n_trees = std::size_t(PyList_GET_SIZE(packed_list)), rows = std::size_t(leaves.dim(0));
    if (n_trees == 0 || std::size_t(leaves.dim(1)) != n_trees) {
        PyErr_SetString(PyExc_ValueError, "leaves must have one column per tree");
        return nullptr;
    }
    std::vector<const char*> packed(n_trees);
    std::vector<std::size_t> base(n_trees + 1, 0);
    for (std::size_t t = 0; t < n_trees; ++t) {
        PyObject* p = PyList_GET_ITEM(packed_list, Py_ssize_t(t));
        if (!PyBytes_Check(p) || PyBytes_GET_SIZE(p) <= 0 || PyBytes_GET_SIZE(p) % Py_ssize_t(sizeof(Node))) {
            PyErr_SetString(PyExc_ValueError, "invalid packed tree");
            return nullptr;
        }
        packed[t] = PyBytes_AS_STRING(p);
        base[t + 1] = base[t] + std::size_t(PyBytes_GET_SIZE(p)) / sizeof(Node);
    }
    const int workers = thread_limit(n_threads);
    std::vector<Index> parent, depth;
    std::vector<std::int64_t> start;
    std::exception_ptr error;
    const std::int64_t* leaf = leaves.data<const std::int64_t>();
    Py_BEGIN_ALLOW_THREADS
    try {
        parent.resize(base[n_trees]);
        depth.resize(base[n_trees]);
        start.assign(rows + 1, 0);
        mlx_radius::parallel_for(n_trees, workers, double(base[n_trees]) * 3., [&](std::size_t t) {
            const Index n = Index(base[t + 1] - base[t]);
            Index* up = parent.data() + base[t];
            Index* dep = depth.data() + base[t];
            up[0] = -1; dep[0] = 1;
            for (Index i = 0; i < n; ++i) {
                const Node node = load_node(packed[t], std::size_t(i));
                if (node.left == -1) continue;
                if (node.left <= i || node.left >= n || node.right <= i || node.right >= n) throw InputError("invalid tree node");
                up[node.left] = up[node.right] = i;
                dep[node.left] = dep[node.right] = dep[i] + 1;
            }
        });
        constexpr std::size_t block = 256;
        mlx_radius::parallel_for((rows + block - 1) / block, workers, double(rows) * double(n_trees) * 2., [&](std::size_t b) {
            for (std::size_t r = b * block; r < std::min(rows, (b + 1) * block); ++r) {
                std::int64_t len = 0;
                for (std::size_t t = 0; t < n_trees; ++t) {
                    const std::int64_t l = leaf[r * n_trees + t];
                    if (l < 0 || std::size_t(l) >= base[t + 1] - base[t]) throw InputError("invalid leaf id");
                    len += depth[base[t] + std::size_t(l)];
                }
                start[r + 1] = len;
            }
        });
        for (std::size_t r = 0; r < rows; ++r) start[r + 1] += start[r];
    } catch (...) {
        error = std::current_exception();
    }
    Py_END_ALLOW_THREADS
    if (error) return raise_exception(error);
    if (start[rows] <= INT32_MAX && base[n_trees] <= std::size_t(INT32_MAX))
        return write_paths<std::int32_t>(leaf, rows, n_trees, base, parent, depth, start, workers);
    return write_paths<std::int64_t>(leaf, rows, n_trees, base, parent, depth, start, workers);
}

// Impurity decreases per tree and feature, summed in node order, and each root's weight.
// weights[t] holds int32 class counts (kind 0: the first `first` of `width` columns sum to the
// node weight), float64 rows of width + 1 with the weight last (1), or plain float64 weights (2).
PyObject* impurity_decreases(PyObject*, PyObject* args) {
    PyObject *packed_list, *weight_list, *kind_list;
    int width, first, n_features, n_threads = 0;
    if (!PyArg_ParseTuple(args, "O!O!O!iiii", &PyList_Type, &packed_list, &PyList_Type, &weight_list,
                          &PyList_Type, &kind_list, &width, &first, &n_features, &n_threads)) return nullptr;
    const Py_ssize_t n_trees = PyList_GET_SIZE(packed_list);
    if (n_trees <= 0 || PyList_GET_SIZE(weight_list) != n_trees || PyList_GET_SIZE(kind_list) != n_trees ||
        width < 1 || first < 1 || first > width || n_features < 1) {
        PyErr_SetString(PyExc_ValueError, "invalid forest");
        return nullptr;
    }
    std::vector<const char*> packed(static_cast<std::size_t>(n_trees)), weights(static_cast<std::size_t>(n_trees));
    std::vector<std::size_t> counts(static_cast<std::size_t>(n_trees));
    std::vector<int> kinds(static_cast<std::size_t>(n_trees));
    std::size_t total = 0;
    for (Py_ssize_t t = 0; t < n_trees; ++t) {
        PyObject *p = PyList_GET_ITEM(packed_list, t), *w = PyList_GET_ITEM(weight_list, t);
        const long kind = PyLong_AsLong(PyList_GET_ITEM(kind_list, t));
        if (kind == -1 && PyErr_Occurred()) return nullptr;
        if (!PyBytes_Check(p) || !PyBytes_Check(w) || PyBytes_GET_SIZE(p) <= 0 || PyBytes_GET_SIZE(p) % Py_ssize_t(sizeof(Node)) || kind < 0 || kind > 2) {
            PyErr_SetString(PyExc_ValueError, "invalid packed tree");
            return nullptr;
        }
        const std::size_t n = std::size_t(PyBytes_GET_SIZE(p)) / sizeof(Node);
        const std::size_t row = kind == 0 ? std::size_t(width) * 4u : kind == 1 ? (std::size_t(width) + 1u) * 8u : 8u;
        if (std::size_t(PyBytes_GET_SIZE(w)) != n * row) {
            PyErr_SetString(PyExc_ValueError, "node weights size mismatch");
            return nullptr;
        }
        packed[std::size_t(t)] = PyBytes_AS_STRING(p); weights[std::size_t(t)] = PyBytes_AS_STRING(w);
        counts[std::size_t(t)] = n; kinds[std::size_t(t)] = int(kind); total += n;
    }
    PyObject* sums = PyByteArray_FromStringAndSize(nullptr, n_trees * n_features * 8);
    PyObject* roots = PyByteArray_FromStringAndSize(nullptr, n_trees * 8);
    if (!sums || !roots) { Py_XDECREF(sums); Py_XDECREF(roots); return nullptr; }
    auto* out = reinterpret_cast<double*>(PyByteArray_AS_STRING(sums));
    auto* root = reinterpret_cast<double*>(PyByteArray_AS_STRING(roots));
    const int workers = thread_limit(n_threads);
    std::exception_ptr error;
    Py_BEGIN_ALLOW_THREADS
    try {
        mlx_radius::parallel_for(std::size_t(n_trees), workers, double(total) * 3., [&](std::size_t t) {
            const std::size_t n = counts[t];
            const char* w = weights[t];
            const auto weight = [&](std::size_t i) {
                double v = 0.;
                if (kinds[t] == 0) {
                    std::int64_t sum = 0;
                    const auto* c = reinterpret_cast<const std::int32_t*>(w) + i * std::size_t(width);
                    for (int k = 0; k < first; ++k) sum += c[k];
                    return double(sum);
                }
                std::memcpy(&v, w + (kinds[t] == 1 ? (i + 1) * (std::size_t(width) + 1u) - 1u : i) * 8u, 8);
                return v;
            };
            const auto impurity = [&](Index i) { return load_node(packed[t], std::size_t(i)).impurity; };
            double* acc = out + t * std::size_t(n_features);
            std::fill_n(acc, n_features, 0.);
            for (std::size_t i = 0; i < n; ++i) {
                const Node p = load_node(packed[t], std::size_t(i));
                if (p.left == -1) continue;
                if (p.left <= Index(i) || std::size_t(p.left) >= n || p.right <= Index(i) || std::size_t(p.right) >= n || p.feature < 0 || p.feature >= n_features) throw InputError("invalid tree node");
                // The order in which scikit-learn's arm64 wheels fuse w * i - lw * li - rw * ri.
                const double left = weight(std::size_t(p.left)) * impurity(p.left);
                acc[p.feature] += std::fma(-weight(std::size_t(p.right)), impurity(p.right),
                                           std::fma(weight(i), p.impurity, -left));
            }
            root[t] = weight(0);
        });
    } catch (...) {
        error = std::current_exception();
    }
    Py_END_ALLOW_THREADS
    if (error) { Py_DECREF(sums); Py_DECREF(roots); return raise_exception(error); }
    return Py_BuildValue("NN", sums, roots);
}

PyMethodDef methods[] = {
    {"fit_forest", fit_forest, METH_VARARGS,
     "Build an exact dense Gini Random Forest with shared quantile screening."},
    {"bootstrap_indices", bootstrap_indices, METH_VARARGS,
     "Generate exact sklearn-compatible MT19937 bootstrap sample indices."},
    {"legacy_permutation", legacy_permutation, METH_VARARGS,
     "RandomState(seed).permutation(n) as int32, drawn without holding the GIL."},
    {"prepare_query", prepare_query, METH_VARARGS,
     "Pack all trees into one CPU query plan (siblings next to each other, or preorder)."},
    {"predict_forest", predict_forest, METH_VARARGS,
     "Validate coordinates and traverse all trees for predict, predict_proba, or apply."},
    {"fit_forest_general", fit_forest_general, METH_VARARGS,
     "Build best- or random-split trees with dense or sparse inputs and one or more outputs."},
    {"predict_forest_csr", predict_forest_csr, METH_VARARGS,
     "Traverse all trees for sparse CSR queries."},
    {"forest_plan_info", forest_plan_info, METH_O,
     "Layout and path statistics of a CPU forest query plan."},
    {"tree_partial_dependence", tree_partial_dependence, METH_VARARGS,
     "Add one regression tree's partial dependence on a grid to an output array."},
    {"impurity_decreases", impurity_decreases, METH_VARARGS, "Impurity decreases per tree and feature."},
    {"decision_paths", decision_paths, METH_VARARGS, "Node indicators of every row in every tree as CSR arrays."},
    {"prune_trees", prune_trees, METH_VARARGS, "Minimal cost-complexity pruning of packed trees in parallel."},
    {"forest_path_stats", forest_path_stats, METH_VARARGS,
     "Path statistics and automatic layout choice for packed trees."},
    {"oob_predict", oob_predict, METH_VARARGS,
     "Compute exact out-of-bag class probability sums and counts across all trees."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef module = {PyModuleDef_HEAD_INIT, "_forest_cpu_native", nullptr, -1, methods};
}  // namespace

PyMODINIT_FUNC PyInit__forest_cpu_native() {
    PyObject* created = PyModule_Create(&module);
    // The version that the load_extension call in Python expects.
    if (created && PyModule_AddIntConstant(created, "INTERFACE", 2) < 0) Py_CLEAR(created);
    return created;
}
