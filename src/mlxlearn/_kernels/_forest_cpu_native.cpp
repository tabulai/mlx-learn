// Exact multithreaded dense CART Random Forest training and flat BFS inference
// for Apple Silicon CPU.
#include "_forest_builder.h"
#include "_forest_fast_cpu.h"

namespace {
using namespace mlx_forest;

const char* const forest_query_capsule = "mlxlearn.forest.cpu_query";
constexpr std::uint32_t query_leaf_bit = 0x80000000u;

// ---------------------------------------------------------------------------
// Training entry point: fit_forest
// ---------------------------------------------------------------------------

PyObject* fit_forest(PyObject*, PyObject* args) {
    PyObject *x_obj, *y_obj, *seeds_obj, *sw_obj;
    int classes, n_estimators, max_depth, min_split, min_leaf, max_features;
    double min_weight_fraction_leaf, min_decrease;
    int bootstrap, n_samples_bootstrap, balanced_subsample, n_threads;

    if (!PyArg_ParseTuple(args, "OOiiiiiiddpiOOpi",
                          &x_obj, &y_obj, &classes, &n_estimators,
                          &max_depth, &min_split, &min_leaf, &max_features,
                          &min_weight_fraction_leaf, &min_decrease,
                          &bootstrap, &n_samples_bootstrap,
                          &seeds_obj, &sw_obj, &balanced_subsample, &n_threads)) {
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
        n_estimators < 1 || int(seeds.dim(0)) != n_estimators ||
        max_depth < 0 || min_split < 2 || min_leaf < 1 ||
        max_features < 1 || max_features > d ||
        !(min_weight_fraction_leaf >= 0. && min_weight_fraction_leaf <= 0.5) ||
        !(min_decrease >= 0.) ||
        (has_sw && sw.dim(0) != x.dim(0)) ||
        (bootstrap && n_samples_bootstrap < 1)) {
        PyErr_SetString(PyExc_ValueError, "invalid random forest dimensions or parameters");
        return nullptr;
    }

    const int workers = (n_threads > 0)
        ? mlx_radius::clamp_threads(n_threads)
        : int(std::max(1u, std::thread::hardware_concurrency()));

    ForestParams base_params{};
    base_params.max_depth = max_depth;
    base_params.min_split = min_split;
    base_params.min_leaf = min_leaf;
    base_params.max_features = max_features;
    base_params.min_decrease = min_decrease;
    base_params.bootstrap = (bootstrap != 0);
    base_params.n_samples_bootstrap = n_samples_bootstrap;
    base_params.balanced_subsample = (balanced_subsample != 0 && bootstrap != 0) ? 1 : 0;

    std::vector<BuiltTree> trees(static_cast<std::size_t>(n_estimators));
    std::exception_ptr error;

    Py_BEGIN_ALLOW_THREADS
    try {
        const Index* y_ptr = y.data<const Index>();
        for (int i = 0; i < n; ++i) {
            if (y_ptr[i] < 0 || y_ptr[i] >= classes) throw InputError("invalid class index");
        }

        // Prepare normalized CDF if bootstrap=True with sample_weight.
        std::vector<double> cdf;
        double sw_sum = 0.;
        bool sw_uniform = true;
        double sw_const = 1.;
        if (has_sw) {
            const double* sw_ptr = sw.data<const double>();
            sw_const = sw_ptr[0];
            for (int i = 0; i < n; ++i) {
                const double w = sw_ptr[i];
                if (!std::isfinite(w) || w < 0.) throw InputError("sample_weight must be finite and non-negative");
                sw_sum += w;
                if (w != sw_const) sw_uniform = false;
            }
            if (!(sw_sum > 0. && std::isfinite(sw_sum)))
                throw InputError("sample_weight must have finite positive sum");
            if (bootstrap) {
                cdf.resize(std::size_t(n));
                double acc = 0.;
                for (int i = 0; i < n; ++i) {
                    acc += sw_ptr[i] / sw_sum;
                    cdf[std::size_t(i)] = acc;
                }
                const double last = cdf[std::size_t(n - 1)];
                if (last > 0.) {
                    for (int i = 0; i < n; ++i) cdf[std::size_t(i)] /= last;
                }
            }
        }

        const std::int32_t* seed_ptr = seeds.data<const std::int32_t>();
        const double* cdf_ptr = cdf.empty() ? nullptr : cdf.data();
        const double* sw_ptr = has_sw ? sw.data<const double>() : nullptr;

        // Check if bootstrap=False uses float64 weights vs fast integer path.
        const bool force_f64 = (!bootstrap && has_sw && !(sw_uniform && sw_const > 0.)) ||
                               (bootstrap && balanced_subsample != 0);

        const int tree_workers = std::min(workers, n_estimators);
        const double est_work_ns = double(n_estimators) * double(n) * double(max_features) * 20.;

        // Direct uint8-domain fast CPU path: bypasses ForestDataset's 188 MB float32
        // transpose by scanning & quantizing X straight into qcol + qrow + CSC.
        const bool fast_v8_params =
            (!force_f64 && n >= 64 && n <= 65535 && classes >= 2 && classes <= 12 &&
             min_leaf == 1 && min_weight_fraction_leaf == 0. && min_decrease == 0. &&
             (!bootstrap || n_samples_bootstrap <= 65535) &&
             std::size_t(n) * std::size_t(d) <= (128u << 20));

        bool fast_u8_done = false;
        if (fast_v8_params && d <= 2048) {
            static std::mutex u8_cache_mu;
            static FastU8CpuDataset shared_u8_ds;
            std::unique_lock<std::mutex> cache_lk(u8_cache_mu, std::try_to_lock);
            FastU8CpuDataset local_u8_ds;
            FastU8CpuDataset& u8_ds = cache_lk.owns_lock() ? shared_u8_ds : local_u8_ds;
            if (u8_ds.build(x.data<const float>(), n, d, workers)) {
                const FastDsView ds_v = u8_ds.view(n, d, classes);
                FastModTable fm;
                fm.init(d + 16);

                struct FastWorkerWS {
                    FastCpuWS cws;
                    std::vector<CompactSample> bank0;
                    std::vector<CompactSample> bank1;
                };
                struct FastPool {
                    std::mutex mu;
                    std::vector<std::unique_ptr<FastWorkerWS>> fast_ws;
                    std::unique_ptr<FastWorkerWS> get_fast() {
                        std::lock_guard<std::mutex> lk(mu);
                        if (!fast_ws.empty()) {
                            auto p = std::move(fast_ws.back());
                            fast_ws.pop_back();
                            return p;
                        }
                        return std::make_unique<FastWorkerWS>();
                    }
                    void put_fast(std::unique_ptr<FastWorkerWS> p) {
                        std::lock_guard<std::mutex> lk(mu);
                        fast_ws.push_back(std::move(p));
                    }
                } fpool;

                std::atomic<bool> wide_w_overflow{false};
                parallel_for(std::size_t(n_estimators), tree_workers, est_work_ns, [&](std::size_t ti) {
                    if (wide_w_overflow.load(std::memory_order_relaxed)) return;
                    const std::uint32_t tseed = std::uint32_t(seed_ptr[ti]);
                    const unsigned split_seed = derive_splitter_seed(tseed);
                    ForestParams tp = base_params;
                    tp.min_weight_leaf = 0.;

                    auto fws = fpool.get_fast();
                    FastCpuWS& cws = fws->cws;
                    std::int32_t max_w = 1;
                    const std::int32_t* cnt_ptr = nullptr;
                    if (bootstrap) {
                        if (int(cws.boot_cnt.size()) < n) cws.boot_cnt.resize(std::size_t(n));
                        generate_bootstrap_counts(tseed, n, n_samples_bootstrap, cdf_ptr, cws.boot_cnt.data());
                        cnt_ptr = cws.boot_cnt.data();
                        for (int r = 0; r < n; ++r) {
                            if (cnt_ptr[r] > max_w) max_w = cnt_ptr[r];
                        }
                    }
                    if (max_w > 255) {
                        wide_w_overflow.store(true, std::memory_order_relaxed);
                        fpool.put_fast(std::move(fws));
                        return;
                    }
                    const unsigned wb = (max_w <= 15) ? 4u : 8u;
                    const std::uint32_t wm = (1u << wb) - 1u;
                    if (int(fws->bank0.size()) < n) {
                        fws->bank0.resize(std::size_t(n));
                        fws->bank1.resize(std::size_t(n));
                    }
                    CompactSample* b0 = fws->bank0.data();
                    CompactSample* b1 = fws->bank1.data();
                    FastFrame rf{0, 0, 0, 0, -1, false, 0, 0, {}};
                    int pos = 0;
                    if (bootstrap) {
                        for (int r = 0; r < n; ++r) {
                            const std::int32_t w = cnt_ptr[r];
                            if (w > 0) {
                                const std::uint32_t c = std::uint32_t(y_ptr[r]);
                                b0[pos++] = pack_compact_sample(std::uint32_t(r), c, std::uint32_t(w));
                                rf.cw[c] += w;
                                rf.total_w += w;
                            }
                        }
                    } else {
                        for (int r = 0; r < n; ++r) {
                            const std::uint32_t c = std::uint32_t(y_ptr[r]);
                            b0[pos++] = pack_compact_sample(std::uint32_t(r), c, 1u);
                            rf.cw[c] += 1;
                        }
                        rf.total_w = n;
                    }
                    rf.size = pos;
                    std::int64_t sq = 0;
                    for (int c = 0; c < classes; ++c) sq += rf.cw[c] * rf.cw[c];
                    rf.squares = sq;

                    std::uint16_t ord_stack[1024];
                    std::uint16_t* ord = ord_stack;
                    if (d > 1024) {
                        if (int(cws.ord_heap.size()) < d) cws.ord_heap.resize(std::size_t(d));
                        ord = cws.ord_heap.data();
                    }
                    for (int f = 0; f < d; ++f) ord[f] = std::uint16_t(f);

                    cws.stk_vec.clear();
                    cws.stk_vec.reserve(64u);
                    cws.stk_vec.push_back(rf);

                    auto& out = trees[ti];
                    out.nodes.clear();
                    out.counts_i32.clear();
                    out.counts_f64.clear();
                    out.weighted_f64 = false;
                    out.depth = 0;
                    const std::size_t est_nodes = (max_depth > 0 && max_depth <= 10)
                        ? std::size_t(1u << (max_depth + 1)) : std::size_t(std::min(n * 2, 14000));
                    out.nodes.reserve(est_nodes);
                    out.counts_i32.reserve(est_nodes * std::size_t(classes));
                    run_dfs_cpu_v8(ds_v, fm, tp, wb, wm, int(max_w), b0, b1, pos, ord,
                                   cws.stk_vec, split_seed, cws, out);
                    fpool.put_fast(std::move(fws));

                    if (!bootstrap && has_sw && sw_const != 1.) {
                        auto& bt = trees[ti];
                        bt.counts_f64.resize(bt.counts_i32.size());
                        for (std::size_t j = 0; j < bt.counts_i32.size(); ++j)
                            bt.counts_f64[j] = double(bt.counts_i32[j]) * sw_const;
                        bt.counts_i32.clear();
                        bt.weighted_f64 = true;
                    }
                });
                if (!wide_w_overflow.load(std::memory_order_relaxed)) {
                    fast_u8_done = true;
                }
            }
        }

        if (!fast_u8_done) {
        // Build shared read-only ForestDataset ONCE for the entire forest.
        ForestDataset dataset;
        const bool enable_binning = (n >= 64);
        dataset.build(x.data<const float>(), n, d, classes, workers, enable_binning);

        // Fast exact ARM64 NEON uint16 histogram path for ExactBinned/Binary datasets
        // (total_w <= 65535, 2 <= classes <= 12, min_leaf == 1, no impurity/weight floor).
        bool use_fast_v8 = (fast_v8_params && dataset.use_binning && !dataset.has_quantile_features);
        if (use_fast_v8) {
            for (int f = 0; f < d; ++f) {
                if (dataset.kind[std::size_t(f)] != FeatKind::Constant &&
                    dataset.exact_sep[std::size_t(f)] == 0u) {
                    use_fast_v8 = false;
                    break;
                }
            }
        }

        if (use_fast_v8) {
            RawVector<std::uint8_t> qrow(std::size_t(n) * std::size_t(d));
            build_qrow_blocked(dataset.qbin.data(), qrow.data(), n, d, workers);

            FastDsView ds_v;
            ds_v.rows = n;
            ds_v.features = d;
            ds_v.classes = classes;
            ds_v.qcol = dataset.qbin.data();
            ds_v.qrow = qrow.data();
            ds_v.bmin = dataset.bin_min.data();
            ds_v.kind = reinterpret_cast<const std::uint8_t*>(dataset.kind.data());
            ds_v.very_sparse = dataset.very_sparse.data();
            ds_v.csc_nnz = dataset.csc_nnz.data();
            ds_v.csc_off = dataset.csc_off.data();
            ds_v.csc_data = dataset.has_csc ? dataset.csc_data.data() : nullptr;
            ds_v.has_csc = dataset.has_csc;

            FastModTable fm;
            fm.init(d + 16);

            struct FastWorkerWS {
                FastCpuWS cws;
                std::vector<CompactSample> bank0;
                std::vector<CompactSample> bank1;
            };
            struct FastPool {
                std::mutex mu;
                std::vector<std::unique_ptr<FastWorkerWS>> fast_ws;
                std::vector<std::unique_ptr<IntTreeWorkspace>> int_ws;
                std::unique_ptr<FastWorkerWS> get_fast() {
                    std::lock_guard<std::mutex> lk(mu);
                    if (!fast_ws.empty()) {
                        auto p = std::move(fast_ws.back());
                        fast_ws.pop_back();
                        return p;
                    }
                    return std::make_unique<FastWorkerWS>();
                }
                void put_fast(std::unique_ptr<FastWorkerWS> p) {
                    std::lock_guard<std::mutex> lk(mu);
                    fast_ws.push_back(std::move(p));
                }
                std::unique_ptr<IntTreeWorkspace> get_int() {
                    std::lock_guard<std::mutex> lk(mu);
                    if (!int_ws.empty()) {
                        auto p = std::move(int_ws.back());
                        int_ws.pop_back();
                        return p;
                    }
                    return std::make_unique<IntTreeWorkspace>();
                }
                void put_int(std::unique_ptr<IntTreeWorkspace> p) {
                    std::lock_guard<std::mutex> lk(mu);
                    int_ws.push_back(std::move(p));
                }
            } fpool;

            parallel_for(std::size_t(n_estimators), tree_workers, est_work_ns, [&](std::size_t ti) {
                const std::uint32_t tseed = std::uint32_t(seed_ptr[ti]);
                const unsigned split_seed = derive_splitter_seed(tseed);
                ForestParams tp = base_params;
                tp.min_weight_leaf = 0.;

                auto fws = fpool.get_fast();
                FastCpuWS& cws = fws->cws;
                std::int32_t max_w = 1;
                const std::int32_t* cnt_ptr = nullptr;
                if (bootstrap) {
                    if (int(cws.boot_cnt.size()) < n) cws.boot_cnt.resize(std::size_t(n));
                    generate_bootstrap_counts(tseed, n, n_samples_bootstrap, cdf_ptr, cws.boot_cnt.data());
                    cnt_ptr = cws.boot_cnt.data();
                    for (int r = 0; r < n; ++r) {
                        if (cnt_ptr[r] > max_w) max_w = cnt_ptr[r];
                    }
                }
                if (max_w > 255) {
                    auto iws = fpool.get_int();
                    build_tree_int(dataset, y_ptr, cnt_ptr, tp, split_seed, *iws, trees[ti]);
                    fpool.put_int(std::move(iws));
                    fpool.put_fast(std::move(fws));
                } else {
                    const unsigned wb = (max_w <= 15) ? 4u : 8u;
                    const std::uint32_t wm = (1u << wb) - 1u;
                    if (int(fws->bank0.size()) < n) {
                        fws->bank0.resize(std::size_t(n));
                        fws->bank1.resize(std::size_t(n));
                    }
                    CompactSample* b0 = fws->bank0.data();
                    CompactSample* b1 = fws->bank1.data();
                    FastFrame rf{0, 0, 0, 0, -1, false, 0, 0, {}};
                    int pos = 0;
                    if (bootstrap) {
                        for (int r = 0; r < n; ++r) {
                            const std::int32_t w = cnt_ptr[r];
                            if (w > 0) {
                                const std::uint32_t c = std::uint32_t(y_ptr[r]);
                                b0[pos++] = pack_compact_sample(std::uint32_t(r), c, std::uint32_t(w));
                                rf.cw[c] += w;
                                rf.total_w += w;
                            }
                        }
                    } else {
                        for (int r = 0; r < n; ++r) {
                            const std::uint32_t c = std::uint32_t(y_ptr[r]);
                            b0[pos++] = pack_compact_sample(std::uint32_t(r), c, 1u);
                            rf.cw[c] += 1;
                        }
                        rf.total_w = n;
                    }
                    rf.size = pos;
                    std::int64_t sq = 0;
                    for (int c = 0; c < classes; ++c) sq += rf.cw[c] * rf.cw[c];
                    rf.squares = sq;

                    std::uint16_t ord_stack[1024];
                    std::uint16_t* ord = ord_stack;
                    if (d > 1024) {
                        if (int(cws.ord_heap.size()) < d) cws.ord_heap.resize(std::size_t(d));
                        ord = cws.ord_heap.data();
                    }
                    for (int f = 0; f < d; ++f) ord[f] = std::uint16_t(f);

                    cws.stk_vec.clear();
                    cws.stk_vec.reserve(64u);
                    cws.stk_vec.push_back(rf);

                    auto& out = trees[ti];
                    out.nodes.clear();
                    out.counts_i32.clear();
                    out.counts_f64.clear();
                    out.weighted_f64 = false;
                    out.depth = 0;
                    const std::size_t est_nodes = (max_depth > 0 && max_depth <= 10)
                        ? std::size_t(1u << (max_depth + 1)) : std::size_t(std::min(n * 2, 12000));
                    out.nodes.reserve(est_nodes);
                    out.counts_i32.reserve(est_nodes * std::size_t(classes));
                    run_dfs_cpu_v8(ds_v, fm, tp, wb, wm, int(max_w), b0, b1, pos, ord,
                                   cws.stk_vec, split_seed, cws, out);
                    fpool.put_fast(std::move(fws));
                }

                if (!bootstrap && has_sw && sw_const != 1.) {
                    auto& bt = trees[ti];
                    bt.counts_f64.resize(bt.counts_i32.size());
                    for (std::size_t j = 0; j < bt.counts_i32.size(); ++j)
                        bt.counts_f64[j] = double(bt.counts_i32[j]) * sw_const;
                    bt.counts_i32.clear();
                    bt.weighted_f64 = true;
                }
            });
        } else {

        // Use per-worker reusable workspaces indexed via atomic worker IDs or thread_local?
        // Allocate tree_workers workspaces and assign dynamically, or simply one workspace per
        // GCD worker? Since dispatch_apply_f doesn't expose a dense worker index, use a tiny
        // mutex-guarded pool of workspaces so memory is strictly O(tree_workers), never O(n_estimators)!
        struct Pool {
            std::mutex mu;
            std::vector<std::unique_ptr<IntTreeWorkspace>> int_ws;
            std::vector<std::unique_ptr<F64TreeWorkspace>> f64_ws;
            std::unique_ptr<IntTreeWorkspace> get_int() {
                std::lock_guard<std::mutex> lk(mu);
                if (!int_ws.empty()) {
                    auto p = std::move(int_ws.back());
                    int_ws.pop_back();
                    return p;
                }
                return std::make_unique<IntTreeWorkspace>();
            }
            void put_int(std::unique_ptr<IntTreeWorkspace> p) {
                std::lock_guard<std::mutex> lk(mu);
                int_ws.push_back(std::move(p));
            }
            std::unique_ptr<F64TreeWorkspace> get_f64() {
                std::lock_guard<std::mutex> lk(mu);
                if (!f64_ws.empty()) {
                    auto p = std::move(f64_ws.back());
                    f64_ws.pop_back();
                    return p;
                }
                return std::make_unique<F64TreeWorkspace>();
            }
            void put_f64(std::unique_ptr<F64TreeWorkspace> p) {
                std::lock_guard<std::mutex> lk(mu);
                f64_ws.push_back(std::move(p));
            }
        } pool;

        parallel_for(std::size_t(n_estimators), tree_workers, est_work_ns, [&](std::size_t ti) {
            const std::uint32_t tseed = std::uint32_t(seed_ptr[ti]);
            const unsigned split_seed = derive_splitter_seed(tseed);
            ForestParams tp = base_params;

            if (!force_f64) {
                std::vector<std::int32_t> counts;
                const std::int32_t* cnt_ptr = nullptr;
                std::int64_t total_w_i = n;
                std::int32_t max_w = 1;
                if (bootstrap) {
                    counts.resize(std::size_t(n));
                    generate_bootstrap_counts(tseed, n, n_samples_bootstrap, cdf_ptr, counts.data());
                    cnt_ptr = counts.data();
                    total_w_i = n_samples_bootstrap;
                    for (int i = 0; i < n; ++i)
                        if (counts[std::size_t(i)] > max_w) max_w = counts[std::size_t(i)];
                }
                const unsigned w_bits = std::max(1u, bit_width_u32(std::uint32_t(max_w)));
                const unsigned c_bits = (classes > 1) ? bit_width_u32(std::uint32_t(classes - 1)) : 0u;
                const bool pack_ok = (w_bits + c_bits <= 32u) && (total_w_i <= INT32_MAX);

                if (pack_ok) {
                    tp.min_weight_leaf = min_weight_fraction_leaf * double(total_w_i);
                    auto ws = pool.get_int();
                    build_tree_int(dataset, y_ptr, cnt_ptr, tp, split_seed, *ws, trees[ti]);
                    pool.put_int(std::move(ws));
                    // Scale uniform non-unit weights if bootstrap=False & sw_uniform & sw_const != 1.0
                    if (!bootstrap && has_sw && sw_const != 1.) {
                        auto& bt = trees[ti];
                        bt.counts_f64.resize(bt.counts_i32.size());
                        for (std::size_t j = 0; j < bt.counts_i32.size(); ++j)
                            bt.counts_f64[j] = double(bt.counts_i32[j]) * sw_const;
                        bt.counts_i32.clear();
                        bt.weighted_f64 = true;
                    }
                    return;
                }
                // Rare overflow fallback: promote integer counts to float64 builder.
                std::vector<double> w_f64(static_cast<std::size_t>(n));
                double tw = 0.;
                if (bootstrap) {
                    for (int i = 0; i < n; ++i) {
                        w_f64[std::size_t(i)] = double(counts[std::size_t(i)]);
                        tw += w_f64[std::size_t(i)];
                    }
                } else {
                    for (int i = 0; i < n; ++i) {
                        w_f64[std::size_t(i)] = has_sw ? sw_const : 1.;
                        tw += w_f64[std::size_t(i)];
                    }
                }
                tp.min_weight_leaf = min_weight_fraction_leaf * tw;
                auto ws = pool.get_f64();
                build_tree_f64(dataset, y_ptr, w_f64.data(), tp, split_seed, *ws, trees[ti]);
                pool.put_f64(std::move(ws));
                return;
            }

            // Float64 weight path: bootstrap=False weighted OR balanced_subsample.
            std::vector<double> w_f64(std::size_t(n), 0.);
            double tw = 0.;
            if (bootstrap) {
                std::vector<std::int32_t> counts(static_cast<std::size_t>(n));
                generate_bootstrap_counts(tseed, n, n_samples_bootstrap, cdf_ptr, counts.data());
                // balanced_subsample: class_w[c] = n_samples_bootstrap / (n_present * sub_cnt[c])
                std::vector<std::int64_t> sub_cnt(std::size_t(classes), 0);
                for (int i = 0; i < n; ++i) sub_cnt[std::size_t(y_ptr[i])] += counts[std::size_t(i)];
                int n_present = 0;
                for (int c = 0; c < classes; ++c)
                    if (sub_cnt[std::size_t(c)] > 0) ++n_present;
                std::vector<double> cw(std::size_t(classes), 0.);
                for (int c = 0; c < classes; ++c) {
                    if (sub_cnt[std::size_t(c)] > 0)
                        cw[std::size_t(c)] = double(n_samples_bootstrap) /
                                             (double(n_present) * double(sub_cnt[std::size_t(c)]));
                }
                for (int i = 0; i < n; ++i) {
                    const double w = double(counts[std::size_t(i)]) * cw[std::size_t(y_ptr[i])];
                    w_f64[std::size_t(i)] = w;
                    tw += w;
                }
            } else {
                for (int i = 0; i < n; ++i) {
                    w_f64[std::size_t(i)] = sw_ptr[i];
                    tw += sw_ptr[i];
                }
            }
            tp.min_weight_leaf = min_weight_fraction_leaf * tw;
            auto ws = pool.get_f64();
            build_tree_f64(dataset, y_ptr, w_f64.data(), tp, split_seed, *ws, trees[ti]);
            pool.put_f64(std::move(ws));
        });
        }
        }
    } catch (...) {
        error = std::current_exception();
    }
    Py_END_ALLOW_THREADS

    if (error) return raise_exception(error);

    return pack_trees_to_python(trees, n_estimators, workers);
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

    Py_BEGIN_ALLOW_THREADS
    MT19937 rng(tree_seed);
    if (!has_sw) {
        for (int i = 0; i < n_samples_bootstrap; ++i) {
            dst[i] = std::int32_t(rng.randint(std::uint32_t(n_samples)));
        }
    } else {
        const double* w = sw.data<const double>();
        double sum = 0.;
        for (int i = 0; i < n_samples; ++i) sum += w[i];
        std::vector<double> cdf(static_cast<std::size_t>(n_samples));
        double acc = 0.;
        for (int i = 0; i < n_samples; ++i) {
            acc += w[i] / sum;
            cdf[std::size_t(i)] = acc;
        }
        const double last = cdf[std::size_t(n_samples - 1)];
        if (last > 0.) for (double& v : cdf) v /= last;
        for (int i = 0; i < n_samples_bootstrap; ++i) {
            const double u = rng.random_sample();
            const auto it = std::upper_bound(cdf.begin(), cdf.end(), u);
            int idx = int(it - cdf.begin());
            if (idx >= n_samples) idx = n_samples - 1;
            dst[i] = std::int32_t(idx);
        }
    }
    Py_END_ALLOW_THREADS
    return out;
}

// ---------------------------------------------------------------------------
// Flat BFS Forest Query Plan (16-byte QueryNode32 / QueryNode64)
// ---------------------------------------------------------------------------

struct alignas(16) ForestNode32 {
    std::uint32_t column;  // bit 31 = leaf; low 31 bits = raw leaf id (leaf) or feature index (branch)
    std::uint32_t child;   // branch: bit 31 = nan_goes_right, low 31 bits = left BFS idx (relative to tree_offset)
                           // leaf (K > 2): leaf index into leaf_probs (in units of K doubles)
    union {
        float threshold;   // branch
        double p0;         // leaf when K == 2 (inline class-0 probability!)
    };
};

struct alignas(16) ForestNode64 {
    std::uint32_t column;
    std::uint32_t child;
    union {
        double cutoff;     // branch: exact f64->f32 rounding cutoff
        double p0;         // leaf when K == 2
    };
};

static_assert(sizeof(ForestNode32) == 16 && sizeof(ForestNode64) == 16);

struct ForestCpuPlan {
    std::vector<ForestNode32> nodes32;
    std::vector<ForestNode64> nodes64;
    std::vector<std::uint32_t> tree_offsets;
    std::vector<double> leaf_probs;  // used when n_classes > 2; size = total_leaves * n_classes
    std::uint32_t n_trees = 0;
    std::uint32_t n_features = 0;
    std::uint32_t n_classes = 0;
};

void destroy_forest_plan(PyObject* capsule) {
    auto* plan = static_cast<ForestCpuPlan*>(PyCapsule_GetPointer(capsule, forest_query_capsule));
    if (!plan) {
        PyErr_Clear();
        return;
    }
    delete plan;
}

inline Node load_packed_node(const char* bytes, Index id) noexcept {
    Node node;
    std::memcpy(&node, bytes + std::size_t(id) * sizeof(Node), sizeof(Node));
    return node;
}

PyObject* prepare_query(PyObject*, PyObject* args) {
    PyObject *packed_list, *values_list;
    PyObject *f64_flags_obj = Py_None;
    int n_features, n_classes;
    int is_counts = 0;
    int n_threads = 0;
    if (!PyArg_ParseTuple(args, "O!O!ii|pOi", &PyList_Type, &packed_list,
                          &PyList_Type, &values_list, &n_features, &n_classes,
                          &is_counts, &f64_flags_obj, &n_threads)) {
        return nullptr;
    }
    const Py_ssize_t n_trees = PyList_GET_SIZE(packed_list);
    if (n_trees <= 0 || PyList_GET_SIZE(values_list) != n_trees || n_features <= 0 || n_classes <= 0) {
        PyErr_SetString(PyExc_ValueError, "invalid forest query plan inputs");
        return nullptr;
    }

    std::vector<const char*> packed_ptrs(static_cast<std::size_t>(n_trees));
    std::vector<std::size_t> node_counts(static_cast<std::size_t>(n_trees));
    std::vector<const char*> raw_ptrs(static_cast<std::size_t>(n_trees), nullptr);
    std::vector<std::uint8_t> is_f64_tree(static_cast<std::size_t>(n_trees), 0u);
    std::vector<Buffer> val_bufs(static_cast<std::size_t>(n_trees));
    std::size_t total_nodes = 0;
    std::size_t total_leaves = 0;

    if (is_counts && f64_flags_obj != Py_None) {
        if (!PyList_Check(f64_flags_obj) || PyList_GET_SIZE(f64_flags_obj) != n_trees) {
            PyErr_SetString(PyExc_ValueError, "invalid f64_flags list");
            return nullptr;
        }
        for (Py_ssize_t t = 0; t < n_trees; ++t) {
            is_f64_tree[std::size_t(t)] = PyObject_IsTrue(PyList_GET_ITEM(f64_flags_obj, t)) ? 1u : 0u;
        }
    }

    for (Py_ssize_t t = 0; t < n_trees; ++t) {
        PyObject* p_obj = PyList_GET_ITEM(packed_list, t);
        PyObject* v_obj = PyList_GET_ITEM(values_list, t);
        if (!PyBytes_Check(p_obj)) {
            PyErr_SetString(PyExc_ValueError, "packed tree must be bytes");
            return nullptr;
        }
        const Py_ssize_t nbytes = PyBytes_GET_SIZE(p_obj);
        if (nbytes <= 0 || (nbytes % Py_ssize_t(sizeof(Node))) != 0) {
            PyErr_SetString(PyExc_ValueError, "invalid packed tree size");
            return nullptr;
        }
        const std::size_t cnt = std::size_t(nbytes) / sizeof(Node);
        if (is_counts) {
            if (!PyBytes_Check(v_obj)) {
                PyErr_SetString(PyExc_ValueError, "raw counts must be bytes");
                return nullptr;
            }
            const std::size_t elem_sz = is_f64_tree[std::size_t(t)] ? sizeof(double) : sizeof(std::int32_t);
            if (std::size_t(PyBytes_GET_SIZE(v_obj)) != cnt * std::size_t(n_classes) * elem_sz) {
                PyErr_SetString(PyExc_ValueError, "raw counts size mismatch");
                return nullptr;
            }
            raw_ptrs[std::size_t(t)] = PyBytes_AS_STRING(v_obj);
        } else {
            if (!get_buffer(v_obj, val_bufs[std::size_t(t)], false, "tree.value", DType::f64, 0))
                return nullptr;
            if (std::size_t(val_bufs[std::size_t(t)].count()) != cnt * std::size_t(n_classes)) {
                PyErr_SetString(PyExc_ValueError, "tree.value size mismatch");
                return nullptr;
            }
        }
        packed_ptrs[std::size_t(t)] = PyBytes_AS_STRING(p_obj);
        node_counts[std::size_t(t)] = cnt;
        total_nodes += cnt;
        total_leaves += (cnt + 1u) / 2u;
    }

    if (total_nodes > std::size_t(INT32_MAX)) {
        PyErr_NoMemory();
        return nullptr;
    }

    const int workers = (n_threads > 0)
        ? mlx_radius::clamp_threads(n_threads)
        : int(std::max(1u, std::thread::hardware_concurrency()));

    std::unique_ptr<ForestCpuPlan> plan;
    std::exception_ptr error;
    Py_BEGIN_ALLOW_THREADS
    try {
        plan = std::make_unique<ForestCpuPlan>();
        plan->n_trees = std::uint32_t(n_trees);
        plan->n_features = std::uint32_t(n_features);
        plan->n_classes = std::uint32_t(n_classes);
        plan->nodes32.resize(total_nodes);
        plan->nodes64.resize(total_nodes);
        plan->tree_offsets.resize(std::size_t(n_trees));

        std::vector<std::size_t> leaf_offsets(static_cast<std::size_t>(n_trees));
        std::size_t off = 0, loff = 0;
        for (Py_ssize_t t = 0; t < n_trees; ++t) {
            plan->tree_offsets[std::size_t(t)] = std::uint32_t(off);
            leaf_offsets[std::size_t(t)] = loff;
            off += node_counts[std::size_t(t)];
            loff += (node_counts[std::size_t(t)] + 1u) / 2u;
        }
        if (n_classes > 2) plan->leaf_probs.resize(total_leaves * std::size_t(n_classes));

        parallel_for(std::size_t(n_trees), std::min(workers, int(n_trees)),
                     double(total_nodes) * 18., [&](std::size_t t) {
            const char* bytes = packed_ptrs[t];
            const std::size_t count = node_counts[t];
            const std::size_t max_leaves = (count + 1u) / 2u;
            const std::size_t base_off = std::size_t(plan->tree_offsets[t]);
            const std::size_t base_leaf = leaf_offsets[t];
            const bool f64_c = is_f64_tree[t] != 0u;
            const std::int32_t* cnt32 = (is_counts && !f64_c)
                ? reinterpret_cast<const std::int32_t*>(raw_ptrs[t]) : nullptr;
            const double* cnt64 = (is_counts && f64_c)
                ? reinterpret_cast<const double*>(raw_ptrs[t]) : nullptr;
            const double* vals = (!is_counts) ? val_bufs[t].data<const double>() : nullptr;

            std::vector<std::uint32_t> ids;
            ids.reserve(count);
            ids.push_back(0u);
            std::vector<unsigned char> seen(count, 0u);
            seen[0] = 1u;

            ForestNode32* dst32 = plan->nodes32.data() + base_off;
            ForestNode64* dst64 = plan->nodes64.data() + base_off;
            std::size_t leaf_local = 0;

            for (std::size_t i = 0; i < ids.size(); ++i) {
                const std::uint32_t id = ids[i];
                const Node p = load_packed_node(bytes, Index(id));
                if (p.left == -1) {
                    if (p.right != -1) throw InputError("invalid leaf");
                    if (leaf_local >= max_leaves) throw InputError("invalid leaf count");
                    ForestNode32 n32{};
                    ForestNode64 n64{};
                    n32.column = n64.column = query_leaf_bit | id;
                    if (n_classes == 2) {
                        double p0;
                        if (is_counts) {
                            if (f64_c) {
                                const double c0 = cnt64[std::size_t(id) * 2u];
                                const double c1 = cnt64[std::size_t(id) * 2u + 1u];
                                p0 = c0 / (c0 + c1);
                            } else {
                                const double c0 = double(cnt32[std::size_t(id) * 2u]);
                                const double c1 = double(cnt32[std::size_t(id) * 2u + 1u]);
                                p0 = c0 / (c0 + c1);
                            }
                        } else {
                            p0 = vals[std::size_t(id) * 2u];
                        }
                        n32.p0 = n64.p0 = p0;
                        n32.child = n64.child = 0u;
                    } else if (n_classes == 1) {
                        n32.p0 = n64.p0 = is_counts ? 1. : vals[std::size_t(id)];
                        n32.child = n64.child = 0u;
                    } else {
                        const std::uint32_t leaf_idx = std::uint32_t(base_leaf + leaf_local);
                        double* dst_p = plan->leaf_probs.data() + std::size_t(leaf_idx) * std::size_t(n_classes);
                        if (is_counts) {
                            double tot = 0.;
                            if (f64_c) {
                                const double* sp = cnt64 + std::size_t(id) * std::size_t(n_classes);
                                for (int c = 0; c < n_classes; ++c) tot += sp[c];
                                const double inv = 1. / tot;
                                for (int c = 0; c < n_classes; ++c) dst_p[c] = sp[c] * inv;
                            } else {
                                const std::int32_t* sp = cnt32 + std::size_t(id) * std::size_t(n_classes);
                                for (int c = 0; c < n_classes; ++c) tot += double(sp[c]);
                                const double inv = 1. / tot;
                                for (int c = 0; c < n_classes; ++c) dst_p[c] = double(sp[c]) * inv;
                            }
                        } else {
                            const double* src_p = vals + std::size_t(id) * std::size_t(n_classes);
                            std::memcpy(dst_p, src_p, std::size_t(n_classes) * sizeof(double));
                        }
                        n32.child = n64.child = leaf_idx;
                    }
                    ++leaf_local;
                    dst32[i] = n32;
                    dst64[i] = n64;
                    continue;
                }
                if (p.left <= int(id) || p.right <= int(id) || std::size_t(p.left) >= count ||
                    std::size_t(p.right) >= count || p.left == p.right ||
                    seen[std::size_t(p.left)] || seen[std::size_t(p.right)] ||
                    p.feature < 0 || std::uint32_t(p.feature) >= plan->n_features ||
                    !std::isfinite(p.threshold) || std::abs(p.threshold) > std::numeric_limits<float>::max()) {
                    throw InputError("invalid tree node");
                }
                seen[std::size_t(p.left)] = seen[std::size_t(p.right)] = 1u;
                const std::uint32_t nan_right =
                    (load_packed_node(bytes, p.left).samples <= load_packed_node(bytes, p.right).samples)
                    ? query_leaf_bit : 0u;
                const std::uint32_t child_slot = std::uint32_t(ids.size()) | nan_right;
                ids.push_back(std::uint32_t(p.left));
                ids.push_back(std::uint32_t(p.right));

                float f = float(p.threshold);
                if (double(f) > p.threshold) f = std::nextafter(f, -INFINITY);
                ForestNode32 n32{};
                n32.column = std::uint32_t(p.feature);
                n32.child = child_slot;
                n32.threshold = f;
                dst32[i] = n32;

                const float upper = std::nextafter(f, INFINITY);
                double cutoff = std::isinf(upper) ? (std::ldexp(1., 128) - std::ldexp(1., 103))
                                                   : (double(f) + double(upper)) * .5;
                std::uint32_t bits;
                std::memcpy(&bits, &f, sizeof(bits));
                if (bits & 1u) cutoff = std::nextafter(cutoff, -INFINITY);
                ForestNode64 n64{};
                n64.column = std::uint32_t(p.feature);
                n64.child = child_slot;
                n64.cutoff = cutoff;
                dst64[i] = n64;
            }
            if (ids.size() != count) throw InputError("unreachable tree nodes");
        });
    } catch (...) {
        error = std::current_exception();
    }
    Py_END_ALLOW_THREADS

    if (error) return raise_exception(error);
    PyObject* capsule = PyCapsule_New(plan.get(), forest_query_capsule, destroy_forest_plan);
    if (capsule) plan.release();
    return capsule;
}

// NEON finite validation matching _tree_cpu_native.cpp exactly.
template <class T>
inline bool finite_coordinates(const T* values, std::size_t size) noexcept {
    std::size_t pos = 0;
#if defined(__aarch64__)
    uint32x4_t largest = vdupq_n_u32(0);
    const uint32x4_t magnitude = vdupq_n_u32(0x7fffffffU);
    if constexpr (std::is_same_v<T, float>) {
        uint32x4_t group[4]{};
        for (; size - pos >= 16; pos += 16) {
            for (int k = 0; k < 4; ++k) {
                uint32x4_t v = vreinterpretq_u32_f32(vld1q_f32(values + pos + 4 * k));
                group[k] = vmaxq_u32(group[k], vandq_u32(v, magnitude));
            }
        }
        largest = vmaxq_u32(vmaxq_u32(group[0], group[1]), vmaxq_u32(group[2], group[3]));
    } else {
        uint32x4_t group[2]{};
        for (; size - pos >= 8; pos += 8) {
            float32x4_t v0 = vcombine_f32(vcvt_f32_f64(vld1q_f64(values + pos)),
                                          vcvt_f32_f64(vld1q_f64(values + pos + 2)));
            float32x4_t v1 = vcombine_f32(vcvt_f32_f64(vld1q_f64(values + pos + 4)),
                                          vcvt_f32_f64(vld1q_f64(values + pos + 6)));
            group[0] = vmaxq_u32(group[0], vandq_u32(vreinterpretq_u32_f32(v0), magnitude));
            group[1] = vmaxq_u32(group[1], vandq_u32(vreinterpretq_u32_f32(v1), magnitude));
        }
        largest = vmaxq_u32(group[0], group[1]);
    }
    for (; size - pos >= 4; pos += 4) {
        float32x4_t v;
        if constexpr (std::is_same_v<T, float>) {
            v = vld1q_f32(values + pos);
        } else {
            v = vcombine_f32(vcvt_f32_f64(vld1q_f64(values + pos)),
                             vcvt_f32_f64(vld1q_f64(values + pos + 2)));
        }
        largest = vmaxq_u32(largest, vandq_u32(vreinterpretq_u32_f32(v), magnitude));
    }
    if (vmaxvq_u32(largest) >= 0x7f800000U) return false;
#endif
    for (; pos < size; ++pos)
        if (!std::isfinite(static_cast<float>(values[pos]))) return false;
    return true;
}

template <class T, class QNode, bool check_finite>
inline std::uint32_t step_node(const QNode& n, const T* __restrict row) noexcept {
    const T v = row[n.column];
    T thr;
    if constexpr (std::is_same_v<T, float>) thr = n.threshold;
    else thr = n.cutoff;
    std::uint32_t go_right;
    if constexpr (check_finite) {
        go_right = std::uint32_t(v > thr);
    } else {
        go_right = std::isnan(v) ? (n.child >> 31) : std::uint32_t(v > thr);
    }
    return (n.child & 0x7fffffffu) + go_right;
}

// Mode: 0 = predict_proba (float64 [rows, K]), 1 = predict (payload or intp [rows]), 2 = apply (intp [rows, T])
template <class T, class QNode, bool check_finite>
bool traverse_forest_impl(const ForestCpuPlan& plan, const T* __restrict data,
                          Py_ssize_t rows, int mode, const char* payload, std::size_t width,
                          char* __restrict out_raw, int workers) {
    const Py_ssize_t features = Py_ssize_t(plan.n_features);
    const std::uint32_t n_trees = plan.n_trees;
    const std::uint32_t n_classes = plan.n_classes;
    const QNode* __restrict all_nodes = nullptr;
    if constexpr (std::is_same_v<QNode, ForestNode32>) all_nodes = plan.nodes32.data();
    else all_nodes = plan.nodes64.data();
    const std::uint32_t* __restrict offsets = plan.tree_offsets.data();
    const double* __restrict lprobs = plan.leaf_probs.data();
    const double inv_t = 1. / double(n_trees);

    // L2-resident tree-slab path for large forests (> 2 MB of tree nodes) and large queries:
    // keeps active trees locked in shared L2 cache across all rows in each worker's chunk!
    const std::size_t forest_bytes = plan.nodes32.size() * sizeof(ForestNode32);
    const double est_ns = double(rows) * double(n_trees) * 20.;
    std::atomic<bool> valid{true};

    if (mode != 2 && n_classes >= 2 && forest_bytes > 2u * 1024u * 1024u && rows >= 512) {
        const std::size_t avg_tree_bytes = std::max<std::size_t>(16u, forest_bytes / n_trees);
        const std::uint32_t slab_trees = std::max<std::uint32_t>(
            1u, std::min<std::uint32_t>(n_trees, std::uint32_t((2u * 1024u * 1024u) / avg_tree_bytes)));
        const Py_ssize_t n_chunks = std::min<Py_ssize_t>(workers, (rows + 63) / 64);

        parallel_for(std::size_t(n_chunks), workers, est_ns, [&](std::size_t ci) {
            const Py_ssize_t r0 = Py_ssize_t(std::int64_t(ci) * rows / n_chunks);
            const Py_ssize_t r1 = Py_ssize_t(std::int64_t(ci + 1) * rows / n_chunks);
            const Py_ssize_t m = r1 - r0;
            if (m <= 0) return;

            if constexpr (check_finite) {
                if (!finite_coordinates(data + r0 * features, std::size_t(m * features))) {
                    valid.store(false, std::memory_order_relaxed);
                    return;
                }
            }

            if (n_classes == 2) {
                std::vector<double> acc0(static_cast<std::size_t>(m), 0.);
                std::vector<double> acc1(static_cast<std::size_t>(m), 0.);
                for (std::uint32_t ts = 0; ts < n_trees; ts += slab_trees) {
                    const std::uint32_t te = std::min(ts + slab_trees, n_trees);
                    for (std::uint32_t t = ts; t < te; ++t) {
                        const QNode* __restrict qn = all_nodes + offsets[t];
                        Py_ssize_t idx = 0;
                        constexpr int lanes = 16;
                        for (; m - idx >= lanes; idx += lanes) {
                            std::uint32_t ids[lanes]{};
                            const T* rptrs[lanes];
                            for (int l = 0; l < lanes; ++l) rptrs[l] = data + (r0 + idx + l) * features;
                            while (true) {
                                QNode batch[lanes];
                                std::uint32_t any_leaf = 0u;
                                for (int l = 0; l < lanes; ++l) {
                                    batch[l] = qn[ids[l]];
                                    any_leaf |= batch[l].column;
                                }
                                if (any_leaf & query_leaf_bit) break;
                                for (int l = 0; l < lanes; ++l) {
                                    const std::uint32_t nxt = step_node<T, QNode, check_finite>(batch[l], rptrs[l]);
                                    ids[l] = nxt;
                                    __builtin_prefetch(qn + nxt, 0, 1);
                                }
                            }
                            for (int l = 0; l < lanes; ++l) {
                                QNode n = qn[ids[l]];
                                while (!(n.column & query_leaf_bit))
                                    n = qn[step_node<T, QNode, check_finite>(n, rptrs[l])];
                                const double p0 = n.p0;
                                acc0[std::size_t(idx + l)] += p0;
                                acc1[std::size_t(idx + l)] += (1. - p0);
                            }
                        }
                        for (; idx < m; ++idx) {
                            const T* row = data + (r0 + idx) * features;
                            QNode n = qn[0];
                            while (!(n.column & query_leaf_bit))
                                n = qn[step_node<T, QNode, check_finite>(n, row)];
                            const double p0 = n.p0;
                            acc0[std::size_t(idx)] += p0;
                            acc1[std::size_t(idx)] += (1. - p0);
                        }
                    }
                }
                if (mode == 0) {
                    auto* dst = reinterpret_cast<double*>(out_raw) + r0 * 2;
                    for (Py_ssize_t idx = 0; idx < m; ++idx) {
                        dst[idx * 2] = acc0[std::size_t(idx)] * inv_t;
                        dst[idx * 2 + 1] = acc1[std::size_t(idx)] * inv_t;
                    }
                } else if (!payload) {
                    auto* dst = reinterpret_cast<Py_ssize_t*>(out_raw) + r0;
                    for (Py_ssize_t idx = 0; idx < m; ++idx)
                        dst[idx] = (acc1[std::size_t(idx)] > acc0[std::size_t(idx)]) ? 1 : 0;
                } else {
                    char* dst = out_raw + std::size_t(r0) * width;
                    for (Py_ssize_t idx = 0; idx < m; ++idx) {
                        const std::size_t cls = (acc1[std::size_t(idx)] > acc0[std::size_t(idx)]) ? 1u : 0u;
                        std::memcpy(dst + std::size_t(idx) * width, payload + cls * width, width);
                    }
                }
                return;
            }

            // General multiclass (K >= 3) L2-resident tree slabs!
            const std::size_t k = std::size_t(n_classes);
            std::vector<double> acc(static_cast<std::size_t>(m) * k, 0.);
            for (std::uint32_t ts = 0; ts < n_trees; ts += slab_trees) {
                const std::uint32_t te = std::min(ts + slab_trees, n_trees);
                for (std::uint32_t t = ts; t < te; ++t) {
                    const QNode* __restrict qn = all_nodes + offsets[t];
                    Py_ssize_t idx = 0;
                    constexpr int lanes = 16;
                    for (; m - idx >= lanes; idx += lanes) {
                        std::uint32_t ids[lanes]{};
                        const T* rptrs[lanes];
                        for (int l = 0; l < lanes; ++l) rptrs[l] = data + (r0 + idx + l) * features;
                        while (true) {
                            QNode batch[lanes];
                            std::uint32_t any_leaf = 0u;
                            for (int l = 0; l < lanes; ++l) {
                                batch[l] = qn[ids[l]];
                                any_leaf |= batch[l].column;
                            }
                            if (any_leaf & query_leaf_bit) break;
                            for (int l = 0; l < lanes; ++l) {
                                const std::uint32_t nxt = step_node<T, QNode, check_finite>(batch[l], rptrs[l]);
                                ids[l] = nxt;
                                __builtin_prefetch(qn + nxt, 0, 1);
                            }
                        }
                        for (int l = 0; l < lanes; ++l) {
                            QNode n = qn[ids[l]];
                            while (!(n.column & query_leaf_bit))
                                n = qn[step_node<T, QNode, check_finite>(n, rptrs[l])];
                            const double* __restrict p = lprobs + std::size_t(n.child) * k;
                            double* __restrict a = acc.data() + std::size_t(idx + l) * k;
                            for (std::size_t c = 0; c < k; ++c) a[c] += p[c];
                        }
                    }
                    for (; idx < m; ++idx) {
                        const T* row = data + (r0 + idx) * features;
                        QNode n = qn[0];
                        while (!(n.column & query_leaf_bit))
                            n = qn[step_node<T, QNode, check_finite>(n, row)];
                        const double* __restrict p = lprobs + std::size_t(n.child) * k;
                        double* __restrict a = acc.data() + std::size_t(idx) * k;
                        for (std::size_t c = 0; c < k; ++c) a[c] += p[c];
                    }
                }
            }
            if (mode == 0) {
                auto* dst = reinterpret_cast<double*>(out_raw) + std::size_t(r0) * k;
                const std::size_t total = std::size_t(m) * k;
                for (std::size_t j = 0; j < total; ++j) dst[j] = acc[j] * inv_t;
            } else if (!payload) {
                auto* dst = reinterpret_cast<Py_ssize_t*>(out_raw) + r0;
                for (Py_ssize_t idx = 0; idx < m; ++idx) {
                    const double* a = acc.data() + std::size_t(idx) * k;
                    std::size_t best_c = 0;
                    double best_v = a[0];
                    for (std::size_t c = 1; c < k; ++c) {
                        if (a[c] > best_v) { best_v = a[c]; best_c = c; }
                    }
                    dst[idx] = Py_ssize_t(best_c);
                }
            } else {
                char* dst = out_raw + std::size_t(r0) * width;
                for (Py_ssize_t idx = 0; idx < m; ++idx) {
                    const double* a = acc.data() + std::size_t(idx) * k;
                    std::size_t best_c = 0;
                    double best_v = a[0];
                    for (std::size_t c = 1; c < k; ++c) {
                        if (a[c] > best_v) { best_v = a[c]; best_c = c; }
                    }
                    std::memcpy(dst + std::size_t(idx) * width, payload + best_c * width, width);
                }
            }
        });
        return valid.load(std::memory_order_relaxed);
    }

    // Tile rows into L1D-friendly blocks so tree roots stay hot across rows in the block.
    constexpr Py_ssize_t block = 128;
    const Py_ssize_t n_blocks = (rows + block - 1) / block;

    parallel_for(std::size_t(n_blocks), workers, est_ns, [&](std::size_t bi) {
        const Py_ssize_t r0 = Py_ssize_t(bi) * block;
        const Py_ssize_t r1 = std::min(r0 + block, rows);
        const Py_ssize_t m = r1 - r0;

        if constexpr (check_finite) {
            if (!finite_coordinates(data + r0 * features, std::size_t(m * features))) {
                valid.store(false, std::memory_order_relaxed);
                return;
            }
        }

        if (mode == 2) {
            // apply: output intp[rows, n_trees]
            auto* out_ids = reinterpret_cast<Py_ssize_t*>(out_raw);
            for (std::uint32_t t = 0; t < n_trees; ++t) {
                const QNode* __restrict qn = all_nodes + offsets[t];
                Py_ssize_t i = r0;
                constexpr int lanes = 8;
                for (; r1 - i >= lanes; i += lanes) {
                    std::uint32_t ids[lanes]{};
                    const T* rptrs[lanes];
                    for (int l = 0; l < lanes; ++l) rptrs[l] = data + (i + l) * features;
                    while (true) {
                        QNode batch[lanes];
                        std::uint32_t any_leaf = 0u;
                        for (int l = 0; l < lanes; ++l) {
                            batch[l] = qn[ids[l]];
                            any_leaf |= batch[l].column;
                        }
                        if (any_leaf & query_leaf_bit) break;
                        for (int l = 0; l < lanes; ++l) ids[l] = step_node<T, QNode, check_finite>(batch[l], rptrs[l]);
                    }
                    for (int l = 0; l < lanes; ++l) {
                        QNode n = qn[ids[l]];
                        while (!(n.column & query_leaf_bit)) n = qn[step_node<T, QNode, check_finite>(n, rptrs[l])];
                        out_ids[(i + l) * Py_ssize_t(n_trees) + Py_ssize_t(t)] =
                            Py_ssize_t(n.column & 0x7fffffffu);
                    }
                }
                for (; i < r1; ++i) {
                    const T* row = data + i * features;
                    QNode n = qn[0];
                    while (!(n.column & query_leaf_bit)) n = qn[step_node<T, QNode, check_finite>(n, row)];
                    out_ids[i * Py_ssize_t(n_trees) + Py_ssize_t(t)] = Py_ssize_t(n.column & 0x7fffffffu);
                }
            }
            return;
        }

        // Binary fast path: inline p0 in every leaf, zero leaf_probs lookup!
        if (n_classes == 2) {
            double acc0[block]{};
            double acc1[block]{};
            for (std::uint32_t t = 0; t < n_trees; ++t) {
                const QNode* __restrict qn = all_nodes + offsets[t];
                Py_ssize_t idx = 0;
                constexpr int lanes = 8;
                for (; m - idx >= lanes; idx += lanes) {
                    std::uint32_t ids[lanes]{};
                    const T* rptrs[lanes];
                    for (int l = 0; l < lanes; ++l) rptrs[l] = data + (r0 + idx + l) * features;
                    while (true) {
                        QNode batch[lanes];
                        std::uint32_t any_leaf = 0u;
                        for (int l = 0; l < lanes; ++l) {
                            batch[l] = qn[ids[l]];
                            any_leaf |= batch[l].column;
                        }
                        if (any_leaf & query_leaf_bit) break;
                        for (int l = 0; l < lanes; ++l) ids[l] = step_node<T, QNode, check_finite>(batch[l], rptrs[l]);
                    }
                    for (int l = 0; l < lanes; ++l) {
                        QNode n = qn[ids[l]];
                        while (!(n.column & query_leaf_bit)) n = qn[step_node<T, QNode, check_finite>(n, rptrs[l])];
                        const double p0 = n.p0;
                        acc0[idx + l] += p0;
                        acc1[idx + l] += (1. - p0);
                    }
                }
                for (; idx < m; ++idx) {
                    const T* row = data + (r0 + idx) * features;
                    QNode n = qn[0];
                    while (!(n.column & query_leaf_bit)) n = qn[step_node<T, QNode, check_finite>(n, row)];
                    const double p0 = n.p0;
                    acc0[idx] += p0;
                    acc1[idx] += (1. - p0);
                }
            }
            if (mode == 0) {
                auto* dst = reinterpret_cast<double*>(out_raw) + r0 * 2;
                for (Py_ssize_t idx = 0; idx < m; ++idx) {
                    dst[idx * 2] = acc0[idx] * inv_t;
                    dst[idx * 2 + 1] = acc1[idx] * inv_t;
                }
            } else if (!payload) {
                auto* dst = reinterpret_cast<Py_ssize_t*>(out_raw) + r0;
                for (Py_ssize_t idx = 0; idx < m; ++idx) dst[idx] = (acc1[idx] > acc0[idx]) ? 1 : 0;
            } else {
                char* dst = out_raw + std::size_t(r0) * width;
                for (Py_ssize_t idx = 0; idx < m; ++idx) {
                    const std::size_t cls = (acc1[idx] > acc0[idx]) ? 1u : 0u;
                    std::memcpy(dst + std::size_t(idx) * width, payload + cls * width, width);
                }
            }
            return;
        }

        if (n_classes == 1) {
            if (mode == 0) {
                auto* dst = reinterpret_cast<double*>(out_raw) + r0;
                for (Py_ssize_t idx = 0; idx < m; ++idx) dst[idx] = 1.;
            } else if (!payload) {
                auto* dst = reinterpret_cast<Py_ssize_t*>(out_raw) + r0;
                for (Py_ssize_t idx = 0; idx < m; ++idx) dst[idx] = 0;
            } else {
                char* dst = out_raw + std::size_t(r0) * width;
                for (Py_ssize_t idx = 0; idx < m; ++idx) std::memcpy(dst + std::size_t(idx) * width, payload, width);
            }
            return;
        }

        // General multiclass (K >= 3): L1D-tiled accumulation across trees.
        std::vector<double> acc(std::size_t(m) * std::size_t(n_classes), 0.);
        const std::size_t k = std::size_t(n_classes);
        for (std::uint32_t t = 0; t < n_trees; ++t) {
            const QNode* __restrict qn = all_nodes + offsets[t];
            Py_ssize_t idx = 0;
            constexpr int lanes = 8;
            for (; m - idx >= lanes; idx += lanes) {
                std::uint32_t ids[lanes]{};
                const T* rptrs[lanes];
                for (int l = 0; l < lanes; ++l) rptrs[l] = data + (r0 + idx + l) * features;
                while (true) {
                    QNode batch[lanes];
                    std::uint32_t any_leaf = 0u;
                    for (int l = 0; l < lanes; ++l) {
                        batch[l] = qn[ids[l]];
                        any_leaf |= batch[l].column;
                    }
                    if (any_leaf & query_leaf_bit) break;
                    for (int l = 0; l < lanes; ++l) ids[l] = step_node<T, QNode, check_finite>(batch[l], rptrs[l]);
                }
                for (int l = 0; l < lanes; ++l) {
                    QNode n = qn[ids[l]];
                    while (!(n.column & query_leaf_bit)) n = qn[step_node<T, QNode, check_finite>(n, rptrs[l])];
                    const double* __restrict p = lprobs + std::size_t(n.child) * k;
                    double* __restrict a = acc.data() + std::size_t(idx + l) * k;
                    for (std::size_t c = 0; c < k; ++c) a[c] += p[c];
                }
            }
            for (; idx < m; ++idx) {
                const T* row = data + (r0 + idx) * features;
                QNode n = qn[0];
                while (!(n.column & query_leaf_bit)) n = qn[step_node<T, QNode, check_finite>(n, row)];
                const double* __restrict p = lprobs + std::size_t(n.child) * k;
                double* __restrict a = acc.data() + std::size_t(idx) * k;
                for (std::size_t c = 0; c < k; ++c) a[c] += p[c];
            }
        }

        if (mode == 0) {
            auto* dst = reinterpret_cast<double*>(out_raw) + std::size_t(r0) * k;
            const std::size_t total = std::size_t(m) * k;
            for (std::size_t j = 0; j < total; ++j) dst[j] = acc[j] * inv_t;
        } else if (!payload) {
            auto* dst = reinterpret_cast<Py_ssize_t*>(out_raw) + r0;
            for (Py_ssize_t idx = 0; idx < m; ++idx) {
                const double* a = acc.data() + std::size_t(idx) * k;
                std::size_t best_c = 0;
                double best_v = a[0];
                for (std::size_t c = 1; c < k; ++c) {
                    if (a[c] > best_v) { best_v = a[c]; best_c = c; }
                }
                dst[idx] = Py_ssize_t(best_c);
            }
        } else {
            char* dst = out_raw + std::size_t(r0) * width;
            for (Py_ssize_t idx = 0; idx < m; ++idx) {
                const double* a = acc.data() + std::size_t(idx) * k;
                std::size_t best_c = 0;
                double best_v = a[0];
                for (std::size_t c = 1; c < k; ++c) {
                    if (a[c] > best_v) { best_v = a[c]; best_c = c; }
                }
                std::memcpy(dst + std::size_t(idx) * width, payload + best_c * width, width);
            }
        }
    });
    return valid.load(std::memory_order_relaxed);
}

PyObject* predict_forest(PyObject*, PyObject* args) {
    PyObject *plan_obj, *x_obj, *payload_obj;
    int mode, check_finite, doubles, n_threads;
    if (!PyArg_ParseTuple(args, "OOiOppi", &plan_obj, &x_obj, &mode, &payload_obj,
                          &check_finite, &doubles, &n_threads)) {
        return nullptr;
    }
    const auto* plan = static_cast<const ForestCpuPlan*>(PyCapsule_GetPointer(plan_obj, forest_query_capsule));
    if (!plan) return nullptr;

    Buffer x;
    if (!get_buffer(x_obj, x, false, "X", doubles ? DType::f64 : DType::f32, 2)) return nullptr;
    const Py_ssize_t rows = x.dim(0);
    if (rows <= 0 || std::uint32_t(x.dim(1)) != plan->n_features || mode < 0 || mode > 2) {
        PyErr_SetString(PyExc_ValueError, "invalid forest query shape or mode");
        return nullptr;
    }

    const char* payload = nullptr;
    std::size_t width = 0;
    Py_ssize_t row_bytes = 0;
    if (mode == 0) {
        row_bytes = Py_ssize_t(plan->n_classes) * Py_ssize_t(sizeof(double));
    } else if (mode == 1) {
        if (payload_obj != Py_None) {
            if (!PyBytes_Check(payload_obj) || PyBytes_GET_SIZE(payload_obj) <= 0 ||
                (std::size_t(PyBytes_GET_SIZE(payload_obj)) % plan->n_classes) != 0) {
                PyErr_SetString(PyExc_ValueError, "invalid class label payload");
                return nullptr;
            }
            payload = PyBytes_AS_STRING(payload_obj);
            width = std::size_t(PyBytes_GET_SIZE(payload_obj)) / plan->n_classes;
            row_bytes = Py_ssize_t(width);
        } else {
            row_bytes = Py_ssize_t(sizeof(Py_ssize_t));
        }
    } else {
        row_bytes = Py_ssize_t(plan->n_trees) * Py_ssize_t(sizeof(Py_ssize_t));
    }

    if (rows > PY_SSIZE_T_MAX / row_bytes) return PyErr_NoMemory();
    PyObject* result = PyByteArray_FromStringAndSize(nullptr, rows * row_bytes);
    if (!result) return nullptr;
    char* out_raw = PyByteArray_AS_STRING(result);

    const int workers = (n_threads > 0)
        ? mlx_radius::clamp_threads(n_threads)
        : int(std::max(1u, std::thread::hardware_concurrency()));

    std::exception_ptr error;
    bool valid = true;
    Py_BEGIN_ALLOW_THREADS
    try {
        if (doubles) {
            const double* data = x.data<const double>();
            valid = check_finite
                ? traverse_forest_impl<double, ForestNode64, true>(
                      *plan, data, rows, mode, payload, width, out_raw, workers)
                : traverse_forest_impl<double, ForestNode64, false>(
                      *plan, data, rows, mode, payload, width, out_raw, workers);
        } else {
            const float* data = x.data<const float>();
            valid = check_finite
                ? traverse_forest_impl<float, ForestNode32, true>(
                      *plan, data, rows, mode, payload, width, out_raw, workers)
                : traverse_forest_impl<float, ForestNode32, false>(
                      *plan, data, rows, mode, payload, width, out_raw, workers);
        }
    } catch (...) {
        error = std::current_exception();
    }
    Py_END_ALLOW_THREADS

    if (error) { Py_DECREF(result); return raise_exception(error); }
    if (!valid) { Py_DECREF(result); Py_RETURN_NONE; }
    return result;
}

// ---------------------------------------------------------------------------
// Fast parallel native OOB evaluation (zero Python loop, zero X sub-copies)
// ---------------------------------------------------------------------------

PyObject* oob_predict(PyObject*, PyObject* args) {
    PyObject *plan_obj, *x_obj, *seeds_obj, *sw_obj;
    int n_samples_bootstrap, n_threads;
    if (!PyArg_ParseTuple(args, "OOOiOi", &plan_obj, &x_obj, &seeds_obj,
                          &n_samples_bootstrap, &sw_obj, &n_threads)) {
        return nullptr;
    }
    const auto* plan = static_cast<const ForestCpuPlan*>(PyCapsule_GetPointer(plan_obj, forest_query_capsule));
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
    if (rows <= 0 || std::uint32_t(x.dim(1)) != plan->n_features ||
        std::uint32_t(seeds.dim(0)) != plan->n_trees ||
        (has_sw && sw.dim(0) != rows)) {
        PyErr_SetString(PyExc_ValueError, "invalid OOB inputs");
        return nullptr;
    }

    const std::size_t k = std::size_t(plan->n_classes);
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

    const int workers = (n_threads > 0)
        ? mlx_radius::clamp_threads(n_threads)
        : int(std::max(1u, std::thread::hardware_concurrency()));

    std::exception_ptr error;
    Py_BEGIN_ALLOW_THREADS
    try {
        std::vector<double> cdf;
        if (has_sw) {
            const double* w = sw.data<const double>();
            double sum = 0.;
            for (Py_ssize_t i = 0; i < rows; ++i) sum += w[i];
            cdf.resize(std::size_t(rows));
            double acc = 0.;
            for (Py_ssize_t i = 0; i < rows; ++i) {
                acc += w[i] / sum;
                cdf[std::size_t(i)] = acc;
            }
            const double last = cdf[std::size_t(rows - 1)];
            if (last > 0.) for (double& v : cdf) v /= last;
        }
        const double* cdf_ptr = cdf.empty() ? nullptr : cdf.data();
        const float* data = x.data<const float>();
        const Py_ssize_t features = Py_ssize_t(plan->n_features);
        const std::int32_t* seed_ptr = seeds.data<const std::int32_t>();
        const ForestNode32* all_nodes = plan->nodes32.data();
        const std::uint32_t* offsets = plan->tree_offsets.data();
        const double* lprobs = plan->leaf_probs.data();

        // Partition trees into chunks across workers so each chunk accumulates locally,
        // then reduce once at the end (zero atomic float contention).
        const int n_trees = int(plan->n_trees);
        const int n_chunks = std::min(workers, n_trees);
        std::vector<std::vector<double>> local_pred(static_cast<std::size_t>(n_chunks));
        std::vector<std::vector<std::int64_t>> local_cnt(static_cast<std::size_t>(n_chunks));

        parallel_for(std::size_t(n_chunks), n_chunks, double(rows) * double(n_trees) * 15.,
            [&](std::size_t ci) {
                const int t0 = int(std::int64_t(ci) * n_trees / n_chunks);
                const int t1 = int(std::int64_t(ci + 1) * n_trees / n_chunks);
                auto& lp = local_pred[ci];
                auto& lc = local_cnt[ci];
                lp.assign(std::size_t(rows) * k, 0.);
                lc.assign(std::size_t(rows), 0);
                std::vector<std::uint8_t> sampled(static_cast<std::size_t>(rows));

                for (int t = t0; t < t1; ++t) {
                    std::memset(sampled.data(), 0, std::size_t(rows));
                    MT19937 rng(static_cast<std::uint32_t>(seed_ptr[t]));
                    if (!cdf_ptr) {
                        for (int i = 0; i < n_samples_bootstrap; ++i)
                            sampled[rng.randint(std::uint32_t(rows))] = 1u;
                    } else {
                        for (int i = 0; i < n_samples_bootstrap; ++i) {
                            const double u = rng.random_sample();
                            const double* it = std::upper_bound(cdf_ptr, cdf_ptr + rows, u);
                            Py_ssize_t idx = it - cdf_ptr;
                            if (idx >= rows) idx = rows - 1;
                            sampled[std::size_t(idx)] = 1u;
                        }
                    }

                    const ForestNode32* __restrict qn = all_nodes + offsets[t];
                    for (Py_ssize_t r = 0; r < rows; ++r) {
                        if (sampled[std::size_t(r)]) continue;
                        ++lc[std::size_t(r)];
                        const float* row = data + r * features;
                        ForestNode32 n = qn[0];
                        while (!(n.column & query_leaf_bit))
                            n = qn[step_node<float, ForestNode32, true>(n, row)];
                        double* dst = lp.data() + std::size_t(r) * k;
                        if (k == 2) {
                            dst[0] += n.p0;
                            dst[1] += (1. - n.p0);
                        } else if (k == 1) {
                            dst[0] += n.p0;
                        } else {
                            const double* src = lprobs + std::size_t(n.child) * k;
                            for (std::size_t c = 0; c < k; ++c) dst[c] += src[c];
                        }
                    }
                }
            });

        for (int ci = 0; ci < n_chunks; ++ci) {
            const double* lp = local_pred[std::size_t(ci)].data();
            const std::int64_t* lc = local_cnt[std::size_t(ci)].data();
            for (Py_ssize_t r = 0; r < rows; ++r) cnt_out[r] += lc[r];
            const std::size_t tot = std::size_t(rows) * k;
            for (std::size_t j = 0; j < tot; ++j) pred_out[j] += lp[j];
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

PyMethodDef methods[] = {
    {"fit_forest", fit_forest, METH_VARARGS,
     "Build an exact dense Gini Random Forest with shared quantile screening."},
    {"bootstrap_indices", bootstrap_indices, METH_VARARGS,
     "Generate exact sklearn-compatible MT19937 bootstrap sample indices."},
    {"prepare_query", prepare_query, METH_VARARGS,
     "Pack all trees into a single flat BFS 16-byte CPU forest query plan."},
    {"predict_forest", predict_forest, METH_VARARGS,
     "Validate coordinates and traverse all trees for predict, predict_proba, or apply."},
    {"oob_predict", oob_predict, METH_VARARGS,
     "Compute exact out-of-bag class probability sums and counts across all trees."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef module = {PyModuleDef_HEAD_INIT, "_forest_cpu_native", nullptr, -1, methods};
}  // namespace

PyMODINIT_FUNC PyInit__forest_cpu_native() { return PyModule_Create(&module); }
